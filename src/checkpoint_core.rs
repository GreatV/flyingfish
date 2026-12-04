use super::{stored_zip_tensors, tar_member};
use anyhow::{Context, Result, ensure};
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{
    Deserialize, Deserializer,
    de::{Error, MapAccess, Visitor},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::File,
    path::{Component, Path},
};

fn unique_map<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> std::result::Result<BTreeMap<String, T>, D::Error> {
    struct Unique<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Unique<T> {
        type Value = BTreeMap<String, T>;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("object with unique keys")
        }
        fn visit_map<A: MapAccess<'de>>(
            self,
            mut a: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut map = BTreeMap::new();
            while let Some((k, v)) = a.next_entry::<String, T>()? {
                if map.insert(k.clone(), v).is_some() {
                    return Err(A::Error::custom(format!("duplicate key {k}")));
                }
            }
            Ok(map)
        }
    }
    d.deserialize_map(Unique(std::marker::PhantomData))
}

#[derive(Clone, Deserialize)]
pub(crate) struct Index {
    #[serde(deserialize_with = "unique_map")]
    pub weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Header(#[serde(deserialize_with = "unique_map")] BTreeMap<String, serde_json::Value>);

pub(crate) struct PublishedTensor<'a> {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

pub(super) struct SafetensorsHeader {
    // None denotes the published C64 format, which has no safetensors Dtype.
    tensors: BTreeMap<String, (Option<Dtype>, StoredTensor)>,
    contains_c64: bool,
}

impl SafetensorsHeader {
    pub(super) fn parse(map: &[u8]) -> Result<Self> {
        ensure!(map.len() >= 8, "truncated safetensors header");
        let length = usize::try_from(u64::from_le_bytes(map[..8].try_into()?))?;
        let end = 8usize.checked_add(length).context("header size overflow")?;
        ensure!(
            length <= 16 * 1024 * 1024 && end <= map.len(),
            "invalid safetensors header size"
        );
        let header: Header = serde_json::from_slice(&map[8..end])?;
        let mut tensors = BTreeMap::new();
        let mut ranges = Vec::new();
        let mut contains_c64 = false;
        for (name, value) in header.0 {
            if name == "__metadata__" {
                let _: BTreeMap<String, String> = serde_json::from_value(value)?;
                continue;
            }
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Entry {
                dtype: String,
                shape: Vec<usize>,
                data_offsets: [usize; 2],
            }
            let entry: Entry = serde_json::from_value(value)?;
            let dtype = if entry.dtype == "C64" {
                contains_c64 = true;
                None
            } else {
                Some(serde_json::from_value::<Dtype>(serde_json::Value::String(
                    entry.dtype,
                ))?)
            };
            let bits = dtype.as_ref().map_or(64, Dtype::bitsize);
            let elements = entry.shape.iter().try_fold(1usize, |n, &d| {
                n.checked_mul(d).context("tensor shape overflow")
            })?;
            let total_bits = elements
                .checked_mul(bits)
                .context("tensor byte size overflow")?;
            let [start, stop] = entry.data_offsets;
            ensure!(
                total_bits.is_multiple_of(8) && stop.checked_sub(start) == Some(total_bits / 8),
                "invalid tensor byte span for {name}"
            );
            ensure!(stop <= map.len() - end, "tensor range outside file: {name}");
            ranges.push([start, stop]);
            tensors.insert(
                name,
                (
                    dtype,
                    StoredTensor {
                        shape: entry.shape,
                        range: end + start..end + stop,
                    },
                ),
            );
        }
        ranges.sort_unstable();
        let mut next = 0;
        for [start, stop] in ranges {
            ensure!(start == next, "tensor ranges overlap or contain holes");
            next = stop;
        }
        ensure!(next == map.len() - end, "unindexed bytes in checkpoint");
        Ok(Self {
            tensors,
            contains_c64,
        })
    }

    pub(super) fn published<'a>(
        &self,
        map: &'a [u8],
    ) -> impl Iterator<Item = (String, PublishedTensor<'a>)> {
        self.tensors.iter().map(move |(name, (dtype, t))| {
            (
                name.clone(),
                PublishedTensor {
                    dtype: dtype.map_or_else(|| "C64".into(), |d| d.to_string()),
                    shape: t.shape.clone(),
                    data: &map[t.range.clone()],
                },
            )
        })
    }
}

pub struct MappedCheckpoint {
    pub(crate) index: Index,
    pub(super) maps: BTreeMap<String, Mmap>,
    pub(super) headers: BTreeMap<String, SafetensorsHeader>,
    zip_tensors: Option<BTreeMap<String, StoredTensor>>,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    files: BTreeMap<String, File>,
}

/// MTP tensors are present and the checkpoint architecture has a bound MTP decode path.
pub fn has_mtp_component(dir: &Path) -> Result<bool> {
    let path = dir.join("model.safetensors.index.json");
    let index = if path.is_file() {
        serde_json::from_slice::<Index>(&std::fs::read(path)?)?
    } else {
        MappedCheckpoint::open(dir)?.index
    };
    if !index.weight_map.keys().any(|name| {
        name.starts_with("mtp.")
            || (name.starts_with("model.language_model.layers.") && name.contains(".eh_proj."))
    }) {
        return Ok(false);
    }
    Ok(crate::model_spec::ModelSpec::read(dir)?
        .architecture
        .mtp_decode())
}

impl MappedCheckpoint {
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_component(dir, "model")
    }

    /// Opens a safetensors component stem or an explicit stored-ZIP `.pth` component.
    pub fn open_component(dir: &Path, stem: &str) -> Result<Self> {
        Self::open_component_shards(dir, stem, |_| true)
    }

    /// Opens the `key` dictionary of the stored-ZIP training checkpoint `name` (a root that also
    /// holds optimizer state and counters) as the tensor set.
    pub fn open_training_state(dir: &Path, name: &str, key: &str) -> Result<Self> {
        Self::open_stored_zip(dir, name, Some(key))
    }

    /// Opens only the shards containing tensors matching `keep_tensor`, while preserving the full index for key validation.
    pub fn open_component_shards(
        dir: &Path,
        stem: &str,
        mut keep_tensor: impl FnMut(&str) -> bool,
    ) -> Result<Self> {
        ensure!(
            Path::new(stem).components().count() == 1
                && matches!(
                    Path::new(stem).components().next(),
                    Some(Component::Normal(_))
                ),
            "checkpoint stem must be a single path component"
        );
        if Path::new(stem).extension().is_some_and(|s| s == "pth") {
            return Self::open_stored_zip(dir, stem, None);
        }
        let indexed = dir.join(format!("{stem}.safetensors.index.json"));
        let base = dir.canonicalize()?;
        let open = |shard: &str| -> Result<(File, Mmap, SafetensorsHeader)> {
            ensure!(
                Path::new(shard)
                    .components()
                    .all(|c| matches!(c, Component::Normal(_))),
                "unsafe shard path {shard}"
            );
            let path = base.join(shard).canonicalize()?;
            ensure!(
                path.starts_with(&base),
                "shard symlink escapes model directory"
            );
            let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
            let map = unsafe { MmapOptions::new().map(&file)? };
            let header = SafetensorsHeader::parse(&map)?;
            Ok((file, map, header))
        };
        let mut single = None;
        let index = if indexed.is_file() {
            serde_json::from_slice::<Index>(&std::fs::read(indexed)?)?
        } else {
            let shard = format!("{stem}.safetensors");
            let opened = open(&shard)?;
            let weight_map = opened
                .2
                .tensors
                .keys()
                .map(|n| (n.clone(), shard.clone()))
                .collect();
            single = Some(opened);
            Index { weight_map }
        };
        ensure!(!index.weight_map.is_empty(), "empty checkpoint index");
        let mut needed_shards = BTreeSet::new();
        let mut required_names = BTreeSet::new();
        for (name, shard) in &index.weight_map {
            if keep_tensor(name) {
                needed_shards.insert(shard);
                required_names.insert(name.as_str());
            }
        }
        ensure!(
            !needed_shards.is_empty(),
            "checkpoint shard filter matched zero tensors"
        );
        let mut maps = BTreeMap::new();
        let mut headers = BTreeMap::new();
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let mut files = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for shard in needed_shards {
            let (file, map, header) = match single.take() {
                Some(opened) => opened,
                None => open(shard)?,
            };
            #[cfg(not(any(feature = "cuda", feature = "rocm")))]
            drop(file);
            for name in header.tensors.keys() {
                ensure!(
                    index.weight_map.get(name) == Some(shard),
                    "index/header mismatch for {name}"
                );
                ensure!(
                    seen.insert(name.to_owned()),
                    "duplicate tensor across shards: {name}"
                );
            }
            headers.insert(shard.clone(), header);
            maps.insert(shard.clone(), map);
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            files.insert(shard.clone(), file);
        }
        ensure!(
            required_names.iter().all(|name| seen.contains(*name)),
            "index names missing from shard headers"
        );
        Ok(Self {
            index,
            maps,
            headers,
            zip_tensors: None,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            files,
        })
    }

    fn open_stored_zip(dir: &Path, name: &str, select: Option<&str>) -> Result<Self> {
        let base = dir.canonicalize()?;
        let path = base.join(name).canonicalize()?;
        ensure!(
            path.starts_with(&base),
            "checkpoint symlink escapes directory"
        );
        let file = File::open(path)?;
        let map = unsafe { MmapOptions::new().map(&file)? };
        let tensors = stored_zip_tensors(&map, select)?;
        let index = Index {
            weight_map: tensors
                .keys()
                .map(|key| (key.clone(), name.to_owned()))
                .collect(),
        };
        Ok(Self {
            index,
            maps: BTreeMap::from([(name.to_owned(), map)]),
            headers: BTreeMap::new(),
            zip_tensors: Some(tensors),
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            files: BTreeMap::from([(name.to_owned(), file)]),
        })
    }

    /// Opens the stored-ZIP `model_weights.ckpt` member of a `.nemo` tar archive.
    pub fn open_nemo(path: &Path) -> Result<Self> {
        ensure!(path.is_file(), "nemo archive missing: {}", path.display());
        let file = File::open(path)?;
        let map = unsafe { MmapOptions::new().map(&file)? };
        let member = tar_member(&map, "model_weights.ckpt")?;
        let mut tensors = stored_zip_tensors(&map[member.clone()], None)?;
        for tensor in tensors.values_mut() {
            tensor.range.start += member.start;
            tensor.range.end += member.start;
        }
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .context("nemo archive name")?
            .to_owned();
        let index = Index {
            weight_map: tensors
                .keys()
                .map(|key| (key.clone(), name.clone()))
                .collect(),
        };
        Ok(Self {
            index,
            maps: BTreeMap::from([(name.clone(), map)]),
            headers: BTreeMap::new(),
            zip_tensors: Some(tensors),
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            files: BTreeMap::from([(name, file)]),
        })
    }

    pub(crate) fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let shard = self
            .index
            .weight_map
            .get(name)
            .with_context(|| format!("checkpoint lacks {name}"))?;
        let map = self.maps.get(shard).context("unknown checkpoint shard")?;
        if let Some(tensors) = &self.zip_tensors {
            let tensor = tensors.get(name).context("ZIP tensor missing")?;
            return Ok(TensorView::new(
                Dtype::F32,
                tensor.shape.clone(),
                &map[tensor.range.clone()],
            )?);
        }
        let header = self
            .headers
            .get(shard)
            .context("unknown safetensors header")?;
        ensure!(
            !header.contains_c64,
            "shard {shard} contains C64 and cannot provide a typed view for {name}"
        );
        let (dtype, t) = header
            .tensors
            .get(name)
            .with_context(|| format!("checkpoint lacks {name}"))?;
        Ok(TensorView::new(
            dtype.context("C64 has no typed view")?,
            t.shape.clone(),
            &map[t.range.clone()],
        )?)
    }

    /// Names of every tensor the index holds.
    #[cfg(feature = "cuda")]
    pub(crate) fn tensor_names(&self) -> impl Iterator<Item = &String> {
        self.index.weight_map.keys()
    }

    pub(crate) fn component_tensors(&self) -> Result<BTreeMap<String, PublishedTensor<'_>>> {
        ensure!(
            self.zip_tensors.is_none(),
            "component range inventory requires safetensors"
        );
        let mut result = BTreeMap::new();
        for (shard, header) in &self.headers {
            result.extend(header.published(&self.maps[shard]));
        }
        Ok(result)
    }

    /// Reads a validated mapped range through its file descriptor without faulting mapping pages.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn read_mapped_range(
        &self,
        shard: &str,
        range: &[u8],
        destination: &mut [u8],
    ) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let map = self.maps.get(shard).context("unknown checkpoint shard")?;
        ensure!(
            range.len() == destination.len(),
            "checkpoint read length mismatch"
        );
        let offset = (range.as_ptr() as usize)
            .checked_sub(map.as_ptr() as usize)
            .context("range outside checkpoint mapping")?;
        ensure!(
            offset
                .checked_add(range.len())
                .is_some_and(|end| end <= map.len()),
            "checkpoint range exceeds mapping"
        );
        self.files
            .get(shard)
            .context("checkpoint file handle missing")?
            .read_exact_at(destination, u64::try_from(offset)?)?;
        Ok(())
    }

    /// Host copy of one published F32 tensor with the given shape.
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn f32_tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let tensor = self.tensor(name)?;
        ensure!(
            tensor.dtype() == Dtype::F32 && tensor.shape() == shape,
            "{name} is {:?} {:?}, expected F32 {shape:?}",
            tensor.dtype(),
            tensor.shape()
        );
        Ok(tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    pub(crate) fn views(&self) -> Result<BTreeMap<String, SafeTensors<'_>>> {
        ensure!(
            self.zip_tensors.is_none(),
            "safetensors shard views requested for stored ZIP"
        );
        self.maps
            .iter()
            .map(|(n, m)| Ok((n.clone(), SafeTensors::deserialize(m)?)))
            .collect()
    }
}

#[derive(Clone)]
pub(super) struct StoredTensor {
    pub(super) shape: Vec<usize>,
    pub(super) range: std::ops::Range<usize>,
}
