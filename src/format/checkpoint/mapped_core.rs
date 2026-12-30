use super::{stored_zip_tensors, tar_member};
use anyhow::{Context, Result, ensure};
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, tensor::TensorView};
use serde::{
    Deserialize, Deserializer,
    de::{DeserializeSeed, Error, IgnoredAny, MapAccess, Visitor},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::File,
    io::Read,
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

#[derive(Deserialize)]
pub(crate) struct Index {
    #[serde(deserialize_with = "unique_map")]
    pub weight_map: BTreeMap<String, String>,
}

pub(crate) struct PublishedTensor<'a> {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

struct TensorFields {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct TensorFieldsFor<'a>(&'a str);

impl<'de> DeserializeSeed<'de> for TensorFieldsFor<'_> {
    type Value = TensorFields;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<TensorFields, D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for TensorFieldsFor<'_> {
    type Value = TensorFields;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("tensor header")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
        let tensor = self.0;
        let mut dtype = None;
        let mut shape = None;
        let mut data_offsets = None;
        while let Some(key) = access.next_key::<String>()? {
            match key.as_str() {
                "dtype" if dtype.is_none() => dtype = Some(access.next_value()?),
                "shape" if shape.is_none() => shape = Some(access.next_value()?),
                "data_offsets" if data_offsets.is_none() => {
                    data_offsets = Some(access.next_value()?)
                }
                "dtype" | "shape" | "data_offsets" => {
                    return Err(A::Error::custom(format!("{tensor} duplicate key {key}")));
                }
                _ => return Err(A::Error::custom(format!("{tensor} field {key}"))),
            }
        }
        Ok(TensorFields {
            dtype: dtype.ok_or_else(|| A::Error::custom(format!("{tensor} dtype")))?,
            shape: shape.ok_or_else(|| A::Error::custom(format!("{tensor} shape")))?,
            data_offsets: data_offsets
                .ok_or_else(|| A::Error::custom(format!("{tensor} data_offsets")))?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeaderPolicy {
    Checkpoint,
    Sophon,
}

impl HeaderPolicy {
    fn data_start(self, prefix: &[u8]) -> Result<usize> {
        let length = usize::try_from(u64::from_le_bytes(
            prefix.try_into().context("safetensors length")?,
        ))?;
        let limit = match self {
            Self::Checkpoint => 16 * 1024 * 1024,
            Self::Sophon => 64 * 1024 * 1024,
        };
        ensure!(length <= limit, "safetensors header length {length}");
        Ok(8 + length)
    }
}

pub(crate) struct SafetensorsHeader {
    // None denotes the published C64 format, which has no safetensors Dtype.
    tensors: BTreeMap<String, (Option<Dtype>, StoredTensor)>,
    contains_c64: bool,
    pub(crate) metadata: Option<BTreeMap<String, String>>,
    pub(crate) data_start: usize,
    pub(crate) file_len: usize,
}

struct HeaderVisitor {
    policy: HeaderPolicy,
    data_start: usize,
    file_len: usize,
}

impl<'de> Visitor<'de> for HeaderVisitor {
    type Value = SafetensorsHeader;

    fn expecting(&self, out: &mut fmt::Formatter) -> fmt::Result {
        out.write_str("safetensors header")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
        let mut tensors = BTreeMap::new();
        let mut metadata = None;
        let mut contains_c64 = false;
        let mut ranges = Vec::new();
        while let Some(name) = access.next_key::<String>()? {
            if name == "__metadata__" {
                if metadata.is_some() {
                    return Err(A::Error::custom("duplicate key __metadata__"));
                }
                metadata = Some(match self.policy {
                    HeaderPolicy::Checkpoint => access.next_value()?,
                    HeaderPolicy::Sophon => {
                        let _: IgnoredAny = access.next_value()?;
                        BTreeMap::new()
                    }
                });
                continue;
            }
            if tensors.contains_key(&name) {
                return Err(A::Error::custom(format!("duplicate tensor {name}")));
            }
            let entry = access.next_value_seed(TensorFieldsFor(&name))?;
            let (dtype, tensor) = self.tensor(&name, entry).map_err(A::Error::custom)?;
            contains_c64 |= dtype.is_none();
            ranges.push((tensor.range.start, tensor.range.end));
            tensors.insert(name, (dtype, tensor));
        }
        ranges.sort_unstable();
        let mut next = self.data_start;
        for (start, stop) in ranges {
            if start != next {
                return Err(A::Error::custom("gap or overlap in tensor ranges"));
            }
            next = stop;
        }
        if next != self.file_len {
            return Err(A::Error::custom(format!(
                "file length {} != {next}",
                self.file_len
            )));
        }
        Ok(SafetensorsHeader {
            tensors,
            contains_c64,
            metadata,
            data_start: self.data_start,
            file_len: self.file_len,
        })
    }
}

impl HeaderVisitor {
    fn tensor(&self, name: &str, entry: TensorFields) -> Result<(Option<Dtype>, StoredTensor)> {
        if self.policy == HeaderPolicy::Sophon {
            ensure!(
                matches!(entry.dtype.as_str(), "F8_E4M3" | "BF16" | "F32"),
                "unknown dtype {} for {name}",
                entry.dtype
            );
        }
        let dtype = if entry.dtype == "C64" {
            None
        } else {
            Some(serde_json::from_value::<Dtype>(entry.dtype.into())?)
        };
        let length = if self.policy == HeaderPolicy::Sophon {
            // Sophon computes the checked byte product in dimension order.
            entry
                .shape
                .iter()
                .try_fold(dtype.context("Sophon dtype")?.bitsize() / 8, |n, &d| {
                    n.checked_mul(d).context("tensor byte size overflow")
                })?
        } else {
            let elements = entry.shape.iter().try_fold(1usize, |n, &d| {
                n.checked_mul(d).context("tensor shape overflow")
            })?;
            let bits = elements
                .checked_mul(dtype.as_ref().map_or(64, Dtype::bitsize))
                .context("tensor byte size overflow")?;
            ensure!(
                bits.is_multiple_of(8),
                "invalid tensor byte span for {name}"
            );
            bits / 8
        };
        let [start, end] = entry.data_offsets;
        ensure!(
            end.checked_sub(start) == Some(length),
            "invalid tensor byte span for {name}"
        );
        let begin = self
            .data_start
            .checked_add(start)
            .context("tensor offset overflow")?;
        let stop = self
            .data_start
            .checked_add(end)
            .context("tensor offset overflow")?;
        Ok((
            dtype,
            StoredTensor {
                shape: entry.shape,
                range: begin..stop,
            },
        ))
    }
}

impl SafetensorsHeader {
    fn decode(
        bytes: &[u8],
        data_start: usize,
        file_len: usize,
        policy: HeaderPolicy,
    ) -> Result<Self> {
        let mut json = serde_json::Deserializer::from_slice(bytes);
        let header = json.deserialize_map(HeaderVisitor {
            policy,
            data_start,
            file_len,
        })?;
        json.end()?;
        Ok(header)
    }

    pub(crate) fn read(file: &mut File, policy: HeaderPolicy) -> Result<Self> {
        let file_len = usize::try_from(file.metadata()?.len())?;
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix).context("safetensors length")?;
        let start = policy.data_start(&prefix)?;
        ensure!(start <= file_len, "safetensors header exceeds file length");
        let mut bytes = vec![0; start - 8];
        file.read_exact(&mut bytes).context("safetensors header")?;
        Self::decode(&bytes, start, file_len, policy)
    }

    pub(crate) fn parse_map(map: &[u8], policy: HeaderPolicy) -> Result<Self> {
        let start = policy.data_start(map.get(..8).context("truncated safetensors header")?)?;
        let bytes = map
            .get(8..start)
            .context("safetensors header exceeds file length")?;
        Self::decode(bytes, start, map.len(), policy)
    }

    pub(crate) fn entries(
        &self,
    ) -> impl Iterator<Item = (&str, Option<Dtype>, &[usize], std::ops::Range<usize>)> {
        self.tensors
            .iter()
            .map(|(name, (dtype, t))| (name.as_str(), *dtype, t.shape.as_slice(), t.range.clone()))
    }

    pub(crate) fn descriptor(&self, name: &str) -> Result<(Dtype, &StoredTensor)> {
        ensure!(
            !self.contains_c64,
            "shard contains C64 and cannot provide a typed view for {name}"
        );
        let (dtype, tensor) = self
            .tensors
            .get(name)
            .with_context(|| format!("checkpoint lacks {name}"))?;
        Ok((dtype.context("C64 has no typed view")?, tensor))
    }

    pub(crate) fn tensor<'a>(&self, map: &'a [u8], name: &str) -> Result<TensorView<'a>> {
        let (dtype, tensor) = self.descriptor(name)?;
        Ok(TensorView::new(
            dtype,
            tensor.shape.clone(),
            &map[tensor.range.clone()],
        )?)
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

pub(crate) struct MappedShard {
    map: Mmap,
    header: SafetensorsHeader,
}

impl MappedShard {
    pub(crate) fn open(file: &File, policy: HeaderPolicy) -> Result<Self> {
        let map = unsafe { MmapOptions::new().map(file)? };
        let header = SafetensorsHeader::parse_map(&map, policy)?;
        Ok(Self { map, header })
    }

    pub(crate) fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        self.header.tensor(&self.map, name)
    }
}

pub struct MappedCheckpoint {
    pub(crate) index: Index,
    pub(crate) maps: BTreeMap<String, Mmap>,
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

    /// Opens a safetensors component stem or an explicit stored-ZIP `.pth`/`.pyt` component.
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
        if Path::new(stem)
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|s| matches!(s, "pth" | "pyt"))
        {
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
            let MappedShard { map, header } = MappedShard::open(&file, HeaderPolicy::Checkpoint)?;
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

    #[cfg(feature = "cuda")]
    pub(crate) fn contains(&self, name: &str) -> bool {
        self.index.weight_map.contains_key(name)
    }

    pub(crate) fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let shard = self
            .index
            .weight_map
            .get(name)
            .with_context(|| format!("checkpoint lacks {name}"))?;
        self.tensor_in_shard(shard, name)
    }

    pub(crate) fn tensor_in_shard(&self, shard: &str, name: &str) -> Result<TensorView<'_>> {
        let map = self
            .maps
            .get(shard)
            .with_context(|| format!("tensor {name} requires unopened shard {shard}"))?;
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
        header.tensor(map, name)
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

    pub(crate) fn typed_headers(&self) -> Result<&BTreeMap<String, SafetensorsHeader>> {
        ensure!(
            self.zip_tensors.is_none(),
            "safetensors shard views requested for stored ZIP"
        );
        for (shard, header) in &self.headers {
            ensure!(
                !header.contains_c64,
                "{shard} contains C64 and cannot provide typed views"
            );
        }
        Ok(&self.headers)
    }
}

#[derive(Clone)]
pub(crate) struct StoredTensor {
    pub(crate) shape: Vec<usize>,
    pub(crate) range: std::ops::Range<usize>,
}
