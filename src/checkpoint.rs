//! Shared mmap/index audit, independent of device upload and model execution.
use anyhow::{Context, Result, bail, ensure};
use memmap2::{Mmap, MmapOptions};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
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

#[cfg(any(feature = "cuda", feature = "rocm", test))]
mod glm_roles {
    pub const GLM_INPUT_LAYERNORM: &str = "input_layernorm.weight";
    pub(crate) const GLM_POST_ATTENTION_LAYERNORM: &str = "post_attention_layernorm.weight";
    pub(crate) const GLM_HC_ATTN: &str = "hc_attn";
    pub(crate) const GLM_HC_FFN: &str = "hc_ffn";
    pub(crate) const GLM_HC_FN_SUFFIX: &str = "_fn";
    pub(crate) const GLM_HC_BASE_SUFFIX: &str = "_base";
    pub(crate) const GLM_HC_SCALE_SUFFIX: &str = "_scale";
    pub(crate) const GLM_MLP_GATE: &str = "mlp.gate.weight";
    pub(crate) const GLM_MLP_SCORE_BIAS: &str = "mlp.gate.e_score_correction_bias";
    pub(crate) const GLM_MLP_SHARED_GATE: &str = "mlp.shared_experts.gate_proj.weight";
    pub(crate) const GLM_MLP_SHARED_UP: &str = "mlp.shared_experts.up_proj.weight";
    pub(crate) const GLM_MLP_SHARED_DOWN: &str = "mlp.shared_experts.down_proj.weight";
    pub(crate) const GLM_MLP_GATE_PROJ: &str = "mlp.gate_proj.weight";
    pub(crate) const GLM_MLP_UP_PROJ: &str = "mlp.up_proj.weight";
    pub(crate) const GLM_MLP_DOWN_PROJ: &str = "mlp.down_proj.weight";
    pub(crate) const GLM_MLP_GATE_UP_PROJ: &str = "mlp.gate_up_proj.weight";
    pub(crate) const GLM_ATTN_Q_PROJ: &str = "self_attn.q_proj.weight";
    pub(crate) const GLM_ATTN_K_PROJ: &str = "self_attn.k_proj.weight";
    pub(crate) const GLM_ATTN_V_PROJ: &str = "self_attn.v_proj.weight";
    pub(crate) const GLM_ATTN_QV_PROJ: &str = "self_attn.qv_proj.weight";
    pub(crate) const GLM_ATTN_O_PROJ: &str = "self_attn.o_proj.weight";
    pub(crate) const GLM_ATTN_O_NORM: &str = "self_attn.o_norm.weight";
    pub(crate) const GLM_ATTN_A_LOG: &str = "A_log";
    pub(crate) const GLM_ATTN_DT_BIAS: &str = "dt_bias";
    pub(crate) const GLM_ATTN_B_PROJ: &str = "self_attn.b_proj.weight";
    pub(crate) const GLM_ATTN_F_A_PROJ: &str = "self_attn.f_a_proj.weight";
    pub(crate) const GLM_ATTN_F_B_PROJ: &str = "self_attn.f_b_proj.weight";
    pub(crate) const GLM_ATTN_G_A_PROJ: &str = "self_attn.g_a_proj.weight";
    pub(crate) const GLM_ATTN_G_B_PROJ: &str = "self_attn.g_b_proj.weight";
    pub(crate) const GLM_ATTN_Q_CONV: &str = "q_conv1d";
    pub(crate) const GLM_ATTN_K_CONV: &str = "k_conv1d";
    pub(crate) const GLM_ATTN_V_CONV: &str = "v_conv1d";
    pub(crate) const GLM_DSA_Q_A_PROJ: &str = "self_attn.q_a_proj.weight";
    pub(crate) const GLM_DSA_Q_A_NORM: &str = "q_a_layernorm.weight";
    pub(crate) const GLM_DSA_Q_B_PROJ: &str = "self_attn.q_b_proj.weight";
    pub(crate) const GLM_DSA_KV_A_PROJ: &str = "self_attn.kv_a_proj_with_mqa.weight";
    pub(crate) const GLM_DSA_KV_A_NORM: &str = "kv_a_layernorm.weight";
    pub(crate) const GLM_DSA_KV_B_PROJ: &str = "self_attn.kv_b_proj.weight";
    pub(crate) const GLM_DSA_INDEX_APE: &str = "self_attn.indexer.index_kpool_compress_ape";
    pub(crate) const GLM_DSA_INDEX_K_BIAS: &str = "indexer.k_norm.bias";
    pub(crate) const GLM_DSA_INDEX_K_NORM: &str = "indexer.k_norm.weight";
    pub(crate) const GLM_DSA_INDEX_WEIGHTS_PROJ: &str = "self_attn.indexer.weights_proj.weight";
    pub(crate) const GLM_DSA_INDEX_WK: &str = "self_attn.indexer.wk.weight";
    pub(crate) const GLM_DSA_INDEX_WQ_B: &str = "self_attn.indexer.wq_b.weight";
    pub(crate) const GLM_EMBED_TOKENS: &str = "model.language_model.embed_tokens.weight";
    pub(crate) const GLM_LANGUAGE_NORM: &str = "model.language_model.norm.weight";
    pub const GLM_LM_HEAD: &str = "lm_head.weight";
}
pub(crate) const GLM_HC_ATTN_FN: &str = "hc_attn_fn";
pub(crate) const GLM_HC_ATTN_BASE: &str = "hc_attn_base";
pub(crate) const GLM_HC_ATTN_SCALE: &str = "hc_attn_scale";
pub(crate) const GLM_HC_FFN_FN: &str = "hc_ffn_fn";
pub(crate) const GLM_HC_FFN_BASE: &str = "hc_ffn_base";
pub(crate) const GLM_HC_FFN_SCALE: &str = "hc_ffn_scale";
pub(crate) const GLM_DSA_INDEX_GATE: &str = "self_attn.indexer.index_kpool_compress_gate";
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) use glm_roles::*;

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

struct SafetensorsHeader {
    // None denotes the published C64 format, which has no safetensors Dtype.
    tensors: BTreeMap<String, (Option<Dtype>, StoredTensor)>,
    contains_c64: bool,
}

impl SafetensorsHeader {
    fn parse(map: &[u8]) -> Result<Self> {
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

    fn published<'a>(&self, map: &'a [u8]) -> impl Iterator<Item = (String, PublishedTensor<'a>)> {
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
    maps: BTreeMap<String, Mmap>,
    headers: BTreeMap<String, SafetensorsHeader>,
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
    pub fn manifest(
        &self,
        spec: &crate::model_spec::ModelSpec,
        policy: LoadPolicy,
    ) -> Result<TensorManifest> {
        use crate::model_spec::Architecture;
        if spec.architecture == Architecture::LoopVl {
            ensure!(
                matches!(
                    policy,
                    LoadPolicy::TextOnly | LoadPolicy::TextWithVision | LoadPolicy::VisionOnly
                ),
                "LoopVL load policy requires text and/or vision"
            );
            let mut expected = BTreeMap::new();
            Self::loopvl_entries(&mut expected);
            let planned = expected
                .iter()
                .filter(|(name, (_, _, scope))| policy.selects_tensor(*scope, name))
                .try_fold(0usize, |sum, (_, (dtype, shape, _))| {
                    sum.checked_add(tensor_bytes(*dtype, shape)?)
                        .context("LoopVL resident size overflow")
                })?;
            return self.assemble_manifest("LoopVL", expected, policy, planned, None);
        }
        if spec.architecture == Architecture::EmbeddingGemma2 {
            let expected = self.gemma4_expected(spec)?;
            let planned = planned_bytes(&expected, policy)?;
            return self.assemble_manifest("EmbeddingGemma2", expected, policy, planned, None);
        }
        if spec.architecture == Architecture::Gemma4 {
            ensure!(
                matches!(
                    policy,
                    LoadPolicy::TextOnly
                        | LoadPolicy::TextWithVision
                        | LoadPolicy::VisionOnly
                        | LoadPolicy::AudioOnly
                ),
                "Gemma 4 load policy requires text, vision or audio"
            );
            let expected = self.gemma4_expected(spec)?;
            let planned = Self::planned_bytes(&expected, policy)?;
            return self.assemble_manifest("Gemma4", expected, policy, planned, None);
        }
        if spec.architecture == Architecture::DiffusionGemma {
            ensure!(
                policy == LoadPolicy::TextOnly,
                "DiffusionGemma text-only loading is required for DG1a"
            );
            let expected = self.diffusion_gemma_expected(spec)?;
            let planned = Self::planned_bytes(&expected, policy)?;
            return self.assemble_manifest("DiffusionGemma", expected, policy, planned, None);
        }
        if spec.architecture == Architecture::Glm5Next {
            let mut expected = BTreeMap::new();
            Self::glm5_next_entries(spec, &mut expected)?;
            let views = self.views()?;
            let mut vision_count = 0usize;
            let mut vision_bytes = 0usize;
            for (name, shard) in self
                .index
                .weight_map
                .iter()
                .filter(|(name, _)| name.starts_with("model.visual."))
            {
                let tensor = opened_shard(&views, shard, name)?.tensor(name)?;
                put(
                    &mut expected,
                    name.clone(),
                    tensor.dtype(),
                    tensor.shape().to_vec(),
                    TensorScope::Vision,
                );
                vision_count += 1;
                vision_bytes = vision_bytes
                    .checked_add(tensor.data().len())
                    .context("vision payload size overflow")?;
            }
            ensure!(
                vision_count == 347 && vision_bytes == 1_127_254_016,
                "GLM-5.3 vision scope mismatch: tensors={vision_count} bytes={vision_bytes}"
            );
            let planned = planned_bytes(&expected, policy)?;
            return self.assemble_manifest(
                "GLM53",
                expected,
                policy,
                planned,
                spec.linear_format
                    .fp8_layout()
                    .map(|layout| layout.scale_suffix()),
            );
        }
        if spec.architecture == Architecture::DeepseekV41 {
            let mut expected = BTreeMap::new();
            Self::deepseek_v41_entries(spec, &mut expected)?;
            let planned = planned_bytes(&expected, policy)?;
            return self.assemble_manifest("DeepSeek41", expected, policy, planned, Some("scale"));
        }
        // Haru: the backbone is stored under `lm.` with a tied output embedding; every other
        // tensor is the audio side and stays in the file under the text load policy.
        if spec.architecture == Architecture::Qwen35Text
            && self.index.weight_map.contains_key("lm.embed_tokens.weight")
        {
            let mut expected = BTreeMap::new();
            Self::text_entries_under(spec, &mut expected, "lm", true)?;
            let views = self.views()?;
            for (name, shard) in &self.index.weight_map {
                if name.starts_with("lm.") {
                    continue;
                }
                let tensor = views[shard].tensor(name)?;
                put(
                    &mut expected,
                    name.clone(),
                    tensor.dtype(),
                    tensor.shape().to_vec(),
                    TensorScope::Audio,
                );
            }
            let planned = planned_bytes(&expected, policy)?;
            return self.assemble_manifest("Haru", expected, policy, planned, None);
        }
        let label = match spec.architecture {
            Architecture::Qwen3 => "Qwen3",
            Architecture::Qwen35Text => "Q38",
            Architecture::MiniCpmV47 => "MiniCPM",
            Architecture::Flint => "Flint",
            Architecture::Clover => "Clover",
            Architecture::Qwen3Vl => "Qwen3-VL",
            Architecture::Llama => "Llama",
            Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2 => {
                bail!("checkpoint manifest requires a Qwen3.5-family spec")
            }
            Architecture::DeepseekV41 | Architecture::DiffusionGemma => {
                unreachable!("architecture has a dedicated manifest path")
            }
        };
        let mut expected = BTreeMap::new();
        Self::text_entries(spec, &mut expected)?;
        match spec.architecture {
            Architecture::Qwen35Text => {
                if policy.selects(TensorScope::Vision) {
                    ensure!(
                        spec.vision.is_some(),
                        "vision load policy requires vision configuration"
                    );
                }
                if spec.vision.is_some() {
                    Self::qwen_vision_entries(spec, Architecture::Qwen35Text, &mut expected)?;
                }
                Self::qwen35_mtp_entries(spec, &mut expected);
            }
            Architecture::MiniCpmV47 => Self::minicpm_vision_entries(spec, &mut expected)?,
            Architecture::Qwen3Vl => {
                Self::qwen_vision_entries(spec, Architecture::Qwen3Vl, &mut expected)?
            }
            Architecture::Flint
            | Architecture::Clover
            | Architecture::Qwen3
            | Architecture::Llama => {}
            Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::DiffusionGemma => unreachable!(),
            Architecture::DeepseekV41 => {
                unreachable!("DeepSeek-V4.1 has a dedicated manifest path")
            }
        }
        if policy.selects(TensorScope::Mtp)
            && !expected
                .values()
                .any(|(_, _, scope)| *scope == TensorScope::Mtp)
        {
            bail!("{label} checkpoint has no MTP component");
        }
        let planned = planned_bytes(&expected, policy)?;
        self.assemble_manifest(
            label,
            expected,
            policy,
            planned,
            spec.linear_format
                .fp8_layout()
                .map(|layout| layout.scale_suffix()),
        )
    }

    fn loopvl_entries(expected: &mut BTreeMap<String, ExpectedTensor>) {
        use TensorScope::{Text, Vision};
        let mut add = |name: String, shape: Vec<usize>, dtype, scope| {
            put(expected, name, dtype, shape, scope)
        };
        for stack in ["L", "H"] {
            for layer in 0..16 {
                let p = format!("language_model.model.{stack}_module.layers.{layer}");
                for role in ["q", "k", "v", "o", "gate"] {
                    add(
                        format!("{p}.self_attn.{role}_proj.weight"),
                        vec![1536, 1536],
                        Dtype::BF16,
                        Text,
                    );
                }
                for role in ["gate", "up"] {
                    add(
                        format!("{p}.mlp.{role}_proj.weight"),
                        vec![4096, 1536],
                        Dtype::BF16,
                        Text,
                    );
                }
                add(
                    format!("{p}.mlp.down_proj.weight"),
                    vec![1536, 4096],
                    Dtype::BF16,
                    Text,
                );
            }
        }
        for (name, shape) in [
            (
                "language_model.model.embed_tokens.weight",
                vec![65536, 1536],
            ),
            ("language_model.lm_head.weight", vec![65536, 1536]),
            ("language_model.model.z_L_init", vec![1536]),
        ] {
            add(name.into(), shape, Dtype::BF16, Text);
        }
        for (name, shape) in [
            ("language_model.model.visual_anchor.raw_alpha", vec![2]),
            ("language_model.model.visual_gate.out_proj.bias", vec![1]),
            (
                "language_model.model.visual_gate.out_proj.weight",
                vec![1, 256],
            ),
            (
                "language_model.model.visual_gate.query_proj.weight",
                vec![256, 1536],
            ),
            (
                "language_model.model.visual_gate.visual_proj.weight",
                vec![256, 1536],
            ),
            ("projector.fc1.weight", vec![1536, 1024]),
            ("projector.fc1.bias", vec![1536]),
            ("projector.fc2.weight", vec![1536, 1536]),
            ("projector.fc2.bias", vec![1536]),
            ("projector.visual_embedding_scale", vec![]),
        ] {
            add(name.into(), shape, Dtype::F32, Vision);
        }
        for layer in 0..28 {
            let p = format!("vision_encoder.model.encoder.layers.{layer}");
            for (role, shape) in [
                ("input_layernorm.weight", vec![1024]),
                ("post_attention_layernorm.weight", vec![1024]),
                ("self_attn.q_norm.weight", vec![128]),
                ("self_attn.k_norm.weight", vec![128]),
                ("self_attn.q_proj.weight", vec![2048, 1024]),
                ("self_attn.k_proj.weight", vec![1024, 1024]),
                ("self_attn.v_proj.weight", vec![1024, 1024]),
                ("self_attn.o_proj.weight", vec![1024, 2048]),
                ("mlp.gate_proj.weight", vec![3072, 1024]),
                ("mlp.up_proj.weight", vec![3072, 1024]),
                ("mlp.down_proj.weight", vec![1024, 3072]),
            ] {
                add(format!("{p}.{role}"), shape, Dtype::BF16, Vision);
            }
        }
        for (name, shape) in [
            ("embeddings.patch_embedding.weight", vec![1024, 3, 14, 14]),
            ("embeddings.patch_embedding.bias", vec![1024]),
            ("encoder.norm.weight", vec![1024]),
        ] {
            add(
                format!("vision_encoder.model.{name}"),
                shape,
                Dtype::BF16,
                Vision,
            );
        }
    }

    fn gemma4_expected(
        &self,
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<BTreeMap<String, ExpectedTensor>> {
        let mut expected = BTreeMap::new();
        Self::gemma4_entries(spec, &mut expected)?;
        if let Some(vision) = &spec.vision {
            if vision.unified.is_some() {
                Self::unified_vision_entries(vision, &mut expected)?;
            } else {
                let (tower, projection) =
                    if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                        ("vision_tower", "embed_vision.embedding_projection.weight")
                    } else {
                        (
                            "model.vision_tower",
                            "model.embed_vision.embedding_projection.weight",
                        )
                    };
                Self::axial_vision_entries(vision, tower, projection, &mut expected)?;
            }
        }
        Self::audio_entries(spec, &mut expected)?;
        let views = self.views()?;
        for (name, shard) in &self.index.weight_map {
            let scope = if spec.vision.is_none()
                && (name.starts_with("model.vision_tower.")
                    || name.starts_with("model.embed_vision.")
                    || name.starts_with("model.vision_embedder.")
                    || name.starts_with("vision_tower.")
                    || name.starts_with("embed_vision."))
            {
                TensorScope::Vision
            } else if spec.audio.is_none()
                && (name.starts_with("model.audio_tower.")
                    || name.starts_with("model.embed_audio.")
                    || name.starts_with("audio_tower.")
                    || name.starts_with("embed_audio."))
            {
                TensorScope::Audio
            } else {
                continue;
            };
            let tensor = opened_shard(&views, shard, name)?.tensor(name)?;
            put(
                &mut expected,
                name.clone(),
                tensor.dtype(),
                tensor.shape().to_vec(),
                scope,
            );
        }
        Ok(expected)
    }

    fn audio_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let Some(audio) = &spec.audio else {
            return Ok(());
        };
        let a = match audio {
            crate::model_spec::AudioConfig::Raw(a) => {
                put(
                    expected,
                    "model.embed_audio.embedding_projection.weight".into(),
                    Dtype::BF16,
                    vec![a.output as usize, a.frame as usize],
                    TensorScope::Audio,
                );
                return Ok(());
            }
            crate::model_spec::AudioConfig::Encoder(a) => a,
        };
        let h = a.hidden as usize;
        let mut add = |name, shape| put(expected, name, Dtype::BF16, shape, TensorScope::Audio);
        let p = if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            "audio_tower"
        } else {
            "model.audio_tower"
        };
        let [c0, c1] = a.subsample_channels.map(|n| n as usize);
        for (i, input, output) in [(0, 1, c0), (1, c0, c1)] {
            add(
                format!("{p}.subsample_conv_projection.layer{i}.conv.weight"),
                vec![output, input, 3, 3],
            );
            add(
                format!("{p}.subsample_conv_projection.layer{i}.norm.weight"),
                vec![output],
            );
        }
        add(
            format!("{p}.subsample_conv_projection.input_proj_linear.weight"),
            vec![h, 32 * c1],
        );
        add(
            format!("{p}.output_proj.weight"),
            vec![a.output as usize, h],
        );
        add(format!("{p}.output_proj.bias"), vec![a.output as usize]);
        add(
            if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                "embed_audio.embedding_projection.weight".into()
            } else {
                "model.embed_audio.embedding_projection.weight".into()
            },
            vec![spec.hidden as usize, a.output as usize],
        );
        for layer in 0..a.layers {
            let p = format!("{p}.layers.{layer}");
            for (name, shape) in [
                ("feed_forward1.ffw_layer_1", vec![4 * h, h]),
                ("feed_forward1.ffw_layer_2", vec![h, 4 * h]),
                ("feed_forward2.ffw_layer_1", vec![4 * h, h]),
                ("feed_forward2.ffw_layer_2", vec![h, 4 * h]),
                ("self_attn.q_proj", vec![h, h]),
                ("self_attn.k_proj", vec![h, h]),
                ("self_attn.v_proj", vec![h, h]),
                ("self_attn.post", vec![h, h]),
                ("lconv1d.linear_start", vec![2 * h, h]),
                ("lconv1d.linear_end", vec![h, h]),
            ] {
                add(format!("{p}.{name}.linear.weight"), shape);
                for bound in ["input_min", "input_max", "output_min", "output_max"] {
                    add(format!("{p}.{name}.{bound}"), vec![]);
                }
            }
            for name in [
                "feed_forward1.pre_layer_norm",
                "feed_forward1.post_layer_norm",
                "feed_forward2.pre_layer_norm",
                "feed_forward2.post_layer_norm",
                "lconv1d.pre_layer_norm",
                "lconv1d.conv_norm",
                "norm_pre_attn",
                "norm_post_attn",
                "norm_out",
            ] {
                add(format!("{p}.{name}.weight"), vec![h]);
            }
            add(format!("{p}.self_attn.relative_k_proj.weight"), vec![h, h]);
            add(
                format!("{p}.self_attn.per_dim_scale"),
                vec![h / a.heads as usize],
            );
            add(
                format!("{p}.lconv1d.depthwise_conv1d.weight"),
                vec![h, 1, a.conv_kernel as usize],
            );
        }
        Ok(())
    }

    fn unified_vision_entries(
        vision: &crate::model_spec::VisionConfig,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        vision.validate(crate::model_spec::Architecture::Gemma4)?;
        ensure!(
            vision.unified.is_some(),
            "unified vision configuration missing"
        );
        let h = vision.hidden as usize;
        let patch = vision.patch_elements(crate::model_spec::Architecture::Gemma4)?;
        let mut add = |name: &str, shape: Vec<usize>| {
            put(
                expected,
                name.into(),
                Dtype::BF16,
                shape,
                TensorScope::Vision,
            );
        };
        for (name, shape) in [
            ("model.vision_embedder.patch_dense.weight", vec![h, patch]),
            ("model.vision_embedder.patch_dense.bias", vec![h]),
            (
                "model.vision_embedder.pos_embedding",
                vec![vision.position_side as usize, 2, h],
            ),
            (
                "model.embed_vision.embedding_projection.weight",
                vec![vision.output as usize, h],
            ),
        ] {
            add(name, shape);
        }
        for (name, width) in [("patch_ln1", patch), ("patch_ln2", h), ("pos_norm", h)] {
            for suffix in ["weight", "bias"] {
                add(
                    &format!("model.vision_embedder.{name}.{suffix}"),
                    vec![width],
                );
            }
        }
        Ok(())
    }

    pub(crate) fn axial_vision_entries(
        vision: &crate::model_spec::VisionConfig,
        tower_prefix: &str,
        projection_name: &str,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        vision.validate(crate::model_spec::Architecture::Gemma4)?;
        let axial = vision
            .axial
            .as_ref()
            .context("axial vision configuration missing")?;
        let h = vision.hidden as usize;
        let d = axial.head_dim as usize;
        let i = vision.intermediate as usize;
        let mut add = |name: String, shape: Vec<usize>| {
            put(expected, name, Dtype::BF16, shape, TensorScope::Vision);
        };
        for (name, shape) in [
            (
                format!("{tower_prefix}.patch_embedder.input_proj.weight"),
                vec![
                    h,
                    vision.patch_elements(crate::model_spec::Architecture::Gemma4)?,
                ],
            ),
            (
                format!("{tower_prefix}.patch_embedder.position_embedding_table"),
                vec![2, vision.position_side as usize, h],
            ),
            (projection_name.to_owned(), vec![vision.output as usize, h]),
        ] {
            add(name, shape);
        }
        if axial.standardize {
            for name in ["std_bias", "std_scale"] {
                add(format!("{tower_prefix}.{name}"), vec![h]);
            }
        }
        for layer in 0..vision.depth {
            let prefix = format!("{tower_prefix}.encoder.layers.{layer}");
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                add(format!("{prefix}.{name}.weight"), vec![h]);
            }
            for name in ["q_norm", "k_norm"] {
                add(format!("{prefix}.self_attn.{name}.weight"), vec![d]);
            }
            for (name, shape) in [
                ("self_attn.q_proj", vec![h, h]),
                ("self_attn.k_proj", vec![h, h]),
                ("self_attn.v_proj", vec![h, h]),
                ("self_attn.o_proj", vec![h, h]),
                ("mlp.gate_proj", vec![i, h]),
                ("mlp.up_proj", vec![i, h]),
                ("mlp.down_proj", vec![h, i]),
            ] {
                add(format!("{prefix}.{name}.linear.weight"), shape);
                if axial.clipped_linears {
                    for bound in ["input_min", "input_max", "output_min", "output_max"] {
                        add(format!("{prefix}.{name}.{bound}"), vec![]);
                    }
                }
            }
        }
        Ok(())
    }

    fn planned_bytes(
        expected: &BTreeMap<String, ExpectedTensor>,
        policy: LoadPolicy,
    ) -> Result<usize> {
        expected
            .iter()
            .try_fold(0usize, |sum, (name, (dtype, shape, scope))| {
                if !policy.selects_tensor(*scope, name) {
                    return Ok(sum);
                }
                sum.checked_add(tensor_bytes(*dtype, shape)?)
                    .context("resident size overflow")
            })
    }

    fn gemma4_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let hidden = spec.hidden as usize;
        let depth = spec.layers.len();
        let ple = spec.per_layer_input.map(|width| width as usize);
        let q_heads = spec.q_heads as usize;
        let text = if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            "language_model"
        } else {
            "model.language_model"
        };
        let mut add = |name: String, shape: Vec<usize>, scope| {
            put(expected, name, Dtype::BF16, shape, scope);
        };
        add(
            format!("{text}.embed_tokens.weight"),
            vec![spec.vocab as usize, hidden],
            TensorScope::Text,
        );
        if let Some(ple) = ple {
            let module = if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                "ple."
            } else {
                ""
            };
            if spec.architecture != crate::model_spec::Architecture::EmbeddingGemma2 {
                add(
                    format!("{text}.embed_tokens_per_layer.weight"),
                    vec![spec.vocab as usize, depth * ple],
                    TensorScope::Text,
                );
            }
            for (name, shape) in [
                ("per_layer_model_projection", vec![depth * ple, hidden]),
                ("per_layer_projection_norm", vec![ple]),
            ] {
                add(
                    format!("{text}.{module}{name}.weight"),
                    shape,
                    TensorScope::Text,
                );
            }
        }
        add(
            format!("{text}.norm.weight"),
            vec![hidden],
            TensorScope::Text,
        );
        if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            add(
                format!("{text}.embedding_projection.weight"),
                vec![768, hidden],
                TensorScope::Text,
            );
        }
        for (i, layer) in spec.layers.iter().enumerate() {
            let g = layer
                .geometry
                .with_context(|| format!("Gemma 4 layer {i} has no geometry"))?;
            let (head_dim, inter) = (g.head_dim as usize, g.intermediate as usize);
            let kv_heads = g.kv_heads.unwrap_or(spec.kv_heads) as usize;
            let p = format!("{text}.layers.{i}");
            let own = if g.kv_reader {
                TensorScope::Dormant
            } else {
                TensorScope::Text
            };
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                add(
                    format!("{p}.{name}.weight"),
                    vec![hidden],
                    TensorScope::Text,
                );
            }
            if let Some(ple) = ple {
                let block = if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
                {
                    ".ple_block"
                } else {
                    ""
                };
                for (name, shape) in [
                    ("post_per_layer_input_norm", vec![hidden]),
                    ("per_layer_input_gate", vec![ple, hidden]),
                    ("per_layer_projection", vec![hidden, ple]),
                ] {
                    add(
                        format!("{p}{block}.{name}.weight"),
                        shape,
                        TensorScope::Text,
                    );
                }
            }
            add(format!("{p}.layer_scalar"), vec![1], TensorScope::Text);
            for (name, shape) in [
                ("mlp.gate_proj", vec![inter, hidden]),
                ("mlp.up_proj", vec![inter, hidden]),
                ("mlp.down_proj", vec![hidden, inter]),
                ("self_attn.q_proj", vec![q_heads * head_dim, hidden]),
                ("self_attn.o_proj", vec![hidden, q_heads * head_dim]),
            ] {
                add(format!("{p}.{name}.weight"), shape, TensorScope::Text);
            }
            add(
                format!("{p}.self_attn.q_norm.weight"),
                vec![head_dim],
                TensorScope::Text,
            );
            for (name, shape) in [
                ("self_attn.k_proj", vec![kv_heads * head_dim, hidden]),
                ("self_attn.k_norm", vec![head_dim]),
            ] {
                add(format!("{p}.{name}.weight"), shape, own);
            }
            if ple.is_some() || layer.sliding_window.is_some() {
                add(
                    format!("{p}.self_attn.v_proj.weight"),
                    vec![kv_heads * head_dim, hidden],
                    own,
                );
            }
        }
        Ok(())
    }

    fn diffusion_gemma_expected(
        &self,
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<BTreeMap<String, ExpectedTensor>> {
        let mut expected = BTreeMap::new();
        Self::diffusion_gemma_entries(spec, &mut expected)?;
        let views = self.views()?;
        for (name, shard) in &self.index.weight_map {
            let scope = if name.starts_with("model.encoder.vision_tower.")
                || name.starts_with("model.encoder.embed_vision.")
            {
                TensorScope::Vision
            } else {
                continue;
            };
            let tensor = opened_shard(&views, shard, name)?.tensor(name)?;
            put(
                &mut expected,
                name.clone(),
                tensor.dtype(),
                tensor.shape().to_vec(),
                scope,
            );
        }
        Ok(expected)
    }

    fn diffusion_gemma_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let moe = spec
            .moe
            .as_ref()
            .context("DiffusionGemma spec is missing its MoE configuration")?;
        let hidden = spec.hidden as usize;
        let dense = spec.intermediate as usize;
        let experts = moe.experts as usize;
        let expert_i = moe.expert_intermediate as usize;
        let canvas = spec
            .canvas_length
            .context("DiffusionGemma canvas length missing from the spec")?
            as usize;
        ensure!(
            canvas > 0 && spec.vocab == 262_144,
            "DiffusionGemma manifest requires a positive canvas and the published vocabulary"
        );
        let q_heads = spec.q_heads as usize;
        let text = "model.decoder";
        let mut add = |name: String, shape: Vec<usize>, scope| {
            put(expected, name, Dtype::BF16, shape, scope);
        };
        add(
            format!("{text}.embed_tokens.weight"),
            vec![spec.vocab as usize, hidden],
            TensorScope::Text,
        );
        add(
            format!("{text}.norm.weight"),
            vec![hidden],
            TensorScope::Text,
        );
        for (name, shape) in [
            ("self_conditioning.pre_norm", vec![hidden]),
            ("self_conditioning.gate_proj", vec![dense, hidden]),
            ("self_conditioning.up_proj", vec![dense, hidden]),
            ("self_conditioning.down_proj", vec![hidden, dense]),
        ] {
            add(format!("{text}.{name}.weight"), shape, TensorScope::Text);
        }
        for (i, layer) in spec.layers.iter().enumerate() {
            let g = layer
                .geometry
                .with_context(|| format!("DiffusionGemma layer {i} has no geometry"))?;
            let head_dim = g.head_dim as usize;
            let kv_heads = g.kv_heads.unwrap_or(spec.kv_heads) as usize;
            let p = format!("{text}.layers.{i}");
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm",
                "post_feedforward_layernorm_1",
                "post_feedforward_layernorm_2",
            ] {
                add(
                    format!("{p}.{name}.weight"),
                    vec![hidden],
                    TensorScope::Text,
                );
            }
            add(format!("{p}.layer_scalar"), vec![1], TensorScope::Text);
            add(
                format!("model.encoder.language_model.layers.{i}.layer_scalar"),
                vec![1],
                TensorScope::Text,
            );
            for (name, shape) in [
                ("self_attn.q_proj", vec![q_heads * head_dim, hidden]),
                ("self_attn.o_proj", vec![hidden, q_heads * head_dim]),
                ("self_attn.q_norm", vec![head_dim]),
                ("self_attn.k_proj", vec![kv_heads * head_dim, hidden]),
                ("self_attn.k_norm", vec![head_dim]),
                ("mlp.gate_proj", vec![dense, hidden]),
                ("mlp.up_proj", vec![dense, hidden]),
                ("mlp.down_proj", vec![hidden, dense]),
                ("router.proj", vec![experts, hidden]),
            ] {
                add(format!("{p}.{name}.weight"), shape, TensorScope::Text);
            }
            for (name, shape) in [
                ("router.scale", vec![hidden]),
                ("router.per_expert_scale", vec![experts]),
                ("experts.gate_up_proj", vec![experts, 2 * expert_i, hidden]),
                ("experts.down_proj", vec![experts, hidden, expert_i]),
            ] {
                add(format!("{p}.{name}"), shape, TensorScope::Text);
            }
            if layer.sliding_window.is_some() {
                add(
                    format!("{p}.self_attn.v_proj.weight"),
                    vec![kv_heads * head_dim, hidden],
                    TensorScope::Text,
                );
            }
        }
        Ok(())
    }

    /// Haru: the backbone under `lm.` with a tied output embedding, the two audio projectors, the
    /// head, the codec and the two latent scalars; every tensor is BF16.
    pub(crate) fn haru_entries(
        config: &crate::haru::HaruConfig,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let audio = TensorScope::Audio;
        let hidden = config.lm.hidden as usize;
        let latent = config.latent_dim as usize;
        Self::text_entries_under(&config.lm, expected, "lm", true)?;
        let mut put_audio =
            |name: String, shape: Vec<usize>| put(expected, name, Dtype::BF16, shape, audio);
        for projector in ["user_audio_proj", "model_audio_proj"] {
            for (name, n, k) in [
                ("fc1.weight", hidden, latent),
                ("fc2.weight", hidden, hidden),
            ] {
                put_audio(format!("{projector}.{name}"), vec![n, k]);
            }
            for name in ["fc1.bias", "norm.weight", "fc2.bias"] {
                put_audio(format!("{projector}.{name}"), vec![hidden]);
            }
        }
        for name in ["latent_scale", "latent_bias"] {
            put_audio(name.to_owned(), vec![]);
        }
        haru_head_entries(&config.head, latent, expected);
        haru_codec_entries(&config.codec, latent, expected)
    }

    fn text_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        use crate::model_spec::Architecture;
        let global_prefix = match spec.architecture {
            Architecture::Flint
            | Architecture::Clover
            | Architecture::Qwen3
            | Architecture::Llama => "model",
            Architecture::Qwen35Text | Architecture::MiniCpmV47 | Architecture::Qwen3Vl => {
                "model.language_model"
            }
            Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::DeepseekV41
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::DiffusionGemma => {
                unreachable!("architecture has a dedicated manifest path")
            }
        };
        Self::text_entries_under(spec, expected, global_prefix, false)
    }

    /// [`Self::text_entries`] with the tensors stored under `global_prefix`. `tied` is a model
    /// whose output embedding is its input embedding: no `lm_head` is stored.
    fn text_entries_under(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
        global_prefix: &str,
        tied: bool,
    ) -> Result<()> {
        use crate::model_spec::Architecture;
        use crate::model_spec::Mixer;
        let hidden = spec.hidden as usize;
        let vocab = spec.vocab as usize;
        let head_dim = spec.head_dim as usize;
        let q_width = spec.q_width as usize;
        let kv_width = spec.kv_heads as usize * head_dim;
        let fp8 = spec.linear_format.fp8_layout();
        let dense_fp8 = fp8.filter(|layout| layout.block_scale().is_some());
        let nvfp4 = spec.linear_format == crate::model_spec::LinearFormat::NvFp4;
        put(
            expected,
            format!("{global_prefix}.embed_tokens.weight"),
            Dtype::BF16,
            vec![vocab, hidden],
            TensorScope::Text,
        );
        if !tied && nvfp4 {
            nvfp4_projection(expected, "lm_head".to_owned(), vocab, hidden)?;
        } else if !tied {
            put(
                expected,
                "lm_head.weight".to_owned(),
                Dtype::BF16,
                vec![vocab, hidden],
                TensorScope::Text,
            );
        }
        put(
            expected,
            format!("{global_prefix}.norm.weight"),
            Dtype::BF16,
            vec![hidden],
            TensorScope::Text,
        );
        for (i, layer) in spec.layers.iter().enumerate() {
            let p = format!("{global_prefix}.layers.{i}");
            for name in ["input_layernorm", "post_attention_layernorm"] {
                put(
                    expected,
                    format!("{p}.{name}.weight"),
                    Dtype::BF16,
                    vec![hidden],
                    TensorScope::Text,
                );
            }
            match layer.ffn {
                crate::model_spec::FfnKind::Moe => {
                    let moe = spec
                        .moe
                        .as_ref()
                        .context("MoE layer has no global MoE geometry")?;
                    let experts = moe.experts as usize;
                    let expert_i = moe.expert_intermediate as usize;
                    let shared_i = moe.shared_intermediate as usize;
                    put(
                        expected,
                        format!("{p}.mlp.gate.weight"),
                        Dtype::BF16,
                        vec![experts, hidden],
                        TensorScope::Text,
                    );
                    if spec.expert_format == Some(crate::model_spec::ExpertFormat::Fp8W8a16) {
                        for expert in 0..experts {
                            for (role, n, k) in [
                                ("gate_proj", expert_i, hidden),
                                ("up_proj", expert_i, hidden),
                                ("down_proj", hidden, expert_i),
                            ] {
                                projection(
                                    expected,
                                    format!("{p}.mlp.experts.{expert}.{role}"),
                                    n,
                                    k,
                                    Some(crate::fp8::Fp8ScaleLayout::PerChannel),
                                );
                            }
                        }
                    } else if spec.expert_format
                        == Some(crate::model_spec::ExpertFormat::Bf16Separate)
                    {
                        for expert in 0..experts {
                            for (role, n, k) in [
                                ("gate_proj", expert_i, hidden),
                                ("up_proj", expert_i, hidden),
                                ("down_proj", hidden, expert_i),
                            ] {
                                put(
                                    expected,
                                    format!("{p}.mlp.experts.{expert}.{role}.weight"),
                                    Dtype::BF16,
                                    vec![n, k],
                                    TensorScope::Text,
                                );
                            }
                        }
                    } else {
                        put(
                            expected,
                            format!("{p}.mlp.experts.gate_up_proj"),
                            Dtype::BF16,
                            vec![experts, 2 * expert_i, hidden],
                            TensorScope::Text,
                        );
                        put(
                            expected,
                            format!("{p}.mlp.experts.down_proj"),
                            Dtype::BF16,
                            vec![experts, hidden, expert_i],
                            TensorScope::Text,
                        );
                    }
                    put(
                        expected,
                        format!("{p}.mlp.shared_expert.gate_proj.weight"),
                        Dtype::BF16,
                        vec![shared_i, hidden],
                        TensorScope::Text,
                    );
                    put(
                        expected,
                        format!("{p}.mlp.shared_expert.up_proj.weight"),
                        Dtype::BF16,
                        vec![shared_i, hidden],
                        TensorScope::Text,
                    );
                    put(
                        expected,
                        format!("{p}.mlp.shared_expert.down_proj.weight"),
                        Dtype::BF16,
                        vec![hidden, shared_i],
                        TensorScope::Text,
                    );
                    if moe.shared_gate {
                        put(
                            expected,
                            format!("{p}.mlp.shared_expert_gate.weight"),
                            Dtype::BF16,
                            vec![1, hidden],
                            TensorScope::Text,
                        );
                    }
                }
                crate::model_spec::FfnKind::Dense => {
                    let intermediate = spec.intermediate as usize;
                    for (role, n, k) in [
                        ("gate_proj", intermediate, hidden),
                        ("up_proj", intermediate, hidden),
                        ("down_proj", hidden, intermediate),
                    ] {
                        let base = format!("{p}.mlp.{role}");
                        if nvfp4 {
                            nvfp4_projection(expected, base, n, k)?;
                        } else {
                            projection(expected, base, n, k, dense_fp8);
                        }
                    }
                }
            }
            match layer.mixer {
                Mixer::FullAttention => {
                    let q_out = match spec.architecture {
                        Architecture::Flint
                        | Architecture::Qwen3
                        | Architecture::Qwen3Vl
                        | Architecture::Llama => q_width,
                        Architecture::Qwen35Text
                        | Architecture::Clover
                        | Architecture::MiniCpmV47 => 2 * q_width,
                        Architecture::Glm5Next
                        | Architecture::LoopVl
                        | Architecture::Gemma4
                        | Architecture::EmbeddingGemma2
                        | Architecture::DiffusionGemma => {
                            unreachable!("architecture has a dedicated manifest path")
                        }
                        Architecture::DeepseekV41 => {
                            unreachable!("DeepSeek-V4.1 has a dedicated manifest path")
                        }
                    };
                    for (role, n, k) in [
                        ("q_proj", q_out, hidden),
                        ("k_proj", kv_width, hidden),
                        ("v_proj", kv_width, hidden),
                        ("o_proj", hidden, q_width),
                    ] {
                        let base = format!("{p}.self_attn.{role}");
                        if nvfp4 {
                            nvfp4_projection(expected, base, n, k)?;
                        } else {
                            projection(expected, base, n, k, fp8);
                        }
                    }
                    if spec.architecture != Architecture::Llama {
                        for name in ["q_norm", "k_norm"] {
                            put(
                                expected,
                                format!("{p}.self_attn.{name}.weight"),
                                Dtype::BF16,
                                vec![head_dim],
                                TensorScope::Text,
                            );
                        }
                    }
                    if spec.architecture == Architecture::Flint {
                        put(
                            expected,
                            format!("{p}.self_attn.softmax_offset"),
                            Dtype::BF16,
                            vec![spec.q_heads as usize],
                            TensorScope::Text,
                        );
                    }
                }
                Mixer::Gdn => {
                    let g = spec.gdn.as_ref().context("GDN geometry missing")?;
                    let key_dim = g.key_heads as usize * g.key_head_dim as usize;
                    let value_heads = g.value_heads as usize;
                    let value_dim = value_heads * g.value_head_dim as usize;
                    let conv_dim = 2 * key_dim + value_dim;
                    for (role, n, k) in [
                        ("in_proj_qkv", conv_dim, hidden),
                        ("in_proj_z", value_dim, hidden),
                        ("out_proj", hidden, value_dim),
                    ] {
                        let base = format!("{p}.linear_attn.{role}");
                        if nvfp4 {
                            nvfp4_projection(expected, base, n, k)?;
                        } else {
                            projection(expected, base, n, k, dense_fp8);
                        }
                    }
                    for name in ["in_proj_a", "in_proj_b"] {
                        put(
                            expected,
                            format!("{p}.linear_attn.{name}.weight"),
                            Dtype::BF16,
                            vec![value_heads, hidden],
                            TensorScope::Text,
                        );
                    }
                    put(
                        expected,
                        format!("{p}.linear_attn.conv1d.weight"),
                        Dtype::BF16,
                        vec![conv_dim, 1, g.conv_kernel as usize],
                        TensorScope::Text,
                    );
                    if spec.architecture == Architecture::Clover {
                        put(
                            expected,
                            format!("{p}.linear_attn.conv_right_weight"),
                            Dtype::BF16,
                            vec![conv_dim, 1, g.conv_kernel as usize - 1],
                            TensorScope::Text,
                        );
                        for name in [
                            "bd_softmax_logit_scale",
                            "bd_softmax_history_bias",
                            "bd_softmax_history_c",
                        ] {
                            put(
                                expected,
                                format!("{p}.linear_attn.{name}"),
                                Dtype::BF16,
                                vec![value_heads],
                                TensorScope::Text,
                            );
                        }
                    }
                    put(
                        expected,
                        format!("{p}.linear_attn.norm.weight"),
                        Dtype::BF16,
                        vec![g.value_head_dim as usize],
                        TensorScope::Text,
                    );
                    for name in ["A_log", "dt_bias"] {
                        put(
                            expected,
                            format!("{p}.linear_attn.{name}"),
                            Dtype::BF16,
                            vec![value_heads],
                            TensorScope::Text,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Closed-world expectation of the DeepSeek-V4.1 checkpoint.
    pub fn deepseek_v41_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let ds = spec
            .deepseek_v41
            .as_ref()
            .context("DeepSeek-V4.1 geometry missing")?;
        let moe = spec
            .moe
            .as_ref()
            .context("DeepSeek-V4.1 MoE geometry missing")?;
        let layout = spec
            .linear_format
            .fp8_layout()
            .context("DeepSeek-V4.1 linear format has no scale layout")?;
        let expert_layout = match spec.expert_format {
            Some(crate::model_spec::ExpertFormat::Fp4E2m1Block { block, scale_dtype }) => {
                crate::fp8::Fp8BlockScale::new(block, scale_dtype)?
            }
            other => bail!("unsupported DeepSeek-V4.1 expert format {other:?}"),
        };
        let hidden = spec.hidden as usize;
        let vocab = spec.vocab as usize;
        let head_dim = spec.head_dim as usize;
        let q_width = spec.q_width as usize;
        let expert_i = moe.expert_intermediate as usize;
        let shared_i = moe.shared_intermediate as usize;
        let q_lora = ds.q_lora_rank as usize;
        let hc_width = (ds.hc_mult as usize) * hidden;
        let o_width = (ds.o_lora_rank as usize) * (ds.o_groups as usize);
        let o_input = (ds.o_groups as usize) * head_dim;

        for name in ["embed.weight", "head.weight"] {
            put(
                expected,
                name.into(),
                Dtype::BF16,
                vec![vocab, hidden],
                TensorScope::Text,
            );
        }
        put(
            expected,
            "norm.weight".into(),
            Dtype::BF16,
            vec![hidden],
            TensorScope::Text,
        );
        for name in ["image_start", "image_end", "image_newline"] {
            put(
                expected,
                name.into(),
                Dtype::BF16,
                vec![hidden],
                TensorScope::Text,
            );
        }

        let mut layers =
            Vec::with_capacity(ds.num_hidden_layers as usize + ds.nextn_layers as usize);
        for index in 0..ds.num_hidden_layers {
            layers.push((
                format!("layers.{index}"),
                TensorScope::Text,
                moe.experts as usize,
            ));
        }
        for index in 0..ds.nextn_layers {
            layers.push((
                format!("mtp.{index}"),
                TensorScope::Mtp,
                ds.dspark_experts as usize,
            ));
        }
        for (prefix, scope, expert_count) in layers {
            put(
                expected,
                format!("{prefix}.attn.attn_sink"),
                Dtype::F32,
                vec![spec.q_heads as usize],
                scope,
            );
            put(
                expected,
                format!("{prefix}.attn.kv_norm.weight"),
                Dtype::BF16,
                vec![head_dim],
                scope,
            );
            put(
                expected,
                format!("{prefix}.attn.q_norm.weight"),
                Dtype::BF16,
                vec![q_lora],
                scope,
            );
            for name in ["attn_norm", "ffn_norm"] {
                put(
                    expected,
                    format!("{prefix}.{name}.weight"),
                    Dtype::BF16,
                    vec![hidden],
                    scope,
                );
            }
            for name in [GLM_HC_ATTN_BASE, GLM_HC_FFN_BASE] {
                put(
                    expected,
                    format!("{prefix}.{name}"),
                    Dtype::F32,
                    vec![HC_BASIS],
                    scope,
                );
            }
            for name in [GLM_HC_ATTN_SCALE, GLM_HC_FFN_SCALE] {
                put(
                    expected,
                    format!("{prefix}.{name}"),
                    Dtype::F32,
                    vec![HC_SCALE],
                    scope,
                );
            }
            for name in [GLM_HC_ATTN_FN, GLM_HC_FFN_FN] {
                put(
                    expected,
                    format!("{prefix}.{name}"),
                    Dtype::F32,
                    vec![HC_BASIS, hc_width],
                    scope,
                );
            }
            for (name, n, k) in [
                ("wkv", head_dim, hidden),
                ("wq_a", q_lora, hidden),
                ("wq_b", q_width, q_lora),
                ("wo_a", o_width, o_input),
                ("wo_b", hidden, o_width),
            ] {
                deepseek_projection(
                    expected,
                    &format!("{prefix}.attn.{name}"),
                    n,
                    k,
                    layout,
                    scope,
                );
            }
            put(
                expected,
                format!("{prefix}.ffn.gate.weight"),
                Dtype::BF16,
                vec![expert_count, hidden],
                scope,
            );
            for name in ["ffn.gate.bias", "ffn.gate.bias_vl"] {
                put(
                    expected,
                    format!("{prefix}.{name}"),
                    Dtype::F32,
                    vec![expert_count],
                    scope,
                );
            }
            for (name, n, k) in [
                ("w1", shared_i, hidden),
                ("w2", hidden, shared_i),
                ("w3", shared_i, hidden),
            ] {
                deepseek_projection(
                    expected,
                    &format!("{prefix}.ffn.shared_experts.{name}"),
                    n,
                    k,
                    layout,
                    scope,
                );
            }
            for expert in 0..expert_count {
                for (name, n, k) in [
                    ("w1", expert_i, hidden),
                    ("w2", hidden, expert_i),
                    ("w3", expert_i, hidden),
                ] {
                    deepseek_fp4_expert(
                        expected,
                        &format!("{prefix}.ffn.experts.{expert}.{name}"),
                        n,
                        k,
                        expert_layout,
                        scope,
                    );
                }
            }
        }

        for layer in 0..ds.num_hidden_layers {
            let prefix = format!("layers.{layer}");
            if ds.kv_source_layer_ids.contains(&layer) {
                put(
                    expected,
                    format!("{prefix}.attn.compressor.norm.weight"),
                    Dtype::BF16,
                    vec![head_dim],
                    TensorScope::Text,
                );
                put(
                    expected,
                    format!("{prefix}.attn.compressor.wkv.weight"),
                    Dtype::BF16,
                    vec![head_dim, hidden],
                    TensorScope::Text,
                );
                if layer != ds.candidate_source_layer_id {
                    put(
                        expected,
                        format!("{prefix}.attn.compressor.wgate.weight"),
                        Dtype::BF16,
                        vec![head_dim, hidden],
                        TensorScope::Text,
                    );
                }
                put(
                    expected,
                    format!("{prefix}.attn.indexer.k_norm.weight"),
                    Dtype::BF16,
                    vec![ds.index_head_dim as usize],
                    TensorScope::Text,
                );
                put(
                    expected,
                    format!("{prefix}.attn.indexer.wk.weight"),
                    Dtype::BF16,
                    vec![ds.index_head_dim as usize, head_dim],
                    TensorScope::Text,
                );
            }
            if ds.index_source_layer_ids.contains(&layer) {
                put(
                    expected,
                    format!("{prefix}.attn.indexer.weights_proj.weight"),
                    Dtype::BF16,
                    vec![ds.index_heads as usize, hidden],
                    TensorScope::Text,
                );
                deepseek_projection(
                    expected,
                    &format!("{prefix}.attn.indexer.wq_b"),
                    (ds.index_heads as usize) * (ds.index_head_dim as usize),
                    q_lora,
                    layout,
                    TensorScope::Text,
                );
            }
            if let Some(position) = ds.engram_layer_ids.iter().position(|id| *id == layer) {
                let rows = ds.engram_num_embeddings[position] as usize;
                put(
                    expected,
                    format!("{prefix}.engram.embed.weight"),
                    Dtype::F8_E4M3,
                    vec![rows, ds.engram_head_dim as usize],
                    TensorScope::Text,
                );
                put(
                    expected,
                    format!("{prefix}.engram.embed.scale"),
                    Dtype::F8_E8M0,
                    vec![rows, ds.engram_n_heads as usize],
                    TensorScope::Text,
                );
                for name in ["engram.q_weight", "engram.k_weight"] {
                    put(
                        expected,
                        format!("{prefix}.{name}"),
                        Dtype::BF16,
                        vec![ds.engram_max_ngram_size as usize, hidden],
                        TensorScope::Text,
                    );
                }
                deepseek_projection(
                    expected,
                    &format!("{prefix}.engram.wkv"),
                    ENGRAM_WKV_ROWS,
                    hidden + (ds.engram_max_ngram_size as usize) * (ds.engram_head_dim as usize),
                    layout,
                    TensorScope::Text,
                );
            }
        }

        deepseek_projection(
            expected,
            "mtp.0.main_proj",
            hidden,
            MAIN_PROJECTION_WIDTH,
            layout,
            TensorScope::Mtp,
        );
        put(
            expected,
            "mtp.0.main_norm.weight".into(),
            Dtype::BF16,
            vec![hidden],
            TensorScope::Mtp,
        );
        put(
            expected,
            "mtp.2.norm.weight".into(),
            Dtype::BF16,
            vec![hidden],
            TensorScope::Mtp,
        );
        put(
            expected,
            "mtp.2.confidence_head.proj.weight".into(),
            Dtype::BF16,
            vec![1, hidden + ds.dspark_markov_rank as usize],
            TensorScope::Mtp,
        );
        for name in [
            "mtp.2.markov_head.embed.weight",
            "mtp.2.markov_head.head.weight",
        ] {
            put(
                expected,
                name.into(),
                Dtype::BF16,
                vec![vocab, ds.dspark_markov_rank as usize],
                TensorScope::Mtp,
            );
        }

        let vision_hidden = ds.vision_hidden as usize;
        let vision_i = ds.vision_intermediate as usize;
        let patch = ds.vision_patch as usize;
        let merged = (ds.vision_downsample_ratio as usize) * (ds.vision_downsample_ratio as usize);
        put(
            expected,
            "vision.patch_embed.proj.weight".into(),
            Dtype::BF16,
            vec![vision_hidden, VISION_CHANNELS * patch * patch],
            TensorScope::Vision,
        );
        put(
            expected,
            "vision.patch_embed.proj.bias".into(),
            Dtype::BF16,
            vec![vision_hidden],
            TensorScope::Vision,
        );
        put(
            expected,
            "vision.norm.weight".into(),
            Dtype::BF16,
            vec![vision_hidden],
            TensorScope::Vision,
        );
        for block in 0..ds.vision_layers {
            let prefix = format!("vision.blocks.{block}");
            for name in ["norm1", "norm2"] {
                put(
                    expected,
                    format!("{prefix}.{name}.weight"),
                    Dtype::BF16,
                    vec![vision_hidden],
                    TensorScope::Vision,
                );
            }
            put(
                expected,
                format!("{prefix}.attn.wqkv.weight"),
                Dtype::BF16,
                vec![3 * vision_hidden, vision_hidden],
                TensorScope::Vision,
            );
            put(
                expected,
                format!("{prefix}.attn.wqkv.bias"),
                Dtype::BF16,
                vec![3 * vision_hidden],
                TensorScope::Vision,
            );
            put(
                expected,
                format!("{prefix}.attn.wo.weight"),
                Dtype::BF16,
                vec![vision_hidden, vision_hidden],
                TensorScope::Vision,
            );
            put(
                expected,
                format!("{prefix}.attn.wo.bias"),
                Dtype::BF16,
                vec![vision_hidden],
                TensorScope::Vision,
            );
            put(
                expected,
                format!("{prefix}.mlp.w1.weight"),
                Dtype::BF16,
                vec![2 * vision_i, vision_hidden],
                TensorScope::Vision,
            );
            put(
                expected,
                format!("{prefix}.mlp.w2.weight"),
                Dtype::BF16,
                vec![vision_hidden, vision_i],
                TensorScope::Vision,
            );
        }
        put(
            expected,
            "aligner.w1.weight".into(),
            Dtype::BF16,
            vec![hidden, vision_hidden * merged],
            TensorScope::Vision,
        );
        put(
            expected,
            "aligner.w1.bias".into(),
            Dtype::BF16,
            vec![hidden],
            TensorScope::Vision,
        );
        put(
            expected,
            "aligner.w2.weight".into(),
            Dtype::BF16,
            vec![hidden, hidden],
            TensorScope::Vision,
        );
        put(
            expected,
            "aligner.w2.bias".into(),
            Dtype::BF16,
            vec![hidden],
            TensorScope::Vision,
        );
        Ok(())
    }

    pub(crate) fn glm5_next_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        use crate::model_spec::Mixer;
        let glm = spec
            .glm5_next
            .as_ref()
            .context("GLM-5.3 geometry missing")?;
        let hidden = spec.hidden as usize;
        let depth = spec.layers.len();
        let hc_width = (glm.hc_mult as usize)
            .checked_mul(hidden)
            .context("GLM HC input width overflow")?;
        let hc_coefficients = glm
            .hc_mult
            .checked_add(2)
            .and_then(|n| n.checked_mul(glm.hc_mult))
            .context("GLM HC coefficient width overflow")? as usize;
        for name in ["model.language_model.embed_tokens.weight", "lm_head.weight"] {
            put(
                expected,
                name.into(),
                Dtype::BF16,
                vec![spec.vocab as usize, hidden],
                TensorScope::Text,
            );
        }
        put(
            expected,
            "model.language_model.norm.weight".into(),
            Dtype::BF16,
            vec![hidden],
            TensorScope::Text,
        );
        for i in 0..depth + glm.nextn_layers as usize {
            let scope = if i < depth {
                TensorScope::Text
            } else {
                TensorScope::Mtp
            };
            let p = format!("model.language_model.layers.{i}");
            for name in ["input_layernorm", "post_attention_layernorm"] {
                put(
                    expected,
                    format!("{p}.{name}.weight"),
                    Dtype::BF16,
                    vec![hidden],
                    scope,
                );
            }
            if i < depth {
                for name in [GLM_HC_ATTN_BASE, GLM_HC_FFN_BASE] {
                    put(
                        expected,
                        format!("{p}.{name}"),
                        Dtype::F32,
                        vec![hc_coefficients],
                        scope,
                    );
                }
                for name in [GLM_HC_ATTN_SCALE, GLM_HC_FFN_SCALE] {
                    put(expected, format!("{p}.{name}"), Dtype::F32, vec![3], scope);
                }
                for name in [GLM_HC_ATTN_FN, GLM_HC_FFN_FN] {
                    put(
                        expected,
                        format!("{p}.{name}"),
                        Dtype::BF16,
                        vec![hc_coefficients, hc_width],
                        scope,
                    );
                }
            }
            if i < glm.dense_layers as usize {
                for (role, n, k) in [
                    ("gate_proj", spec.intermediate as usize, hidden),
                    ("up_proj", spec.intermediate as usize, hidden),
                    ("down_proj", hidden, spec.intermediate as usize),
                ] {
                    projection_scoped(
                        expected,
                        format!("{p}.mlp.{role}"),
                        n,
                        k,
                        spec.linear_format.fp8_layout(),
                        scope,
                    );
                }
            } else {
                Self::glm5_next_moe(spec, &p, expected, scope)?;
            }
            let sparse = i >= depth || spec.layers[i].mixer == Mixer::FullAttention;
            if sparse {
                Self::glm5_next_dsa(spec, &p, expected, scope)?;
            } else {
                Self::glm5_next_kda(spec, &p, expected, scope)?;
            }
            if i >= depth {
                for (name, shape) in [
                    ("eh_proj.weight", vec![hidden, 2 * hidden]),
                    ("enorm.weight", vec![hidden]),
                    ("hnorm.weight", vec![hidden]),
                    ("shared_head.norm.weight", vec![hidden]),
                ] {
                    put(expected, format!("{p}.{name}"), Dtype::BF16, shape, scope);
                }
            }
        }
        Ok(())
    }

    fn glm5_next_kda(
        spec: &crate::model_spec::ModelSpec,
        prefix: &str,
        expected: &mut BTreeMap<String, ExpectedTensor>,
        scope: TensorScope,
    ) -> Result<()> {
        let g = spec.gdn.as_ref().context("GLM-5.3 KDA geometry missing")?;
        let hidden = spec.hidden as usize;
        let width = g
            .value_heads
            .checked_mul(g.value_head_dim)
            .context("GLM KDA projection width overflow")? as usize;
        let heads = g.value_heads as usize;
        let low_rank = g.key_head_dim as usize;
        for (role, n, k) in [
            ("b_proj", heads, hidden),
            ("f_a_proj", low_rank, hidden),
            ("f_b_proj", width, low_rank),
            ("g_a_proj", low_rank, hidden),
            ("g_b_proj", width, low_rank),
            ("k_proj", width, hidden),
            ("q_proj", width, hidden),
            ("v_proj", width, hidden),
            ("o_proj", hidden, width),
        ] {
            put(
                expected,
                format!("{prefix}.self_attn.{role}.weight"),
                Dtype::BF16,
                vec![n, k],
                scope,
            );
        }
        for role in ["k_conv1d", "q_conv1d", "v_conv1d"] {
            put(
                expected,
                format!("{prefix}.self_attn.{role}.weight"),
                Dtype::BF16,
                vec![width, 1, g.conv_kernel as usize],
                scope,
            );
        }
        put(
            expected,
            format!("{prefix}.self_attn.o_norm.weight"),
            Dtype::BF16,
            vec![g.value_head_dim as usize],
            scope,
        );
        put(
            expected,
            format!("{prefix}.self_attn.A_log"),
            Dtype::F32,
            vec![heads],
            scope,
        );
        put(
            expected,
            format!("{prefix}.self_attn.dt_bias"),
            Dtype::F32,
            vec![width],
            scope,
        );
        Ok(())
    }

    fn glm5_next_dsa(
        spec: &crate::model_spec::ModelSpec,
        prefix: &str,
        expected: &mut BTreeMap<String, ExpectedTensor>,
        scope: TensorScope,
    ) -> Result<()> {
        let glm = spec
            .glm5_next
            .as_ref()
            .context("GLM-5.3 DSA geometry missing")?;
        let hidden = spec.hidden as usize;
        let q_lora = glm.q_lora_rank as usize;
        let kv_lora = glm.kv_lora_rank as usize;
        let index_dim = glm.index_head_dim as usize;
        let kv_width = glm
            .qk_nope_head_dim
            .checked_add(glm.v_head_dim)
            .and_then(|n| n.checked_mul(spec.q_heads))
            .context("GLM DSA expanded KV width overflow")? as usize;
        let output_width = spec
            .q_heads
            .checked_mul(glm.v_head_dim)
            .context("GLM DSA output width overflow")? as usize;
        for (suffix, shape) in [
            (
                "index_kpool_compress_ape",
                vec![glm.index_kpool as usize, index_dim],
            ),
            ("index_kpool_compress_gate", vec![index_dim, hidden]),
            ("k_norm.bias", vec![index_dim]),
            ("k_norm.weight", vec![index_dim]),
            (
                "weights_proj.weight",
                vec![glm.index_heads as usize, hidden],
            ),
            ("wk.weight", vec![index_dim, hidden]),
            (
                "wq_b.weight",
                vec![glm.index_heads as usize * index_dim, q_lora],
            ),
        ] {
            put(
                expected,
                format!("{prefix}.self_attn.indexer.{suffix}"),
                Dtype::BF16,
                shape,
                scope,
            );
        }
        for (name, width) in [("kv_a_layernorm", kv_lora), ("q_a_layernorm", q_lora)] {
            put(
                expected,
                format!("{prefix}.self_attn.{name}.weight"),
                Dtype::BF16,
                vec![width],
                scope,
            );
        }
        put(
            expected,
            format!("{prefix}.self_attn.kv_b_proj.weight"),
            Dtype::BF16,
            vec![kv_width, kv_lora],
            scope,
        );
        for (role, n, k) in [
            ("q_a_proj", q_lora, hidden),
            ("q_b_proj", spec.q_width as usize, q_lora),
            ("kv_a_proj_with_mqa", kv_lora, hidden),
            ("o_proj", hidden, output_width),
        ] {
            projection_scoped(
                expected,
                format!("{prefix}.self_attn.{role}"),
                n,
                k,
                spec.linear_format.fp8_layout(),
                scope,
            );
        }
        Ok(())
    }

    fn glm5_next_moe(
        spec: &crate::model_spec::ModelSpec,
        prefix: &str,
        expected: &mut BTreeMap<String, ExpectedTensor>,
        scope: TensorScope,
    ) -> Result<()> {
        let moe = spec.moe.context("GLM-5.3 MoE geometry missing")?;
        let hidden = spec.hidden as usize;
        put(
            expected,
            format!("{prefix}.mlp.gate.weight"),
            Dtype::BF16,
            vec![moe.experts as usize, hidden],
            scope,
        );
        put(
            expected,
            format!("{prefix}.mlp.gate.e_score_correction_bias"),
            Dtype::F32,
            vec![moe.experts as usize],
            scope,
        );
        for (role, n, k) in [
            ("gate_proj", moe.expert_intermediate as usize, hidden),
            ("up_proj", moe.expert_intermediate as usize, hidden),
            ("down_proj", hidden, moe.expert_intermediate as usize),
        ] {
            projection_scoped(
                expected,
                format!("{prefix}.mlp.shared_experts.{role}"),
                n,
                k,
                spec.linear_format.fp8_layout(),
                scope,
            );
            for expert in 0..moe.experts {
                projection_scoped(
                    expected,
                    format!("{prefix}.mlp.experts.{expert}.{role}"),
                    n,
                    k,
                    spec.linear_format.fp8_layout(),
                    scope,
                );
            }
        }
        Ok(())
    }

    /// Qwen3-VL and Qwen3.5 vision tower: patch embedding, learned positions, `depth` LayerNorm blocks, the final merger
    /// (LayerNorm per patch) and one deepstack merger per tap (LayerNorm over the merged row), all BF16.
    fn qwen_vision_entries(
        spec: &crate::model_spec::ModelSpec,
        architecture: crate::model_spec::Architecture,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let v = spec
            .vision
            .as_ref()
            .context("Qwen vision configuration missing")?;
        v.validate(architecture)?;
        let (hidden, mlp, output) = (
            v.hidden as usize,
            v.intermediate as usize,
            v.output as usize,
        );
        let merged = hidden * (v.merge * v.merge) as usize;
        let mut add = |name: String, shape: Vec<usize>| {
            put(expected, name, Dtype::BF16, shape, TensorScope::Vision)
        };
        add(
            "model.visual.patch_embed.proj.weight".into(),
            vec![
                hidden,
                v.channels as usize,
                v.temporal_patch as usize,
                v.patch as usize,
                v.patch as usize,
            ],
        );
        add("model.visual.patch_embed.proj.bias".into(), vec![hidden]);
        add(
            "model.visual.pos_embed.weight".into(),
            vec![(v.position_side * v.position_side) as usize, hidden],
        );
        for i in 0..v.depth {
            let p = format!("model.visual.blocks.{i}");
            for (name, shape) in [
                ("attn.qkv.weight", vec![3 * hidden, hidden]),
                ("attn.qkv.bias", vec![3 * hidden]),
                ("attn.proj.weight", vec![hidden, hidden]),
                ("attn.proj.bias", vec![hidden]),
                ("mlp.linear_fc1.weight", vec![mlp, hidden]),
                ("mlp.linear_fc1.bias", vec![mlp]),
                ("mlp.linear_fc2.weight", vec![hidden, mlp]),
                ("mlp.linear_fc2.bias", vec![hidden]),
                ("norm1.weight", vec![hidden]),
                ("norm1.bias", vec![hidden]),
                ("norm2.weight", vec![hidden]),
                ("norm2.bias", vec![hidden]),
            ] {
                add(format!("{p}.{name}"), shape);
            }
        }
        let mergers = std::iter::once(("model.visual.merger".to_owned(), hidden)).chain(
            (0..v.deepstack.len())
                .map(|k| (format!("model.visual.deepstack_merger_list.{k}"), merged)),
        );
        for (p, norm) in mergers {
            add(format!("{p}.norm.weight"), vec![norm]);
            add(format!("{p}.norm.bias"), vec![norm]);
            add(format!("{p}.linear_fc1.weight"), vec![merged, merged]);
            add(format!("{p}.linear_fc1.bias"), vec![merged]);
            add(format!("{p}.linear_fc2.weight"), vec![output, merged]);
            add(format!("{p}.linear_fc2.bias"), vec![output]);
        }
        Ok(())
    }

    /// The tensors a Q38-family checkpoint of `spec` publishes, as `manifest` expects them: text,
    /// vision when `spec.vision` is set, and MTP.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn qwen35_expected(
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<BTreeMap<String, ExpectedTensor>> {
        let mut expected = BTreeMap::new();
        Self::text_entries(spec, &mut expected)?;
        if spec.vision.is_some() {
            Self::qwen_vision_entries(
                spec,
                crate::model_spec::Architecture::Qwen35Text,
                &mut expected,
            )?;
        }
        Self::qwen35_mtp_entries(spec, &mut expected);
        Ok(expected)
    }

    /// Qwen3.5 MTP decoder: `mtp_layers` full-attention dense layers in the text layers' linear format, the
    /// `[hidden, 2 * hidden]` BF16 fusion projection and three BF16 RMSNorms; none when `mtp_layers` is 0.
    fn qwen35_mtp_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) {
        if spec.mtp_layers == 0 {
            return;
        }
        let hidden = spec.hidden as usize;
        let head_dim = spec.head_dim as usize;
        let q_width = spec.q_width as usize;
        let kv_width = spec.kv_heads as usize * head_dim;
        let intermediate = spec.intermediate as usize;
        let fp8 = spec.linear_format.fp8_layout();
        let dense_fp8 = fp8.filter(|layout| layout.block_scale().is_some());
        let mut norm = |name: String, width: usize| {
            put(expected, name, Dtype::BF16, vec![width], TensorScope::Mtp)
        };
        for name in ["norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"] {
            norm(format!("mtp.{name}.weight"), hidden);
        }
        for i in 0..spec.mtp_layers {
            let p = format!("mtp.layers.{i}");
            for name in ["input_layernorm", "post_attention_layernorm"] {
                norm(format!("{p}.{name}.weight"), hidden);
            }
            for name in ["q_norm", "k_norm"] {
                norm(format!("{p}.self_attn.{name}.weight"), head_dim);
            }
        }
        put(
            expected,
            "mtp.fc.weight".into(),
            Dtype::BF16,
            vec![hidden, 2 * hidden],
            TensorScope::Mtp,
        );
        for i in 0..spec.mtp_layers {
            let p = format!("mtp.layers.{i}");
            for (role, n, k, layout) in [
                ("self_attn.q_proj", 2 * q_width, hidden, fp8),
                ("self_attn.k_proj", kv_width, hidden, fp8),
                ("self_attn.v_proj", kv_width, hidden, fp8),
                ("self_attn.o_proj", hidden, q_width, fp8),
                ("mlp.gate_proj", intermediate, hidden, dense_fp8),
                ("mlp.up_proj", intermediate, hidden, dense_fp8),
                ("mlp.down_proj", hidden, intermediate, dense_fp8),
            ] {
                projection_scoped(
                    expected,
                    format!("{p}.{role}"),
                    n,
                    k,
                    layout,
                    TensorScope::Mtp,
                );
            }
        }
    }

    fn minicpm_vision_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let vision = spec
            .vision
            .as_ref()
            .context("MiniCPM vision configuration missing")?;
        vision.validate(crate::model_spec::Architecture::MiniCpmV47)?;
        let vh = vision.hidden as usize;
        let vi = vision.intermediate as usize;
        let patch = vision.patch as usize;
        // MiniCPMV4_7ViTWindowAttentionMerger windows are 2x2; the DownsampleMLP stacks two 2x2 merges.
        let window_hidden = vh * 4;
        let window_intermediate = vi * 4;
        let merged = vh * 4;
        put(
            expected,
            "model.vision_tower.embeddings.patch_embedding.weight".into(),
            Dtype::BF16,
            vec![vh, vision.channels as usize, patch, patch],
            TensorScope::Vision,
        );
        put(
            expected,
            "model.vision_tower.embeddings.patch_embedding.bias".into(),
            Dtype::BF16,
            vec![vh],
            TensorScope::Vision,
        );
        put(
            expected,
            "model.vision_tower.embeddings.position_embedding.weight".into(),
            Dtype::BF16,
            vec![(vision.position_side as usize).pow(2), vh],
            TensorScope::Vision,
        );
        for name in ["post_layernorm.weight", "post_layernorm.bias"] {
            put(
                expected,
                format!("model.vision_tower.{name}"),
                Dtype::BF16,
                vec![vh],
                TensorScope::Vision,
            );
        }
        for i in 0..vision.depth as usize {
            let p = format!("model.vision_tower.encoder.layers.{i}");
            for name in ["layer_norm1", "layer_norm2"] {
                for suffix in ["weight", "bias"] {
                    put(
                        expected,
                        format!("{p}.{name}.{suffix}"),
                        Dtype::BF16,
                        vec![vh],
                        TensorScope::Vision,
                    );
                }
            }
            for (name, shape) in [
                ("mlp.fc1.weight", vec![vi, vh]),
                ("mlp.fc1.bias", vec![vi]),
                ("mlp.fc2.weight", vec![vh, vi]),
                ("mlp.fc2.bias", vec![vh]),
            ] {
                put(
                    expected,
                    format!("{p}.{name}"),
                    Dtype::BF16,
                    shape,
                    TensorScope::Vision,
                );
            }
            for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                for (suffix, shape) in [("weight", vec![vh, vh]), ("bias", vec![vh])] {
                    put(
                        expected,
                        format!("{p}.self_attn.{name}.{suffix}"),
                        Dtype::BF16,
                        shape,
                        TensorScope::Vision,
                    );
                }
            }
        }
        let p = "model.vision_tower.vit_merger";
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            for (suffix, shape) in [("weight", vec![vh, vh]), ("bias", vec![vh])] {
                put(
                    expected,
                    format!("{p}.self_attn.{name}.{suffix}"),
                    Dtype::BF16,
                    shape,
                    TensorScope::Vision,
                );
            }
        }
        for (name, width) in [("layer_norm1", vh), ("pre_norm", window_hidden)] {
            for suffix in ["weight", "bias"] {
                put(
                    expected,
                    format!("{p}.{name}.{suffix}"),
                    Dtype::BF16,
                    vec![width],
                    TensorScope::Vision,
                );
            }
        }
        put(
            expected,
            format!("{p}.linear_1.weight"),
            Dtype::BF16,
            vec![window_intermediate, window_hidden],
            TensorScope::Vision,
        );
        put(
            expected,
            format!("{p}.linear_1.bias"),
            Dtype::BF16,
            vec![window_intermediate],
            TensorScope::Vision,
        );
        put(
            expected,
            format!("{p}.linear_2.weight"),
            Dtype::BF16,
            vec![vh, window_intermediate],
            TensorScope::Vision,
        );
        put(
            expected,
            format!("{p}.linear_2.bias"),
            Dtype::BF16,
            vec![vh],
            TensorScope::Vision,
        );
        let p = "model.merger.mlp.0";
        for suffix in ["weight", "bias"] {
            put(
                expected,
                format!("{p}.pre_norm.{suffix}"),
                Dtype::BF16,
                vec![merged],
                TensorScope::Vision,
            );
        }
        for (name, n, k) in [
            ("linear_1.weight", merged, merged),
            ("linear_2.weight", vision.output as usize, merged),
        ] {
            put(
                expected,
                format!("{p}.{name}"),
                Dtype::BF16,
                vec![n, k],
                TensorScope::Vision,
            );
        }
        for (name, width) in [
            ("linear_1.bias", merged),
            ("linear_2.bias", vision.output as usize),
        ] {
            put(
                expected,
                format!("{p}.{name}"),
                Dtype::BF16,
                vec![width],
                TensorScope::Vision,
            );
        }
        Ok(())
    }

    pub(crate) fn assemble_manifest(
        &self,
        label: &str,
        mut expected: BTreeMap<String, ExpectedTensor>,
        policy: LoadPolicy,
        expected_bytes: usize,
        scale_suffix: Option<&str>,
    ) -> Result<TensorManifest> {
        if expected.len() != self.index.weight_map.len() {
            let missing: Vec<_> = expected
                .keys()
                .filter(|name| !self.index.weight_map.contains_key(*name))
                .take(3)
                .collect();
            let unexpected: Vec<_> = self
                .index
                .weight_map
                .keys()
                .filter(|name| !expected.contains_key(*name))
                .take(3)
                .collect();
            bail!(
                "{label} tensor count mismatch: expected={} actual={} missing={missing:?} unexpected={unexpected:?}",
                expected.len(),
                self.index.weight_map.len()
            );
        }
        let views = self.views()?;
        let mut entries = BTreeMap::new();
        let mut resident_bytes = 0usize;
        let mut expected_bytes = expected_bytes;
        for (name, shard) in &self.index.weight_map {
            let (dtype, shape, scope) = expected
                .remove(name)
                .with_context(|| format!("unknown {label} tensor {name}"))?;
            let load = policy.selects_tensor(scope, name);
            let t = opened_shard(&views, shard, name)?.tensor(name)?;
            let gdn_f32_override = label == "Q38"
                && dtype == Dtype::BF16
                && t.dtype() == Dtype::F32
                && (name.ends_with(".linear_attn.A_log")
                    || name.ends_with(".linear_attn.norm.weight"));
            ensure!(
                (t.dtype() == dtype || gdn_f32_override) && t.shape() == shape,
                "{label} dtype/shape mismatch: {name}"
            );
            let dtype = t.dtype();
            if load && gdn_f32_override {
                expected_bytes = expected_bytes
                    .checked_add(t.data().len() / 2)
                    .context("expected size overflow")?;
            }
            if load {
                resident_bytes = resident_bytes
                    .checked_add(t.data().len())
                    .context("resident size overflow")?;
            }
            let map = opened_shard(&self.maps, shard, name)?;
            let data_start = 8u64
                .checked_add(u64::from_le_bytes(map[..8].try_into()?))
                .context("data start overflow")?;
            let file_offset = (t.data().as_ptr() as usize)
                .checked_sub(map.as_ptr() as usize)
                .context("tensor outside mapping")? as u64;
            let start = file_offset
                .checked_sub(data_start)
                .context("tensor overlaps header")?;
            let end = start
                .checked_add(t.data().len() as u64)
                .context("tensor offset overflow")?;
            let (layer, role) = split_layer_role(name)?;
            let scale_name = if dtype == Dtype::F8_E4M3 {
                if scale_suffix.is_none() && name.ends_with(".weight_scale") {
                    None
                } else {
                    Some(format!(
                        "{}.{}",
                        name.strip_suffix(".weight")
                            .context("invalid FP8 tensor suffix")?,
                        scale_suffix.context("FP8 tensor without scale layout")?
                    ))
                }
            } else if dtype == Dtype::U8 {
                let stem = name
                    .strip_suffix(".weight")
                    .context("invalid NVFP4 tensor suffix")?;
                Some(format!("{stem}.weight_scale"))
            } else {
                None
            };
            entries.insert(
                name.clone(),
                TensorEntry {
                    dtype,
                    shape,
                    shard: shard.clone(),
                    bytes: t.data().len(),
                    load,
                    data_start,
                    data_offsets: [start, end],
                    scope,
                    layer,
                    role,
                    scale_name,
                    quant: None,
                    swap_halves: false,
                },
            );
        }
        ensure!(
            expected.is_empty() && resident_bytes == expected_bytes,
            "{label} manifest incomplete"
        );
        Ok(TensorManifest {
            entries,
            resident_bytes,
        })
    }
}

impl MappedCheckpoint {
    /// MiniMax-H3 transformer: F32 patch, time-embedding and output projections, BF16 elsewhere. The per-block AdaLN
    /// projections are Dormant: read once at setup into the modulation table, never part of the per-step layer set.
    pub fn minimax_h3_manifest(&self, spec: &crate::minimax_h3::H3Spec) -> Result<TensorManifest> {
        let label = if spec.is_hyperflow()? {
            "HyperFlow"
        } else {
            "MiniMax-H3"
        };
        let expected = minimax_h3_expected(spec)?;
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        self.assemble_manifest(label, expected, LoadPolicy::TextOnly, planned, None)
    }

    /// MAGI-2-preview transformer: F32 adapters, norms, mHC, sinks and routers, BF16 projections and experts.
    /// The raw router `expert_bias` is Dormant: the publisher's load replaces it with `expert_bias_ema`.
    pub fn magi2_preview_manifest(&self, spec: &crate::magi2::Magi2Spec) -> Result<TensorManifest> {
        let expected = magi2_preview_expected(spec)?;
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        self.assemble_manifest(
            "MAGI-2-preview",
            expected,
            LoadPolicy::TextOnly,
            planned,
            None,
        )
    }

    /// MiniMax-H3-Image transformer: F32 patch, time-embedding and per-step heads, BF16 elsewhere. Per-block AdaLN
    /// projections are Dormant.
    pub fn minimax_h3_image_manifest(
        &self,
        spec: &crate::minimax_h3::ImageSpec,
    ) -> Result<TensorManifest> {
        let expected = minimax_h3_image_expected(spec)?;
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        self.assemble_manifest(
            "MiniMax-H3-Image",
            expected,
            LoadPolicy::TextOnly,
            planned,
            None,
        )
    }

    /// MiniMax-H3 transformer weights from one community GGUF file. The expected set is `minimax_h3_expected`;
    /// every GGUF tensor is matched by name, checked against the official shape and stored type, and mapped to its
    /// official entry. `rope.inv_freq` has no official counterpart and is ignored; any other unknown tensor is an
    /// error, as is any expected tensor the GGUF does not produce.
    pub fn minimax_h3_gguf_manifest(
        spec: &crate::minimax_h3::H3Spec,
        gguf: &crate::gguf::GgufFile,
    ) -> Result<TensorManifest> {
        ensure!(
            !spec.is_hyperflow()?,
            "HyperFlow linears are not a GGUF Q4_0 map"
        );
        let expected = minimax_h3_expected(spec)?;
        let shard = gguf
            .path()
            .file_name()
            .and_then(|name| name.to_str())
            .context("GGUF path has no file name")?
            .to_owned();
        let mut entries = BTreeMap::new();
        let mut resident_bytes = 0usize;
        for tensor in gguf.tensors() {
            let (block_len, block_bytes) = ggml_block(tensor.ggml_type)?;
            let dims = &tensor.dims;
            let count = dims.iter().product::<u64>();
            let official: Vec<u64> = match gguf.orig_shape(&tensor.name) {
                Some(shape) => shape.iter().map(|&v| u64::from(v)).collect(),
                None => dims.iter().rev().copied().collect(),
            };
            ensure!(
                official.iter().product::<u64>() == count,
                "GGUF tensor {} official shape {official:?} does not cover {count} elements",
                tensor.name
            );
            let input = *official.last().context("GGUF official shape is empty")?;
            ensure!(
                input % block_len == 0,
                "GGUF tensor {} has input {input}, not a multiple of the {}-element {:?} block",
                tensor.name,
                block_len,
                tensor.ggml_type
            );
            let full_bytes = count / block_len * block_bytes;
            ensure!(
                full_bytes == tensor.nbytes as u64,
                "GGUF tensor {} stores {} B, its {count} elements require {full_bytes} B",
                tensor.name,
                tensor.nbytes
            );
            let base = gguf
                .data_start()
                .checked_add(tensor.offset)
                .context("GGUF tensor offset overflow")?;
            for map in map_gguf_tensor(spec, &tensor.name)? {
                let (dtype, shape, scope) = expected.get(&map.official).with_context(|| {
                    format!(
                        "GGUF tensor {} maps to unknown official tensor {}",
                        tensor.name, map.official
                    )
                })?;
                let (data_start, nbytes) = match map.range {
                    Some((start, end)) => {
                        ensure!(
                            official.len() == 2
                                && official[1] == shape[1] as u64
                                && official[0] == 3 * shape[0] as u64
                                && end <= official[0]
                                && start < end
                                && end - start == shape[0] as u64,
                            "GGUF tensor {} fused range {start}..{end} does not match official {} shape {shape:?}",
                            tensor.name,
                            map.official
                        );
                        let row_blocks = input / block_len;
                        let offset = start
                            .checked_mul(row_blocks)
                            .and_then(|n| n.checked_mul(block_bytes))
                            .context("GGUF tensor offset overflow")?;
                        let nbytes = (end - start)
                            .checked_mul(row_blocks)
                            .and_then(|n| n.checked_mul(block_bytes))
                            .context("GGUF tensor size overflow")?;
                        (
                            base.checked_add(offset)
                                .context("GGUF tensor offset overflow")?,
                            nbytes,
                        )
                    }
                    None => {
                        let matches = official.len() == shape.len()
                            && official
                                .iter()
                                .zip(shape)
                                .all(|(got, want)| *got == *want as u64);
                        ensure!(
                            matches,
                            "GGUF tensor {} official shape {official:?} does not match {} shape {shape:?}",
                            tensor.name,
                            map.official
                        );
                        (base, tensor.nbytes as u64)
                    }
                };
                ensure!(
                    !entries.contains_key(&map.official),
                    "GGUF tensor {} maps to already-produced official tensor {}",
                    tensor.name,
                    map.official
                );
                ensure!(
                    !map.swap_halves || tensor.ggml_type == crate::gguf::GgmlType::Q4_0,
                    "GGUF tensor {} stores the fused fc1 as {:?}, which has no half-swap path",
                    tensor.name,
                    tensor.ggml_type
                );
                let pass_through = match tensor.ggml_type {
                    crate::gguf::GgmlType::F32 => Some(Dtype::F32),
                    crate::gguf::GgmlType::Bf16 => Some(Dtype::BF16),
                    _ => None,
                };
                if let Some(stored) = pass_through {
                    ensure!(
                        stored == *dtype,
                        "GGUF tensor {} stores {:?} bytes for the {:?} tensor {}",
                        tensor.name,
                        tensor.ggml_type,
                        dtype,
                        map.official
                    );
                }
                let (layer, role) = split_layer_role(&map.official)?;
                let load = LoadPolicy::TextOnly.selects_tensor(*scope, &map.official);
                let nbytes = usize::try_from(nbytes)?;
                if load {
                    resident_bytes = resident_bytes
                        .checked_add(nbytes)
                        .context("resident size overflow")?;
                }
                entries.insert(
                    map.official.clone(),
                    TensorEntry {
                        dtype: *dtype,
                        shape: shape.clone(),
                        shard: shard.clone(),
                        bytes: nbytes,
                        load,
                        data_start,
                        data_offsets: [0, nbytes as u64],
                        scope: *scope,
                        layer,
                        role,
                        scale_name: None,
                        quant: Some(tensor.ggml_type),
                        swap_halves: map.swap_halves,
                    },
                );
            }
        }
        ensure!(
            entries.len() == expected.len(),
            "MiniMax-H3 GGUF manifest incomplete: expected {} official tensors, produced {}",
            expected.len(),
            entries.len()
        );
        Ok(TensorManifest {
            entries,
            resident_bytes,
        })
    }

    /// MiniMax-H3 video VAE (published F32): every tensor's name and shape from `vae/config.json`. The decoder side
    /// (post_quant_conv and the ViT decoder) is Text scope, the keyframe encoder side (encoder and quant_conv) Vision
    /// scope; both load.
    pub fn minimax_h3_vae_manifest(
        &self,
        vae: &crate::minimax_h3::VaeSpec,
    ) -> Result<TensorManifest> {
        self.minimax_h3_vae_parts(vae, false)
    }

    /// Published F32 image VAE: a spatial post-quant convolution and one-frame decoder patches.
    pub fn minimax_h3_image_vae_manifest(
        &self,
        vae: &crate::minimax_h3::ImageVaeSpec,
    ) -> Result<TensorManifest> {
        self.minimax_h3_vae_parts(&vae.single_frame(), true)
    }

    fn minimax_h3_vae_parts(
        &self,
        vae: &crate::minimax_h3::VaeSpec,
        image: bool,
    ) -> Result<TensorManifest> {
        let mut expected = BTreeMap::new();
        let mut entry = |name: String, shape: Vec<usize>, scope: TensorScope| {
            put(&mut expected, name, Dtype::F32, shape, scope)
        };
        let (latent, dim) = (vae.latent_channels, vae.dim);
        let decoder = TensorScope::Text;
        for (name, shape) in [
            (
                "post_quant_conv.weight",
                if image {
                    vec![latent, latent, 1, 1]
                } else {
                    vec![latent, latent, 1, 1, 1]
                },
            ),
            ("post_quant_conv.bias", vec![latent]),
            ("decoder.proj_in.weight", vec![dim, latent]),
            ("decoder.proj_in.bias", vec![dim]),
            ("decoder.register_tokens", vec![1, vae.registers, dim]),
            ("decoder.norm_out.weight", vec![dim]),
            ("decoder.norm_out.bias", vec![dim]),
            ("decoder.proj_out.weight", vec![vae.patch_width(), dim]),
            ("decoder.proj_out.bias", vec![vae.patch_width()]),
        ] {
            entry(name.to_owned(), shape, decoder);
        }
        for layer in 0..vae.layers {
            let block = format!("decoder.transformer_blocks.{layer}");
            for (name, shape) in [
                ("attn.to_q.weight", vec![dim, dim]),
                ("attn.to_k.weight", vec![dim, dim]),
                ("attn.to_v.weight", vec![dim, dim]),
                ("attn.to_out.0.weight", vec![dim, dim]),
                ("ff.net.0.proj.weight", vec![2 * vae.ffn, dim]),
                ("ff.net.2.weight", vec![dim, vae.ffn]),
                ("attn.to_q.bias", vec![dim]),
                ("attn.to_k.bias", vec![dim]),
                ("attn.to_v.bias", vec![dim]),
                ("attn.to_out.0.bias", vec![dim]),
                ("ff.net.0.proj.bias", vec![2 * vae.ffn]),
                ("ff.net.2.bias", vec![dim]),
                ("norm1.weight", vec![dim]),
                ("norm2.weight", vec![dim]),
                ("scale1", vec![dim]),
                ("scale2", vec![dim]),
            ] {
                entry(format!("{block}.{name}"), shape, decoder);
            }
        }
        let encoder = TensorScope::Vision;
        let conv = |out: usize, input: usize, k: usize| vec![out, input, k, k, k];
        let first = *vae
            .block_out_channels
            .first()
            .context("empty VAE encoder")?;
        let last = *vae.block_out_channels.last().context("empty VAE encoder")?;
        entry(
            "encoder.conv_in.weight".into(),
            conv(first, vae.in_channels, 3),
            encoder,
        );
        entry("encoder.conv_in.bias".into(), vec![first], encoder);
        let mut input = first;
        for (i, &out) in vae.block_out_channels.iter().enumerate() {
            for j in 0..vae.layers_per_block {
                let resnet = format!("encoder.down_blocks.{i}.resnets.{j}");
                let channels = if j == 0 { input } else { out };
                for (name, shape) in [
                    ("norm1.weight", vec![channels]),
                    ("norm1.bias", vec![channels]),
                    ("conv1.weight", conv(out, channels, 3)),
                    ("conv1.bias", vec![out]),
                    ("norm2.weight", vec![out]),
                    ("norm2.bias", vec![out]),
                    ("conv2.weight", conv(out, out, 3)),
                    ("conv2.bias", vec![out]),
                ] {
                    entry(format!("{resnet}.{name}"), shape, encoder);
                }
                if channels != out {
                    entry(
                        format!("{resnet}.conv_shortcut.weight"),
                        conv(out, channels, 1),
                        encoder,
                    );
                    entry(format!("{resnet}.conv_shortcut.bias"), vec![out], encoder);
                }
            }
            if vae.spatial_factors[i] * vae.temporal_factors[i] > 1 {
                let down = format!("encoder.down_blocks.{i}.downsamplers.0.conv");
                entry(format!("{down}.weight"), conv(out, out, 3), encoder);
                entry(format!("{down}.bias"), vec![out], encoder);
            }
            input = out;
        }
        entry("encoder.norm_out.weight".into(), vec![last], encoder);
        entry("encoder.norm_out.bias".into(), vec![last], encoder);
        entry(
            "encoder.conv_out.weight".into(),
            conv(2 * latent, last, 3),
            encoder,
        );
        entry("encoder.conv_out.bias".into(), vec![2 * latent], encoder);
        entry(
            "quant_conv.weight".into(),
            conv(2 * latent, 2 * latent, 1),
            encoder,
        );
        entry("quant_conv.bias".into(), vec![2 * latent], encoder);
        let planned = planned_bytes(&expected, LoadPolicy::TextWithVision)?;
        self.assemble_manifest(
            if image {
                "MiniMax-H3-Image VAE"
            } else {
                "MiniMax-H3 video VAE"
            },
            expected,
            LoadPolicy::TextWithVision,
            planned,
            None,
        )
    }

    /// MiniMax-H3 audio VAE (published F32): every tensor's name and shape from `audio_vae/config.json`. The decoder
    /// side (dec_in_proj and the BigVGAN decoder) is Audio scope and loads; the DAC encoder, pre_block, mean_proj and
    /// logs_proj are Dormant.
    pub fn minimax_h3_audio_vae_manifest(
        &self,
        a: &crate::minimax_h3::AudioVaeSpec,
    ) -> Result<TensorManifest> {
        type Entry<'a> = dyn FnMut(String, Vec<usize>, TensorScope) + 'a;
        /// A weight-normed convolution: `weight_g [dim0, 1, 1]`, `weight_v [dim0, dim1, k]`, optional `bias [width]`.
        fn normed(
            e: &mut Entry<'_>,
            base: &str,
            v: [usize; 3],
            bias: Option<usize>,
            scope: TensorScope,
        ) {
            e(format!("{base}.weight_g"), vec![v[0], 1, 1], scope);
            e(format!("{base}.weight_v"), v.to_vec(), scope);
            if let Some(width) = bias {
                e(format!("{base}.bias"), vec![width], scope);
            }
        }
        let mut expected = BTreeMap::new();
        let e: &mut Entry<'_> = &mut |name: String, shape: Vec<usize>, scope: TensorScope| {
            put(&mut expected, name, Dtype::F32, shape, scope)
        };
        let (encoder, decoder) = (TensorScope::Dormant, TensorScope::Audio);
        let snake = |e: &mut Entry<'_>, base: String, dim: usize| {
            e(format!("{base}.alpha"), vec![1, dim, 1], encoder)
        };
        normed(
            e,
            "encoder.block.0",
            [a.encoder_dim, 1, 7],
            Some(a.encoder_dim),
            encoder,
        );
        let mut dim = a.encoder_dim;
        for (i, &stride) in a.encoder_rates.iter().enumerate() {
            let block = format!("encoder.block.{}", i + 1);
            for unit in 0..3 {
                let base = format!("{block}.block.{unit}.block");
                snake(e, format!("{base}.0"), dim);
                normed(e, &format!("{base}.1"), [dim, dim, 7], Some(dim), encoder);
                snake(e, format!("{base}.2"), dim);
                normed(e, &format!("{base}.3"), [dim, dim, 1], Some(dim), encoder);
            }
            snake(e, format!("{block}.block.3"), dim);
            normed(
                e,
                &format!("{block}.block.4"),
                [2 * dim, dim, 2 * stride],
                Some(2 * dim),
                encoder,
            );
            dim *= 2;
        }
        let tail = a.encoder_rates.len() + 1;
        snake(e, format!("encoder.block.{tail}"), dim);
        normed(
            e,
            &format!("encoder.block.{}", tail + 1),
            [a.latent_dim, dim, 3],
            Some(a.latent_dim),
            encoder,
        );
        let (latent, lc) = (a.latent_dim, a.latent_channels);
        for (name, shape) in [
            ("pre_block.norm1.weight", vec![latent]),
            ("pre_block.norm1.bias", vec![latent]),
            ("pre_block.norm3.weight", vec![latent]),
            ("pre_block.norm3.bias", vec![latent]),
            ("pre_block.norm2.weight", vec![lc]),
            ("pre_block.norm2.bias", vec![lc]),
            ("pre_block.attn.qkv.weight", vec![3 * latent, latent]),
            ("pre_block.attn.q_bias", vec![latent]),
            ("pre_block.attn.v_bias", vec![latent]),
            ("pre_block.attn.zero_k_bias", vec![latent]),
            ("pre_block.attn.proj.weight", vec![lc, lc]),
            ("pre_block.attn.proj.bias", vec![lc]),
            ("pre_block.proj.weight", vec![lc, latent]),
            ("pre_block.proj.bias", vec![lc]),
            ("pre_block.mlp.norm.weight", vec![lc]),
            ("pre_block.mlp.norm.bias", vec![lc]),
            ("pre_block.mlp.w0.weight", vec![2 * lc, lc]),
            ("pre_block.mlp.w0.bias", vec![2 * lc]),
            ("pre_block.mlp.w1.weight", vec![2 * lc, lc]),
            ("pre_block.mlp.w1.bias", vec![2 * lc]),
            ("pre_block.mlp.w2.weight", vec![lc, 2 * lc]),
            ("pre_block.mlp.w2.bias", vec![lc]),
            ("mean_proj.weight", vec![lc, lc, 1]),
            ("mean_proj.bias", vec![lc]),
            ("logs_proj.weight", vec![lc, lc, 1]),
            ("logs_proj.bias", vec![lc]),
        ] {
            e(name.to_owned(), shape, encoder);
        }
        e("dec_in_proj.weight".into(), vec![latent, lc, 1], decoder);
        e("dec_in_proj.bias".into(), vec![latent], decoder);
        normed(
            e,
            "decoder.conv_pre",
            [a.decoder_dim, latent, 7],
            Some(a.decoder_dim),
            decoder,
        );
        let activation = |e: &mut Entry<'_>, base: String, channels: usize| {
            let taps = vec![1, 1, crate::minimax_h3::AUDIO_RESAMPLE_TAPS];
            e(format!("{base}.act.alpha"), vec![channels], decoder);
            e(format!("{base}.act.beta"), vec![channels], decoder);
            e(format!("{base}.upsample.filter"), taps.clone(), decoder);
            e(format!("{base}.downsample.lowpass.filter"), taps, decoder);
        };
        let blocks = a.resblock_kernels.len();
        let mut channels = a.decoder_dim;
        for (i, &kernel) in a.decoder_kernels.iter().enumerate() {
            let half = channels / 2;
            normed(
                e,
                &format!("decoder.ups.{i}.0"),
                [channels, half, kernel],
                Some(half),
                decoder,
            );
            channels = half;
            for (j, (&k, dilations)) in a
                .resblock_kernels
                .iter()
                .zip(&a.resblock_dilations)
                .enumerate()
            {
                let block = format!("decoder.resblocks.{}", i * blocks + j);
                for m in 0..dilations.len() {
                    for convs in ["convs1", "convs2"] {
                        normed(
                            e,
                            &format!("{block}.{convs}.{m}"),
                            [channels, channels, k],
                            Some(channels),
                            decoder,
                        );
                    }
                }
                for m in 0..2 * dilations.len() {
                    activation(e, format!("{block}.activations.{m}"), channels);
                }
            }
        }
        activation(e, "decoder.activation_post".into(), channels);
        normed(e, "decoder.conv_post", [1, channels, 7], None, decoder);
        let planned = planned_bytes(&expected, LoadPolicy::AudioOnly)?;
        self.assemble_manifest(
            "MiniMax-H3 audio VAE",
            expected,
            LoadPolicy::AudioOnly,
            planned,
            None,
        )
    }

    /// MiniMax-H3 Qwen3-VL conditioner: decoder layers `0..layers` load; the embedding table (read by row), the later
    /// layers, the final norm and the LM head are Dormant; the vision tower is Vision scope.
    pub fn minimax_h3_conditioner_manifest(
        &self,
        spec: &crate::model_spec::ModelSpec,
        layers: usize,
    ) -> Result<TensorManifest> {
        ensure!(
            spec.architecture == crate::model_spec::Architecture::Qwen3Vl
                && layers <= spec.layers.len(),
            "conditioner manifest needs Qwen3-VL with at least {layers} decoder layers"
        );
        let mut expected = BTreeMap::new();
        Self::text_entries(spec, &mut expected)?;
        Self::qwen_vision_entries(
            spec,
            crate::model_spec::Architecture::Qwen3Vl,
            &mut expected,
        )?;
        for (name, (_, _, scope)) in expected.iter_mut() {
            let layer = name
                .strip_prefix("model.language_model.layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|index| index.parse::<usize>().ok());
            if *scope == TensorScope::Text && layer.is_none_or(|layer| layer >= layers) {
                *scope = TensorScope::Dormant;
            }
        }
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        self.assemble_manifest(
            "MiniMax-H3 conditioner",
            expected,
            LoadPolicy::TextOnly,
            planned,
            None,
        )
    }

    /// Validates the full Qwen3-VL conditioner index key set while inspecting only opened shards covering
    /// `embed_tokens` and decoder layers `0..layers` (permitting dormant/vision-only shards to remain unopened).
    pub fn minimax_h3_conditioner_text_manifest(
        &self,
        spec: &crate::model_spec::ModelSpec,
        layers: usize,
    ) -> Result<TensorManifest> {
        ensure!(
            spec.architecture == crate::model_spec::Architecture::Qwen3Vl
                && layers <= spec.layers.len(),
            "conditioner manifest needs Qwen3-VL with at least {layers} decoder layers"
        );
        let mut expected = BTreeMap::new();
        Self::text_entries(spec, &mut expected)?;
        Self::qwen_vision_entries(
            spec,
            crate::model_spec::Architecture::Qwen3Vl,
            &mut expected,
        )?;
        for (name, (_, _, scope)) in expected.iter_mut() {
            let layer = name
                .strip_prefix("model.language_model.layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|index| index.parse::<usize>().ok());
            if *scope == TensorScope::Text && layer.is_none_or(|layer| layer >= layers) {
                *scope = TensorScope::Dormant;
            }
        }
        if expected.len() != self.index.weight_map.len() {
            let missing: Vec<_> = expected
                .keys()
                .filter(|name| !self.index.weight_map.contains_key(*name))
                .take(3)
                .collect();
            let unexpected: Vec<_> = self
                .index
                .weight_map
                .keys()
                .filter(|name| !expected.contains_key(*name))
                .take(3)
                .collect();
            bail!(
                "MiniMax-H3 conditioner tensor count mismatch: expected={} actual={} missing={missing:?} unexpected={unexpected:?}",
                expected.len(),
                self.index.weight_map.len()
            );
        }
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        let views = self.views()?;
        let mut entries = BTreeMap::new();
        let mut resident_bytes = 0usize;
        for (name, shard) in &self.index.weight_map {
            let (dtype, shape, scope) = expected
                .remove(name)
                .with_context(|| format!("unknown MiniMax-H3 conditioner tensor {name}"))?;
            let load = LoadPolicy::TextOnly.selects_tensor(scope, name);
            let required = load || name == "model.language_model.embed_tokens.weight";
            let Some(view) = views.get(shard) else {
                ensure!(
                    !required,
                    "required MiniMax-H3 conditioner tensor {name} resides in unopened shard {shard}"
                );
                continue;
            };
            let t = view.tensor(name)?;
            ensure!(
                t.dtype() == dtype && t.shape() == shape,
                "MiniMax-H3 conditioner dtype/shape mismatch: {name}"
            );
            if load {
                resident_bytes = resident_bytes
                    .checked_add(t.data().len())
                    .context("resident size overflow")?;
            }
            let map = &self.maps[shard];
            let data_start = 8u64
                .checked_add(u64::from_le_bytes(map[..8].try_into()?))
                .context("data start overflow")?;
            let file_offset = (t.data().as_ptr() as usize)
                .checked_sub(map.as_ptr() as usize)
                .context("tensor outside mapping")? as u64;
            let start = file_offset
                .checked_sub(data_start)
                .context("tensor overlaps header")?;
            let end = start
                .checked_add(t.data().len() as u64)
                .context("tensor offset overflow")?;
            let (layer, role) = split_layer_role(name)?;
            entries.insert(
                name.clone(),
                TensorEntry {
                    dtype,
                    shape,
                    shard: shard.clone(),
                    bytes: t.data().len(),
                    load,
                    data_start,
                    data_offsets: [start, end],
                    scope,
                    layer,
                    role,
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            );
        }
        ensure!(
            expected.is_empty() && resident_bytes == planned,
            "MiniMax-H3 conditioner manifest incomplete"
        );
        Ok(TensorManifest {
            entries,
            resident_bytes,
        })
    }

    /// MiniMax-H3 LoRA file: `{linear}.lora_A.default.weight [rank, in]` and `{linear}.lora_B.default.weight
    /// [out, rank]` in BF16 for every block linear; scale is the metadata `alpha` over the rank.
    pub fn minimax_h3_lora_manifest(
        &self,
        spec: &crate::minimax_h3::H3Spec,
    ) -> Result<(TensorManifest, crate::minimax_h3::LoraAdapter)> {
        ensure!(
            self.maps.len() == 1,
            "MiniMax-H3 LoRA spans {} files",
            self.maps.len()
        );
        let (shard, map) = self.maps.iter().next().context("empty LoRA checkpoint")?;
        let (_, metadata) = SafeTensors::read_metadata(map)?;
        let metadata = metadata
            .metadata()
            .as_ref()
            .context("MiniMax-H3 LoRA metadata missing")?;
        let field = |key: &str| metadata.get(key).map(String::as_str);
        ensure!(
            field("key_format") == Some("minimax-h3-diffusers")
                && field("floating_dtype") == Some("bfloat16"),
            "unsupported MiniMax-H3 LoRA metadata {metadata:?}"
        );
        ensure!(
            !spec.is_hyperflow()?,
            "HyperFlow linears are not a LoRA residual"
        );
        let alpha: f32 = field("alpha")
            .context("MiniMax-H3 LoRA alpha missing")?
            .parse()
            .context("MiniMax-H3 LoRA alpha")?;
        let linears = spec.block_linears();
        let probe = format!("{}.lora_A.default.weight", linears[0].0);
        let rank = *SafeTensors::deserialize(map)?
            .tensor(&probe)
            .with_context(|| format!("{shard} lacks {probe}"))?
            .shape()
            .first()
            .context("LoRA rank")?;
        ensure!(
            rank > 0 && alpha.is_finite() && alpha > 0.0,
            "invalid MiniMax-H3 LoRA rank {rank} alpha {alpha}"
        );
        let mut expected = BTreeMap::new();
        for (base, n, k) in linears {
            let a = format!("{base}.lora_A.default.weight");
            let b = format!("{base}.lora_B.default.weight");
            put(
                &mut expected,
                a,
                Dtype::BF16,
                vec![rank, k],
                TensorScope::Text,
            );
            put(
                &mut expected,
                b,
                Dtype::BF16,
                vec![n, rank],
                TensorScope::Text,
            );
        }
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        let manifest = self.assemble_manifest(
            "MiniMax-H3 LoRA",
            expected,
            LoadPolicy::TextOnly,
            planned,
            None,
        )?;
        Ok((
            manifest,
            crate::minimax_h3::LoraAdapter {
                rank,
                scale: alpha / rank as f32,
            },
        ))
    }
}

/// MiniMax-H3 tensor set. HyperFlow adds the endpoint time embedder, stores int8 convrot as I8 `qweight`
/// `[out, in]` plus F32 `wscale` `[out]`, and stores a low-rank linear as BF16 `down` `[rank, in]` and `up`
/// `[out, rank]`. Dropped blocks are absent. Other linears are BF16. AdaLN projections are Dormant.
/// Linear weights are `[modalities * out, in]`; norm weights are `[modalities * width]`.
pub(crate) fn magi2_preview_expected(
    spec: &crate::magi2::Magi2Spec,
) -> Result<BTreeMap<String, ExpectedTensor>> {
    use Dtype::{BF16, F32};
    let (h, n) = (spec.hidden, spec.streams);
    let wide = n * h;
    let mut expected = BTreeMap::new();
    let mut add = |name: String, dtype, shape: Vec<usize>, scope| {
        put(&mut expected, name, dtype, shape, scope);
    };
    let text = TensorScope::Text;
    for (modality, channels) in [
        ("video", spec.video_in),
        ("audio", spec.audio_in),
        ("text", spec.text_in),
    ] {
        add(
            format!("pre_adapter.{modality}_embedder.weight"),
            F32,
            vec![wide, channels],
            text,
        );
        add(
            format!("pre_adapter.{modality}_embedder.bias"),
            F32,
            vec![wide],
            text,
        );
    }
    add(
        "pre_adapter.rope.bands".into(),
        F32,
        vec![spec.head_dim / 8],
        text,
    );
    for (modality, channels) in [("video", spec.video_in), ("audio", spec.audio_in)] {
        add(
            format!("post_adapter.final_norm_{modality}.weight"),
            F32,
            vec![wide],
            text,
        );
        add(
            format!("post_adapter.final_linear_{modality}.weight"),
            F32,
            vec![channels, wide],
            text,
        );
    }
    let q = spec.heads * spec.head_dim;
    let qkv = q + 2 * spec.kv_heads * spec.head_dim;
    let mix = 2 * n + n * n;
    for layer in 0..spec.layers {
        let p = format!("block.layers.{layer}");
        let m = spec.modalities(layer);
        for (name, dtype, shape) in [
            ("attention.pre_norm.weight", F32, vec![m * h]),
            ("attention.linear_g.weight", BF16, vec![m * spec.heads, h]),
            ("attention.linear_qkv.weight", BF16, vec![m * qkv, h]),
            ("attention.linear_proj.weight", BF16, vec![m * h, q]),
            ("attention.q_norm.weight", F32, vec![m * spec.head_dim]),
            ("attention.k_norm.weight", F32, vec![m * spec.head_dim]),
            ("attention.sinks", F32, vec![spec.sink_tokens, spec.heads]),
            ("mhc_norm.weight", F32, vec![m * wide]),
        ] {
            add(format!("{p}.{name}"), dtype, shape, text);
        }
        for site in ["attn", "mlp"] {
            for stage in ["pre", "post", "res"] {
                add(format!("{p}.mhc_alpha_{stage}_{site}"), F32, vec![1], text);
            }
            add(format!("{p}.mhc_bias_pre_{site}"), F32, vec![n], text);
            add(format!("{p}.mhc_bias_post_{site}"), F32, vec![n], text);
            add(format!("{p}.mhc_bias_res_{site}"), F32, vec![n, n], text);
            add(
                format!("{p}.mhc_phi_fused_{site}"),
                F32,
                vec![wide, mix],
                text,
            );
        }
        if !spec.moe.layers.contains(&layer) {
            let f = spec.dense_ffn;
            add(format!("{p}.mlp.pre_norm.weight"), F32, vec![m * h], text);
            add(
                format!("{p}.mlp.up_gate_proj.weight"),
                BF16,
                vec![m * 2 * f, h],
                text,
            );
            add(
                format!("{p}.mlp.down_proj.weight"),
                BF16,
                vec![m * h, f],
                text,
            );
            continue;
        }
        let moe = &spec.moe;
        let mm = crate::magi2::MODALITIES;
        let routed = moe.heads * moe.experts;
        let d_head = h / moe.heads;
        for (name, dtype, shape, scope) in [
            ("pre_norm.weight", F32, vec![mm * h], text),
            ("split_linear.weight", BF16, vec![h, h], text),
            ("merge_linear.weight", BF16, vec![h, h], text),
            (
                "shared_expert_fc1.weight",
                BF16,
                vec![2 * moe.shared_ffn, h],
                text,
            ),
            (
                "shared_expert_fc2.weight",
                BF16,
                vec![h, moe.shared_ffn],
                text,
            ),
            (
                "modality_specific_shared_expert_fc1.weight",
                BF16,
                vec![mm * 2 * moe.modality_ffn, h],
                text,
            ),
            (
                "modality_specific_shared_expert_fc2.weight",
                BF16,
                vec![mm * h, moe.modality_ffn],
                text,
            ),
            ("moe_mlp.gate", F32, vec![routed, d_head], text),
            (
                "moe_mlp.router.expert_bias",
                F32,
                vec![routed],
                TensorScope::Dormant,
            ),
            ("moe_mlp.router.expert_bias_ema", F32, vec![routed], text),
            (
                "moe_mlp.W_gate",
                BF16,
                vec![routed, d_head, moe.expert_ffn],
                text,
            ),
            (
                "moe_mlp.W_up",
                BF16,
                vec![routed, d_head, moe.expert_ffn],
                text,
            ),
            (
                "moe_mlp.W_down",
                BF16,
                vec![routed, moe.expert_ffn, d_head],
                text,
            ),
        ] {
            add(format!("{p}.mlp.{name}"), dtype, shape, scope);
        }
    }
    Ok(expected)
}

pub(crate) fn minimax_h3_expected(
    spec: &crate::minimax_h3::H3Spec,
) -> Result<BTreeMap<String, ExpectedTensor>> {
    let hyperflow = spec.is_hyperflow()?;
    let scope = TensorScope::Text;
    let mut expected = BTreeMap::new();
    let mut projections = vec![
        ("proj_in", spec.hidden, spec.video_row_width()),
        ("audio_proj_in", spec.hidden, spec.audio_in_channels),
        ("time_embedder.linear_1", spec.time_hidden, spec.freq_dim),
        ("time_embedder.linear_2", spec.time_dim, spec.time_hidden),
        ("proj_out", spec.video_row_width(), spec.hidden),
        ("audio_proj_out", spec.audio_in_channels, spec.hidden),
    ];
    if hyperflow {
        projections.extend([
            (
                "endpoint_time_embedder.linear_1",
                spec.time_hidden,
                spec.freq_dim,
            ),
            (
                "endpoint_time_embedder.linear_2",
                spec.time_dim,
                spec.time_hidden,
            ),
        ]);
    }
    for (base, n, k) in projections {
        put(
            &mut expected,
            format!("{base}.weight"),
            Dtype::F32,
            vec![n, k],
            scope,
        );
        put(
            &mut expected,
            format!("{base}.bias"),
            Dtype::F32,
            vec![n],
            scope,
        );
    }
    let modulation = 6 * spec.hidden * crate::minimax_h3::MODALITIES as usize;
    for (name, shape) in [
        ("context_embedder.weight", vec![spec.hidden, spec.text_dim]),
        ("context_embedder.bias", vec![spec.hidden]),
        ("token_refiner.final_norm.weight", vec![spec.hidden]),
        ("norm_out.norm.weight", vec![spec.hidden]),
        (
            "norm_out.linear.weight",
            vec![2 * spec.hidden, spec.time_dim],
        ),
        ("norm_out.linear.bias", vec![2 * spec.hidden]),
    ] {
        put(&mut expected, name.to_owned(), Dtype::BF16, shape, scope);
    }
    let dropped = spec.dropped_blocks.as_deref().unwrap_or(&[]);
    let blocks = (0..spec.refiner_layers)
        .map(|i| (format!("token_refiner.refiner_blocks.{i}"), false))
        .chain((0..spec.layers).filter_map(|i| {
            if dropped.contains(&i) {
                None
            } else {
                Some((format!("transformer_blocks.{i}"), true))
            }
        }));
    for (block, adaln) in blocks {
        for (name, shape) in [
            ("norm1.weight", vec![spec.hidden]),
            ("norm2.weight", vec![spec.hidden]),
            ("attn.norm_q.weight", vec![spec.head_dim]),
            ("attn.norm_k.weight", vec![spec.head_dim]),
        ] {
            put(
                &mut expected,
                format!("{block}.{name}"),
                Dtype::BF16,
                shape,
                scope,
            );
        }
        if adaln {
            let base = format!("{block}.adaln_proj.linear");
            put(
                &mut expected,
                format!("{base}.weight"),
                Dtype::BF16,
                vec![modulation, spec.time_dim],
                TensorScope::Dormant,
            );
            put(
                &mut expected,
                format!("{base}.bias"),
                Dtype::BF16,
                vec![modulation],
                TensorScope::Dormant,
            );
        }
    }
    for (base, n, k) in spec.block_linears() {
        match spec.linear_storage(&base)? {
            crate::minimax_h3::LinearStorage::Dense => {
                put(
                    &mut expected,
                    format!("{base}.weight"),
                    Dtype::BF16,
                    vec![n, k],
                    scope,
                );
            }
            crate::minimax_h3::LinearStorage::Int8 { .. } => {
                put(
                    &mut expected,
                    format!("{base}.qweight"),
                    Dtype::I8,
                    vec![n, k],
                    scope,
                );
                put(
                    &mut expected,
                    format!("{base}.wscale"),
                    Dtype::F32,
                    vec![n],
                    scope,
                );
            }
            crate::minimax_h3::LinearStorage::LowRank { rank } => {
                put(
                    &mut expected,
                    format!("{base}.down.weight"),
                    Dtype::BF16,
                    vec![rank, k],
                    scope,
                );
                put(
                    &mut expected,
                    format!("{base}.up.weight"),
                    Dtype::BF16,
                    vec![n, rank],
                    scope,
                );
            }
        }
    }
    Ok(expected)
}

/// Official MiniMax-H3-Image tensor set. F32 `proj_in`, the time MLP and `pdd_proj_out.{i}`; no audio projection and
/// no single `proj_out`. Per-block AdaLN projections are Dormant.
pub(crate) fn minimax_h3_image_expected(
    spec: &crate::minimax_h3::ImageSpec,
) -> Result<BTreeMap<String, ExpectedTensor>> {
    let scope = TensorScope::Text;
    let mut expected = BTreeMap::new();
    let row = spec.row_width();
    for (base, n, k) in [
        ("proj_in", spec.hidden, row),
        ("time_embedder.linear_1", spec.time_hidden, spec.freq_dim),
        ("time_embedder.linear_2", spec.time_dim, spec.time_hidden),
    ] {
        put(
            &mut expected,
            format!("{base}.weight"),
            Dtype::F32,
            vec![n, k],
            scope,
        );
        put(
            &mut expected,
            format!("{base}.bias"),
            Dtype::F32,
            vec![n],
            scope,
        );
    }
    for head in 0..spec.pdd_heads {
        let base = format!("pdd_proj_out.{head}");
        put(
            &mut expected,
            format!("{base}.weight"),
            Dtype::F32,
            vec![row, spec.hidden],
            scope,
        );
        put(
            &mut expected,
            format!("{base}.bias"),
            Dtype::F32,
            vec![row],
            scope,
        );
    }
    let modulation = 6 * spec.hidden * crate::minimax_h3::MODALITIES as usize;
    for (name, shape) in [
        ("context_embedder.weight", vec![spec.hidden, spec.text_dim]),
        ("context_embedder.bias", vec![spec.hidden]),
        ("token_refiner.final_norm.weight", vec![spec.hidden]),
        ("norm_out.norm.weight", vec![spec.hidden]),
        (
            "norm_out.linear.weight",
            vec![2 * spec.hidden, spec.time_dim],
        ),
        ("norm_out.linear.bias", vec![2 * spec.hidden]),
    ] {
        put(&mut expected, name.to_owned(), Dtype::BF16, shape, scope);
    }
    let blocks = (0..spec.refiner_layers)
        .map(|i| (format!("token_refiner.refiner_blocks.{i}"), false))
        .chain((0..spec.layers).map(|i| (format!("transformer_blocks.{i}"), true)));
    for (block, adaln) in blocks {
        for (name, shape) in [
            ("norm1.weight", vec![spec.hidden]),
            ("norm2.weight", vec![spec.hidden]),
            ("attn.norm_q.weight", vec![spec.head_dim]),
            ("attn.norm_k.weight", vec![spec.head_dim]),
        ] {
            put(
                &mut expected,
                format!("{block}.{name}"),
                Dtype::BF16,
                shape,
                scope,
            );
        }
        if adaln {
            let base = format!("{block}.adaln_proj.linear");
            put(
                &mut expected,
                format!("{base}.weight"),
                Dtype::BF16,
                vec![modulation, spec.time_dim],
                TensorScope::Dormant,
            );
            put(
                &mut expected,
                format!("{base}.bias"),
                Dtype::BF16,
                vec![modulation],
                TensorScope::Dormant,
            );
        }
    }
    for (base, n, k) in spec.block_linears() {
        put(
            &mut expected,
            format!("{base}.weight"),
            Dtype::BF16,
            vec![n, k],
            scope,
        );
    }
    Ok(expected)
}

/// One official tensor produced by a GGUF tensor.
struct GgufTensorMap {
    official: String,
    /// Row range `[start, end)` of the official `[out, in]` tensor; `None` for the whole tensor.
    range: Option<(u64, u64)>,
    /// The source rows are the two halves of the official tensor in the opposite order (fused gate+up).
    swap_halves: bool,
}

/// GGUF tensors with no official MiniMax-H3 counterpart.
const UNUSED_GGUF_TENSORS: &[&str] = &["rope.inv_freq"];

/// Community GGUF names to official MiniMax-H3 names. The GGUF data is the official row-major flat buffer; a 2-D
/// tensor's declared dims are `[ne0=in, ne1=out]` (or a packed `[64, N]`/`[256, N]` view with the original input
/// dim in `comfy.gguf.orig_shape.<name>`), so no transpose is needed. `blocks.{i}` is a transformer block,
/// `token_refiner.blocks.{i}` a refiner block. The fused `attn.qkv_proj` is `[3*inner, hidden]` with q, k, v
/// contiguous along rows; the fused `mlp.fc1` is `[2*ffn, hidden]` with the two halves in the opposite order to the
/// official `ff.net.0.proj`.
fn map_gguf_tensor(spec: &crate::minimax_h3::H3Spec, name: &str) -> Result<Vec<GgufTensorMap>> {
    let width = (spec.heads * spec.head_dim) as u64;
    let mut out = Vec::new();
    if UNUSED_GGUF_TENSORS.contains(&name) {
        return Ok(out);
    }
    for (weight, bias, official) in [
        (
            "video_patch_proj.weight",
            "video_patch_proj.bias",
            "proj_in",
        ),
        (
            "audio_patch_proj.weight",
            "audio_patch_proj.bias",
            "audio_proj_in",
        ),
        (
            "condition_proj.weight",
            "condition_proj.bias",
            "context_embedder",
        ),
        (
            "time_embedder.proj_in.weight",
            "time_embedder.proj_in.bias",
            "time_embedder.linear_1",
        ),
        (
            "time_embedder.proj_out.weight",
            "time_embedder.proj_out.bias",
            "time_embedder.linear_2",
        ),
        (
            "final_layer.video_out.weight",
            "final_layer.video_out.bias",
            "proj_out",
        ),
        (
            "final_layer.audio_out.weight",
            "final_layer.audio_out.bias",
            "audio_proj_out",
        ),
        (
            "final_layer.adaln_proj.linear.weight",
            "final_layer.adaln_proj.linear.bias",
            "norm_out.linear",
        ),
    ] {
        if name == weight {
            out.push(GgufTensorMap {
                official: format!("{official}.weight"),
                range: None,
                swap_halves: false,
            });
            return Ok(out);
        }
        if name == bias {
            out.push(GgufTensorMap {
                official: format!("{official}.bias"),
                range: None,
                swap_halves: false,
            });
            return Ok(out);
        }
    }
    match name {
        "final_layer.norm.weight" => {
            out.push(GgufTensorMap {
                official: "norm_out.norm.weight".into(),
                range: None,
                swap_halves: false,
            });
            return Ok(out);
        }
        "token_refiner.final_norm.weight" => {
            out.push(GgufTensorMap {
                official: "token_refiner.final_norm.weight".into(),
                range: None,
                swap_halves: false,
            });
            return Ok(out);
        }
        _ => {}
    }
    for (prefix, official, layers, adaln) in [
        ("blocks.", "transformer_blocks.", spec.layers, true),
        (
            "token_refiner.blocks.",
            "token_refiner.refiner_blocks.",
            spec.refiner_layers,
            false,
        ),
    ] {
        let Some(rest) = name.strip_prefix(prefix) else {
            continue;
        };
        let (index, suffix) = rest
            .split_once('.')
            .with_context(|| format!("GGUF block tensor {name} has no suffix"))?;
        let index: usize = index
            .parse()
            .with_context(|| format!("GGUF block index in {name}"))?;
        ensure!(
            index < layers,
            "GGUF block index {index} out of range in {name}"
        );
        let block = format!("{official}{index}");
        let mapped = match suffix {
            "attn.qkv_proj.weight" => {
                for (suffix, range) in [
                    ("to_q", (0, width)),
                    ("to_k", (width, 2 * width)),
                    ("to_v", (2 * width, 3 * width)),
                ] {
                    out.push(GgufTensorMap {
                        official: format!("{block}.attn.{suffix}.weight"),
                        range: Some(range),
                        swap_halves: false,
                    });
                }
                return Ok(out);
            }
            "attn.out_proj.weight" => format!("{block}.attn.to_out.0.weight"),
            "mlp.fc1.weight" => {
                out.push(GgufTensorMap {
                    official: format!("{block}.ff.net.0.proj.weight"),
                    range: None,
                    swap_halves: true,
                });
                return Ok(out);
            }
            "mlp.fc2.weight" => format!("{block}.ff.net.2.weight"),
            "norm1.weight" => format!("{block}.norm1.weight"),
            "norm2.weight" => format!("{block}.norm2.weight"),
            "attn.q_norm.weight" => format!("{block}.attn.norm_q.weight"),
            "attn.k_norm.weight" => format!("{block}.attn.norm_k.weight"),
            "adaln_proj.linear.weight" if adaln => {
                format!("{block}.adaln_proj.linear.weight")
            }
            "adaln_proj.linear.bias" if adaln => format!("{block}.adaln_proj.linear.bias"),
            _ => bail!("unknown MiniMax-H3 GGUF tensor {name}"),
        };
        out.push(GgufTensorMap {
            official: mapped,
            range: None,
            swap_halves: false,
        });
        return Ok(out);
    }
    bail!("unknown MiniMax-H3 GGUF tensor {name}")
}

/// `(block_len, block_bytes)` of a supported GGUF type; the block runs along `ne0`.
fn ggml_block(ggml_type: crate::gguf::GgmlType) -> Result<(u64, u64)> {
    match ggml_type {
        crate::gguf::GgmlType::F32 => Ok((1, 4)),
        crate::gguf::GgmlType::F16 | crate::gguf::GgmlType::Bf16 => Ok((1, 2)),
        crate::gguf::GgmlType::Q4_0 => Ok((32, 18)),
        other => bail!("unsupported MiniMax-H3 GGUF type {other:?}"),
    }
}

/// Layer name prefixes of the published checkpoints.
const LAYER_PREFIXES: [&str; 9] = [
    "model.layers.",
    "model.language_model.layers.",
    "language_model.layers.",
    "layers.",
    "model.decoder.layers.",
    "model.encoder.language_model.layers.",
    "lm.layers.",
    "transformer_blocks.",
    "block.layers.",
];

pub type ExpectedTensor = (Dtype, Vec<usize>, TensorScope);

fn opened_shard<'a, T>(
    opened: &'a BTreeMap<String, T>,
    shard: &str,
    tensor: &str,
) -> Result<&'a T> {
    opened
        .get(shard)
        .with_context(|| format!("manifest tensor {tensor} requires unopened shard {shard}"))
}

fn planned_bytes(expected: &BTreeMap<String, ExpectedTensor>, policy: LoadPolicy) -> Result<usize> {
    expected
        .iter()
        .try_fold(0usize, |sum, (name, (dtype, shape, scope))| {
            if !policy.selects_tensor(*scope, name) {
                return Ok(sum);
            }
            sum.checked_add(tensor_bytes(*dtype, shape)?)
                .context("resident size overflow")
        })
}

fn put(
    expected: &mut BTreeMap<String, ExpectedTensor>,
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    scope: TensorScope,
) {
    expected.insert(name, (dtype, shape, scope));
}

fn projection(
    expected: &mut BTreeMap<String, ExpectedTensor>,
    base: String,
    n: usize,
    k: usize,
    fp8: Option<crate::fp8::Fp8ScaleLayout>,
) {
    projection_scoped(expected, base, n, k, fp8, TensorScope::Text);
}

fn nvfp4_projection(
    expected: &mut BTreeMap<String, ExpectedTensor>,
    base: String,
    n: usize,
    k: usize,
) -> Result<()> {
    ensure!(
        n > 0 && k > 0 && k.is_multiple_of(16),
        "NVFP4 projection {base} requires positive N and K divisible by 16, got [{n}, {k}]"
    );
    put(
        expected,
        format!("{base}.weight"),
        Dtype::U8,
        vec![n, k / 2],
        TensorScope::Text,
    );
    put(
        expected,
        format!("{base}.weight_scale"),
        Dtype::F8_E4M3,
        vec![n, k / 16],
        TensorScope::Text,
    );
    put(
        expected,
        format!("{base}.weight_scale_2"),
        Dtype::F32,
        vec![],
        TensorScope::Text,
    );
    put(
        expected,
        format!("{base}.input_scale"),
        Dtype::F32,
        vec![],
        TensorScope::Text,
    );
    Ok(())
}

fn projection_scoped(
    expected: &mut BTreeMap<String, ExpectedTensor>,
    base: String,
    n: usize,
    k: usize,
    fp8: Option<crate::fp8::Fp8ScaleLayout>,
    scope: TensorScope,
) {
    let dtype = if fp8.is_some() {
        Dtype::F8_E4M3
    } else {
        Dtype::BF16
    };
    put(expected, format!("{base}.weight"), dtype, vec![n, k], scope);
    if let Some(layout) = fp8 {
        put(
            expected,
            format!("{base}.{}", layout.scale_suffix()),
            layout.scale_dtype(),
            layout.scale_shape(n as u32, k as u32).to_vec(),
            scope,
        );
    }
}

/// Hyper-connection basis width of the published DeepSeek-V4.1 checkpoint.
const HC_BASIS: usize = 24;
/// Hyper-connection group count of the published DeepSeek-V4.1 checkpoint.
const HC_SCALE: usize = 3;
/// Rows of the published engram WKV matrix `[rows, hidden + ngram_size * head_dim]`.
const ENGRAM_WKV_ROWS: usize = 25_600;
/// Columns of the published MTP main projection `[hidden, columns]`.
const MAIN_PROJECTION_WIDTH: usize = 15_360;
/// Colour channels of the published DeepSeek-V4.1 patch embedding.
const VISION_CHANNELS: usize = 3;

fn deepseek_projection(
    expected: &mut BTreeMap<String, ExpectedTensor>,
    base: &str,
    n: usize,
    k: usize,
    layout: crate::fp8::Fp8ScaleLayout,
    scope: TensorScope,
) {
    put(
        expected,
        format!("{base}.weight"),
        Dtype::F8_E4M3,
        vec![n, k],
        scope,
    );
    put(
        expected,
        format!("{base}.scale"),
        layout.scale_dtype(),
        layout.scale_shape(n as u32, k as u32).to_vec(),
        scope,
    );
}

fn deepseek_fp4_expert(
    expected: &mut BTreeMap<String, ExpectedTensor>,
    base: &str,
    n: usize,
    k: usize,
    layout: crate::fp8::Fp8BlockScale,
    scope: TensorScope,
) {
    put(
        expected,
        format!("{base}.weight"),
        Dtype::I8,
        vec![n, k / 2],
        scope,
    );
    put(
        expected,
        format!("{base}.scale"),
        layout.dtype(),
        layout.scale_shape(n as u32, k as u32).to_vec(),
        scope,
    );
}

fn tensor_bytes(dtype: Dtype, shape: &[usize]) -> Result<usize> {
    let bits = shape.iter().try_fold(dtype.bitsize(), |n, &d| {
        n.checked_mul(d).context("tensor size overflow")
    })?;
    ensure!(bits % 8 == 0, "tensor size is not a byte multiple");
    Ok(bits / 8)
}

/// Kernel of the Haru codec's stem, head and depthwise convolutions.
const HARU_CODEC_KERNEL: usize = 7;

fn haru_head_entries(
    head: &crate::haru::HeadConfig,
    latent: usize,
    expected: &mut BTreeMap<String, ExpectedTensor>,
) {
    let audio = TensorScope::Audio;
    let hidden = head.hidden as usize;
    let ffn = head.ffn as usize;
    let mut put_audio =
        |name: String, shape: Vec<usize>| put(expected, name, Dtype::BF16, shape, audio);
    // The head's latent projection is Linear(latent, hidden), its weight [hidden, latent]; the
    // condition projection and the final projection are Linear(hidden, hidden) and Linear(hidden, latent).
    for (name, n, k) in [
        ("latent_proj.weight", hidden, latent),
        ("cond_proj.weight", hidden, hidden),
    ] {
        put_audio(format!("head.{name}"), vec![n, k]);
    }
    for embed in ["t_embed", "dt_embed", "h_embed", "omega_embed"] {
        for (name, n, k) in [
            ("fc1.weight", hidden, crate::haru::SCALAR_FEATURES),
            ("fc2.weight", hidden, hidden),
        ] {
            put_audio(format!("head.{embed}.{name}"), vec![n, k]);
        }
    }
    for layer in 0..head.layers as usize {
        let p = format!("head.layers.{layer}");
        put_audio(format!("{p}.ada.weight"), vec![3 * hidden, hidden]);
        put_audio(format!("{p}.norm.weight"), vec![hidden]);
        for (name, n, k) in [
            ("gate_proj", ffn, hidden),
            ("up_proj", ffn, hidden),
            ("down_proj", hidden, ffn),
        ] {
            put_audio(format!("{p}.ffn.{name}.weight"), vec![n, k]);
        }
    }
    put_audio("head.final.ada.weight".to_owned(), vec![2 * hidden, hidden]);
    put_audio("head.final.proj.weight".to_owned(), vec![latent, hidden]);
}

/// Channels of the Haru codec stage that follows `stage` strides.
fn haru_codec_channels(codec: &crate::haru::CodecConfig, stage: usize) -> Result<usize> {
    let doubling = 1usize
        .checked_shl(stage as u32)
        .context("Haru codec stage count overflow")?;
    (codec.base_channels as usize)
        .checked_mul(doubling)
        .context("Haru codec channel count overflow")
}

/// One sub-block of a Haru codec stage at `channels` channels.
fn haru_codec_block(
    expected: &mut BTreeMap<String, ExpectedTensor>,
    base: String,
    channels: usize,
) {
    let audio = TensorScope::Audio;
    let mut put_audio = |suffix: &str, shape: Vec<usize>| {
        put(
            expected,
            format!("{base}.{suffix}"),
            Dtype::BF16,
            shape,
            audio,
        )
    };
    put_audio("conv.weight", vec![channels, 1, HARU_CODEC_KERNEL]);
    put_audio("conv.bias", vec![channels]);
    put_audio("norm.weight", vec![channels]);
    put_audio("gamma", vec![channels]);
    put_audio("fc1.weight", vec![4 * channels, channels]);
    put_audio("fc1.bias", vec![4 * channels]);
    put_audio("fc2.weight", vec![channels, 4 * channels]);
    put_audio("fc2.bias", vec![channels]);
    put_audio("ffn_norm.weight", vec![channels]);
    put_audio("ffn_gamma", vec![channels]);
}

/// The Haru codec: the encoder strides through `ratios` in reverse order, the decoder in order.
fn haru_codec_entries(
    codec: &crate::haru::CodecConfig,
    latent: usize,
    expected: &mut BTreeMap<String, ExpectedTensor>,
) -> Result<()> {
    let audio = TensorScope::Audio;
    let strides = codec.ratios.len();
    let base = codec.base_channels as usize;
    for (side, depths) in [
        ("encoder", &codec.encoder_depths),
        ("decoder", &codec.decoder_depths),
    ] {
        for (stage, depth) in depths.iter().enumerate() {
            let after = if side == "decoder" {
                strides - stage
            } else {
                stage
            };
            for block in 0..*depth as usize {
                haru_codec_block(
                    expected,
                    format!("codec.{side}.stages.{stage}.{block}"),
                    haru_codec_channels(codec, after)?,
                );
            }
        }
    }
    let mut put_audio =
        |name: String, shape: Vec<usize>| put(expected, name, Dtype::BF16, shape, audio);
    put_audio(
        "codec.encoder.stem.weight".to_owned(),
        vec![base, 1, HARU_CODEC_KERNEL],
    );
    put_audio("codec.encoder.stem.bias".to_owned(), vec![base]);
    for (i, &stride) in codec.ratios.iter().rev().enumerate() {
        let (from, to) = (
            haru_codec_channels(codec, i)?,
            haru_codec_channels(codec, i + 1)?,
        );
        put_audio(
            format!("codec.encoder.down.{i}.weight"),
            vec![to, from, 2 * stride as usize],
        );
        put_audio(format!("codec.encoder.down.{i}.bias"), vec![to]);
    }
    let widest = haru_codec_channels(codec, strides)?;
    put_audio(
        "codec.encoder.head.weight".to_owned(),
        vec![latent, widest, HARU_CODEC_KERNEL],
    );
    put_audio("codec.encoder.head.bias".to_owned(), vec![latent]);
    put_audio(
        "codec.decoder.stem.weight".to_owned(),
        vec![widest, latent, HARU_CODEC_KERNEL],
    );
    put_audio("codec.decoder.stem.bias".to_owned(), vec![widest]);
    for (i, &stride) in codec.ratios.iter().enumerate() {
        let (from, to) = (
            haru_codec_channels(codec, strides - i)?,
            haru_codec_channels(codec, strides - 1 - i)?,
        );
        put_audio(
            format!("codec.decoder.up.{i}.weight"),
            vec![from, to, 2 * stride as usize],
        );
        put_audio(format!("codec.decoder.up.{i}.bias"), vec![to]);
    }
    put_audio(
        "codec.decoder.head.weight".to_owned(),
        vec![1, base, HARU_CODEC_KERNEL],
    );
    put_audio("codec.decoder.head.bias".to_owned(), vec![1]);
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum TensorScope {
    Text,
    Vision,
    Mtp,
    Audio,
    Dormant,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoadPolicy {
    #[default]
    TextOnly,
    TextWithVision,
    /// For the standalone vision component; cannot construct a text Engine.
    VisionOnly,
    /// Audio component attached to an existing text engine.
    AudioOnly,
    TextWithMtp,
    /// Only MTP and the shared embedding/head; no target layers or final norm.
    #[cfg(test)]
    MtpProbe,
    /// Attach to an Engine that already owns the shared embedding/head.
    MtpOnly,
}

impl LoadPolicy {
    pub fn selects(self, scope: TensorScope) -> bool {
        #[cfg(test)]
        if self == Self::MtpProbe {
            return scope == TensorScope::Mtp;
        }
        matches!(
            (self, scope),
            (
                Self::TextOnly | Self::TextWithVision | Self::TextWithMtp,
                TensorScope::Text
            ) | (Self::TextWithVision | Self::VisionOnly, TensorScope::Vision)
                | (Self::AudioOnly, TensorScope::Audio)
                | (Self::TextWithMtp | Self::MtpOnly, TensorScope::Mtp)
        )
    }

    pub fn selects_tensor(self, scope: TensorScope, _name: &str) -> bool {
        #[cfg(test)]
        if self == Self::MtpProbe
            && scope == TensorScope::Text
            && matches!(
                _name,
                "model.language_model.embed_tokens.weight" | "lm_head.weight"
            )
        {
            return true;
        }
        self.selects(scope)
    }
}
#[derive(Clone, Debug, serde::Serialize)]
pub struct TensorEntry {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub shard: String,
    pub bytes: usize,
    pub load: bool,
    pub data_start: u64,
    pub data_offsets: [u64; 2],
    pub scope: TensorScope,
    pub layer: Option<u32>,
    pub role: String,
    pub scale_name: Option<String>,
    pub quant: Option<crate::gguf::GgmlType>,
    /// The GGUF source rows are the two halves of the official tensor in the opposite order (fused gate+up).
    pub swap_halves: bool,
}
impl TensorEntry {
    #[cfg(any(feature = "cuda", feature = "rocm", test))]
    pub(crate) fn native_byte_storage(&self) -> bool {
        matches!(self.dtype, Dtype::F8_E4M3 | Dtype::U8 | Dtype::F32)
            || (self.dtype == Dtype::BF16
                && matches!(self.role.as_str(), GLM_HC_ATTN_FN | GLM_HC_FFN_FN))
    }

    pub(crate) fn is_linear_projection(&self) -> bool {
        self.is_non_expert_loaded()
            && self.shape.len() == 2
            && (self.role.ends_with(".weight") || self.role == GLM_DSA_INDEX_GATE)
    }

    pub(crate) fn is_routed_expert(&self) -> bool {
        // DiffusionGemma publishes the fused experts without the mlp. segment.
        self.role.starts_with("mlp.experts.") || self.role.starts_with("experts.")
    }

    pub(crate) fn is_non_expert_loaded(&self) -> bool {
        self.load && !self.is_routed_expert()
    }
}

fn split_layer_role(name: &str) -> Result<(Option<u32>, String)> {
    let layer = LAYER_PREFIXES
        .iter()
        .find_map(|prefix| name.strip_prefix(prefix))
        .and_then(|s| s.split('.').next())
        .map(str::parse::<u32>)
        .transpose()?;
    let role = if let Some(layer) = layer {
        LAYER_PREFIXES
            .iter()
            .find_map(|prefix| name.strip_prefix(&format!("{prefix}{layer}.")))
            .or_else(|| name.strip_prefix(&format!("model.language_model.layers.{layer}.")))
            .unwrap_or(name)
            .to_owned()
    } else {
        name.to_owned()
    };
    Ok((layer, role))
}

fn is_embed_tokens_role(name: &str) -> bool {
    name == "embed_tokens.weight" || name.ends_with(".embed_tokens.weight")
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
/// Classic fused projection order `[q, k, v, gate, up, o, down]`; q/k/v and gate/up are contiguous.
pub(crate) fn classic_layer_names(layer: usize) -> [String; 7] {
    let p = format!("model.layers.{layer}");
    [
        format!("{p}.self_attn.q_proj.weight"),
        format!("{p}.self_attn.k_proj.weight"),
        format!("{p}.self_attn.v_proj.weight"),
        format!("{p}.mlp.gate_proj.weight"),
        format!("{p}.mlp.up_proj.weight"),
        format!("{p}.self_attn.o_proj.weight"),
        format!("{p}.mlp.down_proj.weight"),
    ]
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn validate_classic_order(layer: usize, order: &[String]) -> Result<()> {
    let want = classic_layer_names(layer);
    ensure!(
        order.len() == want.len() && order.iter().eq(want.iter()),
        "classic layer {layer} fused projection order differs"
    );
    Ok(())
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct TensorManifest {
    pub entries: BTreeMap<String, TensorEntry>,
    pub resident_bytes: usize,
}

impl TensorManifest {
    pub(crate) fn validate_dsa_layer(
        &self,
        spec: &crate::model_spec::ModelSpec,
        layer: u32,
        prefix: &str,
    ) -> Result<()> {
        let mut expected = BTreeMap::new();
        MappedCheckpoint::glm5_next_dsa(
            spec,
            prefix.trim_end_matches('.'),
            &mut expected,
            TensorScope::Text,
        )?;
        for (name, (dtype, shape, scope)) in expected {
            let entry = self
                .entries
                .get(&name)
                .with_context(|| format!("DSA layer {layer} missing binding {name}"))?;
            ensure!(
                entry.load
                    && entry.scope == scope
                    && entry.layer == Some(layer)
                    && entry.role == name[prefix.len()..]
                    && entry.dtype == dtype
                    && entry.shape == shape
                    && entry.bytes == tensor_bytes(dtype, &shape)?
                    && entry.data_offsets[1].checked_sub(entry.data_offsets[0])
                        == Some(u64::try_from(entry.bytes)?),
                "DSA layer {layer} native binding mismatch: {name}"
            );
        }
        Ok(())
    }

    /// Loaded text-tower non-expert tensor bytes scanned during decode (excludes token embedding lookup).
    pub fn non_expert_decode_bytes(&self) -> Result<u64> {
        self.entries
            .values()
            .filter(|entry| {
                entry.is_non_expert_loaded()
                    && entry.scope == TensorScope::Text
                    && !is_embed_tokens_role(&entry.role)
            })
            .try_fold(0u64, |sum, entry| {
                sum.checked_add(u64::try_from(entry.bytes)?)
                    .context("non-expert decode byte count overflow")
            })
    }
}

impl MappedCheckpoint {
    #[cfg(test)]
    pub(crate) fn planned_non_expert_decode_bytes(
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<u64> {
        let mut expected = BTreeMap::new();
        if spec.architecture == crate::model_spec::Architecture::Glm5Next {
            Self::glm5_next_entries(spec, &mut expected)?;
        } else {
            Self::text_entries(spec, &mut expected)?;
        }
        let mut entries = BTreeMap::new();
        let mut resident_bytes = 0usize;
        for (name, (dtype, shape, scope)) in expected {
            let bytes = tensor_bytes(dtype, &shape)?;
            let load = LoadPolicy::TextOnly.selects_tensor(scope, &name);
            if load {
                resident_bytes = resident_bytes
                    .checked_add(bytes)
                    .context("planned resident byte count overflow")?;
            }
            let (layer, role) = split_layer_role(&name)?;
            entries.insert(
                name,
                TensorEntry {
                    dtype,
                    shape,
                    shard: String::new(),
                    bytes,
                    load,
                    data_start: 0,
                    data_offsets: [0, bytes as u64],
                    scope,
                    layer,
                    role,
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            );
        }
        TensorManifest {
            entries,
            resident_bytes,
        }
        .non_expert_decode_bytes()
    }
}

#[cfg(test)]
#[path = "checkpoint_component_tests.rs"]
mod component_tests;

#[derive(Clone)]
struct StoredTensor {
    shape: Vec<usize>,
    range: std::ops::Range<usize>,
}

struct CheckpointBytes<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> CheckpointBytes<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(count)
            .context("checkpoint offset overflow")?;
        let bytes = self
            .data
            .get(self.position..end)
            .context("truncated checkpoint record")?;
        self.position = end;
        Ok(bytes)
    }
    fn number(&mut self, width: usize) -> Result<usize> {
        ensure!(width <= 8, "checkpoint integer width");
        let mut bytes = [0u8; 8];
        bytes[..width].copy_from_slice(self.take(width)?);
        Ok(usize::try_from(u64::from_le_bytes(bytes))?)
    }
    fn signature(&mut self, expected: usize) -> Result<()> {
        ensure!(self.number(4)? == expected, "invalid ZIP signature");
        Ok(())
    }
}

pub(crate) fn tar_member_bytes<'a>(data: &'a [u8], name: &str) -> Result<&'a [u8]> {
    Ok(&data[tar_member(data, name)?])
}

pub(crate) fn tar_member(data: &[u8], name: &str) -> Result<std::ops::Range<usize>> {
    tar_member_matching(data, name, |member| member == name)
}

pub(crate) fn tar_member_suffix(data: &[u8], suffix: &str) -> Result<std::ops::Range<usize>> {
    tar_member_matching(data, suffix, |member| member.ends_with(suffix))
}

fn tar_member_matching(
    data: &[u8],
    name: &str,
    matches: impl Fn(&str) -> bool,
) -> Result<std::ops::Range<usize>> {
    let mut position = 0usize;
    while position + 512 <= data.len() {
        let header = &data[position..position + 512];
        if header.iter().all(|&byte| byte == 0) {
            break;
        }
        ensure!(
            &header[257..262] == b"ustar",
            "tar member header is not ustar"
        );
        let field = |range: std::ops::Range<usize>| -> Result<&str> {
            let bytes = &header[range];
            let end = bytes
                .iter()
                .position(|&byte| byte == 0)
                .unwrap_or(bytes.len());
            Ok(std::str::from_utf8(&bytes[..end])?)
        };
        let member = field(0..100)?;
        let size_text = field(124..136)?;
        ensure!(
            !size_text.is_empty() && size_text.bytes().all(|b| b.is_ascii_digit() || b == b' '),
            "tar member size is not octal: {member}"
        );
        let size = usize::from_str_radix(size_text.trim_matches(' '), 8)
            .with_context(|| format!("tar member size parse: {member}"))?;
        let typeflag = header[156];
        ensure!(
            typeflag == b'0' || typeflag == 0,
            "tar member is not a regular file: {member}"
        );
        let data_start = position + 512;
        let data_stop = data_start
            .checked_add(size)
            .context("tar member size overflow")?;
        ensure!(data_stop <= data.len(), "tar member truncated: {member}");
        if matches(member) {
            return Ok(data_start..data_stop);
        }
        position = data_start + size.div_ceil(512) * 512;
    }
    bail!("tar member missing: {name}")
}

fn stored_zip_entries(data: &[u8]) -> Result<BTreeMap<String, std::ops::Range<usize>>> {
    ensure!(data.len() >= 22, "truncated ZIP end record");
    let end = (data.len().saturating_sub(65557)..=data.len() - 22)
        .rev()
        .find(|&i| data[i..i + 4] == [0x50, 0x4b, 5, 6])
        .context("ZIP end record missing")?;
    let mut tail = CheckpointBytes {
        data,
        position: end + 4,
    };
    ensure!(
        tail.number(2)? == 0 && tail.number(2)? == 0,
        "multi-disk ZIP unsupported"
    );
    let entries = tail.number(2)?;
    ensure!(
        entries > 0 && entries < 4096 && tail.number(2)? == entries,
        "ZIP entry count"
    );
    let directory_bytes = tail.number(4)?;
    let directory_offset = tail.number(4)?;
    let comment = tail.number(2)?;
    tail.take(comment)?;
    ensure!(tail.position == data.len(), "trailing ZIP bytes");
    let directory_end = directory_offset
        .checked_add(directory_bytes)
        .context("ZIP directory overflow")?;
    ensure!(directory_end <= end, "ZIP directory exceeds end record");
    if directory_end != end {
        let mut zip64 = CheckpointBytes {
            data,
            position: directory_end,
        };
        zip64.signature(0x06064b50)?;
        ensure!(zip64.number(8)? == 44, "ZIP64 record length");
        zip64.take(4)?;
        ensure!(
            zip64.number(4)? == 0 && zip64.number(4)? == 0,
            "ZIP64 disk count"
        );
        ensure!(
            zip64.number(8)? == entries && zip64.number(8)? == entries,
            "ZIP64 entry count mismatch"
        );
        ensure!(
            zip64.number(8)? == directory_bytes && zip64.number(8)? == directory_offset,
            "ZIP64 directory mismatch"
        );
        zip64.signature(0x07064b50)?;
        ensure!(
            zip64.number(4)? == 0 && zip64.number(8)? == directory_end && zip64.number(4)? == 1,
            "ZIP64 locator mismatch"
        );
        ensure!(zip64.position == end, "ZIP64 trailer length");
    }
    let mut directory = CheckpointBytes {
        data: &data[..directory_end],
        position: directory_offset,
    };
    let mut result = BTreeMap::new();
    let mut occupied = Vec::new();
    for _ in 0..entries {
        directory.signature(0x02014b50)?;
        directory.take(4)?;
        let flags = directory.number(2)?;
        ensure!(
            flags & !0x808 == 0 && directory.number(2)? == 0,
            "compressed or encrypted ZIP member"
        );
        directory.take(4)?;
        let crc = directory.number(4)?;
        let bytes = directory.number(4)?;
        ensure!(directory.number(4)? == bytes, "stored ZIP size mismatch");
        let name_len = directory.number(2)?;
        let extra_len = directory.number(2)?;
        let comment_len = directory.number(2)?;
        ensure!(directory.number(2)? == 0, "ZIP member on another disk");
        directory.take(6)?;
        let local_offset = directory.number(4)?;
        let name = std::str::from_utf8(directory.take(name_len)?)?.to_owned();
        ensure!(
            !name.is_empty()
                && name
                    .split('/')
                    .all(|p| !p.is_empty() && p != "." && p != ".." && !p.contains('\\')),
            "unsafe ZIP member name"
        );
        ensure!(extra_len == 0, "unsupported central ZIP extra fields");
        directory.take(comment_len)?;
        let mut local = CheckpointBytes {
            data: &data[..directory_offset],
            position: local_offset,
        };
        local.signature(0x04034b50)?;
        local.take(2)?;
        ensure!(
            local.number(2)? == flags && local.number(2)? == 0,
            "ZIP local flags/method mismatch"
        );
        local.take(4)?;
        let local_crc = local.number(4)?;
        let compressed = local.number(4)?;
        let uncompressed = local.number(4)?;
        let local_name_len = local.number(2)?;
        let local_extra_len = local.number(2)?;
        ensure!(
            local.take(local_name_len)? == name.as_bytes(),
            "ZIP local name mismatch"
        );
        let extra = local.take(local_extra_len)?;
        if !extra.is_empty() {
            let mut padding = CheckpointBytes {
                data: extra,
                position: 0,
            };
            ensure!(
                padding.number(2)? == 0x4246,
                "unsupported local ZIP extra field"
            );
            let count = padding.number(2)?;
            ensure!(
                padding.take(count)?.iter().all(|&b| b == b'Z') && padding.position == extra.len(),
                "invalid ZIP alignment padding"
            );
        }
        let start = local.position;
        let payload = local.take(bytes)?;
        let stop = local.position;
        let mut computed = !0u32;
        for &byte in payload {
            computed ^= u32::from(byte);
            for _ in 0..8 {
                computed = (computed >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(computed & 1));
            }
        }
        ensure!(
            (!computed) as usize == crc,
            "ZIP payload checksum mismatch: {name}"
        );
        if flags & 8 != 0 {
            ensure!(
                local_crc == 0 && compressed == 0 && uncompressed == 0,
                "ZIP descriptor local fields"
            );
            local.signature(0x08074b50)?;
            ensure!(
                local.number(4)? == crc && local.number(4)? == bytes && local.number(4)? == bytes,
                "ZIP data descriptor mismatch"
            );
        } else {
            ensure!(
                local_crc == crc && compressed == bytes && uncompressed == bytes,
                "ZIP local size/checksum mismatch"
            );
        }
        occupied.push(local_offset..local.position);
        ensure!(
            result.insert(name, start..stop).is_none(),
            "duplicate ZIP entry"
        );
    }
    ensure!(
        directory.position == directory_end,
        "ZIP directory size mismatch"
    );
    occupied.sort_by_key(|r| r.start);
    ensure!(
        occupied.first().is_some_and(|r| r.start == 0)
            && occupied.windows(2).all(|w| w[0].end == w[1].start)
            && occupied.last().is_some_and(|r| r.end == directory_offset),
        "ZIP member overlap or unindexed bytes"
    );
    Ok(result)
}

#[derive(Clone)]
enum CheckpointValue {
    Mark,
    Integer(usize),
    Float,
    String(String),
    Global(String),
    Tuple(Vec<std::rc::Rc<CheckpointValue>>),
    List(Vec<std::rc::Rc<CheckpointValue>>),
    Dictionary(BTreeMap<String, std::rc::Rc<CheckpointValue>>),
    False,
    True,
    None,
    /// Storage key, element count and element bytes (4 for `FloatStorage`, 8 for `LongStorage`).
    Storage(String, usize, usize),
    /// A tensor over a `FloatStorage` (`true`) or another storage type.
    Tensor(StoredTensor, bool),
}

impl CheckpointValue {
    fn text(&self) -> Result<&str> {
        if let Self::String(s) = self {
            Ok(s)
        } else {
            bail!("pickle expected string")
        }
    }
    fn integer(&self) -> Result<usize> {
        if let Self::Integer(i) = self {
            Ok(*i)
        } else {
            bail!("pickle expected integer")
        }
    }
    fn tuple(&self) -> Result<&[std::rc::Rc<Self>]> {
        if let Self::Tuple(v) = self {
            Ok(v)
        } else {
            bail!("pickle expected tuple")
        }
    }
    fn dictionary(&self) -> Result<&BTreeMap<String, std::rc::Rc<Self>>> {
        if let Self::Dictionary(v) = self {
            Ok(v)
        } else {
            bail!("pickle expected dictionary")
        }
    }
    /// A dictionary key: a string, or an integer in decimal.
    fn key(&self) -> Result<String> {
        match self {
            Self::String(s) => Ok(s.clone()),
            Self::Integer(i) => Ok(i.to_string()),
            _ => bail!("pickle dictionary key is neither string nor integer"),
        }
    }
}

struct CheckpointPickle<'a> {
    bytes: CheckpointBytes<'a>,
    stack: Vec<std::rc::Rc<CheckpointValue>>,
    memo: BTreeMap<usize, std::rc::Rc<CheckpointValue>>,
    entries: &'a BTreeMap<String, std::ops::Range<usize>>,
    prefix: &'a str,
    /// Storage files referenced by tensors, including storages shared by views.
    consumed: BTreeSet<String>,
    /// Root key whose dictionary is the state; `None` takes the root itself.
    select: Option<&'a str>,
}

impl CheckpointPickle<'_> {
    fn pop(&mut self) -> Result<std::rc::Rc<CheckpointValue>> {
        self.stack.pop().context("pickle stack underflow")
    }
    fn marked(&mut self) -> Result<Vec<std::rc::Rc<CheckpointValue>>> {
        let index = self
            .stack
            .iter()
            .rposition(|v| matches!(**v, CheckpointValue::Mark))
            .context("pickle MARK missing")?;
        let values = self.stack.split_off(index + 1);
        self.stack.pop();
        Ok(values)
    }
    fn reduce(&mut self) -> Result<CheckpointValue> {
        use CheckpointValue as V;
        let args = self.pop()?;
        let args = args.tuple()?;
        let callable = self.pop()?;
        let V::Global(tag) = &*callable else {
            bail!("pickle REDUCE callable")
        };
        if tag == "collections.OrderedDict" {
            ensure!(args.is_empty(), "OrderedDict constructor arguments");
            return Ok(V::Dictionary(BTreeMap::new()));
        }
        ensure!(
            tag == "torch._utils._rebuild_tensor_v2" && args.len() == 6,
            "unsupported tensor constructor"
        );
        let V::Storage(storage, count, width) = &*args[0] else {
            bail!("tensor storage missing")
        };
        ensure!(
            matches!(*args[4], V::False) && args[5].dictionary()?.is_empty(),
            "tensor grad/hooks unsupported"
        );
        let offset = args[1].integer()?;
        let shape = args[2]
            .tuple()?
            .iter()
            .map(|v| v.integer())
            .collect::<Result<Vec<_>>>()?;
        let strides = args[3]
            .tuple()?
            .iter()
            .map(|v| v.integer())
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            shape.len() <= 8 && shape.len() == strides.len(),
            "tensor rank mismatch"
        );
        let mut elements = 1usize;
        for (&dim, &stride) in shape.iter().zip(&strides).rev() {
            ensure!(dim > 0 && stride == elements, "noncontiguous stored tensor");
            elements = elements
                .checked_mul(dim)
                .context("tensor element count overflow")?;
        }
        ensure!(
            offset + elements <= *count,
            "tensor storage offset/size mismatch"
        );
        let range = self
            .entries
            .get(&format!("{}data/{storage}", self.prefix))
            .context("tensor ZIP storage missing")?;
        self.consumed
            .insert(format!("{}data/{storage}", self.prefix));
        ensure!(
            range.len()
                == count
                    .checked_mul(*width)
                    .context("tensor byte count overflow")?,
            "tensor storage byte count mismatch"
        );
        let start = range.start + offset * width;
        Ok(V::Tensor(
            StoredTensor {
                shape,
                range: start..start + elements * width,
            },
            *width == 4,
        ))
    }
    fn persistent(&mut self) -> Result<CheckpointValue> {
        use CheckpointValue as V;
        let value = self.pop()?;
        let fields = value.tuple()?;
        ensure!(
            fields.len() == 5 && fields[0].text()? == "storage",
            "unsupported persistent ID"
        );
        let width = match &*fields[1] {
            V::Global(s) if s == "torch.FloatStorage" => 4,
            V::Global(s) if s == "torch.LongStorage" => 8,
            _ => bail!("unsupported storage type"),
        };
        let name = fields[2].text()?;
        ensure!(
            !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit()),
            "invalid storage key"
        );
        ensure!(
            fields[3].text()? == "cpu" || fields[3].text()? == "cuda:0",
            "unsupported stored location tag"
        );
        Ok(V::Storage(name.to_owned(), fields[4].integer()?, width))
    }
    fn set_items(&mut self, multiple: bool) -> Result<()> {
        let values = if multiple {
            self.marked()?
        } else {
            let value = self.pop()?;
            vec![self.pop()?, value]
        };
        ensure!(values.len().is_multiple_of(2), "pickle key/value count");
        let mut map = self.pop()?.dictionary()?.clone();
        for pair in values.as_chunks::<2>().0.iter() {
            ensure!(
                map.insert(pair[0].key()?, pair[1].clone()).is_none(),
                "duplicate pickle dictionary key"
            );
        }
        self.stack
            .push(std::rc::Rc::new(CheckpointValue::Dictionary(map)));
        Ok(())
    }
    fn parse(mut self) -> Result<(BTreeMap<String, StoredTensor>, BTreeSet<String>)> {
        use CheckpointValue as V;
        use std::rc::Rc;
        ensure!(
            self.bytes.take(2)? == [0x80, 2],
            "checkpoint requires pickle protocol 2"
        );
        loop {
            ensure!(
                self.stack.len() < 8192 && self.memo.len() < 8192,
                "pickle metadata capacity"
            );
            let opcode = u8::try_from(self.bytes.number(1)?)?;
            let value = match opcode {
                b'(' => Some(V::Mark),
                b')' => Some(V::Tuple(Vec::new())),
                b'}' => Some(V::Dictionary(BTreeMap::new())),
                b'K' => Some(V::Integer(self.bytes.number(1)?)),
                b'M' => Some(V::Integer(self.bytes.number(2)?)),
                b'J' => {
                    let i = self.bytes.number(4)?;
                    ensure!(i <= i32::MAX as usize, "negative pickle integer");
                    Some(V::Integer(i))
                }
                0x89 => Some(V::False),
                0x88 => Some(V::True),
                b'N' => Some(V::None),
                b'G' => {
                    self.bytes.take(8)?;
                    Some(V::Float)
                }
                b']' => Some(V::List(Vec::new())),
                b'a' | b'e' => {
                    let items = if opcode == b'a' {
                        vec![self.pop()?]
                    } else {
                        self.marked()?
                    };
                    let V::List(list) = &*self.pop()? else {
                        bail!("pickle APPEND target is not a list")
                    };
                    let mut list = list.clone();
                    list.extend(items);
                    Some(V::List(list))
                }
                b'X' => {
                    let len = self.bytes.number(4)?;
                    Some(V::String(
                        std::str::from_utf8(self.bytes.take(len)?)?.to_owned(),
                    ))
                }
                b'c' => {
                    let mut names = Vec::new();
                    for _ in 0..2 {
                        let start = self.bytes.position;
                        while self.bytes.number(1)? != usize::from(b'\n') {}
                        names.push(std::str::from_utf8(
                            &self.bytes.data[start..self.bytes.position - 1],
                        )?);
                    }
                    let name = names.join(".");
                    ensure!(
                        [
                            "collections.OrderedDict",
                            "torch.FloatStorage",
                            "torch.LongStorage",
                            "torch._utils._rebuild_tensor_v2"
                        ]
                        .contains(&name.as_str()),
                        "unsupported pickle GLOBAL {name}"
                    );
                    Some(V::Global(name))
                }
                b't' => Some(V::Tuple(self.marked()?)),
                0x85 => Some(V::Tuple(vec![self.pop()?])),
                0x86 => {
                    let second = self.pop()?;
                    let first = self.pop()?;
                    Some(V::Tuple(vec![first, second]))
                }
                0x87 => {
                    let third = self.pop()?;
                    let second = self.pop()?;
                    let first = self.pop()?;
                    Some(V::Tuple(vec![first, second, third]))
                }
                b'R' => Some(self.reduce()?),
                b'Q' => Some(self.persistent()?),
                b'q' | b'r' => {
                    let index = self.bytes.number(if opcode == b'q' { 1 } else { 4 })?;
                    ensure!(
                        index < 8192
                            && self
                                .memo
                                .insert(
                                    index,
                                    self.stack
                                        .last()
                                        .context("pickle memo stack empty")?
                                        .clone()
                                )
                                .is_none(),
                        "pickle memo index overwrite/overflow"
                    );
                    None
                }
                b'h' | b'j' => {
                    let index = self.bytes.number(if opcode == b'h' { 1 } else { 4 })?;
                    let value = self
                        .memo
                        .get(&index)
                        .context("pickle memo reference missing")?;
                    ensure!(
                        !matches!(
                            **value,
                            V::Dictionary(_)
                                | V::List(_)
                                | V::Tensor(..)
                                | V::Storage(..)
                                | V::Mark
                        ),
                        "mutable pickle alias unsupported"
                    );
                    self.stack.push(value.clone());
                    None
                }
                b'u' | b's' => {
                    self.set_items(opcode == b'u')?;
                    None
                }
                b'b' => {
                    let state = self.pop()?;
                    let state = state.dictionary()?;
                    ensure!(state.len() == 1, "unsupported pickle BUILD state");
                    let metadata = state
                        .get("_metadata")
                        .context("state metadata missing")?
                        .dictionary()?;
                    for (module, value) in metadata {
                        let value = value
                            .dictionary()
                            .with_context(|| format!("unsupported module metadata for {module}"))?;
                        let version = value
                            .get("version")
                            .with_context(|| format!("module {module} version missing"))?
                            .integer()
                            .with_context(|| format!("unsupported module metadata for {module}"))?;
                        ensure!(
                            value.len() == 1 && matches!(version, 1 | 2),
                            "unsupported module metadata for {module}: version {version}"
                        );
                    }
                    self.stack
                        .last()
                        .context("BUILD target missing")?
                        .dictionary()?;
                    None
                }
                b'.' => {
                    ensure!(
                        self.stack.len() == 1 && self.bytes.position == self.bytes.data.len(),
                        "pickle trailing stack/data"
                    );
                    let root = self.pop()?;
                    let state = match self.select {
                        Some(key) => root
                            .dictionary()?
                            .get(key)
                            .with_context(|| format!("checkpoint root lacks {key}"))?
                            .clone(),
                        None => root,
                    };
                    let mut tensors = BTreeMap::new();
                    let mut storage_ranges = BTreeSet::new();
                    for (name, value) in state.dictionary()? {
                        let V::Tensor(tensor, float) = &**value else {
                            bail!("non-tensor state entry {name}")
                        };
                        ensure!(*float, "state entry {name} is not a FloatStorage tensor");
                        ensure!(
                            storage_ranges.insert((tensor.range.start, tensor.range.end)),
                            "aliased tensor storage"
                        );
                        tensors.insert(name.clone(), tensor.clone());
                    }
                    ensure!(!tensors.is_empty(), "empty state dictionary");
                    return Ok((tensors, self.consumed));
                }
                _ => bail!(
                    "unsupported pickle opcode 0x{opcode:02x} at {}",
                    self.bytes.position - 1
                ),
            };
            if let Some(value) = value {
                self.stack.push(Rc::new(value));
            }
        }
    }
}

fn stored_zip_tensors(data: &[u8], select: Option<&str>) -> Result<BTreeMap<String, StoredTensor>> {
    let entries = stored_zip_entries(data)?;
    let pickle_names: Vec<_> = entries
        .keys()
        .filter(|s| s.ends_with("/data.pkl"))
        .collect();
    ensure!(pickle_names.len() == 1, "ZIP requires one data.pkl");
    let name = pickle_names[0];
    let prefix = name
        .strip_suffix("data.pkl")
        .context("pickle path suffix")?;
    for (suffix, expected) in [
        ("byteorder", b"little".as_slice()),
        ("version", b"3\n".as_slice()),
        (".format_version", b"1".as_slice()),
        (".storage_alignment", b"64".as_slice()),
    ] {
        let range = match entries.get(&format!("{prefix}{suffix}")) {
            Some(range) => range.clone(),
            None => {
                ensure!(
                    suffix == ".format_version" || suffix == ".storage_alignment",
                    "ZIP metadata missing"
                );
                continue;
            }
        };
        ensure!(&data[range] == expected, "unsupported ZIP {suffix}");
    }
    let range = entries[name].clone();
    ensure!(
        range.len() <= 16 * 1024 * 1024,
        "pickle metadata exceeds 16 MiB"
    );
    let parser = CheckpointPickle {
        bytes: CheckpointBytes {
            data: &data[range],
            position: 0,
        },
        stack: Vec::new(),
        memo: BTreeMap::new(),
        entries: &entries,
        consumed: BTreeSet::new(),
        prefix,
        select,
    };
    let (tensors, consumed) = parser.parse()?;
    let allowed: BTreeSet<_> = [
        "data.pkl",
        "byteorder",
        "version",
        ".format_version",
        ".storage_alignment",
        ".data/serialization_id",
    ]
    .map(|s| format!("{prefix}{s}"))
    .into_iter()
    .collect();
    ensure!(
        entries
            .iter()
            .all(|(name, _)| allowed.contains(name) || consumed.contains(name)),
        "unconsumed ZIP entries"
    );
    let id = entries
        .get(&format!("{prefix}.data/serialization_id"))
        .with_context(|| format!("stored-ZIP member {prefix}.data/serialization_id missing"))?;
    let id = &data[id.clone()];
    ensure!(
        !id.is_empty() && id.iter().all(u8::is_ascii_digit),
        "invalid serialization ID"
    );
    Ok(tensors)
}

#[cfg(test)]
pub(crate) fn tar_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut data = Vec::new();
    let header = |name: &str, size: usize, typeflag: u8, out: &mut Vec<u8>| {
        out.extend(std::iter::repeat_n(0u8, 512));
        let start = out.len() - 512;
        out[start..start + name.len()].copy_from_slice(name.as_bytes());
        let octal = format!("{size:011o}\0");
        out[start + 124..start + 136].copy_from_slice(octal.as_bytes());
        out[start + 156] = typeflag;
        out[start + 257..262].copy_from_slice(b"ustar");
    };
    for (name, value) in members {
        header(name, value.len(), b'0', &mut data);
        data.extend_from_slice(value);
        data.extend(std::iter::repeat_n(
            0u8,
            value.len().div_ceil(512) * 512 - value.len(),
        ));
    }
    data.extend(std::iter::repeat_n(0u8, 1024));
    data
}

#[cfg(test)]
#[path = "checkpoint_gguf_tests.rs"]
mod gguf_tests;
#[cfg(test)]
#[path = "checkpoint_stored_zip_tests.rs"]
mod stored_zip_tests;

#[cfg(test)]
#[path = "checkpoint_hyperflow_manifest_tests.rs"]
mod hyperflow_manifest_tests;

#[cfg(test)]
#[path = "checkpoint_image_manifest_tests.rs"]
mod image_manifest_tests;
