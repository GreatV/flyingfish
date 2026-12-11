#[cfg(any(feature = "cuda", feature = "rocm", test))]
use super::glm5_next::{GLM_HC_ATTN_FN, GLM_HC_FFN_FN};
use super::{MappedCheckpoint, glm5_next::GLM_DSA_INDEX_GATE};
use anyhow::{Context, Result, ensure};
use safetensors::Dtype;
use std::collections::BTreeMap;

mod h3;
mod multimodal;
mod text;

pub(crate) use self::h3::minimax_h3_expected;
#[cfg(test)]
pub(crate) use self::h3::{magi2_preview_expected, minimax_h3_image_expected};

/// Layer name prefixes of the published checkpoints.
const LAYER_PREFIXES: [&str; 12] = [
    "model.layers.",
    "model.language_model.layers.",
    "language_model.layers.",
    "layers.",
    "model.decoder.layers.",
    "model.encoder.language_model.layers.",
    "lm.layers.",
    "transformer_blocks.",
    "block.layers.",
    "language_model.model.L_module.layers.",
    "language_model.model.H_module.layers.",
    "vision_encoder.model.encoder.layers.",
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

pub(super) fn planned_bytes(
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

pub(super) fn put(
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
    fp8: Option<crate::numerics::fp8::Fp8ScaleLayout>,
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

pub(super) fn projection_scoped(
    expected: &mut BTreeMap<String, ExpectedTensor>,
    base: String,
    n: usize,
    k: usize,
    fp8: Option<crate::numerics::fp8::Fp8ScaleLayout>,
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

pub(super) fn tensor_bytes(dtype: Dtype, shape: &[usize]) -> Result<usize> {
    let bits = shape.iter().try_fold(dtype.bitsize(), |n, &d| {
        n.checked_mul(d).context("tensor size overflow")
    })?;
    ensure!(bits % 8 == 0, "tensor size is not a byte multiple");
    Ok(bits / 8)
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
    pub quant: Option<crate::format::gguf::GgmlType>,
    /// The GGUF source rows are the two halves of the official tensor in the opposite order (fused gate+up).
    pub swap_halves: bool,
}

impl TensorEntry {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn file_offset(&self, name: &str, first: usize, len: usize) -> Result<u64> {
        let [begin, end] = self.data_offsets;
        ensure!(
            end.checked_sub(begin) == Some(u64::try_from(self.bytes)?),
            "{name}: stored range {begin}..{end} disagrees with {} bytes",
            self.bytes
        );
        ensure!(
            first
                .checked_add(len)
                .is_some_and(|last| last <= self.bytes),
            "{name}: range {first}+{len} outside {} B",
            self.bytes
        );
        ensure!(
            self.data_start.checked_add(end).is_some(),
            "{name}: tensor end exceeds file offset range"
        );
        Ok(self.data_start + begin + u64::try_from(first)?)
    }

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

pub(crate) fn split_layer_role(name: &str) -> Result<(Option<u32>, String)> {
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
