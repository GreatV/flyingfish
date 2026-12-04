//! Qwen bindings and operators of the shared Engine.
use super::*;
use crate::backend::cuda::contracts::view;
use crate::backend::cuda::moe::route::ROUTE_LOGITS_WORKSPACE_BYTES;
use crate::backend::cuda::{
    attention_d256::{AttentionBindings, FullAttentionOps, FullAttentionPlan, PositionBindings},
    contracts::{RowDomain, Scratch, Tensor, TensorMut},
    flash::{Flash, Query, Score},
    gdn::{
        CUDA_GRID_YZ_MAX, GdnBindings, GdnConvWeights, GdnDecayWeights, GdnGateInput, GdnOps,
        GdnPlan,
    },
    linear::{BoundFfn, LayerLinearPlan, LinearWeightRef},
    ops::{CommonOpsRef, GatedRmsInput, ResidualRmsCapture, ResidualRmsInput, RmsMode, RmsOptions},
    weights::{StoredTensor, WeightCatalog},
};
/// The workspace alignment the default-chunk cap must preserve; the same value the budget call passes.
const CHUNK_ALIGNMENT: usize = 32;
/// The smallest capacity this binding admits.
pub(crate) const MIN_CAPACITY: usize = 32;
/// The default chunk is bounded by the largest alignment multiple at or under the CUDA gridDim.y/z limit the GDN prep pair launches rows on.
pub(super) fn default_chunk(admitted: usize) -> usize {
    admitted.min(CUDA_GRID_YZ_MAX as usize / CHUNK_ALIGNMENT * CHUNK_ALIGNMENT)
}

use crate::backend::cuda::cubin;
use crate::backend::cuda::decode::{
    CausalDecodeD512, CausalDecodeD512Input, GqaDecodeInput, RingDecode, RingDecodeInput,
    SlidingWindow,
};
use crate::backend::cuda::dsa::{
    DsaAppendInput, DsaAttentionInput, DsaIndexInput, DsaIndexOutput, DsaPlan,
};
use crate::backend::gpu::LaunchConfig;
use crate::backend::gpu::{CudaFunction, DevicePtr};
use crate::backend::{HcLayerWeights, HcRuntime, HcSublayerWeights};
use crate::gdn_plan::GdnPolicy;
use crate::work_layout::DsaRowLayout;
use crate::{
    linear_plan::LayerDequantPlan,
    model_spec::Mixer,
    op_contract::{AttentionLimits, ExecutionPhase, FullAttentionSpec, GdnSpec},
};
use std::collections::BTreeSet;

fn all_layers(trace: &Option<Target<'_>>) -> bool {
    trace.as_ref().is_some_and(|t| t.trace.all_layers)
}

fn debug_name(trace: &Option<Target<'_>>, layer: usize, point: &str) -> String {
    if all_layers(trace) {
        format!("{layer}.debug.{point}")
    } else {
        format!("debug.{point}")
    }
}

fn norm_mode(spec: &crate::model_spec::ModelSpec) -> RmsMode {
    match spec.architecture {
        crate::model_spec::Architecture::Gemma4
        | crate::model_spec::Architecture::EmbeddingGemma2 => RmsMode::Unrounded,
        crate::model_spec::Architecture::Flint | crate::model_spec::Architecture::Glm5Next => {
            RmsMode::Standard
        }
        _ => RmsMode::ZeroCentered,
    }
}

#[cfg(test)]
struct FlintWindowInputs<'a> {
    spec: &'a crate::model_spec::ModelSpec,
    layer: usize,
    sliding: bool,
    ring: usize,
    position: &'a CudaSlice<i32>,
    qkv: &'a CudaSlice<bf16>,
    attention: &'a CudaSlice<bf16>,
    kv: &'a Kv,
    sinks: &'a CudaSlice<bf16>,
}

#[cfg(test)]
fn capture_flint_window(
    stream: &Arc<CudaStream>,
    device_name: &str,
    inputs: FlintWindowInputs<'_>,
    capture: &Option<(Vec<usize>, Vec<usize>, PathBuf)>,
) -> Result<()> {
    let FlintWindowInputs {
        spec,
        layer,
        sliding,
        ring,
        position,
        qkv,
        attention,
        kv,
        sinks,
    } = inputs;
    let Some((layers, positions, directory)) = capture else {
        return Ok(());
    };
    if !layers.contains(&layer) {
        return Ok(());
    }
    let host_position = stream.clone_dtoh(position)?[0];
    ensure!(host_position >= 0, "negative Flint window position");
    let logical_position = host_position as usize;
    if !positions.contains(&logical_position) {
        return Ok(());
    }
    let logical_length = if sliding {
        (logical_position + 1).min(ring)
    } else {
        logical_position + 1
    };
    let first = (logical_position + 1 - logical_length) % ring;
    let ring_slots = (0..logical_length)
        .map(|offset| (first + offset) % ring)
        .collect::<Vec<_>>();
    let logical_positions = (logical_position + 1 - logical_length..=logical_position)
        .map(|position| position as f32)
        .collect::<Vec<_>>();
    let head_dim = spec.head_dim as usize;
    let q_heads = spec.q_heads as usize;
    let q_width = spec.q_width as usize;
    let kv_heads = spec.kv_heads as usize;
    let kv_values = ring * kv_heads * head_dim;
    let mut trace = Trace::default();
    trace.set_device(device_name)?;
    trace.add(
        "q".to_owned(),
        vec![q_heads, head_dim],
        stream
            .clone_dtoh(&qkv.slice(..q_width))?
            .into_iter()
            .map(bf16::to_f32)
            .collect(),
    )?;
    trace.add(
        "k".to_owned(),
        vec![kv_heads, ring, head_dim],
        stream
            .clone_dtoh(&kv.k.slice(..kv_values))?
            .into_iter()
            .map(bf16::to_f32)
            .collect(),
    )?;
    trace.add(
        "v".to_owned(),
        vec![kv_heads, ring, head_dim],
        stream
            .clone_dtoh(&kv.v.slice(..kv_values))?
            .into_iter()
            .map(bf16::to_f32)
            .collect(),
    )?;
    trace.add(
        "attention".to_owned(),
        vec![q_heads, head_dim],
        stream
            .clone_dtoh(&attention.slice(..q_width))?
            .into_iter()
            .map(bf16::to_f32)
            .collect(),
    )?;
    trace.add(
        "sinks".to_owned(),
        vec![q_heads],
        stream
            .clone_dtoh(sinks)?
            .into_iter()
            .map(bf16::to_f32)
            .collect(),
    )?;
    trace.add(
        "ring_slots".to_owned(),
        vec![logical_length],
        ring_slots.iter().map(|slot| *slot as f32).collect(),
    )?;
    trace.add(
        "logical_positions".to_owned(),
        vec![logical_length],
        logical_positions,
    )?;
    trace.add(
        "metadata".to_owned(),
        vec![5],
        vec![
            layer as f32,
            logical_position as f32,
            logical_length as f32,
            first as f32,
            u8::from(sliding) as f32,
        ],
    )?;
    std::fs::create_dir_all(directory)?;
    trace.save(&directory.join(format!(
        "layer{layer}_position{logical_position}.safetensors"
    )))?;
    Ok(())
}

fn require_qwen35_geometry(spec: &crate::model_spec::ModelSpec) -> Result<()> {
    use crate::model_spec::{Architecture, LinearFormat};
    let (hidden, intermediate, vocab, hq, hkv, layers, hv, format) = match spec.architecture {
        Architecture::Clover => anyhow::bail!("Clover canvas execution is not bound"),
        Architecture::Qwen35Text => {
            ensure!(
                matches!(
                    spec.linear_format,
                    LinearFormat::Bf16 | LinearFormat::Fp8E4m3Block { .. } | LinearFormat::NvFp4
                ),
                "hybrid engine does not implement linear_format={:?} for {:?}",
                spec.linear_format,
                spec.architecture
            );
            ensure!(
                spec.head_dim == 256
                    && spec.gdn.as_ref().is_some_and(|g| {
                        g.key_head_dim == 128
                            && g.value_head_dim == 128
                            && g.conv_kernel == 4
                            && g.value_heads.is_multiple_of(g.key_heads)
                    }),
                "hybrid engine requires head_dim 256 and 128-wide GDN heads"
            );
            (
                spec.hidden,
                spec.intermediate,
                spec.vocab,
                spec.q_heads,
                spec.kv_heads,
                spec.layers.len() as u32,
                spec.gdn.as_ref().map(|g| g.value_heads).unwrap_or(0),
                spec.linear_format,
            )
        }
        Architecture::MiniCpmV47 => {
            ensure!(
                matches!(
                    spec.linear_format,
                    LinearFormat::Bf16 | LinearFormat::Fp8E4m3Channel
                ),
                "hybrid engine does not implement linear_format={:?} for {:?}",
                spec.linear_format,
                spec.architecture
            );
            (2048, 512, 248144, 16, 2, 40, 32, spec.linear_format)
        }
        Architecture::Llama
        | Architecture::Qwen3
        | Architecture::Flint
        | Architecture::Glm5Next
        | Architecture::LoopVl
        | Architecture::Gemma4
        | Architecture::EmbeddingGemma2
        | Architecture::DiffusionGemma
        | Architecture::Qwen3Vl => anyhow::bail!(
            "hybrid engine does not implement architecture={:?}",
            spec.architecture
        ),
        Architecture::DeepseekV41 => anyhow::bail!(
            "hybrid engine does not implement architecture={:?}",
            spec.architecture
        ),
    };
    for (name, value, expected) in [
        ("hidden_size", spec.hidden, hidden),
        ("intermediate_size", spec.intermediate, intermediate),
        ("vocab_size", spec.vocab, vocab),
        ("num_attention_heads", spec.q_heads, hq),
        ("num_key_value_heads", spec.kv_heads, hkv),
        ("head_dim", spec.head_dim, 256),
        ("q_width", spec.q_width, hq * 256),
        ("max_position_embeddings", spec.max_position, 262144),
        ("rotary_dim", spec.rotary_dim, 64),
    ] {
        ensure!(
            value == expected,
            "hybrid engine does not implement {name}={value}"
        );
    }
    ensure!(
        spec.layers.len() == layers as usize,
        "hybrid engine does not implement num_hidden_layers={}",
        spec.layers.len()
    );
    ensure!(
        spec.rms_eps == 1e-6,
        "hybrid engine does not implement rms_norm_eps={}",
        spec.rms_eps
    );
    ensure!(
        spec.rope_theta == 1e7,
        "hybrid engine does not implement rope_theta={}",
        spec.rope_theta
    );
    ensure!(
        spec.linear_format == format,
        "hybrid engine does not implement linear_format={:?} for {:?}",
        spec.linear_format,
        spec.architecture
    );
    let gdn = spec
        .gdn
        .as_ref()
        .context("hybrid engine does not implement gdn=None")?;
    for (name, value, expected) in [
        ("linear_num_key_heads", gdn.key_heads, 16),
        ("linear_num_value_heads", gdn.value_heads, hv),
        ("linear_key_head_dim", gdn.key_head_dim, 128),
        ("linear_value_head_dim", gdn.value_head_dim, 128),
        ("linear_conv_kernel_dim", gdn.conv_kernel, 4),
    ] {
        ensure!(
            value == expected,
            "hybrid engine does not implement {name}={value}"
        );
    }
    Ok(())
}

fn require_glm_geometry(spec: &crate::model_spec::ModelSpec) -> Result<()> {
    use crate::model_spec::{Architecture, LinearFormat};
    ensure!(
        spec.architecture == Architecture::Glm5Next,
        "GLM runtime received architecture={:?}",
        spec.architecture
    );
    let glm = spec
        .glm5_next
        .as_ref()
        .context("GLM-5.3 geometry missing")?;
    for (name, value, expected) in [
        ("hidden_size", spec.hidden, 4096),
        ("intermediate_size", spec.intermediate, 12288),
        ("vocab_size", spec.vocab, 154_880),
        ("num_attention_heads", spec.q_heads, 64),
        ("num_key_value_heads", spec.kv_heads, 64),
        ("head_dim", spec.head_dim, 256),
        ("q_width", spec.q_width, 16_384),
        ("max_position_embeddings", spec.max_position, 1_048_576),
        ("rotary_dim", spec.rotary_dim, 0),
    ] {
        ensure!(value == expected, "GLM runtime implements {name}={value}");
    }
    ensure!(
        spec.layers.len() == 45,
        "GLM runtime implements {} layers",
        spec.layers.len()
    );
    ensure!(
        spec.rms_eps == 1e-5,
        "GLM runtime implements rms_norm_eps={}",
        spec.rms_eps
    );
    ensure!(
        spec.rope_theta == 1.0,
        "GLM runtime implements rope_theta={}",
        spec.rope_theta
    );
    ensure!(
        spec.linear_format == LinearFormat::fp8_block([128, 128], safetensors::Dtype::F32)?,
        "GLM runtime implements linear_format={:?}",
        spec.linear_format
    );
    let moe = spec.moe.context("GLM MoE geometry missing")?;
    ensure!(
        moe.experts == 288
            && moe.experts_per_tok == 8
            && moe.expert_intermediate == 2048
            && moe.shared_intermediate == 2048
            && moe.score == crate::model_spec::RouterScore::Sigmoid
            && !moe.shared_gate,
        "GLM runtime implements MoE geometry {moe:?}"
    );
    let gdn = spec.gdn.context("GLM KDA geometry missing")?;
    ensure!(
        gdn.key_heads == 64
            && gdn.value_heads == 64
            && gdn.key_head_dim == 128
            && gdn.value_head_dim == 128
            && gdn.conv_kernel == 4,
        "GLM runtime implements KDA geometry {gdn:?}"
    );
    ensure!(
        glm.dense_layers == 3
            && glm.nextn_layers == 1
            && glm.hc_mult == 4
            && glm.hc_sinkhorn_iters == 20
            && glm.hc_eps == 1e-6
            && glm.q_lora_rank == 1536
            && glm.kv_lora_rank == 512
            && glm.qk_nope_head_dim == 256
            && glm.v_head_dim == 256
            && glm.index_heads == 32
            && glm.index_head_dim == 128
            && glm.index_topk == 2048
            && glm.index_kpool == 4
            && glm.gate_lower_bound == -5.0
            && glm.swiglu_limit == 10.0
            && glm.routed_scaling_factor == 2.5,
        "GLM runtime implements text geometry {glm:?}"
    );
    crate::op_contract::DsaSpec::from_model(spec)?.validate()?;
    ensure!(
        spec.layers
            .iter()
            .enumerate()
            .all(|(layer, plan)| plan.mixer
                == if (layer + 1).is_multiple_of(4) {
                    Mixer::FullAttention
                } else {
                    Mixer::Gdn
                }),
        "GLM runtime implements the published KDA/DSA schedule"
    );
    Ok(())
}

fn require_flint_geometry(spec: &crate::model_spec::ModelSpec) -> Result<()> {
    use crate::model_spec::{Architecture, FfnKind, LinearFormat, Mixer};
    ensure!(
        spec.architecture == Architecture::Flint
            && spec.hidden == 2048
            && spec.intermediate == 6144
            && spec.vocab == 150144
            && spec.q_heads == 32
            && spec.kv_heads == 4
            && spec.head_dim == 128
            && spec.q_width == 4096
            && spec.max_position == 262144
            && spec.rms_eps == 1e-6
            && spec.rope_theta == 10000.0
            && spec.rotary_dim == 128
            && spec.linear_format == LinearFormat::Bf16
            && spec.gdn.is_none()
            && spec.vision.is_none(),
        "unsupported Flint engine geometry: {spec:?}"
    );
    ensure!(spec.layers.len() == 49, "unsupported Flint layer count");
    ensure!(
        spec.layers.iter().enumerate().all(|(i, layer)| {
            layer.mixer == Mixer::FullAttention
                && layer.state_index as usize == i
                && (layer.rope || layer.sliding_window.is_none())
        }),
        "unsupported Flint layer plan"
    );
    ensure!(
        spec.layers
            .iter()
            .filter(|layer| layer.ffn == FfnKind::Dense)
            .count()
            == 2
            && spec
                .layers
                .iter()
                .filter(|layer| layer.ffn == FfnKind::Moe)
                .count()
                == 47,
        "unsupported Flint FFN layer plan"
    );
    let moe = spec.moe.context("Flint MoE geometry missing")?;
    ensure!(
        moe.experts == 256
            && moe.experts_per_tok == 6
            && moe.expert_intermediate == 512
            && moe.shared_intermediate == 1024
            && moe.score == crate::model_spec::RouterScore::Sigmoid
            && !moe.shared_gate,
        "unsupported Flint MoE geometry: {moe:?}"
    );
    Ok(())
}

fn take_glm_hc_weights(
    catalog: &mut WeightCatalog,
    spec: &crate::model_spec::ModelSpec,
) -> Result<Vec<HcLayerWeights>> {
    let mut weights = Vec::with_capacity(spec.layers.len());
    let hidden = spec.hidden as usize;
    for layer in 0..spec.layers.len() {
        let prefix = format!("model.language_model.layers.{layer}");
        let mut take = |suffix: &str, dtype: safetensors::Dtype, shape: &[usize]| {
            let name = format!("{prefix}.{suffix}");
            let entry = catalog
                .manifest
                .entries
                .get(&name)
                .with_context(|| format!("missing GLM mHC tensor {name}"))?;
            ensure!(
                entry.dtype == dtype && entry.shape == shape,
                "GLM mHC tensor mismatch {name}: dtype={:?} shape={:?}",
                entry.dtype,
                entry.shape
            );
            match catalog.tensors.remove(&name) {
                Some(StoredTensor::Bytes(value)) => Ok(value),
                _ => anyhow::bail!("GLM mHC tensor is not uploaded native bytes: {name}"),
            }
        };
        let mut sublayer = |base: &str| -> Result<HcSublayerWeights> {
            Ok(HcSublayerWeights {
                fn_w: take(
                    &format!("{base}{}", crate::checkpoint::GLM_HC_FN_SUFFIX),
                    safetensors::Dtype::BF16,
                    &[24, 4 * hidden],
                )?,
                base: take(
                    &format!("{base}{}", crate::checkpoint::GLM_HC_BASE_SUFFIX),
                    safetensors::Dtype::F32,
                    &[24],
                )?,
                scale: take(
                    &format!("{base}{}", crate::checkpoint::GLM_HC_SCALE_SUFFIX),
                    safetensors::Dtype::F32,
                    &[3],
                )?,
            })
        };
        weights.push(HcLayerWeights {
            attn: sublayer(crate::checkpoint::GLM_HC_ATTN)?,
            ffn: sublayer(crate::checkpoint::GLM_HC_FFN)?,
        });
    }
    Ok(weights)
}

pub(super) struct GlmDsaOutputs {
    pub(super) packed: CudaSlice<bf16>,
    pub(super) selected: CudaSlice<i32>,
    pub(super) scores: CudaSlice<f32>,
    pub(super) margins: CudaSlice<f32>,
    pub(super) indices: CudaSlice<i32>,
}

impl GlmDsaOutputs {
    pub(super) fn new(rows: usize, s: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            packed: s.alloc_zeros(rows * 257)?,
            selected: s.alloc_zeros(rows * 512)?,
            scores: s.alloc_zeros(rows * 512)?,
            margins: s.alloc_zeros(rows)?,
            indices: s.alloc_zeros(rows * 2051)?,
        })
    }

    fn pack_index(
        &mut self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<bf16>,
        starts: [usize; 2],
        rows: usize,
    ) -> Result<()> {
        for (column, start) in starts.into_iter().enumerate() {
            super::super::copy::columns(
                stream,
                &input.slice(start..start + rows * 128),
                &mut self.packed,
                super::super::copy::Rect {
                    rows,
                    width: 128,
                    src_pitch: 128,
                    src_col: 0,
                    dst_pitch: 257,
                    dst_col: column * 128,
                },
            )?;
        }
        Ok(())
    }
}

fn require_gemma_geometry(spec: &crate::model_spec::ModelSpec) -> Result<()> {
    ensure!(
        matches!(
            spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        ) && spec.linear_format == crate::model_spec::LinearFormat::Bf16
            && spec.moe.is_none()
            && spec.gdn.is_none()
            && matches!(spec.per_layer_input, None | Some(256) | Some(512)),
        "unsupported Gemma 4 execution geometry"
    );
    let mut full_kv_heads = None;
    for layer in &spec.layers {
        let g = layer
            .geometry
            .as_ref()
            .context("Gemma 4 layer geometry missing")?;
        let full = g.head_dim == 512;
        let kv_heads = g.kv_heads.unwrap_or(spec.kv_heads);
        let pairs = if full && spec.architecture != crate::model_spec::Architecture::EmbeddingGemma2
        {
            64
        } else if full {
            256
        } else {
            128
        };
        if full {
            if let Some(expected) = full_kv_heads {
                ensure!(
                    kv_heads == expected,
                    "unsupported Gemma 4 layer geometry: {g:?}"
                );
            } else {
                full_kv_heads = Some(kv_heads);
            }
        }
        ensure!(
            (full || g.head_dim == 256)
                && kv_heads > 0
                && spec.q_heads.is_multiple_of(kv_heads)
                && layer.sliding_window.is_some() != full
                && layer.mixer == Mixer::FullAttention
                && g.intermediate > 0
                && g.rope.pair_stride == g.head_dim / 2
                && g.rope.denominator == g.head_dim
                && g.rope.pairs == pairs,
            "unsupported Gemma 4 layer geometry: {g:?}"
        );
    }
    Ok(())
}

struct GemmaOps {
    scaled_embed: CudaFunction,
    softcap: CudaFunction,
    softcap_argmax: CudaFunction,
    gated_activation: CudaFunction,
    rope: CudaFunction,
    ring_decode: RingDecode,
    causal_decode_d512: CausalDecodeD512,
    shared_rope: CudaFunction,
    branch_add: CudaFunction,
    rope_tables: [CudaSlice<bf16>; 2],
    embedding_projection: Option<(Tensor<bf16, 2>, CudaFunction)>,
    embedding_normalize: Option<CudaFunction>,
    ple: Option<PerLayerInputs>,
    #[cfg(test)]
    logits: CudaSlice<bf16>,
    #[cfg(test)]
    mlp_activation: CudaSlice<bf16>,
}

struct PerLayerInputs {
    combine: CudaFunction,
    table: Option<Tensor<bf16, 2>>,
    projection: Tensor<bf16, 2>,
    norm: Tensor<bf16, 1>,
    inputs: CudaSlice<bf16>,
}

fn attention_kv_stage_elements(
    model: &crate::model_spec::ModelSpec,
    rows: usize,
    capacity: usize,
) -> Result<usize> {
    if model.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
        return model.layers.iter().try_fold(0usize, |largest, layer| {
            let geometry = layer.geometry.context("attention KV geometry missing")?;
            let width = (geometry.kv_heads.unwrap_or(model.kv_heads) as usize)
                .checked_mul(geometry.head_dim as usize)
                .context("KV staging width overflow")?;
            capacity
                .checked_mul(width)
                .map(|n| largest.max(n))
                .context("KV staging extent overflow")
        });
    }
    model.layers.iter().try_fold(0usize, |largest, layer| {
        let Some(window) = layer.sliding_window else {
            return Ok(largest);
        };
        let geometry = layer.geometry.context("sliding KV geometry missing")?;
        let width = (geometry.kv_heads.unwrap_or(model.kv_heads) as usize)
            .checked_mul(geometry.head_dim as usize)
            .context("KV staging width overflow")?;
        (window as usize)
            .checked_add(rows)
            .and_then(|n| n.checked_mul(width))
            .map(|n| largest.max(n))
            .context("KV staging extent overflow")
    })
}

pub(super) struct Runtime {
    attention: Option<FullAttentionSpec>,
    gdn: Option<GdnSpec>,
    gemma: Option<GemmaOps>,
    checkpoint_dir: PathBuf,
    vision: Option<super::vision_runtime::VisionRuntime>,
    vision_bytes: usize,
    media_reserved_bytes: usize,
    audio: Option<super::audio_runtime::AudioRuntime>,
    image_blocks: Option<CudaSlice<u32>>,
    #[cfg(test)]
    pub(super) audio_encode_calls: usize,
    #[cfg(test)]
    pub(super) vision_encode_calls: usize,
    #[cfg(test)]
    pub(super) glm_calls: Option<std::cell::RefCell<Vec<[usize; 10]>>>,
    positions: CudaSlice<i32>,
    active_positions: CudaSlice<i32>,
    gather_positions: CudaFunction,
    catalog: WeightCatalog,
    #[cfg(feature = "cuda")]
    dense_graphs: Vec<CudaGraph>,
    arena: Option<CudaSlice<u8>>,
    pub(super) scratch: CudaSlice<u8>,
    kv_scratch: Option<(CudaSlice<bf16>, CudaSlice<bf16>)>,
    pub(super) prompt: Option<CudaSlice<bf16>>,
    /// Haru's conversation on this backbone, bound by `Engine::load_haru` inside the load.
    #[cfg(feature = "cuda")]
    pub(super) haru: Option<super::haru::Session>,
    mask: CudaSlice<u64>,
    layers: Vec<Layer>,
    head: Option<LinearWeightRef>,
    common: CommonOpsRef,
    #[cfg(feature = "cuda")]
    joint: Option<crate::backend::cuda::joint_schema::JointWeights>,
    advance: CudaFunction,
    prepared: BTreeSet<u32>,
    workspace_rows: u32,
    #[cfg(feature = "cuda")]
    verify_rows: usize,
}

struct Layer {
    linear: LayerLinearPlan,
    ffn: BoundFfn,
    native: Option<NativeFfn>,
    input_norm: Tensor<bf16, 1>,
    post_norm: Tensor<bf16, 1>,
    pre_ffn_norm: Option<Tensor<bf16, 1>>,
    post_ffn_norm: Option<Tensor<bf16, 1>>,
    post_ple_norm: Option<Tensor<bf16, 1>>,
    layer_scalar: Option<Tensor<bf16, 1>>,
    produces_next_norm: bool,
    mixer: BoundMixer,
}

struct NativeFfn {
    #[cfg(test)]
    wrong_route: bool,
    slot_layer: u32,
    plans: Vec<super::super::moe::decode::NativeMoe>,
    pointers: CudaSlice<u64>,
    valid: CudaSlice<u32>,
    _bias: CudaSlice<u8>,
    #[cfg(feature = "cuda")]
    graphs: Option<(CudaGraph, CudaGraph)>,
}

impl NativeFfn {
    fn new(
        engine: &Engine,
        catalog: &WeightCatalog,
        layer: usize,
        ffn: &BoundFfn,
        rows: usize,
    ) -> Result<Option<Self>> {
        use super::super::moe::decode::{NativeMoe, NativeMoeGeometry, NativeMoeWeights};
        let BoundFfn::Native { router, shared } = ffn else {
            return Ok(None);
        };
        let spec = &engine.model_spec;
        let moe = spec.moe.context("native MoE specification missing")?;
        let glm = spec
            .glm5_next
            .as_ref()
            .context("GLM configuration missing")?;
        let stream = &engine.device.stream;
        let experts = moe.experts as usize;
        let name = format!(
            "model.language_model.layers.{layer}.{}",
            crate::checkpoint::GLM_MLP_SCORE_BIAS
        );
        let geometry = crate::experts::catalogue::ExpertGeometry::from_model(spec)?;
        let slot_layer = u32::try_from(layer)?
            .checked_sub(geometry.first_layer)
            .context("native expert layer precedes first routed layer")?;
        let entry = catalog
            .manifest
            .entries
            .get(&name)
            .context("native router bias manifest missing")?;
        ensure!(
            entry.dtype == safetensors::Dtype::F32 && entry.shape == [experts],
            "native router bias requires FP32 [experts]"
        );
        let StoredTensor::Bytes(source) = catalog
            .tensors
            .get(&name)
            .context("native router bias not uploaded")?
        else {
            anyhow::bail!("native router bias storage is not FP32 bytes");
        };
        let mut bias = stream.alloc_zeros::<u8>(rows * experts * 4)?;
        for row in 0..rows {
            stream.memcpy_dtod(
                source,
                &mut bias.slice_mut(row * experts * 4..(row + 1) * experts * 4),
            )?;
        }
        let pointers = stream.alloc_zeros::<u64>(experts * 6)?;
        let valid = stream.alloc_zeros::<u32>(experts)?;
        let mut plans = Vec::with_capacity(rows);
        for count in 1..=rows {
            let (bias_ptr, _guard) = bias.device_ptr(stream);
            let bias_view = unsafe {
                Tensor::new(
                    bias_ptr,
                    [count as u32, moe.experts],
                    [u64::from(moe.experts), 1],
                    (count * experts * 4) as u64,
                )?
            };
            plans.push(NativeMoe::new(
                &engine.device.ctx,
                stream,
                NativeMoeGeometry {
                    hidden: spec.hidden,
                    intermediate: moe.expert_intermediate,
                    experts: moe.experts,
                    top_k: moe.experts_per_tok,
                    scaling: glm.routed_scaling_factor,
                    limit: glm.swiglu_limit,
                },
                NativeMoeWeights {
                    router: *router,
                    bias: bias_view,
                    slots: view(&pointers, stream, 0, [moe.experts, 6], [6, 1])?,
                    valid: view(&valid, stream, 0, [moe.experts], [1])?,
                    shared: **shared,
                },
                count as u32,
            )?);
        }
        Ok(Some(Self {
            #[cfg(test)]
            wrong_route: false,
            slot_layer,
            plans,
            pointers,
            valid,
            _bias: bias,
            #[cfg(feature = "cuda")]
            graphs: None,
        }))
    }

    fn service_tier(
        &mut self,
        stream: &Arc<CudaStream>,
        rows: usize,
        slots: &mut super::moe::Slots,
    ) -> Result<usize> {
        let plan = self
            .plans
            .get(rows.checked_sub(1).context("empty native MoE step")?)
            .context("native MoE rows outside setup closure")?;
        let (ids, weights) = plan.read_route(stream)?;
        let resolved = slots.resolve_native(self.slot_layer, &ids, &weights)?;
        slots.wait_refill(stream)?;
        let (pointers, valid) = slots.native_dispatch(self.slot_layer)?;
        #[cfg(test)]
        let pointers = {
            let mut pointers = pointers;
            if self.wrong_route {
                let destination = ids[0] as usize * 6;
                let source = ids[1] as usize * 6;
                ensure!(
                    destination != source,
                    "native wrong-route control needs distinct experts"
                );
                let replacement: Vec<_> = pointers[source..source + 6].to_vec();
                pointers[destination..destination + 6].copy_from_slice(&replacement);
            }
            pointers
        };
        stream.memcpy_htod(&pointers, &mut self.pointers)?;
        stream.memcpy_htod(&valid, &mut self.valid)?;
        Ok(resolved)
    }
}
enum BoundMixer {
    Attention {
        image_prefill: PrefillPlans<FullAttentionPlan>,
        text_prefill: PrefillPlans<FullAttentionPlan>,
        decode: Box<FullAttentionPlan>,
        #[cfg(feature = "cuda")]
        compact_small: Option<PrefillPlans<FullAttentionPlan>>,
    },
    Gemma {
        flash: Box<Flash>,
        q_norm: Tensor<bf16, 1>,
        k_norm: Option<Tensor<bf16, 1>>,
        full: bool,
    },
    Gdn {
        norm: Tensor<bf16, 1>,
        prefill: PrefillPlans<GdnPlan>,
        verify: Vec<GdnPlan>,
        replay: Vec<GdnPlan>,
        decode: Box<GdnPlan>,
    },
    Dsa {
        q_norm: Tensor<bf16, 1>,
        kv_norm: Tensor<bf16, 1>,
        k_norm: Tensor<bf16, 1>,
        k_bias: Tensor<bf16, 1>,
        ape: Tensor<bf16, 2>,
        kv_b: Tensor<bf16, 2>,
        prefill: PrefillPlans<DsaPlan>,
        decode: Box<DsaPlan>,
    },
    Flint {
        q_norm: Tensor<bf16, 1>,
        k_norm: Tensor<bf16, 1>,
        sinks: CudaSlice<bf16>,
        rope: CudaFunction,
        nope: CudaFunction,
    },
}

/// Prebound logical extents for MTP verify/replay. All plans share the Engine's
/// existing allocations; projection offsets remain based on workspace_rows.
struct PrefillPlans<T> {
    full: Box<T>,
    small: Vec<T>,
    max_rows: usize,
}
/// Either a prebound plan borrowed as-is or a plan narrowed at dispatch.
enum Narrowed<'a, T> {
    Borrowed(&'a T),
    Owned(T),
}
impl<T> std::ops::Deref for Narrowed<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Narrowed::Borrowed(plan) => plan,
            Narrowed::Owned(plan) => plan,
        }
    }
}
impl<T> PrefillPlans<T> {
    fn bind(
        full: T,
        bounds: (usize, usize),
        narrow: impl Fn(&T, u32) -> Result<T>,
    ) -> Result<Self> {
        let (max_rows, small_rows) = bounds;
        ensure!(
            max_rows > 0 && (1..=crate::linear_plan::MAX_SKINNY_ROWS).contains(&small_rows),
            "prefill plan max_rows={max_rows} small_rows={small_rows} exceeds its binding"
        );
        let small = (1..=small_rows.min(max_rows))
            .map(|rows| narrow(&full, rows as u32))
            .collect::<Result<_>>()?;
        Ok(Self {
            full: Box::new(full),
            small,
            max_rows,
        })
    }
    /// Declared small extents borrow prebound plans; larger sizes narrow at dispatch.
    fn select(
        &self,
        rows: usize,
        narrow: &dyn Fn(&T, u32) -> Result<T>,
    ) -> Result<Narrowed<'_, T>> {
        ensure!(
            rows > 0 && rows <= self.max_rows,
            "prefill rows outside binding"
        );
        if let Some(small) = self.small.get(rows - 1) {
            return Ok(Narrowed::Borrowed(small));
        }
        Ok(Narrowed::Owned(narrow(&self.full, rows as u32)?))
    }
}
fn project_kda(
    linear: &LayerLinearPlan,
    blas: &super::super::blas::Blas,
    s: &Arc<CudaStream>,
    phase: ExecutionPhase,
    w: &mut Work,
    spec: GdnSpec,
    shape: [usize; 3],
) -> Result<()> {
    let [linear_rows, capacity, hidden] = shape;
    ensure!(
        matches!(
            spec.gate_mode,
            crate::op_contract::GdnGateMode::PerChannel { .. }
        ),
        "native KDA projection requires per-channel geometry"
    );
    spec.validate()?;
    let value = (spec.hv * spec.dv) as usize;
    let conv = spec.conv_dim()? as usize;
    let hv = spec.hv as usize;
    let a_width = spec.ab_width()? as usize - hv;
    let mw = w.mixer.as_ref().context("KDA mixer workspace missing")?;
    let input = matrix(&w.n, s, 0, linear_rows, hidden)?;
    for (part, role) in [
        crate::checkpoint::GLM_ATTN_Q_PROJ,
        crate::checkpoint::GLM_ATTN_K_PROJ,
        crate::checkpoint::GLM_ATTN_V_PROJ,
    ]
    .into_iter()
    .enumerate()
    {
        linear.run(
            blas,
            role,
            phase,
            input,
            &mut TensorMut(matrix(&w.gu, s, 0, linear_rows, value)?),
        )?;
        super::super::copy::columns(
            s,
            &w.gu,
            &mut w.qkv,
            super::super::copy::Rect {
                rows: linear_rows,
                width: value,
                src_pitch: value,
                src_col: 0,
                dst_pitch: conv,
                dst_col: part * value,
            },
        )?;
    }
    for (low_role, expand_role, output) in [
        (
            crate::checkpoint::GLM_ATTN_F_A_PROJ,
            crate::checkpoint::GLM_ATTN_F_B_PROJ,
            &mw.ab,
        ),
        (
            crate::checkpoint::GLM_ATTN_G_A_PROJ,
            crate::checkpoint::GLM_ATTN_G_B_PROJ,
            &mw.gate,
        ),
    ] {
        linear.run(
            blas,
            low_role,
            phase,
            input,
            &mut TensorMut(matrix(&w.act, s, 0, linear_rows, spec.dk as usize)?),
        )?;
        linear.run(
            blas,
            expand_role,
            phase,
            matrix(&w.act, s, 0, linear_rows, spec.dk as usize)?,
            &mut TensorMut(matrix(output, s, 0, linear_rows, value)?),
        )?;
    }
    linear.run(
        blas,
        crate::checkpoint::GLM_ATTN_B_PROJ,
        phase,
        input,
        &mut TensorMut(matrix(&mw.ab, s, capacity * a_width, linear_rows, hv)?),
    )?;
    Ok(())
}

pub(super) fn matrix(
    b: &CudaSlice<bf16>,
    s: &Arc<CudaStream>,
    offset: usize,
    rows: usize,
    width: usize,
) -> Result<Tensor<bf16, 2>> {
    view(
        b,
        s,
        offset,
        [u32::try_from(rows)?, u32::try_from(width)?],
        [width as u64, 1],
    )
}
pub(super) fn heads(
    b: &CudaSlice<bf16>,
    s: &Arc<CudaStream>,
    offset: usize,
    rows: usize,
    h: u32,
    d: u32,
) -> Result<Tensor<bf16, 3>> {
    view(
        b,
        s,
        offset,
        [u32::try_from(rows)?, h, d],
        [u64::from(h) * u64::from(d), u64::from(d), 1],
    )
}
pub(super) fn vector(b: &CudaSlice<bf16>, s: &Arc<CudaStream>) -> Result<Tensor<bf16, 1>> {
    view(b, s, 0, [u32::try_from(b.len())?], [1])
}
pub(super) fn scratch(b: &CudaSlice<u8>, s: &Arc<CudaStream>) -> Scratch {
    let (ptr, _read) = b.device_ptr(s);
    Scratch {
        ptr,
        bytes: b.len() as u64,
    }
}
pub(super) fn limits(rows: usize, capacity: usize) -> Result<AttentionLimits> {
    ensure!(capacity >= 32, "Q38 attention capacity must be at least 32");
    Ok(AttentionLimits {
        max_rows: u32::try_from(rows)?,
        capacity: u32::try_from(capacity)?,
        key_chunk: 256.min((capacity / 32 * 32) as u32),
        causal: 1,
    })
}
#[cfg(feature = "cuda")]
fn nested_verify_tcmqa(device_prefix: bool, rows: usize, bound: usize) -> Result<bool> {
    if !device_prefix {
        return Ok(false);
    }
    ensure!(
        rows > 0 && rows <= bound,
        "nested device-prefix attention rows={rows} exceeds bound={bound}"
    );
    Ok(true)
}
impl Runtime {
    fn native_workspace(
        spec: &crate::model_spec::ModelSpec,
        manifest: &crate::checkpoint::TensorManifest,
        rows: usize,
        waves: u32,
        route_handle_bytes: usize,
    ) -> Result<usize> {
        use crate::experts::catalogue::{ExpertGeometry, ExpertLayout};
        let geometry = ExpertGeometry::from_model(spec)?;
        let layout = ExpertLayout::new(
            spec.expert_format.context("native expert format missing")?,
            &geometry,
        )?;
        let (h, i, e, k, layers) = (
            geometry.hidden as u64,
            geometry.intermediate as u64,
            geometry.experts as u64,
            geometry.top_k as u64,
            geometry.layers as u64,
        );
        let rows = u64::try_from(rows)?;
        let live = (rows * k).min(e);
        let slots = u64::from(waves) * live * layout.slot_bytes();
        let quant = |width: u64| width + width.div_ceil(128) * 4;
        let row_buffers = e * 4
            + k * 16
            + quant(h)
            + k * (i * 6 + quant(i) + h * 4)
            + i * 6
            + h * 2
            + 2 * quant(h)
            + quant(i)
            + 4;
        let route_plan = (ROUTE_LOGITS_WORKSPACE_BYTES + route_handle_bytes + 64) as u64;
        let route_padding: u64 = (1..=rows)
            .map(|r| ((r * k).next_multiple_of(4) - r * k) * 4)
            .sum();
        let plans =
            layers * (rows * route_plan + rows * (rows + 1) / 2 * row_buffers + route_padding);
        let tables = layers * (e * 6 * 8 + e * 4 + rows * e * 4);
        let native_inputs = manifest
            .entries
            .values()
            .filter(|entry| {
                entry.load
                    && entry.is_linear_projection()
                    && !entry.is_routed_expert()
                    && entry.dtype == safetensors::Dtype::F8_E4M3
            })
            .try_fold(0u64, |sum, entry| {
                let &width = entry
                    .shape
                    .get(1)
                    .context("native projection is not a matrix")?;
                sum.checked_add(quant(width as u64))
                    .context("native projection scratch overflow")
            })?
            * rows;
        let mult = u64::from(
            spec.glm5_next
                .as_ref()
                .context("GLM configuration missing")?
                .hc_mult,
        );
        let hc = rows * (4 * mult * h + (4 * mult + mult * mult + mult * (mult + 2) + 1) * 4);
        let dsa = rows * ((512 * 2 + 1 + 2051) * 4 + 257 * 2);
        usize::try_from(slots + plans + tables + native_inputs + hc + dsa)
            .context("native workspace exceeds address space")
    }
    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn allocated_workspace_bytes(&self) -> u64 {
        self.scratch.len() as u64
    }

    fn select_positions(
        &self,
        stream: &Arc<CudaStream>,
        meta: crate::backend::cuda::contracts::SeqRef,
        workspace_rows: usize,
    ) -> Result<()> {
        if self.attention.is_none() {
            return Ok(());
        }
        let (table, _table) = self.positions.device_ptr(stream);
        let (active, _active) = self.active_positions.device_ptr(stream);
        let max_rows = u32::try_from(workspace_rows)?;
        unsafe {
            stream
                .launch_builder(&self.gather_positions)
                .arg(&table)
                .arg(&active)
                .arg(&meta.ptr)
                .arg(&max_rows)
                .launch(grid((workspace_rows * 3).div_ceil(256).min(65535), 256))?;
        }
        Ok(())
    }
    #[cfg(feature = "cuda")]
    pub(super) fn checkpoint_path(&self) -> &Path {
        &self.checkpoint_dir
    }
    #[cfg(test)]
    pub(super) fn position_values(&self, stream: &Arc<CudaStream>) -> Result<Vec<i32>> {
        let values = stream.clone_dtoh(&self.positions)?;
        Ok(values)
    }
    fn check_media_reservation(&self, audio: bool, vision: bool, request: usize) -> Result<()> {
        if self.media_reserved_bytes == 0 {
            return Ok(());
        }
        let required = self
            .catalog
            .manifest
            .entries
            .values()
            .filter(|entry| match entry.scope {
                crate::checkpoint::TensorScope::Audio => audio || self.audio.is_some(),
                crate::checkpoint::TensorScope::Vision => vision || self.vision.is_some(),
                _ => false,
            })
            .try_fold(request, |sum, entry| {
                sum.checked_add(entry.bytes)
                    .context("media reservation extent overflow")
            })?;
        ensure!(
            required <= self.media_reserved_bytes,
            "media request exceeds setup reservation: required={required} reserved={}",
            self.media_reserved_bytes
        );
        Ok(())
    }

    pub(super) fn vision_bytes(&self) -> usize {
        self.vision_bytes
    }
    fn row_bytes(spec: &crate::model_spec::ModelSpec) -> Result<usize> {
        crate::work_layout::RowWorkSpec::new(spec)?
            .row_bytes()?
            .checked_add(spec.q_heads as usize * size_of::<f32>())
            .and_then(|n| n.checked_add(3 * size_of::<i32>()))
            .and_then(|n| {
                if spec.architecture == crate::model_spec::Architecture::Flint {
                    n.checked_add(2 * 4 * 128 * size_of::<bf16>())
                } else {
                    Some(n)
                }
            })
            .context("Q38 row workspace including FA2 LSE overflow")
    }
    fn fixed_bytes(spec: &crate::model_spec::ModelSpec, capacity: usize) -> Result<usize> {
        capacity
            .checked_mul(3 * size_of::<i32>())
            .and_then(|n| n.checked_add(spec.vocab as usize * 2 + 12 + 64 * size_of::<u64>()))
            .and_then(|n| {
                if spec.architecture == crate::model_spec::Architecture::Flint {
                    n.checked_add(spec.vocab as usize * 4)
                        .and_then(|n| n.checked_add(2 * 4 * 512 * 128 * size_of::<bf16>()))
                } else {
                    Some(n)
                }
            })
            .context("Q38 fixed workspace overflow")
    }
    pub(super) fn workspace(
        model: &crate::model_spec::ModelSpec,
        rows: usize,
        capacity: usize,
        policy: GdnPolicy,
        verify_rows: usize,
        stream: Option<&Arc<CudaStream>>,
    ) -> Result<usize> {
        if model.architecture == crate::model_spec::Architecture::Flint {
            let moe = model.moe.context("Flint MoE geometry missing")?;
            let (hidden, intermediate, experts, top_k) = (
                model.hidden as usize,
                moe.expert_intermediate as usize,
                moe.experts as usize,
                moe.experts_per_tok as usize,
            );
            let decode = crate::backend::cuda::moe::decode::decode_scratch_bytes_mixed(
                rows,
                top_k,
                intermediate,
                moe.shared_intermediate as usize,
            );
            let prefill =
                crate::backend::cuda::moe::prefill::prefill_scratch_bytes_mixed_with_boundary(
                    rows,
                    rows,
                    top_k,
                    experts,
                    hidden,
                    (intermediate, moe.shared_intermediate as usize),
                    (None, model.routed_weight_boundary()),
                )?;
            return Ok(usize::try_from(decode.max(prefill).div_ceil(256) * 256)?);
        }
        if matches!(
            model.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        ) {
            let stream = stream.context("Gemma workspace admission requires a device stream")?;
            let layers = model.layers.len();
            let per_layer_input = model.per_layer_input.unwrap_or(0) as usize;
            let per_layer_inputs = rows
                .checked_mul(layers)
                .and_then(|n| n.checked_mul(per_layer_input))
                .and_then(|n| n.checked_mul(2))
                .context("PLE admission bytes overflow")?;
            let rope_tables = capacity
                .checked_mul(256 + 512)
                .and_then(|n| n.checked_mul(2))
                .context("RoPE admission bytes overflow")?;
            let flash = model.layers.iter().try_fold(0usize, |total, layer| {
                let geometry = layer.geometry.context("Gemma attention geometry missing")?;
                Flash::workspace(
                    stream,
                    rows,
                    model.q_heads as usize,
                    geometry.head_dim as usize,
                    capacity,
                )?
                .checked_add(total)
                .context("Flash admission bytes overflow")
            })?;
            let staging = attention_kv_stage_elements(model, rows, capacity)?
                .checked_mul(4)
                .context("KV staging admission bytes overflow")?;
            let decode = RingDecode::workspace(
                model.q_heads as usize,
                model
                    .layers
                    .iter()
                    .filter_map(|l| l.sliding_window)
                    .max()
                    .context("sliding window missing")? as usize,
            )?
            .max(CausalDecodeD512::workspace(
                model.q_heads as usize,
                capacity,
            )?);
            #[cfg(test)]
            let diagnostics = {
                let intermediate = model
                    .layers
                    .iter()
                    .filter_map(|layer| layer.geometry.map(|g| g.intermediate as usize))
                    .max()
                    .context("Gemma diagnostic intermediate missing")?;
                let vocabulary =
                    if model.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                        0
                    } else {
                        model.vocab as usize
                    };
                rows.checked_mul(vocabulary + 2 * intermediate)
                    .and_then(|n| n.checked_mul(size_of::<bf16>()))
                    .context("Gemma diagnostic bytes overflow")?
            };
            #[cfg(not(test))]
            let diagnostics = 0;
            return per_layer_inputs
                .checked_add(diagnostics)
                .and_then(|n| n.checked_add(rope_tables))
                .and_then(|n| n.checked_add(flash))
                .and_then(|n| n.checked_add(staging))
                .and_then(|n| n.checked_add(decode))
                .context("Gemma admission bytes overflow");
        }
        let attention = if model.architecture == crate::model_spec::Architecture::Glm5Next {
            None
        } else {
            Some(FullAttentionSpec::from_model(model)?)
        };
        let gdn = GdnSpec::from_model(model)?;
        let (attention_prefill, attention_decode, attention_nested_verify) =
            if let Some(attention) = attention.as_ref() {
                (
                    if cfg!(feature = "rocm") {
                        FullAttentionOps::workspace(attention, limits(rows, capacity)?)?
                    } else {
                        FullAttentionOps::preprocess_workspace(attention, limits(rows, capacity)?)?
                    },
                    FullAttentionOps::decode_workspace(attention, 1, u32::try_from(capacity)?)?,
                    if cfg!(feature = "rocm") {
                        FullAttentionOps::decode_workspace(
                            attention,
                            u32::try_from(rows.min(verify_rows))?,
                            u32::try_from(capacity)?,
                        )?
                    } else {
                        FullAttentionOps::workspace(
                            attention,
                            limits(rows.min(verify_rows), capacity)?,
                        )?
                    },
                )
            } else {
                (
                    crate::op_contract::WorkspaceReq {
                        bytes: 0,
                        alignment: 256,
                    },
                    crate::op_contract::WorkspaceReq {
                        bytes: 0,
                        alignment: 256,
                    },
                    crate::op_contract::WorkspaceReq {
                        bytes: 0,
                        alignment: 256,
                    },
                )
            };
        let spec = gdn;
        let prefill = GdnOps::workspace(&spec, u32::try_from(rows)?, policy)?;
        let decode = GdnOps::workspace(&spec, 1, GdnPolicy::P2)?;
        ensure!(
            [
                attention_prefill.alignment,
                attention_decode.alignment,
                attention_nested_verify.alignment,
                prefill.alignment,
                decode.alignment,
            ]
            .iter()
            .all(|&a| a == 256),
            "operator scratch alignment differs from Engine arena"
        );
        Ok(usize::try_from(
            attention_prefill
                .bytes
                .max(attention_decode.bytes)
                .max(attention_nested_verify.bytes)
                .max(prefill.bytes)
                .max(decode.bytes),
        )?)
    }
    pub(super) fn new(
        engine: &Engine,
        checkpoint_dir: &Path,
        catalog: WeightCatalog,
        arena: Option<CudaSlice<u8>>,
        scratch_buffer: CudaSlice<u8>,
        kv_scratch: Option<(CudaSlice<bf16>, CudaSlice<bf16>)>,
        verification: (usize, bool),
    ) -> Result<Self> {
        let (verify_rows, invariant) = verification;
        let s = &engine.device.stream;
        let rows = engine.workspace_rows;
        let flint = engine.model_spec.architecture == crate::model_spec::Architecture::Flint;
        let gemma = matches!(
            engine.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let attention = if flint
            || gemma
            || engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next
        {
            None
        } else {
            Some(FullAttentionSpec::from_model(&engine.model_spec)?)
        };
        let decode_limits = attention
            .as_ref()
            .map(|spec| -> Result<AttentionLimits> {
                let mut bound = limits(1, engine.capacity)?;
                bound.key_chunk = FullAttentionOps::decode_key_chunk(
                    &engine.device.ctx,
                    spec,
                    bound.capacity,
                    engine
                        .state
                        .kv
                        .first()
                        .is_some_and(|kv| kv.compact.is_some()),
                )?;
                Ok(bound)
            })
            .transpose()?;
        let gdn = if flint || gemma {
            None
        } else {
            Some(GdnSpec::from_model(&engine.model_spec)?)
        };
        let q_width = engine.model_spec.q_width;
        let kv_width = engine.model_spec.kv_heads * engine.model_spec.head_dim;
        let gdn_policy = if flint {
            GdnPolicy::P2
        } else {
            GdnPolicy::for_device(&engine.device.info)
        };
        let common = CommonOpsRef::new_with_swiglu_rounding(
            &engine.device.ctx,
            engine.model_spec.swiglu_rounding(),
            engine.model_spec.swiglu_limit(),
        )?;
        let positions = s.clone_htod(
            &crate::vision_input::PositionPlan::text(1, engine.capacity)?.packed_axes()?,
        )?;
        let active_positions = s.alloc_zeros(rows * 3)?;
        let mask = s.clone_htod(
            &(0..64)
                .map(|i| {
                    if i == 63 {
                        u64::MAX
                    } else {
                        (1u64 << (i + 1)) - 1
                    }
                })
                .collect::<Vec<_>>(),
        )?;
        let mut layers = Vec::new();
        let w = &engine.work;
        let mw = if gemma {
            None
        } else {
            Some(w.mixer.as_ref().context("Q38 mixer work missing")?)
        };
        let rope_module = if flint || gemma {
            Some(cubin::module(&engine.device.ctx, "rope")?)
        } else {
            None
        };
        let gemma_ops = if gemma {
            let depth = engine.model_spec.layers.len();
            let mut tables = Vec::new();
            for full in [false, true] {
                let geometry = engine
                    .model_spec
                    .layers
                    .iter()
                    .find_map(|layer| layer.geometry.filter(|g| (g.head_dim == 512) == full))
                    .context("per-layer RoPE geometry missing")?;
                tables
                    .push(s.clone_htod(&geometry.rope.table(geometry.head_dim, engine.capacity)?)?);
            }
            let rope_tables: [CudaSlice<bf16>; 2] = tables
                .try_into()
                .map_err(|_| anyhow::anyhow!("two per-layer RoPE tables required"))?;
            let act = cubin::module(&engine.device.ctx, "act")?;
            let embed = cubin::module(&engine.device.ctx, "embed")?;
            let sample = cubin::module(&engine.device.ctx, "sample")?;
            #[cfg(test)]
            let mlp_elements = rows
                * engine
                    .model_spec
                    .layers
                    .iter()
                    .filter_map(|layer| {
                        layer
                            .geometry
                            .map(|geometry| geometry.intermediate as usize)
                    })
                    .max()
                    .context("Gemma MLP diagnostic geometry missing")?;
            Some(GemmaOps {
                scaled_embed: embed.load_function("embed_scale_broadcast")?,
                softcap: act.load_function("softcap")?,
                softcap_argmax: sample.load_function("softcap_argmax")?,
                gated_activation: act.load_function("silu_mul")?,
                rope: rope_module
                    .as_ref()
                    .context("table RoPE module missing")?
                    .load_function("qknorm_rope_table_kv")?,
                ring_decode: RingDecode::new(
                    &engine.device.ctx,
                    engine.model_spec.q_heads,
                    engine.model_spec.kv_heads,
                    engine
                        .model_spec
                        .layers
                        .iter()
                        .filter_map(|l| l.sliding_window)
                        .max()
                        .context("sliding window missing")?,
                    1.0,
                )?,
                causal_decode_d512: CausalDecodeD512::new(
                    &engine.device.ctx,
                    engine.model_spec.q_heads,
                    engine
                        .model_spec
                        .layers
                        .iter()
                        .find(|l| l.sliding_window.is_none())
                        .and_then(|l| l.geometry)
                        .context("Gemma 4 full-attention layer geometry missing")?
                        .kv_heads
                        .unwrap_or(engine.model_spec.kv_heads),
                    engine.capacity as u32,
                    1.0,
                )?,
                shared_rope: rope_module
                    .as_ref()
                    .context("table RoPE module missing")?
                    .load_function("qknorm_rope_table_shared_kv")?,
                branch_add: cubin::module(&engine.device.ctx, "q38_common")?
                    .load_function("rms_branch_add")?,
                rope_tables,
                embedding_projection: if engine.model_spec.architecture
                    == crate::model_spec::Architecture::EmbeddingGemma2
                {
                    Some((
                        matrix(
                            catalog.bf16("language_model.embedding_projection.weight")?,
                            s,
                            0,
                            768,
                            engine.model_spec.hidden as usize,
                        )?,
                        embed.load_function("mean_pool_l2")?,
                    ))
                } else {
                    None
                },
                embedding_normalize: if engine.model_spec.architecture
                    == crate::model_spec::Architecture::EmbeddingGemma2
                {
                    Some(embed.load_function("l2_normalize")?)
                } else {
                    None
                },
                ple: engine
                    .model_spec
                    .per_layer_input
                    .map(|width| -> Result<_> {
                        let width = width as usize;
                        let embedding = engine.model_spec.architecture
                            == crate::model_spec::Architecture::EmbeddingGemma2;
                        Ok(PerLayerInputs {
                            combine: if embedding {
                                embed.load_function("per_layer_projection")?
                            } else {
                                embed.load_function("per_layer_input")?
                            },
                            table: if embedding {
                                None
                            } else {
                                Some(matrix(
                                    catalog.bf16(
                                        "model.language_model.embed_tokens_per_layer.weight",
                                    )?,
                                    s,
                                    0,
                                    engine.model_spec.vocab as usize,
                                    depth * width,
                                )?)
                            },
                            projection: matrix(
                                catalog.bf16(if embedding {
                                    "language_model.ple.per_layer_model_projection.weight"
                                } else {
                                    "model.language_model.per_layer_model_projection.weight"
                                })?,
                                s,
                                0,
                                depth * width,
                                engine.model_spec.hidden as usize,
                            )?,
                            norm: vector(
                                catalog.bf16(if embedding {
                                    "language_model.ple.per_layer_projection_norm.weight"
                                } else {
                                    "model.language_model.per_layer_projection_norm.weight"
                                })?,
                                s,
                            )?,
                            inputs: s.alloc_zeros(rows * depth * width)?,
                        })
                    })
                    .transpose()?,
                #[cfg(test)]
                logits: s.alloc_zeros(
                    if engine.model_spec.architecture
                        == crate::model_spec::Architecture::EmbeddingGemma2
                    {
                        0
                    } else {
                        rows * engine.model_spec.vocab as usize
                    },
                )?,
                #[cfg(test)]
                mlp_activation: s.alloc_zeros(mlp_elements)?,
            })
        } else {
            None
        };
        for (i, layout) in engine.model_spec.layers.iter().enumerate() {
            let plan =
                LayerDequantPlan::from_model(&catalog.manifest, i as u32, &engine.model_spec)?;
            let prefix = plan.prefix.clone();
            let weight = |name: &str| vector(catalog.bf16(&format!("{prefix}{name}"))?, s);
            let arena_view = arena.as_ref().map(|b| scratch(b, s));
            let mut linear = LayerLinearPlan::bind(&plan, &catalog, arena_view.as_ref(), s)?;
            if gemma {
                let geometry = layout.geometry.context("Gemma 4 layer geometry missing")?;
                let shared_projection =
                    geometry.head_dim == 512 && engine.model_spec.per_layer_input.is_none();
                linear.fuse_pair(
                    &plan,
                    &catalog.manifest,
                    crate::checkpoint::GLM_MLP_GATE_PROJ,
                    crate::checkpoint::GLM_MLP_UP_PROJ,
                    crate::checkpoint::GLM_MLP_GATE_UP_PROJ,
                )?;
                if !geometry.kv_reader && !shared_projection {
                    linear.fuse_pair(
                        &plan,
                        &catalog.manifest,
                        crate::checkpoint::GLM_ATTN_Q_PROJ,
                        crate::checkpoint::GLM_ATTN_V_PROJ,
                        crate::checkpoint::GLM_ATTN_QV_PROJ,
                    )?;
                }
            }
            let ffn = BoundFfn::bind(&engine.model_spec, &mut linear)?;
            if engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
                linear.prepare_native(engine.blas.fp8_ops()?, s, rows as u32)?;
            }
            let native = NativeFfn::new(engine, &catalog, i, &ffn, rows)?;
            let mixer = match layout.mixer {
                Mixer::FullAttention => {
                    if engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
                        let spec = crate::op_contract::DsaSpec::from_model(&engine.model_spec)?;
                        let full = DsaPlan::new(
                            &engine.device.ctx,
                            &engine.device.info,
                            spec,
                            u32::try_from(engine.capacity)?,
                            u32::try_from(rows)?,
                        )?;
                        let decode = Box::new(full.for_rows(1)?);
                        let prefill = PrefillPlans::bind(
                            full,
                            (rows, crate::linear_plan::MAX_SKINNY_ROWS.min(rows)),
                            DsaPlan::for_rows,
                        )?;
                        let aux = |name: &str| {
                            vector(catalog.bf16(&format!("{prefix}self_attn.{name}"))?, s)
                        };
                        let kv_b = matrix(
                            catalog.bf16(&format!(
                                "{prefix}{}",
                                crate::checkpoint::GLM_DSA_KV_B_PROJ
                            ))?,
                            s,
                            0,
                            32_768,
                            512,
                        )?;
                        let ape = matrix(
                            catalog.bf16(&format!(
                                "{prefix}{}",
                                crate::checkpoint::GLM_DSA_INDEX_APE
                            ))?,
                            s,
                            0,
                            4,
                            128,
                        )?;
                        BoundMixer::Dsa {
                            q_norm: aux(crate::checkpoint::GLM_DSA_Q_A_NORM)?,
                            kv_norm: aux(crate::checkpoint::GLM_DSA_KV_A_NORM)?,
                            k_norm: aux(crate::checkpoint::GLM_DSA_INDEX_K_NORM)?,
                            k_bias: aux(crate::checkpoint::GLM_DSA_INDEX_K_BIAS)?,
                            ape,
                            kv_b,
                            prefill,
                            decode,
                        }
                    } else if flint {
                        {
                            let module =
                                rope_module.as_ref().context("Flint rope module missing")?;
                            let offset =
                                catalog.bf16(&format!("{prefix}self_attn.softmax_offset"))?;
                            #[cfg(feature = "cuda")]
                            let sinks = offset.clone();
                            #[cfg(feature = "rocm")]
                            let sinks = {
                                let mut sinks = s.alloc_zeros(offset.len())?;
                                s.memcpy_dtod(offset, &mut sinks)?;
                                sinks
                            };
                            BoundMixer::Flint {
                                q_norm: weight("self_attn.q_norm.weight")?,
                                k_norm: weight("self_attn.k_norm.weight")?,
                                sinks,
                                rope: module.load_function("flint_qknorm_rope_kv")?,
                                nope: module.load_function("flint_qknorm_kv_nope")?,
                            }
                        }
                    } else if gemma {
                        let geometry = layout
                            .geometry
                            .context("Gemma 4 attention geometry missing")?;
                        let full = geometry.head_dim == 512;
                        let score = if engine.model_spec.architecture
                            == crate::model_spec::Architecture::EmbeddingGemma2
                        {
                            Score {
                                scale: 1.0,
                                window_left: layout.sliding_window.map(|window| window as usize),
                                window_right: None,
                            }
                        } else {
                            Score::from_tokens(
                                1.0,
                                layout.sliding_window.map(|window| window as usize),
                            )?
                        };
                        let mut flash = Flash::new_with_score(
                            s.clone(),
                            rows,
                            engine.model_spec.q_heads as usize,
                            geometry.kv_heads.unwrap_or(engine.model_spec.kv_heads) as usize,
                            geometry.head_dim as usize,
                            score,
                            engine.capacity,
                        )?;
                        let position_limit = if layout.sliding_window.is_some()
                            && engine.model_spec.architecture
                                != crate::model_spec::Architecture::EmbeddingGemma2
                        {
                            engine.state.kv_ring(layout.state_index as usize)?
                        } else {
                            engine.capacity - 1
                        };
                        flash.bind_position(&engine.work.position, position_limit)?;
                        BoundMixer::Gemma {
                            flash: Box::new(flash),
                            q_norm: weight("self_attn.q_norm.weight")?,
                            k_norm: if geometry.kv_reader {
                                None
                            } else {
                                Some(weight("self_attn.k_norm.weight")?)
                            },
                            full,
                        }
                    } else {
                        let attention = *attention
                            .as_ref()
                            .context("full-attention layer has no specification")?;
                        let mw = mw.context("Q38 mixer work missing")?;
                        let kv = &engine.state.kv[layout.state_index as usize];
                        ensure!(
                            kv.compact.is_some() == kv_scratch.is_some(),
                            "KV format/prefill scratch mismatch at setup"
                        );
                        let bind = |bound: AttentionLimits, positions, compact: bool| {
                            let active_rows = bound.max_rows as usize;
                            let (k, v, cap) = if compact {
                                (
                                    &kv.k,
                                    &kv.v,
                                    kv.compact
                                        .as_ref()
                                        .context("compact cache missing")?
                                        .layout
                                        .ring,
                                )
                            } else if let Some((k, v)) = &kv_scratch {
                                (k, v, engine.capacity)
                            } else {
                                (&kv.k, &kv.v, engine.capacity)
                            };
                            FullAttentionOps::prepare(
                                &engine.device.ctx,
                                &attention,
                                bound,
                                AttentionBindings {
                                    compact: if compact {
                                        kv.compact.as_ref().map(|c| c.view(&kv.k, &kv.v, s))
                                    } else {
                                        None
                                    },
                                    q_gate: heads(&w.qkv, s, 0, active_rows, attention.hq, 512)?,
                                    k: heads(
                                        &w.qkv,
                                        s,
                                        rows * (2 * q_width as usize),
                                        active_rows,
                                        attention.hkv,
                                        256,
                                    )?,
                                    v: heads(
                                        &w.qkv,
                                        s,
                                        rows * (2 * q_width as usize + kv_width as usize),
                                        active_rows,
                                        attention.hkv,
                                        256,
                                    )?,
                                    q: TensorMut(heads(
                                        &mw.q,
                                        s,
                                        0,
                                        active_rows,
                                        attention.hq,
                                        256,
                                    )?),
                                    gate: Some(TensorMut(heads(
                                        &mw.gate,
                                        s,
                                        0,
                                        active_rows,
                                        attention.hq,
                                        256,
                                    )?)),
                                    norm_mode: crate::backend::cuda::ops::RmsMode::ZeroCentered,
                                    k_cache: TensorMut(view(
                                        k,
                                        s,
                                        0,
                                        [attention.hkv, cap as u32, 256],
                                        [(cap * 256) as u64, 256, 1],
                                    )?),
                                    v_cache: TensorMut(view(
                                        v,
                                        s,
                                        0,
                                        [attention.hkv, cap as u32, 256],
                                        [(cap * 256) as u64, 256, 1],
                                    )?),
                                    core_out: TensorMut(heads(
                                        &w.attn,
                                        s,
                                        0,
                                        active_rows,
                                        attention.hq,
                                        256,
                                    )?),
                                    q_norm: weight("self_attn.q_norm.weight")?,
                                    k_norm: weight("self_attn.k_norm.weight")?,
                                    causal_mask: view(&mask, s, 0, [64], [1])?,
                                    positions,
                                },
                                common.clone(),
                            )
                        };
                        let decode = bind(
                            decode_limits.context("decode attention limits missing")?,
                            PositionBindings::Axes(view(&active_positions, s, 0, [1, 3], [3, 1])?),
                            kv.compact.is_some(),
                        )?;
                        ensure!(
                            decode.workspace().bytes <= scratch_buffer.len() as u64,
                            "bound decode attention exceeds Engine scratch budget"
                        );
                        if layout.state_index == 0 {
                            eprintln!(
                                "{}",
                                serde_json::json!({"q38_decode_attention_plan": {
                                    "segment_rows":decode.segment_rows(), "segments":decode.segments(),
                                    "max_parts":decode.max_parts(), "phase1_smem_bytes":decode.phase1_smem_bytes(),
                                    "phase2_smem_bytes":decode.phase2_smem_bytes(), "workspace_bytes":decode.workspace().bytes,
                                    "positions":"Axes"
                                }})
                            );
                        }
                        let text_prefill = PrefillPlans::bind(
                            bind(
                                limits(rows, engine.capacity)?,
                                PositionBindings::Linear,
                                false,
                            )?,
                            (rows, verify_rows),
                            |plan, rows| {
                                if cfg!(feature = "rocm") && invariant {
                                    bind(
                                        AttentionLimits {
                                            max_rows: rows,
                                            ..decode_limits
                                                .context("verify attention limits missing")?
                                        },
                                        PositionBindings::Axes(view(
                                            &active_positions,
                                            s,
                                            0,
                                            [rows, 3],
                                            [3, 1],
                                        )?),
                                        false,
                                    )?
                                    .with_single_row_segments()
                                } else {
                                    plan.for_rows(rows)
                                }
                            },
                        )?;
                        ensure!(
                            text_prefill
                                .small
                                .iter()
                                .all(|plan| plan.workspace().bytes <= scratch_buffer.len() as u64),
                            "nested verify attention exceeds Engine scratch budget"
                        );
                        BoundMixer::Attention {
                            image_prefill: PrefillPlans::bind(
                                bind(
                                    limits(rows, engine.capacity)?,
                                    PositionBindings::Axes(view(
                                        &active_positions,
                                        s,
                                        0,
                                        [rows as u32, 3],
                                        [3, 1],
                                    )?),
                                    false,
                                )?,
                                (rows, verify_rows),
                                FullAttentionPlan::for_rows,
                            )?,
                            text_prefill,
                            #[cfg(feature = "cuda")]
                            compact_small: if kv.compact.is_some() {
                                Some(PrefillPlans::bind(
                                    bind(
                                        limits(verify_rows.min(rows), engine.capacity)?,
                                        PositionBindings::Linear,
                                        true,
                                    )?,
                                    (verify_rows.min(rows), verify_rows),
                                    FullAttentionPlan::for_rows,
                                )?)
                            } else {
                                None
                            },
                            decode: Box::new(decode),
                        }
                    }
                }
                Mixer::Gdn => {
                    let spec = gdn.context("GDN layer has no GDN specification")?;
                    let native_kda = matches!(
                        spec.gate_mode,
                        crate::op_contract::GdnGateMode::PerChannel { .. }
                    );
                    let mixer_prefix = if native_kda {
                        "self_attn."
                    } else {
                        "linear_attn."
                    };
                    let mw = mw.context("Q38 mixer work missing")?;
                    let cd = spec.conv_dim()?;
                    let a_width = spec.ab_width()? as usize - spec.hv as usize;
                    let state = &engine.state.gdn[layout.state_index as usize];
                    let bind = |active_rows| {
                        GdnOps::prepare(
                            &engine.device.ctx,
                            &spec,
                            active_rows as u32,
                            GdnBindings {
                                qkv: matrix(&w.qkv, s, 0, active_rows, cd as usize)?,
                                a: if matches!(
                                    spec.gate_mode,
                                    crate::op_contract::GdnGateMode::PerChannel { .. }
                                ) {
                                    GdnGateInput::PerChannel(heads(
                                        &mw.ab,
                                        s,
                                        0,
                                        active_rows,
                                        spec.hv,
                                        128,
                                    )?)
                                } else {
                                    GdnGateInput::PerHead(matrix(
                                        &mw.ab,
                                        s,
                                        0,
                                        active_rows,
                                        spec.hv as usize,
                                    )?)
                                },
                                b: matrix(
                                    &mw.ab,
                                    s,
                                    rows * a_width,
                                    active_rows,
                                    spec.hv as usize,
                                )?,
                                conv_weight: GdnConvWeights::bind(
                                    &catalog,
                                    s,
                                    &format!("{prefix}{mixer_prefix}"),
                                    spec,
                                )?,
                                decay: GdnDecayWeights::bind(
                                    &catalog,
                                    s,
                                    &format!("{prefix}{mixer_prefix}"),
                                    spec,
                                )?,
                                core_out: TensorMut(heads(
                                    &w.attn,
                                    s,
                                    0,
                                    active_rows,
                                    spec.hv,
                                    spec.dv,
                                )?),
                                s: TensorMut(view(
                                    &state.s,
                                    s,
                                    0,
                                    [spec.hv, spec.dk, spec.dv],
                                    [
                                        u64::from(spec.dk) * u64::from(spec.dv),
                                        u64::from(spec.dv),
                                        1,
                                    ],
                                )?),
                                history: TensorMut(view(
                                    &state.history,
                                    s,
                                    0,
                                    [cd, spec.history_width],
                                    [u64::from(spec.history_width), 1],
                                )?),
                            },
                            // The planner's derived chunkwise-P2 split for a plan bound
                            // at `active_rows`; steps of at most MIN_VERIFY_ROWS keep 0.
                            gdn_policy.cw_p2_for_step(active_rows as u32),
                        )
                    };
                    BoundMixer::Gdn {
                        norm: weight(if native_kda {
                            crate::checkpoint::GLM_ATTN_O_NORM
                        } else {
                            "linear_attn.norm.weight"
                        })?,
                        prefill: PrefillPlans::bind(
                            bind(rows)?,
                            (rows, verify_rows),
                            |plan, rows| plan.for_rows(rows, None),
                        )?,
                        verify: Vec::new(),
                        replay: Vec::new(),
                        decode: Box::new(bind(1)?),
                    }
                }
            };
            let produces_next_norm = gemma
                || matches!(
                    &*crate::model::layer_program(&engine.model_spec, i)?,
                    [
                        ..,
                        crate::model::LayerStage::PerLayerInput,
                        crate::model::LayerStage::Common(crate::backend::Operator::NextNorm)
                    ]
                );
            ensure!(
                !produces_next_norm
                    || (gemma_ops.is_some()
                        && matches!(norm_mode(&engine.model_spec), RmsMode::Unrounded)),
                "layer-end norm producer requires the bound unrounded branch operation"
            );
            layers.push(Layer {
                linear,
                ffn,
                native,
                input_norm: weight(crate::checkpoint::GLM_INPUT_LAYERNORM)?,
                post_norm: weight(crate::checkpoint::GLM_POST_ATTENTION_LAYERNORM)?,
                pre_ffn_norm: gemma
                    .then(|| weight("pre_feedforward_layernorm.weight"))
                    .transpose()?,
                post_ffn_norm: gemma
                    .then(|| weight("post_feedforward_layernorm.weight"))
                    .transpose()?,
                post_ple_norm: (gemma && engine.model_spec.per_layer_input.is_some())
                    .then(|| {
                        weight(
                            if engine.model_spec.architecture
                                == crate::model_spec::Architecture::EmbeddingGemma2
                            {
                                "ple_block.post_per_layer_input_norm.weight"
                            } else {
                                "post_per_layer_input_norm.weight"
                            },
                        )
                    })
                    .transpose()?,
                layer_scalar: gemma.then(|| weight("layer_scalar")).transpose()?,
                produces_next_norm,
                mixer,
            });
        }
        let module = crate::backend::cuda::cubin::module(&engine.device.ctx, "q38_common")?;
        let head = catalog
            .tensors
            .contains_key("lm_head.weight")
            .then(|| catalog.linear_ref("lm_head.weight", s))
            .transpose()?;
        let runtime = Self {
            attention,
            gdn,
            gemma: gemma_ops,
            checkpoint_dir: checkpoint_dir
                .canonicalize()
                .context("resolve Q38 checkpoint directory")?,
            vision: None,
            vision_bytes: 0,
            media_reserved_bytes: 0,
            audio: None,
            image_blocks: None,
            #[cfg(test)]
            audio_encode_calls: 0,
            #[cfg(test)]
            vision_encode_calls: 0,
            #[cfg(test)]
            glm_calls: (engine.model_spec.architecture
                == crate::model_spec::Architecture::Glm5Next)
                .then(|| std::cell::RefCell::new(vec![[0; 10]; engine.model_spec.layers.len()])),
            positions,
            active_positions,
            gather_positions: crate::backend::cuda::cubin::module(
                &engine.device.ctx,
                "q38_vision_io",
            )?
            .load_function("q38_text_positions")?,
            catalog,
            #[cfg(feature = "cuda")]
            dense_graphs: Vec::new(),
            arena,
            scratch: scratch_buffer,
            kv_scratch,
            prompt: None,
            #[cfg(feature = "cuda")]
            haru: None,
            mask,
            layers,
            head,
            common,
            #[cfg(feature = "cuda")]
            joint: checkpoint_dir
                .join("joint_head.safetensors")
                .is_file()
                .then(|| {
                    crate::backend::cuda::joint_schema::load_joint_weights(
                        checkpoint_dir,
                        &engine.device.stream,
                    )
                })
                .transpose()?,
            advance: module.load_function("q38_advance")?,
            prepared: BTreeSet::new(),
            workspace_rows: u32::try_from(rows)?,
            #[cfg(feature = "cuda")]
            verify_rows,
        };
        #[cfg(feature = "rocm")]
        runtime.bind_linear_calls(engine, invariant)?;
        Ok(runtime)
    }
    /// cfg(test) control readback: nonzero element count and absmax of the
    /// first catalog tensor of `layer` whose name contains `needle`.
    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn plant_readback(
        &self,
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        layer: usize,
        needle: &str,
    ) -> Result<(usize, f32)> {
        let name = self
            .catalog
            .tensors
            .keys()
            .find(|k| k.contains(&format!("layers.{layer}.")) && k.contains(needle))
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("{needle} for layer {layer} not found"))?;
        let host = stream.clone_dtoh(self.catalog.bf16(&name)?)?;
        let nonzero = host.iter().filter(|v| v.to_bits() != 0).count();
        let absmax = host.iter().fold(0.0f32, |m, v| m.max(v.to_f32().abs()));
        Ok((nonzero, absmax))
    }

    #[cfg(feature = "rocm")]
    fn bind_linear_calls(&self, engine: &Engine, invariant: bool) -> Result<()> {
        if engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next
            || engine.model_spec.linear_format.fp8_layout().is_none()
        {
            return Ok(());
        }
        let ops = engine.blas.fp8_ops()?;
        let stream = &engine.device.stream;
        let work = &engine.work;
        let mixer = work.mixer.as_ref().context("HIP mixer workspace missing")?;
        let hidden = engine.model_spec.hidden as usize;
        let q_width = engine.model_spec.q_width as usize;
        let kv_width = (engine.model_spec.kv_heads * engine.model_spec.head_dim) as usize;
        let extent = engine.workspace_rows;
        let buckets = (1..=self.workspace_rows)
            .map(|rows| bucketed_prefill_rows(rows, self.workspace_rows))
            .collect::<Result<BTreeSet<_>>>()?;
        for rows in buckets {
            let rows = rows as usize;
            let invariant = invariant && rows <= crate::linear_plan::MAX_SKINNY_ROWS;
            for layer in &self.layers {
                let input = matrix(&work.n, stream, 0, rows, hidden)?;
                let (role, width) = match &layer.mixer {
                    BoundMixer::Dsa { .. } => anyhow::bail!("HIP DSA projections are not bound"),
                    BoundMixer::Flint { .. } => {
                        anyhow::bail!("Flint FP8 mixer binding is unsupported")
                    }
                    BoundMixer::Gemma { .. } => {
                        anyhow::bail!("HIP Gemma FP8 projections are not bound")
                    }
                    BoundMixer::Attention { .. } => {
                        for (role, width, offset) in [
                            (crate::checkpoint::GLM_ATTN_Q_PROJ, 2 * q_width, 0),
                            (
                                crate::checkpoint::GLM_ATTN_K_PROJ,
                                kv_width,
                                extent * 2 * q_width,
                            ),
                            (
                                crate::checkpoint::GLM_ATTN_V_PROJ,
                                kv_width,
                                extent * (2 * q_width + kv_width),
                            ),
                        ] {
                            layer.linear.bind_call(
                                ops,
                                role,
                                input,
                                &TensorMut(matrix(&work.qkv, stream, offset, rows, width)?),
                                invariant,
                            )?;
                        }
                        (crate::checkpoint::GLM_ATTN_O_PROJ, q_width)
                    }
                    BoundMixer::Gdn { .. } => {
                        let spec = self.gdn.as_ref().context("HIP GDN shape missing")?;
                        let value = (spec.hv * spec.dv) as usize;
                        let heads = spec.hv as usize;
                        for (role, buffer, width, offset) in [
                            (
                                "linear_attn.in_proj_qkv.weight",
                                &work.qkv,
                                spec.conv_dim()? as usize,
                                0,
                            ),
                            ("linear_attn.in_proj_z.weight", &mixer.gate, value, 0),
                            ("linear_attn.in_proj_a.weight", &mixer.ab, heads, 0),
                            (
                                "linear_attn.in_proj_b.weight",
                                &mixer.ab,
                                heads,
                                extent * heads,
                            ),
                        ] {
                            layer.linear.bind_call(
                                ops,
                                role,
                                input,
                                &TensorMut(matrix(buffer, stream, offset, rows, width)?),
                                invariant,
                            )?;
                        }
                        ("linear_attn.out_proj.weight", value)
                    }
                };
                layer.linear.bind_call(
                    ops,
                    role,
                    matrix(&work.attn, stream, 0, rows, width)?,
                    &TensorMut(matrix(&work.out, stream, 0, rows, hidden)?),
                    invariant,
                )?;
                if matches!(layer.ffn, BoundFfn::Dense) {
                    let intermediate = engine.model_spec.intermediate as usize;
                    for (role, offset) in [
                        (crate::checkpoint::GLM_MLP_GATE_PROJ, 0),
                        (crate::checkpoint::GLM_MLP_UP_PROJ, extent * intermediate),
                    ] {
                        layer.linear.bind_call(
                            ops,
                            role,
                            input,
                            &TensorMut(matrix(&work.gu, stream, offset, rows, intermediate)?),
                            invariant,
                        )?;
                    }
                    layer.linear.bind_call(
                        ops,
                        crate::checkpoint::GLM_MLP_DOWN_PROJ,
                        matrix(&work.act, stream, 0, rows, intermediate)?,
                        &TensorMut(matrix(&work.out, stream, 0, rows, hidden)?),
                        invariant,
                    )?;
                }
            }
        }
        Ok(())
    }
    fn prepare(
        &mut self,
        blas: &Blas,
        rows: u32,
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<()> {
        self.prepare_dimensions(blas, rows, spec.vocab, spec.hidden)
    }
    fn prepare_dimensions(
        &mut self,
        blas: &Blas,
        rows: u32,
        vocab: u32,
        hidden: u32,
    ) -> Result<()> {
        if self.prepared.contains(&rows) {
            return Ok(());
        }
        for layer in &mut self.layers {
            layer.linear.prepare(blas, rows)?;
            layer.ffn.prepare(blas, rows)?;
        }
        if let Some(ple) = self.gemma.as_ref().and_then(|ops| ops.ple.as_ref()) {
            blas.prepare_fixed(rows, ple.projection.shape[0], ple.projection.shape[1])?;
        }
        if let Some((weight, _)) = self
            .gemma
            .as_ref()
            .and_then(|ops| ops.embedding_projection.as_ref())
        {
            blas.prepare_fixed(rows, weight.shape[0], weight.shape[1])?;
        }
        if self.head.is_none()
            && self
                .gemma
                .as_ref()
                .and_then(|ops| ops.embedding_projection.as_ref())
                .is_none()
        {
            blas.prepare_fixed(rows, vocab, hidden)?;
        }
        self.prepared.insert(rows);
        Ok(())
    }
    pub(super) fn prepare_prefill_rows(
        &mut self,
        blas: &Blas,
        rows: u32,
        vocab: u32,
        hidden: u32,
    ) -> Result<()> {
        let bound = bucketed_prefill_rows(rows, self.workspace_rows)?;
        self.prepare_dimensions(blas, bound, vocab, hidden)
    }
    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn gemma_logits(
        &self,
        stream: &Arc<CudaStream>,
        row: usize,
        vocab: usize,
    ) -> Result<Vec<bf16>> {
        let ops = self.gemma.as_ref().context("Gemma 4 operations missing")?;
        ensure!(
            row < ops.logits.len() / vocab,
            "Gemma 4 logit row outside binding"
        );
        stream
            .clone_dtoh(&ops.logits.slice(row * vocab..(row + 1) * vocab))
            .context("Gemma device readback failed")
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn gemma_rope_table(
        &self,
        stream: &Arc<CudaStream>,
        full: bool,
        positions: &[usize],
        capacity: usize,
    ) -> Result<Vec<bf16>> {
        let ops = self.gemma.as_ref().context("Gemma 4 operations missing")?;
        let d = if full { 512 } else { 256 };
        let table = &ops.rope_tables[usize::from(full)];
        let mut out = Vec::with_capacity(positions.len() * d);
        for &position in positions {
            ensure!(position < capacity, "RoPE table position outside capacity");
            out.extend(stream.clone_dtoh(&table.slice(position * d..(position + 1) * d))?);
        }
        Ok(out)
    }

    pub(super) fn linear_rows(&self, rows: u32, phase: ExecutionPhase) -> Result<u32> {
        if phase == ExecutionPhase::Decode {
            return Ok(rows);
        }
        let bound = bucketed_prefill_rows(rows, self.workspace_rows)?;
        ensure!(
            self.prepared.contains(&bound),
            "Q38 prefill Lt bucket {bound} was not bound before Ready"
        );
        Ok(bound)
    }

    fn ensure_complete(&self) -> Result<()> {
        // These allocations own every address retained by the operator plans.
        ensure!(
            self.catalog.bytes > 0
                && self.arena.as_ref().is_none_or(|a| !a.is_empty())
                && self.mask.len() == 64,
            "Q38 owners missing"
        );
        Ok(())
    }

    #[cfg(all(feature = "cuda", test))]
    pub(crate) fn count_expert_unions_for_rows2(&self, stream: &Arc<CudaStream>) -> Result<usize> {
        let mut count = 0;
        for layer in &self.layers {
            if let Some(native) = &layer.native {
                let plan = native.plans.get(1).context("2-row native plan missing")?;
                let (ids, _) = plan.read_route(stream)?;
                let mut layer_set = std::collections::BTreeSet::<i32>::new();
                if ids.len() >= 16 {
                    layer_set.extend(&ids[..8]);
                    layer_set.extend(&ids[8..16]);
                }
                count += layer_set.len();
            }
        }
        Ok(count)
    }
}
impl Engine {
    #[cfg(feature = "cuda")]
    pub(super) fn glm_graph_count(&self) -> usize {
        self.qwen.as_ref().map_or(0, |runtime| {
            runtime
                .layers
                .iter()
                .filter_map(|layer| layer.native.as_ref())
                .filter(|native| native.graphs.is_some())
                .count()
                * 2
        })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn capture_glm(&mut self) -> Result<()> {
        ensure!(!self.poisoned, "GLM capture requires healthy state");
        ensure!(
            self.position < self.capacity,
            "GLM capture exceeds capacity"
        );
        ensure!(self.spec.is_none(), "GLM graph draft is not bound");
        self.ensure_decode()?;
        self.prepare(1)?;
        let runtime = self.qwen.as_ref().context("GLM graph runtime missing")?;
        let first = runtime
            .layers
            .iter()
            .position(|layer| layer.native.is_some())
            .context("GLM graph native FFN missing")?;
        ensure!(
            runtime.layers[first..]
                .iter()
                .all(|layer| layer.native.is_some()),
            "GLM graph routed layers must form a contiguous suffix"
        );
        let count = runtime.layers.len() - first;
        if self.glm_graph_count() == count * 2 {
            return Ok(());
        }
        ensure!(self.glm_graph_count() == 0, "partial GLM graph publication");
        self.device.finish_upload()?;
        let before = self.device.ctx.mem_get_info()?.0;
        let mut graphs = Vec::with_capacity(count);
        let result = (|| -> Result<()> {
            for layer in first..self.config.num_hidden_layers {
                let prefix = super::moe::graphs::record(self, |engine| {
                    engine.glm_graph_segment(layer, first, false)
                })?;
                let suffix = super::moe::graphs::record(self, |engine| {
                    engine.glm_graph_segment(layer, first, true)
                })?;
                graphs.push((prefix, suffix));
            }
            Ok(())
        })();
        if let Err(error) = result {
            self.poisoned = true;
            return Err(error.context("GLM graph capture transaction"));
        }
        let after = self.device.ctx.mem_get_info()?.0;
        eprintln!(
            "{}",
            serde_json::json!({"glm_graph_binding": {
                "segments": graphs.len() * 2,
                "allocation_bytes": before.saturating_sub(after),
                "capacity_basis": "free memory after graph allocation"
            }})
        );
        let runtime = self.qwen.as_mut().context("GLM graph runtime missing")?;
        for (native, pair) in runtime.layers[first..]
            .iter_mut()
            .filter_map(|layer| layer.native.as_mut())
            .zip(graphs)
        {
            native.graphs = Some(pair);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn glm_graph_segment(&mut self, layer: usize, first: usize, suffix: bool) -> Result<()> {
        use crate::model::{LayerProgram, LayerStage};
        let step = crate::backend::Step {
            rows: 1,
            input: crate::backend::Input::Token,
            mask: crate::backend::Mask::Causal,
            head: Head::Last,
        };
        let LayerProgram::Hc(stages) = crate::model::layer_program(&self.model_spec, layer)? else {
            anyhow::bail!("GLM graph requires mHC layer program");
        };
        let split = stages
            .iter()
            .position(|stage| matches!(stage, LayerStage::Ffn))
            .context("GLM graph layer program has no FFN")?;
        if !suffix && layer == first {
            self.run_operator(crate::backend::Operator::Embed, 0, step, &mut None)?;
            self.hc
                .as_mut()
                .context("GLM graph mHC missing")?
                .begin_embedded(&self.device.stream, 1, &self.work.x)?;
            for dense in 0..first {
                self.run_layer(dense, step, &mut None)?;
            }
        }
        if suffix {
            let stream = &self.device.stream;
            let native = self
                .qwen
                .as_ref()
                .and_then(|runtime| runtime.layers[layer].native.as_ref())
                .context("GLM graph native FFN missing")?;
            let hidden = self.model_spec.hidden as usize;
            native.plans[0].run(
                stream,
                matrix(&self.work.n, stream, 0, 1, hidden)?,
                &TensorMut(matrix(&self.work.out, stream, 0, 1, hidden)?),
            )?;
            #[cfg(test)]
            if let Some(calls) = self.qwen.as_ref().and_then(|q| q.glm_calls.as_ref()) {
                calls.borrow_mut()[layer][split] += 1;
            }
        }
        for (index, stage) in stages.into_iter().enumerate() {
            if (suffix && index <= split) || (!suffix && index >= split) {
                continue;
            }
            self.run_layer_stage(index, stage, layer, step, &mut None)?;
        }
        #[cfg(test)]
        if suffix {
            self.check_capture_layer(layer)?;
        }
        if !suffix {
            self.qwen
                .as_ref()
                .and_then(|runtime| runtime.layers[layer].native.as_ref())
                .context("GLM graph native FFN missing")?
                .plans[0]
                .enqueue_route(
                    &self.device.stream,
                    matrix(
                        &self.work.n,
                        &self.device.stream,
                        0,
                        1,
                        self.model_spec.hidden as usize,
                    )?,
                )?;
        } else if layer + 1 == self.config.num_hidden_layers {
            self.run_operator(crate::backend::Operator::Head, 0, step, &mut None)?;
            self.qwen_advance()?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(super) fn run_glm_graph(&mut self) -> Result<()> {
        let runtime = self.qwen.as_mut().context("GLM graph runtime missing")?;
        let slots = self
            .moe_slots
            .as_mut()
            .context("GLM graph tier slots missing")?;
        if !slots.request_open {
            slots.begin_staging_request()?;
        }
        slots.begin_token()?;
        let executed = (|| -> Result<()> {
            for native in runtime
                .layers
                .iter_mut()
                .filter_map(|layer| layer.native.as_mut())
            {
                native
                    .graphs
                    .as_ref()
                    .context("GLM decode graphs are not captured")?
                    .0
                    .launch()?;
                native.service_tier(&self.device.stream, 1, slots)?;
                native
                    .graphs
                    .as_ref()
                    .context("GLM decode graphs are not captured")?
                    .1
                    .launch()?;
                slots.record_all_readers(&self.device.stream)?;
            }
            Ok(())
        })();
        let completed = slots.finish_token();
        executed?;
        completed
    }

    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(super) fn inject_moe_test_positions(&mut self, axes: [&[i32]; 3]) -> Result<()> {
        let rows = axes[0].len();
        let first = *axes[0]
            .first()
            .context("layer injection positions are empty")?;
        ensure!(
            first >= 0
                && axes.iter().all(|a| a.len() == rows
                    && a.iter()
                        .all(|&v| v >= 0 && (v as u32) < self.model_spec.max_position)),
            "invalid layer injection position axes"
        );
        if let Some(runtime) = self.qwen.as_mut() {
            let packed = (0..rows)
                .flat_map(|row| axes.map(|a| a[row]))
                .collect::<Vec<_>>();
            self.device
                .stream
                .memcpy_htod(&packed, &mut runtime.active_positions.slice_mut(..rows * 3))?;
            self.state.set_sequence(
                &self.device.stream,
                first as u32,
                rows as u32,
                self.workspace_rows as u32,
            )?;
        } else {
            ensure!(
                axes.iter()
                    .all(|axis| axis.iter().enumerate().all(|(r, &v)| v == first + r as i32)),
                "legacy layer injection requires contiguous equal position axes"
            );
        }
        self.position = first as usize;
        self.device
            .stream
            .memcpy_htod(&[first], &mut self.work.position)?;
        Ok(())
    }

    #[cfg(any(feature = "cuda", test))]
    pub(super) fn bind_gdn_snapshots(
        &mut self,
        snapshots: &[super::super::state::GdnState],
        verify_rows: usize,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let stream = &self.device.stream;
        let g = *q
            .gdn
            .as_ref()
            .context("GDN snapshots have no GDN specification")?;
        let cd = g.conv_dim()?;
        ensure!(
            (1..=g.snapshot_limit()? as usize).contains(&verify_rows),
            "GDN hv={} verify_rows={verify_rows} exceeds snapshot bound={}",
            g.hv,
            g.snapshot_limit()?
        );
        let mut states = snapshots.iter();
        for layer in &mut q.layers {
            if let BoundMixer::Gdn {
                prefill, verify, ..
            } = &mut layer.mixer
            {
                let state = states.next().context("missing GDN snapshot allocation")?;
                let state_width = (g.hv * g.dk * g.dv) as usize;
                let history_width = (cd * g.history_width) as usize;
                let slots = state.s.len() / state_width;
                ensure!(
                    slots > 0
                        && slots < g.snapshot_limit()? as usize
                        && slots >= verify_rows - 1
                        && state.s.len() == slots * state_width
                        && state.history.len() == slots * history_width,
                    "GDN snapshot storage hv={} rows={verify_rows} slots={slots} state_words={} history_words={}",
                    g.hv,
                    state.s.len(),
                    state.history.len()
                );
                let s = view(
                    &state.s,
                    stream,
                    0,
                    [slots as u32, g.hv, g.dk, g.dv],
                    [
                        u64::from(g.hv * g.dk * g.dv),
                        u64::from(g.dk * g.dv),
                        u64::from(g.dv),
                        1,
                    ],
                )?;
                let h = view(
                    &state.history,
                    stream,
                    0,
                    [slots as u32, cd, g.history_width],
                    [
                        u64::from(cd * g.history_width),
                        u64::from(g.history_width),
                        1,
                    ],
                )?;
                *verify = (1..=verify_rows)
                    .map(|rows| prefill.full.for_rows(rows as u32, Some((s, h))))
                    .collect::<Result<_>>()?;
            }
        }
        ensure!(states.next().is_none(), "extra GDN snapshot allocation");
        Ok(())
    }

    pub(super) fn bind_gdn_verify_inputs(&mut self, verify_rows: usize) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let inputs = &self.spec.as_ref().context("MoE chain missing")?.gdn_inputs;
        let stream = &self.device.stream;
        let g = q.gdn.as_ref().context("GDN verify runtime missing")?;
        let cd = g.conv_dim()? as usize;
        let hv = g.hv as usize;
        let a_width = g.ab_width()? as usize - hv;
        ensure!(
            (2..=g.snapshot_limit()? as usize).contains(&verify_rows),
            "GDN hv={} verify_rows={verify_rows} exceeds snapshot bound={}",
            g.hv,
            g.snapshot_limit()?
        );
        let slots = verify_rows - 1;
        let mut items = inputs.iter();
        for layer in &mut q.layers {
            if let BoundMixer::Gdn {
                prefill,
                verify,
                replay,
                ..
            } = &mut layer.mixer
            {
                let input = items
                    .next()
                    .context("missing GDN verify input allocation")?;
                ensure!(
                    input.qkv.len() == slots * cd && input.ab.len() == slots * (a_width + hv),
                    "GDN verify input storage hv={} rows={verify_rows} slots={slots} qkv={} ab={}",
                    g.hv,
                    input.qkv.len(),
                    input.ab.len()
                );
                let qkv = matrix(&input.qkv, stream, 0, slots, cd)?;
                let a = match g.gate_mode {
                    crate::op_contract::GdnGateMode::PerHead => {
                        GdnGateInput::PerHead(matrix(&input.ab, stream, 0, slots, hv)?)
                    }
                    crate::op_contract::GdnGateMode::PerChannel { .. } => {
                        GdnGateInput::PerChannel(heads(&input.ab, stream, 0, slots, g.hv, g.dv)?)
                    }
                };
                let b = matrix(&input.ab, stream, slots * a_width, slots, hv)?;
                *verify = (1..=verify_rows)
                    .map(|rows| prefill.full.for_verify(rows as u32, None))
                    .collect::<Result<_>>()?;
                *replay = (1..=slots)
                    .map(|rows| prefill.full.for_verify(rows as u32, Some((qkv, a, b))))
                    .collect::<Result<_>>()?;
            }
        }
        ensure!(items.next().is_none(), "extra GDN verify input allocation");
        Ok(())
    }

    pub(super) fn replay_gdn_prefix(&mut self, start: usize, committed: usize) -> Result<()> {
        ensure!(committed > 0, "GDN replay requires committed > 0");
        let s = &self.device.stream;
        self.state.set_sequence(
            s,
            start as u32,
            committed as u32,
            self.workspace_rows as u32,
        )?;
        let meta = self.state.seq_ref(s)?;
        let q = self.qwen.as_ref().context("Q38 runtime missing")?;
        for layer in &q.layers {
            if let BoundMixer::Gdn { replay, .. } = &layer.mixer {
                let plan = replay
                    .get(committed - 1)
                    .context("GDN replay plan missing")?;
                GdnOps::run_step(
                    plan,
                    s,
                    meta,
                    ExecutionPhase::Prefill,
                    scratch(&q.scratch, s),
                    true,
                    None,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn reset_qwen_positions(&mut self) -> Result<()> {
        if let Some(q) = self.qwen.as_mut() {
            q.image_blocks = None;
            #[cfg(test)]
            {
                q.vision_encode_calls = 0;
                q.audio_encode_calls = 0;
            }
            let positions =
                crate::vision_input::PositionPlan::text(1, self.capacity)?.packed_axes()?;
            self.device
                .stream
                .memcpy_htod(&positions, &mut q.positions)?;
        }
        Ok(())
    }

    pub fn prefill_multimodal(
        &mut self,
        input: &crate::vision_input::MultimodalInput<'_>,
        mut trace: Option<&mut Trace>,
    ) -> Result<u32> {
        self.closure.assert_ready()?;
        if self.recurrent.is_some() {
            return self.prefill_recurrent_media(input, trace);
        }
        ensure!(
            !trace.as_ref().is_some_and(|t| t.all_layers) || input.input_ids.len() <= self.chunk,
            "all-layer multimodal trace requires one complete prompt chunk"
        );
        self.prepare_multimodal(input, trace.as_deref_mut())?;
        let identities;
        let ids = if matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        ) {
            let image = self
                .model_spec
                .vision
                .as_ref()
                .context("vision configuration missing")?
                .image_token;
            identities = input
                .input_ids
                .iter()
                .map(|&id| {
                    if id == image
                        || self
                            .model_spec
                            .audio
                            .as_ref()
                            .is_some_and(|a| id == a.tokens()[0])
                    {
                        0
                    } else {
                        id
                    }
                })
                .collect::<Vec<_>>();
            &identities
        } else {
            input.input_ids
        };
        let result = self.prefill_inner(ids, trace, ids.len());
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    pub(super) fn embedding_projection(
        &self,
    ) -> Result<(Tensor<bf16, 2>, CudaFunction, CudaFunction)> {
        let (weight, pool) = self
            .qwen
            .as_ref()
            .context("Gemma runtime missing")?
            .gemma
            .as_ref()
            .context("Gemma operations missing")?
            .embedding_projection
            .as_ref()
            .context("embedding projection missing")?;
        let normalize = self
            .qwen
            .as_ref()
            .context("Gemma runtime missing")?
            .gemma
            .as_ref()
            .context("Gemma operations missing")?
            .embedding_normalize
            .as_ref()
            .context("embedding normalize missing")?;
        Ok((*weight, pool.clone(), normalize.clone()))
    }

    pub(super) fn multimodal_request_bytes(
        model: &crate::model_spec::ModelSpec,
        input: &crate::vision_input::MultimodalInput<'_>,
        plan: &crate::vision_input::PositionPlan,
        capacity: usize,
        trace: bool,
    ) -> Result<(usize, usize, [usize; 2])> {
        let audio_bytes = if input.audio.is_empty() {
            [0; 2]
        } else {
            super::audio_runtime::AudioRuntime::request_bytes(model, input, plan, capacity)?
        };
        let vision_bytes = if plan.slots().is_empty() {
            0
        } else {
            super::vision_runtime::VisionRuntime::request_bytes(model, input, capacity, trace)?
        };
        let feature_bytes = plan
            .feature_rows()
            .checked_mul(model.hidden as usize)
            .and_then(|n| n.checked_mul(2))
            .context("media feature bytes overflow")?;
        let block_bytes = if model.per_layer_input.is_none()
            && model.architecture == crate::model_spec::Architecture::Gemma4
            && !plan.slots().is_empty()
        {
            capacity
                .checked_mul(8)
                .context("image block bytes overflow")?
        } else {
            0
        };
        let mut request = audio_bytes;
        for bytes in &mut request {
            if *bytes != 0 {
                *bytes = bytes
                    .checked_add(feature_bytes)
                    .context("audio request bytes overflow")?;
            }
            *bytes = vision_bytes
                .max(*bytes)
                .checked_add(block_bytes)
                .context("media request bytes overflow")?;
        }
        Ok((audio_bytes[0], vision_bytes, request))
    }

    pub(super) fn prepare_multimodal(
        &mut self,
        input: &crate::vision_input::MultimodalInput<'_>,
        mut trace: Option<&mut Trace>,
    ) -> Result<()> {
        #[cfg(feature = "rocm")]
        ensure!(
            self.model_spec.architecture != crate::model_spec::Architecture::Gemma4,
            "Gemma 4 media attention kernels are not built for HIP"
        );
        ensure!(self.qwen.is_some(), "packed images require Qwen");
        ensure!(
            self.state.kv.iter().all(|kv| kv.compact.is_none()),
            "8-bit KV is qualified for text only"
        );
        ensure!(
            !self.poisoned && self.position == 0 && self.images.is_none(),
            "multimodal prefill requires a healthy, reset sequence"
        );
        let plan = input.validate(&self.model_spec, self.capacity)?;
        let positions = plan.packed_axes()?;
        let (audio_bytes, vision_bytes, request) = Self::multimodal_request_bytes(
            &self.model_spec,
            input,
            &plan,
            self.capacity,
            trace.is_some(),
        )?;
        let request_bytes = request[usize::from(self.device.info.arch.fp16_stored_half())];
        self.qwen
            .as_ref()
            .context("media runtime missing")?
            .check_media_reservation(audio_bytes != 0, vision_bytes != 0, request_bytes)?;
        if audio_bytes != 0 {
            self.prepare_audio_weights(request_bytes)?;
        }
        if vision_bytes != 0 {
            self.prepare_vision_weights(request_bytes)?;
        }
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let (free, total) = self.device.ctx.mem_get_info()?;
        let reserve = if q.media_reserved_bytes == 0 {
            total / 16
        } else {
            0
        };
        ensure!(
            free.checked_sub(reserve)
                .is_some_and(|n| request_bytes <= n),
            "vision request exceeds memory budget: required={request_bytes} free={free}"
        );
        self.poisoned = true;
        let images = if vision_bytes != 0 {
            let vision = q.vision.as_ref().context("vision runtime missing")?;
            let request = vision.prepare(
                &self.device,
                &mut self.blas,
                input,
                plan.clone(),
                reserve,
                trace.is_some(),
            )?;
            let images = vision.encode(
                &self.device.stream,
                &self.blas,
                request,
                trace.as_deref_mut(),
            )?;
            #[cfg(test)]
            {
                q.vision_encode_calls += 1;
            }
            images
        } else {
            q.audio
                .as_ref()
                .context("audio runtime missing")?
                .empty_features(&self.device, plan.clone())?
        };
        if audio_bytes != 0 {
            let audio = q.audio.as_ref().context("audio runtime missing")?;
            let request = audio.prepare(&self.device, &mut self.blas, input, &plan)?;
            audio.encode(
                &self.device.stream,
                &self.blas,
                request,
                &images.features,
                trace.as_deref_mut(),
            )?;
            #[cfg(test)]
            {
                q.audio_encode_calls += if matches!(
                    self.model_spec.audio,
                    Some(crate::model_spec::AudioConfig::Raw(_))
                ) {
                    1
                } else {
                    input.audio.len()
                };
            }
        }
        if self.model_spec.architecture == crate::model_spec::Architecture::Gemma4
            && self.model_spec.per_layer_input.is_none()
            && !plan.slots().is_empty()
        {
            ensure!(
                plan.slots()
                    .iter()
                    .all(|slot| slot.tokens.len() <= self.chunk),
                "prefill workspace cannot fit a complete image block"
            );
            q.image_blocks = Some(self.device.stream.clone_htod(&plan.image_blocks()?)?);
        }
        if let Some(trace) = trace.as_mut() {
            let values = self.device.stream.clone_dtoh(&images.features)?;
            trace.add(
                "media_features".into(),
                vec![plan.feature_rows(), self.model_spec.hidden as usize],
                media_feature_values(&values, self.device.info.arch.fp16_stored_half()),
            )?;
        }
        self.device
            .stream
            .memcpy_htod(&positions, &mut q.positions)?;
        self.device.stream.synchronize()?;
        self.images = Some(images);
        self.poisoned = false;
        Ok(())
    }

    pub fn prepare_resident_vision(&mut self) -> Result<()> {
        if self.model_spec.vision.is_some() {
            self.prepare_vision_weights(0)?;
        }
        Ok(())
    }

    pub(crate) fn check_resident_vision_budget(
        dir: &Path,
        options: &crate::spec::Options,
    ) -> Result<()> {
        let spec = crate::model_spec::ModelSpec::read(dir)?;
        if spec.vision.is_none() {
            return Ok(());
        }
        let checkpoint = crate::checkpoint::MappedCheckpoint::open(dir)?;
        let main_bytes = checkpoint
            .manifest(&spec, crate::checkpoint::LoadPolicy::TextOnly)?
            .resident_bytes;
        let vision_bytes = checkpoint
            .manifest(&spec, crate::checkpoint::LoadPolicy::VisionOnly)?
            .resident_bytes;
        let kv_bytes = spec
            .layers
            .iter()
            .filter(|layer| layer.mixer == Mixer::FullAttention)
            .count()
            .checked_mul(options.capacity)
            .and_then(|n| n.checked_mul(spec.kv_heads as usize))
            .and_then(|n| n.checked_mul(spec.head_dim as usize))
            .and_then(|n| n.checked_mul(4))
            .context("resident KV byte count overflow")?;
        let mtp_bytes = crate::mtp::attachment_bytes(&spec, options.capacity, 1, true)?;
        let minimum = [main_bytes, vision_bytes, kv_bytes, mtp_bytes]
            .into_iter()
            .try_fold(0usize, |sum, n| {
                sum.checked_add(n).context("resident byte count overflow")
            })?;
        let device = Device::new(options.device)?;
        let (free, total) = device.ctx.mem_get_info()?;
        ensure!(
            free.checked_sub(total / 16).is_some_and(|n| minimum <= n),
            "co-resident MTP/vision/KV minimum exceeds memory budget: main_weights_bytes={main_bytes} mtp_minimum_bytes={mtp_bytes} vision_bytes={vision_bytes} kv_bytes={kv_bytes} minimum_required_bytes={minimum} free_bytes={free} reserve_bytes={}",
            total / 16
        );
        Ok(())
    }

    fn prepare_audio_weights(&mut self, request_bytes: usize) -> Result<()> {
        ensure!(
            !(matches!(
                self.model_spec.audio,
                Some(crate::model_spec::AudioConfig::Encoder(_))
            ) && self.device.info.arch.fp16_stored_half()),
            "Gemma4 audio encoder requires native BF16 support; device architecture {} uses FP16 stored half",
            self.device.info.arch
        );
        let q = self.qwen.as_mut().context("audio text runtime missing")?;
        q.check_media_reservation(true, false, request_bytes)?;
        if q.audio.is_some() {
            return Ok(());
        }
        let manifest = crate::checkpoint::MappedCheckpoint::open(&q.checkpoint_dir)?
            .manifest(&self.model_spec, crate::checkpoint::LoadPolicy::AudioOnly)?;
        let needed = manifest
            .resident_bytes
            .checked_add(request_bytes)
            .and_then(|n| n.checked_add(1024 * 1024))
            .context("audio resident budget overflow")?;
        let (free, total) = self.device.ctx.mem_get_info()?;
        let reserve = if q.media_reserved_bytes == 0 {
            total / 16
        } else {
            0
        };
        ensure!(
            free.checked_sub(reserve).is_some_and(|n| needed <= n),
            "audio weights/workspace exceed memory budget: additional_required_bytes={needed} free_bytes={free} reserve_bytes={}",
            reserve
        );
        self.poisoned = true;
        let mut catalog = WeightCatalog::load_with_policy(
            &q.checkpoint_dir,
            &self.model_spec,
            &self.device,
            crate::checkpoint::LoadPolicy::AudioOnly,
        )?;
        q.audio = Some(super::audio_runtime::AudioRuntime::from_catalog(
            &self.model_spec,
            &mut catalog,
            &self.device,
            &mut self.blas,
            q.common.clone(),
        )?);
        ensure!(catalog.tensors.is_empty(), "audio weights left unbound");
        self.device.finish_upload()?;
        self.poisoned = false;
        Ok(())
    }

    fn prepare_vision_weights(&mut self, request_bytes: usize) -> Result<()> {
        let kv_bytes = self
            .state
            .kv
            .iter()
            .map(|v| (v.k.len() + v.v.len()) * size_of::<bf16>())
            .sum::<usize>();
        #[cfg(feature = "cuda")]
        let mtp_bytes = if self.mtp.is_some() {
            crate::mtp::attachment_bytes(&self.model_spec, self.capacity, self.chunk, true)?
        } else {
            0
        };
        #[cfg(feature = "rocm")]
        let mtp_bytes = 0usize;
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        q.check_media_reservation(false, true, request_bytes)?;
        if q.vision.is_none() {
            let manifest = crate::checkpoint::MappedCheckpoint::open(&q.checkpoint_dir)?
                .manifest(&self.model_spec, crate::checkpoint::LoadPolicy::VisionOnly)?;
            let needed = manifest
                .resident_bytes
                .checked_add(request_bytes)
                .context("vision resident/workspace overflow")?;
            let (free, total) = self.device.ctx.mem_get_info()?;
            let reserve = if q.media_reserved_bytes == 0 {
                total / 16
            } else {
                0
            };
            eprintln!(
                "{}",
                serde_json::json!({"serve_resident_budget": {
                    "main_weights_bytes": self.weights.bytes, "mtp_attachment_bytes": mtp_bytes,
                    "vision_weights_bytes": manifest.resident_bytes, "kv_bytes": kv_bytes,
                    "request_bytes": request_bytes, "free_bytes": free, "reserve_bytes": reserve,
                    "additional_required_bytes": needed, "chunk": self.chunk,
                }})
            );
            ensure!(
                free.checked_sub(reserve).is_some_and(|n| needed <= n),
                "co-resident MTP/vision/KV exceeds memory budget: mtp_bytes={mtp_bytes} vision_bytes={} kv_bytes={kv_bytes} request_bytes={request_bytes} additional_required_bytes={needed} free_bytes={free} reserve_bytes={}",
                manifest.resident_bytes,
                reserve
            );
            self.poisoned = true;
            let mut catalog = WeightCatalog::load_with_policy(
                &q.checkpoint_dir,
                &self.model_spec,
                &self.device,
                crate::checkpoint::LoadPolicy::VisionOnly,
            )?;
            q.vision = Some(super::vision_runtime::VisionRuntime::from_catalog(
                &self.model_spec,
                &mut catalog,
                &self.device,
                q.common.clone(),
            )?);
            ensure!(catalog.tensors.is_empty(), "vision weights left unbound");
            q.vision_bytes = catalog.bytes;
            self.device.finish_upload()?;
            self.poisoned = false;
        }
        Ok(())
    }

    pub(super) fn load_qwen(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        settings: Settings,
        mode: super::SetupMode,
        model_spec: crate::model_spec::ModelSpec,
    ) -> Result<Self> {
        match model_spec.architecture {
            crate::model_spec::Architecture::Flint => require_flint_geometry(&model_spec)?,
            crate::model_spec::Architecture::Glm5Next => require_glm_geometry(&model_spec)?,
            crate::model_spec::Architecture::Gemma4
            | crate::model_spec::Architecture::EmbeddingGemma2 => {
                require_gemma_geometry(&model_spec)?
            }
            _ => require_qwen35_geometry(&model_spec)?,
        }
        let write = mode.writes();
        #[cfg(feature = "cuda")]
        let reserve_mtp = matches!(mode, super::SetupMode::Mtp { .. });
        #[cfg(feature = "rocm")]
        let reserve_mtp = false;
        #[cfg(feature = "rocm")]
        ensure!(
            matches!(
                model_spec.architecture,
                crate::model_spec::Architecture::MiniCpmV47
                    | crate::model_spec::Architecture::Qwen35Text
                    | crate::model_spec::Architecture::Flint
                    | crate::model_spec::Architecture::Gemma4
                    | crate::model_spec::Architecture::Glm5Next
            ) && !settings.prefix_cache
                && settings.kv_format == crate::kv::KvFormat::Bf16,
            "HIP hybrid setup requires MiniCPM-V-4.7, Qwen3.8, Flint, Gemma 4 or GLM-5.3 with BF16 KV and no persistent prefix cache"
        );
        let glm = model_spec.architecture == crate::model_spec::Architecture::Glm5Next;
        ensure!(
            model_spec.moe.is_none() || !reserve_mtp || glm,
            "MoE MTP attachment is not bound: architecture={:?}",
            model_spec.architecture
        );
        ensure!(
            model_spec.moe.is_none() || !settings.prefix_cache,
            "MoE prefix_cache=true has no delegated-expert content identity"
        );
        let started = Instant::now();
        let flint = model_spec.architecture == crate::model_spec::Architecture::Flint;
        let gemma = matches!(
            model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        if model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            ensure!(
                !settings.prefix_cache
                    && settings.draft_model.is_none()
                    && !reserve_mtp
                    && settings.kv_format == crate::kv::KvFormat::Bf16,
                "EmbeddingGemma-2 supports only resident BF16 whole-input embedding"
            );
        }
        let attention = if flint || glm || gemma {
            None
        } else {
            Some(FullAttentionSpec::from_model(&model_spec)?)
        };
        let gdn = if flint || gemma {
            None
        } else {
            Some(GdnSpec::from_model(&model_spec)?)
        };
        let kv_width = model_spec.kv_heads * model_spec.head_dim;
        ensure!(
            !flint || settings.kv_format == crate::kv::KvFormat::Bf16,
            "Flint requires BF16 KV, received {:?}",
            settings.kv_format
        );
        let config = model_spec.config();
        let draft_config = settings
            .draft_model
            .as_deref()
            .filter(|_| model_spec.moe.is_some())
            .map(|path| crate::dspark::DraftConfig::read(path, &config))
            .transpose()?;
        ensure!(
            draft_config.is_none() || settings.kv_format == crate::kv::KvFormat::Bf16,
            "MoE DSpark requires BF16 target KV, received {:?}",
            settings.kv_format
        );
        let verify_rows = match mode {
            #[cfg(feature = "cuda")]
            super::SetupMode::Mtp { verify_rows } => verify_rows,
            _ => draft_config
                .as_ref()
                .map(|draft| draft.target_rows(&model_spec))
                .transpose()?
                .unwrap_or(if glm { 1 } else { crate::mtp::MAX_VERIFY_ROWS }),
        };
        let capture_layers = if let Some(draft) = &draft_config {
            Some(draft.target_layer_ids.clone())
        } else {
            settings
                .draft_model
                .as_deref()
                .map(|path| crate::dspark::read_capture_layers(path, &config))
                .transpose()?
        };
        let target_transaction_bytes = draft_config
            .as_ref()
            .map(|draft| draft.target_state_bytes(&model_spec))
            .transpose()?
            .unwrap_or(0);
        let draft_row_bytes = draft_config
            .as_ref()
            .map(|draft| draft.workspace_row_bytes())
            .transpose()?
            .unwrap_or(0);
        let target_head_bytes = if draft_config.is_some() {
            (model_spec.vocab as usize)
                .checked_mul(size_of::<bf16>())
                .and_then(|n| n.checked_add(size_of::<i32>() + size_of::<u32>()))
                .and_then(|n| n.checked_mul(verify_rows))
                .context("DSpark all-row head byte count overflow")?
        } else {
            0
        };
        ensure!(
            !settings.spec_budget.is_tree(),
            "Qwen DSpark proposal/tree execution is not bound"
        );
        let capture_row_bytes = capture_layers
            .as_ref()
            .map(|ids| {
                ids.len()
                    .checked_mul(config.hidden_size)
                    .and_then(|n| n.checked_mul(size_of::<bf16>()))
                    .context("capture row byte count overflow")
            })
            .transpose()?
            .unwrap_or(0);
        ensure!(
            capacity >= MIN_CAPACITY && capacity <= model_spec.max_position as usize,
            "invalid Q38 capacity"
        );
        // Reject an incomplete operator plan before allocating model weights.
        let runtime = settings
            .runtime_dir
            .as_deref()
            .context("Q38 setup requires runtime directory")?
            .to_owned();
        std::fs::create_dir_all(&runtime)?;
        let device = Device::new(ordinal)?;
        let media_bytes = match mode {
            super::SetupMode::Media { reserved_bytes } => {
                reserved_bytes[usize::from(device.info.arch.fp16_stored_half())]
            }
            _ => 0,
        };
        #[cfg(feature = "cuda")]
        ensure!(
            model_spec.linear_format != crate::model_spec::LinearFormat::NvFp4
                || !device.info.arch.fp16_stored_half(),
            "whole-model NVFP4 Qwen execution requires FP16 recurrent activations and weight placement on {}",
            device.info.arch
        );
        #[cfg(feature = "cuda")]
        Runtime::workspace(
            &model_spec,
            1,
            capacity,
            GdnPolicy::P2,
            verify_rows,
            Some(&device.stream),
        )?;
        let closure = Rc::new(super::super::closure::Closure::new(
            write,
            format!(
                "run calibrate with model={dir:?} draft={:?} capacity={capacity} runtime={runtime:?}",
                settings.draft_model
            ),
        ));
        let gdn_policy = GdnPolicy::for_device(&device.info);
        #[cfg(feature = "rocm")]
        Runtime::workspace(
            &model_spec,
            1,
            capacity,
            gdn_policy,
            verify_rows,
            Some(&device.stream),
        )?;
        let s = &device.stream;
        let state = super::super::state::StateStore::new_with_format(
            &model_spec,
            capacity,
            settings.kv_format,
            s,
        )?;
        let setup_kv = || -> Result<_> {
            let kv_scratch = if settings.kv_format == crate::kv::KvFormat::Bf16 {
                None
            } else {
                Some((
                    s.alloc_zeros::<bf16>(capacity * kv_width as usize)?,
                    s.alloc_zeros::<bf16>(capacity * kv_width as usize)?,
                ))
            };
            let capture_checkpoint = if glm
                || model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
            {
                None
            } else {
                Some(super::super::state::StateCheckpoint::new(
                    &state,
                    &model_spec,
                    1,
                    s,
                )?)
            };
            Ok((kv_scratch, capture_checkpoint))
        };
        let early_kv = gemma.then(setup_kv).transpose()?;
        let setup_blas = || -> Result<_> {
            let ops = Ops::new(&device.ctx)?;
            #[cfg(feature = "cuda")]
            let mut blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
            #[cfg(feature = "rocm")]
            let mut blas = Blas::new(device.stream.clone())?;
            if model_spec.linear_format.fp8_layout().is_some() {
                blas.enable_fp8(&device.ctx)?;
            }
            #[cfg(feature = "cuda")]
            if model_spec.linear_format == crate::model_spec::LinearFormat::NvFp4 {
                blas.enable_nvfp4(&device)?;
            }
            Ok((ops, blas))
        };
        let early_blas = gemma.then(setup_blas).transpose()?;
        let prefix_cache = settings.prefix_cache;
        #[cfg(feature = "cuda")]
        let block_fp8 = matches!(
            model_spec.linear_format,
            crate::model_spec::LinearFormat::Fp8E4m3Block { .. }
        );
        // Block-FP8 below sm80 keeps the resident catalog: dense streaming stores BF16 entries as FP16 there.
        #[cfg(feature = "cuda")]
        let mut catalog = if model_spec.moe.is_none()
            && (model_spec.linear_format == crate::model_spec::LinearFormat::Bf16
                || (block_fp8 && !device.info.arch.fp16_stored_half()))
        {
            let rows = requested_chunk.unwrap_or(capacity.min(1024));
            let fixed = Runtime::fixed_bytes(&model_spec, capacity)?;
            let transient = Runtime::workspace(
                &model_spec,
                rows,
                capacity,
                gdn_policy,
                verify_rows,
                Some(s),
            )?
            .checked_add(
                Runtime::row_bytes(&model_spec)?
                    .checked_mul(rows)
                    .context("dense row reservation overflow")?,
            )
            .and_then(|n| n.checked_add(fixed))
            .context("dense workspace reservation overflow")?;
            WeightCatalog::load_dense(
                (dir, &runtime),
                &model_spec,
                &device,
                transient,
                media_bytes,
                prefix_cache,
                0,
            )?
        } else if prefix_cache {
            WeightCatalog::load_for_prefix_cache(dir, &model_spec, &device)?
        } else {
            WeightCatalog::load(dir, &model_spec, &device)?
        };
        #[cfg(feature = "rocm")]
        let mut catalog = WeightCatalog::load(dir, &model_spec, &device)?;
        let glm_hc_weights = if glm {
            take_glm_hc_weights(&mut catalog, &model_spec)?
        } else {
            Vec::new()
        };
        let prefix_identity_load_ms = catalog.load_wall_ms;
        #[cfg(feature = "cuda")]
        let mut prefix_identity = if prefix_cache {
            let upload_sha = catalog
                .upload_content_sha256
                .clone()
                .context("prefix-cache upload hash missing")?;
            let upload_bytes = catalog
                .upload_hashed_bytes
                .context("prefix-cache upload byte count missing")?;
            ensure!(
                upload_bytes == catalog.bytes,
                "prefix-cache upload hash byte count differs from uploaded weights"
            );
            Some(PrefixIdentity::from_prefix_cache(
                dir,
                &text_rope_context_sha256(capacity)?,
                &model_spec,
                &upload_sha,
                upload_bytes,
            )?)
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        if let Some(identity) = prefix_identity.as_mut() {
            identity.attention_kv_dtype = settings.kv_format.tag().into();
        }
        #[cfg(all(test, feature = "cuda"))]
        crate::backend::cuda::clef_flash_gates::apply_test_plants(&mut catalog, &device)?;
        let weights = catalog.take_globals()?;
        let (mut kv_scratch, capture_checkpoint) = match early_kv {
            Some(fixed) => fixed,
            None => setup_kv()?,
        };
        let (ops, mut blas) = match early_blas {
            Some(fixed) => fixed,
            None => setup_blas()?,
        };
        #[cfg(feature = "cuda")]
        let max_dequant_bytes = (0..model_spec.layers.len())
            .map(|i| {
                LayerDequantPlan::from_model(&catalog.manifest, i as u32, &model_spec)
                    .map(|p| p.bytes)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .context("missing Q38 layers")?;
        #[cfg(feature = "rocm")]
        let max_dequant_bytes = 0u64;
        #[cfg(feature = "cuda")]
        let mut arena_bytes = if model_spec.linear_format == crate::model_spec::LinearFormat::NvFp4
            || (model_spec.linear_format == crate::model_spec::LinearFormat::Fp8E4m3Channel
                && model_spec.moe.is_none())
        {
            0u64
        } else {
            max_dequant_bytes
        };
        #[cfg(feature = "rocm")]
        let arena_bytes = max_dequant_bytes;
        #[cfg(feature = "cuda")]
        let mut arena = if arena_bytes == 0 {
            None
        } else {
            Some(s.alloc_zeros::<u8>(usize::try_from(arena_bytes)?)?)
        };
        #[cfg(feature = "rocm")]
        let arena = if arena_bytes == 0 {
            None
        } else {
            Some(s.alloc_zeros::<u8>(usize::try_from(arena_bytes)?)?)
        };
        let mut draft = if let Some(draft_config) = &draft_config {
            let path = settings
                .draft_model
                .as_deref()
                .context("draft config has no checkpoint path")?;
            let mut draft = super::super::draft::Draft::new(
                path,
                &device,
                &config,
                capacity,
                draft_config.verify_rows()?,
                &mut blas,
                super::super::markov::ScoreRounding::F32,
            )?;
            draft.setup_attention(&device, &ops, &config, &runtime, &closure)?;
            Some(draft)
        } else {
            None
        };
        device.finish_upload()?;
        let (free, total) = device.ctx.mem_get_info()?;
        let route_handle_bytes = if glm {
            crate::backend::cuda::moe::route::blas_handle_bytes(&device.ctx, s)?
        } else {
            0
        };
        #[cfg(feature = "cuda")]
        let glm_mtp_bytes = if reserve_mtp && glm {
            super::mtp::GlmMtpRuntime::attachment_bytes(
                &device,
                &model_spec,
                capacity,
                verify_rows,
            )?
            .checked_add(route_handle_bytes)
            .and_then(|bytes| bytes.checked_add(crate::mtp::GLM_PREFILL_ROW_BYTES))
            .context("GLM MTP attachment reservation overflow")?
        } else {
            0
        };
        #[cfg(feature = "rocm")]
        let glm_mtp_bytes = 0usize;
        let mtp_budget = (reserve_mtp && !glm)
            .then(|| crate::mtp::AttachmentBudget::new(&model_spec, capacity))
            .transpose()?;
        let request = crate::prefill::WorkspaceRequest {
            capacity,
            requested: requested_chunk,
            free_after_resident: free,
            total,
            alignment: CHUNK_ALIGNMENT,
            row_bytes: Runtime::row_bytes(&model_spec)?
                .checked_add(mtp_budget.as_ref().map_or(0, |b| b.row_bytes))
                .and_then(|bytes| bytes.checked_add(capture_row_bytes))
                .and_then(|bytes| bytes.checked_add(draft_row_bytes))
                .context("combined row bytes overflow")?,
            fixed_transient_bytes: Runtime::fixed_bytes(&model_spec, capacity)?
                .checked_add(mtp_budget.as_ref().map_or(0, |b| b.fixed_bytes))
                .and_then(|bytes| bytes.checked_add(glm_mtp_bytes))
                .and_then(|bytes| bytes.checked_add(target_transaction_bytes))
                .and_then(|bytes| bytes.checked_add(target_head_bytes))
                .and_then(|bytes| bytes.checked_add(media_bytes))
                .context("combined fixed bytes overflow")?,
        };
        let expert_setup = if model_spec.moe.is_some() && !glm {
            Some(super::moe::Setup::new(
                &device,
                &model_spec,
                &catalog.manifest,
                dir,
                &runtime,
                write,
                (
                    request,
                    if draft.is_some() { verify_rows } else { 1 },
                    verify_rows,
                    capture_row_bytes
                        .checked_add(draft_row_bytes)
                        .context("draft context row bytes overflow")?,
                    draft.as_ref().map(|d| &d.config),
                ),
            )?)
        } else {
            None
        };
        let native_budget = if glm {
            let layers = crate::experts::catalogue::ExpertGeometry::from_model(&model_spec)?.layers;
            let native_request = crate::prefill::WorkspaceRequest {
                capacity: capacity.min(crate::linear_plan::MAX_SKINNY_ROWS),
                alignment: 1,
                ..request
            };
            let workspace = |rows: usize, waves: u32| {
                Runtime::workspace(
                    &model_spec,
                    rows,
                    capacity,
                    gdn_policy,
                    verify_rows,
                    Some(s),
                )?
                .checked_add(Runtime::native_workspace(
                    &model_spec,
                    &catalog.manifest,
                    rows,
                    waves,
                    route_handle_bytes,
                )?)
                .context("native GLM workspace overflow")
            };
            let select = |rows: usize| Ok(1usize << (usize::BITS - 1 - rows.leading_zeros()));
            let all_layers_workspace = workspace(1, layers)?;
            let one_row_all_layers = native_request
                .row_bytes
                .checked_add(native_request.fixed_transient_bytes)
                .and_then(|bytes| bytes.checked_add(all_layers_workspace))
                .context("native GLM all-layer byte count overflow")?;
            let available = request
                .free_after_resident
                .checked_sub(request.total / 16)
                .context("native GLM reserve exceeds free memory")?;
            let waves = if one_row_all_layers <= available {
                layers
            } else {
                1
            };
            Some(crate::prefill::WorkspaceBudget::new(
                native_request,
                |rows| workspace(rows, waves),
                select,
            )?)
        } else {
            None
        };
        let dense_budget;
        let mut dense_prompt_bytes = 0;
        let budget = if let Some(native) = &native_budget {
            native
        } else if let Some(setup) = &expert_setup {
            &setup.workspace.mixer
        } else {
            let workspace = |rows| {
                let mut target = Runtime::workspace(
                    &model_spec,
                    rows,
                    capacity,
                    gdn_policy,
                    verify_rows,
                    Some(s),
                )?;
                if !flint && settings.kv_format != crate::kv::KvFormat::Bf16 {
                    target = target.max(
                        crate::op_contract::AttentionWorkspace::new(
                            attention
                                .as_ref()
                                .context("Q38 attention specification missing")?,
                            verify_rows as u32,
                            capacity as u32,
                            limits(verify_rows, capacity)?.key_chunk,
                        )?
                        .bytes as usize,
                    );
                }
                target
                    .checked_add(
                        mtp_budget
                            .as_ref()
                            .map(|b| b.workspace(rows))
                            .transpose()?
                            .unwrap_or(0),
                    )
                    .context("Q38 combined workspace overflow")
            };
            let prompt_direct_max_rows = crate::prefill::prompt_direct_max_rows(
                &model_spec.linear_format,
                #[cfg(feature = "cuda")]
                blas.direct_fp8_rows(),
                #[cfg(feature = "cuda")]
                || Ok(blas.fp8_ops()?.channel_direct_rows()),
                #[cfg(feature = "cuda")]
                || Ok(blas.nvfp4_ops()?.direct_max_rows()),
            )?;
            let solve_dense = |req: crate::prefill::WorkspaceRequest| {
                crate::prefill::dense_workspace_budget(
                    req,
                    prompt_direct_max_rows,
                    workspace,
                    |admitted| Ok(default_chunk(admitted)),
                    |chunk| {
                        crate::prefill::dense_prompt_bytes(
                            &model_spec,
                            capacity,
                            chunk,
                            settings.kv_format,
                            prompt_direct_max_rows,
                        )
                    },
                )
            };
            #[cfg(feature = "cuda")]
            if matches!(
                model_spec.linear_format,
                crate::model_spec::LinearFormat::NvFp4
                    | crate::model_spec::LinearFormat::Fp8E4m3Channel
            ) {
                let dequant_bytes = usize::try_from(max_dequant_bytes)?;
                let req_with_arena = crate::prefill::WorkspaceRequest {
                    fixed_transient_bytes: request
                        .fixed_transient_bytes
                        .checked_add(dequant_bytes)
                        .context("materialization arena reservation overflow")?,
                    ..request
                };
                if capacity <= prompt_direct_max_rows
                    || requested_chunk.is_some_and(|c| c <= prompt_direct_max_rows)
                {
                    (dense_budget, dense_prompt_bytes) = solve_dense(request)?;
                } else if requested_chunk.is_some() {
                    (dense_budget, dense_prompt_bytes) = solve_dense(req_with_arena)?;
                    arena_bytes = max_dequant_bytes;
                    arena = Some(s.alloc_zeros::<u8>(dequant_bytes)?);
                } else if let Ok((b, p_bytes)) = solve_dense(req_with_arena)
                    && b.plan.chunk > prompt_direct_max_rows
                {
                    dense_budget = b;
                    dense_prompt_bytes = p_bytes;
                    arena_bytes = max_dequant_bytes;
                    arena = Some(s.alloc_zeros::<u8>(dequant_bytes)?);
                } else {
                    dense_budget = crate::prefill::WorkspaceBudget::new(
                        crate::prefill::WorkspaceRequest {
                            capacity: request.capacity.min(prompt_direct_max_rows),
                            ..request
                        },
                        workspace,
                        |admitted| Ok(default_chunk(admitted)),
                    )?;
                    dense_prompt_bytes = 0;
                }
            } else {
                (dense_budget, dense_prompt_bytes) = solve_dense(request)?;
            }
            #[cfg(not(feature = "cuda"))]
            {
                (dense_budget, dense_prompt_bytes) = solve_dense(request)?;
            }
            &dense_budget
        };
        let chunk = budget.plan.chunk;
        let rows = expert_setup
            .as_ref()
            .map_or(chunk, |setup| setup.workspace.workspace_rows);
        let context_rows = if draft.is_some() {
            expert_setup
                .as_ref()
                .context("draft context requires expert span setup")?
                .workspace
                .candidate
                .span_rows as usize
        } else {
            rows
        };
        ensure!(
            !(reserve_mtp || draft.is_some()) || rows >= verify_rows,
            "speculative chunk {rows} cannot fit {verify_rows} verification rows"
        );
        if let Some(draft) = &mut draft {
            draft.grow(context_rows)?;
        }
        let target_workspace = if gemma {
            RingDecode::workspace(
                model_spec.q_heads as usize,
                model_spec
                    .layers
                    .iter()
                    .filter_map(|l| l.sliding_window)
                    .max()
                    .context("sliding window missing")? as usize,
            )?
            .max(CausalDecodeD512::workspace(
                model_spec.q_heads as usize,
                capacity,
            )?)
        } else {
            Runtime::workspace(
                &model_spec,
                rows,
                capacity,
                gdn_policy,
                verify_rows,
                Some(s),
            )?
            .max(
                if flint || settings.kv_format == crate::kv::KvFormat::Bf16 {
                    0
                } else {
                    crate::op_contract::AttentionWorkspace::new(
                        attention
                            .as_ref()
                            .context("Q38 attention specification missing")?,
                        verify_rows as u32,
                        capacity as u32,
                        limits(verify_rows, capacity)?.key_chunk,
                    )?
                    .bytes as usize
                },
            )
        };
        let (attention_prefill_bytes, attention_decode_bytes, attention_verify_bytes) = if gemma {
            (0, target_workspace as u64, 0)
        } else if flint || glm {
            (0, 0, 0)
        } else {
            let attention = attention
                .as_ref()
                .context("Q38 attention specification missing")?;
            (
                if cfg!(feature = "rocm") {
                    FullAttentionOps::workspace(attention, limits(rows, capacity)?)?.bytes
                } else {
                    FullAttentionOps::preprocess_workspace(attention, limits(rows, capacity)?)?
                        .bytes
                },
                FullAttentionOps::decode_workspace(attention, 1, u32::try_from(capacity)?)?.bytes,
                if cfg!(feature = "rocm") {
                    FullAttentionOps::decode_workspace(
                        attention,
                        u32::try_from(rows.min(verify_rows))?,
                        u32::try_from(capacity)?,
                    )?
                    .bytes
                } else {
                    FullAttentionOps::workspace(
                        attention,
                        limits(rows.min(verify_rows), capacity)?,
                    )?
                    .bytes
                },
            )
        };
        let (gdn_prefill_bytes, gdn_decode_bytes) = if flint || gemma {
            (0, 0)
        } else {
            let gdn = gdn.as_ref().context("Q38 GDN specification missing")?;
            (
                GdnOps::workspace(gdn, u32::try_from(rows)?, gdn_policy)?.bytes,
                GdnOps::workspace(gdn, 1, GdnPolicy::P2)?.bytes,
            )
        };
        let (prefill_backend, decode_backend) = if gemma {
            (
                if cfg!(feature = "cuda") {
                    "native Rust D256-window/D512"
                } else {
                    "native HIP D256-window/D512"
                },
                "GQA D256 ring split + native D512 split",
            )
        } else if flint {
            ("native d128 sliding/full", "flash decode d128")
        } else if glm {
            ("native DSA + KDA", "native DSA + KDA")
        } else if cfg!(feature = "rocm") {
            ("native HIP d256", "TCMQA d256")
        } else {
            ("native Rust d256", "TCMQA d256")
        };
        if flint || gemma {
            let elements = if gemma {
                attention_kv_stage_elements(&model_spec, rows, capacity)?
            } else {
                (512 + rows)
                    .checked_mul(kv_width as usize)
                    .context("sliding KV staging extent overflow")?
            };
            kv_scratch = Some((
                s.alloc_zeros::<bf16>(elements)?,
                s.alloc_zeros::<bf16>(elements)?,
            ));
        }
        eprintln!(
            "{}",
            serde_json::json!({
                "q38_memory_plan": budget,
                "mtp_attachment_planned_bytes": if reserve_mtp && !glm { crate::mtp::attachment_bytes(&model_spec, capacity, rows, true)? } else { glm_mtp_bytes },
                "resident_weights_bytes": weights.bytes,
                "prefix_cache": {
                    "enabled": prefix_cache,
                    "load_wall_ms": prefix_identity_load_ms,
                    "hashed_bytes": catalog.upload_hashed_bytes.unwrap_or(0)
                },
                "persistent_state_bytes": state.bytes(),
                "kv_format": settings.kv_format.tag(),
                "kv_prefill_scratch_bytes": kv_scratch.as_ref().map_or(0,|(k,v)|(k.len()+v.len())*size_of::<bf16>()),
                "capture_checkpoint_bytes": capture_checkpoint.as_ref().map_or(0, super::super::state::StateCheckpoint::bytes),
                "target_hidden_capture_bytes": context_rows.checked_mul(capture_row_bytes).context("capture byte count overflow")?,
                "draft_context_span_rows": context_rows,
                "draft_workspace_row_bytes": draft_row_bytes,
                "target_transaction_planned_bytes": target_transaction_bytes,
                "target_all_row_head_bytes": target_head_bytes,
                "layer_arena_bytes": arena_bytes,
                "dense_prefill_prompt_bytes": dense_prompt_bytes,
                "attention_prefill_preprocess_bytes": attention_prefill_bytes,
                "attention_prefill_lse_bytes": rows * model_spec.q_heads as usize * size_of::<f32>(),
                "attention_decode_workspace_bytes": attention_decode_bytes,
                "attention_nested_verify_workspace_bytes": attention_verify_bytes,
                "attention_prefill_backend": prefill_backend,
                "attention_decode_backend": decode_backend,
                "gdn_prefill_workspace_bytes": gdn_prefill_bytes,
                "gdn_decode_workspace_bytes": gdn_decode_bytes,
                "bound_prefill_max_rows": rows,
                "bound_decode_max_rows": 1,
                "gdn_plan": gdn_policy.identity(),
                "gdn_workspace_policy": "max_complete_prebound_plan_not_sum",
                "selection_source": "fixed"
            })
        );
        let scratch_buffer = s.alloc_zeros::<u8>(target_workspace)?;
        let peer_tail_elems = expert_setup
            .as_ref()
            .map(super::moe::Setup::peer_tail_elems)
            .transpose()?
            .unwrap_or(0);
        let work = Work::new_with_peer_tail(s, &model_spec, rows, peer_tail_elems)?;
        let glm_dsa = if glm {
            Some(GlmDsaOutputs::new(rows, s)?)
        } else {
            None
        };
        let glm_hc = if glm {
            let mut runtime = HcRuntime::new(
                &device.ctx,
                s,
                crate::backend::cuda::hc::glm_binding(&model_spec)?,
                model_spec.layers.len(),
                rows,
            )?;
            for (layer, weights) in glm_hc_weights.into_iter().enumerate() {
                runtime.bind_layer(layer, weights.attn, weights.ffn)?;
            }
            Some(runtime)
        } else {
            None
        };
        let flash = if glm {
            None
        } else {
            Some(Flash::new(
                s.clone(),
                rows,
                model_spec.q_heads as usize,
                model_spec.kv_heads as usize,
                model_spec.head_dim as usize,
            )?)
        };
        let logits_f32 = if flint {
            Some(s.alloc_zeros(model_spec.vocab as usize)?)
        } else {
            None
        };
        let hidden_capture = capture_layers
            .as_ref()
            .map(|ids| HiddenCapture::new(ids, &config, context_rows, s))
            .transpose()?;
        let mut engine = Self {
            #[cfg(test)]
            capture_fail_after_layer: None,
            #[cfg(test)]
            capture_fail_stage: None,
            #[cfg(test)]
            flint_window_capture: None,
            qwen_device_prefix: false,
            forward_rows: (1..=rows.min(16)).collect(),
            graphs: if expert_setup.is_some()
                || glm
                || model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
            {
                Vec::new()
            } else {
                vec![Graph::Decode]
            },
            closure,
            graph: None,
            poisoned: false,
            spec_budget: settings.spec_budget,
            spec_graph: settings.spec_graph,
            tree_builder: settings.tree_builder,
            compare_builders: false,
            profile_rounds: false,
            runtime,
            spec: None,
            hidden_capture,
            weights,
            catalog: None,
            #[cfg(feature = "cuda")]
            dense_graphs: Vec::new(),
            state,
            capture_checkpoint,
            work,
            ops,
            blas,
            flash,
            decode: None,
            logits_f32,
            device,
            config,
            model_spec,
            capacity,
            chunk,
            workspace_rows: rows,
            trace_layer: 0,
            position: 0,
            #[cfg(feature = "cuda")]
            prefix_identity,
            #[cfg(feature = "cuda")]
            prefix_identity_load_ms,
            logits_cache: PrefixLogitsCache::default(),
            committed_prefix_ids: Vec::new(),
            pending_token: None,
            resident_ids_len: 0,
            last_input_kind: None,
            #[cfg(all(test, feature = "cuda"))]
            diffusion_single_step: false,
            #[cfg(all(test, feature = "cuda"))]
            diffusion_forced_draws: None,
            qwen: None,
            deepseek_mixer: None,
            deepseek_ffn: None,
            deepseek_engram: None,
            recurrent: None,
            #[cfg(feature = "cuda")]
            diffusion: None,
            hc: glm_hc,
            glm_dsa,
            moe: None,
            moe_slots: None,
            moe_prefill: None,
            #[cfg(test)]
            moe_test_ffn: None,
            #[cfg(test)]
            flint_legacy_overflow_prefill: false,
            flint_frozen_decode_length: false,
            #[cfg(feature = "cuda")]
            mtp: None,
            #[cfg(feature = "cuda")]
            mtp_state: None,
            #[cfg(feature = "cuda")]
            mtp_epoch: 0,
            images: None,
        };
        engine.qwen = Some(Runtime::new(
            &engine,
            dir,
            catalog,
            arena,
            scratch_buffer,
            kv_scratch,
            (verify_rows, draft_config.is_some()),
        )?);
        engine
            .qwen
            .as_mut()
            .context("media runtime missing")?
            .media_reserved_bytes = media_bytes;
        #[cfg(feature = "cuda")]
        if flint {
            if write {
                engine.ensure_decode()?;
            } else {
                engine.bind_recorded_decode()?;
            }
        }
        if dense_prompt_bytes > 0 {
            engine.qwen.as_mut().context("Qwen runtime missing")?.prompt = Some(
                engine
                    .device
                    .stream
                    .alloc_zeros(dense_prompt_bytes / size_of::<bf16>())?,
            );
        }
        if let Some(draft) = draft {
            engine.spec = Some(Spec::new(draft, &engine)?);
            engine.bind_gdn_verify_inputs(verify_rows)?;
        }
        if let Some(setup) = expert_setup {
            setup.bind(&mut engine)?;
        }
        #[cfg(feature = "cuda")]
        if engine.spec.is_some() {
            engine.bind_invariant_arithmetic()?;
        }
        if glm {
            #[cfg(feature = "cuda")]
            {
                engine.prepare(1)?;
                engine
                    .qwen
                    .as_ref()
                    .context("GLM runtime missing")?
                    .ensure_complete()?;
                engine.closure.freeze_fixed()?;
                engine.capture_glm()?;
            }
            let manifest = &engine
                .qwen
                .as_ref()
                .context("GLM runtime missing")?
                .catalog
                .manifest;
            let (slots, admitted_rows) = super::moe::Slots::load_staging(
                &engine.device,
                &engine.model_spec,
                manifest,
                dir,
                rows as u32,
                glm_mtp_bytes,
            )?;
            engine.moe_slots = Some(slots);
            engine.chunk = engine.chunk.min(admitted_rows as usize);
            #[cfg(feature = "cuda")]
            {
                engine.workspace_rows = admitted_rows as usize;
            }
            engine
                .forward_rows
                .retain(|row| *row <= admitted_rows as usize);
            engine.device.finish_upload()?;
        }
        if engine.model_spec.moe.is_some() && !glm {
            engine.declare_graphs()?;
        }
        #[cfg(feature = "rocm")]
        engine.initialize_hip_hybrid(dir, settings.draft_model.as_deref(), context_rows)?;
        #[cfg(feature = "rocm")]
        if engine.spec.is_some() {
            engine.bind_invariant_arithmetic()?;
        }
        engine.prepare(1)?;
        engine.prepare_prefill_plans()?;
        engine
            .qwen
            .as_ref()
            .context("Q38 runtime missing")?
            .ensure_complete()?;
        #[cfg(feature = "cuda")]
        if matches!(mode, super::SetupMode::Haru) {
            engine.bind_haru_session(dir)?;
        }
        #[cfg(feature = "cuda")]
        if let Some(spec) = &engine.spec {
            let profile = super::super::closure::Profile::draft(
                &spec.draft.config,
                capacity,
                context_rows,
                dir,
                settings
                    .draft_model
                    .as_deref()
                    .context("draft calibration path missing")?,
            )?;
            let key = engine.device.key.clone();
            let mut paths: Vec<_> = profile
                .linear
                .iter()
                .map(|&shape| engine.blas.choice_path(shape))
                .collect();
            paths.push(profile.path(&engine.runtime, &key)?);
            engine.closure.preflight(&paths)?;
            spec.draft
                .prepare_linears(&engine.weights.head, &mut engine.blas, &profile, write)?;
            engine.closure.finish(profile, &engine.runtime, key)?;
        } else {
            if !glm && !(flint && write) {
                engine.closure.freeze_fixed()?;
            }
        }
        if !write {
            engine.reset()?;
            engine.prepare_graphs()?;
            let captures = engine.graphs.len();
            #[cfg(feature = "cuda")]
            let captures = captures + engine.glm_graph_count();
            engine.closure.expect_captures(captures)?;
            engine.check_graphs()?;
            #[cfg(feature = "cuda")]
            engine.capture_haru_frames()?;
            engine.reset()?;
            engine.closure.ready(started)?;
        }
        Ok(engine)
    }
    #[cfg(all(test, feature = "rocm"))]
    pub(super) fn prepare_hip_fixture(&self) -> Result<()> {
        let q = self
            .qwen
            .as_ref()
            .context("fixture hybrid runtime missing")?;
        for rows in 1..=self.workspace_rows as u32 {
            for layer in &q.layers {
                for shape in layer.linear.library_shapes(rows) {
                    self.blas
                        .prepare_fixed(rows, shape.output as u32, shape.input as u32)?;
                }
                if let BoundFfn::Moe { shared, .. } = &layer.ffn {
                    for weight in shared {
                        self.blas
                            .prepare_fixed(rows, weight.shape[0], weight.shape[1])?;
                    }
                }
            }
            self.blas
                .prepare_fixed(rows, self.model_spec.vocab, self.model_spec.hidden)?;
        }
        Ok(())
    }
    #[cfg(feature = "rocm")]
    fn initialize_hip_hybrid(
        &mut self,
        model: &Path,
        draft_path: Option<&Path>,
        context_rows: usize,
    ) -> Result<()> {
        use super::super::closure::{Profile, hash, write_cache};
        use crate::backend::{gpu::blas::Choice, setup::LinearShape};
        let runtime = self.qwen.as_ref().context("HIP hybrid runtime missing")?;
        let buckets = (1..=runtime.workspace_rows)
            .map(|rows| bucketed_prefill_rows(rows, runtime.workspace_rows))
            .collect::<Result<BTreeSet<_>>>()?;
        let mut linear = BTreeSet::from([LinearShape {
            rows: 1,
            output: self.config.vocab_size,
            input: self.config.hidden_size,
        }]);
        for rows in buckets {
            if let Some(ple) = runtime.gemma.as_ref().and_then(|ops| ops.ple.as_ref()) {
                linear.insert(LinearShape {
                    rows: rows as usize,
                    output: ple.projection.shape[0] as usize,
                    input: ple.projection.shape[1] as usize,
                });
                linear.insert(LinearShape {
                    rows: rows as usize,
                    output: self.config.vocab_size,
                    input: self.config.hidden_size,
                });
            }
            for layer in &runtime.layers {
                linear.extend(layer.linear.library_shapes(rows));
                if let BoundFfn::Moe { shared, .. } = &layer.ffn {
                    linear.extend(shared.iter().map(|weight| LinearShape {
                        rows: rows as usize,
                        output: weight.shape[0] as usize,
                        input: weight.shape[1] as usize,
                    }));
                }
            }
        }
        let draft = self
            .spec
            .as_ref()
            .map(|spec| -> Result<_> {
                Ok((
                    &spec.draft.config,
                    draft_path.context("HIP hybrid draft path missing")?,
                    context_rows,
                ))
            })
            .transpose()?;
        let profile =
            Profile::hip_hybrid(linear, self.capacity, self.workspace_rows, model, draft)?;
        let identity = self.blas.identity().clone();
        let tag = hash(&serde_json::to_vec(&(&identity, &profile))?);
        let path = self.runtime.join(format!("hip-hybrid-{tag}.json"));
        let manifest = self.runtime.join(format!("hip-closure-{tag}.json"));
        self.closure.preflight(&[path.clone(), manifest.clone()])?;
        let cached = self.closure.access(&path)?;
        let choices: Vec<Choice> = if cached {
            let choices: Vec<Choice> = serde_json::from_slice(&std::fs::read(&path)?)?;
            ensure!(
                choices
                    .iter()
                    .map(|choice| choice.shape)
                    .collect::<BTreeSet<_>>()
                    == profile.linear
                    && choices.len() == profile.linear.len(),
                "HIP hybrid linear closure is incomplete or duplicated"
            );
            for choice in &choices {
                ensure!(
                    !self.blas.wmma_candidate(choice.shape) || choice.setup_median_ms.is_some(),
                    "HIP hybrid closure lacks WMMA/library setup selection"
                );
                self.blas.prepare_choice(choice.shape, None, Some(choice))?;
            }
            choices
        } else {
            let mut choices = Vec::with_capacity(profile.linear.len());
            for &shape in &profile.linear {
                if !self.blas.wmma_candidate(shape) {
                    choices.push(self.blas.prepare_choice(shape, None, None)?);
                    continue;
                }
                self.closure.measurement()?;
                let values: Vec<_> = (0..shape.rows * shape.input)
                    .map(|i| bf16::from_f32(((i * 17 + 31) % 257) as f32 / 256.0 - 0.5))
                    .collect();
                let input = self.device.stream.clone_htod(&values)?;
                let weight = if shape.output == self.config.vocab_size
                    && shape.input == self.config.hidden_size
                {
                    Some(&self.weights.head)
                } else {
                    runtime
                        .catalog
                        .manifest
                        .entries
                        .iter()
                        .find_map(|(name, entry)| {
                            if entry.shape != [shape.output, shape.input]
                                || !name.ends_with(".weight")
                            {
                                return None;
                            }
                            match runtime.catalog.tensors.get(name) {
                                Some(super::super::weights::StoredTensor::Bf16(weight)) => {
                                    Some(weight)
                                }
                                _ => None,
                            }
                        })
                };
                let choice = if let Some(weight) = weight {
                    self.blas.calibrate_shape(shape, weight, &input)?
                } else {
                    let draft = &self
                        .spec
                        .as_ref()
                        .context("HIP hybrid calibration shape lacks target/draft weight")?
                        .draft;
                    self.blas
                        .calibrate_shape(shape, &draft.calibration_weight(shape)?, &input)?
                };
                choices.push(choice);
            }
            write_cache(&path, &choices)?;
            choices
        };
        let decode = if self.model_spec.architecture == crate::model_spec::Architecture::Flint {
            let plan = super::super::verification::hip_plan(
                &self.device.ctx,
                self.capacity,
                1,
                false,
                self.config.num_attention_heads,
            )?;
            self.decode = Some(Attention::new(
                &self.device.ctx,
                &self.device.stream,
                &self.config,
                self.capacity,
                plan,
            )?);
            Some(plan)
        } else {
            None
        };
        self.closure.finish_with_key(profile, manifest, identity)?;
        eprintln!(
            "{}",
            serde_json::json!({"hip_hybrid_setup":{
                "cached":cached,
                "measurements":if cached {0} else {choices.iter().filter(|c|c.setup_median_ms.is_some()).count()}, "decode":decode, "calibration":"untuned correctness-only"
            }})
        );
        Ok(())
    }
    pub(super) fn prepare_qwen(&mut self, rows: usize) -> Result<()> {
        self.qwen.as_mut().context("Q38 runtime missing")?.prepare(
            &self.blas,
            u32::try_from(rows)?,
            &self.model_spec,
        )
    }
    pub(super) fn prepare_prefill_rows(&mut self, rows: usize) -> Result<()> {
        if self.qwen.is_some() {
            let vocab = self.model_spec.vocab;
            let hidden = self.model_spec.hidden;
            let q = self.qwen.as_mut().context("Q38 runtime missing")?;
            return q.prepare_prefill_rows(&self.blas, u32::try_from(rows)?, vocab, hidden);
        }
        self.prepare(rows)
    }
    pub(super) fn qwen_advance(&mut self) -> Result<()> {
        let q = self.qwen.as_ref().context("Q38 runtime missing")?;
        self.state.advance_sequence(
            &self.device.stream,
            &q.advance,
            Some(&mut self.work.position),
            Some(&mut self.work.length),
        )?;
        self.state.compact_commit(&self.device.stream, false)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn prefill_dense_layers(
        &mut self,
        ids: &[u32],
        mut trace: Option<&mut Trace>,
        keep: usize,
        after_chunk: &mut impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<u32> {
        let prefix = self.position;
        let trace_offset = ids
            .len()
            .checked_sub(keep)
            .context("dense prefill trace extent")?;
        let mut prompt = self
            .qwen
            .as_mut()
            .context("Qwen runtime missing")?
            .prompt
            .take()
            .context("dense prefill prompt buffers missing")?;
        let result = (|| {
            ensure!(
                self.model_spec.moe.is_none() && self.images.is_none(),
                "layer-major prefill requires dense text"
            );
            let elements = self
                .capacity
                .checked_mul(self.model_spec.hidden as usize)
                .and_then(|n| n.checked_mul(2))
                .context("dense prefill prompt extent overflow")?;
            ensure!(
                prompt.len() == elements,
                "dense prefill prompt allocation differs from its plan"
            );
            self.dense_prefill_embed(ids, prefix, trace_offset, trace.as_deref_mut(), &mut prompt)?;
            for layer in 0..self.model_spec.layers.len() {
                self.dense_prefill_layer(
                    layer,
                    ids,
                    prefix,
                    trace_offset,
                    trace.as_deref_mut(),
                    &mut prompt,
                )?;
            }
            self.dense_prefill_finish(ids, prefix, trace_offset, trace, &prompt, after_chunk)?;
            let stream = &self.device.stream;
            stream.memcpy_htod(&[self.position as i32], &mut self.work.position)?;
            stream.memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
            if self.position < self.capacity {
                self.state.set_sequence(
                    stream,
                    self.position as u32,
                    1,
                    self.workspace_rows as u32,
                )?;
            }
            let token = self.token()?;
            self.pending_token = Some(token);
            Ok(token)
        })();
        self.qwen.as_mut().context("Qwen runtime missing")?.prompt = Some(prompt);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Residual rows `[ids, hidden]` after decoder layer `last` of one causal prompt from position zero: the
    /// output of layer `last` before any later layer or the final norm. The sequence is reset afterwards.
    /// Rows are BF16 values; on devices that store FP16 halves the stored FP16 rows are converted.
    #[cfg(feature = "cuda")]
    pub fn hidden_after_layer(&mut self, ids: &[u32], last: usize) -> Result<Vec<bf16>> {
        ensure!(
            self.qwen.is_some()
                && self.model_spec.moe.is_none()
                && self.images.is_none()
                && !self.poisoned
                && self.position == 0,
            "layer exit requires a healthy, reset dense Qwen sequence"
        );
        ensure!(
            !ids.is_empty() && ids.len() <= self.capacity,
            "layer exit prompt of {} tokens outside capacity {}",
            ids.len(),
            self.capacity
        );
        ensure!(
            last < self.config.num_hidden_layers,
            "layer exit {last} outside {} layers",
            self.config.num_hidden_layers
        );
        let hidden = self.model_spec.hidden as usize;
        let result = (|| -> Result<Vec<bf16>> {
            let stream = self.device.stream.clone();
            let mut out = Vec::with_capacity(ids.len() * hidden);
            for start in (0..ids.len()).step_by(self.chunk) {
                let rows = self.chunk.min(ids.len() - start);
                self.prepare_prefill_rows(rows)?;
                self.state.set_sequence(
                    &stream,
                    self.position as u32,
                    rows as u32,
                    self.workspace_rows as u32,
                )?;
                stream.memcpy_htod(
                    &ids[start..start + rows],
                    &mut self.work.ids.slice_mut(..rows),
                )?;
                stream.memcpy_htod(&[self.position as i32], &mut self.work.position)?;
                let step = crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    head: Head::None,
                    mask: crate::backend::Mask::Causal,
                };
                self.prepare_step(step)?;
                let mut trace: Option<Target<'_>> = None;
                self.run_operator(crate::backend::Operator::Embed, 0, step, &mut trace)?;
                for layer in 0..=last {
                    self.run_layer(layer, step, &mut trace)?;
                }
                out.extend(stream.clone_dtoh(&self.work.x.slice(..rows * hidden))?);
                self.position += rows;
            }
            if self.device.info.arch.fp16_stored_half() {
                stored_half_rows_as_bf16(&mut out);
            }
            Ok(out)
        })();
        match result {
            Ok(out) => {
                self.reset()?;
                Ok(out)
            }
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn dense_prefill_chunk(
        &mut self,
        ids: &[u32],
        prefix: usize,
        start: usize,
        expected: usize,
    ) -> Result<usize> {
        let rows = ids
            .len()
            .checked_sub(start)
            .context("dense prefill chunk start")?
            .min(self.chunk);
        let end = crate::prefill::chunk_end(start, expected, rows, ids.len())?;
        let position = prefix
            .checked_add(start)
            .context("dense prefill position overflow")?;
        ensure!(
            position
                .checked_add(rows)
                .is_some_and(|end| end <= self.capacity),
            "dense prefill exceeds capacity"
        );
        let stream = &self.device.stream;
        self.state.set_sequence(
            stream,
            position as u32,
            rows as u32,
            self.workspace_rows as u32,
        )?;
        stream.memcpy_htod(&[position as i32], &mut self.work.position)?;
        stream.memcpy_htod(&ids[start..end], &mut self.work.ids.slice_mut(..rows))?;
        self.position = position;
        self.resident_ids_len = rows;
        self.last_input_kind = Some(PrefixLastInputKind::PrefillChunk);
        self.prepare_step(crate::backend::Step {
            rows,
            input: crate::backend::Input::Ids,
            head: Head::None,
            mask: crate::backend::Mask::Causal,
        })?;
        Ok(end)
    }

    #[cfg(feature = "cuda")]
    fn dense_prefill_embed(
        &mut self,
        ids: &[u32],
        prefix: usize,
        trace_offset: usize,
        mut trace: Option<&mut Trace>,
        prompt: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let stream = self.device.stream.clone();
        let hidden = self.model_spec.hidden as usize;
        let mut next = 0;
        for start in (0..ids.len()).step_by(self.chunk) {
            next = self.dense_prefill_chunk(ids, prefix, start, next)?;
            let rows = next - start;
            let skip = trace_offset.saturating_sub(start).min(rows);
            let name = format!(
                "prefill.{}",
                (start / self.chunk).saturating_sub(trace_offset / self.chunk)
            );
            let mut target = trace
                .as_deref_mut()
                .filter(|_| skip < rows)
                .map(|trace| Target {
                    trace,
                    prefix: &name,
                    skip,
                });
            self.run_operator(
                crate::backend::Operator::Embed,
                0,
                crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    head: Head::None,
                    mask: crate::backend::Mask::Causal,
                },
                &mut target,
            )?;
            stream.memcpy_dtod(
                &self.work.x.slice(..rows * hidden),
                &mut prompt.slice_mut(start * hidden..next * hidden),
            )?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn dense_prefill_layer(
        &mut self,
        layer: usize,
        ids: &[u32],
        prefix: usize,
        trace_offset: usize,
        mut trace: Option<&mut Trace>,
        prompt: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let stream = self.device.stream.clone();
        let hidden = self.model_spec.hidden as usize;
        let normalized = self.capacity * hidden;
        self.qwen_layer_begin(
            layer,
            crate::backend::Step {
                rows: self.chunk,
                input: crate::backend::Input::Ids,
                head: Head::None,
                mask: crate::backend::Mask::Causal,
            },
        )?;
        let mut next = 0;
        for start in (0..ids.len()).step_by(self.chunk) {
            next = self.dense_prefill_chunk(ids, prefix, start, next)?;
            let rows = next - start;
            self.qwen
                .as_ref()
                .context("Qwen runtime missing")?
                .select_positions(&stream, self.state.seq_ref(&stream)?, self.workspace_rows)?;
            stream.memcpy_dtod(
                &prompt.slice(start * hidden..next * hidden),
                &mut self.work.x.slice_mut(..rows * hidden),
            )?;
            stream.memcpy_dtod(
                &prompt.slice(normalized + start * hidden..normalized + next * hidden),
                &mut self.work.n.slice_mut(..rows * hidden),
            )?;
            let skip = trace_offset.saturating_sub(start).min(rows);
            let name = format!(
                "prefill.{}",
                (start / self.chunk).saturating_sub(trace_offset / self.chunk)
            );
            let mut target = trace
                .as_deref_mut()
                .filter(|_| skip < rows)
                .map(|trace| Target {
                    trace,
                    prefix: &name,
                    skip,
                });
            self.run_layer_program(
                layer,
                crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    head: Head::None,
                    mask: crate::backend::Mask::Causal,
                },
                &mut target,
            )?;
            stream.memcpy_dtod(
                &self.work.x.slice(..rows * hidden),
                &mut prompt.slice_mut(start * hidden..next * hidden),
            )?;
            stream.memcpy_dtod(
                &self.work.n.slice(..rows * hidden),
                &mut prompt.slice_mut(normalized + start * hidden..normalized + next * hidden),
            )?;
        }
        self.dense_layer_end(layer)
    }

    #[cfg(feature = "cuda")]
    fn dense_prefill_finish(
        &mut self,
        ids: &[u32],
        prefix: usize,
        trace_offset: usize,
        mut trace: Option<&mut Trace>,
        prompt: &CudaSlice<bf16>,
        after_chunk: &mut impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<()> {
        let stream = self.device.stream.clone();
        let hidden = self.model_spec.hidden as usize;
        let normalized = self.capacity * hidden;
        let mut next = 0;
        for start in (0..ids.len()).step_by(self.chunk) {
            next = self.dense_prefill_chunk(ids, prefix, start, next)?;
            let rows = next - start;
            stream.memcpy_dtod(
                &prompt.slice(start * hidden..next * hidden),
                &mut self.work.x.slice_mut(..rows * hidden),
            )?;
            stream.memcpy_dtod(
                &prompt.slice(normalized + start * hidden..normalized + next * hidden),
                &mut self.work.n.slice_mut(..rows * hidden),
            )?;
            let skip = trace_offset.saturating_sub(start).min(rows);
            let name = format!(
                "prefill.{}",
                (start / self.chunk).saturating_sub(trace_offset / self.chunk)
            );
            let mut target = trace
                .as_deref_mut()
                .filter(|_| skip < rows)
                .map(|trace| Target {
                    trace,
                    prefix: &name,
                    skip,
                });
            self.run_operator(
                crate::backend::Operator::Head,
                0,
                crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    head: if next == ids.len() {
                        Head::Last
                    } else {
                        Head::None
                    },
                    mask: crate::backend::Mask::Causal,
                },
                &mut target,
            )?;
            if next == ids.len() {
                self.logits_cache.mark_valid();
            } else {
                self.logits_cache.invalidate();
            }
            after_chunk(self, &ids[start..next])?;
            self.committed_prefix_ids
                .extend_from_slice(&ids[start..next]);
            self.position = prefix + next;
        }
        Ok(())
    }

    pub(super) fn qwen_layer_begin(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(dense) = self.qwen.as_mut().and_then(|q| q.catalog.dense.as_mut()) {
            dense.begin(i, &self.device.stream)?;
        }
        #[cfg(feature = "cuda")]
        if let Some(dense) = self.catalog.as_mut().and_then(|c| c.dense.as_mut()) {
            dense.begin(i, &self.device.stream)?;
        }
        #[cfg(feature = "rocm")]
        ensure!(
            i < self.model_spec.layers.len() && step.rows > 0,
            "HIP layer begin has invalid layer/rows"
        );
        #[cfg(feature = "cuda")]
        if let Some(qwen) = self
            .qwen
            .as_mut()
            .filter(|_| step.input == crate::backend::Input::Ids)
            && qwen.layers[i]
                .linear
                .materializes_at(&self.blas, step.rows)?
        {
            qwen.layers[i]
                .linear
                .materialize(&self.blas, &self.device.stream)?;
        }
        Ok(())
    }

    pub(super) fn dense_streaming(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self
            .qwen
            .as_ref()
            .is_some_and(|q| q.catalog.dense.is_some())
            || self
                .catalog
                .as_ref()
                .is_some_and(|catalog| catalog.dense.is_some());
        #[cfg(feature = "rocm")]
        false
    }

    #[cfg(feature = "cuda")]
    pub(super) fn dense_checkpoint_bytes(&self) -> Option<usize> {
        if let Some(q) = &self.qwen {
            return q
                .catalog
                .dense
                .as_ref()
                .map(|_| q.catalog.manifest.resident_bytes);
        }
        self.catalog.as_ref().and_then(|catalog| {
            catalog
                .dense
                .as_ref()
                .map(|_| catalog.manifest.resident_bytes)
        })
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn dense_placement(&self) -> Option<&crate::prefill::DensePlacement> {
        self.qwen
            .as_ref()
            .and_then(|q| q.catalog.dense.as_ref().map(|dense| &dense.plan))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn dense_ring_counts(&mut self) -> Result<(u64, u64)> {
        self.qwen
            .as_mut()
            .and_then(|q| q.catalog.dense.as_mut())
            .context("dense streaming runtime missing")?
            .flush_ring_counts()
    }

    pub(super) fn dense_graph_ready(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.qwen.as_ref().is_some_and(|q| {
            q.catalog.dense.is_some() && q.dense_graphs.len() == self.model_spec.layers.len() + 2
        }) || (self
            .catalog
            .as_ref()
            .is_some_and(|catalog| catalog.dense.is_some())
            && self.dense_graphs.len() == self.model_spec.layers.len() + 2);
        #[cfg(feature = "rocm")]
        false
    }

    pub(super) fn dense_layer_end(&mut self, layer: usize) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(dense) = self.qwen.as_mut().and_then(|q| q.catalog.dense.as_mut()) {
            dense.end(layer, &self.device.stream)?;
        }
        #[cfg(feature = "cuda")]
        if let Some(dense) = self.catalog.as_mut().and_then(|c| c.dense.as_mut()) {
            dense.end(layer, &self.device.stream)?;
        }
        #[cfg(feature = "rocm")]
        let _ = layer;
        Ok(())
    }

    pub(super) fn run_dense_graph(&mut self) -> Result<()> {
        #[cfg(feature = "rocm")]
        anyhow::bail!("dense streamed graphs are not bound for HIP");
        #[cfg(feature = "cuda")]
        {
            ensure!(
                self.dense_graph_ready(),
                "dense decode segments are not captured"
            );
            let step = crate::backend::Step {
                rows: 1,
                input: crate::backend::Input::Token,
                head: Head::Last,
                mask: crate::backend::Mask::Causal,
            };
            if self.qwen.is_none() {
                self.dense_graphs[0].launch()?;
                for layer in 0..self.model_spec.layers.len() {
                    self.qwen_layer_begin(layer, step)?;
                    self.dense_graphs[layer + 1].launch()?;
                    self.dense_layer_end(layer)?;
                }
                self.dense_graphs
                    .last()
                    .context("dense head graph missing")?
                    .launch()?;
                return Ok(());
            }
            self.qwen
                .as_ref()
                .context("dense runtime missing")?
                .dense_graphs[0]
                .launch()?;
            for layer in 0..self.model_spec.layers.len() {
                self.qwen_layer_begin(layer, step)?;
                self.qwen
                    .as_ref()
                    .context("dense runtime missing")?
                    .dense_graphs[layer + 1]
                    .launch()?;
                self.dense_layer_end(layer)?;
            }
            self.qwen
                .as_ref()
                .context("dense runtime missing")?
                .dense_graphs
                .last()
                .context("dense head graph missing")?
                .launch()?;
            Ok(())
        }
    }

    pub(super) fn capture_dense_graph(&mut self) -> Result<()> {
        #[cfg(feature = "rocm")]
        anyhow::bail!("dense streamed graph capture is not bound for HIP");
        #[cfg(feature = "cuda")]
        {
            if self.dense_graph_ready() {
                return Ok(());
            }
            ensure!(
                self.spec.is_none() && !self.poisoned && self.position < self.capacity,
                "invalid dense capture state"
            );
            self.closure.capture()?;
            self.ensure_decode()?;
            let stream = self.device.stream.clone();
            let position = stream.clone_dtoh(&self.work.position)?;
            let length = stream.clone_dtoh(&self.work.length)?;
            let mut checkpoint = self
                .capture_checkpoint
                .take()
                .context("dense capture checkpoint missing")?;
            let result = (|| -> Result<Vec<CudaGraph>> {
                checkpoint.save(&self.state, &self.work.token, self.position, &stream, None)?;
                self.run_decode_step(None)?;
                stream.synchronize()?;
                checkpoint.restore(&mut self.state, &mut self.work.token, &stream)?;
                stream.memcpy_htod(&position, &mut self.work.position)?;
                stream.memcpy_htod(&length, &mut self.work.length)?;
                let count = self.model_spec.layers.len();
                let mut graphs = Vec::with_capacity(count + 2);
                let step = crate::backend::Step {
                    rows: 1,
                    input: crate::backend::Input::Token,
                    head: Head::Last,
                    mask: crate::backend::Mask::Causal,
                };
                for segment in 0..count + 2 {
                    if (1..=count).contains(&segment) {
                        self.qwen_layer_begin(segment - 1, step)?;
                    }
                    stream.synchronize()?;
                    stream.begin_capture(
                        sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )?;
                    let launched = if segment == 0 {
                        self.run_operator(crate::backend::Operator::Embed, 0, step, &mut None)
                    } else if segment == count + 1 {
                        let head =
                            self.run_operator(crate::backend::Operator::Head, 0, step, &mut None);
                        if self.qwen.is_some() {
                            head.and_then(|()| self.qwen_advance())
                        } else {
                            head.and_then(|()| self.work.advance(&self.ops, &self.device.stream))
                        }
                    } else {
                        self.run_layer_program(segment - 1, step, &mut None)
                    };
                    let captured = crate::backend::cuda::skinny_fault::end_capture(
                        stream.clone(),
                        sys::CUgraphInstantiate_flags(0),
                    );
                    launched?;
                    let graph = captured?.context("empty dense graph segment")?;
                    graph.upload()?;
                    graphs.push(graph);
                }
                stream.synchronize()?;
                Ok(graphs)
            })();
            let restored = (|| -> Result<()> {
                checkpoint.restore(&mut self.state, &mut self.work.token, &stream)?;
                stream.memcpy_htod(&position, &mut self.work.position)?;
                stream.memcpy_htod(&length, &mut self.work.length)?;
                stream.synchronize()?;
                Ok(())
            })();
            self.capture_checkpoint = Some(checkpoint);
            if let Err(error) = restored {
                self.poisoned = true;
                return Err(error.context("dense capture restore failed"));
            }
            match result {
                Ok(graphs) => {
                    if let Some(q) = self.qwen.as_mut() {
                        q.dense_graphs = graphs;
                    } else {
                        #[cfg(feature = "cuda")]
                        {
                            self.dense_graphs = graphs;
                        }
                    }
                }
                Err(error) => {
                    self.poisoned = true;
                    return Err(error.context("dense graph capture failed"));
                }
            }
            Ok(())
        }
    }

    pub(super) fn glm_dsa_mixer(&mut self, i: usize, step: crate::backend::Step<'_>) -> Result<()> {
        use crate::op_contract::ExecutionPhase;
        let rows = step.rows;
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let layout = DsaRowLayout::new(&self.model_spec, self.workspace_rows)?;
        let hidden = self.model_spec.hidden as usize;
        let s = &self.device.stream;
        let q = self.qwen.as_mut().context("GLM runtime missing")?;
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        let layer = &q.layers[i];
        let w = &mut self.work;
        let input = matrix(&w.n, s, 0, linear_rows, hidden)?;
        layer.linear.run(
            &self.blas,
            crate::checkpoint::GLM_DSA_Q_A_PROJ,
            phase,
            input,
            &mut TensorMut(matrix(
                &w.qkv,
                s,
                layout.query_residual.start,
                linear_rows,
                1536,
            )?),
        )?;
        layer.linear.run(
            &self.blas,
            crate::checkpoint::GLM_DSA_KV_A_PROJ,
            phase,
            input,
            &mut TensorMut(matrix(&w.qkv, s, layout.latent.start, linear_rows, 512)?),
        )?;
        let domain = RowDomain {
            meta: self.state.seq_ref(s)?,
            row_base: 0,
            row_capacity: rows as u32,
        };
        let residual = heads(&w.qkv, s, layout.query_residual.start, rows, 1, 1536)?;
        let mut residual_mut = TensorMut(heads(
            &w.qkv,
            s,
            layout.query_residual.start,
            rows,
            1,
            1536,
        )?);
        q.common.norm.rms_with(
            s,
            domain,
            residual,
            match &layer.mixer {
                BoundMixer::Dsa { q_norm, .. } => *q_norm,
                _ => anyhow::bail!("GLM DSA layer has no q_a_layernorm"),
            },
            &mut residual_mut,
            RmsOptions {
                mode: RmsMode::Standard,
                eps: self.model_spec.rms_eps,
            },
        )?;
        let latent = heads(&w.qkv, s, layout.latent.start, rows, 1, 512)?;
        let mut latent_mut = TensorMut(heads(&w.qkv, s, layout.latent.start, rows, 1, 512)?);
        q.common.norm.rms_with(
            s,
            domain,
            latent,
            match &layer.mixer {
                BoundMixer::Dsa { kv_norm, .. } => *kv_norm,
                _ => anyhow::bail!("GLM DSA layer has no kv_a_layernorm"),
            },
            &mut latent_mut,
            RmsOptions {
                mode: RmsMode::Standard,
                eps: self.model_spec.rms_eps,
            },
        )?;
        layer.linear.run(
            &self.blas,
            crate::checkpoint::GLM_DSA_Q_B_PROJ,
            phase,
            matrix(&w.qkv, s, layout.query_residual.start, linear_rows, 1536)?,
            &mut TensorMut(matrix(&w.qkv, s, layout.query.start, linear_rows, 16_384)?),
        )?;
        layer.linear.run(
            &self.blas,
            crate::checkpoint::GLM_DSA_INDEX_WQ_B,
            phase,
            matrix(&w.qkv, s, layout.query_residual.start, linear_rows, 1536)?,
            &mut TensorMut(matrix(
                &w.qkv,
                s,
                layout.index_query.start,
                linear_rows,
                4096,
            )?),
        )?;
        layer.linear.run(
            &self.blas,
            crate::checkpoint::GLM_DSA_INDEX_WK,
            phase,
            input,
            &mut TensorMut(matrix(&w.qkv, s, layout.packed.start, linear_rows, 128)?),
        )?;
        layer.linear.run(
            &self.blas,
            crate::checkpoint::GLM_DSA_INDEX_GATE,
            phase,
            input,
            &mut TensorMut(matrix(
                &w.qkv,
                s,
                layout.packed.start + self.workspace_rows * 128,
                linear_rows,
                128,
            )?),
        )?;
        layer.linear.run(
            &self.blas,
            crate::checkpoint::GLM_DSA_INDEX_WEIGHTS_PROJ,
            phase,
            input,
            &mut TensorMut(matrix(
                &w.qkv,
                s,
                layout.index_weights.start,
                linear_rows,
                32,
            )?),
        )?;
        let packed = heads(&w.qkv, s, layout.packed.start, rows, 1, 128)?;
        let mut packed_mut = TensorMut(heads(&w.qkv, s, layout.packed.start, rows, 1, 128)?);
        q.common.norm.layer_norm(
            s,
            packed,
            match &layer.mixer {
                BoundMixer::Dsa { k_norm, .. } => *k_norm,
                _ => anyhow::bail!("GLM DSA layer has no indexer k_norm weight"),
            },
            match &layer.mixer {
                BoundMixer::Dsa { k_bias, .. } => *k_bias,
                _ => anyhow::bail!("GLM DSA layer has no indexer k_norm bias"),
            },
            &mut packed_mut,
            1e-6,
        )?;
        let narrowed = if step.input == crate::backend::Input::Token {
            None
        } else {
            Some(match &layer.mixer {
                BoundMixer::Dsa { prefill, .. } => prefill.select(rows, &DsaPlan::for_rows)?,
                _ => anyhow::bail!("GLM DSA layer has no prefill plan"),
            })
        };
        let (plan, state_index, kv_b, ape) = match (&narrowed, &layer.mixer) {
            (
                None,
                BoundMixer::Dsa {
                    decode, kv_b, ape, ..
                },
            ) => (
                decode.as_ref(),
                self.model_spec.layers[i].state_index as usize,
                *kv_b,
                *ape,
            ),
            (Some(narrowed), BoundMixer::Dsa { kv_b, ape, .. }) => (
                &**narrowed,
                self.model_spec.layers[i].state_index as usize,
                *kv_b,
                *ape,
            ),
            _ => anyhow::bail!("GLM DSA layer has no bound DSA plan"),
        };
        let state = self.state.dsa_state_mut(state_index)?;
        let outputs = self
            .glm_dsa
            .as_mut()
            .context("GLM DSA output buffers are not bound")?;
        outputs.pack_index(
            s,
            &w.qkv,
            [
                layout.packed.start,
                layout.packed.start + self.workspace_rows * 128,
            ],
            rows,
        )?;
        let append = DsaAppendInput {
            latent: matrix(&w.qkv, s, layout.latent.start, rows, 512)?,
            packed: matrix(&outputs.packed, s, 0, rows, 257)?,
        };
        plan.append(state, &append, s)?;
        let index = DsaIndexInput {
            q: heads(&w.qkv, s, layout.index_query.start, rows, 32, 128)?,
            weights: matrix(&w.qkv, s, layout.index_weights.start, rows, 32)?,
            ape,
        };
        plan.pool(state, &index, s)?;
        plan.index(
            state,
            &index,
            &DsaIndexOutput {
                selected: TensorMut(view(&outputs.selected, s, 0, [rows as u32, 512], [512, 1])?),
                scores: TensorMut(view(&outputs.scores, s, 0, [rows as u32, 512], [512, 1])?),
                margins: TensorMut(view(&outputs.margins, s, 0, [rows as u32], [1])?),
                indices: TensorMut(view(
                    &outputs.indices,
                    s,
                    0,
                    [rows as u32, 2051],
                    [2051, 1],
                )?),
            },
            s,
        )?;
        let indices_view = view(&outputs.indices, s, 0, [rows as u32, 2051], [2051, 1])?;
        let mut attention_output = TensorMut(heads(&w.attn, s, 0, rows, 64, 256)?);
        plan.attention(
            state,
            &DsaAttentionInput {
                q: heads(&w.qkv, s, layout.query.start, rows, 64, 256)?,
                kv_b: Some(kv_b),
                indices: indices_view,
                sinks: None,
                out: &mut attention_output,
            },
            s,
        )?;
        layer.linear.run(
            &self.blas,
            crate::checkpoint::GLM_ATTN_O_PROJ,
            phase,
            matrix(&w.attn, s, 0, linear_rows, 16_384)?,
            &mut TensorMut(matrix(&w.out, s, 0, linear_rows, hidden)?),
        )
    }

    pub(super) fn qwen_mixer(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let layer = &q.layers[i];
        let flint_layer = matches!(layer.mixer, BoundMixer::Flint { .. });
        let gemma_layer = matches!(layer.mixer, BoundMixer::Gemma { .. });
        let glm = self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next;
        let attention = if flint_layer || gemma_layer || glm {
            None
        } else {
            Some(q.attention.context("Q38 attention specification missing")?)
        };
        let gdn = if flint_layer || gemma_layer {
            None
        } else {
            Some(q.gdn.context("Q38 GDN specification missing")?)
        };
        let q_width = self.model_spec.q_width;
        let kv_width = self.model_spec.kv_heads * self.model_spec.head_dim;
        let conv_width = gdn.map_or(0, |g| 2 * g.hk * g.dk + g.hv * g.dv);
        let value_width = gdn.map_or(0, |g| g.hv * g.dv);
        let hidden = self.model_spec.hidden as usize;
        let s = &self.device.stream;
        let rows = step.rows;
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        #[cfg(feature = "cuda")]
        let quant_rows = crate::prefill::quant_linear_rows(
            &self.model_spec.linear_format,
            rows,
            linear_rows,
            self.blas.direct_quant_rows(),
            || Ok(self.blas.fp8_ops()?.channel_direct_rows()),
        )?;
        #[cfg(feature = "rocm")]
        let quant_rows = linear_rows;
        if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next
            && self.model_spec.layers[i].mixer == Mixer::FullAttention
        {
            return self.glm_dsa_mixer(i, step);
        }
        let layer = &mut q.layers[i];
        let w = &mut self.work;
        let mw = if gemma_layer {
            None
        } else {
            Some(w.mixer.as_ref().context("Q38 mixer work missing")?)
        };
        let meta = self.state.seq_ref(s)?;
        let domain = RowDomain {
            meta,
            row_base: 0,
            row_capacity: rows as u32,
        };
        match &mut layer.mixer {
            BoundMixer::Dsa { .. } => {
                anyhow::bail!("GLM DSA mixer escaped its production dispatch")
            }
            BoundMixer::Flint {
                q_norm,
                k_norm,
                sinks,
                rope,
                nope,
            } => {
                for (role, width, offset) in [
                    (crate::checkpoint::GLM_ATTN_Q_PROJ, q_width as usize, 0),
                    (
                        crate::checkpoint::GLM_ATTN_K_PROJ,
                        kv_width as usize,
                        linear_rows * q_width as usize,
                    ),
                    (
                        crate::checkpoint::GLM_ATTN_V_PROJ,
                        kv_width as usize,
                        linear_rows * (q_width as usize + kv_width as usize),
                    ),
                ] {
                    layer.linear.run(
                        &self.blas,
                        role,
                        phase,
                        matrix(&w.n, s, 0, linear_rows, hidden)?,
                        &mut TensorMut(matrix(&w.qkv, s, offset, linear_rows, width)?),
                    )?;
                }
                let state_index = self.model_spec.layers[i].state_index as usize;
                let ring = self.state.kv_ring(state_index)?;
                let kv = &mut self.state.kv[state_index];
                let sliding = self.model_spec.layers[i].sliding_window.is_some();
                let (function, use_rope) = if self.model_spec.layers[i].rope {
                    (rope, true)
                } else {
                    (nope, false)
                };
                let q_source_stride = u64::from(q_width);
                let kv_source_stride = u64::from(kv_width);
                let k_source_offset = u64::from(linear_rows as u32) * u64::from(q_width);
                let v_source_offset = u64::from(linear_rows as u32) * u64::from(q_width + kv_width);
                ensure!(
                    !use_rope || self.model_spec.layers[i].rope,
                    "Flint RoPE function selected for NoPE layer {i}"
                );
                let overflow_sliding =
                    sliding && phase == ExecutionPhase::Prefill && self.position + rows > ring;
                if !overflow_sliding {
                    unsafe {
                        s.launch_builder(function)
                            .arg(&mut w.qkv)
                            .arg(&mut kv.k)
                            .arg(&mut kv.v)
                            .arg(&q_norm.ptr)
                            .arg(&k_norm.ptr)
                            .arg(&w.position)
                            .arg(&-1i32)
                            .arg(&(rows as i32))
                            .arg(&(self.model_spec.q_heads as i32))
                            .arg(&(self.model_spec.kv_heads as i32))
                            .arg(&(self.model_spec.head_dim as i32))
                            .arg(&(ring as i32))
                            .arg(&(if sliding { ring as i32 } else { 0 }))
                            .arg(&(self.model_spec.rope_theta))
                            .arg(&(self.model_spec.rms_eps))
                            .arg(&q_source_stride)
                            .arg(&k_source_offset)
                            .arg(&kv_source_stride)
                            .arg(&v_source_offset)
                            .arg(&kv_source_stride)
                            .launch(LaunchConfig {
                                grid_dim: (
                                    (rows
                                        * (self.model_spec.q_heads + 2 * self.model_spec.kv_heads)
                                            as usize) as u32,
                                    1,
                                    1,
                                ),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                }
                match phase {
                    ExecutionPhase::Prefill => {
                        let shape = Shape {
                            rows,
                            start: if overflow_sliding {
                                self.position.min(512)
                            } else {
                                self.position
                            },
                            q_heads: self.model_spec.q_heads as usize,
                            kv_heads: self.model_spec.kv_heads as usize,
                            capacity: if overflow_sliding {
                                512 + self.workspace_rows
                            } else {
                                ring
                            },
                            head_dim: self.model_spec.head_dim as usize,
                            causal: true,
                            window_left: sliding.then_some(
                                self.model_spec.layers[i].sliding_window.unwrap_or(513) as usize
                                    - 1,
                            ),
                        };
                        if overflow_sliding {
                            let history = self.position.min(512);
                            let capacity = 512 + self.workspace_rows;
                            let (stage_k, stage_v) = q
                                .kv_scratch
                                .as_mut()
                                .context("Flint KV staging is not bound")?;
                            ensure!(
                                stage_k.len() == capacity * kv_width as usize
                                    && stage_v.len() == stage_k.len(),
                                "Flint KV staging extent differs from the setup plan"
                            );
                            if history > 0 {
                                for (source, target) in
                                    [(&kv.k, &mut *stage_k), (&kv.v, &mut *stage_v)]
                                {
                                    super::super::copy::RingCopy {
                                        stream: s,
                                        source,
                                        target,
                                        source_capacity: ring,
                                        target_capacity: capacity,
                                        heads: self.model_spec.kv_heads as usize,
                                        head_dim: self.model_spec.head_dim as usize,
                                    }
                                    .run(
                                        (self.position - history) % ring,
                                        0,
                                        history,
                                        true,
                                        false,
                                    )?;
                                }
                            }
                            unsafe {
                                s.launch_builder(function)
                                    .arg(&mut w.qkv)
                                    .arg(&mut *stage_k)
                                    .arg(&mut *stage_v)
                                    .arg(&q_norm.ptr)
                                    .arg(&k_norm.ptr)
                                    .arg(&w.position)
                                    .arg(&(history as i32))
                                    .arg(&(rows as i32))
                                    .arg(&(self.model_spec.q_heads as i32))
                                    .arg(&(self.model_spec.kv_heads as i32))
                                    .arg(&(self.model_spec.head_dim as i32))
                                    .arg(&(capacity as i32))
                                    .arg(&0i32)
                                    .arg(&(self.model_spec.rope_theta))
                                    .arg(&(self.model_spec.rms_eps))
                                    .arg(&q_source_stride)
                                    .arg(&k_source_offset)
                                    .arg(&kv_source_stride)
                                    .arg(&v_source_offset)
                                    .arg(&kv_source_stride)
                                    .launch(LaunchConfig {
                                        grid_dim: (
                                            (rows
                                                * (self.model_spec.q_heads
                                                    + 2 * self.model_spec.kv_heads)
                                                    as usize)
                                                as u32,
                                            1,
                                            1,
                                        ),
                                        block_dim: (128, 1, 1),
                                        shared_mem_bytes: 0,
                                    })?;
                            }
                            #[cfg(test)]
                            if self.flint_legacy_overflow_prefill {
                                let last = history + rows - 1;
                                for (source, target) in
                                    [(&kv.k, &mut *stage_k), (&kv.v, &mut *stage_v)]
                                {
                                    super::super::copy::RingCopy {
                                        stream: s,
                                        source,
                                        target,
                                        source_capacity: ring,
                                        target_capacity: capacity,
                                        heads: self.model_spec.kv_heads as usize,
                                        head_dim: self.model_spec.head_dim as usize,
                                    }
                                    .run(
                                        last % ring,
                                        0,
                                        1,
                                        false,
                                        false,
                                    )?;
                                }
                            }
                            self.flash
                                .as_mut()
                                .context("Flint prefill attention is not bound")?
                                .run(
                                    &w.qkv,
                                    q_width as usize,
                                    &*stage_k,
                                    &*stage_v,
                                    &mut w.attn,
                                    shape,
                                )?;
                            self.flash
                                .as_mut()
                                .context("Flint prefill attention is not bound")?
                                .apply_sinks(
                                    sinks,
                                    &mut w.attn,
                                    rows,
                                    self.model_spec.q_heads as usize,
                                )?;
                            let end = self.position + rows;
                            let keep = end.min(ring);
                            let source_start = history + rows - keep;
                            let absolute_start = end - keep;
                            for (source, target) in
                                [(&mut *stage_k, &mut kv.k), (&mut *stage_v, &mut kv.v)]
                            {
                                super::super::copy::RingCopy {
                                    stream: s,
                                    source,
                                    target,
                                    source_capacity: capacity,
                                    target_capacity: ring,
                                    heads: self.model_spec.kv_heads as usize,
                                    head_dim: self.model_spec.head_dim as usize,
                                }
                                .run(
                                    source_start,
                                    absolute_start % ring,
                                    keep,
                                    false,
                                    true,
                                )?;
                            }
                        } else {
                            self.flash
                                .as_mut()
                                .context("Flint prefill attention is not bound")?
                                .run(&w.qkv, q_width as usize, &kv.k, &kv.v, &mut w.attn, shape)?;
                            self.flash
                                .as_mut()
                                .context("Flint prefill attention is not bound")?
                                .apply_sinks(
                                    sinks,
                                    &mut w.attn,
                                    rows,
                                    self.model_spec.q_heads as usize,
                                )?;
                        }
                    }
                    ExecutionPhase::Decode => {
                        if !self.flint_frozen_decode_length {
                            self.ops
                                .flint_decode_length(s, &w.position, &mut w.length, ring)?;
                        }
                        let decode = self
                            .decode
                            .as_mut()
                            .context("Flint decode attention is not bound")?;
                        if self.flint_frozen_decode_length {
                            let tokens = (self.position + 1).min(ring);
                            decode.set_length(s, tokens as i32, &mut w.length)?;
                        }
                        decode.run_with(
                            s,
                            GqaDecodeInput {
                                q: &w.qkv,
                                q_offset: 0,
                                k: &kv.k,
                                v: &kv.v,
                                output: &mut w.attn,
                                output_offset: 0,
                                length: &w.length,
                                sinks: Some(sinks),
                                window: sliding.then_some(SlidingWindow {
                                    position: &w.position,
                                    head_stride: (ring * self.model_spec.head_dim as usize) as i32,
                                }),
                            },
                        )?;
                        #[cfg(test)]
                        capture_flint_window(
                            s,
                            &self.device.info.name,
                            FlintWindowInputs {
                                spec: &self.model_spec,
                                layer: i,
                                sliding,
                                ring,
                                position: &w.position,
                                qkv: &w.qkv,
                                attention: &w.attn,
                                kv,
                                sinks,
                            },
                            &self.flint_window_capture,
                        )?;
                    }
                }
                layer.linear.run(
                    &self.blas,
                    crate::checkpoint::GLM_ATTN_O_PROJ,
                    phase,
                    matrix(&w.attn, s, 0, linear_rows, q_width as usize)?,
                    &mut TensorMut(matrix(&w.out, s, 0, linear_rows, hidden)?),
                )?;
            }
            BoundMixer::Gemma {
                flash,
                q_norm,
                k_norm,
                full,
            } => {
                let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
                let layout = &self.model_spec.layers[i];
                let geometry = layout
                    .geometry
                    .context("Gemma 4 attention geometry missing")?;
                let d = geometry.head_dim as usize;
                let hq = self.model_spec.q_heads as usize;
                let hkv = geometry.kv_heads.unwrap_or(self.model_spec.kv_heads) as usize;
                let q_width = hq * d;
                let kv_width = hkv * d;
                let reader = geometry.kv_reader;
                let shared_projection = *full && self.model_spec.per_layer_input.is_none();
                let q_stride = if reader || shared_projection {
                    q_width
                } else {
                    q_width + kv_width
                };
                if reader {
                    layer.linear.run(
                        &self.blas,
                        crate::checkpoint::GLM_ATTN_Q_PROJ,
                        phase,
                        matrix(&w.n, s, 0, linear_rows, hidden)?,
                        &mut TensorMut(matrix(&w.qkv, s, 0, linear_rows, q_width)?),
                    )?;
                } else if shared_projection {
                    for (role, width, offset) in [
                        (crate::checkpoint::GLM_ATTN_Q_PROJ, q_width, 0),
                        (
                            crate::checkpoint::GLM_ATTN_K_PROJ,
                            kv_width,
                            linear_rows * q_width,
                        ),
                    ] {
                        layer.linear.run(
                            &self.blas,
                            role,
                            phase,
                            matrix(&w.n, s, 0, linear_rows, hidden)?,
                            &mut TensorMut(matrix(&w.qkv, s, offset, linear_rows, width)?),
                        )?;
                    }
                } else {
                    for (role, width, offset) in [
                        (crate::checkpoint::GLM_ATTN_QV_PROJ, q_width + kv_width, 0),
                        (
                            crate::checkpoint::GLM_ATTN_K_PROJ,
                            kv_width,
                            linear_rows * (q_width + kv_width),
                        ),
                    ] {
                        layer.linear.run(
                            &self.blas,
                            role,
                            phase,
                            matrix(&w.n, s, 0, linear_rows, hidden)?,
                            &mut TensorMut(matrix(&w.qkv, s, offset, linear_rows, width)?),
                        )?;
                    }
                }
                let state_index = layout.state_index as usize;
                let ring = self.state.kv_ring(state_index)?;
                let sliding = layout.sliding_window.is_some();
                let decode = phase == ExecutionPhase::Decode;
                let embedding = self.model_spec.architecture
                    == crate::model_spec::Architecture::EmbeddingGemma2;
                let overflow = !embedding && sliding && !decode && self.position + rows > ring;
                let history = if overflow { self.position.min(ring) } else { 0 };
                let cache_capacity = if embedding {
                    self.capacity
                } else if overflow {
                    ring + self.workspace_rows
                } else {
                    ring
                };
                {
                    let kv = &mut self.state.kv[state_index];
                    let (stage_k, stage_v) = if overflow || embedding {
                        let (stage_k, stage_v) = q
                            .kv_scratch
                            .as_mut()
                            .context("attention KV staging is not bound")?;
                        if embedding {
                            ensure!(
                                stage_k.len() >= self.capacity * kv_width
                                    && stage_v.len() == stage_k.len(),
                                "bidirectional KV staging extent differs from the setup plan"
                            );
                        }
                        if !reader && history > 0 {
                            for (source, target) in [(&kv.k, &mut *stage_k), (&kv.v, &mut *stage_v)]
                            {
                                let copy = super::super::copy::RingCopy {
                                    stream: s,
                                    source,
                                    target,
                                    source_capacity: ring,
                                    target_capacity: cache_capacity,
                                    heads: hkv,
                                    head_dim: d,
                                };
                                copy.run(
                                    (self.position - history) % ring,
                                    0,
                                    history,
                                    true,
                                    false,
                                )?;
                            }
                        }
                        (stage_k, stage_v)
                    } else {
                        (&mut kv.k, &mut kv.v)
                    };
                    let prep_heads = if reader { 0 } else { hkv };
                    let cache_start = if overflow { history as i32 } else { -1 };
                    let ring_tokens = if sliding && decode { ring as i32 } else { 0 };
                    if trace.is_some() && (all_layers(trace) || i == self.trace_layer) {
                        if self.graph.is_none() {
                            s.synchronize()?;
                        }
                        trace_value(
                            trace,
                            s,
                            &debug_name(trace, i, "qkv_projected"),
                            &w.qkv,
                            1,
                            linear_rows
                                * if reader {
                                    q_width
                                } else if shared_projection {
                                    q_width + kv_width
                                } else {
                                    q_width + 2 * kv_width
                                },
                        )?;
                    }
                    unsafe {
                        s.launch_builder(if shared_projection {
                            &ops.shared_rope
                        } else {
                            &ops.rope
                        })
                        .arg(&mut w.qkv)
                        .arg(&*stage_k)
                        .arg(&*stage_v)
                        .arg(&q_norm.ptr)
                        .arg(&k_norm.as_ref().unwrap_or(q_norm).ptr)
                        .arg(&ops.rope_tables[usize::from(*full)])
                        .arg(&w.position)
                        .arg(&cache_start)
                        .arg(&(rows as i32))
                        .arg(&(hq as i32))
                        .arg(&(prep_heads as i32))
                        .arg(&(d as i32))
                        .arg(&(cache_capacity as i32))
                        .arg(&ring_tokens)
                        .arg(&self.model_spec.rms_eps)
                        .arg(&(q_stride as u64))
                        .arg(&((linear_rows * q_stride) as u64))
                        .arg(&(kv_width as u64))
                        .arg(&(q_width as u64))
                        .arg(&(q_stride as u64))
                        .launch(LaunchConfig {
                            grid_dim: (
                                (rows
                                    * (hq
                                        + if shared_projection {
                                            prep_heads
                                        } else {
                                            2 * prep_heads
                                        })) as u32,
                                1,
                                1,
                            ),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    }
                    if trace.is_some() && (all_layers(trace) || i == self.trace_layer) {
                        if self.graph.is_none() {
                            s.synchronize()?;
                        }
                        let prepared_name = debug_name(trace, i, "qkv_prepared");
                        if let Some(target) = trace.as_mut() {
                            ensure!(target.skip < rows, "trace selection is empty");
                            let data = s.clone_dtoh(
                                &w.qkv.slice(target.skip * q_stride..rows * q_stride),
                            )?;
                            let mut q_prepared = Vec::with_capacity((rows - target.skip) * q_width);
                            for row in data.chunks_exact(q_stride) {
                                q_prepared.extend(row[..q_width].iter().copied().map(bf16::to_f32));
                            }
                            target.trace.add(
                                format!("{}.{prepared_name}", target.prefix),
                                vec![1, rows - target.skip, q_width],
                                q_prepared,
                            )?;
                        }
                        if hkv == 1 && d == 512 {
                            trace_value(
                                trace,
                                s,
                                &debug_name(trace, i, "k_prepared"),
                                stage_k,
                                rows,
                                d,
                            )?;
                            trace_value(
                                trace,
                                s,
                                &debug_name(trace, i, "v_prepared"),
                                stage_v,
                                rows,
                                d,
                            )?;
                        }
                    }
                    if sliding && decode {
                        ops.ring_decode.run(
                            s,
                            RingDecodeInput {
                                q: heads(&w.qkv, s, 0, rows, hq as u32, d as u32)?,
                                k: heads(stage_k, s, 0, hkv, ring as u32, d as u32)?,
                                v: heads(stage_v, s, 0, hkv, ring as u32, d as u32)?,
                                position: view(&w.position, s, 0, [1], [1])?,
                                out: &mut TensorMut(heads(
                                    &w.attn, s, 0, rows, hq as u32, d as u32,
                                )?),
                                lse: &mut TensorMut(view(&flash.lse, s, 0, [hq as u32], [1])?),
                                scratch: scratch(&q.scratch, s),
                            },
                        )?;
                    } else if decode {
                        ops.causal_decode_d512.run(
                            s,
                            CausalDecodeD512Input {
                                q: heads(&w.qkv, s, 0, rows, hq as u32, d as u32)?,
                                k: heads(stage_k, s, 0, hkv, cache_capacity as u32, d as u32)?,
                                v: heads(stage_v, s, 0, hkv, cache_capacity as u32, d as u32)?,
                                position: view(&w.position, s, 0, [1], [1])?,
                                out: &mut TensorMut(heads(
                                    &w.attn, s, 0, rows, hq as u32, d as u32,
                                )?),
                                lse: &mut TensorMut(view(&flash.lse, s, 0, [hq as u32], [1])?),
                                scratch: scratch(&q.scratch, s),
                            },
                        )?;
                    } else {
                        let shape = Shape {
                            rows,
                            start: if overflow { history } else { self.position },
                            q_heads: hq,
                            kv_heads: hkv,
                            capacity: cache_capacity,
                            head_dim: d,
                            causal: self.model_spec.architecture
                                != crate::model_spec::Architecture::EmbeddingGemma2,
                            window_left: if self.model_spec.architecture
                                == crate::model_spec::Architecture::EmbeddingGemma2
                            {
                                layout.sliding_window.map(|window| window as usize)
                            } else {
                                layout.sliding_window.map(|window| window as usize - 1)
                            },
                        };
                        if !decode
                            && layout.sliding_window.is_some()
                            && let Some(blocks) = &q.image_blocks
                        {
                            flash.run_masked(Query {
                                q: &w.qkv,
                                q_row_stride: q_stride,
                                k: stage_k,
                                v: stage_v,
                                out: &mut w.attn,
                                shape,
                                keys: shape.start + rows,
                                prefix: None,
                                image_blocks: Some((blocks, self.position - shape.start)),
                            })?;
                        } else {
                            flash.run(&w.qkv, q_stride, stage_k, stage_v, &mut w.attn, shape)?;
                        }
                    }
                }
                if overflow && !reader {
                    let kv = &mut self.state.kv[state_index];
                    let (stage_k, stage_v) = q
                        .kv_scratch
                        .as_ref()
                        .context("sliding KV staging is not bound")?;
                    let end = history + rows;
                    let keep = end.min(ring);
                    let source_start = end - keep;
                    let absolute_start = self.position + rows - keep;
                    for (source, target) in [(stage_k, &mut kv.k), (stage_v, &mut kv.v)] {
                        let copy = super::super::copy::RingCopy {
                            stream: s,
                            source,
                            target,
                            source_capacity: cache_capacity,
                            target_capacity: ring,
                            heads: hkv,
                            head_dim: d,
                        };
                        copy.run(source_start, absolute_start % ring, keep, false, true)?;
                    }
                }
                layer.linear.run(
                    &self.blas,
                    crate::checkpoint::GLM_ATTN_O_PROJ,
                    phase,
                    matrix(&w.attn, s, 0, linear_rows, q_width)?,
                    &mut TensorMut(matrix(&w.out, s, 0, linear_rows, hidden)?),
                )?;
            }
            BoundMixer::Attention {
                image_prefill,
                text_prefill,
                decode,
                #[cfg(feature = "cuda")]
                compact_small,
            } => {
                let mw = mw.context("Q38 mixer work missing")?;
                let attention = *attention
                    .as_ref()
                    .context("full-attention mixer has no specification")?;
                if self.model_spec.linear_format == crate::model_spec::LinearFormat::Fp8E4m3Channel
                {
                    self.blas.fp8_ops()?.fake_quant(
                        s,
                        &mut TensorMut(matrix(&w.n, s, 0, quant_rows, hidden)?),
                        Some(domain),
                    )?;
                }
                for (role, width, offset) in [
                    (crate::checkpoint::GLM_ATTN_Q_PROJ, 2 * q_width as usize, 0),
                    (
                        crate::checkpoint::GLM_ATTN_K_PROJ,
                        kv_width as usize,
                        self.workspace_rows * 2 * q_width as usize,
                    ),
                    (
                        crate::checkpoint::GLM_ATTN_V_PROJ,
                        kv_width as usize,
                        self.workspace_rows * (2 * q_width as usize + kv_width as usize),
                    ),
                ] {
                    layer.linear.run(
                        &self.blas,
                        role,
                        phase,
                        matrix(&w.n, s, 0, quant_rows, hidden)?,
                        &mut TensorMut(matrix(&w.qkv, s, offset, quant_rows, width)?),
                    )?;
                }
                match phase {
                    ExecutionPhase::Prefill => {
                        #[cfg(feature = "rocm")]
                        {
                            ensure!(
                                self.state.kv[self.model_spec.layers[i].state_index as usize]
                                    .compact
                                    .is_none(),
                                "HIP HD256 prefill requires BF16 KV"
                            );
                            let plans = if self.images.is_some() {
                                image_prefill
                            } else {
                                text_prefill
                            };
                            let plan = plans.select(rows, &FullAttentionPlan::for_rows)?;
                            if self.qwen_device_prefix {
                                FullAttentionOps::run(&plan, s, meta, scratch(&q.scratch, s))?;
                            } else {
                                FullAttentionOps::preprocess(
                                    &plan,
                                    s,
                                    meta,
                                    scratch(&q.scratch, s),
                                )?;
                                let kv =
                                    &self.state.kv[self.model_spec.layers[i].state_index as usize];
                                self.flash
                                    .as_mut()
                                    .context("HIP prefill attention is not bound")?
                                    .run(
                                        &mw.q,
                                        q_width as usize,
                                        &kv.k,
                                        &kv.v,
                                        &mut w.attn,
                                        Shape {
                                            rows,
                                            start: self.position,
                                            q_heads: attention.hq as usize,
                                            kv_heads: attention.hkv as usize,
                                            capacity: self.capacity,
                                            head_dim: 256,
                                            causal: true,
                                            window_left: None,
                                        },
                                    )?;
                            }
                        }
                        #[cfg(feature = "cuda")]
                        {
                            if nested_verify_tcmqa(self.qwen_device_prefix, rows, q.verify_rows)? {
                                let kv =
                                    &self.state.kv[self.model_spec.layers[i].state_index as usize];
                                let plans = if kv.compact.is_some() {
                                    compact_small
                                        .as_ref()
                                        .context("compact verify plan missing")?
                                } else if self.model_spec.moe.is_some() {
                                    image_prefill
                                } else {
                                    text_prefill
                                };
                                let narrowed = plans.select(rows, &FullAttentionPlan::for_rows)?;
                                FullAttentionOps::run(&narrowed, s, meta, scratch(&q.scratch, s))?;
                            } else {
                                let kv =
                                    &self.state.kv[self.model_spec.layers[i].state_index as usize];
                                if let Some(c) = &kv.compact {
                                    let (k, v) = q
                                        .kv_scratch
                                        .as_ref()
                                        .context("compact KV prefill scratch missing")?;
                                    ensure!(
                                        self.images.is_none(),
                                        "8-bit KV is qualified for text only"
                                    );
                                    c.dequant_prefix(
                                        c.view(&kv.k, &kv.v, s),
                                        meta,
                                        k,
                                        v,
                                        self.position,
                                        s,
                                    )?;
                                }
                                let plans = if self.images.is_some() {
                                    image_prefill
                                } else {
                                    text_prefill
                                };
                                let narrowed = plans.select(rows, &FullAttentionPlan::for_rows)?;
                                let prefill: &FullAttentionPlan = &narrowed;
                                FullAttentionOps::preprocess(
                                    prefill,
                                    s,
                                    meta,
                                    scratch(&q.scratch, s),
                                )?;
                                let kv =
                                    &self.state.kv[self.model_spec.layers[i].state_index as usize];
                                let (k_cache, v_cache) = if kv.compact.is_some() {
                                    let (k, v) = q
                                        .kv_scratch
                                        .as_ref()
                                        .context("compact KV prefill scratch missing")?;
                                    (k, v)
                                } else {
                                    (&kv.k, &kv.v)
                                };
                                let shape = Shape {
                                    rows,
                                    start: self.position,
                                    q_heads: attention.hq as usize,
                                    kv_heads: attention.hkv as usize,
                                    capacity: self.capacity,
                                    head_dim: 256,
                                    causal: true,
                                    window_left: None,
                                };
                                self.flash
                                    .as_mut()
                                    .context("Q38 prefill attention is not bound")?
                                    .run(
                                        &mw.q,
                                        q_width as usize,
                                        k_cache,
                                        v_cache,
                                        &mut w.attn,
                                        shape,
                                    )?;
                                if let Some(c) = &kv.compact {
                                    let (k, v) = q
                                        .kv_scratch
                                        .as_ref()
                                        .context("compact KV prefill scratch missing")?;
                                    c.finish(
                                        c.view(&kv.k, &kv.v, s),
                                        meta,
                                        Some((k, v, rows)),
                                        true,
                                        s,
                                    )?;
                                }
                            }
                        }
                    }
                    ExecutionPhase::Decode => {
                        FullAttentionOps::run(decode, s, meta, scratch(&q.scratch, s))?;
                    }
                }
                q.common.gate.sigmoid_mul(
                    s,
                    domain,
                    heads(&w.attn, s, 0, rows, attention.hq, 256)?,
                    heads(&mw.gate, s, 0, rows, attention.hq, 256)?,
                    &mut TensorMut(heads(&w.attn, s, 0, rows, attention.hq, 256)?),
                )?;
                if self.model_spec.linear_format == crate::model_spec::LinearFormat::Fp8E4m3Channel
                {
                    self.blas.fp8_ops()?.fake_quant(
                        s,
                        &mut TensorMut(matrix(&w.attn, s, 0, quant_rows, q_width as usize)?),
                        Some(domain),
                    )?;
                }
                layer.linear.run(
                    &self.blas,
                    crate::checkpoint::GLM_ATTN_O_PROJ,
                    phase,
                    matrix(&w.attn, s, 0, quant_rows, q_width as usize)?,
                    &mut TensorMut(matrix(&w.out, s, 0, quant_rows, hidden)?),
                )?;
            }
            BoundMixer::Gdn {
                norm,
                prefill,
                verify,
                decode,
                ..
            } => {
                let mw = mw.context("Q38 mixer work missing")?;
                let spec = gdn.context("GDN mixer has no GDN specification")?;
                let conv = conv_width as usize;
                let value = value_width as usize;
                let hv = spec.hv as usize;
                let a_width = spec.ab_width()? as usize - hv;
                if matches!(
                    spec.gate_mode,
                    crate::op_contract::GdnGateMode::PerChannel { .. }
                ) {
                    project_kda(
                        &layer.linear,
                        &self.blas,
                        s,
                        phase,
                        w,
                        spec,
                        [linear_rows, self.workspace_rows, hidden],
                    )?;
                } else {
                    for (role, output, offset, width, proj_rows) in [
                        (
                            "linear_attn.in_proj_qkv.weight",
                            &w.qkv,
                            0,
                            conv,
                            quant_rows,
                        ),
                        (
                            "linear_attn.in_proj_z.weight",
                            &mw.gate,
                            0,
                            value,
                            quant_rows,
                        ),
                        (
                            "linear_attn.in_proj_a.weight",
                            &mw.ab,
                            0,
                            a_width,
                            linear_rows,
                        ),
                        (
                            "linear_attn.in_proj_b.weight",
                            &mw.ab,
                            self.workspace_rows * a_width,
                            hv,
                            linear_rows,
                        ),
                    ] {
                        layer.linear.run(
                            &self.blas,
                            role,
                            phase,
                            matrix(&w.n, s, 0, proj_rows, hidden)?,
                            &mut TensorMut(matrix(output, s, offset, proj_rows, width)?),
                        )?;
                    }
                }
                let mw = w.mixer.as_ref().context("KDA mixer workspace missing")?;
                if self.qwen_device_prefix
                    && let Some(spec_state) = self.spec.as_mut()
                {
                    let gdn_idx = self.model_spec.layers[i].state_index as usize;
                    let input = spec_state
                        .gdn_inputs
                        .get_mut(gdn_idx)
                        .context("GDN verify input slot missing")?;
                    let slots = input.qkv.len() / conv;
                    let capture_rows = rows.min(slots);
                    if capture_rows > 0 {
                        s.memcpy_dtod(
                            &w.qkv.slice(..capture_rows * conv),
                            &mut input.qkv.slice_mut(..capture_rows * conv),
                        )?;
                        s.memcpy_dtod(
                            &mw.ab.slice(..capture_rows * a_width),
                            &mut input.ab.slice_mut(..capture_rows * a_width),
                        )?;
                        s.memcpy_dtod(
                            &mw.ab.slice(
                                self.workspace_rows * a_width
                                    ..(self.workspace_rows + capture_rows) * a_width,
                            ),
                            &mut input
                                .ab
                                .slice_mut(slots * a_width..(slots + capture_rows) * a_width),
                        )?;
                    }
                }
                let narrowed;
                let plan: &GdnPlan = if self.qwen_device_prefix {
                    ensure!(
                        phase == ExecutionPhase::Prefill,
                        "MTP verify must remain Prefill"
                    );
                    verify
                        .get(rows.checked_sub(1).context("MTP verify requires rows")?)
                        .context("MTP verify GDN plan missing")?
                } else {
                    match phase {
                        ExecutionPhase::Prefill => {
                            narrowed =
                                prefill.select(rows, &|plan, rows| plan.for_rows(rows, None))?;
                            &narrowed
                        }
                        ExecutionPhase::Decode => decode.as_ref(),
                    }
                };
                let gated = GatedRmsInput {
                    mode: if matches!(spec.gate_mode, crate::op_contract::GdnGateMode::PerHead) {
                        super::super::ops::GatedRmsMode::SiluBf16
                    } else {
                        super::super::ops::GatedRmsMode::SigmoidF32
                    },
                    x: heads(&w.attn, s, 0, rows, spec.hv, spec.dv)?,
                    weight: *norm,
                    gate: heads(&mw.gate, s, 0, rows, spec.hv, spec.dv)?,
                };
                if !GdnOps::run_step(
                    plan,
                    s,
                    meta,
                    phase,
                    scratch(&q.scratch, s),
                    self.qwen_device_prefix,
                    Some(&gated),
                )? {
                    q.common.norm.rms_gated(
                        s,
                        domain,
                        gated,
                        &mut TensorMut(heads(&w.attn, s, 0, rows, spec.hv, spec.dv)?),
                        spec.rms_eps,
                    )?;
                }
                layer.linear.run(
                    &self.blas,
                    if matches!(
                        spec.gate_mode,
                        crate::op_contract::GdnGateMode::PerChannel { .. }
                    ) {
                        crate::checkpoint::GLM_ATTN_O_PROJ
                    } else {
                        "linear_attn.out_proj.weight"
                    },
                    phase,
                    matrix(&w.attn, s, 0, quant_rows, value)?,
                    &mut TensorMut(matrix(&w.out, s, 0, quant_rows, hidden)?),
                )?;
            }
        }
        let all = all_layers(trace);
        if all || i == self.trace_layer {
            let name = debug_name(trace, i, "mixer_out");
            let mixer_width = match &layer.mixer {
                BoundMixer::Flint { .. } => q_width,
                BoundMixer::Gemma { full, .. } => {
                    self.model_spec.q_heads * if *full { 512 } else { 256 }
                }
                BoundMixer::Attention { .. } => q_width,
                BoundMixer::Gdn { .. } => value_width,
                BoundMixer::Dsa { .. } => q_width,
            };
            trace_value(trace, s, &name, &w.attn, rows, mixer_width as usize)?;
            let name = debug_name(trace, i, "o_proj");
            trace_value(trace, s, &name, &w.out, rows, hidden)?;
            if matches!(self.model_spec.layers[i].mixer, Mixer::Gdn)
                && (!all || i == 0)
                && let Some(t) = trace.as_mut()
            {
                let gdn = gdn.as_ref().context("GDN trace has no GDN specification")?;
                let state = &self.state.gdn[self.model_spec.layers[i].state_index as usize];
                let prefix = if all {
                    format!("{}.{i}", t.prefix)
                } else {
                    t.prefix.to_owned()
                };
                let suffix = if all { ".e2e" } else { "" };
                t.trace.add(
                    format!("{prefix}.debug.gdn_s{suffix}"),
                    vec![gdn.hv as usize, gdn.dk as usize, gdn.dv as usize],
                    s.clone_dtoh(&state.s)?,
                )?;
                t.trace.add(
                    format!("{prefix}.debug.gdn_history{suffix}"),
                    vec![conv_width as usize, gdn.history_width as usize],
                    s.clone_dtoh(&state.history)?,
                )?;
            }
        }
        Ok(())
    }
    pub(super) fn run_moe_if_bound(
        &mut self,
        layer: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<bool> {
        if self.model_spec.architecture == crate::model_spec::Architecture::DeepseekV41 {
            self.deepseek_ffn_stage(layer, step)?;
            return Ok(true);
        }
        if self
            .qwen
            .as_ref()
            .is_some_and(|runtime| runtime.layers[layer].native.is_some())
        {
            let s = &self.device.stream;
            let runtime = self.qwen.as_mut().context("native MoE runtime missing")?;
            let native = runtime.layers[layer]
                .native
                .as_mut()
                .context("native MoE binding missing")?;
            let plan = native
                .plans
                .get(step.rows.checked_sub(1).context("empty native MoE step")?)
                .context("native MoE rows outside setup closure")?;
            let h = self.model_spec.hidden as usize;
            let x = matrix(&self.work.n, s, 0, step.rows, h)?;
            let y = TensorMut(matrix(&self.work.out, s, 0, step.rows, h)?);
            plan.enqueue_route(s, x)?;
            let slots = self
                .moe_slots
                .as_mut()
                .context("native expert tier service missing")?;
            native.service_tier(s, step.rows, slots)?;
            native.plans[step.rows - 1].run(s, x, &y)?;
            slots.record_all_readers(&self.device.stream)?;
            if all_layers(trace) || layer == self.trace_layer {
                trace_value(
                    trace,
                    s,
                    &format!("{layer}.ffn"),
                    &self.work.out,
                    step.rows,
                    h,
                )?;
            }
            return Ok(true);
        }
        let ffn = self
            .qwen
            .as_ref()
            .map(|runtime| runtime.layers[layer].ffn.clone());
        #[cfg(test)]
        let ffn = ffn.or_else(|| self.moe_test_ffn.clone());
        if let Some(ffn @ BoundFfn::Moe { .. }) = ffn {
            self.run_moe_ffn(layer, step.rows, ffn, trace)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn moe_ffn_binding(&self, layer: usize) -> Result<BoundFfn> {
        let ffn = self
            .qwen
            .as_ref()
            .context("MoE hybrid runtime missing")?
            .layers
            .get(layer)
            .with_context(|| format!("MoE hybrid layer={layer} is outside runtime"))?
            .ffn
            .clone();
        ensure!(
            matches!(ffn, BoundFfn::Moe { .. }),
            "MoE hybrid layer={layer} has a dense FFN binding"
        );
        Ok(ffn)
    }

    pub(super) fn select_qwen_positions(&self) -> Result<()> {
        let q = self.qwen.as_ref().context("Q38 position runtime missing")?;
        q.select_positions(
            &self.device.stream,
            self.state.seq_ref(&self.device.stream)?,
            self.workspace_rows,
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_media_prefix_scope(
        &mut self,
        input: &crate::vision_input::MultimodalInput<'_>,
    ) -> Result<()> {
        ensure!(
            self.model_spec.architecture == crate::model_spec::Architecture::Gemma4
                && self.model_spec.hidden == 5376
                && self.model_spec.per_layer_input.is_none()
                && self.config.num_hidden_layers == 60
                && self.position == 0
                && self.graph.is_none(),
            "invalid 31B six-layer control scope"
        );
        let plan = input.validate(&self.model_spec, self.capacity)?;
        let (_, vision, request) =
            Self::multimodal_request_bytes(&self.model_spec, input, &plan, self.capacity, false)?;
        ensure!(vision != 0, "prefix scope requires image input");
        self.prepare_vision_weights(
            request[usize::from(self.device.info.arch.fp16_stored_half())],
        )?;
        let runtime = self.qwen.as_mut().context("prefix runtime missing")?;
        ensure!(
            runtime.dense_graphs.len() == runtime.layers.len() + 2,
            "prefix control requires the full streamed capture"
        );
        let head = runtime
            .dense_graphs
            .pop()
            .context("prefix head graph missing")?;
        runtime.dense_graphs.truncate(7);
        runtime.dense_graphs.push(head);
        runtime.layers.truncate(6);
        self.model_spec.layers.truncate(6);
        self.config.num_hidden_layers = 6;
        self.reset()
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_graph_layers_probe(
        &mut self,
        token: u32,
        input: &[bf16],
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        let width = self.model_spec.hidden as usize;
        ensure!(
            self.config.num_hidden_layers == 6
                && input.len() == width
                && self.position < self.capacity
                && self.dense_graph_ready(),
            "invalid captured prefix probe"
        );
        self.set_token(token)?;
        self.qwen
            .as_ref()
            .context("prefix graph runtime missing")?
            .dense_graphs[0]
            .launch()?;
        self.device
            .stream
            .memcpy_htod(input, &mut self.work.x.slice_mut(..width))?;
        let step = crate::backend::Step {
            rows: 1,
            input: crate::backend::Input::Token,
            head: Head::Last,
            mask: crate::backend::Mask::Causal,
        };
        for layer in 0..6 {
            self.qwen_layer_begin(layer, step)?;
            self.qwen
                .as_ref()
                .context("prefix graph runtime missing")?
                .dense_graphs[layer + 1]
                .launch()?;
            let values = self.device.stream.clone_dtoh(&self.work.x.slice(..width))?;
            trace.add(
                format!(".{layer}"),
                vec![1, width],
                values.into_iter().map(bf16::to_f32).collect(),
            )?;
            self.dense_layer_end(layer)?;
        }
        self.qwen
            .as_ref()
            .context("prefix graph runtime missing")?
            .dense_graphs[7]
            .launch()?;
        self.position += 1;
        self.pending_token = Some(self.token()?);
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_final_probe(
        &mut self,
        input: &[bf16],
        trace: Option<&mut crate::trace::Trace>,
    ) -> Result<Vec<bf16>> {
        let width = self.model_spec.hidden as usize;
        ensure!(
            !input.is_empty() && input.len().is_multiple_of(width),
            "Gemma final probe input extent"
        );
        let rows = input.len() / width;
        let stream = &self.device.stream;
        stream.memcpy_htod(input, &mut self.work.x.slice_mut(..input.len()))?;
        stream.memset_zeros(&mut self.work.n.slice_mut(..input.len()))?;
        self.state
            .set_sequence(stream, 0, u32::try_from(rows)?, self.workspace_rows as u32)?;
        self.qwen
            .as_ref()
            .context("head probe runtime missing")?
            .common
            .norm
            .rms_with(
                stream,
                RowDomain {
                    meta: self.state.seq_ref(stream)?,
                    row_base: 0,
                    row_capacity: rows as u32,
                },
                heads(&self.work.x, stream, 0, rows, 1, width as u32)?,
                vector(
                    self.weights
                        .norm
                        .as_ref()
                        .context("head probe norm missing")?,
                    stream,
                )?,
                &mut TensorMut(heads(&self.work.n, stream, 0, rows, 1, width as u32)?),
                RmsOptions {
                    mode: norm_mode(&self.model_spec),
                    eps: self.model_spec.rms_eps,
                },
            )?;
        self.run_operator(
            crate::backend::Operator::Head,
            0,
            crate::backend::Step {
                rows,
                input: crate::backend::Input::Ids,
                head: Head::All,
                mask: crate::backend::Mask::Causal,
            },
            &mut None,
        )?;
        trace_value(
            &mut trace.map(|trace| Target {
                trace,
                prefix: "",
                skip: 0,
            }),
            &self.device.stream,
            "norm",
            &self.work.n,
            rows,
            width,
        )?;
        let mut output = Vec::with_capacity(rows * self.model_spec.vocab as usize);
        for row in 0..rows {
            output.extend(self.gemma_all_logits(row)?);
        }
        Ok(output)
    }

    #[cfg(all(test, feature = "cuda"))]
    /// Probe rows are packed as [rows, kv_heads, head_dim].
    pub(crate) fn gemma_kv_rows(
        &self,
        layer: usize,
        rows: usize,
    ) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let layout = &self.model_spec.layers[layer];
        let geometry = layout
            .geometry
            .context("Gemma 4 attention geometry missing")?;
        let d = geometry.head_dim as usize;
        let hkv = geometry.kv_heads.unwrap_or(self.model_spec.kv_heads) as usize;
        let kv = &self.state.kv[layout.state_index as usize];
        let ring = self.state.kv_ring(layout.state_index as usize)?;
        ensure!(rows <= ring, "KV probe rows exceed the cache ring");
        let s = &self.device.stream;
        let mut k_major = Vec::with_capacity(hkv * rows * d);
        let mut v_major = Vec::with_capacity(hkv * rows * d);
        for head in 0..hkv {
            let base = head * ring * d;
            k_major.extend(s.clone_dtoh(&kv.k.slice(base..base + rows * d))?);
            v_major.extend(s.clone_dtoh(&kv.v.slice(base..base + rows * d))?);
        }
        let mut k = Vec::with_capacity(k_major.len());
        let mut v = Vec::with_capacity(v_major.len());
        for row in 0..rows {
            for head in 0..hkv {
                let base = (head * rows + row) * d;
                k.extend_from_slice(&k_major[base..base + d]);
                v.extend_from_slice(&v_major[base..base + d]);
            }
        }
        Ok((k, v))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_linear_probe(&mut self, role: &str, input: &[bf16]) -> Result<Vec<bf16>> {
        let q = self.qwen.as_ref().context("Q38 runtime missing")?;
        let s = &self.device.stream;
        let hidden = self.model_spec.hidden as usize;
        let intermediate = self.model_spec.layers[0]
            .geometry
            .context("Gemma 4 FFN geometry missing")?
            .intermediate as usize;
        let (input_width, output_width) = match role {
            crate::checkpoint::GLM_ATTN_Q_PROJ => (hidden, self.model_spec.q_width as usize),
            crate::checkpoint::GLM_ATTN_K_PROJ | crate::checkpoint::GLM_ATTN_V_PROJ => (
                hidden,
                self.model_spec.kv_heads as usize
                    * self.model_spec.layers[0]
                        .geometry
                        .context("Gemma 4 attention geometry missing")?
                        .head_dim as usize,
            ),
            crate::checkpoint::GLM_MLP_GATE_PROJ | crate::checkpoint::GLM_MLP_UP_PROJ => {
                (hidden, intermediate)
            }
            crate::checkpoint::GLM_MLP_DOWN_PROJ => (intermediate, hidden),
            _ => anyhow::bail!("unsupported Gemma linear probe role {role}"),
        };
        ensure!(
            input.len().is_multiple_of(input_width),
            "linear probe input extent"
        );
        let rows = input.len() / input_width;
        let x = s.clone_htod(input)?;
        let y = s.alloc_zeros(rows * output_width)?;
        self.blas.prepare_fixed(
            u32::try_from(rows)?,
            u32::try_from(output_width)?,
            u32::try_from(input_width)?,
        )?;
        let weight = q
            .catalog
            .linear_ref(&format!("model.language_model.layers.0.{role}"), s)?;
        self.blas.linear_typed_bound(
            ExecutionPhase::Prefill,
            weight,
            matrix(&x, s, 0, rows, input_width)?,
            &mut TensorMut(matrix(&y, s, 0, rows, output_width)?),
            0,
        )?;
        s.clone_dtoh(&y).context("Gemma device readback failed")
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_mlp_activation_probe(
        &self,
        gate: &[bf16],
        up: &[bf16],
    ) -> Result<(Vec<bf16>, Vec<bf16>)> {
        ensure!(
            !gate.is_empty() && gate.len() == up.len(),
            "Gemma MLP activation probe extent"
        );
        let q = self.qwen.as_ref().context("Q38 runtime missing")?;
        let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
        let s = &self.device.stream;
        let gate_ones: Vec<bf16> = gate
            .iter()
            .copied()
            .chain(std::iter::repeat_n(bf16::ONE, gate.len()))
            .collect();
        let gate_up: Vec<bf16> = gate.iter().chain(up).copied().collect();
        let gate_ones = s.clone_htod(&gate_ones)?;
        let gate_up = s.clone_htod(&gate_up)?;
        let mut activation = s.alloc_zeros::<bf16>(gate.len())?;
        let mut product = s.alloc_zeros::<bf16>(gate.len())?;
        let count = i32::try_from(gate.len())?;
        let act_cfg = crate::backend::cuda::ops::silu_mul_grid(
            1,
            gate.len(),
            gate_ones.device_ptr(s).0,
            activation.device_ptr(s).0,
        )?;
        let prod_cfg = crate::backend::cuda::ops::silu_mul_grid(
            1,
            gate.len(),
            gate_up.device_ptr(s).0,
            product.device_ptr(s).0,
        )?;
        unsafe {
            s.launch_builder(&ops.gated_activation)
                .arg(&gate_ones)
                .arg(&mut activation)
                .arg(&1i32)
                .arg(&count)
                .arg(&2i32)
                .launch(act_cfg)?;
            s.launch_builder(&ops.gated_activation)
                .arg(&gate_up)
                .arg(&mut product)
                .arg(&1i32)
                .arg(&count)
                .arg(&2i32)
                .launch(prod_cfg)?;
        }
        Ok((s.clone_dtoh(&activation)?, s.clone_dtoh(&product)?))
    }

    pub(super) fn qwen_per_layer_input(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let s = &self.device.stream;
        let w = &mut self.work;
        let rows = step.rows;
        let h = self.model_spec.hidden as usize;
        let width = self
            .model_spec
            .per_layer_input
            .context("PLE width missing")? as usize;
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        let next_norm = if let Some(next) = q.layers.get(i + 1) {
            next.input_norm
        } else {
            vector(
                self.weights
                    .norm
                    .as_ref()
                    .context("weighted final norm missing")?,
                s,
            )?
        };
        let layer = &mut q.layers[i];
        let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
        let ple = ops
            .ple
            .as_ref()
            .context("per-layer input bindings missing")?;
        let null = 0u64;
        unsafe {
            s.launch_builder(&ops.branch_add)
                .arg(&mut w.x)
                .arg(&w.out)
                .arg(&layer.post_ffn_norm.context("post-FFN norm missing")?.ptr)
                .arg(&null)
                .arg(&null)
                .arg(&mut w.n)
                .arg(&(h as u32))
                .arg(&self.model_spec.rms_eps)
                .launch(grid(rows, 256))?;
        }
        let ple_module =
            if self.model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                "ple_block."
            } else {
                ""
            };
        layer.linear.run(
            &self.blas,
            &format!("{ple_module}per_layer_input_gate.weight"),
            phase,
            matrix(&w.x, s, 0, linear_rows, h)?,
            &mut TensorMut(matrix(&w.gu, s, 0, linear_rows, width)?),
        )?;
        if all_layers(trace) || i == self.trace_layer {
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "ple_gate"),
                &w.gu,
                rows,
                width,
            )?;
        }
        q.common.gate.gelu_tanh_mul(
            s,
            heads(&w.gu, s, 0, rows, 1, width as u32)?,
            heads(
                &ple.inputs,
                s,
                i * linear_rows * width,
                rows,
                1,
                width as u32,
            )?,
            &mut TensorMut(heads(&w.act, s, 0, rows, 1, width as u32)?),
        )?;
        if trace.is_some() && (all_layers(trace) || i == self.trace_layer) {
            q.common.gate.gelu(
                s,
                heads(&w.gu, s, 0, rows, 1, width as u32)?,
                &mut TensorMut(heads(&w.gu, s, 0, rows, 1, width as u32)?),
                crate::backend::cuda::ops::GeluMode::Tanh,
            )?;
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "ple_act"),
                &w.gu,
                rows,
                width,
            )?;
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "ple_identity"),
                &ple.inputs,
                linear_rows * self.model_spec.layers.len(),
                width,
            )?;
        }
        if all_layers(trace) || i == self.trace_layer {
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "ple_product"),
                &w.act,
                rows,
                width,
            )?;
        }
        layer.linear.run(
            &self.blas,
            &format!("{ple_module}per_layer_projection.weight"),
            phase,
            matrix(&w.act, s, 0, linear_rows, width)?,
            &mut TensorMut(matrix(&w.out, s, 0, linear_rows, h)?),
        )?;
        unsafe {
            s.launch_builder(&ops.branch_add)
                .arg(&mut w.x)
                .arg(&w.out)
                .arg(&layer.post_ple_norm.context("post-PLE norm missing")?.ptr)
                .arg(&layer.layer_scalar.context("layer scalar missing")?.ptr)
                .arg(&next_norm.ptr)
                .arg(&mut w.n)
                .arg(&(h as u32))
                .arg(&self.model_spec.rms_eps)
                .launch(grid(rows, 256))?;
        }
        if all_layers(trace) || i == self.trace_layer {
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "per_layer_input"),
                &w.out,
                rows,
                h,
            )?;
            trace_value(trace, s, &debug_name(trace, i, "layer_out"), &w.x, rows, h)?;
        }
        Ok(())
    }

    pub(super) fn qwen_operator(
        &mut self,
        op: crate::backend::Operator,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        use crate::backend::Operator as O;
        if matches!(op, O::Head)
            && self.model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
        {
            if let Some(t) = trace.as_mut() {
                self.snapshot(
                    t.trace,
                    format!("{}.norm", t.prefix),
                    &self.work.n,
                    t.skip,
                    step.rows,
                    self.config.hidden_size,
                )?;
            }
            self.finish_embedding(step.rows, step.head != crate::backend::Head::None)?;
            if let Some(t) = trace.as_mut() {
                self.snapshot(
                    t.trace,
                    format!("{}.projected", t.prefix),
                    &self.work.gu,
                    t.skip,
                    step.rows,
                    768,
                )?;
            }
            return Ok(());
        }
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let flint = self.model_spec.architecture == crate::model_spec::Architecture::Flint;
        let gemma = matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let layer = &q.layers[i];
        let s = &self.device.stream;
        let w = &mut self.work;
        let rows = step.rows;
        let h = self.model_spec.hidden as usize;
        let f = if gemma {
            self.model_spec.layers[i]
                .geometry
                .context("Gemma 4 FFN geometry missing")?
                .intermediate as usize
        } else {
            self.model_spec.intermediate as usize
        };
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        #[cfg(feature = "cuda")]
        let quant_rows = crate::prefill::quant_linear_rows(
            &self.model_spec.linear_format,
            rows,
            linear_rows,
            self.blas.direct_quant_rows(),
            || Ok(self.blas.fp8_ops()?.channel_direct_rows()),
        )?;
        #[cfg(feature = "rocm")]
        let quant_rows = linear_rows;
        let domain = RowDomain {
            meta: self.state.seq_ref(s)?,
            row_base: 0,
            row_capacity: rows as u32,
        };
        match op {
            O::Embed => {
                q.select_positions(s, domain.meta, self.workspace_rows)?;
                let ids = if step.input == crate::backend::Input::Token {
                    &w.token
                } else {
                    &w.ids
                };
                unsafe {
                    if gemma {
                        let scale = bf16::from_f32((h as f32).sqrt()).to_f32();
                        let null = 0u64;
                        s.launch_builder(
                            &q.gemma
                                .as_ref()
                                .context("Gemma 4 operations missing")?
                                .scaled_embed,
                        )
                        .arg(self.weights.embedding())
                        .arg(ids)
                        .arg(&null)
                        .arg(&mut w.x)
                        .arg(&null)
                        .arg(&(rows as i32))
                        .arg(&(h as i32))
                        .arg(&scale)
                        .arg(self.weights.embedding())
                        .arg(&0i32)
                        .arg(&0i32)
                        .launch(flat(rows * h))?;
                    } else {
                        s.launch_builder(&self.ops.embed)
                            .arg(self.weights.embedding())
                            .arg(ids)
                            .arg(&mut w.x)
                            .arg(&(rows as i32))
                            .arg(&(h as i32))
                            .launch(flat(rows * h))?;
                    }
                }
                // Haru's two audio streams meet the token embeddings before another operator
                // reads the rows.
                #[cfg(feature = "cuda")]
                if let Some(haru) = q.haru.as_mut() {
                    let mut x = w.x.slice_mut(..rows * h);
                    haru.add_streams(
                        &self.ops.residual,
                        &mut x,
                        rows,
                        step.input == crate::backend::Input::Token,
                    )?;
                }
                if step.input == crate::backend::Input::Ids
                    && let Some(images) = &self.images
                {
                    images.splice(
                        s,
                        self.position,
                        &mut TensorMut(matrix(&w.x, s, 0, rows, h)?),
                    )?;
                }
                trace_value(trace, s, "embed", &w.x, rows, h)?;
                if gemma && let Some(width) = self.model_spec.per_layer_input {
                    let ops = q.gemma.as_mut().context("Gemma 4 operations missing")?;
                    let ple = ops
                        .ple
                        .as_mut()
                        .context("per-layer input bindings missing")?;
                    let depth = self.model_spec.layers.len();
                    let width = width as usize;
                    self.blas.linear_typed(
                        phase,
                        LinearWeightRef::Bf16(ple.projection),
                        matrix(&w.x, s, 0, linear_rows, h)?,
                        &mut TensorMut(matrix(&w.gu, s, 0, linear_rows, depth * width)?),
                    )?;
                    let identity_scale = bf16::from_f32((width as f32).sqrt()).to_f32();
                    let context_scale = bf16::from_f32(1.0 / (h as f32).sqrt()).to_f32();
                    let combine_scale = bf16::from_f32(std::f32::consts::FRAC_1_SQRT_2).to_f32();
                    let table_ptr = ple.table.as_ref().map_or(0, |table| table.ptr);
                    unsafe {
                        if self.model_spec.architecture
                            == crate::model_spec::Architecture::EmbeddingGemma2
                        {
                            s.launch_builder(&ple.combine)
                                .arg(&w.gu)
                                .arg(&ple.norm.ptr)
                                .arg(&mut ple.inputs)
                                .arg(&(linear_rows as i32))
                                .arg(&(depth as i32))
                                .arg(&(width as i32))
                                .arg(&context_scale)
                                .arg(&self.model_spec.rms_eps)
                                .launch(LaunchConfig {
                                    grid_dim: ((linear_rows * depth) as u32, 1, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })?;
                        } else {
                            s.launch_builder(&ple.combine)
                                .arg(ids)
                                .arg(&table_ptr)
                                .arg(&w.gu)
                                .arg(&ple.norm.ptr)
                                .arg(&mut ple.inputs)
                                .arg(&(linear_rows as i32))
                                .arg(&(depth as i32))
                                .arg(&(width as i32))
                                .arg(&identity_scale)
                                .arg(&context_scale)
                                .arg(&combine_scale)
                                .arg(&self.model_spec.rms_eps)
                                .launch(LaunchConfig {
                                    grid_dim: ((linear_rows * depth) as u32, 1, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })?;
                        }
                    }
                }
            }
            O::Norm => {
                if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
                    q.common.norm.rms_with(
                        s,
                        domain,
                        heads(&w.x, s, 0, rows, 1, h as u32)?,
                        layer.input_norm,
                        &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                        RmsOptions {
                            mode: RmsMode::Standard,
                            eps: self.model_spec.rms_eps,
                        },
                    )?;
                    if all_layers(trace) || i == self.trace_layer {
                        let name = debug_name(trace, i, "norm1");
                        trace_value(trace, s, &name, &w.n, rows, h)?;
                    }
                    return Ok(());
                }
                if i == 0
                    || (!q.layers[i - 1].produces_next_norm
                        && !flint
                        && ((self.model_spec.moe.is_some()
                            && !self.qwen_device_prefix
                            && step.input == crate::backend::Input::Ids)
                            || !self
                                .hidden_capture
                                .as_ref()
                                .is_some_and(|capture| capture.layer_slots[i - 1].is_some())))
                {
                    q.common.norm.rms_with(
                        s,
                        domain,
                        heads(&w.x, s, 0, rows, 1, h as u32)?,
                        layer.input_norm,
                        &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                        RmsOptions {
                            mode: norm_mode(&self.model_spec),
                            eps: self.model_spec.rms_eps,
                        },
                    )?;
                }
                if all_layers(trace) || i == self.trace_layer {
                    let name = debug_name(trace, i, "norm1");
                    trace_value(trace, s, &name, &w.n, rows, h)?;
                }
            }
            O::PostNorm | O::NextNorm => {
                if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
                    if matches!(op, O::PostNorm) {
                        q.common.norm.rms_with(
                            s,
                            domain,
                            heads(&w.x, s, 0, rows, 1, h as u32)?,
                            layer.post_norm,
                            &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                            RmsOptions {
                                mode: RmsMode::Standard,
                                eps: self.model_spec.rms_eps,
                            },
                        )?;
                        if all_layers(trace) || i == self.trace_layer {
                            let name = debug_name(trace, i, "norm2");
                            trace_value(trace, s, &name, &w.n, rows, h)?;
                        }
                    }
                    return Ok(());
                }
                if gemma && matches!(op, O::NextNorm) {
                    if self.model_spec.per_layer_input.is_none() {
                        let next_norm = if let Some(next) = q.layers.get(i + 1) {
                            next.input_norm
                        } else {
                            vector(self.weights.norm.as_ref().context("final norm missing")?, s)?
                        };
                        let layer = &q.layers[i];
                        let ops = q.gemma.as_ref().context("Gemma operations missing")?;
                        unsafe {
                            s.launch_builder(&ops.branch_add)
                                .arg(&mut w.x)
                                .arg(&w.out)
                                .arg(&layer.post_ffn_norm.context("post-FFN norm missing")?.ptr)
                                .arg(&layer.layer_scalar.context("layer scalar missing")?.ptr)
                                .arg(&next_norm.ptr)
                                .arg(&mut w.n)
                                .arg(&(h as u32))
                                .arg(&self.model_spec.rms_eps)
                                .launch(grid(rows, 256))?;
                        }
                    }
                    if trace.is_some() {
                        let name = if all_layers(trace) {
                            i.to_string()
                        } else {
                            format!("layer.{i}")
                        };
                        trace_value(trace, s, &name, &w.x, rows, h)?;
                    }
                    return Ok(());
                }
                if matches!(op, O::PostNorm) {
                    if gemma {
                        let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
                        let null = 0u64;
                        unsafe {
                            s.launch_builder(&ops.branch_add)
                                .arg(&mut w.x)
                                .arg(&w.out)
                                .arg(&layer.post_norm.ptr)
                                .arg(&null)
                                .arg(&layer.pre_ffn_norm.context("pre-FFN norm missing")?.ptr)
                                .arg(&mut w.n)
                                .arg(&(h as u32))
                                .arg(&self.model_spec.rms_eps)
                                .launch(grid(rows, 256))?;
                        }
                    } else {
                        let mode = norm_mode(&self.model_spec);
                        if matches!(mode, RmsMode::Standard) {
                            self.ops.rms_add_fp32_with(
                                s,
                                domain,
                                ResidualRmsInput {
                                    x: &mut TensorMut(heads(&w.x, s, 0, rows, 1, h as u32)?),
                                    residual: heads(&w.out, s, 0, rows, 1, h as u32)?,
                                    weight: layer.post_norm,
                                },
                                &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                                self.model_spec.rms_eps,
                            )?;
                        } else {
                            q.common.norm.rms_add_with(
                                s,
                                domain,
                                ResidualRmsInput {
                                    x: &mut TensorMut(heads(&w.x, s, 0, rows, 1, h as u32)?),
                                    residual: heads(&w.out, s, 0, rows, 1, h as u32)?,
                                    weight: layer.post_norm,
                                },
                                &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                                RmsOptions {
                                    mode,
                                    eps: self.model_spec.rms_eps,
                                },
                            )?;
                        }
                    }
                    if trace.is_some() && (all_layers(trace) || i == self.trace_layer) {
                        let name = debug_name(trace, i, "post_attention");
                        trace_value(trace, s, &name, &w.x, rows, h)?;
                        let name = debug_name(trace, i, "norm2");
                        trace_value(trace, s, &name, &w.n, rows, h)?;
                    }
                } else {
                    let fused_moe_residual = matches!(layer.ffn, BoundFfn::Moe { .. })
                        && matches!(norm_mode(&self.model_spec), RmsMode::ZeroCentered);
                    if let Some(capture) = &mut self.hidden_capture
                        && let Some(slot) = capture.layer_slots[i]
                    {
                        let weight = if let Some(next) = q.layers.get(i + 1) {
                            next.input_norm
                        } else {
                            vector(
                                self.weights
                                    .norm
                                    .as_ref()
                                    .context("weighted final norm missing")?,
                                s,
                            )?
                        };
                        if fused_moe_residual {
                            q.common.norm.rms_with(
                                s,
                                domain,
                                heads(&w.x, s, 0, rows, 1, h as u32)?,
                                weight,
                                &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                                RmsOptions {
                                    mode: norm_mode(&self.model_spec),
                                    eps: self.model_spec.rms_eps,
                                },
                            )?;
                            let rect = copy::Rect {
                                rows,
                                width: h,
                                src_pitch: h,
                                src_col: 0,
                                dst_pitch: capture.width,
                                dst_col: slot as usize * h,
                            };
                            copy::columns(s, &w.x, &mut capture.values.slice_mut(..), rect)?;
                        } else {
                            self.ops.add_rmsnorm_capture(
                                s,
                                Some(domain),
                                ResidualRmsCapture {
                                    input: ResidualRmsInput {
                                        x: &mut TensorMut(heads(&w.x, s, 0, rows, 1, h as u32)?),
                                        residual: heads(&w.out, s, 0, rows, 1, h as u32)?,
                                        weight,
                                    },
                                    capture: &mut TensorMut(view(
                                        &capture.values,
                                        s,
                                        0,
                                        [rows as u32, capture.taps as u32, h as u32],
                                        [capture.width as u64, h as u64, 1],
                                    )?),
                                    slot,
                                },
                                &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                                RmsOptions {
                                    mode: norm_mode(&self.model_spec),
                                    eps: self.model_spec.rms_eps,
                                },
                            )?;
                        }
                    } else {
                        if !fused_moe_residual {
                            if matches!(norm_mode(&self.model_spec), RmsMode::Standard) {
                                let weight = if let Some(next) = q.layers.get(i + 1) {
                                    next.input_norm
                                } else {
                                    vector(
                                        self.weights
                                            .norm
                                            .as_ref()
                                            .context("weighted final norm missing")?,
                                        s,
                                    )?
                                };
                                self.ops.rms_add_fp32_with(
                                    s,
                                    domain,
                                    ResidualRmsInput {
                                        x: &mut TensorMut(heads(&w.x, s, 0, rows, 1, h as u32)?),
                                        residual: heads(&w.out, s, 0, rows, 1, h as u32)?,
                                        weight,
                                    },
                                    &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                                    self.model_spec.rms_eps,
                                )?;
                            } else {
                                unsafe {
                                    s.launch_builder(&self.ops.residual)
                                        .arg(&mut w.x)
                                        .arg(&w.out)
                                        .arg(&((rows * h) as i32))
                                        .launch(flat(rows * h))?;
                                }
                            }
                        }
                    }
                    if trace.is_some() {
                        let name = if all_layers(trace) {
                            i.to_string()
                        } else {
                            format!("layer.{i}")
                        };
                        trace_value(trace, s, &name, &w.x, rows, h)?;
                    }
                }
            }
            O::GateUp => {
                if gemma {
                    layer.linear.run(
                        &self.blas,
                        crate::checkpoint::GLM_MLP_GATE_UP_PROJ,
                        phase,
                        matrix(&w.n, s, 0, linear_rows, h)?,
                        &mut TensorMut(matrix(&w.gu, s, 0, linear_rows, 2 * f)?),
                    )?;
                } else {
                    for (role, offset) in [
                        (crate::checkpoint::GLM_MLP_GATE_PROJ, 0),
                        (crate::checkpoint::GLM_MLP_UP_PROJ, self.workspace_rows * f),
                    ] {
                        layer.linear.run(
                            &self.blas,
                            role,
                            phase,
                            matrix(&w.n, s, 0, quant_rows, h)?,
                            &mut TensorMut(matrix(&w.gu, s, offset, quant_rows, f)?),
                        )?;
                    }
                }
                if gemma && (all_layers(trace) || i == self.trace_layer) {
                    let gate_name = debug_name(trace, i, "mlp_gate");
                    let up_name = debug_name(trace, i, "mlp_up");
                    if let Some(target) = trace.as_mut() {
                        ensure!(target.skip < rows, "trace selection is empty");
                        let values =
                            s.clone_dtoh(&w.gu.slice(target.skip * 2 * f..rows * 2 * f))?;
                        let mut gate = Vec::with_capacity((rows - target.skip) * f);
                        let mut up = Vec::with_capacity((rows - target.skip) * f);
                        for row in values.chunks_exact(2 * f) {
                            gate.extend(row[..f].iter().copied().map(bf16::to_f32));
                            up.extend(row[f..].iter().copied().map(bf16::to_f32));
                        }
                        target.trace.add(
                            format!("{}.{gate_name}", target.prefix),
                            vec![1, rows - target.skip, f],
                            gate,
                        )?;
                        target.trace.add(
                            format!("{}.{up_name}", target.prefix),
                            vec![1, rows - target.skip, f],
                            up,
                        )?;
                    }
                }
            }
            O::Activate => {
                if gemma {
                    let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
                    let cfg = crate::backend::cuda::ops::silu_mul_grid(
                        rows,
                        f,
                        w.gu.device_ptr(s).0,
                        w.act.device_ptr(s).0,
                    )?;
                    unsafe {
                        s.launch_builder(&ops.gated_activation)
                            .arg(&w.gu)
                            .arg(&mut w.act)
                            .arg(&(rows as i32))
                            .arg(&(f as i32))
                            .arg(&2i32)
                            .launch(cfg)?;
                    }
                } else {
                    let gate = heads(&w.gu, s, 0, rows, 1, f as u32)?;
                    let up = heads(&w.gu, s, self.workspace_rows * f, rows, 1, f as u32)?;
                    let mut activated = TensorMut(heads(&w.act, s, 0, rows, 1, f as u32)?);
                    q.common.gate.swiglu(s, domain, gate, up, &mut activated)?;
                }
                #[cfg(test)]
                if trace.is_some() && gemma && (all_layers(trace) || i == self.trace_layer) {
                    let ops = q.gemma.as_mut().context("Gemma 4 operations missing")?;
                    ensure!(
                        ops.mlp_activation.len() >= rows * f,
                        "Gemma MLP diagnostic workspace exceeds setup extent"
                    );
                    let mut gate_ones = s.clone_dtoh(&w.gu.slice(..rows * 2 * f))?;
                    for row in gate_ones.chunks_exact_mut(2 * f) {
                        row[f..].fill(bf16::ONE);
                    }
                    let gate_ones = s.clone_htod(&gate_ones)?;
                    let cfg = crate::backend::cuda::ops::silu_mul_grid(
                        rows,
                        f,
                        gate_ones.device_ptr(s).0,
                        ops.mlp_activation.device_ptr(s).0,
                    )?;
                    let activation = &mut ops.mlp_activation;
                    unsafe {
                        s.launch_builder(&ops.gated_activation)
                            .arg(&gate_ones)
                            .arg(&mut *activation)
                            .arg(&(rows as i32))
                            .arg(&(f as i32))
                            .arg(&2i32)
                            .launch(cfg)?;
                    }
                    trace_value(
                        trace,
                        s,
                        &debug_name(trace, i, "mlp_activation"),
                        activation,
                        rows,
                        f,
                    )?;
                }
                if gemma && (all_layers(trace) || i == self.trace_layer) {
                    trace_value(
                        trace,
                        s,
                        &debug_name(trace, i, "mlp_product"),
                        &w.act,
                        rows,
                        f,
                    )?;
                }
            }
            O::Down => {
                layer.linear.run(
                    &self.blas,
                    crate::checkpoint::GLM_MLP_DOWN_PROJ,
                    phase,
                    matrix(&w.act, s, 0, quant_rows, f)?,
                    &mut TensorMut(matrix(&w.out, s, 0, quant_rows, h)?),
                )?;
                if let Some(target) = trace
                    .as_mut()
                    .filter(|target| target.trace.all_layers || i == self.trace_layer)
                {
                    let name = if target.trace.all_layers {
                        format!("{i}.ffn")
                    } else {
                        "ffn".to_owned()
                    };
                    trace_value(trace, s, &name, &w.out, rows, h)?;
                }
            }
            O::Head => {
                if step.head == Head::None {
                    return Ok(());
                }
                if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
                    self.hc
                        .as_mut()
                        .context("GLM-5.3 mHC runtime is not bound")?
                        .collapse_final(s, rows, &mut w.x)?;
                }
                if !q.layers[self.model_spec.layers.len() - 1].produces_next_norm
                    && !flint
                    && ((self.model_spec.moe.is_some()
                        && !self.qwen_device_prefix
                        && step.input == crate::backend::Input::Ids)
                        || !self.hidden_capture.as_ref().is_some_and(|capture| {
                            capture.layer_slots[self.model_spec.layers.len() - 1].is_some()
                        }))
                {
                    q.common.norm.rms_with(
                        s,
                        domain,
                        heads(&w.x, s, 0, rows, 1, h as u32)?,
                        vector(
                            self.weights
                                .norm
                                .as_ref()
                                .context("weighted final norm missing")?,
                            s,
                        )?,
                        &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                        RmsOptions {
                            mode: norm_mode(&self.model_spec),
                            eps: self.model_spec.rms_eps,
                        },
                    )?;
                }
                trace_value(trace, s, "norm", &w.n, rows, h)?;
                #[cfg(feature = "cuda")]
                if let Some(haru) = q.haru.as_mut() {
                    haru.take_norm_row(&w.n.slice((rows - 1) * h..rows * h))?;
                }
                if step.head == Head::All {
                    if gemma {
                        #[cfg(test)]
                        {
                            let ops = q.gemma.as_mut().context("Gemma 4 operations missing")?;
                            let vocab = self.model_spec.vocab as usize;
                            self.blas.linear_typed(
                                phase,
                                LinearWeightRef::Bf16(matrix(&self.weights.head, s, 0, vocab, h)?),
                                matrix(&w.n, s, 0, linear_rows, h)?,
                                &mut TensorMut(matrix(&ops.logits, s, 0, linear_rows, vocab)?),
                            )?;
                            trace_value(trace, s, "head_raw", &ops.logits, linear_rows, vocab)?;
                            unsafe {
                                s.launch_builder(&ops.softcap)
                                    .arg(&mut ops.logits)
                                    .arg(&((linear_rows * vocab) as i64))
                                    .arg(
                                        &self
                                            .model_spec
                                            .logit_softcap
                                            .context("softcap missing")?,
                                    )
                                    .launch(flat(linear_rows * vocab))?;
                            }
                            return Ok(());
                        }
                        #[cfg(not(test))]
                        anyhow::bail!("Gemma 4 all-row head is only bound in model gates");
                    }
                    let spec = self
                        .spec
                        .as_mut()
                        .context("MoE all-row head requires draft state")?;
                    ensure!(
                        self.model_spec.moe.is_some() && (1..=spec.max_verify_rows).contains(&rows),
                        "all-row head rows={rows} outside the loaded MoE verification extent"
                    );
                    self.blas.linear_typed(
                        phase,
                        LinearWeightRef::Bf16(matrix(
                            &self.weights.head,
                            s,
                            0,
                            self.model_spec.vocab as usize,
                            h,
                        )?),
                        matrix(&w.n, s, 0, rows, h)?,
                        &mut TensorMut(matrix(
                            &spec.logits,
                            s,
                            0,
                            rows,
                            self.model_spec.vocab as usize,
                        )?),
                    )?;
                    // SAFETY: the bound logits and predictions cover every complete vocabulary row.
                    unsafe {
                        s.launch_builder(&self.ops.argmax_rows)
                            .arg(&spec.logits)
                            .arg(&mut spec.predictions)
                            .arg(&(self.model_spec.vocab as i32))
                            .arg(&spec.row_counts.slice(rows - 1..rows))
                            .launch(grid(rows, 1024))?;
                    }
                    spec.active_rows = rows;
                    return Ok(());
                }
                if flint {
                    let logits = self
                        .logits_f32
                        .as_mut()
                        .context("Flint FP32 logits are not bound")?;
                    let input = &w.n.slice((rows - 1) * h..rows * h);
                    self.ops.lm_head_f32(s, input, &self.weights.head, logits)?;
                    self.ops.argmax_f32(s, logits, &mut w.token)?;
                    if let Some(t) = trace.as_mut() {
                        let values = s.clone_dtoh(logits)?;
                        t.trace.add(
                            format!("{}.logits", t.prefix),
                            vec![1, 1, self.model_spec.vocab as usize],
                            values,
                        )?;
                    }
                    return Ok(());
                }
                let head = match q.head {
                    Some(head) => head,
                    None => LinearWeightRef::Bf16(matrix(
                        &self.weights.head,
                        s,
                        0,
                        self.model_spec.vocab as usize,
                        h,
                    )?),
                };
                self.blas.linear_typed(
                    phase,
                    head,
                    matrix(&w.n, s, (rows - 1) * h, 1, h)?,
                    &mut TensorMut(matrix(&w.logits, s, 0, 1, self.model_spec.vocab as usize)?),
                )?;
                #[cfg(test)]
                if let Some(calls) = &q.glm_calls {
                    calls.borrow_mut()[0][9] += 1;
                }
                if gemma {
                    let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
                    unsafe {
                        s.launch_builder(&ops.softcap_argmax)
                            .arg(&w.logits)
                            .arg(&mut w.token)
                            .arg(&(self.model_spec.vocab as i32))
                            .arg(&self.model_spec.logit_softcap.context("softcap missing")?)
                            .launch(grid(1, 1024))?;
                    }
                } else {
                    unsafe {
                        s.launch_builder(&self.ops.argmax)
                            .arg(&w.logits)
                            .arg(&mut w.token)
                            .arg(&(self.model_spec.vocab as i32))
                            .launch(grid(1, 1024))?;
                    }
                }
                if let Some(t) = trace.as_mut() {
                    let values = self.read_decode_logits_f32()?;
                    t.trace.add(
                        format!("{}.logits", t.prefix),
                        vec![1, 1, self.model_spec.vocab as usize],
                        values,
                    )?;
                }
            }
            _ => anyhow::bail!("operator {op:?} is not a Q38 common stage"),
        }
        Ok(())
    }

    pub(super) fn read_cached_logits(
        stream: &Arc<CudaStream>,
        words: &crate::backend::gpu::CudaView<'_, bf16>,
        arch: &crate::backend::setup::DeviceArchitecture,
        softcap: Option<(&CudaFunction, f32)>,
    ) -> Result<Vec<f32>> {
        let words = if let Some((kernel, cap)) = softcap {
            let mut staged = stream.clone_dtod(words)?;
            let count = words.len();
            unsafe {
                stream
                    .launch_builder(kernel)
                    .arg(&mut staged)
                    .arg(&(count as i64))
                    .arg(&cap)
                    .launch(flat(count))?;
            }
            stream.clone_dtoh(&staged)?
        } else {
            stream.clone_dtoh(words)?
        };
        Ok(if arch.fp16_stored_half() {
            words
                .into_iter()
                .map(|word| half::f16::from_bits(word.to_bits()).to_f32())
                .collect()
        } else {
            words.into_iter().map(bf16::to_f32).collect()
        })
    }

    pub(super) fn read_decode_logits_f32(&self) -> Result<Vec<f32>> {
        let softcap = if let Some(ops) = self.qwen.as_ref().and_then(|q| q.gemma.as_ref()) {
            Some((
                &ops.softcap,
                self.model_spec.logit_softcap.context("softcap missing")?,
            ))
        } else {
            None
        };
        Self::read_cached_logits(
            &self.device.stream,
            &self.work.logits.slice(..self.model_spec.vocab as usize),
            &self.device.info.arch,
            softcap,
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_raw_and_softcapped_work_logits(&self) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let s = &self.device.stream;
        let vocab = self.model_spec.vocab as usize;
        let raw = s.clone_dtoh(&self.work.logits.slice(..vocab))?;
        let ops = self
            .qwen
            .as_ref()
            .and_then(|q| q.gemma.as_ref())
            .context("Gemma 4 operations missing")?;
        let cap = self.model_spec.logit_softcap.context("softcap missing")?;
        let mut staged = s.clone_htod(&raw)?;
        unsafe {
            s.launch_builder(&ops.softcap)
                .arg(&mut staged)
                .arg(&(vocab as i64))
                .arg(&cap)
                .launch(flat(vocab))?;
        }
        Ok((raw, s.clone_dtoh(&staged)?))
    }
}

#[cfg(feature = "cuda")]
impl Engine {
    /// Binds the joint schema head plan for one scored-record fixture.
    pub fn joint_plan(
        &self,
        fixture: &crate::backend::cuda::joint_schema::JointFixture,
    ) -> Result<crate::backend::cuda::joint_schema::JointPlan> {
        ensure!(
            self.qwen.as_ref().is_some_and(|q| q.joint.is_some()),
            "joint head weights not loaded"
        );
        let gather_rows: usize = fixture
            .questions
            .iter()
            .flat_map(|q| q.option_spans.iter())
            .map(|s| (s[1] - s[0]) as usize)
            .sum();
        crate::backend::cuda::joint_schema::JointPlan::bind(
            &self.device.stream,
            fixture.ids.len(),
            fixture.questions.len(),
            fixture.total_options(),
            gather_rows,
        )
    }

    /// One complete prefill of the fixture ids, capturing the post-backbone
    /// hidden rows (the hidden_norm input) into the plan.
    pub fn joint_capture(
        &mut self,
        plan: &mut crate::backend::cuda::joint_schema::JointPlan,
        fixture: &crate::backend::cuda::joint_schema::JointFixture,
    ) -> Result<()> {
        let hidden = self.model_spec.hidden as usize;
        let ids = &fixture.ids;
        ensure!(
            plan.hidden_src.len() == ids.len() * hidden,
            "joint capture extent: plan={} ids={} hidden={hidden}",
            plan.hidden_src.len(),
            ids.len()
        );
        let mut offset = 0usize;
        let dst = &mut plan.hidden_src;
        self.prefill_chunks(ids, None, ids.len(), |engine, chunk| {
            let rows = chunk.len();
            let stream = &engine.device.stream;
            // The Head stage returns early on non-final chunks, so only the
            // final chunk's rows carry the backbone final norm in work.n.
            // Norm every chunk's work.x rows with the final norm directly.
            let runtime = engine.qwen.as_ref().context("qwen runtime missing")?;
            let norm = engine
                .weights
                .norm
                .as_ref()
                .context("weighted final norm missing")?;
            let domain = RowDomain {
                meta: engine.state.seq_ref(stream)?,
                row_base: 0,
                row_capacity: rows as u32,
            };
            let x = heads(&engine.work.x, stream, 0, rows, 1, hidden as u32)?;
            let weight = vector(norm, stream)?;
            let (ptr, _dst_ptr) = dst.device_ptr(stream);
            let y = unsafe {
                crate::backend::cuda::contracts::Tensor::new(
                    ptr + (offset * 2) as u64,
                    [rows as u32, 1, hidden as u32],
                    [hidden as u64, hidden as u64, 1],
                    (rows * hidden * 2) as u64,
                )?
            };
            runtime.common.norm.rms_with(
                stream,
                domain,
                x,
                weight,
                &mut crate::backend::cuda::contracts::TensorMut(y),
                crate::backend::cuda::ops::RmsOptions {
                    mode: norm_mode(&engine.model_spec),
                    eps: engine.model_spec.rms_eps,
                },
            )?;
            offset += rows * hidden;
            Ok(())
        })?;
        Ok(())
    }

    /// The captured post-backbone hidden rows (multi-chunk test reads them).
    #[cfg(test)]
    pub fn joint_hidden_rows(
        &self,
        plan: &crate::backend::cuda::joint_schema::JointPlan,
    ) -> Result<Vec<bf16>> {
        Ok(self.device.stream.clone_dtoh(&plan.hidden_src)?)
    }

    /// Forces the prefill chunk size (test hook for multi-chunk capture).
    #[cfg(test)]
    pub fn force_prefill_chunk(&mut self, chunk: usize) -> Result<()> {
        ensure!(
            chunk > 0 && chunk <= self.workspace_rows,
            "forced prefill chunk {chunk} outside the bound workspace rows"
        );
        self.chunk = chunk;
        Ok(())
    }

    /// The staged joint head forward from the captured hidden rows.
    pub fn joint_forward(
        &self,
        plan: &mut crate::backend::cuda::joint_schema::JointPlan,
        fixture: &crate::backend::cuda::joint_schema::JointFixture,
    ) -> Result<crate::backend::cuda::joint_schema::JointStages> {
        let q = self.qwen.as_ref().context("qwen runtime missing")?;
        let weights = q.joint.as_ref().context("joint head weights not loaded")?;
        let ops = crate::backend::cuda::joint_schema::JointOps::new(&self.device.ctx)?;
        let run = crate::backend::cuda::joint_schema::JointRun::new(
            &self.device.stream,
            &self.blas,
            &q.common,
            &ops,
            weights,
        );
        run.forward(
            plan,
            fixture,
            &self.weights.head,
            self.model_spec.vocab as usize,
        )
    }

    /// The hidden_norm stage on caller rows (forced common-input cell).
    pub fn joint_hidden_norm(
        &self,
        plan: &mut crate::backend::cuda::joint_schema::JointPlan,
        rows: &[bf16],
    ) -> Result<Vec<f32>> {
        let q = self.qwen.as_ref().context("qwen runtime missing")?;
        let weights = q.joint.as_ref().context("joint head weights not loaded")?;
        let ops = crate::backend::cuda::joint_schema::JointOps::new(&self.device.ctx)?;
        let run = crate::backend::cuda::joint_schema::JointRun::new(
            &self.device.stream,
            &self.blas,
            &q.common,
            &ops,
            weights,
        );
        run.hidden_norm(plan, rows)
    }

    /// The routing pair on caller rows (forced common-input cell).
    pub fn joint_forced_routing(
        &self,
        plan: &mut crate::backend::cuda::joint_schema::JointPlan,
        queries: &[bf16],
        memory: &[bf16],
    ) -> Result<[Vec<f32>; 2]> {
        let q = self.qwen.as_ref().context("qwen runtime missing")?;
        let weights = q.joint.as_ref().context("joint head weights not loaded")?;
        let ops = crate::backend::cuda::joint_schema::JointOps::new(&self.device.ctx)?;
        let run = crate::backend::cuda::joint_schema::JointRun::new(
            &self.device.stream,
            &self.blas,
            &q.common,
            &ops,
            weights,
        );
        run.forced_routing(plan, queries, memory)
    }

    /// One decoder layer on caller rows (forced common-input cell).
    pub fn joint_forced_decoder(
        &self,
        plan: &mut crate::backend::cuda::joint_schema::JointPlan,
        layer: usize,
        fields: &[bf16],
        memory: &[bf16],
    ) -> Result<Vec<f32>> {
        let q = self.qwen.as_ref().context("qwen runtime missing")?;
        let weights = q.joint.as_ref().context("joint head weights not loaded")?;
        let ops = crate::backend::cuda::joint_schema::JointOps::new(&self.device.ctx)?;
        let run = crate::backend::cuda::joint_schema::JointRun::new(
            &self.device.stream,
            &self.blas,
            &q.common,
            &ops,
            weights,
        );
        run.forced_decoder(plan, layer, fields, memory)
    }

    /// The scoring epilogue on caller rows (forced common-input cell).
    pub fn joint_forced_logits(
        &self,
        plan: &mut crate::backend::cuda::joint_schema::JointPlan,
        fixture: &crate::backend::cuda::joint_schema::JointFixture,
        rows: crate::backend::cuda::joint_schema::ForcedLogits<'_>,
    ) -> Result<Vec<Vec<f32>>> {
        let q = self.qwen.as_ref().context("qwen runtime missing")?;
        let weights = q.joint.as_ref().context("joint head weights not loaded")?;
        let ops = crate::backend::cuda::joint_schema::JointOps::new(&self.device.ctx)?;
        let run = crate::backend::cuda::joint_schema::JointRun::new(
            &self.device.stream,
            &self.blas,
            &q.common,
            &ops,
            weights,
        );
        run.forced_logits(plan, fixture, rows)
    }

    /// The joint weights for test plants.
    #[cfg(test)]
    pub fn joint_plant_handles(
        &mut self,
    ) -> Result<&mut crate::backend::cuda::joint_schema::JointWeights> {
        let q = self.qwen.as_mut().context("qwen runtime missing")?;
        q.joint.as_mut().context("joint head weights not loaded")
    }

    /// The backbone final norm rows (test plants).
    #[cfg(test)]
    pub fn joint_backbone_norm_rows(&self) -> Result<Vec<bf16>> {
        let norm = self
            .weights
            .norm
            .as_ref()
            .context("backbone final norm missing")?;
        Ok(self.device.stream.clone_dtoh(norm)?)
    }

    /// Uploads BF16 rows as one owned device tensor (test plants).
    #[cfg(test)]
    pub fn joint_upload_bf16(&self, host: &[bf16]) -> Result<std::sync::Arc<CudaSlice<bf16>>> {
        let stream = &self.device.stream;
        let mut dev = stream.alloc_zeros::<bf16>(host.len())?;
        stream.memcpy_htod(host, &mut dev)?;
        Ok(std::sync::Arc::new(dev))
    }
}

/// Rewrites rows holding FP16 bits as the BF16 values those FP16 bits encode.
#[cfg(feature = "cuda")]
pub(super) fn stored_half_rows_as_bf16(rows: &mut [bf16]) {
    for value in rows.iter_mut() {
        *value = bf16::from_f32(half::f16::from_bits(value.to_bits()).to_f32());
    }
}

#[cfg(all(test, feature = "cuda"))]
#[path = "engine_glm_tests.rs"]
mod composition_tests;

#[cfg(test)]
mod tests {
    use super::default_chunk;

    #[test]
    #[cfg(feature = "cuda")]
    #[ignore = "requires CUDA and the compute_75 softcap PTX fixture"]
    fn qwen_gemma_cached_logits_physical_gpu() -> Result<()> {
        use crate::backend::setup::DeviceArchitecture;
        let device = crate::backend::cuda::Device::new(0)?;
        let stream = &device.stream;
        let cap = 30.0f32;
        let values = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.0009766,
            0.125,
            3.5,
            30.0,
            -65504.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for sm in [75, 89] {
            if sm >= 80 && device.info.arch.fp16_stored_half() {
                continue;
            }
            let arch = DeviceArchitecture::Cuda(sm);
            let half = arch.fp16_stored_half();
            let encode = |x| {
                if half {
                    half::f16::from_f32(x).to_bits()
                } else {
                    bf16::from_f32(x).to_bits()
                }
            };
            let decode = |u| {
                if half {
                    half::f16::from_bits(u).to_f32()
                } else {
                    bf16::from_bits(u).to_f32()
                }
            };
            let round = |x| decode(encode(x));
            let words = values.map(|x| bf16::from_bits(encode(x)));
            let cache = stream.clone_htod(&words)?;
            let module =
                if half && !device.info.arch.fp16_stored_half() {
                    let path = std::env::var_os("FF_SM75_ACT_PTX")
                        .context("compute_75 act PTX fixture missing")?;
                    device.ctx.load_module(cudarc::nvrtc::Ptx::from_file(
                        std::path::PathBuf::from(path),
                    ))?
                } else {
                    crate::backend::cuda::cubin::module(&device.ctx, "act")?
                };
            let kernel = module.load_function("softcap")?;
            let raw = Engine::read_cached_logits(stream, &cache.slice(..), &arch, None)?;
            let capped =
                Engine::read_cached_logits(stream, &cache.slice(..), &arch, Some((&kernel, cap)))?;
            for ((&x, y), z) in values.iter().zip(raw).zip(capped) {
                assert_eq!(y.to_bits(), round(x).to_bits());
                let expected = round(round(round(round(x) / cap).tanh()) * cap);
                assert_eq!(z.to_bits(), expected.to_bits());
            }
            assert_eq!(
                stream
                    .clone_dtoh(&cache)?
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                words.map(bf16::to_bits)
            );
            if half {
                assert_eq!(words[2].to_bits(), 0x3c00);
                assert_eq!(words[9].to_bits(), 0x7c00);
                assert_ne!(words[2].to_f32(), 1.0);
                assert!(words[9].is_finite());
            }
            println!(
                "PASS physical logit reads sm_{sm}: regular, staged softcap, nonfinite and unchanged cache words"
            );
        }
        Ok(())
    }

    /// A 4-layer synthetic block-FP8 Q38 checkpoint (16 query and 2 KV heads, 16 key and 32 value GDN heads) prefilled layer-major with a
    /// 300-token prompt in 128-row chunks, once resident and once with a dense budget of three layers: the streamed
    /// prefill begins and ends every layer once, and its first token and logits equal the resident run's bits.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
    fn streamed_block_fp8_layer_major_prefill_ends_every_layer_gpu() -> anyhow::Result<()> {
        use super::super::{Engine, SetupMode};
        use crate::backend::cuda::weights::{
            DENSE_BUDGET, synthetic_block_fp8_q38, write_synthetic_q38,
        };
        use crate::backend::{Settings, SpecBudget, TreeBuilder};
        use crate::checkpoint::{LoadPolicy, MappedCheckpoint};
        use anyhow::{Context, ensure};
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let (root, spec, expected, data) = synthetic_block_fp8_q38((16, 2), (16, 32))?;
        let scratch =
            std::env::temp_dir().join(format!("ff-block-fp8-prefill-{}", std::process::id()));
        ensure!(!scratch.exists(), "{} exists", scratch.display());
        let result = (|| -> anyhow::Result<()> {
            let (dir, runtime) = (scratch.join("model"), scratch.join("runtime"));
            write_synthetic_q38(&dir, &root, &expected, &data)?;
            std::fs::create_dir_all(&runtime)?;
            let manifest = MappedCheckpoint::open(&dir)?.manifest(&spec, LoadPolicy::TextOnly)?;
            let mut layers = vec![0usize; spec.layers.len()];
            for entry in manifest.entries.values() {
                if entry.load
                    && entry.is_linear_projection()
                    && let Some(layer) = entry.layer
                {
                    layers[layer as usize] += entry.bytes;
                }
            }
            let largest = *layers.iter().max().context("no layers")?;
            let settings = Settings {
                tree_builder: TreeBuilder::Waves,
                spec_budget: SpecBudget::Chain,
                spec_graph: false,
                draft_model: None,
                runtime_dir: Some(runtime.clone()),
                prefix_cache: false,
                kv_format: crate::kv::KvFormat::Bf16,
                device_budget_gib: None,
            };
            let ids: Vec<u32> = (0..300u32).map(|i| 10 + (i * 7919) % 1000).collect();
            // `(first token, logits, streamed layers, begins and ends during the prefill)`.
            let run = |mode: SetupMode, budget: Option<usize>| {
                DENSE_BUDGET.with(|replaced| replaced.set(budget));
                let loaded = Engine::load_kind_for(&dir, 0, 512, Some(128), settings.clone(), mode);
                DENSE_BUDGET.with(|replaced| replaced.set(None));
                let mut engine = loaded?;
                let q = engine.qwen.as_ref().context("Q38 runtime missing")?;
                ensure!(
                    q.prompt.is_some(),
                    "RUNNER_FAIL layer-major prefill is not planned"
                );
                let counts = |engine: &Engine| {
                    engine
                        .qwen
                        .as_ref()
                        .and_then(|q| q.catalog.dense.as_ref())
                        .map_or((0, 0, 0), |d| {
                            (d.plan.slots.iter().flatten().count(), d.begins, d.ends)
                        })
                };
                let (streamed, begins, ends) = counts(&engine);
                let token = engine.prefill(&ids, None)?;
                let logits = engine.decode_logits()?;
                let (_, begins_after, ends_after) = counts(&engine);
                ensure!(
                    logits.iter().all(|v| v.is_finite()),
                    "RUNNER_FAIL nonfinite logits"
                );
                anyhow::Ok((
                    token,
                    logits,
                    streamed,
                    begins_after - begins,
                    ends_after - ends,
                ))
            };
            // Calibration for both placements; a Prepare engine is not Ready to run.
            for budget in [None, Some(3 * largest)] {
                DENSE_BUDGET.with(|replaced| replaced.set(budget));
                let prepared = Engine::load_kind_for(
                    &dir,
                    0,
                    512,
                    Some(128),
                    settings.clone(),
                    SetupMode::Prepare,
                );
                DENSE_BUDGET.with(|replaced| replaced.set(None));
                drop(prepared?);
            }
            let (token, logits, resident_streamed, ..) = run(SetupMode::Ready, None)?;
            ensure!(
                resident_streamed == 0,
                "RUNNER_FAIL the resident run streams"
            );
            let (streamed_token, streamed_logits, streamed, begins, ends) =
                run(SetupMode::Ready, Some(3 * largest))?;
            ensure!(
                streamed > 0,
                "RUNNER_FAIL the three-layer budget streams no layer"
            );
            let differing = logits
                .iter()
                .zip(&streamed_logits)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let pass = begins == spec.layers.len()
                && ends == spec.layers.len()
                && token == streamed_token
                && differing == 0;
            println!(
                "BLOCK_FP8_LAYER_MAJOR_STREAM streamed={streamed} begins={begins} ends={ends} layers={} token={token} streamed_token={streamed_token} logits={} differing={differing} {}",
                spec.layers.len(),
                logits.len(),
                if pass { "PASS" } else { "FAIL" }
            );
            ensure!(
                pass,
                "streamed layer-major prefill leaves layers open or differs from the resident run"
            );
            Ok(())
        })();
        std::fs::remove_dir_all(&scratch)?;
        result
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "exclusive CUDA; native KDA projection binding"]
    fn kda_native_projections_gpu() -> anyhow::Result<()> {
        use super::*;
        use crate::backend::cuda::{blas::Blas, closure::Closure, ops::Ops, weights::StoredTensor};
        use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
        use std::collections::BTreeMap;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let root = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/glm53-flash-config.json"
        )))?;
        let model = crate::model_spec::ModelSpec::glm5_next(&root, &serde_json::Value::Null)?;
        let spec = GdnSpec::from_model(&model)?;
        let device = crate::backend::cuda::Device::new(0)?;
        let s = &device.stream;
        let width = (spec.hv * spec.dv) as usize;
        let hidden = model.hidden as usize;
        let definitions = [
            ("q_proj", width, hidden),
            ("k_proj", width, hidden),
            ("v_proj", width, hidden),
            ("f_a_proj", 128, hidden),
            ("f_b_proj", width, 128),
            ("g_a_proj", 128, hidden),
            ("g_b_proj", width, 128),
            ("b_proj", 64, hidden),
        ];
        let mut entries = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut bytes = 0;
        for (seed, (role, n, k)) in definitions.iter().copied().enumerate() {
            let mut weight = vec![bf16::ZERO; n * k];
            for row in 0..n {
                weight[row * k + (row * 17 + seed * 29) % k] =
                    bf16::from_f32((row % 7 + 1) as f32 / 8.0);
            }
            let role = format!("self_attn.{role}.weight");
            let name = format!("model.language_model.layers.2.{role}");
            let size = weight.len() * 2;
            entries.insert(
                name.clone(),
                TensorEntry {
                    dtype: safetensors::Dtype::BF16,
                    shape: vec![n, k],
                    shard: "native-kda.safetensors".into(),
                    bytes: size,
                    load: true,
                    data_start: 0,
                    data_offsets: [0, size as u64],
                    scope: TensorScope::Text,
                    layer: Some(2),
                    role,
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            );
            tensors.insert(name, StoredTensor::Bf16(s.clone_htod(&weight)?));
            bytes += size;
        }
        let catalog = WeightCatalog {
            #[cfg(feature = "cuda")]
            dense: None,
            linear_format: crate::model_spec::LinearFormat::Bf16,
            tensors,
            manifest: TensorManifest {
                entries,
                resident_bytes: bytes,
            },
            bytes,
            upload_content_sha256: None,
            upload_hashed_bytes: None,
            load_wall_ms: 0.0,
            classic: None,
        };
        let dequant = LayerDequantPlan::from_manifest(&catalog.manifest, 2, catalog.linear_format)?;
        let linear = LayerLinearPlan::bind(&dequant, &catalog, None, s)?;
        let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
        let blas = Blas::new(
            &device,
            &Ops::new(&device.ctx)?,
            &runtime,
            std::rc::Rc::new(Closure::new(false, "native KDA binding".into())),
        )?;
        let capacity = 65;
        let mut work = Work::new(s, &model, capacity)?;
        let input: Vec<_> = (0..capacity * hidden)
            .map(|i| bf16::from_f32(((i * 11 + 3) % 251) as f32 / 128.0 - 1.0))
            .collect();
        s.memcpy_htod(&input, &mut work.n)?;
        let project = |seed: usize, values: &[bf16]| -> Vec<bf16> {
            let (_, n, k) = definitions[seed];
            (0..values.len() / k * n)
                .map(|i| {
                    let row = i / n;
                    let output = i % n;
                    bf16::from_f32(
                        values[row * k + (output * 17 + seed * 29) % k].to_f32()
                            * (output % 7 + 1) as f32
                            / 8.0,
                    )
                })
                .collect()
        };
        let expected: Vec<_> = (0..3).map(|seed| project(seed, &input)).collect();
        let a = project(4, &project(3, &input));
        let z = project(6, &project(5, &input));
        let b = project(7, &input);
        let mut defects = 0;
        let mut cells = 0;
        for rows in [1, 2, 5, 31, 33, 65] {
            linear.prepare(&blas, rows as u32)?;
            for phase in [ExecutionPhase::Prefill, ExecutionPhase::Decode] {
                if phase == ExecutionPhase::Decode && rows != 1 {
                    continue;
                }
                for graph in [false, true] {
                    device.finish_upload()?;
                    if graph {
                        s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                    }
                    let launched = project_kda(
                        &linear,
                        &blas,
                        s,
                        phase,
                        &mut work,
                        spec,
                        [rows, capacity, hidden],
                    );
                    if graph {
                        let captured = crate::backend::cuda::skinny_fault::end_capture(
                            s.clone(),
                            cudarc::driver::sys::CUgraphInstantiate_flags(0),
                        );
                        launched?;
                        captured?
                            .context("empty native projection graph")?
                            .launch()?;
                    } else {
                        launched?;
                    }
                    let qkv = s.clone_dtoh(&work.qkv)?;
                    let mixer = work.mixer.as_ref().context("native mixer workspace")?;
                    let ab = s.clone_dtoh(&mixer.ab)?;
                    let gate = s.clone_dtoh(&mixer.gate)?;
                    let mut mismatches = 0;
                    let mut wrong_segment = 0;
                    for row in 0..rows {
                        for part in 0..3 {
                            for d in 0..width {
                                let actual = qkv[(row * 3 + part) * width + d].to_bits();
                                mismatches += usize::from(
                                    actual != expected[part][row * width + d].to_bits(),
                                );
                                wrong_segment += usize::from(
                                    actual != expected[(part + 1) % 3][row * width + d].to_bits(),
                                );
                            }
                        }
                    }
                    for (actual, expected) in [
                        (&ab[..rows * width], &a[..rows * width]),
                        (&gate[..rows * width], &z[..rows * width]),
                        (
                            &ab[capacity * width..capacity * width + rows * 64],
                            &b[..rows * 64],
                        ),
                    ] {
                        mismatches += actual
                            .iter()
                            .zip(expected)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                    }
                    let passed = mismatches == 0 && wrong_segment > 0;
                    defects += usize::from(!passed);
                    cells += 1;
                    println!(
                        "{} KDA_NATIVE_PROJECTIONS layer=2 rows={rows} graph={graph} phase={phase:?} qkv=[{rows},24576] mismatches={mismatches} wrong_segment={wrong_segment} native_bf16=true copies=3",
                        if passed { "PASS" } else { "DEFECT" }
                    );
                }
            }
        }
        println!("KDA_NATIVE_PROJECTIONS_SUMMARY cells={cells} defects={defects}");
        ensure!(defects == 0, "native projection binding defects={defects}");
        Ok(())
    }

    fn geometry() -> crate::model_spec::ModelSpec {
        crate::model_spec::ModelSpec::qwen(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/q38-config.json"
            )))
            .unwrap(),
            &serde_json::json!({}),
        )
        .unwrap()
    }

    #[test]
    fn capability_check_matches_compiled_mixer_geometries() -> Result<()> {
        let qwen: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/q38-config.json"
        )))?;
        let spec = crate::model_spec::ModelSpec::qwen(&qwen, &serde_json::json!({}))?;
        require_qwen35_geometry(&spec)?;
        let minicpm = crate::model_spec::ModelSpec::minicpm(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/minicpm-config.json"
            )))?,
            &serde_json::json!({"eos_token_id": [248044, 248046]}),
        )?;
        require_qwen35_geometry(&minicpm)?;
        for original in [&spec, &minicpm] {
            for field in [
                "head_dim",
                "linear_num_key_heads",
                "linear_num_value_heads",
                "linear_key_head_dim",
                "linear_value_head_dim",
                "linear_conv_kernel_dim",
                "gdn",
                "architecture",
            ] {
                let mut bad = original.clone();
                match field {
                    "head_dim" => bad.head_dim += 1,
                    "linear_num_key_heads" => bad.gdn.as_mut().unwrap().key_heads += 1,
                    "linear_num_value_heads" => bad.gdn.as_mut().unwrap().value_heads += 1,
                    "linear_key_head_dim" => bad.gdn.as_mut().unwrap().key_head_dim += 1,
                    "linear_value_head_dim" => bad.gdn.as_mut().unwrap().value_head_dim += 1,
                    "linear_conv_kernel_dim" => bad.gdn.as_mut().unwrap().conv_kernel += 1,
                    "gdn" => bad.gdn = None,
                    "architecture" => bad.architecture = crate::model_spec::Architecture::Llama,
                    _ => unreachable!(),
                }
                require_qwen35_geometry(&bad).unwrap_err();
            }
        }
        let error = Engine::load_qwen(
            Path::new("unused-model"),
            0,
            32,
            Some(1),
            Settings {
                tree_builder: crate::backend::TreeBuilder::Waves,
                spec_budget: crate::backend::SpecBudget::Chain,
                spec_graph: false,
                draft_model: None,
                prefix_cache: false,
                device_budget_gib: None,
                kv_format: crate::kv::KvFormat::Bf16,
                runtime_dir: None,
            },
            super::super::SetupMode::Prepare,
            minicpm,
        )
        .err()
        .context("MoE model reached device setup without a runtime directory")?;
        assert!(error.to_string().contains("runtime directory"), "{error}");
        Ok(())
    }

    #[test]
    fn the_default_chunk_is_bounded_by_the_cuda_grid_yz_limit() {
        assert_eq!(default_chunk(100_000), 65_504);
        assert_eq!(default_chunk(100_000) % 32, 0);
        assert_eq!(default_chunk(500), 500);
    }

    /// An admission of 65536 rows selects 65504, a multiple of the budget alignment.
    #[test]
    fn the_default_chunk_cap_preserves_the_budget_alignment() -> Result<()> {
        let budget = WorkspaceBudget::new(
            WorkspaceRequest {
                capacity: 70000,
                requested: None,
                free_after_resident: 1 << 40,
                total: 1 << 40,
                alignment: super::CHUNK_ALIGNMENT,
                row_bytes: 1,
                fixed_transient_bytes: 0,
            },
            |rows| Ok(rows * 4),
            |admitted| Ok(default_chunk(admitted)),
        )?;
        assert_eq!(budget.plan.chunk, 65_504);
        assert_eq!(budget.plan.chunk % super::CHUNK_ALIGNMENT, 0);
        Ok(())
    }

    /// A stand-in plan recording the rows it was narrowed to.
    #[derive(Clone, Debug, PartialEq)]
    struct FakePlan {
        max_rows: usize,
    }
    impl FakePlan {
        fn for_rows(plan: &FakePlan, rows: u32) -> Result<FakePlan> {
            ensure!(
                rows > 0 && rows as usize <= plan.max_rows,
                "rows outside binding"
            );
            Ok(FakePlan {
                max_rows: rows as usize,
            })
        }
    }

    #[test]
    fn select_returns_the_plan_narrowed_to_the_steps_live_rows() {
        let plans = PrefillPlans::bind(FakePlan { max_rows: 2048 }, (2048, 5), FakePlan::for_rows)
            .expect("bind");
        // A step size never seen before narrows host-side at dispatch; no preparation step exists.
        assert_eq!(
            plans.select(1021, &FakePlan::for_rows).unwrap().max_rows,
            1021
        );
        assert_eq!(
            plans.select(700, &FakePlan::for_rows).unwrap().max_rows,
            700
        );
        // Rows 1..=5 borrow prebound small plans.
        for rows in 1..=5 {
            assert_eq!(
                plans.select(rows, &FakePlan::for_rows).unwrap().max_rows,
                rows
            );
        }
        assert!(plans.select(0, &FakePlan::for_rows).is_err());
        assert!(plans.select(2049, &FakePlan::for_rows).is_err());
    }

    #[test]
    fn a_step_only_runs_a_plan_narrowed_to_its_own_rows() {
        let plans = PrefillPlans::bind(FakePlan { max_rows: 2048 }, (2048, 5), FakePlan::for_rows)
            .expect("bind");
        assert_eq!(
            plans.select(1021, &FakePlan::for_rows).unwrap().max_rows,
            1021,
            "a 1021-row step must not run a plan sized for the admitted chunk"
        );
    }

    #[test]
    fn every_step_size_of_a_chunked_prompt_gets_its_own_plan() {
        // 4093 tokens over a 2048 chunk: two 2048 steps and one 997 tail.
        let plans = PrefillPlans::bind(FakePlan { max_rows: 2048 }, (2048, 5), FakePlan::for_rows)
            .expect("bind");
        for step in [2048usize, 997] {
            assert_eq!(
                plans.select(step, &FakePlan::for_rows).unwrap().max_rows,
                step
            );
        }
    }

    use super::*;
    use crate::prefill::{WorkspaceBudget, WorkspaceRequest};

    #[test]
    fn prefill_linear_rows_use_setup_bound_buckets() -> Result<()> {
        for (rows, workspace, bound) in [
            (1u32, 2048u32, 1u32),
            (7, 2048, 7),
            (16, 2048, 16),
            (17, 2048, 32),
            (31, 2048, 32),
            (2037, 2048, 2048),
            (17, 20, 20),
        ] {
            assert_eq!(bucketed_prefill_rows(rows, workspace)?, bound);
        }
        assert!(bucketed_prefill_rows(0, 2048).is_err());
        assert!(bucketed_prefill_rows(2049, 2048).is_err());
        Ok(())
    }

    #[test]
    fn non_gemma_workspace_admission_is_unchanged() -> Result<()> {
        fn expected(
            spec: &crate::model_spec::ModelSpec,
            rows: usize,
            capacity: usize,
            verify_rows: usize,
        ) -> Result<usize> {
            let attention = if spec.architecture == crate::model_spec::Architecture::Glm5Next {
                None
            } else {
                Some(FullAttentionSpec::from_model(spec)?)
            };
            let (prefill, decode, verify) = if let Some(attention) = attention.as_ref() {
                (
                    if cfg!(feature = "rocm") {
                        FullAttentionOps::workspace(attention, limits(rows, capacity)?)?.bytes
                    } else {
                        FullAttentionOps::preprocess_workspace(attention, limits(rows, capacity)?)?
                            .bytes
                    },
                    FullAttentionOps::decode_workspace(attention, 1, capacity as u32)?.bytes,
                    if cfg!(feature = "rocm") {
                        FullAttentionOps::decode_workspace(
                            attention,
                            rows.min(verify_rows) as u32,
                            capacity as u32,
                        )?
                        .bytes
                    } else {
                        FullAttentionOps::workspace(attention, limits(verify_rows, capacity)?)?
                            .bytes
                    },
                )
            } else {
                (0, 0, 0)
            };
            let gdn = GdnSpec::from_model(spec)?;
            let prefill_gdn = GdnOps::workspace(&gdn, rows as u32, GdnPolicy::P2)?.bytes;
            let decode_gdn = GdnOps::workspace(&gdn, 1, GdnPolicy::P2)?.bytes;
            Ok(usize::try_from(
                prefill
                    .max(decode)
                    .max(verify)
                    .max(prefill_gdn)
                    .max(decode_gdn),
            )?)
        }
        let minicpm = crate::model_spec::ModelSpec::minicpm(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/minicpm-config.json"
            )))?,
            &serde_json::json!({"eos_token_id": [248044, 248046]}),
        )?;
        let loopvl = crate::model_spec::ModelSpec::loopvl(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/loopvl-config.json"
            )))?,
            &serde_json::json!({}),
        )?;
        let glm = crate::model_spec::ModelSpec::glm5_next(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/glm53-flash-config.json"
            )))?,
            &serde_json::json!({}),
        )?;
        for (spec, rows, capacity) in [(geometry(), 17, 4096), (minicpm, 33, 2048), (glm, 17, 4096)]
        {
            let actual = Runtime::workspace(&spec, rows, capacity, GdnPolicy::P2, 5, None)?;
            let expected = expected(&spec, rows, capacity, 5)?;
            ensure!(
                actual == expected,
                "non-Gemma admission changed for {:?}: actual={actual} expected={expected}",
                spec.architecture
            );
        }
        ensure!(
            Runtime::workspace(&loopvl, 65, 4096, GdnPolicy::P2, 5, None).is_err(),
            "LoopVL full-attention admission was accepted"
        );
        Ok(())
    }

    #[test]
    fn small_prefill_plans_select_structural_rows_without_rebinding() -> Result<()> {
        for capacity in [1, 2, 3, 4, 5, 16, 2048, 4096] {
            let narrow = |&full: &usize, rows: u32| {
                assert_eq!(full, capacity);
                Ok(rows as usize)
            };
            let plans = PrefillPlans::bind(capacity, (capacity, 5), narrow)?;
            assert_eq!(plans.small, (1..=5.min(capacity)).collect::<Vec<_>>());
            for rows in 1..=capacity {
                assert_eq!(*plans.select(rows, &narrow)?, rows);
            }
            for rows in 1..=5.min(capacity) {
                ensure!(
                    matches!(plans.select(rows, &narrow)?, Narrowed::Borrowed(_)),
                    "small extent {rows} did not select a prebound plan"
                );
            }
            assert!(plans.select(0, &narrow).is_err());
            assert!(plans.select(capacity + 1, &narrow).is_err());
            assert!(plans.select(usize::MAX, &narrow).is_err());
            let budget =
                Runtime::workspace(&geometry(), capacity, 4096, GdnPolicy::P2, 5, None)? as u64;
            for rows in 1..=5.min(capacity) {
                assert!(
                    GdnOps::workspace(
                        &crate::op_contract::GdnSpec::q38(),
                        rows as u32,
                        GdnPolicy::P2
                    )?
                    .bytes
                        <= budget
                );
                assert!(
                    FullAttentionOps::preprocess_workspace(
                        &FullAttentionSpec::q38(),
                        limits(rows, 4096)?
                    )?
                    .bytes
                        <= budget
                );
            }
        }
        assert!(PrefillPlans::bind(0, (0, 5), |_, rows| Ok(rows as usize)).is_err());
        let plans = PrefillPlans::bind(4096, (4096, 16), |_, rows| Ok(rows as usize))?;
        for rows in 1..=16 {
            assert!(matches!(
                plans.select(rows, &|_, row| Ok(row as usize))?,
                Narrowed::Borrowed(_)
            ));
        }
        assert!(PrefillPlans::bind(32, (32, 17), |_, rows| Ok(rows as usize)).is_err());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn nested_verify_routes_only_small_rows_to_tcmqa() -> Result<()> {
        for rows in [1, 4, 65, 2048] {
            assert!(!nested_verify_tcmqa(false, rows, 5)?);
        }
        for rows in 1..=5 {
            assert!(nested_verify_tcmqa(true, rows, 5)?);
        }
        assert!(nested_verify_tcmqa(true, 0, 5).is_err());
        assert!(nested_verify_tcmqa(true, 6, 5).is_err());
        for rows in 1..=16 {
            assert!(nested_verify_tcmqa(true, rows, 16)?);
        }
        assert!(nested_verify_tcmqa(true, 17, 16).is_err());
        Ok(())
    }

    #[test]
    fn workspace_binds_nested_verify_tcmqa_rows() -> Result<()> {
        let spec = crate::model_spec::ModelSpec::qwen(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/q38-config.json"
            )))?,
            &serde_json::json!({}),
        )?;
        for capacity in [256, 16_832] {
            let required =
                FullAttentionOps::workspace(&FullAttentionSpec::q38(), limits(5, capacity)?)?;
            let allocated = Runtime::workspace(&geometry(), 5, capacity, GdnPolicy::P2, 5, None)?;
            ensure!(
                required.bytes <= allocated as u64,
                "nested verify workspace {required:?} exceeds allocation {allocated}"
            );
            let mtp = crate::mtp::AttachmentBudget::new(&spec, capacity)?;
            let row_bytes = Runtime::row_bytes(&spec)? + mtp.row_bytes;
            let fixed = Runtime::fixed_bytes(&spec, capacity)? + mtp.fixed_bytes;
            let workspace = |rows| {
                Ok(
                    Runtime::workspace(&geometry(), rows, capacity, GdnPolicy::P2, 5, None)?
                        + mtp.workspace(rows)?,
                )
            };
            let total = 24usize << 30;
            let request = WorkspaceRequest {
                capacity,
                requested: Some(5),
                free_after_resident: total / 16 + fixed + 5 * row_bytes + workspace(5)?,
                total,
                alignment: 32,
                row_bytes,
                fixed_transient_bytes: fixed,
            };
            let budget = WorkspaceBudget::new(request, workspace, Ok)?;
            assert_eq!(budget.plan.chunk, 5);
            assert_eq!(budget.plan.row_limit, 5);
            assert_eq!(
                budget.planned_transient_bytes + budget.plan.reserve_bytes,
                request.free_after_resident
            );
            assert!(
                WorkspaceBudget::new(
                    WorkspaceRequest {
                        free_after_resident: request.free_after_resident - 1,
                        ..request
                    },
                    workspace,
                    Ok,
                )
                .is_err()
            );
            let admitted = WorkspaceBudget::new(
                WorkspaceRequest {
                    requested: None,
                    free_after_resident: total / 4,
                    ..request
                },
                workspace,
                |rows| Ok(default_chunk(rows)),
            )?;
            assert!(admitted.plan.chunk >= 5);
            assert!(admitted.planned_transient_bytes + admitted.plan.reserve_bytes <= total / 4);
            println!(
                "MTP_M5_ADMISSION_PASS capacity={capacity} total={total} free_after_resident={} minimum_free={} chunk={} row_limit={} planned_transient={} reserve={}",
                total / 4,
                request.free_after_resident,
                admitted.plan.chunk,
                admitted.plan.row_limit,
                admitted.planned_transient_bytes,
                admitted.plan.reserve_bytes,
            );
        }
        Ok(())
    }

    #[test]
    fn fa2_workspace_budget_includes_lse_and_decode_scratch() -> Result<()> {
        let root = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/q38-config.json"
        )))?;
        let spec = crate::model_spec::ModelSpec::qwen(&root, &serde_json::json!({}))?;
        let work_row_bytes = crate::work_layout::RowWorkSpec::new(&spec)?.row_bytes()?;
        let capacity = 256;
        let total = 1 << 30;
        let fixed = spec.vocab as usize * 2 + 12 + 64 * size_of::<u64>() + capacity * 12;
        for rows in [1, 65, 128] {
            let scratch = Runtime::workspace(&geometry(), rows, capacity, GdnPolicy::P2, 5, None)?;
            for required in [
                FullAttentionOps::preprocess_workspace(
                    &FullAttentionSpec::q38(),
                    limits(rows, capacity)?,
                )?,
                FullAttentionOps::workspace(&FullAttentionSpec::q38(), limits(1, capacity)?)?,
                GdnOps::workspace(
                    &crate::op_contract::GdnSpec::q38(),
                    rows as u32,
                    GdnPolicy::P2,
                )?,
                GdnOps::workspace(&crate::op_contract::GdnSpec::q38(), 1, GdnPolicy::P2)?,
            ] {
                ensure!(
                    scratch as u64 >= required.bytes,
                    "operator scratch underbudgeted"
                );
            }
            let lse = rows * 24 * 4;
            let allocated = rows * work_row_bytes + lse + rows * 12 + fixed + scratch;
            let request = WorkspaceRequest {
                capacity,
                requested: Some(rows),
                free_after_resident: total / 16 + allocated,
                total,
                alignment: 32,
                row_bytes: Runtime::row_bytes(&spec)?,
                fixed_transient_bytes: fixed,
            };
            let budget = WorkspaceBudget::new(
                request,
                |r| Runtime::workspace(&geometry(), r, capacity, GdnPolicy::P2, 5, None),
                Ok,
            )?;
            assert_eq!(budget.planned_transient_bytes, allocated);
            assert_eq!(budget.plan.row_limit, rows);
            // The same request must fail if even one byte of the allocation is missing.
            assert!(
                WorkspaceBudget::new(
                    WorkspaceRequest {
                        free_after_resident: request.free_after_resident - 1,
                        ..request
                    },
                    |r| Runtime::workspace(&geometry(), r, capacity, GdnPolicy::P2, 5, None),
                    Ok,
                )
                .is_err()
            );
        }
        Ok(())
    }
    #[test]
    fn scan_budget_accounts_for_every_prebound_bucket() -> Result<()> {
        let spec = crate::model_spec::ModelSpec::qwen(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/q38-config.json"
            )))?,
            &serde_json::json!({}),
        )?;
        let policy = GdnPolicy::P2;
        let capacity = 8192;
        let total = 8usize << 30;
        let row_bytes = Runtime::row_bytes(&spec)?;
        let fixed = Runtime::fixed_bytes(&spec, capacity)?;
        for rows in [512, 513, 1021, 1024, 2048, 4096, 8192] {
            let scratch = Runtime::workspace(&geometry(), rows, capacity, policy, 5, None)?;
            let gdn = policy.workspace(&crate::op_contract::GdnSpec::q38(), rows as u32)?;
            assert!(scratch as u64 >= gdn.bytes);
            let required = rows * row_bytes + fixed + scratch;
            let request = WorkspaceRequest {
                capacity,
                requested: Some(rows),
                free_after_resident: total / 16 + required,
                total,
                alignment: 32,
                row_bytes,
                fixed_transient_bytes: fixed,
            };
            let budget = WorkspaceBudget::new(
                request,
                |r| Runtime::workspace(&geometry(), r, capacity, policy, 5, None),
                Ok,
            )?;
            assert_eq!(budget.plan.chunk, rows);
            assert_eq!(budget.operator_workspace_bytes, scratch);
            assert_eq!(budget.planned_transient_bytes, required);
            assert!(
                WorkspaceBudget::new(
                    WorkspaceRequest {
                        free_after_resident: request.free_after_resident - 1,
                        ..request
                    },
                    |r| Runtime::workspace(&geometry(), r, capacity, policy, 5, None),
                    Ok,
                )
                .is_err()
            );
        }
        Ok(())
    }

    fn zero_flint_sinks(engine: &mut Engine) -> Result<()> {
        let stream = engine.device.stream.clone();
        let runtime = engine
            .qwen
            .as_mut()
            .context("Flint runtime missing for sink control")?;
        for layer in &mut runtime.layers {
            if let BoundMixer::Flint { sinks, .. } = &mut layer.mixer {
                let zeros = vec![bf16::ZERO; sinks.len()];
                stream.memcpy_htod(&zeros, &mut sinks.slice_mut(..))?;
            }
        }
        stream.synchronize()?;
        Ok(())
    }

    fn decode_window(
        engine: &mut Engine,
        prefix: &[u32],
        targets: &[u32],
        graph: bool,
    ) -> Result<Vec<Vec<f32>>> {
        engine.reset()?;
        engine.prefill(prefix, None)?;
        let mut rows = Vec::new();
        for target in targets {
            engine.set_token(*target)?;
            engine.decode(graph, None)?;
            rows.push(engine.decode_logits()?);
        }
        Ok(rows)
    }

    fn graph_eager_window(
        engine: &mut Engine,
        prefix: &[u32],
        targets: &[u32],
    ) -> Result<(Vec<Vec<f32>>, u64, u32)> {
        engine.reset()?;
        engine.prefill(prefix, None)?;
        let stream = engine.device.stream.clone();
        let mut checkpoint = super::super::super::state::StateCheckpoint::new(
            &engine.state,
            &engine.model_spec,
            1,
            &stream,
        )?;
        let mut rows = Vec::new();
        let mut bits = 0u64;
        let mut differing_rows = 0u32;
        for target in targets {
            engine.set_token(*target)?;
            let position = engine.position;
            let saved_position = stream.clone_dtoh(&engine.work.position)?;
            let saved_length = stream.clone_dtoh(&engine.work.length)?;
            let saved_pending = engine.pending_token;
            let saved_committed = engine.committed_prefix_ids.clone();
            let saved_resident_len = engine.resident_ids_len;
            let saved_input_kind = engine.last_input_kind;
            checkpoint.save(&engine.state, &engine.work.token, position, &stream, None)?;
            engine
                .moe_prefill
                .as_ref()
                .context("Flint prefill missing for graph/eager reseed")?
                .reseed_request(
                    engine
                        .moe_slots
                        .as_mut()
                        .context("Flint slots missing for graph/eager reseed")?,
                )?;
            engine.refresh_verify_schedule()?;
            engine
                .moe_slots
                .as_mut()
                .context("Flint slots missing for graph/eager freeze")?
                .freeze_probe_admissions()?;
            engine.decode(true, None)?;
            let graph = engine.decode_logits()?;
            checkpoint.restore(&mut engine.state, &mut engine.work.token, &stream)?;
            stream.memcpy_htod(&saved_position, &mut engine.work.position)?;
            stream.memcpy_htod(&saved_length, &mut engine.work.length)?;
            engine.position = position;
            engine.pending_token = saved_pending;
            engine.committed_prefix_ids = saved_committed;
            engine.resident_ids_len = saved_resident_len;
            engine.last_input_kind = saved_input_kind;
            engine.decode(false, None)?;
            let eager = engine.decode_logits()?;
            let row_bits = graph
                .iter()
                .zip(&eager)
                .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
                .count() as u64;
            bits += row_bits;
            if graph
                .iter()
                .zip(&eager)
                .any(|(actual, expected)| actual.to_bits() != expected.to_bits())
            {
                differing_rows += 1;
            }
            rows.push(eager);
        }
        Ok((rows, bits, differing_rows))
    }

    fn graph_eager_forced_prefix(
        engine: &mut Engine,
        ids: &[u32],
    ) -> Result<(f64, Vec<Vec<f32>>, u64, u32)> {
        engine.reset()?;
        engine.prefill(&ids[..1], None)?;
        let stream = engine.device.stream.clone();
        let mut checkpoint = super::super::super::state::StateCheckpoint::new(
            &engine.state,
            &engine.model_spec,
            1,
            &stream,
        )?;
        let mut rows = vec![engine.decode_logits()?];
        let mut total_nll = 0f64;
        let mut bits = 0u64;
        let mut differing_rows = 0u32;
        for target in &ids[1..] {
            let logits = engine.decode_logits()?;
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let logsumexp = logits
                .iter()
                .map(|value| (value - max).exp())
                .sum::<f32>()
                .ln();
            total_nll += f64::from(max + logsumexp - logits[*target as usize]);
            engine.set_token(*target)?;
            let position = engine.position;
            let saved_position = stream.clone_dtoh(&engine.work.position)?;
            let saved_length = stream.clone_dtoh(&engine.work.length)?;
            let saved_pending = engine.pending_token;
            let saved_committed = engine.committed_prefix_ids.clone();
            let saved_resident_len = engine.resident_ids_len;
            let saved_input_kind = engine.last_input_kind;
            checkpoint.save(&engine.state, &engine.work.token, position, &stream, None)?;
            engine
                .moe_prefill
                .as_ref()
                .context("Flint prefill missing for graph/eager reseed")?
                .reseed_request(
                    engine
                        .moe_slots
                        .as_mut()
                        .context("Flint slots missing for graph/eager reseed")?,
                )?;
            engine.refresh_verify_schedule()?;
            engine
                .moe_slots
                .as_mut()
                .context("Flint slots missing for graph/eager freeze")?
                .freeze_probe_admissions()?;
            engine.decode(true, None)?;
            let graph = engine.decode_logits()?;
            checkpoint.restore(&mut engine.state, &mut engine.work.token, &stream)?;
            stream.memcpy_htod(&saved_position, &mut engine.work.position)?;
            stream.memcpy_htod(&saved_length, &mut engine.work.length)?;
            engine.position = position;
            engine.pending_token = saved_pending;
            engine.committed_prefix_ids = saved_committed;
            engine.resident_ids_len = saved_resident_len;
            engine.last_input_kind = saved_input_kind;
            engine.decode(false, None)?;
            let eager = engine.decode_logits()?;
            let row_bits = graph
                .iter()
                .zip(&eager)
                .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
                .count() as u64;
            if row_bits != 0 {
                differing_rows += 1;
            }
            bits += row_bits;
            rows.push(eager);
        }
        Ok((
            total_nll / (ids.len() - 1) as f64,
            rows,
            bits,
            differing_rows,
        ))
    }

    fn forced_prefix(
        engine: &mut Engine,
        ids: &[u32],
        graph: bool,
        expected: Option<&[Vec<f32>]>,
    ) -> Result<(f64, Vec<Vec<f32>>, u64, u32)> {
        engine.reset()?;
        engine.prefill(&ids[..1], None)?;
        let mut total_nll = 0f64;
        let mut rows = Vec::new();
        let mut bit_mismatches = 0u64;
        let mut max_ulp = 0u32;
        let read_logits = |engine: &Engine| -> Result<Vec<f32>> { engine.decode_logits() };
        for target in &ids[1..] {
            let logits = read_logits(engine)?;
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let logsumexp = logits
                .iter()
                .map(|value| (value - max).exp())
                .sum::<f32>()
                .ln();
            total_nll += f64::from(max + logsumexp - logits[*target as usize]);
            if let Some(expected) = expected {
                let row_bits = logits
                    .iter()
                    .zip(expected[rows.len()].iter())
                    .filter(|(actual, reference)| actual.to_bits() != reference.to_bits())
                    .count();
                bit_mismatches += u64::try_from(row_bits)?;
                if row_bits != 0 {
                    max_ulp += 1;
                }
            }
            rows.push(logits);
            engine.set_token(*target)?;
            engine.decode(graph, None)?;
        }
        let final_logits = read_logits(engine)?;
        if let Some(expected) = expected {
            let row_bits = final_logits
                .iter()
                .zip(expected[rows.len()].iter())
                .filter(|(actual, reference)| actual.to_bits() != reference.to_bits())
                .count();
            bit_mismatches += u64::try_from(row_bits)?;
            if row_bits != 0 {
                max_ulp += 1;
            }
        }
        rows.push(final_logits);
        Ok((
            total_nll / (ids.len() - 1) as f64,
            rows,
            bit_mismatches,
            max_ulp,
        ))
    }

    #[test]
    #[ignore = "GPU window; FF_MODEL, FLYINGFISH_RUNTIME_DIR and FF_FLINT_PASSAGE required"]
    fn flint_engine_controls_and_graph_eager_nll_gpu() -> Result<()> {
        use crate::backend::{Backend, Settings};
        use std::{env, fs::File};

        let dir = PathBuf::from(env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let runtime =
            PathBuf::from(env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?);
        let passage = PathBuf::from(env::var_os("FF_FLINT_PASSAGE").context("passage missing")?);
        ensure!(
            env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let reference_metrics = PathBuf::from(
            env::var_os("FF_FLINT_REFERENCE_METRICS")
                .context("FF_FLINT_REFERENCE_METRICS missing")?,
        );
        let settings = Settings {
            runtime_dir: Some(runtime),
            prefix_cache: false,
            device_budget_gib: None,
            draft_model: None,
            tree_builder: crate::backend::TreeBuilder::Serial,
            spec_budget: crate::backend::SpecBudget::Chain,
            spec_graph: false,
            kv_format: crate::kv::KvFormat::Bf16,
        };
        let passage: serde_json::Value =
            serde_json::from_reader(File::open(passage).context("open passage")?)?;
        let mut ids = passage["input_ids"]
            .as_array()
            .context("input_ids missing")?
            .iter()
            .map(|value| value.as_u64().and_then(|value| u32::try_from(value).ok()))
            .collect::<Option<Vec<_>>>()
            .context("invalid passage token id")?;
        ids.truncate(600);
        let reference_document: serde_json::Value = serde_json::from_reader(
            File::open(reference_metrics).context("open reference metrics")?,
        )?;
        let reference_runs = reference_document
            .as_array()
            .cloned()
            .unwrap_or_else(|| vec![reference_document]);
        let reference_nlls = reference_runs
            .iter()
            .map(|reference| {
                reference["metrics"]["per_position_nll"]
                    .as_array()
                    .context("reference per-position NLL missing")?
                    .iter()
                    .map(|value| value.as_f64().context("invalid reference per-position NLL"))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            reference_nlls.len() == 4 && reference_nlls.iter().all(|values| values.len() >= 599),
            "expected four measured Flint reference runs"
        );
        let prediction_nll = |rows: &[Vec<f32>], start: usize, end: usize| -> Result<f64> {
            ensure!(
                rows.len() >= end && ids.len() > end,
                "prediction NLL rows={} end={end} differ",
                rows.len()
            );
            let mut total = 0f64;
            for position in start..end {
                let logits = &rows[position];
                let target = ids[position + 1] as usize;
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let logsumexp = logits
                    .iter()
                    .map(|value| (value - max).exp())
                    .sum::<f32>()
                    .ln();
                total += f64::from(max + logsumexp - logits[target]);
            }
            Ok(total / (end - start) as f64)
        };
        let mut ring_engine = Backend::calibrate(&dir, 0, 600, Some(520), settings.clone())?
            .context("Flint ring calibration missing")?;
        let ring_ids = &ids[..520];
        let sliding_state = ring_engine.model_spec.layers[3].state_index as usize;
        let ring = ring_engine.state.kv_ring(sliding_state)?;
        ensure!(
            ring_engine.chunk > ring,
            "ring gate chunk={} does not exceed ring={ring}",
            ring_engine.chunk
        );
        ring_engine.trace_layer = 3;
        let mut ring_trace = Trace::default();
        ring_engine.prefill(ring_ids, Some(&mut ring_trace))?;
        let ring_attention = ring_trace.values("prefill.0.debug.mixer_out")?;
        let prefill_logits = ring_engine.decode_logits()?;
        ensure!(
            prefill_logits.iter().all(|value| value.is_finite()),
            "interleaved sliding-ring prefill has nonfinite logits"
        );
        ring_engine.reset()?;
        ring_engine.flint_legacy_overflow_prefill = true;
        let mut legacy_trace = Trace::default();
        ring_engine.prefill(ring_ids, Some(&mut legacy_trace))?;
        let legacy_attention = legacy_trace.values("prefill.0.debug.mixer_out")?;
        ensure!(
            ring_attention.len() == ring_ids.len() * ring_engine.model_spec.q_width as usize
                && legacy_attention.len() == ring_attention.len(),
            "ring control attention extent differs"
        );
        let attention_bits = legacy_attention
            .iter()
            .zip(&ring_attention)
            .filter(|(actual, reference)| actual.to_bits() != reference.to_bits())
            .count();
        let legacy_logits = ring_engine.decode_logits()?;
        let legacy_bits = legacy_logits
            .iter()
            .zip(&prefill_logits)
            .filter(|(actual, reference)| actual.to_bits() != reference.to_bits())
            .count();
        ensure!(
            attention_bits > 0 && legacy_bits > 0,
            "legacy ring-overwrite control does not discriminate: differing_attention={attention_bits} differing_logits={legacy_bits}"
        );
        println!(
            "FLINT_SLIDING_RING_PREFILL chunk={} rows=520 ring={ring} interleaved_finite=true legacy_differing_attention={attention_bits} legacy_differing_logits={legacy_bits} PASS",
            ring_engine.chunk
        );
        drop(ring_engine);

        let mut engine = Backend::calibrate(&dir, 0, 600, None, settings.clone())?
            .context("Flint calibration missing")?;

        let (graph_nll, graph_logits, bit_mismatches, max_ulp) =
            graph_eager_forced_prefix(&mut engine, &ids)?;
        let eager_nll = graph_nll;

        engine.reset()?;
        zero_flint_sinks(&mut engine)?;
        let (sinks_off_nll, _, _, _) = forced_prefix(&mut engine, &ids, true, None)?;
        ensure!(
            (sinks_off_nll - graph_nll).abs() > 0.01 && sinks_off_nll - graph_nll >= 0.001,
            "sinks-off control does not discriminate: candidate={graph_nll} control={sinks_off_nll}"
        );
        drop(engine);
        let window_on_tail = prediction_nll(&graph_logits, 512, 599)?;
        let reference_means = reference_nlls
            .iter()
            .map(|values| values[..599].iter().sum::<f64>() / 599.0)
            .collect::<Vec<_>>();
        let reference_tails = reference_nlls
            .iter()
            .map(|values| values[512..599].iter().sum::<f64>() / 87.0)
            .collect::<Vec<_>>();
        let reference_spread = reference_tails
            .iter()
            .flat_map(|a| reference_tails.iter().map(move |b| (a - b).abs()))
            .fold(0f64, f64::max);
        let tail_tolerance = 0.01f64.max(2.0 * reference_spread);
        for (index, &reference_mean) in reference_means.iter().enumerate() {
            ensure!(
                (graph_nll - reference_mean).abs() <= tail_tolerance,
                "graph NLL differs from reference {index}: graph={graph_nll} reference={reference_mean} tolerance={tail_tolerance}"
            );
        }
        for (index, &reference_tail) in reference_tails.iter().enumerate() {
            ensure!(
                (window_on_tail - reference_tail).abs() <= tail_tolerance,
                "window-on tail NLL differs from reference {index}: on={window_on_tail} reference={reference_tail} tolerance={tail_tolerance}"
            );
        }
        ensure!(
            bit_mismatches == 0 && max_ulp == 0,
            "graph/eager NLL differs: graph={graph_nll} eager={eager_nll} bits={bit_mismatches} max_ulp={max_ulp}"
        );
        println!(
            "FLINT_ENGINE_CONTROLS graph_nll={graph_nll:.9} eager_nll={eager_nll:.9} graph_eager_bits=0 sinks_off_nll={sinks_off_nll:.9} tail_on={window_on_tail:.9} reference_spread={reference_spread:.9} tail_tolerance={tail_tolerance:.9} reference_means={reference_means:?} tail_refs={reference_tails:?} PASS"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU window; FF_MODEL, FLYINGFISH_RUNTIME_DIR, FF_FLINT_PASSAGE and FF_FLINT_WINDOW_DUMP required"]
    fn flint_window_boundary_dump_gpu() -> Result<()> {
        use crate::backend::{Backend, Settings};
        use std::{env, fs::File, path::PathBuf};

        let dir = PathBuf::from(env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let runtime =
            PathBuf::from(env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?);
        let passage = PathBuf::from(env::var_os("FF_FLINT_PASSAGE").context("passage missing")?);
        let output = PathBuf::from(
            env::var_os("FF_FLINT_WINDOW_DUMP").context("FF_FLINT_WINDOW_DUMP missing")?,
        );
        ensure!(
            env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let settings = Settings {
            runtime_dir: Some(runtime),
            prefix_cache: false,
            device_budget_gib: None,
            draft_model: None,
            tree_builder: crate::backend::TreeBuilder::Serial,
            spec_budget: crate::backend::SpecBudget::Chain,
            spec_graph: false,
            kv_format: crate::kv::KvFormat::Bf16,
        };
        let passage: serde_json::Value =
            serde_json::from_reader(File::open(passage).context("open passage")?)?;
        let ids = passage["input_ids"]
            .as_array()
            .context("input_ids missing")?
            .iter()
            .map(|value| value.as_u64().and_then(|value| u32::try_from(value).ok()))
            .collect::<Option<Vec<_>>>()
            .context("invalid passage token id")?;
        ensure!(ids.len() >= 600, "passage is shorter than the gate");
        let mut engine = Backend::calibrate(&dir, 0, 600, None, settings)?
            .context("Flint calibration missing")?;
        let capture_layers = vec![3, 5];
        let capture_positions = vec![513, 560, 599];
        engine.flint_window_capture = Some((
            capture_layers.clone(),
            capture_positions.clone(),
            output.clone(),
        ));
        engine.prefill(&ids[..1], None)?;
        for (offset, token) in ids[1..600].iter().enumerate() {
            let position = offset + 1;
            engine.set_token(*token)?;
            engine.decode(false, None)?;
            if capture_positions == [560] && position == 560 {
                break;
            }
        }
        let expected = capture_layers
            .iter()
            .flat_map(|layer| {
                capture_positions
                    .iter()
                    .map(move |position| (layer, position))
            })
            .map(|(layer, position)| {
                output.join(format!("layer{layer}_position{position}.safetensors"))
            })
            .collect::<Vec<_>>();
        ensure!(
            expected
                .iter()
                .all(|path| path.is_file() && path.metadata().is_ok_and(|meta| meta.len() > 0)),
            "Flint window dump files are incomplete"
        );
        println!(
            "FLINT_WINDOW_DUMP layers={capture_layers:?} positions={capture_positions:?} files={} PASS",
            expected.len()
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU window; FF_MODEL, FLYINGFISH_RUNTIME_DIR and FF_FLINT_PASSAGE required"]
    fn flint_decode_graph_length_gpu() -> Result<()> {
        use crate::backend::{Backend, Settings};
        use std::{env, fs::File, path::PathBuf};

        let dir = PathBuf::from(env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let runtime =
            PathBuf::from(env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?);
        let passage = PathBuf::from(env::var_os("FF_FLINT_PASSAGE").context("passage missing")?);
        ensure!(
            env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let settings = Settings {
            runtime_dir: Some(runtime),
            prefix_cache: false,
            device_budget_gib: None,
            draft_model: None,
            tree_builder: crate::backend::TreeBuilder::Serial,
            spec_budget: crate::backend::SpecBudget::Chain,
            spec_graph: false,
            kv_format: crate::kv::KvFormat::Bf16,
        };
        let passage: serde_json::Value =
            serde_json::from_reader(File::open(passage).context("open passage")?)?;
        let ids = passage["input_ids"]
            .as_array()
            .context("input_ids missing")?
            .iter()
            .map(|value| value.as_u64().and_then(|value| u32::try_from(value).ok()))
            .collect::<Option<Vec<_>>>()
            .context("invalid passage token id")?;
        let mut engine = Backend::calibrate(&dir, 0, 1100, None, settings.clone())?
            .context("Flint calibration missing")?;
        let compare = |graph: Vec<Vec<f32>>, eager: &[Vec<f32>]| -> (u64, u32) {
            let mut bits = 0u64;
            let mut ulp = 0u32;
            for (actual_row, expected_row) in graph.iter().zip(eager) {
                bits += actual_row
                    .iter()
                    .zip(expected_row)
                    .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
                    .count() as u64;
                if actual_row
                    .iter()
                    .zip(expected_row)
                    .any(|(actual, expected)| actual.to_bits() != expected.to_bits())
                {
                    ulp += 1;
                }
            }
            (bits, ulp)
        };

        let (eager_512, bits_512, ulp_512) =
            graph_eager_window(&mut engine, &ids[..510], &ids[510..530])?;
        ensure!(
            ulp_512 <= 1,
            "graph/eager decode differs across 512/513: bits={bits_512} max_ulp={ulp_512}"
        );
        let (_eager_1024, bits_1024, ulp_1024) =
            graph_eager_window(&mut engine, &ids[..1020], &ids[1020..1040])?;
        ensure!(
            ulp_1024 <= 1,
            "graph/eager decode differs across 1024: bits={bits_1024} max_ulp={ulp_1024}"
        );

        drop(engine);
        let frozen_spec = crate::model_spec::ModelSpec::read(&dir)?;
        let mut frozen_engine = Engine::load_qwen(
            &dir,
            0,
            1100,
            None,
            settings,
            crate::backend::cuda::engine::SetupMode::Prepare,
            frozen_spec,
        )?;
        frozen_engine.flint_frozen_decode_length = true;
        frozen_engine.finish_flint_calibration(&dir, std::time::Instant::now())?;
        let frozen = decode_window(&mut frozen_engine, &ids[..510], &ids[510..530], true)?;
        let (frozen_bits, frozen_ulp) = compare(frozen, &eager_512);
        ensure!(
            frozen_bits > 0 && frozen_ulp > 1,
            "frozen-length negative control was not detected: bits={frozen_bits} max_ulp={frozen_ulp}"
        );
        println!(
            "FLINT_DECODE_GRAPH_LENGTH rows_512=20 bits_512={bits_512} differing_rows_512={ulp_512} rows_1024=20 bits_1024={bits_1024} differing_rows_1024={ulp_1024} frozen_bits={frozen_bits} frozen_differing_rows={frozen_ulp} PASS"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn nvfp4_gate_settings(runtime: std::path::PathBuf) -> crate::backend::Settings {
        crate::backend::Settings {
            runtime_dir: Some(runtime),
            prefix_cache: false,
            device_budget_gib: None,
            draft_model: None,
            tree_builder: crate::backend::TreeBuilder::Serial,
            spec_budget: crate::backend::SpecBudget::Chain,
            spec_graph: false,
            kv_format: crate::kv::KvFormat::Bf16,
        }
    }

    #[cfg(feature = "cuda")]
    fn nvfp4_load_engine(
        dir: &std::path::Path,
        capacity: usize,
        chunk: usize,
        runtime: std::path::PathBuf,
    ) -> anyhow::Result<super::Engine> {
        let settings = nvfp4_gate_settings(runtime);
        let calibrated = super::Engine::calibrate(dir, 0, capacity, Some(chunk), settings.clone())?;
        anyhow::ensure!(
            calibrated.is_none(),
            "Runner FAIL Qwen35Text calibrate returned engine"
        );
        let engine = super::Engine::load(dir, 0, capacity, Some(chunk), settings)?;
        anyhow::ensure!(
            engine.graph.is_some(),
            "Runner FAIL decode graph not captured"
        );
        Ok(engine)
    }

    #[cfg(feature = "cuda")]
    fn nvfp4_st_bf16(
        st: &safetensors::SafeTensors<'_>,
        name: &str,
        shape: &[usize],
    ) -> anyhow::Result<Vec<half::bf16>> {
        use anyhow::ensure;
        let t = st.tensor(name)?;
        ensure!(
            t.dtype() == safetensors::Dtype::BF16 && t.shape() == shape,
            "Runner FAIL fixture {name} shape={:?} dtype={:?} expected={shape:?}",
            t.shape(),
            t.dtype()
        );
        Ok(t.data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_bits(u16::from_le_bytes(*b)))
            .collect())
    }

    #[cfg(feature = "cuda")]
    fn nvfp4_st_f32(
        st: &safetensors::SafeTensors<'_>,
        name: &str,
        shape: &[usize],
    ) -> anyhow::Result<Vec<f32>> {
        use anyhow::ensure;
        let t = st.tensor(name)?;
        ensure!(
            t.dtype() == safetensors::Dtype::F32 && t.shape() == shape,
            "Runner FAIL fixture {name} shape={:?} dtype={:?} expected={shape:?}",
            t.shape(),
            t.dtype()
        );
        Ok(t.data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    #[cfg(feature = "cuda")]
    fn nvfp4_st_u32(st: &safetensors::SafeTensors<'_>, name: &str) -> anyhow::Result<Vec<u32>> {
        use anyhow::ensure;
        let t = st.tensor(name)?;
        ensure!(
            t.dtype() == safetensors::Dtype::I64 && t.shape().len() == 1,
            "Runner FAIL fixture {name} shape={:?} dtype={:?}",
            t.shape(),
            t.dtype()
        );
        t.data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| Ok(u32::try_from(i64::from_le_bytes(*b))?))
            .collect()
    }

    #[cfg(feature = "cuda")]
    #[cfg(feature = "cuda")]
    fn nvfp4_score_cell(
        cell: &str,
        actual: &[f32],
        reference: &[f32],
        tau: (f64, f64),
    ) -> anyhow::Result<usize> {
        let (max_abs, rmse) = crate::verify::max_abs_rmse(cell, actual, reference)?;
        let ok = max_abs <= tau.0 && rmse <= tau.1;
        println!(
            "{} {cell} max_abs={max_abs:.6} tau_max_abs={:.6} rmse={rmse:.6} tau_rmse={:.6}",
            if ok { "PASS" } else { "DEFECT" },
            tau.0,
            tau.1
        );
        Ok(usize::from(!ok))
    }

    #[cfg(feature = "cuda")]
    #[cfg(feature = "cuda")]
    fn nvfp4_scale_ws2(
        engine: &mut super::Engine,
        ws2_name: &str,
        factor: f32,
    ) -> anyhow::Result<[u8; 4]> {
        use crate::backend::cuda::weights::StoredTensor;
        use anyhow::{Context, ensure};
        let s = engine.device.stream.clone();
        let q = engine
            .qwen
            .as_mut()
            .context("Runner FAIL qwen runtime missing")?;
        let StoredTensor::Bytes(slice) = q
            .catalog
            .tensors
            .get_mut(ws2_name)
            .with_context(|| format!("Runner FAIL missing tensor {ws2_name}"))?
        else {
            anyhow::bail!("Runner FAIL {ws2_name} not stored as Bytes");
        };
        let orig_vec = s.clone_dtoh(slice)?;
        ensure!(
            orig_vec.len() == 4,
            "Runner FAIL {ws2_name} byte length != 4"
        );
        let orig: [u8; 4] = [orig_vec[0], orig_vec[1], orig_vec[2], orig_vec[3]];
        let scaled = (f32::from_le_bytes(orig) * factor).to_le_bytes();
        s.memcpy_htod(&scaled, slice)?;
        s.synchronize()?;
        Ok(orig)
    }

    #[cfg(feature = "cuda")]
    fn nvfp4_restore_ws2(
        engine: &mut super::Engine,
        ws2_name: &str,
        orig: [u8; 4],
    ) -> anyhow::Result<()> {
        use crate::backend::cuda::weights::StoredTensor;
        use anyhow::{Context, ensure};
        let s = engine.device.stream.clone();
        let q = engine
            .qwen
            .as_mut()
            .context("Runner FAIL qwen runtime missing")?;
        let StoredTensor::Bytes(slice) = q
            .catalog
            .tensors
            .get_mut(ws2_name)
            .with_context(|| format!("Runner FAIL missing tensor {ws2_name}"))?
        else {
            anyhow::bail!("Runner FAIL {ws2_name} not stored as Bytes");
        };
        s.memcpy_htod(&orig, slice)?;
        s.synchronize()?;
        let verify = s.clone_dtoh(slice)?;
        ensure!(
            verify.as_slice() == orig,
            "Runner FAIL {ws2_name} restore mismatch"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn nvfp4_run_isolated_layer(
        engine: &mut super::Engine,
        layer: usize,
        m: usize,
        use_token_input: bool,
        h_in: &[half::bf16],
    ) -> anyhow::Result<Vec<f32>> {
        use crate::backend::{Head, Input, Mask, Step};
        let hidden = engine.model_spec.hidden as usize;
        anyhow::ensure!(
            h_in.len() == m * hidden,
            "Runner FAIL layer input extent mismatch"
        );
        engine.reset()?;
        let pos: Vec<i32> = (0..m as i32).collect();
        engine.inject_moe_test_positions([&pos, &pos, &pos])?;
        let s = engine.device.stream.clone();
        s.memcpy_htod(&[m as i32], &mut engine.work.length)?;
        s.memcpy_htod(h_in, &mut engine.work.x.slice_mut(..m * hidden))?;
        let step = Step {
            rows: m,
            input: if use_token_input {
                Input::Token
            } else {
                Input::Ids
            },
            head: Head::None,
            mask: Mask::Causal,
        };
        engine.run_layer(layer, step, &mut None)?;
        s.synchronize()?;
        Ok(s.clone_dtoh(&engine.work.x.slice(..m * hidden))?
            .into_iter()
            .map(half::bf16::to_f32)
            .collect())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU window; FF_H3_IMAGE_PE_MODEL, FF_H3_IMAGE_PE_REF_DIR and FLYINGFISH_RUNTIME_DIR required"]
    fn nvfp4_h3_image_pe_layer_and_head_cells_gpu() -> anyhow::Result<()> {
        use super::*;
        use crate::backend::{Head, Input, Mask, Operator, Step};
        use crate::model_spec::Mixer;
        use anyhow::{Context, ensure};
        use std::{env, path::PathBuf};

        ensure!(
            env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let dir = PathBuf::from(
            env::var_os("FF_H3_IMAGE_PE_MODEL").context("FF_H3_IMAGE_PE_MODEL missing")?,
        );
        let ref_dir = PathBuf::from(
            env::var_os("FF_H3_IMAGE_PE_REF_DIR").context("FF_H3_IMAGE_PE_REF_DIR missing")?,
        );
        let runtime = PathBuf::from(
            env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        );
        let bytes = std::fs::read(ref_dir.join("gate_b_cells.safetensors"))?;
        let st = safetensors::SafeTensors::deserialize(&bytes)?;

        let mut engine = nvfp4_load_engine(&dir, 256, 64, runtime.clone())?;
        let hidden = engine.model_spec.hidden as usize;
        let vocab = engine.model_spec.vocab as usize;
        ensure!(
            hidden == 5120
                && vocab == 248_320
                && engine.model_spec.layers[0].mixer == Mixer::Gdn
                && engine.model_spec.layers[3].mixer == Mixer::FullAttention,
            "Runner FAIL unexpected H3-Image-PE geometry"
        );

        let mut defects = 0usize;
        for (layer, prefix, taus) in [
            (
                0usize,
                "l0",
                [
                    (1usize, (0.5f64, 0.007_369_748_523_537_401f64)),
                    (8usize, (0.5f64, 0.005_263_472_828_650_147f64)),
                    (32usize, (1.0f64, 0.010_933_345_252_500_845f64)),
                ],
            ),
            (
                3usize,
                "l3",
                [
                    (1usize, (1.0f64, 0.019_613_759_358_206_92f64)),
                    (8usize, (0.5f64, 0.014_407_169_116_847_11f64)),
                    (32usize, (0.5f64, 0.016_981_050_243_082_985f64)),
                ],
            ),
        ] {
            for (m, tau) in taus {
                let h_in = nvfp4_st_bf16(&st, &format!("{prefix}_in_m{m}"), &[m, hidden])?;
                let h_ref = nvfp4_st_f32(&st, &format!("{prefix}_out_m{m}"), &[m, hidden])?;
                if m == 1 {
                    let got_tok = nvfp4_run_isolated_layer(&mut engine, layer, 1, true, &h_in)?;
                    defects +=
                        nvfp4_score_cell(&format!("{prefix}_out_m1_token"), &got_tok, &h_ref, tau)?;
                }
                let got_ids = nvfp4_run_isolated_layer(&mut engine, layer, m, false, &h_in)?;
                defects += nvfp4_score_cell(&format!("{prefix}_out_m{m}"), &got_ids, &h_ref, tau)?;
            }
        }

        let s = engine.device.stream.clone();
        let head_taus = [
            (1usize, (0.0625f64, 0.010_989_904_723_567_09f64)),
            (8usize, (0.0625f64, 0.010_930_538_381_105_371f64)),
            (32usize, (0.125f64, 0.012_967_681_312_480_682f64)),
        ];
        for (m, tau) in head_taus {
            let h_in = nvfp4_st_bf16(&st, &format!("head_in_m{m}"), &[m, hidden])?;
            let l_ref = nvfp4_st_f32(&st, &format!("head_logits_m{m}"), &[m, vocab])?;
            engine.reset()?;
            let pos: Vec<i32> = (0..m as i32).collect();
            engine.inject_moe_test_positions([&pos, &pos, &pos])?;
            s.memcpy_htod(&[m as i32], &mut engine.work.length)?;
            s.memcpy_htod(&h_in, &mut engine.work.x.slice_mut(..m * hidden))?;
            let step = Step {
                rows: m,
                input: if m == 1 { Input::Token } else { Input::Ids },
                head: Head::Last,
                mask: Mask::Causal,
            };
            engine.qwen_operator(Operator::Head, 0, step, &mut None)?;
            s.synchronize()?;
            let last_got = engine.read_decode_logits_f32()?;
            let last_ref = &l_ref[(m - 1) * vocab..m * vocab];
            defects += nvfp4_score_cell(&format!("head_last_m{m}"), &last_got, last_ref, tau)?;

            ensure!(
                engine
                    .qwen
                    .as_ref()
                    .context("Runner FAIL qwen runtime missing")?
                    .arena
                    .is_none(),
                "Runner FAIL chunk=64 NVFP4 engine allocated a materialization arena"
            );
            let head_ref = engine
                .qwen
                .as_ref()
                .context("Runner FAIL qwen runtime missing")?
                .head
                .context("Runner FAIL NVFP4 head missing")?;
            if m == 8 || m == 32 {
                let out_m = s.alloc_zeros::<bf16>(m * vocab)?;
                engine.blas.linear_typed(
                    crate::op_contract::ExecutionPhase::Prefill,
                    head_ref,
                    matrix(&engine.work.n, &s, 0, m, hidden)?,
                    &mut TensorMut(matrix(&out_m, &s, 0, m, vocab)?),
                )?;
                s.synchronize()?;
                let got_m: Vec<f32> = s
                    .clone_dtoh(&out_m)?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                defects += nvfp4_score_cell(&format!("head_logits_m{m}"), &got_m, &l_ref, tau)?;
            }
        }

        let ws2_ctrl = "model.language_model.layers.0.mlp.down_proj.weight_scale_2";
        let l0_in_m8 = nvfp4_st_bf16(&st, "l0_in_m8", &[8, hidden])?;
        let l0_ref_m8 = nvfp4_st_f32(&st, "l0_out_m8", &[8, hidden])?;
        let l0_m8_tau = (0.5f64, 0.005_263_472_828_650_147f64);
        let orig_ws2 = nvfp4_scale_ws2(&mut engine, ws2_ctrl, 2.0)?;
        let ctrl_res = nvfp4_run_isolated_layer(&mut engine, 0, 8, false, &l0_in_m8);
        nvfp4_restore_ws2(&mut engine, ws2_ctrl, orig_ws2)?;
        let ctrl_got = ctrl_res?;
        let (ctrl_max_abs, ctrl_rmse) =
            crate::verify::max_abs_rmse("qwen.nvfp4.l0.ctrl", &ctrl_got, &l0_ref_m8)?;
        let ctrl_detected = ctrl_rmse > 10.0 * l0_m8_tau.1 && ctrl_max_abs > l0_m8_tau.0;
        defects += usize::from(!ctrl_detected);
        println!(
            "{} GATE_B_CONTROL ws2=2.0x max_abs={ctrl_max_abs:.6} rmse={ctrl_rmse:.6} detected={ctrl_detected}",
            if ctrl_detected { "PASS" } else { "DEFECT" }
        );

        let restored_got = nvfp4_run_isolated_layer(&mut engine, 0, 8, false, &l0_in_m8)?;
        defects += nvfp4_score_cell(
            "l0_out_m8_after_restore",
            &restored_got,
            &l0_ref_m8,
            l0_m8_tau,
        )?;

        println!(
            "{} GATE_B_SUMMARY defects={defects}",
            if defects == 0 { "PASS" } else { "DEFECT" }
        );
        ensure!(defects == 0, "Gate B candidate defects={defects}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU window; FF_H3_IMAGE_PE_MODEL, FF_H3_IMAGE_PE_REF_DIR and FLYINGFISH_RUNTIME_DIR required"]
    fn nvfp4_h3_image_pe_text_and_t2i_gpu() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use std::{env, path::PathBuf};

        ensure!(
            env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let dir = PathBuf::from(
            env::var_os("FF_H3_IMAGE_PE_MODEL").context("FF_H3_IMAGE_PE_MODEL missing")?,
        );
        let ref_dir = PathBuf::from(
            env::var_os("FF_H3_IMAGE_PE_REF_DIR").context("FF_H3_IMAGE_PE_REF_DIR missing")?,
        );
        let runtime = PathBuf::from(
            env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        );
        let bytes = std::fs::read(ref_dir.join("gate_c_text.safetensors"))?;
        let st = safetensors::SafeTensors::deserialize(&bytes)?;

        let mut engine = nvfp4_load_engine(&dir, 5120, 512, runtime)?;
        let vocab = engine.model_spec.vocab as usize;
        let mut defects = 0usize;

        let c1_ids = nvfp4_st_u32(&st, "c1_ids")?;
        let c1_ref = nvfp4_st_f32(&st, "c1_logits", &[vocab])?;
        engine.reset()?;
        engine.prefill(&c1_ids, None)?;
        let c1_got = engine.decode_logits()?;
        defects += nvfp4_score_cell(
            "c1_logits",
            &c1_got,
            &c1_ref,
            (0.375f64, 0.071_592_448_053_410_43f64),
        )?;

        let c2_ids = nvfp4_st_u32(&st, "c2_ids")?;
        let c2_ref = nvfp4_st_f32(&st, "c2_logits", &[vocab])?;
        let c2_ref_gen = nvfp4_st_u32(&st, "c2_gen_ids")?;
        let c2_ref_margins = nvfp4_st_f32(&st, "c2_margins", &[16])?;
        let c2_tau = (0.3125f64, 0.062_559_873_842_800_9f64);

        let mut c2_eager_logits = Vec::with_capacity(16);
        let mut c2_eager_ids = Vec::with_capacity(16);
        let mut c2_eager_margins = Vec::with_capacity(16);
        engine.reset()?;
        let mut tok = engine.prefill(&c2_ids, None)?;
        let step0 = engine.decode_logits()?;
        defects += nvfp4_score_cell("c2_logits", &step0, &c2_ref, c2_tau)?;
        c2_eager_margins.push(crate::verify::top_two("qwen.nvfp4.c2.s0", &step0)?.1);
        c2_eager_logits.push(step0);
        c2_eager_ids.push(tok);
        for _ in 1..16 {
            tok = engine.decode(false, None)?;
            let l = engine.decode_logits()?;
            c2_eager_margins.push(crate::verify::top_two("qwen.nvfp4.c2", &l)?.1);
            c2_eager_logits.push(l);
            c2_eager_ids.push(tok);
        }

        engine.reset()?;
        let mut g_tok = engine.prefill(&c2_ids, None)?;
        let mut c2_graph_ids = vec![g_tok];
        let mut c2_graph_bits = engine
            .decode_logits()?
            .iter()
            .zip(&c2_eager_logits[0])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        for eager_row in c2_eager_logits.iter().skip(1) {
            g_tok = engine.decode(true, None)?;
            c2_graph_ids.push(g_tok);
            let gl = engine.decode_logits()?;
            c2_graph_bits += gl
                .iter()
                .zip(eager_row)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        let c2_graph_ok = c2_graph_bits == 0 && c2_graph_ids == c2_eager_ids;
        defects += usize::from(!c2_graph_ok);
        let c2_step0_qual =
            c2_ref_margins[0] <= (2.0 * c2_tau.0 as f32) || c2_eager_ids[0] == c2_ref_gen[0];
        defects += usize::from(!c2_step0_qual);
        let c2_text = crate::tokenizer::decode(&dir, &c2_eager_ids)?;
        let c2_min_margin = c2_eager_margins
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let c2_zero_margin_steps: Vec<usize> = c2_eager_margins
            .iter()
            .enumerate()
            .filter_map(|(idx, &m)| (m == 0.0).then_some(idx))
            .collect();
        println!(
            "{} c2_decode graph_eager_bits={c2_graph_bits} step0_qual={c2_step0_qual} min_margin={c2_min_margin:.6} zero_margin_steps={c2_zero_margin_steps:?} ids={c2_eager_ids:?} text={c2_text:?}",
            if c2_graph_ok && c2_step0_qual {
                "PASS"
            } else {
                "DEFECT"
            }
        );

        let c3_ids = nvfp4_st_u32(&st, "c3_ids")?;
        let c3_ref_last = nvfp4_st_f32(&st, "c3_last_logits", &[vocab])?;
        let c3_tau = (0.375f64, 0.051_356_795_179_759_065f64);
        let c3_r0_nll = 3.926_017_207_975_613f64;
        let c3_tau_nll = 0.024_222_480_764_762_19f64;

        engine.reset()?;
        engine.prefill(&c3_ids, None)?;
        let c3_prefill_last = engine.decode_logits()?;
        defects += nvfp4_score_cell(
            "c3_last_logits_prefill",
            &c3_prefill_last,
            &c3_ref_last,
            c3_tau,
        )?;

        let (c3_eager_nll, c3_eager_rows, _, _) = forced_prefix(&mut engine, &c3_ids, false, None)?;
        let (c3_graph_nll, _c3_graph_rows, c3_bits, c3_ulp_rows) =
            forced_prefix(&mut engine, &c3_ids, true, Some(&c3_eager_rows))?;
        defects += nvfp4_score_cell(
            "c3_last_logits_forced",
            c3_eager_rows.last().context("Runner FAIL empty c3 rows")?,
            &c3_ref_last,
            c3_tau,
        )?;
        let c3_nll_diff = (c3_graph_nll - c3_r0_nll).abs();
        let c3_ok = c3_bits == 0 && c3_ulp_rows == 0 && c3_nll_diff <= c3_tau_nll;
        defects += usize::from(!c3_ok);
        println!(
            "{} c3_nll eager_nll={c3_eager_nll:.9} graph_nll={c3_graph_nll:.9} r0_nll={c3_r0_nll:.9} abs_diff={c3_nll_diff:.9} tau_nll={c3_tau_nll:.9} graph_eager_bits={c3_bits}",
            if c3_ok { "PASS" } else { "DEFECT" }
        );

        let c4_ids = nvfp4_st_u32(&st, "c4_t2i_ids")?;
        let c4_ref = nvfp4_st_f32(&st, "c4_t2i_logits", &[vocab])?;
        let c4_tau = (1.28125f64, 0.215_598_593_189_485_3f64);
        ensure!(
            c4_ids.len() == 3543,
            "Runner FAIL unexpected c4_t2i_ids length"
        );
        engine.reset()?;
        let mut t2i_tok = engine.prefill(&c4_ids, None)?;
        let c4_got = engine.decode_logits()?;
        defects += nvfp4_score_cell("c4_t2i_logits", &c4_got, &c4_ref, c4_tau)?;
        let mut c4_gen = vec![t2i_tok];
        let mut c4_margins = vec![crate::verify::top_two("qwen.nvfp4.c4.s0", &c4_got)?.1];
        if !engine.model_spec.eos.contains(&t2i_tok) {
            for _ in 1..1536 {
                t2i_tok = engine.decode(true, None)?;
                let l = engine.decode_logits()?;
                c4_margins.push(crate::verify::top_two("qwen.nvfp4.c4", &l)?.1);
                c4_gen.push(t2i_tok);
                if engine.model_spec.eos.contains(&t2i_tok) {
                    break;
                }
            }
        }
        let hit_eos = c4_gen
            .last()
            .is_some_and(|id| engine.model_spec.eos.contains(id));
        let content_len = c4_gen
            .iter()
            .position(|id| engine.model_spec.eos.contains(id))
            .unwrap_or(c4_gen.len());
        let c4_text = crate::tokenizer::decode(&dir, &c4_gen[..content_len])?;
        let parts: Vec<&str> = c4_text.split("</think>").collect();
        let valid_t2i = hit_eos
            && parts.len() == 2
            && !parts[0].trim().is_empty()
            && serde_json::from_str::<serde_json::Value>(parts[1].trim())
                .ok()
                .is_some_and(|v| {
                    v.as_object().is_some_and(|obj| {
                        obj.len() == 2
                            && obj
                                .get("expanded_caption")
                                .and_then(|s| s.as_str())
                                .is_some_and(|s| s.len() >= 40)
                            && obj.get("aspect_ratio").and_then(|s| s.as_str()) == Some("1:1")
                    })
                });
        let text_vision_calls = engine
            .qwen
            .as_ref()
            .context("Runner FAIL qwen runtime missing")?
            .vision_encode_calls;
        let c4_ok = valid_t2i && text_vision_calls == 0;
        defects += usize::from(!c4_ok);
        let c4_min_margin = c4_margins.iter().copied().fold(f64::INFINITY, f64::min);
        let c4_zero_margin_steps: Vec<usize> = c4_margins
            .iter()
            .enumerate()
            .filter_map(|(idx, &m)| (m == 0.0).then_some(idx))
            .collect();
        let json_tail = parts.get(1).map(|s| s.trim()).unwrap_or("");
        println!(
            "{} c4_t2i gen_len={} hit_eos={hit_eos} valid_json={valid_t2i} vision_calls={text_vision_calls} min_margin={c4_min_margin:.6} zero_margin_steps={c4_zero_margin_steps:?} json={json_tail:?}",
            if c4_ok { "PASS" } else { "DEFECT" },
            c4_gen.len()
        );

        let ws2_ctrl = "lm_head.weight_scale_2";
        let orig_ws2 = nvfp4_scale_ws2(&mut engine, ws2_ctrl, -2.0)?;
        let ctrl_res = (|| -> anyhow::Result<(f64, Vec<f32>)> {
            let (nll, rows, _, _) = forced_prefix(&mut engine, &c3_ids, true, None)?;
            Ok((
                nll,
                rows.last().context("Runner FAIL empty ctrl rows")?.clone(),
            ))
        })();
        nvfp4_restore_ws2(&mut engine, ws2_ctrl, orig_ws2)?;
        let (ctrl_nll, ctrl_last) = ctrl_res?;
        let (ctrl_max_abs, ctrl_rmse) =
            crate::verify::max_abs_rmse("qwen.nvfp4.c3.ctrl", &ctrl_last, &c3_ref_last)?;
        let ctrl_nll_diff = (ctrl_nll - c3_r0_nll).abs();
        let ctrl_max_ratio = ctrl_max_abs / c3_tau.0;
        let ctrl_rmse_ratio = ctrl_rmse / c3_tau.1;
        let ctrl_nll_ratio = ctrl_nll_diff / c3_tau_nll;
        let ctrl_detected = ctrl_max_abs >= 10.0 * c3_tau.0
            && ctrl_rmse >= 10.0 * c3_tau.1
            && ctrl_nll_diff >= 10.0 * c3_tau_nll;
        defects += usize::from(!ctrl_detected);
        println!(
            "{} GATE_C_CONTROL plant=lm_head_ws2=-2.0x ctrl_nll={ctrl_nll:.9} nll_diff={ctrl_nll_diff:.9} nll_ratio={ctrl_nll_ratio:.2}x max_abs={ctrl_max_abs:.6} max_abs_ratio={ctrl_max_ratio:.2}x rmse={ctrl_rmse:.6} rmse_ratio={ctrl_rmse_ratio:.2}x detected={ctrl_detected}",
            if ctrl_detected { "PASS" } else { "DEFECT" }
        );

        let (restored_nll, _, _, _) = forced_prefix(&mut engine, &c3_ids, true, None)?;
        let restored_ok = (restored_nll - c3_graph_nll).abs() == 0.0;
        defects += usize::from(!restored_ok);
        println!(
            "{} GATE_C_SUMMARY defects={defects} restored_exact={restored_ok}",
            if defects == 0 { "PASS" } else { "DEFECT" }
        );
        ensure!(defects == 0, "Gate C candidate defects={defects}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU window; FF_H3_IMAGE_PE_MODEL, FF_H3_IMAGE_PE_REF_DIR, FF_H3_IMAGE_PE_MEDIA_DIR and FLYINGFISH_RUNTIME_DIR required"]
    fn nvfp4_h3_image_pe_multimodal_vision_gpu() -> anyhow::Result<()> {
        use crate::serve::image::{Processor, decode_image};
        use crate::vision_input::{ImageGrid, MultimodalInput};
        use anyhow::{Context, ensure};
        use std::{env, path::PathBuf};

        ensure!(
            env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let dir = PathBuf::from(
            env::var_os("FF_H3_IMAGE_PE_MODEL").context("FF_H3_IMAGE_PE_MODEL missing")?,
        );
        let ref_dir = PathBuf::from(
            env::var_os("FF_H3_IMAGE_PE_REF_DIR").context("FF_H3_IMAGE_PE_REF_DIR missing")?,
        );
        let media_dir = PathBuf::from(
            env::var_os("FF_H3_IMAGE_PE_MEDIA_DIR").context("FF_H3_IMAGE_PE_MEDIA_DIR missing")?,
        );
        let runtime = PathBuf::from(
            env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        );
        let bytes = std::fs::read(ref_dir.join("gate_d_mm.safetensors"))?;
        let st = safetensors::SafeTensors::deserialize(&bytes)?;
        let processor = Processor::load(&dir, None)?.context("Runner FAIL processor missing")?;
        let mut engine = nvfp4_load_engine(&dir, 256, 256, runtime)?;
        let vocab = engine.model_spec.vocab as usize;
        let image_token = engine
            .model_spec
            .vision
            .as_ref()
            .context("Runner FAIL vision spec missing")?
            .image_token;

        struct GateDCase {
            ids: Vec<u32>,
            modality: Vec<u8>,
            pixel_values: Vec<f32>,
            grids: Vec<ImageGrid>,
            ref_logits: Vec<f32>,
            logits: Vec<f32>,
            gen_ids: Vec<u32>,
            text: String,
        }
        let mut defects = 0usize;
        let mut case_outputs: Vec<GateDCase> = Vec::new();

        for (tag, file, tau) in [
            ("img_a", "img_a.png", (1.0f64, 0.204_632_093_203_926_83f64)),
            (
                "img_b",
                "img_b.png",
                (2.140_625f64, 0.211_321_968_926_511_8f64),
            ),
        ] {
            let ref_ids = nvfp4_st_u32(&st, &format!("{tag}__input_ids"))?;
            let ref_mod_u32 = nvfp4_st_u32(&st, &format!("{tag}__mm_token_type_ids"))?;
            let ref_mod: Vec<u8> = ref_mod_u32
                .iter()
                .map(|&v| Ok(u8::try_from(v)?))
                .collect::<anyhow::Result<_>>()?;
            let ref_grid_u32 = nvfp4_st_u32(&st, &format!("{tag}__image_grid_thw"))?;
            ensure!(ref_grid_u32.len() == 3, "Runner FAIL invalid grid_thw");
            let ref_grid = ImageGrid {
                t: ref_grid_u32[0],
                h: ref_grid_u32[1],
                w: ref_grid_u32[2],
            };
            let patches = (ref_grid.t * ref_grid.h * ref_grid.w) as usize;
            let ref_pixels =
                nvfp4_st_f32(&st, &format!("{tag}__pixel_values_fp32"), &[patches, 1536])?;
            let ref_logits = nvfp4_st_f32(&st, &format!("{tag}__logits"), &[vocab])?;
            let ref_gen = nvfp4_st_u32(&st, &format!("{tag}__gen_ids"))?;
            let ref_margins = nvfp4_st_f32(&st, &format!("{tag}__margins"), &[32])?;

            let mut unexpanded = Vec::new();
            let mut seen_image = false;
            for (&id, &m) in ref_ids.iter().zip(&ref_mod) {
                if m == 1 {
                    ensure!(id == image_token, "Runner FAIL modality/token mismatch");
                    if !seen_image {
                        unexpanded.push(image_token);
                        seen_image = true;
                    }
                } else {
                    unexpanded.push(id);
                }
            }

            let png_bytes = std::fs::read(media_dir.join(file))?;
            let rgb = decode_image(&png_bytes, Some("image/png"))?;
            let packed = processor.prepare_rgb(&rgb)?;
            let (expanded_ids, prepared) =
                processor.expand(&unexpanded, vec![packed], Vec::new(), 256)?;
            ensure!(
                expanded_ids == ref_ids
                    && prepared.modality_ids == ref_mod
                    && prepared.grids == [ref_grid],
                "Runner FAIL processor expand mismatch for {tag}"
            );
            let (pix_max_abs, _) = crate::verify::max_abs_rmse(
                "qwen.nvfp4.pixels",
                &prepared.pixel_values,
                &ref_pixels,
            )?;
            ensure!(
                pix_max_abs <= 1e-5,
                "Runner FAIL processor pixel_values mismatch for {tag}: max_abs={pix_max_abs}"
            );

            let mm_input = prepared.input(&expanded_ids);
            engine.reset()?;
            let mut tok = engine.prefill_multimodal(&mm_input, None)?;
            let calls_eager = engine
                .qwen
                .as_ref()
                .context("Runner FAIL qwen runtime missing")?
                .vision_encode_calls;
            let got_logits = engine.decode_logits()?;
            defects += nvfp4_score_cell(&format!("{tag}__logits"), &got_logits, &ref_logits, tau)?;

            let mut eager_logits = vec![got_logits.clone()];
            let mut eager_gen = vec![tok];
            let mut eager_margins =
                vec![crate::verify::top_two(&format!("qwen.nvfp4.{tag}.s0"), &got_logits)?.1];
            for _ in 1..32 {
                tok = engine.decode(false, None)?;
                let l = engine.decode_logits()?;
                eager_margins.push(crate::verify::top_two(&format!("qwen.nvfp4.{tag}"), &l)?.1);
                eager_logits.push(l);
                eager_gen.push(tok);
            }

            engine.reset()?;
            let mut g_tok = engine.prefill_multimodal(&mm_input, None)?;
            let calls_graph = engine
                .qwen
                .as_ref()
                .context("Runner FAIL qwen runtime missing")?
                .vision_encode_calls;
            let mut graph_gen = vec![g_tok];
            let mut graph_bits = engine
                .decode_logits()?
                .iter()
                .zip(&eager_logits[0])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            for eager_row in eager_logits.iter().skip(1) {
                g_tok = engine.decode(true, None)?;
                graph_gen.push(g_tok);
                let gl = engine.decode_logits()?;
                graph_bits += gl
                    .iter()
                    .zip(eager_row)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }

            let step0_qual = ref_margins[0] <= (2.0 * tau.0 as f32) || eager_gen[0] == ref_gen[0];
            let calls_ok = calls_eager == 1 && calls_graph == 1;
            let graph_ok = graph_bits == 0 && graph_gen == eager_gen;
            let decoded_text = crate::tokenizer::decode(&dir, &eager_gen)?;
            let text_ok = !decoded_text.trim().is_empty();
            let case_ok = calls_ok && graph_ok && step0_qual && text_ok;
            defects += usize::from(!case_ok);
            let min_margin = eager_margins.iter().copied().fold(f64::INFINITY, f64::min);
            let exact_prefix = eager_gen
                .iter()
                .zip(&ref_gen)
                .take_while(|(a, b)| a == b)
                .count();
            println!(
                "{} {tag}_mm vision_calls={calls_eager},{calls_graph} graph_eager_bits={graph_bits} step0_qual={step0_qual} exact_prefix={exact_prefix}/32 min_margin={min_margin:.6} text={decoded_text:?}",
                if case_ok { "PASS" } else { "DEFECT" }
            );
            case_outputs.push(GateDCase {
                ids: expanded_ids,
                modality: prepared.modality_ids,
                pixel_values: prepared.pixel_values,
                grids: prepared.grids,
                ref_logits,
                logits: got_logits,
                gen_ids: eager_gen,
                text: decoded_text,
            });
        }

        let case_a = &case_outputs[0];
        let case_b = &case_outputs[1];
        let (two_max_abs, two_rmse) =
            crate::verify::max_abs_rmse("qwen.nvfp4.ab.logits", &case_a.logits, &case_b.logits)?;
        let two_media_ok = two_max_abs > 3.0 * 1.0
            && two_rmse > 3.0 * 0.204_632_093_203_926_83
            && case_a.gen_ids != case_b.gen_ids
            && case_a.text != case_b.text;
        defects += usize::from(!two_media_ok);
        println!(
            "{} GATE_D_TWO_MEDIA max_abs={two_max_abs:.6} rmse={two_rmse:.6} distinct_gen={} distinct_text={}",
            if two_media_ok { "PASS" } else { "DEFECT" },
            case_a.gen_ids != case_b.gen_ids,
            case_a.text != case_b.text
        );

        let s = engine.device.stream.clone();
        let orig_norm = {
            let norm_slice = engine
                .weights
                .norm
                .as_ref()
                .context("Runner FAIL final norm missing")?;
            s.clone_dtoh(norm_slice)?
        };
        let flipped_norm: Vec<half::bf16> = orig_norm
            .iter()
            .map(|w| half::bf16::from_f32(-2.0 - w.to_f32()))
            .collect();
        {
            let norm_slice = engine
                .weights
                .norm
                .as_mut()
                .context("Runner FAIL final norm missing")?;
            s.memcpy_htod(&flipped_norm, norm_slice)?;
            s.synchronize()?;
        }
        let ctrl_mm_input = MultimodalInput {
            audio: &[],
            input_ids: &case_a.ids,
            modality_ids: &case_a.modality,
            pixel_values: &case_a.pixel_values,
            grids: &case_a.grids,
        };
        let ctrl_res = (|| -> anyhow::Result<(u32, Vec<f32>)> {
            engine.reset()?;
            let tok = engine.prefill_multimodal(&ctrl_mm_input, None)?;
            let logits = engine.decode_logits()?;
            Ok((tok, logits))
        })();
        {
            let norm_slice = engine
                .weights
                .norm
                .as_mut()
                .context("Runner FAIL final norm missing")?;
            s.memcpy_htod(&orig_norm, norm_slice)?;
            s.synchronize()?;
            let verify = s.clone_dtoh(norm_slice)?;
            ensure!(
                verify
                    .iter()
                    .zip(&orig_norm)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Runner FAIL final norm restore mismatch"
            );
        }
        let (ctrl_tok, ctrl_logits) = ctrl_res?;
        let tau_a = (1.0f64, 0.204_632_093_203_926_83f64);
        let (ctrl_max_abs, ctrl_rmse) = crate::verify::max_abs_rmse(
            "qwen.nvfp4.ctrl.logits",
            &ctrl_logits,
            &case_a.ref_logits,
        )?;
        let ctrl_max_ratio = ctrl_max_abs / tau_a.0;
        let ctrl_rmse_ratio = ctrl_rmse / tau_a.1;
        let ctrl_ok = ctrl_max_abs >= 10.0 * tau_a.0
            && ctrl_rmse >= 10.0 * tau_a.1
            && ctrl_tok != case_a.gen_ids[0];
        defects += usize::from(!ctrl_ok);
        println!(
            "{} GATE_D_CONTROL plant=final_norm_neg max_abs={ctrl_max_abs:.6} max_abs_ratio={ctrl_max_ratio:.2}x rmse={ctrl_rmse:.6} rmse_ratio={ctrl_rmse_ratio:.2}x distinct_step0={}",
            if ctrl_ok { "PASS" } else { "DEFECT" },
            ctrl_tok != case_a.gen_ids[0]
        );

        engine.reset()?;
        let restored_tok = engine.prefill_multimodal(&ctrl_mm_input, None)?;
        let restored_logits = engine.decode_logits()?;
        let restored_bits = restored_logits
            .iter()
            .zip(&case_a.logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let restored_ok = restored_bits == 0 && restored_tok == case_a.gen_ids[0];
        defects += usize::from(!restored_ok);

        println!(
            "{} GATE_D_SUMMARY defects={defects} restored_exact={restored_ok}",
            if defects == 0 { "PASS" } else { "DEFECT" }
        );
        ensure!(defects == 0, "Gate D candidate defects={defects}");
        Ok(())
    }
}
