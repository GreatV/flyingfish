use super::super::*;
use super::{CHUNK_ALIGNMENT, all_layers, debug_name, default_chunk, norm_mode};
use crate::backend::cuda::contracts::view;
use crate::backend::cuda::cubin;
use crate::backend::cuda::decode::{
    CausalDecodeD512, CausalDecodeD512Input, GqaDecodeInput, RingDecode, RingDecodeInput,
    SlidingWindow,
};
use crate::backend::cuda::dsa::{
    DsaAppendInput, DsaAttentionInput, DsaIndexInput, DsaIndexOutput, DsaPlan,
};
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
use crate::backend::gpu::LaunchConfig;
use crate::backend::gpu::{CudaFunction, DevicePtr};
use crate::backend::{HcLayerWeights, HcRuntime, HcSublayerWeights};
use crate::checkpoint::glm5_next;
use crate::gdn_plan::GdnPolicy;
use crate::work_layout::DsaRowLayout;
use crate::{
    linear_plan::LayerDequantPlan,
    model_spec::Mixer,
    op_contract::{AttentionLimits, ExecutionPhase, FullAttentionSpec, GdnSpec},
};
use std::collections::BTreeSet;

use super::*;

pub(super) fn require_qwen35_geometry(spec: &crate::model_spec::ModelSpec) -> Result<()> {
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
pub(super) fn require_glm_geometry(spec: &crate::model_spec::ModelSpec) -> Result<()> {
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
pub(super) fn require_flint_geometry(spec: &crate::model_spec::ModelSpec) -> Result<()> {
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
pub(super) fn require_gemma_geometry(spec: &crate::model_spec::ModelSpec) -> Result<()> {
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
