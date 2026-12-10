use super::{ExpectedTensor, MappedCheckpoint, TensorScope, projection_scoped, put};
use anyhow::{Context, Result};
use safetensors::Dtype;
use std::collections::BTreeMap;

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

impl MappedCheckpoint {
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

    pub(super) fn glm5_next_dsa(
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
}
