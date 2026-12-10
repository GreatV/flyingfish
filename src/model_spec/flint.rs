use super::format::{eos, equal, exact_keys, integer_array, positive};
use super::{
    Architecture, ExpertFormat, FfnKind, LayerPlan, LinearFormat, Mixer, ModelSpec, MoeConfig,
    RouterScore,
};
use anyhow::{Context, Result, ensure};
use serde_json::Value;

impl ModelSpec {
    pub fn flint(root: &Value, generation: &Value) -> Result<Self> {
        equal(root, "model_type", "flint".into())?;
        equal(
            root,
            "architectures",
            serde_json::json!(["FlintForCausalLM"]),
        )?;
        exact_keys(
            root,
            &[
                "architectures",
                "attention_bias",
                "attention_dropout",
                "bos_token_id",
                "decoder_sparse_step",
                "eos_token_id",
                "head_dim",
                "hidden_act",
                "hidden_size",
                "initializer_range",
                "intermediate_size",
                "layer_types",
                "max_position_embeddings",
                "model_type",
                "mlp_only_layers",
                "moe_intermediate_size",
                "norm_topk_prob",
                "num_attention_heads",
                "num_experts",
                "num_experts_per_tok",
                "num_hidden_layers",
                "num_key_value_heads",
                "no_rope_layer_indices",
                "output_router_logits",
                "pad_token_id",
                "rms_norm_eps",
                "rope_theta",
                "router_aux_loss_coef",
                "router_score_function",
                "shared_expert_intermediate_size",
                "sliding_window",
                "softmax_type",
                "tie_word_embeddings",
                "torch_dtype",
                "transformers_version",
                "use_cache",
                "use_sliding_window",
                "vocab_size",
            ],
            "flint config",
        )?;
        for (key, value) in [
            ("attention_bias", false.into()),
            ("attention_dropout", 0.0.into()),
            ("bos_token_id", 150000.into()),
            ("decoder_sparse_step", 1.into()),
            ("hidden_act", "silu".into()),
            ("initializer_range", 0.02.into()),
            ("norm_topk_prob", true.into()),
            ("output_router_logits", false.into()),
            ("pad_token_id", 150001.into()),
            ("router_aux_loss_coef", 0.0005.into()),
            ("router_score_function", "sigmoid".into()),
            ("softmax_type", "learnable".into()),
            ("tie_word_embeddings", false.into()),
            ("torch_dtype", "bfloat16".into()),
            ("transformers_version", "5.12.1".into()),
            ("use_cache", true.into()),
            ("use_sliding_window", true.into()),
        ] {
            equal(root, key, value)?;
        }
        let hidden = positive(root, "hidden_size")?;
        let head_dim = positive(root, "head_dim")?;
        let q_heads = positive(root, "num_attention_heads")?;
        let kv_heads = positive(root, "num_key_value_heads")?;
        let rope_theta = root
            .get("rope_theta")
            .and_then(Value::as_f64)
            .context("missing/invalid rope_theta")?;
        ensure!(
            [
                hidden,
                positive(root, "intermediate_size")?,
                positive(root, "max_position_embeddings")?,
                positive(root, "vocab_size")?,
                head_dim,
                q_heads,
                kv_heads,
            ] == [2048, 6144, 262144, 150144, 128, 32, 4]
                && rope_theta == 10000.0,
            "unsupported Flint attention geometry"
        );
        ensure!(
            q_heads.is_multiple_of(kv_heads),
            "Flint Q heads are not a multiple of KV heads"
        );
        let depth = positive(root, "num_hidden_layers")?;
        ensure!(depth == 49, "unsupported Flint depth {depth}");
        let sliding_window = positive(root, "sliding_window")?;
        ensure!(
            sliding_window == 513,
            "unsupported sliding_window {sliding_window}"
        );
        equal(root, "mlp_only_layers", serde_json::json!([0, 1]))?;
        let no_rope = integer_array(root, "no_rope_layer_indices", depth)?;
        ensure!(
            no_rope == [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48],
            "unsupported Flint no-rope layer set"
        );
        let types = root
            .get("layer_types")
            .and_then(Value::as_array)
            .context("missing/invalid layer_types")?;
        ensure!(types.len() == depth as usize, "invalid layer_types length");
        let mut layers = Vec::with_capacity(types.len());
        for (i, kind) in types.iter().enumerate() {
            let full = no_rope.contains(&(i as u32));
            let expected = if full {
                "full_attention"
            } else {
                "sliding_attention"
            };
            ensure!(
                kind.as_str() == Some(expected),
                "unsupported Flint layer type at {i}: {kind:?}"
            );
            layers.push(LayerPlan {
                geometry: None,
                mixer: Mixer::FullAttention,
                state_index: u32::try_from(i).context("Flint layer index overflows u32")?,
                rope: !full,
                sliding_window: (!full).then_some(sliding_window),
                ffn: if i < 2 { FfnKind::Dense } else { FfnKind::Moe },
            });
        }
        let moe = MoeConfig {
            experts: positive(root, "num_experts")?,
            experts_per_tok: positive(root, "num_experts_per_tok")?,
            expert_intermediate: positive(root, "moe_intermediate_size")?,
            shared_intermediate: positive(root, "shared_expert_intermediate_size")?,
            score: RouterScore::Sigmoid,
            shared_gate: false,
        };
        ensure!(
            [
                moe.experts,
                moe.experts_per_tok,
                moe.expert_intermediate,
                moe.shared_intermediate
            ] == [256, 6, 512, 1024],
            "unsupported Flint MoE geometry"
        );
        let eps = root
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .context("missing/invalid rms_norm_eps")?;
        ensure!(eps == 1e-6, "unsupported rms_norm_eps {eps}");
        let vocab = positive(root, "vocab_size")?;
        let eos_value = generation
            .get("eos_token_id")
            .filter(|x| !x.is_null())
            .or_else(|| root.get("eos_token_id"))
            .context("missing Flint EOS")?;
        Ok(Self {
            abi_version: 1,
            architecture: Architecture::Flint,
            hidden,
            intermediate: positive(root, "intermediate_size")?,
            vocab,
            q_heads,
            kv_heads,
            head_dim,
            q_width: q_heads * head_dim,
            max_position: positive(root, "max_position_embeddings")?,
            rms_eps: eps as f32,
            rope_theta: rope_theta as f32,
            rotary_dim: head_dim,
            linear_format: LinearFormat::Bf16,
            expert_format: Some(ExpertFormat::Bf16Separate),
            eos: eos(eos_value, vocab)?,
            layers,
            moe: Some(moe),
            gdn: None,
            glm5_next: None,
            deepseek_v41: None,
            logit_softcap: None,
            per_layer_input: None,
            audio: None,
            mtp_layers: 0,
            canvas_length: None,
            diffusion: None,
            vision: None,
        })
    }
}
