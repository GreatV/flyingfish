use super::format::{eos, equal, positive};
use super::{Architecture, FfnKind, LayerPlan, LinearFormat, Mixer, ModelSpec};
use anyhow::{Context, Result, ensure};
use serde_json::Value;

impl ModelSpec {
    pub fn loopvl(root: &Value, generation: &Value) -> Result<Self> {
        equal(root, "model_type", "loopvl".into())?;
        equal(
            root,
            "architectures",
            serde_json::json!(["LoopVLForConditionalGeneration"]),
        )?;
        equal(root, "format_version", 2.into())?;
        ensure!(
            root.get("quantization_config").is_none(),
            "LoopVL requires published BF16/F32 tensors"
        );
        equal(
            root,
            "component_dtypes",
            serde_json::json!({"vision":"bfloat16", "language":"bfloat16", "projector":"float32", "visual_gate":"float32", "visual_anchor":"float32"}),
        )?;
        let t = root.get("text_config").context("missing text_config")?;
        for (key, value) in [
            ("model_type", "hrm_text".into()),
            ("dtype", "bfloat16".into()),
            ("hidden_act", "silu".into()),
            ("prefix_lm", true.into()),
            ("tie_word_embeddings", false.into()),
            ("attention_bias", false.into()),
            ("mlp_bias", false.into()),
            ("use_cache", false.into()),
            ("architectures", serde_json::json!(["HrmTextForCausalLM"])),
        ] {
            equal(t, key, value)?;
        }
        for (key, value) in [
            ("hidden_size", 1536),
            ("intermediate_size", 4096),
            ("vocab_size", 65536),
            ("num_attention_heads", 12),
            ("num_key_value_heads", 12),
            ("head_dim", 128),
            ("H_cycles", 2),
            ("L_cycles", 3),
            ("num_layers_per_stack", 16),
            ("num_hidden_layers", 128),
            ("max_position_embeddings", 8192),
            ("bos_token_id", 6),
            ("eos_token_id", 11),
            ("pad_token_id", 5),
        ] {
            equal(t, key, value.into())?;
        }
        for (key, value) in [
            ("rms_norm_eps", 1e-6),
            ("rope_theta", 10000.0),
            ("embedding_scale", 39.191835884530846),
            ("attention_dropout", 0.0),
        ] {
            ensure!(
                t.get(key).and_then(Value::as_f64) == Some(value),
                "unsupported LoopVL {key}"
            );
        }
        equal(
            t,
            "rope_parameters",
            serde_json::json!({"rope_type":"yarn", "rope_theta":10000, "factor":2, "original_max_position_embeddings":4096, "beta_fast":32, "beta_slow":1}),
        )?;
        let language = &root["loopvl_config"]["language"];
        for key in [
            "hidden_size",
            "num_attention_heads",
            "head_dim",
            "H_cycles",
            "L_cycles",
            "rope_theta",
            "rope_parameters",
            "max_position_embeddings",
        ] {
            ensure!(
                language.get(key) == t.get(key),
                "LoopVL language/text_config mismatch: {key}"
            );
        }
        let v = root.get("vision_config").context("missing vision_config")?;
        equal(v, "model_type", "penguinvl_vision_encoder".into())?;
        for (key, value) in [
            ("hidden_size", 1024),
            ("intermediate_size", 3072),
            ("num_hidden_layers", 28),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 8),
            ("head_dim", 128),
            ("patch_size", 14),
            ("num_channels", 3),
        ] {
            equal(v, key, value.into())?;
        }
        let eos_value = generation
            .get("eos_token_id")
            .filter(|v| !v.is_null())
            .unwrap_or(&t["eos_token_id"]);
        Ok(Self {
            abi_version: 1,
            architecture: Architecture::LoopVl,
            hidden: positive(t, "hidden_size")?,
            intermediate: positive(t, "intermediate_size")?,
            vocab: positive(t, "vocab_size")?,
            q_heads: positive(t, "num_attention_heads")?,
            kv_heads: positive(t, "num_key_value_heads")?,
            head_dim: positive(t, "head_dim")?,
            q_width: 1536,
            max_position: positive(t, "max_position_embeddings")?,
            rms_eps: 1e-6,
            rope_theta: 10000.0,
            rotary_dim: 128,
            linear_format: LinearFormat::Bf16,
            expert_format: None,
            eos: eos(eos_value, 65536)?,
            layers: (0..128)
                .map(|state_index| LayerPlan {
                    geometry: None,
                    mixer: Mixer::FullAttention,
                    state_index,
                    rope: true,
                    sliding_window: None,
                    ffn: FfnKind::Dense,
                })
                .collect(),
            moe: None,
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
