use super::format::{equal, exact_keys, integer, positive, u32_list};
use super::qwen::TextGeometry;
use super::{Architecture, ExpertFormat, LinearFormat, ModelSpec};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fs, path::Path};

#[derive(Clone, Debug)]
pub struct BlockGeneration {
    pub rows: u32,
    pub vocab: u32,
    pub mask: u32,
    pub pad: u32,
    pub eos: Vec<u32>,
    pub presence: f32,
    pub frequency: f32,
    pub repetition: f64,
    pub length_bias: f32,
    pub length_start: u32,
    pub length_window: u32,
    pub close_bias: f32,
    pub close_start: u32,
    pub close_window: u32,
    pub close_token: u32,
    pub threshold: f32,
    pub max_new_tokens: u32,
    pub capacity: u32,
}

impl BlockGeneration {
    pub fn read(directory: &Path) -> Result<Self> {
        let root = serde_json::from_slice(&fs::read(directory.join("config.json"))?)?;
        let generation =
            serde_json::from_slice(&fs::read(directory.join("generation_config.json"))?)?;
        Self::clover(&root, &generation)
    }

    pub fn clover(root: &Value, generation: &Value) -> Result<Self> {
        ensure!(
            generation.get("eos_token_id").is_some_and(|v| !v.is_null()),
            "missing generation EOS"
        );
        let spec = ModelSpec::clover(root, generation)?;
        for (key, value) in [
            ("do_sample", false.into()),
            ("use_cache", true.into()),
            ("temperature", 1.0.into()),
            ("top_k", Value::Null),
            ("top_p", 1.0.into()),
        ] {
            equal(generation, key, value)?;
        }
        let number = |value: &Value, key: &str| -> Result<f32> {
            let number = value
                .get(key)
                .and_then(Value::as_f64)
                .with_context(|| format!("missing/invalid {key}"))? as f32;
            ensure!(number.is_finite(), "nonfinite {key}");
            Ok(number)
        };
        let policy = Self {
            rows: positive(root, "block_size")?,
            vocab: spec.vocab,
            mask: integer(root, "mask_token_id")?,
            pad: integer(generation, "pad_token_id")?,
            eos: spec.eos,
            presence: number(generation, "presence_penalty")?,
            frequency: number(generation, "frequency_penalty")?,
            repetition: generation
                .get("repetition_penalty")
                .and_then(Value::as_f64)
                .context("missing/invalid repetition_penalty")?,
            length_bias: number(generation, "dllm_length_penalty")?,
            length_start: integer(generation, "dllm_length_penalty_start")?,
            length_window: positive(generation, "dllm_length_penalty_window")?,
            close_bias: number(generation, "dllm_think_end_bias")?,
            close_start: integer(generation, "dllm_think_end_start")?,
            close_window: positive(generation, "dllm_think_end_window")?,
            close_token: integer(generation, "dllm_think_end_token_id")?,
            threshold: number(&root["denoising_config"], "threshold")?,
            max_new_tokens: positive(generation, "max_new_tokens")?,
            capacity: spec.max_position,
        };
        policy.validate()?;
        Ok(policy)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.rows > 0
                && self.rows <= 32
                && self.vocab > 1
                && self
                    .rows
                    .checked_mul(self.vocab)
                    .is_some_and(|n| n <= i32::MAX as u32)
                && self.vocab <= i32::MAX as u32
                && self.capacity <= (1 << 24)
                && self.max_new_tokens > 0
                && self.max_new_tokens <= self.capacity,
            "block generation geometry/capacity mismatch"
        );
        ensure!(
            [self.mask, self.pad, self.close_token]
                .iter()
                .all(|&id| id < self.vocab)
                && !self.eos.is_empty()
                && self.eos.iter().all(|&id| id < self.vocab),
            "block generation token outside vocabulary"
        );
        ensure!(
            [self.presence, self.frequency]
                .iter()
                .all(|x| x.is_finite() && (-2.0..=2.0).contains(x))
                && self.repetition.is_finite()
                && self.repetition > 0.0
                && self.repetition <= 2.0
                && [self.length_bias, self.close_bias]
                    .iter()
                    .all(|x| x.is_finite() && *x >= 0.0)
                && self.length_window > 0
                && self.close_window > 0
                && self.threshold.is_finite()
                && (0.0..=1.0).contains(&self.threshold),
            "block generation penalty/ramp range mismatch"
        );
        Ok(())
    }
}

impl ModelSpec {
    pub fn clover(root: &Value, generation: &Value) -> Result<Self> {
        exact_keys(
            root,
            &[
                "architectures",
                "auto_map",
                "attention_bias",
                "attention_dropout",
                "attn_output_gate",
                "block_size",
                "bos_token_id",
                "dtype",
                "eos_token_id",
                "full_attention_interval",
                "head_dim",
                "hidden_act",
                "hidden_size",
                "initializer_range",
                "layer_types",
                "linear_conv_kernel_dim",
                "linear_key_head_dim",
                "linear_num_key_heads",
                "linear_num_value_heads",
                "linear_value_head_dim",
                "mamba_ssm_dtype",
                "mask_token_id",
                "max_position_embeddings",
                "model_type",
                "moe_block_coreset_enabled",
                "moe_block_coreset_top_p",
                "moe_intermediate_size",
                "num_attention_heads",
                "num_experts",
                "num_experts_per_tok",
                "num_hidden_layers",
                "num_key_value_heads",
                "output_router_logits",
                "pad_token_id",
                "partial_rotary_factor",
                "rms_norm_eps",
                "rope_parameters",
                "shared_expert_intermediate_size",
                "tie_word_embeddings",
                "use_cache",
                "vocab_size",
                "transformers_version",
                "num_shared_experts",
                "attention_backend",
                "denoising_config",
            ],
            "Clover config",
        )?;
        equal(
            root,
            "architectures",
            serde_json::json!(["CloverMoeModelLM"]),
        )?;
        equal(
            root,
            "auto_map",
            serde_json::json!({
                "AutoConfig": "configuration_clover_moe.CloverMoeConfig",
                "AutoModel": "modeling_clover_moe.CloverMoeModel",
                "AutoModelForCausalLM": "modeling_clover_moe.CloverMoeModelLM"
            }),
        )?;
        for (key, value) in [
            ("block_size", 32.into()),
            ("mask_token_id", 151669.into()),
            ("num_shared_experts", 1.into()),
            ("moe_block_coreset_enabled", true.into()),
            ("moe_block_coreset_top_p", 0.9.into()),
            ("use_cache", true.into()),
            ("dtype", "bfloat16".into()),
            ("attention_backend", "sdpa".into()),
            (
                "denoising_config",
                serde_json::json!({"algorithm":"low_confidence", "threshold":0.95}),
            ),
        ] {
            equal(root, key, value)?;
        }
        let text = TextGeometry::read(root, "clover_moe")?;
        ensure!(
            [
                text.gdn.key_heads,
                text.gdn.value_heads,
                text.gdn.key_head_dim,
                text.gdn.value_head_dim,
                text.gdn.conv_kernel
            ] == [16, 32, 128, 128, 4]
                && text.head_dim == 256
                && text.rotary_dim == 64
                && integer(root, "mask_token_id")? < text.vocab,
            "unsupported Clover mixer geometry"
        );
        let mut spec = Self::from_text(
            Architecture::Clover,
            text,
            root,
            generation,
            None,
            LinearFormat::Bf16,
            Some(ExpertFormat::Bf16),
        )?;
        if generation.get("stop_token_ids").is_some() {
            let stops = u32_list(generation, "stop_token_ids")?;
            ensure!(
                stops.iter().all(|&id| id < spec.vocab),
                "Clover stop token outside vocabulary"
            );
            spec.eos.extend(stops);
            spec.eos.sort_unstable();
            spec.eos.dedup();
        }
        Ok(spec)
    }
}
