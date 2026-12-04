use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs, path::Path};

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_scaling: Option<serde_json::Value>,
    pub hidden_act: String,
    pub tie_word_embeddings: bool,
    pub torch_dtype: String,
    #[serde(deserialize_with = "eos_ids")]
    pub eos_token_id: Vec<u32>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
}

fn eos_ids<'de, D>(d: D) -> std::result::Result<Vec<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let value = serde_json::Value::deserialize(d)?;
    let values = match value {
        serde_json::Value::Array(a) => a,
        v @ serde_json::Value::Number(_) => vec![v],
        _ => return Err(D::Error::custom("EOS must be an integer or array")),
    };
    values
        .iter()
        .map(|v| {
            let n = v
                .as_u64()
                .ok_or_else(|| D::Error::custom("EOS must be an unsigned integer"))?;
            u32::try_from(n).map_err(|_| D::Error::custom("EOS outside u32"))
        })
        .collect()
}

impl Config {
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let c: Self = serde_json::from_slice(
            &fs::read(&path).with_context(|| format!("read {}", path.display()))?,
        )?;
        ensure!(c.model_type == "llama", "model_type must be llama");
        ensure!(c.torch_dtype == "bfloat16", "torch_dtype must be bfloat16");
        ensure!(c.hidden_act == "silu", "hidden_act must be silu");
        ensure!(!c.tie_word_embeddings, "tie_word_embeddings must be false");
        ensure!(
            !c.attention_bias && !c.mlp_bias,
            "projection biases are unsupported"
        );
        ensure!(c.rope_scaling.is_none(), "rope_scaling is unsupported");
        ensure!(c.head_dim == 128, "attention head_dim must be 128");
        ensure!(
            c.num_key_value_heads > 0
                && c.num_attention_heads.is_multiple_of(c.num_key_value_heads),
            "invalid GQA head counts"
        );
        ensure!(
            c.num_attention_heads.checked_mul(c.head_dim) == Some(c.hidden_size),
            "hidden_size does not match heads * head_dim"
        );
        ensure!(
            c.hidden_size > 0
                && c.intermediate_size > 0
                && c.vocab_size > 0
                && c.num_hidden_layers > 0
                && c.max_position_embeddings > 0,
            "zero model dimension"
        );
        let kv_dim = c
            .num_key_value_heads
            .checked_mul(c.head_dim)
            .context("kv_dim overflows")?;
        ensure!(
            kv_dim
                .checked_mul(2)
                .and_then(|two_kv| c.hidden_size.checked_add(two_kv))
                .is_some(),
            "qkv_dim overflows"
        );
        ensure!(
            c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.0
                && c.rope_theta.is_finite()
                && c.rope_theta > 0.0,
            "invalid norm epsilon or rope theta"
        );
        ensure!(!c.eos_token_id.is_empty(), "EOS token list is empty");
        ensure!(
            c.eos_token_id.iter().all(|&x| (x as usize) < c.vocab_size),
            "EOS outside vocabulary"
        );
        Ok(c)
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
    pub fn qkv_dim(&self) -> usize {
        self.hidden_size + 2 * self.kv_dim()
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
