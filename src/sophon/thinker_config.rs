//! DuplexJevVisionForConditionalGeneration config arm.
//! Text RoPE is `rope_parameters`. `ModelSpec::qwen3_vl` is not used.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::model_spec::{equal, exact_keys};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinkerArm {
    pub hidden: u32,
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub intermediate: u32,
    pub vocab: u32,
    pub rms_eps: f32,
    pub mrope_interleaved: bool,
    pub mrope_section: [u32; 3],
    pub rope_theta: f32,
    pub vision_depth: u32,
    pub vision_hidden: u32,
    pub vision_out: u32,
    pub vision_rope_theta: f32,
}

pub fn read_thinker(root: &Value) -> Result<ThinkerArm> {
    exact_keys(
        root,
        &[
            "architectures",
            "dtype",
            "image_token_id",
            "model_type",
            "quantization_config",
            "text_config",
            "tie_word_embeddings",
            "transformers_version",
            "video_token_id",
            "vision_config",
            "vision_end_token_id",
            "vision_start_token_id",
        ],
        "DuplexJev thinker config",
    )?;
    equal(
        root,
        "architectures",
        serde_json::json!(["DuplexJevVisionForConditionalGeneration"]),
    )?;
    equal(root, "model_type", "qwen3_vl".into())?;
    equal(root, "dtype", "bfloat16".into())?;
    equal(root, "tie_word_embeddings", false.into())?;
    let text = root.get("text_config").context("missing text_config")?;
    exact_keys(
        text,
        &[
            "attention_bias",
            "attention_dropout",
            "bos_token_id",
            "dtype",
            "eos_token_id",
            "head_dim",
            "hidden_act",
            "hidden_size",
            "initializer_range",
            "intermediate_size",
            "max_position_embeddings",
            "model_type",
            "num_attention_heads",
            "num_hidden_layers",
            "num_key_value_heads",
            "pad_token_id",
            "rms_norm_eps",
            "rope_parameters",
            "use_cache",
            "vocab_size",
        ],
        "DuplexJev text_config",
    )?;
    ensure!(
        text.get("rope_scaling").is_none(),
        "DuplexJev text_config rope_scaling"
    );
    equal(text, "model_type", "qwen3_vl_text".into())?;
    equal(text, "hidden_act", "silu".into())?;
    equal(text, "dtype", "bfloat16".into())?;
    let rope = text
        .get("rope_parameters")
        .context("missing rope_parameters")?;
    exact_keys(
        rope,
        &[
            "mrope_interleaved",
            "mrope_section",
            "rope_theta",
            "rope_type",
        ],
        "rope_parameters",
    )?;
    equal(rope, "mrope_interleaved", true.into())?;
    equal(rope, "rope_type", "default".into())?;
    let section = u32_triple(rope, "mrope_section")?;
    let head_dim = u32_key(text, "head_dim")?;
    let sum = section[0] + section[1] + section[2];
    ensure!(
        sum * 2 == head_dim,
        "mrope_section sums to {sum} for head_dim {head_dim}"
    );
    let vision = root.get("vision_config").context("missing vision_config")?;
    equal(vision, "hidden_act", "gelu_pytorch_tanh".into())?;
    equal(vision, "model_type", "qwen3_vl_vision".into())?;
    let vision_rope = vision
        .get("rope_parameters")
        .context("missing vision rope_parameters")?;
    exact_keys(
        vision_rope,
        &["rope_theta", "rope_type"],
        "vision rope_parameters",
    )?;
    equal(vision_rope, "rope_type", "axial".into())?;
    let quant = root
        .get("quantization_config")
        .context("missing quantization_config")?;
    exact_keys(
        quant,
        &[
            "config_groups",
            "format",
            "ignore",
            "quant_method",
            "quantization_status",
        ],
        "quantization_config",
    )?;
    equal(quant, "quant_method", "compressed-tensors".into())?;
    equal(quant, "format", "float-quantized".into())?;
    equal(quant, "quantization_status", "compressed".into())?;
    let group = quant
        .pointer("/config_groups/group_0")
        .context("missing quantization group_0")?;
    let weights = group.get("weights").context("missing weight quant")?;
    equal(weights, "num_bits", 8.into())?;
    equal(weights, "type", "float".into())?;
    equal(weights, "strategy", "channel".into())?;
    equal(weights, "symmetric", true.into())?;
    equal(weights, "dynamic", false.into())?;
    let acts = group
        .get("input_activations")
        .context("missing activation quant")?;
    equal(acts, "num_bits", 8.into())?;
    equal(acts, "type", "float".into())?;
    equal(acts, "strategy", "token".into())?;
    equal(acts, "symmetric", true.into())?;
    equal(acts, "dynamic", true.into())?;
    let hidden = u32_key(text, "hidden_size")?;
    let vision_out = u32_key(vision, "out_hidden_size")?;
    ensure!(
        vision_out == hidden,
        "vision out_hidden_size {vision_out} text hidden {hidden}"
    );
    Ok(ThinkerArm {
        hidden,
        layers: u32_key(text, "num_hidden_layers")?,
        heads: u32_key(text, "num_attention_heads")?,
        kv_heads: u32_key(text, "num_key_value_heads")?,
        head_dim,
        intermediate: u32_key(text, "intermediate_size")?,
        vocab: u32_key(text, "vocab_size")?,
        rms_eps: f32_key(text, "rms_norm_eps")?,
        mrope_interleaved: true,
        mrope_section: section,
        rope_theta: f32_key(rope, "rope_theta")?,
        vision_depth: u32_key(vision, "depth")?,
        vision_hidden: u32_key(vision, "hidden_size")?,
        vision_out,
        vision_rope_theta: f32_key(vision_rope, "rope_theta")?,
    })
}

fn u32_key(value: &Value, key: &str) -> Result<u32> {
    let number = value
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing {key}"))?;
    u32::try_from(number).with_context(|| format!("{key} overflows u32"))
}

fn f32_key(value: &Value, key: &str) -> Result<f32> {
    let number = value
        .get(key)
        .and_then(Value::as_f64)
        .with_context(|| format!("missing {key}"))?;
    ensure!(
        number.is_finite() && number > 0.0,
        "unsupported {key}: {number}"
    );
    Ok(number as f32)
}

fn u32_triple(value: &Value, key: &str) -> Result<[u32; 3]> {
    let items = value
        .get(key)
        .and_then(Value::as_array)
        .with_context(|| format!("missing {key}"))?;
    ensure!(items.len() == 3, "{key} length {}", items.len());
    let mut out = [0; 3];
    for (slot, item) in out.iter_mut().zip(items) {
        let number = item.as_u64().with_context(|| format!("{key} entry"))?;
        *slot = u32::try_from(number).with_context(|| format!("{key} overflows u32"))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::read_thinker;
    use crate::model_spec::ModelSpec;
    use crate::sophon::published_config::THINKER_CONFIG;
    use serde_json::{Value, json};

    #[test]
    fn duplex_arm_reads_rope_parameters_and_qwen3_vl_rejects_it() {
        let root: Value = serde_json::from_str(THINKER_CONFIG).unwrap();
        let arm = read_thinker(&root).unwrap();
        assert_eq!(arm.hidden, 5120);
        assert_eq!(arm.layers, 64);
        assert_eq!(arm.heads, 64);
        assert_eq!(arm.kv_heads, 8);
        assert_eq!(arm.head_dim, 128);
        assert_eq!(arm.mrope_section, [24, 20, 20]);
        assert!(arm.mrope_interleaved);
        assert_eq!(arm.rope_theta, 5_000_000.0);
        assert_eq!(arm.vision_depth, 27);
        assert_eq!(arm.vision_hidden, 1152);
        assert_eq!(arm.vision_out, 5120);
        assert_eq!(arm.vision_rope_theta, 10_000.0);
        assert!(ModelSpec::qwen3_vl(&root).is_err());
    }

    #[test]
    fn rope_scaling_and_qwen3vl_architecture_are_rejected() {
        let root: Value = serde_json::from_str(THINKER_CONFIG).unwrap();
        let mut scaled = root.clone();
        let text = scaled
            .get_mut("text_config")
            .unwrap()
            .as_object_mut()
            .unwrap();
        let rope = text.remove("rope_parameters").unwrap();
        text.insert("rope_scaling".into(), rope);
        assert!(read_thinker(&scaled).is_err());
        let mut named = root;
        named["architectures"] = json!(["Qwen3VLForConditionalGeneration"]);
        assert!(read_thinker(&named).is_err());
        assert!(ModelSpec::qwen3_vl(&named).is_err());
    }
}
