use super::*;

#[test]
fn qwen35_text_config_inherits_root_tie_word_embeddings_and_rejects_mismatch() -> Result<()> {
    let mut root = serde_json::json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen3_5_text",
            "dtype": "bfloat16",
            "hidden_act": "silu",
            "mamba_ssm_dtype": "float32",
            "attention_bias": false,
            "attn_output_gate": true,
            "attention_dropout": 0.0,
            "hidden_size": 5120,
            "vocab_size": 248320,
            "num_hidden_layers": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 17408,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 248044,
            "use_cache": true,
            "full_attention_interval": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "mlp_only_layers": [],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10]
            }
        }
    });
    let spec = ModelSpec::qwen(&root, &serde_json::Value::Null)?;
    ensure!(
        spec.hidden == 5120 && spec.layers.len() == 4,
        "inherited root tie_word_embeddings spec mismatch"
    );
    root["text_config"]["tie_word_embeddings"] = serde_json::json!(false);
    ModelSpec::qwen(&root, &serde_json::Value::Null)?;
    root["text_config"]["tie_word_embeddings"] = serde_json::json!(true);
    ensure!(
        ModelSpec::qwen(&root, &serde_json::Value::Null).is_err(),
        "mismatched text_config.tie_word_embeddings must error"
    );
    Ok(())
}
