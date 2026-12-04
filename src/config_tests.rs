use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn read_json(value: &serde_json::Value) -> Result<Config> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "flyingfish-config-test-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("config.json"), serde_json::to_vec(value)?)?;
    let res = Config::read(&dir);
    let _ = fs::remove_dir_all(&dir);
    res
}

fn base_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "llama",
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 1000,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "rope_scaling": null,
        "hidden_act": "silu",
        "tie_word_embeddings": false,
        "torch_dtype": "bfloat16",
        "eos_token_id": [1, 2]
    })
}

#[test]
fn config_read_rejects_overflow_zero_max_pos_and_empty_eos() -> Result<()> {
    let valid = read_json(&base_config())?;
    assert_eq!(valid.kv_dim(), 256);
    assert_eq!(valid.qkv_dim(), 1536);

    let mut zero_pos = base_config();
    zero_pos["max_position_embeddings"] = serde_json::json!(0);
    assert!(read_json(&zero_pos).is_err());

    let mut empty_eos = base_config();
    empty_eos["eos_token_id"] = serde_json::json!([]);
    assert!(read_json(&empty_eos).is_err());

    let mut overflow_heads = base_config();
    overflow_heads["num_attention_heads"] = serde_json::json!((1usize << 57) + 1);
    overflow_heads["num_key_value_heads"] = serde_json::json!(1);
    overflow_heads["hidden_size"] = serde_json::json!(128);
    assert!(read_json(&overflow_heads).is_err());
    Ok(())
}
