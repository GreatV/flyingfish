use super::*;

#[test]
fn non_llama_accounting_is_rejected_before_loading_weights() -> Result<()> {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(validate_positive_ms("test", bad).is_err());
    }
    assert_eq!(validate_positive_ms("test", 0.25)?, 0.25);

    let dir = std::env::temp_dir().join(format!("ff-bench-accounting-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir)?;
    std::fs::write(
        dir.join("config.json"),
        include_bytes!("../../../tests/data/q38-config.json"),
    )?;
    let mut settings = Settings {
        device: 0,
        capacity: 512,
        dram_gb_s: 1.0,
        gemm_tflops: 1.0,
        chunk: None,
        kernels: backend::Settings {
            tree_builder: backend::TreeBuilder::Waves,
            spec_budget: backend::SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            runtime_dir: None,
            prefix_cache: false,
            device_budget_gib: None,
            kv_format: crate::generate::kv::KvFormat::Bf16,
        },
        steps: 200,
        warmup: 0,
        runs: 1,
        graph: false,
    };
    let non_llama = [
        run(&dir, &[0], &settings),
        profile(&dir, &[0], &settings, Phase::Decode),
    ];
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"llama","hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"vocab_size":1024,"rms_norm_eps":1e-5,"max_position_embeddings":2048,"rope_theta":500000.0,"hidden_act":"silu","tie_word_embeddings":false,"torch_dtype":"bfloat16","eos_token_id":[2]}"#,
    )?;
    settings.kernels.draft_model = Some(std::path::PathBuf::from("draft"));
    let draft_err = check(&dir, &[0], &settings).unwrap_err().to_string();
    let _ = std::fs::remove_dir_all(&dir);
    for result in non_llama {
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains("accounting is not implemented for Qwen35Text"),
            "{error}"
        );
    }
    assert!(draft_err.contains("draft"), "{draft_err}");
    Ok(())
}
