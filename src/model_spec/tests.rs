use super::*;

#[test]
fn block_generation_requires_publisher_penalties_and_bounded_state() -> Result<()> {
    let root = serde_json::from_str(include_str!("../../tests/fixtures/clover_config.json"))?;
    let generation: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/clover_generation_config.json"
    ))?;
    let policy = BlockGeneration::clover(&root, &generation)?;
    ensure!(
        policy.presence == 0.9
            && policy.frequency == 0.0
            && policy.repetition == 1.05
            && policy.length_start == 8192
            && policy.length_window == 8192
            && policy.close_start == 4096
            && policy.close_window == 4096
            && policy.close_token == 248069
            && policy.mask == 151669
            && policy.eos == [248044, 248046]
            && policy.threshold == 0.95,
        "publisher generation definition differs"
    );
    for key in ["presence_penalty", "eos_token_id"] {
        let mut missing = generation.clone();
        missing.as_object_mut().unwrap().remove(key);
        ensure!(
            BlockGeneration::clover(&root, &missing).is_err(),
            "accepted missing {key}"
        );
    }
    let mut stopped = generation.clone();
    stopped["stop_token_ids"] = serde_json::json!([17, 248044, 17]);
    let spec = ModelSpec::clover(&root, &stopped)?;
    let stopped_policy = BlockGeneration::clover(&root, &stopped)?;
    ensure!(
        spec.eos == [17, 248044, 248046]
            && stopped_policy.eos == spec.eos
            && spec.config().eos_token_id == spec.eos,
        "Clover sampler and host generation stop sets differ"
    );
    stopped["stop_token_ids"] = serde_json::json!([spec.vocab]);
    ensure!(
        ModelSpec::clover(&root, &stopped).is_err()
            && BlockGeneration::clover(&root, &stopped).is_err(),
        "accepted invalid Clover stop token"
    );
    let mut invalid = policy;
    invalid.rows = 33;
    ensure!(
        invalid.validate().is_err(),
        "accepted block beyond warp extent"
    );
    invalid.rows = 32;
    invalid.close_token = invalid.vocab;
    ensure!(invalid.validate().is_err(), "accepted count-table overflow");
    Ok(())
}

#[test]
fn full_layer_rope_table_rotates_at_the_rotary_dim() -> Result<()> {
    let root: Value = serde_json::from_str(include_str!(
        "../../tests/data/diffusiongemma-26b-a4b-config.json"
    ))?;
    let spec = ModelSpec::diffusion_gemma(
        &root,
        &serde_json::json!({
            "max_denoising_steps": 48,
            "t_min": 0.4,
            "t_max": 0.8,
            "confidence_threshold": 0.005,
            "sampler_config": {"entropy_bound": 0.1},
            "pad_token_id": 0,
        }),
    )?;
    let full = spec
        .layers
        .iter()
        .find_map(|l| l.geometry.filter(|g| g.head_dim == 512))
        .context("full geometry missing")?;
    let table = full.rope.table(512, 8)?;
    let got = f64::from(table[512 + 17].to_f32());
    let expect = (1_000_000.0f64).powf(-17.0 / 256.0).cos();
    ensure!(
        (got - expect).abs() < 1e-2,
        "full rope pair 17: table cos {got} vs proportional form {expect}"
    );
    ensure!(
        (got - (1_000_000.0f64).powf(-17.0 / 64.0).cos()).abs() > 1e-3,
        "full rope pair 17 matches rotary-dim-exponent form"
    );
    ensure!(
        table[512 + 64].to_f32() == 1.0,
        "pairs beyond the rotary dim must not rotate"
    );
    Ok(())
}

#[test]
fn qwen35_and_glm_config_inheritance_and_constants() -> Result<()> {
    let mut q38: Value = serde_json::from_str(include_str!("../../tests/data/q38-config.json"))?;
    q38["text_config"]
        .as_object_mut()
        .unwrap()
        .remove("tie_word_embeddings");
    let spec = ModelSpec::qwen(&q38, &Value::Null)?;
    ensure!(
        spec.hidden == 5120 && spec.layers.len() == 64,
        "inherited root tie_word_embeddings spec mismatch"
    );
    q38["text_config"]["tie_word_embeddings"] = Value::Bool(true);
    ensure!(
        ModelSpec::qwen(&q38, &Value::Null).is_err(),
        "mismatched text_config.tie_word_embeddings must error"
    );

    q38["vision_config"]["model_type"] = "qwen3_5_vision".into();
    q38["text_config"]["hidden_size"] = 4096u32.into();
    q38["vision_config"]["out_hidden_size"] = 4096u32.into();
    let good = VisionConfig::from_root(&q38)?.context("vision missing")?;
    assert_eq!(good.output, 4096);
    q38["vision_config"]["out_hidden_size"] = 5120u32.into();
    assert!(VisionConfig::from_root(&q38).is_err());

    let mut glm: Value =
        serde_json::from_str(include_str!("../../tests/data/glm53-flash-config.json"))?;
    for (key, value) in [
        ("routed_scaling_factor", 3.5),
        ("swiglu_limit", 7.0),
        ("rms_norm_eps", 2e-5),
    ] {
        glm["text_config"][key] = value.into();
    }
    assert_eq!(
        ModelSpec::glm5_next(&glm, &Value::Null)?.glm_mtp_constants()?,
        (3.5, 7.0, 2e-5)
    );
    Ok(())
}
