#[test]
fn block_generation_requires_publisher_penalties_and_bounded_state() -> Result<()> {
    let root = serde_json::from_str(include_str!("../tests/fixtures/clover_config.json"))?;
    let generation: Value = serde_json::from_str(include_str!(
        "../tests/fixtures/clover_generation_config.json"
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
    for key in [
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "pad_token_id",
        "eos_token_id",
        "dllm_length_penalty_window",
        "dllm_think_end_token_id",
    ] {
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
    stopped["stop_token_ids"] = serde_json::json!([]);
    ensure!(
        ModelSpec::clover(&root, &stopped)?.eos == policy.eos,
        "empty extra stop set changes EOS"
    );
    for stops in [serde_json::json!([spec.vocab]), serde_json::json!([-1])] {
        stopped["stop_token_ids"] = stops;
        ensure!(
            ModelSpec::clover(&root, &stopped).is_err()
                && BlockGeneration::clover(&root, &stopped).is_err(),
            "accepted invalid Clover stop token"
        );
    }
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
