use super::*;

#[test]
fn fixture_integrity_rejects_altered_input() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "flyingfish-replay-fixture-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        let fixture = root.join("fixture.safetensors");
        let original = b"qualified fixture";
        std::fs::write(&fixture, original)?;
        let request: Request = serde_json::from_value(serde_json::json!({
            "schema":"m6-replay-request-v1", "fixture_file":"fixture.safetensors",
            "fixture_sha256":crate::prefix_state::sha256(original),
            "prompt_id":"fixture", "fixture_budget":16, "engine_budget":16,
            "vocab_size":32, "hidden_size":16, "input_ids":[1],
            "target_layer_ids":[1,10,20,30,39], "rounds":[]
        }))?;
        assert_eq!(
            request.fixture(&root.join("request.json"))?,
            fixture.canonicalize()?
        );
        std::fs::write(&fixture, b"qualifiee fixture")?;
        assert!(request.fixture(&root.join("request.json")).is_err());
        eprintln!("PASS replay_fixture_integrity original=accepted altered=rejected");
        Ok(())
    })();
    std::fs::remove_dir_all(root)?;
    result
}

#[test]
fn bitwise_f32_eq_rejects_empty_length_mismatch_and_signed_zero() {
    assert!(bitwise_f32_eq(&[1.0, -2.5], &[1.0, -2.5]));
    assert!(!bitwise_f32_eq(&[], &[]));
    assert!(!bitwise_f32_eq(&[1.0], &[1.0, 2.0]));
    assert!(!bitwise_f32_eq(&[1.0, 2.0], &[1.0]));
    assert!(!bitwise_f32_eq(&[0.0], &[-0.0]));
}
