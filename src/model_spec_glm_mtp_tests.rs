use super::*;

#[test]
fn draft_layer_constants_follow_the_text_config() -> Result<()> {
    let mut root: serde_json::Value =
        serde_json::from_str(include_str!("../tests/data/glm53-flash-config.json"))?;
    let generation = serde_json::Value::Null;
    let published = ModelSpec::glm5_next(&root, &generation)?.glm_mtp_constants()?;
    assert_eq!(published, (2.5, 10.0, 1e-5));
    for (key, value) in [
        ("routed_scaling_factor", 3.5),
        ("swiglu_limit", 7.0),
        ("rms_norm_eps", 2e-5),
    ] {
        root["text_config"][key] = value.into();
    }
    let changed = ModelSpec::glm5_next(&root, &generation)?.glm_mtp_constants()?;
    assert_eq!(changed.0, 3.5, "routed scaling");
    assert_eq!(changed.1, 7.0, "SwiGLU limit");
    assert_eq!(changed.2, 2e-5, "RMS norm eps");
    Ok(())
}
