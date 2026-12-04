use super::*;

fn q38_spec() -> ModelSpec {
    ModelSpec::qwen(
        &serde_json::from_str(include_str!("../tests/data/q38-config.json")).unwrap(),
        &serde_json::Value::Null,
    )
    .unwrap()
}

fn glm53_spec() -> ModelSpec {
    ModelSpec::glm5_next(
        &serde_json::from_str(include_str!("../tests/data/glm53-flash-config.json")).unwrap(),
        &serde_json::json!({"eos_token_id": [154820, 154827, 154829]}),
    )
    .unwrap()
}

#[test]
fn row_work_spec_computes_known_models_and_rejects_width_overflow() -> Result<()> {
    let q38 = RowWorkSpec::new(&q38_spec())?;
    assert!(q38.row_bytes()? > 0);
    let glm = RowWorkSpec::new(&glm53_spec())?;
    assert!(glm.row_bytes()? > 0);

    // kv = u32::MAX * u32::MAX fits in usize on 64-bit, then 2 * kv overflows usize.
    let mut loop_vl = q38_spec();
    loop_vl.architecture = Architecture::LoopVl;
    loop_vl.kv_heads = u32::MAX;
    loop_vl.head_dim = u32::MAX;
    assert!(RowWorkSpec::new(&loop_vl).is_err());

    let huge = RowWorkSpec {
        hidden: usize::MAX / 2,
        intermediate: 0,
        projection: 0,
        mixer: 0,
        extra_mixer: false,
        ab: 0,
    };
    assert!(huge.row_bytes().is_err());
    Ok(())
}
