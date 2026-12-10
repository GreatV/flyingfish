use super::*;

#[test]
fn row_work_spec_computes_known_models_and_rejects_width_overflow() -> Result<()> {
    let mut spec = ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?,
        &serde_json::Value::Null,
    )?;
    assert!(RowWorkSpec::new(&spec)?.row_bytes()? > 0);

    // kv = u32::MAX * u32::MAX fits in usize on 64-bit, then 2 * kv overflows usize.
    spec.architecture = Architecture::LoopVl;
    spec.kv_heads = u32::MAX;
    spec.head_dim = u32::MAX;
    assert!(RowWorkSpec::new(&spec).is_err());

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
