use super::*;

#[test]
fn embedding_input_and_json_have_the_published_shape() -> Result<()> {
    let report = embedding_json(&[0.25; 768])?;
    assert_eq!(report["dimension"], 768);
    assert_eq!(report["embedding"][0], 0.25);
    assert!(embedding_json(&[0.0; 767]).is_err());
    assert!(embedding_json(&[f32::NAN; 768]).is_err());
    assert_eq!(embedding_workspace(1, 8192)?, 1024);
    assert_eq!(embedding_workspace(1025, 8192)?, 1025);
    assert!(embedding_workspace(0, 8192).is_err());
    assert!(embedding_workspace(8193, 8192).is_err());
    Ok(())
}
