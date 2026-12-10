use super::*;

#[test]
#[ignore = "requires the published Canary tokenizer"]
fn canary_request_uses_published_prompt_ids() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("FF_CANARY_MODEL")?);
    let tokenizer = crate::format::tokenizer::load(&dir)?;
    for (target, punctuation, expected) in [
        ("en", true, [7, 4, 16, 64, 64, 5, 9, 11, 13]),
        ("de", false, [7, 4, 16, 64, 78, 6, 9, 11, 13]),
    ] {
        assert_eq!(
            prompt_from_tokenizer(&dir, &tokenizer, "en", target, punctuation)?,
            expected
        );
    }
    assert!(prompt_from_tokenizer(&dir, &tokenizer, "en", "zz", true).is_err());
    Ok(())
}
