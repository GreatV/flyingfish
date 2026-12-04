use super::*;

#[test]
#[ignore = "requires the published Canary tokenizer"]
fn canary_request_uses_published_prompt_ids() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("FF_CANARY_MODEL")?);
    let tokenizer = crate::tokenizer::load(&dir)?;
    for (target, punctuation, expected) in [
        ("en", true, [7, 4, 16, 64, 64, 5, 9, 11, 13]),
        ("de", false, [7, 4, 16, 64, 78, 6, 9, 11, 13]),
    ] {
        assert_eq!(
            prompt_from_tokenizer(&dir, &tokenizer, "en", target, punctuation)?,
            expected
        );
    }
    Ok(())
}

#[test]
fn canary_prompt_maps_languages_and_punctuation() -> Result<()> {
    let encode = |text: &str| -> Result<Vec<u32>> {
        Ok(vec![match text {
            "<|startofcontext|>" => 7,
            "<|startoftranscript|>" => 4,
            "<|emo:undefined|>" => 16,
            "<|en|>" => 64,
            "<|de|>" => 78,
            "<|pnc|>" => 5,
            "<|nopnc|>" => 6,
            "<|noitn|>" => 9,
            "<|notimestamp|>" => 11,
            "<|nodiarize|>" => 13,
            _ => 0,
        }])
    };
    assert_eq!(
        canary_prompt_with("en", "en", true, encode)?,
        [7, 4, 16, 64, 64, 5, 9, 11, 13]
    );
    assert_eq!(
        canary_prompt_with("en", "de", false, encode)?,
        [7, 4, 16, 64, 78, 6, 9, 11, 13]
    );
    assert!(canary_prompt_with("en", "zz", true, encode).is_err());
    Ok(())
}
