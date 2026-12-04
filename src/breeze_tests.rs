use super::*;

#[test]
fn plain_prompt_uses_the_published_speaker_prefix() {
    assert_eq!(plain_prompt("Hello"), "[S0]Hello");
    assert_eq!(plain_prompt("[笑] 欢迎"), "[S0][笑] 欢迎");
}

#[test]
#[ignore = "requires the Breeze-TTS-2 checkpoint"]
fn plain_prompt_token_ids_match_the_published_fixture() -> Result<()> {
    let directory = std::env::var_os("N8_WEIGHTS").context("N8_WEIGHTS missing")?;
    let ids = crate::tokenizer::encode(Path::new(&directory), &plain_prompt("Hello"))?;
    assert_eq!(ids, [2, 262146, 9259]);
    Ok(())
}

#[test]
fn generation_config_uses_published_sampling_and_defaults() -> Result<()> {
    let root = json!({
        "bos_token_id": 2,
        "depth_decoder_do_sample": true,
        "depth_decoder_temperature": 0.9,
        "do_sample": true,
        "eos_token_id": [1],
        "max_new_tokens": 750,
        "pad_token_id": 0,
        "temperature": 0.9,
        "transformers_version": "4.57.3"
    });
    let config = generation_config_value(root)?;
    assert_eq!(config.max_new_tokens, 750);
    assert_eq!(config.sampling.temperature, 0.9);
    assert_eq!(config.sampling.top_k, 50);
    assert_eq!(config.sampling.top_p, 1.0);
    assert_eq!(config.sampling.repetition_penalty, 1.1);
    Ok(())
}
