use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

#[cfg(feature = "cuda")]
use crate::backend::{Breeze, BreezeTokenizer, TextPlant};
use crate::generate::sampling::Sampling;
use crate::model_spec::equal;
use crate::model_spec::positive;

#[derive(Clone, Debug)]
pub struct BreezeSpeech {
    pub samples: Vec<f32>,
    pub sampling_rate: usize,
}

#[derive(Clone, Copy)]
struct GenerationConfig {
    sampling: Sampling,
    max_new_tokens: usize,
}

fn plain_prompt(text: &str) -> String {
    format!("[S0]{text}")
}

fn generation_config_value(root: Value) -> Result<GenerationConfig> {
    let allowed = [
        "bos_token_id",
        "depth_decoder_do_sample",
        "depth_decoder_temperature",
        "do_sample",
        "eos_token_id",
        "max_new_tokens",
        "pad_token_id",
        "repetition_penalty",
        "temperature",
        "top_k",
        "top_p",
        "transformers_version",
    ];
    let object = root.as_object().context("Breeze generation config")?;
    for key in object.keys() {
        ensure!(
            allowed.contains(&key.as_str()),
            "unknown Breeze generation key {key}"
        );
    }
    equal(&root, "do_sample", true.into())?;
    equal(&root, "depth_decoder_do_sample", true.into())?;
    equal(&root, "bos_token_id", 2.into())?;
    equal(&root, "eos_token_id", json!([1]))?;
    equal(&root, "pad_token_id", 0.into())?;
    let repetition_penalty = root
        .get("repetition_penalty")
        .map_or(Some(1.1), Value::as_f64)
        .context("Breeze repetition penalty")?;
    let temperature = root["temperature"].as_f64().context("Breeze temperature")?;
    let depth_temperature = root["depth_decoder_temperature"]
        .as_f64()
        .context("Breeze depth temperature")?;
    ensure!(
        temperature == depth_temperature,
        "Breeze backbone/depth temperatures differ"
    );
    let top_k = root
        .get("top_k")
        .map_or(Some(50), Value::as_u64)
        .context("Breeze top-k")?;
    let top_p = root
        .get("top_p")
        .map_or(Some(1.0), Value::as_f64)
        .context("Breeze top-p")?;
    let max_new_tokens = positive(&root, "max_new_tokens")? as usize;
    ensure!(
        max_new_tokens <= 750,
        "Breeze generation limit {max_new_tokens} exceeds 750"
    );
    Ok(GenerationConfig {
        sampling: Sampling::new(
            temperature as f32,
            top_k as usize,
            top_p as f32,
            repetition_penalty as f32,
        )?,
        max_new_tokens,
    })
}

#[cfg(feature = "cuda")]
fn generation_config(directory: &Path) -> Result<GenerationConfig> {
    generation_config_value(serde_json::from_slice(
        &std::fs::read(directory.join("generation_config.json"))
            .context("read Breeze generation_config.json")?,
    )?)
}

#[cfg(feature = "cuda")]
pub fn speak(
    directory: &Path,
    text: &str,
    seed: u64,
    options: crate::RunOptions,
) -> Result<BreezeSpeech> {
    let config = generation_config(directory)?;
    let prompt = plain_prompt(text);
    let ids = crate::format::tokenizer::encode(directory, &prompt)?;
    let mut model = Breeze::load_for_generation(
        directory,
        &options.runtime_dir,
        options.device,
        ids.len(),
        config.max_new_tokens,
    )?;
    let projected = model.text(&ids, TextPlant::Nominal)?;
    let codes = model.sample_decode(&projected, ids.len(), config.sampling, seed)?;
    let frames = codes.len() / 16;
    drop(model);
    let device = crate::backend::cuda::Device::new(options.device)?;
    let mut codec = BreezeTokenizer::load_for_frames(
        &directory.join("audio_tokenizer/model.safetensors"),
        &device,
        frames,
    )?;
    let samples = codec.decode(&codes)?;
    ensure!(
        samples.len() == frames * 1920 && samples.iter().all(|value| value.is_finite()),
        "Breeze waveform extent"
    );
    Ok(BreezeSpeech {
        samples,
        sampling_rate: 24_000,
    })
}

#[cfg(test)]
mod tests;
