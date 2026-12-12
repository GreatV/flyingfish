#[cfg(any(feature = "cuda", test))]
pub mod breeze;
pub mod canary;
pub mod diarization;
pub mod dspark;
pub mod engram;
pub mod eou;
pub mod haru;
pub mod magi2;
pub mod minimax_h3;
pub mod multitalker;
pub mod music3;
pub mod nemotron;
pub mod parakeet;
pub mod pixal3d;
pub mod sophon;

pub(crate) fn read_configs(
    directory: &std::path::Path,
) -> anyhow::Result<(serde_json::Value, serde_json::Value)> {
    let root = serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
    let processor =
        serde_json::from_slice(&std::fs::read(directory.join("processor_config.json"))?)?;
    Ok((root, processor))
}

pub(crate) fn read_speech_spec<S>(
    directory: &std::path::Path,
    from_json: fn(&serde_json::Value, &serde_json::Value, &serde_json::Value) -> anyhow::Result<S>,
    validate_checkpoint: fn(
        &S,
        &crate::format::checkpoint::MappedCheckpoint,
    ) -> anyhow::Result<usize>,
) -> anyhow::Result<S> {
    let (root, processor) = read_configs(directory)?;
    let generation =
        serde_json::from_slice(&std::fs::read(directory.join("generation_config.json"))?)?;
    let spec = from_json(&root, &processor, &generation)?;
    validate_checkpoint(
        &spec,
        &crate::format::checkpoint::MappedCheckpoint::open(directory)?,
    )?;
    Ok(spec)
}
