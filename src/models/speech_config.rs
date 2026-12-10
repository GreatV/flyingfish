use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::tar_member_bytes;
use crate::models::eou::yaml;
use anyhow::Result;
use memmap2::MmapOptions;
use serde_json::Value;
use std::{fs::File, path::Path};

pub(crate) fn read_configs(directory: &Path) -> Result<(Value, Value)> {
    let root = serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
    let processor =
        serde_json::from_slice(&std::fs::read(directory.join("processor_config.json"))?)?;
    Ok((root, processor))
}

pub(crate) fn read_speech_spec<S>(
    directory: &Path,
    from_json: fn(&Value, &Value, &Value) -> Result<S>,
    validate_checkpoint: fn(&S, &MappedCheckpoint) -> Result<usize>,
) -> Result<S> {
    let (root, processor) = read_configs(directory)?;
    let generation =
        serde_json::from_slice(&std::fs::read(directory.join("generation_config.json"))?)?;
    let spec = from_json(&root, &processor, &generation)?;
    validate_checkpoint(&spec, &MappedCheckpoint::open(directory)?)?;
    Ok(spec)
}

pub(crate) fn read_nemo_config(nemo: &Path) -> Result<yaml::Value> {
    let file = File::open(nemo)?;
    let map = unsafe { MmapOptions::new().map(&file)? };
    let text = std::str::from_utf8(tar_member_bytes(&map, "model_config.yaml")?)?;
    yaml::parse(text)
}
