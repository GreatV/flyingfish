pub(super) mod bench;
pub(super) mod diarize;
pub(super) mod embed;
pub(super) mod generate;
pub(super) mod image;
pub(super) mod music;
pub(super) mod serve;
pub(super) mod speak;
pub(super) mod speculative;
pub(super) mod to3d;
pub(super) mod transcribe;
pub(super) mod verify;
pub(super) mod video;

use anyhow::{Context, Result, ensure};
#[cfg(any(feature = "cuda", feature = "rocm"))]
use std::fs;
#[cfg(feature = "cuda")]
use std::io::Read;
use std::path::{Path, PathBuf};

fn output_path(path: &Path, model: &Path) -> Result<PathBuf> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = parent
        .canonicalize()
        .context("dump parent directory must exist")?;
    let result = parent.join(path.file_name().context("dump filename missing")?);
    let resolved = if result.exists() {
        result.canonicalize()?
    } else {
        result.clone()
    };
    ensure!(
        !resolved.starts_with(model)
            && !resolved
                .components()
                .any(|p| matches!(p, std::path::Component::Normal(name) if name == "models")),
        "dump cannot be written inside readonly models directories"
    );
    ensure!(
        !result.exists(),
        "dump already exists: {}",
        result.display()
    );
    Ok(result)
}

#[cfg(feature = "cuda")]
fn model_class(model: &Path) -> Result<String> {
    if model
        .extension()
        .is_some_and(|extension| extension == "nemo")
    {
        return Ok("nemo".into());
    }
    let config: serde_json::Value = serde_json::from_slice(&fs::read(model.join("config.json"))?)?;
    config["architectures"][0]
        .as_str()
        .map(str::to_string)
        .context("model architecture class is missing")
}

#[cfg(feature = "cuda")]
fn input_bytes(input: &Path) -> Result<Vec<u8>> {
    if input == Path::new("-") {
        let mut bytes = Vec::new();
        std::io::stdin().read_to_end(&mut bytes)?;
        Ok(bytes)
    } else {
        Ok(fs::read(input)?)
    }
}

#[cfg(feature = "cuda")]
fn write_bytes_output(
    output: Option<&Path>,
    model: &Path,
    extension: &str,
    bytes: &[u8],
) -> Result<()> {
    if let Some(output) = output {
        ensure!(
            output.extension().is_some_and(|value| value == extension),
            "output must end in .{extension}"
        );
        let output = output_path(output, model)?;
        if let Err(error) = fs::write(&output, bytes) {
            let _ = fs::remove_file(&output);
            return Err(error.into());
        }
        println!("{}", output.display());
    } else {
        print!("{}", std::str::from_utf8(bytes)?);
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn read_request_lines<T: serde::de::DeserializeOwned>(
    path: &Path,
    medium: &'static str,
) -> Result<impl Iterator<Item = Result<T>>> {
    use std::io::BufRead;
    let file = fs::File::open(path)
        .with_context(|| format!("open {medium} requests {}", path.display()))?;
    Ok(std::io::BufReader::new(file)
        .lines()
        .enumerate()
        .map(move |(index, line)| {
            let line = line.with_context(|| format!("read {medium} request {}", index + 1))?;
            serde_json::from_str(&line)
                .with_context(|| format!("parse {medium} request {}", index + 1))
        }))
}
