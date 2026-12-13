#[cfg(any(feature = "cuda", feature = "rocm"))]
use super::output_path;
use crate::Cli;
use anyhow::Result;
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
use anyhow::bail;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use anyhow::ensure;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use std::fs;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use std::io::{Read, Write};
use std::path::Path;

pub(crate) fn music(
    cli: &Cli,
    prompt: &str,
    lyrics: &str,
    seed: u64,
    frames: usize,
    output: Option<&Path>,
) -> Result<()> {
    let _ = (cli, prompt, lyrics, seed, frames, output);
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    bail!("music requires CUDA or ROCm");
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    flyingfish::backend::with_verbose(cli.verbose, || {
        ensure!(frames > 0, "music frames must be positive");
        let lyrics = if lyrics == "-" {
            let mut input = String::new();
            std::io::stdin().read_to_string(&mut input)?;
            input
        } else {
            lyrics.to_owned()
        };
        let prompt_ids = flyingfish::models::music3::prompt_ids(&cli.model, prompt, &lyrics)?;
        let spec = flyingfish::models::music3::SynSpec::read(&cli.model)?;
        let runtime_dir = cli.runtime_dir();
        let result = flyingfish::models::music3::generate(
            &cli.model,
            &flyingfish::models::music3::Music3Request {
                prompt_ids,
                frames,
                seed,
                device: cli.device,
            },
            &runtime_dir,
        )?;
        let pcm = result.interleaved()?;
        let mut bytes = Vec::new();
        flyingfish::media::write_wav(&mut bytes, spec.output_rate as usize, 2, &pcm)?;
        if let Some(output) = output {
            ensure!(
                output.extension().is_some_and(|value| value == "wav"),
                "music output must end in .wav"
            );
            let output = output_path(output, &cli.model)?;
            if let Err(error) = fs::write(&output, bytes) {
                let _ = fs::remove_file(&output);
                return Err(error.into());
            }
            println!("{}", output.display());
        } else {
            std::io::stdout().write_all(&bytes)?;
        }
        Ok(())
    })
}
