#[cfg(feature = "cuda")]
use super::output_path;
use crate::Cli;
use anyhow::Result;
#[cfg(not(feature = "cuda"))]
use anyhow::bail;
#[cfg(feature = "cuda")]
use anyhow::ensure;
#[cfg(feature = "cuda")]
use std::fs;
#[cfg(feature = "cuda")]
use std::io::{Read, Write};
use std::path::Path;

pub(crate) fn speak(cli: &Cli, text: &str, seed: u64, output: Option<&Path>) -> Result<()> {
    let _ = (cli, text, seed, output);
    #[cfg(not(feature = "cuda"))]
    bail!("speak requires CUDA");
    #[cfg(feature = "cuda")]
    flyingfish::backend::with_verbose(cli.verbose, || {
        let text = if text == "-" {
            let mut input = String::new();
            std::io::stdin().read_to_string(&mut input)?;
            input
        } else {
            text.to_owned()
        };
        let options = flyingfish::RunOptions {
            device: cli.device,
            runtime_dir: cli.runtime_dir(),
            verbose: cli.verbose,
        };
        let speech = flyingfish::models::breeze::speak(&cli.model, &text, seed, options)?;
        let mut bytes = Vec::new();
        flyingfish::media::write_wav(&mut bytes, speech.sampling_rate, 1, &speech.samples)?;
        if let Some(output) = output {
            ensure!(
                output.extension().is_some_and(|value| value == "wav"),
                "speak output must end in .wav"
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
