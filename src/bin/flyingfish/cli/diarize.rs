#[cfg(feature = "cuda")]
use super::{input_bytes, model_class, write_bytes_output};
use crate::{Cli, DiarizeArgs};
use anyhow::Result;
#[cfg(not(feature = "cuda"))]
use anyhow::bail;
#[cfg(feature = "cuda")]
use anyhow::{Context, ensure};
#[cfg(feature = "cuda")]
use std::path::Path;

pub(crate) fn diarize(cli: &Cli, args: &DiarizeArgs) -> Result<()> {
    let _ = (cli, args);
    #[cfg(not(feature = "cuda"))]
    bail!("diarize requires CUDA");
    #[cfg(feature = "cuda")]
    flyingfish::backend::with_verbose(cli.verbose, || {
        let waveform = flyingfish::media::read_wav(input_bytes(&args.input)?.as_slice(), 16000)?;
        let class = model_class(&cli.model)?;
        ensure!(
            class == "Nemotron3DiarizationForAudioFrameClassification",
            "unsupported diarization architecture {class}"
        );
        let options = flyingfish::RunOptions {
            device: cli.device,
            runtime_dir: cli.runtime_dir(),
            verbose: cli.verbose,
        };
        let segments = flyingfish::models::diarization::diarize(
            &cli.model,
            &waveform,
            args.stream,
            args.threshold,
            options,
        )?;
        let file_id = if args.input == Path::new("-") {
            "stdin".to_string()
        } else {
            args.input
                .file_stem()
                .context("input filename missing")?
                .to_string_lossy()
                .replace(char::is_whitespace, "_")
        };
        let mut bytes = Vec::new();
        flyingfish::media::write_rttm(&mut bytes, &file_id, &segments)?;
        write_bytes_output(args.output.as_deref(), &cli.model, "rttm", &bytes)
    })
}
