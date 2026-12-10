#[cfg(feature = "cuda")]
use super::{input_bytes, write_bytes_output};
use crate::{Cli, EmbedArgs};
use anyhow::Result;
#[cfg(not(feature = "cuda"))]
use anyhow::bail;
#[cfg(feature = "cuda")]
use anyhow::{Context, ensure};

pub(crate) fn embed(cli: &Cli, args: &EmbedArgs) -> Result<()> {
    let _ = (cli, args);
    #[cfg(not(feature = "cuda"))]
    bail!("embed requires CUDA");
    #[cfg(feature = "cuda")]
    flyingfish::backend::with_verbose(cli.verbose, || {
        let text = if let Some(text) = &args.input.text {
            text.clone()
        } else {
            String::from_utf8(input_bytes(
                args.input.input.as_deref().context("text input missing")?,
            )?)?
        };
        ensure!(
            flyingfish::model_spec::ModelSpec::read(&cli.model)?.architecture
                == flyingfish::model_spec::Architecture::EmbeddingGemma2,
            "embed requires EmbeddingGemma-2"
        );
        let options = flyingfish::RunOptions {
            device: cli.device,
            runtime_dir: cli.runtime_dir(),
            verbose: cli.verbose,
        };
        let values = flyingfish::generate::model::embed_text(&cli.model, &text, options)?;
        let bytes = format!(
            "{}\n",
            flyingfish::generate::model::embedding_json(&values)?
        )
        .into_bytes();
        write_bytes_output(args.output.as_deref(), &cli.model, "json", &bytes)
    })
}
