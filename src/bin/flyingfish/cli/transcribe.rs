#[cfg(feature = "cuda")]
use super::{input_bytes, model_class, write_bytes_output};
#[cfg(feature = "cuda")]
use crate::TranscriptionFormat;
use crate::{Cli, TranscribeArgs};
#[cfg(feature = "cuda")]
use anyhow::ensure;
use anyhow::{Result, bail};

pub(crate) fn transcribe(cli: &Cli, args: &TranscribeArgs) -> Result<()> {
    let _ = (cli, args);
    #[cfg(not(feature = "cuda"))]
    bail!("transcribe requires CUDA");
    #[cfg(feature = "cuda")]
    flyingfish::backend::with_verbose(cli.verbose, || {
        let waveform = flyingfish::media::read_wav(input_bytes(&args.input)?.as_slice(), 16000)?;
        let class = model_class(&cli.model)?;
        if args.stream && class != "nemo" && class != "Nemotron3_5AsrForRNNT" {
            bail!(
                "streaming transcription is supported only for parakeet realtime EOU and Nemotron 3.5 ASR"
            );
        }
        let options = flyingfish::RunOptions {
            device: cli.device,
            runtime_dir: cli.runtime_dir(),
            verbose: cli.verbose,
        };
        let bytes = if let Some(diar_model) = &args.diar_model {
            ensure!(
                class == "nemo",
                "--diar-model selects the multitalker path; unsupported for architecture {class}"
            );
            let masks = flyingfish::models::diarization::speaker_masks(
                diar_model,
                &waveform,
                args.stream,
                flyingfish::models::diarization::DIARIZATION_THRESHOLD,
                options.clone(),
            )?;
            let result = flyingfish::models::multitalker::transcribe(
                &cli.model,
                &waveform,
                &masks,
                args.masked,
                options,
            )?;
            match args.format {
                TranscriptionFormat::Txt => {
                    let mut text = String::new();
                    for speaker in &result.speakers {
                        text.push_str(&format!(
                            "speaker_{} [{:.2}-{:.2}]\n{}\n",
                            speaker.speaker, speaker.start, speaker.end, speaker.text
                        ));
                    }
                    format!("{text}\n").into_bytes()
                }
                TranscriptionFormat::Json => {
                    format!("{}\n", serde_json::to_string(&result)?).into_bytes()
                }
                TranscriptionFormat::Srt | TranscriptionFormat::Vtt => {
                    let mut segments: Vec<flyingfish::media::TextSegment> = result
                        .speakers
                        .iter()
                        .flat_map(|speaker| {
                            speaker
                                .words
                                .iter()
                                .map(|word| flyingfish::media::TextSegment {
                                    start: word.start,
                                    end: word.end,
                                    text: format!("speaker_{}: {}", speaker.speaker, word.text),
                                })
                        })
                        .collect();
                    segments.sort_by(|a, b| {
                        a.start
                            .total_cmp(&b.start)
                            .then(a.end.total_cmp(&b.end))
                            .then_with(|| a.text.cmp(&b.text))
                    });
                    let mut bytes = Vec::new();
                    match args.format {
                        TranscriptionFormat::Srt => {
                            flyingfish::media::write_srt(&mut bytes, &segments)?
                        }
                        _ => flyingfish::media::write_vtt(&mut bytes, &segments)?,
                    }
                    bytes
                }
            }
        } else {
            let result = match class.as_str() {
                "ParakeetForTDT" => {
                    flyingfish::models::parakeet::transcribe(&cli.model, &waveform, options)?
                }
                "CanaryForConditionalGeneration" => flyingfish::models::canary::transcribe(
                    &cli.model,
                    &waveform,
                    &args.source_lang,
                    &args.target_lang,
                    !args.no_pnc,
                    options,
                )?,
                "nemo" => flyingfish::models::eou::transcribe(
                    &cli.model,
                    &waveform,
                    args.stream,
                    options,
                )?,
                "Nemotron3_5AsrForRNNT" => flyingfish::models::nemotron::transcribe(
                    &cli.model,
                    &waveform,
                    args.stream,
                    options,
                )?,
                _ => bail!("unsupported transcription architecture {class}"),
            };
            match args.format {
                TranscriptionFormat::Txt => format!("{}\n", result.text).into_bytes(),
                TranscriptionFormat::Json => {
                    format!("{}\n", serde_json::to_string(&result)?).into_bytes()
                }
                TranscriptionFormat::Srt => {
                    let mut bytes = Vec::new();
                    flyingfish::media::write_srt(&mut bytes, &result.segments)?;
                    bytes
                }
                TranscriptionFormat::Vtt => {
                    let mut bytes = Vec::new();
                    flyingfish::media::write_vtt(&mut bytes, &result.segments)?;
                    bytes
                }
            }
        };
        write_bytes_output(
            args.output.as_deref(),
            &cli.model,
            args.format.extension(),
            &bytes,
        )
    })
}
