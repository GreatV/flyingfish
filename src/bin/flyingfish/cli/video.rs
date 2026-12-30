#[cfg(any(feature = "cuda", feature = "rocm"))]
use super::{output_path, read_request_lines};
use crate::Cli;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::Command;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use anyhow::Context;
#[cfg(any(feature = "cuda", feature = "rocm", test))]
use anyhow::ensure;
use anyhow::{Result, bail};
#[cfg(any(feature = "cuda", feature = "rocm"))]
use std::fs;
#[cfg(any(feature = "cuda", feature = "rocm", test))]
use std::path::Path;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use std::path::PathBuf;

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn mp4_output(path: &Path) -> Result<bool> {
    match path.extension().and_then(|extension| extension.to_str()) {
        Some("mp4") => Ok(true),
        Some("y4m") => Ok(false),
        _ => bail!("video output must end in .mp4 or .y4m"),
    }
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VideoModel {
    MiniMaxH3,
    HyperFlow,
    Magi2,
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn detect_video_model(model: &Path) -> Result<VideoModel> {
    let h3 = ["transformer", "fl2va_int8_convrot", "fl2va_bf16"]
        .iter()
        .any(|c| model.join(c).join("config.json").is_file());
    let magi2 = flyingfish::models::magi2::is_magi2_dir(model);
    if h3 && magi2 {
        bail!(
            "ambiguous video model directory {}: contains both MiniMax-H3/HyperFlow and MAGI-2 layouts",
            model.display()
        );
    }
    if magi2 {
        flyingfish::models::magi2::validate_layout(model)?;
        return Ok(VideoModel::Magi2);
    }
    if h3 {
        return Ok(
            if flyingfish::models::minimax_h3::is_hyperflow_model(model)? {
                VideoModel::HyperFlow
            } else {
                VideoModel::MiniMaxH3
            },
        );
    }
    bail!(
        "unrecognized video model directory {}: expected MiniMax-H3/HyperFlow (transformer/config.json or fl2va_*/config.json) or MAGI-2 (base/config.json, base/audio_latent_stats.safetensors, turbo_vae/, text_encoder/, vae/Wan2.2_VAE.pth, ear_vae/pretrained_weight/ear_vae_44k.pyt)",
        model.display()
    )
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn write_video_raw(
    (output, wav): (PathBuf, Option<PathBuf>),
    video: flyingfish::media::Y4mVideo,
    (sampling_rate, samples, interleaved): (usize, usize, &[f32]),
    seed: u64,
    json: bool,
) -> Result<()> {
    let (width, height, frames) = (video.width, video.height, video.frames);
    let mut outputs = Vec::new();
    if wav.is_none() {
        flyingfish::media::mux_mp4(&output, video, Some((sampling_rate, 2, interleaved)))?;
        outputs.push(output);
    } else if let Some(wav) = wav {
        let result = (|| -> Result<()> {
            flyingfish::media::write_y4m(
                fs::File::create(&output)?,
                video.width,
                video.height,
                video.fps,
                video.frames,
                &video.video,
            )?;
            flyingfish::media::write_wav(fs::File::create(&wav)?, sampling_rate, 2, interleaved)?;
            Ok(())
        })();
        if let Err(error) = result {
            let _ = fs::remove_file(&output);
            let _ = fs::remove_file(&wav);
            return Err(error);
        }
        outputs.push(output);
        outputs.push(wav);
    }
    if json {
        let outputs: Vec<_> = outputs
            .iter()
            .map(|path| path.display().to_string())
            .collect();
        println!(
            "{}",
            serde_json::json!({"video": {
                "outputs": outputs,
                "frames": frames,
                "width": width,
                "height": height,
                "samples": samples,
                "sampling_rate": sampling_rate,
                "seed": seed,
            }})
        );
    } else {
        for path in outputs {
            println!("{}", path.display());
        }
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn write_video(
    paths: (PathBuf, Option<PathBuf>),
    generated: flyingfish::models::minimax_h3::H3Output,
    seed: u64,
    json: bool,
) -> Result<()> {
    let flyingfish::models::minimax_h3::H3Output {
        frames,
        height,
        width,
        video,
        samples,
        sampling_rate,
        audio,
    } = generated;
    ensure!(
        audio.len() == samples.checked_mul(2).context("audio extent overflow")?,
        "MiniMax-H3 audio extent"
    );
    let mut interleaved = Vec::with_capacity(audio.len());
    for index in 0..samples {
        interleaved.push(audio[index]);
        interleaved.push(audio[samples + index]);
    }
    write_video_raw(
        paths,
        flyingfish::media::Y4mVideo {
            width,
            height,
            fps: (flyingfish::models::minimax_h3::FPS, 1),
            frames,
            video,
        },
        (sampling_rate, samples, &interleaved),
        seed,
        json,
    )
}

#[cfg(any(feature = "rocm", test))]
pub(crate) fn check_rocm_video(gguf: bool) -> Result<()> {
    ensure!(!gguf, "video --gguf requires CUDA");
    Ok(())
}

pub(crate) fn video(cli: &Cli) -> Result<()> {
    let _ = cli;
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    bail!("video requires CUDA or ROCm");
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    flyingfish::backend::with_verbose(cli.verbose, || {
        use flyingfish::models::minimax_h3::HyperFlowH3Request;
        use flyingfish::models::minimax_h3::MiniMaxH3I2vaRequest;
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        use flyingfish::models::minimax_h3::VideoSession;
        use flyingfish::models::minimax_h3::run_hyperflow_h3_video;
        use flyingfish::models::minimax_h3::run_minimax_h3_i2va;
        let Command::Video {
            prompt,
            image,
            last_image,
            base_model,
            frames,
            seconds,
            size,
            fps,
            reference_groups,
            seed,
            lora,
            gguf,
            output,
            requests,
            json,
            low_precision_attention,
        } = &cli.command
        else {
            bail!("video requires the video subcommand");
        };
        let model_kind = detect_video_model(&cli.model)?;
        if model_kind == VideoModel::Magi2 {
            ensure!(
                frames.is_none(),
                "--frames is not supported for MAGI-2; use --seconds"
            );
            ensure!(
                last_image.is_none()
                    && base_model.is_none()
                    && lora.is_none()
                    && gguf.is_none()
                    && requests.is_none()
                    && !low_precision_attention,
                "MAGI-2 does not support --last-image, --base-model, --lora, --gguf, --requests, or --low-precision-attention"
            );
            #[cfg(not(feature = "cuda"))]
            bail!("MAGI-2 video requires CUDA");
            #[cfg(feature = "cuda")]
            {
                use flyingfish::models::magi2::{
                    DEFAULT_FPS, DEFAULT_SECONDS, DEFAULT_SIZE, Pipeline, SamplerConfig,
                    parse_reference_groups, rational_fps, validate_size,
                };
                let prompt = prompt.as_deref().context("video requires --prompt")?;
                let out_arg = output.as_deref().context("video requires --output")?;
                let (width, height) = size.unwrap_or(DEFAULT_SIZE);
                validate_size(width, height)?;
                let fps = fps.unwrap_or(DEFAULT_FPS);
                let fps_ratio = rational_fps(fps)?;
                let seconds = seconds.unwrap_or(DEFAULT_SECONDS);
                let seed = seed.unwrap_or(SamplerConfig::OFFICIAL.seed);
                let ref_groups = match reference_groups.as_deref() {
                    Some(spec) => parse_reference_groups(spec)?,
                    None => Vec::new(),
                };
                let mp4 = mp4_output(out_arg)?;
                let out_file = output_path(out_arg, &cli.model)?;
                let wav = if mp4 {
                    None
                } else {
                    Some(output_path(&out_file.with_extension("wav"), &cli.model)?)
                };
                let first_frame = image
                    .as_deref()
                    .map(|p| fs::read(p).with_context(|| format!("read image {}", p.display())))
                    .transpose()?;
                let options = flyingfish::RunOptions {
                    device: cli.device,
                    runtime_dir: cli.runtime_dir(),
                    verbose: cli.verbose,
                };
                let generated = Pipeline::run_video(
                    &cli.model,
                    prompt,
                    first_frame.as_deref(),
                    &ref_groups,
                    (seconds, fps, height, width, seed),
                    options,
                )?;
                let samples = generated.audio.len() / 2;
                return write_video_raw(
                    (out_file, wav),
                    flyingfish::media::Y4mVideo {
                        width,
                        height,
                        fps: fps_ratio,
                        frames: generated.frame_count,
                        video: generated.frames,
                    },
                    (generated.audio_rate as usize, samples, &generated.audio),
                    seed,
                    *json,
                );
            }
        }
        ensure!(
            seconds.is_none() && size.is_none() && fps.is_none() && reference_groups.is_none(),
            "--seconds, --size, --fps, and --reference-groups are MAGI-2 options and are not supported for MiniMax-H3/HyperFlow"
        );
        let frames = frames.context("video requires --frames")?;
        let hyperflow = model_kind == VideoModel::HyperFlow;
        #[cfg(feature = "rocm")]
        check_rocm_video(gguf.is_some())?;
        ensure!(
            hyperflow || (last_image.is_none() && base_model.is_none()),
            "--last-image and --base-model require HyperFlow"
        );
        ensure!(
            !hyperflow || (lora.is_none() && gguf.is_none()),
            "HyperFlow uses fused fl2va weights; --lora and --gguf are invalid"
        );
        let resolve = |path: &Path, role: &str| {
            path.canonicalize()
                .with_context(|| format!("resolve {role} {}", path.display()))
        };
        let base = if hyperflow {
            Some(resolve(
                base_model
                    .as_deref()
                    .context("--base-model is required for HyperFlow")?,
                "base model",
            )?)
        } else {
            None
        };
        let lora = if hyperflow {
            None
        } else {
            Some(resolve(
                lora.as_deref()
                    .context("--lora is required for MiniMax-H3")?,
                "LoRA",
            )?)
        };
        let gguf = gguf
            .as_deref()
            .map(|path| resolve(path, "GGUF"))
            .transpose()?;
        let options = flyingfish::RunOptions {
            device: cli.device,
            runtime_dir: cli.runtime_dir(),
            verbose: cli.verbose,
        };
        let encoder = base.as_deref().unwrap_or(&cli.model).join("text_encoder");
        let text_tokenizer = flyingfish::format::detok::Shared::load(&encoder)?;
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Request {
            prompt: String,
            seed: u64,
            image: Option<PathBuf>,
            last_image: Option<PathBuf>,
            output: PathBuf,
        }
        enum ModelRequest {
            MiniMax(MiniMaxH3I2vaRequest),
            HyperFlow(HyperFlowH3Request),
        }
        let model_request = |request: &Request| -> Result<_> {
            if let Some(base_model) = &base {
                Ok(ModelRequest::HyperFlow(HyperFlowH3Request {
                    model: cli.model.clone(),
                    base_model: base_model.clone(),
                    first_frame: request
                        .image
                        .as_deref()
                        .map(|p| resolve(p, "first image"))
                        .transpose()?,
                    last_frame: request
                        .last_image
                        .as_deref()
                        .map(|p| resolve(p, "last image"))
                        .transpose()?,
                    prompt: request.prompt.clone(),
                    frames,
                    seed: request.seed,
                }))
            } else {
                ensure!(
                    request.last_image.is_none(),
                    "last image requires HyperFlow"
                );
                Ok(ModelRequest::MiniMax(MiniMaxH3I2vaRequest {
                    model: cli.model.clone(),
                    lora: lora.clone().context("MiniMax-H3 needs LoRA")?,
                    keyframe: resolve(
                        request
                            .image
                            .as_deref()
                            .context("--image is required for MiniMax-H3 image-to-video+audio")?,
                        "keyframe",
                    )?,
                    gguf: gguf.clone(),
                    prompt: request.prompt.clone(),
                    frames,
                    seed: request.seed,
                }))
            }
        };
        let validate_output = |path: &Path| -> Result<_> {
            let mp4 = mp4_output(path)?;
            let output = output_path(path, &cli.model)?;
            if let Some(base) = &base {
                output_path(&output, base)?;
            }
            let wav = if mp4 {
                None
            } else {
                let wav = output_path(&output.with_extension("wav"), &cli.model)?;
                if let Some(base) = &base {
                    output_path(&wav, base)?;
                }
                Some(wav)
            };
            Ok((output, wav))
        };
        let once = |record: Request| -> Result<()> {
            let paths = validate_output(&record.output)?;
            let generated = match model_request(&record)? {
                ModelRequest::MiniMax(request) => run_minimax_h3_i2va(
                    &request,
                    (&encoder, &text_tokenizer),
                    options.clone(),
                    *low_precision_attention,
                ),
                ModelRequest::HyperFlow(request) => run_hyperflow_h3_video(
                    &request,
                    (&encoder, &text_tokenizer),
                    options.clone(),
                    *low_precision_attention,
                ),
            }?;
            write_video(paths, generated, record.seed, *json)
        };
        let Some(path) = requests else {
            return once(Request {
                prompt: prompt.clone().context("video requires --prompt")?,
                seed: seed.context("video requires --seed")?,
                image: image.clone(),
                last_image: last_image.clone(),
                output: output.clone().context("video requires --output")?,
            });
        };
        let mut inputs = read_request_lines::<Request>(path, "video")?;
        let first = inputs.next().context("video requests file is empty")??;
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            let Some(second) = inputs.next().transpose()? else {
                return once(first);
            };
            let prepare = |request: &Request| match model_request(request)? {
                ModelRequest::MiniMax(request) => request.prepare((&encoder, &text_tokenizer)),
                ModelRequest::HyperFlow(request) => request.prepare((&encoder, &text_tokenizer)),
            };
            let check_requests = [Ok(first), Ok(second)]
                .into_iter()
                .chain(inputs)
                .map(|record| {
                    let record = record?;
                    validate_output(&record.output)?;
                    prepare(&record)
                });
            let mut session = VideoSession::open(
                (&cli.model, base.as_deref()),
                (lora.as_deref(), gguf.as_deref()),
                &options,
                check_requests,
                *low_precision_attention,
            )?;
            for record in read_request_lines::<Request>(path, "video")? {
                let record = record?;
                let paths = validate_output(&record.output)?;
                let output = session.render(&prepare(&record)?)?;
                write_video(paths, output, record.seed, *json)?;
            }
            Ok(())
        }
    })
}
