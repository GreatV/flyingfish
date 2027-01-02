//! MiniMax-H3 i2va generation on one GPU: conditioner, keyframe encoder, transformer chain, then the video and audio
//! decoders after the transformer and conditioner are released. Stages run in that order and each stage's weights are
//! dropped before the next stage's placement is derived from the then-free device memory.
#[cfg(all(test, feature = "cuda"))]
use super::DenseTier;
use super::audio::AudioDecoder;
use super::vae::{
    EncodeWork, ImageDecodeStage, ImageEncodeSetup, ImageEncodeStage, KeyframeEncoder, LatentVideo,
    TileWork, VideoDecoder, decode_bytes, decoder_layer_sizes, decoder_preload_ring_bytes,
    decoder_weight_bytes, image_vae_manifest,
};
use super::{
    AdalnTable, BlockContext, BlockKernels, Conditioner, ConditionerInput, ConditionerPrompt, Dit,
    H3Budget, ImageDit, Placement, PlacementFacts, Source, bind_low_precision,
    choose_single_video_dit, conditioner_embeds, conditioner_rope, draw_normals, embedding_rows,
    image_decode_with_device, image_encode_with_device, image_runs, image_sample_with_device,
    live_fill_bounce_bytes, open_blas, stored_allocation_bytes, stored_allocation_granularity,
};
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::Device;
use crate::backend::gpu::calibrate::closure::Closure;
use crate::backend::gpu::cubin;
use crate::backend::gpu::models::vision::LayerNormTower;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::weights::disk_read::ReadKind;
use crate::backend::gpu::weights::disk_read::ReaderCalibration;
use crate::backend::gpu::weights::disk_read::STAGE_READ_LIMIT;
use crate::backend::gpu::weights::disk_read::stage_read;
use crate::format::checkpoint::LoadPolicy;
use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::TensorManifest;
use crate::models::minimax_h3::AdalnPlan;
use crate::models::minimax_h3::AudioVaeSpec;
use crate::models::minimax_h3::Geometry;
use crate::models::minimax_h3::H3Output;
use crate::models::minimax_h3::H3Request;
use crate::models::minimax_h3::H3Spec;
use crate::models::minimax_h3::ImageLatents;
use crate::models::minimax_h3::ImageLayout;
use crate::models::minimax_h3::ImageRequest;
use crate::models::minimax_h3::ImageRunOptions;
use crate::models::minimax_h3::ImageSchedule;
use crate::models::minimax_h3::ImageSpec;
use crate::models::minimax_h3::KEYFRAME_NOISE_AUG;
use crate::models::minimax_h3::PackedLayout;
use crate::models::minimax_h3::RowTimesteps;
use crate::models::minimax_h3::Schedule;
use crate::models::minimax_h3::TEXT_ENCODER_LAYER;
use crate::models::minimax_h3::VaeSpec;
use crate::models::minimax_h3::VaeTiles;
use crate::models::minimax_h3::hyperflow_schedules;
use crate::models::minimax_h3::hyperflow_steps;
use crate::models::minimax_h3::patchify_latents_into;
use crate::models::minimax_h3::row_timestep_plan;
use crate::models::minimax_h3::unpatchify_latents;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{
    path::{Path, PathBuf},
    rc::Rc,
};

/// Generated media and, in test builds, the denormalised decoder inputs and the video decoder output (the PCM is the
/// audio decoder output) that the splice gate scores.
pub(crate) struct Generated {
    pub output: H3Output,
    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    conditioner: Vec<bf16>,
    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    anchors: Vec<Vec<f32>>,
    #[cfg(test)]
    pub video_latents: (Vec<usize>, Vec<f32>),
    #[cfg(test)]
    pub audio_latents: (Vec<usize>, Vec<f32>),
    #[cfg(test)]
    pub video_decoded: (Vec<usize>, Vec<f32>),
    #[cfg(test)]
    replay: Option<Replay>,
}

enum NoiseDraws {
    Seed([(u64, u64); 4]),
    #[cfg(test)]
    Recorded(ReplayInput),
}

#[cfg(test)]
struct ReplayInput {
    case: &'static str,
    gate: Rc<std::cell::RefCell<CompositionGate>>,
    draws: [Vec<f32>; 4],
    conditioner: Vec<bf16>,
    anchors: Vec<Vec<f32>>,
    teacher_inputs: Vec<(Vec<f32>, Vec<f32>)>,
}

impl NoiseDraws {
    fn draw(
        &self,
        device: &Device,
        normal: &crate::backend::gpu::CudaFunction,
        index: usize,
        count: usize,
    ) -> Result<CudaSlice<f32>> {
        match self {
            Self::Seed(draws) => {
                super::draw_normals(&device.stream, normal, draws[index], count, 256)
            }
            #[cfg(test)]
            Self::Recorded(input) => {
                let values = &input.draws[index];
                ensure!(
                    values.len() == count && values.iter().all(|v| v.is_finite()),
                    "RUNNER_FAIL recorded draw{index} needs{count} finite values, got{}",
                    values.len()
                );
                Ok(device.stream.clone_htod(values)?)
            }
        }
    }
}

#[cfg(test)]
struct Replay {
    initial: (Vec<f32>, Vec<f32>),
    refiner: Vec<bf16>,
    steps: Vec<super::SampleTrace>,
    chunks: (usize, usize),
}

mod condition;
mod plan;
use condition::{
    ConditionerStage, VideoEncodeStage, condition, condition_prompt, conditioner_vision_input,
    decoder_bytes, decoder_latents, expand_prompt, keyframes, video_conditioner_prompt,
};
#[cfg(any(feature = "cuda", feature = "rocm"))]
use plan::PricedGroups;
pub(super) use plan::priced_host_bytes;
use plan::{
    VideoTransformer, admit_pool, attention_floor, bind_normal, calibration_report,
    charge_request_host, linear_floor, placement_inputs, prepare_transformer, stage_read_rates,
    transformer_source, video_noise, video_rows,
};

pub(super) fn image_compute_floor(spec: &H3Spec, rows: usize, device: &Device) -> Result<f64> {
    Ok(
        attention_floor((rows, spec.heads * spec.head_dim), &device.info)?
            + linear_floor(spec, rows, &device.info)?,
    )
}

/// Runs `request` through the native path with the transformer LoRA at `lora`, cuBLAS calibration in `runtime`.
/// `gguf` replaces the transformer safetensors with one community GGUF file; the conditioner and keyframe VAE
/// stay on the published safetensors.
pub(crate) fn run(
    model: &Path,
    lora: &Path,
    request: &H3Request,
    (index, runtime): (usize, &Path),
    gguf: Option<&Path>,
    low_precision_attention: bool,
) -> Result<Generated> {
    run_mode(
        (model, &model.join("transformer")),
        Some(lora),
        request,
        (index, runtime),
        gguf,
        NoiseDraws::Seed(crate::models::minimax_h3::noise_draws(request.seed)),
        low_precision_attention,
    )
}

pub(crate) fn run_hyperflow(
    (model, transformer): (&Path, &Path),
    request: &H3Request,
    device: (usize, &Path),
    low_precision_attention: bool,
) -> Result<Generated> {
    run_mode(
        (model, transformer),
        None,
        request,
        device,
        None,
        NoiseDraws::Seed(crate::models::minimax_h3::noise_draws(request.seed)),
        low_precision_attention,
    )
}

fn run_mode(
    (model, transformer): (&Path, &Path),
    lora: Option<&Path>,
    request: &H3Request,
    (index, runtime): (usize, &Path),
    gguf: Option<&Path>,
    draws: NoiseDraws,
    low_precision_attention: bool,
) -> Result<Generated> {
    let device = Device::new(index)?;
    let (ops, sample) =
        Ops::with_sample_module(&device.ctx, crate::model_spec::SwigluRounding::Twice)?;
    let s = &device.stream;
    let mut blas = super::open_blas(
        &device,
        &ops,
        runtime,
        Rc::new(Closure::new(false, "MiniMax-H3 generate".into())),
    )?;
    let config = transformer.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config).with_context(|| format!("read {}", config.display()))?,
    )?)?;
    let hyperflow = spec.is_hyperflow()?;
    super::platform::check_hyperflow_storage(hyperflow, &spec)?;
    ensure!(
        hyperflow == lora.is_none() && (!hyperflow || gguf.is_none()),
        "HyperFlow requires stored fl2va weights without LoRA or GGUF; MiniMax-H3 requires LoRA"
    );
    let vae = VaeSpec::read(model)?;
    let audio_spec = AudioVaeSpec::read(model)?;
    let (geometry, layout) = request.layout(&spec)?;
    let normal = bind_normal(&device, sample)?;
    let mut kernels = BlockKernels::new(&device)?;
    let mut budget = H3Budget::sample(&device)?;
    let noise = video_noise(
        (&device, &normal),
        (&spec, &vae),
        (&geometry, &layout),
        request,
        &draws,
    )?;
    let noise_device_bytes =
        (noise.audio.len() + noise.posterior_eps.as_ref().map_or(0, |b| b.len())) * 4;
    let noise_charged = budget.charge_device("video_noise", noise_device_bytes)?;
    charge_request_host(
        &mut budget,
        "video_noise_host",
        &[
            std::mem::size_of_val(noise.anchor.as_slice()),
            std::mem::size_of_val(noise.video.as_slice()),
        ],
    )?;
    let (text, anchors) = match &draws {
        #[cfg(test)]
        NoiseDraws::Recorded(input) => {
            let mut text = input.conditioner.clone();
            if device.info.arch.fp16_stored_half() {
                crate::format::tensors::bf16_table_to_runtime_half("video_text", &mut text)?;
            }
            (text, input.anchors.clone())
        }
        NoiseDraws::Seed(_) => {
            let ws_before = blas.workspace_bytes();
            let text = condition(
                (&device, &mut blas, &mut budget.clone()),
                model,
                request,
                runtime,
            )?;
            budget.charge_device(
                "conditioner_blas_workspace",
                blas.workspace_bytes().saturating_sub(ws_before),
            )?;
            let anchors = keyframes(
                (&device, &blas, &mut budget.clone()),
                model,
                request,
                noise.posterior_eps.as_ref(),
            )?;
            (text, anchors)
        }
    };
    #[cfg(test)]
    let mut replay = match &draws {
        NoiseDraws::Recorded(_) => Some(Replay {
            initial: (Vec::new(), Vec::new()),
            refiner: Vec::new(),
            steps: Vec::new(),
            chunks: (0, 0),
        }),
        NoiseDraws::Seed(_) => None,
    };

    let video_rows = video_rows(
        (&spec, &vae),
        (&geometry, &layout),
        request,
        &noise,
        (&anchors, &text),
    )?;
    let audio = &noise.audio;
    #[cfg(test)]
    if let Some(replay) = &mut replay {
        replay.initial = (video_rows.clone(), s.clone_dtoh(audio)?);
    }

    charge_request_host(
        &mut budget,
        "video_request_host",
        &[
            std::mem::size_of_val(text.as_slice()),
            anchors
                .iter()
                .map(|anchor| std::mem::size_of_val(anchor.as_slice()))
                .sum(),
            std::mem::size_of_val(video_rows.as_slice()),
        ],
    )?;
    let sample_transient = video_rows.len() * 4 + text.len() * 2 + layout.rows() * 8;
    let ws_before_dit = blas.workspace_bytes();
    let (video, audio, mut hoist) = {
        let mut dit_budget = budget.clone();
        let dir = model.join("vae");
        let decoder = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
            .minimax_h3_vae_manifest(&vae)?;
        let bytes: usize = decoder
            .entries
            .iter()
            .filter(|(name, _)| {
                name.starts_with("decoder.") || name.starts_with("post_quant_conv.")
            })
            .map(|(_, entry)| entry.bytes)
            .sum();
        let decoder_read = bytes as f64
            / ReadKind::Bounce
                .calibrate(&dir, &decoder, Some(runtime))?
                .rate;
        let pcie = crate::backend::gpu::calibrate::pinned_h2d_rate(&device, Some(runtime))?;
        let probe = 32 << 20;
        let start = std::time::Instant::now();
        drop(crate::backend::gpu::copy::pinned_zeros::<u8>(
            &device.ctx,
            probe,
        )?);
        let pin_seconds_per_byte = start.elapsed().as_secs_f64() / probe as f64;
        let visits = crate::generate::prefill::placement_visits(request.evaluations, 1)?;
        let VideoTransformer {
            mut dit,
            table,
            adaln: adaln_plan,
            video_grid,
            audio_grid,
            scale,
        } = prepare_transformer(
            (&device, &mut blas, &mut dit_budget),
            (transformer, lora, gguf),
            (&spec, &layout),
            (
                request.evaluations,
                None,
                request.shifts,
                low_precision_attention,
            ),
            &mut |budget, args, bind_ffn| {
                choose_single_video_dit(
                    budget,
                    args,
                    bind_ffn,
                    (hyperflow, Placement::Derived, visits, sample_transient),
                    Some(super::placement::ColdVideo {
                        disk: args.disk,
                        pcie,
                        pin_seconds_per_byte,
                        compute: attention_floor(
                            (layout.rows(), spec.heads * spec.head_dim),
                            &device.info,
                        )? + linear_floor(&spec, layout.rows(), &device.info)?,
                        decoder: decoder_weight_bytes(&decoder),
                        decoder_read,
                    }),
                )
            },
        )?;
        #[cfg(test)]
        if let Some(replay) = &mut replay {
            replay.chunks = (dit.work.chunk, dit.text_work.chunk);
            dit.trace = Some(Vec::new());
            if let NoiseDraws::Recorded(input) = &draws {
                dit.trace_gate = Some((input.case, Rc::clone(&input.gate)));
            }
        }
        if low_precision_attention {
            super::bind_low_precision(
                &device,
                &mut kernels,
                &mut dit.work,
                &mut dit.text_work,
                &spec,
            )?;
        }
        let context = BlockContext {
            s,
            blas: &blas,
            kernels: &kernels,
            spec: &spec,
            lora_scale: scale,
        };
        let video = s.clone_htod(&video_rows)?;
        let text = s.clone_htod(&text)?;
        let hoist = {
            let disk_tier = !dit.hoist_ready()?;
            super::vae::hoist_video_vae(model, disk_tier, &device.info.arch, &mut dit_budget)?
        };
        dit.sample(
            &context,
            (&table, &adaln_plan),
            (&video_grid, &audio_grid),
            (&video, audio),
            &text,
        )?;
        #[cfg(test)]
        if let Some(replay) = &mut replay {
            replay.steps = dit
                .trace
                .take()
                .context("RUNNER_FAIL sample trace missing")?;
            replay.refiner = dit
                .refiner_trace
                .take()
                .context("RUNNER_FAIL refiner trace missing")?;
        }
        let (video, audio) = (s.clone_dtoh(&video)?, s.clone_dtoh(audio)?);
        (video, audio, hoist)
    };
    drop(noise);
    budget.release_device(noise_charged)?;
    budget.charge_device(
        "dit_blas_workspace",
        blas.workspace_bytes().saturating_sub(ws_before_dit),
    )?;
    let hoist_bytes = hoist.as_ref().map_or(0, |h| h.arena_bytes());
    budget.charge_host("vae_hoist", hoist_bytes)?;
    s.synchronize()?;
    ensure!(
        video.iter().chain(&audio).all(|v| v.is_finite()),
        "non-finite final latents"
    );

    let (video_latents, audio_latents) = decoder_latents(
        (&spec, &vae, &audio_spec),
        (&geometry, &layout),
        (&video, &audio),
    )?;
    let generated = decode::<false>(
        (&device, &mut blas, &mut budget),
        (model, request, hoist.take()),
        (&geometry, &vae, &audio_spec),
        (video_latents, audio_latents),
        super::Placement::Derived,
    )?;
    #[cfg(test)]
    let generated = Generated {
        #[cfg(feature = "cuda")]
        conditioner: text,
        #[cfg(feature = "cuda")]
        anchors,
        replay,
        ..generated
    };
    Ok(generated)
}

pub(super) fn video_latent_entry(values: &[f32], fp16: bool) -> Result<Vec<bf16>> {
    let mut rounded: Vec<bf16> = values.iter().copied().map(bf16::from_f32).collect();
    ensure!(
        crate::format::tensors::bf16_finite(&rounded),
        "video latent input is nonfinite after BF16 entry cast"
    );
    if fp16 {
        crate::format::tensors::bf16_table_to_runtime_half("video_latent", &mut rounded)?;
    }
    Ok(rounded)
}

#[cfg(test)]
#[test]
fn sm75_vae_latent_entry_stores_fp16_one() {
    let fp16 = video_latent_entry(&[1.0, 0.5, -1.0], true).unwrap();
    assert_eq!(fp16[0].to_bits(), 0x3c00);
    assert_eq!(fp16[1].to_bits(), 0x3800);
    assert_eq!(fp16[2].to_bits(), 0xbc00);
    let kept = video_latent_entry(&[1.0], false).unwrap();
    assert_eq!(kept[0].to_bits(), 0x3f80);
}

fn video_decode_device(
    (device, blas): (&Device, &Blas),
    (decoder, work, tiles): (&VideoDecoder, &mut TileWork, &VaeTiles),
    (geometry, vae, total_frames): (&Geometry, &VaeSpec, usize),
    video_latents: &[f32],
) -> Result<CudaSlice<bf16>> {
    let s = &device.stream;
    let mut decoded =
        s.alloc_zeros::<bf16>(vae.out_channels * total_frames * geometry.height * geometry.width)?;
    let rounded = video_latent_entry(video_latents, device.info.arch.fp16_stored_half())?;
    let latents = s.clone_htod(&rounded)?;
    drop(rounded);
    let plan = decoder.decode(
        s,
        blas,
        work,
        tiles,
        LatentVideo {
            data: &latents,
            frames: geometry.latent_frames,
            height: geometry.height / vae.spatial_ratio,
            width: geometry.width / vae.spatial_ratio,
        },
        &mut decoded,
    )?;
    ensure!(
        plan.frames == geometry.frames,
        "decoded {} frames, resolved geometry has {}",
        plan.frames,
        geometry.frames
    );
    Ok(decoded)
}

fn decode<const SERIAL: bool>(
    (device, blas, parent_budget): (&Device, &mut Blas, &mut H3Budget),
    (model, request, mut hoist): (&Path, &H3Request, Option<super::vae::VaeHoist>),
    (geometry, vae, audio_spec): (&Geometry, &VaeSpec, &AudioVaeSpec),
    (video_latents, audio_latents): (Vec<f32>, Vec<f32>),
    placement: super::Placement,
) -> Result<Generated> {
    let s = &device.stream;
    let r = vae.spatial_ratio;
    #[cfg(test)]
    let lc = vae.latent_channels;
    let (lh, lw) = (request.height / r, request.width / r);
    let latent_frames = geometry.latent_frames;
    let ac = audio_spec.latent_channels;
    let latents = audio_latents.len() / (2 * ac);

    let vae_dir = model.join("vae");
    let vae_manifest = MappedCheckpoint::open_component(&vae_dir, "diffusion_pytorch_model")?
        .minimax_h3_vae_manifest(vae)?;
    let audio_dir = model.join("audio_vae");
    let audio_manifest = MappedCheckpoint::open_component(&audio_dir, "diffusion_pytorch_model")?
        .minimax_h3_audio_vae_manifest(audio_spec)?;
    let tiles = VaeTiles::released(vae, request.height, request.width)?;
    let clip = vae.chunk_latents() + vae.overlap_latents();
    let tile = (clip, tiles.height / r, tiles.width / r);
    let decode_plan = crate::models::minimax_h3::DecodePlan::new(vae, latent_frames)?;
    let (lead, pre) = (
        vae.chunk_latents() * vae.temporal_ratio,
        vae.frame_pre_padding(),
    );
    let total_frames = decode_plan.chunks * (lead - pre) + clip * vae.temporal_ratio - lead - pre;
    let pixels = request.height * request.width;
    let weights = decoder_bytes(&vae_manifest, &audio_manifest);
    let work_bytes = TileWork::bytes(vae, tile)
        + decode_bytes(vae, &tiles)?
        + 2 * vae.out_channels * total_frames * pixels
        + 2 * video_latents.len()
        + 4 * audio_latents.len()
        + AudioDecoder::work_bytes(audio_spec, (2, latents))?;
    let planned = weights + work_bytes;
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_release": {
                "device_remaining_bytes": parent_budget.device_remaining,
                "decoder_weight_bytes": weights, "decode_work_bytes": work_bytes,
                "planned_bytes": planned, "total_bytes": parent_budget.device_total}})
        );
    }
    let decoder_weights = decoder_weight_bytes(&vae_manifest);
    let future =
        work_bytes + weights - decoder_weights + 3 * decode_plan.frames * pixels + (1 << 30);
    let mut video_budget = parent_budget.clone();
    let hoist_bytes = hoist.as_ref().map_or(0, |h| h.arena_bytes());
    let decoder = VideoDecoder::new(
        device,
        vae,
        &vae_dir,
        &vae_manifest,
        (future, placement),
        hoist.as_mut(),
        &mut video_budget,
    )?;
    drop(hoist);
    if hoist_bytes > 0 {
        video_budget.release_host(hoist_bytes)?;
        parent_budget.release_host(hoist_bytes)?;
    }
    let work_before = video_budget.device_remaining;
    let mut work = decoder.work(
        device,
        blas,
        &tiles,
        (latent_frames, lh, lw),
        &mut video_budget,
    )?;
    let work_charged = work_before - video_budget.device_remaining;
    #[cfg(test)]
    if SERIAL {
        drop(work);
        work = TileWork::new(s, vae, tile, (1, tiles.count()))?;
    }
    decoder.bind(blas, &work)?;
    let decoded = video_decode_device(
        (device, blas),
        (&decoder, &mut work, &tiles),
        (geometry, vae, total_frames),
        &video_latents,
    )?;
    let frames = geometry.frames;
    drop(work);
    video_budget.release_device(work_charged)?;
    video_budget.charge_device("video_decoded_output", decoded.len() * 2)?;
    #[cfg(test)]
    let video_decoded = s
        .clone_dtoh(&decoded)?
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    let rgb = decoder.rgb(
        device,
        &decoded,
        (frames, total_frames, pixels),
        &video_budget,
    )?;
    let video_u8 = s.clone_dtoh(&rgb)?;
    drop((rgb, decoded, decoder));
    let mut audio_budget = parent_budget.clone();
    let audio_decoder = AudioDecoder::new(
        device,
        audio_spec,
        &audio_dir,
        &audio_manifest,
        &mut audio_budget,
    )?;
    let audio_device = s.clone_htod(&audio_latents)?;
    let pcm = s.clone_dtoh(&audio_decoder.decode((s, blas), &audio_device, (2, latents))?)?;

    Ok(Generated {
        output: H3Output {
            frames,
            height: request.height,
            width: request.width,
            video: video_u8,
            samples: pcm.len() / 2,
            sampling_rate: audio_spec.sampling_rate,
            audio: pcm,
        },
        #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
        conditioner: Vec::new(),
        #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
        anchors: Vec::new(),
        #[cfg(test)]
        video_latents: (vec![1, lc, latent_frames, lh, lw], video_latents),
        #[cfg(test)]
        audio_latents: (vec![2, ac, latents], audio_latents),
        #[cfg(test)]
        video_decoded: (
            vec![
                1,
                vae.out_channels,
                total_frames,
                request.height,
                request.width,
            ],
            video_decoded,
        ),
        #[cfg(test)]
        replay: None,
    })
}

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(super) fn same_f32_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter()
        .map(|x| x.to_bits())
        .eq(b.iter().map(|x| x.to_bits()))
}

mod image;

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod video;

#[cfg(test)]
pub(super) use image::image_condition;
#[cfg(test)]
pub(crate) use image::image_pass;
pub use image::{ImageSession, image_latents};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use video::VideoSession;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
use video::{
    DecoderVisitCost, VideoDecodeGeometry, pre_fault_bytes, readback_pinned_chunks,
    resident_work_room, with_readback_pointer,
};

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(super) use tests::*;
