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
use crate::backend::cuda::Device;
use crate::backend::cuda::calibrate::closure::Closure;
use crate::backend::cuda::cubin;
use crate::backend::cuda::engine::models::vision::LayerNormTower;
use crate::backend::cuda::ops::blas::Blas;
use crate::backend::cuda::ops::common::Ops;
use crate::backend::cuda::weights::WeightCatalog;
use crate::backend::cuda::weights::disk_read::ReaderCalibration;
use crate::backend::cuda::weights::disk_read::STAGE_READ_LIMIT;
use crate::backend::cuda::weights::disk_read::dense_supply_workers;
use crate::backend::cuda::weights::disk_read::stage_read;
use crate::backend::gpu::CudaSlice;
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

/// Conditioner stage: Qwen3-VL decoder layers `0..TEXT_ENCODER_LAYER` (released on return) map the prompt to the
/// transformer's BF16 text rows `[rows, hidden]`. A prompt with image tokens also loads the vision tower.
fn condition(
    (device, blas, budget): (&Device, &mut Blas, &mut H3Budget),
    model: &Path,
    request: &H3Request,
    runtime: &Path,
) -> Result<Vec<bf16>> {
    let encoder = model.join("text_encoder");
    let spec = crate::model_spec::ModelSpec::read(&encoder)?;
    let image_token = spec
        .vision
        .as_ref()
        .context("text encoder without vision")?
        .image_token;
    condition_prompt(
        (device, blas, budget),
        model,
        &video_conditioner_prompt(request, image_token),
        runtime,
    )
}

fn video_conditioner_prompt(request: &H3Request, image_token: u32) -> ConditionerPrompt {
    ConditionerPrompt {
        modality: request
            .token_ids
            .iter()
            .map(|&id| u8::from(id == image_token))
            .collect(),
        tokens: request.token_ids.clone(),
        grids: request.grids.clone(),
        pixels: request.pixel_values.clone(),
    }
}

fn condition_prompt(
    (device, blas, budget): (&Device, &mut Blas, &mut H3Budget),
    model: &Path,
    prompt: &ConditionerPrompt,
    runtime: &Path,
) -> Result<Vec<bf16>> {
    use crate::backend::cuda::ops::common::CommonOpsRef;
    let encoder = model.join("text_encoder");
    let spec = crate::model_spec::ModelSpec::read(&encoder)?;
    let image_token = spec
        .vision
        .as_ref()
        .context("text encoder without vision")?
        .image_token;
    let manifest = MappedCheckpoint::open_component(&encoder, "model")?
        .minimax_h3_conditioner_manifest(&spec, TEXT_ENCODER_LAYER)?;
    let workers = dense_supply_workers(&encoder, &manifest, Some(runtime))?.workers;
    let hidden = spec.hidden as usize;
    let fp16 = device.info.arch.fp16_stored_half();
    let table = conditioner_table(&encoder, &manifest, prompt, image_token, hidden, fp16)?;
    let runs = image_runs(&prompt.tokens, image_token);
    ensure!(
        runs.is_empty() == prompt.grids.is_empty()
            && prompt.grids.is_empty() == prompt.pixels.is_empty(),
        "image runs, grids and pixels disagree"
    );
    let count = prompt.tokens.len();
    let (mut conditioner, merged, encoded) = if runs.is_empty() {
        (
            Conditioner::new(
                (device, budget),
                &spec,
                (TEXT_ENCODER_LAYER, count, 0),
                Source::new(&encoder, &manifest, fp16),
                Placement::Derived,
                1,
                workers,
            )?,
            Vec::new(),
            None,
        )
    } else {
        let mut catalog =
            WeightCatalog::load_with_policy(&encoder, &spec, device, LoadPolicy::VisionOnly)?;
        let vision_weight_bytes = catalog.bytes;
        let tower = crate::backend::cuda::engine::models::vision::LayerNormTower::from_catalog(
            &spec,
            &mut catalog,
            device,
            CommonOpsRef::new(&device.ctx)?,
        )?;
        ensure!(
            catalog.tensors.is_empty(),
            "vision binding left unloaded owners"
        );
        device.finish_upload()?;
        budget.charge_device("vision_tower", vision_weight_bytes)?;
        let input = crate::media::vision_input::MultimodalInput {
            input_ids: &prompt.tokens,
            modality_ids: &prompt.modality,
            pixel_values: &prompt.pixels,
            grids: &prompt.grids,
            audio: &[],
        };
        let media = crate::backend::cuda::engine::models::vision::LayerNormTower::request_bytes(
            &spec, &input, count, false,
        )?;
        let conditioner = Conditioner::new(
            (device, budget),
            &spec,
            (TEXT_ENCODER_LAYER, count, media),
            Source::new(&encoder, &manifest, fp16),
            Placement::Derived,
            1,
            workers,
        )?;
        let prepared = tower.prepare(
            device,
            blas,
            &input,
            input.validate(&spec, count)?,
            0,
            false,
        )?;
        let encoded = tower.encode(&device.stream, blas, prepared, None)?;
        #[cfg(test)]
        println!("HYPERFLOW_VISION_ENCODER_CALL rows={count} calls=1");
        let merged = device.stream.clone_dtoh(&encoded.features)?;
        (conditioner, merged, Some(encoded))
    };
    conditioner.prepare(blas, count)?;
    finish_conditioner(
        (device, blas),
        &mut conditioner,
        (&spec, prompt, image_token),
        &table,
        (&merged, &runs),
        encoded
            .as_ref()
            .map_or(&[], |item| item.deepstack.as_slice()),
    )
}

fn conditioner_table(
    encoder: &Path,
    manifest: &TensorManifest,
    prompt: &ConditionerPrompt,
    image_token: u32,
    hidden: usize,
    fp16: bool,
) -> Result<std::collections::BTreeMap<u32, Vec<bf16>>> {
    let ids: Vec<u32> = prompt
        .tokens
        .iter()
        .copied()
        .filter(|&id| id != image_token)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let rows = embedding_rows(
        &mut Source::new(encoder, manifest, fp16),
        "model.language_model.embed_tokens.weight",
        hidden,
        &ids,
        fp16,
    )?;
    Ok(ids
        .iter()
        .zip(rows.chunks(hidden))
        .map(|(&id, row)| (id, row.to_vec()))
        .collect())
}

fn finish_conditioner(
    (device, blas): (&Device, &Blas),
    conditioner: &mut Conditioner,
    (spec, prompt, image_token): (&crate::model_spec::ModelSpec, &ConditionerPrompt, u32),
    table: &std::collections::BTreeMap<u32, Vec<bf16>>,
    (merged, runs): (&[bf16], &[(usize, usize)]),
    deepstack: &[CudaSlice<bf16>],
) -> Result<Vec<bf16>> {
    let hidden = spec.hidden as usize;
    let embeds = conditioner_embeds(prompt, image_token, table, merged, hidden)?;
    let rope = conditioner_rope(spec, prompt)?;
    let mut taps = conditioner.forward(
        &device.stream,
        blas,
        &ConditionerInput {
            embeds: &embeds,
            deepstack,
            runs,
            rope: &rope,
        },
        &[TEXT_ENCODER_LAYER],
    )?;
    taps.pop().context("conditioner returned no tap")
}

/// Each ordered keyframe maps to normalized `[latent_channels, height / r, width / r]` latents.
fn keyframes(
    (device, blas, budget): (&Device, &Blas, &mut H3Budget),
    model: &Path,
    request: &H3Request,
    eps: Option<&CudaSlice<f32>>,
) -> Result<Vec<Vec<f32>>> {
    if request.keyframes.is_empty() {
        return Ok(Vec::new());
    }
    let eps = eps.context("keyframes require posterior noise")?;
    let spec = VaeSpec::read(model)?;
    let vae_dir = model.join("vae");
    let manifest = MappedCheckpoint::open_component(&vae_dir, "diffusion_pytorch_model")?
        .minimax_h3_vae_manifest(&spec)?;
    let mut stage = VideoEncodeStage::new(
        (device, budget),
        (&spec, &vae_dir, &manifest),
        [request.height, request.width],
    )?;
    stage.run(device, blas, request, eps)
}

struct VideoEncodeStage {
    encoder: KeyframeEncoder,
    tiles: VaeTiles,
    work: EncodeWork,
}

impl VideoEncodeStage {
    fn new(
        (device, budget): (&Device, &mut H3Budget),
        (spec, dir, manifest): (&VaeSpec, &Path, &TensorManifest),
        [height, width]: [usize; 2],
    ) -> Result<Self> {
        let encoder = KeyframeEncoder::new(device, spec, dir, manifest, budget)?;
        let tiles = VaeTiles::released(spec, height, width)?;
        let work = EncodeWork::new(&device.stream, &encoder, (tiles.height, tiles.width))?;
        budget.charge_device("video_encode_work", work.device_bytes())?;
        Ok(Self {
            encoder,
            tiles,
            work,
        })
    }

    fn run(
        &mut self,
        device: &Device,
        blas: &Blas,
        request: &H3Request,
        eps: &CudaSlice<f32>,
    ) -> Result<Vec<Vec<f32>>> {
        let s = &device.stream;
        let mut anchors = Vec::with_capacity(request.keyframes.len());
        for (_, pixels) in &request.keyframes {
            let frame = s.clone_htod(pixels)?;
            let [_, _, latents] = self.encoder.encode(
                (s, blas),
                &mut self.work,
                &self.tiles,
                (&frame, request.height, request.width),
                eps,
            )?;
            #[cfg(test)]
            println!("H3_VIDEO_KEYFRAME_ENCODER_CALL calls=1");
            anchors.push(s.clone_dtoh(&latents)?);
        }
        Ok(anchors)
    }
}

/// Resident BF16 and F32 video weights plus the published F32 audio weights.
fn decoder_bytes(video: &TensorManifest, audio: &TensorManifest) -> usize {
    decoder_weight_bytes(video)
        + audio
            .entries
            .values()
            .filter(|e| e.load)
            .map(|e| e.bytes)
            .sum::<usize>()
}

/// Packed video rows become NCTHW; channel-major stereo rows become NCL. Both outputs are denormalized F32.
fn decoder_latents(
    (spec, vae, audio_spec): (&H3Spec, &VaeSpec, &AudioVaeSpec),
    (geometry, layout): (&Geometry, &PackedLayout),
    (video, audio): (&[f32], &[f32]),
) -> Result<(Vec<f32>, Vec<f32>)> {
    let width = spec.video_row_width();
    ensure!(
        video.len() == layout.video_indices.len() * width
            && audio.len() == layout.audio_indices.len() * spec.audio_in_channels
            && spec.in_channels == vae.latent_channels
            && spec.audio_in_channels == audio_spec.latent_channels,
        "decoder handoff differs from packed video/audio extents"
    );
    let generated = &video[layout.condition_video_rows * width..];
    let mut video_latents = unpatchify_latents(
        generated,
        (
            vae.latent_channels,
            geometry.latent_frames,
            geometry.latent_height,
            geometry.latent_width,
        ),
        spec.patch,
    );
    let plane = geometry.latent_frames * geometry.latent_height * geometry.latent_width;
    for (c, chunk) in video_latents.chunks_mut(plane).enumerate() {
        for v in chunk {
            *v = *v * vae.latents_std[c] + vae.latents_mean[c];
        }
    }
    let (ac, latents) = (audio_spec.latent_channels, geometry.audio_latents);
    let mut audio_latents = vec![0f32; audio.len()];
    for ch in 0..2 {
        for t in 0..latents {
            for c in 0..ac {
                audio_latents[(ch * ac + c) * latents + t] = audio[(ch * latents + t) * ac + c]
                    * audio_spec.latents_std[c]
                    + audio_spec.latents_mean[c];
            }
        }
    }
    Ok((video_latents, audio_latents))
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

struct VideoTransformer {
    dit: Dit,
    table: AdalnTable,
    adaln: AdalnPlan,
    video_grid: Schedule,
    audio_grid: Schedule,
    scale: f32,
}

/// The rate each priced stage is priced at, measured on the files that stage loads at the reader
/// count its directory's calibration gives: one probe a stage, its windows spread over the leaf
/// drives behind the directory's device. The first stage is probed at `workers` and at every
/// reader count too: the second array is its rate at each, in [`READER_COUNTS`] order. The third
/// array holds each stage directory's reader-count calibration.
fn stage_read_rates(
    (runtime, workers): (&Path, usize),
    stages: [(&Path, &TensorManifest); 3],
) -> Result<([f64; 3], [f64; 4], [ReaderCalibration; 3])> {
    let [text, transformer, decoder] =
        stages.map(|(dir, manifest)| dense_supply_workers(dir, manifest, Some(runtime)));
    let calibrations = [text?, transformer?, decoder?];
    let counts = [workers, calibrations[1].workers, calibrations[2].workers];
    let mut disk = [0.0; 3];
    let mut readers = [0.0; 4];
    for (stage, ((dir, manifest), count)) in stages.into_iter().zip(counts).enumerate() {
        let drives = crate::backend::cuda::weights::disk_read::block_drive_count(dir)?.0;
        let read = stage_read(
            dir,
            manifest,
            runtime,
            (count, drives),
            STAGE_READ_LIMIT,
            stage == 0,
        )?;
        disk[stage] = read.rate();
        if stage == 0 {
            readers = read
                .rounds
                .expect("the first stage's probe reads every reader count");
        }
    }
    Ok((disk, readers, calibrations))
}

/// The reader-count calibrations of the conditioner's, the transformer's and the decoder's
/// directories as a plan line prints them.
fn calibration_report(
    [text, transformer, decoder]: [&Path; 3],
    calibrations: [ReaderCalibration; 3],
) -> serde_json::Value {
    let entry = |dir: &Path, calibration: ReaderCalibration| {
        serde_json::json!({
            "directory": dir.file_name().and_then(|name| name.to_str()).unwrap_or(""),
            "calibration": calibration.report(),
        })
    };
    serde_json::json!({
        "conditioner": entry(text, calibrations[0]),
        "dit": entry(transformer, calibrations[1]),
        "decoder": entry(decoder, calibrations[2]),
    })
}

/// The decoder groups a video placement priced: the chosen group's tile batch, stage limit,
/// placement, inputs and reader prices, and every group's price.
#[cfg(any(feature = "cuda", feature = "rocm"))]
type PricedGroups = (
    usize,
    usize,
    crate::generate::prefill::PricedDense,
    serde_json::Value,
    [crate::generate::prefill::ReaderPrice; 4],
    Vec<serde_json::Value>,
);

/// The inputs of a placement price as the plan line prints them.
fn placement_inputs(
    stages: &[crate::generate::prefill::DenseStage<'_>],
    (device, host, page): (usize, usize, usize),
    rates: crate::generate::prefill::StageRates,
    (decoder_stream_layer_seconds, stage_workers): (f64, [usize; 3]),
) -> serde_json::Value {
    serde_json::json!({
        "stages": stages
            .iter()
            .map(|stage| serde_json::json!({
                "device": stage.device, "source": stage.source, "visits": stage.visits,
                "load_scratch": stage.load_scratch, "device_staging": stage.device_staging,
                "fill_largest": stage.fill_largest, "fill_workers": stage.fill_workers,
                "resident_preload_bytes": stage.resident_preload_bytes,
                "compute_floor": stage.compute_floor}))
            .collect::<Vec<_>>(),
        "limits": [device, host, page], "pcie": rates.pcie, "disk": rates.disk,
        "decoder_stream_layer_seconds": decoder_stream_layer_seconds, "stage_workers": stage_workers})
}

/// The transformer's manifest and the directory its shards load from.
fn transformer_source(
    (transformer, gguf): (&Path, Option<&Path>),
    spec: &H3Spec,
) -> Result<(PathBuf, TensorManifest)> {
    match gguf {
        Some(path) => {
            let gguf = crate::format::gguf::GgufFile::open(path)?;
            Ok((
                path.parent().context("GGUF directory")?.to_path_buf(),
                MappedCheckpoint::minimax_h3_gguf_manifest(spec, &gguf)?,
            ))
        }
        None => Ok((
            transformer.to_path_buf(),
            MappedCheckpoint::open_component(transformer, "diffusion_pytorch_model")?
                .minimax_h3_manifest(spec)?,
        )),
    }
}

fn prepare_transformer(
    (device, blas, budget): (&Device, &mut Blas, &mut H3Budget),
    (transformer, lora, gguf): (&Path, Option<&Path>, Option<&Path>),
    (spec, layout): (&H3Spec, &PackedLayout),
    (evaluations, requests, shifts, low_precision_attention): (usize, usize, (f64, f64), bool),
    choose: &mut super::VideoPlacementChooser<'_>,
) -> Result<VideoTransformer> {
    let hyperflow = spec.is_hyperflow()?;
    super::platform::check_hyperflow_storage(hyperflow, spec)?;
    let (source_dir, manifest) = transformer_source((transformer, gguf), spec)?;
    let adapter = lora
        .map(|lora| -> Result<_> {
            let dir = lora.parent().context("LoRA directory")?;
            let stem = lora
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".safetensors"))
                .context("LoRA file stem")?;
            let (manifest, adapter) =
                MappedCheckpoint::open_component(dir, stem)?.minimax_h3_lora_manifest(spec)?;
            Ok((dir, manifest, adapter))
        })
        .transpose()?;
    let (rank, scale) = adapter
        .as_ref()
        .map_or((0, 0.0), |(_, _, a)| (a.rank, a.scale));
    let (video_grid, audio_grid) = if hyperflow {
        ensure!(
            shifts == (12.0, 3.0),
            "HyperFlow requires video/audio shifts12/3"
        );
        hyperflow_schedules(evaluations)?
    } else {
        (
            Schedule::new(evaluations + 1, shifts.0)?,
            Schedule::new(evaluations + 1, shifts.1)?,
        )
    };
    let plan = if hyperflow {
        hyperflow_steps(evaluations)?
            .into_iter()
            .map(|step| RowTimesteps::hyperflow(layout, &step))
            .collect()
    } else {
        row_timestep_plan(layout, &video_grid, &audio_grid)?
    };
    let adaln_plan = AdalnPlan::build(layout, &plan)?;
    let table = AdalnTable::build(device, blas, &source_dir, &manifest, spec, &adaln_plan)?;
    budget.charge_device("adaln_table", table.device_bytes())?;
    let base = Source::new(&source_dir, &manifest, device.info.arch.fp16_stored_half());
    let lora = adapter
        .as_ref()
        .map(|(dir, manifest, _)| Source::new(dir, manifest, device.info.arch.fp16_stored_half()));
    let dit = Dit::with_placement(
        (device, blas, budget),
        spec,
        (rank, layout, &table),
        (base, lora),
        // One supply serves every request of the session.
        (
            crate::generate::prefill::placement_visits(plan.len(), requests)?,
            low_precision_attention,
        ),
        choose,
    )?;
    Ok(VideoTransformer {
        dit,
        table,
        adaln: adaln_plan,
        video_grid,
        audio_grid,
        scale,
    })
}

struct VideoNoise {
    posterior_eps: Option<CudaSlice<f32>>,
    anchor: Vec<f32>,
    video: Vec<f32>,
    audio: CudaSlice<f32>,
}

fn video_noise(
    (device, normal): (&Device, &crate::backend::gpu::CudaFunction),
    (spec, vae): (&H3Spec, &VaeSpec),
    (geometry, layout): (&Geometry, &PackedLayout),
    request: &H3Request,
    draws: &NoiseDraws,
) -> Result<VideoNoise> {
    let s = &device.stream;
    let (r, lc) = (vae.spatial_ratio, vae.latent_channels);
    let (lh, lw) = (request.height / r, request.width / r);
    let plane = lh * lw;
    let latent_frames = geometry.latent_frames;
    let (anchor_count, video_count) = (lc * plane, lc * latent_frames * plane);
    let audio_count = layout.audio_indices.len() * spec.audio_in_channels;

    let condition_count = anchor_count
        .checked_mul(request.keyframes.len())
        .context("conditioning noise extent overflow")?;
    let posterior_eps = if request.keyframes.is_empty() {
        None
    } else {
        Some(draws.draw(device, normal, 0, anchor_count)?)
    };
    let anchor_noise = if condition_count == 0 {
        Vec::new()
    } else {
        let draw = draws.draw(device, normal, 1, condition_count)?;
        s.clone_dtoh(&draw)?
    };
    let video_noise = {
        let draw = draws.draw(device, normal, 2, video_count)?;
        s.clone_dtoh(&draw)?
    };
    let audio = draws.draw(device, normal, 3, audio_count)?;

    Ok(VideoNoise {
        posterior_eps,
        anchor: anchor_noise,
        video: video_noise,
        audio,
    })
}

fn video_rows(
    (spec, vae): (&H3Spec, &VaeSpec),
    (geometry, layout): (&Geometry, &PackedLayout),
    request: &H3Request,
    noise: &VideoNoise,
    (anchors, text): (&[Vec<f32>], &[bf16]),
) -> Result<Vec<f32>> {
    let (r, lc) = (vae.spatial_ratio, vae.latent_channels);
    let (lh, lw) = (request.height / r, request.width / r);
    let plane = lh * lw;
    let latent_frames = geometry.latent_frames;
    let (anchor_count, video_count) = (lc * plane, lc * latent_frames * plane);
    let audio_count = layout.audio_indices.len() * spec.audio_in_channels;

    let VideoNoise {
        anchor: anchor_noise,
        video: video_noise,
        audio,
        ..
    } = noise;
    let condition_count = anchor_count
        .checked_mul(request.keyframes.len())
        .context("conditioning noise extent overflow")?;
    let patch = spec.patch;
    let condition_rows = {
        let t = KEYFRAME_NOISE_AUG as f32;
        let mixed: Vec<f32> = anchors
            .iter()
            .flatten()
            .zip(anchor_noise)
            .map(|(&x, &n)| t * x + (1.0 - t) * n)
            .collect();
        let mut rows = Vec::with_capacity(condition_count);
        for anchor in mixed.chunks_exact(anchor_count) {
            patchify_latents_into(anchor, (lc, 1, lh, lw), [1, patch[1], patch[2]], &mut rows);
        }
        rows
    };
    let width = spec.video_row_width();
    ensure!(
        anchors.len() == request.keyframes.len()
            && anchors.iter().all(|anchor| anchor.len() == anchor_count)
            && condition_rows.len() == layout.condition_video_rows * width
            && video_noise.len() == video_count
            && (layout.video_indices.len() - layout.condition_video_rows) * width == video_count
            && audio.len() == audio_count
            && request.text_tags.len() == text.len() / spec.text_dim,
        "native draws do not match the packed layout: anchor {}, video {}, audio {}, text rows {}",
        anchor_noise.len(),
        video_noise.len(),
        audio.len(),
        request.text_tags.len()
    );
    let mut video_rows = condition_rows;
    patchify_latents_into(
        video_noise,
        (lc, latent_frames, lh, lw),
        patch,
        &mut video_rows,
    );
    Ok(video_rows)
}

fn bind_normal(
    device: &Device,
    sample: std::sync::Arc<crate::backend::gpu::CudaModule>,
) -> Result<crate::backend::gpu::CudaFunction> {
    let module = if device.info.arch.fp16_stored_half() {
        cubin::module(&device.ctx, "sample")?
    } else {
        sample
    };
    module
        .load_function("philox_normal_f32")
        .context("bind H3 Philox normal kernel")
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
                1,
                request.shifts,
                low_precision_attention,
            ),
            &mut |budget, args, bind_ffn| {
                choose_single_video_dit(
                    budget,
                    args,
                    bind_ffn,
                    (hyperflow, Placement::Derived, visits, sample_transient),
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
        rounded.iter().all(|x| x.is_finite()),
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
    let mut work = decoder.work(device, &tiles, (latent_frames, lh, lw), &mut video_budget)?;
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

/// Greedy expansion. The published sampler is not used. `aspect_ratio` is required and ignored.
fn expand_prompt(
    dir: &Path,
    prompt: &str,
    options: &crate::models::minimax_h3::ImageRunOptions,
) -> Result<String> {
    let system = std::fs::read_to_string(dir.join("prompt/t2i/system_prompt.txt"))
        .context("expander system prompt")?;
    let task = std::fs::read_to_string(dir.join("prompt/t2i/task_prompt.txt"))
        .context("expander task prompt")?;
    let rendered = crate::serve::http::render_image_messages(
        dir,
        &system,
        &format!("{task}\n\ninput_text:\n{prompt}"),
    )?;
    let ids = crate::format::detok::Shared::load(dir)?.encode_chat(&rendered)?;
    let spec = crate::model_spec::ModelSpec::read(dir)?;
    let room = ids
        .len()
        .checked_add(crate::models::minimax_h3::IMAGE_MAX_SEQUENCE_LENGTH)
        .context("expander capacity overflows")?;
    ensure!(
        room <= spec.max_position as usize,
        "expander prompt needs {room} positions, the model has {}",
        spec.max_position
    );
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(options.runtime_dir.clone()),
        device_budget_gib: None,
    };
    let mut model = crate::generate::model::Model::load(dir, options.device, room, None, settings)?;
    let generated = crate::generate::model::generate_plain(
        &mut model,
        &ids,
        crate::models::minimax_h3::IMAGE_MAX_SEQUENCE_LENGTH,
        false,
        false,
        None,
        &mut |_| true,
    )?;
    drop(model);
    let text = crate::format::tokenizer::decode(dir, &generated.ids)?;
    let parts: Vec<&str> = text.split("</think>").collect();
    ensure!(
        parts.len() == 2,
        "expander output is not one thinking block"
    );
    let value: serde_json::Value =
        serde_json::from_str(parts[1].trim()).context("expander output is not JSON")?;
    let obj = value
        .as_object()
        .context("expander output is not an object")?;
    ensure!(
        obj.len() == 2 && obj.contains_key("expanded_caption") && obj.contains_key("aspect_ratio"),
        "expander output keys"
    );
    let caption = obj
        .get("expanded_caption")
        .and_then(|v| v.as_str())
        .context("expander expanded_caption")?;
    ensure!(
        obj.get("aspect_ratio").and_then(|v| v.as_str()).is_some(),
        "expander aspect_ratio"
    );
    ensure!(!caption.is_empty(), "expander caption is empty");
    Ok(caption.to_string())
}

struct ConditionerStage {
    dir: PathBuf,
    spec: crate::model_spec::ModelSpec,
    manifest: TensorManifest,
    vision: Option<LayerNormTower>,
    conditioner: Conditioner,
    blas: Blas,
    image_token: u32,
}

fn conditioner_vision_input(
    prompt: &ConditionerPrompt,
) -> crate::media::vision_input::MultimodalInput<'_> {
    crate::media::vision_input::MultimodalInput {
        input_ids: &prompt.tokens,
        modality_ids: &prompt.modality,
        pixel_values: &prompt.pixels,
        grids: &prompt.grids,
        audio: &[],
    }
}

impl ConditionerStage {
    fn run(&mut self, device: &Device, prompt: &ConditionerPrompt) -> Result<Vec<bf16>> {
        let runs = image_runs(&prompt.tokens, self.image_token);
        ensure!(
            runs.is_empty() == self.vision.is_none(),
            "resident vision input changed"
        );
        let fp16 = device.info.arch.fp16_stored_half();
        let table = conditioner_table(
            &self.dir,
            &self.manifest,
            prompt,
            self.image_token,
            self.spec.hidden as usize,
            fp16,
        )?;
        let encoded = self
            .vision
            .as_ref()
            .map(|tower| -> Result<_> {
                let input = conditioner_vision_input(prompt);
                let prepared = tower.prepare(
                    device,
                    &mut self.blas,
                    &input,
                    input.validate(&self.spec, prompt.tokens.len())?,
                    0,
                    false,
                )?;
                let encoded = tower.encode(&device.stream, &self.blas, prepared, None)?;
                #[cfg(test)]
                println!(
                    "HYPERFLOW_VISION_ENCODER_CALL rows={} calls=1",
                    prompt.tokens.len()
                );
                Ok(encoded)
            })
            .transpose()?;
        let merged = encoded
            .as_ref()
            .map(|encoded| device.stream.clone_dtoh(&encoded.features))
            .transpose()?
            .unwrap_or_default();
        finish_conditioner(
            (device, &self.blas),
            &mut self.conditioner,
            (&self.spec, prompt, self.image_token),
            &table,
            (&merged, &runs),
            encoded
                .as_ref()
                .map_or(&[], |item| item.deepstack.as_slice()),
        )
    }
}

/// Lower bound on the compute of one transformer block in seconds: its attention,
/// 4 x rows^2 x (heads x head_dim) FLOPs, over the dense tensor rate of the device.
fn attention_floor(
    (rows, width): (usize, usize),
    info: &crate::backend::setup::DeviceInfo,
) -> Result<f64> {
    let rate = info.peak_tensor_ops_per_second(false)?;
    Ok(4.0 * rows as f64 * rows as f64 * width as f64 / rate)
}

/// Least linear seconds of one transformer block over `rows` rows at the tensor peak: dense and
/// rank-factorized products (`2 rows rank (in + out)`) at the 16-bit rate, int8 products at the int8
/// rate.
fn linear_floor(
    spec: &H3Spec,
    rows: usize,
    info: &crate::backend::setup::DeviceInfo,
) -> Result<f64> {
    use crate::models::minimax_h3::LinearStorage;
    let (half, int8) = (
        info.peak_tensor_ops_per_second(false)?,
        info.peak_tensor_ops_per_second(true)?,
    );
    let mut blocks: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    for (name, out, input) in spec.block_linears() {
        let Some((block, _)) = name
            .strip_prefix("transformer_blocks.")
            .and_then(|rest| rest.split_once('.'))
        else {
            continue;
        };
        let ops = 2.0 * rows as f64;
        let seconds = match spec.linear_storage(&name)? {
            LinearStorage::Dense => ops * (out * input) as f64 / half,
            LinearStorage::Int8 { .. } => ops * (out * input) as f64 / int8,
            LinearStorage::LowRank { rank } => ops * (rank * (out + input)) as f64 / half,
        };
        *blocks.entry(block.to_string()).or_default() += seconds;
    }
    blocks
        .into_values()
        .reduce(f64::min)
        .context("the spec has no transformer block linear")
}

#[cfg(test)]
#[test]
fn attention_floor_is_the_block_attention_over_the_dense_rate() -> Result<()> {
    use crate::backend::setup::{DeviceArchitecture, DeviceInfo};
    let info = |arch, sms, clock_khz| DeviceInfo {
        name: String::new(),
        arch,
        sms,
        l2_bytes: 0,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 0,
        sm_shared_bytes: 0,
        cooperative: false,
        optin_shared_bytes: 0,
        clock_khz,
        memory_bytes_per_second: 1.0,
    };
    let (rows, width) = (39_740, 56 * 128);
    let near = |floor: f64, expected: f64| (floor - expected).abs() < 1e-9;
    #[cfg(feature = "cuda")]
    {
        let sm89 = info(DeviceArchitecture::Cuda(89), 128, 2_520_000);
        ensure!(
            near(attention_floor((rows, width), &sm89)?, 0.274_178_402_778)
                && near(attention_floor((4_103, width), &sm89)?, 0.002_922_675_174),
            "the sm89 floor is not 4 x rows^2 x width over 128 SMs x 512 x 2.52 GHz"
        );
        // sm75 has no BF16 and runs FP16 with F32 accumulate at the same 512 FLOPs a clock.
        let sm75 = info(DeviceArchitecture::Cuda(75), 40, 1_590_000);
        ensure!(
            near(attention_floor((rows, width), &sm75)?, 1.390_550_088_050),
            "the sm75 floor is not the FP16 rate"
        );
    }
    let rdna3 = info(DeviceArchitecture::Hip("gfx1100".to_owned()), 72, 2_300_000);
    ensure!(
        near(attention_floor((rows, width), &rdna3)?, 0.534_051_845_411),
        "the gfx1100 floor is not the WMMA rate"
    );
    // sm70, gfx1030 and a zero clock place no floor.
    let (sm70, rdna2, unclocked) = (
        info(DeviceArchitecture::Cuda(70), 80, 1_530_000),
        info(DeviceArchitecture::Hip("gfx1030".to_owned()), 40, 1_500_000),
        info(DeviceArchitecture::Hip("gfx1100".to_owned()), 72, 0),
    );
    ensure!(
        attention_floor((rows, width), &sm70).is_err()
            && attention_floor((rows, width), &rdna2).is_err()
            && attention_floor((rows, width), &unclocked).is_err(),
        "an architecture or clock without a dense rate placed a floor"
    );
    Ok(())
}

/// MiniMax-H3 (dense, 50 blocks of 3 x 7,168 x 5,376 + 5,376 x 7,168 + 28,672 x 5,376 + 5,376 x
/// 14,336 = 385,351,680 products a row) at the A100 t2i's 4,103 rows over 108 SMs x 2,048 x 1.41 GHz:
/// 2 x 4,103 x 385,351,680 / 3.1187e14 = 0.010139486 s; refiner blocks are not counted.
#[cfg(test)]
#[cfg(feature = "cuda")]
#[test]
fn linear_floor_is_the_least_block_product_over_the_tensor_rate() -> Result<()> {
    use crate::backend::setup::{DeviceArchitecture, DeviceInfo};
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let a100 = DeviceInfo {
        name: String::new(),
        arch: DeviceArchitecture::Cuda(80),
        sms: 108,
        l2_bytes: 0,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 0,
        sm_shared_bytes: 0,
        cooperative: false,
        optin_shared_bytes: 0,
        clock_khz: 1_410_000,
        memory_bytes_per_second: 1.0,
    };
    let floor = linear_floor(&spec, 4_103, &a100)?;
    ensure!(
        (floor - 1.013_948_620_961_387e-2).abs() < 1e-12,
        "linear floor {floor}"
    );
    Ok(())
}

/// Host bytes held by three priced dense stages: `(total_held, pinned_bytes, deferred_supply_scratch)`.
/// `total_held` is pinned host tiers plus full disk supply reserves; `pinned_bytes` is the
/// pinned subset (host tiers plus supply ring slots); `deferred_supply_scratch` is the pageable
/// worker bounce memory that `LayerSupply` grows lazily on the first disk read.
/// Admission of a resident request on one pool of host and device: its transient device bytes
/// and its host bytes are the same memory, so they are admitted together, at the request and in
/// the steady state beside the deferred supply scratch.
fn admit_pool(
    (free, steady_free): (usize, usize),
    (required_device, request_host_bytes, deferred_supply_scratch): (usize, usize, usize),
    request: &str,
) -> Result<()> {
    let required = required_device
        .checked_add(request_host_bytes)
        .with_context(|| format!("resident {request} pool reserve overflow"))?;
    ensure!(
        free >= required,
        "resident {request} needs {required} free pool bytes for transient work, request work and reserve, found {free}"
    );
    let steady_required = required
        .checked_add(deferred_supply_scratch)
        .with_context(|| format!("resident {request} steady pool reserve overflow"))?;
    ensure!(
        steady_free >= steady_required,
        "resident {request} steady state needs {steady_required} pool bytes (transient work, request work, reserve and {deferred_supply_scratch} deferred supply scratch), found {steady_free}"
    );
    Ok(())
}

pub(super) fn priced_host_bytes(
    stages: &[crate::generate::prefill::DenseStage<'_>; 3],
    priced: &crate::generate::prefill::PricedDense,
) -> Result<(usize, usize, usize)> {
    let mut total = 0usize;
    let mut pinned = 0usize;
    let mut deferred_scratch = 0usize;
    for ((stage, plan), &workers) in stages.iter().zip(&priced.plans).zip(&priced.stage_workers) {
        let disk_layers = plan
            .slots
            .iter()
            .zip(&plan.host)
            .filter(|(slot, host)| slot.is_some() && !**host)
            .count();
        let active_workers = workers.min(disk_layers);
        let ring_slot = plan.slot_bytes.max(stage.device_staging);
        let ring_bytes = active_workers
            .checked_mul(ring_slot)
            .context("resident supply ring overflow")?;
        let scratch_bytes = active_workers
            .checked_mul(stage.load_scratch)
            .context("resident supply scratch overflow")?;
        let reserve = crate::generate::prefill::supply_reserve((
            ring_slot,
            stage.load_scratch,
            disk_layers,
            workers,
        ))?;
        debug_assert_eq!(reserve, ring_bytes + scratch_bytes);
        total = total
            .checked_add(plan.host_bytes)
            .and_then(|n| n.checked_add(reserve))
            .context("resident priced host bytes overflow")?;
        pinned = pinned
            .checked_add(plan.host_bytes)
            .and_then(|n| n.checked_add(ring_bytes))
            .context("resident pinned host bytes overflow")?;
        deferred_scratch = deferred_scratch
            .checked_add(scratch_bytes)
            .context("resident deferred supply scratch overflow")?;
    }
    Ok((total, pinned, deferred_scratch))
}

/// Charges the host bytes of one-shot request buffers that stay alive while the DiT is placed and sampled.
fn charge_request_host(budget: &mut H3Budget, stage: &str, live: &[usize]) -> Result<usize> {
    let bytes = live
        .iter()
        .try_fold(0usize, |sum, &n| sum.checked_add(n))
        .with_context(|| format!("{stage} host bytes overflow"))?;
    budget.charge_host(stage, bytes)?;
    Ok(bytes)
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
    with_readback_pointer,
};

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(super) use tests::*;
