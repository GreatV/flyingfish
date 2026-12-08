//! MiniMax-H3 i2va generation on one GPU: conditioner, keyframe encoder, transformer chain, then the video and audio
//! decoders after the transformer and conditioner are released. Stages run in that order and each stage's weights are
//! dropped before the next stage's placement is derived from the then-free device memory.
use super::super::vision_runtime::LayerNormTower;
use super::audio::AudioDecoder;
use super::vae::{
    EncodeWork, ImageDecodeStage, ImageEncodeSetup, ImageEncodeStage, KeyframeEncoder, LatentVideo,
    TileWork, VideoDecoder, decode_bytes, decoder_layer_sizes, decoder_preload_ring_bytes,
    decoder_weight_bytes, image_vae_manifest,
};
use super::{
    AdalnTable, BlockContext, BlockKernels, Conditioner, ConditionerInput, ConditionerPrompt, Dit,
    H3Budget, ImageDit, Placement, PlacementFacts, Source, choose_single_video_dit,
    conditioner_embeds, conditioner_rope, embedding_rows, image_decode_with_device,
    image_encode_with_device, image_runs, image_sample_with_device, stored_allocation_bytes,
    stored_allocation_granularity,
};
use crate::backend::cuda::disk_read::{
    ReaderCalibration, STAGE_READ_LIMIT, dense_supply_workers, stage_read,
};
use crate::backend::cuda::{
    Device, blas::Blas, closure::Closure, cubin, ops::Ops, weights::WeightCatalog,
};
use crate::backend::gpu::CudaSlice;
use crate::checkpoint::{LoadPolicy, MappedCheckpoint, TensorManifest};
use crate::minimax_h3::{
    AdalnPlan, AudioVaeSpec, Geometry, H3Output, H3Request, H3Spec, ImageLatents, ImageLayout,
    ImageRequest, ImageRunOptions, ImageSchedule, ImageSpec, KEYFRAME_NOISE_AUG, PackedLayout,
    RowTimesteps, Schedule, TEXT_ENCODER_LAYER, VaeSpec, VaeTiles, hyperflow_schedules,
    hyperflow_steps, patchify_latents_into, row_timestep_plan, unpatchify_latents,
};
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
    #[cfg(all(test, feature = "cuda"))]
    conditioner: Vec<bf16>,
    #[cfg(all(test, feature = "cuda"))]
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
    use crate::backend::cuda::ops::CommonOpsRef;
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
        let tower = super::super::vision_runtime::LayerNormTower::from_catalog(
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
        let input = crate::vision_input::MultimodalInput {
            input_ids: &prompt.tokens,
            modality_ids: &prompt.modality,
            pixel_values: &prompt.pixels,
            grids: &prompt.grids,
            audio: &[],
        };
        let media = super::super::vision_runtime::LayerNormTower::request_bytes(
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
    run_mode::<false>(
        (model, &model.join("transformer")),
        Some(lora),
        request,
        (index, runtime),
        gguf,
        NoiseDraws::Seed(crate::minimax_h3::noise_draws(request.seed)),
        low_precision_attention,
    )
}

pub(crate) fn run_hyperflow(
    (model, transformer): (&Path, &Path),
    request: &H3Request,
    device: (usize, &Path),
    low_precision_attention: bool,
) -> Result<Generated> {
    run_mode::<false>(
        (model, transformer),
        None,
        request,
        device,
        None,
        NoiseDraws::Seed(crate::minimax_h3::noise_draws(request.seed)),
        low_precision_attention,
    )
}

#[cfg(test)]
pub(crate) fn decoder_setup(
    model: &Path,
    lora: &Path,
    request: &H3Request,
    runtime: &Path,
) -> Result<Generated> {
    run_mode::<true>(
        (model, &model.join("transformer")),
        Some(lora),
        request,
        (0, runtime),
        None,
        NoiseDraws::Seed(crate::minimax_h3::noise_draws(request.seed)),
        false,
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
        let drives = crate::backend::cuda::disk_read::block_drive_count(dir)?.0;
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
#[cfg(feature = "cuda")]
type PricedGroups = (
    usize,
    usize,
    crate::prefill::PricedDense,
    serde_json::Value,
    [crate::prefill::ReaderPrice; 4],
    Vec<serde_json::Value>,
);

/// The inputs of a placement price as the plan line prints them.
fn placement_inputs(
    stages: &[crate::prefill::DenseStage<'_>],
    (device, host, page): (usize, usize, usize),
    rates: crate::prefill::StageRates,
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
            let gguf = crate::gguf::GgufFile::open(path)?;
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
            crate::prefill::placement_visits(plan.len(), requests)?,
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

fn run_mode<const SETUP_ONLY: bool>(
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
                crate::tensors::bf16_table_to_runtime_half("video_text", &mut text)?;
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
        let visits = crate::prefill::placement_visits(request.evaluations, 1)?;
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
    let generated = decode::<SETUP_ONLY, false>(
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
        crate::tensors::bf16_table_to_runtime_half("video_latent", &mut rounded)?;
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

fn decode<const SETUP_ONLY: bool, const SERIAL: bool>(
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
    let decode_plan = crate::minimax_h3::DecodePlan::new(vae, latent_frames)?;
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
    #[cfg(test)]
    if SETUP_ONLY {
        decoder.batch_setup(
            device,
            blas,
            &tiles,
            (latent_frames, lh, lw),
            &mut video_budget,
        )?;
        anyhow::bail!("H3_VAE_SETUP_COMPLETE");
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
        #[cfg(all(test, feature = "cuda"))]
        conditioner: Vec::new(),
        #[cfg(all(test, feature = "cuda"))]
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
    options: &crate::minimax_h3::ImageRunOptions,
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
    let ids = crate::serve::detok::Shared::load(dir)?.encode_chat(&rendered)?;
    let spec = crate::model_spec::ModelSpec::read(dir)?;
    let room = ids
        .len()
        .checked_add(crate::minimax_h3::IMAGE_MAX_SEQUENCE_LENGTH)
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
        kv_format: crate::kv::KvFormat::Bf16,
        runtime_dir: Some(options.runtime_dir.clone()),
        device_budget_gib: None,
    };
    let mut model = crate::model::Model::load(dir, options.device, room, None, settings)?;
    let generated = crate::model::generate_plain(
        &mut model,
        &ids,
        crate::minimax_h3::IMAGE_MAX_SEQUENCE_LENGTH,
        false,
        false,
        None,
        &mut |_| true,
    )?;
    drop(model);
    let text = crate::tokenizer::decode(dir, &generated.ids)?;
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

#[cfg(test)]
pub(super) fn image_condition(
    model: &Path,
    options: &crate::minimax_h3::ImageRunOptions,
    prompt: &ConditionerPrompt,
) -> Result<Vec<bf16>> {
    let device = Device::new(options.device)?;
    let ops = Ops::new(&device.ctx)?;
    let mut blas = super::open_blas(
        &device,
        &ops,
        &options.runtime_dir,
        Rc::new(Closure::new(true, "MiniMax-H3-Image conditioner".into())),
    )?;
    let mut budget = H3Budget::sample(&device)?;
    condition_prompt(
        (&device, &mut blas, &mut budget),
        model,
        prompt,
        &options.runtime_dir,
    )
}

fn image_noise_draws(
    device: &Device,
    normal: &crate::backend::gpu::CudaFunction,
    seed: u64,
    count: usize,
) -> Result<Vec<f32>> {
    let draw = super::draw_normals(
        &device.stream,
        normal,
        (seed, crate::minimax_h3::STREAM_IMAGE_NOISE),
        count,
        256,
    )?;
    let out = device.stream.clone_dtoh(&draw)?;
    ensure!(
        out.len() == count && out.iter().all(|v| v.is_finite()),
        "non-finite image noise"
    );
    Ok(out)
}

#[derive(PartialEq)]
struct ImageShape {
    canvas: [usize; 2],
    latent: [usize; 2],
    output: [usize; 2],
    reference: Option<[usize; 2]>,
    grids: Vec<crate::vision_input::ImageGrid>,
    tags: Vec<u8>,
}

impl ImageShape {
    fn check(&self, actual: &Self) -> Result<()> {
        ensure!(
            self == actual,
            "image request differs from admitted canvas {:?}, output {:?}, reference {:?}, text rows {}, and grids {:?}",
            self.canvas,
            self.output,
            self.reference,
            self.tags.len(),
            self.grids
        );
        Ok(())
    }

    fn layout(&self, spec: &ImageSpec) -> Result<ImageLayout> {
        let reference = self
            .reference
            .map(|[height, width]| {
                crate::minimax_h3::image_reference_latent_extent(spec, height, width)
            })
            .transpose()?;
        crate::minimax_h3::image_layout(
            spec,
            &self.tags,
            reference.as_slice(),
            self.latent[0],
            self.latent[1],
        )
    }
}

struct ImageInput {
    shape: ImageShape,
    prompt: ConditionerPrompt,
}

impl ImageInput {
    fn read(
        model: &Path,
        spec: &ImageSpec,
        request: &ImageRequest,
        tokenizer: (&Path, &crate::serve::detok::Shared),
    ) -> Result<Self> {
        ensure!(
            !request.prompt.is_empty() && request.references.len() <= 1,
            "resident image requests require a prompt and at most one reference"
        );
        ensure!(
            request.expander.is_none(),
            "prompt expander is outside the resident workload"
        );
        let (height, width) = crate::minimax_h3::image_canvas(
            spec,
            request.height,
            request.width,
            request.min_generation_area,
        )?;
        let (lh, lw) = crate::minimax_h3::image_latent_extent(spec, height, width)?;
        let reference = request
            .references
            .first()
            .map(|reference| {
                crate::minimax_h3::image_vae_reference_size(
                    spec,
                    reference.image.width,
                    reference.image.height,
                )
                .map(|(width, height)| [height, width])
            })
            .transpose()?;
        let pres = crate::minimax_h3::image_presentation(
            model,
            spec,
            &request.prompt,
            &request.references,
            tokenizer,
        )?;
        let prompt = ConditionerPrompt {
            tokens: pres.token_ids,
            modality: pres.modality_ids,
            grids: pres.grids,
            pixels: pres.pixel_values,
        };
        Ok(Self {
            shape: ImageShape {
                canvas: [height, width],
                latent: [lh, lw],
                output: [request.height, request.width],
                reference,
                grids: prompt.grids.clone(),
                tags: pres.text_tags,
            },
            prompt,
        })
    }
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
) -> crate::vision_input::MultimodalInput<'_> {
    crate::vision_input::MultimodalInput {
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

#[cfg(feature = "cuda")]
struct VideoShape {
    geometry: Geometry,
    tags: Vec<u8>,
    grids: Vec<crate::vision_input::ImageGrid>,
    anchors: Vec<crate::minimax_h3::KeyframeAnchor>,
    shifts: (f64, f64),
    evaluations: usize,
    pixels: usize,
}

#[cfg(feature = "cuda")]
impl VideoShape {
    fn new(geometry: Geometry, request: &H3Request) -> Self {
        Self {
            geometry,
            tags: request.text_tags.clone(),
            grids: request.grids.clone(),
            anchors: request
                .keyframes
                .iter()
                .map(|(anchor, _)| *anchor)
                .collect(),
            shifts: request.shifts,
            evaluations: request.evaluations,
            pixels: request.pixel_values.len(),
        }
    }

    fn check(&self, spec: &H3Spec, request: &H3Request) -> Result<()> {
        ensure!(
            request.geometry(spec)? == self.geometry
                && request.text_tags == self.tags
                && request.grids == self.grids
                && request
                    .keyframes
                    .iter()
                    .map(|(anchor, _)| *anchor)
                    .eq(self.anchors.iter().copied())
                && request.shifts == self.shifts
                && request.evaluations == self.evaluations
                && request.pixel_values.len() == self.pixels,
            "video request differs from the resident canvas, packed layout, or schedule"
        );
        Ok(())
    }
}

#[cfg(feature = "cuda")]
struct VideoDecodeGeometry {
    tiles: VaeTiles,
    tile: (usize, usize, usize),
    total_frames: usize,
    chunks: usize,
    transient: usize,
    rgb_bytes: usize,
}

#[cfg(feature = "cuda")]
impl VideoDecodeGeometry {
    fn new(spec: &VaeSpec, geometry: &Geometry) -> Result<Self> {
        let (h, w) = (geometry.height, geometry.width);
        let tiles = VaeTiles::released(spec, h, w)?;
        let clip = spec.chunk_latents() + spec.overlap_latents();
        let r = spec.spatial_ratio;
        let tile = (clip, tiles.height / r, tiles.width / r);
        let plan = crate::minimax_h3::DecodePlan::new(spec, geometry.latent_frames)?;
        let (lead, pre) = (
            spec.chunk_latents() * spec.temporal_ratio,
            spec.frame_pre_padding(),
        );
        let total_frames = plan.chunks * (lead - pre) + clip * spec.temporal_ratio - lead - pre;
        let pixels = h * w;
        let decoded = 2 * spec.out_channels * total_frames * pixels;
        let latent = 2 * spec.latent_channels * geometry.latent_frames * (h / r) * (w / r);
        let grid = 4 * (2 * (tiles.rows.0.len() + tiles.cols.0.len()) - 2);
        let tile_scratch = decode_bytes(spec, &tiles)? + latent + grid;
        let rgb_bytes = plan
            .frames
            .checked_mul(pixels)
            .and_then(|n| n.checked_mul(3))
            .context("resident video RGB extent overflow")?;
        Ok(Self {
            tiles,
            tile,
            total_frames,
            chunks: plan.chunks,
            transient: decoded + tile_scratch,
            rgb_bytes,
        })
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
    use crate::minimax_h3::LinearStorage;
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
        "../../../tests/data/minimax-h3-transformer-config.json"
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

#[cfg(feature = "cuda")]
struct DecoderVisitCost {
    weight_bytes: usize,
    weight_seconds: f64,
    launches: usize,
    launch_seconds: f64,
    handoff_seconds: f64,
}

#[cfg(feature = "cuda")]
impl DecoderVisitCost {
    fn measure(
        device: &Device,
        normal: &crate::backend::gpu::CudaFunction,
        layers: usize,
        weight_bytes: usize,
    ) -> Result<Self> {
        use cudarc::driver::PushKernelArg;
        use std::time::Instant;
        let stream = &device.stream;
        let out = stream.alloc_zeros::<f32>(1)?;
        let ready = device.ctx.new_event(None)?;
        let retired = device.ctx.new_event(None)?;
        let mut launches = [0.0; 5];
        let mut handoffs = [0.0; 5];
        for trial in 0..=launches.len() {
            stream.synchronize()?;
            let start = Instant::now();
            for _ in 0..128 {
                unsafe {
                    stream
                        .launch_builder(normal)
                        .arg(&0u64)
                        .arg(&0u64)
                        .arg(&out)
                        .arg(&0i64)
                        .launch(crate::backend::cuda::ops::grid(1, 1))?;
                }
            }
            stream.synchronize()?;
            let launch = start.elapsed().as_secs_f64() / 128.0;
            let start = Instant::now();
            for _ in 0..128 {
                ready.record(&device.upload)?;
                stream.wait(&ready)?;
                retired.record(stream)?;
                device.upload.wait(&retired)?;
            }
            device.upload.synchronize()?;
            if trial > 0 {
                launches[trial - 1] = launch;
                handoffs[trial - 1] = start.elapsed().as_secs_f64() / 256.0;
            }
        }
        launches.sort_by(f64::total_cmp);
        handoffs.sort_by(f64::total_cmp);
        Ok(Self {
            weight_bytes,
            weight_seconds: weight_bytes as f64 / device.info.memory_bytes_per_second,
            // Six outer submissions and six GEMMs plus five kernels per decoder block.
            launches: 6 + 11 * layers,
            launch_seconds: launches[2],
            handoff_seconds: handoffs[2],
        })
    }

    fn price_groups(
        &self,
        (vae, geometry, cap): (&VaeSpec, &VideoDecodeGeometry, usize),
        mut stages: [crate::prefill::DenseStage<'_>; 3],
        (stage_and_work, budget, host, page): (usize, usize, usize, usize),
        rates: impl Into<crate::prefill::StageRates>,
        other_workers: [usize; 2],
        (supply_mapping, one_pool): (usize, bool),
    ) -> Result<PricedGroups> {
        use crate::prefill::{PricedDense, ReaderPrice, try_price_reader_counts};
        let rates = rates.into();
        let slots = geometry.tiles.count();
        // A decoder group's ring flag and price, its tile batch, its stage limit, its placement,
        // inputs and reader prices.
        type Best = (
            bool,
            f64,
            usize,
            usize,
            PricedDense,
            serde_json::Value,
            [ReaderPrice; 4],
        );
        let mut best: Option<Best> = None;
        let mut alternatives = Vec::new();
        for batch in (1..=cap).rev() {
            let groups = slots.div_ceil(batch);
            // Within a visit count the smallest workspace leaves the most space for weights.
            if batch < cap.saturating_sub(1) && batch > slots.div_ceil(groups) {
                continue;
            }
            let charged = TileWork::charged_bytes(
                vae,
                geometry.tile,
                batch,
                slots,
                page,
                geometry.rgb_bytes,
            )?;
            if charged > budget {
                continue;
            }
            let visits = geometry.chunks * groups;
            stages[2].visits = visits;
            let stage_limit = stage_and_work - charged;
            // The placement is priced inside the stage limit less the supplies' mapping pages.
            let Some(stage_room) = stage_limit.checked_sub(supply_mapping) else {
                continue;
            };
            let Some((priced, prices)) = try_price_reader_counts(
                stages,
                (stage_room, host, page),
                rates,
                self.streamed_block_seconds(),
                other_workers,
                one_pool,
            )?
            else {
                continue;
            };
            let seconds = priced.seconds() + visits as f64 * self.group_seconds();
            let streamed = priced.plans[2].slots.iter().flatten().count();
            let demand = |disk_only| {
                priced
                    .plans
                    .iter()
                    .zip(stages)
                    .map(|(plan, stage)| {
                        stage.visits
                            * (plan.disk_bytes + if disk_only { 0 } else { plan.host_bytes })
                    })
                    .sum::<usize>()
            };
            alternatives.push(serde_json::json!({
                "batch": batch, "visits": visits, "work_charge": charged, "stage_limit": stage_limit,
                "supply_mapping_bytes": supply_mapping,
                "source_bytes": demand(false), "disk_bytes": demand(true),
                "decoder_weight_bytes": visits * self.weight_bytes,
                "decoder_launches": visits * (self.launches + 12 * streamed),
                "decoder_stream_handoffs": visits * 2 * streamed,
                "keeps_preload_ring": priced.keeps_preload_ring, "seconds": seconds,
                "stage_workers": priced.stage_workers, "reader_prices": prices,
            }));
            let inputs = placement_inputs(
                &stages,
                (stage_limit - supply_mapping, host, page),
                priced.rates,
                (self.streamed_block_seconds(), priced.stage_workers),
            );
            // A group that keeps the decoder's preload ring comes before one that does not; then
            // the fewer seconds win.
            let better = match &best {
                Some((prev_ring, previous, ..)) => {
                    (priced.keeps_preload_ring && !*prev_ring)
                        || (priced.keeps_preload_ring == *prev_ring && seconds < *previous)
                }
                None => true,
            };
            if better {
                best = Some((
                    priced.keeps_preload_ring,
                    seconds,
                    batch,
                    stage_limit,
                    priced,
                    inputs,
                    prices,
                ));
            }
        }
        let (_, _, batch, device_budget, priced, inputs, prices) =
            best.with_context(|| format!(
                "resident video has no decoder group and dense placement within device={stage_and_work} host={host} bytes"
            ))?;
        Ok((batch, device_budget, priced, inputs, prices, alternatives))
    }

    fn group_seconds(&self) -> f64 {
        self.weight_seconds + self.launches as f64 * self.launch_seconds
    }

    fn streamed_block_seconds(&self) -> f64 {
        // Six BF16 projections narrow one weight and bias each. Ready and retired cross streams.
        12.0 * self.launch_seconds + 2.0 * self.handoff_seconds
    }
}

#[cfg(feature = "cuda")]
fn pre_fault_bytes(len: usize) -> Result<Vec<u8>> {
    let mut buffer = vec![0u8; len];
    if len == 0 {
        return Ok(buffer);
    }
    // SAFETY: sysconf takes no pointer arguments.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    ensure!(
        page > 0,
        "sysconf(_SC_PAGESIZE) returned {page}: {}",
        std::io::Error::last_os_error()
    );
    let page = usize::try_from(page).context("sysconf(_SC_PAGESIZE) exceeds usize")?;
    let pages = len.div_ceil(page);
    let workers = std::thread::available_parallelism()
        .context("detect available parallelism for RGB pre-fault")?
        .get()
        .min(pages);
    let touch = |slice: &mut [u8]| {
        for chunk in slice.chunks_mut(page) {
            // SAFETY: chunk is non-empty and exclusively borrowed; volatile write forces page faults on zeroed pages.
            unsafe {
                std::ptr::write_volatile(chunk.as_mut_ptr(), 0);
            }
        }
    };
    if workers <= 1 {
        touch(&mut buffer);
        return Ok(buffer);
    }
    let base = pages / workers;
    let extra = pages % workers;
    std::thread::scope(|scope| {
        let mut rest = buffer.as_mut_slice();
        for index in 0..workers {
            let count = base + usize::from(index < extra);
            let bytes = (count * page).min(rest.len());
            let (slice, next) = rest.split_at_mut(bytes);
            rest = next;
            scope.spawn(move || touch(slice));
        }
    });
    Ok(buffer)
}

#[cfg(feature = "cuda")]
fn readback_pinned_chunks(
    upload: &std::sync::Arc<crate::backend::gpu::CudaStream>,
    src_ptr: u64,
    dst: &mut [u8],
    staging: &mut [u8],
    done: &[crate::backend::gpu::CudaEvent; 2],
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    upload.context().bind_to_thread()?;
    let result: Result<()> = (|| {
        if staging.len() >= dst.len() {
            // SAFETY: staging and src_ptr..src_ptr+dst.len() stay live until done[0] synchronizes.
            unsafe {
                crate::backend::cuda::copy::dtoh_raw(
                    staging.as_mut_ptr().cast(),
                    src_ptr,
                    dst.len(),
                    upload,
                )?;
            }
            done[0].record(upload)?;
            done[0].synchronize()?;
            dst.copy_from_slice(&staging[..dst.len()]);
            return Ok(());
        }
        let chunk = staging.len() / 2;
        ensure!(
            chunk > 0,
            "RGB pinned staging requires at least 2 bytes for chunked readback"
        );
        let (slot0, rest) = staging.split_at_mut(chunk);
        let slots = [slot0, &mut rest[..chunk]];
        let mut pending: Option<(usize, usize, usize)> = None;
        let mut slot_idx = 0usize;
        let mut offset = 0usize;
        while offset < dst.len() {
            let len = chunk.min(dst.len() - offset);
            // SAFETY: slots[slot_idx] was synchronized and copied before reuse; src_ptr stays live until return.
            unsafe {
                crate::backend::cuda::copy::dtoh_raw(
                    slots[slot_idx].as_mut_ptr().cast(),
                    src_ptr + offset as u64,
                    len,
                    upload,
                )?;
            }
            done[slot_idx].record(upload)?;
            if let Some((prev_slot, prev_offset, prev_len)) =
                pending.replace((slot_idx, offset, len))
            {
                done[prev_slot].synchronize()?;
                dst[prev_offset..prev_offset + prev_len]
                    .copy_from_slice(&slots[prev_slot][..prev_len]);
            }
            slot_idx ^= 1;
            offset += len;
        }
        if let Some((prev_slot, prev_offset, prev_len)) = pending {
            done[prev_slot].synchronize()?;
            dst[prev_offset..prev_offset + prev_len].copy_from_slice(&slots[prev_slot][..prev_len]);
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = upload.synchronize();
    }
    result
}

#[cfg(feature = "cuda")]
struct VideoDecodeStage {
    geometry: VideoDecodeGeometry,
    video: VideoDecoder,
    audio: AudioDecoder,
    work: TileWork,
    rgb_staging: crate::backend::gpu::PinnedHostSlice<u8>,
    rgb_ready: crate::backend::gpu::CudaEvent,
    rgb_done: [crate::backend::gpu::CudaEvent; 2],
}

#[cfg(feature = "cuda")]
impl VideoDecodeStage {
    fn render(
        &mut self,
        (device, blas): (&Device, &Blas),
        (geometry, vae, audio_spec): (&Geometry, &VaeSpec, &AudioVaeSpec),
        (video, audio): (&[f32], &[f32]),
    ) -> Result<H3Output> {
        use crate::backend::gpu::DevicePtr;
        let decoded = video_decode_device(
            (device, blas),
            (&self.video, &mut self.work, &self.geometry.tiles),
            (geometry, vae, self.geometry.total_frames),
            video,
        )?;
        let s = &device.stream;
        let rgb = self.work.rgb_output(self.geometry.rgb_bytes)?;
        self.video.rgb_into(
            device,
            &decoded,
            &rgb,
            (
                geometry.frames,
                self.geometry.total_frames,
                geometry.height * geometry.width,
            ),
        )?;
        self.rgb_ready.record(s)?;
        // Stream-ordered release returns decoded VRAM before audio_decoder allocates on `s`.
        drop(decoded);
        let (rgb_ptr, _rgb_guard) = rgb.device_ptr(&device.upload);
        device.upload.wait(&self.rgb_ready)?;
        let mut video = pre_fault_bytes(self.geometry.rgb_bytes)?;
        let staging = self.rgb_staging.as_mut_slice()?;
        let done = &self.rgb_done;
        let (readback, audio) = std::thread::scope(|scope| {
            let d2h = scope.spawn(|| {
                readback_pinned_chunks(&device.upload, rgb_ptr, &mut video, staging, done)
            });
            let audio = (|| -> Result<Vec<f32>> {
                let input = s.clone_htod(audio)?;
                let decoded_audio =
                    self.audio
                        .decode((s, blas), &input, (2, geometry.audio_latents))?;
                Ok(s.clone_dtoh(&decoded_audio)?)
            })();
            let readback = match d2h.join() {
                Ok(result) => result,
                Err(_) => Err(anyhow::anyhow!("RGB pinned readback thread panicked")),
            };
            (readback, audio)
        });
        drop(_rgb_guard);
        readback?;
        let audio = audio?;
        Ok(H3Output {
            frames: geometry.frames,
            height: geometry.height,
            width: geometry.width,
            video,
            samples: audio.len() / 2,
            sampling_rate: audio_spec.sampling_rate,
            audio,
        })
    }
}

#[cfg(feature = "cuda")]
/// Video requests sharing one packed geometry, schedule and set of loaded weights. A streamed
/// stage reads each disk layer once per visit of the requests given to `open`, and `render`
/// serves those requests, one each.
pub struct VideoSession {
    device: Device,
    shape: VideoShape,
    layout: PackedLayout,
    spec: H3Spec,
    vae: VaeSpec,
    audio: AudioVaeSpec,
    normal: crate::backend::gpu::CudaFunction,
    text: ConditionerStage,
    encode: Option<(VideoEncodeStage, Blas)>,
    transform: VideoTransformer,
    sample_blas: Blas,
    kernels: BlockKernels,
    decode: VideoDecodeStage,
}

#[cfg(all(test, feature = "cuda"))]
impl VideoSession {
    /// Resident, host and disk layer counts of the transformer.
    pub(in crate::backend::cuda) fn dit_tiers(&self) -> Option<(usize, usize, usize)> {
        let plan = &self.transform.dit.tier.as_ref()?.dense.plan;
        Some((
            plan.slots.iter().filter(|slot| slot.is_none()).count(),
            plan.slots
                .iter()
                .zip(&plan.host)
                .filter(|(slot, host)| slot.is_some() && **host)
                .count(),
            plan.slots
                .iter()
                .zip(&plan.host)
                .filter(|(slot, host)| slot.is_some() && !**host)
                .count(),
        ))
    }

    /// The readers the conditioner's and the transformer's disk supplies spawned, each beside the
    /// disk layers it serves.
    pub(in crate::backend::cuda) fn supply_readers(&self) -> [(usize, usize); 2] {
        let supply = |tier: &Option<super::DenseTier>| {
            let plan = &tier.as_ref()?.dense.plan;
            Some((
                tier.as_ref()?.dense.supply_workers(),
                plan.slots
                    .iter()
                    .zip(&plan.host)
                    .filter(|(slot, host)| slot.is_some() && !**host)
                    .count(),
            ))
        };
        [
            supply(&self.text.conditioner.tier).unwrap_or((0, 0)),
            supply(&self.transform.dit.tier).unwrap_or((0, 0)),
        ]
    }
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
    stages: &[crate::prefill::DenseStage<'_>; 3],
    priced: &crate::prefill::PricedDense,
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
        let reserve =
            crate::prefill::supply_reserve((ring_slot, stage.load_scratch, disk_layers, workers))?;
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

/// Peak host bytes held by one resident video request across sampling and decode readback.
#[cfg(feature = "cuda")]
pub(super) fn video_request_host_bytes(
    (spec, vae, audio): (&H3Spec, &VaeSpec, &AudioVaeSpec),
    (geometry, layout, rgb_bytes): (&Geometry, &PackedLayout, usize),
    anchors: usize,
) -> Result<usize> {
    let anchor_elems = vae
        .latent_channels
        .checked_mul(geometry.latent_height)
        .and_then(|n| n.checked_mul(geometry.latent_width))
        .and_then(|n| n.checked_mul(anchors))
        .context("video request anchor host extent overflow")?;
    let video_latent_elems = vae
        .latent_channels
        .checked_mul(geometry.latent_frames)
        .and_then(|n| n.checked_mul(geometry.latent_height))
        .and_then(|n| n.checked_mul(geometry.latent_width))
        .context("video request latent host extent overflow")?;
    let video_rows_bytes = layout
        .video_indices
        .len()
        .checked_mul(spec.video_row_width())
        .and_then(|n| n.checked_mul(4))
        .context("video request rows host extent overflow")?;
    let text_bytes = layout
        .text_indices
        .len()
        .checked_mul(spec.text_dim)
        .and_then(|n| n.checked_mul(2))
        .context("video request text host extent overflow")?;
    let audio_latent_bytes = layout
        .audio_indices
        .len()
        .checked_mul(spec.audio_in_channels)
        .and_then(|n| n.checked_mul(4))
        .context("video request audio latent host extent overflow")?;
    let audio_upsample = audio
        .decoder_rates
        .iter()
        .try_fold(1usize, |prod, &r| prod.checked_mul(r))
        .context("audio decoder upsample overflow")?;
    let audio_pcm_bytes = geometry
        .audio_latents
        .checked_mul(audio_upsample)
        .and_then(|n| n.checked_mul(8))
        .context("video request audio PCM host extent overflow")?;
    let sample_host = anchor_elems
        .checked_mul(8)
        .and_then(|n| n.checked_add(video_latent_elems.checked_mul(4)?))
        .and_then(|n| n.checked_add(text_bytes))
        .and_then(|n| n.checked_add(video_rows_bytes.checked_mul(2)?))
        .and_then(|n| n.checked_add(audio_latent_bytes))
        .context("video sample host extent overflow")?;
    let decode_host = video_latent_elems
        .checked_mul(6)
        .and_then(|n| n.checked_add(audio_latent_bytes))
        .and_then(|n| n.checked_add(rgb_bytes))
        .and_then(|n| n.checked_add(audio_pcm_bytes))
        .context("video decode host extent overflow")?;
    Ok(sample_host.max(decode_host))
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

/// Peak host bytes held by one resident image request across sampling and decode.
fn image_request_host_bytes(
    image: &ImageSpec,
    spec: &H3Spec,
    shape: &ImageShape,
    layout: &ImageLayout,
) -> Result<usize> {
    let image_rows_bytes = layout
        .image_indices
        .len()
        .checked_mul(image.row_width())
        .and_then(|n| n.checked_mul(4))
        .context("image request rows host extent overflow")?;
    let text_bytes = layout
        .text_indices
        .len()
        .checked_mul(spec.text_dim)
        .and_then(|n| n.checked_mul(2))
        .context("image request text host extent overflow")?;
    let latent_bytes = shape.latent[0]
        .checked_mul(shape.latent[1])
        .and_then(|n| n.checked_mul(image.in_channels))
        .and_then(|n| n.checked_mul(4))
        .context("image request latent host extent overflow")?;
    let canvas_bytes = shape.canvas[0]
        .checked_mul(shape.canvas[1])
        .and_then(|n| n.checked_mul(12))
        .context("image request canvas host extent overflow")?;
    let rgb_bytes = shape.output[0]
        .checked_mul(shape.output[1])
        .and_then(|n| n.checked_mul(3))
        .context("image request rgb host extent overflow")?;
    let ref_bytes = shape.reference.map_or(Ok(0usize), |[h, w]| {
        h.checked_mul(w)
            .and_then(|n| n.checked_mul(12))
            .context("image request reference host extent overflow")
    })?;
    image_rows_bytes
        .checked_mul(2)
        .and_then(|n| n.checked_add(text_bytes))
        .and_then(|n| n.checked_add(latent_bytes))
        .and_then(|n| n.checked_add(canvas_bytes))
        .and_then(|n| n.checked_add(rgb_bytes))
        .and_then(|n| n.checked_add(ref_bytes))
        .context("image request host extent overflow")
}

#[cfg(feature = "cuda")]
impl VideoSession {
    pub fn open(
        (model, companion): (&Path, Option<&Path>),
        (lora, gguf): (Option<&Path>, Option<&Path>),
        options: &crate::RunOptions,
        requests: impl IntoIterator<Item = Result<H3Request>>,
        low_precision_attention: bool,
    ) -> Result<Self> {
        use crate::backend::cuda::ops::CommonOpsRef;
        use crate::prefill::{DensePlacement, DenseStage, PricedDense};
        let companion_model = companion.unwrap_or(model);
        let transformer = model.join(if companion.is_some() {
            "fl2va_int8_convrot"
        } else {
            "transformer"
        });
        let config = transformer.join("config.json");
        let spec = H3Spec::parse(&serde_json::from_slice(
            &std::fs::read(&config).with_context(|| format!("read {}", config.display()))?,
        )?)?;
        let hyperflow = spec.is_hyperflow()?;
        ensure!(
            hyperflow == companion.is_some()
                && hyperflow == lora.is_none()
                && (!hyperflow || gguf.is_none()),
            "HyperFlow requires its companion model and stored fl2va weights; MiniMax-H3 requires LoRA"
        );
        let vae = VaeSpec::read(companion_model)?;
        let audio = AudioVaeSpec::read(companion_model)?;
        let text_dir = companion_model.join("text_encoder");
        let text_spec = crate::model_spec::ModelSpec::read(&text_dir)?;
        let image_token = text_spec
            .vision
            .as_ref()
            .context("text encoder without vision")?
            .image_token;
        let mut requests = requests.into_iter();
        let first = requests
            .next()
            .context("resident video workload is empty")??;
        let (geometry, layout) = first.layout(&spec)?;
        let shape = VideoShape::new(geometry, &first);
        let evaluations = first.evaluations;
        let shifts = first.shifts;
        let count = first.token_ids.len();
        let vision_bytes = if shape.anchors.is_empty() {
            0
        } else {
            let prompt = video_conditioner_prompt(&first, image_token);
            LayerNormTower::request_bytes(
                &text_spec,
                &conditioner_vision_input(&prompt),
                count,
                false,
            )?
        };
        drop(first);
        let mut request_count = 1;
        for request in requests {
            shape.check(&spec, &request?)?;
            request_count += 1;
        }
        let device = Device::new(options.device)?;
        let page = stored_allocation_granularity(&device)?;
        let (ops, sample) =
            Ops::with_sample_module(&device.ctx, crate::model_spec::SwigluRounding::Twice)?;
        let blas = |name: &str| {
            Blas::new(
                &device,
                &ops,
                &options.runtime_dir,
                Rc::new(Closure::new(false, name.into())),
            )
        };
        let normal = bind_normal(&device, sample)?;
        let mut kernels = BlockKernels::new(&device)?;
        let text_blas = blas("H3 conditioner")?;
        let mut sample_blas = blas("MiniMax-H3 generate")?;
        let encode_blas = if shape.anchors.is_empty() {
            None
        } else {
            Some(blas("H3 keyframe encoder")?)
        };
        let mut budget = H3Budget::sample(&device)?;
        let text_manifest = MappedCheckpoint::open_component(&text_dir, "model")?
            .minimax_h3_conditioner_manifest(&text_spec, TEXT_ENCODER_LAYER)?;
        let vision = if shape.anchors.is_empty() {
            None
        } else {
            let mut catalog = WeightCatalog::load_with_policy(
                &text_dir,
                &text_spec,
                &device,
                LoadPolicy::VisionOnly,
            )?;
            let vision_weight_bytes = catalog.bytes;
            let tower = LayerNormTower::from_catalog(
                &text_spec,
                &mut catalog,
                &device,
                CommonOpsRef::new(&device.ctx)?,
            )?;
            ensure!(
                catalog.tensors.is_empty(),
                "vision binding left unloaded owners"
            );
            device.finish_upload()?;
            budget.charge_device("vision_tower", vision_weight_bytes)?;
            Some(tower)
        };
        let vae_dir = companion_model.join("vae");
        let vae_manifest = MappedCheckpoint::open_component(&vae_dir, "diffusion_pytorch_model")?
            .minimax_h3_vae_manifest(&vae)?;
        let encode = match encode_blas {
            None => None,
            Some(encoder_blas) => Some((
                VideoEncodeStage::new(
                    (&device, &mut budget),
                    (&vae, &vae_dir, &vae_manifest),
                    [geometry.height, geometry.width],
                )?,
                encoder_blas,
            )),
        };
        let audio_dir = companion_model.join("audio_vae");
        let audio_manifest =
            MappedCheckpoint::open_component(&audio_dir, "diffusion_pytorch_model")?
                .minimax_h3_audio_vae_manifest(&audio)?;
        let audio_decoder =
            AudioDecoder::new(&device, &audio, &audio_dir, &audio_manifest, &mut budget)?;
        let decode_geometry = VideoDecodeGeometry::new(&vae, &geometry)?;
        let rgb_staging_bytes = decode_geometry
            .rgb_bytes
            .min(crate::backend::cuda::weights::UPLOAD_CHUNK_BYTES);
        let request_host_bytes = video_request_host_bytes(
            (&spec, &vae, &audio),
            (&geometry, &layout, decode_geometry.rgb_bytes),
            shape.anchors.len(),
        )?;
        budget.charge_host(
            "rgb_d2h_staging",
            rgb_staging_bytes
                .checked_add(crate::prefill::pinned_host_overhead(rgb_staging_bytes))
                .context("rgb staging host overhead overflow")?,
        )?;
        budget.charge_host("video_request_host", request_host_bytes)?;
        let slots = decode_geometry.tiles.count();
        let cap = VideoDecoder::work_batch_cap(&device, &vae, decode_geometry.tile, slots)?;
        let one_tile = TileWork::charged_bytes(
            &vae,
            decode_geometry.tile,
            1,
            slots,
            page,
            decode_geometry.rgb_bytes,
        )?;
        let audio_input = 4 * layout.audio_indices.len() * spec.audio_in_channels;
        let posterior = 4 * vae.latent_channels * geometry.latent_height * geometry.latent_width;
        let anchor = encode.as_ref().map_or(0, |(stage, _)| {
            let tiles = &stage.tiles;
            let grid = 4 * (2 * (tiles.rows.0.len() + tiles.cols.0.len()) - 2);
            3 * geometry.height * geometry.width
                + 8 * vae.latent_channels
                    * tiles.count()
                    * (tiles.height / vae.spatial_ratio)
                    * (tiles.width / vae.spatial_ratio)
                + 5 * posterior
                + grid
        });
        let noise = audio_input + if encode.is_some() { posterior } else { 0 };
        let samples = 4 * layout.video_indices.len() * spec.video_row_width()
            + 2 * layout.text_indices.len() * spec.text_dim
            + 8 * layout.token_tags.len();
        let transient = stored_allocation_bytes(
            (noise + samples.max(vision_bytes).max(anchor))
                .max(decode_geometry.transient)
                .max(audio_input + AudioDecoder::work_bytes(&audio, (2, geometry.audio_latents))?),
            page,
        )?;
        let (text_layers, text_largest) =
            Conditioner::layer_sizes(&text_manifest, TEXT_ENCODER_LAYER)?;
        let text_fixed =
            Conditioner::resident_fixed_bytes(&device, &text_spec, (TEXT_ENCODER_LAYER, count))?;
        let ([decoder_layers, decoder_source], decoder_fixed, decoder_largest) =
            decoder_layer_sizes(&vae_manifest, vae.layers);
        let decoder_preload_ring =
            decoder_preload_ring_bytes(&device.info.arch, &vae_dir, &vae_manifest)?;
        let decoder_staging = *decoder_source
            .iter()
            .max()
            .context("video decoder lacks blocks")?;
        let fixed = stored_allocation_bytes(text_fixed, page)?
            + stored_allocation_bytes(decoder_fixed, page)?;
        let text = dense_supply_workers(&text_dir, &text_manifest, Some(&options.runtime_dir))?;
        let (disk_probe_bytes, disk, ring_workers) = (text.probe_bytes, text.rate, text.workers);
        let pcie = crate::backend::cuda::calibrate::pinned_h2d_rate(&device)?;
        let (dit_dir, dit_manifest) = transformer_source((&transformer, gguf), &spec)?;
        let directories: [(&Path, &TensorManifest); 3] = [
            (&text_dir, &text_manifest),
            (&dit_dir, &dit_manifest),
            (&vae_dir, &vae_manifest),
        ];
        let (disk_rates, readers, calibrations) =
            stage_read_rates((&options.runtime_dir, ring_workers), directories)?;
        let stage_calibrations = calibration_report(directories.map(|(dir, _)| dir), calibrations);
        // The transformer's and the decoder's supplies run at their own directories' counts.
        let other_workers = [calibrations[1].workers, calibrations[2].workers];
        let rates = crate::prefill::StageRates {
            pcie,
            disk: disk_rates,
            readers,
        };
        let visit = DecoderVisitCost::measure(
            &device,
            &normal,
            vae.layers,
            decoder_weight_bytes(&vae_manifest),
        )?;
        let mut later = None;
        let mut transform = prepare_transformer(
            (&device, &mut sample_blas, &mut budget),
            (&transformer, lora, gguf),
            (&spec, &layout),
            (evaluations, request_count, shifts, low_precision_attention),
            &mut |budget, args, bind_ffn| {
                let (dit_layers, dit_source): (Vec<_>, Vec<_>) = args
                    .charged_device
                    .iter()
                    .copied()
                    .zip(args.sizing.source_layers.iter().copied())
                    .filter(|&(_, source)| source != 0)
                    .unzip();
                let dit_fill_largest: Vec<_> = args
                    .sizing
                    .fill_largest
                    .iter()
                    .copied()
                    .zip(args.sizing.source_layers.iter().copied())
                    .filter_map(|(largest, source)| (source != 0).then_some(largest))
                    .collect();
                let fixed = fixed + stored_allocation_bytes(args.owned, page)?;
                let compute_floor =
                    attention_floor((layout.rows(), spec.heads * spec.head_dim), &device.info)?
                        + linear_floor(&spec, layout.rows(), &device.info)?;
                let stages = [
                    DenseStage {
                        device: &text_layers,
                        source: &text_layers,
                        visits: 1,
                        load_scratch: text_largest,
                        device_staging: 0,
                        fill_largest: &[],
                        fill_workers: 0,
                        resident_preload_bytes: 0,
                        compute_floor: 0.0,
                    },
                    DenseStage {
                        device: &dit_layers,
                        source: &dit_source,
                        visits: evaluations,
                        load_scratch: args.sizing.largest,
                        device_staging: 0,
                        fill_largest: &dit_fill_largest,
                        fill_workers: args.sizing.fill_workers,
                        resident_preload_bytes: 0,
                        compute_floor,
                    },
                    DenseStage {
                        device: &decoder_layers,
                        source: &decoder_source,
                        visits: decode_geometry.chunks,
                        load_scratch: decoder_largest,
                        device_staging: decoder_staging,
                        fill_largest: &[],
                        fill_workers: 0,
                        resident_preload_bytes: decoder_preload_ring,
                        compute_floor: 0.0,
                    },
                ];
                // The supplies' mapping pages are device bytes the FFN plan and the decoder's
                // work leave room for: they belong to the floors both are chosen within. On one
                // pool their rings and read scratch are pool bytes and belong to the same floors.
                let supply_mapping =
                    crate::prefill::supply_mapping_bytes(stages, other_workers, page)?;
                let floors = crate::prefill::stage_floors(
                    stages,
                    (fixed + transient, supply_mapping, page),
                )?
                .checked_add(if budget.unified_pool {
                    crate::prefill::pooled_supply_reserve(stages, (other_workers, page))?
                } else {
                    0
                })
                .context("resident video pooled supply floor overflow")?;
                let ffn = bind_ffn(budget, floors + stored_allocation_bytes(one_tile, page)?)
                    .with_context(|| {
                        format!(
                            "resident video FFN with {one_tile} bytes reserved for one decoder tile"
                        )
                    })?;
                let remaining = budget.device_available_after("video_decoder_work", floors)?;
                let work_budget = remaining - remaining % page;
                let stage_and_work =
                    budget.device_available_after("video_stages", fixed + transient)?;
                let host = budget.host_tier_budget();
                let (batch, device_budget, priced, inputs, prices, alternatives) = visit
                    .price_groups(
                        (&vae, &decode_geometry, cap),
                        stages,
                        (stage_and_work, work_budget, host, page),
                        rates,
                        other_workers,
                        (supply_mapping, budget.unified_pool),
                    )?;
                let decoder_visits = decode_geometry.chunks * slots.div_ceil(batch);
                let bytes = TileWork::charged_bytes(
                    &vae,
                    decode_geometry.tile,
                    batch,
                    slots,
                    1,
                    decode_geometry.rgb_bytes,
                )?;
                let tile_charge = TileWork::charged_bytes(
                    &vae,
                    decode_geometry.tile,
                    batch,
                    slots,
                    page,
                    decode_geometry.rgb_bytes,
                )?;
                let work = TileWork::with_output(
                    &device.stream,
                    &vae,
                    decode_geometry.tile,
                    (batch, slots),
                    (3, decode_geometry.rgb_bytes),
                )?;
                // The supplies' mapping pages are device bytes the placement left room for: the budget
                // holds them from here, so no later charge takes that room.
                budget.charge_device_exact("video_supply_mapping", supply_mapping)?;
                budget.charge_device_exact("video_decoder_work", tile_charge)?;
                let stages_device: usize = priced.device_bytes.iter().sum();
                budget.charge_device_exact(
                    "video_resident_stages",
                    fixed
                        .checked_add(stages_device)
                        .context("resident video stage device sum overflow")?,
                )?;
                budget.require_device("video_transient", transient)?;
                let (priced_host, pinned_host, deferred_supply_scratch) =
                    priced_host_bytes(&stages, &priced)?;
                let pinned_host_overhead = crate::prefill::pinned_host_overhead(pinned_host);
                budget.charge_host(
                    "video_resident_stages",
                    priced_host
                        .checked_add(pinned_host_overhead)
                        .context("resident video stage host sum overflow")?,
                )?;
                let stage_workers = priced.stage_workers;
                let PricedDense {
                    plans: [text, dit, decoder],
                    device_bytes,
                    fill_seconds,
                    exposed_seconds,
                    decoder_resident_seconds,
                    decoder_streamed_seconds,
                    keeps_preload_ring,
                    ..
                } = priced;
                let dit_fill_bounce = args.sizing.fill_workers
                    * dit
                        .host
                        .iter()
                        .zip(&dit_fill_largest)
                        .filter_map(|(&pinned, &largest)| pinned.then_some(largest))
                        .max()
                        .unwrap_or(0);
                let demand = |plan: &DensePlacement, visits: usize| {
                    serde_json::json!({
                        "source_bytes": visits * (plan.host_bytes + plan.disk_bytes),
                        "disk_bytes": visits * plan.disk_bytes,
                    })
                };
                let mut plan_fields = match serde_json::json!({
                    "mode": "resident",
                    "hyperflow": hyperflow,
                    "budget": &budget,
                    "ffn": ffn.json(),
                    "device_budget": device_budget, "host_budget": host, "transient_bytes": transient,
                    "request_host_bytes": request_host_bytes,
                    "pinned_host_overhead_bytes": pinned_host_overhead,
                    "deferred_supply_scratch_bytes": deferred_supply_scratch,
                    "shared_ffn_rgb_bytes": decode_geometry.rgb_bytes, "rgb_d2h_staging_bytes": rgb_staging_bytes,
                    "dit_fill_bounce_bytes": dit_fill_bounce,
                    "decoder_preload_ring_bytes": if decoder.resident_bytes > 0 { decoder_preload_ring } else { 0 },
                    "keeps_decoder_preload_ring": keeps_preload_ring,
                    "decoder_group_prices": alternatives,
                    "decoder_launch_seconds": visit.launch_seconds, "decoder_handoff_seconds": visit.handoff_seconds,
                    "device_memory_bytes_per_second": device.info.memory_bytes_per_second,
                    "pcie_bytes_per_second": pcie, "disk_bytes_per_second": disk, "stage_read_bytes_per_second": rates.disk, "disk_probe_bytes": disk_probe_bytes,
                }) {
                    serde_json::Value::Object(map) => map,
                    _ => unreachable!(),
                };
                if let serde_json::Value::Object(extra) = serde_json::json!({
                    "reader_counts": crate::prefill::READER_COUNTS, "conditioner_read_bytes_per_second": readers,
                    "reader_prices": prices, "stage_workers": stage_workers,
                    "device_allocation_granularity": page, "per_stage_device_bytes": device_bytes,
                    "fill_seconds": fill_seconds, "exposed_seconds": exposed_seconds,
                    "dit_rows": layout.rows(), "dit_compute_floor_seconds": compute_floor,
                    "conditioner": &text, "dit": &dit, "decoder": &decoder,
                    "request_demand": {
                        "conditioner": demand(&text, 1), "dit": demand(&dit, evaluations),
                        "decoder": demand(&decoder, decoder_visits),
                    },
                    "decoder_tile_batch": batch, "decoder_tile_cap": cap, "decoder_work_budget": work_budget, "decoder_work_bytes": bytes,
                    "decoder_resident_seconds": decoder_resident_seconds, "decoder_streamed_seconds": decoder_streamed_seconds,
                    "dit_visits": evaluations, "decoder_visits": decoder_visits,
                    "placement_inputs": inputs,
                }) {
                    plan_fields.extend(extra);
                }
                // The json! literals above are at the macro's recursion limit.
                plan_fields.insert("stage_calibrations".to_owned(), stage_calibrations.clone());
                plan_fields.insert("supply_mapping_bytes".to_owned(), supply_mapping.into());
                eprintln!("{}", serde_json::json!({"h3_video_plan": plan_fields}));
                later = Some((
                    text,
                    stage_workers[0],
                    decoder,
                    work,
                    deferred_supply_scratch,
                ));
                Ok((dit, stage_workers[1], ffn))
            },
        )?;
        let (text_plan, text_workers, decode_plan, work, deferred_supply_scratch) =
            later.context("resident video placement was not bound")?;
        let conditioner = Conditioner::with_plan(
            (&device, &mut budget),
            &text_spec,
            (TEXT_ENCODER_LAYER, count, transient),
            Source::new(
                &text_dir,
                &text_manifest,
                device.info.arch.fp16_stored_half(),
            ),
            (Placement::Derived, Some((text_plan, text_workers))),
            request_count,
            ring_workers,
        )?;
        conditioner.prepare(&text_blas, count)?;
        let video = VideoDecoder::with_plan(
            &device,
            (&vae, &vae_dir, &vae_manifest),
            decode_plan,
            &budget,
            &options.runtime_dir,
        )?;
        video.bind_groups(&mut sample_blas, &work, cap)?;
        if low_precision_attention {
            super::bind_low_precision(
                &device,
                &mut kernels,
                &mut transform.dit.work,
                &mut transform.dit.text_work,
                &spec,
            )?;
        }
        let rgb_staging = crate::backend::cuda::copy::pinned_zeros(&device.ctx, rgb_staging_bytes)?;
        let untimed = Some(crate::backend::gpu::EVENT_DISABLE_TIMING);
        let rgb_ready = device.ctx.new_event(untimed)?;
        let rgb_done = [
            device.ctx.new_event(untimed)?,
            device.ctx.new_event(untimed)?,
        ];
        device.finish_upload()?;
        let (free, _) = device.pool_memory()?;
        let required_device = budget
            .device_reserve
            .checked_add(transient)
            .context("resident video device reserve overflow")?;
        ensure!(
            free >= required_device,
            "resident video needs {required_device} free device bytes for transient work and reserve, found {free}"
        );
        let host_free = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
        let required_host = budget
            .host_reserve
            .checked_add(request_host_bytes)
            .context("resident video host reserve overflow")?;
        ensure!(
            host_free >= required_host,
            "resident video needs {required_host} available host bytes for request work and reserve, found {host_free}"
        );
        let steady_host = host_free.saturating_add(super::live_fill_bounce_bytes());
        let steady_required = required_host
            .checked_add(deferred_supply_scratch)
            .context("resident video steady host reserve overflow")?;
        ensure!(
            steady_host >= steady_required,
            "resident video steady state needs {steady_required} host bytes (reserve + request + {deferred_supply_scratch} deferred supply scratch), found {steady_host} (live_free={host_free})"
        );
        if budget.unified_pool {
            admit_pool(
                (free, steady_host),
                (required_device, request_host_bytes, deferred_supply_scratch),
                "video",
            )?;
        }
        Ok(Self {
            device,
            shape,
            layout,
            spec,
            vae,
            audio,
            normal,
            transform,
            sample_blas,
            kernels,
            encode,
            text: ConditionerStage {
                dir: text_dir,
                spec: text_spec,
                manifest: text_manifest,
                vision,
                conditioner,
                blas: text_blas,
                image_token,
            },
            decode: VideoDecodeStage {
                geometry: decode_geometry,
                video,
                audio: audio_decoder,
                work,
                rgb_staging,
                rgb_ready,
                rgb_done,
            },
        })
    }

    pub fn render(&mut self, request: &H3Request) -> Result<H3Output> {
        self.render_request(
            request,
            #[cfg(test)]
            None,
        )
    }

    #[cfg(test)]
    pub(super) fn render_with_reference(
        &mut self,
        request: &H3Request,
        reference: &Generated,
    ) -> Result<H3Output> {
        self.render_request(request, Some(reference))
    }

    fn render_request(
        &mut self,
        request: &H3Request,
        #[cfg(test)] reference: Option<&Generated>,
    ) -> Result<H3Output> {
        self.shape.check(&self.spec, request)?;
        let geometry = &self.shape.geometry;
        let (video, audio) = {
            let s = &self.device.stream;
            let draws = NoiseDraws::Seed(crate::minimax_h3::noise_draws(request.seed));
            let noise = video_noise(
                (&self.device, &self.normal),
                (&self.spec, &self.vae),
                (geometry, &self.layout),
                request,
                &draws,
            )?;
            let prompt = video_conditioner_prompt(request, self.text.image_token);
            let text = self.text.run(&self.device, &prompt)?;
            let anchors = self
                .encode
                .as_mut()
                .map(|(stage, blas)| {
                    stage.run(
                        &self.device,
                        blas,
                        request,
                        noise
                            .posterior_eps
                            .as_ref()
                            .context("keyframes require posterior noise")?,
                    )
                })
                .transpose()?
                .unwrap_or_default();
            #[cfg(test)]
            if let Some(reference) = reference {
                let text_exact = text
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(reference.conditioner.iter().map(|x| x.to_bits()));
                let anchors_exact = anchors.len() == reference.anchors.len()
                    && anchors
                        .iter()
                        .zip(&reference.anchors)
                        .all(|(a, b)| same_f32_bits(a, b));
                println!(
                    "H3_VIDEO_RESIDENT_INPUT conditioner={text_exact} anchors={anchors_exact}"
                );
            }
            let rows = video_rows(
                (&self.spec, &self.vae),
                (geometry, &self.layout),
                request,
                &noise,
                (&anchors, &text),
            )?;
            let video = s.clone_htod(&rows)?;
            let text = s.clone_htod(&text)?;
            let transform = &mut self.transform;
            let c = BlockContext {
                s,
                blas: &self.sample_blas,
                kernels: &self.kernels,
                spec: &self.spec,
                lora_scale: transform.scale,
            };
            transform.dit.sample(
                &c,
                (&transform.table, &transform.adaln),
                (&transform.video_grid, &transform.audio_grid),
                (&video, &noise.audio),
                &text,
            )?;
            (s.clone_dtoh(&video)?, s.clone_dtoh(&noise.audio)?)
        };
        ensure!(
            video.iter().chain(&audio).all(|v| v.is_finite()),
            "non-finite final latents"
        );
        let (video, audio) = decoder_latents(
            (&self.spec, &self.vae, &self.audio),
            (geometry, &self.layout),
            (&video, &audio),
        )?;
        #[cfg(test)]
        if let Some(reference) = reference {
            println!(
                "H3_VIDEO_RESIDENT_LATENTS video={} audio={}",
                same_f32_bits(&video, &reference.video_latents.1),
                same_f32_bits(&audio, &reference.audio_latents.1)
            );
        }
        self.decode.render(
            (&self.device, &self.sample_blas),
            (geometry, &self.vae, &self.audio),
            (&video, &audio),
        )
    }
}

#[cfg(all(test, feature = "cuda"))]
pub(super) fn same_f32_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter()
        .map(|x| x.to_bits())
        .eq(b.iter().map(|x| x.to_bits()))
}

/// Image requests sharing one packed geometry and one set of loaded weights. A streamed stage
/// reads each disk layer once per visit of the requests given to `open`, and `render` serves
/// those requests, one each.
pub struct ImageSession {
    model: PathBuf,
    tokenizer: crate::serve::detok::Shared,
    image: ImageSpec,
    spec: H3Spec,
    shape: ImageShape,
    layout: ImageLayout,
    d: Device,
    normal: crate::backend::gpu::CudaFunction,
    text: ConditionerStage,
    dit: ImageDit,
    table: AdalnTable,
    adaln: AdalnPlan,
    schedule: ImageSchedule,
    kernels: BlockKernels,
    sample_blas: Blas,
    decode: ImageDecodeStage,
    decode_blas: Blas,
    encode: Option<(ImageEncodeStage, Blas)>,
}

impl ImageSession {
    pub fn open(
        model: &Path,
        options: &ImageRunOptions,
        requests: impl IntoIterator<Item = Result<ImageRequest>>,
    ) -> Result<Self> {
        use crate::backend::cuda::ops::CommonOpsRef;
        let image = ImageSpec::read(model)?;
        let dir = model.join("text_encoder");
        let tokenizer = crate::serve::detok::Shared::load(&dir)?;
        let text_spec = crate::model_spec::ModelSpec::read(&dir)?;
        let image_token = text_spec
            .vision
            .as_ref()
            .context("text encoder without vision")?
            .image_token;
        let mut requests = requests.into_iter();
        let (shape, count, media) = {
            let first = requests
                .next()
                .context("resident image workload is empty")??;
            let ImageInput { shape, prompt } =
                ImageInput::read(model, &image, &first, (&dir, &tokenizer))?;
            let count = prompt.tokens.len();
            let media = if shape.reference.is_some() {
                LayerNormTower::request_bytes(
                    &text_spec,
                    &conditioner_vision_input(&prompt),
                    count,
                    false,
                )?
            } else {
                0
            };
            (shape, count, media)
        };
        let mut request_count = 1;
        for request in requests {
            let input = ImageInput::read(model, &image, &request?, (&dir, &tokenizer))?;
            shape.check(&input.shape)?;
            request_count += 1;
        }
        let spec = image.to_h3_spec();
        let schedule = ImageSchedule::published()?;
        let layout = shape.layout(&image)?;
        let plan = crate::minimax_h3::image_row_plan(&layout, &schedule)?;
        let adaln = AdalnPlan::from_tags(&layout.token_tags, &plan)?;
        let d = Device::new(options.device)?;
        let device_page = stored_allocation_granularity(&d)?;
        let (ops, sample) =
            Ops::with_sample_module(&d.ctx, crate::model_spec::SwigluRounding::Twice)?;
        let blas = |name: &str| {
            super::open_blas(
                &d,
                &ops,
                &options.runtime_dir,
                Rc::new(Closure::new(true, name.into())),
            )
        };
        let normal = bind_normal(&d, sample)?;
        let mut kernels = BlockKernels::new(&d)?;
        let mut decode_blas = blas("image VAE")?;
        let text_blas = blas("MiniMax-H3-Image conditioner")?;
        let mut sample_blas = blas("MiniMax-H3-Image")?;
        let encoder_blas = if shape.reference.is_some() {
            Some(blas("image VAE encoder")?)
        } else {
            None
        };
        let mut budget = H3Budget::sample(&d)?;
        let text_manifest = MappedCheckpoint::open_component(&dir, "model")?
            .minimax_h3_conditioner_manifest(&text_spec, TEXT_ENCODER_LAYER)?;
        let vision = if shape.reference.is_some() {
            let mut catalog =
                WeightCatalog::load_with_policy(&dir, &text_spec, &d, LoadPolicy::VisionOnly)?;
            let vision_weight_bytes = catalog.bytes;
            let tower = LayerNormTower::from_catalog(
                &text_spec,
                &mut catalog,
                &d,
                CommonOpsRef::new(&d.ctx)?,
            )?;
            ensure!(
                catalog.tensors.is_empty(),
                "vision binding left unloaded owners"
            );
            d.finish_upload()?;
            budget.charge_device("vision_tower", vision_weight_bytes)?;
            Some(tower)
        } else {
            None
        };
        let request_host_bytes = image_request_host_bytes(&image, &spec, &shape, &layout)?;
        budget.charge_host("image_request_host", request_host_bytes)?;
        let (conditioner_layers, conditioner_largest) =
            Conditioner::layer_sizes(&text_manifest, TEXT_ENCODER_LAYER)?;
        let conditioner_fixed =
            Conditioner::resident_fixed_bytes(&d, &text_spec, (TEXT_ENCODER_LAYER, count))?;
        let sample_input_bytes = layout.image_indices.len() * image.row_width() * 4
            + layout.text_indices.len() * spec.text_dim * 2
            + layout.rows() * 2 * size_of::<u32>();
        let latents_bytes = shape.latent[0] * shape.latent[1] * image.in_channels * 4;
        let temporary = media.max(sample_input_bytes).max(latents_bytes);
        let (vae_dir, vae_spec, vae_manifest) = image_vae_manifest(model)?;
        let vae = vae_spec.single_frame();
        let ([decoder_layers, decoder_source], decoder_fixed, decoder_largest) =
            decoder_layer_sizes(&vae_manifest, vae.layers);
        let decoder_preload_ring =
            decoder_preload_ring_bytes(&d.info.arch, &vae_dir, &vae_manifest)?;
        let decoder_staging = *decoder_source
            .iter()
            .max()
            .context("image VAE has no decoder layers")?;
        let text = dense_supply_workers(&dir, &text_manifest, Some(&options.runtime_dir))?;
        let (disk_probe_bytes, disk, ring_workers) = (text.probe_bytes, text.rate, text.workers);
        let pcie = crate::backend::cuda::calibrate::pinned_h2d_rate(&d)?;
        let device_fixed = stored_allocation_bytes(conditioner_fixed, device_page)?
            .checked_add(stored_allocation_bytes(decoder_fixed, device_page)?)
            .context("resident image fixed weights overflow")?;
        let transformer = model.join("transformer_diffusers");
        let manifest = MappedCheckpoint::open_component(&transformer, "diffusion_pytorch_model")?
            .minimax_h3_image_manifest(&image)?;
        let directories: [(&Path, &TensorManifest); 3] = [
            (&dir, &text_manifest),
            (&transformer, &manifest),
            (&vae_dir, &vae_manifest),
        ];
        let (disk_rates, readers, calibrations) =
            stage_read_rates((&options.runtime_dir, ring_workers), directories)?;
        let stage_calibrations = calibration_report(directories.map(|(dir, _)| dir), calibrations);
        // The transformer's and the decoder's supplies run at their own directories' counts.
        let other_workers = [calibrations[1].workers, calibrations[2].workers];
        let rates = crate::prefill::StageRates {
            pcie,
            disk: disk_rates,
            readers,
        };
        let mut encoder = match (shape.reference, encoder_blas) {
            (Some(extent), Some(encoder_blas)) => {
                let setup = ImageEncodeSetup::new(
                    &d,
                    (&vae_dir, &vae, &vae_manifest),
                    extent,
                    &mut budget,
                )?;
                Some((setup, encoder_blas))
            }
            (None, None) => None,
            _ => anyhow::bail!("resident image encoder handle mismatch"),
        };
        let table =
            AdalnTable::build(&d, &mut sample_blas, &transformer, &manifest, &spec, &adaln)?;
        budget.charge_device("adaln_table", table.device_bytes())?;
        let mut later = None;
        let mut dit = ImageDit::resident(
            (&d, &mut sample_blas, &mut budget),
            (&spec, &image),
            &layout,
            (&transformer, &manifest),
            // One supply serves every request of the session.
            (
                crate::prefill::placement_visits(schedule.timesteps.len(), request_count)?,
                options.low_precision_attention,
            ),
            &mut |budget, args, bind_ffn| {
                use crate::prefill::{DenseStage, PricedDense, try_price_reader_counts};
                let fixed = device_fixed
                    .checked_add(stored_allocation_bytes(args.owned, device_page)?)
                    .context("resident image fixed weights overflow")?;
                let compute_floor =
                    attention_floor((layout.rows(), spec.heads * spec.head_dim), &d.info)?
                        + linear_floor(&spec, layout.rows(), &d.info)?;
                let mut stages = [
                    DenseStage {
                        device: &conditioner_layers,
                        source: &conditioner_layers,
                        visits: 1,
                        load_scratch: conditioner_largest,
                        device_staging: 0,
                        fill_largest: &[],
                        fill_workers: 0,
                        resident_preload_bytes: 0,
                        compute_floor: 0.0,
                    },
                    DenseStage {
                        device: &args.sizing.layers,
                        source: &args.sizing.source_layers,
                        visits: schedule.timesteps.len(),
                        load_scratch: args.sizing.largest,
                        device_staging: 0,
                        fill_largest: &args.sizing.fill_largest,
                        fill_workers: args.sizing.fill_workers,
                        resident_preload_bytes: 0,
                        compute_floor,
                    },
                    DenseStage {
                        device: &decoder_layers,
                        source: &decoder_source,
                        visits: 1,
                        load_scratch: decoder_largest,
                        device_staging: decoder_staging,
                        fill_largest: &[],
                        fill_workers: 0,
                        resident_preload_bytes: decoder_preload_ring,
                        compute_floor: 0.0,
                    },
                ];
                let encoder = encoder.take();
                let (encoder_work, encoder_transient) =
                    encoder.as_ref().map_or((0, 0), |(setup, _)| {
                        (setup.minimum_work(), setup.transient_bytes)
                    });
                let temporary =
                    stored_allocation_bytes(temporary.max(encoder_transient), device_page)?;
                let fixed_and_transient = fixed
                    .checked_add(temporary)
                    .context("resident image fixed and transient reserve overflow")?;
                // The supplies' mapping pages are device bytes the FFN plan, the encoder and the
                // decoder's work leave room for: they belong to the floors all three are chosen
                // within. On one pool their rings and read scratch are pool bytes and belong to
                // the same floors.
                let supply_mapping =
                    crate::prefill::supply_mapping_bytes(stages, other_workers, device_page)?;
                let pending = crate::prefill::stage_floors(
                    stages,
                    (fixed_and_transient, supply_mapping, device_page),
                )?
                .checked_add(if budget.unified_pool {
                    crate::prefill::pooled_supply_reserve(stages, (other_workers, device_page))?
                } else {
                    0
                })
                .context("resident image pooled supply floor overflow")?;
                let decoder_floor = stored_allocation_bytes(
                    ImageDecodeStage::minimum_work(&vae, shape.canvas)?,
                    device_page,
                )?;
                let decoder_pending = pending
                    .checked_add(decoder_floor)
                    .context("resident image decoder floor overflow")?;
                let ffn_pending = decoder_pending
                    .checked_add(stored_allocation_bytes(encoder_work, device_page)?)
                    .context("resident image encoder floor overflow")?;
                let ffn = bind_ffn(budget, ffn_pending)?;
                let encode = encoder
                    .map(|(setup, blas)| -> Result<_> {
                        Ok((setup.bind(&d, decoder_pending, budget)?, blas))
                    })
                    .transpose()?;
                let decoder_work =
                    ImageDecodeStage::prepare_work(&d, &vae, shape.canvas, pending, budget)?;
                let decoder_visits = decoder_work.visits();
                stages[2].visits = decoder_visits;
                let device = budget.device_available_after("image_stages", fixed + temporary)?;
                let host = budget.host_tier_budget();
                // The placement is priced inside the device limit less the supplies' mapping pages.
                let room = device
                    .checked_sub(supply_mapping)
                    .context("resident image device room under the supplies' mapping pages")?;
                let (priced, prices) = try_price_reader_counts(
                    stages,
                    (room, host, device_page),
                    rates,
                    0.0,
                    other_workers,
                    budget.unified_pool,
                )?
                .with_context(|| {
                    format!(
                        "resident image slots and weights cannot fit device={device} host={host} bytes"
                    )
                })?;
                // The supplies' mapping pages are device bytes the placement left room for: the budget
                // holds them from here, so no later charge takes that room.
                budget.charge_device_exact("image_supply_mapping", supply_mapping)?;
                let stages_device: usize = priced.device_bytes.iter().sum();
                budget.charge_device_exact(
                    "image_resident_stages",
                    fixed
                        .checked_add(stages_device)
                        .context("resident image stage device sum overflow")?,
                )?;
                budget.require_device("image_transient", temporary)?;
                let (priced_host, pinned_host, deferred_supply_scratch) =
                    priced_host_bytes(&stages, &priced)?;
                let pinned_host_overhead = crate::prefill::pinned_host_overhead(pinned_host);
                budget.charge_host(
                    "image_resident_stages",
                    priced_host
                        .checked_add(pinned_host_overhead)
                        .context("resident image stage host sum overflow")?,
                )?;
                let (stage_workers, priced_rates) = (priced.stage_workers, priced.rates);
                let PricedDense {
                    plans: [text, dit, decode],
                    device_bytes,
                    fill_seconds,
                    exposed_seconds,
                    decoder_resident_seconds,
                    decoder_streamed_seconds,
                    keeps_preload_ring,
                    ..
                } = priced;
                let dit_fill_bounce = args.sizing.fill_workers
                    * dit
                        .host
                        .iter()
                        .zip(&args.sizing.fill_largest)
                        .filter_map(|(&pinned, &largest)| pinned.then_some(largest))
                        .max()
                        .unwrap_or(0);
                let facts = PlacementFacts {
                    free_bytes: budget.device_remaining + budget.device_reserve,
                    total_bytes: budget.device_total,
                    owned_bytes: args.owned,
                    largest_bytes: args.sizing.largest,
                    host_available_bytes: Some(host),
                    device_budget: dit.resident_bytes + 2 * dit.slot_bytes,
                    host_budget: dit.host_bytes,
                };
                let mut plan_fields = match serde_json::json!({
                    "mode": "resident",
                    "budget": &budget,
                    "ffn": ffn.json(),
                    "canvas": shape.canvas, "packed_rows": layout.rows(),
                    "device_budget": device, "host_budget": host,
                    "request_host_bytes": request_host_bytes,
                    "pinned_host_overhead_bytes": pinned_host_overhead,
                    "deferred_supply_scratch_bytes": deferred_supply_scratch,
                    "dit_fill_bounce_bytes": dit_fill_bounce,
                    "decoder_preload_ring_bytes": if decode.resident_bytes > 0 { decoder_preload_ring } else { 0 },
                    "keeps_decoder_preload_ring": keeps_preload_ring,
                    "transient_device_bytes": temporary, "decoder_fixed_gpu_bytes": decoder_fixed,
                    "pcie_bytes_per_second": pcie, "disk_bytes_per_second": disk, "stage_read_bytes_per_second": rates.disk, "disk_probe_bytes": disk_probe_bytes, "disk_ring_workers": ring_workers,
                }) {
                    serde_json::Value::Object(map) => map,
                    _ => unreachable!(),
                };
                if let serde_json::Value::Object(extra) = serde_json::json!({
                    "reader_counts": crate::prefill::READER_COUNTS, "conditioner_read_bytes_per_second": readers,
                    "reader_prices": prices, "stage_workers": stage_workers,
                    "device_allocation_granularity": device_page,
                    "fill_seconds": fill_seconds, "exposed_seconds": exposed_seconds,
                    "dit_compute_floor_seconds": compute_floor,
                    "conditioner_charged_device_bytes": device_bytes[0],
                    "dit_charged_device_bytes": device_bytes[1],
                    "decoder_charged_device_bytes": device_bytes[2],
                    "decoder_resident_seconds": decoder_resident_seconds, "decoder_streamed_seconds": decoder_streamed_seconds,
                    "conditioner": &text, "dit": &dit, "decoder": &decode,
                    "dit_visits": schedule.timesteps.len(), "decoder_visits": decoder_visits,
                    "placement_inputs": placement_inputs(
                        &stages, (device - supply_mapping, host, device_page), priced_rates, (0.0, stage_workers)),
                }) {
                    plan_fields.extend(extra);
                }
                // The json! literals above are at the macro's recursion limit.
                plan_fields.insert("stage_calibrations".to_owned(), stage_calibrations.clone());
                plan_fields.insert("supply_mapping_bytes".to_owned(), supply_mapping.into());
                eprintln!("{}", serde_json::json!({"h3_image_plan": plan_fields}));
                later = Some((
                    text,
                    stage_workers[0],
                    decode,
                    decoder_work,
                    encode,
                    temporary,
                    deferred_supply_scratch,
                ));
                Ok((dit, stage_workers[1], ffn, facts))
            },
        )?;
        let (
            text_plan,
            text_workers,
            decode_plan,
            decoder_work,
            encode,
            temporary,
            deferred_supply_scratch,
        ) = later.context("resident image placement was not bound")?;
        let conditioner = Conditioner::with_plan(
            (&d, &mut budget),
            &text_spec,
            (TEXT_ENCODER_LAYER, count, temporary),
            Source::new(&dir, &text_manifest, d.info.arch.fp16_stored_half()),
            (Placement::Derived, Some((text_plan, text_workers))),
            request_count,
            ring_workers,
        )?;
        conditioner.prepare(&text_blas, count)?;
        let decode = ImageDecodeStage::bind(
            &d,
            &mut decode_blas,
            (&vae_dir, &vae, &vae_manifest),
            decoder_work,
            decode_plan,
            &budget,
        )?;
        if options.low_precision_attention {
            super::bind_low_precision(&d, &mut kernels, &mut dit.work, &mut dit.text_work, &spec)?;
        }
        d.finish_upload()?;
        let (free, _) = d.pool_memory()?;
        let required_device = budget
            .device_reserve
            .checked_add(temporary)
            .context("resident image device reserve overflow")?;
        ensure!(
            free >= required_device,
            "resident image setup needs {required_device} free device bytes for transient work and reserve, found {free}"
        );
        let host_free = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
        let required_host = budget
            .host_reserve
            .checked_add(request_host_bytes)
            .context("resident image host reserve overflow")?;
        ensure!(
            host_free >= required_host,
            "resident image setup needs {required_host} available host bytes for request work and reserve, found {host_free}"
        );
        let steady_host = host_free.saturating_add(super::live_fill_bounce_bytes());
        let steady_required = required_host
            .checked_add(deferred_supply_scratch)
            .context("resident image steady host reserve overflow")?;
        ensure!(
            steady_host >= steady_required,
            "resident image steady state needs {steady_required} host bytes (reserve + request + {deferred_supply_scratch} deferred supply scratch), found {steady_host} (live_free={host_free})"
        );
        if budget.unified_pool {
            admit_pool(
                (free, steady_host),
                (required_device, request_host_bytes, deferred_supply_scratch),
                "image",
            )?;
        }
        let text = ConditionerStage {
            dir,
            spec: text_spec,
            manifest: text_manifest,
            vision,
            conditioner,
            blas: text_blas,
            image_token,
        };
        Ok(Self {
            model: model.to_path_buf(),
            tokenizer,
            image,
            spec,
            shape,
            layout,
            d,
            normal,
            text,
            dit,
            table,
            adaln,
            schedule,
            kernels,
            sample_blas,
            decode,
            decode_blas,
            encode,
        })
    }

    pub fn render(&mut self, request: &ImageRequest) -> Result<ImageLatents> {
        let input = ImageInput::read(
            &self.model,
            &self.image,
            request,
            (&self.model.join("text_encoder"), &self.tokenizer),
        )?;
        self.shape.check(&input.shape)?;
        image_render(
            request,
            &self.image.clone(),
            None,
            ImageStages::Resident(self, &input),
        )
        .map(|(image, _)| image)
    }
}

enum ImageStages<'a> {
    Single {
        model: &'a Path,
        options: &'a ImageRunOptions,
        prompt: String,
        device: Box<Device>,
        normal: crate::backend::gpu::CudaFunction,
        blas: Box<Blas>,
        budget: H3Budget,
    },
    Resident(&'a mut ImageSession, &'a ImageInput),
}

impl ImageStages<'_> {
    /// A resident session charged `image_request_host_bytes` at open.
    fn charge_request_host(&mut self, live: &[usize]) -> Result<()> {
        if let Self::Single { budget, .. } = self {
            charge_request_host(budget, "image_request_host", live)?;
        }
        Ok(())
    }

    fn noise(&self, seed: u64, count: usize) -> Result<Vec<f32>> {
        match self {
            Self::Single { device, normal, .. } => image_noise_draws(device, normal, seed, count),
            Self::Resident(session, _) => {
                image_noise_draws(&session.d, &session.normal, seed, count)
            }
        }
    }

    fn encode(
        &mut self,
        extent: [usize; 2],
        rgb: &[f32],
        epsilon: &[f32],
    ) -> Result<(Vec<f32>, [usize; 2])> {
        match self {
            Self::Single {
                model,
                device,
                blas,
                budget,
                ..
            } => {
                let ws_before = blas.workspace_bytes();
                let mut stage_budget = budget.clone();
                let out = image_encode_with_device(
                    (device.as_ref(), blas.as_ref(), &mut stage_budget),
                    model,
                    extent,
                    rgb,
                    epsilon,
                )?;
                budget.charge_device(
                    "image_encode_blas_workspace",
                    blas.workspace_bytes().saturating_sub(ws_before),
                )?;
                Ok(out)
            }
            Self::Resident(session, _) => {
                let (stage, blas) = session
                    .encode
                    .as_mut()
                    .context("resident image encoder not admitted")?;
                stage.run(&session.d, blas, extent, rgb, epsilon)
            }
        }
    }

    fn condition(
        &mut self,
        spec: &ImageSpec,
        request: &ImageRequest,
        reference_extents: &[(usize, usize)],
        [lh, lw]: [usize; 2],
    ) -> Result<(ImageLayout, Vec<bf16>)> {
        let (layout, text) = match self {
            Self::Single {
                model,
                options,
                prompt,
                device,
                blas,
                budget,
                ..
            } => {
                let encoder = model.join("text_encoder");
                let tokenizer = crate::serve::detok::Shared::load(&encoder)?;
                let pres = crate::minimax_h3::image_presentation(
                    model,
                    spec,
                    prompt,
                    &request.references,
                    (&encoder, &tokenizer),
                )?;
                let layout = crate::minimax_h3::image_layout(
                    spec,
                    &pres.text_tags,
                    reference_extents,
                    lh,
                    lw,
                )?;
                ensure!(
                    pres.token_ids.len() == pres.text_tags.len()
                        && pres.token_ids.len() == layout.text_indices.len(),
                    "image presentation rows"
                );
                let prompt = ConditionerPrompt {
                    tokens: pres.token_ids,
                    modality: pres.modality_ids,
                    grids: pres.grids,
                    pixels: pres.pixel_values,
                };
                let ws_before = blas.workspace_bytes();
                let mut stage_budget = budget.clone();
                let text = condition_prompt(
                    (device.as_ref(), blas.as_mut(), &mut stage_budget),
                    model,
                    &prompt,
                    &options.runtime_dir,
                )?;
                budget.charge_device(
                    "image_condition_blas_workspace",
                    blas.workspace_bytes().saturating_sub(ws_before),
                )?;
                (layout, text)
            }
            Self::Resident(session, input) => {
                let text = session.text.run(&session.d, &input.prompt)?;
                (session.layout.clone(), text)
            }
        };
        ensure!(
            text.len() == layout.text_indices.len() * spec.text_dim,
            "conditioner row width"
        );
        Ok((layout, text))
    }

    fn sample(&mut self, layout: &ImageLayout, rows: &[f32], text: &[bf16]) -> Result<Vec<f32>> {
        match self {
            Self::Single {
                model,
                options,
                device,
                blas,
                budget,
                ..
            } => {
                let ws_before = blas.workspace_bytes();
                let mut stage_budget = budget.clone();
                let out = image_sample_with_device(
                    (device.as_ref(), blas.as_mut(), &mut stage_budget),
                    model,
                    layout,
                    (rows, text),
                    (None, None),
                    options.low_precision_attention,
                )?;
                budget.charge_device(
                    "image_sample_blas_workspace",
                    blas.workspace_bytes().saturating_sub(ws_before),
                )?;
                Ok(out)
            }
            Self::Resident(session, _) => {
                let context = BlockContext {
                    s: &session.d.stream,
                    blas: &session.sample_blas,
                    kernels: &session.kernels,
                    spec: &session.spec,
                    lora_scale: 1.0,
                };
                session.dit.sample_host(
                    &context,
                    (&session.table, &session.adaln),
                    &session.schedule,
                    (rows, text),
                    (None, None),
                )
            }
        }
    }

    fn decode(&mut self, extent: [usize; 2], values: &[f32]) -> Result<Vec<f32>> {
        match self {
            Self::Single {
                model,
                device,
                blas,
                budget,
                ..
            } => {
                let mut stage_budget = budget.clone();
                image_decode_with_device(
                    (device.as_ref(), blas.as_mut(), &mut stage_budget),
                    model,
                    extent,
                    values,
                )
            }
            Self::Resident(session, _) => {
                session.decode.run(&session.d, &session.decode_blas, values)
            }
        }
    }
}

/// Normalised generated latent and the finished RGB8. One Philox draw on `STREAM_IMAGE_NOISE` is each
/// reference's posterior epsilon, the generated rows, then each reference's mix. `image_encode` returns before
/// the conditioner loads, and `image_sample` returns before `image_decode` loads the decoder. Reference rows are
/// `KEYFRAME_NOISE_AUG * latent + (1 - KEYFRAME_NOISE_AUG) * mix` on the cropped encoder latent. `rgb` is clamp,
/// truncation toward zero, then Lanczos-3 of the decoder canvas.
pub fn image_latents(
    model: &Path,
    options: &crate::minimax_h3::ImageRunOptions,
    request: &crate::minimax_h3::ImageRequest,
) -> Result<crate::minimax_h3::ImageLatents> {
    Ok(image_pass(model, options, request, None)?.0)
}

/// Production stages of [`image_latents`]. `supplied` is that Philox buffer when present. The second value is the conditioner.
pub(crate) fn image_pass(
    model: &Path,
    options: &crate::minimax_h3::ImageRunOptions,
    request: &crate::minimax_h3::ImageRequest,
    supplied: Option<&[f32]>,
) -> Result<(crate::minimax_h3::ImageLatents, Vec<bf16>)> {
    ensure!(!request.prompt.is_empty(), "image prompt is empty");
    let prompt = match &request.expander {
        Some(dir) => expand_prompt(dir, &request.prompt, options)?,
        None => request.prompt.clone(),
    };
    let spec = ImageSpec::read(model)?;
    let device = Device::new(options.device)?;
    let (ops, sample) =
        Ops::with_sample_module(&device.ctx, crate::model_spec::SwigluRounding::Twice)?;
    let normal = bind_normal(&device, sample)?;
    let blas = super::open_blas(
        &device,
        &ops,
        &options.runtime_dir,
        Rc::new(Closure::new(true, "MiniMax-H3-Image".into())),
    )?;
    let budget = H3Budget::sample(&device)?;
    image_render(
        request,
        &spec,
        supplied,
        ImageStages::Single {
            model,
            options,
            prompt,
            device: Box::new(device),
            normal,
            blas: Box::new(blas),
            budget,
        },
    )
}

fn image_render(
    request: &ImageRequest,
    spec: &ImageSpec,
    supplied: Option<&[f32]>,
    mut stages: ImageStages<'_>,
) -> Result<(ImageLatents, Vec<bf16>)> {
    let (canvas_h, canvas_w) = crate::minimax_h3::image_canvas(
        spec,
        request.height,
        request.width,
        request.min_generation_area,
    )?;
    let (latent_h, latent_w) = crate::minimax_h3::image_latent_extent(spec, canvas_h, canvas_w)?;
    let width = spec.row_width();
    let mut prepared = Vec::with_capacity(request.references.len());
    let mut noise_count = 0usize;
    for reference in &request.references {
        let pref = crate::minimax_h3::image_reference_vae_input(spec, &reference.image)?;
        noise_count = noise_count
            .checked_add(pref.posterior)
            .context("image noise count overflows")?;
        prepared.push(pref);
    }
    let generated_rows = (latent_h / spec.patch[1]) * (latent_w / spec.patch[2]);
    let generated_at = noise_count;
    noise_count = noise_count
        .checked_add(generated_rows * width)
        .context("image noise count overflows")?;
    let mix_at = noise_count;
    for pref in &prepared {
        noise_count = noise_count
            .checked_add(pref.cropped)
            .context("image noise count overflows")?;
    }
    let noise = match supplied {
        Some(values) => {
            ensure!(
                values.len() == noise_count && values.iter().all(|value| value.is_finite()),
                "image noise extent"
            );
            values.to_vec()
        }
        None => stages.noise(request.seed, noise_count)?,
    };
    let mut cursor = 0usize;
    let mut reference_rows = Vec::new();
    let mut reference_extents = Vec::with_capacity(prepared.len());
    let mut encoded = Vec::with_capacity(prepared.len());
    for pref in &prepared {
        let epsilon = &noise[cursor..cursor + pref.posterior];
        cursor += pref.posterior;
        let (latent, shape) = stages.encode(pref.extent, &pref.rgb_f32, epsilon)?;
        let [lat_h, lat_w] = pref.latent_extent;
        ensure!(
            shape == [lat_h, lat_w] && latent.len() == pref.cropped,
            "reference latent extent"
        );
        encoded.push(latent);
        reference_extents.push((lat_h, lat_w));
    }
    ensure!(cursor == generated_at, "posterior draw extent");
    let mut mix_cursor = mix_at;
    for (latent, pref) in encoded.iter().zip(&prepared) {
        let mix = &noise[mix_cursor..mix_cursor + pref.cropped];
        mix_cursor += pref.cropped;
        reference_rows.extend(crate::minimax_h3::mix_and_patchify_reference_latent(
            spec,
            latent,
            mix,
            pref.latent_extent,
        )?);
    }
    ensure!(mix_cursor == noise.len(), "mix draw extent");
    stages.charge_request_host(&[
        std::mem::size_of_val(noise.as_slice()),
        prepared
            .iter()
            .map(|pref| std::mem::size_of_val(pref.rgb_f32.as_slice()))
            .sum(),
        encoded
            .iter()
            .map(|latent| std::mem::size_of_val(latent.as_slice()))
            .sum(),
        std::mem::size_of_val(reference_rows.as_slice()),
    ])?;
    let (layout, text) =
        stages.condition(spec, request, &reference_extents, [latent_h, latent_w])?;
    let generated = &noise[generated_at..mix_at];
    ensure!(
        reference_rows.len() == layout.reference_rows * width,
        "reference row count"
    );
    let mut rows = reference_rows.clone();
    rows.extend_from_slice(generated);
    stages.charge_request_host(&[
        std::mem::size_of_val(rows.as_slice()),
        std::mem::size_of_val(text.as_slice()),
    ])?;
    let sampled = stages.sample(&layout, &rows, &text)?;
    let prefix = layout.reference_rows * width;
    ensure!(
        sampled.len() == rows.len() && sampled[..prefix] == reference_rows[..],
        "sample moved a reference row"
    );
    let values = crate::minimax_h3::unpatchify_latents(
        &sampled[prefix..],
        (spec.in_channels, 1, latent_h, latent_w),
        spec.patch,
    );
    ensure!(
        values.len() == spec.in_channels * latent_h * latent_w,
        "unpatchified latent extent"
    );
    let canvas = stages.decode([latent_h, latent_w], &values)?;
    let rgb = crate::minimax_h3::image_rgb8(
        &canvas,
        [canvas_h, canvas_w],
        [request.height, request.width],
    )?;
    Ok((
        crate::minimax_h3::ImageLatents {
            channels: spec.in_channels,
            height: latent_h,
            width: latent_w,
            values,
            canvas_height: canvas_h,
            canvas_width: canvas_w,
            rgb,
        },
        text,
    ))
}

#[cfg(test)]
include!("engine_minimax_h3_pipeline_tests.rs");
