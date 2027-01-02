use super::*;

pub(super) struct VideoTransformer {
    pub(super) dit: Dit,
    pub(super) table: AdalnTable,
    pub(super) adaln: AdalnPlan,
    pub(super) video_grid: Schedule,
    pub(super) audio_grid: Schedule,
    pub(super) scale: f32,
}

pub(super) struct StageRatesRead {
    pub(super) disk: [f64; 3],
    pub(super) readers: [f64; 4],
    pub(super) calibrations: [ReaderCalibration; 3],
    dit_strata: std::collections::BTreeMap<u32, u32>,
}

impl StageRatesRead {
    pub(super) fn dit_costs(&self, source: &[usize]) -> Vec<u32> {
        if self.dit_strata.is_empty() {
            return Vec::new();
        }
        source
            .iter()
            .enumerate()
            .filter(|&(_, &bytes)| bytes != 0)
            .map(|(layer, _)| self.dit_strata.get(&(layer as u32)).copied().unwrap_or(0))
            .collect()
    }
}

/// The rate each priced stage is priced at, measured on the files that stage loads at the reader
/// count its disk probe gives: one probe a stage, its windows spread over the leaf
/// drives behind the directory's device. The first stage is probed at `workers` and at every
/// reader count too: the second array is its rate at each, in [`READER_COUNTS`] order. The third
/// array holds each stage's reader-count calibration; the second stage also scores its
/// streamed layers.
pub(super) fn stage_read_rates(
    (runtime, workers): (&Path, usize),
    stages: [(&Path, &TensorManifest); 3],
) -> Result<StageRatesRead> {
    let [text, transformer, decoder] =
        stages.map(|(dir, manifest)| ReadKind::Bounce.calibrate(dir, manifest, Some(runtime)));
    let calibrations = [text?, transformer?, decoder?];
    let counts = [workers, calibrations[1].workers, calibrations[2].workers];
    let mut disk = [0.0; 3];
    let mut readers = [0.0; 4];
    let mut dit_strata = std::collections::BTreeMap::new();
    for (stage, ((dir, manifest), count)) in stages.into_iter().zip(counts).enumerate() {
        let drives = crate::backend::gpu::weights::disk_read::block_drive_count(dir)?.0;
        let read = stage_read(
            dir,
            manifest,
            runtime,
            (count, drives),
            STAGE_READ_LIMIT,
            (stage == 0, stage == 1),
        )?;
        disk[stage] = read.rate();
        if stage == 0 {
            readers = read
                .rounds
                .expect("the first stage's probe reads every reader count");
        } else if stage == 1 {
            dit_strata = read.layer_strata;
        }
    }
    Ok(StageRatesRead {
        disk,
        readers,
        calibrations,
        dit_strata,
    })
}

/// The reader-count calibrations of the conditioner's, the transformer's and the decoder's
/// directories as a plan line prints them.
pub(super) fn calibration_report(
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
pub(super) type PricedGroups = (
    usize,
    usize,
    crate::generate::prefill::PricedDense,
    serde_json::Value,
    [crate::generate::prefill::ReaderPrice; 4],
    Vec<serde_json::Value>,
);

/// The inputs of a placement price as the plan line prints them.
pub(super) fn placement_inputs(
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
                "compute_floor": stage.compute_floor, "read_cost": stage.read_cost}))
            .collect::<Vec<_>>(),
        "limits": [device, host, page], "pcie": rates.pcie, "disk": rates.disk,
        "decoder_stream_layer_seconds": decoder_stream_layer_seconds, "stage_workers": stage_workers})
}

/// The transformer's manifest and the directory its shards load from.
pub(super) fn transformer_source(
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

pub(super) fn fused_update_route(
    arch: &crate::backend::setup::DeviceArchitecture,
    spec: &H3Spec,
    rank: usize,
    dense: bool,
    gguf: bool,
    lowp: bool,
) -> (bool, bool, &'static str) {
    use crate::backend::setup::DeviceArchitecture::Cuda;
    match arch {
        _ if gguf => (false, false, "gguf"),
        _ if spec.int8_convrot.is_some() || !dense => (false, false, "int8"),
        _ if rank == 0 => (false, false, "no_lora"),
        _ if lowp && !matches!(arch, Cuda(89)) => (false, false, "low_precision_attention"),
        Cuda(80 | 86 | 89) if spec.ffn.is_multiple_of(64) && rank.is_multiple_of(8) => {
            if lowp {
                (false, true, "sm89_bf16_lowp")
            } else if spec.head_dim == 128
                && spec.rope_freq_dim > 0
                && spec.rope_freq_dim <= spec.head_dim / 6
                && (6 * spec.rope_freq_dim).is_multiple_of(16)
            {
                let reason = match arch {
                    Cuda(80) => "sm80_bf16",
                    Cuda(86) => "sm86_bf16",
                    _ => "sm89_bf16",
                };
                (true, true, reason)
            } else {
                (false, false, "unsupported_shape")
            }
        }
        Cuda(80 | 86 | 89) => (false, false, "unsupported_shape"),
        _ => (false, false, "unqualified_arch"),
    }
}

pub(super) fn prepare_transformer(
    (device, blas, budget): (&Device, &mut Blas, &mut H3Budget),
    (transformer, lora, gguf): (&Path, Option<&Path>, Option<&Path>),
    (spec, layout): (&H3Spec, &PackedLayout),
    (evaluations, session_requests, shifts, low_precision_attention): (
        usize,
        Option<usize>,
        (f64, f64),
        bool,
    ),
    choose: &mut super::super::VideoPlacementChooser<'_>,
) -> Result<VideoTransformer> {
    let hyperflow = spec.is_hyperflow()?;
    super::super::platform::check_hyperflow_storage(hyperflow, spec)?;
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
    let pipeline = session_requests.is_none()
        && !hyperflow
        && gguf.is_none()
        && crate::models::minimax_h3::adaln_tags(&adaln_plan.pairs).len()
            == crate::models::minimax_h3::MODALITIES as usize;
    let table = AdalnTable::build_with_budget(
        device,
        blas,
        &source_dir,
        &manifest,
        spec,
        &adaln_plan,
        pipeline.then_some(&*budget),
    )?;
    budget.charge_device("adaln_table", table.device_bytes())?;
    let base = Source::new(&source_dir, &manifest, device.info.arch.fp16_stored_half());
    let lora = adapter
        .as_ref()
        .map(|(dir, manifest, _)| Source::new(dir, manifest, device.info.arch.fp16_stored_half()));
    let mut dit = Dit::with_placement(
        (device, blas, budget),
        spec,
        (rank, layout, &table),
        (base, lora),
        // One supply serves every request of the session.
        (
            crate::generate::prefill::placement_visits(plan.len(), session_requests.unwrap_or(1))?,
            low_precision_attention,
        ),
        choose,
    )?;
    let (fuse_qkv, fuse_ffn, reason) = fused_update_route(
        &device.info.arch,
        spec,
        rank,
        dit.dense_blocks(),
        gguf.is_some(),
        low_precision_attention,
    );
    let path = if fuse_ffn {
        dit.work.bind_fused_updates(device, fuse_qkv)?;
        if fuse_qkv { "fused" } else { "fused_ffn" }
    } else {
        "separate"
    };
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_lora_plan":{"path":path,"reason":reason}})
        );
    }
    Ok(VideoTransformer {
        dit,
        table,
        adaln: adaln_plan,
        video_grid,
        audio_grid,
        scale,
    })
}

pub(super) struct VideoNoise {
    pub(super) posterior_eps: Option<CudaSlice<f32>>,
    pub(super) anchor: Vec<f32>,
    pub(super) video: Vec<f32>,
    pub(super) audio: CudaSlice<f32>,
}

pub(super) fn video_noise(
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

pub(super) fn video_rows(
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

pub(super) fn bind_normal(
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

/// Lower bound on the compute of one transformer block in seconds: its attention,
/// 4 x rows^2 x (heads x head_dim) FLOPs, over the dense tensor rate of the device.
pub(super) fn attention_floor(
    (rows, width): (usize, usize),
    info: &crate::backend::setup::DeviceInfo,
) -> Result<f64> {
    let rate = info.peak_tensor_ops_per_second(false)?;
    Ok(4.0 * rows as f64 * rows as f64 * width as f64 / rate)
}

/// Least linear seconds of one transformer block over `rows` rows at the tensor peak: dense and
/// rank-factorized products (`2 rows rank (in + out)`) at the 16-bit rate, int8 products at the int8
/// rate.
pub(super) fn linear_floor(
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
pub(super) fn admit_pool(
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

pub(in crate::backend::gpu::models::minimax_h3) fn priced_host_bytes(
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
pub(super) fn charge_request_host(
    budget: &mut H3Budget,
    stage: &str,
    live: &[usize],
) -> Result<usize> {
    let bytes = live
        .iter()
        .try_fold(0usize, |sum, &n| sum.checked_add(n))
        .with_context(|| format!("{stage} host bytes overflow"))?;
    budget.charge_host(stage, bytes)?;
    Ok(bytes)
}
