use super::*;

#[cfg(any(feature = "cuda", feature = "rocm"))]
struct VideoShape {
    geometry: Geometry,
    tags: Vec<u8>,
    grids: Vec<crate::media::vision_input::ImageGrid>,
    anchors: Vec<crate::models::minimax_h3::KeyframeAnchor>,
    shifts: (f64, f64),
    evaluations: usize,
    pixels: usize,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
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

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) struct VideoDecodeGeometry {
    pub(super) tiles: VaeTiles,
    pub(super) tile: (usize, usize, usize),
    total_frames: usize,
    pub(super) chunks: usize,
    pub(super) transient: usize,
    pub(super) rgb_bytes: usize,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl VideoDecodeGeometry {
    pub(super) fn new(spec: &VaeSpec, geometry: &Geometry) -> Result<Self> {
        let (h, w) = (geometry.height, geometry.width);
        let tiles = VaeTiles::released(spec, h, w)?;
        let clip = spec.chunk_latents() + spec.overlap_latents();
        let r = spec.spatial_ratio;
        let tile = (clip, tiles.height / r, tiles.width / r);
        let plan = crate::models::minimax_h3::DecodePlan::new(spec, geometry.latent_frames)?;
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

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) struct DecoderVisitCost {
    pub(super) weight_bytes: usize,
    pub(super) weight_seconds: f64,
    pub(super) launches: usize,
    pub(super) launch_seconds: f64,
    pub(super) handoff_seconds: f64,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
const DECODER_VISIT_COST_SCHEMA: u32 = 1;

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct DecoderVisitCostRecord {
    schema: u32,
    key: crate::backend::setup::CacheKey,
    launch_seconds: f64,
    handoff_seconds: f64,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) fn load_or_measure_visit_cost(
    runtime: &Path,
    key: &crate::backend::setup::CacheKey,
    measure: impl FnOnce() -> Result<(f64, f64)>,
) -> Result<(f64, f64)> {
    std::fs::create_dir_all(runtime)
        .with_context(|| format!("create runtime directory {}", runtime.display()))?;
    let path = runtime.join(format!(
        "decoder-visit-cost-v{DECODER_VISIT_COST_SCHEMA}-{}.json",
        crate::backend::gpu::calibrate::cache_key_tag(key)
    ));
    if let Some(record) = crate::backend::gpu::calibrate::closure::read_optional_cache_schema::<
        DecoderVisitCostRecord,
    >(&path, DECODER_VISIT_COST_SCHEMA)?
        && record.key == *key
    {
        ensure!(
            record.launch_seconds.is_finite()
                && record.launch_seconds > 0.0
                && record.handoff_seconds.is_finite()
                && record.handoff_seconds > 0.0,
            "invalid cached decoder visit cost in {}: ({}, {})",
            path.display(),
            record.launch_seconds,
            record.handoff_seconds
        );
        return Ok((record.launch_seconds, record.handoff_seconds));
    }
    let (launch_seconds, handoff_seconds) = measure()?;
    ensure!(
        launch_seconds.is_finite()
            && launch_seconds > 0.0
            && handoff_seconds.is_finite()
            && handoff_seconds > 0.0,
        "measured decoder visit cost must be finite and positive, got ({launch_seconds}, {handoff_seconds})"
    );
    let record = DecoderVisitCostRecord {
        schema: DECODER_VISIT_COST_SCHEMA,
        key: key.clone(),
        launch_seconds,
        handoff_seconds,
    };
    crate::backend::gpu::calibrate::closure::write_cache(&path, &record)?;
    Ok((launch_seconds, handoff_seconds))
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl DecoderVisitCost {
    fn measure(
        device: &Device,
        normal: &crate::backend::gpu::CudaFunction,
        layers: usize,
        weight_bytes: usize,
        runtime: &Path,
    ) -> Result<Self> {
        let key = crate::backend::gpu::calibrate::expert_key(device)?;
        let (launch_seconds, handoff_seconds) = load_or_measure_visit_cost(runtime, &key, || {
            use crate::backend::gpu::PushKernelArg;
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
                            .launch(crate::backend::gpu::ops::common::grid(1, 1))?;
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
            Ok((launches[2], handoffs[2]))
        })?;
        Ok(Self {
            weight_bytes,
            weight_seconds: weight_bytes as f64 / device.info.memory_bytes_per_second,
            // Six outer submissions and six GEMMs plus five kernels per decoder block.
            launches: 6 + 11 * layers,
            launch_seconds,
            handoff_seconds,
        })
    }

    pub(super) fn price_groups(
        &self,
        shape: (&VaeSpec, &VideoDecodeGeometry, usize),
        stages: [crate::generate::prefill::DenseStage<'_>; 3],
        limits: (usize, usize, usize, usize),
        rates: impl Into<crate::generate::prefill::StageRates>,
        workers: [usize; 2],
        supply: (usize, bool),
    ) -> Result<PricedGroups> {
        let rates = rates.into();
        let geometry = shape.1;
        let solve = |spread| {
            self.price_group_order(shape, stages, limits, rates, workers, (supply, spread))
        };
        let original = solve(false)?;
        if !supply.1 && stages[1].compute_floor > 0.0 {
            let candidate = solve(true)?;
            let visits = |batch| geometry.chunks * geometry.tiles.count().div_ceil(batch);
            if candidate.2.improves(
                &original.2,
                [stages[0].visits, stages[1].visits, visits(candidate.0)],
                visits(original.0),
                self.group_seconds(),
            )? {
                return Ok(candidate);
            }
        }
        Ok(original)
    }

    fn price_group_order(
        &self,
        (vae, geometry, cap): (&VaeSpec, &VideoDecodeGeometry, usize),
        mut stages: [crate::generate::prefill::DenseStage<'_>; 3],
        (stage_and_work, budget, host, page): (usize, usize, usize, usize),
        rates: crate::generate::prefill::StageRates,
        other_workers: [usize; 2],
        ((supply_mapping, one_pool), spread): ((usize, bool), bool),
    ) -> Result<PricedGroups> {
        use crate::generate::prefill::PricedDense;
        use crate::generate::prefill::ReaderPrice;
        use crate::generate::prefill::price_reader_order;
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
                super::super::vae::TilePad::NONE,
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
            let Some((priced, prices)) = price_reader_order(
                (false, spread),
                stages,
                (stage_room, if one_pool { stage_room } else { host }, page),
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

/// Remaining device room for resident video decoder tile work after stages and, on one pool,
/// the chosen placement's supply ring, disk scratch, pinned metadata, and decoder preload ring.
pub(super) fn resident_work_room(
    (work_budget, stage_and_work, supply_mapping): (usize, usize, usize),
    stages: &[crate::generate::prefill::DenseStage<'_>; 3],
    priced: &crate::generate::prefill::PricedDense,
    unified_pool: bool,
) -> Result<(usize, usize, usize, usize)> {
    let stages_device: usize = priced.device_bytes.iter().sum();
    let (priced_host, pinned_host, deferred_supply_scratch) = priced_host_bytes(stages, priced)?;
    let pinned_host_overhead = crate::generate::prefill::pinned_host_overhead(pinned_host);
    let pooled_extra = if unified_pool {
        let preload = if priced.keeps_preload_ring && priced.plans[2].resident_bytes > 0 {
            stages[2].resident_preload_bytes
        } else {
            0
        };
        priced_host
            .checked_add(pinned_host_overhead)
            .and_then(|n| n.checked_add(preload))
            .context("resident video pooled stage bytes overflow")?
    } else {
        0
    };
    let work_room = work_budget.min(
        stage_and_work
            .saturating_sub(supply_mapping)
            .saturating_sub(stages_device)
            .saturating_sub(pooled_extra),
    );
    Ok((
        work_room,
        priced_host,
        pinned_host_overhead,
        deferred_supply_scratch,
    ))
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) fn pre_fault_bytes(len: usize) -> Result<Vec<u8>> {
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

/// Runs `body` with the device pointer of `buffer` for a readback on the upload stream. CUDA hands
/// the pointer out for the upload stream. A HIP pointer belongs to the stream of `buffer`, and the
/// upload stream waits for an event the caller records first.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) fn with_readback_pointer<R>(
    (device, buffer): (&Device, &impl crate::backend::gpu::DevicePtr<u8>),
    body: impl FnOnce(u64) -> R,
) -> R {
    #[cfg(feature = "cuda")]
    {
        let (ptr, _guard) = crate::backend::gpu::DevicePtr::device_ptr(buffer, &device.upload);
        body(ptr)
    }
    #[cfg(feature = "rocm")]
    {
        let (ptr, _guard) = crate::backend::gpu::DevicePtr::device_ptr(buffer, &device.stream);
        body(ptr)
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) fn readback_pinned_chunks(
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
                crate::backend::gpu::copy::dtoh_raw(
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
                crate::backend::gpu::copy::dtoh_raw(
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

#[cfg(any(feature = "cuda", feature = "rocm"))]
struct VideoDecodeStage {
    geometry: VideoDecodeGeometry,
    video: VideoDecoder,
    audio: AudioDecoder,
    work: TileWork,
    rgb_staging: crate::backend::gpu::PinnedHostSlice<u8>,
    rgb_ready: crate::backend::gpu::CudaEvent,
    rgb_done: [crate::backend::gpu::CudaEvent; 2],
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl VideoDecodeStage {
    fn render(
        &mut self,
        (device, blas): (&Device, &Blas),
        (geometry, vae, audio_spec): (&Geometry, &VaeSpec, &AudioVaeSpec),
        (video, audio): (&[f32], &[f32]),
    ) -> Result<H3Output> {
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
        let (readback, audio, video) =
            with_readback_pointer((device, &rgb), |rgb_ptr| -> Result<_> {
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
                        let audio = s.clone_dtoh(&decoded_audio)?;
                        Ok(audio)
                    })();
                    let readback = match d2h.join() {
                        Ok(result) => result,
                        Err(_) => Err(anyhow::anyhow!("RGB pinned readback thread panicked")),
                    };
                    (readback, audio)
                });
                Ok((readback, audio, video))
            })?;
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

#[cfg(any(feature = "cuda", feature = "rocm"))]
/// Video requests sharing a packed geometry, schedule and set of loaded weights.
/// Each conditioner miss consumes one visit of the admitted workload.
pub struct VideoSession {
    device: Device,
    shape: VideoShape,
    layout: PackedLayout,
    spec: H3Spec,
    vae: VaeSpec,
    audio: AudioVaeSpec,
    normal: crate::backend::gpu::CudaFunction,
    text: ConditionerStage,
    last: Option<condition::Conditioned>,
    reuse_text: bool,
    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::gpu::models::minimax_h3) reader_prices:
        Option<[crate::generate::prefill::ReaderPrice; 4]>,
    #[cfg(test)]
    pub(in crate::backend::gpu::models::minimax_h3) abort_after_conditioner: bool,
    encode: Option<(VideoEncodeStage, Blas)>,
    transform: VideoTransformer,
    sample_blas: Blas,
    kernels: BlockKernels,
    decode: VideoDecodeStage,
}

#[cfg(test)]
impl VideoSession {
    pub(in crate::backend::gpu::models::minimax_h3) fn conditioner_counts(
        &self,
    ) -> Result<(usize, u64, usize)> {
        self.text.counts()
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn conditioner_tap(&self) -> Result<&[bf16]> {
        Ok(&self
            .last
            .as_ref()
            .context("missing conditioner entry")?
            .text)
    }
}

#[cfg(all(test, feature = "cuda"))]
impl VideoSession {
    fn tier_counts(tier: &Option<super::DenseTier>) -> Option<(usize, usize, usize)> {
        let plan = &tier.as_ref()?.dense.plan;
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

    /// Resident, host and disk layer counts of the transformer.
    pub(in crate::backend::gpu) fn dit_tiers(&self) -> Option<(usize, usize, usize)> {
        Self::tier_counts(&self.transform.dit.tier)
    }

    /// Resident, host and disk layer counts of the conditioner.
    pub(in crate::backend::gpu) fn conditioner_tiers(&self) -> (usize, usize, usize) {
        Self::tier_counts(&self.text.conditioner.tier).unwrap_or((TEXT_ENCODER_LAYER, 0, 0))
    }

    /// Whether this session's device uses one shared memory pool for host and device.
    pub(in crate::backend::gpu) fn unified_pool(&self) -> Result<bool> {
        self.device.unified_pool()
    }

    /// The readers the conditioner's and the transformer's disk supplies spawned, each beside the
    /// disk layers it serves.
    pub(in crate::backend::gpu) fn supply_readers(&self) -> [(usize, usize); 2] {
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

/// Peak host bytes held by one resident video request across sampling and decode readback.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(in crate::backend::gpu::models::minimax_h3) fn video_request_host_bytes(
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

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl VideoSession {
    pub fn open(
        (model, companion): (&Path, Option<&Path>),
        (lora, gguf): (Option<&Path>, Option<&Path>),
        options: &crate::RunOptions,
        requests: impl IntoIterator<Item = Result<H3Request>>,
        low_precision_attention: bool,
    ) -> Result<Self> {
        use crate::backend::gpu::ops::common::CommonOpsRef;
        use crate::generate::prefill::DensePlacement;
        use crate::generate::prefill::DenseStage;
        use crate::generate::prefill::PricedDense;
        let companion_model = companion.unwrap_or(model);
        let mut requests = requests.into_iter();
        let first = requests
            .next()
            .context("resident video workload is empty")??;
        let (transformer, spec) = if companion.is_some() {
            crate::models::minimax_h3::resident_hyperflow_component((
                model,
                options.device,
                &first,
            ))?
        } else {
            let transformer = model.join("transformer");
            let config = transformer.join("config.json");
            let spec = H3Spec::parse(&serde_json::from_slice(
                &std::fs::read(&config).with_context(|| format!("read {}", config.display()))?,
            )?)?;
            (transformer, spec)
        };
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
            crate::backend::gpu::models::minimax_h3::open_blas(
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
            .min(crate::backend::gpu::weights::UPLOAD_CHUNK_BYTES);
        let entry_bytes = if request_count > 1 {
            condition::Conditioned::host_bytes(
                count,
                text_spec.hidden as usize,
                shape.grids.len(),
                shape.pixels,
            )?
        } else {
            0
        };
        let request_host_bytes = video_request_host_bytes(
            (&spec, &vae, &audio),
            (&geometry, &layout, decode_geometry.rgb_bytes),
            shape.anchors.len(),
        )?
        .checked_add(entry_bytes)
        .context("resident video host extent overflow")?;
        let pending_host = rgb_staging_bytes
            .checked_add(crate::generate::prefill::pinned_host_overhead(
                rgb_staging_bytes,
            ))
            .and_then(|bytes| bytes.checked_add(request_host_bytes))
            .context("resident video pending host bytes overflow")?;
        budget.charge_host("video_request_host", pending_host)?;
        let slots = decode_geometry.tiles.count();
        let cap = VideoDecoder::work_batch_cap(&device, &vae, decode_geometry.tile, slots)?;
        let one_tile = TileWork::charged_bytes(
            &vae,
            decode_geometry.tile,
            1,
            slots,
            page,
            decode_geometry.rgb_bytes,
            super::super::vae::TilePad::NONE,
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
        let text =
            ReadKind::Bounce.calibrate(&text_dir, &text_manifest, Some(&options.runtime_dir))?;
        let (disk_probe_bytes, disk, ring_workers) = (text.probe_bytes, text.rate, text.workers);
        let pcie =
            crate::backend::gpu::calibrate::pinned_h2d_rate(&device, Some(&options.runtime_dir))?;
        let (dit_dir, dit_manifest) = transformer_source((&transformer, gguf), &spec)?;
        let directories: [(&Path, &TensorManifest); 3] = [
            (&text_dir, &text_manifest),
            (&dit_dir, &dit_manifest),
            (&vae_dir, &vae_manifest),
        ];
        let stage_rates = stage_read_rates((&options.runtime_dir, ring_workers), directories)?;
        let calibrations = stage_rates.calibrations;
        let stage_calibrations = calibration_report(directories.map(|(dir, _)| dir), calibrations);
        // The transformer's and the decoder's supplies run at their own directories' counts.
        let other_workers = [calibrations[1].workers, calibrations[2].workers];
        let rates = crate::generate::prefill::StageRates {
            pcie,
            disk: stage_rates.disk,
            readers: stage_rates.readers,
        };
        let visit = DecoderVisitCost::measure(
            &device,
            &normal,
            vae.layers,
            decoder_weight_bytes(&vae_manifest),
            &options.runtime_dir,
        )?;
        #[cfg(all(test, feature = "cuda"))]
        let mut reader_prices = None;
        let mut later = None;
        let can_pad_vae =
            super::super::vae::TilePad::eligibility(&sample_blas, &vae, decode_geometry.tile)?;
        let pre_setup = budget.charge_setup_growth(pending_host, || {
            crate::backend::setup::host_memory(Path::new("/"))
        })?;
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
                let dit_costs = stage_rates.dit_costs(&args.sizing.source_layers);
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
                        read_cost: &[],
                        in_place: budget.unified_pool && !device.info.arch.fp16_stored_half(),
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
                        read_cost: &dit_costs,
                        in_place: budget.unified_pool && args.sizing.native,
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
                        read_cost: &[],
                        in_place: false,
                    },
                ];
                // The supplies' mapping pages are device bytes the FFN plan and the decoder's
                // work leave room for: they belong to the floors both are chosen within. On one
                // pool their rings and read scratch are pool bytes and belong to the same floors.
                let supply_mapping =
                    crate::generate::prefill::supply_mapping_bytes(stages, other_workers, page)?;
                let floors = crate::generate::prefill::stage_floors(
                    false,
                    stages,
                    (fixed + transient, supply_mapping, page),
                )?
                .checked_add(if budget.unified_pool {
                    crate::generate::prefill::pooled_supply_reserve(stages, (other_workers, page))?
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
                let (host, post_setup) = budget.video_host_budget(pending_host, || {
                    crate::backend::setup::host_memory(Path::new("/"))
                })?;
                let setup_host_bytes = pre_setup + post_setup;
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
                let stages_device: usize = priced.device_bytes.iter().sum();
                let (work_room, priced_host, pinned_host_overhead, deferred_supply_scratch) =
                    resident_work_room(
                        (work_budget, stage_and_work, supply_mapping),
                        &stages,
                        &priced,
                        budget.unified_pool,
                    )?;
                let (decoder_pad, decoder_pad_reason) = super::super::vae::TilePad::derive(
                    &vae,
                    decode_geometry.tile,
                    (batch, slots, page, decode_geometry.rgb_bytes),
                    work_room,
                    can_pad_vae,
                )?;
                let bytes = TileWork::charged_bytes(
                    &vae,
                    decode_geometry.tile,
                    batch,
                    slots,
                    1,
                    decode_geometry.rgb_bytes,
                    decoder_pad,
                )?;
                let tile_charge = TileWork::charged_bytes(
                    &vae,
                    decode_geometry.tile,
                    batch,
                    slots,
                    page,
                    decode_geometry.rgb_bytes,
                    decoder_pad,
                )?;
                let work = TileWork::with_output(
                    &device.stream,
                    &vae,
                    decode_geometry.tile,
                    (batch, slots),
                    (3, decode_geometry.rgb_bytes),
                    decoder_pad,
                )?;
                // The supplies' mapping pages are device bytes the placement left room for: the budget
                // holds them from here, so no later charge takes that room.
                budget.charge_device_exact("video_supply_mapping", supply_mapping)?;
                budget.charge_device_exact("video_decoder_work", tile_charge)?;
                budget.charge_device_exact(
                    "video_resident_stages",
                    fixed
                        .checked_add(stages_device)
                        .context("resident video stage device sum overflow")?,
                )?;
                budget.require_device("video_transient", transient)?;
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
                    "setup_host_bytes": setup_host_bytes,
                    "pinned_host_overhead_bytes": pinned_host_overhead,
                    "deferred_supply_scratch_bytes": deferred_supply_scratch,
                    "shared_ffn_rgb_bytes": decode_geometry.rgb_bytes, "rgb_d2h_staging_bytes": rgb_staging_bytes,
                    "dit_fill_bounce_bytes": dit_fill_bounce,
                    "decoder_preload_ring_bytes": if decoder.resident_bytes > 0 { decoder_preload_ring } else { 0 },
                    "keeps_decoder_preload_ring": keeps_preload_ring,
                    "decoder_group_prices": alternatives,
                    "decoder_pad": {
                        "ffn_down": decoder_pad.ffn_down,
                        "norm_2d": decoder_pad.norm_2d,
                        "reason": decoder_pad_reason,
                    },
                    "decoder_launch_seconds": visit.launch_seconds, "decoder_handoff_seconds": visit.handoff_seconds,
                    "device_memory_bytes_per_second": device.info.memory_bytes_per_second,
                    "pcie_bytes_per_second": pcie, "disk_bytes_per_second": disk, "stage_read_bytes_per_second": rates.disk, "disk_probe_bytes": disk_probe_bytes,
                }) {
                    serde_json::Value::Object(map) => map,
                    _ => unreachable!(),
                };
                if let serde_json::Value::Object(extra) = serde_json::json!({
                    "reader_counts": crate::generate::prefill::READER_COUNTS, "conditioner_read_bytes_per_second": rates.readers,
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
                plan_fields.insert("conditioner_entry_bytes".to_owned(), entry_bytes.into());
                eprintln!("{}", serde_json::json!({"h3_video_plan": plan_fields}));
                #[cfg(all(test, feature = "cuda"))]
                {
                    reader_prices = Some(prices);
                }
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
        if let Some(tier) = &mut transform.dit.tier {
            tier.ready()?;
        }
        let mut conditioner = Conditioner::with_plan(
            (&device, &mut budget),
            &text_spec,
            (TEXT_ENCODER_LAYER, count, transient),
            Source::new(
                &text_dir,
                &text_manifest,
                device.info.arch.fp16_stored_half(),
            ),
            (Placement::Derived, Some((text_plan, text_workers, true))),
            (request_count, 1, None),
            (ring_workers, false),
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
        let rgb_staging = crate::backend::gpu::copy::pinned_zeros(&device.ctx, rgb_staging_bytes)?;
        let untimed = Some(crate::backend::gpu::EVENT_DISABLE_TIMING);
        let rgb_ready = device.ctx.new_event(untimed)?;
        let rgb_done = [
            device.ctx.new_event(untimed)?,
            device.ctx.new_event(untimed)?,
        ];
        if let Some(tier) = &mut conditioner.tier {
            tier.ready()?;
        }
        device.finish_upload()?;
        let (free, _, _) = device.pool_memory()?;
        let required_device = budget
            .device_reserve
            .checked_add(transient)
            .context("resident video device reserve overflow")?;
        ensure!(
            free >= required_device,
            "resident video needs {required_device} free device bytes for transient work and reserve, found {free}"
        );
        let host_free = budget.host_available_after_bind(free)?;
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
            last: None,
            reuse_text: request_count > 1,
            #[cfg(all(test, feature = "cuda"))]
            reader_prices,
            #[cfg(test)]
            abort_after_conditioner: false,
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
    pub(in crate::backend::gpu::models::minimax_h3) fn render_with_reference(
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
        let stamp = || crate::backend::diagnostics_enabled().then(std::time::Instant::now);
        let start = stamp();
        let previous = self.last.take();
        let take_time = start.map(|t| t.elapsed());
        self.shape.check(&self.spec, request)?;
        let geometry = &self.shape.geometry;
        let (video, audio, entry) = {
            let s = &self.device.stream;
            let draws = NoiseDraws::Seed(crate::models::minimax_h3::noise_draws(request.seed));
            let noise = video_noise(
                (&self.device, &self.normal),
                (&self.spec, &self.vae),
                (geometry, &self.layout),
                request,
                &draws,
            )?;
            let prompt = video_conditioner_prompt(request, self.text.image_token);
            #[cfg(test)]
            {
                let (reads, ready) = self
                    .text
                    .conditioner
                    .tier
                    .as_ref()
                    .map_or(Ok((0, 0)), |tier| tier.dense.read_counts())?;
                println!("H3_VIDEO_CONDITIONER_LOOKUP reads={reads} ready_bytes={ready}");
            }
            let entry = self.text.condition_last(&self.device, prompt, previous)?;
            #[cfg(test)]
            if std::mem::take(&mut self.abort_after_conditioner) {
                anyhow::bail!("planted abort after conditioner");
            }
            let text = &entry.text;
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
                #[cfg(feature = "cuda")]
                ensure!(text_exact, "resident conditioner tap differs from fresh");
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
                (&anchors, text),
            )?;
            let video = s.clone_htod(&rows)?;
            let text = s.clone_htod(text)?;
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
            (s.clone_dtoh(&video)?, s.clone_dtoh(&noise.audio)?, entry)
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
        let output = self.decode.render(
            (&self.device, &self.sample_blas),
            (geometry, &self.vae, &self.audio),
            (&video, &audio),
        )?;
        if self.reuse_text {
            let store = stamp();
            self.last = Some(entry);
            if let (Some(take), Some(store)) = (take_time, store) {
                let move_ns = (take + store.elapsed()).as_nanos();
                eprintln!(
                    "{}",
                    serde_json::json!({"h3_conditioner_entry": {"move_ns": move_ns}})
                );
            }
        }
        Ok(output)
    }
}
