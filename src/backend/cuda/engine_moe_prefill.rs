//! Layer-major prefill over borrowed expert slots.
use super::*;
use crate::backend::cuda::moe::combine::MoeCombineRouted;
#[cfg(test)]
use crate::backend::cuda::moe::prefill::prefill_scratch_bytes;
use crate::backend::cuda::moe::prefill::{
    LANE16_ROWS, MoePrefillContribute, MoePrefillFinish, PrefillOps, arithmetic_mask,
    prefill_scratch_bytes_mixed_with_boundary,
};
use crate::experts::{
    plan::{Capacity, Reserves, ServiceTable},
    span::{SpanPlan, SpanRates, StagingLeases},
};
use crate::prefill::ExpertSpanLayout;
use std::fmt::Write;
use std::ops::Range;

#[path = "engine_moe_prefetch.rs"]
mod prefetch;
pub(in crate::backend::cuda) use prefetch::ReadAhead;

fn resident_group_size(geometry: ExpertGeometry, capacity: &Capacity, wave_rows: u32) -> u32 {
    use crate::backend::cuda::moe::prefill::W8A16_TILE_ROWS;
    if capacity.layout.fp8_slot().is_none()
        || u64::from(capacity.slots_total())
            == u64::from(geometry.layers) * u64::from(geometry.experts)
    {
        return geometry.experts;
    }
    (u64::from(wave_rows) * u64::from(geometry.top_k) / u64::from(W8A16_TILE_ROWS))
        .max(u64::from(capacity.prefill_staging_slots))
        .min(u64::from(geometry.experts)) as u32
}

fn route_trace_prefix(all_layers: bool, prefix: &str, layer: usize, base: usize) -> String {
    if all_layers {
        format!("{prefix}.{layer}.wave.{base}")
    } else {
        prefix.to_owned()
    }
}

fn trace_layer_selected(all_layers: bool, layer: usize, trace_layer: usize) -> bool {
    all_layers || layer == trace_layer
}

fn route_trace_choices<T>(choices: &[T], base: usize, rows: usize, top_k: usize) -> Result<&[T]> {
    let start = base
        .checked_mul(top_k)
        .context("route trace choice offset overflow")?;
    let count = rows
        .checked_mul(top_k)
        .context("route trace choice count overflow")?;
    let end = start
        .checked_add(count)
        .context("route trace choice extent overflow")?;
    ensure!(
        end <= choices.len(),
        "route trace choices base={base} rows={rows} top_k={top_k} extent={end} choices={}",
        choices.len()
    );
    Ok(&choices[start..end])
}

fn record_route_trace(
    trace: &mut Trace,
    route_prefix: &str,
    slice: (usize, usize, usize),
    host: (&[i32], &[bf16], &[bool], &[u32]),
) -> Result<()> {
    let (base, rows, top_k) = slice;
    let (host_ids, host_weights, cpu_arithmetic, cpu_experts) = host;
    let route_ids = route_trace_choices(host_ids, base, rows, top_k)?;
    let route_weights = route_trace_choices(host_weights, base, rows, top_k)?;
    let route_cpu = route_ids
        .iter()
        .map(|expert| u8::from(cpu_arithmetic[*expert as usize]) as f32)
        .collect::<Vec<_>>();
    trace.add(
        format!("{route_prefix}.moe.ids"),
        vec![rows, top_k],
        route_ids.iter().map(|value| *value as f32).collect(),
    )?;
    trace.add(
        format!("{route_prefix}.moe.weights"),
        vec![rows, top_k],
        route_weights.iter().map(|value| value.to_f32()).collect(),
    )?;
    trace.add(
        format!("{route_prefix}.moe.cpu"),
        vec![rows, top_k],
        route_cpu,
    )?;
    trace.add(
        format!("{route_prefix}.moe.cpu_selected"),
        vec![rows, top_k],
        route_ids
            .iter()
            .map(|expert| u8::from(cpu_experts.contains(&(*expert as u32))) as f32)
            .collect(),
    )?;
    Ok(())
}

fn trace_hidden_words(words: &[bf16], physical_half: bool) -> Vec<f32> {
    if physical_half {
        words
            .iter()
            .map(|word| half::f16::from_bits(word.to_bits()).to_f32())
            .collect()
    } else {
        words.iter().map(|word| word.to_f32()).collect()
    }
}

fn record_span_moe_trace(
    trace: &mut Trace,
    stream: &Arc<CudaStream>,
    route_prefix: &str,
    slice: (usize, usize, usize),
    span_peer: (&Span, bool),
    physical_half: bool,
) -> Result<()> {
    let (base, rows, top_k) = slice;
    let (span, on_peer) = span_peer;
    let hidden = span.geometry.hidden as usize;
    if on_peer {
        let mut routed = vec![bf16::ZERO; rows * hidden];
        // SAFETY: the live span covers this whole reduced routed prefix.
        unsafe {
            copy::dtoh_async(
                &mut routed,
                span.routed(base as u32, rows as u32)?.ptr,
                stream.as_ref(),
            )?;
        }
        stream.synchronize()?;
        trace.add(
            format!("{route_prefix}.moe.routed"),
            vec![rows, hidden],
            trace_hidden_words(&routed, physical_half),
        )?;
    } else {
        let mut contributions = vec![bf16::ZERO; rows * top_k * hidden];
        // SAFETY: the live span covers this whole routed contribution prefix.
        unsafe {
            copy::dtoh_async(
                &mut contributions,
                span.contributions(base as u32, rows as u32)?.ptr,
                stream.as_ref(),
            )?;
        }
        stream.synchronize()?;
        trace.add(
            format!("{route_prefix}.moe.contributions"),
            vec![rows, top_k, hidden],
            trace_hidden_words(&contributions, physical_half),
        )?;
    }
    Ok(())
}

fn record_wave_hidden_trace(
    trace: &mut Trace,
    waves: &[Wave],
    layer: (usize, usize, bool),
    hidden: usize,
    physical_half: bool,
    ffn_span: Option<&[bf16]>,
    residual_span: &[bf16],
) -> Result<()> {
    let (layer, trace_layer, all_layers) = layer;
    let selected_layer = trace_layer_selected(all_layers, layer, trace_layer);
    let ffn_name = if all_layers {
        format!("{layer}.ffn")
    } else {
        "ffn".to_owned()
    };
    let layer_name = if all_layers {
        layer.to_string()
    } else {
        format!("layer.{layer}")
    };
    for (wave_base, wave_rows, mixer_skip, mixer_selected, prefix) in waves {
        if !*mixer_selected {
            continue;
        }
        ensure!(*mixer_skip < *wave_rows, "trace selection is empty");
        let row_start = wave_base + mixer_skip;
        let row_end = wave_base + wave_rows;
        let rows = row_end - row_start;
        if selected_layer {
            let ffn = ffn_span.context("selected layer FFN trace buffer missing")?;
            ensure!(
                row_end * hidden <= ffn.len(),
                "FFN trace slice {}..{} exceeds {}",
                row_start * hidden,
                row_end * hidden,
                ffn.len()
            );
            trace.add(
                format!("{prefix}.{ffn_name}"),
                vec![1, rows, hidden],
                trace_hidden_words(&ffn[row_start * hidden..row_end * hidden], physical_half),
            )?;
        }
        ensure!(
            row_end * hidden <= residual_span.len(),
            "residual trace slice {}..{} exceeds {}",
            row_start * hidden,
            row_end * hidden,
            residual_span.len()
        );
        trace.add(
            format!("{prefix}.{layer_name}"),
            vec![1, rows, hidden],
            trace_hidden_words(
                &residual_span[row_start * hidden..row_end * hidden],
                physical_half,
            ),
        )?;
    }
    Ok(())
}

struct Span {
    base: u64,
    layout: ExpertSpanLayout,
    geometry: ExpertGeometry,
    positions: Vec<u32>,
}

impl Span {
    fn view<T: Copy, const R: usize>(
        &self,
        region: &Range<usize>,
        offset: usize,
        shape: [u32; R],
        stride: [u64; R],
    ) -> Result<Tensor<T, R>> {
        ensure!(
            offset < region.len() && region.end <= self.layout.bytes,
            "prefill span view outside region={region:?} offset={offset} bytes={}",
            self.layout.bytes
        );
        let ptr = self.base + (region.start + offset) as u64;
        ensure!(
            ptr != 0 && ptr.is_multiple_of(16),
            "prefill span pointer base={:#x} region={region:?} offset={offset}",
            self.base
        );
        // SAFETY: the slot arena owns this borrowed range through refill; callers order all uses.
        unsafe { Tensor::new(ptr, shape, stride, (region.len() - offset) as u64) }
    }

    fn hidden(&self, region: &Range<usize>, base: u32, rows: u32) -> Result<Tensor<bf16, 2>> {
        ensure!(
            rows > 0
                && base
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.layout.rows),
            "prefill hidden rows={rows} base={base} capacity={}",
            self.layout.rows
        );
        let hidden = self.geometry.hidden;
        self.view(
            region,
            base as usize * hidden as usize * 2,
            [rows, hidden],
            [u64::from(hidden), 1],
        )
    }

    fn choices<T: Copy>(
        &self,
        region: &Range<usize>,
        base: u32,
        rows: u32,
    ) -> Result<Tensor<T, 2>> {
        ensure!(
            rows > 0
                && base
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.layout.rows),
            "prefill choices rows={rows} base={base} capacity={}",
            self.layout.rows
        );
        let k = self.geometry.top_k;
        self.view(
            region,
            base as usize * k as usize * size_of::<T>(),
            [rows, k],
            [u64::from(k), 1],
        )
    }

    fn contributions(&self, base: u32, rows: u32) -> Result<Tensor<bf16, 3>> {
        ensure!(
            rows > 0
                && base
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.layout.rows),
            "prefill contributions rows={rows} base={base} capacity={}",
            self.layout.rows
        );
        let (k, h) = (self.geometry.top_k, self.geometry.hidden);
        self.view(
            &self.layout.contributions,
            base as usize * k as usize * h as usize * 2,
            [rows, k, h],
            [u64::from(k) * u64::from(h), u64::from(h), 1],
        )
    }

    fn routed(&self, base: u32, rows: u32) -> Result<Tensor<bf16, 2>> {
        self.hidden(&self.layout.contributions, base, rows)
    }
}

struct Tables {
    gate_up: CudaSlice<u64>,
    down: CudaSlice<u64>,
    valid: CudaSlice<u32>,
    generation: CudaSlice<u64>,
    host_gate_up: PinnedHostSlice<u64>,
    host_down: PinnedHostSlice<u64>,
    host_valid: PinnedHostSlice<u32>,
    host_generation: PinnedHostSlice<u64>,
}

impl Tables {
    fn new(device: &Device, experts: usize, cohorts: usize) -> Result<Self> {
        let words = experts
            .checked_mul(cohorts)
            .context("prefill table extent overflow")?;
        Ok(Self {
            gate_up: device.stream.alloc_zeros(words)?,
            down: device.stream.alloc_zeros(words)?,
            valid: device.stream.alloc_zeros(words)?,
            generation: device.stream.alloc_zeros(words)?,
            host_gate_up: pinned_zeros(&device.ctx, words)?,
            host_down: pinned_zeros(&device.ctx, words)?,
            host_valid: pinned_zeros(&device.ctx, words)?,
            host_generation: pinned_zeros(&device.ctx, words)?,
        })
    }

    fn set(
        &mut self,
        experts: u32,
        cohort: usize,
        expert: u32,
        pointer: (u64, u64),
        epoch: u64,
    ) -> Result<()> {
        ensure!(
            expert < experts && epoch > 0,
            "prefill table expert={expert} experts={experts} epoch={epoch}"
        );
        let index = cohort * experts as usize + expert as usize;
        ensure!(
            index < self.host_gate_up.len(),
            "prefill cohort={cohort} exceeds table allocation"
        );
        self.host_gate_up.as_mut_slice()?[index] = pointer.0;
        self.host_down.as_mut_slice()?[index] = pointer.1;
        self.host_valid.as_mut_slice()?[index] = 1;
        self.host_generation.as_mut_slice()?[index] = epoch;
        Ok(())
    }

    fn clear(&mut self) -> Result<()> {
        self.host_gate_up.as_mut_slice()?.fill(0);
        self.host_down.as_mut_slice()?.fill(0);
        self.host_valid.as_mut_slice()?.fill(0);
        self.host_generation.as_mut_slice()?.fill(0);
        Ok(())
    }

    fn upload(&mut self, stream: &Arc<CudaStream>, cohorts: usize, experts: u32) -> Result<()> {
        let words = cohorts
            .checked_mul(experts as usize)
            .context("prefill upload table extent overflow")?;
        ensure!(
            words > 0 && words <= self.host_gate_up.len(),
            "prefill upload cohorts={cohorts} outside table allocation"
        );
        // SAFETY: each pinned layer table stays immutable until the next layer's route receipt.
        unsafe {
            let (gu, _gu) = self.gate_up.device_ptr_mut(stream);
            let (down, _down) = self.down.device_ptr_mut(stream);
            let (valid, _valid) = self.valid.device_ptr_mut(stream);
            let (generation, _generation) = self.generation.device_ptr_mut(stream);
            copy::htod_async(gu, &self.host_gate_up.as_slice()?[..words], stream.as_ref())?;
            copy::htod_async(down, &self.host_down.as_slice()?[..words], stream.as_ref())?;
            copy::htod_async(
                valid,
                &self.host_valid.as_slice()?[..words],
                stream.as_ref(),
            )?;
            copy::htod_async(
                generation,
                &self.host_generation.as_slice()?[..words],
                stream.as_ref(),
            )?;
        }
        Ok(())
    }

    fn bindings(
        &self,
        stream: &Arc<CudaStream>,
        cohort: usize,
        experts: u32,
    ) -> Result<SlotBindings> {
        let offset = cohort
            .checked_mul(experts as usize)
            .context("prefill cohort table offset overflow")?;
        ensure!(
            offset
                .checked_add(experts as usize)
                .is_some_and(|end| end <= self.host_gate_up.len()),
            "prefill bindings cohort={cohort} outside table allocation"
        );
        Ok(SlotBindings {
            gate_up: view(&self.gate_up, stream, offset, [experts], [1])?,
            down: view(&self.down, stream, offset, [experts], [1])?,
            valid: view(&self.valid, stream, offset, [experts], [1])?,
            generation: view(&self.generation, stream, offset, [experts], [1])?,
        })
    }
}

struct Gpu {
    scratch: CudaSlice<u8>,
    tables: Tables,
    host_ids: PinnedHostSlice<i32>,
    host_weights: PinnedHostSlice<bf16>,
    mailbox: Arc<CudaStream>,
    staging_readers: Vec<Option<Ticket>>,
    staging_copy: Option<Ticket>,
    resident_slots: Vec<u32>,
    cpu_arithmetic: Vec<bool>,
    epoch: u64,
    read_ahead: ReadAhead,
}

struct Cpu {
    x: PinnedHostSlice<bf16>,
    out: PinnedHostSlice<bf16>,
    done: PinnedHostSlice<u32>,
    choices: Vec<u32>,
    rows: Vec<u32>,
    row_map: Vec<u32>,
    choice_ends: Vec<u32>,
    experts: Vec<ExpertWeights>,
    assignments: Vec<Assignment>,
    disk: Vec<crate::experts::runtime::Route>,
}

struct PeerPrefill {
    device: Device,
    ops: PrefillOps,
    mask: CudaFunction,
    tables: Tables,
    plan: SpanPlan,
    wave_rows: u32,
    scratch: CudaSlice<u8>,
    x: CudaSlice<bf16>,
    routed: CudaSlice<bf16>,
    ids: CudaSlice<i32>,
    weights: CudaSlice<bf16>,
    active: CudaSlice<u32>,
    generation: CudaSlice<u64>,
    contributions: CudaSlice<bf16>,
    done: CudaSlice<u32>,
    routed_event: CudaEvent,
    join_event: CudaEvent,
}

type Wave = (usize, usize, usize, bool, String);

pub(in crate::backend::cuda::engine) struct Prefill {
    geometry: ExpertGeometry,
    shared_intermediate: u32,
    pub(in crate::backend::cuda::engine) capacity: Capacity,
    reserves: Reserves,
    service: ServiceTable,
    workers: u32,
    cpu_ceiling: u32,
    h2d_bytes_per_second: f64,
    d2h_bytes_per_second: f64,
    copy_engines: u32,
    peer_transfers: Vec<(u64, f64, f64)>,
    span: Option<Span>,
    gpu: Gpu,
    peer: Option<PeerPrefill>,
    cpu: Cpu,
    frequency: Vec<Vec<f64>>,
    rows: u64,
    failed: bool,
    routed_weight: crate::model_spec::RoutedWeightBoundary,
    mixer_rows: usize,
    workspace_rows: usize,
    routed_wave_rows: u32,
    waves: Vec<Wave>,
    counts: Vec<u32>,
    resident: Vec<bool>,
    forecast_counts: Vec<u32>,
    forecast_resident: Vec<bool>,
    plan: SpanPlan,
    forecast_plan: SpanPlan,
    leases: StagingLeases,
    pub stats: [u64; 8],
}

impl Drop for Prefill {
    fn drop(&mut self) {
        self.gpu
            .mailbox
            .context()
            .record_err(self.gpu.mailbox.synchronize());
        if let Some(peer) = &self.peer {
            peer.device.ctx.record_err(peer.device.stream.synchronize());
        }
    }
}

pub(in crate::backend::cuda::engine) fn peer_prefill_bytes(
    geometry: ExpertGeometry,
    span_rows: u32,
    wave_rows: u32,
    shared: (u32, crate::model_spec::RoutedWeightBoundary),
    fp8_slot: Option<&crate::experts::catalogue::Fp8Slot>,
) -> Result<usize> {
    let span = span_rows as usize;
    let wave = wave_rows as usize;
    let hidden = geometry.hidden as usize;
    let top_k = geometry.top_k as usize;
    let experts = geometry.experts as usize;
    let scratch = usize::try_from(prefill_scratch_bytes_mixed_with_boundary(
        wave,
        span,
        top_k,
        experts,
        hidden,
        (geometry.intermediate as usize, shared.0 as usize),
        (fp8_slot, shared.1),
    )?)?;
    scratch
        .checked_add(experts * 28)
        .and_then(|n| n.checked_add(span * hidden * 4))
        .and_then(|n| n.checked_add(span * top_k * 18))
        .and_then(|n| n.checked_add(wave * top_k * hidden * 2))
        .and_then(|n| n.checked_add(wave * top_k * 4))
        .and_then(|n| {
            n.checked_add(crate::backend::cuda::moe::prefill::stage_device_bytes() as usize)
        })
        .context("peer prefill byte reserve overflow")
}

/// CPU workspace rows/choices, constrained expert rows, and measured expert rows.
pub(in crate::backend::cuda::engine) fn cpu_bound(
    geometry: ExpertGeometry,
    slot_bytes: u64,
    rows: u32,
    service: &ServiceTable,
    h2d_bytes_per_second: f64,
) -> Result<(usize, usize, u32, u32)> {
    ensure!(
        rows > 0
            && service.max_rows() > 0
            && geometry.experts > 0
            && geometry.top_k > 0
            && geometry.top_k <= geometry.experts,
        "prefill CPU bound rows={rows} measured_rows={} geometry={geometry:?}",
        service.max_rows()
    );
    let mut counts = vec![0; geometry.experts as usize];
    let resident = vec![false; geometry.experts as usize];
    let mut plan = SpanPlan::new(&geometry, slot_bytes, 1, service.worker_count()?)?;
    let mut cpu_rows = 0;
    for row_count in 1..=service.max_rows().min(rows) {
        counts[0] = row_count;
        plan.update(
            &counts,
            &resident,
            row_count,
            1,
            &SpanRates {
                service,
                h2d_bytes_per_second,
                cpu_row_limit: service.max_rows(),
            },
        )?;
        if !plan.cpu().is_empty() {
            cpu_rows = row_count;
        }
    }
    let measured_cpu_rows = cpu_rows;
    cpu_rows = cpu_rows.min(LANE16_ROWS);
    let choices = (u64::from(rows) * u64::from(geometry.top_k))
        .min(u64::from(geometry.experts) * u64::from(cpu_rows))
        .max(1);
    ensure!(
        choices > 0 && choices <= 1 << 16,
        "prefill CPU assignment bound={choices} outside1..65536"
    );
    Ok((
        usize::try_from(choices.min(u64::from(rows)))?,
        usize::try_from(choices)?,
        cpu_rows,
        measured_cpu_rows,
    ))
}

impl Prefill {
    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::cuda::engine) fn allocated_workspace_bytes(&self) -> u64 {
        self.gpu.scratch.len() as u64
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::cuda::engine) fn capture_frequency(&self) -> Vec<Vec<f64>> {
        self.frequency.clone()
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::cuda::engine) fn capture_resident_limit(
        &self,
        rows: usize,
    ) -> Result<u32> {
        let rows = u32::try_from(rows)?.min(self.capacity.span_rows);
        ensure!(rows > 0, "capture request has no rows");
        let borrowed = u32::try_from(
            self.reserves
                .span_bytes(rows)?
                .div_ceil(self.capacity.slot_bytes()),
        )?;
        self.capacity
            .slots_total()
            .checked_sub(borrowed)
            .context("capture borrow exceeds resident slots")
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::cuda::engine) fn reference_geometry(&self) -> [usize; 4] {
        [
            self.capacity.span_rows as usize,
            self.routed_wave_rows as usize,
            self.mixer_rows,
            self.workspace_rows,
        ]
    }

    #[cfg(test)]
    pub(in crate::backend::cuda::engine) fn reseed_request(&self, slots: &mut Slots) -> Result<()> {
        slots.end_request()?;
        slots.begin_request(&self.frequency)
    }

    pub(in crate::backend::cuda::engine) fn derive_verify_schedule(
        &self,
        draft: &crate::dspark::DraftConfig,
        target: (&crate::model_spec::ModelSpec, u64),
        device: &Device,
        slots: &Slots,
    ) -> Result<crate::dspark::VerifyCostSchedule> {
        crate::dspark::VerifyCostSchedule::derive(
            draft,
            target,
            (
                &self.capacity,
                slots.policy.admission,
                &self.service,
                self.copy_engines,
            ),
            (
                [
                    device.info.memory_bytes_per_second,
                    self.peer
                        .as_ref()
                        .map_or(0.0, |p| p.device.info.memory_bytes_per_second),
                    self.h2d_bytes_per_second,
                    self.d2h_bytes_per_second,
                ],
                [
                    device.info.l2_bytes as u64,
                    self.peer
                        .as_ref()
                        .map_or(0, |p| p.device.info.l2_bytes as u64),
                ],
            ),
            &self.peer_transfers,
            &self.frequency,
        )
    }

    pub(in crate::backend::cuda::engine) fn new(
        devices: (&Device, Option<&Device>),
        slots: &mut Slots,
        capacity: &Capacity,
        reserves: Reserves,
        service: ServiceTable,
        transfers: (f64, f64, u32, Vec<(u64, f64, f64)>),
        shape: (
            u32,
            usize,
            usize,
            (u32, u32),
            (
                crate::model_spec::SwigluRounding,
                crate::model_spec::RoutedWeightBoundary,
            ),
        ),
    ) -> Result<Self> {
        let (device, peer_device) = devices;
        let (h2d_bytes_per_second, d2h_bytes_per_second, copy_engines, peer_transfers) = transfers;
        let (
            shared_intermediate,
            workspace_rows,
            mixer_rows,
            (routed_wave_rows, peer_wave_rows),
            (swiglu_rounding, routed_weight),
        ) = shape;
        let geometry = slots.catalogue.geometry();
        ensure!(
            mixer_rows > 0 && mixer_rows <= workspace_rows,
            "prefill mixer_rows={mixer_rows} exceed workspace_rows={workspace_rows}"
        );
        ensure!(
            capacity.span_rows > 0
                && capacity.wave_rows > 0
                && capacity.wave_rows <= capacity.span_rows
                && (capacity.wave_rows * geometry.top_k * 2).is_multiple_of(16)
                && capacity.prefill_staging_slots > 0,
            "prefill span/wave/staging geometry span={} wave={} top_k={} staging={}",
            capacity.span_rows,
            capacity.wave_rows,
            geometry.top_k,
            capacity.prefill_staging_slots
        );
        ensure!(
            geometry.experts <= geometry.top_k * geometry.hidden,
            "prefill router logits exceed contribution arena: experts={} top_k={} hidden={}",
            geometry.experts,
            geometry.top_k,
            geometry.hidden
        );
        ensure!(
            h2d_bytes_per_second.is_finite()
                && h2d_bytes_per_second > 0.0
                && d2h_bytes_per_second.is_finite()
                && d2h_bytes_per_second > 0.0
                && copy_engines > 0,
            "prefill copy rates h2d={h2d_bytes_per_second} d2h={d2h_bytes_per_second} engines={copy_engines}"
        );
        ExpertSpanLayout::new(
            &reserves,
            geometry,
            capacity.slot_bytes(),
            capacity.span_rows,
        )?
        .validate_wave(routed_wave_rows, workspace_rows)?;
        ensure!(
            routed_wave_rows >= capacity.wave_rows
                && (u64::from(routed_wave_rows) * u64::from(geometry.top_k) * 2).is_multiple_of(16),
            "routed wave rows={routed_wave_rows} below shared wave rows={} or unaligned",
            capacity.wave_rows
        );
        let borrowed = reserves
            .span_bytes(capacity.span_rows)?
            .div_ceil(capacity.slot_bytes());
        let host_union = u64::from(geometry.layers) * u64::from(geometry.experts)
            - u64::from(capacity.slots_total());
        if capacity.disk_bytes == 0 && u64::from(capacity.host_blocks) >= host_union + borrowed {
            slots.disk = None;
        }
        let rings = slots
            .disk
            .as_ref()
            .map_or(0, |reader| reader.disk.ring_slots());
        let assignments = capacity.span_rows as usize * geometry.top_k as usize;
        let cpu = cpu_bound(
            geometry,
            capacity.slot_bytes(),
            capacity.span_rows,
            &service,
            h2d_bytes_per_second,
        )?;
        let workers = service.worker_count()?;
        let resident_group_size = resident_group_size(geometry, capacity, routed_wave_rows);
        let cohorts =
            (geometry.experts as usize).div_ceil(capacity.prefill_staging_slots as usize) + 1;
        let peer = if capacity.gpu0_layers < geometry.layers {
            let peer = peer_device.context("multi-GPU prefill requires peer device")?;
            ensure!(
                peer_wave_rows >= capacity.wave_rows
                    && peer_wave_rows <= capacity.span_rows
                    && (u64::from(peer_wave_rows) * u64::from(geometry.top_k) * 2)
                        .is_multiple_of(16),
                "peer wave rows={peer_wave_rows} outside {}..={} or unaligned",
                capacity.wave_rows,
                capacity.span_rows
            );
            let span_rows = capacity.span_rows as usize;
            let wave_rows = peer_wave_rows as usize;
            let hidden = geometry.hidden as usize;
            let top_k = geometry.top_k as usize;
            let experts = geometry.experts as usize;
            let format = if capacity.layout.fp8_slot().is_some() {
                crate::model_spec::ExpertFormat::Fp8W8a16
            } else {
                crate::model_spec::ExpertFormat::Bf16
            };
            Some(PeerPrefill {
                device: peer.clone(),
                ops: PrefillOps::new_with_boundaries(
                    &peer.ctx,
                    &peer.stream,
                    format,
                    swiglu_rounding,
                    routed_weight,
                )?,
                mask: super::super::super::super::cubin::module(&peer.ctx, "moe_route")?
                    .load_function("moe_route_mask")?,
                tables: Tables::new(peer, experts, 1)?,
                plan: SpanPlan::new(
                    &geometry,
                    capacity.slot_bytes(),
                    capacity.prefill_staging_slots,
                    workers,
                )?,
                wave_rows: peer_wave_rows,
                scratch: peer.stream.alloc_zeros(usize::try_from(
                    prefill_scratch_bytes_mixed_with_boundary(
                        wave_rows,
                        span_rows,
                        top_k,
                        experts,
                        hidden,
                        (geometry.intermediate as usize, shared_intermediate as usize),
                        (capacity.layout.fp8_slot(), routed_weight),
                    )?,
                )?)?,
                x: peer.stream.alloc_zeros(span_rows * hidden)?,
                routed: peer.stream.alloc_zeros(span_rows * hidden)?,
                ids: peer.stream.alloc_zeros(span_rows * top_k)?,
                weights: peer.stream.alloc_zeros(span_rows * top_k)?,
                active: peer.stream.alloc_zeros(span_rows * top_k)?,
                generation: peer.stream.alloc_zeros(span_rows * top_k)?,
                contributions: peer.stream.alloc_zeros(wave_rows * top_k * hidden)?,
                done: peer.stream.alloc_zeros(wave_rows * top_k)?,
                routed_event: device.ctx.new_event(None)?,
                join_event: peer.ctx.new_event(None)?,
            })
        } else {
            None
        };
        Ok(Self {
            geometry,
            shared_intermediate,
            capacity: capacity.clone(),
            routed_wave_rows,
            reserves,
            service,
            workers,
            cpu_ceiling: cpu.2,
            h2d_bytes_per_second,
            d2h_bytes_per_second,
            copy_engines,
            peer_transfers,
            span: None,
            gpu: Gpu {
                scratch: device.stream.alloc_zeros(usize::try_from(
                    prefill_scratch_bytes_mixed_with_boundary(
                        routed_wave_rows as usize,
                        capacity.span_rows as usize,
                        geometry.top_k as usize,
                        geometry.experts as usize,
                        geometry.hidden as usize,
                        (geometry.intermediate as usize, shared_intermediate as usize),
                        (capacity.layout.fp8_slot(), routed_weight),
                    )?,
                )?)?,
                tables: Tables::new(device, geometry.experts as usize, cohorts)?,
                host_ids: pinned_zeros(&device.ctx, assignments)?,
                host_weights: pinned_zeros(&device.ctx, assignments)?,
                mailbox: device.ctx.new_stream()?,
                staging_readers: vec![None; capacity.prefill_staging_slots as usize],
                staging_copy: None,
                resident_slots: Vec::with_capacity(geometry.experts as usize),
                cpu_arithmetic: vec![false; geometry.experts as usize],
                epoch: 0,
                read_ahead: ReadAhead::new(
                    capacity.prefill_staging_slots,
                    rings,
                    geometry.experts,
                )?,
            },
            peer,
            cpu: Cpu {
                x: pinned_zeros(&device.ctx, cpu.0 * geometry.hidden as usize)?,
                out: pinned_zeros(&device.ctx, cpu.1 * geometry.hidden as usize)?,
                done: {
                    let mut words = pinned_zeros(&device.ctx, cpu.1)?;
                    words.as_mut_slice()?.fill(1);
                    words
                },
                choices: Vec::with_capacity(cpu.1),
                rows: Vec::with_capacity(cpu.0),
                row_map: vec![u32::MAX; capacity.span_rows as usize],
                choice_ends: vec![u32::MAX; geometry.experts as usize],
                experts: Vec::with_capacity(geometry.experts as usize),
                assignments: Vec::with_capacity(cpu.1),
                disk: Vec::with_capacity(cpu.1),
            },
            frequency: vec![vec![0.0; geometry.experts as usize]; geometry.layers as usize],
            rows: 0,
            failed: false,
            routed_weight,
            mixer_rows,
            workspace_rows,
            waves: (0..capacity.span_rows as usize)
                .step_by(mixer_rows)
                .map(|base| {
                    (
                        base,
                        0,
                        0,
                        false,
                        String::with_capacity("prefill.".len() + usize::MAX.ilog10() as usize + 1),
                    )
                })
                .collect(),
            counts: vec![0; geometry.experts as usize],
            resident: vec![false; geometry.experts as usize],
            forecast_counts: vec![0; geometry.experts as usize],
            forecast_resident: vec![false; geometry.experts as usize],
            plan: SpanPlan::new(
                &geometry,
                capacity.slot_bytes(),
                capacity.prefill_staging_slots,
                workers,
            )?
            .with_resident_group_size(resident_group_size)?,
            forecast_plan: SpanPlan::new(
                &geometry,
                capacity.slot_bytes(),
                capacity.prefill_staging_slots,
                workers,
            )?
            .with_resident_group_size(resident_group_size)?,
            leases: StagingLeases::new(capacity.prefill_staging_slots)?,
            stats: [0; 8],
        })
    }

    fn begin(&mut self, device: &Device, slots: &mut Slots, rows: u32) -> Result<()> {
        ensure!(self.span.is_none(), "prefill span is already borrowed");
        ensure!(
            !slots.request_open,
            "prefill cannot begin while a decode request is open; end_request or reset is required"
        );
        self.gpu.read_ahead.finish(slots)?;
        self.gpu.read_ahead.stats = [0; 6];
        let rows = rows.min(self.capacity.span_rows);
        let layout = ExpertSpanLayout::new(
            &self.reserves,
            self.geometry,
            self.capacity.slot_bytes(),
            rows,
        )?;
        layout.validate_wave(self.routed_wave_rows.min(rows), self.workspace_rows)?;
        let borrowed = u32::try_from(
            self.reserves
                .span_bytes(rows)?
                .div_ceil(self.capacity.slot_bytes()),
        )?;
        let mut occupants = vec![None; self.capacity.slots_total() as usize];
        for layer in 0..self.geometry.layers {
            for expert in 0..self.geometry.experts {
                if slots.policy.ledger().tier(layer, expert)? == Tier::Gpu {
                    occupants[slots.policy.ledger().slot(layer, expert)? as usize] =
                        Some((layer, expert));
                }
            }
        }
        let borrow = slots.policy.borrow(borrowed)?;
        let (base, bytes) = slots.storage.borrowed_tail(borrowed)?;
        ensure!(
            layout.bytes <= bytes,
            "borrowed prefill bytes={bytes} required={}",
            layout.bytes
        );
        let mut victim = 0;
        for &position in &borrow.positions {
            let physical = &slots.physical[position as usize];
            let lifetime = slots.policy.reclaim(position)?;
            check_lifetime(
                lifetime,
                [
                    physical.copy.as_ref().map(|t| t.id),
                    physical.reader.as_ref().map(|t| t.id),
                ],
            )?;
            for id in lifetime.into_iter().flatten() {
                slots.events.wait(&device.stream, id)?;
                slots.events.wait(&slots.transfers.d2h, id)?;
            }
            if let Some((layer, expert)) = occupants[position as usize] {
                ensure!(
                    borrow.experts.get(victim) == Some(&(layer, expert)),
                    "borrowed victim order differs at physical slot={position}"
                );
                if borrow.write_back[victim] {
                    if let Some(id) = borrow.host_waits[victim] {
                        slots.events.wait(&slots.transfers.d2h, id)?;
                    }
                    let block = slots.policy.host_block(layer, expert)?;
                    let copied = slots.transfers.write_back(
                        physical.pointer,
                        block,
                        usize::try_from(self.capacity.slot_bytes())?,
                        &mut slots.events,
                    )?;
                    device.stream.wait(&copied.event)?;
                }
                let logical = layer as usize * self.geometry.experts as usize + expert as usize;
                // SAFETY: these scalar metadata words belong to the evicted logical expert; prior readers are ordered above.
                unsafe {
                    for (pointer, bytes) in [
                        (
                            slots.gate_up.device_ptr(&device.stream).0 + (logical * 8) as u64,
                            8,
                        ),
                        (
                            slots.down.device_ptr(&device.stream).0 + (logical * 8) as u64,
                            8,
                        ),
                        (
                            slots.valid.device_ptr(&device.stream).0 + (logical * 4) as u64,
                            4,
                        ),
                        (
                            slots.generation.device_ptr(&device.stream).0 + (logical * 8) as u64,
                            8,
                        ),
                    ] {
                        copy::memset_bytes(pointer, 0, bytes, device.stream.as_ref())?;
                    }
                }
                slots.published[logical] = 0;
                victim += 1;
            }
            slots.physical[position as usize].copy = None;
            slots.physical[position as usize].reader = None;
            slots.physical[position as usize].waited = false;
        }
        ensure!(
            victim == borrow.experts.len(),
            "borrow did not visit every victim"
        );
        let ready = slots.events.record(&device.stream)?;
        slots.policy.record_copy(&borrow.positions, ready.id)?;
        for &position in &borrow.positions {
            slots.physical[position as usize].copy = Some(ready.clone());
        }
        self.frequency.iter_mut().for_each(|layer| layer.fill(0.0));
        self.rows = 0;
        self.stats = [0; 8];
        self.stats[4] = borrow.d2h_bytes;
        self.stats[5] = borrow.disk_bytes;
        self.span = Some(Span {
            base,
            layout,
            geometry: self.geometry,
            positions: borrow.positions,
        });
        Ok(())
    }

    fn end(&mut self, device: &Device, slots: &mut Slots) -> Result<()> {
        self.gpu.read_ahead.finish(slots)?;
        let span = self
            .span
            .as_ref()
            .context("prefill refill has no borrowed span")?;
        ensure!(self.rows > 0, "prefill request has no routed rows");
        let reader = slots.events.record(&device.stream)?;
        slots.policy.record_readers(&span.positions, reader.id)?;
        for &position in &span.positions {
            slots.physical[position as usize].reader = Some(reader.clone());
        }
        let positions = slots.policy.refill()?;
        ensure!(
            positions.len() == span.positions.len()
                && positions.iter().all(|slot| span.positions.contains(slot)),
            "prefill refill positions differ from borrowed span"
        );
        for layer in &mut self.frequency {
            for count in layer {
                *count /= self.rows as f64;
            }
        }
        slots.begin_request(&self.frequency)?;
        for movement in &slots.moves {
            self.stats[6 + usize::from(movement.source == MoveSource::Disk)] +=
                self.capacity.slot_bytes();
            if movement.dest_block.is_some() {
                self.stats[4] += self.capacity.slot_bytes();
            }
        }
        self.span = None;
        Ok(())
    }

    fn ffn(
        &mut self,
        device: &Device,
        slots: &mut Slots,
        decode: &mut Decode,
        layer: u32,
        rows: u32,
        ffn: BoundFfn,
    ) -> Result<()> {
        let BoundFfn::Moe { router, score, .. } = ffn else {
            anyhow::bail!("prefill layer={layer} has a dense FFN");
        };
        let span_rows = self
            .span
            .as_ref()
            .context("prefill FFN has no borrowed storage")?
            .layout
            .rows;
        ensure!(
            layer < self.geometry.layers && rows > 0 && rows <= span_rows,
            "prefill FFN layer={layer} rows={rows} geometry={:?}",
            self.geometry
        );
        let next = self.lookahead(slots, layer, rows)?;
        let span = self
            .span
            .as_ref()
            .context("prefill FFN has no borrowed storage")?;
        let stream = &device.stream;
        ensure!(
            self.gpu.scratch.len() as u64
                >= prefill_scratch_bytes_mixed_with_boundary(
                    self.routed_wave_rows.min(rows) as usize,
                    rows as usize,
                    self.geometry.top_k as usize,
                    self.geometry.experts as usize,
                    self.geometry.hidden as usize,
                    (
                        self.geometry.intermediate as usize,
                        self.shared_intermediate as usize,
                    ),
                    (self.capacity.layout.fp8_slot(), self.routed_weight),
                )?,
            "prefill wave scratch bytes={} are below the rows={rows} wave={} bound",
            self.gpu.scratch.len(),
            self.routed_wave_rows
        );
        let x = span.hidden(&span.layout.normalized, 0, rows)?;
        let ids = span.choices::<i32>(&span.layout.ids, 0, rows)?;
        let weights = span.choices::<bf16>(&span.layout.weights, 0, rows)?;
        let mut logits = TensorMut(span.view(
            &span.layout.contributions,
            0,
            [rows, self.geometry.experts],
            [u64::from(self.geometry.experts), 1],
        )?);
        decode.route.route_prefill(
            x,
            router,
            &mut TensorMut(ids),
            &mut TensorMut(weights),
            &mut logits,
            score,
        )?;
        let routed = slots.events.record(stream)?;
        self.gpu.mailbox.wait(&routed.event)?;
        let choices = rows as usize * self.geometry.top_k as usize;
        // SAFETY: the route receipt copies exactly the live prefix into persistent pinned buffers.
        unsafe {
            copy::dtoh_async(
                &mut self.gpu.host_ids.as_mut_slice()?[..choices],
                ids.ptr,
                self.gpu.mailbox.as_ref(),
            )?;
            copy::dtoh_async(
                &mut self.gpu.host_weights.as_mut_slice()?[..choices],
                weights.ptr,
                self.gpu.mailbox.as_ref(),
            )?;
        }
        self.gpu.mailbox.synchronize()?;
        let host_ids = &self.gpu.host_ids.as_slice()?[..choices];
        let host_weights = &self.gpu.host_weights.as_slice()?[..choices];
        self.counts.fill(0);
        for (choice, (&expert, weight)) in host_ids.iter().zip(host_weights).enumerate() {
            ensure!(
                expert >= 0 && expert < self.geometry.experts as i32 && weight.to_f32().is_finite(),
                "prefill route layer={layer} choice={choice} expert={expert} weight={weight}"
            );
            let row_start = choice / self.geometry.top_k as usize * self.geometry.top_k as usize;
            ensure!(
                !host_ids[row_start..choice].contains(&expert),
                "prefill duplicate route layer={layer} choice={choice} expert={expert}"
            );
            self.counts[expert as usize] += 1;
        }
        for (expert, resident) in self.resident.iter_mut().enumerate() {
            *resident = slots.policy.ledger().tier(layer, expert as u32)? == Tier::Gpu;
        }
        arithmetic_mask(&self.counts, &mut self.gpu.cpu_arithmetic)?;
        for (total, &count) in self.frequency[layer as usize].iter_mut().zip(&self.counts) {
            *total += f64::from(count);
        }
        if layer == 0 {
            self.rows += u64::from(rows);
        }
        if layer >= self.capacity.gpu0_layers {
            let peer = self
                .peer
                .as_mut()
                .context("peer prefill layer routed without peer executor")?;
            peer.plan.update(
                &self.counts,
                &self.resident,
                rows,
                peer.wave_rows.min(rows),
                &SpanRates {
                    service: &self.service,
                    h2d_bytes_per_second: self.h2d_bytes_per_second,
                    cpu_row_limit: self.cpu_ceiling,
                },
            )?;
            peer.plan.pack_waves(&self.counts, host_ids)?;
            ensure!(
                peer.plan.staged().is_empty() && peer.plan.cpu().is_empty(),
                "peer prefill layer={layer} requires full GPU residency: staged={} cpu={}",
                peer.plan.staged().len(),
                peer.plan.cpu().len()
            );
            peer.contribute(
                (
                    device,
                    decode
                        .peer
                        .as_ref()
                        .context("missing prefill peer binding")?,
                ),
                slots,
                span,
                &self.gpu.cpu_arithmetic,
                (layer, rows, ffn),
                &mut self.gpu.resident_slots,
            )?;
            self.stats[0] += 1;
            self.stats[1] += u64::from(rows);
            return Ok(());
        }
        self.plan.update(
            &self.counts,
            &self.resident,
            rows,
            self.routed_wave_rows.min(rows),
            &SpanRates {
                service: &self.service,
                h2d_bytes_per_second: self.h2d_bytes_per_second,
                cpu_row_limit: self.cpu_ceiling,
            },
        )?;
        self.plan.pack_waves(&self.counts, host_ids)?;
        let plan = &self.plan;
        for &expert in plan.cpu() {
            ensure!(
                self.counts[expert as usize] <= self.cpu_ceiling,
                "prefill CPU expert layer={layer} expert={expert} rows={} exceed setup ceiling={}",
                self.counts[expert as usize],
                self.cpu_ceiling
            );
        }
        self.gpu.read_ahead.begin_layer(slots, layer, plan)?;
        self.cpu.prepare(
            &self.gpu,
            span,
            slots,
            layer,
            (plan, &self.counts),
            decode.physical_half,
        )?;
        self.gpu
            .prepare_tables(&device.stream, slots, layer, plan)?;
        if !self.cpu.experts.is_empty() {
            slots.transfers.ready_weights(&self.cpu.experts)?;
        }
        let cpu_rows = self.cpu.rows.len();
        let cpu_choices = self.cpu.choices.len();
        let cpu_hidden = &self.cpu.x.as_slice()?[..cpu_rows * self.geometry.hidden as usize];
        let (gpu_result, host_result, disk_started) = {
            let pending = if self.cpu.assignments.is_empty() {
                None
            } else {
                Some(
                    decode.pool.submit(Job {
                        form: crate::cpu::expert_ffn::Form::Lane16,
                        arena: slots
                            .transfers
                            .host
                            .as_ref()
                            .context("prefill CPU cohort has no host arena")?
                            .clone(),
                        hidden: cpu_hidden,
                        rows: cpu_rows,
                        experts: &self.cpu.experts,
                        assignments: &self.cpu.assignments,
                        out: &mut self.cpu.out.as_mut_slice()?
                            [..cpu_choices * self.geometry.hidden as usize],
                    })?,
                )
            };
            let disk_start = if self.cpu.disk.is_empty() {
                Ok(())
            } else {
                match slots.disk_cpu.as_mut() {
                    Some(pool) => pool.start(crate::experts::disk::Job {
                        layer,
                        hidden: cpu_hidden,
                        rows: cpu_rows,
                        routes: &self.cpu.disk,
                        form: crate::cpu::expert_ffn::Form::Lane16,
                    }),
                    None => Err(anyhow::anyhow!("prefill disk CPU routes have no workers")),
                }
            };
            let disk_started = !self.cpu.disk.is_empty() && disk_start.is_ok();
            let gpu_result = disk_start.and_then(|()| {
                self.gpu.contribute(
                    device,
                    slots,
                    span,
                    &mut decode.prefill,
                    (layer, plan, ffn, &mut self.leases),
                    next.then_some((layer + 1, &self.forecast_plan)),
                )
            });
            let host_result = match pending {
                Some(job) => decode.pool.finish(job),
                None => Ok(()),
            };
            (gpu_result, host_result, disk_started)
        };
        let disk_result = if !disk_started {
            Ok(())
        } else {
            slots
                .disk_cpu
                .as_mut()
                .context("prefill disk completion has no workers")?
                .finish(self.cpu.out.as_mut_slice()?)
        };
        gpu_result?;
        host_result?;
        disk_result?;
        Cpu::encode_output(
            &mut self.cpu.out.as_mut_slice()?[..cpu_choices * self.geometry.hidden as usize],
            decode.physical_half,
        )?;
        self.cpu
            .upload(&self.gpu.mailbox, stream, span, &mut slots.events)?;
        // SAFETY: the complete routed union contains exactly rows*top_k u32 words.
        unsafe {
            copy::memset_words(
                span.base + span.layout.active.start as u64,
                1,
                choices,
                stream.as_ref(),
            )?;
        }
        self.stats[0] += 1;
        self.stats[1] += u64::from(rows);
        self.stats[2] += plan.streamed_bytes();
        self.stats[3] += cpu_choices as u64;
        Ok(())
    }

    fn lookahead(&mut self, slots: &Slots, layer: u32, rows: u32) -> Result<bool> {
        if layer + 1 == self.geometry.layers || layer + 1 >= self.capacity.gpu0_layers {
            return Ok(false);
        }
        let expected =
            u64::from(rows) * u64::from(self.geometry.top_k) / u64::from(self.geometry.experts);
        let copy_seconds = self.capacity.slot_bytes() as f64 / self.h2d_bytes_per_second;
        if expected <= u64::from(self.service.max_rows())
            || copy_seconds
                >= self
                    .service
                    .rows_time(self.service.max_rows(), 1, self.workers)?
        {
            return Ok(false);
        }
        for (expert, resident) in self.forecast_resident.iter_mut().enumerate() {
            *resident = slots.policy.ledger().tier(layer + 1, expert as u32)? == Tier::Gpu;
        }
        self.forecast_counts.fill(u32::try_from(expected)?);
        self.forecast_plan.update(
            &self.forecast_counts,
            &self.forecast_resident,
            rows,
            rows.min(self.routed_wave_rows),
            &SpanRates {
                service: &self.service,
                h2d_bytes_per_second: self.h2d_bytes_per_second,
                cpu_row_limit: self.cpu_ceiling,
            },
        )?;
        Ok(true)
    }

    fn finish_wave(
        &mut self,
        device: &Device,
        decode: &mut Decode,
        ffn: BoundFfn,
        wave: (u32, u32, u32),
        y: Tensor<bf16, 2>,
    ) -> Result<()> {
        let (layer, base, rows) = wave;
        let BoundFfn::Moe {
            ref shared,
            shared_gate,
            ..
        } = ffn
        else {
            anyhow::bail!("prefill finish received a dense FFN");
        };
        let span = self
            .span
            .as_ref()
            .context("prefill finish has no borrowed span")?;
        let fin = MoePrefillFinish {
            expert_inter: self.geometry.intermediate,
            x: span.hidden(&span.layout.normalized, base, rows)?,
            ids: span.choices(&span.layout.ids, base, rows)?,
            final_active: span.choices(&span.layout.active, base, rows)?,
            contributions: span.contributions(base, rows)?,
            done: span.choices(&span.layout.done, base, rows)?,
            experts: self.geometry.experts,
            shared_gate: shared[0],
            shared_up: shared[1],
            shared_down: shared[2],
            shared_expert_gate: shared_gate,
            y: TensorMut(y),
        };
        if layer >= self.capacity.gpu0_layers {
            decode.prefill.prefill_finish_routed(
                &device.stream,
                fin,
                span.routed(base, rows)?,
                &qwen::scratch(&self.gpu.scratch, &device.stream),
            )?;
            return Ok(());
        }
        decode.prefill.prefill_finish(
            &device.stream,
            fin,
            &qwen::scratch(&self.gpu.scratch, &device.stream),
        )?;
        Ok(())
    }

    /// The fused finish of one wave: the shared FFN, the routed sum, the
    /// shared sigmoid gate and the residual add in one launch. The residual
    /// buffer is updated in place.
    fn finish_wave_residual(
        &mut self,
        device: &Device,
        decode: &mut Decode,
        ffn: BoundFfn,
        wave: (u32, u32, u32),
        residual: Tensor<bf16, 2>,
    ) -> Result<()> {
        let (layer, base, rows) = wave;
        let BoundFfn::Moe {
            ref shared,
            shared_gate,
            ..
        } = ffn
        else {
            anyhow::bail!("prefill finish received a dense FFN");
        };
        let span = self
            .span
            .as_ref()
            .context("prefill finish has no borrowed span")?;
        let fin = MoePrefillFinish {
            expert_inter: self.geometry.intermediate,
            x: span.hidden(&span.layout.normalized, base, rows)?,
            ids: span.choices(&span.layout.ids, base, rows)?,
            final_active: span.choices(&span.layout.active, base, rows)?,
            contributions: span.contributions(base, rows)?,
            done: span.choices(&span.layout.done, base, rows)?,
            experts: self.geometry.experts,
            shared_gate: shared[0],
            shared_up: shared[1],
            shared_down: shared[2],
            shared_expert_gate: shared_gate,
            y: TensorMut(residual),
        };
        if layer >= self.capacity.gpu0_layers {
            decode.prefill.prefill_finish_routed_residual(
                &device.stream,
                fin,
                span.routed(base, rows)?,
                &qwen::scratch(&self.gpu.scratch, &device.stream),
            )?;
            return Ok(());
        }
        decode.prefill.prefill_finish_residual(
            &device.stream,
            fin,
            &qwen::scratch(&self.gpu.scratch, &device.stream),
        )?;
        Ok(())
    }
}

impl PeerPrefill {
    fn contribute(
        &mut self,
        devices: (&Device, &PeerDecode),
        slots: &mut Slots,
        span: &Span,
        cpu_arithmetic: &[bool],
        run: (u32, u32, BoundFfn),
        resident_slots: &mut Vec<u32>,
    ) -> Result<()> {
        let (device, peer) = devices;
        let (layer, rows, ffn) = run;
        let BoundFfn::Moe {
            shared,
            shared_gate,
            ..
        } = ffn
        else {
            anyhow::bail!("peer prefill contribute received a dense FFN");
        };
        let geometry = span.geometry;
        let hidden = geometry.hidden as usize;
        let top_k = geometry.top_k as usize;
        let stream = &self.device.stream;
        self.routed_event.record(&device.stream)?;
        stream.wait(&self.routed_event)?;
        self.device.ctx.bind_to_thread()?;
        self.tables.clear()?;
        for &expert in self.plan.resident() {
            let position = slots.policy.ledger().slot(layer, expert)?;
            let physical = &mut slots.physical[position as usize];
            if !physical.waited {
                let id = slots
                    .policy
                    .first_read(position)?
                    .context("peer prefill resident has no copy event")?;
                ensure!(
                    physical.copy.as_ref().is_some_and(|copy| copy.id == id),
                    "peer prefill resident slot={position} copy ownership differs"
                );
                slots.events.wait(stream, id)?;
                physical.waited = true;
            }
            self.tables.set(
                geometry.experts,
                0,
                expert,
                (
                    physical.pointer,
                    physical.pointer + slots.catalogue.layout().down_offset(),
                ),
                slots.policy.generation(layer, expert)?,
            )?;
        }
        self.tables.upload(stream, 1, geometry.experts)?;
        let src_x = span.hidden(&span.layout.normalized, 0, rows)?;
        let src_ids = span.choices::<i32>(&span.layout.ids, 0, rows)?;
        let src_weights = span.choices::<bf16>(&span.layout.weights, 0, rows)?;
        let dst_x = self.x.device_ptr(stream).0;
        let dst_ids = self.ids.device_ptr(stream).0;
        let dst_weights = self.weights.device_ptr(stream).0;
        // SAFETY: source span views on GPU 0 and destination buffers on GPU 1 stay live and ordered on stream.
        unsafe {
            copy::peer_raw(
                dst_x,
                self.device.ctx.as_ref(),
                src_x.ptr,
                device.ctx.as_ref(),
                rows as usize * hidden * 2,
                stream.as_ref(),
            )
            .context("cuMemcpyPeerAsync prefill x 0->1")?;
            copy::peer_raw(
                dst_ids,
                self.device.ctx.as_ref(),
                src_ids.ptr,
                device.ctx.as_ref(),
                rows as usize * top_k * 4,
                stream.as_ref(),
            )
            .context("cuMemcpyPeerAsync prefill ids 0->1")?;
            copy::peer_raw(
                dst_weights,
                self.device.ctx.as_ref(),
                src_weights.ptr,
                device.ctx.as_ref(),
                rows as usize * top_k * 2,
                stream.as_ref(),
            )
            .context("cuMemcpyPeerAsync prefill weights 0->1")?;
        }
        if let Some(handles) = &peer.convert_peer {
            Decode::convert_peer_words(stream, handles, dst_x, rows as usize * hidden, true)?;
        }
        let tables = self.tables.bindings(stream, 0, geometry.experts)?;
        let active_ptr = self.active.device_ptr(stream).0;
        let gen_ptr = self.generation.device_ptr(stream).0;
        let assignments = rows
            .checked_mul(geometry.top_k)
            .context("peer prefill assignment overflow")?;
        // SAFETY: validated dense assignment and expert tables cover every mask element on GPU 1.
        unsafe {
            stream
                .launch_builder(&self.mask)
                .arg(&dst_ids)
                .arg(&tables.valid.ptr)
                .arg(&tables.generation.ptr)
                .arg(&active_ptr)
                .arg(&gen_ptr)
                .arg(&(assignments as i32))
                .arg(&(geometry.experts as i32))
                .launch(super::super::super::super::ops::grid(
                    assignments.div_ceil(256) as usize,
                    256,
                ))?;
        }
        let range = 0..geometry.experts as usize;
        for &(base, wave_rows, active) in self.plan.cohort_waves(0)? {
            let done_ptr = self.done.device_ptr(stream).0;
            // SAFETY: done holds at least wave_rows*top_k u32 words on GPU 1.
            unsafe {
                copy::memset_bytes(done_ptr, 0, wave_rows as usize * top_k * 4, stream.as_ref())?;
            }
            let x_wave = view(
                &self.x,
                stream,
                base as usize * hidden,
                [wave_rows, geometry.hidden],
                [u64::from(geometry.hidden), 1],
            )?;
            let ids_wave = view(
                &self.ids,
                stream,
                base as usize * top_k,
                [wave_rows, geometry.top_k],
                [u64::from(geometry.top_k), 1],
            )?;
            let weights_wave = view(
                &self.weights,
                stream,
                base as usize * top_k,
                [wave_rows, geometry.top_k],
                [u64::from(geometry.top_k), 1],
            )?;
            let active_wave = view(
                &self.active,
                stream,
                base as usize * top_k,
                [wave_rows, geometry.top_k],
                [u64::from(geometry.top_k), 1],
            )?;
            let gen_wave = view(
                &self.generation,
                stream,
                base as usize * top_k,
                [wave_rows, geometry.top_k],
                [u64::from(geometry.top_k), 1],
            )?;
            let contrib_wave = view(
                &self.contributions,
                stream,
                0,
                [wave_rows, geometry.top_k, geometry.hidden],
                [
                    u64::from(geometry.top_k) * u64::from(geometry.hidden),
                    u64::from(geometry.hidden),
                    1,
                ],
            )?;
            let done_wave = view(
                &self.done,
                stream,
                0,
                [wave_rows, geometry.top_k],
                [u64::from(geometry.top_k), 1],
            )?;
            self.ops.prefill_contribute(
                stream,
                MoePrefillContribute {
                    mask_from_slots: false,
                    expert_inter: geometry.intermediate,
                    cpu_arithmetic,
                    fp8_slot: slots.catalogue.layout().fp8_slot(),
                    wave: Some((0, base, active)),
                    wait_copy: None,
                    reader_event: None,
                    x: x_wave,
                    ids: ids_wave,
                    weights: weights_wave,
                    active: active_wave,
                    assignment_gen: Some(gen_wave),
                    slots_gate_up: tables.gate_up,
                    slots_down: tables.down,
                    slot_valid: tables.valid,
                    slot_generation: tables.generation,
                    slots_gate_up_host: &self.tables.host_gate_up.as_slice()?[range.clone()],
                    slots_down_host: &self.tables.host_down.as_slice()?[range.clone()],
                    shared_gate: shared[0],
                    shared_up: shared[1],
                    shared_down: shared[2],
                    shared_expert_gate: shared_gate,
                    contributions: contrib_wave,
                    done: TensorMut(done_wave),
                },
                &qwen::scratch(&self.scratch, stream),
            )?;
            let routed_wave = view(
                &self.routed,
                stream,
                base as usize * hidden,
                [wave_rows, geometry.hidden],
                [u64::from(geometry.hidden), 1],
            )?;
            self.ops.combine_routed(
                stream,
                &MoeCombineRouted {
                    ids: ids_wave,
                    final_active: active_wave,
                    contributions: contrib_wave,
                    done: done_wave,
                    routed_out: TensorMut(routed_wave),
                },
            )?;
        }
        let dst_routed = span.routed(0, rows)?;
        let src_routed = self.routed.device_ptr(stream).0;
        // SAFETY: source routed buffer on GPU 1 and destination span buffer on GPU 0 stay live and ordered on stream.
        unsafe {
            copy::peer_raw(
                dst_routed.ptr,
                device.ctx.as_ref(),
                src_routed,
                self.device.ctx.as_ref(),
                rows as usize * hidden * 2,
                stream.as_ref(),
            )
            .context("cuMemcpyPeerAsync prefill routed 1->0")?;
        }
        self.join_event.record(stream)?;
        device.stream.wait(&self.join_event)?;
        device.ctx.bind_to_thread()?;
        if let Some(handles) = &peer.convert_peer {
            Decode::convert_peer_words(
                &device.stream,
                handles,
                dst_routed.ptr,
                rows as usize * hidden,
                false,
            )?;
        }
        let ticket = slots.events.record(&device.stream)?;
        resident_slots.clear();
        for &expert in self.plan.resident() {
            resident_slots.push(slots.policy.ledger().slot(layer, expert)?);
        }
        slots.policy.record_readers(resident_slots, ticket.id)?;
        for &position in resident_slots.iter() {
            slots.physical[position as usize].reader = Some(ticket.clone());
        }
        Ok(())
    }
}

fn device_copy(
    stream: &Arc<CudaStream>,
    source: Tensor<bf16, 2>,
    target: Tensor<bf16, 2>,
) -> Result<()> {
    ensure!(
        source.shape == target.shape
            && source.stride == target.stride
            && source.stride == [u64::from(source.shape[1]), 1],
        "prefill dense copy shape/stride differs: source={source:?} target={target:?}"
    );
    let bytes = source.shape[0] as usize * source.shape[1] as usize * 2;
    // SAFETY: both validated views cover the same dense extent and stay owned through this stream.
    unsafe {
        copy::dtod_raw(target.ptr, source.ptr, bytes, stream.as_ref())?;
    }
    Ok(())
}

impl Engine {
    pub(in crate::backend::cuda::engine) fn check_moe_reset(&self) -> Result<()> {
        if let Some(prefill) = &self.moe_prefill {
            ensure!(
                !prefill.failed && prefill.span.is_none(),
                "MoE prefill failed={} borrowed_rows={:?}; reload is required",
                prefill.failed,
                prefill.span.as_ref().map(|span| span.layout.rows)
            );
        }
        Ok(())
    }
    pub(in crate::backend::cuda::engine) fn prefill_moe_chunks(
        &mut self,
        ids: &[u32],
        mut trace: Option<&mut Trace>,
        keep: usize,
        after_chunk: &mut impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<u32> {
        ensure!(
            self.spec.is_none() || self.hidden_capture.is_some(),
            "MoE draft prefill requires the bound target capture"
        );
        ensure!(
            self.moe_prefill.is_some() && self.moe_slots.is_some() && self.moe.is_some(),
            "MoE prefill binding missing: executor={} slots={} CPU_pool={}",
            self.moe_prefill.is_some(),
            self.moe_slots.is_some(),
            self.moe.is_some()
        );
        if let Some(trace) = trace.as_deref_mut() {
            trace.set_device(&self.device.info.name)?;
        }
        let mut prefill = self
            .moe_prefill
            .take()
            .context("MoE layer-major prefill executor is not bound")?;
        let mut slots = self
            .moe_slots
            .take()
            .context("MoE prefill slot arena is not bound")?;
        let mut decode = self
            .moe
            .take()
            .context("MoE CPU worker pool is not bound")?;
        let mut waves = std::mem::take(&mut prefill.waves);
        let result = self.run_moe_prefill(
            &mut prefill,
            &mut slots,
            &mut decode,
            (ids, &mut waves),
            (trace, keep),
            after_chunk,
        );
        prefill.waves = waves;
        if result.is_err() {
            prefill.failed = true;
        }
        self.moe_prefill = Some(prefill);
        self.moe_slots = Some(slots);
        self.moe = Some(decode);
        if result.is_err() {
            self.poisoned = true;
        }
        let token = result?;
        self.refresh_verify_schedule()?;
        Ok(token)
    }

    fn moe_wave(&mut self, position: usize, rows: usize) -> Result<crate::backend::Step<'static>> {
        self.position = position;
        self.prepare_prefill_rows(rows)?;
        self.state.set_sequence(
            &self.device.stream,
            u32::try_from(position)?,
            u32::try_from(rows)?,
            u32::try_from(self.workspace_rows)?,
        )?;
        self.device
            .stream
            .memcpy_htod(&[i32::try_from(position)?], &mut self.work.position)?;
        Ok(crate::backend::Step {
            rows,
            input: crate::backend::Input::Ids,
            head: Head::None,
            mask: crate::backend::Mask::Causal,
        })
    }

    fn run_moe_prefill(
        &mut self,
        prefill: &mut Prefill,
        slots: &mut Slots,
        decode: &mut Decode,
        input: (&[u32], &mut [Wave]),
        tracing: (Option<&mut Trace>, usize),
        after_chunk: &mut impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<u32> {
        use crate::backend::Operator as O;
        let flint = self.model_spec.architecture == crate::model_spec::Architecture::Flint;
        let (ids, waves) = input;
        let (mut trace, keep) = tracing;
        let start = self.position;
        let end = start + ids.len();
        let trace_start = end.saturating_sub(keep);
        let all_layers = trace.as_ref().is_some_and(|trace| trace.all_layers);
        ensure!(
            self.chunk == prefill.mixer_rows && self.workspace_rows == prefill.workspace_rows,
            "prefill mixer/workspace={}/{} differ from bound engine rows={}/{}",
            prefill.mixer_rows,
            prefill.workspace_rows,
            self.chunk,
            self.workspace_rows
        );
        prefill.begin(&self.device, slots, u32::try_from(ids.len())?)?;
        let mut part = 0usize;
        for (span_index, admitted) in ids.chunks(prefill.capacity.span_rows as usize).enumerate() {
            if span_index > 0 {
                prefill.gpu.read_ahead.finish(slots)?;
            }
            let span_start = start + span_index * prefill.capacity.span_rows as usize;
            let wave_count = admitted.len().div_ceil(self.chunk);
            ensure!(
                wave_count <= waves.len(),
                "prefill wave_count={wave_count} exceed setup bound={}",
                waves.len()
            );
            let waves = &mut waves[..wave_count];
            for (base, rows, skip, selected, prefix) in waves.iter_mut() {
                *rows = self.chunk.min(admitted.len() - *base);
                *skip = trace_start.saturating_sub(span_start + *base).min(*rows);
                *selected = trace.is_some() && *skip < *rows;
                prefix.clear();
                if *selected {
                    if all_layers {
                        prefix.push_str("layer");
                    } else {
                        write!(prefix, "prefill.{part}")?;
                    }
                    part += 1;
                }
            }
            let any_selected = waves.iter().any(|wave| wave.3);
            for (base, rows, skip, selected, prefix) in waves.iter() {
                let step = self.moe_wave(span_start + base, *rows)?;
                self.device.stream.memcpy_htod(
                    &admitted[*base..base + rows],
                    &mut self.work.ids.slice_mut(..*rows),
                )?;
                let mut target = if *selected {
                    trace.as_deref_mut().map(|trace| Target {
                        trace,
                        prefix,
                        skip: *skip,
                    })
                } else {
                    None
                };
                self.run_operator(O::Embed, 0, step, &mut target)?;
                let span = prefill
                    .span
                    .as_ref()
                    .context("embedded prefill has no borrowed span")?;
                device_copy(
                    &self.device.stream,
                    qwen::matrix(
                        &self.work.x,
                        &self.device.stream,
                        0,
                        *rows,
                        self.model_spec.hidden as usize,
                    )?,
                    span.hidden(&span.layout.residual, *base as u32, *rows as u32)?,
                )?;
            }
            for layer in 0..self.model_spec.layers.len() {
                let selected_layer = trace_layer_selected(all_layers, layer, self.trace_layer);
                for (base, rows, skip, selected, prefix) in waves.iter() {
                    let step = self.moe_wave(span_start + base, *rows)?;
                    self.select_qwen_positions()?;
                    let span = prefill
                        .span
                        .as_ref()
                        .context("prefill mixer has no borrowed span")?;
                    device_copy(
                        &self.device.stream,
                        span.hidden(&span.layout.residual, *base as u32, *rows as u32)?,
                        qwen::matrix(
                            &self.work.x,
                            &self.device.stream,
                            0,
                            *rows,
                            self.model_spec.hidden as usize,
                        )?,
                    )?;
                    if flint && layer > 0 {
                        device_copy(
                            &self.device.stream,
                            span.hidden(&span.layout.normalized, *base as u32, *rows as u32)?,
                            qwen::matrix(
                                &self.work.n,
                                &self.device.stream,
                                0,
                                *rows,
                                self.model_spec.hidden as usize,
                            )?,
                        )?;
                    }
                    let mut target = if *selected && selected_layer {
                        trace.as_deref_mut().map(|trace| Target {
                            trace,
                            prefix,
                            skip: *skip,
                        })
                    } else {
                        None
                    };
                    if flint && layer > 0 {
                        let all = target
                            .as_ref()
                            .is_some_and(|target| target.trace.all_layers);
                        let name = if all {
                            format!("{layer}.debug.norm1")
                        } else {
                            "debug.norm1".to_owned()
                        };
                        trace_value(
                            &mut target,
                            &self.device.stream,
                            &name,
                            &self.work.n,
                            *rows,
                            self.model_spec.hidden as usize,
                        )?;
                    }
                    self.qwen_layer_begin(layer, step)?;
                    if !(flint && layer > 0) {
                        self.run_operator(O::Norm, layer, step, &mut target)?;
                    }
                    self.qwen_mixer(layer, step, &mut target)?;
                    self.run_operator(O::PostNorm, layer, step, &mut target)?;
                    device_copy(
                        &self.device.stream,
                        qwen::matrix(
                            &self.work.x,
                            &self.device.stream,
                            0,
                            *rows,
                            self.model_spec.hidden as usize,
                        )?,
                        span.hidden(&span.layout.residual, *base as u32, *rows as u32)?,
                    )?;
                    device_copy(
                        &self.device.stream,
                        qwen::matrix(
                            &self.work.n,
                            &self.device.stream,
                            0,
                            *rows,
                            self.model_spec.hidden as usize,
                        )?,
                        span.hidden(&span.layout.normalized, *base as u32, *rows as u32)?,
                    )?;
                }
                let dense = self.model_spec.layers[layer].ffn == crate::model_spec::FfnKind::Dense;
                let ffn = if dense {
                    None
                } else {
                    let ffn = self.moe_ffn_binding(layer)?;
                    let slot_layer = u32::try_from(self.moe_slot_layer(layer)?)?;
                    prefill.ffn(
                        &self.device,
                        slots,
                        decode,
                        slot_layer,
                        admitted.len() as u32,
                        ffn.clone(),
                    )?;
                    Some((slot_layer, ffn))
                };
                let hidden = self.model_spec.hidden as usize;
                let mut ffn_trace = if any_selected && selected_layer {
                    Vec::with_capacity(admitted.len() * hidden)
                } else {
                    Vec::new()
                };
                let mut residual_trace = if any_selected {
                    Vec::with_capacity(admitted.len() * hidden)
                } else {
                    Vec::new()
                };
                for base in (0..admitted.len()).step_by(prefill.capacity.wave_rows as usize) {
                    let rows = (prefill.capacity.wave_rows as usize).min(admitted.len() - base);
                    let (wave_base, _, mixer_skip, mixer_selected, prefix) = waves
                        .iter()
                        .find(|wave| base >= wave.0 && base < wave.0 + wave.1)
                        .context("prefill residual trace wave is missing")?;
                    let skip = mixer_skip.saturating_sub(base - wave_base).min(rows);
                    let selected = *mixer_selected && skip < rows;
                    let step = self.moe_wave(span_start + base, rows)?;
                    // The fused finish replaces the shared scale launch, the
                    // residual launch and the three finish-wave copies with
                    // one in-place launch on the residual; the traced FFN
                    // output keeps the unfused path.
                    let fused = ffn.is_some() && !flint && !(any_selected && selected_layer);
                    match &ffn {
                        Some((slot_layer, ffn)) => {
                            if fused {
                                let residual = {
                                    let span = prefill
                                        .span
                                        .as_ref()
                                        .context("prefill fused finish has no borrowed span")?;
                                    span.hidden(&span.layout.residual, base as u32, rows as u32)?
                                };
                                prefill.finish_wave_residual(
                                    &self.device,
                                    decode,
                                    ffn.clone(),
                                    (*slot_layer, base as u32, rows as u32),
                                    residual,
                                )?;
                            } else {
                                prefill.finish_wave(
                                    &self.device,
                                    decode,
                                    ffn.clone(),
                                    (*slot_layer, base as u32, rows as u32),
                                    qwen::matrix(
                                        &self.work.out,
                                        &self.device.stream,
                                        0,
                                        rows,
                                        hidden,
                                    )?,
                                )?;
                            }
                        }
                        None => {
                            let span = prefill
                                .span
                                .as_ref()
                                .context("prefill dense FFN has no borrowed span")?;
                            device_copy(
                                &self.device.stream,
                                span.hidden(&span.layout.normalized, base as u32, rows as u32)?,
                                qwen::matrix(&self.work.n, &self.device.stream, 0, rows, hidden)?,
                            )?;
                            self.run_ffn(layer, step, &mut None)?;
                        }
                    }
                    if any_selected && selected_layer {
                        ffn_trace.extend(
                            self.device
                                .stream
                                .clone_dtoh(&self.work.out.slice(..rows * hidden))?,
                        );
                    }
                    let span = prefill
                        .span
                        .as_ref()
                        .context("prefill residual join has no borrowed span")?;
                    if !fused {
                        device_copy(
                            &self.device.stream,
                            span.hidden(&span.layout.residual, base as u32, rows as u32)?,
                            qwen::matrix(&self.work.x, &self.device.stream, 0, rows, hidden)?,
                        )?;
                        device_copy(
                            &self.device.stream,
                            qwen::matrix(&self.work.out, &self.device.stream, 0, rows, hidden)?,
                            span.hidden(&span.layout.normalized, base as u32, rows as u32)?,
                        )?;
                        if flint {
                            self.run_operator(O::NextNorm, layer, step, &mut None)?;
                        } else {
                            // SAFETY: the two owned dense row windows cover rows*hidden values on this stream.
                            unsafe {
                                self.device
                                    .stream
                                    .launch_builder(&self.ops.residual)
                                    .arg(&mut self.work.x)
                                    .arg(&self.work.out)
                                    .arg(&(i32::try_from(rows * hidden)?))
                                    .launch(super::super::super::super::ops::flat(rows * hidden))?;
                            }
                        }
                    }
                    if let Some(capture) = &mut self.hidden_capture
                        && let Some(slot) = capture.layer_slots[layer]
                    {
                        let rect = copy::Rect {
                            rows,
                            width: hidden,
                            src_pitch: hidden,
                            src_col: 0,
                            dst_pitch: capture.width,
                            dst_col: slot as usize * hidden,
                        };
                        if fused {
                            copy::columns_from(
                                &self.device.stream,
                                span.hidden(&span.layout.residual, base as u32, rows as u32)?
                                    .ptr,
                                &mut capture.values.slice_mut(base * capture.width..),
                                rect,
                            )?;
                        } else {
                            copy::columns(
                                &self.device.stream,
                                &self.work.x,
                                &mut capture.values.slice_mut(base * capture.width..),
                                rect,
                            )?;
                        }
                    }
                    if !fused {
                        device_copy(
                            &self.device.stream,
                            qwen::matrix(&self.work.x, &self.device.stream, 0, rows, hidden)?,
                            span.hidden(&span.layout.residual, base as u32, rows as u32)?,
                        )?;
                        if flint {
                            device_copy(
                                &self.device.stream,
                                qwen::matrix(&self.work.n, &self.device.stream, 0, rows, hidden)?,
                                span.hidden(&span.layout.normalized, base as u32, rows as u32)?,
                            )?;
                        }
                    }
                    if any_selected {
                        if fused {
                            let mut host = vec![bf16::ZERO; rows * hidden];
                            // SAFETY: the live span covers this whole residual prefix.
                            unsafe {
                                copy::dtoh_async(
                                    &mut host,
                                    span.hidden(&span.layout.residual, base as u32, rows as u32)?
                                        .ptr,
                                    self.device.stream.as_ref(),
                                )?;
                            }
                            self.device.stream.synchronize()?;
                            residual_trace.extend(host);
                        } else {
                            residual_trace.extend(
                                self.device
                                    .stream
                                    .clone_dtoh(&self.work.x.slice(..rows * hidden))?,
                            );
                        }
                    }
                    if all_layers
                        && selected
                        && selected_layer
                        && let Some((slot_layer, _)) = &ffn
                        && let Some(trace) = trace.as_deref_mut()
                    {
                        let route_prefix = route_trace_prefix(true, prefix, layer, base);
                        let top_k = prefill.geometry.top_k as usize;
                        record_route_trace(
                            trace,
                            &route_prefix,
                            (base, rows, top_k),
                            (
                                prefill.gpu.host_ids.as_slice()?,
                                prefill.gpu.host_weights.as_slice()?,
                                &prefill.gpu.cpu_arithmetic,
                                if *slot_layer < prefill.capacity.gpu0_layers {
                                    prefill.plan.cpu()
                                } else {
                                    &[]
                                },
                            ),
                        )?;
                        let span = prefill
                            .span
                            .as_ref()
                            .context("prefill contribution trace has no borrowed span")?;
                        record_span_moe_trace(
                            trace,
                            &self.device.stream,
                            &route_prefix,
                            (base, rows, top_k),
                            (span, *slot_layer >= prefill.capacity.gpu0_layers),
                            decode.physical_half,
                        )?;
                    }
                }
                if any_selected && let Some(trace) = trace.as_deref_mut() {
                    if !all_layers
                        && selected_layer
                        && let Some((slot_layer, _)) = &ffn
                    {
                        let top_k = prefill.geometry.top_k as usize;
                        let host_ids = prefill.gpu.host_ids.as_slice()?;
                        let host_weights = prefill.gpu.host_weights.as_slice()?;
                        let span = prefill
                            .span
                            .as_ref()
                            .context("prefill contribution trace has no borrowed span")?;
                        let on_peer = *slot_layer >= prefill.capacity.gpu0_layers;
                        for (wave_base, wave_rows, mixer_skip, mixer_selected, prefix) in
                            waves.iter()
                        {
                            if !*mixer_selected {
                                continue;
                            }
                            let row_start = wave_base + mixer_skip;
                            let traced_rows = wave_rows - mixer_skip;
                            let route_prefix = route_trace_prefix(false, prefix, layer, row_start);
                            record_route_trace(
                                trace,
                                &route_prefix,
                                (row_start, traced_rows, top_k),
                                (
                                    host_ids,
                                    host_weights,
                                    &prefill.gpu.cpu_arithmetic,
                                    if on_peer { &[] } else { prefill.plan.cpu() },
                                ),
                            )?;
                            record_span_moe_trace(
                                trace,
                                &self.device.stream,
                                &route_prefix,
                                (row_start, traced_rows, top_k),
                                (span, on_peer),
                                decode.physical_half,
                            )?;
                        }
                    }
                    record_wave_hidden_trace(
                        trace,
                        waves,
                        (layer, self.trace_layer, all_layers),
                        hidden,
                        decode.physical_half,
                        selected_layer.then_some(ffn_trace.as_slice()),
                        &residual_trace,
                    )?;
                }
            }
            for (base, rows, skip, selected, prefix) in waves.iter() {
                let mut step = self.moe_wave(span_start + base, *rows)?;
                self.device.stream.memcpy_htod(
                    &admitted[*base..base + rows],
                    &mut self.work.ids.slice_mut(..*rows),
                )?;
                let span = prefill
                    .span
                    .as_ref()
                    .context("prefill head has no borrowed span")?;
                device_copy(
                    &self.device.stream,
                    span.hidden(&span.layout.residual, *base as u32, *rows as u32)?,
                    qwen::matrix(
                        &self.work.x,
                        &self.device.stream,
                        0,
                        *rows,
                        self.model_spec.hidden as usize,
                    )?,
                )?;
                if flint {
                    device_copy(
                        &self.device.stream,
                        span.hidden(&span.layout.normalized, *base as u32, *rows as u32)?,
                        qwen::matrix(
                            &self.work.n,
                            &self.device.stream,
                            0,
                            *rows,
                            self.model_spec.hidden as usize,
                        )?,
                    )?;
                }
                if span_start + base + rows == end {
                    step.head = Head::Last;
                }
                let mut target = if *selected {
                    trace.as_deref_mut().map(|trace| Target {
                        trace,
                        prefix,
                        skip: *skip,
                    })
                } else {
                    None
                };
                self.run_operator(O::Head, 0, step, &mut target)?;
                self.resident_ids_len = *rows;
                self.last_input_kind = Some(PrefixLastInputKind::PrefillChunk);
                after_chunk(self, &admitted[*base..base + rows])?;
                self.committed_prefix_ids
                    .extend_from_slice(&admitted[*base..base + rows]);
            }
            if self.spec.is_some() {
                self.inject_capture(admitted.len(), span_start, None)?;
            }
        }
        prefill.end(&self.device, slots)?;
        self.position = end;
        self.device
            .stream
            .memcpy_htod(&[i32::try_from(end)?], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[i32::try_from(end + 1)?], &mut self.work.length)?;
        if end < self.capacity {
            self.state.set_sequence(
                &self.device.stream,
                u32::try_from(end)?,
                1,
                self.workspace_rows as u32,
            )?;
        }
        let token = self.token()?;
        self.logits_cache.mark_valid();
        self.pending_token = Some(token);
        Ok(token)
    }

    pub(in crate::backend::cuda::engine) fn refresh_verify_schedule(&mut self) -> Result<()> {
        let (Some(spec), Some(prefill), Some(slots)) = (
            self.spec.as_mut(),
            self.moe_prefill.as_ref(),
            self.moe_slots.as_ref(),
        ) else {
            return Ok(());
        };
        spec.verify_schedule = prefill.derive_verify_schedule(
            &spec.draft.config,
            (&self.model_spec, spec.non_expert_decode_bytes),
            &self.device,
            slots,
        )?;
        Ok(())
    }
}

impl Cpu {
    fn decode_input(words: &mut [bf16], physical_half: bool) -> Result<()> {
        if physical_half {
            for word in words {
                let value = half::f16::from_bits(word.to_bits()).to_f32();
                ensure!(value.is_finite(), "nonfinite FP16 prefill CPU expert input");
                *word = bf16::from_f32(value);
            }
        }
        Ok(())
    }

    fn encode_output(words: &mut [bf16], physical_half: bool) -> Result<()> {
        if physical_half {
            for word in words {
                let value = word.to_f32();
                ensure!(
                    value.is_finite() && value.abs() <= 65_504.0,
                    "prefill CPU expert contribution exceeds finite FP16 range"
                );
                *word = bf16::from_bits(half::f16::from_f32(value).to_bits());
            }
        }
        Ok(())
    }

    fn prepare(
        &mut self,
        gpu: &Gpu,
        span: &Span,
        slots: &Slots,
        layer: u32,
        (plan, counts): (&SpanPlan, &[u32]),
        physical_half: bool,
    ) -> Result<()> {
        self.choices.clear();
        self.rows.clear();
        self.experts.clear();
        self.assignments.clear();
        self.disk.clear();
        if plan.cpu().is_empty() {
            return Ok(());
        }
        self.row_map.fill(u32::MAX);
        let geometry = span.geometry;
        let choices = plan.span_rows() as usize * geometry.top_k as usize;
        let ids = &gpu.host_ids.as_slice()?[..choices];
        let weights = &gpu.host_weights.as_slice()?[..choices];
        self.choice_ends.fill(u32::MAX);
        let mut assigned = 0usize;
        for &expert in plan.cpu() {
            self.choice_ends[expert as usize] = u32::try_from(assigned)?;
            assigned += counts[expert as usize] as usize;
        }
        ensure!(
            assigned <= self.done.len(),
            "prefill CPU assignments exceed bound={}",
            self.done.len()
        );
        self.choices.resize(assigned, 0);
        for (choice, &id) in ids.iter().enumerate() {
            let next = &mut self.choice_ends[id as usize];
            if *next != u32::MAX {
                self.choices[*next as usize] = u32::try_from(choice)?;
                *next += 1;
            }
        }
        for &expert in plan.cpu() {
            let compact = self.experts.len() as u32;
            let tier = slots.policy.ledger().tier(layer, expert)?;
            if tier == Tier::Host {
                let block = slots.policy.host_block(layer, expert)?;
                let range = slots
                    .transfers
                    .host
                    .as_ref()
                    .context("prefill host tier has no arena")?
                    .block_range(block)?;
                self.experts.push(ExpertWeights::from_slot(
                    Shape {
                        hidden: geometry.hidden as usize,
                        intermediate: geometry.intermediate as usize,
                    },
                    range,
                    slots.catalogue.layout(),
                )?);
            }
            ensure!(
                tier != Tier::Gpu,
                "prefill CPU expert={expert} is GPU-resident"
            );
            let end = self.choice_ends[expert as usize] as usize;
            for index in end - counts[expert as usize] as usize..end {
                let choice = self.choices[index] as usize;
                let row = choice / geometry.top_k as usize;
                if self.row_map[row] == u32::MAX {
                    let compact_row = self.rows.len();
                    ensure!(
                        (compact_row + 1) * geometry.hidden as usize <= self.x.len(),
                        "prefill CPU rows exceed input capacity={}",
                        self.x.len()
                    );
                    self.row_map[row] = compact_row as u32;
                    self.rows.push(row as u32);
                    let first = compact_row * geometry.hidden as usize;
                    let source = span.base
                        + span.layout.normalized.start as u64
                        + (row * geometry.hidden as usize * 2) as u64;
                    // SAFETY: the routed row and compact pinned destination both hold hidden BF16 values.
                    unsafe {
                        copy::dtoh_async(
                            &mut self.x.as_mut_slice()?[first..first + geometry.hidden as usize],
                            source,
                            gpu.mailbox.as_ref(),
                        )?;
                    }
                }
                if tier == Tier::Host {
                    self.assignments.push(Assignment {
                        row: self.row_map[row],
                        choice: index as u32,
                        expert: compact,
                        weight: weights[choice].to_f32(),
                    });
                } else {
                    self.disk.push(crate::experts::runtime::Route {
                        row: self.row_map[row],
                        choice: index as u32,
                        expert,
                        weight: weights[choice].to_f32(),
                    });
                }
            }
        }
        gpu.mailbox.synchronize()?;
        Self::decode_input(
            &mut self.x.as_mut_slice()?[..self.rows.len() * geometry.hidden as usize],
            physical_half,
        )
    }

    fn upload(
        &self,
        mailbox: &Arc<CudaStream>,
        compute: &Arc<CudaStream>,
        span: &Span,
        events: &mut Events,
    ) -> Result<()> {
        if self.choices.is_empty() {
            return Ok(());
        }
        let ready = events.record(compute)?;
        mailbox.wait(&ready.event)?;
        let hidden = span.geometry.hidden as usize;
        let values = self.out.as_slice()?;
        let done = self.done.as_slice()?;
        for (index, &choice) in self.choices.iter().enumerate() {
            // SAFETY: each compact CPU result owns exactly one routed contribution and completion word.
            unsafe {
                copy::htod_async(
                    span.base
                        + span.layout.contributions.start as u64
                        + u64::from(choice) * hidden as u64 * 2,
                    &values[index * hidden..(index + 1) * hidden],
                    mailbox.as_ref(),
                )?;
                copy::htod_async(
                    span.base + span.layout.done.start as u64 + u64::from(choice) * 4,
                    &done[index..index + 1],
                    mailbox.as_ref(),
                )?;
            }
        }
        let uploaded = events.record(mailbox)?;
        compute.wait(&uploaded.event)?;
        Ok(())
    }
}

impl Gpu {
    fn prepare_tables(
        &mut self,
        compute: &Arc<CudaStream>,
        slots: &mut Slots,
        layer: u32,
        plan: &SpanPlan,
    ) -> Result<()> {
        let geometry = slots.catalogue.geometry();
        self.tables.clear()?;
        for (cohort, experts) in plan.resident_cohorts().enumerate() {
            for &expert in experts {
                let position = slots.policy.ledger().slot(layer, expert)?;
                let physical = &mut slots.physical[position as usize];
                if !physical.waited {
                    let id = slots
                        .policy
                        .first_read(position)?
                        .context("prefill resident has no copy event")?;
                    ensure!(
                        physical.copy.as_ref().is_some_and(|copy| copy.id == id),
                        "prefill resident slot={position} copy ownership differs"
                    );
                    slots.events.wait(compute, id)?;
                    physical.waited = true;
                }
                self.tables.set(
                    geometry.experts,
                    cohort,
                    expert,
                    (
                        physical.pointer,
                        physical.pointer + slots.catalogue.layout().down_offset(),
                    ),
                    slots.policy.generation(layer, expert)?,
                )?;
            }
        }
        for (cohort, experts) in plan.cohorts().enumerate() {
            self.epoch = self
                .epoch
                .checked_add(1)
                .context("prefill staging epoch overflow")?;
            for (position, &expert) in experts.iter().enumerate() {
                self.tables.set(
                    geometry.experts,
                    cohort + plan.resident_cohort_count(),
                    expert,
                    slots.storage.staging(position as u32)?,
                    self.epoch,
                )?;
            }
        }
        self.tables.upload(
            compute,
            plan.resident_cohort_count() + plan.cohort_count() as usize,
            geometry.experts,
        )
    }

    fn contribute(
        &mut self,
        device: &Device,
        slots: &mut Slots,
        span: &Span,
        ops: &mut PrefillOps,
        run: (u32, &SpanPlan, BoundFfn, &mut StagingLeases),
        next: Option<(u32, &SpanPlan)>,
    ) -> Result<()> {
        let (layer, plan, ffn, leases) = run;
        let stream = &device.stream;
        if plan.staged().is_empty()
            && let Some((layer, next)) = next
        {
            self.read_ahead.predict(slots, layer, next)?;
        }
        // SAFETY: done is reset once for the whole layer before any cohort writes it.
        unsafe {
            copy::memset_bytes(
                span.base + span.layout.done.start as u64,
                0,
                plan.span_rows() as usize * span.geometry.top_k as usize * 4,
                stream.as_ref(),
            )?;
        }
        for (cohort, experts) in plan.resident_cohorts().enumerate() {
            let ticket = self.cohort(
                device,
                slots,
                span,
                ops,
                plan,
                (layer, cohort, ffn.clone(), None),
            )?;
            self.resident_slots.clear();
            for &expert in experts {
                self.resident_slots
                    .push(slots.policy.ledger().slot(layer, expert)?);
            }
            slots
                .policy
                .record_readers(&self.resident_slots, ticket.id)?;
            for &position in &self.resident_slots {
                slots.physical[position as usize].reader = Some(ticket.clone());
            }
        }
        for (cohort, experts) in plan.cohorts().enumerate() {
            leases.reset(u32::try_from(
                plan.cohort_waves(cohort + plan.resident_cohort_count())?
                    .len(),
            )?)?;
            for (position, &expert) in experts.iter().enumerate() {
                if let Some(reader) = self.staging_readers[position].take() {
                    slots.transfers.h2d.wait(&reader.event)?;
                }
                self.copy_expert(slots, layer, expert, position as u32)?;
            }
            let copied = slots.events.record(&slots.transfers.h2d)?;
            leases.load(experts, copied.id)?;
            self.staging_copy = Some(copied);
            self.read_ahead.prime(slots, layer, plan)?;
            if cohort + 1 == plan.cohort_count() as usize
                && let Some((layer, next)) = next
            {
                self.read_ahead.predict(slots, layer, next)?;
            }
            self.cohort(
                device,
                slots,
                span,
                ops,
                plan,
                (
                    layer,
                    cohort + plan.resident_cohort_count(),
                    ffn.clone(),
                    Some(leases),
                ),
            )?;
            for &id in leases.release()? {
                ensure!(
                    self.staging_readers
                        .iter()
                        .flatten()
                        .any(|reader| reader.id == id),
                    "prefill released reader={id} has no owner"
                );
            }
        }
        Ok(())
    }

    fn copy_expert(
        &mut self,
        slots: &mut Slots,
        layer: u32,
        expert: u32,
        position: u32,
    ) -> Result<()> {
        let pointer = slots.storage.staging(position)?.0;
        let bytes = usize::try_from(slots.catalogue.slot_bytes())?;
        let (source, block, stage, copied) = match slots.policy.ledger().tier(layer, expert)? {
            Tier::Host => {
                let block = slots.policy.host_block(layer, expert)?;
                let copied = slots.events.claim()?;
                let (source, stage) = slots.transfers.source_host(block)?;
                slots.transfers.arm(block, stage, &slots.transfers.h2d)?;
                (source, block, stage, copied)
            }
            Tier::Disk => {
                let ring = self.read_ahead.demand(slots, layer, expert)?;
                let disk = slots
                    .disk
                    .as_mut()
                    .context("prefill disk DMA has no reader owner")?;
                let ticket = slots.events.claim()?;
                let stream = &slots.transfers.h2d;
                disk.guarded_copy(ring, stream, ticket, |guard, ticket| {
                    super::submit_disk_copies(guard, pointer, stream)?;
                    ticket.event.record(stream)?;
                    Ok(())
                })?;
                return Ok(());
            }
            Tier::Gpu => anyhow::bail!(
                "prefill staged expert layer={layer} expert={expert} is already resident"
            ),
        };
        // SAFETY: the native expert's claimed or staged source remains live through the copy event.
        unsafe {
            copy::htod_raw(
                pointer,
                source as *const std::ffi::c_void,
                bytes,
                slots.transfers.h2d.as_ref(),
            )?;
        }
        copied.event.record(&slots.transfers.h2d)?;
        slots.transfers.copied_host(block, stage, &copied);
        Ok(())
    }

    fn cohort(
        &mut self,
        device: &Device,
        slots: &mut Slots,
        span: &Span,
        ops: &mut PrefillOps,
        plan: &SpanPlan,
        cohort: (u32, usize, BoundFfn, Option<&mut StagingLeases>),
    ) -> Result<Ticket> {
        let (layer, cohort, ffn, mut leases) = cohort;
        let staged_slots = if leases.is_some() {
            ensure!(
                cohort >= plan.resident_cohort_count(),
                "prefill resident cohort has staging leases"
            );
            plan.cohorts()
                .nth(cohort - plan.resident_cohort_count())
                .context("prefill staging cohort exceeds the layer plan")?
                .len()
        } else {
            0
        };
        let BoundFfn::Moe {
            ref shared,
            shared_gate,
            ..
        } = ffn
        else {
            anyhow::bail!("prefill contribute received a dense FFN");
        };
        let stream = &device.stream;
        let geometry = span.geometry;
        let tables = self.tables.bindings(stream, cohort, geometry.experts)?;
        let wait_copy = if leases.is_some() {
            Some(
                self.staging_copy
                    .as_ref()
                    .context("prefill staging cohort has no copy event")?
                    .event
                    .as_ref(),
            )
        } else {
            None
        };
        let range = cohort * geometry.experts as usize..(cohort + 1) * geometry.experts as usize;
        let mut last = None;
        for (wave_index, &(base, rows, active)) in plan.cohort_waves(cohort)?.iter().enumerate() {
            let ticket = slots.events.claim()?;
            ops.prefill_contribute(
                stream,
                MoePrefillContribute {
                    mask_from_slots: true,
                    expert_inter: geometry.intermediate,
                    cpu_arithmetic: &self.cpu_arithmetic,
                    fp8_slot: slots.catalogue.layout().fp8_slot(),
                    wave: Some((cohort, base, active)),
                    wait_copy: (wave_index == 0).then_some(wait_copy).flatten(),
                    reader_event: Some(&ticket.event),
                    x: span.hidden(&span.layout.normalized, base, rows)?,
                    ids: span.choices(&span.layout.ids, base, rows)?,
                    weights: span.choices::<bf16>(&span.layout.weights, base, rows)?,
                    active: span.choices(&span.layout.active, base, rows)?,
                    assignment_gen: None,
                    slots_gate_up: tables.gate_up,
                    slots_down: tables.down,
                    slot_valid: tables.valid,
                    slot_generation: tables.generation,
                    slots_gate_up_host: &self.tables.host_gate_up.as_slice()?[range.clone()],
                    slots_down_host: &self.tables.host_down.as_slice()?[range.clone()],
                    shared_gate: shared[0],
                    shared_up: shared[1],
                    shared_down: shared[2],
                    shared_expert_gate: shared_gate,
                    contributions: span.contributions(base, rows)?,
                    done: TensorMut(span.choices(&span.layout.done, base, rows)?),
                },
                &qwen::scratch(&self.scratch, stream),
            )?;
            if let Some(leases) = leases.as_mut() {
                for position in 0..staged_slots {
                    leases.record_wave(position as u32, ticket.id)?;
                    self.staging_readers[position] = Some(ticket.clone());
                }
            }
            last = Some(ticket);
            self.read_ahead.prime(slots, layer, plan)?;
        }
        last.context("prefill cohort has no row waves")
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::{
        graph_state, hybrid_spec, tier_capacity, tier_fixture, tier_service,
    };
    use super::*;
    use crate::backend::cuda::moe::reference::MoeFixture;
    use crate::cpu::expert_ffn::{
        Contribution, Fp8Contribution, Isa, Scratch, contribution, fp8_contribution,
    };

    #[test]
    fn prefill_cpu_experts_exchange_physical_words() -> Result<()> {
        let raw = [0xdead, 0x3c00, 0xb800, 0x8000, 0xbeef];
        let mut words = raw.map(bf16::from_bits);
        assert_eq!(trace_hidden_words(&words[1..4], true), [1.0, -0.5, -0.0]);
        let mut trace = Trace::default();
        record_wave_hidden_trace(
            &mut trace,
            &[(0, 1, 0, true, "cpu".to_owned())],
            (0, 0, false),
            3,
            true,
            Some(&words[1..4]),
            &words[1..4],
        )?;
        assert_eq!(trace.values("cpu.ffn")?, [1.0, -0.5, -0.0]);
        assert_eq!(trace.values("cpu.layer.0")?, [1.0, -0.5, -0.0]);
        Cpu::decode_input(&mut words[1..4], true)?;
        assert_eq!(
            words.map(bf16::to_bits),
            [0xdead, 0x3f80, 0xbf00, 0x8000, 0xbeef]
        );
        assert_eq!(trace_hidden_words(&words[1..4], false), [1.0, -0.5, -0.0]);
        Cpu::encode_output(&mut words[1..4], true)?;
        assert_eq!(words.map(bf16::to_bits), raw);
        let mut native = [bf16::from_f32(65_536.0), bf16::ONE];
        let expected = native.map(bf16::to_bits);
        Cpu::decode_input(&mut native, false)?;
        Cpu::encode_output(&mut native, false)?;
        assert_eq!(native.map(bf16::to_bits), expected);
        for bits in [0x7c00, 0xfc00, 0x7e00] {
            assert!(Cpu::decode_input(&mut [bf16::from_bits(bits)], true).is_err());
        }
        for value in [65_536.0, -65_536.0, f32::INFINITY, f32::NAN] {
            assert!(Cpu::encode_output(&mut [bf16::from_f32(value)], true).is_err());
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
    fn prefill_peer_physical_words_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let stream = &device.stream;
        let module = crate::backend::cuda::cubin::module(&device.ctx, "moe_ffn")?;
        let function = module.load_function("moe_convert_peer_words")?;
        let pattern = [0x3c00, 0xc200, 0x2100, 0x3c01, 0x8000, 0x7bf0, 0x3555, 1];
        let convert = |word, to_half| {
            if to_half {
                half::f16::from_f32(bf16::from_bits(word).to_f32()).to_bits()
            } else {
                bf16::from_f32(half::f16::from_bits(word).to_f32()).to_bits()
            }
        };
        let count = 3 * 257;
        for peer_half in [true, false] {
            let handles = (function.clone(), function.clone(), peer_half);
            let mut expected = vec![0x5a5a; count + 16];
            for (i, word) in expected[8..8 + count].iter_mut().enumerate() {
                let half = pattern[(i * 3 + i / 257) % pattern.len()];
                *word = if peer_half {
                    convert(half, false)
                } else {
                    half
                };
            }
            let data = stream.clone_htod(&expected)?;
            let ptr = data.device_ptr(stream).0 + 16;
            for (to_peer, half) in [(true, peer_half), (false, !peer_half)] {
                let mut skipped = 0;
                for word in &mut expected[8..8 + count] {
                    let converted = convert(*word, half);
                    skipped += usize::from(converted != *word);
                    *word = converted;
                }
                ensure!(
                    skipped > count / 2,
                    "skipped peer conversion is indistinguishable"
                );
                Decode::convert_peer_words(stream, &handles, ptr, count, to_peer)?;
                ensure!(
                    stream.clone_dtoh(&data)? == expected,
                    "peer_half={peer_half} to_peer={to_peer} word or guard mismatch"
                );
            }
        }
        eprintln!("PREFILL_PEER_WORDS_PASS orientations=2 conversions=4 live_words=771 guards=16");
        Ok(())
    }

    #[test]
    fn route_trace_names_include_the_wave() -> Result<()> {
        let mut trace = Trace::default();
        for base in [0, 256] {
            let prefix = route_trace_prefix(true, "layer", 13, base);
            assert_eq!(prefix, format!("layer.13.wave.{base}"));
            trace.add(format!("{prefix}.moe.ids"), vec![1, 6], vec![1.0; 6])?;
        }
        assert_eq!(route_trace_prefix(false, "prefill.2", 13, 256), "prefill.2");
        let top_k = 6;
        let choices: Vec<i32> = (0..2 * top_k)
            .map(|index| {
                if index < top_k {
                    10 + index as i32
                } else {
                    20 + index as i32
                }
            })
            .collect();
        let first = route_trace_choices(&choices, 0, 1, top_k)?;
        let second = route_trace_choices(&choices, 1, 1, top_k)?;
        assert_eq!(first, &(10..16).collect::<Vec<_>>());
        assert_eq!(second, &(26..32).collect::<Vec<_>>());
        assert_ne!(first, second);
        assert!(route_trace_choices(&choices, 2, 1, top_k).is_err());
        Ok(())
    }

    #[test]
    fn non_all_layer_trace_records_only_the_selected_layer() -> Result<()> {
        let mut trace = Trace::default();
        let names = [
            "debug.norm1",
            "moe.ids",
            "moe.weights",
            "moe.cpu",
            "moe.contributions",
            "ffn",
        ];
        for layer in [13, 14] {
            if trace_layer_selected(false, layer, 13) {
                let prefix = route_trace_prefix(false, "prefill.2", layer, 256);
                for name in names {
                    trace.add(format!("{prefix}.{name}"), vec![1, 6], vec![1.0; 6])?;
                }
            }
        }
        for name in names {
            let tensor = format!("prefill.2.{name}");
            assert_eq!(trace.shape(&tensor)?, &[1, 6]);
            assert_eq!(trace.values(&tensor)?, vec![1.0; 6]);
        }
        let duplicate = route_trace_prefix(false, "prefill.2", 14, 256);
        for name in names {
            assert!(
                trace
                    .add(format!("{duplicate}.{name}"), vec![1, 6], vec![1.0; 6])
                    .is_err(),
                "non-all-layer trace wrote unselected layer {name}"
            );
        }
        Ok(())
    }

    #[test]
    fn multi_wave_span_trace_concatenates_rows_without_duplicates() -> Result<()> {
        let hidden = 4usize;
        let top_k = 2usize;
        let cpu_arithmetic = [false, true, false, true];
        let mut all_trace = Trace::all_layers();
        let all_waves = vec![(0usize, 17usize, 0usize, true, "layer".to_owned())];
        let host_ids: Vec<i32> = (0..17 * top_k).map(|i| (i % 4) as i32).collect();
        let host_weights: Vec<bf16> = (0..17 * top_k)
            .map(|i| bf16::from_f32((i + 1) as f32 * 0.125))
            .collect();
        let ffn_all: Vec<bf16> = (0..17 * hidden)
            .map(|i| bf16::from_f32(100.0 + i as f32))
            .collect();
        let residual_all: Vec<bf16> = (0..17 * hidden)
            .map(|i| bf16::from_f32(200.0 + i as f32))
            .collect();
        for (base, rows) in [(0usize, 16usize), (16usize, 1usize)] {
            let route_prefix = route_trace_prefix(true, "layer", 0, base);
            record_route_trace(
                &mut all_trace,
                &route_prefix,
                (base, rows, top_k),
                (&host_ids, &host_weights, &cpu_arithmetic, &[2]),
            )?;
            assert_eq!(
                all_trace.values(&format!("{route_prefix}.moe.cpu_selected"))?,
                host_ids[base * top_k..(base + rows) * top_k]
                    .iter()
                    .map(|id| u8::from(*id == 2) as f32)
                    .collect::<Vec<_>>()
            );
        }
        record_wave_hidden_trace(
            &mut all_trace,
            &all_waves,
            (0, 0, true),
            hidden,
            false,
            Some(&ffn_all),
            &residual_all,
        )?;
        assert_eq!(all_trace.shape("layer.0.wave.0.moe.ids")?, &[16, top_k]);
        assert_eq!(all_trace.shape("layer.0.wave.16.moe.ids")?, &[1, top_k]);
        assert_eq!(all_trace.shape("layer.0.ffn")?, &[1, 17, hidden]);
        assert_eq!(all_trace.shape("layer.0")?, &[1, 17, hidden]);
        assert_eq!(
            all_trace.values("layer.0.ffn")?,
            ffn_all
                .iter()
                .copied()
                .map(bf16::to_f32)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            all_trace.values("layer.0")?,
            residual_all
                .iter()
                .copied()
                .map(bf16::to_f32)
                .collect::<Vec<_>>()
        );

        let mut tail_trace = Trace::default();
        let tail_waves = vec![(0usize, 32usize, 12usize, true, "prefill.0".to_owned())];
        let tail_ids: Vec<i32> = (0..32 * top_k).map(|i| (i % 4) as i32).collect();
        let tail_weights: Vec<bf16> = (0..32 * top_k)
            .map(|i| bf16::from_f32((i + 1) as f32 * 0.25))
            .collect();
        let ffn_tail: Vec<bf16> = (0..32 * hidden)
            .map(|i| bf16::from_f32(300.0 + i as f32))
            .collect();
        let residual_l0: Vec<bf16> = (0..32 * hidden)
            .map(|i| bf16::from_f32(400.0 + i as f32))
            .collect();
        let residual_l3: Vec<bf16> = (0..32 * hidden)
            .map(|i| bf16::from_f32(500.0 + i as f32))
            .collect();
        record_route_trace(
            &mut tail_trace,
            &route_trace_prefix(false, "prefill.0", 0, 12),
            (12, 20, top_k),
            (&tail_ids, &tail_weights, &cpu_arithmetic, &[2]),
        )?;
        record_wave_hidden_trace(
            &mut tail_trace,
            &tail_waves,
            (0, 0, false),
            hidden,
            false,
            Some(&ffn_tail),
            &residual_l0,
        )?;
        record_wave_hidden_trace(
            &mut tail_trace,
            &tail_waves,
            (3, 0, false),
            hidden,
            false,
            None,
            &residual_l3,
        )?;
        assert_eq!(tail_trace.shape("prefill.0.moe.ids")?, &[20, top_k]);
        assert_eq!(tail_trace.shape("prefill.0.ffn")?, &[1, 20, hidden]);
        assert_eq!(tail_trace.shape("prefill.0.layer.0")?, &[1, 20, hidden]);
        assert_eq!(tail_trace.shape("prefill.0.layer.3")?, &[1, 20, hidden]);
        assert_eq!(
            tail_trace.values("prefill.0.layer.3")?,
            residual_l3[12 * hidden..32 * hidden]
                .iter()
                .copied()
                .map(bf16::to_f32)
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    fn reserves(geometry: ExpertGeometry) -> Reserves {
        Reserves {
            device_fixed_bytes: 0,
            host_fixed_bytes: 0,
            residual_row_bytes: u64::from(geometry.hidden) * 2,
            normalized_row_bytes: u64::from(geometry.hidden) * 2,
            contribution_row_bytes: u64::from(geometry.top_k) * u64::from(geometry.hidden) * 2,
            done_row_bytes: u64::from(geometry.top_k) * 4,
            route_row_bytes: u64::from(geometry.top_k) * 10,
            prefill_staging_slots: 2,
            disk_ring_slots: 2,
        }
    }

    #[test]
    #[ignore = "requires CUDA, FF_MODEL and FF_MINICPM_REFERENCE_DIR"]
    fn published_expert_contributions_match_across_tiers_gpu() -> Result<()> {
        use crate::backend::cuda::moe::testing;
        use crate::cpu::expert_ffn::Job;
        let directory = PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let fixtures = PathBuf::from(
            std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("reference directory missing")?,
        );
        let model = crate::model_spec::ModelSpec::read(&directory)?;
        let geometry = ExpertGeometry::from_model(&model)?;
        ensure!(
            model.expert_format == Some(crate::model_spec::ExpertFormat::Bf16)
                && geometry.hidden == 2048
                && geometry.intermediate == 512
                && geometry.experts == 256,
            "published BF16 expert identity geometry required: {geometry:?}"
        );
        let checkpoint = crate::checkpoint::MappedCheckpoint::open(&directory)?;
        let catalogue = Arc::new(ExpertCatalogue::from_manifest(
            &checkpoint.manifest(&model, crate::checkpoint::LoadPolicy::TextOnly)?,
            geometry,
            crate::model_spec::ExpertFormat::Bf16,
        )?);
        drop(checkpoint);
        let expert = 160u32;
        let reader = DiskReader::open(&catalogue, &directory, 1)?;
        let slot = reader.read_expert(0, expert, &catalogue, catalogue.slot_bytes())?;
        let native = reader.values(slot)?.values().to_vec();
        let hidden = geometry.hidden as usize;
        let intermediate = geometry.intermediate as usize;
        let cut = usize::try_from(catalogue.layout().down_offset() / 2)?;
        let host = HostBlocks::new(1, native.len())?;
        host.claim(0)?.slice()?.copy_from_slice(&native);
        let weights = [ExpertWeights {
            gate_up: 0..cut,
            gate_up_stride: hidden,
            down: cut..native.len(),
            down_stride: intermediate,
        }];
        let bytes = std::fs::read(fixtures.join("text_32_layer00_moe.safetensors"))?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        let read = |tensors: &safetensors::SafeTensors<'_>,
                    name: &str,
                    shape: &[usize]|
         -> Result<Vec<bf16>> {
            let tensor = tensors.tensor(name)?;
            ensure!(
                tensor.dtype() == safetensors::Dtype::BF16 && tensor.shape() == shape,
                "expert identity fixture {name} dtype={:?} shape={:?}",
                tensor.dtype(),
                tensor.shape()
            );
            Ok(tensor
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|value| bf16::from_bits(u16::from_le_bytes(*value)))
                .collect())
        };
        let input = read(&tensors, "layer_00_moe_in_norm", &[32, hidden])?;
        let routing = read(
            &tensors,
            "layer_00_router_topk_weights",
            &[32, geometry.top_k as usize],
        )?;
        let reference_bytes = std::fs::read(fixtures.join("expert-tier-reference.safetensors"))?;
        let reference = safetensors::SafeTensors::deserialize(&reference_bytes)?;
        ensure!(
            read(&reference, "input", &[32, hidden])? == input
                && read(&reference, "routing", &[32, geometry.top_k as usize])? == routing,
            "expert tier reference input differs from T0"
        );
        let reference_bound = |a: &[bf16], b: &[bf16]| -> Result<f32> {
            let (delta, _) = crate::verify::max_abs_rmse("moe.expert_tier.bound", a, b)?;
            let twice = delta + delta;
            let twice_f = twice as f32;
            let rounded = bf16::from_f32(twice_f);
            Ok(bf16::from_bits(rounded.to_bits() + u16::from(rounded.to_f32() < twice_f)).to_f32())
        };
        let device = Device::new(0)?;
        let stream = &device.stream;
        let count = usize::from(u16::MAX) + 1;
        let domain: Vec<_> = (0..=u16::MAX)
            .map(bf16::from_bits)
            .chain(std::iter::repeat_n(bf16::ONE, count))
            .collect();
        let domain_device = stream.clone_htod(&domain)?;
        let silu_device = stream.alloc_zeros::<bf16>(count)?;
        let silu =
            crate::backend::cuda::cubin::module(&device.ctx, "act")?.load_function("silu_mul")?;
        let domain_ptr = domain_device.device_ptr(stream).0;
        let silu_ptr = silu_device.device_ptr(stream).0;
        let silu_cfg = crate::backend::cuda::ops::silu_mul_grid(1, count, domain_ptr, silu_ptr)?;
        // SAFETY: the dense [1, 131072] input and [1, 65536] output cover the BF16 domain.
        unsafe {
            stream
                .launch_builder(&silu)
                .arg(&domain_ptr)
                .arg(&silu_ptr)
                .arg(&1i32)
                .arg(&(count as i32))
                .arg(&0i32)
                .launch(silu_cfg)?;
        }
        let silu_map = stream.clone_dtoh(&silu_device)?;
        let silu_mismatches = silu_map
            .iter()
            .enumerate()
            .filter(|(bits, actual)| {
                let value = bf16::from_bits(*bits as u16).to_f32();
                let silu = value * (1.0 / (1.0 + (-value).exp()));
                value.is_finite()
                    && actual.to_bits() != bf16::from_f32(f32::from(bf16::from_f32(silu))).to_bits()
            })
            .count();
        ensure!(
            silu_mismatches == 0,
            "BF16 SiLU CPU/GPU map mismatches={silu_mismatches}"
        );
        println!("PASS expert_tier_silu_map finite_inputs=65280 bit_mismatches=0");
        let mut defects = 0;
        let gate = bf16::from_bits(0x3f49);
        let up = bf16::from_bits(0x3e5f);
        let mut joint = [bf16::ZERO; 16];
        joint[0] = gate;
        joint[8] = up;
        let joint_device = stream.clone_htod(&joint)?;
        let joint_output = stream.alloc_zeros::<bf16>(8)?;
        let joint_ptr = joint_device.device_ptr(stream).0;
        let joint_out_ptr = joint_output.device_ptr(stream).0;
        // SAFETY: the dense [1,16] input and disjoint [1,8] output cover one vector.
        unsafe {
            stream
                .launch_builder(&silu)
                .arg(&joint_ptr)
                .arg(&joint_out_ptr)
                .arg(&1i32)
                .arg(&8i32)
                .arg(&1i32)
                .launch(crate::backend::cuda::ops::silu_mul_grid(
                    1,
                    8,
                    joint_ptr,
                    joint_out_ptr,
                )?)?;
        }
        let actual = stream.clone_dtoh(&joint_output)?[0];
        let reciprocal =
            bf16::from_f32((gate.to_f32() * (1.0 / (1.0 + (-gate.to_f32()).exp()))) * up.to_f32());
        ensure!(
            reciprocal.to_bits() == 0x3df0,
            "Once control is not discriminating"
        );
        for form in [
            crate::cpu::expert_ffn::Form::Lane8,
            crate::cpu::expert_ffn::Form::Lane16,
        ] {
            let cpu = crate::cpu::expert_ffn::silu_mul(
                gate,
                up,
                crate::model_spec::SwigluRounding::Once,
                0.0,
                form,
            )?;
            let pass = actual.to_bits() == 0x3df1 && cpu.to_bits() == actual.to_bits();
            defects += usize::from(!pass);
            println!(
                "{} expert_tier_once_control form={form:?} gate=3f49 up=3e5f expected=3df1 gpu={:04x} cpu={:04x} reciprocal={:04x}",
                if pass { "PASS" } else { "DEFECT" },
                actual.to_bits(),
                cpu.to_bits(),
                reciprocal.to_bits()
            );
        }
        let native_device = stream.clone_htod(&native)?;
        let gate_up_pointer = native_device.device_ptr(stream).0;
        let down_pointer = gate_up_pointer + (cut * 2) as u64;
        let mut host_gate_up = vec![0u64; geometry.experts as usize];
        let mut host_down = host_gate_up.clone();
        let mut valid = vec![0u32; geometry.experts as usize];
        host_gate_up[expert as usize] = gate_up_pointer;
        host_down[expert as usize] = down_pointer;
        valid[expert as usize] = 1;
        let tables = testing::SlotTable {
            gate_up: stream.clone_htod(&host_gate_up)?,
            down: stream.clone_htod(&host_down)?,
            valid: stream.clone_htod(&valid)?,
            generation: stream
                .clone_htod(&valid.iter().copied().map(u64::from).collect::<Vec<_>>())?,
        };
        for (rounding, routed_weight) in [
            (
                crate::model_spec::SwigluRounding::Twice,
                crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            ),
            (
                crate::model_spec::SwigluRounding::Once,
                crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
            ),
        ] {
            println!(
                "expert_tier_boundaries rounding={rounding:?} routed_weight={routed_weight:?}"
            );
            let pool = ExpertPool::new_with_boundaries(
                2,
                Shape::new(hidden, intermediate)?,
                32,
                32,
                None,
                crate::cpu::expert_ffn::ExpertBoundaries {
                    swiglu_rounding: rounding,
                    swiglu_limit: 0.0,
                    routed_weight,
                },
                crate::experts::plan::ParticipantTable::uniform(32, 32, 2)?,
            )?;
            let mut disk = DiskExperts::new_with_swiglu_rounding(
                catalogue.clone(),
                &directory,
                1,
                32,
                rounding,
                routed_weight,
                0.0,
            )?;
            let mut ops = PrefillOps::new_with_boundaries(
                &device.ctx,
                stream,
                crate::model_spec::ExpertFormat::Bf16,
                rounding,
                routed_weight,
            )?;
            for (rows, weighted) in [
                (1usize, false),
                (32, false),
                (32, true),
                (LANE16_ROWS as usize, true),
                (LANE16_ROWS as usize + 1, true),
            ] {
                let x = &input[..rows * hidden];
                let routing: Vec<_> = (0..rows)
                    .map(|row| {
                        if weighted {
                            routing[row * geometry.top_k as usize]
                        } else {
                            bf16::ONE
                        }
                    })
                    .collect();
                ensure!(
                    routing
                        .iter()
                        .all(|value| value.is_finite() && *value > bf16::ZERO)
                        && (!weighted || routing.iter().all(|value| *value != bf16::ONE)),
                    "expert identity routing weights invalid"
                );
                let assignments: Vec<_> = routing
                    .iter()
                    .enumerate()
                    .map(|(row, &weight)| Assignment {
                        row: row as u32,
                        choice: row as u32,
                        expert: 0,
                        weight: weight.to_f32(),
                    })
                    .collect();
                let routes: Vec<_> = assignments
                    .iter()
                    .map(|item| crate::experts::runtime::Route {
                        row: item.row,
                        choice: item.choice,
                        expert,
                        weight: item.weight,
                    })
                    .collect();
                let x_device = stream.clone_htod(x)?;
                let ids = stream.clone_htod(&vec![expert as i32; rows])?;
                let routing_device = stream.clone_htod(&routing)?;
                let active = stream.clone_htod(&vec![1u32; rows])?;
                let generation = stream.clone_htod(&vec![1u64; rows])?;
                let layout = crate::backend::cuda::moe::prefill::prefill_layout_mixed(
                    rows,
                    rows,
                    1,
                    geometry.experts as usize,
                    hidden,
                    (intermediate, intermediate),
                    (None, routed_weight),
                )?;
                let scratch = stream.alloc_zeros::<u8>(usize::try_from(
                    crate::backend::cuda::moe::prefill::prefill_scratch_bytes_mixed_with_boundary(
                        rows,
                        rows,
                        1,
                        geometry.experts as usize,
                        hidden,
                        (intermediate, intermediate),
                        (None, routed_weight),
                    )?,
                )?)?;
                let boundary = rows == LANE16_ROWS as usize || rows == LANE16_ROWS as usize + 1;
                let mut arithmetic = vec![true; geometry.experts as usize];
                if boundary {
                    let mut counts = vec![0; geometry.experts as usize];
                    counts[expert as usize] = rows as u32;
                    arithmetic_mask(&counts, &mut arithmetic)?;
                    ensure!(
                        arithmetic[expert as usize] == (rows <= LANE16_ROWS as usize),
                        "expert arithmetic boundary rows={rows}"
                    );
                }
                let inspect_stages =
                    !weighted && !boundary && rounding == crate::model_spec::SwigluRounding::Twice;
                ops.gate_up_snapshot = inspect_stages
                    .then(|| stream.alloc_zeros::<u8>(rows * intermediate * 4))
                    .transpose()?;
                let run_gpu = |tables: &testing::SlotTable,
                               host_gate_up: &[u64],
                               host_down: &[u64]|
                 -> Result<Vec<bf16>> {
                    let contributions = stream.alloc_zeros::<bf16>(rows * hidden)?;
                    let done = stream.alloc_zeros::<u32>(rows)?;
                    {
                        let _range = crate::backend::cuda::profile::Range::new(
                            cfg!(feature = "cuda"),
                            c"expert_tier_grouped",
                        );
                        ops.prefill_contribute(
                            stream,
                            MoePrefillContribute {
                                mask_from_slots: false,
                                expert_inter: geometry.intermediate,
                                cpu_arithmetic: &arithmetic,
                                fp8_slot: None,
                                wave: None,
                                wait_copy: None,
                                reader_event: None,
                                x: qwen::matrix(&x_device, stream, 0, rows, hidden)?,
                                ids: testing::dense(&ids, stream, rows as u32, 1)?,
                                weights: testing::dense(&routing_device, stream, rows as u32, 1)?,
                                active: testing::dense(&active, stream, rows as u32, 1)?,
                                assignment_gen: Some(testing::dense(
                                    &generation,
                                    stream,
                                    rows as u32,
                                    1,
                                )?),
                                slots_gate_up: testing::view(
                                    &tables.gate_up,
                                    stream,
                                    [geometry.experts],
                                    [1],
                                )?,
                                slots_down: testing::view(
                                    &tables.down,
                                    stream,
                                    [geometry.experts],
                                    [1],
                                )?,
                                slot_valid: testing::view(
                                    &tables.valid,
                                    stream,
                                    [geometry.experts],
                                    [1],
                                )?,
                                slot_generation: testing::view(
                                    &tables.generation,
                                    stream,
                                    [geometry.experts],
                                    [1],
                                )?,
                                slots_gate_up_host: host_gate_up,
                                slots_down_host: host_down,
                                shared_gate: qwen::matrix(
                                    &native_device,
                                    stream,
                                    0,
                                    intermediate,
                                    hidden,
                                )?,
                                shared_up: qwen::matrix(
                                    &native_device,
                                    stream,
                                    intermediate * hidden,
                                    intermediate,
                                    hidden,
                                )?,
                                shared_down: qwen::matrix(
                                    &native_device,
                                    stream,
                                    cut,
                                    hidden,
                                    intermediate,
                                )?,
                                shared_expert_gate: Some(testing::view(
                                    &x_device,
                                    stream,
                                    [geometry.hidden],
                                    [1],
                                )?),
                                contributions: testing::view(
                                    &contributions,
                                    stream,
                                    [rows as u32, 1, geometry.hidden],
                                    [geometry.hidden as u64, geometry.hidden as u64, 1],
                                )?,
                                done: testing::mut_view(&done, stream, [rows as u32, 1], [1, 1])?,
                            },
                            &qwen::scratch(&scratch, stream),
                        )?;
                        stream.synchronize()?;
                    }
                    ensure!(
                        stream.clone_dtoh(&done)?.iter().all(|&value| value == 1),
                        "grouped expert did not complete every assignment"
                    );
                    let output = stream.clone_dtoh(&contributions)?;
                    Ok(output)
                };
                let gpu = run_gpu(&tables, &host_gate_up, &host_down)?;
                let mut cpu = vec![bf16::ZERO; rows * hidden];
                let pending = pool.submit(Job {
                    form: crate::cpu::expert_ffn::Form::Lane16,
                    arena: host.clone(),
                    hidden: x,
                    rows,
                    experts: &weights,
                    assignments: &assignments,
                    out: &mut cpu,
                })?;
                pool.finish(pending)?;
                let mut from_disk = vec![bf16::ZERO; rows * hidden];
                disk.start(crate::experts::disk::Job {
                    layer: 0,
                    hidden: x,
                    rows,
                    routes: &routes,
                    form: crate::cpu::expert_ffn::Form::Lane16,
                })?;
                disk.finish(&mut from_disk)?;
                if boundary || rounding == crate::model_spec::SwigluRounding::Once {
                    let staged = stream.clone_htod(&native)?;
                    let mut staged_gate_up = host_gate_up.clone();
                    let mut staged_down = host_down.clone();
                    staged_gate_up[expert as usize] = staged.device_ptr(stream).0;
                    staged_down[expert as usize] = staged.device_ptr(stream).0 + (cut * 2) as u64;
                    let staged_tables = testing::SlotTable {
                        gate_up: stream.clone_htod(&staged_gate_up)?,
                        down: stream.clone_htod(&staged_down)?,
                        valid: stream.clone_htod(&valid)?,
                        generation: stream.clone_htod(
                            &valid.iter().copied().map(u64::from).collect::<Vec<_>>(),
                        )?,
                    };
                    let streamed = run_gpu(&staged_tables, &staged_gate_up, &staged_down)?;
                    let mut comparisons = vec![
                        ("gpu_resident_streamed", &gpu, &streamed),
                        ("cpu_pool_disk", &cpu, &from_disk),
                    ];
                    if arithmetic[expert as usize] {
                        comparisons
                            .extend([("gpu_cpu_pool", &gpu, &cpu), ("gpu_disk", &gpu, &from_disk)]);
                    }
                    for (name, a, b) in comparisons {
                        ensure!(
                            a.iter().chain(b).all(|value| value.is_finite()),
                            "nonfinite expert boundary contribution {name}"
                        );
                        let mismatches = a
                            .iter()
                            .zip(b)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        defects += usize::from(mismatches != 0);
                        println!(
                            "{} expert_arithmetic_boundary rows={rows} lane16={} rounding={rounding:?} routed_weight={routed_weight:?} comparison={name} weighted={weighted} bit_mismatches={mismatches} cpu_reference_only={}",
                            if mismatches == 0 { "PASS" } else { "DEFECT" },
                            arithmetic[expert as usize],
                            !arithmetic[expert as usize]
                        );
                    }
                    continue;
                }
                if inspect_stages {
                    let gate_up = stream.clone_dtoh(
                        ops.gate_up_snapshot
                            .as_ref()
                            .context("missing gate/up snapshot")?,
                    )?;
                    let packed = stream.clone_dtoh(&scratch)?;
                    let mut cpu_stages: [Vec<bf16>; 4] = std::array::from_fn(|_| Vec::new());
                    let mut gpu_stages: [Vec<bf16>; 4] = std::array::from_fn(|_| Vec::new());
                    let shape = Shape::new(hidden, intermediate)?;
                    let mut cpu_scratch = Scratch::new(&shape);
                    let mut cpu_row = vec![bf16::ZERO; hidden];
                    let mut seen = vec![false; rows];
                    let gpu_values =
                        |bytes: &[u8], offset: u64, count: usize| -> Result<Vec<bf16>> {
                            let offset = usize::try_from(offset)?;
                            Ok(bytes
                                .get(offset..offset + count * 2)
                                .context("expert GPU stage exceeds captured extent")?
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|value| bf16::from_bits(u16::from_le_bytes(*value)))
                                .collect())
                        };
                    for row in 0..rows {
                        contribution(
                            Isa::detect(),
                            Contribution {
                                form: crate::cpu::expert_ffn::Form::Lane16,
                                shape: &shape,
                                arena: &native,
                                weights: &weights[0],
                                hidden: &x[row * hidden..(row + 1) * hidden],
                                routing: 1.0,

                                rounding: crate::model_spec::SwigluRounding::Twice,
                                limit: 0.0,
                                routed_weight:
                                    crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                            },
                            &mut cpu_row,
                            &mut cpu_scratch,
                        )?;
                        let pool_mismatches = cpu_row
                            .iter()
                            .zip(&cpu[row * hidden..(row + 1) * hidden])
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        defects += usize::from(pool_mismatches != 0);
                        println!(
                            "expert_tier_cpu_stage_binding rows={rows} row={row} pool_bit_mismatches={pool_mismatches}"
                        );
                        for (target, values) in cpu_stages.iter_mut().zip(cpu_scratch.stages()) {
                            target.extend_from_slice(values);
                        }
                        let position_at = usize::try_from(layout.pos_of)? + row * 4;
                        let position = usize::try_from(u32::from_le_bytes(
                            packed
                                .get(position_at..position_at + 4)
                                .context("expert position exceeds scratch")?
                                .try_into()?,
                        ))?;
                        ensure!(
                            position < rows && !seen[position],
                            "expert row permutation invalid: row={row} position={position}"
                        );
                        seen[position] = true;
                        for (target, (source, offset, width)) in gpu_stages.iter_mut().zip([
                            (
                                &gate_up,
                                (position * 2 * intermediate * 2) as u64,
                                intermediate,
                            ),
                            (
                                &gate_up,
                                ((position * 2 + 1) * intermediate * 2) as u64,
                                intermediate,
                            ),
                            (
                                &packed,
                                layout.act + (position * intermediate * 2) as u64,
                                intermediate,
                            ),
                            (
                                &packed,
                                layout.y_perm + (position * hidden * 2) as u64,
                                hidden,
                            ),
                        ]) {
                            target.extend(gpu_values(source, offset, width)?);
                        }
                    }
                    for (stage, (name, width)) in [
                        ("gate", intermediate),
                        ("up", intermediate),
                        ("activated", intermediate),
                        ("down", hidden),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let batch =
                            read(&reference, &format!("batch{rows}_{name}"), &[rows, width])?;
                        let per_row = read(&reference, &format!("perrow32_{name}"), &[32, width])?;
                        let fp64 = read(&reference, &format!("fp64_{name}"), &[32, width])?;
                        let bound = reference_bound(&batch, &per_row[..rows * width])?;
                        let sources = [
                            ("gpu_grouped", gpu_stages[stage].as_slice()),
                            ("cpu", cpu_stages[stage].as_slice()),
                            ("official_batch", batch.as_slice()),
                            ("official_perrow", &per_row[..rows * width]),
                            ("fp64", &fp64[..rows * width]),
                        ];
                        for a in 0..sources.len() {
                            for b in a + 1..sources.len() {
                                let (left, right) = (sources[a], sources[b]);
                                let cell =
                                    format!("moe.expert_tier.stage.{name}.{}.{}", left.0, right.0);
                                let mismatches =
                                    crate::verify::bit_mismatches(&cell, left.1, right.1)?;
                                let (maximum, _) =
                                    crate::verify::max_abs_rmse(&cell, left.1, right.1)?;
                                let first = left
                                    .1
                                    .iter()
                                    .zip(right.1)
                                    .enumerate()
                                    .find(|(_, (a, b))| a.to_bits() != b.to_bits())
                                    .map(|(index, (a, b))| {
                                        (index, a.to_bits(), b.to_bits(), a.to_f32(), b.to_f32())
                                    });
                                println!(
                                    "expert_tier_stage rows={rows} stage={name} left={} right={} stored=[{rows},{width}] bit_mismatches={mismatches} max_abs={maximum} first={first:?}",
                                    left.0, right.0
                                );
                                if a < 2 && (b == 2 || b == 3) {
                                    let pass = maximum <= f64::from(bound)
                                        && (bound != 0.0 || mismatches == 0);
                                    defects += usize::from(!pass);
                                    println!(
                                        "{} expert_tier_stage_reference rows={rows} stage={name} tier={} reference={} max_abs={maximum} bound={bound} bit_mismatches={mismatches}",
                                        if pass { "PASS" } else { "DEFECT" },
                                        left.0,
                                        right.0
                                    );
                                }
                            }
                        }
                    }
                }
                let weighted_reference = |name: &str, shape: &[usize]| -> Result<Vec<bf16>> {
                    Ok(read(&reference, name, shape)?[..rows * hidden]
                        .iter()
                        .enumerate()
                        .map(|(index, value)| {
                            bf16::from_f32(value.to_f32() * routing[index / hidden].to_f32())
                        })
                        .collect())
                };
                let batch = weighted_reference(&format!("batch{rows}_down"), &[rows, hidden])?;
                let per_row = weighted_reference("perrow32_down", &[32, hidden])?;
                let bound = reference_bound(&batch, &per_row)?;
                for (tier, actual) in [("gpu", &gpu), ("cpu", &cpu), ("disk", &from_disk)] {
                    for (name, expected) in [("batch", &batch), ("per_row", &per_row)] {
                        let cell = format!("moe.expert_tier.weighted.{tier}.{name}");
                        let mismatches = crate::verify::bit_mismatches(&cell, actual, expected)?;
                        let (maximum, _) = crate::verify::max_abs_rmse(&cell, actual, expected)?;
                        let pass = maximum <= f64::from(bound) && (bound != 0.0 || mismatches == 0);
                        defects += usize::from(!pass);
                        println!(
                            "{} expert_tier_weighted_reference rows={rows} weighted={weighted} tier={tier} reference={name} max_abs={maximum} bound={bound} bit_mismatches={mismatches}",
                            if pass { "PASS" } else { "DEFECT" }
                        );
                    }
                }
                for (name, a, b) in [
                    ("gpu_vs_cpu_pool", &gpu, &cpu),
                    ("gpu_vs_disk", &gpu, &from_disk),
                    ("cpu_pool_vs_disk", &cpu, &from_disk),
                ] {
                    let cell = format!("moe.expert_tier.identity.{name}");
                    let mismatches = crate::verify::bit_mismatches(&cell, a, b)?;
                    let (maximum, _) = crate::verify::max_abs_rmse(&cell, a, b)?;
                    let first = a
                        .iter()
                        .zip(b)
                        .enumerate()
                        .find(|(_, (a, b))| a.to_bits() != b.to_bits())
                        .map(|(index, (a, b))| {
                            (index, a.to_bits(), b.to_bits(), a.to_f32(), b.to_f32())
                        });
                    println!(
                        "{} expert_tier_identity layer=0 expert={expert} rows={rows} weighted={weighted} comparison={name} stored=[rows,2048] bit_mismatches={mismatches} max_abs={maximum} first={first:?} cpu_isa={}",
                        if mismatches == 0 { "PASS" } else { "DEFECT" },
                        pool.isa().name()
                    );
                    defects += usize::from(mismatches != 0);
                }
            }
        }
        ensure!(
            defects == 0,
            "expert tier contribution identity DEFECT cells={defects}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and FLYINGFISH_RUNTIME_DIR"]
    fn resident_graph_waits_for_prefill_refill_gpu() -> Result<()> {
        let runtime = PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("graph refill runtime missing")?,
        );
        let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
        let mut capacity = capacity(
            geometry,
            8,
            false,
            2,
            true,
            crate::model_spec::ExpertFormat::Bf16,
        )?;
        capacity.slots_per_layer.fill(geometry.experts);
        capacity.spare_blocks = 0;
        capacity.host_expert_bytes = u64::from(capacity.host_blocks) * capacity.slot_bytes();
        capacity.disk_bytes = 0;
        capacity.device_expert_bytes = capacity.slot_bytes()
            * (u64::from(geometry.layers) * u64::from(geometry.experts)
                + u64::from(capacity.prefill_staging_slots));
        let initial =
            vec![(0..geometry.experts).rev().collect::<Vec<_>>(); geometry.layers as usize];
        let mut fixture = tier_fixture(3, 8);
        fixture.router_w.fill(bf16::ZERO);
        let mut engines = (0..2)
            .map(|arm| {
                Engine::load_moe_placed(
                    &fixture,
                    &runtime.join(format!("resident-refill-{arm}")),
                    &capacity,
                    &initial,
                    crate::experts::plan::Admission {
                        budget_bytes_per_token: u64::from(capacity.spare_blocks)
                            * capacity.slot_bytes(),
                    },
                    2,
                    8,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut candidate = engines.pop().context("graph refill candidate missing")?;
        let mut reference = engines.pop().context("graph refill reference missing")?;
        for engine in [&mut reference, &mut candidate] {
            engine.closure.freeze_fixed()?;
            engine.declare_graphs()?;
            engine.capture()?;
            engine.closure.expect_captures(1)?;
            engine.closure.ready(Instant::now())?;
            engine.reset()?;
        }
        reference.prefill(&[1, 2, 3, 4, 5], None)?;
        candidate
            .moe_slots
            .as_mut()
            .context("graph refill slots missing")?
            .delay_request = true;
        candidate.prefill(&[1, 2, 3, 4, 5], None)?;
        let slots = candidate
            .moe_slots
            .as_ref()
            .context("graph refill slots missing")?;
        ensure!(
            slots.all_resident() && !slots.moves.is_empty(),
            "refill control issued no resident copies"
        );
        candidate.set_token(7)?;
        candidate.decode(true, None)?;
        reference.set_token(7)?;
        reference.decode(false, None)?;
        let a = reference.decode_logits()?;
        let b = candidate.decode_logits()?;
        ensure!(
            a.iter().chain(&b).all(|value| value.is_finite()),
            "graph refill nonfinite logits"
        );
        let logits = a
            .iter()
            .zip(&b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let a = graph_state(&reference)?;
        let b = graph_state(&candidate)?;
        let state = a.iter().zip(&b).filter(|(a, b)| a != b).count() + a.len().abs_diff(b.len());
        println!(
            "{} resident_prefill_graph_refill logits_bit_mismatches={logits} state_bit_mismatches={state} delayed_upload=true",
            if logits == 0 && state == 0 {
                "PASS"
            } else {
                "DEFECT"
            }
        );
        ensure!(
            logits == 0 && state == 0,
            "resident prefill graph refill DEFECT"
        );
        Ok(())
    }

    #[test]
    fn borrowed_span_views_preserve_global_choice_and_tail_offsets() -> Result<()> {
        let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
        let slot_bytes = crate::experts::catalogue::ExpertLayout::new(
            crate::model_spec::ExpertFormat::Bf16,
            &geometry,
        )?
        .slot_bytes();
        let service = ServiceTable::new(
            "fixture",
            [(1u32, 1u32), (1, 2), (64, 1), (64, 2)]
                .into_iter()
                .map(|(rows, experts)| crate::experts::plan::ServiceCell {
                    workers: 2,
                    rows,
                    experts,
                    seconds: f64::from(rows * experts) * 0.00002,
                })
                .collect(),
        )?;
        assert_eq!(
            cpu_bound(geometry, slot_bytes, 263, &service, 1_000_000_000.0)?,
            (32, 32, 2, 2)
        );
        assert_eq!(
            cpu_bound(geometry, slot_bytes, 263, &service, 1_000_000_000_000.0)?,
            (1, 1, 0, 0)
        );
        assert_eq!(
            cpu_bound(geometry, slot_bytes, 263, &service, 1_000_000.0)?,
            (256, 256, 16, 64)
        );
        let mut counts = vec![0; geometry.experts as usize];
        counts[..5].copy_from_slice(&[0, 1, 15, 16, 17]);
        for measured in [15, 16, 64] {
            let copy_seconds = (f64::from(measured) + 0.5) * 0.00002;
            let h2d = slot_bytes as f64 / copy_seconds;
            let cpu = cpu_bound(geometry, slot_bytes, 263, &service, h2d)?;
            assert_eq!(cpu.3, measured);
            assert_eq!(cpu.2, measured.min(LANE16_ROWS));
            let mut mask = vec![false; geometry.experts as usize];
            arithmetic_mask(&counts, &mut mask)?;
            assert_eq!(&mask[..5], &[true, true, true, true, false]);
            let mut plan = SpanPlan::new(&geometry, slot_bytes, 1, 2)?;
            plan.update(
                &counts,
                &vec![false; geometry.experts as usize],
                263,
                4,
                &SpanRates {
                    service: &service,
                    h2d_bytes_per_second: h2d,
                    cpu_row_limit: cpu.2,
                },
            )?;
            assert!(
                plan.cpu()
                    .iter()
                    .all(|&expert| counts[expert as usize] <= cpu.2)
            );
            assert!(plan.staged().contains(&4));
            assert!(!plan.cpu().contains(&4));
            println!(
                "PASS deterministic_arithmetic_cpu measured={measured} effective={} boundary={LANE16_ROWS} counts=0,1,15,16,17",
                cpu.2
            );
        }
        for span_rows in [8, 17, 37, 263] {
            let layout =
                ExpertSpanLayout::new(&reserves(geometry), geometry, slot_bytes, span_rows)?;
            layout.validate_wave(4, 8)?;
            assert!(layout.validate_wave(4, 3).is_err());
            if span_rows >= 17 {
                assert!(layout.validate_wave(12, 8).is_err());
            }
            let span = Span {
                base: 0x1000,
                layout,
                geometry,
                positions: vec![7],
            };
            for base in (0..span_rows).step_by(4) {
                let rows = 4.min(span_rows - base);
                let x = span.hidden(&span.layout.normalized, base, rows)?;
                let ids = span.choices::<i32>(&span.layout.ids, base, rows)?;
                let weights = span.choices::<bf16>(&span.layout.weights, base, rows)?;
                let contributions = span.contributions(base, rows)?;
                assert_eq!(
                    x.ptr,
                    span.base + span.layout.normalized.start as u64 + u64::from(base) * 256
                );
                assert_eq!(
                    ids.ptr,
                    span.base + span.layout.ids.start as u64 + u64::from(base) * 16
                );
                assert_eq!(
                    weights.ptr,
                    span.base + span.layout.weights.start as u64 + u64::from(base) * 8
                );
                assert_eq!(
                    contributions.ptr,
                    span.base + span.layout.contributions.start as u64 + u64::from(base) * 1024
                );
                assert_eq!(contributions.shape, [rows, 4, 128]);
            }
            let tail = span.hidden(&span.layout.normalized, 0, 3)?;
            assert_eq!(tail.ptr, span.base + span.layout.normalized.start as u64);
            assert!(span.contributions(span_rows - 1, 2).is_err());
            assert!(span.choices::<bf16>(&span.layout.weights, 1, 1).is_err());
        }
        for pinned in [false, true] {
            for engines in [1, 2] {
                let capacity = capacity(
                    geometry,
                    17,
                    pinned,
                    engines,
                    true,
                    crate::model_spec::ExpertFormat::Bf16,
                )?;
                assert_eq!(capacity.host_blocks, 25);
                assert_eq!(capacity.spare_blocks, 2);
                assert_eq!(capacity.host_expert_bytes, 27 * slot_bytes);
                assert_eq!(capacity.disk_bytes, 0);
                assert_eq!(capacity.disk_workers, 0);
                assert_eq!(capacity.pinned, pinned);
            }
        }
        let capacity = capacity(
            geometry,
            17,
            false,
            2,
            false,
            crate::model_spec::ExpertFormat::Bf16,
        )?;
        assert_eq!(
            reference_cohorts(&[0, 3, 4, 5], 0, &capacity)?,
            (vec![4, 5], vec![vec![0, 3]])
        );
        assert_eq!(
            reference_cohorts(&[0, 3, 4, 5], 1, &capacity)?,
            (vec![3, 4, 5], vec![vec![0]])
        );
        assert_eq!(
            reference_cohorts(&[0, 3, 4, 5].repeat(3), 1, &capacity)?,
            (vec![], vec![vec![0], vec![3, 4], vec![5]])
        );
        println!(
            "PASS prefill_span_cpu_views spans=8,17,37,263 global_choice_offsets=true borrowed_tail_prefix=true wave_workspace_bound=true derived_host_surplus_blocks=1 GPU_executed=false"
        );
        Ok(())
    }

    fn inputs(variant: u32, rows: usize) -> MoeFixture {
        let mut fixture = tier_fixture(variant, 8);
        if variant == 11 {
            // Lane16: (2^24 + a) - 2^24 = 0; Lane8: (2^24 - 2^24) + a = a.
            for row in fixture.x.as_chunks_mut::<128>().0 {
                row[16] = bf16::from_f32(16_777_216.0);
                row[32] = bf16::ONE;
                row[48] = bf16::from_f32(16_777_216.0);
            }
            fixture.gate_up.fill(bf16::ZERO);
            for expert in 0..16 {
                for j in 0..64 {
                    let gate = &mut fixture.gate_up[(expert * 128 + j) * 128..][..128];
                    gate[16] = bf16::ONE;
                    gate[32] = bf16::from_f32((1 + (j + expert) % 7) as f32 / 8.0);
                    gate[48] = bf16::from_f32(-1.0);
                    fixture.gate_up[(expert * 128 + 64 + j) * 128 + 32] = bf16::ONE;
                }
            }
        }
        let source = fixture.x.clone();
        let pattern = (0..rows).map(|row| {
            if row + 7 < rows {
                0
            } else if row + 3 < rows {
                1
            } else if row + 1 < rows {
                2
            } else {
                3
            }
        });
        fixture.x = pattern
            .flat_map(|row| source[row * 128..(row + 1) * 128].iter().copied())
            .collect();
        fixture.dims.rows = rows;
        fixture
    }

    fn capacity(
        geometry: ExpertGeometry,
        rows: u32,
        pinned: bool,
        engines: u32,
        host_complete: bool,
        format: crate::model_spec::ExpertFormat,
    ) -> Result<Capacity> {
        let mut capacity = tier_capacity(geometry, pinned, format)?;
        capacity.span_rows = rows;
        capacity.wave_rows = 4;
        capacity.prefill_staging_slots = 2;
        if rows > 37 && format == crate::model_spec::ExpertFormat::Bf16 {
            capacity.slots_per_layer = vec![8, 8];
            capacity.device_expert_bytes = 16 * capacity.slot_bytes();
            capacity.disk_bytes = 8 * capacity.slot_bytes();
        } else if rows > 37 {
            let borrowed = crate::experts::plan::span_borrow_slots(
                &reserves(geometry),
                capacity.slot_bytes(),
                rows,
                rows,
            )?;
            let per_layer = (borrowed + geometry.layers)
                .div_ceil(geometry.layers)
                .max(8);
            ensure!(
                per_layer <= geometry.experts,
                "prefill fixture exceeds expert count"
            );
            capacity.slots_per_layer = vec![per_layer; geometry.layers as usize];
            capacity.device_expert_bytes =
                u64::from(capacity.slots_total()) * capacity.slot_bytes();
            capacity.disk_bytes = u64::from(
                geometry.layers * geometry.experts - capacity.slots_total() - capacity.host_blocks,
            ) * capacity.slot_bytes();
        }
        if host_complete {
            let reserves = reserves(geometry);
            let slot_bytes = capacity.slot_bytes();
            let borrowed =
                crate::experts::plan::span_borrow_slots(&reserves, slot_bytes, rows, rows)?;
            let non_gpu = geometry.layers * geometry.experts - capacity.slots_total();
            let host_bytes = u64::from(non_gpu + borrowed + capacity.spare_blocks) * slot_bytes;
            let service = ServiceTable::new(
                "fixture",
                vec![
                    crate::experts::plan::ServiceCell {
                        workers: capacity.worker_count,
                        rows: 1,
                        experts: 1,
                        seconds: 0.00002,
                    },
                    crate::experts::plan::ServiceCell {
                        workers: capacity.worker_count,
                        rows: 1,
                        experts: geometry.top_k,
                        seconds: f64::from(geometry.top_k) * 0.00002,
                    },
                ],
            )?;
            return crate::experts::plan::capacity(
                &crate::experts::plan::PlanInputs {
                    geometry,
                    layout: capacity.layout.clone(),
                    device_free_bytes: capacity.device_expert_bytes
                        + reserves.persistent_bytes(slot_bytes)?,
                    host_available_bytes: host_bytes + reserves.host_bytes(slot_bytes)?,
                    h2d_bytes_per_second: 1_000_000_000.0,
                    d2h_bytes_per_second: 1_000_000_000.0,
                    copy_engines: engines,
                    disk_readers: 0,
                    host_registration_bytes: if pinned { host_bytes } else { 0 },
                    service: &service,
                    reserves: &reserves,
                    span_rows: rows,
                    wave_rows: 4,
                },
                capacity.spare_blocks,
            );
        }
        Ok(capacity)
    }

    #[test]
    fn partial_native_resident_groups_preserve_capacity() -> Result<()> {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 40,
            experts: 256,
            hidden: 2048,
            intermediate: 512,
            top_k: 8,
        };
        for format in [
            crate::model_spec::ExpertFormat::Bf16,
            crate::model_spec::ExpertFormat::Fp8W8a16,
        ] {
            let mut capacity = tier_capacity(geometry, false, format)?;
            capacity.slots_per_layer = vec![120; 40];
            capacity.prefill_staging_slots = 2;
            capacity.wave_rows = 256;
            capacity.span_rows = 16320;
            assert_eq!(
                resident_group_size(geometry, &capacity, 256),
                if format == crate::model_spec::ExpertFormat::Fp8W8a16 {
                    32
                } else {
                    256
                }
            );
            if format == crate::model_spec::ExpertFormat::Fp8W8a16 {
                capacity.prefill_staging_slots = 64;
                assert_eq!(resident_group_size(geometry, &capacity, 256), 64);
                capacity.prefill_staging_slots = 2;
                assert_eq!(resident_group_size(geometry, &capacity, 1), 2);
            }
            capacity.slots_per_layer.fill(256);
            assert_eq!(resident_group_size(geometry, &capacity, 2048), 256);
        }
        Ok(())
    }

    struct Reference {
        ids: Vec<i32>,
        weights: Vec<bf16>,
        contributions: Vec<bf16>,
        output: Vec<bf16>,
    }

    fn reference(
        engine: &Engine,
        fixture: &MoeFixture,
        layer: u32,
        wave: usize,
        form: crate::cpu::expert_ffn::Form,
        cohorts: impl FnOnce(&[i32]) -> Result<(Vec<u32>, Vec<Vec<u32>>)>,
    ) -> Result<Reference> {
        let stream = &engine.device.stream;
        let rows = fixture.dims.rows;
        let decode = engine
            .moe
            .as_ref()
            .context("prefill reference executor missing")?;
        let ffn = engine.moe_ffn_binding(layer as usize)?;
        let BoundFfn::Moe {
            router,
            score,
            ref shared,
            shared_gate,
            ..
        } = ffn
        else {
            anyhow::bail!("prefill reference has a dense FFN");
        };
        let shared_gate = shared_gate.context("prefill reference has no shared gate")?;
        let input = stream.clone_htod(&fixture.x)?;
        let ids = stream.alloc_zeros::<i32>(rows * 4)?;
        let weights = stream.alloc_zeros::<bf16>(rows * 4)?;
        let logits = stream.alloc_zeros::<bf16>(rows * 16)?;
        decode.route.route_prefill(
            qwen::matrix(&input, stream, 0, rows, 128)?,
            router,
            &mut TensorMut(view(&ids, stream, 0, [rows as u32, 4], [4, 1])?),
            &mut TensorMut(view(&weights, stream, 0, [rows as u32, 4], [4, 1])?),
            &mut TensorMut(qwen::matrix(&logits, stream, 0, rows, 16)?),
            score,
        )?;
        let host_ids = stream.clone_dtoh(&ids)?;
        let host_weights = stream.clone_dtoh(&weights)?;
        let mut counts = [0; 16];
        for &expert in &host_ids {
            counts[expert as usize] += 1;
        }
        let mut arithmetic = [false; 16];
        arithmetic_mask(&counts, &mut arithmetic)?;
        let (cpu_experts, cohorts) = cohorts(&host_ids)?;
        let slots = engine
            .moe_slots
            .as_ref()
            .context("prefill reference slots missing")?;
        let table = slots.bindings(layer as usize, stream)?;
        let pointers = (0..16)
            .map(|expert| {
                let position = slots.policy.ledger().slot(layer, expert)?;
                let pointer = slots.physical[position as usize].pointer;
                Ok((pointer, pointer + slots.catalogue.layout().down_offset()))
            })
            .collect::<Result<Vec<_>>>()?;
        let gate_up = pointers.iter().map(|p| p.0).collect::<Vec<_>>();
        let down = pointers.iter().map(|p| p.1).collect::<Vec<_>>();
        let generation = stream.clone_htod(
            &host_ids
                .iter()
                .map(|&expert| slots.published[layer as usize * 16 + expert as usize])
                .collect::<Vec<_>>(),
        )?;
        let mut active = stream.alloc_zeros::<u32>(rows * 4)?;
        let mut contributions = stream.alloc_zeros::<bf16>(rows * 4 * 128)?;
        let mut done = stream.alloc_zeros::<u32>(rows * 4)?;
        let y = stream.alloc_zeros::<bf16>(rows * 128)?;
        let scratch = stream.alloc_zeros::<u8>(prefill_scratch_bytes(
            wave,
            wave,
            4,
            16,
            128,
            64,
            slots.catalogue.layout().fp8_slot(),
        )? as usize)?;
        for experts in &cohorts {
            let mask = host_ids
                .iter()
                .map(|&expert| u32::from(experts.contains(&(expert as u32))))
                .collect::<Vec<_>>();
            stream.memcpy_htod(&mask, &mut active)?;
            for base in (0..rows).step_by(wave) {
                let count = wave.min(rows - base);
                decode.prefill.prefill_contribute(
                    stream,
                    MoePrefillContribute {
                        mask_from_slots: false,
                        expert_inter: 64,
                        cpu_arithmetic: &arithmetic,
                        fp8_slot: slots.catalogue.layout().fp8_slot(),
                        wave: None,
                        wait_copy: None,
                        reader_event: None,
                        x: qwen::matrix(&input, stream, base * 128, count, 128)?,
                        ids: view(&ids, stream, base * 4, [count as u32, 4], [4, 1])?,
                        weights: view(&weights, stream, base * 4, [count as u32, 4], [4, 1])?,
                        active: view(&active, stream, base * 4, [count as u32, 4], [4, 1])?,
                        assignment_gen: Some(view(
                            &generation,
                            stream,
                            base * 4,
                            [count as u32, 4],
                            [4, 1],
                        )?),
                        slots_gate_up: table.gate_up,
                        slots_down: table.down,
                        slot_valid: table.valid,
                        slot_generation: table.generation,
                        slots_gate_up_host: &gate_up,
                        slots_down_host: &down,
                        shared_gate: shared[0],
                        shared_up: shared[1],
                        shared_down: shared[2],
                        shared_expert_gate: Some(shared_gate),
                        contributions: view(
                            &contributions,
                            stream,
                            base * 4 * 128,
                            [count as u32, 4, 128],
                            [512, 128, 1],
                        )?,
                        done: TensorMut(view(&done, stream, base * 4, [count as u32, 4], [4, 1])?),
                    },
                    &qwen::scratch(&scratch, stream),
                )?;
                stream.synchronize()?;
            }
        }
        let mut expected = stream.clone_dtoh(&contributions)?;
        let shape = Shape::new(128, 64)?;
        let mut cpu_scratch = Scratch::new(&shape);
        let native = ExpertWeights {
            gate_up: 0..16384,
            gate_up_stride: 128,
            down: 16384..24576,
            down_stride: 64,
        };
        for &expert in &cpu_experts {
            let expert = expert as usize;
            let mut native_slot = vec![0u8; slots.catalogue.slot_bytes() as usize];
            let arena = if slots.catalogue.layout().fp8_slot().is_some() {
                stream.synchronize()?;
                // SAFETY: the resident oracle owns this initialized native slot until this read completes.
                unsafe {
                    copy::dtoh_async(&mut native_slot, pointers[expert].0, stream)?;
                    stream.synchronize()?;
                }
                Vec::new()
            } else {
                fixture.gate_up[expert * 16384..(expert + 1) * 16384]
                    .iter()
                    .chain(&fixture.down[expert * 8192..(expert + 1) * 8192])
                    .map(|&value| {
                        if layer == 0 {
                            value
                        } else {
                            bf16::from_f32(-0.75 * value.to_f32())
                        }
                    })
                    .collect::<Vec<_>>()
            };
            for (choice, (&id, &weight)) in host_ids.iter().zip(&host_weights).enumerate() {
                if id as usize != expert {
                    continue;
                }
                let row = choice / 4;
                let hidden = &fixture.x[row * 128..(row + 1) * 128];
                let out = &mut expected[choice * 128..(choice + 1) * 128];
                if let Some(slot_layout) = slots.catalogue.layout().fp8_slot() {
                    fp8_contribution(
                        Isa::detect(),
                        Fp8Contribution {
                            form,
                            shape: &shape,
                            slot: &native_slot,
                            slot_layout,
                            hidden,
                            routing: weight.to_f32(),

                            rounding: crate::model_spec::SwigluRounding::Twice,
                            limit: 0.0,
                            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                        },
                        out,
                        &mut cpu_scratch,
                    )?;
                } else {
                    contribution(
                        Isa::detect(),
                        Contribution {
                            form,
                            shape: &shape,
                            arena: &arena,
                            weights: &native,
                            hidden,
                            routing: weight.to_f32(),

                            rounding: crate::model_spec::SwigluRounding::Twice,
                            limit: 0.0,
                            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                        },
                        out,
                        &mut cpu_scratch,
                    )?;
                }
            }
        }
        stream.memcpy_htod(&expected, &mut contributions)?;
        let mut completed = stream.clone_dtoh(&done)?;
        for (choice, &expert) in host_ids.iter().enumerate() {
            let gpu = cohorts
                .iter()
                .any(|cohort| cohort.contains(&(expert as u32)));
            ensure!(
                completed[choice] == u32::from(gpu),
                "Runner FAIL direct cohort done choice={choice} expert={expert} done={} expected={gpu}",
                completed[choice]
            );
            if cpu_experts.contains(&(expert as u32)) {
                completed[choice] = 1;
            }
            ensure!(
                completed[choice] == 1,
                "Runner FAIL direct reference choice={choice} is uncovered"
            );
        }
        stream.memcpy_htod(&completed, &mut done)?;
        stream.memcpy_htod(&vec![1u32; rows * 4], &mut active)?;
        for base in (0..rows).step_by(wave) {
            let count = wave.min(rows - base);
            decode.prefill.prefill_finish(
                stream,
                MoePrefillFinish {
                    expert_inter: 64,
                    x: qwen::matrix(&input, stream, base * 128, count, 128)?,
                    ids: view(&ids, stream, base * 4, [count as u32, 4], [4, 1])?,
                    final_active: view(&active, stream, base * 4, [count as u32, 4], [4, 1])?,
                    contributions: view(
                        &contributions,
                        stream,
                        base * 512,
                        [count as u32, 4, 128],
                        [512, 128, 1],
                    )?,
                    done: view(&done, stream, base * 4, [count as u32, 4], [4, 1])?,
                    experts: 16,
                    shared_gate: shared[0],
                    shared_up: shared[1],
                    shared_down: shared[2],
                    shared_expert_gate: Some(shared_gate),
                    y: TensorMut(qwen::matrix(&y, stream, base * 128, count, 128)?),
                },
                &qwen::scratch(&scratch, stream),
            )?;
            stream.synchronize()?;
        }
        Ok(Reference {
            ids: host_ids,
            weights: host_weights,
            contributions: expected,
            output: stream.clone_dtoh(&y)?,
        })
    }

    fn same_bits<T: Copy>(a: &[T], b: &[T], bits: impl Fn(T) -> u32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(&a, &b)| bits(a) == bits(b))
    }

    fn check_resident_reader_tickets(slots: &Slots, layer: u32, plan: &SpanPlan) -> Result<()> {
        let mut previous = None;
        for experts in plan.resident_cohorts() {
            let mut group = None;
            for &expert in experts {
                let position = slots.policy.ledger().slot(layer, expert)?;
                let reader = slots.physical[position as usize]
                    .reader
                    .as_ref()
                    .context("resident group reader missing")?
                    .id;
                ensure!(
                    group.is_none_or(|id| id == reader),
                    "DEFECT resident group has mixed reader tickets"
                );
                group = Some(reader);
            }
            ensure!(
                previous.is_none_or(|id| Some(id) < group),
                "DEFECT resident group uses an earlier group's ticket"
            );
            previous = group;
        }
        Ok(())
    }

    fn gate(
        row_cases: &[u32],
        variants: &[u32],
        modes: &[(bool, u32)],
        host_complete: bool,
        format: crate::model_spec::ExpertFormat,
    ) -> Result<()> {
        let runtime = PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("prefill gate runtime missing")?,
        );
        let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
        let mut defects = 0;
        let mut total_coverage = [0u64; 5];
        let mut ticket_control = false;
        let mut placement_choices = [0usize; 2];
        let mut old_form_mismatches = 0usize;
        for &variant in variants {
            for &rows in row_cases {
                let fixture = inputs(variant, rows as usize);
                let oracle = Engine::load_moe_test(
                    &fixture,
                    &runtime.join(format!("ref-{variant}-{rows}")),
                    8,
                    format,
                )?;
                let mut expected = Vec::new();
                let reference_capacity = tier_capacity(geometry, false, format)?;
                let ceiling = cpu_bound(
                    geometry,
                    reference_capacity.slot_bytes(),
                    rows,
                    &tier_service(reference_capacity.worker_count)?,
                    1_000_000_000.0,
                )?
                .2;
                for layer in 0..2 {
                    let first = reference(
                        &oracle,
                        &fixture,
                        layer,
                        4,
                        crate::cpu::expert_ffn::Form::Lane16,
                        |_| Ok((vec![], vec![(0..16).collect()])),
                    )?;
                    let second = reference(
                        &oracle,
                        &fixture,
                        layer,
                        4,
                        crate::cpu::expert_ffn::Form::Lane16,
                        |_| Ok((vec![], vec![(0..16).collect()])),
                    )?;
                    ensure!(
                        first.ids == second.ids
                            && same_bits(&first.weights, &second.weights, |x| u32::from(
                                x.to_bits()
                            ))
                            && same_bits(&first.contributions, &second.contributions, |x| {
                                u32::from(x.to_bits())
                            })
                            && same_bits(&first.output, &second.output, |x| u32::from(x.to_bits())),
                        "Runner FAIL prefill same-form repeat layer={layer} rows={rows}"
                    );
                    expected.push(first);
                }
                for (pinned, engines, backed) in modes.iter().flat_map(|&(pinned, engines)| {
                    [false, true]
                        .into_iter()
                        .filter(move |&backed| !backed || host_complete)
                        .map(move |backed| (pinned, engines, backed))
                }) {
                    let directory =
                        runtime.join(format!("span-{variant}-{rows}-{pinned}-{engines}-{backed}"));
                    let mut capacity =
                        capacity(geometry, rows, pinned, engines, host_complete, format)?;
                    if backed {
                        capacity.host_blocks = geometry.layers * geometry.experts;
                        capacity.spare_blocks = 0;
                        capacity.host_expert_bytes =
                            u64::from(capacity.host_blocks + capacity.spare_blocks)
                                * capacity.slot_bytes();
                        capacity.disk_bytes = 0;
                        capacity.disk_workers = 0;
                    }
                    let initial = vec![(0..capacity.slots_per_layer[0]).collect::<Vec<_>>(); 2];
                    let mut engine = Engine::load_moe_placed(
                        &fixture,
                        &directory,
                        &capacity,
                        &initial,
                        crate::experts::plan::Admission {
                            budget_bytes_per_token: 2 * capacity.slot_bytes(),
                        },
                        engines,
                        8,
                    )?;
                    let mut prefill = engine
                        .moe_prefill
                        .take()
                        .context("prefill gate executor missing")?;
                    ensure!(
                        prefill.cpu_ceiling == ceiling,
                        "prefill oracle CPU ceiling mismatch"
                    );
                    let mut slots = engine
                        .moe_slots
                        .take()
                        .context("prefill gate arena missing")?;
                    let mut decode = engine.moe.take().context("prefill gate CPU pool missing")?;
                    ensure!(
                        slots.request_open,
                        "Runner FAIL prefill lifecycle control has no open request"
                    );
                    ensure!(
                        prefill.begin(&engine.device, &mut slots, rows).is_err()
                            && prefill.span.is_none()
                            && slots.request_open,
                        "DEFECT prefill silently ended an open request"
                    );
                    slots.end_request()?;
                    if host_complete {
                        super::super::delay_stream(&slots.transfers.d2h)?;
                    }
                    {
                        let _range = crate::backend::cuda::profile::Range::new(
                            cfg!(feature = "cuda"),
                            c"engine_moe_borrow",
                        );
                        prefill.begin(&engine.device, &mut slots, rows)?;
                    }
                    let span = prefill.span.as_ref().context("prefill gate span missing")?;
                    slots.policy.ledger().check()?;
                    if host_complete {
                        ensure!(
                            (prefill.stats[4] == 0) == backed
                                && prefill.stats[5] == 0
                                && slots.disk.is_none(),
                            "Runner FAIL host borrow fixture: backed={backed} D2H_bytes={} dropped_bytes={} disk_reader={}",
                            prefill.stats[4],
                            prefill.stats[5],
                            slots.disk.is_some()
                        );
                    }
                    let output = engine
                        .device
                        .stream
                        .alloc_zeros::<bf16>(rows as usize * 128)?;
                    let input = engine.device.stream.clone_htod(&fixture.x)?;
                    let span_input = span.hidden(&span.layout.normalized, 0, rows)?;
                    device_copy(
                        &engine.device.stream,
                        qwen::matrix(&input, &engine.device.stream, 0, rows as usize, 128)?,
                        span_input,
                    )?;
                    let mut coverage = [0u64; 5];
                    let mut forecast = Vec::new();
                    let mut expected_cancellations = 0;
                    if rows == 263 {
                        ensure!(
                            rows * geometry.top_k / geometry.experts > prefill.service.max_rows()
                                && (capacity.slot_bytes() as f64 / prefill.h2d_bytes_per_second)
                                    < prefill.service.rows_time(
                                        prefill.service.max_rows(),
                                        1,
                                        prefill.service.worker_count()?,
                                    )?,
                            "Runner FAIL S263 uniform forecast is not wholly streamed"
                        );
                    }
                    for (layer, all_resident) in expected.iter().enumerate() {
                        let prior_coverage = coverage;
                        let mut counts = vec![0; geometry.experts as usize];
                        for &expert in &all_resident.ids {
                            counts[expert as usize] += 1;
                        }
                        let resident = (0..geometry.experts)
                            .map(|expert| {
                                Ok(slots.policy.ledger().tier(layer as u32, expert)? == Tier::Gpu)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let mut expected_plan = SpanPlan::new(
                            &geometry,
                            slots.catalogue.slot_bytes(),
                            2,
                            prefill.workers,
                        )?
                        .with_resident_group_size(resident_group_size(geometry, &capacity, 4))?;
                        expected_plan.update(
                            &counts,
                            &resident,
                            rows,
                            4,
                            &SpanRates {
                                service: &prefill.service,
                                h2d_bytes_per_second: prefill.h2d_bytes_per_second,
                                cpu_row_limit: prefill.cpu_ceiling,
                            },
                        )?;
                        expected_cancellations += forecast
                            .iter()
                            .filter(|expert| {
                                !expected_plan
                                    .cohorts()
                                    .any(|cohort| cohort.contains(expert))
                            })
                            .count() as u64;
                        forecast.clear();
                        if rows == 263 && layer + 1 < geometry.layers as usize {
                            for expert in 0..geometry.experts {
                                if slots.policy.ledger().tier(layer as u32 + 1, expert)?
                                    == Tier::Disk
                                {
                                    forecast.push(expert);
                                }
                            }
                        }
                        coverage[0] += expected_plan
                            .resident()
                            .iter()
                            .map(|&expert| u64::from(counts[expert as usize]))
                            .sum::<u64>();
                        for &expert in expected_plan.cpu() {
                            coverage[if slots.policy.ledger().tier(layer as u32, expert)?
                                == Tier::Host
                            {
                                1
                            } else {
                                2
                            }] += u64::from(counts[expert as usize]);
                        }
                        for &expert in expected_plan.cohorts().flatten() {
                            coverage[if slots.policy.ledger().tier(layer as u32, expert)?
                                == Tier::Host
                            {
                                3
                            } else {
                                4
                            }] += 1;
                        }
                        let ffn = engine.moe_ffn_binding(layer)?;
                        {
                            let _range = crate::backend::cuda::profile::Range::new(
                                cfg!(feature = "cuda"),
                                c"engine_moe_span",
                            );
                            prefill.ffn(
                                &engine.device,
                                &mut slots,
                                &mut decode,
                                layer as u32,
                                rows,
                                ffn.clone(),
                            )?;
                            let receipt = &prefill.gpu.host_ids.as_slice()?
                                [..rows as usize * geometry.top_k as usize];
                            let expected_choices: Vec<_> = expected_plan
                                .cpu()
                                .iter()
                                .flat_map(|&expert| {
                                    receipt.iter().enumerate().filter_map(move |(i, &id)| {
                                        (id == expert as i32).then_some(i as u32)
                                    })
                                })
                                .collect();
                            ensure!(
                                prefill.cpu.choices == expected_choices,
                                "CPU contribution slot order differs from route receipt"
                            );
                            if expected_choices.is_empty() {
                                ensure!(
                                    prefill.cpu.rows.is_empty()
                                        && prefill.cpu.experts.is_empty()
                                        && prefill.cpu.assignments.is_empty()
                                        && prefill.cpu.disk.is_empty(),
                                    "empty CPU span retained assignments"
                                );
                            }
                            if let Err(error) =
                                check_resident_reader_tickets(&slots, layer as u32, &prefill.plan)
                            {
                                defects += 1;
                                println!("{error:#}");
                            }
                            if !ticket_control && prefill.plan.resident_cohort_count() > 1 {
                                let mut groups = prefill.plan.resident_cohorts();
                                let first = slots
                                    .policy
                                    .ledger()
                                    .slot(layer as u32, groups.next().unwrap()[0])?;
                                let second = slots
                                    .policy
                                    .ledger()
                                    .slot(layer as u32, groups.next().unwrap()[0])?;
                                let original = slots.physical[second as usize].reader.clone();
                                slots.physical[second as usize].reader =
                                    slots.physical[first as usize].reader.clone();
                                let detected = check_resident_reader_tickets(
                                    &slots,
                                    layer as u32,
                                    &prefill.plan,
                                )
                                .is_err();
                                slots.physical[second as usize].reader = original;
                                ensure!(detected, "wrong-group-ticket control was not detected");
                                ticket_control = true;
                                println!(
                                    "PASS prefill_wrong_group_ticket_control layer={layer} rows={rows} restored=true"
                                );
                            }
                            if !prefill.cpu.choices.is_empty() {
                                super::super::delay_stream(&prefill.gpu.mailbox)?;
                                prefill.cpu.upload(
                                    &prefill.gpu.mailbox,
                                    &engine.device.stream,
                                    prefill.span.as_ref().context("upload span missing")?,
                                    &mut slots.events,
                                )?;
                                let uploaded = slots.events.record(&prefill.gpu.mailbox)?;
                                ensure!(
                                    !uploaded.event.try_is_complete()?,
                                    "DEFECT prefill CPU upload blocked the host until completion"
                                );
                                println!(
                                    "PASS prefill_upload_async layer={layer} rows={rows} variant={variant} pinned={pinned} engines={engines} backed={backed} upload_pending=true delay_ms=100"
                                );
                            }
                            super::super::delay_stream(&engine.device.stream)?;
                            for base in (0..rows).step_by(4) {
                                let count = 4.min(rows - base);
                                prefill.finish_wave(
                                    &engine.device,
                                    &mut decode,
                                    ffn.clone(),
                                    (layer as u32, base, count),
                                    qwen::matrix(
                                        &output,
                                        &engine.device.stream,
                                        base as usize * 128,
                                        count as usize,
                                        128,
                                    )?,
                                )?;
                            }
                            engine.device.stream.synchronize()?;
                        }
                        if old_form_mismatches == 0 && !expected_plan.cpu().is_empty() {
                            let legacy = reference(
                                &oracle,
                                &fixture,
                                layer as u32,
                                4,
                                crate::cpu::expert_ffn::Form::Lane8,
                                |_| Ok((expected_plan.cpu().to_vec(), vec![(0..16).collect()])),
                            )?;
                            for (choice, &expert) in legacy.ids.iter().enumerate() {
                                if expected_plan.cpu().contains(&(expert as u32))
                                    && counts[expert as usize] <= LANE16_ROWS
                                {
                                    old_form_mismatches += legacy.contributions
                                        [choice * 128..(choice + 1) * 128]
                                        .iter()
                                        .zip(
                                            &all_resident.contributions
                                                [choice * 128..(choice + 1) * 128],
                                        )
                                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                                        .count();
                                }
                            }
                        }
                        let reference = reference(
                            &oracle,
                            &fixture,
                            layer as u32,
                            4,
                            crate::cpu::expert_ffn::Form::Lane16,
                            |_| Ok((expected_plan.cpu().to_vec(), vec![(0..16).collect()])),
                        )?;
                        let actual = engine.device.stream.clone_dtoh(&output)?;
                        let span = prefill.span.as_ref().context("prefill gate span missing")?;
                        let mut contributions = vec![bf16::ZERO; rows as usize * 4 * 128];
                        let mut done = vec![0u32; rows as usize * 4];
                        // SAFETY: the borrowed span covers both live prefixes through stream synchronization.
                        unsafe {
                            copy::dtoh_async(
                                &mut contributions,
                                span.contributions(0, rows)?.ptr,
                                engine.device.stream.as_ref(),
                            )?;
                            copy::dtoh_async(
                                &mut done,
                                span.choices::<u32>(&span.layout.done, 0, rows)?.ptr,
                                engine.device.stream.as_ref(),
                            )?;
                        }
                        engine.device.stream.synchronize()?;
                        ensure!(
                            actual
                                .iter()
                                .chain(&reference.output)
                                .chain(&contributions)
                                .chain(&reference.contributions)
                                .all(|value| value.to_f32().is_finite()),
                            "Runner FAIL prefill output nonfinite layer={layer} rows={rows}"
                        );
                        let output_mismatches = actual
                            .iter()
                            .zip(&reference.output)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        let wave_mismatches = actual
                            .chunks(4 * 128)
                            .zip(reference.output.chunks(4 * 128))
                            .map(|(a, b)| {
                                a.iter()
                                    .zip(b)
                                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                                    .count()
                            })
                            .collect::<Vec<_>>();
                        println!(
                            "{} prefill_span_waves layer={layer} rows={rows} variant={variant} pinned={pinned} engines={engines} wave_mismatches={wave_mismatches:?} delay_ms=100 ref_outside_NVTX=true",
                            if output_mismatches == 0 {
                                "PASS"
                            } else {
                                "DEFECT"
                            }
                        );
                        let mut cohort_mismatches = [0usize; 2];
                        for (choice, (&expert, values)) in reference
                            .ids
                            .iter()
                            .zip(contributions.as_chunks::<128>().0)
                            .enumerate()
                        {
                            let cpu = expected_plan.cpu().contains(&(expert as u32));
                            if cpu {
                                ensure!(
                                    counts[expert as usize] <= LANE16_ROWS,
                                    "CPU prefill expert exceeds lane16 counterpart rows={}",
                                    counts[expert as usize]
                                );
                                let tier =
                                    slots.policy.ledger().tier(layer as u32, expert as u32)?;
                                placement_choices[usize::from(tier == Tier::Disk)] += 1;
                                let moved = values
                                    .iter()
                                    .zip(
                                        &all_resident.contributions
                                            [choice * 128..(choice + 1) * 128],
                                    )
                                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                                    .count();
                                defects += usize::from(moved != 0);
                                if moved != 0 {
                                    println!(
                                        "DEFECT prefill_placement_move format={format:?} layer={layer} expert={expert} tier={tier:?} choice={choice} bit_mismatches={moved}"
                                    );
                                }
                            }

                            cohort_mismatches[usize::from(cpu)] += values
                                .iter()
                                .zip(&reference.contributions[choice * 128..(choice + 1) * 128])
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count();
                        }
                        let mismatches = output_mismatches
                            + cohort_mismatches.iter().sum::<usize>()
                            + done.iter().filter(|&&value| value != 1).count()
                            + prefill.gpu.host_ids.as_slice()?[..rows as usize * 4]
                                .iter()
                                .zip(&reference.ids)
                                .filter(|(a, b)| a != b)
                                .count()
                            + prefill.gpu.host_weights.as_slice()?[..rows as usize * 4]
                                .iter()
                                .zip(&reference.weights)
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count();
                        defects += usize::from(mismatches != 0);
                        let cell_coverage: [u64; 5] =
                            std::array::from_fn(|index| coverage[index] - prior_coverage[index]);
                        println!(
                            "{} prefill_span layer={layer} rows={rows} wave=4 variant={variant} pinned={pinned} engines={engines} backed={backed} bit_mismatches={mismatches} T3_contribution_mismatches={} CPU_contribution_mismatches={} combine_mismatches={output_mismatches} coverage={cell_coverage:?} ref_outside_NVTX=true",
                            if mismatches == 0 { "PASS" } else { "DEFECT" },
                            cohort_mismatches[0],
                            cohort_mismatches[1]
                        );
                    }
                    {
                        let _range = crate::backend::cuda::profile::Range::new(
                            cfg!(feature = "cuda"),
                            c"engine_moe_refill",
                        );
                        prefill.end(&engine.device, &mut slots)?;
                        engine.device.stream.synchronize()?;
                    }
                    ensure!(
                        prefill.span.is_none() && slots.request_open,
                        "Runner FAIL prefill request boundary not restored"
                    );
                    ensure!(
                        coverage[0] > 0
                            && (format != crate::model_spec::ExpertFormat::Bf16 || coverage[1] > 0)
                            && coverage[3] > 0
                            && if host_complete {
                                coverage[2] == 0 && coverage[4] == 0
                            } else {
                                coverage[2] > 0 && coverage[4] > 0
                            },
                        "Runner FAIL prefill fixture coverage={coverage:?} host_complete={host_complete}"
                    );
                    for (total, count) in total_coverage.iter_mut().zip(coverage) {
                        *total += count;
                    }
                    ensure!(
                        rows != 263 || expected_cancellations > 0,
                        "Runner FAIL prefill S263 has no wrong-prediction cancellation decisions"
                    );
                    let state_mismatch = prefill.stats[0] != 2
                        || prefill.stats[1] != 2 * u64::from(rows)
                        || prefill.stats[2] != (coverage[3] + coverage[4]) * capacity.slot_bytes()
                        || prefill.stats[3] != coverage[1] + coverage[2]
                        || prefill.gpu.read_ahead.stats[4] != expected_cancellations
                        || prefill.gpu.read_ahead.stats[5] != 1;
                    defects += usize::from(state_mismatch);
                    if let Err(error) = slots.policy.ledger().check() {
                        defects += 1;
                        println!(
                            "DEFECT prefill_span_ledger rows={rows} variant={variant} pinned={pinned} engines={engines} error={error:#}"
                        );
                    }
                    println!(
                        "{} prefill_span_coverage rows={rows} variant={variant} pinned={pinned} engines={engines} backed={backed} stats={:?} IO={:?} expected={coverage:?} expected_cancellations={expected_cancellations} ref_outside_NVTX=true",
                        if state_mismatch { "DEFECT" } else { "PASS" },
                        prefill.stats,
                        prefill.gpu.read_ahead.stats
                    );
                    slots.end_request()?;
                }
            }
        }
        ensure!(
            total_coverage[0] > 0
                && total_coverage[1] > 0
                && total_coverage[3] > 0
                && (host_complete || total_coverage[2] > 0 && total_coverage[4] > 0),
            "Runner FAIL prefill gate coverage={total_coverage:?} host_complete={host_complete}"
        );
        ensure!(
            placement_choices[0] > 0 && (host_complete || placement_choices[1] > 0),
            "Runner FAIL prefill placement coverage={placement_choices:?}"
        );
        ensure!(
            old_form_mismatches > 0,
            "Runner FAIL old global Lane8 control not detected"
        );
        println!(
            "PASS prefill_placement_move format={format:?} host_choices={} disk_choices={} bit_mismatches={defects} old_global_lane8_mismatches={old_form_mismatches}",
            placement_choices[0], placement_choices[1]
        );
        ensure!(defects == 0, "DEFECT prefill span cells={defects}");
        ensure!(
            format != crate::model_spec::ExpertFormat::Fp8W8a16 || ticket_control,
            "Runner FAIL native FP8 resident group ticket control not exercised"
        );
        println!(
            "PASS prefill_span_gate format={format:?} rows={row_cases:?} variants={variants:?} modes={modes:?} host_complete={host_complete} borrowed=true refill=true CPU_submit=true"
        );
        Ok(())
    }

    #[test]
    #[ignore = "authorized GPU window"]
    fn prefill_span_smoke_gpu() -> Result<()> {
        gate(
            &[17],
            &[11],
            &[(false, 1)],
            false,
            crate::model_spec::ExpertFormat::Bf16,
        )
    }

    #[test]
    #[ignore = "requires CUDA and FLYINGFISH_RUNTIME_DIR"]
    fn prefill_borrow_uses_disk_cpu_workers_gpu() -> Result<()> {
        let runtime = PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("prefill runtime missing")?,
        );
        let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
        let rows = 8;
        let fixture = inputs(3, rows);
        let mut capacity = capacity(
            geometry,
            rows as u32,
            false,
            2,
            true,
            crate::model_spec::ExpertFormat::Bf16,
        )?;
        capacity.host_blocks = geometry.layers * geometry.experts - capacity.slots_total();
        capacity.host_expert_bytes =
            u64::from(capacity.host_blocks + capacity.spare_blocks) * capacity.slot_bytes();
        capacity.disk_workers = 1;
        ensure!(capacity.disk_bytes == 0, "fixture has an initial disk tier");
        let initial = vec![(0..capacity.slots_per_layer[0]).collect::<Vec<_>>(); 2];
        let mut engine = Engine::load_moe_placed(
            &fixture,
            &runtime.join("borrow-disk"),
            &capacity,
            &initial,
            crate::experts::plan::Admission {
                budget_bytes_per_token: 2 * capacity.slot_bytes(),
            },
            2,
            8,
        )?;
        let oracle = Engine::load_moe_test(
            &fixture,
            &runtime.join("borrow-oracle"),
            8,
            crate::model_spec::ExpertFormat::Bf16,
        )?;
        let mut prefill = engine.moe_prefill.take().context("prefill missing")?;
        let mut slots = engine.moe_slots.take().context("slots missing")?;
        let mut decode = engine.moe.take().context("decode missing")?;
        ensure!(slots.disk_cpu.is_some(), "borrow has no disk CPU workers");
        slots.end_request()?;
        prefill.begin(&engine.device, &mut slots, rows as u32)?;
        ensure!(prefill.stats[5] > 0, "borrow introduced no disk victims");
        let input = engine.device.stream.clone_htod(&fixture.x)?;
        let span = prefill.span.as_ref().context("span missing")?;
        device_copy(
            &engine.device.stream,
            qwen::matrix(&input, &engine.device.stream, 0, rows, 128)?,
            span.hidden(&span.layout.normalized, 0, rows as u32)?,
        )?;
        let lengths = |cpu: &Cpu| {
            [
                cpu.choices.len(),
                cpu.rows.len(),
                cpu.experts.len(),
                cpu.assignments.len(),
                cpu.disk.len(),
            ]
        };
        let mut populated = [false; 5];
        let mut disk_choices = 0;
        for layer in 0..geometry.layers {
            prefill.ffn(
                &engine.device,
                &mut slots,
                &mut decode,
                layer,
                rows as u32,
                engine.moe_ffn_binding(layer as usize)?,
            )?;
            let expected = reference(
                &oracle,
                &fixture,
                layer,
                4,
                crate::cpu::expert_ffn::Form::Lane16,
                |_| Ok((prefill.plan.cpu().to_vec(), vec![(0..16).collect()])),
            )?;
            let span = prefill.span.as_ref().context("span missing")?;
            let mut actual = vec![bf16::ZERO; rows * 4 * 128];
            // SAFETY: the borrowed span owns all live contribution rows until refill.
            unsafe {
                copy::dtoh_async(
                    &mut actual,
                    span.contributions(0, rows as u32)?.ptr,
                    engine.device.stream.as_ref(),
                )?;
            }
            engine.device.stream.synchronize()?;
            for (choice, &expert) in expected.ids.iter().enumerate() {
                if prefill.plan.cpu().contains(&(expert as u32))
                    && slots.policy.ledger().tier(layer, expert as u32)? == Tier::Disk
                {
                    disk_choices += 1;
                    ensure!(
                        same_bits(
                            &actual[choice * 128..(choice + 1) * 128],
                            &expected.contributions[choice * 128..(choice + 1) * 128],
                            |x| u32::from(x.to_bits())
                        ),
                        "DEFECT borrowed disk contribution layer={layer} choice={choice}"
                    );
                }
            }
            let previous = lengths(&prefill.cpu);
            for (seen, size) in populated.iter_mut().zip(previous) {
                *seen |= size != 0;
            }
            let resident = (0..geometry.experts)
                .map(|expert| Ok(slots.policy.ledger().tier(layer, expert)? == Tier::Gpu))
                .collect::<Result<Vec<_>>>()?;
            let mut gpu_only = SpanPlan::new(
                &geometry,
                slots.catalogue.slot_bytes(),
                capacity.prefill_staging_slots,
                prefill.workers,
            )?;
            gpu_only.update(
                &prefill.counts,
                &resident,
                rows as u32,
                rows as u32,
                &SpanRates {
                    service: &prefill.service,
                    h2d_bytes_per_second: prefill.h2d_bytes_per_second,
                    cpu_row_limit: 0,
                },
            )?;
            ensure!(gpu_only.cpu().is_empty(), "second span retained CPU routes");
            prefill.cpu.prepare(
                &prefill.gpu,
                span,
                &slots,
                layer,
                (&gpu_only, &prefill.counts),
                decode.physical_half,
            )?;
            ensure!(
                lengths(&prefill.cpu) == [0; 5],
                "empty span after {previous:?} retained {:?}",
                lengths(&prefill.cpu)
            );
        }
        ensure!(
            populated == [true; 5],
            "missing live CPU state {populated:?}"
        );
        println!(
            "PASS prefill CPU cohort transition choices/rows/experts/assignments/disk cleared"
        );
        ensure!(
            disk_choices > 0,
            "fixture selected no borrowed disk CPU expert"
        );
        prefill.end(&engine.device, &mut slots)?;
        engine.device.stream.synchronize()?;
        slots.policy.ledger().check()?;
        slots.end_request()?;
        println!(
            "PASS prefill_borrow_disk initial_disk_bytes=0 disk_choices={disk_choices} contribution_bit_mismatches=0 refill=true"
        );
        Ok(())
    }

    #[test]
    #[ignore = "authorized GPU window"]
    fn prefill_span_gpu() -> Result<()> {
        gate(
            &[17, 263],
            &[3, 7, 11],
            &[(false, 1), (false, 2), (true, 1), (true, 2)],
            false,
            crate::model_spec::ExpertFormat::Bf16,
        )
    }

    #[test]
    #[ignore = "authorized GPU window"]
    fn prefill_borrow_host_gpu() -> Result<()> {
        gate(
            &[17],
            &[3, 7, 11],
            &[(false, 1), (false, 2), (true, 1), (true, 2)],
            true,
            crate::model_spec::ExpertFormat::Bf16,
        )
    }

    #[test]
    #[ignore = "GPU window and FLYINGFISH_RUNTIME_DIR required"]
    fn fp8_prefill_residency_gpu() -> Result<()> {
        gate(
            &[17, 263],
            &[3, 7, 11],
            &[(false, 1), (true, 2)],
            false,
            crate::model_spec::ExpertFormat::Fp8W8a16,
        )?;
        gate(
            &[17],
            &[3, 7, 11],
            &[(false, 1), (true, 2)],
            true,
            crate::model_spec::ExpertFormat::Fp8W8a16,
        )?;
        Ok(())
    }

    fn reference_order(
        engine: &mut Engine,
        ids: &[u32],
        chunk: usize,
    ) -> Result<(Vec<bf16>, Vec<f32>)> {
        engine.reset()?;
        engine
            .moe_slots
            .as_mut()
            .context("prefill order reference has no slots")?
            .begin_request(&vec![vec![1.0; 16]; 2])?;
        let mut hidden = Vec::new();
        for values in ids.chunks(chunk) {
            engine.state.set_sequence(
                &engine.device.stream,
                engine.position as u32,
                values.len() as u32,
                engine.workspace_rows as u32,
            )?;
            engine
                .device
                .stream
                .memcpy_htod(values, &mut engine.work.ids.slice_mut(..values.len()))?;
            engine
                .device
                .stream
                .memcpy_htod(&[engine.position as i32], &mut engine.work.position)?;
            engine.forward(
                values.len(),
                false,
                engine.position + values.len() == ids.len(),
                None,
            )?;
            hidden.extend(
                engine
                    .device
                    .stream
                    .clone_dtoh(&engine.work.x.slice(..values.len() * 128))?,
            );
            engine.position += values.len();
        }
        Ok((hidden, engine.decode_logits()?))
    }

    fn reference_cohorts(
        ids: &[i32],
        layer: u32,
        capacity: &Capacity,
    ) -> Result<(Vec<u32>, Vec<Vec<u32>>)> {
        let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
        ensure!(
            !ids.is_empty() && ids.len().is_multiple_of(geometry.top_k as usize),
            "order reference choices={} are not complete top_k={} rows",
            ids.len(),
            geometry.top_k
        );
        let layout = crate::experts::arena::SlotLayout::new(geometry, capacity)?;
        let borrowed = crate::experts::plan::span_borrow_slots(
            &reserves(geometry),
            capacity.slot_bytes(),
            capacity.span_rows,
            capacity.span_rows,
        )?;
        let mut resident = vec![false; geometry.experts as usize];
        for expert in 0..layout.slot_count(layer)? {
            let slot = layout.resident_slot(layer, expert)?.start / layout.slot_bytes();
            resident[expert as usize] = slot < (capacity.slots_total() - borrowed) as usize;
        }
        let mut counts = vec![0; geometry.experts as usize];
        for &expert in ids {
            ensure!(
                (0..geometry.experts as i32).contains(&expert),
                "order reference expert={expert} outside0..{}",
                geometry.experts
            );
            counts[expert as usize] += 1;
        }
        let mut plan = SpanPlan::new(
            &geometry,
            capacity.slot_bytes(),
            capacity.prefill_staging_slots,
            capacity.worker_count,
        )?
        .with_resident_group_size(resident_group_size(
            geometry,
            capacity,
            capacity.wave_rows,
        ))?;
        plan.update(
            &counts,
            &resident,
            u32::try_from(ids.len() / geometry.top_k as usize)?,
            capacity
                .wave_rows
                .min((ids.len() / geometry.top_k as usize) as u32),
            &SpanRates {
                service: &tier_service(capacity.worker_count)?,
                h2d_bytes_per_second: 1_000_000_000.0,
                cpu_row_limit: LANE16_ROWS,
            },
        )?;
        let mut cohorts = Vec::new();
        cohorts.extend(plan.resident_cohorts().map(<[u32]>::to_vec));
        cohorts.extend(
            plan.staged()
                .chunks(capacity.prefill_staging_slots as usize)
                .map(<[u32]>::to_vec),
        );
        Ok((plan.cpu().to_vec(), cohorts))
    }

    fn reference_layer_order(
        engine: &mut Engine,
        ids: &[u32],
        schedule: [usize; 3],
        placement: Option<&Capacity>,
    ) -> Result<(Vec<bf16>, Vec<f32>)> {
        use crate::backend::Operator as O;
        let [span_rows, chunk, wave] = schedule;
        ensure!(
            span_rows > 0
                && chunk > 0
                && wave > 0
                && chunk <= engine.workspace_rows
                && wave <= engine.workspace_rows,
            "order reference schedule={schedule:?} workspace={}",
            engine.workspace_rows
        );
        engine.reset()?;
        let mut fixture = tier_fixture(3, 8);
        let mut hidden = Vec::new();
        for (span_index, admitted) in ids.chunks(span_rows).enumerate() {
            let start = span_index * span_rows;
            let mut residual = Vec::new();
            for (index, values) in admitted.chunks(chunk).enumerate() {
                let step = engine.moe_wave(start + index * chunk, values.len())?;
                engine
                    .device
                    .stream
                    .memcpy_htod(values, &mut engine.work.ids.slice_mut(..values.len()))?;
                engine.run_operator(O::Embed, 0, step, &mut None)?;
                residual.extend(
                    engine
                        .device
                        .stream
                        .clone_dtoh(&engine.work.x.slice(..values.len() * 128))?,
                );
            }
            for layer in 0..engine.model_spec.layers.len() {
                let mut normalized = Vec::new();
                for base in (0..admitted.len()).step_by(chunk) {
                    let rows = chunk.min(admitted.len() - base);
                    let step = engine.moe_wave(start + base, rows)?;
                    engine.select_qwen_positions()?;
                    engine.device.stream.memcpy_htod(
                        &residual[base * 128..(base + rows) * 128],
                        &mut engine.work.x.slice_mut(..rows * 128),
                    )?;
                    engine.qwen_layer_begin(layer, step)?;
                    engine.run_operator(O::Norm, layer, step, &mut None)?;
                    engine.qwen_mixer(layer, step, &mut None)?;
                    engine.run_operator(O::PostNorm, layer, step, &mut None)?;
                    residual[base * 128..(base + rows) * 128].copy_from_slice(
                        &engine
                            .device
                            .stream
                            .clone_dtoh(&engine.work.x.slice(..rows * 128))?,
                    );
                    normalized.extend(
                        engine
                            .device
                            .stream
                            .clone_dtoh(&engine.work.n.slice(..rows * 128))?,
                    );
                }
                fixture.x = normalized;
                fixture.dims.rows = admitted.len();
                let ffn = reference(
                    engine,
                    &fixture,
                    layer as u32,
                    wave,
                    crate::cpu::expert_ffn::Form::Lane16,
                    |ids| match placement {
                        Some(capacity) => reference_cohorts(ids, layer as u32, capacity),
                        None => Ok((vec![], vec![(0..16).collect()])),
                    },
                )?;
                for base in (0..admitted.len()).step_by(wave) {
                    let rows = wave.min(admitted.len() - base);
                    let step = engine.moe_wave(start + base, rows)?;
                    engine.device.stream.memcpy_htod(
                        &residual[base * 128..(base + rows) * 128],
                        &mut engine.work.x.slice_mut(..rows * 128),
                    )?;
                    engine.device.stream.memcpy_htod(
                        &ffn.output[base * 128..(base + rows) * 128],
                        &mut engine.work.out.slice_mut(..rows * 128),
                    )?;
                    unsafe {
                        engine
                            .device
                            .stream
                            .launch_builder(&engine.ops.residual)
                            .arg(&mut engine.work.x)
                            .arg(&engine.work.out)
                            .arg(&((rows * 128) as i32))
                            .launch(flat(rows * 128))?;
                    }
                    engine.run_operator(O::NextNorm, layer, step, &mut None)?;
                    residual[base * 128..(base + rows) * 128].copy_from_slice(
                        &engine
                            .device
                            .stream
                            .clone_dtoh(&engine.work.x.slice(..rows * 128))?,
                    );
                }
            }
            for base in (0..admitted.len()).step_by(chunk) {
                let rows = chunk.min(admitted.len() - base);
                let mut step = engine.moe_wave(start + base, rows)?;
                engine.device.stream.memcpy_htod(
                    &residual[base * 128..(base + rows) * 128],
                    &mut engine.work.x.slice_mut(..rows * 128),
                )?;
                if start + base + rows == ids.len() {
                    step.head = Head::Last;
                }
                engine.run_operator(O::Head, 0, step, &mut None)?;
            }
            hidden.extend(residual);
        }
        let logits = engine
            .device
            .stream
            .clone_dtoh(&engine.work.logits.slice(..32))?;
        Ok((hidden, logits.into_iter().map(bf16::to_f32).collect()))
    }

    #[test]
    #[ignore = "authorized GPU window"]
    fn prefill_layer_order_gpu() -> Result<()> {
        let runtime = PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR")
                .context("prefill order gate runtime missing")?,
        );
        let fixture = tier_fixture(3, 8);
        let ids = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3];
        let mut oracle = Engine::load_moe_test(
            &fixture,
            &runtime.join("order-reference"),
            8,
            crate::model_spec::ExpertFormat::Bf16,
        )?;
        let baseline = reference_order(&mut oracle, &ids, 8)?;
        let repeated = reference_order(&mut oracle, &ids, 8)?;
        ensure!(
            same_bits(&baseline.0, &repeated.0, |x| u32::from(x.to_bits()))
                && same_bits(&baseline.1, &repeated.1, f32::to_bits),
            "Runner FAIL prefill order same-form repeat differs"
        );
        let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
        let capacities = [
            capacity(
                geometry,
                17,
                false,
                2,
                false,
                crate::model_spec::ExpertFormat::Bf16,
            )?,
            capacity(
                geometry,
                8,
                false,
                2,
                false,
                crate::model_spec::ExpertFormat::Bf16,
            )?,
        ];
        let mut floor_cases = Vec::new();
        for chunk in [1, 4, 2] {
            let other = reference_order(&mut oracle, &ids, chunk)?;
            let repeat = reference_order(&mut oracle, &ids, chunk)?;
            floor_cases.push((format!("chunk{chunk}"), other, repeat));
        }
        let mut wide = Engine::load_moe_test(
            &fixture,
            &runtime.join("order-reference-wide"),
            16,
            crate::model_spec::ExpertFormat::Bf16,
        )?;
        floor_cases.push((
            "chunk16".into(),
            reference_layer_order(&mut wide, &ids, [16, 16, 4], None)?,
            reference_layer_order(&mut wide, &ids, [16, 16, 4], None)?,
        ));
        for capacity in &capacities {
            for wave in [2, 8] {
                let schedule = [capacity.span_rows as usize, 8, wave];
                floor_cases.push((
                    format!("span{}-wave{wave}", capacity.span_rows),
                    reference_layer_order(&mut oracle, &ids, schedule, Some(capacity))?,
                    reference_layer_order(&mut oracle, &ids, schedule, Some(capacity))?,
                ));
            }
        }
        let mut floor = [0.0f64; 2];
        for (case, other, repeat) in floor_cases {
            ensure!(
                same_bits(&other.0, &repeat.0, |x| u32::from(x.to_bits()))
                    && same_bits(&other.1, &repeat.1, f32::to_bits),
                "Runner FAIL prefill floor reference repeat differs case={case}"
            );
            let (hidden, _) = crate::verify::max_abs_rmse(
                &format!("moe.prefill.order.{case}.hidden"),
                &baseline.0,
                &other.0,
            )?;
            let (logits, _) = crate::verify::max_abs_rmse(
                &format!("moe.prefill.order.{case}.logits"),
                &baseline.1,
                &other.1,
            )?;
            floor[0] = floor[0].max(hidden);
            floor[1] = floor[1].max(logits);
            println!(
                "PASS prefill_order_floor_cell case={case} hidden_max_abs={hidden} logits_max_abs={logits} same_form_bitwise=true ref_outside_NVTX=true"
            );
        }
        println!(
            "PASS prefill_order_reference rows=17 chunks=8,4,1,2,16 waves=4,2,8 reference_cells=8 hidden_floor={} logits_floor={} same_form_bitwise=true",
            floor[0], floor[1]
        );
        let mut identities = Vec::new();
        for capacity in &capacities {
            let schedule = [capacity.span_rows as usize, 8, 4];
            let expected = reference_layer_order(&mut oracle, &ids, schedule, Some(capacity))?;
            let repeated = reference_layer_order(&mut oracle, &ids, schedule, Some(capacity))?;
            ensure!(
                same_bits(&expected.0, &repeated.0, |x| u32::from(x.to_bits()))
                    && same_bits(&expected.1, &repeated.1, f32::to_bits),
                "Runner FAIL same-order reference repeat differs span_rows={}",
                capacity.span_rows
            );
            crate::verify::max_abs_rmse(
                &format!("moe.prefill.order.repeat.{}.hidden", capacity.span_rows),
                &expected.0,
                &repeated.0,
            )?;
            crate::verify::max_abs_rmse(
                &format!("moe.prefill.order.repeat.{}.logits", capacity.span_rows),
                &expected.1,
                &repeated.1,
            )?;
            println!(
                "PASS prefill_order_identity_reference span_rows={} chunk=8 wave=4 hidden_words={} logits_words={} same_form_bitwise=true ref_outside_NVTX=true",
                capacity.span_rows,
                expected.0.len(),
                expected.1.len()
            );
            identities.push(expected);
        }
        let mut defects = 0;
        for (capacity, identity) in capacities.iter().zip(&identities) {
            let span_rows = capacity.span_rows;
            let mut engine = Engine::load_moe_placed(
                &fixture,
                &runtime.join(format!("order-candidate-{span_rows}")),
                capacity,
                &[vec![0, 1, 2, 3], vec![0, 1, 2, 3]],
                crate::experts::plan::Admission {
                    budget_bytes_per_token: 2 * capacity.slot_bytes(),
                },
                2,
                8,
            )?;
            engine.closure.freeze_fixed()?;
            engine.closure.ready(Instant::now())?;
            engine.reset()?;
            let mut hidden = Vec::new();
            {
                let _range = crate::backend::cuda::profile::Range::new(
                    cfg!(feature = "cuda"),
                    c"engine_moe_layer_order",
                );
                engine.prefill_chunks(&ids, None, 0, |engine, values| {
                    hidden.extend(
                        engine
                            .device
                            .stream
                            .clone_dtoh(&engine.work.x.slice(..values.len() * 128))?,
                    );
                    Ok(())
                })?;
                engine.device.stream.synchronize()?;
            }
            let logits = engine.decode_logits()?;
            crate::verify::max_abs_rmse(
                &format!("moe.prefill.order.identity.{span_rows}.hidden"),
                &identity.0,
                &hidden,
            )?;
            crate::verify::max_abs_rmse(
                &format!("moe.prefill.order.identity.{span_rows}.logits"),
                &identity.1,
                &logits,
            )?;
            let identity_hidden = identity
                .0
                .iter()
                .zip(&hidden)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let identity_logits = identity
                .1
                .iter()
                .zip(&logits)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let identity_pass = identity_hidden == 0 && identity_logits == 0;
            println!(
                "{} prefill_order_identity span_rows={span_rows} chunk=8 wave=4 hidden_bit_mismatches={identity_hidden} logits_bit_mismatches={identity_logits} hidden_words={} logits_words={} ref_outside_NVTX=true",
                if identity_pass { "PASS" } else { "DEFECT" },
                hidden.len(),
                logits.len()
            );
            let (hidden_error, _) = crate::verify::max_abs_rmse(
                &format!("moe.prefill.order.candidate.{span_rows}.hidden"),
                &baseline.0,
                &hidden,
            )?;
            let (logits_error, _) = crate::verify::max_abs_rmse(
                &format!("moe.prefill.order.candidate.{span_rows}.logits"),
                &baseline.1,
                &logits,
            )?;
            let hidden_bitwise = same_bits(&baseline.0, &hidden, |x| u32::from(x.to_bits()));
            let logits_bitwise = same_bits(&baseline.1, &logits, f32::to_bits);
            let drains = engine
                .moe_prefill
                .as_ref()
                .context("prefill order has no executor")?
                .gpu
                .read_ahead
                .stats[5];
            let spans = ids.len().div_ceil(span_rows as usize);
            let pass = (if floor[0] == 0.0 {
                hidden_bitwise
            } else {
                hidden_error <= floor[0]
            }) && (if floor[1] == 0.0 {
                logits_bitwise
            } else {
                logits_error <= floor[1]
            }) && engine.position == ids.len()
                && engine.committed_prefix_ids == ids
                && engine.pending_token.is_some()
                && drains == spans as u64;
            defects += usize::from(!pass || !identity_pass);
            println!(
                "{} prefill_layer_order rows=17 span_rows={span_rows} spans={spans} last_span_rows={} drains={drains} layers=2 GDN=true attention_d256=true rope_kv=false hidden_max_abs={hidden_error} hidden_floor={} logits_max_abs={logits_error} logits_floor={} hidden_bitwise={hidden_bitwise} logits_bitwise={logits_bitwise} ref_outside_NVTX=true",
                if pass { "PASS" } else { "DEFECT" },
                ids.len() - (spans - 1) * span_rows as usize,
                floor[0],
                floor[1]
            );
        }
        ensure!(
            defects == 0,
            "DEFECT prefill layer order or sequence/drain boundary cells={defects}"
        );
        Ok(())
    }
}
