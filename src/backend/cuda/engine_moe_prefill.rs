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
#[path = "engine_moe_prefill_tests.rs"]
mod tests;
