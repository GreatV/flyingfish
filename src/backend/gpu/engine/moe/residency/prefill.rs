//! Layer-major prefill over borrowed expert slots.
use super::*;
use crate::backend::gpu::ops::moe::combine::MoeCombineRouted;
use crate::backend::gpu::ops::moe::prefill::LANE16_ROWS;
use crate::backend::gpu::ops::moe::prefill::MoePrefillContribute;
use crate::backend::gpu::ops::moe::prefill::MoePrefillFinish;
use crate::backend::gpu::ops::moe::prefill::PrefillOps;
use crate::backend::gpu::ops::moe::prefill::arithmetic_mask;
#[cfg(test)]
use crate::backend::gpu::ops::moe::prefill::prefill_scratch_bytes;
use crate::backend::gpu::ops::moe::prefill::prefill_scratch_bytes_mixed_with_boundary;
use crate::experts::{
    plan::{Capacity, Reserves, ServiceTable},
    span::{SpanPlan, SpanRates, StagingLeases},
};
use crate::generate::prefill::ExpertSpanLayout;
use std::fmt::Write;
use std::ops::Range;

mod prefetch;
pub(in crate::backend::gpu) use prefetch::ReadAhead;
mod run;
mod schedule;
mod workers;
use workers::device_copy;

fn resident_group_size(geometry: ExpertGeometry, capacity: &Capacity, wave_rows: u32) -> u32 {
    use crate::backend::gpu::ops::moe::prefill::W8A16_TILE_ROWS;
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

fn finish_wave_rows(
    geometry: ExpertGeometry,
    capacity: &Capacity,
    routed_wave_rows: u32,
    has_moe_ffn: bool,
    flint: bool,
    any_selected: bool,
) -> usize {
    if has_moe_ffn && !flint && !any_selected && super::is_all_resident(geometry, capacity) {
        routed_wave_rows as usize
    } else {
        capacity.wave_rows as usize
    }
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
            crate::backend::gpu::copy::dtoh_async(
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
            crate::backend::gpu::copy::dtoh_async(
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
            crate::backend::gpu::copy::htod_async(
                gu,
                &self.host_gate_up.as_slice()?[..words],
                stream.as_ref(),
            )?;
            crate::backend::gpu::copy::htod_async(
                down,
                &self.host_down.as_slice()?[..words],
                stream.as_ref(),
            )?;
            crate::backend::gpu::copy::htod_async(
                valid,
                &self.host_valid.as_slice()?[..words],
                stream.as_ref(),
            )?;
            crate::backend::gpu::copy::htod_async(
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

pub(in crate::backend::gpu::engine) struct Prefill {
    geometry: ExpertGeometry,
    shared_intermediate: u32,
    pub(in crate::backend::gpu::engine) capacity: Capacity,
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

pub(in crate::backend::gpu::engine) fn peer_prefill_bytes(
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
            n.checked_add(crate::backend::gpu::ops::moe::prefill::stage_device_bytes() as usize)
        })
        .context("peer prefill byte reserve overflow")
}

/// CPU workspace rows/choices, constrained expert rows, and measured expert rows.
pub(in crate::backend::gpu::engine) fn cpu_bound(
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

#[cfg(test)]
mod tests;
