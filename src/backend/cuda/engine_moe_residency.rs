//! Native expert DMA ownership and the CPU residency runtime.
use super::*;
use crate::backend::gpu::{CudaFunction, CudaStream};
use crate::experts::{
    arena::{BlockLease, WriteClaim},
    catalogue::ExpertCatalogue,
    disk::{DiskExperts, DiskReader},
    plan::Tier,
    runtime::{MoveSource, PlannedAdmit, PromptMove, Residency},
};
use half::bf16;
use std::cell::RefCell;

#[path = "engine_moe_prefill.rs"]
mod prefill;
pub(in crate::backend::cuda::engine) use prefill::Prefill;
pub(super) use prefill::{cpu_bound, peer_prefill_bytes};
#[path = "engine_moe_residency_io.rs"]
mod io;
#[path = "engine_moe_residency_load.rs"]
mod load;
#[path = "engine_moe_residency_runtime.rs"]
mod runtime;

#[derive(Clone)]
pub(in crate::backend::cuda) struct Ticket {
    pub(in crate::backend::cuda) id: u64,
    pub(in crate::backend::cuda) event: Arc<CudaEvent>,
}

pub(in crate::backend::cuda) struct Events {
    pool: Vec<Arc<CudaEvent>>,
    ids: Vec<u64>,
    epoch: u64,
    cursor: usize,
}

fn event_index(id: u64, ids: &[u64]) -> Result<usize> {
    ensure!(id > 0 && !ids.is_empty(), "invalid expert event id={id}");
    let index = ((id - 1) % ids.len() as u64) as usize;
    ensure!(
        ids[index] == id,
        "stale expert event id={id} current={} index={index}",
        ids[index]
    );
    Ok(index)
}

impl Events {
    pub(in crate::backend::cuda) fn new(context: &Arc<CudaContext>, count: usize) -> Result<Self> {
        ensure!(count > 0, "empty expert event pool");
        Ok(Self {
            pool: (0..count)
                .map(|_| Ok(Arc::new(context.new_event(None)?)))
                .collect::<Result<_>>()?,
            ids: vec![0; count],
            epoch: 0,
            cursor: 0,
        })
    }

    fn claim(&mut self) -> Result<Ticket> {
        let index = (0..self.pool.len())
            .map(|offset| (self.cursor + offset) % self.pool.len())
            .find(|&index| Arc::strong_count(&self.pool[index]) == 1)
            .context("expert event pool has no unowned handle")?;
        self.epoch = self
            .epoch
            .checked_add(1)
            .context("expert event epoch overflow")?;
        let id = self
            .epoch
            .checked_mul(self.pool.len() as u64)
            .and_then(|base| base.checked_add(index as u64 + 1))
            .context("expert event id overflow")?;
        self.ids[index] = id;
        self.cursor = (index + 1) % self.pool.len();
        Ok(Ticket {
            id,
            event: self.pool[index].clone(),
        })
    }

    pub(in crate::backend::cuda) fn record(&mut self, stream: &Arc<CudaStream>) -> Result<Ticket> {
        let ticket = self.claim()?;
        ticket.event.record(stream)?;
        Ok(ticket)
    }

    pub(in crate::backend::cuda) fn wait(&self, stream: &Arc<CudaStream>, id: u64) -> Result<()> {
        let index = event_index(id, &self.ids)?;
        ensure!(
            Arc::strong_count(&self.pool[index]) > 1,
            "expert event id={id} has no lifetime owner"
        );
        stream.wait(&self.pool[index])?;
        Ok(())
    }
}

pub(in crate::backend::cuda) struct Reader {
    pub(in crate::backend::cuda) disk: DiskReader,
    pub(in crate::backend::cuda) context: Arc<CudaContext>,
    registrations: Vec<u64>,
    unfenced: Vec<Option<Arc<CudaStream>>>,
    pub(in crate::backend::cuda) copied: Vec<Option<Ticket>>,
    catalogue: Option<Arc<ExpertCatalogue>>,
    ranges: Vec<Vec<(u64, crate::experts::catalogue::NativeRange)>>,
    chunk_bytes: u64,
}

fn submit_disk_copies(
    guard: &crate::experts::disk::SlotLease<'_>,
    destination: u64,
    stream: &CudaStream,
) -> Result<()> {
    let base = guard.bytes_ptr();
    let slices = guard.disk_slices()?;
    for &(offset, len, packed) in &slices {
        ensure!(
            len > 0
                && offset.checked_add(len).is_some()
                && packed
                    .checked_add(len)
                    .and_then(|end| destination.checked_add(end as u64))
                    .is_some(),
            "invalid expert disk DMA span"
        );
    }
    for (offset, len, packed) in slices {
        // SAFETY: the registered ring stays leased until the caller records the copy event.
        unsafe {
            copy::htod_raw(
                destination + packed as u64,
                base.add(offset).cast(),
                len,
                stream,
            )?;
        }
    }
    Ok(())
}

#[derive(Default)]
struct HostUse {
    claim: Option<WriteClaim>,
    pending: Option<Arc<CudaStream>>,
    incomplete_write: bool,
    event: Option<Ticket>,
    staged: Option<usize>,
}

struct Stage {
    values: PinnedHostSlice<bf16>,
    pending: Option<Arc<CudaStream>>,
    event: Option<Ticket>,
    destination: Option<u32>,
}

pub(in crate::backend::cuda::engine) struct Transfers {
    host: Option<Arc<HostBlocks>>,
    backing: Option<BlockLease>,
    host_use: Vec<RefCell<HostUse>>,
    stages: Vec<RefCell<Stage>>,
    #[cfg(test)]
    fail_write_record: bool,
    h2d_cursor: usize,
    d2h_cursor: usize,
    per_direction: usize,
    h2d: Arc<CudaStream>,
    d2h: Arc<CudaStream>,
    pinned: bool,
}

#[derive(Default)]
struct Physical {
    pointer: u64,
    copy: Option<Ticket>,
    reader: Option<Ticket>,
    waited: bool,
    quarantined: bool,
}

pub(super) struct Load<'a> {
    pub capacity: &'a crate::experts::plan::Capacity,
    pub admission: crate::experts::plan::Admission,
    pub initial: &'a [Vec<u32>],
    pub catalogue: Arc<ExpertCatalogue>,
    pub directory: &'a Path,
    pub engines: u32,
    pub disk_depth: u32,
    pub max_rows: u32,
    pub swiglu_rounding: crate::model_spec::SwigluRounding,
    pub swiglu_limit: f32,
    pub routed_weight: crate::model_spec::RoutedWeightBoundary,
}

struct PeerSlots {
    gpu0_layers: u32,
    upload: Arc<CudaStream>,
    gate_up: CudaSlice<u64>,
    down: CudaSlice<u64>,
    valid: CudaSlice<u32>,
    generation: CudaSlice<u64>,
    synced: CudaEvent,
    publish: CudaFunction,
}

/// Planted faults of the shared pool wave.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::backend::cuda::engine) enum PoolControl {
    None,
    Misindex,
    SkipReaderWait,
    FailSecondUpload,
}

#[cfg(test)]
#[derive(Clone, Debug)]
pub(in crate::backend::cuda::engine) struct RouteStamp {
    pub layer: u32,
    pub rows: u32,
    pub experts: Vec<u32>,
}

pub(in crate::backend::cuda) struct Slots {
    pub storage: super::super::super::weights::ExpertStorage,
    gate_up: CudaSlice<u64>,
    down: CudaSlice<u64>,
    valid: CudaSlice<u32>,
    generation: CudaSlice<u64>,
    peer: Option<PeerSlots>,
    pub published: Vec<u64>,
    policy: Residency,
    catalogue: Arc<ExpertCatalogue>,
    disk: Option<Reader>,
    transfers: Transfers,
    events: Events,
    pub(super) refill: CudaEvent,
    physical: Vec<Physical>,
    streamed: Vec<bool>,
    pool: Vec<Physical>,
    leased: Vec<(u32, usize)>,
    leased_namespace: Option<(Arc<ExpertCatalogue>, u32)>,
    publish: CudaFunction,
    routes: Vec<crate::experts::runtime::Route>,
    host_weights: Vec<ExpertWeights>,
    moves: Vec<PromptMove>,
    readers: Vec<u32>,
    disk_cpu: Option<DiskExperts>,
    pending_admits: Vec<PlannedAdmit>,
    reserved_blocks: Vec<u32>,
    pub request_open: bool,
    #[cfg(test)]
    route_tape: Option<Vec<RouteStamp>>,
    #[cfg(test)]
    pending_reads: u64,
    #[cfg(test)]
    delay_request: bool,
    #[cfg(test)]
    pub(in crate::backend::cuda::engine) pool_control: PoolControl,
}

#[cfg(feature = "cuda")]
fn validate_fp16_expert_weights(
    reader: &DiskReader,
    catalogue: &ExpertCatalogue,
    layers: std::ops::Range<u32>,
    layout: &crate::experts::catalogue::Fp8Slot,
) -> Result<()> {
    let geometry = catalogue.geometry();
    for layer in layers {
        let checkpoint_layer = geometry
            .first_layer
            .checked_add(layer)
            .context("expert layer overflows")?;
        for expert in 0..geometry.experts {
            let index = reader.read_expert(layer, expert, catalogue, catalogue.slot_bytes())?;
            let guard = reader.values(index)?;
            let words = guard.values();
            // The guarded logical slot contains all native E4M3 codes and BF16 scales.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    words.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(words),
                )
            };
            let part = |r: &std::ops::Range<u64>| -> Result<&[u8]> {
                bytes
                    .get(usize::try_from(r.start)?..usize::try_from(r.end)?)
                    .context("expert projection range outside native slot")
            };
            for (role, codes, scales, cols) in [
                (
                    "gate_proj",
                    &layout.gate,
                    &layout.gate_scale,
                    geometry.hidden,
                ),
                ("up_proj", &layout.up, &layout.up_scale, geometry.hidden),
                (
                    "down_proj",
                    &layout.down,
                    &layout.down_scale,
                    geometry.intermediate,
                ),
            ] {
                let name = format!("layers.{checkpoint_layer}.mlp.experts.{expert}.{role}.weight");
                crate::numerics::fp8::validate_fp16_rows(
                    &name,
                    part(codes)?,
                    part(scales)?,
                    cols as usize,
                )?;
            }
        }
    }
    Ok(())
}

fn check_publish(
    experts: u32,
    incoming: u32,
    victim: Option<u32>,
    gu: u64,
    down: u64,
    generation: u64,
    previous: u64,
) -> Result<()> {
    ensure!(
        experts > 0
            && experts <= i32::MAX as u32
            && incoming < experts
            && victim.is_none_or(|victim| victim < experts && victim != incoming),
        "expert publication bounds: experts={experts} incoming={incoming} victim={victim:?}"
    );
    ensure!(
        gu > 0 && down > 0 && gu.is_multiple_of(16) && down.is_multiple_of(16) && generation > 0,
        "expert publication pointer/generation: gu={gu:#x} down={down:#x} generation={generation}"
    );
    ensure!(
        previous < generation,
        "expert publication epoch: incoming={incoming} previous={previous} generation={generation}"
    );
    Ok(())
}

fn check_lifetime(expected: [Option<u64>; 2], owned: [Option<u64>; 2]) -> Result<()> {
    ensure!(
        expected == owned,
        "expert slot lifetime differs: residency={expected:?} backend={owned:?}"
    );
    Ok(())
}

#[cfg(test)]
pub(in crate::backend::cuda::engine) fn delay_stream(stream: &Arc<CudaStream>) -> Result<()> {
    unsafe extern "C" fn delay(_: *mut std::ffi::c_void) {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    stream.context().bind_to_thread()?;
    // SAFETY: the callback uses no CUDA/HIP API, shared data, or outstanding device work.
    unsafe { crate::backend::cuda::launch_host_func(stream, delay, std::ptr::null_mut()) }
}

#[cfg(test)]
pub(in crate::backend::cuda::engine) fn group_route_stamps(
    stamps: &[RouteStamp],
    layers: u32,
    experts: u32,
    top_k: u32,
) -> Result<Vec<Vec<(u32, u32)>>> {
    let width = layers as usize;
    let k = top_k as usize;
    ensure!(width > 0 && k > 0, "empty route grouping");
    let mut index = 0usize;
    let mut tokens = Vec::new();
    while index < stamps.len() {
        ensure!(
            index + width <= stamps.len(),
            "truncated route chunk at {index} of {}",
            stamps.len()
        );
        let rows = stamps[index].rows;
        ensure!(rows > 0, "empty route chunk");
        for layer in 0..width {
            let stamp = &stamps[index + layer];
            ensure!(
                stamp.layer == layer as u32
                    && stamp.rows == rows
                    && stamp.experts.len() == rows as usize * k,
                "route chunk layer={layer} recorded_layer={} rows={} ids={} expected_rows={rows}",
                stamp.layer,
                stamp.rows,
                stamp.experts.len()
            );
            ensure!(
                stamp.experts.iter().all(|&expert| expert < experts),
                "route id outside 0..{experts}"
            );
        }
        for row in 0..rows as usize {
            let mut token = Vec::with_capacity(width * k);
            for layer in 0..width {
                let start = row * k;
                for &expert in &stamps[index + layer].experts[start..start + k] {
                    token.push((layer as u32, expert));
                }
            }
            tokens.push(token);
        }
        index += width;
    }
    Ok(tokens)
}

#[cfg(test)]
#[path = "engine_moe_residency_tests.rs"]
mod tests;
