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

impl Reader {
    fn new(
        device: &Device,
        portable: bool,
        disk: DiskReader,
        catalogue: &Arc<ExpertCatalogue>,
    ) -> Result<Self> {
        let slots = disk.ring_slots() as usize;
        let mut reader = Self {
            disk,
            context: device.ctx.clone(),
            registrations: Vec::with_capacity(slots),
            copied: vec![None; slots],
            unfenced: vec![None; slots],
            catalogue: Some(catalogue.clone()),
            ranges: Vec::new(),
            chunk_bytes: catalogue.slot_bytes(),
        };
        reader.register_ring(portable)?;
        Ok(reader)
    }

    fn register_ring(&mut self, portable: bool) -> Result<()> {
        self.context.bind_to_thread()?;
        #[cfg(feature = "cuda")]
        let flags = if portable {
            cudarc::driver::sys::CU_MEMHOSTREGISTER_PORTABLE
        } else {
            0
        };
        let spans = self.disk.ring_spans();
        ensure!(
            spans.len() == self.copied.len(),
            "expert ring registration lost a slot"
        );
        for (slot, (address, bytes)) in spans.into_iter().enumerate() {
            ensure!(
                !self.registrations.contains(&address),
                "disk ring registration repeated address={address:#x}"
            );
            // SAFETY: the reader owns every stable ring allocation through unregister.
            #[cfg(feature = "cuda")]
            let result = unsafe {
                cudarc::driver::sys::cuMemHostRegister_v2(
                    address as *mut std::ffi::c_void,
                    bytes,
                    flags,
                )
                .result()
            };
            #[cfg(feature = "rocm")]
            let result = unsafe { self.context.register_host(address, bytes, portable) };
            result
                .with_context(|| format!("register expert disk ring: slot={slot} bytes={bytes}"))?;
            self.registrations.push(address);
        }
        Ok(())
    }

    fn guarded_copy(
        &mut self,
        ring: u32,
        sender: &Arc<CudaStream>,
        ticket: Ticket,
        operation: impl FnOnce(&crate::experts::disk::SlotLease<'_>, &Ticket) -> Result<()>,
    ) -> Result<()> {
        let index = ring as usize;
        let pending = self
            .copied
            .get_mut(index)
            .context("disk DMA slot out of range")?;
        ensure!(
            pending.is_none() && self.unfenced[index].is_none(),
            "disk DMA slot is still owned"
        );
        let mut guard = self.disk.values(ring)?;
        let result = operation(&guard, &ticket).and_then(|()| guard.mark_copied(ticket.id));
        match result {
            Ok(()) => {
                *pending = Some(ticket);
                Ok(())
            }
            Err(error) => {
                if let Err(drain) = sender.synchronize() {
                    self.unfenced[index] = Some(sender.clone());
                    // Keeping the slot Guarded prevents any subsequent read into it.
                    std::mem::forget(guard);
                    return Err(error.context(format!(
                        "disk DMA slot {ring} quarantined after drain failed: {drain}"
                    )));
                }
                Err(error)
            }
        }
    }

    pub(in crate::backend::cuda) fn validate(&self, layer: u32, item: u32) -> Result<()> {
        if let Some(catalogue) = &self.catalogue {
            catalogue.range(layer, item)?;
            return Ok(());
        }
        let ranges = self
            .ranges
            .get(layer as usize)
            .context("disk layer outside range table")?;
        ensure!(
            item == 0 && !ranges.is_empty(),
            "disk layer={layer} item={item} has no native ranges"
        );
        Ok(())
    }

    fn reclaim_completed(&mut self) -> Result<()> {
        for (slot, event) in self.copied.iter_mut().enumerate() {
            let complete = if let Some(ticket) = event.as_ref() {
                ticket.event.try_is_complete()?
            } else {
                false
            };
            if complete {
                let completed = event.as_ref().context("expert ring event disappeared")?;
                self.disk.reclaim(slot as u32, completed.id)?;
                *event = None;
            }
        }
        Ok(())
    }

    fn sync_oldest(&mut self) -> Result<()> {
        let (slot, _) = self
            .copied
            .iter()
            .enumerate()
            .filter(|(_, event)| event.is_some())
            .min_by_key(|(_, event)| event.as_ref().map(|ticket| ticket.id))
            .context("expert disk ring has no slots")?;
        let event = self.copied[slot]
            .as_ref()
            .context("expert disk ring event missing")?;
        event.event.synchronize()?;
        self.disk.reclaim(slot as u32, event.id)?;
        self.copied[slot] = None;
        Ok(())
    }

    fn free_slots(&self) -> usize {
        (0..self.copied.len())
            .filter(|&slot| self.disk.slot_is_free(slot))
            .count()
    }

    /// Fills `experts` into free ring slots. The caller submits their HtoD copies afterwards.
    pub(in crate::backend::cuda) fn read_layer(
        &mut self,
        layer: u32,
        experts: &[u32],
    ) -> Result<Vec<u32>> {
        ensure!(
            !experts.is_empty(),
            "layer {layer} disk read has no experts"
        );
        ensure!(
            experts.len() <= self.copied.len(),
            "layer {layer} has {} disk experts; the ring holds {}",
            experts.len(),
            self.copied.len()
        );
        self.reclaim_completed()?;
        while self.free_slots() < experts.len() {
            self.sync_oldest()?;
        }
        let catalogue = self
            .catalogue
            .clone()
            .context("disk layer read has no catalogue")?;
        self.disk.read_experts(layer, experts, &catalogue)
    }

    pub(in crate::backend::cuda) fn read(&mut self, layer: u32, item: u32) -> Result<u32> {
        self.reclaim_completed()?;
        if self.copied.iter().all(Option::is_some) {
            self.sync_oldest()?;
        }
        if let Some(catalogue) = &self.catalogue {
            return self
                .disk
                .read_expert(layer, item, catalogue, self.chunk_bytes);
        }
        ensure!(item == 0, "dense disk read item={item} must be 0");
        let ranges = self
            .ranges
            .get(layer as usize)
            .context("dense disk layer outside range table")?;
        self.disk.read_ranges(ranges, self.chunk_bytes)
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        for ticket in self.copied.iter().flatten() {
            self.context.record_err(ticket.event.synchronize());
        }
        let completion = self.context.synchronize();
        let primary_drained = completion.is_ok();
        self.context.record_err(completion);
        self.disk.release_registered_ring(|slot, address| {
            if slot >= self.registrations.len() {
                return true;
            }
            if let Some(sender) = &self.unfenced[slot] {
                let completion = sender.synchronize();
                let drained = completion.is_ok();
                sender.context().record_err(completion);
                if !drained {
                    return false;
                }
            }
            if !primary_drained {
                return false;
            }
            let bound = self.context.bind_to_thread();
            let current = bound.is_ok();
            self.context.record_err(bound);
            if !current {
                return false;
            }
            #[cfg(feature = "cuda")]
            let result = unsafe {
                cudarc::driver::sys::cuMemHostUnregister(address as *mut std::ffi::c_void).result()
            };
            #[cfg(feature = "rocm")]
            let result = unsafe { self.context.unregister_host(address) };
            let released = result.is_ok();
            self.context.record_err(result);
            released
        });
    }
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

impl Transfers {
    fn new(
        device: &Device,
        storage: &super::super::super::weights::ExpertStorage,
        pinned: bool,
        engines: u32,
        backing_blocks: u32,
    ) -> Result<Self> {
        ensure!(
            engines > 0,
            "expert copies require at least one measured copy engine"
        );
        let host = storage.host().cloned();
        ensure!(
            !pinned || host.is_some(),
            "pinned expert plan has no host arena"
        );
        let host_use = (0..host.as_ref().map_or(0, |arena| arena.blocks()))
            .map(|_| RefCell::new(HostUse::default()))
            .collect();
        let elements = storage.layout().slot_bytes() / 2;
        let per_direction = engines.min(2) as usize;
        let stages = if !pinned && host.is_some() {
            2 * per_direction
        } else {
            0
        };
        let backing = if backing_blocks == 0 {
            None
        } else {
            Some(
                host.as_ref()
                    .context("immutable expert backing has no arena")?
                    .lease(&(0..backing_blocks).collect::<Vec<_>>())?,
            )
        };
        Ok(Self {
            host,
            backing,
            host_use,
            stages: (0..stages)
                .map(|_| {
                    Ok(RefCell::new(Stage {
                        values: pinned_zeros(&device.ctx, elements)?,
                        pending: None,
                        event: None,
                        destination: None,
                    }))
                })
                .collect::<Result<_>>()?,
            #[cfg(test)]
            fail_write_record: false,
            h2d_cursor: 0,
            d2h_cursor: per_direction,
            per_direction,
            h2d: device.upload.clone(),
            d2h: if engines >= 2 {
                device.ctx.new_stream()?
            } else {
                device.upload.clone()
            },
            pinned,
        })
    }

    fn drain(pending: &mut Option<Arc<CudaStream>>) -> Result<()> {
        if let Some(stream) = pending.as_ref() {
            stream
                .synchronize()
                .context("drain unfenced expert host DMA")?;
            *pending = None;
        }
        Ok(())
    }

    fn arm(&self, block: u32, staging: Option<usize>, stream: &Arc<CudaStream>) -> Result<()> {
        let mut usage = self.host_use[block as usize].borrow_mut();
        Self::drain(&mut usage.pending)?;
        if let Some(index) = staging {
            let mut stage = self.stages[index].borrow_mut();
            Self::drain(&mut stage.pending)?;
            stage.pending = Some(stream.clone());
        }
        usage.pending = Some(stream.clone());
        Ok(())
    }

    fn flush_stage(&self, index: usize) -> Result<()> {
        let mut stage = self
            .stages
            .get(index)
            .context("expert staging index outside allocation")?
            .borrow_mut();
        Self::drain(&mut stage.pending)?;
        if let Some(event) = stage.event.as_ref() {
            event.event.synchronize()?;
        }
        if let Some(block) = stage.destination.take() {
            let mut target = self.host_use[block as usize].borrow_mut();
            target
                .claim
                .as_mut()
                .context("staged expert write-back has no writer claim")?
                .slice()?
                .copy_from_slice(stage.values.as_slice()?);
            target.staged = None;
            target.claim.take();
        }
        stage.event = None;
        Ok(())
    }

    fn ready_host(&self, block: u32) -> Result<()> {
        let usage = self
            .host_use
            .get(block as usize)
            .context("expert host block outside arena")?;
        let mut record = usage.borrow_mut();
        let was_pending = record.pending.is_some();
        Self::drain(&mut record.pending)?;
        if was_pending && !record.incomplete_write && record.staged.is_none() {
            record.claim.take();
        }
        ensure!(
            !record.incomplete_write,
            "expert host block {block} has an incomplete write-back"
        );
        let staged = record.staged;
        drop(record);
        if let Some(index) = staged {
            return self.flush_stage(index);
        }
        let mut usage = usage.borrow_mut();
        if usage.claim.is_some() {
            usage
                .event
                .as_ref()
                .context("expert host claim has no DMA completion")?
                .event
                .synchronize()?;
            usage.claim.take();
        }
        Ok(())
    }

    fn claim(&self, block: u32) -> Result<u64> {
        let arena = self.host.as_ref().context("expert DMA has no host arena")?;
        let mut usage = self
            .host_use
            .get(block as usize)
            .context("expert host block outside arena")?
            .borrow_mut();
        if usage.claim.is_none() {
            usage.claim = Some(arena.claim(block)?);
        }
        usage
            .claim
            .as_ref()
            .context("expert host writer claim missing")?
            .pointer()
    }

    fn wait_host(&self, block: u32, stream: &Arc<CudaStream>) -> Result<()> {
        let usage = self
            .host_use
            .get(block as usize)
            .context("expert host block outside arena")?
            .borrow();
        if let Some(event) = &usage.event {
            stream.wait(&event.event)?;
        }
        Ok(())
    }

    fn source_host(&mut self, block: u32) -> Result<(u64, Option<usize>)> {
        {
            let mut record = self
                .host_use
                .get(block as usize)
                .context("expert host block outside arena")?
                .borrow_mut();
            Self::drain(&mut record.pending)?;
            ensure!(
                !record.incomplete_write,
                "expert host block {block} has an incomplete write-back"
            );
        }
        if self.pinned {
            if let Some(backing) = &self.backing {
                return Ok((backing.read(block)?.as_ptr() as u64, None));
            }
            let pointer = self.claim(block)?;
            self.wait_host(block, &self.h2d)?;
            return Ok((pointer, None));
        }
        self.ready_host(block)?;
        let index = self.h2d_cursor;
        self.h2d_cursor = (self.h2d_cursor + 1) % self.per_direction;
        self.flush_stage(index)?;
        let lease = if self.backing.is_none() {
            Some(
                self.host
                    .as_ref()
                    .context("expert host source missing")?
                    .lease(&[block])?,
            )
        } else {
            None
        };
        let lease = self
            .backing
            .as_ref()
            .or(lease.as_ref())
            .context("expert host source has no read lease")?;
        let mut stage = self.stages[index].borrow_mut();
        stage
            .values
            .as_mut_slice()?
            .copy_from_slice(lease.read(block)?);
        Ok((stage.values.as_ptr()? as u64, Some(index)))
    }

    fn write_back(
        &mut self,
        pointer: u64,
        block: u32,
        bytes: usize,
        events: &mut Events,
    ) -> Result<Ticket> {
        let completed = events.claim()?;
        Self::drain(
            &mut self
                .host_use
                .get(block as usize)
                .context("expert host block outside arena")?
                .borrow_mut()
                .pending,
        )?;
        let stage = if self.pinned {
            None
        } else {
            if !self.host_use[block as usize].borrow().incomplete_write {
                self.ready_host(block)?;
            }
            let index = self.d2h_cursor;
            self.d2h_cursor = self.per_direction
                + (self.d2h_cursor - self.per_direction + 1) % self.per_direction;
            self.flush_stage(index)?;
            Some(index)
        };
        let claimed = self.claim(block)?;
        self.wait_host(block, &self.d2h)?;
        let destination = if let Some(index) = stage {
            self.stages[index].borrow_mut().values.as_mut_ptr()? as u64
        } else {
            claimed
        };
        self.d2h.context().bind_to_thread()?;
        self.arm(block, stage, &self.d2h)?;
        self.host_use[block as usize].borrow_mut().incomplete_write = true;
        // SAFETY: the full native slot and its claimed host or pinned destination stay owned.
        unsafe {
            copy::dtoh_raw(
                destination as *mut std::ffi::c_void,
                pointer,
                bytes,
                self.d2h.as_ref(),
            )
        }
        .with_context(|| format!("expert write-back: block={block} bytes={bytes}"))?;
        #[cfg(test)]
        if std::mem::take(&mut self.fail_write_record) {
            anyhow::bail!("injected write-back event failure");
        }
        completed.event.record(&self.d2h)?;
        self.copied_host(block, stage, &completed);
        let mut usage = self.host_use[block as usize].borrow_mut();
        usage.incomplete_write = false;
        usage.staged = stage;
        if let Some(index) = stage {
            let mut stage = self.stages[index].borrow_mut();
            stage.destination = Some(block);
        }
        Ok(completed)
    }

    fn copied_host(&self, block: u32, staging: Option<usize>, event: &Ticket) {
        let mut usage = self.host_use[block as usize].borrow_mut();
        usage.event = Some(event.clone());
        usage.pending = None;
        if let Some(index) = staging {
            let mut stage = self.stages[index].borrow_mut();
            stage.event = Some(event.clone());
            stage.pending = None;
        }
    }

    fn copy_host_block(
        &self,
        block: u32,
        fill: impl FnOnce(&mut [bf16]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            !self.pinned,
            "host admission copy on a pinned host block {block}"
        );
        self.ready_host(block)?;
        let arena = self
            .host
            .as_ref()
            .context("host admission has no host arena")?;
        let mut claim = arena.claim(block)?;
        fill(claim.slice()?)?;
        drop(claim);
        Ok(())
    }

    fn finish(&self) -> Result<()> {
        if self.backing.is_some() {
            self.h2d.synchronize()?;
        }
        for index in 0..self.stages.len() {
            self.flush_stage(index)?;
        }
        for block in 0..self.host_use.len() {
            self.ready_host(block as u32)?;
        }
        Ok(())
    }

    pub fn ready_weights(&self, weights: &[ExpertWeights]) -> Result<()> {
        let arena = self
            .host
            .as_ref()
            .context("CPU host weights have no host arena")?;
        for weights in weights {
            self.ready_host(u32::try_from(
                weights.gate_up.start / arena.block_elements(),
            )?)?;
        }
        Ok(())
    }
}

impl Drop for Transfers {
    fn drop(&mut self) {
        if self.finish().is_err() {
            let completed = self.h2d.synchronize().is_ok()
                && self.d2h.synchronize().is_ok()
                && self
                    .host_use
                    .iter_mut()
                    .all(|record| Self::drain(&mut record.get_mut().pending).is_ok());
            if !completed {
                for stage in std::mem::take(&mut self.stages) {
                    std::mem::forget(stage.into_inner().values);
                }
                std::mem::forget(self.backing.take());
                std::mem::forget(std::mem::take(&mut self.host_use));
            }
        }
    }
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
    host_experts: Vec<u32>,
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
                crate::fp8::validate_fp16_rows(&name, part(codes)?, part(scales)?, cols as usize)?;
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

impl Slots {
    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda::engine) fn load_joint(
        device: &Device,
        model: &crate::model_spec::ModelSpec,
        manifest: &crate::checkpoint::TensorManifest,
        draft: &crate::dspark::DraftConfig,
        directory: &Path,
        rows: u32,
    ) -> Result<[Self; 2]> {
        let target_geometry = ExpertGeometry::from_model(model)?;
        let target = Arc::new(ExpertCatalogue::from_manifest(
            manifest,
            target_geometry,
            model.expert_format.context("joint expert format missing")?,
        )?);
        let suffix = draft
            .staged
            .as_ref()
            .context("joint staged catalogue missing")?
            .catalogue
            .clone();
        ensure!(
            target.layout() == suffix.layout(),
            "joint native catalogue layouts differ"
        );
        let (free, total) = device.ctx.mem_get_info()?;
        let device_bytes = free
            .checked_sub(total / 16)
            .context("joint device reserve exceeds free memory")?;
        let host = host_memory(Path::new("/"))?;
        let host_bytes = host - host / 16;
        let copies = super::super::super::calibrate::copy_engines(device)?;
        let geometry = [target.geometry(), suffix.geometry()];
        let live_rows = [rows, u32::try_from(draft.block_size)?];
        let alignment = crate::experts::disk::directory_alignment(directory)?;
        let ring_slot = crate::experts::disk::ring_slot_bytes(target.layout(), alignment)?;
        let depths = [
            crate::experts::disk::disk_read_depth(directory, geometry[0].top_k)?,
            crate::experts::disk::disk_read_depth(directory, geometry[1].top_k)?,
        ];
        let plans = crate::experts::plan::joint_staging_capacity(
            geometry,
            target.layout().clone(),
            live_rows,
            device_bytes as u64,
            host_bytes,
            copies,
            depths.map(|depth| (depth, ring_slot)),
        )?;
        let mut slots = Vec::with_capacity(2);
        for (i, ((capacity, admission), catalogue)) in
            plans.into_iter().zip([target, suffix]).enumerate()
        {
            let frequency =
                vec![vec![0.0; geometry[i].experts as usize]; geometry[i].layers as usize];
            let initial = crate::experts::plan::initial_residency(
                &frequency,
                &capacity.slots_per_layer,
                &geometry[i],
            )?;
            eprintln!(
                "{}",
                serde_json::json!({"joint_native_capacity": {
                    "catalogue": i, "layers": geometry[i].layers, "experts": geometry[i].experts,
                    "rows": live_rows[i], "gpu_slots": capacity.slots_total(),
                    "pool_slots": capacity.prefill_staging_slots, "host_blocks": capacity.host_blocks,
                    "spare_blocks": capacity.spare_blocks, "disk_bytes": capacity.disk_bytes,
                    "slot_bytes": catalogue.slot_bytes(), "joint_device_budget_bytes": device_bytes,
                    "joint_host_budget_bytes": host_bytes, "free_after_graphs": free,
                    "disk_depth": depths[i], "ring_slot_bytes": ring_slot,
                    "ring_bytes": u64::from(depths[i]) * ring_slot
                }})
            );
            slots.push(Self::load(
                device,
                None,
                geometry[i],
                Load {
                    capacity: &capacity,
                    admission,
                    initial: &initial,
                    catalogue,
                    directory,
                    engines: copies,
                    disk_depth: depths[i],
                    max_rows: live_rows[i],
                    swiglu_rounding: model.swiglu_rounding(),
                    swiglu_limit: model.swiglu_limit(),
                    routed_weight: model.routed_weight_boundary(),
                },
            )?);
        }
        let [target, mut suffix]: [Self; 2] = slots
            .try_into()
            .map_err(|_| anyhow::anyhow!("joint catalogue count"))?;
        suffix.prepare_shared_pool(&target)?;
        Ok([target, suffix])
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda::engine) fn prepare_shared_pool(
        &mut self,
        owner: &Self,
    ) -> Result<()> {
        ensure!(
            self.pool.is_empty() && self.leased.is_empty() && self.leased_namespace.is_none(),
            "borrower already owns a native pool lease"
        );
        ensure!(
            self.catalogue.slot_bytes() == owner.catalogue.slot_bytes()
                && self.catalogue.layout() == owner.catalogue.layout()
                && self.peer.is_none()
                && owner.peer.is_none(),
            "shared native pool layout differs"
        );
        let events = 2usize
            .checked_mul(owner.pool.len())
            .and_then(|n| n.checked_add(self.events.pool.len()))
            .context("shared native event capacity overflow")?;
        self.events = Events::new(self.transfers.h2d.context(), events)?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda::engine) fn with_shared_pool<T>(
        &mut self,
        owner: &mut Self,
        operation: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        ensure!(
            self.pool.is_empty() && self.leased.is_empty() && self.leased_namespace.is_none(),
            "nested native pool loan"
        );
        ensure!(
            !owner.pool.is_empty() && self.events.pool.len() >= 2 * owner.pool.len() + 4,
            "shared native pool was not prepared"
        );
        std::mem::swap(&mut self.pool, &mut owner.pool);
        std::mem::swap(&mut self.leased, &mut owner.leased);
        std::mem::swap(&mut self.leased_namespace, &mut owner.leased_namespace);
        let result = operation(self);
        std::mem::swap(&mut self.pool, &mut owner.pool);
        std::mem::swap(&mut self.leased, &mut owner.leased);
        std::mem::swap(&mut self.leased_namespace, &mut owner.leased_namespace);
        result
    }

    pub(in crate::backend::cuda::engine) fn begin_staging_request(&mut self) -> Result<()> {
        let geometry = self.catalogue.geometry();
        self.begin_request(&vec![
            vec![1.0; geometry.experts as usize];
            geometry.layers as usize
        ])
    }

    pub(in crate::backend::cuda::engine) fn load_staging(
        device: &Device,
        model: &crate::model_spec::ModelSpec,
        manifest: &crate::checkpoint::TensorManifest,
        directory: &Path,
        rows: u32,
        reserve_extra: usize,
    ) -> Result<(Self, u32)> {
        let geometry = ExpertGeometry::from_model(model)?;
        let catalogue = Arc::new(ExpertCatalogue::from_manifest(
            manifest,
            geometry,
            model
                .expert_format
                .context("native expert format missing")?,
        )?);
        let (free, total) = device.ctx.mem_get_info()?;
        #[cfg(feature = "cuda")]
        let reserve = total / 16;
        #[cfg(feature = "rocm")]
        let reserve = total.div_ceil(12);
        let device_bytes = free
            .checked_sub(reserve)
            .and_then(|bytes| bytes.checked_sub(reserve_extra))
            .context("native staging device reserve exceeds free memory")?;
        #[cfg(feature = "rocm")]
        let rows = crate::experts::plan::staging_rows(
            geometry,
            rows,
            catalogue.slot_bytes(),
            device_bytes as u64,
        )?;
        let host = host_memory(Path::new("/"))?;
        let copies = super::super::super::calibrate::copy_engines(device)?;
        let depth = crate::experts::disk::disk_read_depth(directory, geometry.top_k)?;
        let alignment = crate::experts::disk::directory_alignment(directory)?;
        let ring_slot = crate::experts::disk::ring_slot_bytes(catalogue.layout(), alignment)?;
        let ring_bytes = u64::from(depth)
            .checked_mul(ring_slot)
            .context("disk ring bytes overflow")?;
        let host_budget = host - host / 16;
        let (capacity, admission) = crate::experts::plan::staging_capacity_ring(
            geometry,
            catalogue.layout().clone(),
            rows,
            device_bytes as u64,
            host_budget,
            copies,
            (depth, ring_slot),
        )?;
        let (plain, _) = crate::experts::plan::staging_capacity(
            geometry,
            catalogue.layout().clone(),
            rows,
            device_bytes as u64,
            host_budget,
            copies,
        )?;
        let host_blocks_delta = i64::from(plain.host_blocks) - i64::from(capacity.host_blocks);
        let resident_layers = capacity
            .slots_per_layer
            .iter()
            .filter(|&&count| count > 0)
            .count();
        let waves = if capacity.prefill_staging_slots > 0 {
            resident_layers + 1
        } else {
            geometry.layers as usize
        };
        let frequency = vec![vec![0.0; geometry.experts as usize]; geometry.layers as usize];
        let initial = crate::experts::plan::initial_residency(
            &frequency,
            &capacity.slots_per_layer,
            &geometry,
        )?;
        eprintln!(
            "{}",
            serde_json::json!({"native_staging_capacity": {
                "slot_bytes": capacity.slot_bytes(), "device_free_bytes": free,
                "device_total_bytes": total, "device_reserve_bytes": reserve,
                "device_fixed_or_external_bytes": total - free, "gpu_slots": capacity.slots_total(),
                "host_blocks": capacity.host_blocks, "spare_blocks": capacity.spare_blocks,
                "disk_bytes": capacity.disk_bytes, "live_rows": rows, "copy_engines": copies,
                "disk_depth": depth, "ring_slot_bytes": ring_slot, "ring_bytes": ring_bytes,
                "host_blocks_without_added_ring": plain.host_blocks, "host_blocks_delta": host_blocks_delta,
                "waves_staged": waves, "resident_layers": resident_layers, "pool_slots": capacity.prefill_staging_slots,
                "host_available_bytes": host, "source": "capacity; GPU compute; native host staging"
            }})
        );
        #[cfg(test)]
        let capacity = {
            let mut capacity = capacity;
            Self::pin_host_width(&mut capacity, &geometry)?;
            capacity
        };
        let loaded = Self::load(
            device,
            None,
            geometry,
            Load {
                capacity: &capacity,
                admission,
                initial: &initial,
                directory,
                catalogue,
                engines: copies,
                disk_depth: depth,
                max_rows: rows,
                swiglu_rounding: model.swiglu_rounding(),
                swiglu_limit: model.swiglu_limit(),
                routed_weight: model.routed_weight_boundary(),
            },
        );
        #[cfg(test)]
        let loaded = loaded.map_err(|error| Self::pinned_arena_error(&capacity, error));
        let slots = loaded?;
        Ok((slots, rows))
    }

    #[cfg(test)]
    fn pin_host_width(
        capacity: &mut crate::experts::plan::Capacity,
        geometry: &ExpertGeometry,
    ) -> Result<()> {
        let Some(pinned) = crate::experts::plan::pinned_host_blocks() else {
            return Ok(());
        };
        let slot = capacity.slot_bytes();
        let experts = u64::from(geometry.layers)
            .checked_mul(u64::from(geometry.experts))
            .context("pinned host width expert count overflow")?;
        let non_gpu = experts
            .checked_sub(u64::from(capacity.slots_total()))
            .context("pinned host width exceeds gpu slots")?;
        ensure!(
            u64::from(pinned) <= non_gpu,
            "pinned host width {pinned} exceeds non-gpu experts {non_gpu}"
        );
        let derived = capacity.host_blocks;
        capacity.host_blocks = pinned;
        capacity.disk_bytes = non_gpu
            .checked_sub(u64::from(pinned))
            .and_then(|blocks| blocks.checked_mul(slot))
            .context("pinned disk extent overflow")?;
        let arena_bytes = u64::from(pinned)
            .checked_add(u64::from(capacity.spare_blocks))
            .and_then(|blocks| blocks.checked_mul(slot))
            .context("pinned host arena bytes overflow")?;
        if arena_bytes > capacity.host_expert_bytes {
            capacity.host_expert_bytes = arena_bytes;
        }
        eprintln!(
            "{}",
            serde_json::json!({
                "pinned_host_blocks": pinned,
                "derived_host_blocks": derived,
            })
        );
        Ok(())
    }

    #[cfg(test)]
    fn pinned_arena_error(
        capacity: &crate::experts::plan::Capacity,
        error: anyhow::Error,
    ) -> anyhow::Error {
        let text = format!("{error:#}");
        if crate::experts::plan::pinned_host_blocks().is_some()
            && text.contains("allocate host expert arena")
        {
            anyhow::anyhow!(
                "pinned host arena: host_blocks {} spare {} slot_bytes {}: {error:#}",
                capacity.host_blocks,
                capacity.spare_blocks,
                capacity.slot_bytes()
            )
        } else {
            error
        }
    }

    pub(super) fn load(
        device: &Device,
        peer_device: Option<&Device>,
        geometry: ExpertGeometry,
        input: Load<'_>,
    ) -> Result<Self> {
        let total_started = std::time::Instant::now();
        ensure!(
            input.catalogue.geometry() == geometry,
            "expert slot/catalogue geometry differs"
        );
        ensure!(
            input.capacity.layout == *input.catalogue.layout(),
            "expert slot/catalogue layout differs: planned={:?} catalogue={:?}",
            input.capacity.layout,
            input.catalogue.layout()
        );
        ensure!(
            input.engines > 0,
            "expert setup has no measured copy engines"
        );
        ensure!(input.disk_depth > 0, "disk ring depth is zero");
        let phase_started = std::time::Instant::now();
        let split = input.capacity.gpu0_layers;
        ensure!(
            split <= geometry.layers,
            "primary expert layer split {split} exceeds {}",
            geometry.layers
        );
        let has_peer = split < geometry.layers;
        let peer = if has_peer {
            Some(peer_device.context("multi-GPU expert capacity requires peer device")?)
        } else {
            None
        };
        let peer_streams = peer.map(|device| (&device.stream, &device.upload));
        let mut storage = super::super::super::weights::ExpertStorage::new(
            &device.stream,
            &device.upload,
            peer_streams,
            geometry,
            input.capacity,
        )?;
        let storage_new_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        if input.capacity.pinned {
            storage.register_host()?;
        }
        let host_register_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        let disk = Reader::new(
            device,
            has_peer,
            DiskReader::open(&input.catalogue, input.directory, input.disk_depth)?,
            &input.catalogue,
        )?;
        let reader_open_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        #[cfg(feature = "cuda")]
        if let crate::experts::catalogue::ExpertLayout::Fp8W8a16(layout) = input.catalogue.layout()
        {
            let first = if device.info.arch.fp16_stored_half() {
                0
            } else {
                split
            };
            let end = if peer.is_some_and(|d| d.info.arch.fp16_stored_half()) {
                geometry.layers
            } else {
                split
            };
            validate_fp16_expert_weights(&disk.disk, &input.catalogue, first..end, layout)?;
        }
        let (policy, host_load) = Residency::load(crate::experts::runtime::LoadInputs {
            geometry,
            capacity: input.capacity.clone(),
            admission: input.admission,
            max_rows: input.max_rows,
            initial: input.initial,
            host: storage.host(),
            catalogue: &input.catalogue,
            reader: &disk.disk,
        })?;
        let host_fill_ms = host_load.seconds * 1000.0;
        let phase_started = std::time::Instant::now();
        let physical_count = input.capacity.slots_total() as usize;
        let mut physical = (0..physical_count)
            .map(|_| Physical::default())
            .collect::<Vec<_>>();
        let bytes = storage.layout().slot_bytes();
        for layer in 0..geometry.layers {
            for rank in 0..storage.layout().slot_count(layer)? {
                let index = storage.layout().resident_slot(layer, rank)?.start / bytes;
                ensure!(
                    index < physical.len(),
                    "physical expert slot {index} outside allocation"
                );
                physical[index].pointer = storage.slot(layer, rank)?.0;
            }
        }
        ensure!(
            physical.iter().all(|slot| slot.pointer != 0),
            "physical expert slot map has a hole"
        );
        let physical_map_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let streamed: Vec<bool> = input
            .capacity
            .slots_per_layer
            .iter()
            .map(|&count| count == 0)
            .collect();
        let pool = if input.capacity.prefill_staging_slots > 0 {
            (0..input.capacity.prefill_staging_slots)
                .map(|slot| {
                    Ok(Physical {
                        pointer: storage.staging(slot)?.0,
                        ..Physical::default()
                    })
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let phase_started = std::time::Instant::now();
        let transfers = Transfers::new(
            device,
            &storage,
            input.capacity.pinned,
            input.engines,
            if policy.ledger().has_full_host_backing() {
                input.capacity.host_blocks
            } else {
                0
            },
        )?;
        let transfers_new_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        let events = Events::new(
            &device.ctx,
            2 * physical_count
                + transfers.host_use.len()
                + transfers.stages.len()
                + disk.copied.len()
                + 2 * input.capacity.prefill_staging_slots as usize
                + 4,
        )?;
        let events_new_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        let logical = geometry.layers as usize * geometry.experts as usize;
        let peer = if has_peer {
            let peer = peer_device.context("multi-GPU expert capacity requires peer device")?;
            let gate_up = peer.stream.alloc_zeros(logical)?;
            let down = peer.stream.alloc_zeros(logical)?;
            let valid = peer.stream.alloc_zeros(logical)?;
            let generation = peer.stream.alloc_zeros(logical)?;
            peer.upload.wait(&peer.stream.record_event(None)?)?;
            Some(PeerSlots {
                gpu0_layers: input.capacity.gpu0_layers,
                upload: peer.upload.clone(),
                gate_up,
                down,
                valid,
                generation,
                synced: peer.ctx.new_event(None)?,
                publish: super::super::super::cubin::module(&peer.ctx, "moe_route")?
                    .load_function("moe_slot_publish")?,
            })
        } else {
            None
        };
        let mut slots = Self {
            storage,
            gate_up: device.stream.alloc_zeros(logical)?,
            down: device.stream.alloc_zeros(logical)?,
            valid: device.stream.alloc_zeros(logical)?,
            generation: device.stream.alloc_zeros(logical)?,
            peer,
            published: vec![0; logical],
            policy,
            catalogue: input.catalogue.clone(),
            disk: Some(disk),
            transfers,
            events,
            refill: device.ctx.new_event(None)?,
            physical,
            streamed,
            pool,
            leased: Vec::new(),
            leased_namespace: None,
            publish: super::super::super::cubin::module(&device.ctx, "moe_route")?
                .load_function("moe_slot_publish")?,
            routes: Vec::with_capacity(input.max_rows as usize * geometry.top_k as usize),
            host_experts: Vec::with_capacity(geometry.experts as usize),
            host_weights: Vec::with_capacity(geometry.experts as usize),
            moves: Vec::with_capacity(physical_count),
            readers: Vec::with_capacity(
                physical_count.max(input.max_rows as usize * geometry.top_k as usize),
            ),
            pending_admits: Vec::new(),
            reserved_blocks: Vec::new(),
            disk_cpu: if input.capacity.disk_workers > 0 {
                Some(DiskExperts::new_with_swiglu_rounding(
                    input.catalogue.clone(),
                    input.directory,
                    input.capacity.disk_workers,
                    input.max_rows,
                    input.swiglu_rounding,
                    input.routed_weight,
                    input.swiglu_limit,
                )?)
            } else {
                None
            },
            request_open: false,
            #[cfg(test)]
            route_tape: None,
            #[cfg(test)]
            pending_reads: 0,
            #[cfg(test)]
            delay_request: false,
            #[cfg(test)]
            pool_control: PoolControl::None,
        };
        let slots_new_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        device.upload.wait(&device.stream.record_event(None)?)?;
        for layer in 0..geometry.layers {
            for expert in 0..geometry.experts {
                if slots.policy.ledger().tier(layer, expert)? == crate::experts::plan::Tier::Gpu {
                    let slot = slots.policy.ledger().slot(layer, expert)?;
                    let generation = slots.policy.generation(layer, expert)?;
                    let block = slots.policy.host_block(layer, expert)?;
                    let source = if slots.policy.ledger().has_full_host_backing()
                        && block != crate::experts::runtime::NO_BLOCK
                    {
                        MoveSource::Host(block)
                    } else {
                        MoveSource::Disk
                    };
                    slots.install(layer, expert, None, slot, generation, source)?;
                }
            }
        }
        slots.refill.record(&slots.transfers.h2d)?;
        let resident_upload_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "{}",
            serde_json::json!({"expert_slots_phase": {
                "storage_new_ms": storage_new_ms,
                "host_register_ms": host_register_ms,
                "reader_open_ms": reader_open_ms,
                "host_fill_ms": host_fill_ms,
                "host_fill_bytes": host_load.host_bytes,
                "physical_map_ms": physical_map_ms,
                "transfers_new_ms": transfers_new_ms,
                "events_new_ms": events_new_ms,
                "slots_new_ms": slots_new_ms,
                "resident_upload_ms": resident_upload_ms,
                "total_ms": total_started.elapsed().as_secs_f64() * 1000.0
            }})
        );
        Ok(slots)
    }

    pub(in crate::backend::cuda::engine) fn bindings(
        &self,
        layer: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<SlotBindings> {
        let geometry = self.storage.layout().geometry();
        ensure!(
            layer < geometry.layers as usize,
            "expert layer={layer} outside layers={}",
            geometry.layers
        );
        let offset = layer * geometry.experts as usize;
        if let Some(peer) = &self.peer
            && layer >= peer.gpu0_layers as usize
        {
            return Ok(SlotBindings {
                gate_up: view(&peer.gate_up, stream, offset, [geometry.experts], [1])?,
                down: view(&peer.down, stream, offset, [geometry.experts], [1])?,
                valid: view(&peer.valid, stream, offset, [geometry.experts], [1])?,
                generation: view(&peer.generation, stream, offset, [geometry.experts], [1])?,
            });
        }
        Ok(SlotBindings {
            gate_up: view(&self.gate_up, stream, offset, [geometry.experts], [1])?,
            down: view(&self.down, stream, offset, [geometry.experts], [1])?,
            valid: view(&self.valid, stream, offset, [geometry.experts], [1])?,
            generation: view(&self.generation, stream, offset, [geometry.experts], [1])?,
        })
    }

    fn publish(
        &mut self,
        layer: u32,
        expert: u32,
        victim: Option<u32>,
        slot: u32,
        generation: u64,
    ) -> Result<Ticket> {
        let geometry = self.storage.layout().geometry();
        let pointer = self
            .physical
            .get(slot as usize)
            .context("publish physical slot outside allocation")?
            .pointer;
        let down = pointer
            .checked_add(self.catalogue.layout().down_offset())
            .context("expert down pointer overflow")?;
        let offset = layer as usize * geometry.experts as usize;
        let previous = *self
            .published
            .get(offset + expert as usize)
            .context("expert publication layer/expert outside generation table")?;
        check_publish(
            geometry.experts,
            expert,
            victim,
            pointer,
            down,
            generation,
            previous,
        )?;
        let on_peer = self
            .peer
            .as_ref()
            .is_some_and(|peer| layer >= peer.gpu0_layers);
        if on_peer {
            let peer = self.peer.as_ref().context("peer slots missing")?;
            let stream = peer.upload.clone();
            let function = peer.publish.clone();
            let tables = self.bindings(layer as usize, &stream)?;
            stream.context().bind_to_thread()?;
            // SAFETY: checked layer/expert extents and owned peer tables cover both scalar updates.
            unsafe {
                stream
                    .launch_builder(&function)
                    .arg(&tables.gate_up.ptr)
                    .arg(&tables.down.ptr)
                    .arg(&tables.valid.ptr)
                    .arg(&tables.generation.ptr)
                    .arg(&(geometry.experts as i32))
                    .arg(&(expert as i32))
                    .arg(&victim.map_or(-1, |value| value as i32))
                    .arg(&pointer)
                    .arg(&down)
                    .arg(&generation)
                    .launch(super::super::super::ops::grid(1, 1))?;
            }
            let peer = self.peer.as_ref().context("peer slots missing")?;
            peer.synced.record(&peer.upload)?;
            self.transfers.h2d.wait(&peer.synced)?;
            self.transfers.h2d.context().bind_to_thread()?;
        } else {
            #[cfg(feature = "cuda")]
            let tables = self.bindings(layer as usize, &self.transfers.h2d)?;
            #[cfg(feature = "rocm")]
            let tables = self.bindings(layer as usize, self.gate_up.stream())?;
            let stream = &self.transfers.h2d;
            // SAFETY: apply_move waits slot copy/reader tickets on h2d; checked table updates precede the publication ticket waited by prepare_routes.
            unsafe {
                stream
                    .launch_builder(&self.publish)
                    .arg(&tables.gate_up.ptr)
                    .arg(&tables.down.ptr)
                    .arg(&tables.valid.ptr)
                    .arg(&tables.generation.ptr)
                    .arg(&(geometry.experts as i32))
                    .arg(&(expert as i32))
                    .arg(&victim.map_or(-1, |value| value as i32))
                    .arg(&pointer)
                    .arg(&down)
                    .arg(&generation)
                    .launch(super::super::super::ops::grid(1, 1))?;
            }
        }
        let event = self.events.record(&self.transfers.h2d)?;
        self.physical[slot as usize].copy = Some(event.clone());
        self.physical[slot as usize].reader = None;
        self.physical[slot as usize].waited = false;
        if let Some(victim) = victim {
            self.published[offset + victim as usize] = 0;
        }
        self.published[offset + expert as usize] = generation;
        self.policy.record_copy(&[slot], event.id)?;
        Ok(event)
    }

    fn install(
        &mut self,
        layer: u32,
        expert: u32,
        victim: Option<u32>,
        slot: u32,
        generation: u64,
        source: MoveSource,
    ) -> Result<()> {
        let destination = self.physical[slot as usize].pointer;
        let staging = self.upload(layer, expert, destination, source)?;
        let event = self.publish(layer, expert, victim, slot, generation)?;
        if let MoveSource::Host(block) = source {
            self.transfers.copied_host(block, staging, &event);
        }
        Ok(())
    }

    fn copy_filled_disk(
        &mut self,
        layer: u32,
        expert: u32,
        destination: u64,
        ring: u32,
    ) -> Result<()> {
        let on_peer = self
            .peer
            .as_ref()
            .is_some_and(|peer| layer >= peer.gpu0_layers);
        self.transfers.h2d.context().bind_to_thread()?;
        let ticket = self.events.claim()?;
        let sender = if on_peer {
            self.peer
                .as_ref()
                .context("peer slots missing")?
                .upload
                .clone()
        } else {
            self.transfers.h2d.clone()
        };
        let disk = self
            .disk
            .as_mut()
            .context("decode disk reader is owned by prefill IO")?;
        disk.guarded_copy(ring, &sender, ticket, |guard, ticket| {
            if on_peer {
                let peer = self.peer.as_ref().context("peer slots missing")?;
                peer.upload.context().bind_to_thread()?;
                submit_disk_copies(guard, destination, peer.upload.as_ref())
                    .context("copy native disk expert into its peer physical slot")?;
                peer.synced.record(&peer.upload)?;
                self.transfers.h2d.wait(&peer.synced)?;
                self.transfers.h2d.context().bind_to_thread()?;
            } else {
                submit_disk_copies(guard, destination, self.transfers.h2d.as_ref())
                    .context("copy native disk expert into its physical slot")?;
            }
            if let Some(index) = self
                .pending_admits
                .iter()
                .position(|admit| admit.layer == layer && admit.expert == expert)
            {
                let admit = self.pending_admits[index];
                if self.reserved_blocks.contains(&admit.block) {
                    anyhow::bail!(
                        "reserved host source: layer {layer} expert {} block {}",
                        admit.victim,
                        admit.block
                    );
                }
                self.transfers
                    .copy_host_block(admit.block, |dst| guard.copy_logical(dst))?;
                self.policy.commit_host_admit(admit)?;
                #[cfg(test)]
                super::super::deepseek::census_record(serde_json::json!({
                    "kind": "host_admit", "experts": self.catalogue.geometry().experts,
                    "layer": layer, "expert": expert, "bytes": self.catalogue.slot_bytes(),
                }));
                self.pending_admits.swap_remove(index);
            }
            ticket.event.record(&self.transfers.h2d)?;
            Ok(())
        })
    }

    fn upload(
        &mut self,
        layer: u32,
        expert: u32,
        destination: u64,
        source: MoveSource,
    ) -> Result<Option<usize>> {
        let on_peer = self
            .peer
            .as_ref()
            .is_some_and(|peer| layer >= peer.gpu0_layers);
        self.transfers.h2d.context().bind_to_thread()?;
        let (pointer, staging) = match source {
            MoveSource::Host(block) => {
                let (pointer, staging) = self.transfers.source_host(block)?;
                (pointer, staging)
            }
            MoveSource::Disk => {
                let ring = {
                    let disk = self
                        .disk
                        .as_mut()
                        .context("decode disk reader is owned by prefill IO")?;
                    disk.read(layer, expert)?
                };
                self.copy_filled_disk(layer, expert, destination, ring)?;
                (0, None)
            }
        };
        if let MoveSource::Host(block) = source {
            let sender = if on_peer {
                &self.peer.as_ref().context("peer slots missing")?.upload
            } else {
                &self.transfers.h2d
            };
            self.transfers.wait_host(block, sender)?;
            self.transfers.arm(block, staging, sender)?;
            if on_peer {
                let peer = self.peer.as_ref().context("peer slots missing")?;
                peer.upload.context().bind_to_thread()?;
                // SAFETY: the source remains claimed or staged through the recorded copy.
                unsafe {
                    copy::htod_raw(
                        destination,
                        pointer as *const std::ffi::c_void,
                        usize::try_from(self.catalogue.slot_bytes())?,
                        peer.upload.as_ref(),
                    )
                }
                .context("copy native host expert into its peer physical slot")?;
                peer.synced.record(&peer.upload)?;
                self.transfers.h2d.wait(&peer.synced)?;
                self.transfers.h2d.context().bind_to_thread()?;
            } else {
                self.transfers.h2d.context().bind_to_thread()?;
                // SAFETY: the pinned source remains claimed or staged through the recorded copy.
                unsafe {
                    copy::htod_raw(
                        destination,
                        pointer as *const std::ffi::c_void,
                        usize::try_from(self.catalogue.slot_bytes())?,
                        self.transfers.h2d.as_ref(),
                    )
                }
                .context("copy native host expert into its physical slot")?;
            }
        }
        #[cfg(test)]
        super::super::deepseek::census_record(serde_json::json!({
            "kind": "htod", "experts": self.catalogue.geometry().experts,
            "layer": layer, "expert": expert, "disk": matches!(source, MoveSource::Disk),
            "bytes": self.catalogue.slot_bytes(),
        }));
        Ok(staging)
    }

    fn apply_move(&mut self, movement: PromptMove) -> Result<()> {
        let physical = self
            .physical
            .get(movement.slot as usize)
            .context("move slot outside allocation")?;
        let lifetime = self.policy.reclaim(movement.slot)?;
        check_lifetime(
            lifetime,
            [
                physical.copy.as_ref().map(|t| t.id),
                physical.reader.as_ref().map(|t| t.id),
            ],
        )?;
        for id in lifetime.into_iter().flatten() {
            self.events.wait(&self.transfers.h2d, id)?;
            self.events.wait(&self.transfers.d2h, id)?;
        }
        if let Some(id) = movement.dest_wait {
            self.events.wait(&self.transfers.d2h, id)?;
        }
        if let Some(slot) = movement.chain_slot {
            let ticket = self
                .physical
                .get(slot as usize)
                .and_then(|slot| slot.copy.as_ref())
                .context("chained swap has no preceding copy")?;
            self.events.wait(&self.transfers.d2h, ticket.id)?;
        }
        let slot = self
            .physical
            .get_mut(movement.slot as usize)
            .context("expert move targets an unallocated physical slot")?;
        slot.copy = None;
        slot.reader = None;
        if let Some(block) = movement.dest_block {
            ensure!(
                movement.victim.is_some(),
                "expert move writes back without a victim"
            );
            let event = self.transfers.write_back(
                slot.pointer,
                block,
                usize::try_from(self.catalogue.slot_bytes())?,
                &mut self.events,
            )?;
            #[cfg(test)]
            super::super::deepseek::census_record(serde_json::json!({
                "kind": "dtoh", "experts": self.catalogue.geometry().experts,
                "layer": movement.layer, "expert": movement.victim,
                "host_block": block, "bytes": self.catalogue.slot_bytes(),
            }));
            self.transfers.h2d.wait(&event.event)?;
        }
        self.install(
            movement.layer,
            movement.expert,
            movement.victim,
            movement.slot,
            movement.generation,
            movement.source,
        )
    }

    pub(in crate::backend::cuda::engine) fn begin_request(
        &mut self,
        frequency: &[Vec<f64>],
    ) -> Result<()> {
        self.pending_admits.clear();
        self.reserved_blocks.clear();
        self.moves.clear();
        self.moves
            .extend_from_slice(self.policy.begin_request(frequency)?);
        for index in 0..self.moves.len() {
            #[cfg(test)]
            if index + 1 == self.moves.len() && std::mem::take(&mut self.delay_request) {
                delay_stream(&self.transfers.h2d)?;
            }
            self.apply_move(self.moves[index])?;
        }
        self.refill.record(&self.transfers.h2d)?;
        self.request_open = true;
        Ok(())
    }

    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(in crate::backend::cuda::engine) fn capture_placement(
        &self,
    ) -> Result<Vec<(Tier, Option<u32>)>> {
        let geometry = self.catalogue.geometry();
        let mut placement = Vec::with_capacity((geometry.layers * geometry.experts) as usize);
        for layer in 0..geometry.layers {
            for expert in 0..geometry.experts {
                let tier = self.policy.ledger().tier(layer, expert)?;
                let slot = if tier == Tier::Gpu {
                    Some(self.policy.ledger().slot(layer, expert)?)
                } else {
                    None
                };
                placement.push((tier, slot));
            }
        }
        Ok(placement)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::cuda::engine) fn pin_capture_request(
        &mut self,
        frequency: &[Vec<f64>],
    ) -> Result<Vec<(Tier, Option<u32>)>> {
        if self.request_open {
            self.end_request()?;
        }
        self.begin_request(frequency)?;
        self.end_request()?;
        self.capture_placement()
    }

    pub fn end_request(&mut self) -> Result<()> {
        self.pending_admits.clear();
        self.reserved_blocks.clear();
        self.policy.end_request()?;
        self.transfers.finish()?;
        if let Some(disk) = &self.disk_cpu {
            disk.check_ready()?;
        }
        self.request_open = false;
        Ok(())
    }

    pub(in crate::backend::cuda::engine) fn accumulate_prefill(&mut self) {
        self.policy.accumulate_prefill();
    }

    pub(in crate::backend::cuda::engine) fn freeze_prefill_rank(&mut self) -> Result<()> {
        self.policy.freeze_prefill_rank()
    }

    #[cfg(test)]
    pub(in crate::backend::cuda::engine) fn budget(&self) -> &crate::experts::plan::Capacity {
        self.policy.budget()
    }

    #[cfg(test)]
    pub(in crate::backend::cuda::engine) fn set_host_admit(&mut self, enabled: bool) {
        self.policy.set_host_admit(enabled);
    }

    #[cfg(test)]
    pub(in crate::backend::cuda::engine) fn admit_copies(&self) -> u64 {
        self.policy.admit_copies()
    }

    #[cfg(test)]
    pub(in crate::backend::cuda::engine) fn arm_route_tape(&mut self) {
        self.route_tape = Some(Vec::new());
    }

    #[cfg(test)]
    pub(in crate::backend::cuda::engine) fn take_route_tape(&mut self) -> Vec<RouteStamp> {
        self.route_tape.take().unwrap_or_default()
    }

    pub fn begin_token(&mut self) -> Result<()> {
        self.policy.begin_token()
    }

    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(in crate::backend::cuda::engine) fn freeze_probe_admissions(&mut self) -> Result<()> {
        self.transfers.finish()?;
        self.policy.freeze_probe_admissions()
    }

    pub fn finish_token(&mut self) -> Result<()> {
        self.pending_admits.clear();
        self.reserved_blocks.clear();
        self.moves.clear();
        for published in self.policy.finish_token()? {
            let source = match (published.from_host, published.source_block) {
                (true, Some(block)) => MoveSource::Host(block),
                (false, None) => MoveSource::Disk,
                other => anyhow::bail!("admission source contract differs: {other:?}"),
            };
            self.moves.push(PromptMove {
                layer: published.layer,
                expert: published.expert,
                victim: Some(published.victim),
                source,
                dest_block: published.dest_block,
                dest_wait: published.dest_wait,
                chain_slot: None,
                slot: published.slot,
                generation: published.generation,
            });
        }
        for index in 0..self.moves.len() {
            #[cfg(test)]
            if index + 1 == self.moves.len() && std::mem::take(&mut self.delay_request) {
                delay_stream(&self.transfers.h2d)?;
            }
            self.apply_move(self.moves[index])?;
        }
        Ok(())
    }

    fn lease_native(&mut self, layer: u32, experts: &[u32]) -> Result<usize> {
        ensure!(
            !self.pool.first().is_some_and(|slot| slot.quarantined),
            "native expert pool is quarantined"
        );
        let leased = self.policy.lease(layer, experts, self.pool.len())?;
        ensure!(
            leased.len() <= self.pool.len(),
            "layer {layer} routes {} experts; the pool holds {}",
            leased.len(),
            self.pool.len()
        );
        let same_layer = self
            .leased_namespace
            .as_ref()
            .is_some_and(|(catalogue, leased_layer)| {
                Arc::ptr_eq(catalogue, &self.catalogue) && *leased_layer == layer
            });
        let mut new_leased = Vec::with_capacity(leased.len());
        let mut available_slots: Vec<usize> = (0..self.pool.len()).collect();
        if same_layer {
            for lease in &leased {
                if let Some(&(expert, slot)) = self.leased.iter().find(|&&(e, _)| e == lease.expert)
                {
                    new_leased.push((expert, slot));
                    available_slots.retain(|&s| s != slot);
                }
            }
        }
        let mut jobs = Vec::new();
        for lease in &leased {
            if new_leased.iter().any(|&(expert, _)| expert == lease.expert) {
                continue;
            }
            let index = available_slots
                .pop()
                .context("insufficient available pool slots")?;
            let reader = self.pool[index].reader.as_ref();
            #[cfg(test)]
            let reader = reader.filter(|_| self.pool_control != PoolControl::SkipReaderWait);
            if let Some(reader) = reader {
                self.transfers.h2d.wait(&reader.event)?;
            }
            jobs.push((lease.expert, lease.source_block, index));
        }
        let mut host_jobs = Vec::new();
        let mut disk_jobs = Vec::new();
        for job in jobs {
            if job.1.is_some() {
                host_jobs.push(job);
            } else {
                disk_jobs.push(job);
            }
        }
        self.reserved_blocks.clear();
        self.reserved_blocks
            .extend(host_jobs.iter().filter_map(|job| job.1));
        let mut wave_rings = Vec::new();
        let mut started = false;
        #[cfg(test)]
        let mut copied = 0usize;
        let replacement = (|| -> Result<()> {
            for (expert, source_block, index) in &host_jobs {
                let block = source_block.context("host lease has no source block")?;
                let destination = self.pool[*index].pointer;
                if !started {
                    self.leased.clear();
                    self.leased_namespace = None;
                    started = true;
                }
                #[cfg(test)]
                if self.pool_control == PoolControl::FailSecondUpload && copied == 1 {
                    anyhow::bail!("injected second native pool upload failure");
                }
                let staging = self.upload(layer, *expert, destination, MoveSource::Host(block))?;
                let copy = self.events.record(&self.transfers.h2d)?;
                self.transfers.copied_host(block, staging, &copy);
                self.pool[*index].copy = Some(copy);
                self.pool[*index].reader = None;
                #[cfg(test)]
                {
                    copied += 1;
                }
                self.reserved_blocks.retain(|reserved| *reserved != block);
            }
            self.pending_admits = self
                .policy
                .plan_streamed_admits(layer, &self.reserved_blocks)?;
            if !disk_jobs.is_empty() {
                let depth = self
                    .disk
                    .as_ref()
                    .context("decode disk reader is owned by prefill IO")?
                    .disk
                    .ring_slots() as usize;
                ensure!(depth >= 1, "layer {layer} disk ring is empty");
                let mut start = 0;
                while start < disk_jobs.len() {
                    let end = (start + depth).min(disk_jobs.len());
                    let wave = &disk_jobs[start..end];
                    let experts: Vec<u32> = wave.iter().map(|job| job.0).collect();
                    wave_rings = {
                        let reader = self
                            .disk
                            .as_mut()
                            .context("decode disk reader is owned by prefill IO")?;
                        reader.read_layer(layer, &experts)?
                    };
                    for ((expert, _, index), &ring) in wave.iter().zip(&wave_rings) {
                        let destination = self.pool[*index].pointer;
                        if !started {
                            self.leased.clear();
                            self.leased_namespace = None;
                            started = true;
                        }
                        #[cfg(test)]
                        if self.pool_control == PoolControl::FailSecondUpload && copied == 1 {
                            anyhow::bail!("injected second native pool upload failure");
                        }
                        self.copy_filled_disk(layer, *expert, destination, ring)?;
                        let copy = self.events.record(&self.transfers.h2d)?;
                        self.pool[*index].copy = Some(copy);
                        self.pool[*index].reader = None;
                        #[cfg(test)]
                        {
                            copied += 1;
                        }
                    }
                    wave_rings.clear();
                    start = end;
                }
            }
            if started {
                self.refill.record(&self.transfers.h2d)?;
            }
            Ok(())
        })();
        self.pending_admits.clear();
        self.reserved_blocks.clear();
        if let Err(error) = replacement {
            if let Some(reader) = &self.disk {
                for ring in wave_rings {
                    reader.disk.discard_if_filled(ring as usize);
                }
            }
            if started {
                let peer = self
                    .peer
                    .as_ref()
                    .map(|peer| peer.upload.synchronize())
                    .transpose();
                let local = self.transfers.h2d.synchronize();
                if peer.is_err() || local.is_err() {
                    self.pool[0].quarantined = true;
                    return Err(error.context(format!(
                        "native pool quarantined after failed drain: local={local:?} peer={peer:?}"
                    )));
                }
            }
            return Err(error);
        }
        let refills = host_jobs.len() + disk_jobs.len();
        new_leased.extend(
            host_jobs
                .into_iter()
                .map(|(expert, _, index)| (expert, index)),
        );
        new_leased.extend(
            disk_jobs
                .into_iter()
                .map(|(expert, _, index)| (expert, index)),
        );
        self.leased = new_leased;
        match &mut self.leased_namespace {
            Some((catalogue, leased_layer)) if Arc::ptr_eq(catalogue, &self.catalogue) => {
                *leased_layer = layer;
            }
            key => *key = Some((self.catalogue.clone(), layer)),
        }
        Ok(refills)
    }

    pub fn resolve_native(&mut self, layer: u32, ids: &[i32], weights: &[f32]) -> Result<usize> {
        ensure!(
            ids.len() == weights.len(),
            "native tier route ids {} and weights {} differ",
            ids.len(),
            weights.len()
        );
        self.pending_admits.clear();
        self.reserved_blocks.clear();
        self.routes.clear();
        for (choice, (&expert, &weight)) in ids.iter().zip(weights).enumerate() {
            self.routes.push(crate::experts::runtime::Route {
                row: u32::try_from(choice / self.catalogue.geometry().top_k as usize)
                    .context("native tier route row overflow")?,
                choice: u32::try_from(choice).context("native tier choice overflow")?,
                expert: u32::try_from(expert)
                    .context("native tier expert id is negative or too large")?,
                weight,
            });
        }
        #[cfg(test)]
        if let Some(tape) = self.route_tape.as_mut() {
            let top_k = self.catalogue.geometry().top_k;
            let rows = u32::try_from(ids.len() / top_k as usize)
                .context("native tier route rows exceed u32")?;
            tape.push(RouteStamp {
                layer,
                rows,
                experts: self.routes.iter().map(|route| route.expert).collect(),
            });
        }
        let dispatch = self.policy.dispatch(layer, &self.routes)?;
        let mut unique: Vec<u32> = dispatch
            .host_experts
            .iter()
            .copied()
            .chain(dispatch.disk.iter().map(|route| route.expert))
            .collect();
        unique.sort_unstable();
        unique.dedup();
        if self.streamed[layer as usize] {
            return self.lease_native(layer, &unique);
        }
        let published = self.policy.resolve(layer, &unique)?;
        let count = published.len();
        self.moves.clear();
        for published in published {
            let source = match (published.from_host, published.source_block) {
                (true, Some(block)) => MoveSource::Host(block),
                (false, None) => MoveSource::Disk,
                other => anyhow::bail!("native tier source contract differs: {other:?}"),
            };
            self.moves.push(PromptMove {
                layer: published.layer,
                expert: published.expert,
                victim: Some(published.victim),
                source,
                dest_block: published.dest_block,
                dest_wait: published.dest_wait,
                chain_slot: None,
                slot: published.slot,
                generation: published.generation,
            });
        }
        for index in 0..self.moves.len() {
            self.apply_move(self.moves[index])?;
        }
        self.moves.clear();
        self.refill.record(&self.transfers.h2d)?;
        Ok(count)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub fn can_native_dispatch(&self, layer: u32) -> bool {
        !self.streamed.get(layer as usize).copied().unwrap_or(false)
            || self
                .leased_namespace
                .as_ref()
                .is_some_and(|(catalogue, leased_layer)| {
                    Arc::ptr_eq(catalogue, &self.catalogue) && *leased_layer == layer
                })
    }

    pub fn native_dispatch(&self, layer: u32) -> Result<(Vec<u64>, Vec<u32>)> {
        let geometry = self.catalogue.geometry();
        ensure!(
            layer < geometry.layers,
            "native tier layer outside geometry"
        );
        let offsets = match self.catalogue.layout() {
            crate::experts::catalogue::ExpertLayout::Fp8W8a16(layout)
            | crate::experts::catalogue::ExpertLayout::Fp8W8a16Block(layout, _) => [
                layout.gate.start,
                layout.gate_scale.start,
                layout.up.start,
                layout.up_scale.start,
                layout.down.start,
                layout.down_scale.start,
            ],
            crate::experts::catalogue::ExpertLayout::Fp4E2m1Block(layout, _) => [
                layout.gate.start,
                layout.gate_scale.start,
                layout.up.start,
                layout.up_scale.start,
                layout.down.start,
                layout.down_scale.start,
            ],
            _ => anyhow::bail!("native dispatch requires six-slice quantized expert storage"),
        };
        let streamed = self.streamed[layer as usize];
        ensure!(
            !streamed
                || self
                    .leased_namespace
                    .as_ref()
                    .is_some_and(|(catalogue, leased_layer)| Arc::ptr_eq(
                        catalogue,
                        &self.catalogue
                    ) && *leased_layer == layer),
            "native dispatch of layer {layer} without its pool lease"
        );
        let mut pointers = Vec::with_capacity(geometry.experts as usize * offsets.len());
        let mut valid = Vec::with_capacity(geometry.experts as usize);
        for expert in 0..geometry.experts {
            let base = if streamed {
                self.leased
                    .iter()
                    .position(|&(leased, _)| leased == expert)
                    .map(|position| {
                        #[cfg(test)]
                        let position = if self.pool_control == PoolControl::Misindex {
                            (position + 1) % self.leased.len()
                        } else {
                            position
                        };
                        self.pool[self.leased[position].1].pointer
                    })
            } else if self.policy.ledger().tier(layer, expert)? == Tier::Gpu {
                let slot = self.policy.ledger().slot(layer, expert)?;
                Some(
                    self.physical
                        .get(slot as usize)
                        .context("native physical slot missing")?
                        .pointer,
                )
            } else {
                None
            };
            let Some(base) = base else {
                pointers.extend(std::iter::repeat_n(0, offsets.len()));
                valid.push(0);
                continue;
            };
            for offset in offsets {
                pointers.push(
                    base.checked_add(offset)
                        .context("native slot pointer overflow")?,
                );
            }
            valid.push(1);
        }
        Ok((pointers, valid))
    }

    #[cfg(test)]
    pub(in crate::backend::cuda::engine) fn tier(&self, layer: u32, expert: u32) -> Result<Tier> {
        self.policy.ledger().tier(layer, expert)
    }

    pub(in crate::backend::cuda::engine) fn wait_refill(
        &self,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        stream
            .wait(&self.refill)
            .context("native expert refill event")
    }

    #[cfg(test)]
    pub(in crate::backend::cuda::engine) fn evict_for_test(
        &mut self,
        layer: u32,
        target: u32,
    ) -> Result<u32> {
        let geometry = self.catalogue.geometry();
        let experts = geometry.experts;
        let top_k = geometry.top_k as usize;
        if self.streamed[layer as usize] {
            if !self.request_open {
                self.begin_staging_request()?;
            }
            let incoming = (0..experts)
                .find(|&expert| expert != target)
                .context("no incoming expert")?;
            self.force_routes(layer, &[incoming as i32])?;
            ensure!(
                !self.leased.iter().any(|&(leased, _)| leased == target),
                "target {target} remained leased in pool"
            );
            return Ok(incoming);
        }
        self.force_routes(layer, &[target as i32])?;
        let mut resident_ids = Vec::new();
        for expert in 0..experts {
            if expert != target && self.tier(layer, expert)? == Tier::Gpu {
                resident_ids.push(expert as i32);
            }
        }
        let decay = crate::experts::plan::F_DECAY;
        let chunks = resident_ids.len().div_ceil(top_k) as i32;
        ensure!(chunks > 0, "no other resident to warm");
        let minimum_warm_score = decay.powi(chunks - 1);
        let mut target_upper = 1.0 / (1.0 - decay);
        while target_upper >= minimum_warm_score {
            for chunk in resident_ids.chunks(top_k) {
                let misses = self.force_routes(layer, chunk)?;
                ensure!(misses == 0, "resident warming unexpectedly missed");
            }
            target_upper *= decay.powi(chunks);
        }
        let incoming = (0..experts)
            .find(|&expert| {
                expert != target && self.tier(layer, expert).is_ok_and(|tier| tier != Tier::Gpu)
            })
            .context("no incoming expert for eviction")?;
        let moves = self.force_routes(layer, &[incoming as i32])?;
        ensure!(moves == 1, "target eviction resolved {moves} experts");
        ensure!(
            self.tier(layer, target)? != Tier::Gpu,
            "target {target} remained resident"
        );
        Ok(incoming)
    }

    #[cfg(test)]
    pub(in crate::backend::cuda::engine) fn force_routes(
        &mut self,
        layer: u32,
        ids: &[i32],
    ) -> Result<usize> {
        if !self.request_open {
            self.begin_staging_request()?;
        }
        self.begin_token()?;
        let weights = vec![1.0 / self.catalogue.geometry().top_k as f32; ids.len()];
        let misses = self.resolve_native(layer, ids, &weights)?;
        self.finish_token()?;
        Ok(misses)
    }

    fn prepare_routes(&mut self, device: &Device, layer: u32, decode: &Decode) -> Result<()> {
        let geometry = self.catalogue.geometry();
        let (ids, weights) = decode.routed()?;
        self.routes.clear();
        self.readers.clear();
        self.host_experts.clear();
        self.host_weights.clear();
        for (choice, (&id, &weight)) in ids.iter().zip(weights).enumerate() {
            ensure!(
                id >= 0 && (id as u32) < geometry.experts,
                "route layer={layer} choice={choice} expert={id} outside {}",
                geometry.experts
            );
            let expert = id as u32;
            self.routes.push(crate::experts::runtime::Route {
                row: choice as u32 / geometry.top_k,
                choice: choice as u32,
                expert,
                weight: weight.to_f32(),
            });
            if self.policy.ledger().tier(layer, expert)? == Tier::Gpu {
                let slot = self.policy.ledger().slot(layer, expert)?;
                let physical = &mut self.physical[slot as usize];
                if !physical.waited {
                    let id = self
                        .policy
                        .first_read(slot)?
                        .context("resident expert has no copy event")?;
                    ensure!(
                        physical.copy.as_ref().is_some_and(|copy| copy.id == id),
                        "slot={slot} copy event differs from residency id={id}"
                    );
                    #[cfg(test)]
                    if !physical
                        .copy
                        .as_ref()
                        .context("pending copy owner missing")?
                        .event
                        .try_is_complete()?
                    {
                        self.pending_reads += 1;
                    }
                    self.events.wait(&device.stream, id)?;
                    physical.waited = true;
                }
                if !self.readers.contains(&slot) {
                    self.readers.push(slot);
                }
            }
        }
        for expert in 0..geometry.experts {
            if !self.routes.iter().any(|route| route.expert == expert)
                || self.policy.ledger().tier(layer, expert)? != Tier::Host
            {
                continue;
            }
            let block = self.policy.host_block(layer, expert)?;
            let range = self
                .transfers
                .host
                .as_ref()
                .context("host tier has no arena")?
                .block_range(block)?;
            self.host_experts.push(expert);
            self.host_weights.push(ExpertWeights::from_slot(
                Shape {
                    hidden: geometry.hidden as usize,
                    intermediate: geometry.intermediate as usize,
                },
                range,
                self.catalogue.layout(),
            )?);
        }
        Ok(())
    }

    pub(in crate::backend::cuda::engine) fn run(
        &mut self,
        device: &Device,
        decode: &mut Decode,
        layer: u32,
        ffn: BoundFfn,
        x: Tensor<bf16, 2>,
        y: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let prewake = layer == self.catalogue.geometry().first_layer;
        if prewake {
            decode.pool.prewake()?;
        }
        if let Err(error) = decode.route(device, layer as usize, &ffn, x) {
            if prewake {
                decode.pool.stop_prewake()?;
            }
            return Err(error);
        }
        self.complete(device, decode, layer, ffn, (x, y), None)
    }

    pub(in crate::backend::cuda::engine) fn all_resident(&self) -> bool {
        let geometry = self.catalogue.geometry();
        self.physical.len() == geometry.layers as usize * geometry.experts as usize
    }

    pub(in crate::backend::cuda::engine) fn has_pool(&self) -> bool {
        !self.pool.is_empty()
    }

    pub(in crate::backend::cuda::engine) fn record_all_readers(
        &mut self,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        self.readers.clear();
        self.readers.extend(0..u32::try_from(self.physical.len())?);
        let event = self.events.record(stream)?;
        self.policy.record_readers(&self.readers, event.id)?;
        for physical in &mut self.physical {
            physical.reader = Some(event.clone());
        }
        for slot in &mut self.pool {
            slot.reader = Some(event.clone());
        }
        Ok(())
    }

    pub(super) fn record_peer_readers(&mut self, device: &Device) -> Result<()> {
        let Some(peer) = &self.peer else {
            return Ok(());
        };
        let geometry = self.catalogue.geometry();
        let peer_slots = geometry
            .layers
            .saturating_sub(peer.gpu0_layers)
            .checked_mul(geometry.experts)
            .context("peer slot count overflow")?;
        if peer_slots == 0 {
            return Ok(());
        }
        ensure!(
            (peer_slots as usize) <= self.physical.len(),
            "peer slots={peer_slots} exceed physical slots={}",
            self.physical.len()
        );
        self.readers.clear();
        self.readers.extend(0..peer_slots);
        let event = self.events.record(&device.stream)?;
        self.policy.record_readers(&self.readers, event.id)?;
        for physical in &mut self.physical[..peer_slots as usize] {
            physical.waited = true;
            physical.reader = Some(event.clone());
        }
        Ok(())
    }

    pub(super) fn run_graph(
        &mut self,
        device: &Device,
        decode: &mut Decode,
        layer: u32,
        graph_layer: usize,
        ffn: BoundFfn,
        activation: (Tensor<bf16, 2>, &mut TensorMut<bf16, 2>),
    ) -> Result<()> {
        let prewake = layer == self.catalogue.geometry().first_layer;
        if prewake {
            decode.pool.prewake()?;
        }
        if let Err(error) = decode.read_route(device, layer as usize, &ffn, activation.0) {
            if prewake {
                decode.pool.stop_prewake()?;
            }
            return Err(error);
        }
        self.complete(device, decode, layer, ffn, activation, Some(graph_layer))
    }

    fn complete(
        &mut self,
        device: &Device,
        decode: &mut Decode,
        layer: u32,
        ffn: BoundFfn,
        activation: (Tensor<bf16, 2>, &mut TensorMut<bf16, 2>),
        graph: Option<usize>,
    ) -> Result<()> {
        let result = self.complete_inner(device, decode, layer, ffn, activation, graph);
        if result.is_err() {
            decode.pool.stop_prewake()?;
        }
        result
    }

    fn complete_inner(
        &mut self,
        device: &Device,
        decode: &mut Decode,
        layer: u32,
        ffn: BoundFfn,
        activation: (Tensor<bf16, 2>, &mut TensorMut<bf16, 2>),
        graph: Option<usize>,
    ) -> Result<()> {
        self.prepare_routes(device, layer, decode)?;
        let bindings = self.bindings(layer as usize, decode.slot_stream(device, layer as usize))?;
        let dispatch = self.policy.dispatch(layer, &self.routes)?;
        ensure!(
            dispatch.host_experts == self.host_experts,
            "host expert compact order differs from residency at layer={layer}"
        );
        if dispatch.host.is_empty() {
            decode.pool.stop_prewake()?;
        }
        decode.finish_with(
            device,
            ffn,
            bindings,
            Dispatch {
                active: &dispatch.active,
                generation: &dispatch.generation,
                host: self.transfers.host.clone(),
                experts: &self.host_weights,
                assignments: &dispatch.host,
                miss_rows: &dispatch.miss_rows,
                host_dma: Some(&self.transfers),
                disk: &dispatch.disk,
                disk_cpu: self.disk_cpu.as_mut(),
                layer,
            },
            activation,
            graph,
        )?;
        if !self.readers.is_empty() {
            let event = self.events.record(&device.stream)?;
            self.policy.record_readers(&self.readers, event.id)?;
            for &slot in &self.readers {
                self.physical[slot as usize].reader = Some(event.clone());
            }
        }
        Ok(())
    }

    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(super) fn finish_routed(
        &mut self,
        device: &Device,
        decode: &mut Decode,
        layer: u32,
        ffn: BoundFfn,
        activation: (Tensor<bf16, 2>, &mut TensorMut<bf16, 2>),
    ) -> Result<()> {
        self.complete(device, decode, layer, ffn, activation, None)
    }

    #[cfg(test)]
    pub(super) fn trace(&self, trace: &mut Trace) -> Result<()> {
        let geometry = self.catalogue.geometry();
        self.policy.ledger().check()?;
        let mut tiers = Vec::new();
        for layer in 0..geometry.layers {
            for expert in 0..geometry.experts {
                tiers.push(match self.policy.ledger().tier(layer, expert)? {
                    Tier::Gpu => 0.0,
                    Tier::Host => 1.0,
                    Tier::Disk => 2.0,
                });
            }
        }
        let shape = vec![geometry.layers as usize, geometry.experts as usize];
        trace.add("residency.tier".into(), shape.clone(), tiers)?;
        trace.add(
            "residency.generation".into(),
            shape,
            self.published
                .iter()
                .map(|&generation| generation as f32)
                .collect(),
        )?;
        trace.add(
            "stats.copy_wait_pending".into(),
            vec![1],
            vec![self.pending_reads as f32],
        )?;
        for (name, values) in [
            (
                "residency.moves",
                self.moves
                    .iter()
                    .flat_map(|movement| {
                        [
                            movement.layer as f32,
                            movement.expert as f32,
                            movement.victim.map_or(-1.0, |victim| victim as f32),
                        ]
                    })
                    .collect(),
            ),
            (
                "residency.source",
                self.moves
                    .iter()
                    .map(|movement| u8::from(matches!(movement.source, MoveSource::Disk)) as f32)
                    .collect(),
            ),
            (
                "residency.writeback",
                self.moves
                    .iter()
                    .map(|movement| movement.dest_block.map_or(-1.0, |block| block as f32))
                    .collect(),
            ),
        ] {
            let width = if name == "residency.moves" { 3 } else { 1 };
            trace.add(name.into(), vec![self.moves.len(), width], values)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn delay_copies(&mut self) {
        self.delay_request = true;
    }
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
mod tests {
    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn disk_copy_failure_retains_ring_gpu() -> Result<()> {
        use crate::experts::catalogue::NativeRange;
        let device = Device::new(0)?;
        let sender = device.ctx.new_stream()?;
        let root = std::env::temp_dir().join(format!("ff-disk-dma-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        let bytes: Vec<_> = (0..8192)
            .map(|i| if i < 4096 { 31u8 } else { 79 })
            .collect();
        let ranges = vec![(
            0,
            NativeRange {
                shard: Arc::from("data"),
                offset: 0,
                len: 8192,
            },
        )];
        std::fs::write(root.join("data"), &bytes)?;
        let disk = DiskReader::open_ranges(std::slice::from_ref(&ranges), 8192, &root, 1)?;
        std::fs::remove_file(root.join("data"))?;
        std::fs::remove_dir(root)?;
        let mut reader = Reader {
            disk,
            context: device.ctx.clone(),
            registrations: Vec::new(),
            copied: vec![None],
            unfenced: vec![None],
            catalogue: None,
            ranges: vec![],
            chunk_bytes: 8192,
        };
        reader.register_ring(false)?;
        let mut events = Events::new(&device.ctx, 2)?;
        for slices in [1usize, 2] {
            let dest = sender.clone_htod(&[0x55u8; 8192])?;
            let (address, _owned) = dest.device_ptr(&sender);
            let marker = device.ctx.new_event(None)?;
            let ring = reader.disk.read_ranges(&ranges, 8192)?;
            let result = reader.guarded_copy(ring, &sender, events.claim()?, |guard, _| {
                delay_stream(&sender)?;
                for index in 0..slices {
                    let offset = index * 4096;
                    unsafe {
                        copy::htod_raw(
                            address + offset as u64,
                            guard.bytes_ptr().add(offset).cast(),
                            4096,
                            &sender,
                        )?;
                    }
                }
                marker.record(&sender)?;
                anyhow::bail!("injected disk copy or terminal event failure")
            });
            ensure!(
                result.is_err() && marker.try_is_complete()? && reader.disk.slot_is_free(0),
                "disk ring reused before the submitting stream drained"
            );
            let observed = sender.clone_dtoh(&dest)?;
            assert_eq!(&observed[..4096], &bytes[..4096]);
            assert!(
                observed[4096..]
                    .iter()
                    .all(|&byte| byte == if slices == 1 { 0x55 } else { 79 })
            );
            let again = reader.disk.read_ranges(&ranges, 8192)?;
            reader.guarded_copy(again, &sender, events.claim()?, |_, ticket| {
                Ok(ticket.event.record(&sender)?)
            })?;
            assert!(!reader.disk.slot_is_free(0));
            sender.synchronize()?;
            reader.reclaim_completed()?;
            assert!(reader.disk.slot_is_free(0));
        }
        Ok(())
    }

    #[test]
    fn event_ids_reject_reused_handle_generations() -> Result<()> {
        let mut ids = vec![5, 6, 7, 8];
        assert_eq!(event_index(6, &ids)?, 1);
        ids[1] = 10;
        assert!(event_index(6, &ids).is_err());
        assert_eq!(event_index(10, &ids)?, 1);
        assert!(event_index(0, &ids).is_err());
        assert!(event_index(1, &[]).is_err());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn native_pool_replacement_failure_gpu() -> Result<()> {
        use super::super::tests::{hybrid_spec, native_fixture, tier_capacity, tier_fixture};
        let device = Device::new(0)?;
        let directory = std::env::temp_dir().join(format!("ff-native-pool-{}", std::process::id()));
        std::fs::create_dir(&directory)?;
        let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
        let format = crate::model_spec::ExpertFormat::Fp8W8a16;
        let fixture = tier_fixture(1, 2);
        let make_slots = |name: &str, pool_slots: u32| -> Result<Slots> {
            let directory = directory.join(name);
            let catalogue = native_fixture(&fixture, &directory, format)?;
            let mut cap = tier_capacity(geometry, false, format)?;
            let resident = u32::from(pool_slots != 0);
            cap.slots_per_layer = vec![resident, 0];
            cap.prefill_staging_slots = pool_slots;
            cap.spare_blocks = 1;
            cap.host_expert_bytes =
                u64::from(cap.host_blocks + cap.spare_blocks) * cap.slot_bytes();
            cap.device_expert_bytes = u64::from(pool_slots + resident) * cap.slot_bytes();
            cap.disk_bytes =
                (u64::from(geometry.layers * geometry.experts - cap.host_blocks - resident))
                    * cap.slot_bytes();
            let slots = Slots::load(
                &device,
                None,
                geometry,
                Load {
                    capacity: &cap,
                    catalogue,
                    initial: &[(0..resident).collect(), vec![]],
                    directory: &directory,
                    admission: crate::experts::plan::Admission {
                        budget_bytes_per_token: 0,
                    },
                    engines: 1,
                    disk_depth: 2,
                    max_rows: 1,
                    swiglu_rounding: crate::model_spec::SwigluRounding::Twice,
                    swiglu_limit: 0.0,
                    routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                },
            )?;
            std::fs::remove_file(directory.join("expert-fixture.bin"))?;
            std::fs::remove_dir(directory)?;
            Ok(slots)
        };
        let mut owner = make_slots("owner", 2)?;
        let mut borrower = make_slots("borrower", 0)?;
        std::fs::remove_dir(directory)?;
        borrower.prepare_shared_pool(&owner)?;
        owner.begin_staging_request()?;
        borrower.begin_staging_request()?;
        let resolve = |slots: &mut Slots, ids: &[i32]| -> Result<usize> {
            slots.begin_token()?;
            slots.resolve_native(1, ids, &[0.5, 0.5])
        };
        let read = |slots: &Slots| -> Result<Vec<Vec<u8>>> {
            slots.wait_refill(&device.stream)?;
            let (ptrs, valid) = slots.native_dispatch(1)?;
            let mut out = vec![vec![0u8; 257]; 2];
            for (id, bytes) in out.iter_mut().enumerate() {
                ensure!(valid[id] == 1, "expert {id} absent after refill");
                unsafe {
                    copy::dtoh_raw(
                        bytes.as_mut_ptr().cast(),
                        ptrs[6 * id],
                        bytes.len(),
                        &device.stream,
                    )?;
                }
            }
            device.stream.synchronize()?;
            Ok(out)
        };
        assert_eq!(resolve(&mut owner, &[0, 1])?, 2);
        let before = read(&owner)?;
        assert_ne!(before[0], before[1]);
        owner.finish_token()?;
        for (ids, tier) in [([2, 3], Tier::Host), ([4, 5], Tier::Disk)] {
            for id in ids {
                assert_eq!(borrower.tier(1, id as u32)?, tier);
            }
            borrower.pool_control = PoolControl::FailSecondUpload;
            let failure = borrower
                .with_shared_pool(&mut owner, |slots| resolve(slots, &ids))
                .expect_err("injected partial replacement must fail");
            ensure!(
                failure
                    .chain()
                    .any(|cause| cause.to_string() == "injected second native pool upload failure"),
                "unexpected replacement failure: {failure:#}"
            );
            assert!(owner.native_dispatch(1).is_err());
            borrower.finish_token()?;
            borrower.pool_control = PoolControl::None;
            for id in ids {
                assert_eq!(borrower.tier(1, id as u32)?, tier);
            }
            let retried = borrower.with_shared_pool(&mut owner, |slots| resolve(slots, &ids))?;
            assert_eq!(retried, 2);
            borrower.finish_token()?;
            assert_eq!(resolve(&mut owner, &[0, 1])?, 2);
            assert_eq!(read(&owner)?, before);
            owner.finish_token()?;
            println!(
                "PASS native pool tier={tier:?} failed_upload=2 retried={retried} owner_bytes=exact"
            );
        }
        Ok(())
    }

    #[test]
    fn route_stamps_group_chunk_rows_into_tokens() -> Result<()> {
        let stamps = [
            RouteStamp {
                layer: 0,
                rows: 2,
                experts: vec![10, 11, 12, 13],
            },
            RouteStamp {
                layer: 1,
                rows: 2,
                experts: vec![20, 21, 22, 23],
            },
        ];
        let tokens = group_route_stamps(&stamps, 2, 24, 2)?;
        assert_eq!(
            tokens,
            vec![
                vec![(0, 10), (0, 11), (1, 20), (1, 21)],
                vec![(0, 12), (0, 13), (1, 22), (1, 23)],
            ]
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn host_staging_failed_event_gpu() -> Result<()> {
        let device = Device::new(0)?;
        let host = HostBlocks::new(2, 128)?;
        for (i, word) in [0x3141, 0x5979].into_iter().enumerate() {
            host.claim(i as u32)?.slice()?.fill(bf16::from_bits(word));
        }
        let mut dma = Transfers {
            host: Some(host.clone()),
            backing: None,
            pinned: false,
            host_use: (0..2).map(|_| RefCell::default()).collect(),
            stages: (0..2)
                .map(|_| {
                    Ok(RefCell::new(Stage {
                        values: pinned_zeros(&device.ctx, 128)?,
                        pending: None,
                        event: None,
                        destination: None,
                    }))
                })
                .collect::<Result<_>>()?,
            h2d: device.upload.clone(),
            d2h: device.ctx.new_stream()?,
            per_direction: 1,
            h2d_cursor: 0,
            d2h_cursor: 1,
            fail_write_record: false,
        };
        let target = device.stream.alloc_zeros::<u16>(128)?;
        device.stream.synchronize()?;
        let address = target.device_ptr(&device.stream).0;
        let (source, stage) = dma.source_host(0)?;
        dma.arm(0, stage, &dma.h2d)?;
        delay_stream(&dma.h2d)?;
        unsafe {
            copy::htod_raw(address, source as *const std::ffi::c_void, 256, &dma.h2d)?;
        }
        let done = dma.h2d.record_event(None)?;
        let _ = dma.source_host(1)?;
        ensure!(
            done.try_is_complete()?,
            "H2D source stage replaced before completion"
        );
        assert_eq!(device.stream.clone_dtoh(&target)?, [0x3141; 128]);
        let mut events = Events::new(&device.ctx, 4)?;
        delay_stream(&dma.d2h)?;
        dma.fail_write_record = true;
        assert!(dma.write_back(address, 1, 256, &mut events).is_err());
        assert!(dma.ready_host(1).is_err());
        let source2 = device.stream.clone_htod(&[0x2468u16; 128])?;
        device.stream.synchronize()?;
        dma.write_back(source2.device_ptr(&device.stream).0, 1, 256, &mut events)?;
        dma.ready_host(1)?;
        let guard = host.lease(&[1])?;
        assert!(guard.read(1)?.iter().all(|v| v.to_bits() == 0x2468));
        Ok(())
    }

    #[test]
    fn slot_publications_and_lifetimes_reject_stale_state() -> Result<()> {
        check_publish(16, 3, Some(1), 0x1000, 0x2000, 7, 0)?;
        check_publish(16, 3, None, 0x1000, 0x2000, 8, 7)?;
        assert!(check_publish(16, 3, None, 0x1000, 0x2000, 7, 7).is_err());
        assert!(check_publish(16, 3, None, 0x1000, 0x2000, 6, 7).is_err());
        assert!(check_publish(16, 16, Some(1), 0x1000, 0x2000, 7, 0).is_err());
        assert!(check_publish(16, 3, Some(3), 0x1000, 0x2000, 7, 0).is_err());
        assert!(check_publish(16, 3, Some(1), 0x1002, 0x2000, 7, 0).is_err());
        assert!(check_publish(16, 3, Some(1), 0x1000, 0x2000, 0, 0).is_err());
        check_lifetime([Some(3), Some(7)], [Some(3), Some(7)])?;
        assert!(check_lifetime([Some(3), Some(7)], [Some(3), None]).is_err());
        assert!(check_lifetime([Some(3), Some(7)], [Some(3), Some(6)]).is_err());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "authorized GPU window; device traps run in separate processes"]
    fn slot_publication_epochs_gpu() -> Result<()> {
        use cudarc::driver::sys::CUresult;
        use std::{io::Write, process::Command};

        let Ok(case) = std::env::var("FF_MOE_CHILD") else {
            for case in [
                "publication_valid",
                "publication_equal",
                "publication_older",
                "publication_victim",
            ] {
                let output = Command::new(std::env::current_exe()?)
                    .args([
                        "backend::cuda::engine::moe::residency::tests::slot_publication_epochs_gpu",
                        "--exact",
                        "--include-ignored",
                        "--test-threads=1",
                        "--nocapture",
                    ])
                    .env("FF_MOE_CHILD", case)
                    .output()?;
                let log = String::from_utf8_lossy(&output.stdout);
                let expected = if case == "publication_valid" { 0 } else { 3 };
                ensure!(
                    output.status.code() == Some(expected)
                        && log.contains("running 1 test")
                        && log.contains(&format!("PASS slot_publication_epoch case={case}")),
                    "publication child case={case} exit={:?} stdout={log} stderr={}",
                    output.status.code(),
                    String::from_utf8_lossy(&output.stderr)
                );
                print!("{log}");
            }
            return Ok(());
        };
        let device = Device::new(0)?;
        let stream = &device.stream;
        let module = super::super::super::super::cubin::module(&device.ctx, "moe_route")?;
        let function = module.load_function("moe_slot_publish")?;
        let cases = match case.as_str() {
            "publication_valid" => vec![(1, 7, 8, -1), (0, 99, 1, -1), (1, 7, u64::MAX, 1)],
            "publication_equal" => vec![(1, 7, 7, -1)],
            "publication_older" => vec![(1, 7, 6, -1)],
            "publication_victim" => vec![(1, 7, 8, 0)],
            _ => anyhow::bail!("unknown publication child case={case}"),
        };
        for (incoming_valid, previous, epoch, victim) in cases {
            let mut gate_up = stream.clone_htod(&[0x1000u64, 0x5000])?;
            let mut down = stream.clone_htod(&[0x2000u64, 0x6000])?;
            let mut valid = stream.clone_htod(&[incoming_valid, 1u32])?;
            let mut generation = stream.clone_htod(&[previous, 13u64])?;
            // SAFETY: the four tables each own two entries; the kernel stores metadata only.
            let launch = unsafe {
                stream
                    .launch_builder(&function)
                    .arg(&mut gate_up)
                    .arg(&mut down)
                    .arg(&mut valid)
                    .arg(&mut generation)
                    .arg(&2i32)
                    .arg(&0i32)
                    .arg(&victim)
                    .arg(&0x3000u64)
                    .arg(&0x4000u64)
                    .arg(&epoch)
                    .launch(super::super::super::super::ops::grid(1, 1))
            };
            let outcome = launch.and_then(|_| stream.synchronize());
            if case != "publication_valid" {
                let error = outcome
                    .context("DEFECT stale publication did not trap")
                    .expect_err("DEFECT stale publication did not trap");
                let driver = error
                    .downcast_ref::<cudarc::driver::DriverError>()
                    .context("publication child did not return a driver error")?;
                ensure!(
                    matches!(
                        driver.0,
                        CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION
                            | CUresult::CUDA_ERROR_LAUNCH_FAILED
                    ),
                    "publication child case={case} unrelated driver error={driver:?}"
                );
                println!("PASS slot_publication_epoch case={case} error={driver:?}");
                std::io::stdout().flush()?;
                std::process::exit(3);
            }
            outcome?;
            let removed = victim == 1;
            ensure!(
                stream.clone_dtoh(&gate_up)? == [0x3000, if removed { 0 } else { 0x5000 }]
                    && stream.clone_dtoh(&down)? == [0x4000, if removed { 0 } else { 0x6000 }]
                    && stream.clone_dtoh(&valid)? == [1, u32::from(!removed)]
                    && stream.clone_dtoh(&generation)? == [epoch, if removed { 0 } else { 13 }],
                "DEFECT publication metadata differs previous={previous} epoch={epoch} victim={victim}"
            );
        }
        println!(
            "PASS slot_publication_epoch case={case} newer=true inactive=true victim_cleared=true"
        );
        Ok(())
    }
}
