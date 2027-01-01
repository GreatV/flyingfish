//! Native expert DMA ring reader and host staging transfer machinery.
use super::*;

#[cfg(feature = "cuda")]
impl Reader {
    pub(in crate::backend::gpu) fn scan(
        device: &Device,
        directory: &std::path::Path,
        catalogue: &Arc<ExpertCatalogue>,
        slots: usize,
        workers: usize,
        chunk: usize,
        half: bool,
    ) -> Result<Self> {
        use crate::generate::prefill::READER_COUNTS;
        // Scan jobs stay on `workers` threads. The pool setup (ring slots, resident layers) uses one thread per
        // processor available to the process, at most the largest probed reader count.
        let setup = workers
            .max(std::thread::available_parallelism().map_or(1, |n| n.get()))
            .min(READER_COUNTS[READER_COUNTS.len() - 1]);
        let disk = DiskReader::open_native(
            catalogue,
            directory,
            u32::try_from(slots)?,
            workers,
            setup,
            Some((chunk, half)),
        )?;
        Self::new(device, false, disk, catalogue)
    }

    pub(in crate::backend::gpu) fn enqueue_batch(
        &mut self,
        sequence: usize,
        index: usize,
    ) -> Result<u32> {
        if self.free_slots() == 0 {
            self.reclaim_completed()?;
            if self.free_slots() == 0 {
                self.sync_oldest()?;
            }
        }
        let catalogue = self.catalogue.as_ref().context("missing batch catalogue")?;
        let n = catalogue.geometry().experts as usize;
        self.disk.enqueue(
            catalogue,
            u32::try_from(index / n)?,
            u32::try_from(index % n)?,
            sequence,
        )
    }

    pub(in crate::backend::gpu) fn upload_batch(
        &mut self,
        ring: u32,
        dst: &mut crate::backend::gpu::CudaSlice<u8>,
        sender: &Arc<CudaStream>,
        events: &mut Events,
    ) -> Result<Ticket> {
        use crate::backend::gpu::DevicePtrMut;
        self.disk.await_read(ring)?;
        let bytes = self
            .catalogue
            .as_ref()
            .context("missing scan layout")?
            .slot_bytes();
        ensure!(
            bytes == dst.len() as u64,
            "expert scan upload byte count mismatch"
        );
        let ticket = events.claim()?;
        let (target, _guard) = dst.device_ptr_mut(sender);
        self.guarded_copy(ring, sender, ticket.clone(), |lease, done| {
            submit_disk_copies(lease, target, sender)?;
            done.event.record(sender)?;
            Ok(())
        })?;
        Ok(ticket)
    }
}

impl Reader {
    pub(super) fn new(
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

    pub(super) fn register_ring(&mut self, portable: bool) -> Result<()> {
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

    pub(super) fn guarded_copy(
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

    pub(in crate::backend::gpu) fn validate(&self, layer: u32, item: u32) -> Result<()> {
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

    pub(in crate::backend::gpu) fn reclaim_completed(&mut self) -> Result<()> {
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
    pub(in crate::backend::gpu) fn read_layer(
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

    pub(in crate::backend::gpu) fn read(&mut self, layer: u32, item: u32) -> Result<u32> {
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

impl Transfers {
    pub(super) fn new(
        device: &Device,
        storage: &crate::backend::gpu::weights::ExpertStorage,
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

    pub(super) fn arm(
        &self,
        block: u32,
        staging: Option<usize>,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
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

    pub(super) fn ready_host(&self, block: u32) -> Result<()> {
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

    pub(super) fn wait_host(&self, block: u32, stream: &Arc<CudaStream>) -> Result<()> {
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

    pub(super) fn source_host(&mut self, block: u32) -> Result<(u64, Option<usize>)> {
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

    pub(super) fn write_back(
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
            crate::backend::gpu::copy::dtoh_raw(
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

    pub(super) fn copied_host(&self, block: u32, staging: Option<usize>, event: &Ticket) {
        let mut usage = self.host_use[block as usize].borrow_mut();
        usage.event = Some(event.clone());
        usage.pending = None;
        if let Some(index) = staging {
            let mut stage = self.stages[index].borrow_mut();
            stage.event = Some(event.clone());
            stage.pending = None;
        }
    }

    pub(super) fn copy_host_block(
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

    pub(super) fn finish(&self) -> Result<()> {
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
