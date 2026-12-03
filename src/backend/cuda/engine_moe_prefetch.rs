//! Bounded native disk reads with one owner of the registered ring.
use super::*;
use crate::experts::span::{Prefetch, Requested, Retired};
use std::sync::mpsc::sync_channel;
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError};
use std::thread::JoinHandle;

struct Read {
    reader: Reader,
    layer: u32,
    expert: u32,
    reclaimed: Vec<u32>,
}

struct Completed {
    reader: Reader,
    layer: u32,
    expert: u32,
    result: Result<u32>,
    reclaimed: Vec<u32>,
}

pub(in crate::backend::cuda) struct ReadAhead {
    queue: Option<Prefetch>,
    depth: u32,
    input: Option<SyncSender<Read>>,
    output: Option<Receiver<Completed>>,
    worker: Option<JoinHandle<()>>,
    pending: bool,
    failed: bool,
    predictions: Vec<(u32, u32)>,
    forecast: Vec<(u32, u32)>,
    consumed: Vec<(u32, u32)>,
    taken: Vec<bool>,
    recycled: Vec<u32>,
    pub stats: [u64; 6],
    #[cfg(test)]
    copy_polls: usize,
    #[cfg(test)]
    pub(in crate::backend::cuda) claims: u64,
    #[cfg(test)]
    pub(in crate::backend::cuda) reclaims: u64,
}

impl ReadAhead {
    pub(in crate::backend::cuda) fn new(staging: u32, rings: u32, experts: u32) -> Result<Self> {
        ensure!(
            staging > 0 && experts > 0,
            "prefetch staging={staging} experts={experts}"
        );
        let depth = staging.min(rings);
        if rings == 0 {
            return Ok(Self {
                queue: None,
                depth,
                input: None,
                output: None,
                worker: None,
                pending: false,
                failed: false,
                predictions: Vec::new(),
                forecast: Vec::with_capacity(experts as usize),
                consumed: Vec::with_capacity(experts as usize),
                taken: Vec::new(),
                recycled: Vec::new(),
                stats: [0; 6],
                #[cfg(test)]
                copy_polls: 0,
                #[cfg(test)]
                claims: 0,
                #[cfg(test)]
                reclaims: 0,
            });
        }
        let queue = Some(Prefetch::new(depth, rings)?);
        let (input, requests) = sync_channel::<Read>(1);
        let (results, output) = sync_channel(1);
        let worker = std::thread::Builder::new()
            .name("expert-read-ahead".into())
            .spawn(move || {
                let mut copied = vec![false; rings as usize];
                while let Ok(mut request) = requests.recv() {
                    for (previous, copy) in copied.iter_mut().zip(&request.reader.copied) {
                        *previous = copy.is_some();
                    }
                    let result = (|| {
                        request.reader.context.bind_to_thread()?;
                        request.reader.read(request.layer, request.expert)
                    })();
                    request.reclaimed.clear();
                    for (slot, &was_copied) in copied.iter().enumerate() {
                        if was_copied && request.reader.copied[slot].is_none() {
                            request.reclaimed.push(slot as u32);
                        }
                    }
                    if results
                        .send(Completed {
                            reader: request.reader,
                            layer: request.layer,
                            expert: request.expert,
                            result,
                            reclaimed: request.reclaimed,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .context("spawn native expert read-ahead worker")?;
        Ok(Self {
            queue,
            depth,
            input: Some(input),
            output: Some(output),
            worker: Some(worker),
            pending: false,
            failed: false,
            predictions: Vec::with_capacity(depth as usize),
            forecast: Vec::with_capacity(experts as usize),
            consumed: Vec::with_capacity(experts as usize),
            taken: vec![false; rings as usize],
            recycled: Vec::with_capacity(rings as usize),
            stats: [0; 6],
            #[cfg(test)]
            copy_polls: 0,
            #[cfg(test)]
            claims: 0,
            #[cfg(test)]
            reclaims: 0,
        })
    }

    pub(in crate::backend::cuda) fn release(&mut self, ring: u32) -> Result<()> {
        let taken = self
            .taken
            .get_mut(ring as usize)
            .context("prefetch reclaimed ring outside allocation")?;
        if *taken {
            ensure!(
                self.queue
                    .as_mut()
                    .context("prefetch ring has no queue")?
                    .release(ring),
                "prefetch taken ring={ring} has no queue owner"
            );
            *taken = false;
            #[cfg(test)]
            {
                self.reclaims += 1;
            }
        }
        Ok(())
    }

    pub(in crate::backend::cuda) fn receive_reader(
        &mut self,
        disk: &mut Option<Reader>,
        wait: bool,
    ) -> Result<bool> {
        ensure!(
            !self.failed,
            "native read-ahead is invalid after an earlier failure"
        );
        if !self.pending {
            return Ok(false);
        }
        let completed = (|| -> Result<Option<Completed>> {
            let output = self
                .output
                .as_ref()
                .context("prefetch pending read has no receiver")?;
            if wait {
                return Ok(Some(
                    output.recv().context("native read-ahead worker stopped")?,
                ));
            }
            match output.try_recv() {
                Ok(completed) => Ok(Some(completed)),
                Err(TryRecvError::Empty) => Ok(None),
                Err(TryRecvError::Disconnected) => {
                    anyhow::bail!("native read-ahead worker disconnected")
                }
            }
        })()
        .inspect_err(|_| {
            self.failed = true;
            self.pending = false;
        })?;
        let Some(completed) = completed else {
            return Ok(false);
        };
        self.failed = true;
        self.pending = false;
        ensure!(
            disk.is_none(),
            "prefetch completion has a second disk reader owner"
        );
        *disk = Some(completed.reader);
        let mut reclaimed = completed.reclaimed;
        for ring in reclaimed.drain(..) {
            self.release(ring)?;
        }
        self.recycled = reclaimed;
        let ring = match completed.result {
            Ok(ring) => ring,
            Err(error) => {
                self.failed = true;
                return Err(error).context("native expert prefetch read failed");
            }
        };
        self.queue
            .as_mut()
            .context("prefetch completion has no queue")?
            .complete(completed.layer, completed.expert, ring)?;
        self.failed = false;
        self.stats[0] += 1;
        Ok(true)
    }

    fn receive(&mut self, slots: &mut Slots, wait: bool) -> Result<bool> {
        self.receive_reader(&mut slots.disk, wait)
    }

    fn reclaim_copy(&mut self, reader: &mut Reader, ring: usize, wait: bool) -> Result<()> {
        let result = (|| {
            let copy = reader.copied[ring]
                .as_ref()
                .context("prefetch copied ring has no event")?;
            if wait {
                copy.event.synchronize()?;
            }
            reader.disk.reclaim(ring as u32, copy.id)?;
            reader.copied[ring] = None;
            self.release(ring as u32)
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    pub(in crate::backend::cuda) fn reclaim_reader(
        &mut self,
        disk: &mut Option<Reader>,
        wait: bool,
    ) -> Result<bool> {
        ensure!(
            !self.failed,
            "native read-ahead is invalid after an earlier failure"
        );
        let Some(reader) = disk.as_mut() else {
            return Ok(false);
        };
        let mut reclaimed = false;
        for ring in 0..reader.copied.len() {
            let Some(copy) = &reader.copied[ring] else {
                continue;
            };
            #[cfg(test)]
            {
                self.copy_polls += 1;
            }
            if copy
                .event
                .try_is_complete()
                .inspect_err(|_| self.failed = true)?
            {
                self.reclaim_copy(reader, ring, false)?;
                reclaimed = true;
            }
        }
        if !reclaimed && wait {
            let ring = reader
                .copied
                .iter()
                .enumerate()
                .filter_map(|(ring, copy)| copy.as_ref().map(|copy| (copy.id, ring)))
                .min()
                .map(|(_, ring)| ring);
            if let Some(ring) = ring {
                self.reclaim_copy(reader, ring, true)?;
                reclaimed = true;
            }
        }
        Ok(reclaimed)
    }

    fn reclaim(&mut self, slots: &mut Slots, wait: bool) -> Result<bool> {
        self.reclaim_reader(&mut slots.disk, wait)
    }

    pub(in crate::backend::cuda) fn drive_reader(
        &mut self,
        disk: &mut Option<Reader>,
        h2d_context: &Arc<CudaContext>,
    ) -> Result<()> {
        self.poll_reader(disk)?;
        self.submit_reader(disk, h2d_context)
    }

    fn poll_reader(&mut self, disk: &mut Option<Reader>) -> Result<()> {
        ensure!(
            !self.failed,
            "native read-ahead is invalid after an earlier failure"
        );
        self.receive_reader(disk, false)?;
        if !self.pending {
            self.reclaim_reader(disk, false)?;
        }
        Ok(())
    }

    fn submit_reader(
        &mut self,
        disk: &mut Option<Reader>,
        h2d_context: &Arc<CudaContext>,
    ) -> Result<()> {
        if self.pending {
            return Ok(());
        }
        let next = self.queue.as_mut().and_then(Prefetch::begin_read);
        if let Some((layer, expert)) = next {
            self.failed = true;
            let reader = disk.as_ref().context("prefetch disk reader has no owner")?;
            ensure!(
                reader.copied.len() == self.taken.len(),
                "prefetch reader rings={} differ from setup rings={}",
                reader.copied.len(),
                self.taken.len()
            );
            ensure!(
                self.recycled.is_empty() && self.recycled.capacity() >= self.taken.len(),
                "prefetch completion scratch len={} capacity={} rings={}",
                self.recycled.len(),
                self.recycled.capacity(),
                self.taken.len()
            );
            ensure!(
                Arc::ptr_eq(&reader.context, h2d_context),
                "prefetch reader and H2D stream contexts differ: layer={layer} expert={expert}"
            );
            reader.validate(layer, expert)?;
            let input = self.input.as_ref().context("prefetch input is closed")?;
            let request = Read {
                reader: disk.take().context("validated prefetch reader missing")?,
                layer,
                expert,
                reclaimed: std::mem::take(&mut self.recycled),
            };
            if let Err(error) = input.send(request) {
                *disk = Some(error.0.reader);
                self.recycled = error.0.reclaimed;
                anyhow::bail!(
                    "native read-ahead submission failed for layer={layer} expert={expert}"
                );
            }
            self.failed = false;
            self.pending = true;
        }
        Ok(())
    }

    pub(in crate::backend::cuda::engine) fn drive(&mut self, slots: &mut Slots) -> Result<()> {
        self.drive_reader(&mut slots.disk, slots.transfers.h2d.context())
    }

    fn discard(&mut self, slots: &mut Slots, ring: u32) -> Result<()> {
        slots
            .disk
            .as_ref()
            .context("prefetch discard has no reader owner")?
            .disk
            .discard(ring)?;
        self.stats[2] += slots.catalogue.slot_bytes();
        Ok(())
    }

    pub(in crate::backend::cuda::engine) fn begin_layer(
        &mut self,
        slots: &mut Slots,
        layer: u32,
        plan: &SpanPlan,
    ) -> Result<()> {
        self.receive(slots, true)?;
        self.retire_forecast(layer, plan)?;
        self.consumed
            .retain(|&(completed_layer, _)| completed_layer >= layer);
        let mut index = 0;
        while index < self.predictions.len() {
            let (predicted_layer, expert) = self.predictions[index];
            if predicted_layer <= layer
                && !(predicted_layer == layer && plan.staged().contains(&expert))
            {
                if let Retired::Loaded(ring) = self
                    .queue
                    .as_mut()
                    .context("prefetch cancellation has no queue")?
                    .cancel(predicted_layer, expert)?
                {
                    self.discard(slots, ring)?;
                }
                self.predictions.remove(index);
            } else {
                index += 1;
            }
        }
        self.prime(slots, layer, plan)
    }

    pub(in crate::backend::cuda::engine) fn prime(
        &mut self,
        slots: &mut Slots,
        layer: u32,
        plan: &SpanPlan,
    ) -> Result<()> {
        self.poll_reader(&mut slots.disk)?;
        for &expert in plan.staged() {
            if slots.policy.ledger().tier(layer, expert)? != Tier::Disk
                || self.predictions.contains(&(layer, expert))
                || self.consumed.contains(&(layer, expert))
            {
                continue;
            }
            let queue = self
                .queue
                .as_mut()
                .context("disk prefetch has no setup ring")?;
            if queue.entries() >= self.depth {
                break;
            }
            let (requested, retired) = queue.request(layer, expert, false, false)?;
            ensure!(
                matches!(requested, Requested::Queued | Requested::Present) && retired.is_none(),
                "prefetch non-demand request={requested:?} retired={retired:?}"
            );
            self.predictions.push((layer, expert));
            self.stats[3] += 1;
        }
        self.submit_reader(&mut slots.disk, slots.transfers.h2d.context())
    }

    pub(in crate::backend::cuda::engine) fn predict(
        &mut self,
        slots: &mut Slots,
        layer: u32,
        plan: &SpanPlan,
    ) -> Result<()> {
        ensure!(
            self.forecast.is_empty(),
            "prefetch forecast for layer={layer} overlaps an earlier layer"
        );
        for &expert in plan.staged() {
            if slots.policy.ledger().tier(layer, expert)? == Tier::Disk {
                ensure!(
                    self.forecast.len() < self.forecast.capacity(),
                    "prefetch forecast exceeds experts={}",
                    self.forecast.capacity()
                );
                self.forecast.push((layer, expert));
            }
        }
        self.prime(slots, layer, plan)
    }

    fn retire_forecast(&mut self, layer: u32, plan: &SpanPlan) -> Result<()> {
        ensure!(
            self.forecast
                .iter()
                .all(|&(predicted, _)| predicted >= layer),
            "prefetch forecast precedes actual layer={layer}"
        );
        self.stats[4] += self
            .forecast
            .iter()
            .filter(|&&(predicted, expert)| predicted == layer && !plan.staged().contains(&expert))
            .count() as u64;
        self.forecast.retain(|&(predicted, _)| predicted > layer);
        Ok(())
    }

    pub(in crate::backend::cuda::engine) fn demand(
        &mut self,
        slots: &mut Slots,
        layer: u32,
        expert: u32,
    ) -> Result<u32> {
        ensure!(
            self.queue.is_some(),
            "disk demand layer={layer} expert={expert} has no setup ring"
        );
        self.receive(slots, true)?;
        let predicted = self.predictions.contains(&(layer, expert));
        ensure!(
            !self.consumed.contains(&(layer, expert)),
            "prefill disk expert layer={layer} expert={expert} was streamed twice"
        );
        if !predicted
            && self
                .queue
                .as_ref()
                .context("prefetch demand has no queue")?
                .entries()
                >= self.depth
            && !self.predictions.is_empty()
        {
            let (old_layer, old_expert) = self.predictions.remove(0);
            if let Retired::Loaded(ring) = self
                .queue
                .as_mut()
                .context("prefetch cancellation has no queue")?
                .cancel(old_layer, old_expert)?
            {
                self.discard(slots, ring)?;
            }
        }
        let (_, retired) = self
            .queue
            .as_mut()
            .context("prefetch demand has no queue")?
            .request(layer, expert, true, false)?;
        ensure!(
            retired.is_none(),
            "prefetch demand retired an untracked ring={retired:?}"
        );
        self.predictions
            .retain(|&request| request != (layer, expert));
        loop {
            if let Some(ring) = self
                .queue
                .as_mut()
                .context("prefetch demand has no queue")?
                .take(layer, expert)
            {
                ensure!(
                    !self.taken[ring as usize],
                    "prefetch ring={ring} was already taken"
                );
                self.taken[ring as usize] = true;
                #[cfg(test)]
                {
                    self.claims += 1;
                }
                ensure!(
                    self.consumed.len() < self.consumed.capacity(),
                    "prefetch consumed experts exceed capacity={}",
                    self.consumed.capacity()
                );
                self.consumed.push((layer, expert));
                self.stats[1] += u64::from(predicted);
                return Ok(ring);
            }
            self.drive(slots)?;
            if !self.pending {
                ensure!(
                    self.reclaim(slots, true)?,
                    "prefetch demand layer={layer} expert={expert} cannot make ring progress"
                );
                self.drive(slots)?;
            }
            ensure!(
                self.pending,
                "prefetch demand layer={layer} expert={expert} has no queued read"
            );
            self.receive(slots, true)?;
        }
    }

    pub(in crate::backend::cuda::engine) fn finish(&mut self, slots: &mut Slots) -> Result<()> {
        self.receive(slots, true)?;
        while let Some((layer, expert)) = self.predictions.pop() {
            if let Retired::Loaded(ring) = self
                .queue
                .as_mut()
                .context("prefetch cancellation has no queue")?
                .cancel(layer, expert)?
            {
                self.discard(slots, ring)?;
            }
        }
        while self.reclaim(slots, true)? {}
        self.consumed.clear();
        self.forecast.clear();
        ensure!(
            self.queue.as_ref().is_none_or(|queue| queue.entries() == 0)
                && self.taken.iter().all(|taken| !taken)
                && (self.depth == 0 || slots.disk.is_some()),
            "prefetch finish entries={} taken={:?} reader_owned={}",
            self.queue.as_ref().map_or(0, Prefetch::entries),
            self.taken,
            slots.disk.is_some()
        );
        self.stats[5] += 1;
        Ok(())
    }
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        self.input.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a GPU window"]
    fn prime_polls_each_delayed_copy_once_gpu() -> Result<()> {
        use crate::backend::cuda::engine::moe::tests::{hybrid_spec, tier_capacity, tier_fixture};
        ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
        let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
        let cap = tier_capacity(geometry, false, crate::model_spec::ExpertFormat::Bf16)?;
        let root =
            std::env::temp_dir().join(format!("flyingfish-prefetch-prime-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        let result = Engine::load_moe_placed(
            &tier_fixture(0, 8),
            &root,
            &cap,
            &[vec![0, 1, 2, 3], vec![0, 1, 2, 3]],
            crate::experts::plan::Admission {
                budget_bytes_per_token: u64::from(cap.spare_blocks) * cap.slot_bytes(),
            },
            2,
            8,
        );
        std::fs::remove_dir_all(root)?;
        let mut engine = result?;
        let slots = engine.moe_slots.as_mut().context("missing fixture slots")?;
        let mut ahead = ReadAhead::new(2, 2, 16)?;
        let plan = SpanPlan::new(&geometry, cap.slot_bytes(), 2, 2)?;
        let stream = slots.transfers.h2d.clone();
        let words = usize::try_from(cap.slot_bytes() / 2)?;
        let target = stream.alloc_zeros::<bf16>(2 * words)?;
        let base = target.device_ptr(&stream).0;
        let mut expected = vec![bf16::ZERO; 2 * words];
        let mut events = Events::new(&engine.device.ctx, 2)?;
        let rings = [ahead.demand(slots, 0, 14)?, ahead.demand(slots, 0, 15)?];
        ensure!(rings[0] != rings[1] && ahead.claims == 2);
        let reader = slots.disk.as_mut().context("missing disk reader")?;
        let mut guards = Vec::with_capacity(2);
        for (i, &r) in rings.iter().enumerate() {
            let guard = reader.disk.values(r)?;
            guard.copy_logical(&mut expected[i * words..(i + 1) * words])?;
            submit_disk_copies(&guard, base + (i as u64) * cap.slot_bytes(), &stream)?;
            guards.push(guard);
        }
        unsafe extern "C" fn delayed(data: *mut std::ffi::c_void) {
            let receiver = unsafe { Box::from_raw(data.cast::<Receiver<()>>()) };
            let _ = receiver.recv();
        }
        let (release, wait) = sync_channel::<()>(1);
        let wait = Box::into_raw(Box::new(wait));
        if let Err(error) =
            unsafe { crate::backend::cuda::launch_host_func(&stream, delayed, wait.cast()) }
        {
            unsafe {
                drop(Box::from_raw(wait));
            }
            return Err(error);
        }
        let check = (|| -> Result<()> {
            for (guard, r) in guards.into_iter().zip(rings) {
                let ticket = events.record(&stream)?;
                guard.copied(ticket.id)?;
                reader.copied[r as usize] = Some(ticket);
            }
            Ok(())
        })();
        let observed = check.and_then(|()| {
            let before = ahead.copy_polls;
            ahead.prime(slots, 0, &plan)?;
            ensure!(ahead.copy_polls - before == 2 && ahead.reclaims == 0 && ahead.stats[2] == 0);
            Ok(())
        });
        drop(release);
        stream.synchronize()?;
        observed?;
        ahead.prime(slots, 0, &plan)?;
        ahead.finish(slots)?;
        ensure!(ahead.claims == 2 && ahead.reclaims == 2 && ahead.stats[2] == 0);
        ensure!(stream.clone_dtoh(&target)? == expected);
        Ok(())
    }

    #[test]
    fn disconnected_prefetch_completion_is_terminal() -> Result<()> {
        for wait in [false, true] {
            let mut ahead = ReadAhead::new(1, 0, 1)?;
            let (sender, receiver) = sync_channel(1);
            drop(sender);
            ahead.output = Some(receiver);
            ahead.pending = true;
            assert!(ahead.receive_reader(&mut None, wait).is_err());
            assert!(ahead.failed && !ahead.pending);
        }
        Ok(())
    }

    fn registered_reader(device: &Device, rings: u32) -> Result<Reader> {
        use crate::backend::cuda::engine::moe::tests::{native_fixture, tier_fixture};
        let root =
            std::env::temp_dir().join(format!("flyingfish-prefetch-reader-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        let result = (|| {
            let catalogue = native_fixture(
                &tier_fixture(0, 2),
                &root,
                crate::model_spec::ExpertFormat::Bf16,
            )?;
            Reader::new(
                device,
                false,
                DiskReader::open(&catalogue, &root, rings)?,
                &catalogue,
            )
        })();
        std::fs::remove_dir_all(root)?;
        result
    }

    #[test]
    #[ignore = "requires a GPU window"]
    fn prefetch_failure_preserves_registration_gpu() -> Result<()> {
        ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
        let device = Device::new(0)?;
        let mut disk = Some(registered_reader(&device, 2)?);
        let spans = disk.as_ref().unwrap().disk.ring_spans();
        for bad_layer in [true, false] {
            let mut ahead = ReadAhead::new(2, 2, 16)?;
            let layer = if bad_layer { u32::MAX } else { 0 };
            if !bad_layer {
                let (sender, receiver) = sync_channel(1);
                drop(receiver);
                ahead.input = Some(sender);
            }
            ahead
                .queue
                .as_mut()
                .unwrap()
                .request(layer, 0, false, false)?;
            let recycled = ahead.recycled.as_ptr();
            ensure!(ahead.drive_reader(&mut disk, &device.ctx).is_err());
            ensure!(ahead.failed && !ahead.pending && ahead.recycled.as_ptr() == recycled);
            ensure!(disk.as_ref().unwrap().disk.ring_spans() == spans);
            ensure!(ahead.drive_reader(&mut disk, &device.ctx).is_err());
        }
        let reader = disk.as_mut().unwrap();
        let ring = reader.read(0, 0)?;
        let mut events = Events::new(&device.ctx, 2)?;
        let ticket = events.record(&device.stream)?;
        reader.disk.values(ring)?.copied(ticket.id + 1)?;
        let id = ticket.id;
        reader.copied[ring as usize] = Some(ticket);
        let mut ahead = ReadAhead::new(2, 2, 16)?;
        ensure!(ahead.reclaim_copy(reader, ring as usize, true).is_err());
        ensure!(
            ahead.failed
                && reader.copied[ring as usize].as_ref().unwrap().id == id
                && !reader.disk.slot_is_free(ring as usize)
        );
        Ok(())
    }

    #[test]
    fn forecast_cancellations_ignore_read_completion() -> Result<()> {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 2,
            experts: 16,
            hidden: 128,
            intermediate: 64,
            top_k: 4,
        };
        let service = crate::experts::plan::ServiceTable::new(
            "fixture",
            [1, 64]
                .into_iter()
                .map(|rows| crate::experts::plan::ServiceCell {
                    workers: 2,
                    rows,
                    experts: 1,
                    seconds: f64::from(rows) * 0.00002,
                })
                .collect(),
        )?;
        let mut plan = SpanPlan::new(
            &geometry,
            crate::experts::catalogue::ExpertLayout::new(
                crate::model_spec::ExpertFormat::Bf16,
                &geometry,
            )?
            .slot_bytes(),
            2,
            2,
        )?;
        let mut counts = [0; 16];
        for expert in [0, 2, 5] {
            counts[expert] = 65;
        }
        counts[1] = 1;
        counts[7] = 1;
        let mut resident = [false; 16];
        resident[1] = true;
        plan.update(
            &counts,
            &resident,
            263,
            4,
            &SpanRates {
                service: &service,
                h2d_bytes_per_second: 1_000_000_000.0,
                cpu_row_limit: LANE16_ROWS,
            },
        )?;
        assert_eq!(plan.staged(), [0, 2, 5]);
        assert_eq!(plan.cpu(), [7]);
        for completed in [false, true] {
            let mut ahead = ReadAhead::new(2, 0, 16)?;
            assert!(ahead.worker.is_none() && ahead.queue.is_none() && ahead.depth == 0);
            ahead.forecast.extend([(1, 0), (1, 2), (1, 5), (1, 7)]);
            let mut queue = Prefetch::new(2, 2)?;
            queue.request(1, 7, false, false)?;
            if completed {
                assert_eq!(queue.begin_read(), Some((1, 7)));
                queue.complete(1, 7, 0)?;
                ahead.stats[2] = 49152;
            }
            ahead.queue = Some(queue);
            ahead.retire_forecast(1, &plan)?;
            assert_eq!(ahead.stats[4], 1);
            assert!(ahead.forecast.is_empty());
            ahead.retire_forecast(1, &plan)?;
            assert_eq!(ahead.stats[4], 1);
        }
        println!(
            "PASS prefill_forecast_cancellations queued=1 completed=1 duplicate_decisions=0 zero_ring_worker=false GPU_executed=false"
        );
        Ok(())
    }
}
