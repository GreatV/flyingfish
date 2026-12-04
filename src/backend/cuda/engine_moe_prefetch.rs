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
#[path = "engine_moe_prefetch_tests.rs"]
mod tests;
