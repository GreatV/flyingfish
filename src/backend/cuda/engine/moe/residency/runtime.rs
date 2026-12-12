//! Native expert request/token lifecycle, leasing, routing, and graph dispatch.
use super::*;

impl Slots {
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

    pub(in crate::backend::cuda::engine::moe) fn record_peer_readers(
        &mut self,
        device: &Device,
    ) -> Result<()> {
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

    pub(in crate::backend::cuda::engine::moe) fn run_graph(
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
        let geometry = self.catalogue.geometry();
        let (dispatch, blocks) = self.policy.dispatch_with_host_blocks(layer, &self.routes)?;
        for &expert in &dispatch.host_experts {
            let block = blocks[expert as usize];
            let range = self
                .transfers
                .host
                .as_ref()
                .context("host tier has no arena")?
                .block_range(block)?;
            self.host_weights.push(ExpertWeights::from_slot(
                Shape {
                    hidden: geometry.hidden as usize,
                    intermediate: geometry.intermediate as usize,
                },
                range,
                self.catalogue.layout(),
            )?);
        }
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
    pub(in crate::backend::cuda::engine::moe) fn finish_routed(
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
    pub(in crate::backend::cuda::engine::moe) fn trace(&self, trace: &mut Trace) -> Result<()> {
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
    pub(in crate::backend::cuda::engine::moe) fn delay_copies(&mut self) {
        self.delay_request = true;
    }
}
