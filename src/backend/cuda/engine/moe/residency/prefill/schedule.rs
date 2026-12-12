//! Prefill lifecycle, workspace binding, and wave scheduling.
use super::*;

impl Prefill {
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
        draft: &crate::models::dspark::DraftConfig,
        target: (&crate::model_spec::ModelSpec, u64),
        device: &Device,
        slots: &Slots,
    ) -> Result<crate::models::dspark::VerifyCostSchedule> {
        crate::models::dspark::VerifyCostSchedule::derive(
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
                mask: crate::backend::cuda::cubin::module(&peer.ctx, "moe_route")?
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

    pub(super) fn begin(&mut self, device: &Device, slots: &mut Slots, rows: u32) -> Result<()> {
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
                        crate::backend::cuda::copy::memset_bytes(
                            pointer,
                            0,
                            bytes,
                            device.stream.as_ref(),
                        )?;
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

    pub(super) fn end(&mut self, device: &Device, slots: &mut Slots) -> Result<()> {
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

    pub(super) fn ffn(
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
            crate::backend::cuda::copy::dtoh_async(
                &mut self.gpu.host_ids.as_mut_slice()?[..choices],
                ids.ptr,
                self.gpu.mailbox.as_ref(),
            )?;
            crate::backend::cuda::copy::dtoh_async(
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
                        form: crate::backend::cpu::expert_ffn::Form::Lane16,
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
                        form: crate::backend::cpu::expert_ffn::Form::Lane16,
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
            crate::backend::cuda::copy::memset_words(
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

    pub(super) fn finish_wave(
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
                &crate::backend::cuda::engine::models::qwen::scratch(
                    &self.gpu.scratch,
                    &device.stream,
                ),
            )?;
            return Ok(());
        }
        decode.prefill.prefill_finish(
            &device.stream,
            fin,
            &crate::backend::cuda::engine::models::qwen::scratch(&self.gpu.scratch, &device.stream),
        )?;
        Ok(())
    }

    /// The fused finish of one wave: the shared FFN, the routed sum, the
    /// shared sigmoid gate and the residual add in one launch. The residual
    /// buffer is updated in place.
    pub(super) fn finish_wave_residual(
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
                &crate::backend::cuda::engine::models::qwen::scratch(
                    &self.gpu.scratch,
                    &device.stream,
                ),
            )?;
            return Ok(());
        }
        decode.prefill.prefill_finish_residual(
            &device.stream,
            fin,
            &crate::backend::cuda::engine::models::qwen::scratch(&self.gpu.scratch, &device.stream),
        )?;
        Ok(())
    }
}
