//! Peer, CPU, and GPU expert workers for layer-major MoE prefill.
use super::*;

impl PeerPrefill {
    pub(super) fn contribute(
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
            crate::backend::cuda::copy::peer_raw(
                dst_x,
                self.device.ctx.as_ref(),
                src_x.ptr,
                device.ctx.as_ref(),
                rows as usize * hidden * 2,
                stream.as_ref(),
            )
            .context("cuMemcpyPeerAsync prefill x 0->1")?;
            crate::backend::cuda::copy::peer_raw(
                dst_ids,
                self.device.ctx.as_ref(),
                src_ids.ptr,
                device.ctx.as_ref(),
                rows as usize * top_k * 4,
                stream.as_ref(),
            )
            .context("cuMemcpyPeerAsync prefill ids 0->1")?;
            crate::backend::cuda::copy::peer_raw(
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
                .launch(crate::backend::cuda::ops::common::grid(
                    assignments.div_ceil(256) as usize,
                    256,
                ))?;
        }
        let range = 0..geometry.experts as usize;
        for &(base, wave_rows, active) in self.plan.cohort_waves(0)? {
            let done_ptr = self.done.device_ptr(stream).0;
            // SAFETY: done holds at least wave_rows*top_k u32 words on GPU 1.
            unsafe {
                crate::backend::cuda::copy::memset_bytes(
                    done_ptr,
                    0,
                    wave_rows as usize * top_k * 4,
                    stream.as_ref(),
                )?;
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
                &crate::backend::cuda::engine::models::qwen::scratch(&self.scratch, stream),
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
            crate::backend::cuda::copy::peer_raw(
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

pub(super) fn device_copy(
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
        crate::backend::cuda::copy::dtod_raw(target.ptr, source.ptr, bytes, stream.as_ref())?;
    }
    Ok(())
}

impl Cpu {
    pub(super) fn decode_input(words: &mut [bf16], physical_half: bool) -> Result<()> {
        if physical_half {
            for word in words {
                let value = half::f16::from_bits(word.to_bits()).to_f32();
                ensure!(value.is_finite(), "nonfinite FP16 prefill CPU expert input");
                *word = bf16::from_f32(value);
            }
        }
        Ok(())
    }

    pub(super) fn encode_output(words: &mut [bf16], physical_half: bool) -> Result<()> {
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

    pub(super) fn prepare(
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
                        crate::backend::cuda::copy::dtoh_async(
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

    pub(super) fn upload(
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
                crate::backend::cuda::copy::htod_async(
                    span.base
                        + span.layout.contributions.start as u64
                        + u64::from(choice) * hidden as u64 * 2,
                    &values[index * hidden..(index + 1) * hidden],
                    mailbox.as_ref(),
                )?;
                crate::backend::cuda::copy::htod_async(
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
    pub(super) fn prepare_tables(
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

    pub(super) fn contribute(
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
            crate::backend::cuda::copy::memset_bytes(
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
                    crate::backend::cuda::engine::moe::residency::submit_disk_copies(
                        guard, pointer, stream,
                    )?;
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
            crate::backend::cuda::copy::htod_raw(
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
                &crate::backend::cuda::engine::models::qwen::scratch(&self.scratch, stream),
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
