use super::*;

impl ExpertPool {
    pub fn new(
        workers: usize,
        shape: Shape,
        max_rows: usize,
        max_assignments: usize,
        fp8_slot: Option<Fp8Slot>,
    ) -> Result<Self> {
        Self::new_with_swiglu_rounding(
            workers,
            shape,
            max_rows,
            max_assignments,
            fp8_slot,
            crate::model_spec::SwigluRounding::Twice,
        )
    }

    pub fn new_with_swiglu_rounding(
        workers: usize,
        shape: Shape,
        max_rows: usize,
        max_assignments: usize,
        fp8_slot: Option<Fp8Slot>,
        swiglu_rounding: crate::model_spec::SwigluRounding,
    ) -> Result<Self> {
        Self::new_with_boundaries(
            workers,
            shape,
            max_rows,
            max_assignments,
            fp8_slot,
            ExpertBoundaries {
                swiglu_rounding,
                swiglu_limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            crate::experts::plan::ParticipantTable::uniform(
                u32::try_from(max_rows)?,
                u32::try_from(max_assignments)?,
                u32::try_from(workers)?,
            )?,
        )
    }

    pub fn new_with_boundaries(
        workers: usize,
        shape: Shape,
        max_rows: usize,
        max_assignments: usize,
        fp8_slot: Option<Fp8Slot>,
        boundaries: ExpertBoundaries,
        participants: crate::experts::plan::ParticipantTable,
    ) -> Result<Self> {
        validate_swiglu(boundaries.swiglu_rounding, boundaries.swiglu_limit)?;
        validate_routed_weight(boundaries.routed_weight)?;
        ensure!(
            workers > 0 && workers <= 256,
            "invalid expert worker count {workers}"
        );
        ensure!(
            max_rows > 0 && max_rows <= usize::from(u16::MAX),
            "invalid expert row capacity {max_rows}"
        );
        ensure!(
            max_assignments > 0 && max_assignments <= usize::from(u16::MAX),
            "invalid expert assignment capacity {max_assignments}"
        );
        ensure!(
            participants.participant(max_rows, max_assignments).is_ok(),
            "participant table does not cover rows={max_rows} assignments={max_assignments}"
        );
        ensure!(
            participants.worker_count() as usize <= workers,
            "participant table exceeds pool worker capacity {workers}"
        );
        let isa = Isa::detect();
        if let Some(slot) = &fp8_slot {
            let geometry = ExpertGeometry {
                first_layer: 0,
                layers: 1,
                experts: 1,
                hidden: u32::try_from(shape.hidden)?,
                intermediate: u32::try_from(shape.intermediate)?,
                top_k: 1,
            };
            ensure!(
                ExpertLayout::new(crate::model_spec::ExpertFormat::Fp8W8a16, &geometry)?
                    == ExpertLayout::Fp8W8a16(slot.clone()),
                "FP8 pool slot differs from the expert shape"
            );
        }
        let shared = Arc::new(PoolShared {
            job: RwLock::new(JobSlot::new(&shape, max_rows, max_assignments)),
            park: Mutex::new(()),
            wake: Condvar::new(),
            caller_parked: AtomicBool::new(false),
            error: Mutex::new(None),
            boundaries,
            generation: AtomicU64::new(0),
            pending: AtomicBool::new(false),
            prewake: AtomicBool::new(false),
            participants: AtomicUsize::new(workers),
            shutdown: AtomicBool::new(false),
            phase1: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            activated: SharedBuf::new(max_assignments * shape.intermediate, 0.0),
            out: SharedBuf::new(max_assignments * shape.hidden, bf16::ZERO),
            worker_wakes: (0..workers)
                .map(|_| {
                    Arc::new(WorkerWake {
                        park: Mutex::new(()),
                        wake: Condvar::new(),
                        parked: AtomicBool::new(false),
                    })
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        });
        let mut handles = Vec::with_capacity(workers);
        for index in 0..workers {
            let context = WorkerContext {
                shared: shared.clone(),
                wake: shared.worker_wakes[index].clone(),
                shape,
                isa,
                max_assignments,
                fp8_slot: fp8_slot.clone(),
            };
            let spawned = thread::Builder::new()
                .name(format!("expert-ffn-{index}"))
                .spawn(move || worker(index, context));
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    {
                        let _guard = shared.park.lock();
                        shared.shutdown.store(true, Ordering::Release);
                        shared.wake.notify_all();
                        for worker in &shared.worker_wakes {
                            let _guard = worker.park.lock();
                            worker.wake.notify_all();
                        }
                    }
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(error).context("spawn expert worker");
                }
            }
        }
        Ok(Self {
            shape,
            workers,
            max_rows,
            max_assignments,
            isa,
            fp8_slot,
            participants,
            shared,
            handles,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    pub fn prewake(&self) -> Result<()> {
        ensure!(
            !self.shared.shutdown.load(Ordering::Acquire),
            "expert pool worker synchronization failed"
        );
        ensure!(
            !self.shared.pending.load(Ordering::Acquire),
            "expert pool job is already pending"
        );
        self.shared.prewake.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        for worker in &self.shared.worker_wakes {
            if worker.parked.load(Ordering::SeqCst) {
                let _guard = worker.park.lock();
                worker.wake.notify_all();
            }
        }
        Ok(())
    }

    pub fn stop_prewake(&self) -> Result<()> {
        self.shared.prewake.store(false, Ordering::Release);
        Ok(())
    }

    /// Publishes a job; the guard holds the output and the lease until finish or drop.
    pub fn submit<'a>(&'a self, job: Job<'a>) -> Result<PendingJob<'a>> {
        ensure!(
            !self.shared.shutdown.load(Ordering::Acquire),
            "expert pool worker synchronization failed"
        );
        ensure!(
            !self.shared.pending.swap(true, Ordering::AcqRel),
            "expert pool job is already pending"
        );
        if let Err(error) = self.publish(&job) {
            self.shared.pending.store(false, Ordering::Release);
            return Err(error);
        }
        Ok(PendingJob {
            pool: self,
            out: Some(job.out),
            armed: true,
        })
    }

    fn publish(&self, job: &Job<'_>) -> Result<()> {
        let Job {
            arena,
            hidden,
            rows,
            experts,
            assignments,
            out,
            form,
        } = job;
        let rows = *rows;
        let out_len = out.len();
        let participants;
        {
            let mut slot = self
                .shared
                .job
                .write()
                .map_err(|_| anyhow::anyhow!("expert pool job lock poisoned"))?;
            let slot = &mut *slot;
            self.validate(
                (arena.elements(), hidden.len(), rows, out_len),
                experts,
                assignments,
                &mut slot.choice_epoch,
                &mut slot.epoch,
            )?;
            fill_assignment_blocks(arena, experts, assignments, &mut slot.blocks)?;
            slot.groups.clear();
            slot.group_cursor.clear();
            for item in *assignments {
                let expert_idx = item.expert as usize;
                let group_idx = slot.expert_group[expert_idx];
                if group_idx == u16::MAX {
                    slot.expert_group[expert_idx] = slot.groups.len() as u16;
                    slot.groups.push(ExpertGroup {
                        expert: item.expert,
                        start: 0,
                        len: 1,
                    });
                } else {
                    slot.groups[group_idx as usize].len += 1;
                }
            }
            let mut offset = 0u16;
            for group in &mut slot.groups {
                group.start = offset;
                slot.group_cursor.push(offset);
                offset += group.len;
            }
            slot.grouped_items.resize(
                assignments.len(),
                GroupedItem {
                    item: 0,
                    row: 0,
                    choice: 0,
                    weight: 0.0,
                },
            );
            for (item_idx, item) in assignments.iter().enumerate() {
                let group_idx = slot.expert_group[item.expert as usize] as usize;
                let dst = slot.group_cursor[group_idx] as usize;
                slot.group_cursor[group_idx] += 1;
                slot.grouped_items[dst] = GroupedItem {
                    item: item_idx as u16,
                    row: item.row as u16,
                    choice: item.choice,
                    weight: item.weight,
                };
            }
            for group in &slot.groups {
                slot.expert_group[group.expert as usize] = u16::MAX;
            }
            // Validate participants before leasing host blocks so an error never leaks a BlockLease.
            participants = self.participants.participant(rows, slot.groups.len())? as usize;
            ensure!(
                participants > 0 && participants <= self.workers,
                "expert participant count {participants} outside 1..={}",
                self.workers
            );
            let lease = Arc::new(arena.lease(&slot.blocks)?);
            slot.rows = rows;
            slot.form = *form;
            slot.arena = Some(lease);
            slot.experts.clear();
            slot.experts.extend_from_slice(experts);
            let dst_hidden = &mut slot.hidden_f[..hidden.len()];
            #[cfg(target_arch = "x86_64")]
            if self.isa != Isa::Scalar {
                // SAFETY: Isa::Avx2 and Isa::Avx512Bf16 both guarantee avx2+fma.
                unsafe { x86::widen_bf16_slice(hidden, dst_hidden) };
            } else {
                for (dst, &src) in dst_hidden.iter_mut().zip(*hidden) {
                    *dst = f32::from(src);
                }
            }
            #[cfg(target_arch = "aarch64")]
            if self.isa != Isa::Scalar {
                // SAFETY: Isa::Neon guarantees baseline AArch64 NEON.
                unsafe { aarch64::widen_bf16_slice(hidden, dst_hidden) };
            } else {
                for (dst, &src) in dst_hidden.iter_mut().zip(*hidden) {
                    *dst = f32::from(src);
                }
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            for (dst, &src) in dst_hidden.iter_mut().zip(*hidden) {
                *dst = f32::from(src);
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if *form == Form::Lane8 && self.isa != Isa::Scalar {
                let need = rows * self.shape.hidden;
                if slot.hidden_lane8.len() < need {
                    slot.hidden_lane8.resize(need, 0.0);
                }
                let h = self.shape.hidden;
                for row in 0..rows {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: Isa::Avx2 and Isa::Avx512Bf16 both guarantee avx2+fma.
                    unsafe {
                        x86::pretranspose_lane8_row(
                            &slot.hidden_f[row * h..(row + 1) * h],
                            &mut slot.hidden_lane8[row * h..(row + 1) * h],
                        );
                    }
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: Isa::Neon guarantees baseline AArch64 NEON.
                    unsafe {
                        aarch64::pretranspose_lane8_row(
                            &slot.hidden_f[row * h..(row + 1) * h],
                            &mut slot.hidden_lane8[row * h..(row + 1) * h],
                        );
                    }
                }
            }
        }
        {
            let mut error = self
                .shared
                .error
                .lock()
                .map_err(|_| anyhow::anyhow!("expert pool error mutex poisoned"))?;
            *error = None;
        }
        self.shared
            .participants
            .store(participants, Ordering::Release);
        self.shared.prewake.store(false, Ordering::Release);
        self.shared.phase1.store(0, Ordering::Release);
        self.shared.finished.store(0, Ordering::Release);
        self.shared.failed.store(false, Ordering::Release);
        let generation = self.shared.generation.load(Ordering::Relaxed);
        self.shared.generation.store(
            (generation.wrapping_add(512) & !511) | participants as u64,
            Ordering::Release,
        );
        fence(Ordering::SeqCst);
        for worker in &self.shared.worker_wakes[..participants] {
            if worker.parked.load(Ordering::SeqCst) {
                let _guard = worker.park.lock();
                worker.wake.notify_all();
            }
        }
        Ok(())
    }

    /// Waits for the pending job and copies its output; on error the output is left unmodified.
    pub fn finish(&self, mut pending: PendingJob<'_>) -> Result<()> {
        ensure!(
            std::ptr::eq(self, pending.pool),
            "pending job belongs to a different expert pool"
        );
        pending.armed = false;
        let out = pending.out.take().context("pending job has no output")?;
        self.complete(out)
    }

    pub fn run(&self, job: Job<'_>) -> Result<()> {
        let pending = self.submit(job)?;
        self.finish(pending)
    }

    pub(super) fn complete(&self, out: &mut [bf16]) -> Result<()> {
        let mut spins = 0u32;
        let participants = self.shared.participants.load(Ordering::Acquire);
        loop {
            ensure!(
                !self.shared.shutdown.load(Ordering::Acquire),
                "expert pool worker synchronization failed"
            );
            if self.shared.finished.load(Ordering::Acquire) >= participants {
                break;
            }
            if spins < SPIN_ROUNDS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let mut guard = self
                .shared
                .park
                .lock()
                .map_err(|_| anyhow::anyhow!("expert pool park mutex poisoned"))?;
            self.shared.caller_parked.store(true, Ordering::Release);
            fence(Ordering::SeqCst);
            while self.shared.finished.load(Ordering::Acquire) < participants
                && !self.shared.shutdown.load(Ordering::Acquire)
            {
                guard =
                    self.shared.wake.wait(guard).map_err(|_| {
                        anyhow::anyhow!("expert pool completion wait mutex poisoned")
                    })?;
            }
            self.shared.caller_parked.store(false, Ordering::Release);
        }
        ensure!(
            !self.shared.shutdown.load(Ordering::Acquire),
            "expert pool worker synchronization failed"
        );
        if let Some(error) = self
            .shared
            .error
            .lock()
            .map_err(|_| anyhow::anyhow!("expert pool error mutex poisoned"))?
            .take()
        {
            self.release()?;
            bail!("{error}");
        }
        // Copy only the choice slices assigned by this job so unassigned slots in `out` are untouched.
        {
            let slot = self
                .shared
                .job
                .read()
                .map_err(|_| anyhow::anyhow!("expert pool job lock poisoned at complete"))?;
            // SAFETY: finished.load(Acquire) >= participants establishes happens-before after all worker writes.
            let out_src = unsafe { self.shared.out.as_slice() };
            let hidden = self.shape.hidden;
            for item in &slot.grouped_items {
                let start = item.choice as usize * hidden;
                out[start..start + hidden].copy_from_slice(&out_src[start..start + hidden]);
            }
        }
        self.release()?;
        Ok(())
    }

    fn release(&self) -> Result<()> {
        {
            let mut slot = self
                .shared
                .job
                .write()
                .map_err(|_| anyhow::anyhow!("expert pool job lock poisoned at release"))?;
            slot.arena = None;
        }
        self.shared.pending.store(false, Ordering::Release);
        Ok(())
    }

    fn validate(
        &self,
        (arena_len, hidden_len, rows, out_len): (usize, usize, usize, usize),
        experts: &[ExpertWeights],
        assignments: &[Assignment],
        choice_epoch: &mut [u32],
        epoch: &mut u32,
    ) -> Result<()> {
        let hidden = self.shape.hidden;
        ensure!(
            rows > 0 && rows <= self.max_rows,
            "rows {rows} exceed the pool's {}",
            self.max_rows
        );
        ensure!(
            hidden_len == rows * hidden,
            "hidden extent differs from rows * hidden"
        );
        ensure!(
            assignments.len() <= self.max_assignments,
            "assignments exceed the pool's {}",
            self.max_assignments
        );
        ensure!(
            experts.len() <= self.max_assignments,
            "experts exceed the pool's {}",
            self.max_assignments
        );
        ensure!(
            out_len.is_multiple_of(hidden) && out_len >= hidden,
            "out extent is not a whole number of rows"
        );
        let out_rows = out_len / hidden;
        ensure!(
            out_rows <= self.max_assignments,
            "out extent exceeds the pool's {} slots",
            self.max_assignments
        );
        for (index, weights) in experts.iter().enumerate() {
            weights
                .validate(&self.shape, arena_len, self.fp8_slot.as_ref())
                .with_context(|| format!("expert {index} weights"))?;
        }
        *epoch = epoch.wrapping_add(1);
        if *epoch == 0 {
            choice_epoch.fill(0);
            *epoch = 1;
        }
        let stamp = *epoch;
        for (index, assignment) in assignments.iter().enumerate() {
            ensure!(
                (assignment.row as usize) < rows,
                "assignment {index} row {} outside {rows}",
                assignment.row
            );
            ensure!(
                (assignment.expert as usize) < experts.len(),
                "assignment {index} expert {} outside {}",
                assignment.expert,
                experts.len()
            );
            ensure!(
                (assignment.choice as usize) < out_rows,
                "assignment {index} choice {} outside {out_rows}",
                assignment.choice
            );
            let slot_mark = &mut choice_epoch[assignment.choice as usize];
            ensure!(
                *slot_mark != stamp,
                "duplicate choice slot {}",
                assignment.choice
            );
            *slot_mark = stamp;
        }
        Ok(())
    }
}

impl Drop for ExpertPool {
    fn drop(&mut self) {
        {
            let guard = self.shared.park.lock();
            if guard.is_err() {
                eprintln!("expert pool park mutex poisoned during drop");
            }
            self.shared.shutdown.store(true, Ordering::Release);
            self.shared.wake.notify_all();
            for worker in &self.shared.worker_wakes {
                let _guard = worker.park.lock();
                worker.wake.notify_all();
            }
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

pub(super) fn worker(index: usize, context: WorkerContext) {
    let WorkerContext {
        shared,
        wake: worker_wake,
        shape,
        isa,
        max_assignments,
        fp8_slot,
    } = context;
    let mut local = Local::new(&shape, max_assignments);
    let phases = if fp8_slot.is_some() {
        phases::<true>
    } else {
        phases::<false>
    };
    let result = (|| -> Result<()> {
        let mut seen = 0u64;
        loop {
            let mut spins = 0u32;
            loop {
                if shared.shutdown.load(Ordering::Acquire) {
                    return Ok(());
                }
                let current = shared.generation.load(Ordering::Acquire);
                if current != seen {
                    seen = current;
                    if index >= (current & 511) as usize {
                        continue;
                    }
                    break;
                }
                if spins < SPIN_ROUNDS {
                    spins += 1;
                    std::hint::spin_loop();
                    continue;
                }
                if shared.prewake.load(Ordering::Acquire) {
                    spins = 0;
                    std::hint::spin_loop();
                    continue;
                }
                let mut guard = worker_wake
                    .park
                    .lock()
                    .map_err(|_| anyhow::anyhow!("expert worker park mutex poisoned"))?;
                worker_wake.parked.store(true, Ordering::Release);
                fence(Ordering::SeqCst);
                while shared.generation.load(Ordering::Acquire) == seen
                    && !shared.shutdown.load(Ordering::Acquire)
                    && !shared.prewake.load(Ordering::Acquire)
                {
                    guard = worker_wake
                        .wake
                        .wait(guard)
                        .map_err(|_| anyhow::anyhow!("expert worker wake mutex poisoned"))?;
                }
                worker_wake.parked.store(false, Ordering::Release);
                drop(guard);
            }
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                phases(
                    index,
                    &shared,
                    &shape,
                    isa,
                    &mut local,
                    fp8_slot.as_ref(),
                    shared.boundaries,
                )
            }));
            let message = match outcome {
                Ok(Ok(())) => None,
                Ok(Err(error)) => Some(error.to_string()),
                Err(_) => Some("expert worker panicked".to_string()),
            };
            if let Some(message) = message {
                let mut error = shared
                    .error
                    .lock()
                    .map_err(|_| anyhow::anyhow!("expert worker error mutex poisoned"))?;
                if error.is_none() {
                    *error = Some(message);
                }
                shared.failed.store(true, Ordering::Release);
            }
            let done = shared.finished.fetch_add(1, Ordering::AcqRel) + 1;
            if done == (seen & 511) as usize {
                fence(Ordering::SeqCst);
                if shared.caller_parked.load(Ordering::SeqCst) {
                    let _guard = shared
                        .park
                        .lock()
                        .map_err(|_| anyhow::anyhow!("expert worker completion mutex poisoned"))?;
                    shared.wake.notify_all();
                }
            }
        }
    })();
    if let Err(failure) = result {
        shared.failed.store(true, Ordering::Release);
        match shared.error.lock() {
            Ok(mut error) => {
                if error.is_none() {
                    *error = Some(format!("{failure:#}"));
                }
            }
            Err(_) => eprintln!("expert worker error mutex poisoned: {failure:#}"),
        }
        let _guard = shared.park.lock();
        shared.shutdown.store(true, Ordering::Release);
        shared.wake.notify_all();
        for worker in &shared.worker_wakes {
            let _guard = worker.park.lock();
            worker.wake.notify_all();
        }
    }
}

pub(crate) fn native_bytes(values: &[bf16]) -> &[u8] {
    // BF16 storage contains initialized bytes and the caller holds the block read lease.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn phases<const FP8: bool>(
    index: usize,
    shared: &PoolShared,
    shape: &Shape,
    isa: Isa,
    local: &mut Local,
    fp8_slot: Option<&Fp8Slot>,
    boundaries: ExpertBoundaries,
) -> Result<()> {
    use crate::model_spec::RoutedWeightBoundary;
    let arm = arm_for(isa)?;
    let (hidden, intermediate) = (shape.hidden, shape.intermediate);
    let workers = shared.participants.load(Ordering::Acquire);
    // Workers read JobSlot concurrently under RwLockReadGuard (publish/release only run while pending==false/finished).
    let slot = shared
        .job
        .read()
        .map_err(|_| anyhow::anyhow!("expert worker job lock poisoned"))?;
    let lease = slot.arena.as_ref().context("job lease missing")?;
    let groups_len = slot.groups.len();
    let form = slot.form;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let use_pre = form == Form::Lane8 && isa != Isa::Scalar;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let use_pre = false;
    let hidden_src: &[f32] = if use_pre {
        &slot.hidden_lane8
    } else {
        &slot.hidden_f
    };
    let range1 = block_aligned(index, workers, groups_len * intermediate, 16);
    let block_elements = lease.block_elements();
    let mut cursor1 = range1.start;
    while cursor1 < range1.end {
        let u = cursor1 / intermediate;
        let j_start = cursor1 % intermediate;
        let j_end = intermediate.min(j_start + (range1.end - cursor1));
        cursor1 += j_end - j_start;
        let group = slot.groups[u];
        let r_len = group.len as usize;
        let group_items = &slot.grouped_items[group.start as usize..][..r_len];
        local.row_offsets.clear();
        for item in group_items {
            local.row_offsets.push(item.row as usize * hidden);
        }
        let expert = &slot.experts[group.expert as usize];
        let block_id = expert.gate_up.start / block_elements;
        let data = lease.read(u32::try_from(block_id)?)?;
        let gate_up = &data[expert.gate_up.start % block_elements..]
            [..expert.gate_up.end - expert.gate_up.start];
        if FP8 {
            let fp8 = fp8_slot.context("FP8 worker slot missing")?;
            let bytes = native_bytes(gate_up);
            let gate_base = &bytes[fp8.gate.start as usize..];
            let up_base = &bytes[fp8.up.start as usize..];
            let gate_scales = &bytes[fp8.gate_scale.start as usize..];
            let up_scales = &bytes[fp8.up_scale.start as usize..];
            let kernel = if use_pre {
                arm.gate_up_e4m3_lane8_pre
            } else {
                arm.gate_up_e4m3
            };
            for j in j_start..j_end {
                let gate = &gate_base[j * hidden..][..hidden];
                let up = &up_base[j * hidden..][..hidden];
                let gate_scale = row_scale(gate_scales, j);
                let up_scale = row_scale(up_scales, j);
                unsafe {
                    kernel(
                        hidden_src,
                        &local.row_offsets,
                        Fp8Pair {
                            gate,
                            up,
                            scratch_w: &mut local.scratch_w[..hidden],
                        },
                        (gate_scale, up_scale),
                        &mut local.pair_out[..r_len],
                        form,
                    );
                }
                for (r, item) in group_items.iter().enumerate() {
                    let (gate, up) = local.pair_out[r];
                    let gate = bf16::from_f32(gate);
                    let up = bf16::from_f32(up);
                    let act = bf16::from_f32(silu_mul_value(
                        gate,
                        up,
                        boundaries.swiglu_rounding,
                        boundaries.swiglu_limit,
                        form,
                    ));
                    // SAFETY: (u, j) is uniquely owned by this worker and each item belongs to one group u.
                    unsafe {
                        shared
                            .activated
                            .write_disjoint(item.item as usize * intermediate + j, f32::from(act));
                    }
                }
            }
        } else {
            let stride = expert.gate_up_stride;
            let kernel = if use_pre {
                arm.gate_up_lane8_pre
            } else {
                arm.gate_up
            };
            for j in j_start..j_end {
                let gate = &gate_up[j * stride..][..hidden];
                let up = &gate_up[(intermediate + j) * stride..][..hidden];
                unsafe {
                    kernel(
                        hidden_src,
                        &local.row_offsets,
                        gate,
                        up,
                        &mut local.pair_out[..r_len],
                        form,
                    );
                }
                for (r, item) in group_items.iter().enumerate() {
                    let (gate, up) = local.pair_out[r];
                    let gate = bf16::from_f32(gate);
                    let up = bf16::from_f32(up);
                    let act = bf16::from_f32(silu_mul_value(
                        gate,
                        up,
                        boundaries.swiglu_rounding,
                        boundaries.swiglu_limit,
                        form,
                    ));
                    // SAFETY: (u, j) is uniquely owned by this worker and each item belongs to one group u.
                    unsafe {
                        shared
                            .activated
                            .write_disjoint(item.item as usize * intermediate + j, f32::from(act));
                    }
                }
            }
        }
    }
    if shared.failed.load(Ordering::Acquire) {
        return Ok(());
    }
    shared.phase1.fetch_add(1, Ordering::Release);
    let mut spins = 0u32;
    while shared.phase1.load(Ordering::Acquire) < workers && !shared.failed.load(Ordering::Acquire)
    {
        if spins < 4096 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            std::thread::yield_now();
        }
    }
    if shared.failed.load(Ordering::Acquire) {
        return Ok(());
    }
    // SAFETY: phase1 Release/Acquire barrier guarantees all Phase-1 writes to `activated` are complete.
    let activated_all = unsafe { shared.activated.as_slice() };
    let range2 = block_aligned(index, workers, groups_len * hidden, 32);
    let mut cursor2 = range2.start;
    while cursor2 < range2.end {
        let u = cursor2 / hidden;
        let k_start = cursor2 % hidden;
        let k_end = hidden.min(k_start + (range2.end - cursor2));
        cursor2 += k_end - k_start;
        let group = slot.groups[u];
        let r_len = group.len as usize;
        let group_items = &slot.grouped_items[group.start as usize..][..r_len];
        local.row_offsets.clear();
        let act_src: &[f32] = if use_pre {
            let need = r_len * intermediate;
            if local.act_lane8.len() < need {
                local.act_lane8.resize(need, 0.0);
            }
            for (r, item) in group_items.iter().enumerate() {
                #[cfg(target_arch = "x86_64")]
                {
                    let act_base = item.item as usize * intermediate;
                    unsafe {
                        x86::pretranspose_lane8_row(
                            &activated_all[act_base..act_base + intermediate],
                            &mut local.act_lane8[r * intermediate..(r + 1) * intermediate],
                        );
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    let act_base = item.item as usize * intermediate;
                    unsafe {
                        aarch64::pretranspose_lane8_row(
                            &activated_all[act_base..act_base + intermediate],
                            &mut local.act_lane8[r * intermediate..(r + 1) * intermediate],
                        );
                    }
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let _ = item;
                local.row_offsets.push(r * intermediate);
            }
            &local.act_lane8
        } else {
            for item in group_items {
                local.row_offsets.push(item.item as usize * intermediate);
            }
            activated_all
        };
        let expert = &slot.experts[group.expert as usize];
        let block_id = expert.down.start / block_elements;
        let data = lease.read(u32::try_from(block_id)?)?;
        let down =
            &data[expert.down.start % block_elements..][..expert.down.end - expert.down.start];
        if FP8 {
            let fp8 = fp8_slot.context("FP8 worker slot missing")?;
            let bytes = native_bytes(down);
            let down_base = &bytes[fp8.down.start as usize..];
            let down_scales = &bytes[fp8.down_scale.start as usize..];
            let kernel = if use_pre {
                arm.down_rows_e4m3_lane8_pre
            } else {
                arm.down_rows_e4m3
            };
            for k in k_start..k_end {
                let row = &down_base[k * intermediate..][..intermediate];
                let scale = row_scale(down_scales, k);
                unsafe {
                    kernel(
                        act_src,
                        &local.row_offsets,
                        row,
                        scale,
                        &mut local.down_out[..r_len],
                        &mut local.scratch_w[..intermediate],
                        form,
                    );
                }
                for (r, item) in group_items.iter().enumerate() {
                    let value = local.down_out[r];
                    let weight = item.weight;
                    let scaled = match boundaries.routed_weight {
                        RoutedWeightBoundary::AfterDownBf16 => {
                            f32::from(bf16::from_f32(value)) * weight
                        }
                        RoutedWeightBoundary::BeforeContributionBf16 => value * weight,
                        RoutedWeightBoundary::BeforeDownQuantization => {
                            unreachable!("before-down quantization execution is not bound")
                        }
                    };
                    let weighted = bf16::from_f32(scaled);
                    // SAFETY: (u, k) is uniquely owned by this worker and all assignment choices are unique.
                    unsafe {
                        shared
                            .out
                            .write_disjoint(item.choice as usize * hidden + k, weighted);
                    }
                }
            }
        } else {
            let stride = expert.down_stride;
            let kernel = if use_pre {
                arm.down_rows_lane8_pre
            } else {
                arm.down_rows
            };
            for k in k_start..k_end {
                let row = &down[k * stride..][..intermediate];
                unsafe {
                    kernel(
                        act_src,
                        &local.row_offsets,
                        row,
                        &mut local.down_out[..r_len],
                        form,
                    );
                }
                for (r, item) in group_items.iter().enumerate() {
                    let value = local.down_out[r];
                    let weight = item.weight;
                    let scaled = match boundaries.routed_weight {
                        RoutedWeightBoundary::AfterDownBf16 => {
                            f32::from(bf16::from_f32(value)) * weight
                        }
                        RoutedWeightBoundary::BeforeContributionBf16 => value * weight,
                        RoutedWeightBoundary::BeforeDownQuantization => {
                            unreachable!("before-down quantization execution is not bound")
                        }
                    };
                    let weighted = bf16::from_f32(scaled);
                    // SAFETY: (u, k) is uniquely owned by this worker and all assignment choices are unique.
                    unsafe {
                        shared
                            .out
                            .write_disjoint(item.choice as usize * hidden + k, weighted);
                    }
                }
            }
        }
    }
    Ok(())
}
