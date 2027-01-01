//! MAGI-2 layer forward execution, attention/MLP/MoE steps, and kernel launches.
use super::*;

impl Layer {
    /// Weight sets of this layer: 3 (video, audio, text) or 1.
    pub fn sets(&self) -> usize {
        self.sets
    }

    /// 16-bit storage is FP16 on this device (CUDA below sm80).
    pub fn runtime_half(&self) -> bool {
        self.rt.half
    }

    /// One layer step on the multi-stream residual `hidden` (`[rows, streams * hidden]`, BF16,
    /// tokens grouped by modality). `rope` is `[rows, 96]` F32 `[sin | cos]` per token.
    /// `ranges` lists `(first row, rows, modality)` covering every row once; a weight group of
    /// one set serves every modality. Attention runs within each `(first row, rows)` of `sequences`,
    /// which cover the rows in order. A MoE layer reads its routed experts through `pool`.
    /// Returns the residual in F32; with FP16 storage every 16-bit store is checked and a
    /// non-finite or out-of-range store is an error.
    pub fn forward(
        &self,
        hidden: &[bf16],
        rope: &[f32],
        (ranges, sequences): RowRuns<'_>,
        pool: Option<&mut ExpertPool>,
    ) -> Result<Vec<f32>> {
        let wide = self.streams * self.hidden;
        ensure!(
            !hidden.is_empty() && hidden.len().is_multiple_of(wide),
            "MAGI-2 residual holds {} values, not a multiple of {wide}",
            hidden.len()
        );
        let rows = hidden.len() / wide;
        ensure!(
            rope.len() == rows * self.rotary,
            "MAGI-2 RoPE table holds {} values for {rows} rows of {}",
            rope.len(),
            self.rotary
        );
        let mut covered = vec![false; rows];
        for &(start, len, modality) in ranges {
            ensure!(
                len > 0 && start + len <= rows && modality < MODALITIES,
                "MAGI-2 row range ({start}, {len}, {modality}) outside {rows} rows and {MODALITIES} modalities"
            );
            for flag in &mut covered[start..start + len] {
                ensure!(!*flag, "MAGI-2 row ranges overlap");
                *flag = true;
            }
        }
        ensure!(
            covered.iter().all(|&c| c),
            "MAGI-2 row ranges leave rows uncovered"
        );
        ensure!(
            sequences.iter().try_fold(0, |next, &(start, len)| {
                (start == next && len > 0).then_some(start + len)
            }) == Some(rows),
            "MAGI-2 attention sequences {sequences:?} do not cover {rows} rows in order"
        );
        let s = self.rt.device.stream.clone();
        let mut input = hidden.to_vec();
        if self.rt.half {
            crate::format::tensors::bf16_table_to_runtime_half(
                "MAGI-2 residual input",
                &mut input,
            )?;
        }
        self.rt.prepare_faults(&s)?;
        let width = pool.as_ref().map_or(1, |p| p.width);
        let shape = self.shape();
        let mut mem = Arena::new(&s, shape, rows, self.workspace(rows, width)?)?;
        let mut state = mem.copy(&s, &input)?;
        let table = mem.copy(&s, rope)?;
        let mut work = Work::new(
            &s,
            rows,
            self.hidden,
            self.streams,
            Blocks::whole(rows),
            mem,
        )?;
        let mut pool = pool;
        if let Some(p) = pool.as_mut() {
            ensure!(
                p.indices == [self.index] && Rc::ptr_eq(&p.rt, &self.rt),
                "expert pool belongs to another layer"
            );
            p.start()?;
        }
        self.step(
            &s,
            &mut state,
            &table,
            (ranges, sequences),
            pool.as_deref_mut(),
            (
                self.resident()
                    .context("a single-layer forward runs resident weights")?,
                &mut work,
            ),
        )?;
        if let Some(p) = pool {
            p.finish()?;
        }
        self.rt.finish_faults(&s, "MAGI-2 layer")?;
        let out = s.clone_dtoh(&*state)?;
        Ok(self.rt.widen(&out))
    }

    /// The layer updates the four residual streams in place. `ranges`
    /// are validated `(first row, rows, modality)` runs; attention runs within each
    /// `(first row, rows)` sequence. Row-local work runs in passes of `MLP_ROWS` rows.
    pub(super) fn step(
        &self,
        s: &Arc<CudaStream>,
        state: &mut CudaSlice<bf16>,
        table: &CudaSlice<f32>,
        (ranges, sequences): RowRuns<'_>,
        pool: Option<&mut ExpertPool>,
        (w, work): (&Weights, &mut Work),
    ) -> Result<()> {
        let shared: Vec<_> = ranges.iter().map(|&r| in_sets(r, self.sets)).collect();
        self.attention_half(s, state, table, (&shared, sequences), (w, work))
            .context("attention")?;
        match &w.mlp {
            Mlp::Dense { gate_up, down } => self
                .mlp_half(s, state, &shared, (gate_up, down), (w, work))
                .context("dense MLP"),
            Mlp::Moe(moe) => {
                let pool = pool.context("a MoE layer runs with an expert pool")?;
                self.moe_half(s, state, (&shared, ranges), (moe, pool), (w, work))
                    .context("MoE")
            }
        }
    }

    /// mHC pre-attention mix, GQA attention with sinks within each `(first row, rows)` sequence,
    /// F32 sigmoid output gate, `linear_proj`, and the mHC in-place update of `state`.
    pub(super) fn attention_half(
        &self,
        s: &Arc<CudaStream>,
        state: &mut CudaSlice<bf16>,
        table: &CudaSlice<f32>,
        (ranges, sequences): RowRuns<'_>,
        (w, work): (&Weights, &mut Work),
    ) -> Result<()> {
        let h = self.hidden;
        let q = self.heads * self.head_dim;
        let kv = self.kv_heads * self.head_dim;
        let qkv = q + 2 * kv;
        let rows = work.rows;
        let c = rows.min(MLP_ROWS);
        let mut mem = work.scratch.clone();
        let q_data = mem.take(s, rows * q)?;
        let k = mem.take(s, rows * (kv + self.head_dim))?;
        let v = mem.take(s, rows * (kv + self.head_dim))?;
        let mut gate = mem.take(s, rows * self.heads)?;
        let mut stage = mem.clone();
        let mut qkv_work = AttentionWork {
            rows,
            q: q_data,
            k,
            v,
            qkv: stage.take(s, c * qkv)?,
        };
        let mut normed_f32 = stage.take(s, c * h)?;
        self.mix(s, state, &w.sites[0], ranges, work)?;
        for (c0, c1) in passes(rows) {
            self.collapse(s, state, work, (c0, c1 - c0))?;
            for (a, b, set) in chunk_parts(ranges, (c0, c1)) {
                let local = (a - c0, b - a, set);
                self.norm(
                    s,
                    (&work.collapsed, &mut work.normed),
                    &w.attention_norm,
                    local,
                    0,
                )?;
                self.to_f32(s, &work.normed, &mut normed_f32, (a - c0) * h, (b - a) * h)?;
                self.linear_rows_f32(
                    s,
                    &w.linear_g,
                    (&normed_f32, h, a - c0),
                    (&mut gate, self.heads, a),
                    (b - a, set),
                )?;
                self.linear_rows(
                    s,
                    &w.linear_qkv,
                    (&work.normed, h, a - c0),
                    (&mut qkv_work.qkv, qkv, a - c0),
                    (b - a, set),
                )?;
                self.rotary(s, (table, w), &mut qkv_work, (a, b - a, set), c0)?;
            }
        }
        drop((normed_f32, qkv_work.qkv));
        let chunk = work.blocks.query.min(rows);
        // Projection boundaries are independent of Flash query tiles.
        let span = chunk.max(c);
        let mut attention = mem.take(s, span * q)?;
        let mut owner = mem.flash.borrow_mut();
        let flash = owner.0.as_mut().unwrap();
        for first in (0..rows).step_by(span) {
            let end = (first + span).min(rows);
            for tile in (first..end).step_by(chunk) {
                for &(base, keys) in sequences {
                    let start = tile.max(base);
                    let stop = (tile + chunk).min(end).min(base + keys);
                    if start >= stop {
                        continue;
                    }
                    let len = stop - start;
                    flash.run_masked_with_offsets(
                        Query {
                            q: &qkv_work.q,
                            q_row_stride: q,
                            k: &qkv_work.k,
                            v: &qkv_work.v,
                            out: &mut attention,
                            shape: Shape {
                                rows: len,
                                start: 0,
                                q_heads: self.heads,
                                kv_heads: self.kv_heads,
                                capacity: rows,
                                head_dim: self.head_dim,
                                causal: false,
                                window_left: None,
                            },
                            keys,
                            prefix: None,
                            image_blocks: None,
                        },
                        [
                            start * q,
                            base * self.head_dim,
                            base * self.head_dim,
                            (start - first) * q,
                        ],
                    )?;
                    flash.apply_sinks_f32(
                        &w.sinks,
                        (&mut attention, start - first),
                        len,
                        self.heads,
                    )?;
                }
            }
            self.gate(s, &gate, &mut attention, first, end - first)?;
            for c0 in (first..end).step_by(MLP_ROWS) {
                let c1 = (c0 + MLP_ROWS).min(end);
                for (a, b, set) in chunk_parts(ranges, (c0, c1)) {
                    self.linear_rows(
                        s,
                        &w.linear_proj,
                        (&attention, q, a - first),
                        (&mut work.out, h, a - c0),
                        (b - a, set),
                    )?;
                }
                self.update(s, state, work, (c0, c1 - c0))?;
            }
        }
        Ok(())
    }

    /// mHC pre-MLP mix, swiglu7 MLP, and the mHC in-place update of `state`.
    pub(super) fn mlp_half(
        &self,
        s: &Arc<CudaStream>,
        state: &mut CudaSlice<bf16>,
        ranges: &[(usize, usize, usize)],
        (up_gate, down): (&CudaSlice<bf16>, &CudaSlice<bf16>),
        (w, work): (&Weights, &mut Work),
    ) -> Result<()> {
        let h = self.hidden;
        let elements = work.rows.min(MLP_ROWS) * self.ffn;
        let mut mem = work.scratch.clone();
        let (mut up, mut act) = (mem.take(s, 2 * elements)?, mem.take(s, elements)?);
        self.mix(s, state, &w.sites[1], ranges, work)?;
        for (c0, c1) in passes(work.rows) {
            self.collapse(s, state, work, (c0, c1 - c0))?;
            let parts = chunk_parts(ranges, (c0, c1));
            for &(a, b, set) in &parts {
                let local = (a - c0, b - a, set);
                self.norm(
                    s,
                    (&work.collapsed, &mut work.normed),
                    &w.mlp_norm,
                    local,
                    0,
                )?;
                self.linear_rows(
                    s,
                    up_gate,
                    (&work.normed, h, a - c0),
                    (&mut up, 2 * self.ffn, a - c0),
                    (b - a, set),
                )?;
            }
            self.swiglu(s, (&up, &mut act), c1 - c0, self.ffn)?;
            for &(a, b, set) in &parts {
                self.linear_rows(
                    s,
                    down,
                    (&act, self.ffn, a - c0),
                    (&mut work.out, h, a - c0),
                    (b - a, set),
                )?;
            }
            self.update(s, state, work, (c0, c1 - c0))?;
        }
        Ok(())
    }

    /// mHC pre-MLP mix (weight sets of `shared`), then `MultiHeadMoELayer.forward` with the
    /// per-modality norm and modality experts of `modal`: `out = merge(moe(split(n))) +
    /// (shared_fc2(a) + modality_fc2(b))` with `[a | b] = swiglu7([shared_fc1(n) |
    /// modality_fc1(n)])`, each sum rounded to BF16; then the mHC in-place update of `state`.
    fn moe_half(
        &self,
        s: &Arc<CudaStream>,
        state: &mut CudaSlice<bf16>,
        (shared, modal): SetRuns<'_>,
        (weights, pool): (&MoeWeights, &mut ExpertPool),
        (w, work): (&Weights, &mut Work),
    ) -> Result<()> {
        let (h, ffn, mid, rows) = (self.hidden, self.ffn, self.moe_mid, work.rows);
        let c = rows.min(MLP_ROWS);
        let mut mem = work.scratch.clone();
        let mut input = mem.take(s, rows * mid)?;
        let cache = work.blocks.cache_norm;
        let mut normed = mem.take(s, if cache { rows * h } else { c * h })?;
        self.mix(s, state, &w.sites[1], shared, work)?;
        let normalize = |state: &CudaSlice<bf16>,
                         work: &mut Work,
                         normed: &mut CudaSlice<bf16>,
                         (c0, c1),
                         parts: &[(usize, usize, usize)]|
         -> Result<()> {
            self.collapse(s, state, work, (c0, c1 - c0))?;
            for &(a, b, set) in parts {
                self.norm(
                    s,
                    (&work.collapsed, normed),
                    &w.mlp_norm,
                    (a - c0, b - a, set),
                    if cache { c0 } else { 0 },
                )?;
            }
            Ok(())
        };
        for (c0, c1) in passes(rows) {
            let parts = chunk_parts(modal, (c0, c1));
            normalize(state, work, &mut normed, (c0, c1), &parts)?;
            for (a, b, _) in parts {
                self.linear_rows(
                    s,
                    &weights.split,
                    (&normed, h, if cache { a } else { a - c0 }),
                    (&mut input, mid, a),
                    (b - a, 0),
                )?;
            }
        }
        self.experts(s, weights, (&mut input, pool), rows, mem.clone())?;
        let mut up = mem.take(s, 2 * c * ffn)?;
        let mut act = mem.take(s, c * ffn)?;
        let mut modal_up = mem.take(s, 2 * c * ffn)?;
        let mut modal_act = mem.take(s, c * ffn)?;
        let mut shared_out = mem.take(s, c * h)?;
        let mut modal_out = mem.take(s, c * h)?;
        for (c0, c1) in passes(rows) {
            let parts = chunk_parts(modal, (c0, c1));
            if !cache {
                normalize(state, work, &mut normed, (c0, c1), &parts)?;
            }
            for &(a, b, set) in &parts {
                let x = (&*normed, h, if cache { a } else { a - c0 });
                let shared_block = (&mut *up, 2 * ffn, a - c0);
                self.linear_rows(s, &weights.shared_fc1, x, shared_block, (b - a, 0))?;
                let modal_block = (&mut *modal_up, 2 * ffn, a - c0);
                self.linear_rows(s, &weights.modality_fc1, x, modal_block, (b - a, set))?;
            }
            self.swiglu(s, (&up, &mut act), c1 - c0, ffn)?;
            self.swiglu(s, (&modal_up, &mut modal_act), c1 - c0, ffn)?;
            for &(a, b, set) in &parts {
                self.linear_rows(
                    s,
                    &weights.shared_fc2,
                    (&act, ffn, a - c0),
                    (&mut shared_out, h, a - c0),
                    (b - a, 0),
                )?;

                self.linear_rows(
                    s,
                    &weights.modality_fc2,
                    (&modal_act, ffn, a - c0),
                    (&mut modal_out, h, a - c0),
                    (b - a, set),
                )?;
            }
            let count = (c1 - c0) * h;
            self.add(
                s,
                ((&shared_out, 0), (&modal_out, 0)),
                (&mut work.normed, 0),
                count,
            )?;
            let merged = (&mut *work.collapsed, h, 0);
            self.linear_rows(s, &weights.merge, (&input, mid, c0), merged, (c1 - c0, 0))?;
            self.add(
                s,
                ((&work.collapsed, 0), (&work.normed, 0)),
                (&mut work.out, 0),
                count,
            )?;
            self.update(s, state, work, (c0, c1 - c0))?;
        }
        Ok(())
    }

    /// Routed output replaces the split input one head at a time.
    /// F32 contributions accumulate across passes in ascending expert order.
    /// Each head rounds once to 16-bit storage on its final pass.
    fn experts(
        &self,
        s: &Arc<CudaStream>,
        weights: &MoeWeights,
        (input, pool): (&mut CudaSlice<bf16>, &mut ExpertPool),
        rows: usize,
        mut mem: Arena,
    ) -> Result<()> {
        let (heads, experts, k) = (self.moe.heads, self.moe.experts, self.moe.top_k);
        let groups = rows * heads;
        let assignments = groups * k;
        i32::try_from(assignments).context("MAGI-2 assignment count")?;
        let slots = heads * experts;
        let budget = contribution_rows(rows, k, experts, pool.width);
        let mut m = MoeWork {
            routed_acc: mem.take(s, rows * EXPERT_WIDTH)?,
            ids: mem.take(s, assignments)?,
            probs: mem.take(s, assignments)?,
            contrib: mem.take(s, budget * EXPERT_WIDTH)?,
            counts: mem.take(s, slots)?,
            fill: mem.take(s, slots)?,
            fault: mem.take(s, 1)?,
            token: mem.take(s, assignments)?,
            row: mem.take(s, assignments)?,
            order: mem.take(s, assignments)?,
            place: mem.take(s, assignments)?,
        };
        let i32_of = |v: usize| -> Result<i32> { Ok(i32::try_from(v)?) };
        unsafe {
            s.launch_builder(&self.rt.kernels.route)
                .arg(&ptr(input, s))
                .arg(&ptr(&weights.gate, s))
                .arg(&ptr(&weights.bias, s))
                .arg(&ptr_mut(&mut m.ids, s))
                .arg(&ptr_mut(&mut m.probs, s))
                .arg(&i32_of(rows)?)
                .arg(&i32_of(heads)?)
                .arg(&i32_of(experts)?)
                .arg(&i32_of(EXPERT_WIDTH)?)
                .arg(&i32_of(k)?)
                .arg(&self.moe.route_scale)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows.div_ceil(ROUTE_ROWS))?,
                        u32::try_from(heads)?,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: u32::try_from(route_shared_bytes(EXPERT_WIDTH, experts))?,
                })?;
        }
        let across = |n: usize| -> Result<LaunchConfig> {
            Ok(LaunchConfig {
                grid_dim: (u32::try_from(n.div_ceil(256))?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        };
        s.memset_zeros(&mut *m.counts)?;
        s.memset_zeros(&mut *m.fault)?;
        unsafe {
            s.launch_builder(&self.rt.kernels.slot_counts)
                .arg(&ptr(&m.ids, s))
                .arg(&ptr_mut(&mut m.counts, s))
                .arg(&ptr_mut(&mut m.fault, s))
                .arg(&i64::try_from(assignments)?)
                .arg(&i32_of(heads)?)
                .arg(&i32_of(experts)?)
                .arg(&i32_of(k)?)
                .launch(across(assignments)?)?;
        }
        pool.prefetch()?;
        let counts: Vec<i32> = s.clone_dtoh(&*m.counts)?;
        let fault: Vec<i32> = s.clone_dtoh(&*m.fault)?;
        ensure!(
            fault[0] == 0,
            "MAGI-2 router chose an expert outside 0..{experts}"
        );
        let mut offset = vec![0usize; slots + 1];
        for q in 0..slots {
            offset[q + 1] = offset[q] + usize::try_from(counts[q])?;
        }
        ensure!(
            offset[slots] == assignments,
            "MAGI-2 routing counted {} of {assignments} assignments",
            offset[slots]
        );
        let starts = offset[..slots]
            .iter()
            .map(|&o| i32_of(o))
            .collect::<Result<Vec<_>>>()?;
        s.memcpy_htod(&starts, &mut *m.fill)?;
        unsafe {
            s.launch_builder(&self.rt.kernels.slot_scatter)
                .arg(&ptr(&m.ids, s))
                .arg(&ptr_mut(&mut m.fill, s))
                .arg(&ptr_mut(&mut m.token, s))
                .arg(&ptr_mut(&mut m.row, s))
                .arg(&ptr_mut(&mut m.place, s))
                .arg(&i64::try_from(assignments)?)
                .arg(&i32_of(heads)?)
                .arg(&i32_of(experts)?)
                .arg(&i32_of(k)?)
                .launch(across(assignments)?)?;
            s.launch_builder(&self.rt.kernels.group_order)
                .arg(&ptr(&m.ids, s))
                .arg(&ptr_mut(&mut m.order, s))
                .arg(&i64::try_from(groups)?)
                .arg(&i32_of(k)?)
                .launch(across(groups)?)?;
        }
        let (token, row, order) = (&m.token, &m.row, &m.order);
        let mut split = match (&self.rt.kernels.experts_sm80, self.expert_sub) {
            (Some((gu, dn)), Some(cap)) => {
                let sub = cap.min(budget);
                Some((gu, dn, sub, mem.take::<bf16>(s, sub * self.moe.expert_ffn)?))
            }
            _ => None,
        };
        let tile_width = if split.is_some() {
            EXPERT_TILE_SM80
        } else {
            EXPERT_TILE
        };
        for lo in (0..slots).step_by(pool.width) {
            let (id, [gate, down]) = pool.acquire(s, self.index, lo)?;
            let ranges =
                crate::experts::span::contribution_ranges(&offset, lo..lo + pool.width, budget)?;
            if ranges.is_empty() {
                pool.release(s, id)?;
            }
            for (i, pass) in ranges.iter().enumerate() {
                let (base, count) = (offset[pass.start], offset[pass.end] - offset[pass.start]);
                let (mut tile_slot, mut tile_entry) = (vec![], vec![]);
                let (mut tile_start, mut tile_count) = (vec![], vec![]);
                let (mut sub_passes, mut sub_base, mut sub_mark) = (vec![], base, 0usize);
                let sub_cap = split.as_ref().map_or(usize::MAX, |v| v.2);
                for slot in pass.clone() {
                    let (entry, mut a) = (slot - lo, offset[slot]);
                    while a < offset[slot + 1] {
                        let n = (offset[slot + 1] - a).min(tile_width);
                        if a + n - sub_base > sub_cap {
                            sub_passes.push((sub_mark, tile_slot.len() - sub_mark, sub_base));
                            sub_mark = tile_slot.len();
                            sub_base = a;
                        }
                        tile_slot.push(i32_of(slot)?);
                        tile_entry.push(i32_of(entry)?);
                        tile_start.push(i32_of(a)?);
                        tile_count.push(i32_of(n)?);
                        a += n;
                    }
                }
                if tile_slot.len() > sub_mark {
                    sub_passes.push((sub_mark, tile_slot.len() - sub_mark, sub_base));
                }
                let tiles = u32::try_from(tile_slot.len())?;
                let mut part = mem.clone();
                let mut upload = |v: &[i32]| part.copy(s, v);
                let (tile_slot, tile_entry) = (upload(&tile_slot)?, upload(&tile_entry)?);
                let (tile_start, tile_count) = (upload(&tile_start)?, upload(&tile_count)?);
                let head = lo / experts;
                if base == offset[head * experts] {
                    s.memset_zeros(&mut *m.routed_acc)?;
                }
                let final_out = if offset[pass.end] == offset[(head + 1) * experts] {
                    ptr_mut(input, s)
                } else {
                    0u64
                };
                let (ew, ef) = (i32_of(EXPERT_WIDTH)?, i32_of(self.moe.expert_ffn)?);
                unsafe {
                    if let Some((f_gu, f_dn, _, h_buf)) = &mut split {
                        let (smem, gu_y) = (
                            u32::try_from(EXPERT_SM80_SHARED)?,
                            u32::try_from(self.moe.expert_ffn / 64)?,
                        );
                        for (mark, sub_tiles, sb) in sub_passes {
                            let (off, gx) = ((mark * 4) as u64, u32::try_from(sub_tiles)?);
                            let (ps, pe) = (ptr(&tile_slot, s) + off, ptr(&tile_entry, s) + off);
                            let (pst, pc) = (ptr(&tile_start, s) + off, ptr(&tile_count, s) + off);
                            let cfg = |gy| LaunchConfig {
                                grid_dim: (gx, gy, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: smem,
                            };
                            s.launch_builder(f_gu)
                                .arg(&ptr(input, s))
                                .arg(&gate)
                                .arg(&ps)
                                .arg(&pe)
                                .arg(&pst)
                                .arg(&pc)
                                .arg(&ptr(token, s))
                                .arg(&ptr_mut(h_buf, s))
                                .arg(&i64::try_from(sb)?)
                                .arg(&i32_of(heads)?)
                                .arg(&i32_of(experts)?)
                                .arg(&ew)
                                .arg(&ef)
                                .launch(cfg(gu_y))?;
                            s.launch_builder(f_dn)
                                .arg(&ptr(h_buf, s))
                                .arg(&down)
                                .arg(&pe)
                                .arg(&pst)
                                .arg(&pc)
                                .arg(&ptr(&m.probs, s))
                                .arg(&ptr(row, s))
                                .arg(&ptr_mut(&mut m.contrib, s))
                                .arg(&i64::try_from(sb)?)
                                .arg(&i64::try_from(base)?)
                                .arg(&ew)
                                .arg(&ef)
                                .launch(cfg(4))?;
                        }
                    } else {
                        s.launch_builder(&self.rt.kernels.experts)
                            .arg(&ptr(input, s))
                            .arg(&gate)
                            .arg(&down)
                            .arg(&ptr(&tile_slot, s))
                            .arg(&ptr(&tile_entry, s))
                            .arg(&ptr(&tile_start, s))
                            .arg(&ptr(&tile_count, s))
                            .arg(&ptr(token, s))
                            .arg(&ptr(&m.probs, s))
                            .arg(&ptr(row, s))
                            .arg(&ptr_mut(&mut m.contrib, s))
                            .arg(&i64::try_from(base)?)
                            .arg(&i32_of(heads)?)
                            .arg(&i32_of(experts)?)
                            .arg(&i32_of(EXPERT_WIDTH)?)
                            .arg(&i32_of(self.moe.expert_ffn)?)
                            .launch(LaunchConfig {
                                grid_dim: (tiles, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: u32::try_from(expert_shared_bytes())?,
                            })?;
                    }
                    if i + 1 == ranges.len() {
                        pool.release(s, id)?;
                    }
                    s.launch_builder(&self.rt.kernels.combine_range)
                        .arg(&ptr(&m.contrib, s))
                        .arg(&ptr(order, s))
                        .arg(&ptr(&m.place, s))
                        .arg(&ptr_mut(&mut m.routed_acc, s))
                        .arg(&final_out)
                        .arg(&i64::try_from(rows)?)
                        .arg(&i32_of(heads)?)
                        .arg(&i32_of(head)?)
                        .arg(&i32_of(k)?)
                        .arg(&i32_of(EXPERT_WIDTH)?)
                        .arg(&i64::try_from(base)?)
                        .arg(&i64::try_from(count)?)
                        .launch(grid(rows * EXPERT_WIDTH)?)?;
                }
            }
            pool.advance(id)?;
        }
        Ok(())
    }

    /// `y = bf16(a + b)` over `count` values.
    fn add(
        &self,
        s: &Arc<CudaStream>,
        ((a, a_at), (b, b_at)): (Offset<'_>, Offset<'_>),
        (y, y_at): (&mut CudaSlice<bf16>, usize),
        count: usize,
    ) -> Result<()> {
        ensure!(
            a_at + count <= a.len() && b_at + count <= b.len() && y_at + count <= y.len(),
            "BF16 add of {count} values outside its buffers"
        );
        unsafe {
            s.launch_builder(&self.rt.kernels.add)
                .arg(&(ptr(a, s) + (a_at * 2) as u64))
                .arg(&(ptr(b, s) + (b_at * 2) as u64))
                .arg(&1.0f32)
                .arg(&(ptr_mut(y, s) + (y_at * 2) as u64))
                .arg(&(count as i64))
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(count.div_ceil(256))?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn params(&self) -> HcParams {
        HcParams {
            mult: self.streams as u32,
            hidden: self.hidden as u32,
            iters: SINKHORN_ITERS,
            eps: SINKHORN_EPS,
            norm_eps: NORM_EPS,
        }
    }

    /// `pre`, `post` and `comb` of every row from the mHC site `site` (0 attention, 1 MLP), by
    /// `mhc_mixes_rows_column_first`.
    fn mix(
        &self,
        s: &Arc<CudaStream>,
        state: &CudaSlice<bf16>,
        site: &MhcSite,
        ranges: &[(usize, usize, usize)],
        work: &mut Work,
    ) -> Result<()> {
        let (h, n) = (self.hidden, self.streams);
        let (wide, mixes) = (n * h, 2 * n + n * n);
        ensure!(
            n == 4,
            "mhc_mixes_rows_column_first takes 4 streams, not {n}"
        );
        let p = self.params();
        for &(start, len, set) in ranges {
            ensure!(
                site.proj.len() >= (set + 1) * mixes * wide
                    && site.bias.len() == mixes
                    && site.scale.len() == 3
                    && state.len() >= (start + len) * wide
                    && work.comb.len() >= (start + len) * n * n,
                "mHC mix extents differ at rows [{start}, {})",
                start + len
            );
            let fn_ptr = ptr(&site.proj, s) + (set * mixes * wide * 4) as u64;
            // SAFETY: every span lies inside its allocation (checked above), ordered on `s`.
            unsafe {
                s.launch_builder(&self.rt.kernels.mixes)
                    .arg(&(ptr(state, s) + (start * wide * 2) as u64))
                    .arg(&fn_ptr)
                    .arg(&ptr(&site.bias, s))
                    .arg(&ptr(&site.scale, s))
                    .arg(&(n as i32))
                    .arg(&(h as i32))
                    .arg(&(p.iters as i32))
                    .arg(&p.eps)
                    .arg(&p.norm_eps)
                    .arg(&(ptr_mut(&mut work.pre, s) + (start * n * 4) as u64))
                    .arg(&(ptr_mut(&mut work.post, s) + (start * n * 4) as u64))
                    .arg(&(ptr_mut(&mut work.comb, s) + (start * n * n * 4) as u64))
                    .arg(&i32::try_from(len)?)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(len.div_ceil(4))?, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// `work.collapsed[r - c0] = sum_j pre[r, j] * state[r, j]` over the streams, for rows
    /// `r` of the pass `[c0, c0 + len)`.
    fn collapse(
        &self,
        s: &Arc<CudaStream>,
        state: &CudaSlice<bf16>,
        work: &mut Work,
        (c0, len): (usize, usize),
    ) -> Result<()> {
        let (h, n) = (self.hidden as u32, self.streams as u32);
        let rows = u32::try_from(len)?;
        self.rt.mhc.collapse(
            s,
            view(
                state,
                s,
                c0 * (n * h) as usize,
                [rows, n, h],
                [u64::from(n * h), u64::from(h), 1],
            )?,
            view(&work.pre, s, c0 * n as usize, [rows, n], [u64::from(n), 1])?,
            &mut TensorMut(view(&work.collapsed, s, 0, [rows, h], [u64::from(h), 1])?),
            false,
        )
    }

    /// The four old streams are read before any store. Each F32 sum rounds once to 16-bit storage.
    fn update(
        &self,
        s: &Arc<CudaStream>,
        residual: &mut CudaSlice<bf16>,
        work: &Work,
        (c0, len): (usize, usize),
    ) -> Result<()> {
        let (h, n) = (self.hidden as u32, self.streams as u32);
        let rows = u32::try_from(len)?;
        let (wide, nn) = (c0 * (n * h) as usize, c0 * (n * n) as usize);
        let state = view(
            residual,
            s,
            wide,
            [rows, n, h],
            [u64::from(n * h), u64::from(h), 1],
        )?;
        self.rt.mhc.update(
            s,
            view(&work.out, s, 0, [rows, h], [u64::from(h), 1])?,
            state,
            HcUpdate {
                post: view(&work.post, s, c0 * n as usize, [rows, n], [u64::from(n), 1])?,
                comb: view(
                    &work.comb,
                    s,
                    nn,
                    [rows, n, n],
                    [u64::from(n * n), u64::from(n), 1],
                )?,
                rounding: HcRounding::Fp32,
                orientation: HcCombOrientation::Plain,
            },
            &mut TensorMut(state),
        )
    }

    /// `y[rows] = norm(x[rows]) * weight[set]` over the hidden width.
    fn norm(
        &self,
        s: &Arc<CudaStream>,
        (x, y): (&CudaSlice<bf16>, &mut CudaSlice<bf16>),
        weight: &CudaSlice<f32>,
        (start, len, set): (usize, usize, usize),
        output_base: usize,
    ) -> Result<()> {
        let h = self.hidden;
        let x_ptr = ptr(x, s) + (start * h * 2) as u64;
        let w_ptr = ptr(weight, s) + (set * h * 4) as u64;
        let y_ptr = ptr_mut(y, s) + ((output_base + start) * h * 2) as u64;
        unsafe {
            s.launch_builder(&self.rt.kernels.norm)
                .arg(&x_ptr)
                .arg(&(h as i64))
                .arg(&w_ptr)
                .arg(&y_ptr)
                .arg(&(h as i64))
                .arg(&i32::try_from(h)?)
                .arg(&NORM_EPS)
                .arg(&0i32)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(len)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// `y[y_row..y_row + len] = x[x_row..x_row + len] @ weight[set]^T` with weight set `set` of
    /// `[sets * output, input]`.
    fn linear_rows(
        &self,
        s: &Arc<CudaStream>,
        weight: &CudaSlice<bf16>,
        (x, input, x_row): (&CudaSlice<bf16>, usize, usize),
        (y, output, y_row): (&mut CudaSlice<bf16>, usize, usize),
        (len, set): (usize, usize),
    ) -> Result<()> {
        let (rows, out32, in32) = (
            u32::try_from(len)?,
            u32::try_from(output)?,
            u32::try_from(input)?,
        );
        let w = view(
            weight,
            s,
            set * output * input,
            [out32, in32],
            [u64::from(in32), 1],
        )?;
        let x = view(x, s, x_row * input, [rows, in32], [u64::from(in32), 1])?;
        let y = view(y, s, y_row * output, [rows, out32], [u64::from(out32), 1])?;
        if self.rt.half {
            self.rt
                .blas
                .linear_f16(as_f16(w)?, as_f16(x)?, &mut TensorMut(as_f16(y)?), false)
        } else {
            self.rt.blas.linear_bf16(w, x, &mut TensorMut(y))
        }
    }

    fn to_f32(
        &self,
        s: &Arc<CudaStream>,
        x: &CudaSlice<bf16>,
        y: &mut CudaSlice<f32>,
        at: usize,
        count: usize,
    ) -> Result<()> {
        ensure!(
            at + count <= x.len() && at + count <= y.len(),
            "half_to_f32 span {at}..{} outside buffers",
            at + count
        );
        unsafe {
            s.launch_builder(&self.rt.kernels.to_f32)
                .arg(&(ptr(x, s) + (at * 2) as u64))
                .arg(&(ptr_mut(y, s) + (at * 4) as u64))
                .arg(&(count as i64))
                .launch(grid(count)?)?;
        }
        Ok(())
    }

    fn linear_rows_f32(
        &self,
        s: &Arc<CudaStream>,
        weight: &CudaSlice<f32>,
        (x, input, x_row): (&CudaSlice<f32>, usize, usize),
        (y, output, y_row): (&mut CudaSlice<f32>, usize, usize),
        (len, set): (usize, usize),
    ) -> Result<()> {
        let (rows, out32, in32) = (
            u32::try_from(len)?,
            u32::try_from(output)?,
            u32::try_from(input)?,
        );
        let w = view(
            weight,
            s,
            set * output * input,
            [out32, in32],
            [u64::from(in32), 1],
        )?;
        let x = view(x, s, x_row * input, [rows, in32], [u64::from(in32), 1])?;
        let y = view(y, s, y_row * output, [rows, out32], [u64::from(out32), 1])?;
        self.rt.blas.linear_f32(w, x, &mut TensorMut(y))
    }

    /// Per-head q/k norm with weight set `set`, RoPE from `table`, q token-major and k, v
    /// head-major `[kv_heads, rows, head_dim]`.
    fn rotary(
        &self,
        s: &Arc<CudaStream>,
        (table, w): (&CudaSlice<f32>, &Weights),
        work: &mut AttentionWork,
        (start, len, set): (usize, usize, usize),
        qkv_row0: usize,
    ) -> Result<()> {
        let (heads, kv_heads, dim) = (self.heads, self.kv_heads, self.head_dim);
        let qkv_row0 = i32::try_from(qkv_row0)?;
        let q = heads * dim;
        let kv = kv_heads * dim;
        let stride = (q + 2 * kv) as i64;
        let qkv = ptr(&work.qkv, s);
        let table = ptr(table, s);
        let (row0, rows) = (i32::try_from(start)?, i32::try_from(len)?);
        let (heads32, kv_heads32, dim32, rotary) = (
            i32::try_from(heads)?,
            i32::try_from(kv_heads)?,
            i32::try_from(dim)?,
            i32::try_from(self.rotary)?,
        );
        let q_config = LaunchConfig {
            grid_dim: (u32::try_from((len * heads).div_ceil(8))?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let kv_config = LaunchConfig {
            grid_dim: (u32::try_from((len * kv_heads).div_ceil(8))?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let q_norm = ptr(&w.q_norm, s) + (set * dim * 4) as u64;
        let k_norm = ptr(&w.k_norm, s) + (set * dim * 4) as u64;
        let q_out = ptr_mut(&mut work.q, s);
        let k_out = ptr_mut(&mut work.k, s);
        let v_out = ptr_mut(&mut work.v, s);
        let capacity = i32::try_from(work.rows)?;
        unsafe {
            s.launch_builder(&self.rt.kernels.rotary_q)
                .arg(&qkv)
                .arg(&stride)
                .arg(&q_norm)
                .arg(&table)
                .arg(&rotary)
                .arg(&row0)
                .arg(&qkv_row0)
                .arg(&rows)
                .arg(&heads32)
                .arg(&dim32)
                .arg(&NORM_EPS)
                .arg(&q_out)
                .launch(q_config)?;
            s.launch_builder(&self.rt.kernels.rotary_kv)
                .arg(&(qkv + (q * 2) as u64))
                .arg(&stride)
                .arg(&k_norm)
                .arg(&table)
                .arg(&rotary)
                .arg(&row0)
                .arg(&qkv_row0)
                .arg(&rows)
                .arg(&kv_heads32)
                .arg(&dim32)
                .arg(&NORM_EPS)
                .arg(&k_out)
                .arg(&capacity)
                .arg(&(qkv + ((q + kv) * 2) as u64))
                .arg(&stride)
                .arg(&v_out)
                .launch(kv_config)?;
        }
        Ok(())
    }

    /// `attention *= sigmoid(gate)` per head.
    fn gate(
        &self,
        s: &Arc<CudaStream>,
        gate: &CudaSlice<f32>,
        attention: &mut CudaSlice<bf16>,
        first: usize,
        rows: usize,
    ) -> Result<()> {
        let x = ptr_mut(attention, s);
        let g = ptr(gate, s) + (first * self.heads * 4) as u64;
        unsafe {
            s.launch_builder(&self.rt.kernels.gate)
                .arg(&x)
                .arg(&g)
                .arg(&i64::try_from(rows)?)
                .arg(&i32::try_from(self.heads)?)
                .arg(&i32::try_from(self.head_dim)?)
                .launch(grid(rows * self.heads * self.head_dim)?)?;
        }
        Ok(())
    }

    /// `y = swiglu7(gu)` on the split-half `[gate | linear]` columns, `[rows, inter]` out.
    fn swiglu(
        &self,
        s: &Arc<CudaStream>,
        (gu, y): (&CudaSlice<bf16>, &mut CudaSlice<bf16>),
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        let gu = ptr(gu, s);
        let y = ptr_mut(y, s);
        unsafe {
            s.launch_builder(&self.rt.kernels.swiglu)
                .arg(&gu)
                .arg(&y)
                .arg(&(rows as i64))
                .arg(&i32::try_from(inter)?)
                .arg(&SWIGLU_ALPHA)
                .arg(&SWIGLU_LIMIT)
                .arg(&SWIGLU_OFFSET)
                .launch(grid(rows * inter)?)?;
        }
        Ok(())
    }
}
