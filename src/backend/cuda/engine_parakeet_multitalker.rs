use super::*;

impl ParakeetEncoder {
    /// Multitalker cache-aware streaming session: one step per published buffer
    /// chunk (105 mel frames first, then 9 pre-encode cache frames + 112 new),
    /// a variable number of rows per step on absolute chunk-14 boundaries, all
    /// active speaker lanes stacked as rows of the same launches. Attention and
    /// depthwise caches are lane-major `[lanes, rows, hidden]`.
    pub fn multitalker_stream(&self, lanes: u32) -> Result<MultitalkerStream> {
        let conformer = &self.conformer;
        ensure!(
            conformer.chunk_size == 14
                && conformer.left_chunks == 5
                && conformer.layers == 24
                && conformer.hidden == 1024
                && conformer.heads == 8
                && conformer.conv_kernel == 9
                && conformer.depthwise_left == 8
                && !conformer.conv_batch_norm
                && !conformer.convolution_bias
                && self.blocks.len() == 24
                && (1..=4).contains(&lanes),
            "multitalker streaming session requires the published encoder and 1..=4 lanes"
        );
        let width = conformer.hidden as usize;
        // Main and detached sessions each hold up to two four-lane cache generations.
        self.prepare_position_slots(
            &[86, 88, 90, 92, 94, 96, 98],
            4 * 4 * self.blocks.len() * (2 * 98 + 8) * width * size_of::<f32>(),
        )?;
        // Cache tensors use the fixed 98-row stride per lane: lanes pause and
        // rejoin at different row counts, so per-lane extents are host-side.
        let stride = lanes as usize * 98 * width;
        let mut keys = Vec::with_capacity(24);
        let mut values = Vec::with_capacity(24);
        let mut depthwise = Vec::with_capacity(24);
        for _ in 0..24 {
            keys.push(self.stream.alloc_zeros(stride)?);
            values.push(self.stream.alloc_zeros(stride)?);
            depthwise.push(self.stream.alloc_zeros(lanes as usize * 8 * width)?);
        }
        Ok(MultitalkerStream {
            keys,
            values,
            depthwise,
            mask: self.stream.clone_htod(&vec![1u8; 112])?,
            lanes,
            cumulative: 0,
            lane_cumulative: [0; 4],
            cold_conv_pad: false,
            steps: 0,
            failed: false,
            #[cfg(test)]
            trace_layers: true,
            #[cfg(test)]
            trace: Vec::new(),
            #[cfg(test)]
            block_trace: Vec::new(),
        })
    }

    /// One multitalker streaming step. `windows` holds the per-lane mel chunk
    /// `[frames, 128]` (masked mode: lane-masked features; kernel mode: the raw
    /// window for every lane). `masks.spk` holds the step's `[lanes, 14]` diar
    /// frames, end-aligned to the rows with a 1.0 left pad exactly as
    /// solve_length_mismatch does; `masks.bg` arrives at `[lanes, rows]`,
    /// sliced from the step start exactly as the reference captures it.
    /// Returns the step's per-lane valid rows and the layer-0 cells for the gate.
    pub(crate) fn multitanker_encode_step(
        &self,
        session: &mut MultitalkerStream,
        windows: &[Cow<'_, [f32]>],
        masks: &MultitalkerMasks<'_>,
        kernels: &MultitalkerKernels<'_>,
        active: &[usize],
        mode: MultitalkerStepMode<'_>,
    ) -> Result<CudaSlice<f32>> {
        let MultitalkerStepMode {
            keep_all,
            shared_pre_encode,
            mut taps,
        } = mode;
        #[cfg(test)]
        {
            session.trace_layers = taps.is_some();
        }
        let width = self.conformer.hidden as usize;
        let lanes = session.lanes as usize;
        ensure!(
            windows.len() == lanes
                && masks.spk.len() == lanes * 14
                && windows.iter().all(|window| {
                    window.len().is_multiple_of(128) && window.iter().all(|value| value.is_finite())
                }),
            "multitalker streaming step inputs"
        );
        let frames = windows[0].len() / 128;
        ensure!(
            windows.iter().all(|window| window.len() == frames * 128),
            "multitalker streaming lanes disagree on chunk length"
        );
        // Kernel mode passes the same raw window for every lane: the
        // published loop pre-encodes the session chunk once (a batch of one)
        // and stacks the rows per lane; the conv stack is batch-shape
        // sensitive at the 4e-4 level, so the shared path replicates one
        // pre-encode instead of running the lane stack through it.
        let rows;
        let mut hidden;
        if shared_pre_encode {
            let output = self.subsample_device(&windows[0], frames)?;
            rows = output.hidden.len() / width;
            ensure!(rows >= 1, "multitalker streaming pre-encode rows");
            hidden = self.stream.alloc_zeros(lanes * rows * width)?;
            for lane in 0..lanes {
                self.copy_device(
                    &output.hidden,
                    0,
                    &mut hidden,
                    lane * rows * width,
                    rows * width,
                )?;
            }
        } else {
            let mut subsampled = Vec::with_capacity(lanes);
            for window in windows {
                let output = self.subsample_device(window, frames)?;
                subsampled.push(output);
            }
            rows = subsampled[0].hidden.len() / width;
            ensure!(
                rows >= 1
                    && subsampled
                        .iter()
                        .all(|output| output.hidden.len() == rows * width),
                "multitalker streaming pre-encode rows"
            );
            hidden = self.stream.alloc_zeros(lanes * rows * width)?;
            for (lane, output) in subsampled.iter().enumerate() {
                self.copy_device(
                    &output.hidden,
                    0,
                    &mut hidden,
                    lane * rows * width,
                    rows * width,
                )?;
            }
        }
        if let Some(taps) = &mut taps {
            #[cfg(test)]
            let _range = super::profile::Range::new(true, c"multitalker.rows.tap");
            taps.layer0_in = self.stream.clone_dtoh(&hidden)?;
        }
        let spk_rows = Self::align_masks(masks.spk, lanes, rows, 1.0);
        ensure!(
            masks.bg.len() == lanes * rows,
            "multitalker bg mask rows {} vs step rows {rows}",
            masks.bg.len() / lanes.max(1)
        );
        let bg_rows = masks.bg.to_vec();
        self.multitalker_speaker_ff(
            &mut hidden,
            (lanes * rows) as u32,
            (4 * rows) as u32,
            &spk_rows,
            &bg_rows,
            kernels,
        )?;
        if let Some(taps) = &mut taps {
            #[cfg(test)]
            let _range = super::profile::Range::new(true, c"multitalker.rows.tap");
            taps.layer0_post = self.stream.clone_dtoh(&hidden)?;
        }

        // One attention call per outer step over all its rows (the reference's
        // captured form: N queries over [cache | new N]); the sliding window
        // and within-chunk right edge live in the kernel's left_slide/chunk
        // arithmetic. Mid-stream steps emit their first 14 rows; the final
        // step emits them all.
        let mut live = [false; 4];
        for lane in active {
            ensure!(
                *lane < lanes,
                "active lane {lane} outside the stack of {lanes} (active {active:?}, step {})",
                session.steps
            );
            live[*lane] = true;
        }
        let first_step = session.steps == 0;
        // The shared launch requires every encoded lane to fill the grid's
        // sliding left context with its own rows. A live lane whose history
        // is shorter (not yet started, or started late) runs detached below
        // in a sub-session over its own row grid.
        let grid_cache = {
            let probe = self.multitalker_span(session.cumulative, rows as u32)?;
            session
                .cumulative
                .saturating_sub(probe.kv_offset.max(0) as u32) as usize
        };
        let mut main = [false; 4];
        let mut detached: Vec<(u32, Vec<usize>)> = Vec::new();
        for lane in 0..lanes {
            let count = session.lane_cumulative[lane];
            if !live[lane] {
                // Parked lane: its caches ride the dead-lane keep-alive
                // copies; on resume it runs seeded-detached below
                // (count < grid_cache) or joins the main grid.
                continue;
            }
            if count as usize >= grid_cache || first_step {
                main[lane] = true;
            } else if let Some(group) = detached.iter_mut().find(|(seed, _)| *seed == count) {
                group.1.push(lane);
            } else {
                detached.push((count, vec![lane]));
            }
        }
        let mut span = self.multitalker_span(session.cumulative, rows as u32)?;
        span.right_chunks = u32::from(keep_all);
        let positions = self.position_rows(span.key_rows, || {
            let table = relative_positions(span.key_rows as usize, width)?;
            Ok(Cow::Owned(self.stream.clone_htod(&table)?))
        })?;
        let mut step = hidden;
        let mut caches = Vec::with_capacity(self.blocks.len());
        #[cfg(test)]
        let mut traced: Vec<Vec<f32>> = Vec::with_capacity(self.blocks.len() + 1);
        #[cfg(test)]
        if session.trace_layers {
            traced.push(self.stream.clone_dtoh(&step)?);
        }
        for index in 0..self.blocks.len() {
            let (next, cache) =
                self.multitalker_layer_step(index, &step, session, &positions, &span, &main)?;
            step = next;
            #[cfg(test)]
            if session.trace_layers {
                traced.push(self.stream.clone_dtoh(&step)?);
            }
            caches.push(cache);
        }
        #[cfg(test)]
        {
            session.trace = traced;
        }
        for (index, cache) in caches.into_iter().enumerate() {
            session.keys[index] = cache.key;
            session.values[index] = cache.value;
            session.depthwise[index] = cache.depthwise;
        }
        session.cumulative += rows as u32;
        for (lane, is_main) in main[..lanes].iter().enumerate() {
            if *is_main {
                session.lane_cumulative[lane] += rows as u32;
            }
        }
        let out_rows = if keep_all { rows } else { rows.min(14) };
        let mut output = self.stream.alloc_zeros(lanes * out_rows * width)?;
        for lane in 0..lanes {
            self.copy_device(
                &step,
                lane * rows * width,
                &mut output,
                lane * out_rows * width,
                out_rows * width,
            )?;
        }
        session.steps += 1;
        // Detached lanes (late starts and young histories) run through a
        // sub-session over their own row grid — a fresh cold start for seed 0,
        // or a seeded continuation carrying their existing rows — and their
        // caches and outputs merge back into this step's result.
        let stride = 98usize;
        for (seed, group) in &detached {
            let mut fresh = self.multitalker_stream(group.len() as u32)?;
            fresh.cold_conv_pad = *seed == 0 && !first_step;
            if *seed > 0 {
                fresh.cumulative = *seed;
                fresh.steps = (*seed / 14).max(1);
                for lane_index in fresh.lane_cumulative.iter_mut() {
                    *lane_index = *seed;
                }
                let carry = (*seed as usize).min(stride);
                for index in 0..self.blocks.len() {
                    for (slot, lane) in group.iter().enumerate() {
                        self.copy_device(
                            &session.keys[index],
                            lane * stride * width,
                            &mut fresh.keys[index],
                            slot * stride * width,
                            carry * width,
                        )?;
                        self.copy_device(
                            &session.values[index],
                            lane * stride * width,
                            &mut fresh.values[index],
                            slot * stride * width,
                            carry * width,
                        )?;
                        self.copy_device(
                            &session.depthwise[index],
                            lane * 8 * width,
                            &mut fresh.depthwise[index],
                            slot * 8 * width,
                            8 * width,
                        )?;
                    }
                }
            }
            let mut group_windows = Vec::with_capacity(group.len());
            let mut group_spk = Vec::with_capacity(group.len() * 14);
            let mut group_bg = Vec::with_capacity(rows * group.len());
            for lane in group {
                group_windows.push(Cow::Borrowed(windows[*lane].as_ref()));
                group_spk.extend_from_slice(&masks.spk[*lane * 14..(*lane + 1) * 14]);
                group_bg.extend_from_slice(&masks.bg[*lane * rows..(*lane + 1) * rows]);
            }
            #[cfg(test)]
            for (window, &lane) in group_windows.iter().zip(group) {
                assert!(std::ptr::eq(window.as_ref(), windows[lane].as_ref()));
            }
            let group_masks = MultitalkerMasks {
                spk: &group_spk,
                bg: &group_bg,
            };
            let group_kernels = MultitalkerKernels {
                speaker_up: kernels.speaker_up,
                speaker_down: kernels.speaker_down,
                background_up: kernels.background_up,
                background_down: kernels.background_down,
            };
            let slots: Vec<usize> = (0..group.len()).collect();
            let mut group_taps = taps.as_ref().map(|_| MultitalkerStep::default());
            let group_output = self.multitanker_encode_step(
                &mut fresh,
                &group_windows,
                &group_masks,
                &group_kernels,
                &slots,
                MultitalkerStepMode {
                    keep_all,
                    shared_pre_encode,
                    taps: group_taps.as_mut(),
                },
            )?;
            #[cfg(test)]
            {
                session.trace = fresh.trace.clone();
                session.block_trace = fresh.block_trace.clone();
            }
            for index in 0..self.blocks.len() {
                for (slot, lane) in group.iter().enumerate() {
                    self.copy_device(
                        &fresh.keys[index],
                        slot * stride * width,
                        &mut session.keys[index],
                        lane * stride * width,
                        stride * width,
                    )?;
                    self.copy_device(
                        &fresh.values[index],
                        slot * stride * width,
                        &mut session.values[index],
                        lane * stride * width,
                        stride * width,
                    )?;
                    self.copy_device(
                        &fresh.depthwise[index],
                        slot * 8 * width,
                        &mut session.depthwise[index],
                        lane * 8 * width,
                        8 * width,
                    )?;
                }
            }
            for (slot, lane) in group.iter().enumerate() {
                session.lane_cumulative[*lane] += rows as u32;
                self.copy_device(
                    &group_output,
                    slot * out_rows * width,
                    &mut output,
                    lane * out_rows * width,
                    out_rows * width,
                )?;
                if let (Some(all), Some(group)) = (&mut taps, &group_taps) {
                    let src = slot * rows * width..(slot + 1) * rows * width;
                    let dst = lane * rows * width..(lane + 1) * rows * width;
                    all.layer0_in[dst.clone()].copy_from_slice(&group.layer0_in[src.clone()]);
                    all.layer0_post[dst].copy_from_slice(&group.layer0_post[src]);
                }
            }
        }
        Ok(output)
    }

    /// Diar masks cover the chunk's last rows: steps with more rows than the 14
    /// diar frames left-pad with the mask default (1.0 spk / 0.0 bg); shorter
    /// final steps keep the last rows of the mask, as solve_length_mismatch does.
    fn align_masks(masks: &[f32], lanes: usize, rows: usize, default: f32) -> Vec<f32> {
        let mut aligned = vec![default; lanes * rows];
        let covered = rows.min(14);
        for lane in 0..lanes {
            for row in 0..covered {
                aligned[lane * rows + rows - covered + row] = masks[lane * 14 + 14 - covered + row];
            }
        }
        aligned
    }

    /// Key span for a step's queries on absolute chunk-14 boundaries: five left
    /// chunks plus every chunk the new rows touch (a step may straddle two).
    fn multitalker_span(&self, cumulative: u32, rows: u32) -> Result<MultitalkerWindow> {
        ensure!(rows >= 1, "multitalker step rows");
        // att_left is a sliding 70-row left context (the reference's fixed
        // 70-slot cache); the layout covers the 70 rows before the chunk.
        // A cold start carries zero-filled slots before absolute row zero.
        let first_chunk = cumulative / 14;
        let begin = i64::from(first_chunk) * 14 - 70;
        let zeros = begin.min(0).unsigned_abs() as u32;
        let kv_offset = begin;
        let span_cache = cumulative - begin.max(0) as u32;
        let key_rows = zeros + span_cache + rows;
        ensure!(
            key_rows >= rows && key_rows <= 98,
            "multitalker key span {key_rows}"
        );
        Ok(MultitalkerWindow {
            key_rows,
            kv_offset,
            zeros,
            query_offset: i64::from(cumulative),
            rows,
            right_chunks: 0,
            left_slide: 70,
        })
    }

    /// The layer-0 speaker kernels: x += ff(x * spk); x += ff(x * bg).
    fn multitalker_speaker_ff(
        &self,
        hidden: &mut CudaSlice<f32>,
        rows: u32,
        canonical: u32,
        spk: &[f32],
        bg: &[f32],
        kernels: &MultitalkerKernels<'_>,
    ) -> Result<()> {
        let width = self.conformer.hidden;
        let apply = |hidden: &mut CudaSlice<f32>,
                     masks: &[f32],
                     up: &Linear,
                     down: &Linear|
         -> Result<()> {
            let masks_dev = self.stream.clone_htod(masks)?;
            let scaled = self.stream.alloc_zeros(hidden.len())?;
            unsafe {
                self.stream
                    .launch_builder(&self.ops.row_scale)
                    .arg(&*hidden)
                    .arg(&masks_dev)
                    .arg(&scaled)
                    .arg(&(hidden.len() as u64))
                    .arg(&width)
                    .launch(flat(hidden.len()))?;
            }
            let expanded = self.lane_linear(&scaled, rows, canonical, up)?;
            let activated = self.activate(&expanded, rows, width, 0)?;
            let delta = self.lane_linear(&activated, rows, canonical, down)?;
            self.residual(hidden, &delta, 1.0)
        };
        apply(hidden, spk, kernels.speaker_up, kernels.speaker_down)?;
        apply(hidden, bg, kernels.background_up, kernels.background_down)?;
        Ok(())
    }

    fn multitalker_layer_step(
        &self,
        index: usize,
        input: &CudaSlice<f32>,
        session: &mut MultitalkerStream,
        positions: &PositionRows<'_>,
        span: &MultitalkerWindow,
        live: &[bool; 4],
    ) -> Result<(CudaSlice<f32>, MultitalkerLayerStep)> {
        let rows = span.rows;
        let block = self
            .blocks
            .get(index)
            .context("encoder layer outside range")?;
        let width = self.conformer.hidden as usize;
        let lanes = session.lanes as usize;
        let rows_us = span.rows as usize;
        let stacked = (lanes * rows_us) as u32;
        let canonical = (4 * rows_us) as u32;
        let table_rows = 2 * span.key_rows - 1;
        // The kernel consumes the layer's linear_pos-projected table.
        let projected = positions.for_layer(self, index, span.key_rows)?;
        let mut relative = self
            .stream
            .alloc_zeros(lanes * table_rows as usize * width)?;
        for lane in 0..lanes {
            self.copy_device(
                &projected,
                0,
                &mut relative,
                lane * table_rows as usize * width,
                table_rows as usize * width,
            )?;
        }
        ensure!(
            input.len() == lanes * rows_us * width,
            "multitalker layer input"
        );
        let feed_forward =
            |hidden: &mut CudaSlice<f32>, ff: &FeedForward, scale: f32| -> Result<()> {
                let normalized = self.normalize(hidden, stacked, &ff.norm)?;
                let expanded = self.lane_linear(&normalized, stacked, canonical, &ff.up)?;
                let activated = self.activate(&expanded, stacked, width as u32 * 4, 1)?;
                let delta = self.lane_linear(&activated, stacked, canonical, &ff.down)?;
                self.residual(hidden, &delta, scale)
            };
        let mut hidden = input.try_clone()?;
        feed_forward(&mut hidden, &block.ff1, 0.5)?;
        #[cfg(test)]
        if session.trace_layers {
            session.block_trace.push(self.stream.clone_dtoh(&hidden)?);
        }
        let normalized = self.normalize(&hidden, stacked, &block.attention_norm)?;
        let q = self.lane_linear(&normalized, stacked, canonical, &block.attention.q)?;
        let k = self.lane_linear(&normalized, stacked, canonical, &block.attention.k)?;
        let v = self.lane_linear(&normalized, stacked, canonical, &block.attention.v)?;
        let key_rows = span.key_rows as usize;
        // The span covers whole chunks, including rows that do not exist yet;
        // attention is bounded by the real row count.
        let span_cache = session
            .cumulative
            .saturating_sub(span.kv_offset.max(0) as u32) as usize;
        let zeros = span.zeros as usize;
        ensure!(
            zeros + span_cache + rows_us == key_rows,
            "multitalker layout zeros {zeros} cache {span_cache} rows {rows_us} keys {key_rows}"
        );
        let stride = 98usize;
        ensure!(
            session.keys[index].len() == lanes * stride * width
                && session.values[index].len() == lanes * stride * width
                && (0..lanes).all(|lane| {
                    let count = session.lane_cumulative[lane].min(98) as usize;
                    count >= span_cache || count == 0 || !live[lane]
                }),
            "multitalker layer {index} cache extent"
        );
        let mut cat_k = self.stream.alloc_zeros(lanes * key_rows * width)?;
        let mut cat_v = self.stream.alloc_zeros(lanes * key_rows * width)?;
        for (lane, is_live) in live[..lanes].iter().enumerate() {
            let cached = session.lane_cumulative[lane].min(98) as usize;
            let lane_k = lane * key_rows * width;
            if cached > 0 && *is_live {
                let cache_start = (lane * stride + cached - span_cache) * width;
                self.copy_device(
                    &session.keys[index],
                    cache_start,
                    &mut cat_k,
                    lane_k + zeros * width,
                    span_cache * width,
                )?;
                self.copy_device(
                    &session.values[index],
                    cache_start,
                    &mut cat_v,
                    lane_k + zeros * width,
                    span_cache * width,
                )?;
            }
            self.copy_device(
                &k,
                lane * rows_us * width,
                &mut cat_k,
                lane_k + (zeros + span_cache) * width,
                rows_us * width,
            )?;
            self.copy_device(
                &v,
                lane * rows_us * width,
                &mut cat_v,
                lane_k + (zeros + span_cache) * width,
                rows_us * width,
            )?;
        }
        let core = self.stream.alloc_zeros(hidden.len())?;

        self.attend(AttentionLaunch {
            q: q.slice(..),
            k: &cat_k,
            v: &cat_v,
            relative: &relative,
            bias_u: &block.attention.bias_u,
            bias_v: &block.attention.bias_v,
            mask: &session.mask,
            output: &core,
            rows,
            key_rows: span.key_rows,
            query_offset: span.query_offset,
            kv_offset: span.kv_offset,
            right_chunks: span.right_chunks,
            valid_keys: span.key_rows,
            lanes: session.lanes,
            left_slide: span.left_slide,
        })?;
        let delta = self.lane_linear(&core, stacked, canonical, &block.attention.o)?;
        self.residual(&mut hidden, &delta, 1.0)?;
        #[cfg(test)]
        if session.trace_layers {
            session.block_trace.push(self.stream.clone_dtoh(&hidden)?);
        }
        let normalized = self.normalize(&hidden, stacked, &block.convolution.norm)?;
        let expanded = self.lane_linear(
            &normalized,
            stacked,
            canonical,
            &block.convolution.pointwise1,
        )?;
        let activated = self.activate(&expanded, stacked, width as u32, 2)?;
        let launch_rows = if session.cumulative == 0 && !session.cold_conv_pad {
            rows
        } else {
            rows + 8
        };
        ensure!(
            session.depthwise[index].len() == lanes * 8 * width,
            "multitalker layer {index} depthwise cache"
        );
        let joined = if launch_rows == rows + 8 {
            let mut joined = self
                .stream
                .alloc_zeros(lanes * launch_rows as usize * width)?;
            for lane in 0..lanes {
                self.copy_device(
                    &session.depthwise[index],
                    lane * 8 * width,
                    &mut joined,
                    lane * launch_rows as usize * width,
                    8 * width,
                )?;
                self.copy_device(
                    &activated,
                    lane * rows_us * width,
                    &mut joined,
                    (lane * launch_rows as usize + 8) * width,
                    rows_us * width,
                )?;
            }
            joined
        } else {
            activated
        };
        let convolved = self.stream.alloc_zeros(joined.len())?;
        self.launch_depthwise(
            &joined,
            &block.convolution.depthwise,
            &session.mask,
            &convolved,
            launch_rows,
            session.lanes,
        )?;
        let kept = {
            let mut kept = self.stream.alloc_zeros(hidden.len())?;
            let offset = if launch_rows == rows + 8 { 8 } else { 0 };
            for lane in 0..lanes {
                self.copy_device(
                    &convolved,
                    (lane * launch_rows as usize + offset) * width,
                    &mut kept,
                    lane * rows_us * width,
                    rows_us * width,
                )?;
            }
            kept
        };
        let mut next_depth = self.stream.alloc_zeros(lanes * 8 * width)?;
        {
            let source_rows = launch_rows as usize;
            let available = source_rows.min(8);
            for (lane, is_live) in live[..lanes].iter().enumerate() {
                if !is_live {
                    self.copy_device(
                        &session.depthwise[index],
                        lane * 8 * width,
                        &mut next_depth,
                        lane * 8 * width,
                        8 * width,
                    )?;
                    continue;
                }
                self.copy_device(
                    &joined,
                    (lane * source_rows + source_rows - available) * width,
                    &mut next_depth,
                    (lane * 8 + 8 - available) * width,
                    available * width,
                )?;
            }
        }
        ensure!(
            block.convolution.running_mean.is_none() && block.convolution.running_var.is_none(),
            "multitalker convolution has batch-norm statistics"
        );
        let normalized = self.normalize_pair(
            &kept,
            stacked,
            &block.convolution.conv_weight,
            &block.convolution.conv_bias,
        )?;
        let activated = self.activate(&normalized, stacked, width as u32, 1)?;
        let delta = self.lane_linear(
            &activated,
            stacked,
            canonical,
            &block.convolution.pointwise2,
        )?;
        self.residual(&mut hidden, &delta, 1.0)?;
        #[cfg(test)]
        if session.trace_layers {
            session.block_trace.push(self.stream.clone_dtoh(&hidden)?);
        }
        feed_forward(&mut hidden, &block.ff2, 0.5)?;
        let output = self.normalize(&hidden, stacked, &block.output_norm)?;
        let stride = 98usize;
        let mut next_k = self.stream.alloc_zeros(lanes * stride * width)?;
        let mut next_v = self.stream.alloc_zeros(lanes * stride * width)?;
        for (lane, is_live) in live[..lanes].iter().enumerate() {
            if !is_live {
                self.copy_device(
                    &session.keys[index],
                    lane * stride * width,
                    &mut next_k,
                    lane * stride * width,
                    stride * width,
                )?;
                self.copy_device(
                    &session.values[index],
                    lane * stride * width,
                    &mut next_v,
                    lane * stride * width,
                    stride * width,
                )?;
                continue;
            }
            let cached = session.lane_cumulative[lane].min(98) as usize;
            let keep = (session.lane_cumulative[lane] as usize + rows_us).min(stride);
            let drop = cached + rows_us - keep;
            if keep > rows_us {
                self.copy_device(
                    &session.keys[index],
                    (lane * stride + drop) * width,
                    &mut next_k,
                    lane * stride * width,
                    (keep - rows_us) * width,
                )?;
                self.copy_device(
                    &session.values[index],
                    (lane * stride + drop) * width,
                    &mut next_v,
                    lane * stride * width,
                    (keep - rows_us) * width,
                )?;
            }
            self.copy_device(
                &k,
                lane * rows_us * width,
                &mut next_k,
                (lane * stride + keep - rows_us) * width,
                rows_us * width,
            )?;
            self.copy_device(
                &v,
                lane * rows_us * width,
                &mut next_v,
                (lane * stride + keep - rows_us) * width,
                rows_us * width,
            )?;
        }
        Ok((
            output,
            MultitalkerLayerStep {
                key: next_k,
                value: next_v,
                depthwise: next_depth,
            },
        ))
    }
}

impl ParakeetEncoder {
    /// Runs one layer over an injected input with a fresh step-0 session for
    /// the common-input bisection (no caches exist at step 0).
    #[cfg(test)]
    pub(crate) fn multitalker_inject_layer(
        &self,
        index: usize,
        input: &CudaSlice<f32>,
        session: &mut MultitalkerStream,
    ) -> Result<CudaSlice<f32>> {
        let width = self.conformer.hidden as usize;
        let span = self.multitalker_span(0, 14)?;
        let table = relative_positions(span.key_rows as usize, width)?;
        let table_dev = self.stream.clone_htod(&table)?;
        let (output, _) = self.multitalker_layer_step(
            index,
            input,
            session,
            &PositionRows::Raw(Cow::Borrowed(&table_dev)),
            &span,
            &[true, true, true, true],
        )?;
        Ok(output)
    }

    /// Common-input probes for the layer-0 submodules over the captured
    /// (already normed) submodule inputs; each returns the module output
    /// before the layer applies its residual.
    #[cfg(test)]
    pub(crate) fn multitalker_inject_ff1(
        &self,
        index: usize,
        input: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>> {
        let block = self.blocks.get(index).context("layer")?;
        let rows = (input.len() / self.conformer.hidden as usize) as u32;
        let expanded = self.linear(input, rows, &block.ff1.up)?;
        let activated = self.activate(&expanded, rows, self.conformer.hidden * 4, 1)?;
        self.linear(&activated, rows, &block.ff1.down)
    }

    #[cfg(test)]
    pub(crate) fn multitalker_inject_attn(
        &self,
        index: usize,
        input: &CudaSlice<f32>,
        session: &mut MultitalkerStream,
    ) -> Result<CudaSlice<f32>> {
        let block = self.blocks.get(index).context("layer")?;
        let width = self.conformer.hidden as usize;
        let lanes = session.lanes as usize;
        let rows = (input.len() / width / lanes) as u32;
        let stacked = rows * session.lanes;
        let q = self.linear(input, stacked, &block.attention.q)?;
        let k = self.linear(input, stacked, &block.attention.k)?;
        let v = self.linear(input, stacked, &block.attention.v)?;
        let span = self.multitalker_span(0, rows)?;
        let key_rows = span.key_rows as usize;
        let zeros = span.zeros as usize;
        let rows_us = rows as usize;
        let mut cat_k = self.stream.alloc_zeros(lanes * key_rows * width)?;
        let mut cat_v = self.stream.alloc_zeros(lanes * key_rows * width)?;
        for lane in 0..lanes {
            let lane_k = lane * key_rows * width;
            self.copy_device(
                &k,
                lane * rows_us * width,
                &mut cat_k,
                lane_k + zeros * width,
                rows_us * width,
            )?;
            self.copy_device(
                &v,
                lane * rows_us * width,
                &mut cat_v,
                lane_k + zeros * width,
                rows_us * width,
            )?;
        }
        let table = relative_positions(span.key_rows as usize, width)?;
        let table_rows = 2 * span.key_rows - 1;
        let table_dev = self.stream.clone_htod(&table)?;
        // The kernel consumes the linear_pos-projected table.
        let projected = self.linear(&table_dev, table_rows, &block.attention.relative)?;
        let lanes = session.lanes as usize;
        let mut relative = self
            .stream
            .alloc_zeros(lanes * (2 * span.key_rows as usize - 1) * width)?;
        for lane in 0..lanes {
            self.copy_device(
                &projected,
                0,
                &mut relative,
                lane * table.len(),
                table.len(),
            )?;
        }
        let core = self.stream.alloc_zeros(input.len())?;
        #[cfg(test)]
        {
            let qh = self.stream.clone_dtoh(&q)?;
            let kh = self.stream.clone_dtoh(&k)?;
            let vh = self.stream.clone_dtoh(&v)?;
            let rh = self.stream.clone_dtoh(&table_dev)?;
            let uh = self.stream.clone_dtoh(&block.attention.bias_u)?;
            let ch = self.stream.clone_dtoh(&core)?;
            println!(
                "ATTN_DBG q={:?} k={:?} v={:?} rel0={:?} bu={:?}",
                &qh[..4],
                &kh[..4],
                &vh[..4],
                &rh[..4],
                &uh[..4]
            );
            let _ = ch;
        }
        self.attend(AttentionLaunch {
            q: q.slice(..),
            k: &cat_k,
            v: &cat_v,
            relative: &relative,
            bias_u: &block.attention.bias_u,
            bias_v: &block.attention.bias_v,
            mask: &session.mask,
            output: &core,
            rows,
            key_rows: span.key_rows,
            query_offset: span.query_offset,
            kv_offset: span.kv_offset,
            right_chunks: 0,
            valid_keys: span.key_rows,
            lanes: session.lanes,
            left_slide: 0,
        })?;
        self.linear(&core, stacked, &block.attention.o)
    }

    #[cfg(test)]
    pub(crate) fn multitalker_inject_conv(
        &self,
        index: usize,
        input: &CudaSlice<f32>,
        session: &mut MultitalkerStream,
    ) -> Result<CudaSlice<f32>> {
        let block = self.blocks.get(index).context("layer")?;
        let width = self.conformer.hidden as usize;
        let rows = (input.len() / width / session.lanes as usize) as u32;
        let stacked = rows * session.lanes;
        let expanded = self.linear(input, stacked, &block.convolution.pointwise1)?;
        let activated = self.activate(&expanded, stacked, self.conformer.hidden, 2)?;
        let convolved = self.stream.alloc_zeros(activated.len())?;
        self.launch_depthwise(
            &activated,
            &block.convolution.depthwise,
            &session.mask,
            &convolved,
            rows,
            session.lanes,
        )?;
        let normalized = self.normalize_pair(
            &convolved,
            stacked,
            &block.convolution.conv_weight,
            &block.convolution.conv_bias,
        )?;
        let activated = self.activate(&normalized, stacked, self.conformer.hidden, 1)?;
        self.linear(&activated, stacked, &block.convolution.pointwise2)
    }
}
