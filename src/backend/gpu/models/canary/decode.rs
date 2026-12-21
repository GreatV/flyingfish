use super::{
    Canary, INTERMEDIATE, KvCache, MAX_POSITIONS, Mark, RowScratch, TokenSource,
    require_prompt_length, require_step_position, require_token_ids,
};
#[cfg(test)]
use super::{Snap, StepTally};
use crate::backend::gpu::ops::attention::flash::F32Mask;
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::{CudaSlice, DevicePtr, PushKernelArg};
use anyhow::{Context, Result, ensure};
#[cfg(test)]
use std::sync::atomic::Ordering;

impl Canary {
    pub(super) fn encoder_rows(&self, elements: usize, valid: usize) -> Result<(u32, u32)> {
        let width = self.hidden as usize;
        ensure!(
            width > 0 && elements.is_multiple_of(width),
            "encoder length is not rows*{width}"
        );
        let rows = u32::try_from(elements / width).context("encoder rows")?;
        let valid_keys = u32::try_from(valid).context("encoder valid count")?;
        ensure!(valid_keys > 0, "encoder valid count is 0");
        ensure!(
            valid_keys <= rows,
            "encoder valid count {valid_keys} exceeds rows {rows}"
        );
        Ok((rows, valid_keys))
    }

    pub(super) fn open_cache(
        &self,
        encoder: &[f32],
        valid: usize,
        prefill: usize,
    ) -> Result<KvCache> {
        let (rows, valid_keys) = self.encoder_rows(encoder.len(), valid)?;
        ensure!(
            encoder.iter().all(|x| x.is_finite()),
            "non-finite encoder state"
        );
        let source = self.stream.clone_htod(encoder)?;
        self.open_device_cache(&source, rows, valid_keys, prefill)
    }

    fn open_device_cache(
        &self,
        source: &CudaSlice<f32>,
        rows: u32,
        valid_keys: u32,
        prefill: usize,
    ) -> Result<KvCache> {
        require_prompt_length(prefill)?;
        let queries = u32::try_from(prefill)?;
        let mut self_k = Vec::with_capacity(self.layers.len());
        let mut self_v = Vec::with_capacity(self.layers.len());
        let mut cross_k = Vec::with_capacity(self.layers.len());
        let mut cross_v = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            self_k.push(
                self.stream
                    .alloc_zeros(MAX_POSITIONS * self.hidden as usize)?,
            );
            self_v.push(
                self.stream
                    .alloc_zeros(MAX_POSITIONS * self.hidden as usize)?,
            );
            cross_k.push(
                self.stream
                    .alloc_zeros(rows as usize * self.hidden as usize)?,
            );
            cross_v.push(
                self.stream
                    .alloc_zeros(rows as usize * self.hidden as usize)?,
            );
        }
        let mut cache = KvCache {
            self_k,
            self_v,
            cross_k,
            cross_v,
            rows,
            valid: valid_keys,
            filled: 0,
            self_attn: self.new_attention(queries, MAX_POSITIONS as u32)?,
            cross_attn: self.new_attention(queries, rows)?,
            scratch: self.row_scratch()?,
        };
        self.project_cross(source, &mut cache)?;
        Ok(cache)
    }

    fn project_cross(&self, encoder: &CudaSlice<f32>, cache: &mut KvCache) -> Result<()> {
        ensure!(
            encoder.len() == cache.rows as usize * self.hidden as usize,
            "encoder length is not rows*{}",
            self.hidden
        );
        for index in 0..self.layers.len() {
            self.linear_into(
                encoder,
                cache.rows,
                &self.layers[index].cross_attn.k,
                &mut cache.cross_k[index],
                0,
            )?;
            self.linear_into(
                encoder,
                cache.rows,
                &self.layers[index].cross_attn.v,
                &mut cache.cross_v[index],
                0,
            )?;
            #[cfg(test)]
            self.cross_writes.fetch_add(2, Ordering::Relaxed);
        }
        Ok(())
    }

    fn row_scratch(&self) -> Result<RowScratch> {
        let hidden = self.hidden as usize;
        let bounds = self.stream.alloc_zeros::<i32>(2)?;
        let bound_ptr = bounds.device_ptr(&self.stream).0;
        Ok(RowScratch {
            mix: self.stream.alloc_zeros(hidden)?,
            pos: self.stream.alloc_zeros(hidden)?,
            state: self.stream.alloc_zeros(hidden)?,
            q: self.stream.alloc_zeros(hidden)?,
            kv: self.stream.alloc_zeros(hidden)?,
            attended: self.stream.alloc_zeros(hidden)?,
            delta: self.stream.alloc_zeros(hidden)?,
            expanded: self.stream.alloc_zeros(INTERMEDIATE as usize)?,
            activated: self.stream.alloc_zeros(INTERMEDIATE as usize)?,
            logits: self.stream.alloc_zeros(self.vocab as usize)?,
            token: self.stream.alloc_zeros(1)?,
            bounds,
            picked: self.stream.alloc_zeros(1)?,
            bound_ptr,
            graph: None,
        })
    }

    fn row_embed(&self, cache: &mut KvCache) -> Result<()> {
        let vocab = self.vocab;
        let positions = MAX_POSITIONS as u32;
        self.gather_device(
            &self.embed,
            &cache.scratch.token,
            1,
            vocab,
            &mut cache.scratch.mix,
        )?;
        self.gather_device(
            &self.positions,
            &cache.scratch.bounds,
            1,
            positions,
            &mut cache.scratch.pos,
        )?;
        self.residual(&mut cache.scratch.mix, &cache.scratch.pos, 1.0)?;
        self.normalize_into(
            &cache.scratch.mix,
            1,
            &self.embedding_norm,
            &mut cache.scratch.state,
        )?;
        Ok(())
    }

    fn row_self(&self, cache: &mut KvCache, index: usize) -> Result<()> {
        self.normalize_into(
            &cache.scratch.state,
            1,
            &self.layers[index].input_norm,
            &mut cache.scratch.mix,
        )?;
        self.linear_into(
            &cache.scratch.mix,
            1,
            &self.layers[index].self_attn.q,
            &mut cache.scratch.q,
            0,
        )?;
        let attention = &self.layers[index].self_attn;
        self.project_cache_row(&mut cache.scratch, &attention.k, &mut cache.self_k[index])?;
        self.project_cache_row(&mut cache.scratch, &attention.v, &mut cache.self_v[index])?;
        let query = cache.scratch.bound_ptr;
        cache.self_attn.set_length_device(query, query + 4);
        let attended = self.attend_into(
            &cache.self_attn,
            &cache.scratch.q,
            &cache.self_k[index],
            &cache.self_v[index],
            &mut cache.scratch.attended,
            (
                MAX_POSITIONS as u32,
                F32Mask {
                    causal: true,
                    valid_keys: MAX_POSITIONS as u32,
                    query_base: 0,
                    window: 0,
                },
            ),
        );
        cache.self_attn.set_length_device(0, 0);
        attended?;
        self.project_residual_into(
            &cache.scratch.attended,
            1,
            &self.layers[index].self_attn.o,
            &mut cache.scratch.state,
            &mut cache.scratch.delta,
        )?;
        Ok(())
    }

    fn row_cross(&self, cache: &mut KvCache, index: usize) -> Result<()> {
        self.normalize_into(
            &cache.scratch.state,
            1,
            &self.layers[index].post_norm,
            &mut cache.scratch.mix,
        )?;
        self.linear_into(
            &cache.scratch.mix,
            1,
            &self.layers[index].cross_attn.q,
            &mut cache.scratch.q,
            0,
        )?;
        self.attend_into(
            &cache.cross_attn,
            &cache.scratch.q,
            &cache.cross_k[index],
            &cache.cross_v[index],
            &mut cache.scratch.attended,
            (
                cache.rows,
                F32Mask {
                    causal: false,
                    valid_keys: cache.valid,
                    query_base: 0,
                    window: 0,
                },
            ),
        )?;
        self.project_residual_into(
            &cache.scratch.attended,
            1,
            &self.layers[index].cross_attn.o,
            &mut cache.scratch.state,
            &mut cache.scratch.delta,
        )?;
        Ok(())
    }

    fn row_mlp(&self, cache: &mut KvCache, index: usize) -> Result<()> {
        let width = self.layers[index].fc1.output;
        self.normalize_into(
            &cache.scratch.state,
            1,
            &self.layers[index].final_norm,
            &mut cache.scratch.mix,
        )?;
        self.linear_into(
            &cache.scratch.mix,
            1,
            &self.layers[index].fc1,
            &mut cache.scratch.expanded,
            0,
        )?;
        self.activate_into(
            &cache.scratch.expanded,
            1,
            width,
            &mut cache.scratch.activated,
        )?;
        self.project_residual_into(
            &cache.scratch.activated,
            1,
            &self.layers[index].fc2,
            &mut cache.scratch.state,
            &mut cache.scratch.delta,
        )?;
        Ok(())
    }

    fn row_head(
        &self,
        hidden: &impl DevicePtr<f32>,
        normed: &mut CudaSlice<f32>,
        logits: &mut CudaSlice<f32>,
    ) -> Result<()> {
        self.normalize_into(hidden, 1, &self.norm, normed)?;
        self.linear_into(normed, 1, &self.proj, logits, 0)
    }

    fn row_body(&self, cache: &mut KvCache) -> Result<()> {
        self.row_embed(cache)?;
        for index in 0..self.layers.len() {
            self.row_self(cache, index)?;
            self.row_cross(cache, index)?;
            self.row_mlp(cache, index)?;
        }
        self.row_head(
            &cache.scratch.state,
            &mut cache.scratch.mix,
            &mut cache.scratch.logits,
        )
    }

    fn stage_bounds(&self, cache: &mut KvCache) -> Result<()> {
        let position = cache.filled;
        let filled = position
            .checked_add(1)
            .context("decoder position {MAX_POSITIONS}")?;
        ensure!(
            (filled as usize) <= MAX_POSITIONS,
            "decoder position {MAX_POSITIONS}"
        );
        self.stream
            .memcpy_htod(&[position as i32, filled as i32], &mut cache.scratch.bounds)?;
        self.mark_bytes(Mark::H2d, 8);
        Ok(())
    }

    fn stage(&self, cache: &mut KvCache, token: TokenSource) -> Result<()> {
        require_step_position(cache.filled as usize)?;
        match token {
            TokenSource::Host(id) => {
                ensure!(id < self.vocab, "token id >= {}", self.vocab);
                self.stream
                    .memcpy_htod(&[id as i32], &mut cache.scratch.token)?;
                self.mark_bytes(Mark::H2d, 4);
            }
            TokenSource::Device => {
                self.stream
                    .memcpy_dtod(&cache.scratch.picked, &mut cache.scratch.token)?;
                self.mark_bytes(Mark::D2d, 4);
            }
        }
        self.stage_bounds(cache)
    }

    fn device_argmax(&self, ptr: u64, picked: &mut CudaSlice<i32>) -> Result<u32> {
        let count = u64::from(self.vocab);
        let vocab = self.vocab as i32;
        unsafe {
            self.stream
                .launch_builder(&self.ops.finite)
                .arg(&ptr)
                .arg(&ptr)
                .arg(&count)
                .launch(ops::flat(self.vocab as usize))?;
            self.mark(Mark::Finite);
            self.stream
                .launch_builder(&self.ops.argmax)
                .arg(&ptr)
                .arg(&mut *picked)
                .arg(&vocab)
                .launch(ops::grid(1, 1024))?;
        }
        self.mark(Mark::Argmax);
        let mut id = [0i32; 1];
        self.stream
            .memcpy_dtoh(&*picked, &mut id)
            .context("device argmax")?;
        self.mark_bytes(Mark::D2h, 4);
        ensure!(id[0] >= 0, "device argmax id");
        let id = id[0] as u32;
        ensure!(id < self.vocab, "token id >= {}", self.vocab);
        Ok(id)
    }

    fn replay_row(&self, cache: &mut KvCache) -> Result<()> {
        if !self.graph_on.get() {
            return self.row_body(cache);
        }
        if cache.scratch.graph.is_some() {
            cache
                .scratch
                .graph
                .as_ref()
                .context("graph")?
                .launch()
                .context("graph launch")?;
            self.mark(Mark::GraphLaunch);
            return Ok(());
        }
        #[cfg(test)]
        let saved = self.snap(cache);
        self.row_body(cache)?;
        self.stream.synchronize().context("graph warmup")?;
        #[cfg(test)]
        self.restore(cache, &saved);
        self.stream
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .context("graph begin")?;
        let ran = self.row_body(cache);
        let captured = crate::backend::gpu::ops::linear::skinny_fault::end_capture(
            self.stream.clone(),
            cudarc::driver::sys::CUgraphInstantiate_flags(0),
        );
        ran.context("graph body")?;
        let graph = captured?.context("empty graph")?;
        graph.upload().context("graph upload")?;
        self.stream.synchronize().context("graph upload")?;
        cache.scratch.graph = Some(graph);
        self.mark(Mark::GraphCapture);
        Ok(())
    }

    fn cached_row(&self, cache: &mut KvCache, token: TokenSource) -> Result<u32> {
        #[cfg(test)]
        let before = self.snap(cache);
        self.stage(cache, token)?;
        self.replay_row(cache)?;
        let ptr = cache.scratch.logits.device_ptr(&self.stream).0;
        let id = self.device_argmax(ptr, &mut cache.scratch.picked)?;
        #[cfg(test)]
        self.note(cache, &before);
        #[cfg(test)]
        self.check_scan(&cache.scratch.logits, id)?;
        cache.filled += 1;
        Ok(id)
    }

    fn argmax_last(
        &self,
        logits: &CudaSlice<f32>,
        rows: u32,
        picked: &mut CudaSlice<i32>,
    ) -> Result<u32> {
        let width = self.vocab as usize;
        ensure!(
            rows > 0 && logits.len() == rows as usize * width,
            "logit length"
        );
        let row = logits.slice((rows as usize - 1) * width..rows as usize * width);
        let ptr = row.device_ptr(&self.stream).0;
        self.device_argmax(ptr, picked)
    }

    fn cached_block_hidden(&self, cache: &mut KvCache, tokens: &[u32]) -> Result<CudaSlice<f32>> {
        require_prompt_length(tokens.len())?;
        require_step_position(cache.filled as usize)?;
        require_token_ids(tokens, self.vocab)?;
        ensure!(
            cache.filled as usize + tokens.len() <= MAX_POSITIONS,
            "decoder position {MAX_POSITIONS}"
        );
        let queries = u32::try_from(tokens.len()).context("decoder sequence length")?;
        let filled_before = cache.filled;
        let token_index: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        let position_index: Vec<i32> = (filled_before..filled_before + queries)
            .map(|position| position as i32)
            .collect();
        let mut hidden = self.gather(&self.embed, &token_index, self.vocab)?;
        let positions = self.gather(&self.positions, &position_index, MAX_POSITIONS as u32)?;
        self.residual(&mut hidden, &positions, 1.0)?;
        hidden = self.normalize(&hidden, queries, &self.embedding_norm)?;
        let filled_after = filled_before + queries;
        for index in 0..self.layers.len() {
            let normed = self.normalize(&hidden, queries, &self.layers[index].input_norm)?;
            let q = self.linear(&normed, queries, &self.layers[index].self_attn.q)?;
            self.linear_into(
                &normed,
                queries,
                &self.layers[index].self_attn.k,
                &mut cache.self_k[index],
                filled_before,
            )?;
            self.linear_into(
                &normed,
                queries,
                &self.layers[index].self_attn.v,
                &mut cache.self_v[index],
                filled_before,
            )?;
            let attended = self.attend(
                &cache.self_attn,
                &q,
                &cache.self_k[index],
                &cache.self_v[index],
                filled_after,
                F32Mask {
                    causal: true,
                    valid_keys: filled_after,
                    query_base: filled_before,
                    window: 0,
                },
            )?;
            self.project_residual(
                &attended,
                queries,
                &self.layers[index].self_attn.o,
                &mut hidden,
            )?;
            let normed = self.normalize(&hidden, queries, &self.layers[index].post_norm)?;
            let q = self.linear(&normed, queries, &self.layers[index].cross_attn.q)?;
            let attended = self.attend(
                &cache.cross_attn,
                &q,
                &cache.cross_k[index],
                &cache.cross_v[index],
                cache.rows,
                F32Mask {
                    causal: false,
                    valid_keys: cache.valid,
                    query_base: 0,
                    window: 0,
                },
            )?;
            self.project_residual(
                &attended,
                queries,
                &self.layers[index].cross_attn.o,
                &mut hidden,
            )?;
            let normed = self.normalize(&hidden, queries, &self.layers[index].final_norm)?;
            let expanded = self.linear(&normed, queries, &self.layers[index].fc1)?;
            let activated = self.activate(&expanded, queries, self.layers[index].fc1.output)?;
            self.project_residual(&activated, queries, &self.layers[index].fc2, &mut hidden)?;
        }
        cache.filled = filled_after;
        Ok(hidden)
    }

    fn cached_block(&self, cache: &mut KvCache, tokens: &[u32]) -> Result<CudaSlice<f32>> {
        let hidden = self.cached_block_hidden(cache, tokens)?;
        let rows = u32::try_from(tokens.len())?;
        #[cfg(all(test, feature = "cuda"))]
        let _range = crate::backend::gpu::profile::Range::new(true, c"canary.prefill.full_head");
        let normed = self.normalize(&hidden, rows, &self.norm)?;
        self.linear(&normed, rows, &self.proj)
    }

    fn argmax_row(row: &[f32]) -> Result<u32> {
        ensure!(
            row.iter().all(|value| value.is_finite()),
            "non-finite logits"
        );
        let mut best = 0usize;
        for (index, value) in row.iter().enumerate().skip(1) {
            if *value > row[best] {
                best = index;
            }
        }
        u32::try_from(best).context("argmax index")
    }

    fn greedy_prefill(&self, cache: &mut KvCache, prompt: &[u32]) -> Result<(u32, Vec<f32>)> {
        let id = if prompt.len() == 1 {
            self.cached_row(cache, TokenSource::Host(prompt[0]))?
        } else {
            let hidden = self.cached_block_hidden(cache, prompt)?;
            let last = hidden.slice(hidden.len() - self.hidden as usize..);
            #[cfg(all(test, feature = "cuda"))]
            let _range =
                crate::backend::gpu::profile::Range::new(true, c"canary.prefill.last_head");
            self.row_head(&last, &mut cache.scratch.mix, &mut cache.scratch.logits)?;
            let ptr = cache.scratch.logits.device_ptr(&self.stream).0;
            self.device_argmax(ptr, &mut cache.scratch.picked)?
        };
        let logits = self
            .stream
            .clone_dtoh(&cache.scratch.logits)
            .context("prefill logits")?;
        if prompt.len() > 1 {
            ensure!(
                id == Self::argmax_row(&logits)?,
                "prefill device argmax {id}"
            );
        }
        Ok((id, logits))
    }

    fn greedy_loop(&self, mut cache: KvCache, prompt: &[u32]) -> Result<(Vec<u32>, Vec<f32>)> {
        self.clear_steps();
        require_prompt_length(prompt.len())?;
        require_token_ids(prompt, self.vocab)?;
        let mut ids = prompt.to_vec();
        let (mut next, prefill_logits) = self.greedy_prefill(&mut cache, prompt)?;
        loop {
            ids.push(next);
            if next == 3 {
                break;
            }
            next = self.cached_row(&mut cache, TokenSource::Device)?;
        }
        Ok((ids, prefill_logits))
    }

    fn shift_cross_k(&self, cache: &mut KvCache) -> Result<()> {
        let rows = cache.rows as usize;
        let width = self.hidden as usize;
        for keys in &mut cache.cross_k {
            let host = self.stream.clone_dtoh(keys)?;
            let mut shifted = vec![0f32; host.len()];
            if rows >= 2 {
                let count = (rows - 1) * width;
                shifted[..count].copy_from_slice(&host[width..width + count]);
            }
            self.stream.memcpy_htod(&shifted, keys)?;
        }
        Ok(())
    }

    /// One encoder call, then greedy decode. Returns prompt ids, generated ids including eos, and the prefill's last logit row.
    pub fn transcribe(
        &self,
        mel: &[f32],
        valid_frames: usize,
        prompt: &[u32],
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let encoded = self.encoder.encode_device(mel, valid_frames, 0)?;
        #[cfg(all(test, feature = "cuda"))]
        let handoff = crate::backend::gpu::profile::Range::new(true, c"speech.canary.handoff");
        self.encoder.check_device_encoder(&encoded.hidden)?;
        let (rows, valid) = self.encoder_rows(encoded.hidden.len(), encoded.valid)?;
        let cache = self.open_device_cache(&encoded.hidden, rows, valid, prompt.len())?;
        drop(encoded);
        #[cfg(all(test, feature = "cuda"))]
        drop(handoff);
        self.greedy_loop(cache, prompt)
    }

    /// Greedy decode over a recorded encoder state. Does not call the encoder.
    pub fn greedy(
        &self,
        encoder: &[f32],
        valid: usize,
        prompt: &[u32],
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let cache = self.open_cache(encoder, valid, prompt.len())?;
        self.greedy_loop(cache, prompt)
    }

    /// Prefill `prefill` tokens, then one recorded id at a time. Returns `[tokens.len(), vocab]` logits.
    pub fn cached_logits(
        &self,
        encoder: &[f32],
        valid: usize,
        tokens: &[u32],
        prefill: usize,
    ) -> Result<Vec<f32>> {
        ensure!(
            prefill > 0 && prefill <= tokens.len(),
            "decoder prefill length"
        );
        self.clear_steps();
        let mut cache = self.open_cache(encoder, valid, prefill)?;
        let mut logits = Vec::with_capacity(tokens.len() * self.vocab as usize);
        if prefill == 1 {
            let id = self.cached_row(&mut cache, TokenSource::Host(tokens[0]))?;
            let row = self.stream.clone_dtoh(&cache.scratch.logits)?;
            ensure!(id == Self::argmax_row(&row)?, "prefill device argmax {id}");
            logits.extend(row);
        } else {
            let first = self.cached_block(&mut cache, &tokens[..prefill])?;
            let host = self.stream.clone_dtoh(&first)?;
            let rows = u32::try_from(prefill).context("decoder sequence length")?;
            let id = self.argmax_last(&first, rows, &mut cache.scratch.picked)?;
            let start = (prefill - 1) * self.vocab as usize;
            ensure!(
                id == Self::argmax_row(&host[start..start + self.vocab as usize])?,
                "prefill device argmax {id}"
            );
            logits.extend(host);
        }
        for id in &tokens[prefill..] {
            let chosen = self.cached_row(&mut cache, TokenSource::Host(*id))?;
            let row = self.stream.clone_dtoh(&cache.scratch.logits)?;
            ensure!(chosen == Self::argmax_row(&row)?, "device argmax {chosen}");
            logits.extend(row);
        }
        Ok(logits)
    }

    /// After the prefill stores cross K, move each K row one frame later and run one forced step.
    pub fn cached_step_with_shifted_cross_k(
        &self,
        encoder: &[f32],
        valid: usize,
        tokens: &[u32],
        prefill: usize,
    ) -> Result<Vec<f32>> {
        ensure!(
            tokens.len().checked_sub(1) == Some(prefill),
            "decoder shift length"
        );
        self.clear_steps();
        let mut cache = self.open_cache(encoder, valid, prefill)?;
        if prefill == 1 {
            self.cached_row(&mut cache, TokenSource::Host(tokens[0]))?;
        } else {
            self.cached_block(&mut cache, &tokens[..prefill])?;
        }
        self.shift_cross_k(&mut cache)?;
        self.cached_row(&mut cache, TokenSource::Host(tokens[prefill]))?;
        self.stream
            .clone_dtoh(&cache.scratch.logits)
            .context("shifted logits")
    }

    #[cfg(test)]
    pub(in crate::backend::gpu) fn greedy_prefix_and_forced_row(
        &self,
        encoder: &[f32],
        valid: usize,
        prompt: &[u32],
        next: u32,
    ) -> Result<(u32, Vec<f32>, Vec<f32>)> {
        let mut cache = self.open_cache(encoder, valid, prompt.len())?;
        let (id, logits) = self.greedy_prefill(&mut cache, prompt)?;
        ensure!(cache.filled as usize == prompt.len(), "prompt KV extent");
        self.cached_row(&mut cache, TokenSource::Host(next))?;
        Ok((id, logits, self.stream.clone_dtoh(&cache.scratch.logits)?))
    }

    #[cfg(test)]
    pub(crate) fn set_graph(&self, on: bool) {
        self.graph_on.set(on);
    }

    fn clear_steps(&self) {
        #[cfg(test)]
        self.steps.borrow_mut().clear();
    }

    #[cfg(test)]
    fn check_scan(&self, logits: &CudaSlice<f32>, id: u32) -> Result<()> {
        let host = self.stream.clone_dtoh(logits).context("host scan")?;
        let host_id = Self::argmax_row(&host)?;
        ensure!(host_id == id, "device argmax {id} host scan {host_id}");
        Ok(())
    }

    #[cfg(test)]
    fn snap(&self, cache: &KvCache) -> Snap {
        let self_attn = cache.self_attn.attention_launches();
        let cross_attn = cache.cross_attn.attention_launches();
        let mut host = self.tally.host();
        host.strided = self_attn[0] + cross_attn[0];
        host.masked_softmax = self_attn[1] + cross_attn[1];
        host.softmax = self_attn[2] + cross_attn[2];
        host.sum_parts = self_attn[3] + cross_attn[3];
        Snap {
            host,
            self_attn,
            cross_attn,
        }
    }

    #[cfg(test)]
    fn restore(&self, cache: &KvCache, saved: &Snap) {
        self.tally.store(saved.host);
        cache.self_attn.set_attention_launches(saved.self_attn);
        cache.cross_attn.set_attention_launches(saved.cross_attn);
    }

    #[cfg(test)]
    fn note(&self, cache: &KvCache, before: &Snap) {
        let after = self.snap(cache);
        self.steps.borrow_mut().push(after.host.sub(before.host));
    }

    #[cfg(test)]
    pub(crate) fn take_steps(&self) -> Vec<StepTally> {
        std::mem::take(&mut *self.steps.borrow_mut())
    }

    #[cfg(test)]
    pub(crate) fn encode_calls(&self) -> u64 {
        self.encoder.encode_calls()
    }

    #[cfg(test)]
    pub(crate) fn reset_encode_calls(&self) {
        self.encoder.reset_encode_calls();
    }

    #[cfg(test)]
    pub(crate) fn cross_writes(&self) -> u64 {
        self.cross_writes.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn reset_cross_writes(&self) {
        self.cross_writes.store(0, Ordering::Relaxed);
    }
}
