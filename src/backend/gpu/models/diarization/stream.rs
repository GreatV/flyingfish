use super::{
    CacheUpdate, Diarization, SpeakerSnapshot, copy_rows, fifo_source_span, gather_rows,
    payload_key, require_prefix_mask, select_indices, stack_features, step_mask,
};
use crate::media::audio::LogMelBatch;
use crate::models::diarization::ChunkConfig;
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;

impl Diarization {
    pub(super) fn update_state(
        &mut self,
        state_index: usize,
        rows: u32,
        num_chunk_frames: u32,
        mask: &[bool],
    ) -> Result<Option<CacheUpdate>> {
        ensure!(state_index < 2, "diarization state index");
        let hidden = self.spec.hidden as usize;
        let speakers = self.spec.speakers as usize;
        let capacity = self.spec.cache.frames as usize;
        let input_rows = rows as usize;
        ensure!(mask.len() == input_rows, "diarization update extent");
        let state = &self.states[state_index];
        let (cache_len, fifo_len, fifo_capacity, update_period) = (
            state.cache_len,
            state.fifo_len,
            state.fifo_capacity,
            state.update_period,
        );
        let chunk = num_chunk_frames as usize;
        let fifo_rows = fifo_len + chunk;
        let fifo_end = fifo_source_span(cache_len, fifo_len, chunk);
        ensure!(
            fifo_end <= input_rows && input_rows <= self.max_rows as usize,
            "diarization state window"
        );
        let num_popped = if fifo_rows <= fifo_capacity {
            0
        } else {
            update_period.max(fifo_rows - fifo_capacity).min(fifo_rows)
        };
        if num_popped == 0 {
            copy_rows(
                &self.stream,
                &self.workspace.embeds,
                cache_len..fifo_end,
                hidden,
                &mut self.states[state_index].fifo,
            )?;
            self.states[state_index].fifo_len = fifo_rows;
            self.states[state_index].initialized = true;
            return Ok(None);
        }
        let probs = self.pool_probs(rows, mask)?;
        let mut cache_probs = if state.compressed {
            state.probs[..cache_len * speakers].to_vec()
        } else {
            probs[..cache_len * speakers].to_vec()
        };
        cache_probs
            .extend_from_slice(&probs[cache_len * speakers..(cache_len + num_popped) * speakers]);
        let cache_rows = cache_len + num_popped;
        let fifo_begin = cache_len + num_popped;
        let mut result = None;
        if cache_rows > capacity {
            let source_bytes = cache_rows * hidden;
            let silence_begin = source_bytes;
            let silence_end = (cache_rows + 1) * hidden;
            ensure!(
                silence_end <= self.workspace.source.len(),
                "diarization compression extent"
            );
            self.stream.memcpy_dtod(
                &self.workspace.embeds.slice(..source_bytes),
                &mut self.workspace.source.slice_mut(..source_bytes),
            )?;
            self.stream.memcpy_dtod(
                &self.silence,
                &mut self.workspace.source.slice_mut(silence_begin..silence_end),
            )?;
            let source_embeds_full = self
                .stream
                .clone_dtoh(&self.workspace.source.slice(..silence_end))?;
            let source_embeds = source_embeds_full[..source_bytes].to_vec();
            let mut source_probs = cache_probs.clone();
            source_probs.resize((cache_rows + 1) * speakers, 0.0);
            let gather_indices = select_indices(&self.spec, &cache_probs, cache_rows)?;
            let mut selected_probs = Vec::with_capacity(capacity * speakers);
            for &index in &gather_indices {
                let row = index as usize;
                selected_probs
                    .extend_from_slice(&source_probs[row * speakers..(row + 1) * speakers]);
            }
            gather_rows(
                &self.stream,
                &self.kernels.gather,
                &self.workspace.source,
                &gather_indices,
                (cache_rows + 1) as u32,
                self.spec.hidden,
                &mut self.states[state_index].cache,
            )?;
            let selected_embeds = self
                .stream
                .clone_dtoh(&self.states[state_index].cache.slice(..capacity * hidden))?;
            let mut lookup = HashMap::new();
            for row in 0..=cache_rows {
                let key = payload_key(
                    &source_embeds_full[row * hidden..(row + 1) * hidden],
                    &source_probs[row * speakers..(row + 1) * speakers],
                );
                lookup.entry(key).or_insert(row as i32);
            }
            let mut selected_indices = Vec::with_capacity(capacity);
            for (embeds, probs) in selected_embeds
                .chunks_exact(hidden)
                .zip(selected_probs.chunks_exact(speakers))
            {
                let key = payload_key(embeds, probs);
                selected_indices.push(*lookup.get(&key).context("missing selected payload")?);
            }
            self.states[state_index].cache_len = capacity;
            self.states[state_index].probs = selected_probs.clone();
            self.states[state_index].compressed = true;
            result = Some(CacheUpdate {
                source_embeds,
                source_probs: cache_probs,
                selected_indices,
                selected_embeds,
                selected_probs,
            });
        } else {
            copy_rows(
                &self.stream,
                &self.workspace.embeds,
                0..cache_rows,
                hidden,
                &mut self.states[state_index].cache,
            )?;
            self.states[state_index].cache_len = cache_rows;
            self.states[state_index].probs.fill(0.0);
            let probability_len = cache_probs.len();
            ensure!(
                probability_len <= self.states[state_index].probs.len(),
                "diarization cache probability extent"
            );
            self.states[state_index].probs[..probability_len].copy_from_slice(&cache_probs);
        }
        copy_rows(
            &self.stream,
            &self.workspace.embeds,
            fifo_begin..fifo_end,
            hidden,
            &mut self.states[state_index].fifo,
        )?;
        self.states[state_index].fifo_len = fifo_end - fifo_begin;
        self.states[state_index].initialized = true;
        Ok(result)
    }

    pub fn configure(&mut self, state: usize, config: ChunkConfig) -> Result<()> {
        ensure!(state < 2, "diarization state index");
        let hidden = self.spec.hidden as usize;
        ensure!(
            (config.fifo as usize) * hidden <= self.states[state].fifo.len(),
            "diarization FIFO capacity"
        );
        self.stream.memset_zeros(&mut self.states[state].cache)?;
        self.stream.memset_zeros(&mut self.states[state].fifo)?;
        self.states[state].probs.fill(0.0);
        self.states[state].cache_len = 0;
        self.states[state].fifo_len = 0;
        self.states[state].fifo_capacity = config.fifo as usize;
        self.states[state].update_period = config.update as usize;
        self.states[state].compressed = false;
        self.states[state].initialized = true;
        Ok(())
    }

    pub fn call_counts(&self) -> (u64, u64) {
        (self.calls[0], self.calls[1])
    }

    pub fn reset_calls(&mut self) {
        self.calls = [0; 2];
    }

    pub fn state_counters(&self, state: usize) -> (usize, usize, bool) {
        let state = &self.states[state];
        (state.cache_len, state.fifo_len, state.compressed)
    }

    pub fn snapshot(&self, state: usize) -> Result<SpeakerSnapshot> {
        ensure!(state < 2, "diarization state index");
        let state = &self.states[state];
        Ok(SpeakerSnapshot {
            cache: self.stream.clone_dtoh(&state.cache)?,
            fifo: self.stream.clone_dtoh(&state.fifo)?,
            probs: state.probs.clone(),
            cache_len: state.cache_len,
            fifo_len: state.fifo_len,
            fifo_capacity: state.fifo_capacity,
            update_period: state.update_period,
            compressed: state.compressed,
            initialized: state.initialized,
        })
    }

    pub fn restore(&mut self, state: usize, snapshot: &SpeakerSnapshot) -> Result<()> {
        ensure!(state < 2, "diarization state index");
        self.stream.memset_zeros(&mut self.states[state].cache)?;
        self.stream.memset_zeros(&mut self.states[state].fifo)?;
        self.stream
            .memcpy_htod(&snapshot.cache, &mut self.states[state].cache)?;
        self.stream
            .memcpy_htod(&snapshot.fifo, &mut self.states[state].fifo)?;
        let count = snapshot.probs.len().min(self.states[state].probs.len());
        self.states[state].probs.fill(0.0);
        self.states[state].probs[..count].copy_from_slice(&snapshot.probs[..count]);
        self.states[state].cache_len = snapshot.cache_len;
        self.states[state].fifo_len = snapshot.fifo_len;
        self.states[state].fifo_capacity = snapshot.fifo_capacity;
        self.states[state].update_period = snapshot.update_period;
        self.states[state].compressed = snapshot.compressed;
        self.states[state].initialized = snapshot.initialized;
        Ok(())
    }

    pub fn update_cache(
        &mut self,
        state: usize,
        config: ChunkConfig,
        input_embeds: &[f32],
        logits: &[f32],
        mask: &[bool],
        num_chunk_frames: usize,
    ) -> Result<Option<CacheUpdate>> {
        ensure!(state < 2, "diarization state index");
        let hidden = self.spec.hidden as usize;
        let speakers = self.spec.speakers as usize;
        let factor = self.spec.factor as usize;
        let rows = input_embeds.len() / hidden;
        ensure!(
            input_embeds.len().is_multiple_of(hidden)
                && rows <= self.max_rows as usize
                && mask.len() == rows
                && logits.len() == rows * factor * speakers
                && num_chunk_frames <= rows,
            "diarization cache fixture extent"
        );
        self.states[state].fifo_capacity = config.fifo as usize;
        self.states[state].update_period = config.update as usize;
        self.stream.memcpy_htod(
            input_embeds,
            &mut self.workspace.embeds.slice_mut(..rows * hidden),
        )?;
        self.stream.memcpy_htod(
            logits,
            &mut self.workspace.logits.slice_mut(..rows * factor * speakers),
        )?;
        self.update_state(state, rows as u32, num_chunk_frames as u32, mask)
    }

    pub fn offline(
        &mut self,
        features: &[f32],
        mask: &[bool],
        state: usize,
    ) -> Result<(Vec<f32>, Vec<CacheUpdate>)> {
        ensure!(state < 2, "diarization state index");
        let config = self.spec.offline;
        self.configure(state, config)?;
        let mel_bins = self.spec.mel.mel_bins as usize;
        let factor = self.spec.factor as usize;
        let speakers = self.spec.speakers as usize;
        let hidden = self.spec.hidden as usize;
        let feature_frames = features.len() / mel_bins;
        ensure!(
            features.len().is_multiple_of(mel_bins) && mask.len() == feature_frames,
            "diarization offline features"
        );
        require_prefix_mask(mask)?;
        let num_embeds = feature_frames.div_ceil(factor);
        self.grow_input_capacity(num_embeds)?;
        let full_features = stack_features(features, mel_bins, factor)?;
        self.embed_all_features(&full_features, num_embeds as u32)?;
        let mut logits = Vec::with_capacity(feature_frames * speakers);
        let mut updates = Vec::new();
        let mut start = 0usize;
        while start < num_embeds {
            let chunk = (config.frames as usize).min(num_embeds - start);
            let end = start + chunk;
            let right = (config.right as usize).min(num_embeds - end);
            let chunk_rows = chunk + right;
            let (cache_len, fifo_len) = {
                let state = &self.states[state];
                (state.cache_len, state.fifo_len)
            };
            let cached = cache_len + fifo_len;
            let rows = cached + chunk_rows;
            ensure!(rows <= self.max_rows as usize, "diarization offline window");
            if cache_len > 0 {
                self.stream.memcpy_dtod(
                    &self.states[state].cache.slice(..cache_len * hidden),
                    &mut self.workspace.embeds.slice_mut(..cache_len * hidden),
                )?;
            }
            if fifo_len > 0 {
                self.stream.memcpy_dtod(
                    &self.states[state].fifo.slice(..fifo_len * hidden),
                    &mut self
                        .workspace
                        .embeds
                        .slice_mut(cache_len * hidden..cached * hidden),
                )?;
            }
            self.stream.memcpy_dtod(
                &self
                    .workspace
                    .input_embeds
                    .slice(start * hidden..(start + chunk_rows) * hidden),
                &mut self
                    .workspace
                    .embeds
                    .slice_mut(cached * hidden..(cached + chunk_rows) * hidden),
            )?;
            let chunk_mask = step_mask(mask, start * factor, chunk_rows, cached, factor);
            let valid = chunk_mask.iter().filter(|flag| **flag).count() as u32;
            let begin = cached * factor;
            let count = (chunk * factor).min(feature_frames - start * factor);
            let (step_logits, update) = self.run_embeddings(
                rows as u32,
                valid,
                &chunk_mask,
                begin..begin + count,
                Some((state, chunk as u32)),
            )?;
            logits.extend(step_logits);
            if let Some(update) = update {
                updates.push(update);
            }
            start = end;
        }
        Ok((logits, updates))
    }

    pub fn stream_step(
        &mut self,
        features: &[f32],
        mask: &[bool],
        config: ChunkConfig,
        last: bool,
        state: usize,
    ) -> Result<(Vec<f32>, Option<CacheUpdate>)> {
        ensure!(state < 2, "diarization state index");
        let mel_bins = self.spec.mel.mel_bins as usize;
        let factor = self.spec.factor as usize;
        let hidden = self.spec.hidden as usize;
        let feature_frames = features.len() / mel_bins;
        ensure!(
            features.len().is_multiple_of(mel_bins) && mask.len() == feature_frames,
            "diarization streaming features"
        );
        require_prefix_mask(mask)?;
        let num_embeds = feature_frames.div_ceil(factor);
        let lookahead = if last { 0 } else { config.right as usize };
        ensure!(num_embeds > lookahead, "diarization streaming lookahead");
        let chunk = num_embeds - lookahead;
        let (cache_len, fifo_len) = {
            let state = &self.states[state];
            (state.cache_len, state.fifo_len)
        };
        let cached = cache_len + fifo_len;
        let rows = cached + num_embeds;
        ensure!(
            rows <= self.max_rows as usize,
            "diarization streaming window"
        );
        if cache_len > 0 {
            self.stream.memcpy_dtod(
                &self.states[state].cache.slice(..cache_len * hidden),
                &mut self.workspace.embeds.slice_mut(..cache_len * hidden),
            )?;
        }
        if fifo_len > 0 {
            self.stream.memcpy_dtod(
                &self.states[state].fifo.slice(..fifo_len * hidden),
                &mut self
                    .workspace
                    .embeds
                    .slice_mut(cache_len * hidden..cached * hidden),
            )?;
        }
        let chunk_features = stack_features(features, mel_bins, factor)?;
        let chunk_mask = step_mask(mask, 0, num_embeds, cached, factor);
        self.embed_features(&chunk_features, num_embeds as u32, cached * hidden)?;
        let valid = chunk_mask.iter().filter(|flag| **flag).count() as u32;
        let begin = cached * factor;
        let count = (chunk * factor).min(feature_frames);
        self.run_embeddings(
            rows as u32,
            valid,
            &chunk_mask,
            begin..begin + count,
            Some((state, chunk as u32)),
        )
    }

    /// Includes the zero-padded final stack's subpixel rows.
    pub fn frame_logits(&mut self, features: &[f32], valid_frames: usize) -> Result<Vec<f32>> {
        let mel = self.spec.mel.mel_bins as usize;
        ensure!(
            !features.is_empty()
                && features.len().is_multiple_of(mel)
                && features.iter().all(|x| x.is_finite()),
            "invalid diarization mel features"
        );
        let frames = features.len() / mel;
        ensure!(
            valid_frames > 0 && valid_frames <= frames,
            "invalid diarization valid frames"
        );
        let rows = u32::try_from(frames.div_ceil(self.spec.factor as usize))
            .context("diarization rows overflow")?;
        ensure!(
            rows <= self.max_rows,
            "diarization window {rows} exceeds {}",
            self.max_rows
        );
        let padded = stack_features(features, mel, self.spec.factor as usize)?;
        self.embed_features(padded.as_ref(), rows, 0)?;
        let valid = u32::try_from(valid_frames.div_ceil(self.spec.factor as usize))?;
        let mask = vec![true; rows as usize];
        let (logits, _) = self.run_embeddings(
            rows,
            valid,
            &mask,
            0..rows as usize * self.spec.factor as usize,
            None,
        )?;
        Ok(logits)
    }

    pub fn attention_workspace_bytes(&self) -> usize {
        self.attention.workspace_bytes()
    }

    pub fn audio_features(
        &self,
        waveform: &[f32],
        centered: bool,
        last: bool,
    ) -> Result<LogMelBatch> {
        self.frontend.extract(&[waveform], false, centered, last)
    }
}
