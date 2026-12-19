use super::*;

pub(in crate::backend::gpu) fn bucketed_prefill_rows(
    rows: u32,
    workspace_rows: u32,
) -> Result<u32> {
    ensure!(
        rows > 0 && rows <= workspace_rows,
        "prefill rows {rows} outside workspace {workspace_rows}"
    );
    if rows <= 16 {
        return Ok(rows);
    }
    Ok(rows.next_power_of_two().min(workspace_rows))
}

impl Engine {
    pub fn embed(
        &mut self,
        input: &crate::media::vision_input::MultimodalInput<'_>,
        mask: &[bool],
        trace: Option<&mut Trace>,
    ) -> Result<Vec<f32>> {
        let ids = input.input_ids;
        ensure!(
            ids.len() == mask.len(),
            "embedding mask length differs from input"
        );
        ensure!(
            mask.iter().any(|&valid| valid),
            "embedding mask has no valid tokens"
        );
        let valid = mask.iter().position(|&valid| !valid).unwrap_or(mask.len());
        ensure!(
            mask[valid..].iter().all(|&valid| !valid),
            "embedding requires right-padded inputs"
        );
        ensure!(
            !self.poisoned && self.position == 0 && self.images.is_none(),
            "embedding requires a healthy, reset sequence"
        );
        ensure!(
            input.modality_ids.len() == ids.len(),
            "embedding modality length differs from input"
        );
        let ids = &ids[..valid];
        let mask = &mask[..valid];
        let packed = crate::media::vision_input::MultimodalInput {
            input_ids: ids,
            modality_ids: &input.modality_ids[..valid],
            pixel_values: input.pixel_values,
            grids: input.grids,
            audio: input.audio,
        };
        let media = !packed.pixel_values.is_empty()
            || !packed.grids.is_empty()
            || !packed.audio.is_empty()
            || packed.modality_ids.iter().any(|&modality| modality != 0);
        ensure!(
            ids.len() <= self.chunk,
            "bidirectional embedding input exceeds the whole-input prefill workspace"
        );
        self.device.stream.memcpy_htod(
            mask,
            self.work
                .embedding_mask
                .as_mut()
                .context("embedding mask missing")?,
        )?;
        self.device.stream.memset_zeros(
            self.work
                .embedding
                .as_mut()
                .context("embedding output missing")?,
        )?;
        if media {
            self.prefill_multimodal(&packed, trace)?;
        } else {
            self.prefill_inner(ids, trace, ids.len())?;
        }
        let output = self.device.stream.clone_dtoh(
            self.work
                .embedding
                .as_ref()
                .context("embedding output missing")?,
        )?;
        #[cfg(test)]
        let encoder_calls = self.gemma_encoder_calls()?;
        self.reset()?;
        #[cfg(test)]
        {
            let q = self.qwen.as_mut().context("Gemma runtime missing")?;
            q.vision_encode_calls = encoder_calls.0;
            q.audio_encode_calls = encoder_calls.1;
        }
        Ok(output)
    }

    pub fn prefill(&mut self, ids: &[u32], trace: Option<&mut Trace>) -> Result<u32> {
        ensure!(
            self.model_spec.architecture != crate::model_spec::Architecture::EmbeddingGemma2,
            "EmbeddingGemma-2 requires the embedding entry point"
        );
        self.prefill_inner(ids, trace, ids.len())
    }

    pub fn prefill_tail(&mut self, ids: &[u32], trace: &mut Trace, keep: usize) -> Result<u32> {
        ensure!(
            keep > 0 && keep <= ids.len(),
            "invalid hidden trace tail length {keep}"
        );
        self.prefill_inner(ids, Some(trace), keep)
    }

    pub(in crate::backend::gpu::engine) fn prefill_inner(
        &mut self,
        ids: &[u32],
        mut trace: Option<&mut Trace>,
        keep: usize,
    ) -> Result<u32> {
        if self.recurrent.is_some() {
            return self.prefill_recurrent(ids, ids.len(), trace, keep);
        }
        if let Some(token) = self.diffusion_prefill(ids, trace.as_deref_mut(), keep)? {
            return Ok(token);
        }
        self.prefill_chunks(ids, trace, keep, |_, _| Ok(()))
    }

    pub(in crate::backend::gpu::engine) fn prefill_chunks(
        &mut self,
        ids: &[u32],
        mut trace: Option<&mut Trace>,
        keep: usize,
        mut after_chunk: impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<u32> {
        self.closure.assert_ready()?;
        ensure!(
            !self.poisoned,
            "tree transaction failed; reset/reload is required"
        );
        ensure!(!ids.is_empty(), "empty input token ids");
        let all_layers = trace.as_ref().is_some_and(|t| t.all_layers);
        ensure!(
            !all_layers
                || (self.qwen.is_some()
                    && self.position == 0
                    && ids.len() <= self.chunk
                    && keep == ids.len()),
            "all-layer trace requires one complete Qwen prefill from position zero"
        );
        ensure!(
            self.position + ids.len() <= self.capacity,
            "prefill exceeds KV capacity"
        );
        ensure!(
            ids.iter().all(|&x| (x as usize) < self.config.vocab_size),
            "input token id outside vocabulary"
        );
        if self.model_spec.moe.is_some()
            && !matches!(
                self.model_spec.architecture,
                crate::model_spec::Architecture::DeepseekV41
                    | crate::model_spec::Architecture::Glm5Next
            )
        {
            return self.prefill_moe_chunks(ids, trace, keep, &mut after_chunk);
        }
        if let Some(token) =
            self.dense_chunk_prefill(ids, trace.as_deref_mut(), keep, &mut after_chunk)?
        {
            return Ok(token);
        }
        let trace_start = self.position + ids.len() - keep;
        let end = self.position + ids.len();
        if matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::DeepseekV41
                | crate::model_spec::Architecture::Glm5Next
        ) && let Some(slots) = self.moe_slots.as_mut()
        {
            slots.accumulate_prefill();
        }
        let mut part = 0usize;
        let mut consumed = 0;
        while consumed < ids.len() {
            let rows = self.chunk.min(ids.len() - consumed);
            let count = if self.model_spec.architecture == crate::model_spec::Architecture::Gemma4
                && self.model_spec.per_layer_input.is_none()
                && let Some(images) = &self.images
            {
                images.positions.chunk_end(self.position, rows, end)? - self.position
            } else {
                rows
            };
            let chunk = &ids[consumed..consumed + count];
            self.prepare_deepseek_engram(chunk, None)?;
            let skip = trace_start.saturating_sub(self.position).min(chunk.len());
            let selected = trace.is_some() && skip < chunk.len();
            self.prepare_prefill_rows(chunk.len())?;
            if self.qwen.is_some() {
                self.state.set_sequence(
                    &self.device.stream,
                    self.position as u32,
                    chunk.len() as u32,
                    self.workspace_rows as u32,
                )?;
            }
            self.device
                .stream
                .memcpy_htod(chunk, &mut self.work.ids.slice_mut(..chunk.len()))?;
            self.resident_ids_len = chunk.len();
            self.last_input_kind = Some(PrefixLastInputKind::PrefillChunk);
            self.device
                .stream
                .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
            let prefix = if all_layers {
                "layer".to_owned()
            } else {
                format!("prefill.{part}")
            };
            self.forward(
                chunk.len(),
                false,
                self.position + chunk.len() == end,
                if selected {
                    trace.as_deref_mut().map(|t| Target {
                        trace: t,
                        prefix: prefix.as_str(),
                        skip,
                    })
                } else {
                    None
                },
            )?;
            after_chunk(self, chunk)?;
            if selected {
                part += 1;
            }
            if self.spec.is_some() {
                self.inject_capture(chunk.len(), self.position, None)?;
            }
            self.committed_prefix_ids.extend_from_slice(chunk);
            self.position += chunk.len();
            consumed += count;
        }
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        if self.qwen.is_some() && self.position < self.capacity {
            self.state.set_sequence(
                &self.device.stream,
                self.position as u32,
                1,
                self.workspace_rows as u32,
            )?;
        }
        if self.model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            return Ok(0);
        }
        if matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::DeepseekV41
                | crate::model_spec::Architecture::Glm5Next
        ) && let Some(slots) = self.moe_slots.as_mut()
        {
            slots.freeze_prefill_rank()?;
        }
        let pending_next_token = self.token()?;
        self.pending_token = Some(pending_next_token);
        Ok(pending_next_token)
    }

    pub(in crate::backend::gpu::engine) fn advance(
        &mut self,
        graph: bool,
        trace: Option<(&mut Trace, &str)>,
    ) -> Result<()> {
        self.check_draft_decode_graph(graph)?;

        self.closure.assert_ready()?;
        ensure!(
            !self.poisoned,
            "tree transaction failed; reset/reload is required"
        );
        ensure!(self.position < self.capacity, "decode exceeds KV capacity");
        ensure!(
            !graph || trace.is_none(),
            "graph tracing is unsupported; use eager tracing"
        );
        let committed_token = if self.model_spec.architecture
            == crate::model_spec::Architecture::Llama
            && self.spec.is_none()
            && self.deepseek_engram.is_none()
        {
            None
        } else {
            let token = match self.pending_token {
                Some(token) => token,
                None => self.token()?,
            };
            self.prepare_deepseek_engram(&[token], None)?;
            Some(token)
        };
        if graph {
            {
                let result =
                    if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
                        self.run_glm_graph()
                    } else if self.deepseek_mixer.is_some() {
                        self.run_deepseek_graph()
                    } else if self.moe.is_some() {
                        self.run_moe_graph(1)
                    } else if let Some(graph) = &self.graph {
                        graph.launch()
                    } else if self.dense_streaming() {
                        self.run_dense_graph()
                    } else {
                        anyhow::bail!("decode graph is not captured");
                    };
                if let Err(error) = result {
                    self.poisoned = true;
                    return Err(error);
                }
                self.logits_cache.mark_valid();
            }
        } else {
            self.run_decode_step(trace.map(|(trace, prefix)| Target {
                trace,
                prefix,
                skip: 0,
            }))?;
        }
        if let Some(token) = committed_token {
            self.committed_prefix_ids.push(token);
        }
        self.pending_token = None;
        self.last_input_kind = Some(PrefixLastInputKind::DecodeToken);
        self.position += 1;
        Ok(())
    }

    pub fn decode(&mut self, graph: bool, trace: Option<(&mut Trace, &str)>) -> Result<u32> {
        if let Some(token) = self.diffusion_decode(graph, trace.is_some())? {
            return Ok(token);
        }
        self.advance(graph, trace)?;
        let pending_next_token = self.token()?;
        self.pending_token = Some(pending_next_token);
        Ok(pending_next_token)
    }

    pub fn step(&mut self, graph: bool) -> Result<()> {
        self.advance(graph, None)
    }

    /// cfg(test) control: the in-memory conv-weight mutant of the gate
    /// module (no file is written).
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn control_readback(&self, layer: usize, needle: &str) -> Result<(usize, f32)> {
        let qwen = self.qwen.as_ref().context("qwen runtime missing")?;
        qwen.plant_readback(&self.device.stream, layer, needle)
    }

    /// cfg(test) decode gates: the GDN recurrent state and conv history
    /// of the layer under test after the decode steps.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn decode_gdn_state(&self, layer: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let index = self.model_spec.layers[layer].state_index as usize;
        let state = &self.state.gdn[index];
        let s = self.device.stream.clone_dtoh(&state.s)?;
        let history = self.device.stream.clone_dtoh(&state.history)?;
        Ok((s, history))
    }

    #[cfg(feature = "rocm")]
    pub fn mtp_graph_mode(&self) -> bool {
        false
    }

    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    pub(crate) fn generation_request(&mut self, _: usize, _: bool, _: bool) -> Result<()> {
        Ok(())
    }

    pub fn record(&self, event: &Event) -> Result<()> {
        event
            .0
            .record(&self.device.stream)
            .context("record engine event")
    }

    pub fn synchronize(&self) -> Result<()> {
        self.device
            .stream
            .synchronize()
            .context("synchronize engine stream")
    }

    pub fn sample_buffer(&self, count: usize) -> Result<Logits> {
        Ok(Logits(
            self.device
                .stream
                .alloc_zeros(count * self.config.vocab_size)?,
        ))
    }

    pub fn copy_logits(&self, dst: &mut Logits, step: usize) -> Result<()> {
        if let Some(ready) = self.diffusion_logits_ready() {
            ready?;
        } else {
            self.logits_cache.read()?;
        }
        let width = self.config.vocab_size;
        ensure!(
            (step + 1)
                .checked_mul(width)
                .is_some_and(|n| n <= dst.0.len()),
            "logit sample destination size mismatch"
        );
        let source = self.logit_view(width)?;
        self.device.stream.memcpy_dtod(
            &source,
            &mut dst.0.slice_mut(step * width..(step + 1) * width),
        )?;
        Ok(())
    }

    pub fn check_samples(&self, src: &Logits) -> Result<usize> {
        let values = self.device.stream.clone_dtoh(&src.0)?;
        finite_sample_words(&values, self.device.info.arch.fp16_stored_half())
    }

    #[cfg(feature = "cuda")]
    pub fn profiler_start(&self) -> Result<()> {
        Ok(cudarc::driver::profiler_start()?)
    }

    #[cfg(feature = "cuda")]
    pub fn profiler_stop(&self) -> Result<()> {
        Ok(cudarc::driver::profiler_stop()?)
    }

    pub fn check_logits(&self) -> Result<()> {
        let values = self.decode_logits()?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite model logits"
        );
        Ok(())
    }

    pub fn trace_layer(&mut self, layer: usize) -> Result<()> {
        ensure!(
            layer < self.config.num_hidden_layers,
            "trace layer {layer} is outside model"
        );
        self.trace_layer = layer;
        Ok(())
    }

    pub fn decode_linear(&self) -> &'static str {
        if self.recurrent.is_some() {
            return "BF16 skinny decode, FP32 accumulation; fixed BF16 Lt prefill";
        }
        if self.qwen.is_some() {
            if self.model_spec.linear_format == crate::model_spec::LinearFormat::NvFp4 {
                return "nvfp4-storage-gemv/fp32-accum; fixed-bf16-lt";
            }
            return "fp8-storage-gemv/fp32-accum; fixed-bf16-lt";
        }
        self.blas.decode_impl()
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// Device bytes in use right now (device reading, telemetry only); the runner reads it while the prefill allocation is live.
    pub fn live_device_bytes(&self) -> Result<u64> {
        let (free, total) = self.device.ctx.mem_get_info()?;
        Ok(u64::try_from(total - free)?)
    }

    pub fn attention_chunk(&self) -> Option<usize> {
        self.decode.as_ref().map(Attention::chunk)
    }

    pub fn attention_plan(&self) -> Option<crate::backend::setup::AttentionPlan> {
        self.decode.as_ref().map(Attention::plan)
    }
}
