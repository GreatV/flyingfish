//! Engine MoE prefill chunk and wave dispatch.
use super::*;

impl Engine {
    pub(in crate::backend::gpu::engine) fn check_moe_reset(&self) -> Result<()> {
        if let Some(prefill) = &self.moe_prefill {
            ensure!(
                !prefill.failed && prefill.span.is_none(),
                "MoE prefill failed={} borrowed_rows={:?}; reload is required",
                prefill.failed,
                prefill.span.as_ref().map(|span| span.layout.rows)
            );
        }
        Ok(())
    }
    pub(in crate::backend::gpu::engine) fn prefill_moe_chunks(
        &mut self,
        ids: &[u32],
        mut trace: Option<&mut Trace>,
        keep: usize,
        after_chunk: &mut impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<u32> {
        ensure!(
            self.spec.is_none() || self.hidden_capture.is_some(),
            "MoE draft prefill requires the bound target capture"
        );
        ensure!(
            self.moe_prefill.is_some() && self.moe_slots.is_some() && self.moe.is_some(),
            "MoE prefill binding missing: executor={} slots={} CPU_pool={}",
            self.moe_prefill.is_some(),
            self.moe_slots.is_some(),
            self.moe.is_some()
        );
        if let Some(trace) = trace.as_deref_mut() {
            trace.set_device(&self.device.info.name)?;
        }
        let mut prefill = self
            .moe_prefill
            .take()
            .context("MoE layer-major prefill executor is not bound")?;
        let mut slots = self
            .moe_slots
            .take()
            .context("MoE prefill slot arena is not bound")?;
        let mut decode = self
            .moe
            .take()
            .context("MoE CPU worker pool is not bound")?;
        let mut waves = std::mem::take(&mut prefill.waves);
        let result = self.run_moe_prefill(
            &mut prefill,
            &mut slots,
            &mut decode,
            (ids, &mut waves),
            (trace, keep),
            after_chunk,
        );
        prefill.waves = waves;
        if result.is_err() {
            prefill.failed = true;
        }
        self.moe_prefill = Some(prefill);
        self.moe_slots = Some(slots);
        self.moe = Some(decode);
        if result.is_err() {
            self.poisoned = true;
        }
        let token = result?;
        self.refresh_verify_schedule()?;
        Ok(token)
    }

    pub(super) fn moe_wave(
        &mut self,
        position: usize,
        rows: usize,
    ) -> Result<crate::backend::Step<'static>> {
        self.position = position;
        self.prepare_prefill_rows(rows)?;
        self.state.set_sequence(
            &self.device.stream,
            u32::try_from(position)?,
            u32::try_from(rows)?,
            u32::try_from(self.workspace_rows)?,
        )?;
        self.device
            .stream
            .memcpy_htod(&[i32::try_from(position)?], &mut self.work.position)?;
        Ok(crate::backend::Step {
            rows,
            input: crate::backend::Input::Ids,
            head: Head::None,
            mask: crate::backend::Mask::Causal,
        })
    }

    fn run_moe_prefill(
        &mut self,
        prefill: &mut Prefill,
        slots: &mut Slots,
        decode: &mut Decode,
        input: (&[u32], &mut [Wave]),
        tracing: (Option<&mut Trace>, usize),
        after_chunk: &mut impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<u32> {
        use crate::backend::Operator as O;
        let flint = self.model_spec.architecture == crate::model_spec::Architecture::Flint;
        let (ids, waves) = input;
        let (mut trace, keep) = tracing;
        let start = self.position;
        let end = start + ids.len();
        let trace_start = end.saturating_sub(keep);
        let all_layers = trace.as_ref().is_some_and(|trace| trace.all_layers);
        ensure!(
            self.chunk == prefill.mixer_rows && self.workspace_rows == prefill.workspace_rows,
            "prefill mixer/workspace={}/{} differ from bound engine rows={}/{}",
            prefill.mixer_rows,
            prefill.workspace_rows,
            self.chunk,
            self.workspace_rows
        );
        prefill.begin(&self.device, slots, u32::try_from(ids.len())?)?;
        let mut part = 0usize;
        for (span_index, admitted) in ids.chunks(prefill.capacity.span_rows as usize).enumerate() {
            if span_index > 0 {
                prefill.gpu.read_ahead.finish(slots)?;
            }
            let span_start = start + span_index * prefill.capacity.span_rows as usize;
            let wave_count = admitted.len().div_ceil(self.chunk);
            ensure!(
                wave_count <= waves.len(),
                "prefill wave_count={wave_count} exceed setup bound={}",
                waves.len()
            );
            let waves = &mut waves[..wave_count];
            for (base, rows, skip, selected, prefix) in waves.iter_mut() {
                *rows = self.chunk.min(admitted.len() - *base);
                *skip = trace_start.saturating_sub(span_start + *base).min(*rows);
                *selected = trace.is_some() && *skip < *rows;
                prefix.clear();
                if *selected {
                    if all_layers {
                        prefix.push_str("layer");
                    } else {
                        write!(prefix, "prefill.{part}")?;
                    }
                    part += 1;
                }
            }
            let any_selected = waves.iter().any(|wave| wave.3);
            let embed_batch = crate::backend::gpu::ops::common::begin_fp16_batch(
                self.device.info.arch.fp16_stored_half(),
                &self.device.stream,
            )?;
            for (base, rows, skip, selected, prefix) in waves.iter() {
                let step = self.moe_wave(span_start + base, *rows)?;
                self.device.stream.memcpy_htod(
                    &admitted[*base..base + rows],
                    &mut self.work.ids.slice_mut(..*rows),
                )?;
                let mut target = if *selected {
                    trace.as_deref_mut().map(|trace| Target {
                        trace,
                        prefix,
                        skip: *skip,
                    })
                } else {
                    None
                };
                self.run_operator(O::Embed, 0, step, &mut target)?;
                let span = prefill
                    .span
                    .as_ref()
                    .context("embedded prefill has no borrowed span")?;
                device_copy(
                    &self.device.stream,
                    crate::backend::gpu::engine::models::qwen::matrix(
                        &self.work.x,
                        &self.device.stream,
                        0,
                        *rows,
                        self.model_spec.hidden as usize,
                    )?,
                    span.hidden(&span.layout.residual, *base as u32, *rows as u32)?,
                )?;
            }
            embed_batch.finish()?;
            for layer in 0..self.model_spec.layers.len() {
                let selected_layer = trace_layer_selected(all_layers, layer, self.trace_layer);
                let mixer_batch = crate::backend::gpu::ops::common::begin_fp16_batch(
                    self.device.info.arch.fp16_stored_half(),
                    &self.device.stream,
                )?;
                for (base, rows, skip, selected, prefix) in waves.iter() {
                    let step = self.moe_wave(span_start + base, *rows)?;
                    self.select_qwen_positions()?;
                    let span = prefill
                        .span
                        .as_ref()
                        .context("prefill mixer has no borrowed span")?;
                    device_copy(
                        &self.device.stream,
                        span.hidden(&span.layout.residual, *base as u32, *rows as u32)?,
                        crate::backend::gpu::engine::models::qwen::matrix(
                            &self.work.x,
                            &self.device.stream,
                            0,
                            *rows,
                            self.model_spec.hidden as usize,
                        )?,
                    )?;
                    if flint && layer > 0 {
                        device_copy(
                            &self.device.stream,
                            span.hidden(&span.layout.normalized, *base as u32, *rows as u32)?,
                            crate::backend::gpu::engine::models::qwen::matrix(
                                &self.work.n,
                                &self.device.stream,
                                0,
                                *rows,
                                self.model_spec.hidden as usize,
                            )?,
                        )?;
                    }
                    let mut target = if *selected && selected_layer {
                        trace.as_deref_mut().map(|trace| Target {
                            trace,
                            prefix,
                            skip: *skip,
                        })
                    } else {
                        None
                    };
                    if flint && layer > 0 {
                        let all = target
                            .as_ref()
                            .is_some_and(|target| target.trace.all_layers);
                        let name = if all {
                            format!("{layer}.debug.norm1")
                        } else {
                            "debug.norm1".to_owned()
                        };
                        trace_value(
                            &mut target,
                            &self.device.stream,
                            &name,
                            &self.work.n,
                            *rows,
                            self.model_spec.hidden as usize,
                        )?;
                    }
                    self.qwen_layer_begin(layer, step)?;
                    if !(flint && layer > 0) {
                        self.run_operator(O::Norm, layer, step, &mut target)?;
                    }
                    self.qwen_mixer(layer, step, &mut target)?;
                    self.run_operator(O::PostNorm, layer, step, &mut target)?;
                    device_copy(
                        &self.device.stream,
                        crate::backend::gpu::engine::models::qwen::matrix(
                            &self.work.x,
                            &self.device.stream,
                            0,
                            *rows,
                            self.model_spec.hidden as usize,
                        )?,
                        span.hidden(&span.layout.residual, *base as u32, *rows as u32)?,
                    )?;
                    device_copy(
                        &self.device.stream,
                        crate::backend::gpu::engine::models::qwen::matrix(
                            &self.work.n,
                            &self.device.stream,
                            0,
                            *rows,
                            self.model_spec.hidden as usize,
                        )?,
                        span.hidden(&span.layout.normalized, *base as u32, *rows as u32)?,
                    )?;
                }
                mixer_batch.finish()?;
                let dense = self.model_spec.layers[layer].ffn == crate::model_spec::FfnKind::Dense;
                let ffn = if dense {
                    None
                } else {
                    let ffn = self.moe_ffn_binding(layer)?;
                    let slot_layer = u32::try_from(self.moe_slot_layer(layer)?)?;
                    prefill.ffn(
                        &self.device,
                        slots,
                        decode,
                        slot_layer,
                        admitted.len() as u32,
                        ffn.clone(),
                    )?;
                    Some((slot_layer, ffn))
                };
                let hidden = self.model_spec.hidden as usize;
                let mut ffn_trace = if any_selected && selected_layer {
                    Vec::with_capacity(admitted.len() * hidden)
                } else {
                    Vec::new()
                };
                let mut residual_trace = if any_selected {
                    Vec::with_capacity(admitted.len() * hidden)
                } else {
                    Vec::new()
                };
                let fused_layer = ffn.is_some() && !flint && !any_selected;
                let step_rows = finish_wave_rows(
                    prefill.geometry,
                    &prefill.capacity,
                    prefill.routed_wave_rows,
                    ffn.is_some(),
                    flint,
                    any_selected,
                );
                for base in (0..admitted.len()).step_by(step_rows) {
                    let rows = step_rows.min(admitted.len() - base);
                    let (selected, prefix, step) = if !fused_layer {
                        let (wave_base, _, mixer_skip, mixer_selected, prefix) = waves
                            .iter()
                            .find(|wave| base >= wave.0 && base < wave.0 + wave.1)
                            .context("prefill residual trace wave is missing")?;
                        let skip = mixer_skip.saturating_sub(base - wave_base).min(rows);
                        let selected = *mixer_selected && skip < rows;
                        let step = Some(self.moe_wave(span_start + base, rows)?);
                        (selected, Some(prefix), step)
                    } else {
                        (false, None, None)
                    };
                    // The fused finish replaces the shared scale launch, the
                    // residual launch and the three finish-wave copies with
                    // one in-place launch on the residual; the traced FFN
                    // output keeps the unfused path.
                    let fused = ffn.is_some() && !flint && !(any_selected && selected_layer);
                    match &ffn {
                        Some((slot_layer, ffn)) => {
                            if fused {
                                let residual = {
                                    let span = prefill
                                        .span
                                        .as_ref()
                                        .context("prefill fused finish has no borrowed span")?;
                                    span.hidden(&span.layout.residual, base as u32, rows as u32)?
                                };
                                prefill.finish_wave_residual(
                                    &self.device,
                                    decode,
                                    ffn.clone(),
                                    (*slot_layer, base as u32, rows as u32),
                                    residual,
                                )?;
                            } else {
                                prefill.finish_wave(
                                    &self.device,
                                    decode,
                                    ffn.clone(),
                                    (*slot_layer, base as u32, rows as u32),
                                    crate::backend::gpu::engine::models::qwen::matrix(
                                        &self.work.out,
                                        &self.device.stream,
                                        0,
                                        rows,
                                        hidden,
                                    )?,
                                )?;
                            }
                        }
                        None => {
                            let step = step.context("prefill dense FFN step missing")?;
                            let span = prefill
                                .span
                                .as_ref()
                                .context("prefill dense FFN has no borrowed span")?;
                            device_copy(
                                &self.device.stream,
                                span.hidden(&span.layout.normalized, base as u32, rows as u32)?,
                                crate::backend::gpu::engine::models::qwen::matrix(
                                    &self.work.n,
                                    &self.device.stream,
                                    0,
                                    rows,
                                    hidden,
                                )?,
                            )?;
                            let batch = crate::backend::gpu::ops::common::begin_fp16_batch(
                                self.device.info.arch.fp16_stored_half(),
                                &self.device.stream,
                            )?;
                            self.run_ffn(layer, step, &mut None)?;
                            batch.finish()?;
                        }
                    }
                    if any_selected && selected_layer {
                        ffn_trace.extend(
                            self.device
                                .stream
                                .clone_dtoh(&self.work.out.slice(..rows * hidden))?,
                        );
                    }
                    let span = prefill
                        .span
                        .as_ref()
                        .context("prefill residual join has no borrowed span")?;
                    if !fused {
                        device_copy(
                            &self.device.stream,
                            span.hidden(&span.layout.residual, base as u32, rows as u32)?,
                            crate::backend::gpu::engine::models::qwen::matrix(
                                &self.work.x,
                                &self.device.stream,
                                0,
                                rows,
                                hidden,
                            )?,
                        )?;
                        device_copy(
                            &self.device.stream,
                            crate::backend::gpu::engine::models::qwen::matrix(
                                &self.work.out,
                                &self.device.stream,
                                0,
                                rows,
                                hidden,
                            )?,
                            span.hidden(&span.layout.normalized, base as u32, rows as u32)?,
                        )?;
                        if flint {
                            let step = step.context("prefill flint NextNorm step missing")?;
                            let batch = crate::backend::gpu::ops::common::begin_fp16_batch(
                                self.device.info.arch.fp16_stored_half(),
                                &self.device.stream,
                            )?;
                            self.run_operator(O::NextNorm, layer, step, &mut None)?;
                            batch.finish()?;
                        } else {
                            crate::backend::gpu::ops::common::run_fp16_fault(
                                self.ops.norm_fault(),
                                &self.device.stream,
                                || unsafe {
                                    // SAFETY: the two owned dense row windows cover rows*hidden values on this stream.
                                    self.device
                                        .stream
                                        .launch_builder(&self.ops.residual)
                                        .arg(&mut self.work.x)
                                        .arg(&self.work.out)
                                        .arg(&(i32::try_from(rows * hidden)?))
                                        .launch(crate::backend::gpu::ops::common::flat(
                                            rows * hidden,
                                        ))?;
                                    Ok(())
                                },
                            )?;
                        }
                    }
                    if let Some(capture) = &mut self.hidden_capture
                        && let Some(slot) = capture.layer_slots[layer]
                    {
                        let rect = crate::backend::gpu::copy::Rect {
                            rows,
                            width: hidden,
                            src_pitch: hidden,
                            src_col: 0,
                            dst_pitch: capture.width,
                            dst_col: slot as usize * hidden,
                        };
                        if fused {
                            crate::backend::gpu::copy::columns_from(
                                &self.device.stream,
                                span.hidden(&span.layout.residual, base as u32, rows as u32)?
                                    .ptr,
                                &mut capture.values.slice_mut(base * capture.width..),
                                rect,
                            )?;
                        } else {
                            crate::backend::gpu::copy::columns(
                                &self.device.stream,
                                &self.work.x,
                                &mut capture.values.slice_mut(base * capture.width..),
                                rect,
                            )?;
                        }
                    }
                    if !fused {
                        device_copy(
                            &self.device.stream,
                            crate::backend::gpu::engine::models::qwen::matrix(
                                &self.work.x,
                                &self.device.stream,
                                0,
                                rows,
                                hidden,
                            )?,
                            span.hidden(&span.layout.residual, base as u32, rows as u32)?,
                        )?;
                        if flint {
                            device_copy(
                                &self.device.stream,
                                crate::backend::gpu::engine::models::qwen::matrix(
                                    &self.work.n,
                                    &self.device.stream,
                                    0,
                                    rows,
                                    hidden,
                                )?,
                                span.hidden(&span.layout.normalized, base as u32, rows as u32)?,
                            )?;
                        }
                    }
                    if any_selected {
                        if fused {
                            let mut host = vec![bf16::ZERO; rows * hidden];
                            // SAFETY: the live span covers this whole residual prefix.
                            unsafe {
                                crate::backend::gpu::copy::dtoh_async(
                                    &mut host,
                                    span.hidden(&span.layout.residual, base as u32, rows as u32)?
                                        .ptr,
                                    self.device.stream.as_ref(),
                                )?;
                            }
                            self.device.stream.synchronize()?;
                            residual_trace.extend(host);
                        } else {
                            residual_trace.extend(
                                self.device
                                    .stream
                                    .clone_dtoh(&self.work.x.slice(..rows * hidden))?,
                            );
                        }
                    }
                    if all_layers
                        && selected
                        && selected_layer
                        && let Some(prefix) = prefix
                        && let Some((slot_layer, _)) = &ffn
                        && let Some(trace) = trace.as_deref_mut()
                    {
                        let route_prefix = route_trace_prefix(true, prefix, layer, base);
                        let top_k = prefill.geometry.top_k as usize;
                        record_route_trace(
                            trace,
                            &route_prefix,
                            (base, rows, top_k),
                            (
                                prefill.gpu.host_ids.as_slice()?,
                                prefill.gpu.host_weights.as_slice()?,
                                &prefill.gpu.cpu_arithmetic,
                                if *slot_layer < prefill.capacity.gpu0_layers {
                                    prefill.plan.cpu()
                                } else {
                                    &[]
                                },
                            ),
                        )?;
                        let span = prefill
                            .span
                            .as_ref()
                            .context("prefill contribution trace has no borrowed span")?;
                        record_span_moe_trace(
                            trace,
                            &self.device.stream,
                            &route_prefix,
                            (base, rows, top_k),
                            (span, *slot_layer >= prefill.capacity.gpu0_layers),
                            decode.physical_half,
                        )?;
                    }
                }
                if any_selected && let Some(trace) = trace.as_deref_mut() {
                    if !all_layers
                        && selected_layer
                        && let Some((slot_layer, _)) = &ffn
                    {
                        let top_k = prefill.geometry.top_k as usize;
                        let host_ids = prefill.gpu.host_ids.as_slice()?;
                        let host_weights = prefill.gpu.host_weights.as_slice()?;
                        let span = prefill
                            .span
                            .as_ref()
                            .context("prefill contribution trace has no borrowed span")?;
                        let on_peer = *slot_layer >= prefill.capacity.gpu0_layers;
                        for (wave_base, wave_rows, mixer_skip, mixer_selected, prefix) in
                            waves.iter()
                        {
                            if !*mixer_selected {
                                continue;
                            }
                            let row_start = wave_base + mixer_skip;
                            let traced_rows = wave_rows - mixer_skip;
                            let route_prefix = route_trace_prefix(false, prefix, layer, row_start);
                            record_route_trace(
                                trace,
                                &route_prefix,
                                (row_start, traced_rows, top_k),
                                (
                                    host_ids,
                                    host_weights,
                                    &prefill.gpu.cpu_arithmetic,
                                    if on_peer { &[] } else { prefill.plan.cpu() },
                                ),
                            )?;
                            record_span_moe_trace(
                                trace,
                                &self.device.stream,
                                &route_prefix,
                                (row_start, traced_rows, top_k),
                                (span, on_peer),
                                decode.physical_half,
                            )?;
                        }
                    }
                    record_wave_hidden_trace(
                        trace,
                        waves,
                        (layer, self.trace_layer, all_layers),
                        hidden,
                        decode.physical_half,
                        selected_layer.then_some(ffn_trace.as_slice()),
                        &residual_trace,
                    )?;
                }
            }
            for (base, rows, skip, selected, prefix) in waves.iter() {
                let mut step = self.moe_wave(span_start + base, *rows)?;
                self.device.stream.memcpy_htod(
                    &admitted[*base..base + rows],
                    &mut self.work.ids.slice_mut(..*rows),
                )?;
                let span = prefill
                    .span
                    .as_ref()
                    .context("prefill head has no borrowed span")?;
                device_copy(
                    &self.device.stream,
                    span.hidden(&span.layout.residual, *base as u32, *rows as u32)?,
                    crate::backend::gpu::engine::models::qwen::matrix(
                        &self.work.x,
                        &self.device.stream,
                        0,
                        *rows,
                        self.model_spec.hidden as usize,
                    )?,
                )?;
                if flint {
                    device_copy(
                        &self.device.stream,
                        span.hidden(&span.layout.normalized, *base as u32, *rows as u32)?,
                        crate::backend::gpu::engine::models::qwen::matrix(
                            &self.work.n,
                            &self.device.stream,
                            0,
                            *rows,
                            self.model_spec.hidden as usize,
                        )?,
                    )?;
                }
                if span_start + base + rows == end {
                    step.head = Head::Last;
                }
                let mut target = if *selected {
                    trace.as_deref_mut().map(|trace| Target {
                        trace,
                        prefix,
                        skip: *skip,
                    })
                } else {
                    None
                };
                let head_batch = crate::backend::gpu::ops::common::begin_fp16_batch(
                    self.device.info.arch.fp16_stored_half(),
                    &self.device.stream,
                )?;
                self.run_operator(O::Head, 0, step, &mut target)?;
                head_batch.finish()?;
                self.resident_ids_len = *rows;
                self.last_input_kind = Some(PrefixLastInputKind::PrefillChunk);
                after_chunk(self, &admitted[*base..base + rows])?;
                self.committed_prefix_ids
                    .extend_from_slice(&admitted[*base..base + rows]);
            }
            if self.spec.is_some() {
                self.inject_capture(admitted.len(), span_start, None)?;
            }
        }
        prefill.end(&self.device, slots)?;
        self.position = end;
        self.device
            .stream
            .memcpy_htod(&[i32::try_from(end)?], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[i32::try_from(end + 1)?], &mut self.work.length)?;
        if end < self.capacity {
            self.state.set_sequence(
                &self.device.stream,
                u32::try_from(end)?,
                1,
                self.workspace_rows as u32,
            )?;
        }
        let token = self.token()?;
        self.logits_cache.mark_valid();
        self.pending_token = Some(token);
        Ok(token)
    }

    pub(in crate::backend::gpu::engine) fn refresh_verify_schedule(&mut self) -> Result<()> {
        let (Some(spec), Some(prefill), Some(slots)) = (
            self.spec.as_mut(),
            self.moe_prefill.as_ref(),
            self.moe_slots.as_ref(),
        ) else {
            return Ok(());
        };
        spec.verify_schedule = prefill.derive_verify_schedule(
            &spec.draft.config,
            (&self.model_spec, spec.non_expert_decode_bytes),
            &self.device,
            slots,
        )?;
        Ok(())
    }
}
