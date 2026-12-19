//! Clover and DiffusionGemma prefill, canvas forward, sampling, and decode.
use super::super::super::*;
#[cfg(test)]
use super::GemmaState;
use super::tiered::{
    NormCtx, TieredCall, canvas_window, commit_window, contribute_tiered, gelu_split,
    layer_needs_route_ids, linear, linear_stored_weight, rms,
};
use super::{Program, matrix};
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::copy::RingCopy;
use crate::backend::gpu::ops::moe::combine::MoeCombineRouted;
use crate::backend::gpu::{DevicePtr, LaunchConfig, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;
#[cfg(test)]
use std::sync::Arc;

impl Engine {
    /// Prompt prefill through the causal encoder program, then the first
    /// canvas; returns the first committed token.
    /// Gate entries: the encoder pass without a canvas, the runtime view,
    /// and the engine stream (trajectory gate plumbing).
    #[cfg(test)]
    pub(crate) fn diffusion_encoder_chunk_public(&mut self, ids: &[u32]) -> Result<()> {
        for chunk in ids.chunks(self.diffusion_canvas()?) {
            self.diffusion_encoder_chunk(chunk)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn diffusion_runtime_public(&mut self) -> (usize, &mut GemmaState) {
        let runtime = self
            .diffusion
            .as_mut()
            .context("diffusion runtime missing")
            .unwrap();
        (runtime.canvas, runtime.gemma_mut().unwrap())
    }

    #[cfg(test)]
    pub(crate) fn stream_public(&self) -> Arc<crate::backend::gpu::CudaStream> {
        self.device.stream.clone()
    }

    #[cfg(test)]
    pub(crate) fn diffusion_layer_count(&self) -> usize {
        self.model_spec.layers.len()
    }

    pub(in crate::backend::gpu::engine) fn prefill_diffusion(
        &mut self,
        ids: &[u32],
        trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<u32> {
        ensure!(trace.is_none(), "DiffusionGemma prefill trace is not bound");
        self.closure.assert_ready()?;
        ensure!(
            !self.poisoned && self.position == 0,
            "prefill requires reset"
        );
        ensure!(
            !ids.is_empty() && ids.len() + self.diffusion_canvas()? <= self.capacity,
            "prompt plus one canvas exceeds KV capacity {}",
            self.capacity
        );
        if let Some(runtime) = &self.diffusion
            && let Program::Gemma(state) = &runtime.program
        {
            let count = state.requested;
            let canvas = self.diffusion_canvas()?;
            let canvases = count.div_ceil(canvas);
            let extent = ids
                .len()
                .checked_add(
                    canvases
                        .checked_mul(canvas)
                        .context("canvas extent overflow")?,
                )
                .context("request extent overflow")?;
            ensure!(
                extent <= self.capacity,
                "prompt plus requested canvases exceeds KV capacity {} ({} prompt + {} x {} canvas)",
                self.capacity,
                ids.len(),
                canvases,
                canvas
            );
        }
        ensure!(
            ids.iter().all(|&x| x < self.model_spec.vocab),
            "input token id outside vocabulary"
        );
        let canvas = self.diffusion_canvas()?;
        if let Some(runtime) = &mut self.diffusion
            && let Program::Clover(state) = &mut runtime.program
        {
            let count = runtime
                .limit
                .context("Clover prefill requires a generation request")?;
            let extent = ids
                .len()
                .checked_add(
                    count
                        .div_ceil(32)
                        .checked_mul(32)
                        .context("Clover request canvas extent overflow")?,
                )
                .context("Clover request extent overflow")?;
            ensure!(
                extent <= self.capacity && extent <= self.model_spec.max_position as usize,
                "Clover prompt plus response canvases exceeds capacity"
            );
            let tail = ids.len() % 32;
            state
                .forward
                .prepare_causal_rows(&self.device, if tail == 0 { 32 } else { tail as u32 })?;
        }
        for chunk in ids.chunks(canvas) {
            self.diffusion_encoder_chunk(chunk)?;
        }
        self.canvas_step_forced(None, None)?;
        self.diffusion
            .as_mut()
            .context("diffusion runtime missing")?
            .pending
            .pop_front()
            .context("canvas commit produced no tokens")
    }

    /// One committed chunk through the causal program at the current prefix.
    pub(super) fn diffusion_encoder_chunk(&mut self, ids: &[u32]) -> Result<()> {
        let r = self
            .diffusion
            .as_mut()
            .context("diffusion runtime missing")?;
        let s = &self.device.stream;
        let rows = ids.len();
        ensure!(rows <= r.canvas, "encoder chunk exceeds the canvas");
        let prefix = r.prefix;
        if let Program::Clover(state) = &mut r.program {
            #[cfg(all(test, feature = "cuda"))]
            let _range = crate::backend::gpu::profile::Range::new(
                state.capture.is_some(),
                c"clover_causal_state_only",
            );
            state.forward.run(&self.device, ids, false)?;
            r.prefix += rows;
            self.position = r.prefix;
            #[cfg(test)]
            self.capture_clover("causal", Some(ids))?;
            return Ok(());
        }
        let state = r.gemma_mut()?;
        s.memcpy_htod(ids, &mut state.commit_ids.slice_mut(..rows))?;
        s.memcpy_htod(&[prefix as i32], &mut state.position)?;
        self.diffusion_encoder_body(rows)
    }

    /// embed(ids) * sqrt(hidden) into the layer input.
    fn diffusion_embed_chunk(&mut self, rows: usize) -> Result<()> {
        let r = self
            .diffusion
            .as_mut()
            .context("diffusion runtime missing")?
            .gemma_mut()?;
        let s = &self.device.stream;
        let hidden = self.model_spec.hidden as usize;
        let scale = bf16::from_f32((hidden as f32).sqrt()).to_f32();
        unsafe {
            s.launch_builder(&r.scaled_embed)
                .arg(&r.weights.embed)
                .arg(&r.commit_ids)
                .arg(&r.unit)
                .arg(&mut r.embed_x)
                .arg(&mut r.n)
                .arg(&(rows as i32))
                .arg(&(hidden as i32))
                .arg(&scale)
                .arg(&r.weights.embed)
                .arg(&0i32)
                .arg(&0i32)
                .launch(flat(rows * hidden))?;
        }
        // The residual chain starts at the scaled embedding.
        s.memcpy_dtod(
            &r.embed_x.slice(..rows * hidden),
            &mut r.x.slice_mut(..rows * hidden),
        )?;
        Ok(())
    }

    /// One shared-weight layer. `encoder` selects the causal windowed form
    /// (prompt and commit passes); otherwise the bidirectional canvas form.
    fn diffusion_layer(&mut self, i: usize, rows: usize, encoder: bool) -> Result<()> {
        let prefix = self
            .diffusion
            .as_ref()
            .context("canvas runtime missing")?
            .prefix;
        let canvas = self
            .diffusion
            .as_ref()
            .context("canvas runtime missing")?
            .canvas;
        let r = self
            .diffusion
            .as_mut()
            .context("diffusion runtime missing")?
            .gemma_mut()?;
        let s = &self.device.stream;
        let layer = &r.weights.layers[i];
        let plan = &self.model_spec.layers[i];
        let geometry = plan.geometry.context("layer geometry missing")?;
        let full = plan.sliding_window.is_none();
        let (hq, hkv, d) = (
            self.model_spec.q_heads as usize,
            geometry.kv_heads.unwrap_or(self.model_spec.kv_heads) as usize,
            geometry.head_dim as usize,
        );
        let kv_width = hkv * d;
        let q_width = hq * d;
        let qkv_width = q_width + kv_width * (1 + usize::from(!full));
        let hidden = self.model_spec.hidden as usize;
        let eps = self.model_spec.rms_eps;
        let (meta, _) = r.meta.device_ptr(s);
        let ctx = NormCtx {
            common: &r.common,
            meta,
            eps,
        };

        // Attention input norm, projection, K/V preparation.
        rms(s, &ctx, &r.x, &layer.input_norm, &mut r.n, rows, hidden)?;
        linear(
            &self.blas, &layer.qkv, &r.n, &mut r.qkv, rows, qkv_width, hidden,
        )?;
        let state_index = plan.state_index as usize;
        let ring = self.state.kv_ring(state_index)?;
        let sliding = !full;
        let canvas_now = !encoder;
        let (k_target, v_target, cache_capacity, cache_start, ring_tokens) = if sliding {
            let history = prefix.min(ring - canvas);
            if encoder && history > 0 {
                let kv = &self.state.kv[state_index];
                for (source, target) in [(&kv.k, &mut r.stage_k), (&kv.v, &mut r.stage_v)] {
                    RingCopy {
                        stream: s,
                        source,
                        target,
                        source_capacity: ring,
                        target_capacity: ring + canvas,
                        heads: hkv,
                        head_dim: d,
                    }
                    .run((prefix - history) % ring, 0, history, true, false)?;
                }
                (&r.stage_k, &r.stage_v, ring + canvas, history as i32, 0)
            } else {
                let kv = &self.state.kv[state_index];
                (&kv.k, &kv.v, ring, -1, ring as i32)
            }
        } else {
            let kv = &self.state.kv[state_index];
            (&kv.k, &kv.v, self.capacity, -1, 0)
        };
        {
            let table = &r.rope_tables[usize::from(full)];
            let function = if full {
                &r.rope_shared
            } else {
                &r.rope_sliding
            };
            let prep_heads = if full { hkv } else { 2 * hkv };
            unsafe {
                s.launch_builder(function)
                    .arg(&mut r.qkv)
                    .arg(k_target)
                    .arg(v_target)
                    .arg(&layer.q_norm)
                    .arg(&layer.k_norm)
                    .arg(table)
                    .arg(&r.position)
                    .arg(&cache_start)
                    .arg(&(rows as i32))
                    .arg(&(hq as i32))
                    .arg(&(hkv as i32))
                    .arg(&(d as i32))
                    .arg(&(cache_capacity as i32))
                    .arg(&ring_tokens)
                    .arg(&eps)
                    .arg(&(qkv_width as u64))
                    .arg(&(q_width as u64))
                    .arg(&(qkv_width as u64))
                    .arg(&((q_width + kv_width) as u64))
                    .arg(&(qkv_width as u64))
                    .launch(LaunchConfig {
                        grid_dim: ((rows * (hq + prep_heads)) as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        let sliding_history = prefix.min(ring - canvas);
        let keys = if encoder {
            if sliding {
                sliding_history + rows
            } else {
                prefix + rows
            }
        } else if sliding {
            canvas_window(prefix, rows, ring).0
        } else {
            prefix + rows
        };
        {
            let start = if sliding && canvas_now {
                canvas_window(prefix, rows, ring).1
            } else if sliding {
                sliding_history
            } else {
                prefix
            };
            let shape = crate::backend::gpu::ops::attention::verification::Shape {
                rows,
                start,
                q_heads: hq,
                kv_heads: hkv,
                capacity: cache_capacity,
                head_dim: d,
                causal: encoder,
                window_left: (encoder && sliding).then_some(ring - canvas),
            };
            let query = crate::backend::gpu::ops::attention::flash::Query {
                q: &r.qkv,
                q_row_stride: qkv_width,
                k: k_target,
                v: v_target,
                out: &mut r.attn,
                shape,
                keys,
                prefix: None,
                image_blocks: None,
            };
            if sliding {
                let flash = if encoder {
                    &mut r.flash_sliding_commit
                } else {
                    &mut r.flash_sliding_canvas
                };
                flash.run_masked(query)?;
            } else {
                r.flash_full.run_masked(query)?;
            }
        }
        if encoder && sliding && prefix > 0 {
            // Commit the staged window tail back into the ring; the first
            // chunk (prefix 0) wrote the ring directly.
            let (_, keep, source_offset, absolute_start) =
                commit_window(prefix, rows, ring, canvas);
            let kv = &mut self.state.kv[state_index];
            for (source, target) in [(&r.stage_k, &mut kv.k), (&r.stage_v, &mut kv.v)] {
                RingCopy {
                    stream: s,
                    source,
                    target,
                    source_capacity: ring + canvas,
                    target_capacity: ring,
                    heads: hkv,
                    head_dim: d,
                }
                .run(source_offset, absolute_start % ring, keep, false, true)?;
            }
        }
        linear(
            &self.blas, &layer.o, &r.attn, &mut r.o, rows, hidden, q_width,
        )?;
        // Residual + post-attention norm: x2 = x + post_attn(o) — the norm
        // consumes the attention output, then the residual adds (add_rmsnorm
        // norms the sum, a different model form).
        rms(
            s,
            &ctx,
            &r.o,
            &layer.post_attn,
            &mut r.norm_sum,
            rows,
            hidden,
        )?;
        unsafe {
            let (xptr, _) = r.x.device_ptr(s);
            let (nptr, _) = r.norm_sum.device_ptr(s);
            let (optr, _) = r.x2.device_ptr_mut(s);
            s.launch_builder(&r.residual_scale)
                .arg(&xptr)
                .arg(&nptr)
                .arg(&1.0f32)
                .arg(&optr)
                .arg(&((rows * hidden) as i64))
                .launch(flat(rows * hidden))?;
        }

        // Parallel FFN: dense half.
        let dense_inter = geometry.intermediate as usize;
        rms(s, &ctx, &r.x2, &layer.pre_ffn, &mut r.x_dense, rows, hidden)?;
        linear(
            &self.blas,
            &layer.dense_gu,
            &r.x_dense,
            &mut r.dense_gu,
            rows,
            2 * dense_inter,
            hidden,
        )?;
        gelu_split(
            s,
            &r.common.gate,
            &r.dense_gu,
            &mut r.dense_act,
            rows,
            dense_inter,
        )?;
        linear(
            &self.blas,
            &layer.dense_down,
            &r.dense_act,
            &mut r.dense_out,
            rows,
            hidden,
            dense_inter,
        )?;
        rms(
            s,
            &ctx,
            &r.dense_out,
            &layer.post1,
            &mut r.dense_normed,
            rows,
            hidden,
        )?;

        // Parallel FFN: routed half. The router reads the residual before the
        // FFN input norms.
        let experts = self.model_spec.moe.as_ref().context("MoE missing")?.experts as usize;
        let top_k = self
            .model_spec
            .moe
            .as_ref()
            .context("MoE missing")?
            .experts_per_tok as usize;
        let expert_inter = self
            .model_spec
            .moe
            .as_ref()
            .context("MoE missing")?
            .expert_intermediate as usize;
        r.route.diffusion_topk(
            s,
            crate::backend::gpu::ops::moe::DiffusionRoute {
                x: &r.x2,
                scale: &layer.router_scale,
                proj: &layer.router_proj,
                per_expert: &layer.per_expert_scale,
                prescaled: &mut r.prescale_out,
                logits: &mut r.route_logits,
                ids: &mut r.route_ids,
                weights: &mut r.route_weights,
                rows,
                hidden,
                top_k,
                eps,
            },
        )?;
        #[cfg(test)]
        if let Some(taps) = r.route_taps.as_mut() {
            taps.push((
                i,
                s.clone_dtod(&r.route_ids.slice(..rows * top_k))?,
                s.clone_dtod(&r.route_weights.slice(..rows * top_k))?,
            ));
        }
        rms(
            s,
            &ctx,
            &r.x2,
            &layer.pre_ffn2,
            &mut r.x_experts,
            rows,
            hidden,
        )?;
        // Resident experts contribute once over the slot table. mask_from_slots
        // reads slot_valid on device. route_ids is copied to the host only when
        // this layer has a host or disk tier. Host and disk experts stream
        // through the staging slots in fixed waves. Each cohort's count D2H
        // synchronizes.
        s.memset_zeros(&mut r.route_done.slice_mut(..rows * top_k))?;
        s.memset_zeros(&mut r.routed.slice_mut(..rows * hidden))?;
        {
            let tiers = &mut r.expert_tier[i * experts..(i + 1) * experts];
            let needs_ids = layer_needs_route_ids(tiers);
            let ids_host = if needs_ids {
                s.clone_dtoh(&r.route_ids.slice(..rows * top_k))?
            } else {
                Vec::new()
            };
            #[cfg(feature = "cuda")]
            r.expert_host.place_first(
                i,
                tiers,
                &ids_host,
                &mut r.expert_gpu_slots,
                &mut r.staging_gu,
                3 * hidden * expert_inter,
            )?;
            let scratch = Scratch {
                ptr: r.cohort_scratch.device_ptr(s).0,
                bytes: r.cohort_scratch.len() as u64,
            };
            let staging_slots = r.staging_gu.len() / (2 * expert_inter * hidden);
            contribute_tiered(TieredCall {
                ops: &r.moe,
                stream: s,
                scratch,
                gpu_slots: &r.expert_gpu_slots,
                tiers,
                host_arena: &r.expert_host,
                disk_sources: &r.expert_disk,
                staging_gu: &mut r.staging_gu,
                staging_dn: &mut r.staging_dn,
                staging_slots,
                wave_slots_gu: &mut r.wave_slots_gu,
                wave_slots_dn: &mut r.wave_slots_dn,
                wave_valid: &mut r.wave_valid,
                wave_active: &mut r.wave_active,
                x_experts: &r.x_experts,
                ids: &r.route_ids,
                ids_host: &ids_host,
                weights: &r.route_weights,
                generation: &r.route_gen,
                slot_generation: &mut r.slot_generation,
                shared_gate: &r.shared_dummy_gate,
                shared_down: &r.shared_dummy_down,
                contributions: &mut r.contributions,
                done: &mut r.route_done,
                rows,
                experts,
                top_k,
                hidden,
                expert_inter,
            })?;
        }
        {
            let ids = view(
                &r.route_ids,
                s,
                0,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?;
            let active = view(
                &r.route_active,
                s,
                0,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?;
            let contributions = unsafe {
                crate::backend::gpu::contracts::Tensor::<bf16, 3>::new(
                    r.contributions.device_ptr(s).0,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                    (rows * top_k * hidden) as u64 * 2,
                )?
            };
            let combine = MoeCombineRouted {
                ids,
                final_active: active,
                done: view(
                    &r.route_done,
                    s,
                    0,
                    [rows as u32, top_k as u32],
                    [top_k as u64, 1],
                )?,
                contributions,
                routed_out: TensorMut(matrix(&r.routed, s, 0, rows, hidden)?),
            };
            r.moe.combine_routed(s, &combine)?;
        }
        rms(
            s,
            &ctx,
            &r.routed,
            &layer.post2,
            &mut r.routed_normed,
            rows,
            hidden,
        )?;
        // Tail: sum, final post-norm, residual add and the per-tower scalar.
        unsafe {
            s.launch_builder(&r.residual_scale)
                .arg(&r.dense_normed)
                .arg(&r.routed_normed)
                .arg(&1.0f32)
                .arg(&mut r.summed)
                .arg(&((rows * hidden) as i64))
                .launch(flat(rows * hidden))?;
        }
        {
            rms(
                s,
                &ctx,
                &r.summed,
                &layer.post,
                &mut r.dense_out,
                rows,
                hidden,
            )?;
        }
        unsafe {
            let scalar = if encoder {
                r.encoder_scalars_host[i]
            } else {
                r.decoder_scalars_host[i]
            };
            let (hptr, _) = r.x2.device_ptr(s);
            let (sptr2, _) = r.dense_out.device_ptr(s);
            let (optr, _) = r.x2.device_ptr_mut(s);
            s.launch_builder(&r.residual_scale)
                .arg(&hptr)
                .arg(&sptr2)
                .arg(&scalar)
                .arg(&optr)
                .arg(&((rows * hidden) as i64))
                .launch(flat(rows * hidden))?;
        }
        std::mem::swap(&mut r.x, &mut r.x2);
        #[cfg(test)]
        if let Some(slot) = r.tap_capture.as_mut().and_then(|taps| taps.get_mut(i)) {
            *slot = s.clone_dtod(&r.x.slice(..rows * hidden))?;
        }
        Ok(())
    }
}

impl Engine {
    pub(super) fn diffusion_canvas(&self) -> Result<usize> {
        Ok(self
            .diffusion
            .as_ref()
            .context("diffusion runtime missing")?
            .canvas)
    }

    fn diffusion_encoder_body(&mut self, rows: usize) -> Result<()> {
        self.diffusion_embed_chunk(rows)?;
        for i in 0..self.model_spec.layers.len() {
            self.diffusion_layer(i, rows, true)?;
        }
        let r = self
            .diffusion
            .as_mut()
            .context("diffusion runtime missing")?;
        r.prefix += rows;
        self.position = r.prefix;
        Ok(())
    }

    /// Canvas self-conditioning, layer stack, final norm and head.
    #[cfg(test)]
    pub(super) fn canvas_forward(&mut self) -> Result<()> {
        self.canvas_forward_inner(true)
    }

    pub(super) fn canvas_forward_inner(&mut self, write_logits: bool) -> Result<()> {
        if let Program::Clover(state) = &mut self
            .diffusion
            .as_mut()
            .context("canvas runtime missing")?
            .program
        {
            #[cfg(test)]
            if state.policy.is_some() {
                return Ok(());
            }
            #[cfg(all(test, feature = "cuda"))]
            let _range = crate::backend::gpu::profile::Range::new(
                state.capture.is_some(),
                c"clover_preview_head",
            );
            self.logits_cache.invalidate();
            state.forward.preview(&self.device, &state.sampler.block)?;
            let count = u32::try_from(state.logits.len())?;
            unsafe {
                self.device
                    .stream
                    .launch_builder(&state.upcast)
                    .arg(&state.forward.logits)
                    .arg(&mut state.logits)
                    .arg(&count)
                    .launch(flat(count as usize))?;
            }
            self.logits_cache.mark_valid();
            return Ok(());
        }
        self.logits_cache.invalidate();
        let (canvas, hidden, vocab, eps, dense_inter, cap) = {
            let r = self
                .diffusion
                .as_ref()
                .context("diffusion runtime missing")?;
            (
                r.canvas,
                self.model_spec.hidden as usize,
                self.model_spec.vocab as usize,
                self.model_spec.rms_eps,
                self.model_spec.intermediate as usize,
                self.model_spec.logit_softcap.context("softcap missing")?,
            )
        };
        {
            let r = self
                .diffusion
                .as_mut()
                .context("diffusion runtime missing")?
                .gemma_mut()?;
            r.head_bf16_valid = false;
            let s = &self.device.stream;
            let (meta, _) = r.meta.device_ptr(s);
            let ctx = NormCtx {
                common: &r.common,
                meta,
                eps,
            };
            let scale = bf16::from_f32((hidden as f32).sqrt()).to_f32();

            // Self-conditioning: the soft embedding is the previous
            // probabilities' BF16 GEMM against the tied embedding, scaled.
            linear_stored_weight(
                &self.blas,
                &r.weights.embed,
                &r.soft,
                &mut r.sc_emb,
                canvas,
                hidden,
                vocab,
            )?;
            unsafe {
                let (sptr, _) = r.sc_emb.device_ptr(s);
                let (zptr, _) = r.zero.device_ptr(s);
                let (optr, _) = r.sc_emb.device_ptr_mut(s);
                s.launch_builder(&r.residual_scale)
                    .arg(&sptr)
                    .arg(&zptr)
                    .arg(&scale)
                    .arg(&optr)
                    .arg(&((canvas * hidden) as i64))
                    .launch(flat(canvas * hidden))?;
            }
            rms(
                s,
                &ctx,
                &r.sc_emb,
                &r.weights.sc_pre_norm,
                &mut r.sc_pre,
                canvas,
                hidden,
            )?;
            linear(
                &self.blas,
                &r.weights.sc_gu,
                &r.sc_pre,
                &mut r.dense_gu,
                canvas,
                2 * dense_inter,
                hidden,
            )?;
            gelu_split(
                s,
                &r.common.gate,
                &r.dense_gu,
                &mut r.sc_act,
                canvas,
                dense_inter,
            )?;
            linear(
                &self.blas,
                &r.weights.sc_down,
                &r.sc_act,
                &mut r.sc_down,
                canvas,
                hidden,
                dense_inter,
            )?;
            unsafe {
                s.launch_builder(&r.scaled_embed)
                    .arg(&r.weights.embed)
                    .arg(&r.canvas_ids)
                    .arg(&r.unit)
                    .arg(&mut r.embed_x)
                    .arg(&mut r.n)
                    .arg(&(canvas as i32))
                    .arg(&(hidden as i32))
                    .arg(&scale)
                    .arg(&r.weights.embed)
                    .arg(&0i32)
                    .arg(&0i32)
                    .launch(flat(canvas * hidden))?;
                s.launch_builder(&r.residual_scale)
                    .arg(&r.embed_x)
                    .arg(&r.sc_down)
                    .arg(&1.0f32)
                    .arg(&mut r.sc_summed)
                    .arg(&((canvas * hidden) as i64))
                    .launch(flat(canvas * hidden))?;
            }
            rms(
                s,
                &ctx,
                &r.sc_summed,
                &r.unit,
                &mut r.sc_post,
                canvas,
                hidden,
            )?;
            unsafe {
                // The self-conditioning module's output IS the canvas input
                // (post_norm(embed + sc_signal)); it does not add onto the
                // raw embedding (DiffusionGemmaSelfConditioning.forward).
                let (sptr, _) = r.sc_post.device_ptr(s);
                let (zptr, _) = r.zero.device_ptr(s);
                let (optr, _) = r.x.device_ptr_mut(s);
                s.launch_builder(&r.residual_scale)
                    .arg(&sptr)
                    .arg(&zptr)
                    .arg(&1.0f32)
                    .arg(&optr)
                    .arg(&((canvas * hidden) as i64))
                    .launch(flat(canvas * hidden))?;
            }
        }
        for i in 0..self.model_spec.layers.len() {
            self.diffusion_layer(i, canvas, false)?;
        }
        {
            let r = self
                .diffusion
                .as_mut()
                .context("diffusion runtime missing")?
                .gemma_mut()?;
            r.head_bf16_valid = false;
            let s = &self.device.stream;
            let (meta, _) = r.meta.device_ptr(s);
            let ctx = NormCtx {
                common: &r.common,
                meta,
                eps,
            };
            rms(
                s,
                &ctx,
                &r.x,
                &r.weights.final_norm,
                &mut r.n,
                canvas,
                hidden,
            )?;
            linear(
                &self.blas,
                &r.weights.embed,
                &r.n,
                &mut r.head_bf16,
                canvas,
                vocab,
                hidden,
            )?;
            r.head_bf16_valid = true;
            if write_logits {
                unsafe {
                    s.launch_builder(&r.softcap_f32)
                        .arg(&r.head_bf16)
                        .arg(&mut r.logits)
                        .arg(&((canvas * vocab) as i64))
                        .arg(&cap)
                        .launch(flat(canvas * vocab))?;
                }
            }
        }
        if write_logits {
            self.logits_cache.mark_valid();
        }
        Ok(())
    }

    /// One full canvas: initialization, the denoise loop with the sampler
    /// sequence, and the 256-row encoder commit of the argmax canvas.
    /// Teacher-forced inputs (`canvas_ids`, `soft`) serve the trajectory
    /// gate's replay; both `None` is the production init.
    pub(crate) fn canvas_step_forced(
        &mut self,
        canvas_ids: Option<&[u32]>,
        soft: Option<&[bf16]>,
    ) -> Result<()> {
        let vocab = self.model_spec.vocab as usize;
        let steps = {
            let runtime = self
                .diffusion
                .as_mut()
                .context("diffusion runtime missing")?;
            ensure!(
                runtime.prefix + runtime.canvas <= self.capacity,
                "canvas exceeds KV capacity"
            );
            let prefix = runtime.prefix;
            let canvas = runtime.canvas;
            match &mut runtime.program {
                Program::Clover(state) => {
                    ensure!(
                        canvas_ids.is_none() && soft.is_none(),
                        "Clover canvas uses the masked-block initialization"
                    );
                    ensure!(
                        !runtime.terminal && runtime.limit.is_some(),
                        "Clover generation request is not active"
                    );
                    state.sampler.begin_block()?;
                    32
                }
                Program::Gemma(r) => {
                    let s = &self.device.stream;
                    s.memcpy_htod(&[prefix as i32], &mut r.position)?;
                    if let Some(ids) = canvas_ids {
                        ensure!(ids.len() == canvas, "forced canvas length differs");
                        s.memcpy_htod(ids, &mut r.canvas_ids)?;
                    } else {
                        unsafe {
                            s.launch_builder(&r.philox)
                                .arg(&r.seed)
                                .arg(&(r.draws * 2 + 1))
                                .arg(&mut r.renoise)
                                .arg(&(canvas as i64))
                                .arg(&(vocab as i32))
                                .launch(flat(canvas / 4))?;
                            s.launch_builder(&r.accept_scatter)
                                .arg(&r.ones)
                                .arg(&r.renoise)
                                .arg(&r.renoise)
                                .arg(&mut r.canvas_ids)
                                .arg(&(canvas as i32))
                                .launch(flat(canvas))?;
                        }
                    }
                    match soft {
                        Some(input) => {
                            ensure!(input.len() == canvas * vocab);
                            s.memcpy_htod(input, &mut r.soft)?;
                        }
                        None => s.memset_zeros(&mut r.soft)?,
                    }
                    s.memcpy_htod(&vec![-1i32; canvas], &mut r.argmax_prev)?;
                    r.draws += 1;
                    r.denoise_steps
                }
            }
        };
        #[cfg(test)]
        if self.diffusion_single_step {
            self.diffusion
                .as_ref()
                .context("diffusion runtime missing")?
                .gemma()?;
            self.canvas_forward()?;
            let draws = self.diffusion_forced_draws.take();
            self.canvas_sample_draws(steps, draws)?;
            return Ok(());
        }
        let mut unresolved = 32;
        for cur_step in (1..=steps).rev() {
            #[cfg(feature = "cuda")]
            if let Some(super::Runtime {
                program: Program::Gemma(r),
                ..
            }) = self.diffusion.as_mut()
            {
                let moe = self.model_spec.moe.as_ref().context("MoE missing")?;
                let stride = 3 * self.model_spec.hidden as usize * moe.expert_intermediate as usize;
                r.expert_host.begin_denoise_step(
                    steps,
                    cur_step,
                    &mut r.expert_tier,
                    &mut r.expert_gpu_slots,
                    &mut r.staging_gu,
                    (moe.experts as usize, stride),
                )?;
            }
            self.canvas_forward_inner(false)?;
            #[cfg(test)]
            self.capture_clover("raw", None)?;
            self.canvas_sample(cur_step)?;
            #[cfg(test)]
            self.capture_clover("fill", None)?;
            let runtime = self
                .diffusion
                .as_mut()
                .context("diffusion runtime missing")?;
            let s = &self.device.stream;
            let stop = match &mut runtime.program {
                Program::Clover(state) => {
                    let pending = s.clone_dtoh(&state.sampler.state.slice(3..4))?[0];
                    ensure!(
                        pending < unresolved,
                        "Clover denoise step did not resolve a row"
                    );
                    unresolved = pending;
                    pending == 0
                }
                Program::Gemma(r) => {
                    let flag = s.clone_dtoh(&r.stop_flag)?;
                    s.memcpy_dtod(&r.argmax_cur.slice(..), &mut r.argmax_prev.slice_mut(..))?;
                    flag[0] == 1
                }
            };
            if stop {
                break;
            }
        }
        {
            let runtime = self
                .diffusion
                .as_mut()
                .context("diffusion runtime missing")?;
            if let Program::Clover(state) = &mut runtime.program {
                ensure!(unresolved == 0, "Clover block unresolved after 32 steps");
                let remaining = runtime
                    .limit
                    .context("Clover request limit missing")?
                    .checked_sub(runtime.produced)
                    .context("Clover response exceeded request limit")?;
                state.sampler.commit(u32::try_from(remaining.min(32))?)?;
                let s = &self.device.stream;
                let control = s.clone_dtoh(&state.sampler.state)?;
                let returned = control[1] as usize;
                ensure!(
                    returned > 0 && returned <= remaining.min(32),
                    "Clover returned extent outside request"
                );
                let tokens: Vec<u32> = s
                    .clone_dtoh(&state.sampler.block.slice(..returned))?
                    .into_iter()
                    .map(|token| token as u32)
                    .collect();
                runtime.produced += returned;
                ensure!(
                    control[0] as usize == runtime.produced,
                    "Clover response count disagrees with driver"
                );
                runtime.terminal = control[2] != 0 || runtime.produced == runtime.limit.unwrap();
                #[cfg(test)]
                self.capture_clover("commit", None)?;
                let runtime = self
                    .diffusion
                    .as_mut()
                    .context("diffusion runtime missing")?;
                let Program::Clover(state) = &mut runtime.program else {
                    unreachable!();
                };
                if !runtime.terminal {
                    #[cfg(all(test, feature = "cuda"))]
                    let _range = crate::backend::gpu::profile::Range::new(
                        state.capture.is_some(),
                        c"clover_causal_state_only",
                    );
                    state
                        .forward
                        .causal_device(&self.device, &state.sampler.block)?;
                    runtime.prefix += 32;
                    self.position = runtime.prefix;
                    #[cfg(test)]
                    self.capture_clover("causal", None)?;
                }
                let runtime = self
                    .diffusion
                    .as_mut()
                    .context("diffusion runtime missing")?;
                runtime.pending.extend(tokens);
                return Ok(());
            }
        }
        let canvas = self.diffusion_canvas()?;
        let padded = {
            let r = self
                .diffusion
                .as_ref()
                .context("diffusion runtime missing")?
                .gemma()?;
            let committed = self.device.stream.clone_dtoh(&r.argmax_cur)?;
            let mut padded: Vec<u32> = committed.iter().map(|&v| v as u32).collect();
            if !r.ignore_eos
                && let Some(position) = padded.iter().position(|v| self.model_spec.eos.contains(v))
            {
                padded[position + 1..].fill(r.pad);
            }
            padded
        };
        let r = self
            .diffusion
            .as_mut()
            .context("diffusion runtime missing")?
            .gemma_mut()?;
        self.device.stream.memcpy_htod(&padded, &mut r.commit_ids)?;
        self.diffusion_encoder_body(canvas)?;
        self.diffusion
            .as_mut()
            .context("diffusion runtime missing")?
            .pending
            .extend(padded);
        Ok(())
    }

    /// Eager sampler tail of one denoise step.
    pub(super) fn canvas_sample(&mut self, cur_step: u32) -> Result<()> {
        if let Program::Clover(state) = &mut self
            .diffusion
            .as_mut()
            .context("diffusion runtime missing")?
            .program
        {
            #[cfg(test)]
            if let Some(steps) = &mut state.policy {
                let step = steps
                    .pop_front()
                    .context("Runner FAIL policy fixture exhausted")?;
                let s = &self.device.stream;
                s.memcpy_htod(&step.picks, &mut state.sampler.picks)?;
                for (row, (&pick, &confidence)) in
                    step.picks.iter().zip(&step.confidence).enumerate()
                {
                    let offset = row * self.model_spec.vocab as usize + pick as usize;
                    s.memcpy_htod(
                        &[confidence],
                        &mut state.sampler.probabilities.slice_mut(offset..offset + 1),
                    )?;
                }
                state.sampler.fill()?;
                ensure!(
                    s.clone_dtoh(&state.sampler.block)? == step.block
                        && s.clone_dtoh(&state.sampler.pending)? == step.pending,
                    "Clover DEFECT shared-driver policy step differs"
                );
                return Ok(());
            }
            #[cfg(test)]
            if state.forward.moe_tap_mut().is_some() {
                let s = &self.device.stream;
                let pending_before = s.clone_dtoh(&state.sampler.pending)?;
                state.sampler.step(&mut state.logits)?;
                let pending_after = s.clone_dtoh(&state.sampler.pending)?;
                let vocab = self.model_spec.vocab as usize;
                for row in 0..pending_before.len() {
                    if pending_before[row] != 0 && pending_after[row] == 0 {
                        let start = row * vocab;
                        let row_logits = s.clone_dtoh(&state.logits.slice(start..start + vocab))?;
                        let mut top1 = f32::NEG_INFINITY;
                        let mut top2 = f32::NEG_INFINITY;
                        for &v in &row_logits {
                            if v > top1 {
                                top2 = top1;
                                top1 = v;
                            } else if v > top2 {
                                top2 = v;
                            }
                        }
                        if let Some(tap) = state.forward.moe_tap_mut() {
                            tap.accepted_margins.push(top1 - top2);
                        }
                    }
                }
                return Ok(());
            }
            return state.sampler.step(&mut state.logits);
        }
        self.canvas_sample_draws(cur_step, None)
    }

    /// `draws` injects recorded picks/renoise (the trajectory gate's replay)
    /// instead of launching the categorical and Philox kernels.
    pub(crate) fn canvas_sample_draws(
        &mut self,
        cur_step: u32,
        draws: Option<(&[i32], &[i32])>,
    ) -> Result<()> {
        let canvas = self
            .diffusion
            .as_ref()
            .context("canvas runtime missing")?
            .canvas;
        let cap = self.model_spec.logit_softcap.context("softcap missing")?;
        let r = self
            .diffusion
            .as_mut()
            .context("diffusion runtime missing")?
            .gemma_mut()?;
        let s = &self.device.stream;
        let vocab = self.model_spec.vocab as usize;
        let steps = r.denoise_steps;
        let t = r.t_min + (r.t_max - r.t_min) * (cur_step as f32 / steps as f32);
        let counter = r.draws;
        unsafe {
            if let Some((picks, renoise)) = draws {
                s.launch_builder(&r.temperature)
                    .arg(&r.logits)
                    .arg(&mut r.processed)
                    .arg(&((canvas * vocab) as i64))
                    .arg(&t)
                    .launch(flat(canvas * vocab))?;
                s.launch_builder(&r.softmax)
                    .arg(&r.processed)
                    .arg(&mut r.probs)
                    .arg(&mut r.soft)
                    .arg(&(canvas as i32))
                    .arg(&(vocab as i64))
                    .launch(grid(canvas, 1024))?;
                s.launch_builder(&r.entropy)
                    .arg(&r.processed)
                    .arg(&mut r.entropies)
                    .arg(&(canvas as i32))
                    .arg(&(vocab as i64))
                    .arg(&1024i32)
                    .launch(grid(canvas, 1024))?;
                s.launch_builder(&r.accept)
                    .arg(&r.entropies)
                    .arg(&mut r.accept_mask)
                    .arg(&(canvas as i32))
                    .arg(&r.entropy_bound)
                    .launch(grid(1, canvas as u32))?;
                s.launch_builder(&r.argmax)
                    .arg(&r.processed)
                    .arg(&mut r.argmax_cur)
                    .arg(&(canvas as i32))
                    .arg(&(vocab as i64))
                    .arg(&1024i32)
                    .launch(grid(canvas, 1024))?;
                s.memcpy_htod(picks, &mut r.picks)?;
                s.memcpy_htod(renoise, &mut r.renoise)?;
            } else {
                s.launch_builder(&r.fused_head_stats)
                    .arg(&r.head_bf16)
                    .arg(&mut r.row_max)
                    .arg(&mut r.row_z)
                    .arg(&mut r.entropies)
                    .arg(&mut r.argmax_cur)
                    .arg(&(canvas as i32))
                    .arg(&(vocab as i64))
                    .arg(&cap)
                    .arg(&t)
                    .launch(grid(canvas, 1024))?;
                s.launch_builder(&r.fused_head_soft_sample)
                    .arg(&r.head_bf16)
                    .arg(&r.row_max)
                    .arg(&r.row_z)
                    .arg(&mut r.soft)
                    .arg(&mut r.picks)
                    .arg(&(canvas as i32))
                    .arg(&(vocab as i64))
                    .arg(&cap)
                    .arg(&t)
                    .arg(&r.seed)
                    .arg(&(counter * 2))
                    .arg(&r.categorical_counter)
                    .launch(grid(canvas, 1024))?;
                s.launch_builder(&r.accept)
                    .arg(&r.entropies)
                    .arg(&mut r.accept_mask)
                    .arg(&(canvas as i32))
                    .arg(&r.entropy_bound)
                    .launch(grid(1, canvas as u32))?;
                s.launch_builder(&r.philox)
                    .arg(&r.seed)
                    .arg(&(counter * 2 + 1))
                    .arg(&mut r.renoise)
                    .arg(&(canvas as i64))
                    .arg(&(vocab as i32))
                    .launch(flat(canvas / 4))?;
            }
            s.launch_builder(&r.accept_scatter)
                .arg(&r.accept_mask)
                .arg(&r.picks)
                .arg(&r.renoise)
                .arg(&mut r.canvas_ids)
                .arg(&(canvas as i32))
                .launch(flat(canvas))?;
            s.launch_builder(&r.stop)
                .arg(&r.argmax_prev)
                .arg(&r.argmax_cur)
                .arg(&r.entropies)
                .arg(&mut r.stop_flag)
                .arg(&(canvas as i32))
                .arg(&r.confidence)
                .launch(grid(1, 256))?;
        }
        r.draws += 1;
        Ok(())
    }

    /// Canvas steps execute eagerly when the committed queue is empty.
    pub(in crate::backend::gpu::engine) fn canvas_logits(
        &self,
    ) -> Result<crate::backend::gpu::CudaView<'_, bf16>> {
        let runtime = self.diffusion.as_ref().context("canvas runtime missing")?;
        let width = self.model_spec.vocab as usize;
        let logits = match &runtime.program {
            Program::Clover(state) => &state.forward.logits,
            Program::Gemma(state) => &state.head_bf16,
        };
        Ok(logits.slice((runtime.canvas - 1) * width..runtime.canvas * width))
    }

    pub(in crate::backend::gpu::engine) fn canvas_logits_ready(&self) -> Result<()> {
        let runtime = self.diffusion.as_ref().context("canvas runtime missing")?;
        match &runtime.program {
            Program::Clover(_) => self.logits_cache.read(),
            Program::Gemma(state) => {
                if self.logits_cache.read().is_ok() || state.head_bf16_valid {
                    Ok(())
                } else {
                    self.logits_cache.read()
                }
            }
        }
    }

    pub(in crate::backend::gpu::engine) fn canvas_logits_f32(&self) -> Result<Vec<f32>> {
        let runtime = self.diffusion.as_ref().context("canvas runtime missing")?;
        if let Program::Gemma(state) = &runtime.program {
            let width = self.model_spec.vocab as usize;
            let start = (runtime.canvas - 1) * width;
            let end = runtime.canvas * width;
            if self.logits_cache.read().is_ok() {
                return self
                    .device
                    .stream
                    .clone_dtoh(&state.logits.slice(start..end))
                    .context("read cached canvas logits");
            }
            ensure!(state.head_bf16_valid, "canvas logits are invalid");
            let cap = self.model_spec.logit_softcap.context("softcap missing")?;
            let s = &self.device.stream;
            let mut row = s.alloc_zeros::<f32>(width)?;
            unsafe {
                s.launch_builder(&state.softcap_f32)
                    .arg(&state.head_bf16.slice(start..end))
                    .arg(&mut row)
                    .arg(&(width as i64))
                    .arg(&cap)
                    .launch(flat(width))?;
            }
            return s.clone_dtoh(&row).context("read canvas logits");
        }
        self.logits_cache.read()?;
        Ok(self
            .device
            .stream
            .clone_dtoh(&self.canvas_logits()?)?
            .into_iter()
            .map(bf16::to_f32)
            .collect())
    }

    pub(in crate::backend::gpu::engine) fn decode_diffusion(&mut self, graph: bool) -> Result<u32> {
        ensure!(!graph, "canvas graph execution is not bound");
        self.closure.assert_ready()?;
        ensure!(
            !self.poisoned,
            "canvas state is poisoned; reset is required"
        );
        let empty = {
            let r = self
                .diffusion
                .as_ref()
                .context("diffusion runtime missing")?;
            if r.pending.is_empty() {
                ensure!(!r.terminal, "Clover generation request is complete");
                ensure!(
                    r.prefix + r.canvas <= self.capacity,
                    "canvas exceeds KV capacity"
                );
            }
            r.pending.is_empty()
        };
        if empty {
            self.canvas_step_forced(None, None)?;
        }
        let r = self
            .diffusion
            .as_mut()
            .context("diffusion runtime missing")?;
        r.pending
            .pop_front()
            .context("canvas commit produced no tokens")
    }
}
