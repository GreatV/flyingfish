use super::*;
use crate::backend::gpu::CudaView;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::copy::Rect;
use crate::backend::gpu::copy::columns;
use crate::backend::gpu::engine::models::qwen::heads;
use crate::backend::gpu::engine::models::qwen::matrix;
use crate::backend::gpu::ops::attention::dsa::DsaAppendInput;
use crate::backend::gpu::ops::attention::dsa::DsaAttentionInput;
use crate::backend::gpu::ops::attention::dsa::DsaIndexInput;
use crate::backend::gpu::ops::attention::dsa::DsaIndexOutput;
use crate::plan::op_contract::DsaMeta;

impl GlmMtpRuntime {
    fn stage_routed_experts(&mut self, ids: &[i32]) -> Result<usize> {
        let stream = self.stream.clone();
        let slice_u8 = |info: GlmMtpSliceInfo| -> &[u8] {
            // The immutable mapped range is owned by self._checkpoint.
            unsafe { std::slice::from_raw_parts(info.address as *const u8, info.len) }
        };
        let target_experts: Vec<usize> = ids.iter().take(8).map(|&id| id as usize).collect();

        let mut needed_experts = Vec::new();
        for &exp_id in &target_experts {
            if !self.staged_slots.contains(&Some(exp_id)) {
                needed_experts.push(exp_id);
            }
        }

        let mut updated = false;
        if !needed_experts.is_empty() {
            let mut victim_slots = Vec::new();
            for (k, slot) in self.staged_slots.iter().enumerate() {
                if let Some(old_id) = *slot {
                    if !target_experts.contains(&old_id) {
                        victim_slots.push(k);
                    }
                } else {
                    victim_slots.push(k);
                }
            }

            for (&exp_id, &k) in needed_experts.iter().zip(&victim_slots) {
                let exp = &self.experts[exp_id];
                stream.memcpy_htod(slice_u8(exp.gate_codes), &mut self.slot_gate_codes[k])?;
                stream.memcpy_htod(&exp.gate_scales, &mut self.slot_gate_scales[k])?;
                stream.memcpy_htod(slice_u8(exp.up_codes), &mut self.slot_up_codes[k])?;
                stream.memcpy_htod(&exp.up_scales, &mut self.slot_up_scales[k])?;
                stream.memcpy_htod(slice_u8(exp.down_codes), &mut self.slot_down_codes[k])?;
                stream.memcpy_htod(&exp.down_scales, &mut self.slot_down_scales[k])?;

                let (gc_ptr, _) = self.slot_gate_codes[k].device_ptr(&stream);
                let (gs_ptr, _) = self.slot_gate_scales[k].device_ptr(&stream);
                let (uc_ptr, _) = self.slot_up_codes[k].device_ptr(&stream);
                let (us_ptr, _) = self.slot_up_scales[k].device_ptr(&stream);
                let (dc_ptr, _) = self.slot_down_codes[k].device_ptr(&stream);
                let (ds_ptr, _) = self.slot_down_scales[k].device_ptr(&stream);

                self.slots_host[exp_id * 6] = gc_ptr;
                self.slots_host[exp_id * 6 + 1] = gs_ptr;
                self.slots_host[exp_id * 6 + 2] = uc_ptr;
                self.slots_host[exp_id * 6 + 3] = us_ptr;
                self.slots_host[exp_id * 6 + 4] = dc_ptr;
                self.slots_host[exp_id * 6 + 5] = ds_ptr;

                self.staged_slots[k] = Some(exp_id);
                updated = true;
            }
        }

        let mut valid_changed = false;
        for (i, val) in self.valid_host.iter_mut().enumerate() {
            let expected = if target_experts.contains(&i) { 1 } else { 0 };
            if *val != expected {
                *val = expected;
                valid_changed = true;
            }
        }

        if updated {
            stream.memcpy_htod(&self.slots_host, &mut self.slots_buf)?;
        }
        if updated || valid_changed {
            stream.memcpy_htod(&self.valid_host, &mut self.valid_buf)?;
        }
        Ok(needed_experts.len())
    }

    fn index_input(&self) -> Result<DsaIndexInput> {
        Ok(DsaIndexInput {
            q: heads(&self.index_q, &self.stream, 0, 1, 32, 128)?,
            weights: matrix(&self.index_head_weights, &self.stream, 0, 1, 32)?,
            ape: matrix(&self.index_ape, &self.stream, 0, 4, 128)?,
        })
    }

    fn write_kv_entry(
        &mut self,
        dsa_state: &mut DsaState,
        pos: usize,
        swap_eh: bool,
        blas: &Blas,
    ) -> Result<()> {
        let stream = self.stream.clone();
        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.token_embed_buf,
            &self.enorm_w,
            &mut self.enorm_buf,
            (1, 4096),
            self.rms_eps,
        )?;
        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.target_hidden_buf,
            &self.hnorm_w,
            &mut self.hnorm_buf,
            (1, 4096),
            self.rms_eps,
        )?;
        run_concat_eh(
            &stream,
            &self.concat_eh,
            &self.enorm_buf,
            &self.hnorm_buf,
            &mut self.eh_buf,
            4096,
            swap_eh,
        )?;
        run_linear_bf16(
            &stream,
            blas,
            &self.eh_proj_w,
            &self.eh_buf,
            &mut self.x_buf,
            (1, 4096, 8192),
        )?;
        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.x_buf,
            &self.input_norm_w,
            &mut self.x_norm_buf,
            (1, 4096),
            self.rms_eps,
        )?;
        run_linear_bf16(
            &stream,
            blas,
            &self.kv_a_w,
            &self.x_norm_buf,
            &mut self.kv_a_buf,
            (1, 512, 4096),
        )?;
        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.kv_a_buf,
            &self.kv_a_norm_w,
            &mut self.kv_latent_buf,
            (1, 512),
            self.rms_eps,
        )?;

        let cap = dsa_state.token_ids.len();
        dsa_state.set_meta(
            &stream,
            DsaMeta {
                prefix: pos as i32,
                valid_rows: 1,
                key_count: (pos + 1) as i32,
                capacity: cap as i32,
                first_key: 0,
                reserved: [0, 0, 0],
            },
        )?;
        run_linear_bf16(
            &stream,
            blas,
            &self.index_wk,
            &self.x_norm_buf,
            &mut self.index_k,
            (1, 128, 4096),
        )?;
        run_linear_bf16(
            &stream,
            blas,
            &self.index_gate,
            &self.x_norm_buf,
            &mut self.index_g,
            (1, 128, 4096),
        )?;
        self.index_norm.layer_norm(
            &stream,
            heads(&self.index_k, &stream, 0, 1, 1, 128)?,
            view(&self.index_norm_w, &stream, 0, [128], [1])?,
            view(&self.index_norm_b, &stream, 0, [128], [1])?,
            &mut TensorMut(heads(&self.index_k, &stream, 0, 1, 1, 128)?),
            1e-6,
        )?;
        stream.memcpy_dtod(
            &self.index_k,
            &mut self.index_outputs.packed.slice_mut(..128),
        )?;
        stream.memcpy_dtod(
            &self.index_g,
            &mut self.index_outputs.packed.slice_mut(128..256),
        )?;
        self.dsa_plan.append(
            dsa_state,
            &DsaAppendInput {
                latent: matrix(&self.kv_latent_buf, &stream, 0, 1, 512)?,
                packed: matrix(&self.index_outputs.packed, &stream, 0, 1, 257)?,
            },
            &stream,
        )?;
        self.dsa_plan
            .pool(dsa_state, &self.index_input()?, &stream)?;
        Ok(())
    }

    pub(super) fn forward_layer45_core(
        &mut self,
        dsa_state: &mut DsaState,
        pos: usize,
        swap_eh: bool,
        _router_bias_control: bool,
        blas: &Blas,
        head_w: Option<&CudaSlice<bf16>>,
    ) -> Result<()> {
        let stream = self.stream.clone();
        self.write_kv_entry(dsa_state, pos, swap_eh, blas)?;

        run_linear_bf16(
            &stream,
            blas,
            &self.q_a_w,
            &self.x_norm_buf,
            &mut self.q_a_buf,
            (1, 1536, 4096),
        )?;
        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.q_a_buf,
            &self.q_a_norm_w,
            &mut self.q_a_norm_buf,
            (1, 1536),
            self.rms_eps,
        )?;
        run_linear_bf16(
            &stream,
            blas,
            &self.q_b_w,
            &self.q_a_norm_buf,
            &mut self.q_b_buf,
            (1, 16384, 1536),
        )?;

        if let Some(indices) = crate::generate::mtp::glm_mtp_dense_indices(pos) {
            stream.memcpy_htod(&indices, &mut self.index_outputs.indices)?;
        } else {
            run_linear_bf16(
                &stream,
                blas,
                &self.index_wq,
                &self.q_a_norm_buf,
                &mut self.index_q,
                (1, 4096, 1536),
            )?;
            run_linear_bf16(
                &stream,
                blas,
                &self.index_weights,
                &self.x_norm_buf,
                &mut self.index_head_weights,
                (1, 32, 4096),
            )?;
            self.dsa_plan.index(
                dsa_state,
                &self.index_input()?,
                &DsaIndexOutput {
                    selected: TensorMut(view(
                        &self.index_outputs.selected,
                        &stream,
                        0,
                        [1, 512],
                        [512, 1],
                    )?),
                    scores: TensorMut(view(
                        &self.index_outputs.scores,
                        &stream,
                        0,
                        [1, 512],
                        [512, 1],
                    )?),
                    margins: TensorMut(view(&self.index_outputs.margins, &stream, 0, [1], [1])?),
                    indices: TensorMut(view(
                        &self.index_outputs.indices,
                        &stream,
                        0,
                        [1, 2051],
                        [2051, 1],
                    )?),
                },
                &stream,
            )?;
        }

        let (q_ptr, _) = self.q_b_buf.device_ptr(&stream);
        let (kv_b_ptr, _) = self.kv_b_w.device_ptr(&stream);
        let (idx_ptr, _) = self.index_outputs.indices.device_ptr(&stream);
        let (out_ptr, _) = self.attn_out_buf.device_ptr(&stream);

        let q_tensor = unsafe { Tensor::new(q_ptr, [1, 64, 256], [16384, 256, 1], 16384 * 2)? };
        let kv_b_tensor =
            unsafe { Tensor::new(kv_b_ptr, [32768, 512], [512, 1], 32768 * 512 * 2)? };
        let idx_tensor = unsafe { Tensor::new(idx_ptr, [1, 2051], [2051, 1], 2051 * 4)? };
        let mut out_tensor = unsafe {
            TensorMut(Tensor::new(
                out_ptr,
                [1, 64, 256],
                [16384, 256, 1],
                16384 * 2,
            )?)
        };

        self.dsa_plan.attention(
            dsa_state,
            &DsaAttentionInput {
                q: q_tensor,
                kv_b: Some(kv_b_tensor),
                indices: idx_tensor,
                sinks: None,
                out: &mut out_tensor,
            },
            &stream,
        )?;

        run_linear_bf16(
            &stream,
            blas,
            &self.o_w,
            &self.attn_out_buf,
            &mut self.o_buf,
            (1, 4096, 16384),
        )?;
        run_add(&stream, &self.add, &mut self.x_buf, &self.o_buf, 4096)?;

        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.x_buf,
            &self.post_norm_w,
            &mut self.x_norm_buf,
            (1, 4096),
            self.rms_eps,
        )?;

        let (x_norm_ptr, _) = self.x_norm_buf.device_ptr(&stream);
        let (moe_out_ptr, _) = self.moe_out_buf.device_ptr(&stream);
        let x_norm_tensor = unsafe { Tensor::new(x_norm_ptr, [1, 4096], [4096, 1], 4096 * 2)? };
        let moe_out_tensor =
            unsafe { TensorMut(Tensor::new(moe_out_ptr, [1, 4096], [4096, 1], 4096 * 2)?) };

        self.native_moe.enqueue_route(&stream, x_norm_tensor)?;
        let (ids, _) = self.native_moe.read_route(&stream)?;
        self.last_staged_experts = self.stage_routed_experts(&ids)?;
        self.native_moe
            .run(&stream, x_norm_tensor, &moe_out_tensor)?;
        run_add(&stream, &self.add, &mut self.x_buf, &self.moe_out_buf, 4096)?;

        run_rms_norm(
            &stream,
            &self.rms_norm,
            &self.x_buf,
            &self.head_norm_w,
            &mut self.head_norm_buf,
            (1, 4096),
            self.rms_eps,
        )?;

        let target_head = match head_w {
            Some(h) => h,
            None => self
                .standalone_head
                .as_ref()
                .context("standalone head missing")?,
        };
        run_linear_bf16_to_f32(
            &stream,
            blas,
            target_head,
            &self.head_norm_buf,
            &mut self.logits_buf,
            (1, 154880, 4096),
        )?;

        Ok(())
    }

    // Commits one validated (token, post_norm_hidden) pair at 0-based MTP cache index `pos` (model definition).
    pub(crate) fn commit_kv_device(
        &mut self,
        token: u32,
        target_hidden: &CudaSlice<bf16>,
        hidden_row: usize,
        shared: GlmMtpShared<'_>,
        dsa_state: &mut DsaState,
        pos: usize,
    ) -> Result<()> {
        let stream = self.stream.clone();
        let tok = token as usize;
        let tok_slice = shared.embedding.slice(tok * 4096..(tok + 1) * 4096);
        stream.memcpy_dtod(&tok_slice, &mut self.token_embed_buf)?;
        let hidden_slice = target_hidden.slice(hidden_row * 4096..(hidden_row + 1) * 4096);
        stream.memcpy_dtod(&hidden_slice, &mut self.target_hidden_buf)?;
        self.write_kv_entry(dsa_state, pos, false, shared.blas)
    }

    /// The keys and index rows of the positions from `pos`, as commit_kv_device writes one
    /// position: the token rows of `ids` and the hidden rows.
    pub(crate) fn write_kv_rows(
        &mut self,
        dsa_state: &mut DsaState,
        pos: usize,
        ids: &[u32],
        hidden: &CudaView<bf16>,
        shared: GlmMtpShared<'_>,
    ) -> Result<()> {
        let rows = ids.len();
        let (hidden_dim, latent_dim, index_dim, packed_width) = (
            GlmMtpKvRows::HIDDEN,
            GlmMtpKvRows::LATENT,
            GlmMtpKvRows::INDEX,
            GlmMtpKvRows::PACKED,
        );
        ensure!(
            rows > 0 && rows <= self.kv_rows.rows && hidden.len() == rows * hidden_dim,
            "GLM MTP prefill rows {rows} against a binding of {} rows and {} hidden values",
            self.kv_rows.rows,
            hidden.len()
        );
        let stream = self.stream.clone();
        ensure!(
            shared.embedding.len().is_multiple_of(hidden_dim),
            "the embedding holds {} values, not rows of {hidden_dim}",
            shared.embedding.len()
        );
        let vocab = shared.embedding.len() / hidden_dim;
        let outside = ids.iter().copied().find(|id| *id as usize >= vocab);
        ensure!(
            outside.is_none(),
            "GLM MTP prefill id {:?} is not a row of the embedding's {vocab}",
            outside
        );
        ensure!(
            hidden.device_ptr(&stream).0.is_multiple_of(16),
            "the hidden rows of a GLM MTP prefill batch start at an address that is not a multiple of 16 bytes"
        );
        ensure!(
            Arc::ptr_eq(shared.embedding.context(), stream.context()),
            "the embedding and the GLM MTP runtime are not in one context"
        );
        let rows_i32 = i32::try_from(rows)?;
        {
            let kv = &mut self.kv_rows;
            stream.memcpy_htod(ids, &mut kv.ids.slice_mut(..rows))?;
            unsafe {
                stream
                    .launch_builder(&kv.embed)
                    .arg(shared.embedding)
                    .arg(&kv.ids)
                    .arg(&mut kv.tokens)
                    .arg(&rows_i32)
                    .arg(&(hidden_dim as i32))
                    .launch(crate::backend::gpu::ops::common::flat(rows * hidden_dim))?;
            }
            let rows_dim = |dim: usize| (rows_i32, dim as i32);
            run_rms_norm(
                &stream,
                &self.rms_norm,
                &kv.tokens,
                &self.enorm_w,
                &mut kv.enorm,
                rows_dim(hidden_dim),
                self.rms_eps,
            )?;
            run_rms_norm(
                &stream,
                &self.rms_norm,
                hidden,
                &self.hnorm_w,
                &mut kv.hnorm,
                rows_dim(hidden_dim),
                self.rms_eps,
            )?;
            let halves = Rect {
                rows,
                width: hidden_dim,
                src_pitch: hidden_dim,
                src_col: 0,
                dst_pitch: 2 * hidden_dim,
                dst_col: 0,
            };
            let other_half = Rect {
                dst_col: hidden_dim,
                ..halves
            };
            columns(&stream, &kv.enorm, &mut kv.eh, halves)?;
            columns(&stream, &kv.hnorm, &mut kv.eh, other_half)?;
            run_linear_bf16(
                &stream,
                shared.blas,
                &self.eh_proj_w,
                &kv.eh,
                &mut kv.x,
                (rows, hidden_dim, 2 * hidden_dim),
            )?;
            run_rms_norm(
                &stream,
                &self.rms_norm,
                &kv.x,
                &self.input_norm_w,
                &mut kv.x_norm,
                rows_dim(hidden_dim),
                self.rms_eps,
            )?;
            run_linear_bf16(
                &stream,
                shared.blas,
                &self.kv_a_w,
                &kv.x_norm,
                &mut kv.kv_a,
                (rows, latent_dim, hidden_dim),
            )?;
            run_rms_norm(
                &stream,
                &self.rms_norm,
                &kv.kv_a,
                &self.kv_a_norm_w,
                &mut kv.latent,
                rows_dim(latent_dim),
                self.rms_eps,
            )?;
            let cap = dsa_state.token_ids.len();
            let pos_i32 = i32::try_from(pos)?;
            let cap_i32 = i32::try_from(cap)?;
            let key_count = i32::try_from(
                pos.checked_add(rows)
                    .context("GLM MTP prefill key count overflow")?,
            )?;
            ensure!(
                pos + rows <= cap,
                "GLM MTP prefill keys {key_count} exceed the DSA state's {cap} rows"
            );
            dsa_state.set_meta(
                &stream,
                DsaMeta {
                    prefix: pos_i32,
                    valid_rows: rows_i32,
                    key_count,
                    capacity: cap_i32,
                    first_key: 0,
                    reserved: [0, 0, 0],
                },
            )?;
            run_linear_bf16(
                &stream,
                shared.blas,
                &self.index_wk,
                &kv.x_norm,
                &mut kv.index_k,
                (rows, index_dim, hidden_dim),
            )?;
            run_linear_bf16(
                &stream,
                shared.blas,
                &self.index_gate,
                &kv.x_norm,
                &mut kv.index_g,
                (rows, index_dim, hidden_dim),
            )?;
            self.index_norm.layer_norm(
                &stream,
                heads(&kv.index_k, &stream, 0, rows, 1, index_dim as u32)?,
                view(&self.index_norm_w, &stream, 0, [index_dim as u32], [1])?,
                view(&self.index_norm_b, &stream, 0, [index_dim as u32], [1])?,
                &mut TensorMut(heads(&kv.index_k, &stream, 0, rows, 1, index_dim as u32)?),
                1e-6,
            )?;
            let index = Rect {
                rows,
                width: index_dim,
                src_pitch: index_dim,
                src_col: 0,
                dst_pitch: packed_width,
                dst_col: 0,
            };
            let index_g = Rect {
                dst_col: index_dim,
                ..index
            };
            columns(&stream, &kv.index_k, &mut kv.packed, index)?;
            columns(&stream, &kv.index_g, &mut kv.packed, index_g)?;
        }
        let kv = &self.kv_rows;
        let plan = kv.plan.for_rows(u32::try_from(rows)?)?;
        plan.append(
            dsa_state,
            &DsaAppendInput {
                latent: matrix(&kv.latent, &stream, 0, rows, latent_dim)?,
                packed: matrix(&kv.packed, &stream, 0, rows, packed_width)?,
            },
            &stream,
        )?;
        plan.pool(dsa_state, &self.index_input()?, &stream)?;
        Ok(())
    }

    pub(crate) fn step_draft_device(
        &mut self,
        anchor_token: u32,
        target_hidden: &CudaSlice<bf16>,
        hidden_row: usize,
        shared: GlmMtpShared<'_>,
        dsa_state: &mut DsaState,
        draft_pos: usize,
    ) -> Result<(u32, usize)> {
        let stream = self.stream.clone();
        let tok = anchor_token as usize;
        let tok_slice = shared.embedding.slice(tok * 4096..(tok + 1) * 4096);
        stream.memcpy_dtod(&tok_slice, &mut self.token_embed_buf)?;
        let hidden_slice = target_hidden.slice(hidden_row * 4096..(hidden_row + 1) * 4096);
        stream.memcpy_dtod(&hidden_slice, &mut self.target_hidden_buf)?;

        self.forward_layer45_core(
            dsa_state,
            draft_pos,
            false,
            false,
            shared.blas,
            Some(shared.head),
        )?;

        let id = self.decisions.draft(&stream, &self.logits_buf)?;
        Ok((id, self.last_staged_experts))
    }
}
