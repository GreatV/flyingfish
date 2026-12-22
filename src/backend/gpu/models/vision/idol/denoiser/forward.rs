use super::*;

impl IdolDenoiser {
    fn run_repo_and_block(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut IdolDenoiserWorkspace,
        repo: &IdolRepoLayer,
        block: &IdolUnifiedBlock,
        seq_info: (u32, u32, bool, f32),
    ) -> Result<()> {
        let (batch, seq_len, use_h_mm, qk_scale) = seq_info;
        let rows = batch * seq_len;
        let c = 1024u32;
        let h = 16u32;
        let d = 64u32;
        let r_dim = 128u32;
        let m_dim = 4096u32;
        let h_ptr = if use_h_mm {
            ws.h_mm_f16.device_ptr(s).0
        } else if seq_len == 8192 {
            ws.h_x_f16.device_ptr(s).0
        } else {
            ws.h_cond_f16.device_ptr(s).0
        };
        let norm_f32_ptr = ws.norm_f32.device_ptr(s).0;
        let norm_f16_ptr = ws.norm_f16.device_ptr(s).0;

        self.kernels.launch_ln_f16_to_f32(
            s,
            h_ptr,
            Some(&repo.norm),
            norm_f32_ptr,
            rows,
            1e-5f32,
        )?;
        repo.gate_map.run(
            s,
            blas,
            stage_view(&ws.norm_f32, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.repo_gate_f32, s, [rows, r_dim])?),
        )?;
        repo.content_map.run(
            s,
            blas,
            stage_view(&ws.norm_f32, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.repo_content_f32, s, [rows, r_dim])?),
        )?;
        let repo_elems = i32::try_from(rows * r_dim)?;
        unsafe {
            s.launch_builder(&self.kernels.silu_mul_split_f32)
                .arg(&ws.repo_gate_f32)
                .arg(&ws.repo_content_f32)
                .arg(&ws.repo_gate_f32)
                .arg(&repo_elems)
                .arg(&0i32)
                .launch(grid((repo_elems as usize).div_ceil(256).min(65535), 256))?;
        }
        repo.final_map.run(
            s,
            blas,
            stage_view(&ws.repo_gate_f32, s, [rows, r_dim])?,
            &mut TensorMut(stage_view(&ws.repo_delta_f32, s, [rows, 48])?),
        )?;
        let rope_rows = rows * h;
        unsafe {
            s.launch_builder(&self.kernels.rope_pair_rows_3d)
                .arg(&ws.repo_delta_f32)
                .arg(&repo.freqs)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(h)?)
                .arg(&i32::try_from(d)?)
                .arg(&ws.rotary_f32)
                .launch(grid(
                    (rope_rows as usize * d as usize / 2).div_ceil(256),
                    256,
                ))?;
        }

        if let Some(st) = &block.shift_table {
            let mod_elems = 6144usize;
            for b_idx in 0..batch as usize {
                s.memcpy_dtod(
                    st,
                    &mut ws
                        .block_mod_f16
                        .slice_mut(b_idx * mod_elems..(b_idx + 1) * mod_elems),
                )?;
            }
            let b_mod_ptr = ws.block_mod_f16.device_ptr(s).0;
            let total_mod = i32::try_from(batch * mod_elems as u32)?;
            unsafe {
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&ws.block_mod_f16)
                    .arg(&ws.t_mod_f16)
                    .arg(&total_mod)
                    .launch(grid((total_mod as usize).div_ceil(256), 256))?;
            }
            self.kernels
                .launch_ln_f16(s, h_ptr, None, norm_f16_ptr, rows, 1e-6f32)?;
            let scale_msa_ptr = b_mod_ptr + 1024 * 2;
            let shift_msa_ptr = b_mod_ptr;
            unsafe {
                s.launch_builder(&self.kernels.row_modulate_f16)
                    .arg(&norm_f16_ptr)
                    .arg(&shift_msa_ptr)
                    .arg(&scale_msa_ptr)
                    .arg(&0u64)
                    .arg(&norm_f16_ptr)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&batch)
                    .launch(row_grid(rows, c))?;
            }
        } else {
            self.kernels.launch_ln_f16(
                s,
                h_ptr,
                block.norm1.as_ref(),
                norm_f16_ptr,
                rows,
                1e-6f32,
            )?;
        }

        block.qkv.run_f16(
            s,
            blas,
            &self.kernels.bias_f16,
            stage_view(&ws.norm_f16, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.qkv_f16, s, [rows, 3 * c])?),
        )?;
        let unpack_total = u64::from(rows) * u64::from(c);
        unsafe {
            s.launch_builder(&self.kernels.qkv_unpack_hm_f16)
                .arg(&ws.qkv_f16)
                .arg(&ws.q_f16)
                .arg(&ws.attn_out_f16)
                .arg(&ws.v_hm_f16)
                .arg(&batch)
                .arg(&seq_len)
                .arg(&h)
                .arg(&d)
                .arg(&3i32)
                .launch(grid(unpack_total.div_ceil(256).min(65535) as usize, 256))?;
            s.launch_builder(&self.kernels.rope_pair_tail_f16)
                .arg(&ws.q_f16)
                .arg(&ws.rotary_f32)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(h)?)
                .arg(&i32::try_from(d)?)
                .arg(&i32::try_from(d)?)
                .arg(&i32::try_from(h)?)
                .launch(grid(
                    (rope_rows as usize * d as usize / 2).div_ceil(256),
                    256,
                ))?;
            s.launch_builder(&self.kernels.rope_pair_tail_f16)
                .arg(&ws.attn_out_f16)
                .arg(&ws.rotary_f32)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(h)?)
                .arg(&i32::try_from(d)?)
                .arg(&i32::try_from(d)?)
                .arg(&i32::try_from(h)?)
                .launch(grid(
                    (rope_rows as usize * d as usize / 2).div_ceil(256),
                    256,
                ))?;
            s.launch_builder(&self.kernels.l2_norm_scale_f16)
                .arg(&ws.q_f16)
                .arg(&block.q_norm)
                .arg(&ws.q_f16)
                .arg(&rows)
                .arg(&h)
                .arg(&d)
                .arg(&qk_scale)
                .arg(&1e-12f32)
                .arg(&0u32)
                .launch(grid(rope_rows as usize, 64))?;
            s.launch_builder(&self.kernels.l2_norm_scale_f16)
                .arg(&ws.attn_out_f16)
                .arg(&block.k_norm)
                .arg(&ws.k_hm_f16)
                .arg(&rows)
                .arg(&h)
                .arg(&d)
                .arg(&qk_scale)
                .arg(&1e-12f32)
                .arg(&seq_len)
                .launch(grid(rope_rows as usize, 64))?;
        }

        let slice_elems = (seq_len as usize) * (c as usize);
        for b_idx in 0..batch {
            let start = (b_idx as usize) * slice_elems;
            let end = start + slice_elems;
            let q_view = ws.q_f16.slice(start..end);
            let k_view = ws.k_hm_f16.slice(start..end);
            let v_view = ws.v_hm_f16.slice(start..end);
            let mut o_view = ws.attn_out_f16.slice_mut(start..end);
            ws.prefill_f16.run_f16(
                &q_view,
                c as usize,
                &k_view,
                &v_view,
                &mut o_view,
                (seq_len as usize, seq_len as usize, seq_len as usize),
            )?;
        }

        block.out.run_f16(
            s,
            blas,
            &self.kernels.bias_f16,
            stage_view(&ws.attn_out_f16, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.proj_out_f16, s, [rows, c])?),
        )?;

        if block.shift_table.is_some() {
            let b_mod_ptr = ws.block_mod_f16.device_ptr(s).0;
            let gate_msa_ptr = b_mod_ptr + 2 * 1024 * 2;
            unsafe {
                s.launch_builder(&self.kernels.row_gated_add_f16)
                    .arg(&h_ptr)
                    .arg(&ws.proj_out_f16)
                    .arg(&gate_msa_ptr)
                    .arg(&0u64)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&batch)
                    .launch(row_grid(rows, c))?;
            }
            self.kernels
                .launch_ln_f16(s, h_ptr, None, norm_f16_ptr, rows, 1e-6f32)?;
            let shift_mlp_ptr = b_mod_ptr + 3 * 1024 * 2;
            let scale_mlp_ptr = b_mod_ptr + 4 * 1024 * 2;
            unsafe {
                s.launch_builder(&self.kernels.row_modulate_f16)
                    .arg(&norm_f16_ptr)
                    .arg(&shift_mlp_ptr)
                    .arg(&scale_mlp_ptr)
                    .arg(&0u64)
                    .arg(&norm_f16_ptr)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&batch)
                    .launch(row_grid(rows, c))?;
            }
        } else {
            let total_elems = i32::try_from(rows * c)?;
            unsafe {
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&h_ptr)
                    .arg(&ws.proj_out_f16)
                    .arg(&total_elems)
                    .launch(grid((total_elems as usize).div_ceil(256).min(65535), 256))?;
            }
            self.kernels.launch_ln_f16(
                s,
                h_ptr,
                block.norm2.as_ref(),
                norm_f16_ptr,
                rows,
                1e-6f32,
            )?;
        }

        block.mlp0.run_f16(
            s,
            blas,
            &self.kernels.bias_f16,
            stage_view(&ws.norm_f16, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.mlp_fc1_f16, s, [rows, m_dim])?),
        )?;
        let mlp_elems = u64::from(rows) * u64::from(m_dim);
        unsafe {
            s.launch_builder(&self.kernels.gelu_f16)
                .arg(&ws.mlp_fc1_f16)
                .arg(&ws.mlp_fc1_f16)
                .arg(&u32::try_from(mlp_elems)?)
                .arg(&1u32)
                .arg(&1u32)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1i32)
                .launch(grid(mlp_elems.div_ceil(256).min(65535) as usize, 256))?;
        }
        block.mlp2.run_f16(
            s,
            blas,
            &self.kernels.bias_f16,
            stage_view(&ws.mlp_fc1_f16, s, [rows, m_dim])?,
            &mut TensorMut(stage_view(&ws.mlp_fc2_f16, s, [rows, c])?),
        )?;
        if block.shift_table.is_some() {
            let b_mod_ptr = ws.block_mod_f16.device_ptr(s).0;
            let gate_mlp_ptr = b_mod_ptr + 5 * 1024 * 2;
            unsafe {
                s.launch_builder(&self.kernels.row_gated_add_f16)
                    .arg(&h_ptr)
                    .arg(&ws.mlp_fc2_f16)
                    .arg(&gate_mlp_ptr)
                    .arg(&0u64)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&batch)
                    .launch(row_grid(rows, c))?;
            }
        } else {
            let total_elems = i32::try_from(rows * c)?;
            unsafe {
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&h_ptr)
                    .arg(&ws.mlp_fc2_f16)
                    .arg(&total_elems)
                    .launch(grid((total_elems as usize).div_ceil(256).min(65535), 256))?;
            }
        }
        Ok(())
    }

    pub fn forward_batch(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut IdolDenoiserWorkspace,
        batch: usize,
        t_val: f32,
        qk_scale: f32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(
            batch >= 1 && batch <= ws.cfg_batch,
            "invalid batch {batch} for ws.cfg_batch={}",
            ws.cfg_batch
        );
        ensure!(
            t_val.is_finite() && qk_scale.is_finite() && qk_scale > 0.0,
            "invalid denoiser scalar t_val={t_val} qk_scale={qk_scale}"
        );
        let b = batch as u32;
        let l_lat = 8192u32;
        let l_cond = 4101u32;
        let l_cam = 1u32;
        let l_mm = l_lat + l_cond + l_cam;
        let c = 1024u32;
        let cond_key = (batch, qk_scale.to_bits());
        let recompute_cond = ws.cond_ready != Some(cond_key);

        self.input_layer.run(
            s,
            blas,
            stage_view(&ws.latent_in_f32, s, [b * l_lat, 16])?,
            &mut TensorMut(stage_view(&ws.h_f32_scratch, s, [b * l_lat, c])?),
        )?;
        let lat_elems = b * l_lat * c;
        let pe_elems = i32::try_from(l_lat * c)?;
        let hx_ptr = ws.h_x_f16.device_ptr(s).0;
        unsafe {
            s.launch_builder(&self.kernels.downcast_f32_to_f16)
                .arg(&ws.h_f32_scratch)
                .arg(&ws.h_x_f16)
                .arg(&lat_elems)
                .launch(grid((lat_elems as usize).div_ceil(256).min(65535), 256))?;
            for b_idx in 0..b {
                let dst_ptr = hx_ptr + u64::from(b_idx * l_lat * c) * 2;
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&dst_ptr)
                    .arg(&self.pos_pe_f16)
                    .arg(&pe_elems)
                    .launch(grid((pe_elems as usize).div_ceil(256).min(65535), 256))?;
            }
        }

        if recompute_cond {
            ws.cond_ready = None;
            self.cond_embedder.run(
                s,
                blas,
                stage_view(&ws.cond_f1_in_f32, s, [b * l_cond, 1280])?,
                &mut TensorMut(stage_view(&ws.h_f32_scratch, s, [b * l_cond, c])?),
            )?;
            self.cond_embedder2.run(
                s,
                blas,
                stage_view(&ws.cond_f2_in_f32, s, [b * l_cond, 128])?,
                &mut TensorMut(stage_view(&ws.h_f32_aux, s, [b * l_cond, c])?),
            )?;
            let cond_elems = b * l_cond * c;
            unsafe {
                s.launch_builder(&self.kernels.add_scale_f32)
                    .arg(&ws.h_f32_scratch)
                    .arg(&ws.h_f32_aux)
                    .arg(&i64::from(cond_elems))
                    .arg(&1.0f32)
                    .launch(grid((cond_elems as usize).div_ceil(256), 256))?;
                s.launch_builder(&self.kernels.downcast_f32_to_f16)
                    .arg(&ws.h_f32_scratch)
                    .arg(&ws.h_cond_f16)
                    .arg(&cond_elems)
                    .launch(grid((cond_elems as usize).div_ceil(256).min(65535), 256))?;
            }
        }

        s.memcpy_htod(&vec![t_val; batch], &mut ws.t_in_f32.slice_mut(0..batch))?;
        unsafe {
            s.launch_builder(&self.kernels.sinusoidal_f32)
                .arg(&ws.t_in_f32)
                .arg(&self.t_freqs)
                .arg(&ws.t_sin_f32)
                .arg(&b)
                .arg(&128u32)
                .arg(&0i32)
                .launch(grid((b as usize * 128).div_ceil(256), 256))?;
        }
        self.t_mlp0.run(
            s,
            blas,
            stage_view(&ws.t_sin_f32, s, [b, 256])?,
            &mut TensorMut(stage_view(&ws.t_mlp0_f32, s, [b, c])?),
        )?;
        unsafe {
            s.launch_builder(&self.kernels.silu_row_f32)
                .arg(&ws.t_mlp0_f32)
                .arg(&0u64)
                .arg(&ws.t_mlp0_f32)
                .arg(&(b * c))
                .arg(&c)
                .launch(grid((b * c).div_ceil(256) as usize, 256))?;
        }
        self.t_mlp2.run(
            s,
            blas,
            stage_view(&ws.t_mlp0_f32, s, [b, c])?,
            &mut TensorMut(stage_view(&ws.t_emb_f32, s, [b, c])?),
        )?;
        s.memcpy_dtod(
            &ws.t_emb_f32.slice(0..batch * c as usize),
            &mut ws.t_mlp0_f32.slice_mut(0..batch * c as usize),
        )?;
        unsafe {
            s.launch_builder(&self.kernels.silu_row_f32)
                .arg(&ws.t_mlp0_f32)
                .arg(&0u64)
                .arg(&ws.t_mlp0_f32)
                .arg(&(b * c))
                .arg(&c)
                .launch(grid((b * c).div_ceil(256) as usize, 256))?;
        }
        self.adaln_modulation.run(
            s,
            blas,
            stage_view(&ws.t_mlp0_f32, s, [b, c])?,
            &mut TensorMut(stage_view(&ws.t_mod_f32, s, [b, 6144])?),
        )?;
        let mod_total = b * 6144;
        unsafe {
            s.launch_builder(&self.kernels.downcast_f32_to_f16)
                .arg(&ws.t_mod_f32)
                .arg(&ws.t_mod_f16)
                .arg(&mod_total)
                .launch(grid((mod_total as usize).div_ceil(256), 256))?;
        }

        for (repo, blk) in self.noise_repo_layers.iter().zip(&self.noise_refiner) {
            self.run_repo_and_block(s, blas, ws, repo, blk, (b, l_lat, false, qk_scale))?;
        }
        if recompute_cond {
            for (repo, blk) in self.context_repo_layers.iter().zip(&self.context_refiner) {
                self.run_repo_and_block(s, blas, ws, repo, blk, (b, l_cond, false, qk_scale))?;
            }
            ws.cond_ready = Some(cond_key);
        }

        self.cam_mlp0.run(
            s,
            blas,
            stage_view(&ws.camera_in_f32, s, [b * l_cam, 5])?,
            &mut TensorMut(stage_view(&ws.h_f32_scratch, s, [b * l_cam, c])?),
        )?;
        let cam_elems = u64::from(b * l_cam * c);
        let cam_elems_u32 = b * l_cam * c;
        unsafe {
            s.launch_builder(&self.kernels.gelu_f32)
                .arg(&ws.h_f32_scratch)
                .arg(&ws.h_f32_scratch)
                .arg(&u32::try_from(cam_elems)?)
                .arg(&1u32)
                .arg(&1u32)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1i32)
                .launch(grid((cam_elems as usize).div_ceil(256), 256))?;
        }
        self.cam_mlp2.run(
            s,
            blas,
            stage_view(&ws.h_f32_scratch, s, [b * l_cam, c])?,
            &mut TensorMut(stage_view(&ws.h_f32_aux, s, [b * l_cam, c])?),
        )?;
        unsafe {
            s.launch_builder(&self.kernels.downcast_f32_to_f16)
                .arg(&ws.h_f32_aux)
                .arg(&ws.h_cam_f16)
                .arg(&cam_elems_u32)
                .launch(grid((cam_elems_u32 as usize).div_ceil(256), 256))?;
        }

        for b_idx in 0..batch {
            let mm_base = b_idx * (l_mm as usize) * (c as usize);
            let x_len = (l_lat as usize) * (c as usize);
            let cond_len = (l_cond as usize) * (c as usize);
            let cam_len = (l_cam as usize) * (c as usize);
            s.memcpy_dtod(
                &ws.h_x_f16.slice(b_idx * x_len..(b_idx + 1) * x_len),
                &mut ws.h_mm_f16.slice_mut(mm_base..mm_base + x_len),
            )?;
            s.memcpy_dtod(
                &ws.h_cond_f16
                    .slice(b_idx * cond_len..(b_idx + 1) * cond_len),
                &mut ws
                    .h_mm_f16
                    .slice_mut(mm_base + x_len..mm_base + x_len + cond_len),
            )?;
            s.memcpy_dtod(
                &ws.h_cam_f16.slice(b_idx * cam_len..(b_idx + 1) * cam_len),
                &mut ws
                    .h_mm_f16
                    .slice_mut(mm_base + x_len + cond_len..mm_base + x_len + cond_len + cam_len),
            )?;
        }

        for (repo, blk) in self.repo_layers.iter().zip(&self.blocks) {
            self.run_repo_and_block(s, blas, ws, repo, blk, (b, l_mm, true, qk_scale))?;
        }

        for b_idx in 0..batch {
            let mm_base = b_idx * (l_mm as usize) * (c as usize);
            let x_len = (l_lat as usize) * (c as usize);
            let cond_len = (l_cond as usize) * (c as usize);
            let cam_len = (l_cam as usize) * (c as usize);
            s.memcpy_dtod(
                &ws.h_mm_f16.slice(mm_base..mm_base + x_len),
                &mut ws.h_x_f16.slice_mut(b_idx * x_len..(b_idx + 1) * x_len),
            )?;
            s.memcpy_dtod(
                &ws.h_mm_f16
                    .slice(mm_base + x_len + cond_len..mm_base + x_len + cond_len + cam_len),
                &mut ws
                    .h_cam_f16
                    .slice_mut(b_idx * cam_len..(b_idx + 1) * cam_len),
            )?;
        }

        let hx_f16_ptr = ws.h_x_f16.device_ptr(s).0;
        let hcam_f16_ptr = ws.h_cam_f16.device_ptr(s).0;
        let hx_f32_ptr = ws.h_f32_scratch.device_ptr(s).0;
        let hcam_f32_ptr = ws.h_f32_aux.device_ptr(s).0;
        self.kernels
            .launch_ln_f16_to_f32(s, hx_f16_ptr, None, hx_f32_ptr, b * l_lat, 1e-5f32)?;
        self.kernels.launch_ln_f16_to_f32(
            s,
            hcam_f16_ptr,
            None,
            hcam_f32_ptr,
            b * l_cam,
            1e-5f32,
        )?;

        for b_idx in 0..batch {
            let dst_base = b_idx * 2048;
            s.memcpy_dtod(
                &self.shift_table,
                &mut ws.final_mod_f32.slice_mut(dst_base..dst_base + 2048),
            )?;
            let temb_slice = ws.t_emb_f32.slice(b_idx * 1024..(b_idx + 1) * 1024);
            let temb_ptr = temb_slice.device_ptr(s).0;
            let fmod_ptr = ws.final_mod_f32.device_ptr(s).0 + (dst_base * 4) as u64;
            let fmod_ptr2 = fmod_ptr + 1024 * 4;
            let c_i32 = 1024i32;
            unsafe {
                s.launch_builder(&self.kernels.add_scale_f32)
                    .arg(&fmod_ptr)
                    .arg(&temb_ptr)
                    .arg(&i64::from(c_i32))
                    .arg(&1.0f32)
                    .launch(grid(4, 256))?;
                s.launch_builder(&self.kernels.add_scale_f32)
                    .arg(&fmod_ptr2)
                    .arg(&temb_ptr)
                    .arg(&i64::from(c_i32))
                    .arg(&1.0f32)
                    .launch(grid(4, 256))?;
            }
        }
        let fmod_base = ws.final_mod_f32.device_ptr(s).0;
        let shift_ptr = fmod_base;
        let scale_ptr = fmod_base + 1024 * 4;
        unsafe {
            s.launch_builder(&self.kernels.row_modulate_f32)
                .arg(&hx_f32_ptr)
                .arg(&shift_ptr)
                .arg(&scale_ptr)
                .arg(&0u64)
                .arg(&hx_f32_ptr)
                .arg(&(b * l_lat))
                .arg(&c)
                .arg(&2048u64)
                .arg(&b)
                .launch(row_grid(b * l_lat, c))?;
            s.launch_builder(&self.kernels.row_modulate_f32)
                .arg(&hcam_f32_ptr)
                .arg(&shift_ptr)
                .arg(&scale_ptr)
                .arg(&0u64)
                .arg(&hcam_f32_ptr)
                .arg(&(b * l_cam))
                .arg(&c)
                .arg(&2048u64)
                .arg(&b)
                .launch(row_grid(b * l_cam, c))?;
        }

        self.out_layer.run(
            s,
            blas,
            stage_view(&ws.h_f32_scratch, s, [b * l_lat, c])?,
            &mut TensorMut(stage_view(&ws.v_latent_out_f32, s, [b * l_lat, 16])?),
        )?;
        self.cam_out_layer.run(
            s,
            blas,
            stage_view(&ws.h_f32_aux, s, [b * l_cam, c])?,
            &mut TensorMut(stage_view(&ws.v_camera_out_f32, s, [b * l_cam, 5])?),
        )?;

        let v_lat = s.clone_dtoh(&ws.v_latent_out_f32.slice(0..batch * 8192 * 16))?;
        let v_cam = s.clone_dtoh(&ws.v_camera_out_f32.slice(0..batch * 5))?;
        Ok((v_lat, v_cam))
    }
}
