use super::{K3Site, Music3Syn, Workspace, bf16_matrix};
use crate::backend::gpu::contracts::{Tensor, TensorMut};
use crate::backend::gpu::{CudaSlice, DevicePtr, DevicePtrMut, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;

impl Music3Syn {
    /// One batched CFG flow call: branch 0 conditions on `cond`, branch 1 on
    /// zeros; both share `x_t` (one weight read per pair). Writes branch
    /// velocities channel-major [in_channels, length] each.
    pub fn flow_velocity_pair(&mut self, ws: &mut Workspace, t: f32, length: usize) -> Result<()> {
        let s = &self.stream;
        let dim = self.spec.flow_dim() as usize;
        let concat_width = self.spec.concat_channels() as usize;
        let channels = self.spec.in_channels as usize;
        let ff = self.spec.flow_ff_inner as usize;
        let fourier_dim = self.spec.fourier_dim as usize;
        let heads = self.spec.flow_heads as usize;
        let head_dim = self.spec.flow_head_dim as usize;
        let rotary_dim = self.spec.rotary_dim as usize;
        let tokens = length + 1;
        let pair_tokens = 2 * tokens;
        ensure!(length <= self.max_length, "flow_velocity_pair length");
        let cond_branch: &CudaSlice<bf16> = &ws.cond;
        let zeros_branch: &CudaSlice<bf16> = &ws.zeros_cond;

        // Branch concat halves into one [2*length, concat_width] buffer.
        // Branch 0 carries ws.cond, branch 1 the zero condition.
        for branch in 0..2 {
            let x_t: &CudaSlice<bf16> = &ws.x;
            let cond_in = if branch == 0 {
                cond_branch
            } else {
                zeros_branch
            };
            let mut hidden = ws.hidden.slice_mut(0..2 * length * concat_width);
            let base = branch * length * concat_width;
            let mut half = hidden.slice_mut(base..base + length * concat_width);
            unsafe {
                s.launch_builder(&self.concat)
                    .arg(x_t)
                    .arg(cond_in)
                    .arg(&mut half)
                    .arg(&(length as i64))
                    .arg(&(channels as i32))
                    .arg(&(dim as i32))
                    .launch(crate::backend::gpu::ops::common::flat(
                        length * concat_width,
                    ))?;
            }
        }
        let hidden_ro = ws.hidden.slice(0..2 * length * concat_width);
        let mut pre = ws.pre.slice_mut(0..2 * length * concat_width);
        self.linear(
            &self.weights.flow.preprocess,
            concat_width,
            concat_width,
            &hidden_ro,
            2 * length,
            &mut pre,
        )?;
        let count_pre = pre.len();
        let hidden_ptr = ws.hidden.device_ptr(s).0;
        let pre_ptr = ws.pre.device_ptr(s).0;
        unsafe {
            s.launch_builder(&self.add_scale)
                .arg(&pre_ptr)
                .arg(&hidden_ptr)
                .arg(&((count_pre) as i64))
                .arg(&1.0f32)
                .launch(crate::backend::gpu::ops::common::flat(count_pre))?;
        }

        // proj_in writes rows 1..=length of each branch token window;
        // row tokens of window 1 is its temb row, not body row 0.
        for branch in 0..2 {
            let pre_branch = ws
                .pre
                .slice(branch * length * concat_width..(branch + 1) * length * concat_width);
            let base = (branch * tokens + 1) * dim;
            let mut wide = ws.wide.slice_mut(base..base + length * dim);
            self.linear(
                &self.weights.flow.proj_in,
                dim,
                concat_width,
                &pre_branch,
                length,
                &mut wide,
            )?;
        }
        let mut fourier = ws.fourier.slice_mut(0..fourier_dim);
        unsafe {
            s.launch_builder(&self.fourier)
                .arg(&t)
                .arg(&self.weights.flow.time_proj)
                .arg(&mut fourier)
                .arg(&((fourier_dim / 2) as u32))
                .launch(crate::backend::gpu::ops::common::flat(fourier_dim / 2))?;
        }
        let fourier_ro = ws.fourier.slice(0..fourier_dim);
        let mut t1 = ws.t1.slice_mut(0..dim);
        self.linear_biased(
            &self.weights.flow.time_l1_w,
            [dim, fourier_dim],
            &fourier_ro,
            1,
            &mut t1,
            &self.weights.flow.time_l1_b,
        )?;
        let t1_ptr = ws.t1.device_ptr(s).0;
        unsafe {
            s.launch_builder(&self.silu)
                .arg(&t1_ptr)
                .arg(&(dim as i64))
                .launch(crate::backend::gpu::ops::common::flat(dim))?;
        }
        let t1_ro = ws.t1.slice(0..dim);
        let mut temb_out = ws.temb.slice_mut(0..dim);
        self.linear_biased(
            &self.weights.flow.time_l2_w,
            [dim, dim],
            &t1_ro,
            1,
            &mut temb_out,
            &self.weights.flow.time_l2_b,
        )?;
        let wide_ptr = ws.wide.device_ptr(s).0;
        let temb_ro = ws.temb.slice(0..dim);
        for branch in 0..2 {
            let base = branch * tokens * dim;
            let mut dst = ws.wide.slice_mut(base..base + dim);
            s.memcpy_dtod(&temb_ro, &mut dst)?;
        }

        for block in &self.weights.flow.blocks {
            self.layernorm(
                wide_ptr,
                &block.norm1_w,
                &block.norm1_b,
                pair_tokens,
                dim,
                ws.norm.device_ptr_mut(s).0,
            )?;
            let norm_ro = ws.norm.slice(0..pair_tokens * dim);
            {
                let mut q = ws.q.slice_mut(0..pair_tokens * dim);
                let mut k = ws.k.slice_mut(0..pair_tokens * dim);
                let mut v = ws.v.slice_mut(0..pair_tokens * dim);
                self.linear(&block.to_q, dim, dim, &norm_ro, pair_tokens, &mut q)?;
                self.linear(&block.to_k, dim, dim, &norm_ro, pair_tokens, &mut k)?;
                self.linear(&block.to_v, dim, dim, &norm_ro, pair_tokens, &mut v)?;
                let cos_ptr = ws.rotary_cos.device_ptr(s).0;
                let sin_ptr = ws.rotary_sin.device_ptr(s).0;
                for buffer in [q.device_ptr(s).0, k.device_ptr(s).0] {
                    for branch in 0..2 {
                        let base = buffer + 2 * (branch * tokens * dim) as u64;
                        unsafe {
                            s.launch_builder(&self.rotary)
                                .arg(&base)
                                .arg(&cos_ptr)
                                .arg(&sin_ptr)
                                .arg(&(tokens as i32))
                                .arg(&(heads as i32))
                                .arg(&(head_dim as i32))
                                .arg(&(rotary_dim as i32))
                                .launch(crate::backend::gpu::ops::common::flat(
                                    tokens * heads * rotary_dim,
                                ))?;
                        }
                    }
                }
                let mut k_layout = ws.ff_buf.slice_mut(0..pair_tokens * dim);
                let mut v_layout = ws.norm.slice_mut(0..pair_tokens * dim);
                for branch in 0..2 {
                    let offset = 2 * (branch * tokens * dim) as u64;
                    let k_src = k.device_ptr(s).0 + offset;
                    let v_src = v.device_ptr(s).0 + offset;
                    let k_dst = k_layout.device_ptr_mut(s).0 + offset;
                    let v_dst = v_layout.device_ptr_mut(s).0 + offset;
                    unsafe {
                        s.launch_builder(&self.pack_heads)
                            .arg(&k_src)
                            .arg(&k_dst)
                            .arg(&(tokens as i64))
                            .arg(&(heads as i64))
                            .arg(&(head_dim as i64))
                            .launch(crate::backend::gpu::ops::common::flat(tokens * dim))?;
                        s.launch_builder(&self.pack_heads)
                            .arg(&v_src)
                            .arg(&v_dst)
                            .arg(&(tokens as i64))
                            .arg(&(heads as i64))
                            .arg(&(head_dim as i64))
                            .launch(crate::backend::gpu::ops::common::flat(tokens * dim))?;
                    }
                }
            }
            for branch in 0..2 {
                let offset = branch * tokens * dim;
                self.attention.run_masked_with_offsets(
                    crate::backend::gpu::ops::attention::flash::Query {
                        q: &ws.q,
                        q_row_stride: dim,
                        k: &ws.ff_buf,
                        v: &ws.norm,
                        out: &mut ws.attn,
                        shape: crate::backend::gpu::ops::attention::flash::Shape {
                            rows: tokens,
                            start: 0,
                            q_heads: heads,
                            kv_heads: heads,
                            capacity: tokens,
                            head_dim,
                            causal: false,
                            window_left: None,
                        },
                        keys: tokens,
                        prefix: None,
                        image_blocks: None,
                    },
                    [offset; 4],
                )?;
            }
            let attn_ro = ws.attn.slice(0..pair_tokens * dim);
            let mut ff_out = ws.ff_out.slice_mut(0..pair_tokens * dim);
            self.linear(&block.to_out, dim, dim, &attn_ro, pair_tokens, &mut ff_out)?;
            let count = pair_tokens * dim;
            let wide2 = ws.wide.device_ptr(s).0;
            let ffo = ws.ff_out.device_ptr(s).0;
            unsafe {
                s.launch_builder(&self.add_scale)
                    .arg(&wide2)
                    .arg(&ffo)
                    .arg(&((count) as i64))
                    .arg(&1.0f32)
                    .launch(crate::backend::gpu::ops::common::flat(count))?;
            }
            self.layernorm(
                wide_ptr,
                &block.norm2_w,
                &block.norm2_b,
                pair_tokens,
                dim,
                ws.norm.device_ptr_mut(s).0,
            )?;
            let norm_ro = ws.norm.slice(0..pair_tokens * dim);
            let mut ff_buf = ws.ff_buf.slice_mut(0..pair_tokens * 2 * ff);
            self.linear_biased(
                &block.ff_in_w,
                [2 * ff, dim],
                &norm_ro,
                pair_tokens,
                &mut ff_buf,
                &block.ff_in_b,
            )?;
            let ffb_ptr = ws.ff_buf.device_ptr(s).0;
            unsafe {
                let gated_ptr = ws.ff_gated.device_ptr_mut(s).0;
                s.launch_builder(&self.silu_mul)
                    .arg(&ffb_ptr)
                    .arg(&gated_ptr)
                    .arg(&(pair_tokens as i64))
                    .arg(&(ff as i32))
                    .arg(&3i32)
                    .launch(crate::backend::gpu::ops::common::flat(pair_tokens * ff))?;
            }
            let gated_ro = ws.ff_gated.slice(0..pair_tokens * ff);
            let mut ff_out2 = ws.ff_out.slice_mut(0..pair_tokens * dim);
            self.linear_biased(
                &block.ff_out_w,
                [dim, ff],
                &gated_ro,
                pair_tokens,
                &mut ff_out2,
                &block.ff_out_b,
            )?;
            let count2 = pair_tokens * dim;
            let ffo2 = ws.ff_out.device_ptr(s).0;
            unsafe {
                s.launch_builder(&self.add_scale)
                    .arg(&wide2)
                    .arg(&ffo2)
                    .arg(&((count2) as i64))
                    .arg(&1.0f32)
                    .launch(crate::backend::gpu::ops::common::flat(count2))?;
            }
        }

        // proj_out over rows 1.. of each branch, postprocess, transpose tail.
        for branch in 0..2 {
            let base = 2 * (branch * tokens * dim + dim) as u64;
            let (wide_body, mut proj_view) = unsafe {
                (
                    Tensor::<bf16, 2>::new(
                        ws.wide.device_ptr(s).0 + base,
                        [length as u32, dim as u32],
                        [dim as u64, 1],
                        (length * dim * 2) as u64,
                    )?,
                    TensorMut(Tensor::<bf16, 2>::new(
                        ws.proj.device_ptr_mut(s).0 + 2 * (branch * length * channels) as u64,
                        [length as u32, channels as u32],
                        [channels as u64, 1],
                        (length * channels * 2) as u64,
                    )?),
                )
            };
            let weight_t = bf16_matrix(&self.weights.flow.proj_out, s, channels, dim)?;
            self.blas.linear_bf16(weight_t, wide_body, &mut proj_view)?;
        }
        let proj_ro = ws.proj.slice(0..2 * length * channels);
        let mut post = ws.post.slice_mut(0..2 * length * channels);
        self.linear(
            &self.weights.flow.postprocess,
            channels,
            channels,
            &proj_ro,
            2 * length,
            &mut post,
        )?;
        let post_ptr = ws.post.device_ptr(s).0;
        let proj_ptr = ws.proj.device_ptr(s).0;
        let v0 = ws.pair_v_c.device_ptr_mut(s).0;
        let v1 = ws.pair_v_u.device_ptr_mut(s).0;
        unsafe {
            s.launch_builder(&self.tail)
                .arg(&post_ptr)
                .arg(&proj_ptr)
                .arg(&v0)
                .arg(&(length as i64))
                .arg(&(channels as i32))
                .launch(crate::backend::gpu::ops::common::flat(channels * length))?;
            s.launch_builder(&self.tail)
                .arg(&(post_ptr + 2 * (length * channels) as u64))
                .arg(&(proj_ptr + 2 * (length * channels) as u64))
                .arg(&v1)
                .arg(&(length as i64))
                .arg(&(channels as i32))
                .launch(crate::backend::gpu::ops::common::flat(channels * length))?;
        }
        Ok(())
    }

    /// Full synthesis: condition encode, 30 Euler steps with the CFG pair
    /// (one batched flow call per step), guided update, then the vocoder.
    /// `initial` is the initial latent [in_channels, length] channel-major;
    /// `audio` receives [2, length * product(upsampling)].
    pub fn synthesize(
        &mut self,
        ws: &mut Workspace,
        condition_input: &CudaSlice<bf16>,
        frames: usize,
        initial: &CudaSlice<bf16>,
        audio: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let s = &self.stream;
        let length = self.spec.latent_length(frames)?;
        ensure!(length <= self.max_length, "length exceeds workspace");
        self.condition_encode(ws, condition_input, frames)?;
        let channels = self.spec.in_channels as usize;
        ensure!(
            initial.len() == channels * length,
            "initial latent extent: got {} elements, in_channels * latent_length = {}",
            initial.len(),
            channels * length
        );
        let sigmas = Self::sigma_schedule(30);
        s.memcpy_dtod(initial, &mut ws.x.slice_mut(0..channels * length))?;
        // Pair k runs at t = sigmas[k] and applies x +=
        // (sigmas[k+1] - sigmas[k]) * guided(v_pair_k), k = 0..30.
        // The transition-29 output is the vocoder latent; no call input
        // of the reference loop observes it.
        for step in 0..30 {
            let t = sigmas[step];
            self.flow_velocity_pair(ws, t, length)?;
            let dt = sigmas[step + 1] - sigmas[step];
            self.guided_euler_update(&mut ws.x, &ws.pair_v_c, &ws.pair_v_u, dt, channels * length)?;
        }
        self.vocoder(ws, length, audio)?;
        Ok(())
    }

    /// Fused guided Euler update over the first `count` elements; the
    /// launch form synthesize and the euler gate share.
    pub(crate) fn guided_euler_update(
        &self,
        x: &mut CudaSlice<bf16>,
        c: &CudaSlice<bf16>,
        u: &CudaSlice<bf16>,
        dt: f32,
        count: usize,
    ) -> Result<()> {
        let s = &self.stream;
        let x_ptr = x.device_ptr_mut(s).0;
        let c_ptr = c.device_ptr(s).0;
        let u_ptr = u.device_ptr(s).0;
        unsafe {
            s.launch_builder(&self.guided_euler)
                .arg(&x_ptr)
                .arg(&c_ptr)
                .arg(&u_ptr)
                .arg(&self.guidance_scale)
                .arg(&dt)
                .arg(&(count as i64))
                .arg(&0i32)
                .arg(&0u64)
                .launch(crate::backend::gpu::ops::common::flat(count))?;
        }
        Ok(())
    }

    /// Latent length for a frame count: int(frames * out_rate * in_hop /
    /// (in_rate * out_hop)), at least 1.
    /// Condition encoder: fused layer softmax-sum, k=3 conv and nearest
    /// upsample. `input` is [frames, layers*cond_hidden], `out`
    /// [latent_length, cond_out].
    pub fn condition_encode(
        &self,
        ws: &mut Workspace,
        input: &CudaSlice<bf16>,
        frames: usize,
    ) -> Result<()> {
        let s = &self.stream;
        let cond_hidden = self.spec.cond_hidden as usize;
        let cond_out = self.spec.cond_out as usize;
        let layers = self.spec.cond_layers as usize;
        let length = self.spec.latent_length(frames)?;
        ensure!(
            input.len() == frames * layers * cond_hidden
                && ws.cond.len() >= length * cond_out
                && ws.cond_fused.len() >= frames * cond_hidden
                && ws.cond_conv.len() >= frames * cond_out,
            "condition_encode extent mismatch"
        );
        unsafe {
            s.launch_builder(&self.cond_sum)
                .arg(input)
                .arg(&self.cond_weights)
                .arg(&self.cond_scale)
                .arg(&mut ws.cond_fused.slice_mut(0..frames * cond_hidden))
                .arg(&(frames as i64))
                .arg(&(layers as i32))
                .arg(&(cond_hidden as i32))
                .launch(crate::backend::gpu::ops::common::flat(frames * cond_hidden))?;
        }
        self.conv1d_k3(K3Site {
            w: &self.weights.cond.proj_w,
            x: &ws.cond_fused,
            rows: frames,
            in_dim: cond_hidden,
            out_dim: cond_out,
            out: &mut ws.cond_conv,
            bias: &self.weights.cond.proj_b,
            padded: &mut ws.cond_pad,
            cols: &mut ws.cond_cols,
        })?;
        let map: Vec<u32> = (0..length)
            .map(|j| u32::try_from(j * frames / length).context("map index overflow"))
            .collect::<Result<_>>()?;
        let d_map = s.clone_htod(&map)?;
        unsafe {
            s.launch_builder(&self.nearest_rows)
                .arg(&ws.cond_conv.slice(0..frames * cond_out))
                .arg(&d_map)
                .arg(&mut ws.cond.slice_mut(0..length * cond_out))
                .arg(&(length as i64))
                .arg(&(cond_out as i64))
                .launch(crate::backend::gpu::ops::common::flat(length * cond_out))?;
        }
        Ok(())
    }
}
