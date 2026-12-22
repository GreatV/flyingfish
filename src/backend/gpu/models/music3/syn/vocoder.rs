use super::{BIAS_MODE, Conv1dSite, K3Site, Music3Syn, Workspace, bf16_bias, bf16_matrix};
use crate::backend::gpu::contracts::{Tensor, TensorMut};
use crate::backend::gpu::{CudaSlice, CudaView, DevicePtr, DevicePtrMut, PushKernelArg};
use anyhow::{Result, ensure};
use half::bf16;

impl Music3Syn {
    /// Conv1d on the published folded [out, in*k] layout: zero-pad,
    /// im2col activations to [rows, in*k], one GEMM, bias.
    fn conv1d(&self, site: Conv1dSite<'_>) -> Result<()> {
        let Conv1dSite {
            w,
            x,
            rows,
            in_dim,
            out_dim,
            out,
            bias,
            dilation,
            padded,
            cols,
        } = site;
        let s = &self.stream;
        let kernel = 7usize;
        let pad = 3 * dilation;
        ensure!(w.len() == out_dim * in_dim * kernel, "conv1d weight extent");
        ensure!(
            padded.len() >= (rows + 2 * pad) * in_dim && cols.len() >= rows * in_dim * kernel,
            "conv1d scratch extent"
        );
        {
            let mut padded = padded.slice_mut(0..(rows + 2 * pad) * in_dim);
            unsafe {
                s.launch_builder(&self.pad_rows_n)
                    .arg(x)
                    .arg(&mut padded)
                    .arg(&(rows as i64))
                    .arg(&(pad as i64))
                    .arg(&(in_dim as i64))
                    .launch(crate::backend::gpu::ops::common::flat(
                        (rows + 2 * pad) * in_dim,
                    ))?;
            }
        }
        {
            let mut cols = cols.slice_mut(0..rows * in_dim * kernel);
            unsafe {
                s.launch_builder(&self.im2col)
                    .arg(&padded.slice(0..(rows + 2 * pad) * in_dim))
                    .arg(&mut cols)
                    .arg(&(rows as i64))
                    .arg(&(in_dim as i32))
                    .arg(&(kernel as i32))
                    .arg(&(dilation as i32))
                    .launch(crate::backend::gpu::ops::common::flat(
                        rows * in_dim * kernel,
                    ))?;
            }
            self.linear_biased_bytes(
                w,
                [out_dim, in_dim * kernel],
                &cols.slice(0..rows * in_dim * kernel),
                rows,
                out,
                bias,
            )?;
        }
        Ok(())
    }

    /// k=3 conv on the published folded [out, in*3] layout (condition
    /// encoder): zero-pad one row each side, im2col, one GEMM.
    pub(super) fn conv1d_k3(&self, site: K3Site<'_>) -> Result<()> {
        let K3Site {
            w: w_bytes,
            x,
            rows,
            in_dim,
            out_dim,
            out,
            bias,
            padded,
            cols,
        } = site;
        let s = &self.stream;
        ensure!(
            w_bytes.len() == out_dim * in_dim * 3 * 2,
            "k3 weight extent"
        );
        let w_tensor = bf16_matrix(w_bytes, s, out_dim, in_dim * 3)?;
        ensure!(
            padded.len() >= (rows + 2) * in_dim && cols.len() >= rows * in_dim * 3,
            "k3 scratch extent"
        );
        {
            let mut padded = padded.slice_mut(0..(rows + 2) * in_dim);
            unsafe {
                s.launch_builder(&self.pad_rows_n)
                    .arg(x)
                    .arg(&mut padded)
                    .arg(&(rows as i64))
                    .arg(&1i64)
                    .arg(&(in_dim as i64))
                    .launch(crate::backend::gpu::ops::common::flat((rows + 2) * in_dim))?;
            }
        }
        {
            let mut cols = cols.slice_mut(0..rows * in_dim * 3);
            unsafe {
                s.launch_builder(&self.im2col)
                    .arg(&padded.slice(0..(rows + 2) * in_dim))
                    .arg(&mut cols)
                    .arg(&(rows as i64))
                    .arg(&(in_dim as i32))
                    .arg(&3i32)
                    .arg(&1i32)
                    .launch(crate::backend::gpu::ops::common::flat(rows * in_dim * 3))?;
            }
        }
        let mut view = TensorMut(unsafe {
            Tensor::new(
                out.device_ptr_mut(s).0,
                [rows as u32, out_dim as u32],
                [out_dim as u64, 1],
                (rows * out_dim * 2) as u64,
            )?
        });
        let x_tensor = unsafe {
            Tensor::<bf16, 2>::new(
                cols.device_ptr(s).0,
                [rows as u32, (in_dim * 3) as u32],
                [(in_dim * 3) as u64, 1],
                (rows * in_dim * 3 * 2) as u64,
            )?
        };
        self.blas.linear_biased(
            w_tensor,
            bf16_bias(bias, s, out_dim)?,
            x_tensor,
            &mut view,
            BIAS_MODE,
        )
    }

    /// One vocoder stream over workspace scratch buffers; the residual
    /// units read the stage input through fresh snake buffers, never the
    /// snake outputs.
    fn vocoder_stream(&self, ws: &mut Workspace, half: usize, length: usize) -> Result<()> {
        let s = &self.stream;
        let streams = self.spec.vocoder_stream_channels() as usize;
        let input_dim = self.spec.decoder_input as usize;
        let hidden = self.spec.decoder_hidden as usize;
        let latent =
            ws.x.slice(half * streams * length..(half + 1) * streams * length);
        unsafe {
            s.launch_builder(&self.transpose)
                .arg(&latent)
                .arg(&mut ws.voc_x.slice_mut(0..length * streams))
                .arg(&(streams as i64))
                .arg(&(length as i64))
                .launch(crate::backend::gpu::ops::common::flat(streams * length))?;
        }
        self.linear_biased(
            &self.weights.vocoder.dec_in_proj_w,
            [input_dim, streams],
            &ws.voc_x.slice(0..length * streams),
            length,
            &mut ws.voc_dec.slice_mut(0..length * input_dim),
            &self.weights.vocoder.dec_in_proj_b,
        )?;
        self.conv1d(Conv1dSite {
            w: &self.vocoder_folds.conv_in_w,
            x: &ws.voc_dec,
            rows: length,
            in_dim: input_dim,
            out_dim: hidden,
            out: &mut ws.voc_cur,
            bias: &self.weights.vocoder.conv_in_b,
            dilation: 1,
            padded: &mut ws.voc_pad,
            cols: &mut ws.voc_cols,
        })?;
        let mut rows = length;
        let mut dim = hidden;
        for (block_index, vb) in self.vocoder_folds.blocks.iter().enumerate() {
            let stride = self.spec.upsampling[block_index] as usize;
            let out_dim = dim / 2;
            let count = rows * dim;
            let cur_ptr = ws.voc_cur.device_ptr_mut(s).0;

            unsafe {
                s.launch_builder(&self.snake_rows)
                    .arg(&cur_ptr)
                    .arg(&self.weights.vocoder.blocks[block_index].snake1_alpha)
                    .arg(&cur_ptr)
                    .arg(&(count as i64))
                    .arg(&(dim as i32))
                    .launch(crate::backend::gpu::ops::common::flat(count))?;
            }
            unsafe {
                s.launch_builder(&self.conv_transpose)
                    .arg(&ws.voc_cur.slice(0..count))
                    .arg(&vb.conv_t_w)
                    .arg(&self.weights.vocoder.blocks[block_index].conv_t_b)
                    .arg(&mut ws.voc_next.slice_mut(0..rows * stride * out_dim))
                    .arg(&(rows as i32))
                    .arg(&(dim as i32))
                    .arg(&(out_dim as i32))
                    .arg(&(2 * stride as i32))
                    .arg(&(stride as i32))
                    .arg(&(stride.div_ceil(2) as i32))
                    .arg(&3i32)
                    .launch(crate::backend::gpu::ops::common::grid(rows * stride, 256))?;
            }
            std::mem::swap(&mut ws.voc_cur, &mut ws.voc_next);
            rows *= stride;
            dim = out_dim;
            for (unit_index, unit) in vb.units.iter().enumerate() {
                let dilation = [1usize, 3, 9][unit_index];
                let count = rows * dim;
                let unit_weights = &self.weights.vocoder.blocks[block_index].units[unit_index];
                let sn1_in = ws.voc_cur.device_ptr(s).0;
                let sn1_out = ws.voc_sn1.device_ptr_mut(s).0;
                unsafe {
                    s.launch_builder(&self.snake_rows)
                        .arg(&sn1_in)
                        .arg(&unit_weights.snake1_alpha)
                        .arg(&sn1_out)
                        .arg(&(count as i64))
                        .arg(&(dim as i32))
                        .launch(crate::backend::gpu::ops::common::flat(count))?;
                }
                self.conv1d(Conv1dSite {
                    w: &unit.c1_w,
                    x: &ws.voc_sn1,
                    rows,
                    in_dim: dim,
                    out_dim: dim,
                    out: &mut ws.voc_conv,
                    bias: &unit_weights.c1_b,
                    dilation,
                    padded: &mut ws.voc_pad,
                    cols: &mut ws.voc_cols,
                })?;
                let conv_ptr = ws.voc_conv.device_ptr(s).0;
                let sn2_out = ws.voc_sn2.device_ptr_mut(s).0;
                unsafe {
                    s.launch_builder(&self.snake_rows)
                        .arg(&conv_ptr)
                        .arg(&unit_weights.snake2_alpha)
                        .arg(&sn2_out)
                        .arg(&(count as i64))
                        .arg(&(dim as i32))
                        .launch(crate::backend::gpu::ops::common::flat(count))?;
                }
                self.linear_biased_bytes(
                    &unit.c2_w,
                    [dim, dim],
                    &ws.voc_sn2.slice(0..count),
                    rows,
                    &mut ws.voc_gated,
                    &unit_weights.c2_b,
                )?;
                let gated_ptr = ws.voc_gated.device_ptr(s).0;
                unsafe {
                    let cur_ptr = ws.voc_cur.device_ptr_mut(s).0;
                    s.launch_builder(&self.add_scale)
                        .arg(&cur_ptr)
                        .arg(&gated_ptr)
                        .arg(&(count as i64))
                        .arg(&1.0f32)
                        .launch(crate::backend::gpu::ops::common::flat(count))?;
                }
            }
        }
        let total = rows;
        let tail = dim;
        ensure!(ws.voc_out.len() >= total, "vocoder output extent");
        let count = total * tail;
        let cur_ptr = ws.voc_cur.device_ptr_mut(s).0;

        unsafe {
            s.launch_builder(&self.snake_rows)
                .arg(&cur_ptr)
                .arg(&self.weights.vocoder.snake_out_alpha)
                .arg(&cur_ptr)
                .arg(&(count as i64))
                .arg(&(tail as i32))
                .launch(crate::backend::gpu::ops::common::flat(count))?;
        }
        self.conv1d(Conv1dSite {
            w: &self.vocoder_folds.conv_out_w,
            x: &ws.voc_cur,
            rows: total,
            in_dim: tail,
            out_dim: 1,
            out: &mut ws.voc_out,
            bias: &self.weights.vocoder.conv_out_b,
            dilation: 1,
            padded: &mut ws.voc_pad,
            cols: &mut ws.voc_cols,
        })?;
        unsafe {
            s.launch_builder(&self.tanh_fn)
                .arg(&mut ws.voc_out.slice_mut(0..total))
                .arg(&(total as i64))
                .launch(crate::backend::gpu::ops::common::flat(total))?;
        }
        Ok(())
    }

    /// Decode both latent halves of ws.x into `out` [2, length * total].
    pub fn vocoder(
        &self,
        ws: &mut Workspace,
        length: usize,
        out: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let streams = self.spec.vocoder_stream_channels() as usize;
        let total: usize = self.spec.upsampling.iter().map(|r| *r as usize).product();
        let channels = self.spec.in_channels as usize;
        ensure!(
            channels == 2 * streams && out.len() == 2 * length * total,
            "vocoder extent mismatch"
        );
        let s = &self.stream;
        for half in 0..2 {
            self.vocoder_stream(ws, half, length)?;
            s.memcpy_dtod(
                &ws.voc_out.slice(0..length * total),
                &mut out.slice_mut(half * length * total..(half + 1) * length * total),
            )?;
        }
        Ok(())
    }

    /// Biased linear for a dense BF16 weight already on device.
    fn linear_biased_bytes(
        &self,
        weight: &CudaSlice<bf16>,
        shape: [usize; 2],
        input: &CudaView<bf16>,
        rows: usize,
        out: &mut CudaSlice<bf16>,
        bias: &CudaSlice<u8>,
    ) -> Result<()> {
        let [out_rows, in_cols] = shape;
        let mut view = TensorMut(unsafe {
            Tensor::new(
                out.device_ptr_mut(&self.stream).0,
                [rows as u32, out_rows as u32],
                [out_rows as u64, 1],
                (rows * out_rows * 2) as u64,
            )?
        });
        let w = unsafe {
            Tensor::<bf16, 2>::new(
                weight.device_ptr(&self.stream).0,
                [out_rows as u32, in_cols as u32],
                [in_cols as u64, 1],
                (out_rows * in_cols * 2) as u64,
            )?
        };
        self.blas.linear_biased(
            w,
            bf16_bias(bias, &self.stream, out_rows)?,
            unsafe {
                Tensor::new(
                    input.device_ptr(&self.stream).0,
                    [rows as u32, in_cols as u32],
                    [in_cols as u64, 1],
                    (rows * in_cols * 2) as u64,
                )?
            },
            &mut view,
            BIAS_MODE,
        )
    }

    pub(super) fn layernorm(
        &self,
        input: u64,
        weight: &CudaSlice<u8>,
        bias: &CudaSlice<u8>,
        rows: usize,
        width: usize,
        out: u64,
    ) -> Result<()> {
        let stride = width as u64;
        unsafe {
            self.stream
                .launch_builder(&self.layernorm)
                .arg(&input)
                .arg(weight)
                .arg(bias)
                .arg(&out)
                .arg(&(rows as u32))
                .arg(&1u32)
                .arg(&(width as u32))
                .arg(&stride)
                .arg(&0u64)
                .arg(&1u64)
                .arg(&stride)
                .arg(&0u64)
                .arg(&1u64)
                .arg(&1.0e-5f32)
                .launch(crate::backend::gpu::ops::common::grid(rows, 256))?;
        }
        Ok(())
    }
}
