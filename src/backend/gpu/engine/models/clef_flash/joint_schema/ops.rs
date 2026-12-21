use super::load::{DecoderWeights, RoutingWeights};
use super::{FF, HEAD_DIM, HEADS, JointPlan, JointRun, SpanMean, WIDTH, mean_span_rows};
use crate::backend::gpu::CudaSlice;
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

pub(super) fn flat(n: usize) -> crate::backend::gpu::LaunchConfig {
    crate::backend::gpu::LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Affine LayerNorm over `[rows, width]` BF16 rows, eps 1e-5.
impl JointRun<'_> {
    pub(super) fn layer_norm(
        &self,
        x: &CudaSlice<bf16>,
        y: &mut CudaSlice<bf16>,
        rows: usize,
        width: usize,
        weight: &Arc<CudaSlice<bf16>>,
        bias: &Arc<CudaSlice<bf16>>,
    ) -> Result<()> {
        let stream = self.stream;
        let common = self.common;
        use crate::backend::gpu::contracts::TensorMut;
        use crate::backend::gpu::contracts::view;
        let span = (rows * width) as u64;
        let xv = view(
            x,
            stream,
            0,
            [1, u32::try_from(rows)?, width as u32],
            [span, width as u64, 1],
        )?;
        let yv = view(
            y,
            stream,
            0,
            [1, u32::try_from(rows)?, width as u32],
            [span, width as u64, 1],
        )?;
        let wv = view(weight, stream, 0, [width as u32], [1])?;
        let bv = view(bias, stream, 0, [width as u32], [1])?;
        common
            .norm
            .layer_norm(stream, xv, wv, bv, &mut TensorMut(yv), 1e-5)
    }

    /// In-place affine LayerNorm; the shared kernel reads each row before it
    /// writes it.
    fn layer_norm_inplace(
        &self,
        buf: &mut CudaSlice<bf16>,
        rows: usize,
        width: usize,
        weight: &Arc<CudaSlice<bf16>>,
        bias: &Arc<CudaSlice<bf16>>,
    ) -> Result<()> {
        let stream = self.stream;
        let common = self.common;
        use crate::backend::gpu::contracts::Tensor;
        use crate::backend::gpu::contracts::TensorMut;
        use crate::backend::gpu::contracts::view;
        let span = (rows * width) as u64;
        let xv = view(
            &*buf,
            stream,
            0,
            [1, u32::try_from(rows)?, width as u32],
            [span, width as u64, 1],
        )?;
        let wv = view(weight, stream, 0, [width as u32], [1])?;
        let bv = view(bias, stream, 0, [width as u32], [1])?;
        let yv = unsafe { Tensor::new(xv.ptr, xv.shape, xv.stride, xv.span_bytes)? };
        common
            .norm
            .layer_norm(stream, xv, wv, bv, &mut TensorMut(yv), 1e-5)
    }

    /// In-place bias add over a flat BF16 buffer: `y[i] += bias[i % width]`.
    pub(super) fn bias_add(
        &self,
        y: &mut CudaSlice<bf16>,
        bias: &Arc<CudaSlice<bf16>>,
        bias_offset: usize,
        width: usize,
    ) -> Result<()> {
        let stream = self.stream;
        let ops = self.ops;
        use crate::backend::gpu::{DevicePtr, DevicePtrMut, PushKernelArg};
        ensure!(
            y.len().is_multiple_of(width) && bias.len() >= bias_offset + width,
            "bias add extent: y={} width={width}",
            y.len()
        );
        let count = y.len();
        let (y_ptr, _guard) = y.device_ptr_mut(stream);
        let b_ptr = bias.device_ptr(stream).0 + (bias_offset * 2) as u64;
        unsafe {
            stream
                .launch_builder(&ops.bias_add)
                .arg(&y_ptr)
                .arg(&b_ptr)
                .arg(&(count as u64))
                .arg(&(width as u32))
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// Erf GELU over a `[rows, width]` BF16 buffer, F32 compute, BF16 round.
    pub(super) fn gelu(&self, x: &mut CudaSlice<bf16>, rows: usize, width: usize) -> Result<()> {
        let stream = self.stream;
        let ops = self.ops;
        use crate::backend::gpu::{DevicePtrMut, PushKernelArg};
        let count = rows * width;
        ensure!(x.len() >= count, "gelu extent");
        let stride = width as u64;
        let (x_ptr, _guard) = x.device_ptr_mut(stream);
        unsafe {
            stream
                .launch_builder(&ops.gelu)
                .arg(&x_ptr)
                .arg(&x_ptr)
                .arg(&(rows as u32))
                .arg(&1u32)
                .arg(&(width as u32))
                .arg(&stride)
                .arg(&stride)
                .arg(&1u64)
                .arg(&stride)
                .arg(&stride)
                .arg(&1u64)
                .arg(&0i32)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// Row gather over `width`-wide BF16 rows: `gathered[r] = src[indices[r]]`.
    pub(super) fn row_gather(
        &self,
        src: &CudaSlice<bf16>,
        indices: &CudaSlice<i32>,
        gathered: &mut CudaSlice<bf16>,
        rows: usize,
        in_rows: usize,
        width: usize,
    ) -> Result<()> {
        let stream = self.stream;
        let ops = self.ops;
        use crate::backend::gpu::{DevicePtr, DevicePtrMut, PushKernelArg};
        ensure!(
            indices.len() == rows && gathered.len() == rows * width && src.len() == in_rows * width,
            "row gather extent"
        );
        unsafe {
            stream
                .launch_builder(&ops.gather)
                .arg(&src.device_ptr(stream).0)
                .arg(&indices.device_ptr(stream).0)
                .arg(&gathered.device_ptr_mut(stream).0)
                .arg(&(rows as u32))
                .arg(&(in_rows as u32))
                .arg(&(width as u32))
                .launch(flat(rows * width))?;
        }
        Ok(())
    }

    /// Per-span row means over `x` with device bounds `begins`/`ends`.
    pub(super) fn span_means(
        &self,
        x: &CudaSlice<bf16>,
        begins: &CudaSlice<i32>,
        ends: &CudaSlice<i32>,
        out: &mut CudaSlice<bf16>,
        spans: usize,
        width: usize,
    ) -> Result<()> {
        mean_span_rows(
            self.stream,
            &self.ops.mean_span,
            SpanMean {
                x,
                begins,
                ends,
                out,
                spans,
                width,
            },
        )
    }
}

/// Elementwise BF16 add: F32 compute, one BF16 round per element.
pub(super) fn add_round(a: &[bf16], b: &[bf16]) -> Result<Vec<bf16>> {
    ensure!(a.len() == b.len(), "add extent");
    Ok(a.iter()
        .zip(b)
        .map(|(x, y)| bf16::from_f32(x.to_f32() + y.to_f32()))
        .collect())
}

/// F32 dot of BF16 vectors.
pub(super) fn dot_f32(a: &[bf16], b: &[bf16]) -> Result<f32> {
    ensure!(a.len() == b.len(), "dot extent");
    Ok(a.iter().zip(b).map(|(x, y)| x.to_f32() * y.to_f32()).sum())
}

/// L2-normalizes one BF16 row: F32 norm and division, BF16 round per element.
pub(super) fn normalize_row(row: &[bf16]) -> Vec<bf16> {
    let norm = row
        .iter()
        .map(|v| {
            let f = v.to_f32();
            f * f
        })
        .sum::<f32>()
        .sqrt()
        .max(1e-12);
    row.iter()
        .map(|v| bf16::from_f32(v.to_f32() / norm))
        .collect()
}

/// Softmax over BF16 scores: F32 max-subtracted exponential, BF16 weights.
pub(super) fn softmax_bf16(scores: &[bf16]) -> Vec<bf16> {
    let m = scores
        .iter()
        .map(|v| v.to_f32())
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|v| (v.to_f32() - m).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| bf16::from_f32(e / sum)).collect()
}

/// The two attention operands of one projection.
struct AttnSides<'a> {
    queries: &'a CudaSlice<bf16>,
    rows: usize,
    keys_values: &'a CudaSlice<bf16>,
    keys: usize,
}

/// The attention projection weights of one routing or decoder sub-layer.
struct AttnWeights {
    in_proj: Arc<CudaSlice<bf16>>,
    in_bias: Arc<CudaSlice<bf16>>,
    out_w: Arc<CudaSlice<bf16>>,
    out_b: Arc<CudaSlice<bf16>>,
}

/// The mutable scratch lanes one attention projection writes.
struct AttnLane<'a> {
    q_proj: &'a mut CudaSlice<bf16>,
    kv_k: &'a mut CudaSlice<bf16>,
    kv_v: &'a mut CudaSlice<bf16>,
    dummy_q: &'a mut CudaSlice<bf16>,
    k_hm: &'a mut CudaSlice<bf16>,
    v_hm: &'a mut CudaSlice<bf16>,
    attn_out: &'a mut CudaSlice<bf16>,
    out: &'a mut CudaSlice<bf16>,
}

impl JointRun<'_> {
    pub(super) fn read(&self, x: &CudaSlice<bf16>) -> Result<Vec<bf16>> {
        Ok(self.stream.clone_dtoh(x)?)
    }

    fn read_rows(&self, x: &CudaSlice<bf16>, elements: usize) -> Result<Vec<bf16>> {
        ensure!(elements <= x.len(), "read extent");
        Ok(self.stream.clone_dtoh(&x.slice(..elements))?)
    }

    pub(super) fn upload(&self, host: &[bf16], dst: &mut CudaSlice<bf16>) -> Result<()> {
        ensure!(host.len() <= dst.len(), "upload extent");
        self.stream
            .memcpy_htod(host, &mut dst.slice_mut(..host.len()))?;
        Ok(())
    }

    pub(super) fn upload_spans(
        &self,
        spans: &[[i32; 2]],
        begins: &mut CudaSlice<i32>,
        ends: &mut CudaSlice<i32>,
    ) -> Result<()> {
        ensure!(
            spans.len() == begins.len() && spans.len() == ends.len(),
            "span buffer extent"
        );
        let b: Vec<i32> = spans.iter().map(|s| s[0]).collect();
        let e: Vec<i32> = spans.iter().map(|s| s[1]).collect();
        self.stream
            .memcpy_htod(&b, &mut begins.slice_mut(..spans.len()))?;
        self.stream
            .memcpy_htod(&e, &mut ends.slice_mut(..spans.len()))?;
        Ok(())
    }

    /// Multi-head attention: in-projection of `queries` `[rows, WIDTH]` and
    /// `keys_values` `[keys, WIDTH]` through the weight row ranges of one
    /// in_proj tensor, the bidirectional D64 kernel, and the output
    /// projection into `lane.out` `[rows, WIDTH]`.
    /// Linear over a contiguous row range of a row-major BF16 weight tensor
    /// through the shared linear_bf16 entry.
    pub(super) fn gemm_rows(
        &self,
        w: &Arc<CudaSlice<bf16>>,
        rows: std::ops::Range<usize>,
        x: &CudaSlice<bf16>,
        y: &mut CudaSlice<bf16>,
        row_count: usize,
        input: usize,
    ) -> Result<()> {
        use crate::backend::gpu::contracts::TensorMut;
        use crate::backend::gpu::contracts::view;
        let wv = view(
            w,
            self.stream,
            rows.start * input,
            [rows.len() as u32, input as u32],
            [input as u64, 1],
        )?;
        let xv = view(
            x,
            self.stream,
            0,
            [row_count as u32, input as u32],
            [input as u64, 1],
        )?;
        let yv = view(
            y,
            self.stream,
            0,
            [row_count as u32, rows.len() as u32],
            [rows.len() as u64, 1],
        )?;
        self.blas.linear_bf16(wv, xv, &mut TensorMut(yv))
    }

    fn mha(
        &self,
        weights: &AttnWeights,
        lane: AttnLane<'_>,
        sides: AttnSides<'_>,
        flash: &mut crate::backend::gpu::ops::attention::flash::Flash,
    ) -> Result<()> {
        use crate::backend::gpu::{DevicePtr, PushKernelArg};
        let AttnSides {
            queries,
            rows,
            keys_values,
            keys,
        } = sides;
        let AttnLane {
            q_proj,
            kv_k,
            kv_v,
            dummy_q,
            k_hm,
            v_hm,
            attn_out,
            out,
        } = lane;
        self.gemm_rows(&weights.in_proj, 0..WIDTH, queries, q_proj, rows, WIDTH)?;
        self.bias_add(q_proj, &weights.in_bias, 0, WIDTH)?;
        self.gemm_rows(
            &weights.in_proj,
            WIDTH..2 * WIDTH,
            keys_values,
            kv_k,
            keys,
            WIDTH,
        )?;
        self.bias_add(kv_k, &weights.in_bias, WIDTH, WIDTH)?;
        self.gemm_rows(
            &weights.in_proj,
            2 * WIDTH..3 * WIDTH,
            keys_values,
            kv_v,
            keys,
            WIDTH,
        )?;
        self.bias_add(kv_v, &weights.in_bias, 2 * WIDTH, WIDTH)?;
        unsafe {
            self.stream
                .launch_builder(&self.ops.pack_split)
                .arg(&kv_k.device_ptr(self.stream).0)
                .arg(&kv_k.device_ptr(self.stream).0)
                .arg(&kv_v.device_ptr(self.stream).0)
                .arg(&dummy_q.device_ptr(self.stream).0)
                .arg(&k_hm.device_ptr(self.stream).0)
                .arg(&v_hm.device_ptr(self.stream).0)
                .arg(&(keys as u32))
                .arg(&(keys as u32))
                .arg(&0u32)
                .arg(&0u32)
                .arg(&(keys as u32))
                .arg(&(WIDTH as u32))
                .arg(&(HEADS as u32))
                .arg(&(HEAD_DIM as u32))
                .launch(flat(keys * WIDTH))?;
        }
        flash.run_masked(crate::backend::gpu::ops::attention::flash::Query {
            q: q_proj,
            q_row_stride: WIDTH,
            k: k_hm,
            v: v_hm,
            out: attn_out,
            shape: crate::backend::gpu::ops::attention::flash::Shape {
                rows,
                start: 0,
                q_heads: HEADS,
                kv_heads: HEADS,
                capacity: keys,
                head_dim: HEAD_DIM,
                causal: false,
                window_left: None,
            },
            keys,
            prefix: None,
            image_blocks: None,
        })?;
        self.gemm_rows(&weights.out_w, 0..WIDTH, attn_out, out, rows, WIDTH)?;
        self.bias_add(out, &weights.out_b, 0, WIDTH)?;
        Ok(())
    }

    /// One evidence routing layer: `out = queries + FF(ff_norm(queries +
    /// attention(q_norm(queries), m_norm(memory))))`, reading
    /// `plan.routing[in_slot]` and writing `plan.routing[1 - in_slot]` over
    /// the raw projected memory in `plan.memory`.
    pub(super) fn routing_layer(
        &self,
        plan: &mut JointPlan,
        layer: usize,
        in_slot: usize,
    ) -> Result<()> {
        let options = plan.options;
        let seq = plan.seq;
        ensure!(in_slot < 2, "routing slot");
        let w = &self.w.routing[layer];
        self.layer_norm(
            &plan.memory,
            &mut plan.memory_normed,
            seq,
            WIDTH,
            &w.memory_norm_w,
            &w.memory_norm_b,
        )?;
        let queries = self.read(&plan.routing[in_slot])?;
        self.layer_norm(
            &plan.routing[in_slot],
            &mut plan.small,
            options,
            WIDTH,
            &w.query_norm_w,
            &w.query_norm_b,
        )?;
        {
            let weights = self.routing_attn(w);
            let lane = AttnLane {
                q_proj: &mut plan.q_proj,
                kv_k: &mut plan.kv_k,
                kv_v: &mut plan.kv_v,
                dummy_q: &mut plan.dummy_q,
                k_hm: &mut plan.k_hm,
                v_hm: &mut plan.v_hm,
                attn_out: &mut plan.attn_out,
                out: &mut plan.proj_out,
            };
            self.mha(
                &weights,
                lane,
                AttnSides {
                    queries: &plan.small,
                    rows: options,
                    keys_values: &plan.memory_normed,
                    keys: seq,
                },
                &mut plan.flash_routing,
            )?;
        }
        let attn = self.read(&plan.proj_out)?;
        let residual = add_round(&queries, &attn)?;
        self.upload(&residual, &mut plan.small)?;
        self.layer_norm_inplace(&mut plan.small, options, WIDTH, &w.ff_norm_w, &w.ff_norm_b)?;
        self.gemm_rows(
            &w.ff0_w,
            0..FF,
            &plan.small,
            &mut plan.ff_hidden,
            options,
            WIDTH,
        )?;
        self.bias_add(&mut plan.ff_hidden, &w.ff0_b, 0, FF)?;
        self.gelu(&mut plan.ff_hidden, options, FF)?;
        self.gemm_rows(
            &w.ff3_w,
            0..WIDTH,
            &plan.ff_hidden,
            &mut plan.small2,
            options,
            FF,
        )?;
        self.bias_add(&mut plan.small2, &w.ff3_b, 0, WIDTH)?;
        let ff = self.read(&plan.small2)?;
        let result = add_round(&residual, &ff)?;
        self.upload(&result, &mut plan.routing[1 - in_slot])?;
        Ok(())
    }

    /// One norm-first decoder layer over `plan.fields` `[questions, WIDTH]`,
    /// updating it in place against the raw projected memory in
    /// `plan.memory`.
    pub(super) fn decoder_layer(&self, plan: &mut JointPlan, layer: usize) -> Result<()> {
        let nq = plan.questions;
        let seq = plan.seq;
        let w = &self.w.decoder[layer];
        ensure!(plan.fields.len() == nq * WIDTH, "decoder extent");
        // Pre-norm branches: x = x + branch(norm(x)).
        self.layer_norm(
            &plan.fields,
            &mut plan.small,
            nq,
            WIDTH,
            &w.norm1_w,
            &w.norm1_b,
        )?;
        {
            let weights = self.decoder_attn(w, false);
            let lane = AttnLane {
                q_proj: &mut plan.q_proj,
                kv_k: &mut plan.kv_k,
                kv_v: &mut plan.kv_v,
                dummy_q: &mut plan.dummy_q,
                k_hm: &mut plan.k_hm,
                v_hm: &mut plan.v_hm,
                attn_out: &mut plan.attn_out,
                out: &mut plan.proj_out,
            };
            self.mha(
                &weights,
                lane,
                AttnSides {
                    queries: &plan.small,
                    rows: nq,
                    keys_values: &plan.small,
                    keys: nq,
                },
                &mut plan.flash_self,
            )?;
        }
        let attn = self.read_rows(&plan.proj_out, nq * WIDTH)?;
        let input = self.read(&plan.fields)?;
        let t = add_round(&input, &attn)?;
        self.upload(&t, &mut plan.fields)?;
        self.layer_norm(
            &plan.fields,
            &mut plan.small,
            nq,
            WIDTH,
            &w.norm2_w,
            &w.norm2_b,
        )?;
        {
            let weights = self.decoder_attn(w, true);
            let lane = AttnLane {
                q_proj: &mut plan.q_proj,
                kv_k: &mut plan.kv_k,
                kv_v: &mut plan.kv_v,
                dummy_q: &mut plan.dummy_q,
                k_hm: &mut plan.k_hm,
                v_hm: &mut plan.v_hm,
                attn_out: &mut plan.attn_out,
                out: &mut plan.proj_out,
            };
            self.mha(
                &weights,
                lane,
                AttnSides {
                    queries: &plan.small,
                    rows: nq,
                    keys_values: &plan.memory,
                    keys: seq,
                },
                &mut plan.flash_cross,
            )?;
        }
        let attn = self.read_rows(&plan.proj_out, nq * WIDTH)?;
        let input = self.read(&plan.fields)?;
        let t = add_round(&input, &attn)?;
        self.upload(&t, &mut plan.fields)?;
        self.layer_norm(
            &plan.fields,
            &mut plan.small,
            nq,
            WIDTH,
            &w.norm3_w,
            &w.norm3_b,
        )?;
        self.gemm_rows(
            &w.linear1_w,
            0..FF,
            &plan.small,
            &mut plan.ff_hidden,
            nq,
            WIDTH,
        )?;
        self.bias_add(&mut plan.ff_hidden, &w.linear1_b, 0, FF)?;
        self.gelu(&mut plan.ff_hidden, nq, FF)?;
        self.gemm_rows(
            &w.linear2_w,
            0..WIDTH,
            &plan.ff_hidden,
            &mut plan.small2,
            nq,
            FF,
        )?;
        self.bias_add(&mut plan.small2, &w.linear2_b, 0, WIDTH)?;
        let ff = self.read_rows(&plan.small2, nq * WIDTH)?;
        let input = self.read(&plan.fields)?;
        let t = add_round(&input, &ff)?;
        self.upload(&t, &mut plan.fields)?;
        Ok(())
    }

    fn routing_attn(&self, w: &RoutingWeights) -> AttnWeights {
        AttnWeights {
            in_proj: w.attn_in_proj.clone(),
            in_bias: w.attn_in_proj_b.clone(),
            out_w: w.attn_out_proj.clone(),
            out_b: w.attn_out_proj_b.clone(),
        }
    }

    fn decoder_attn(&self, w: &DecoderWeights, cross: bool) -> AttnWeights {
        AttnWeights {
            in_proj: if cross {
                w.cross_in_proj.clone()
            } else {
                w.self_in_proj.clone()
            },
            in_bias: if cross {
                w.cross_in_proj_b.clone()
            } else {
                w.self_in_proj_b.clone()
            },
            out_w: if cross {
                w.cross_out_proj.clone()
            } else {
                w.self_out_proj.clone()
            },
            out_b: if cross {
                w.cross_out_proj_b.clone()
            } else {
                w.self_out_proj_b.clone()
            },
        }
    }
}
