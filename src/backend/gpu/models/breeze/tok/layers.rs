use super::{
    CODE_DIM, Causal, ConvNext, FRAME_SAMPLES, HEAD_DIM, HEADS, HIDDEN, LATENT, LN_EPS, MLP, Op,
    Q_WIDTH, RMS_EPS, Snake, Tokenizer, Trans, Unit, VOCAB, WINDOW, Work,
};
use crate::backend::gpu::contracts::{Tensor, TensorMut, spans_disjoint, view};
use crate::backend::gpu::ops::attention::flash::F32Mask;
use crate::backend::gpu::ops::blas::{linear_f32_on, linear_f32_tf32_on};
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use anyhow::{Context, Result, ensure};

pub(super) fn dev<T>(slice: &CudaSlice<T>, stream: &CudaStream) -> u64
where
    T: cudarc::driver::DeviceRepr,
{
    slice.device_ptr(stream).0
}

fn fits(buf: &CudaSlice<f32>, rows: usize, cols: usize) -> Result<()> {
    let n = rows.checked_mul(cols).context("activation size")?;
    ensure!(n <= buf.len() && rows > 0 && cols > 0, "activation size");
    Ok(())
}

fn gemm(
    op: &mut Op<'_>,
    weight: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<()> {
    fits(weight, out_dim, in_dim)?;
    fits(x, rows, in_dim)?;
    fits(y, rows, out_dim)?;
    let stream = op.stream;
    let blas = op.blas;
    let w = view(
        weight,
        stream,
        0,
        [u32::try_from(out_dim)?, u32::try_from(in_dim)?],
        [in_dim as u64, 1],
    )?;
    let input = view(
        x,
        stream,
        0,
        [u32::try_from(rows)?, u32::try_from(in_dim)?],
        [in_dim as u64, 1],
    )?;
    let mut output = TensorMut(view(
        y,
        stream,
        0,
        [u32::try_from(rows)?, u32::try_from(out_dim)?],
        [out_dim as u64, 1],
    )?);
    linear_f32_on(blas, w, input, &mut output)?;
    op.tick();
    Ok(())
}

fn row_bias(
    op: &mut Op<'_>,
    y: &CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    rows: usize,
    width: usize,
) -> Result<()> {
    fits(y, rows, width)?;
    bias_at(op, &op.kernels.bias, bias, dev(y, op.stream), rows, width)
}

fn bias_at(
    op: &mut Op<'_>,
    kernel: &CudaFunction,
    bias: &CudaSlice<f32>,
    yp: u64,
    rows: usize,
    width: usize,
) -> Result<()> {
    ensure!(bias.len() >= width, "bias width");
    let rows_u = u32::try_from(rows)?;
    let width_u = u32::try_from(width)?;
    let count = rows_u.checked_mul(width_u).context("bias count")? as usize;
    let bp = dev(bias, op.stream);
    unsafe {
        op.stream
            .launch_builder(kernel)
            .arg(&yp)
            .arg(&bp)
            .arg(&yp)
            .arg(&rows_u)
            .arg(&width_u)
            .launch(ops::flat(count))?;
    }
    op.tick();
    Ok(())
}

fn gemm_bias(
    op: &mut Op<'_>,
    weight: &CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: usize,
    dims: (usize, usize),
) -> Result<()> {
    let (out_dim, in_dim) = dims;
    gemm(op, weight, x, y, rows, out_dim, in_dim)?;
    row_bias(op, y, bias, rows, out_dim)
}

fn rms(
    op: &mut Op<'_>,
    x: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: i32,
    width: i32,
) -> Result<()> {
    fits(x, rows as usize, width as usize)?;
    fits(y, rows as usize, width as usize)?;
    ensure!(weight.len() >= width as usize, "rms width");
    let xp = dev(x, op.stream);
    let wp = dev(weight, op.stream);
    let yp = dev(y, op.stream);
    let width_u = u32::try_from(width)?;
    let scale_stride = 1u32;
    let bf16 = 0u64;
    unsafe {
        op.stream
            .launch_builder(&op.kernels.rms)
            .arg(&xp)
            .arg(&wp)
            .arg(&scale_stride)
            .arg(&yp)
            .arg(&bf16)
            .arg(&width_u)
            .arg(&RMS_EPS)
            .launch(ops::grid(rows as usize, 256))?;
    }
    op.tick();
    Ok(())
}

fn causal(op: &mut Op<'_>, conv: &Causal, x: u64, y: u64, rows: i32, residual: u64) -> Result<()> {
    ensure!(rows > 0, "causal rows");
    if conv.taps {
        return causal_taps(op, conv, (x, y, residual), usize::try_from(rows)?);
    }
    let y_blocks = u32::try_from(conv.out_dim)?.div_ceil(256);
    let wp = dev(&conv.weight, op.stream);
    let bp = dev(&conv.bias, op.stream);
    let grid = LaunchConfig {
        grid_dim: (u32::try_from(rows)?, y_blocks, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        op.stream
            .launch_builder(&op.kernels.causal)
            .arg(&x)
            .arg(&wp)
            .arg(&bp)
            .arg(&residual)
            .arg(&y)
            .arg(&rows)
            .arg(&conv.in_dim)
            .arg(&conv.out_dim)
            .arg(&conv.kernel)
            .arg(&conv.dilation)
            .arg(&conv.groups)
            .launch(grid)?;
    }
    op.tick();
    Ok(())
}

/// Rows `[rows, width]` of F32 at `ptr`, `pitch` elements apart.
fn rows_view(ptr: u64, rows: usize, width: usize, pitch: usize) -> Result<Tensor<f32, 2>> {
    let elements = (rows - 1)
        .checked_mul(pitch)
        .and_then(|extent| extent.checked_add(width))
        .context("row view extent")?;
    unsafe {
        Tensor::new(
            ptr,
            [u32::try_from(rows)?, u32::try_from(width)?],
            [u64::try_from(pitch)?, 1],
            u64::try_from(elements * 4)?,
        )
    }
}

fn causal_output_extent(conv: &Causal, rows: usize) -> Result<(u32, u32)> {
    let width = u32::try_from(conv.out_dim)?;
    let count = u32::try_from(rows)?
        .checked_mul(width)
        .context("causal output extent")?;
    ensure!(
        count > 0 && conv.bias.len() >= width as usize,
        "causal bias extent"
    );
    Ok((width, count))
}

/// The shift-zero tap overwrites the destination. Later taps accumulate in descending tap order.
fn accumulate_causal_taps(
    op: &mut Op<'_>,
    conv: &Causal,
    x: u64,
    y: u64,
    rows: usize,
) -> Result<()> {
    let input = usize::try_from(conv.in_dim)?;
    let output = usize::try_from(conv.out_dim)?;
    let kernel = usize::try_from(conv.kernel)?;
    let dilation = usize::try_from(conv.dilation)?;
    for k in (0..kernel).rev() {
        let shift = (kernel - 1 - k) * dilation;
        if shift >= rows {
            break;
        }
        let weight = view(
            &conv.weight,
            op.stream,
            k * output * input,
            [u32::try_from(output)?, u32::try_from(input)?],
            [input as u64, 1],
        )?;
        let source = rows_view(x, rows - shift, input, input)?;
        let target = y + u64::try_from(shift * output * 4)?;
        let mut target = TensorMut(rows_view(target, rows - shift, output, output)?);
        linear_f32_tf32_on(op.blas, weight, source, &mut target, shift > 0)?;
        op.tick();
    }
    Ok(())
}

fn causal_taps(
    op: &mut Op<'_>,
    conv: &Causal,
    (x, y, residual): (u64, u64, u64),
    rows: usize,
) -> Result<()> {
    let (width, count) = causal_output_extent(conv, rows)?;
    if residual != 0 {
        let bytes = u64::from(count) * size_of::<f32>() as u64;
        ensure!(
            spans_disjoint(y, bytes, residual, bytes)?,
            "causal output overlaps residual"
        );
    }
    accumulate_causal_taps(op, conv, x, y, rows)?;
    if residual == 0 {
        return bias_at(op, &op.kernels.bias, &conv.bias, y, rows, width as usize);
    }
    unsafe {
        op.stream
            .launch_builder(&op.kernels.bias_residual)
            .arg(&y)
            .arg(&conv.bias)
            .arg(&residual)
            .arg(&u64::from(count))
            .arg(&width)
            .arg(&1u64)
            .launch(ops::flat(count as usize))?;
    }
    op.tick();
    Ok(())
}

/// Tap `j` writes output rows `t * stride + j` from input row `t` as one TF32 GEMM with row pitch
/// `stride * out`; taps `j >= stride` (trimmed) accumulate onto rows the taps `j - stride` wrote. Then bias.
fn transpose_taps(op: &mut Op<'_>, conv: &Trans, x: u64, y: u64, rows: usize) -> Result<()> {
    let input = usize::try_from(conv.in_dim)?;
    let output = usize::try_from(conv.out_dim)?;
    let kernel = usize::try_from(conv.kernel)?;
    let stride = usize::try_from(conv.stride)?;
    for j in 0..kernel {
        let accumulate = j >= stride;
        let count = if accumulate { rows - 1 } else { rows };
        if count == 0 {
            continue;
        }
        let weight = view(
            &conv.weight,
            op.stream,
            j * output * input,
            [u32::try_from(output)?, u32::try_from(input)?],
            [input as u64, 1],
        )?;
        let source = rows_view(x, count, input, input)?;
        let target = y + u64::try_from(j * output * 4)?;
        let mut target = TensorMut(rows_view(target, count, output, stride * output)?);
        linear_f32_tf32_on(op.blas, weight, source, &mut target, accumulate)?;
        op.tick();
    }
    bias_at(op, &op.kernels.bias, &conv.bias, y, rows * stride, output)
}

fn transpose(op: &mut Op<'_>, conv: &Trans, x: u64, y: u64, rows: i32) -> Result<()> {
    ensure!(rows > 0, "transpose rows");
    if conv.taps {
        return transpose_taps(op, conv, x, y, usize::try_from(rows)?);
    }
    let out_rows = rows.checked_mul(conv.stride).context("transpose rows")?;
    let wp = dev(&conv.weight, op.stream);
    let bp = dev(&conv.bias, op.stream);
    let grid_x = u32::try_from(out_rows)?.clamp(1, 65535);
    let trim = i32::from(conv.trimmed);
    if conv.trimmed {
        ensure!(conv.kernel == 2 * conv.stride, "trim tap");
    } else {
        ensure!(conv.kernel == conv.stride, "transpose tap");
    }
    let pad = 0i32;
    unsafe {
        op.stream
            .launch_builder(&op.kernels.trans)
            .arg(&x)
            .arg(&wp)
            .arg(&bp)
            .arg(&y)
            .arg(&rows)
            .arg(&conv.in_dim)
            .arg(&conv.out_dim)
            .arg(&conv.kernel)
            .arg(&conv.stride)
            .arg(&pad)
            .arg(&trim)
            .launch(ops::grid(grid_x as usize, 256))?;
    }
    op.tick();
    Ok(())
}

fn rope(
    op: &mut Op<'_>,
    inv: &CudaSlice<f32>,
    cos: &CudaSlice<f32>,
    sin: &CudaSlice<f32>,
    rows: i32,
) -> Result<()> {
    fits(cos, rows as usize, HEAD_DIM as usize)?;
    fits(sin, rows as usize, HEAD_DIM as usize)?;
    let ip = dev(inv, op.stream);
    let cp = dev(cos, op.stream);
    let sp = dev(sin, op.stream);
    let n = (rows as usize) * (HEAD_DIM as usize / 2);
    unsafe {
        op.stream
            .launch_builder(&op.kernels.rope)
            .arg(&ip)
            .arg(&cp)
            .arg(&sp)
            .arg(&rows)
            .arg(&HEAD_DIM)
            .launch(ops::flat(n))?;
    }
    op.tick();
    Ok(())
}

fn attend(
    op: &mut Op<'_>,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    rope: (&CudaSlice<f32>, &CudaSlice<f32>),
    y: &CudaSlice<f32>,
    rows: i32,
) -> Result<()> {
    let (cos, sin) = rope;
    fits(q, rows as usize, Q_WIDTH)?;
    fits(k, rows as usize, Q_WIDTH)?;
    fits(v, rows as usize, Q_WIDTH)?;
    fits(y, rows as usize, Q_WIDTH)?;
    fits(cos, rows as usize, HEAD_DIM as usize)?;
    fits(sin, rows as usize, HEAD_DIM as usize)?;
    let qp = dev(q, op.stream);
    let kp = dev(k, op.stream);
    ensure!(qp != kp, "rotary query and key buffers overlap");
    let queries = u32::try_from(rows)?;
    let grid = LaunchConfig {
        grid_dim: ((HEADS as u32).div_ceil(8), queries, 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        op.stream
            .launch_builder(&op.kernels.rotate)
            .arg(&qp)
            .arg(&kp)
            .arg(&dev(cos, op.stream))
            .arg(&dev(sin, op.stream))
            .arg(&rows)
            .arg(&HEADS)
            .arg(&HEAD_DIM)
            .launch(grid)?;
    }
    op.tick();
    let shape = [u32::try_from(HEADS)?, queries, u32::try_from(HEAD_DIM)?];
    let stride = [u64::from(HEAD_DIM as u32), u64::try_from(Q_WIDTH)?, 1];
    let qv = view(q, op.stream, 0, shape, stride)?;
    let kv = view(k, op.stream, 0, shape, stride)?;
    let vv = view(v, op.stream, 0, shape, stride)?;
    let out = view(y, op.stream, 0, shape, stride)?;
    let mask = F32Mask {
        causal: true,
        valid_keys: queries,
        query_base: 0,
        window: u32::try_from(WINDOW)?,
    };
    let launches = op.attention.issued_launches(queries, queries, &mask)?;
    op.attention
        .run_cublas(op.blas, qv, kv, vv, &mut TensorMut(out), mask)?;
    *op.count += launches;
    Ok(())
}

fn snake_act(op: &mut Op<'_>, act: &Snake, x: u64, y: u64, rows: i32) -> Result<()> {
    snake_act_with_bias(op, act, x, y, rows, None)
}

fn snake_act_with_bias(
    op: &mut Op<'_>,
    act: &Snake,
    x: u64,
    y: u64,
    rows: i32,
    bias: Option<&CudaSlice<f32>>,
) -> Result<()> {
    let rows = u32::try_from(rows)?;
    let grid = LaunchConfig {
        grid_dim: (rows.div_ceil(8), act.channels.div_ceil(32), 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    let kernel = if bias.is_some() {
        &op.kernels.bias_snake
    } else {
        &op.kernels.snake
    };
    unsafe {
        let mut launch = op.stream.launch_builder(kernel);
        launch
            .arg(&x)
            .arg(&act.frequency)
            .arg(&act.inv_beta)
            .arg(&y)
            .arg(&rows)
            .arg(&act.channels);
        if let Some(bias) = bias {
            launch.arg(bias);
        }
        launch.launch(grid)?;
    }
    op.tick();
    Ok(())
}

fn layernorm(
    op: &mut Op<'_>,
    x: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: u32,
    width: u32,
) -> Result<()> {
    fits(x, rows as usize, width as usize)?;
    fits(y, rows as usize, width as usize)?;
    let xp = dev(x, op.stream);
    let wp = dev(weight, op.stream);
    let bp = dev(bias, op.stream);
    let yp = dev(y, op.stream);
    let one = 1u32;
    let stride = u64::from(width);
    unsafe {
        op.stream
            .launch_builder(&op.kernels.norm)
            .arg(&xp)
            .arg(&wp)
            .arg(&bp)
            .arg(&yp)
            .arg(&rows)
            .arg(&one)
            .arg(&width)
            .arg(&stride)
            .arg(&stride)
            .arg(&1u64)
            .arg(&stride)
            .arg(&stride)
            .arg(&1u64)
            .arg(&LN_EPS)
            .launch(ops::grid(rows as usize, 256))?;
    }
    op.tick();
    Ok(())
}

fn silu_mul(
    op: &mut Op<'_>,
    gate: &CudaSlice<f32>,
    up: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: usize,
    width: usize,
) -> Result<()> {
    fits(gate, rows, width)?;
    fits(up, rows, width)?;
    fits(y, rows, width)?;
    let count = i32::try_from(rows * width)?;
    let gp = dev(gate, op.stream);
    let up_p = dev(up, op.stream);
    let yp = dev(y, op.stream);
    let mode = 0i32;
    unsafe {
        op.stream
            .launch_builder(&op.kernels.silu)
            .arg(&gp)
            .arg(&up_p)
            .arg(&yp)
            .arg(&count)
            .arg(&mode)
            .launch(ops::grid(
                (count as usize).div_ceil(256).clamp(1, 65535),
                256,
            ))?;
    }
    op.tick();
    Ok(())
}

fn scale_residual(
    op: &mut Op<'_>,
    residual: &CudaSlice<f32>,
    branch: &CudaSlice<f32>,
    scale: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: usize,
    width: usize,
) -> Result<()> {
    fits(residual, rows, width)?;
    fits(branch, rows, width)?;
    fits(y, rows, width)?;
    ensure!(scale.len() >= width, "scale width");
    let rp = dev(residual, op.stream);
    let bp = dev(branch, op.stream);
    let sp = dev(scale, op.stream);
    let yp = dev(y, op.stream);
    let rows_u = u32::try_from(rows)?;
    let width_u = u32::try_from(width)?;
    let count = rows * width;
    unsafe {
        op.stream
            .launch_builder(&op.kernels.scale)
            .arg(&rp)
            .arg(&bp)
            .arg(&sp)
            .arg(&yp)
            .arg(&rows_u)
            .arg(&width_u)
            .launch(ops::grid(count.div_ceil(256).clamp(1, 65535), 256))?;
    }
    op.tick();
    Ok(())
}

fn mono_wave(
    op: &mut Op<'_>,
    conv: &Causal,
    x: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: i32,
) -> Result<()> {
    let n = usize::try_from(rows)?;
    fits(x, n, 96)?;
    fits(y, n, 1)?;
    ensure!(
        conv.weight.len() == 7 * 96 && conv.bias.len() == 1,
        "mono convolution weights"
    );
    let xp = dev(x, op.stream);
    let yp = dev(y, op.stream);
    let bytes = u64::try_from(rows)? * size_of::<f32>() as u64;
    ensure!(
        crate::backend::gpu::contracts::spans_disjoint(xp, bytes * 96, yp, bytes)?,
        "mono convolution output overlaps input"
    );
    unsafe {
        op.stream
            .launch_builder(&op.kernels.mono_clamp)
            .arg(&xp)
            .arg(&conv.weight)
            .arg(&conv.bias)
            .arg(&yp)
            .arg(&rows)
            .launch(ops::grid(n.div_ceil(64), 64))?;
    }
    op.tick();
    Ok(())
}

pub(super) fn forward(tok: &Tokenizer, frames: i32) -> Result<u64> {
    let mut count = 0u64;
    let mut op = Op {
        stream: &tok.stream,
        blas: &tok.blas,
        kernels: &tok.kernels,
        attention: &tok.attention,
        count: &mut count,
    };
    let w = &tok.work;
    let rows = frames as usize;
    let e0 = dev(&w.e0, op.stream);
    let e1 = dev(&w.e1, op.stream);
    let s0 = dev(&w.s0, op.stream);
    let s1 = dev(&w.s1, op.stream);
    let wide = dev(&w.wide, op.stream);
    unsafe {
        op.stream
            .launch_builder(&op.kernels.split_sum)
            .arg(&tok.book_ptrs)
            .arg(&w.codes)
            .arg(&e0)
            .arg(&e1)
            .arg(&(frames as u32))
            .arg(&(tok.books.len() as u32))
            .arg(&(VOCAB as u32))
            .arg(&(CODE_DIM as u32))
            .launch(ops::grid(rows, 256))?;
    }
    op.tick();
    causal(&mut op, &tok.quant_first, e0, s0, frames, 0)?;
    causal(&mut op, &tok.quant_rest, e1, s1, frames, s0)?;
    causal(&mut op, &tok.pre_conv, s1, wide, frames, 0)?;
    rope(&mut op, &tok.inv, &w.cos, &w.sin, frames)?;
    gemm_bias(
        &mut op,
        &tok.input_w,
        &tok.input_b,
        &w.wide,
        &w.h0,
        rows,
        (HIDDEN, LATENT),
    )?;
    for layer in &tok.layers {
        rms(&mut op, &w.h0, &layer.rms1, &w.norm, frames, HIDDEN as i32)?;
        gemm(&mut op, &layer.q, &w.norm, &w.q, rows, Q_WIDTH, HIDDEN)?;
        gemm(&mut op, &layer.k, &w.norm, &w.k, rows, Q_WIDTH, HIDDEN)?;
        gemm(&mut op, &layer.v, &w.norm, &w.v, rows, Q_WIDTH, HIDDEN)?;
        attend(&mut op, &w.q, &w.k, &w.v, (&w.cos, &w.sin), &w.attn, frames)?;
        gemm(&mut op, &layer.o, &w.attn, &w.proj, rows, HIDDEN, Q_WIDTH)?;
        scale_residual(
            &mut op,
            &w.h0,
            &w.proj,
            &layer.scale_attn,
            &w.h1,
            rows,
            HIDDEN,
        )?;
        rms(&mut op, &w.h1, &layer.rms2, &w.norm, frames, HIDDEN as i32)?;
        gemm(&mut op, &layer.gate, &w.norm, &w.gate, rows, MLP, HIDDEN)?;
        gemm(&mut op, &layer.up, &w.norm, &w.upw, rows, MLP, HIDDEN)?;
        silu_mul(&mut op, &w.gate, &w.upw, &w.attn, rows, MLP)?;
        gemm(&mut op, &layer.down, &w.attn, &w.proj, rows, HIDDEN, MLP)?;
        scale_residual(
            &mut op,
            &w.h1,
            &w.proj,
            &layer.scale_mlp,
            &w.h0,
            rows,
            HIDDEN,
        )?;
    }
    rms(
        &mut op,
        &w.h0,
        &tok.final_rms,
        &w.norm,
        frames,
        HIDDEN as i32,
    )?;
    gemm_bias(
        &mut op,
        &tok.output_w,
        &tok.output_b,
        &w.norm,
        &w.wide,
        rows,
        (LATENT, HIDDEN),
    )?;
    let mut cur = frames;
    let wide = dev(&w.wide, &tok.stream);
    let a = dev(&w.a, &tok.stream);
    transpose(&mut op, &tok.ups[0], wide, a, cur)?;
    cur = cur.checked_mul(2).context("upsample rows")?;
    convnext(&mut op, &tok.nexts[0], w, cur)?;
    let c = dev(&w.c, &tok.stream);
    let a = dev(&w.a, &tok.stream);
    transpose(&mut op, &tok.ups[1], c, a, cur)?;
    cur = cur.checked_mul(2).context("upsample rows")?;
    convnext(&mut op, &tok.nexts[1], w, cur)?;
    let c = dev(&w.c, &tok.stream);
    let a = dev(&w.a, &tok.stream);
    causal(&mut op, &tok.dec0, c, a, cur, 0)?;
    for block in &tok.blocks {
        let out_rows = cur.checked_mul(block.stride).context("decoder rows")?;
        let a = dev(&w.a, &tok.stream);
        let b = dev(&w.b, &tok.stream);
        let c = dev(&w.c, &tok.stream);
        snake_act(&mut op, &block.act, a, b, cur)?;
        transpose(&mut op, &block.up, b, c, cur)?;
        unit(&mut op, &block.units[0], &w.c, &w.b, &w.a, out_rows)?;
        unit(&mut op, &block.units[1], &w.a, &w.b, &w.c, out_rows)?;
        unit(&mut op, &block.units[2], &w.c, &w.b, &w.a, out_rows)?;
        cur = out_rows;
    }
    ensure!(
        cur as usize == (frames as usize) * FRAME_SAMPLES,
        "waveform length"
    );
    let a = dev(&w.a, &tok.stream);
    let b = dev(&w.b, &tok.stream);
    snake_act(&mut op, &tok.tail_act, a, b, cur)?;
    mono_wave(&mut op, &tok.tail_conv, &w.b, &w.a, cur)?;
    Ok(count)
}

pub(super) fn convnext(op: &mut Op<'_>, block: &ConvNext, w: &Work, rows: i32) -> Result<()> {
    let rows_u = usize::try_from(rows)?;
    fits(&w.a, rows_u, LATENT)?;
    fits(&w.b, rows_u, LATENT)?;
    fits(&w.c, rows_u, LATENT * 4)?;
    let a = dev(&w.a, op.stream);
    let b = dev(&w.b, op.stream);
    let c = dev(&w.c, op.stream);
    ensure!(a != c, "ConvNeXt residual and output overlap");
    causal(op, &block.dw, a, c, rows, 0)?;
    layernorm(
        op,
        &w.c,
        &block.norm_w,
        &block.norm_b,
        &w.b,
        rows as u32,
        LATENT as u32,
    )?;
    gemm(op, &block.pw1, &w.b, &w.c, rows_u, LATENT * 4, LATENT)?;
    bias_at(
        op,
        &op.kernels.bias_gelu,
        &block.pw1_b,
        c,
        rows_u,
        LATENT * 4,
    )?;
    gemm(op, &block.pw2, &w.c, &w.b, rows_u, LATENT, LATENT * 4)?;
    ensure!(
        block.pw2_b.len() == LATENT && block.gamma.len() == LATENT,
        "ConvNeXt bias and scale width"
    );
    let grid = LaunchConfig {
        grid_dim: ((LATENT as u32).div_ceil(256), rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        op.stream
            .launch_builder(&op.kernels.bias_scale_residual)
            .arg(&a)
            .arg(&b)
            .arg(&dev(&block.pw2_b, op.stream))
            .arg(&dev(&block.gamma, op.stream))
            .arg(&c)
            .arg(&(rows as u32))
            .arg(&(LATENT as u32))
            .launch(grid)?;
    }
    op.tick();
    Ok(())
}

fn unit(
    op: &mut Op<'_>,
    unit: &Unit,
    input: &CudaSlice<f32>,
    scratch: &CudaSlice<f32>,
    output: &CudaSlice<f32>,
    rows: i32,
) -> Result<()> {
    let (input_ptr, scratch_ptr, output_ptr) = (
        dev(input, op.stream),
        dev(scratch, op.stream),
        dev(output, op.stream),
    );
    let conv = &unit.conv7;
    let act = &unit.act2;
    if conv.taps {
        let n = usize::try_from(rows)?;
        let (width, count) = causal_output_extent(conv, n)?;
        ensure!(
            conv.in_dim == conv.out_dim
                && unit.act1.channels == width
                && unit.act1.frequency.len() == width as usize
                && unit.act1.inv_beta.len() == width as usize
                && act.channels == width
                && act.frequency.len() == width as usize
                && act.inv_beta.len() == width as usize,
            "causal SnakeBeta channel extent"
        );
        fits(input, n, width as usize)?;
        fits(scratch, n, width as usize)?;
        fits(output, n, width as usize)?;
        let bytes = u64::from(count) * size_of::<f32>() as u64;
        ensure!(
            spans_disjoint(input_ptr, bytes, scratch_ptr, bytes)?
                && spans_disjoint(scratch_ptr, bytes, output_ptr, bytes)?
                && spans_disjoint(output_ptr, bytes, input_ptr, bytes)?,
            "causal SnakeBeta buffers overlap"
        );
        snake_act(op, &unit.act1, input_ptr, scratch_ptr, rows)?;
        accumulate_causal_taps(op, conv, scratch_ptr, output_ptr, n)?;
        snake_act_with_bias(op, act, output_ptr, scratch_ptr, rows, Some(&conv.bias))?;
    } else {
        snake_act(op, &unit.act1, input_ptr, scratch_ptr, rows)?;
        causal(op, conv, scratch_ptr, output_ptr, rows, 0)?;
        snake_act(op, act, output_ptr, scratch_ptr, rows)?;
    }
    causal(op, &unit.conv1, scratch_ptr, output_ptr, rows, input_ptr)?;
    Ok(())
}
