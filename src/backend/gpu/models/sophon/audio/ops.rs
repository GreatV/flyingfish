use super::{
    AudioCuda, ConvGeom, D_MODEL, Gemm, HD, HEADS, HIDDEN, Kernels, MAX_CONV, NormIn, Proj,
    RMS_EPS, ROWS_PROJ, Work,
};
use crate::backend::gpu::contracts;
use crate::backend::gpu::contracts::{RowDomain, SeqRef, Tensor, TensorMut};
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::ops::common::{CommonOpsRef, GeluMode, RmsMode, RmsOptions};
use crate::backend::gpu::ops::linear::LinearBiasMode;
use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream, DevicePtr, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

pub(super) enum ResidualSrc {
    Normed,
    Sinusoid,
}

pub(super) fn add_residual(audio: &mut AudioCuda, src: ResidualSrc) -> Result<()> {
    let n = i32::try_from(HIDDEN)?;
    let AudioCuda {
        stream,
        kernels,
        work,
        sinusoid,
        ..
    } = audio;
    let src_ptr = match src {
        ResidualSrc::Normed => pointer(&work.normed, stream),
        ResidualSrc::Sinusoid => pointer(sinusoid, stream),
    };
    let dst = pointer(&work.hidden, stream);
    unsafe {
        stream
            .launch_builder(&kernels.residual)
            .arg(&dst)
            .arg(&src_ptr)
            .arg(&n)
            .launch(ops::flat(HIDDEN))?;
    }
    Ok(())
}

pub(super) fn pack_kv(audio: &AudioCuda, start: usize, len: usize) -> Result<()> {
    let stream = &audio.stream;
    let src_k = ptr_at(&audio.work.k, stream, start * D_MODEL)?;
    let src_v = ptr_at(&audio.work.v, stream, start * D_MODEL)?;
    let dst_k = pointer(&audio.work.packed_k, stream);
    let dst_v = pointer(&audio.work.packed_v, stream);
    launch_pack(stream, &audio.kernels.pack, src_k, dst_k, len)?;
    launch_pack(stream, &audio.kernels.pack, src_v, dst_v, len)
}

pub(super) fn conv_f32(
    stream: &Arc<CudaStream>,
    kernels: &Kernels,
    work: &Work,
    geom: ConvGeom,
    weight: u64,
    bias: u64,
    src: u64,
) -> Result<usize> {
    let in_count = geom.in_elems()?;
    let out_h = stride2_u32(geom.height);
    let out_w = stride2_u32(geom.width);
    let out_count =
        usize::try_from(out_h)? * usize::try_from(out_w)? * usize::try_from(geom.out_channels)?;
    ensure!(
        out_count > 0 && out_count <= MAX_CONV,
        "conv elements {out_count}"
    );
    let a = pointer(&work.f32_a, stream);
    let b = pointer(&work.f32_b, stream);
    let scratch = pointer(&work.scratch, stream);
    launch_upcast(stream, &kernels.upcast, src, a, u32::try_from(in_count)?)?;
    let (nhwc, nchw) = if geom.in_channels == 1 {
        launch_conv(stream, &kernels.conv, a, weight, bias, b, geom)?;
        (b, a)
    } else {
        let spatial = i64::from(geom.height) * i64::from(geom.width);
        launch_transpose_f32(
            stream,
            &kernels.transpose_f32,
            a,
            b,
            i64::from(geom.in_channels),
            spatial,
        )?;
        launch_conv(stream, &kernels.conv, b, weight, bias, a, geom)?;
        (a, b)
    };
    let out_spatial = i64::from(out_h) * i64::from(out_w);
    launch_transpose_f32(
        stream,
        &kernels.transpose_f32,
        nhwc,
        nchw,
        out_spatial,
        i64::from(geom.out_channels),
    )?;
    let downcast = if kernels.fp16 {
        &kernels.downcast_f16
    } else {
        &kernels.downcast
    };
    launch_downcast(stream, downcast, nchw, scratch, u32::try_from(out_count)?)?;
    Ok(out_count)
}

pub(super) fn gelu_exact(
    common: &CommonOpsRef,
    stream: &Arc<CudaStream>,
    work: &Work,
    count: usize,
) -> Result<()> {
    let src = flat_tensor(&work.scratch, stream, count)?;
    let mut dst = TensorMut(flat_tensor(&work.nchw, stream, count)?);
    common.gate.gelu(stream, src, &mut dst, GeluMode::Exact)
}

pub(super) fn gelu_rows(
    common: &CommonOpsRef,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<bf16>,
    dst: &CudaSlice<bf16>,
    count: usize,
) -> Result<()> {
    let x = flat_tensor(src, stream, count)?;
    let mut y = TensorMut(flat_tensor(dst, stream, count)?);
    common.gate.gelu(stream, x, &mut y, GeluMode::Exact)
}

pub(super) fn layer_norm(
    common: &CommonOpsRef,
    stream: &Arc<CudaStream>,
    spec: NormIn<'_>,
) -> Result<()> {
    let input = plane(spec.x, stream, spec.rows, spec.cols)?;
    let w = vector(spec.weight, stream)?;
    let b = vector(spec.bias, stream)?;
    let mut output = TensorMut(plane(spec.y, stream, spec.rows, spec.cols)?);
    common
        .norm
        .layer_norm(stream, input, w, b, &mut output, spec.eps)
}

pub(super) fn rms(
    common: &CommonOpsRef,
    stream: &Arc<CudaStream>,
    meta: &CudaSlice<i32>,
    weight: &CudaSlice<bf16>,
    x: &CudaSlice<bf16>,
    y: &CudaSlice<bf16>,
    cols: u32,
) -> Result<()> {
    let rows = domain(meta, stream)?;
    let input = plane(x, stream, ROWS_PROJ, cols)?;
    let w = vector(weight, stream)?;
    let mut output = TensorMut(plane(y, stream, ROWS_PROJ, cols)?);
    common.norm.rms_with(
        stream,
        rows,
        input,
        w,
        &mut output,
        RmsOptions {
            mode: RmsMode::Standard,
            eps: RMS_EPS,
        },
    )
}

pub(super) fn project(
    blas: &crate::backend::gpu::ops::blas::Blas,
    stream: &Arc<CudaStream>,
    call: Proj<'_>,
    output: &CudaSlice<bf16>,
) -> Result<()> {
    let weight = matrix(call.weight, stream, call.spec.output, call.spec.input)?;
    let bias = bias_tensor(call.bias, stream, call.spec.output)?;
    let input = matrix(call.x, stream, call.spec.rows, call.spec.input)?;
    let mut y = TensorMut(matrix(output, stream, call.spec.rows, call.spec.output)?);
    blas.linear_biased(
        weight,
        bias,
        input,
        &mut y,
        LinearBiasMode::BeforeOutputRound,
    )
}

pub(super) fn prepare(
    blas: &mut crate::backend::gpu::ops::blas::Blas,
    stream: &Arc<CudaStream>,
    bias: &CudaSlice<bf16>,
    spec: Gemm,
) -> Result<()> {
    let bias = bias_tensor(bias, stream, spec.output)?;
    blas.prepare_biased(
        spec.rows,
        spec.output,
        spec.input,
        bias,
        LinearBiasMode::BeforeOutputRound,
    )
}

pub(super) fn domain(meta: &CudaSlice<i32>, stream: &Arc<CudaStream>) -> Result<RowDomain> {
    let (ptr, _guard) = meta.device_ptr(stream);
    Ok(RowDomain {
        meta: SeqRef { ptr },
        row_base: 0,
        row_capacity: ROWS_PROJ,
    })
}

fn matrix(
    slice: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    rows: u32,
    cols: u32,
) -> Result<Tensor<bf16, 2>> {
    contracts::view(slice, stream, 0, [rows, cols], [u64::from(cols), 1])
}

pub(super) fn plane(
    slice: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    rows: u32,
    cols: u32,
) -> Result<Tensor<bf16, 3>> {
    let cols64 = u64::from(cols);
    contracts::view(slice, stream, 0, [rows, 1, cols], [cols64, cols64, 1])
}

fn vector(slice: &CudaSlice<bf16>, stream: &Arc<CudaStream>) -> Result<Tensor<bf16, 1>> {
    let n = u32::try_from(slice.len())?;
    contracts::view(slice, stream, 0, [n], [1])
}

fn bias_tensor(
    slice: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    width: u32,
) -> Result<Tensor<bf16, 1>> {
    ensure!(
        usize::try_from(width)? <= slice.len(),
        "bias prefix {width}"
    );
    contracts::view(slice, stream, 0, [width], [1])
}

fn flat_tensor(
    slice: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    count: usize,
) -> Result<Tensor<bf16, 3>> {
    let n = u32::try_from(count)?;
    contracts::view(slice, stream, 0, [n, 1, 1], [1, 1, 1])
}

pub(super) fn pointer<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    b.device_ptr(s).0
}

pub(super) fn ptr_at(
    slice: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    elems: usize,
) -> Result<u64> {
    let bytes = u64::try_from(elems.checked_mul(2).context("audio offset")?)?;
    pointer(slice, stream)
        .checked_add(bytes)
        .context("audio offset")
}

pub(super) fn stride2_u32(n: u32) -> u32 {
    n.div_ceil(2)
}

impl ConvGeom {
    fn in_elems(self) -> Result<usize> {
        let n = usize::try_from(self.height)?
            * usize::try_from(self.width)?
            * usize::try_from(self.in_channels)?;
        ensure!(n > 0 && n <= MAX_CONV, "conv input {n}");
        Ok(n)
    }
}

fn launch_upcast(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    dst: u64,
    count: u32,
) -> Result<()> {
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&dst)
            .arg(&count)
            .launch(ops::flat(usize::try_from(count)?))?;
    }
    Ok(())
}

fn launch_downcast(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    dst: u64,
    count: u32,
) -> Result<()> {
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&dst)
            .arg(&count)
            .launch(ops::flat(usize::try_from(count)?))?;
    }
    Ok(())
}

fn launch_transpose_f32(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    dst: u64,
    channels: i64,
    length: i64,
) -> Result<()> {
    let n = usize::try_from(channels)? * usize::try_from(length)?;
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&dst)
            .arg(&channels)
            .arg(&length)
            .launch(ops::flat(n))?;
    }
    Ok(())
}

pub(super) fn launch_transpose_bf16(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    dst: u64,
    channels: i64,
    length: i64,
) -> Result<()> {
    launch_transpose_f32(stream, kernel, src, dst, channels, length)
}

pub(super) fn launch_conv(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    weight: u64,
    bias: u64,
    dst: u64,
    geom: ConvGeom,
) -> Result<()> {
    let groups = 1u32;
    let pad = 1u32;
    let lanes = 1u32;
    let out_h = stride2_u32(geom.height);
    let out_w = stride2_u32(geom.width);
    let count =
        usize::try_from(out_h)? * usize::try_from(out_w)? * usize::try_from(geom.out_channels)?;
    // speech_conv2d_f32 time is NCHW height. speech_conv2d_f32 frequency is NCHW width.
    // valid_time equals out_time, so the kernel does not zero a tail.
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&weight)
            .arg(&bias)
            .arg(&dst)
            .arg(&geom.height)
            .arg(&geom.width)
            .arg(&geom.in_channels)
            .arg(&geom.out_channels)
            .arg(&groups)
            .arg(&out_h)
            .arg(&pad)
            .arg(&pad)
            .arg(&pad)
            .arg(&pad)
            .arg(&lanes)
            .launch(ops::flat(count))?;
    }
    Ok(())
}

fn launch_pack(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    dst: u64,
    tokens: usize,
) -> Result<()> {
    let n = tokens * D_MODEL;
    let tokens = i64::try_from(tokens)?;
    let heads = i64::try_from(HEADS)?;
    let hd = i64::try_from(HD)?;
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&dst)
            .arg(&tokens)
            .arg(&heads)
            .arg(&hd)
            .launch(ops::flat(n))?;
    }
    Ok(())
}
