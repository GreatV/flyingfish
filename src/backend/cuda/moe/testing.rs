//! Shared helpers for the GPU-gate tests.
use crate::backend::cuda::contracts::{Tensor, TensorMut, dense_layout};
use crate::backend::gpu::{CudaSlice, CudaStream, DevicePtr, DeviceRepr, ValidAsZeroBits};
use anyhow::{Context, Result};
use std::sync::Arc;

#[cfg(feature = "cuda")]
pub(super) fn check_expert_quant_nonfinite(
    gate: &str,
    bind: impl FnOnce(
        &Arc<crate::backend::gpu::CudaContext>,
    ) -> Result<crate::backend::gpu::CudaFunction>,
) -> Result<()> {
    use crate::backend::cuda::Device;
    use crate::backend::gpu::{LaunchConfig, PushKernelArg};
    use anyhow::ensure;
    use cudarc::driver::sys::CUresult;
    use half::bf16;

    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let rejecting = std::env::var("FF_MOE_CHILD").as_deref() == Ok(gate);
    let device = Device::new(0)?;
    let stream = &device.stream;
    let quantize = bind(&device.ctx)?;
    let mut row = [bf16::ONE; 32];
    if rejecting {
        row[17] = bf16::NAN;
    }
    let input = stream.clone_htod(&row)?;
    let mut codes = stream.alloc_zeros::<u8>(32)?;
    let mut scales = stream.alloc_zeros::<u8>(1)?;
    unsafe {
        stream
            .launch_builder(&quantize)
            .arg(&input)
            .arg(&mut codes)
            .arg(&mut scales)
            .arg(&32i32)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let result = stream.synchronize();
    if rejecting {
        let error = result.expect_err("mixed NaN group was encoded as finite");
        ensure!(
            matches!(
                error.0,
                CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION | CUresult::CUDA_ERROR_LAUNCH_FAILED
            ),
            "unexpected quantizer failure {error:?}"
        );
        std::process::exit(3);
    }
    result?;
    ensure!(
        stream.clone_dtoh(&codes)? == [0x78; 32] && stream.clone_dtoh(&scales)? == [119],
        "finite activation quantization changed"
    );
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([gate, "--ignored", "--test-threads=1"])
        .env("FF_MOE_CHILD", gate)
        .status()?;
    ensure!(
        status.code() == Some(3),
        "nonfinite expert quantization child returned {status}"
    );
    Ok(())
}

pub(crate) fn capture(
    stream: &Arc<CudaStream>,
    operation: impl FnOnce() -> Result<()>,
) -> Result<crate::backend::gpu::CudaGraph> {
    #[cfg(feature = "cuda")]
    {
        use anyhow::Context;
        use cudarc::driver::sys;
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = operation();
        let graph = crate::backend::cuda::skinny_fault::end_capture(
            stream.clone(),
            sys::CUgraphInstantiate_flags(0),
        );
        result?;
        graph?.context("empty MoE gate graph")
    }
    #[cfg(feature = "rocm")]
    {
        let capture = stream.begin_capture()?;
        operation()?;
        capture.finish()
    }
}

pub(crate) fn upload<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    values: Vec<T>,
) -> Result<CudaSlice<T>> {
    stream
        .clone_htod(&values)
        .context("upload MoE gate fixture")
}

pub(crate) fn upload_device<T: DeviceRepr>(
    device: &crate::backend::cuda::Device,
    values: Vec<T>,
) -> Result<CudaSlice<T>> {
    let result = upload(&device.upload, values)?;
    #[cfg(feature = "rocm")]
    let result = {
        let mut result = result;
        result.handoff(&device.stream)?;
        result
    };
    Ok(result)
}

pub(crate) fn zeros<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<CudaSlice<T>> {
    stream.alloc_zeros(len).context("allocate MoE gate output")
}

pub(crate) fn view<T: DeviceRepr + Copy, const R: usize>(
    b: &CudaSlice<T>,
    s: &Arc<CudaStream>,
    shape: [u32; R],
    stride: [u64; R],
) -> Result<Tensor<T, R>> {
    let (p, _guard) = b.device_ptr(s);
    unsafe {
        Tensor::new(
            p,
            shape,
            stride,
            (b.len() * std::mem::size_of::<T>()) as u64,
        )
    }
}

pub(crate) fn mut_view<T: DeviceRepr + Copy, const R: usize>(
    b: &CudaSlice<T>,
    s: &Arc<CudaStream>,
    shape: [u32; R],
    stride: [u64; R],
) -> Result<TensorMut<T, R>> {
    let (p, _guard) = b.device_ptr(s);
    unsafe {
        TensorMut::new(
            p,
            shape,
            stride,
            (b.len() * std::mem::size_of::<T>()) as u64,
        )
    }
}

/// Dense row-major `[rows, cols]` view.
pub(crate) fn dense<T: DeviceRepr + Copy>(
    b: &CudaSlice<T>,
    s: &Arc<CudaStream>,
    rows: u32,
    cols: u32,
) -> Result<Tensor<T, 2>> {
    let (stride, _) = dense_layout([rows, cols])?;
    view(b, s, [rows, cols], stride)
}

pub(crate) fn dense_mut<T: DeviceRepr + Copy>(
    b: &CudaSlice<T>,
    s: &Arc<CudaStream>,
    rows: u32,
    cols: u32,
) -> Result<TensorMut<T, 2>> {
    let (stride, _) = dense_layout([rows, cols])?;
    mut_view(b, s, [rows, cols], stride)
}

/// Device slot table: `[experts]` device addresses of each expert's weight
/// blocks, the per-launch valid mask (1 = resident and ready), and the slot
/// generation array checked against the launch's expected generation.
pub(crate) struct SlotTable {
    pub gate_up: CudaSlice<u64>,
    pub down: CudaSlice<u64>,
    pub valid: CudaSlice<u32>,
    pub generation: CudaSlice<u64>,
}

pub(crate) fn slots(
    stream: &Arc<CudaStream>,
    experts: usize,
    gate_up_base: u64,
    gate_up_stride: u64,
    down_base: u64,
    down_stride: u64,
) -> Result<SlotTable> {
    let gu = (0..experts)
        .map(|e| gate_up_base + e as u64 * gate_up_stride)
        .collect::<Vec<_>>();
    let dn = (0..experts)
        .map(|e| down_base + e as u64 * down_stride)
        .collect::<Vec<_>>();
    let valid = vec![1u32; experts];
    let generation = vec![1u64; experts];
    Ok(SlotTable {
        gate_up: upload(stream, gu)?,
        down: upload(stream, dn)?,
        valid: upload(stream, valid)?,
        generation: upload(stream, generation)?,
    })
}
