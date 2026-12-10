//! Shared helpers for the GPU-gate tests.
use crate::backend::cuda::engine::contracts::Tensor;
use crate::backend::cuda::engine::contracts::TensorMut;
use crate::backend::cuda::engine::contracts::dense_layout;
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

    crate::test_support::gpu_window("GPU window not acknowledged")?;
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
        let graph = crate::backend::cuda::ops::linear::skinny_fault::end_capture(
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

pub(crate) fn physical_half(value: f32, fp16: bool) -> half::bf16 {
    if fp16 {
        half::bf16::from_bits(half::f16::from_f32(value).to_bits())
    } else {
        half::bf16::from_f32(value)
    }
}

pub(crate) fn widen_half(word: half::bf16, fp16: bool) -> f32 {
    if fp16 {
        half::f16::from_bits(word.to_bits()).to_f32()
    } else {
        word.to_f32()
    }
}

pub(crate) fn is_device_trap(err: &anyhow::Error) -> bool {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::{DriverError, sys::CUresult};
        if err.downcast_ref::<DriverError>().is_some_and(|e| {
            matches!(
                e.0,
                CUresult::CUDA_ERROR_ASSERT
                    | CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION
                    | CUresult::CUDA_ERROR_LAUNCH_FAILED
            )
        }) {
            return true;
        }
        const MARKERS: [&str; 4] = [
            "illegal instruction",
            "launch failed",
            "unspecified launch failure",
            "assert",
        ];
        err.chain().any(|cause| {
            let text = cause.to_string().to_lowercase();
            MARKERS.iter().any(|marker| text.contains(marker))
        })
    }
    #[cfg(feature = "rocm")]
    {
        err.downcast_ref::<crate::backend::hip::RuntimeError>()
            .is_some_and(|error| error.status == 719)
    }
}

pub(super) fn assert_ulp_and_control(
    tag: &str,
    host: &[half::bf16],
    expected: &[f64],
    wrong: &[half::bf16],
    ulp_tol: u32,
    abs_tol: f64,
) -> Result<()> {
    use anyhow::ensure;
    for (d, (&got, &want_f64)) in host.iter().zip(expected).enumerate() {
        let want = half::bf16::from_f32(want_f64 as f32);
        let (distance, _, _) =
            crate::numerics::verify::bf16_ulp_max(&format!("{tag}.d{d}"), &[got], &[want], None)?;
        let abs = (f64::from(got.to_f32()) - want_f64).abs();
        ensure!(
            u32::from(distance) <= ulp_tol || abs <= abs_tol,
            "{tag} dim {d} bf16 ulp distance {distance} abs {abs}"
        );
    }
    let mut caught = 0usize;
    for (d, (&got, &bad)) in host.iter().zip(wrong).enumerate() {
        let (distance, _, _) = crate::numerics::verify::bf16_ulp_max(
            &format!("{tag}.ctrl.d{d}"),
            &[got],
            &[bad],
            None,
        )?;
        let abs = (f64::from(got.to_f32()) - f64::from(bad.to_f32())).abs();
        if u32::from(distance) > ulp_tol && abs > abs_tol {
            caught += 1;
        }
    }
    ensure!(caught > 0, "{tag} planted negative control was not caught");
    Ok(())
}

#[cfg(feature = "cuda")]
pub(super) enum W4A8Bounds {
    Ulp { ulp: u32, abs: f64 },
    RelRms { rel_rms: f64, max_abs: f64 },
}

#[cfg(feature = "cuda")]
pub(super) struct W4A8PrefillSpec<'a> {
    pub tag: &'a str,
    pub hidden: usize,
    pub inter: usize,
    pub cases: &'a [(usize, bool)],
    pub exact_scales: bool,
    pub bounds: W4A8Bounds,
}

#[cfg(feature = "cuda")]
pub(super) struct W4A8PrefillArgs<'a> {
    pub x: Tensor<half::bf16, 2>,
    pub ids: Tensor<i32, 2>,
    pub route_weights: Tensor<f32, 2>,
    pub slots: Tensor<u64, 2>,
    pub slot_valid: Tensor<u32, 1>,
    pub intermediate: u32,
    pub swiglu_limit: f32,
    pub contributions: &'a mut TensorMut<half::bf16, 3>,
    pub scratch: Tensor<u8, 1>,
    pub use_m64: bool,
}

#[cfg(feature = "cuda")]
pub(super) fn run_w4a8_prefill_suite(
    stream: &Arc<CudaStream>,
    spec: &W4A8PrefillSpec<'_>,
    scratch_bytes: impl Fn(u32, u32, u32, u32, u32) -> Result<u64>,
    run: impl Fn(W4A8PrefillArgs<'_>) -> Result<()>,
) -> Result<()> {
    use crate::backend::cuda::engine::contracts::view as cview;
    use crate::test_support::w4a8::{ExpertHost, pattern, w4a8_oracle_row};
    use anyhow::ensure;
    use half::bf16;

    const LIMIT: f32 = 10.0;
    const NUM_EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    let (hidden, inter) = (spec.hidden, spec.inter);
    let experts_host: Vec<ExpertHost> = (0..NUM_EXPERTS)
        .map(|e| {
            let mut ex = ExpertHost::new(
                if spec.exact_scales {
                    e * 11 + 3
                } else {
                    e * 7 + 1
                },
                hidden,
                inter,
            );
            if spec.exact_scales {
                ex.gate_scales.fill(127);
                ex.up_scales.fill(127);
                ex.down_scales.fill(127);
            }
            ex
        })
        .collect();
    let mut dev_bufs = Vec::new();
    let mut slot_table = vec![0u64; NUM_EXPERTS * 6];
    for (e, ex) in experts_host.iter().enumerate() {
        let bufs = [
            stream.clone_htod(&ex.gate_codes)?,
            stream.clone_htod(&ex.gate_scales)?,
            stream.clone_htod(&ex.up_codes)?,
            stream.clone_htod(&ex.up_scales)?,
            stream.clone_htod(&ex.down_codes)?,
            stream.clone_htod(&ex.down_scales)?,
        ];
        for (j, b) in bufs.iter().enumerate() {
            slot_table[e * 6 + j] = cview(b, stream, 0, [b.len() as u32], [1])?.ptr;
        }
        dev_bufs.push(bufs);
    }
    let slots_d = stream.clone_htod(&slot_table)?;
    let valid_d = stream.clone_htod(&[1u32; NUM_EXPERTS])?;

    for &(rows, use_m64) in spec.cases {
        let x_host: Vec<bf16> = (0..rows * hidden)
            .map(|i| {
                if spec.exact_scales {
                    let v = ((i * 7 + 3) % 5) as i32 - 2;
                    bf16::from_f32(v as f32 * 0.125)
                } else {
                    bf16::from_f32((pattern(i + rows * 13, 0.11) * 0.2) as f32)
                }
            })
            .collect();
        let mut ids_host = vec![0i32; rows * TOP_K];
        let mut rw_host = vec![0.0f32; rows * TOP_K];
        for r in 0..rows {
            let e0 = (r * 3) % NUM_EXPERTS;
            let e1 = (e0 + 1 + (r % (NUM_EXPERTS - 1))) % NUM_EXPERTS;
            ids_host[r * TOP_K] = e0 as i32;
            ids_host[r * TOP_K + 1] = e1 as i32;
            rw_host[r * TOP_K] = if spec.exact_scales {
                0.5
            } else {
                0.55 + 0.03 * (r % 5) as f32
            };
            rw_host[r * TOP_K + 1] = if spec.exact_scales {
                0.25
            } else {
                0.45 - 0.02 * (r % 4) as f32
            };
        }
        let x_d = stream.clone_htod(&x_host)?;
        let ids_d = stream.clone_htod(&ids_host)?;
        let rw_d = stream.clone_htod(&rw_host)?;
        let scratch_len = scratch_bytes(
            rows as u32,
            TOP_K as u32,
            NUM_EXPERTS as u32,
            hidden as u32,
            inter as u32,
        )? as usize;
        let scratch_d = stream.alloc_zeros::<u8>(scratch_len)?;
        let contrib_d = stream.alloc_zeros::<bf16>(rows * TOP_K * hidden)?;
        let invoke = |slots: &CudaSlice<u64>, m64: bool| -> Result<()> {
            let mut contrib_v = TensorMut(cview(
                &contrib_d,
                stream,
                0,
                [rows as u32, TOP_K as u32, hidden as u32],
                [(TOP_K * hidden) as u64, hidden as u64, 1],
            )?);
            run(W4A8PrefillArgs {
                x: cview(
                    &x_d,
                    stream,
                    0,
                    [rows as u32, hidden as u32],
                    [hidden as u64, 1],
                )?,
                ids: cview(
                    &ids_d,
                    stream,
                    0,
                    [rows as u32, TOP_K as u32],
                    [TOP_K as u64, 1],
                )?,
                route_weights: cview(
                    &rw_d,
                    stream,
                    0,
                    [rows as u32, TOP_K as u32],
                    [TOP_K as u64, 1],
                )?,
                slots: cview(slots, stream, 0, [NUM_EXPERTS as u32, 6], [6, 1])?,
                slot_valid: cview(&valid_d, stream, 0, [NUM_EXPERTS as u32], [1])?,
                intermediate: inter as u32,
                swiglu_limit: LIMIT,
                contributions: &mut contrib_v,
                scratch: cview(&scratch_d, stream, 0, [scratch_len as u32], [1])?,
                use_m64: m64,
            })
        };

        invoke(&slots_d, use_m64)?;
        let eager = stream.clone_dtoh(&contrib_d)?;
        if !spec.exact_scales {
            capture(stream, || invoke(&slots_d, use_m64))?.launch()?;
            let replay = stream.clone_dtoh(&contrib_d)?;
            ensure!(
                eager
                    .iter()
                    .zip(&replay)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "DEFECT {} rows={rows} use_m64={use_m64} graph/eager mismatch",
                spec.tag
            );
        }

        let check_rows: Vec<usize> = if spec.exact_scales {
            (0..rows).collect()
        } else {
            vec![0, rows / 2, rows - 1]
        };
        let (mut worst_abs, mut err_sq, mut ref_sq, mut checked) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for &r in &check_rows {
            for c in 0..TOP_K {
                let e = ids_host[r * TOP_K + c] as usize;
                let want_f64 = w4a8_oracle_row(
                    &x_host[r * hidden..(r + 1) * hidden],
                    &experts_host[e],
                    rw_host[r * TOP_K + c],
                    LIMIT,
                    true,
                );
                let got_slice = &eager[(r * TOP_K + c) * hidden..(r * TOP_K + c + 1) * hidden];
                for (d, (&got, &want_val)) in got_slice.iter().zip(&want_f64).enumerate() {
                    let abs = (f64::from(got.to_f32()) - want_val).abs();
                    worst_abs = worst_abs.max(abs);
                    err_sq += abs * abs;
                    ref_sq += want_val * want_val;
                    checked += 1;
                    if let W4A8Bounds::Ulp { ulp, abs: abs_tol } = spec.bounds {
                        let want = bf16::from_f32(want_val as f32);
                        let (dist, _, _) = crate::numerics::verify::bf16_ulp_max(
                            &format!("{}.r{r}.c{c}.d{d}", spec.tag),
                            &[got],
                            &[want],
                            None,
                        )?;
                        ensure!(
                            u32::from(dist) <= ulp || abs <= abs_tol,
                            "DEFECT {} H={hidden} I={inter} rows={rows} m64={use_m64} r={r} c={c} d={d} ulp={dist} abs={abs:e}",
                            spec.tag
                        );
                    }
                }
            }
        }
        if let W4A8Bounds::RelRms { rel_rms, max_abs } = spec.bounds {
            let rms_ratio =
                (err_sq / checked as f64).sqrt() / (ref_sq / checked as f64).sqrt().max(1e-12);
            ensure!(
                rms_ratio <= rel_rms && worst_abs <= max_abs,
                "DEFECT {} rows={rows} m64={use_m64} rel_rms={rms_ratio:e} worst_abs={worst_abs:e}",
                spec.tag
            );
        }

        if !spec.exact_scales && hidden == 5120 && rows == 17 {
            let ctrl_tol = match spec.bounds {
                W4A8Bounds::Ulp { abs, .. } => abs,
                W4A8Bounds::RelRms { max_abs, .. } => max_abs,
            };
            let swapped_gc: Vec<u8> = experts_host[0]
                .gate_codes
                .iter()
                .map(|b| b.rotate_left(4))
                .collect();
            let mut shifted_gs = experts_host[0].gate_scales.clone();
            shifted_gs.rotate_left(1);
            for (label, slot_idx, bytes) in [
                ("swapped-nibble", 0usize, swapped_gc),
                ("shifted-scale", 1usize, shifted_gs),
            ] {
                let bad_d = stream.clone_htod(&bytes)?;
                let mut bad_table = slot_table.clone();
                bad_table[slot_idx] = cview(&bad_d, stream, 0, [bad_d.len() as u32], [1])?.ptr;
                let bad_slots = stream.clone_htod(&bad_table)?;
                invoke(&bad_slots, false)?;
                let bad_got = stream.clone_dtoh(&contrib_d)?;
                let diff = eager[..hidden]
                    .iter()
                    .zip(&bad_got[..hidden])
                    .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs())
                    .fold(0.0f64, f64::max);
                ensure!(
                    diff > ctrl_tol,
                    "RUNNER_FAIL {} {label} control escaped: diff={diff:e}",
                    spec.tag
                );
            }
        }
    }
    let _keep = dev_bufs;
    Ok(())
}
