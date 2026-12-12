use super::*;

/// mean_span_rows against a host reference on synthetic spans.
#[test]
#[ignore = "requires coordinator-granted GPU window"]
fn mean_span_rows_matches_host() -> Result<()> {
    crate::test_support::gpu_window("GPU window not granted")?;
    let dev = crate::backend::cuda::Device::new(0)?;
    let stream = &dev.stream;
    let rows = 12usize;
    let width = 320usize;
    let host: Vec<bf16> = (0..rows * width)
        .map(|i| bf16::from_f32(((i * 37) % 199) as f32 / 199.0))
        .collect();
    let begins = vec![0i32, 5, 11];
    let ends = vec![5i32, 11, 12];
    let spans = begins.len();
    let mut x = stream.alloc_zeros::<bf16>(rows * width)?;
    stream.memcpy_htod(&host, &mut x)?;
    let mut b = stream.alloc_zeros::<i32>(spans)?;
    stream.memcpy_htod(&begins, &mut b)?;
    let mut e = stream.alloc_zeros::<i32>(spans)?;
    stream.memcpy_htod(&ends, &mut e)?;
    let mut out = stream.alloc_zeros::<bf16>(spans * width)?;
    let module = crate::backend::cuda::cubin::module(&dev.ctx, "q38_common")?;
    let kernel = module.load_function("mean_span_rows")?;
    mean_span_rows(
        stream,
        &kernel,
        SpanMean {
            x: &x,
            begins: &b,
            ends: &e,
            out: &mut out,
            spans,
            width,
        },
    )?;
    let got = stream.clone_dtoh(&out)?;
    for (s, (bs, en)) in begins.iter().zip(ends.iter()).enumerate() {
        for c in 0..width {
            let sum: f32 = (*bs as usize..*en as usize)
                .map(|r| host[r * width + c].to_f32())
                .sum();
            let want = bf16::from_f32(sum / (en - bs) as f32);
            ensure!(
                got[s * width + c].to_bits() == want.to_bits(),
                "span {s} col {c} mismatch"
            );
        }
    }
    println!("MEAN_SPAN_ROWS ok spans={spans} width={width}");
    let _ = (&mut x, &mut b, &mut e);
    Ok(())
}

/// Clef joint-head q38_bias_add, q38_layer_norm, and q38_gelu stay BF16 on sm75.
#[test]
#[ignore = "requires coordinator-granted GPU window"]
fn joint_bf16_kernels_preserve_bf16_on_sm75_gpu() -> Result<()> {
    use crate::backend::cuda::contracts::TensorMut;
    use crate::backend::cuda::contracts::view;
    use crate::backend::cuda::ops::common::{CommonOpsRef, GeluMode};
    use crate::backend::gpu::{DevicePtr, DevicePtrMut, PushKernelArg};
    crate::test_support::gpu_window("GPU window not granted")?;
    let dev = crate::backend::cuda::Device::new(0)?;
    let s = &dev.stream;
    let ops = JointOps::new(&dev.ctx)?;
    let common = CommonOpsRef::new(&dev.ctx)?;

    let mut x = s.clone_htod(&vec![bf16::ONE; 64])?;
    let b = s.clone_htod(&vec![bf16::ONE; 64])?;
    {
        let (xp, _xg) = x.device_ptr_mut(s);
        let (bp, _bg) = b.device_ptr(s);
        unsafe {
            s.launch_builder(&ops.bias_add)
                .arg(&xp)
                .arg(&bp)
                .arg(&64u64)
                .arg(&64u32)
                .launch(flat(64))?;
        }
    }
    ensure!(
        s.clone_dtoh(&x)? == vec![bf16::from_f32(2.0); 64],
        "q38_bias_add did not preserve BF16 addition"
    );

    let ln_in: Vec<_> = (0..128)
        .map(|i| bf16::from_f32(if i % 2 == 0 { 1.0 } else { 3.0 }))
        .collect();
    let x_ln = s.clone_htod(&ln_in)?;
    let w = s.clone_htod(&vec![bf16::ONE; 128])?;
    let zero = s.alloc_zeros::<bf16>(128)?;
    let y_ln = s.clone_htod(&vec![bf16::NAN; 128])?;
    common.norm.layer_norm(
        s,
        view(&x_ln, s, 0, [1, 1, 128], [128, 128, 1])?,
        view(&w, s, 0, [128], [1])?,
        view(&zero, s, 0, [128], [1])?,
        &mut TensorMut(view(&y_ln, s, 0, [1, 1, 128], [128, 128, 1])?),
        1e-5,
    )?;
    let got_ln = s.clone_dtoh(&y_ln)?;
    for (i, &v) in got_ln.iter().enumerate() {
        let want = bf16::from_f32(if i % 2 == 0 { -1.0 } else { 1.0 });
        ensure!(
            v.to_bits() == want.to_bits(),
            "q38_layer_norm col {i}: got {v:?} ({:#06x}), want {want:?} ({:#06x})",
            v.to_bits(),
            want.to_bits()
        );
    }

    let g_in = s.clone_htod(&[bf16::from_f32(0.5); 8])?;
    let g_out = s.clone_htod(&[bf16::NAN; 8])?;
    common.gate.gelu(
        s,
        view(&g_in, s, 0, [1, 1, 8], [8, 8, 1])?,
        &mut TensorMut(view(&g_out, s, 0, [1, 1, 8], [8, 8, 1])?),
        GeluMode::Exact,
    )?;
    let want_gelu = bf16::from_f64(0.34573123063700656);
    ensure!(
        s.clone_dtoh(&g_out)? == vec![want_gelu; 8],
        "q38_gelu did not preserve exact BF16 output"
    );
    println!("JOINT_BF16_KERNELS ok bias_add=bf16 layer_norm=bf16 gelu=bf16");
    Ok(())
}
