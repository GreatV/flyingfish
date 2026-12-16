use super::*;
use crate::backend::gpu::Device;
#[cfg(feature = "cuda")]
use crate::backend::gpu::calibrate::closure::Closure;
#[cfg(feature = "cuda")]
use crate::backend::gpu::ops::blas::Blas;
#[cfg(feature = "cuda")]
use crate::backend::gpu::ops::common::Ops;
#[cfg(feature = "cuda")]
use crate::backend::gpu::weights::StoredTensor;
#[cfg(feature = "cuda")]
use crate::format::checkpoint::TensorEntry;
#[cfg(feature = "cuda")]
use crate::format::checkpoint::TensorManifest;
#[cfg(feature = "cuda")]
use crate::format::checkpoint::TensorScope;
#[cfg(feature = "cuda")]
use crate::plan::op_contract::ExecutionPhase;
#[cfg(feature = "cuda")]
use std::rc::Rc;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window required"]
fn nvfp4_ada_shared_stripe_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::view;
    crate::test_support::gpu_window("GPU window required")?;
    let d = Device::new(0)?;
    let stream = &d.stream;
    let ops = NvFp4Ops::new(&d)?;
    let parent_kernel = &ops.small[0];
    let stripe = ops
        .shared_stripe
        .as_ref()
        .context("requires a device with shared NVFP4 stripes")?;
    let (aligned, tail) = (&stripe.aligned, &stripe.tail);
    for (n, k) in [
        (4usize, 1024usize),
        (3, 1008),
        (5, 1040),
        (1, 16),
        (256 * 254, 1024),
        (17408, 5120),
        (5120, 17408),
        (10240, 5120),
        (6144, 5120),
        (5120, 6144),
        (12288, 5120),
        (1024, 5120),
        (248320, 5120),
    ] {
        let selected = ops.small_kernel(1, n as u32, k as u32);
        let expected_kernel = if n % 4 == 0 && k % 1024 == 0 {
            aligned
        } else {
            tail
        };
        assert!(std::ptr::eq(selected, expected_kernel), "{n}x{k}");
        assert!(std::ptr::eq(
            ops.small_kernel(2, n as u32, k as u32),
            &ops.small[1]
        ));
        let sweep = n == 256 * 254;
        let (codes, scales) = if sweep {
            // Each row isolates one packed pair at one finite E4M3 scale.
            let mut codes = vec![0u8; n * k / 2];
            let mut scales = vec![0u8; n * k / 16];
            for row in 0..n {
                let pair = row * 73 % (k / 2);
                let scale = (row / 256) as u8;
                codes[row * (k / 2) + pair] = row as u8;
                scales[row * (k / 16) + pair / 8] = scale + u8::from(scale >= 127);
            }
            (stream.clone_htod(&codes)?, stream.clone_htod(&scales)?)
        } else {
            let pattern: Vec<u8> = (0..251).map(|i| (i * 73) as u8).collect();
            let codes = pattern
                .iter()
                .copied()
                .cycle()
                .take(n * k / 2)
                .collect::<Vec<_>>();
            let scales = (0x30u8..0x51).cycle().take(n * k / 16).collect::<Vec<_>>();
            (stream.clone_htod(&codes)?, stream.clone_htod(&scales)?)
        };
        let gain = stream.clone_htod(&[0.015625f32])?;
        let run = |f: &CudaFunction, xs: &[bf16]| -> Result<Vec<bf16>> {
            let x = stream.clone_htod(xs)?;
            let guard = bf16::from_bits(0x7fb1);
            let mut y = stream.clone_htod(&vec![guard; n + 16])?;
            unsafe {
                stream
                    .launch_builder(f)
                    .arg(&codes)
                    .arg(&scales)
                    .arg(&gain)
                    .arg(&x)
                    .arg(&mut y.slice_mut(8..8 + n))
                    .arg(&(n as i32))
                    .arg(&(k as i32))
                    .launch(crate::backend::gpu::ops::common::grid(n.div_ceil(4), 128))?;
            }
            let output = stream.clone_dtoh(&y)?;
            ensure!(
                output[..8]
                    .iter()
                    .chain(&output[n + 8..])
                    .all(|v| v.to_bits() == guard.to_bits()),
                "GEMV output guard at {n}x{k}"
            );
            Ok(output[8..8 + n].to_vec())
        };
        let compare = |xs: &[bf16]| -> Result<Vec<bf16>> {
            let expected = run(parent_kernel, xs)?;
            let got = run(selected, xs)?;
            ensure!(
                got.iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "shared-x stripe mismatch at {n}x{k}"
            );
            Ok(expected)
        };
        if sweep {
            let mut xs = [bf16::ONE, bf16::ZERO].repeat(k / 2);
            let low = compare(&xs)?;
            xs.rotate_left(1);
            let high = compare(&xs)?;
            for (row, value) in high.iter().enumerate() {
                let swapped = (row & !255) | usize::from((row as u8).rotate_left(4));
                ensure!(*value == low[swapped], "swapped pair at row {row}");
            }
            // 252 nonzero scales and 238 pairs with distinct decoded magnitudes or signs.
            let changes = low.iter().zip(&high).filter(|(a, b)| a != b).count();
            ensure!(changes == 252 * 238, "nibble swap changed {changes} rows");
        } else {
            let mut xs: Vec<_> = (0..k)
                .map(|i| bf16::from_f32(((i * 17 % 127) as f32 - 63.) / 64.))
                .collect();
            let original = compare(&xs)?;
            xs.rotate_left(8);
            ensure!(compare(&xs)? != original, "stripe control at {n}x{k}");
        }
    }
    let meta = stream.clone_htod(&[0i32, 1, 1, 1, 1, 0, 0, 0])?;
    let domain = crate::backend::gpu::contracts::RowDomain {
        meta: crate::backend::gpu::contracts::SeqRef {
            ptr: meta.device_ptr(stream).0,
        },
        row_base: 0,
        row_capacity: 1,
    };
    let guard = bf16::from_bits(0x7fb1);
    let bit_diffs = |a: &[bf16], b: &[bf16]| -> Result<usize> {
        ensure!(a.len() == b.len(), "bit comparison length mismatch");
        Ok(a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count())
    };
    let check_guard = |raw: &[bf16], n: usize| -> Result<Vec<bf16>> {
        ensure!(
            raw.len() == n + 16
                && raw[..8]
                    .iter()
                    .chain(&raw[n + 8..])
                    .all(|v| v.to_bits() == guard.to_bits()),
            "fusion output guard at n={n}"
        );
        Ok(raw[8..8 + n].to_vec())
    };
    let make_weight = |n: usize,
                       k: usize,
                       salt: usize|
     -> Result<(
        crate::backend::gpu::CudaSlice<u8>,
        crate::backend::gpu::CudaSlice<u8>,
        crate::backend::gpu::CudaSlice<f32>,
    )> {
        let codes: Vec<u8> = (0..n * k / 2)
            .map(|i| ((i * 73 + salt * 37) % 251) as u8)
            .collect();
        let scales: Vec<u8> = (0..n * k / 16)
            .map(|i| 0x30u8 + ((i * 11 + salt * 5) % 33) as u8)
            .collect();
        let gain = [0.015625f32, 0.013671875, 0.01171875][salt % 3];
        Ok((
            stream.clone_htod(&codes)?,
            stream.clone_htod(&scales)?,
            stream.clone_htod(&[gain])?,
        ))
    };
    let make_x = |k: usize| -> Vec<bf16> {
        (0..k)
            .map(|i| bf16::from_f32(((i * 17 % 127) as f32 - 63.) / 64.))
            .collect()
    };
    let common = crate::backend::gpu::ops::common::CommonOpsRef::new(&d.ctx)?;
    for (n, k) in [(1024usize, 1024usize), (17408, 5120)] {
        let (gate_codes, gate_scales, gate_gain) = make_weight(n, k, 0)?;
        let (up_codes, up_scales, up_gain) = make_weight(n, k, 1)?;
        let gate_c = view(
            &gate_codes,
            stream,
            0,
            [n as u32, (k / 2) as u32],
            [(k / 2) as u64, 1],
        )?;
        let gate_s = view(
            &gate_scales,
            stream,
            0,
            [n as u32, (k / 16) as u32],
            [(k / 16) as u64, 1],
        )?;
        let gate_g = view(&gate_gain, stream, 0, [1], [1])?;
        let up_c = view(
            &up_codes,
            stream,
            0,
            [n as u32, (k / 2) as u32],
            [(k / 2) as u64, 1],
        )?;
        let up_s = view(
            &up_scales,
            stream,
            0,
            [n as u32, (k / 16) as u32],
            [(k / 16) as u64, 1],
        )?;
        let up_g = view(&up_gain, stream, 0, [1], [1])?;
        let gate_w = LinearWeightRef::NvFp4 {
            codes: gate_c,
            scale: gate_s,
            global_scale: gate_g,
        };
        let up_w = LinearWeightRef::NvFp4 {
            codes: up_c,
            scale: up_s,
            global_scale: up_g,
        };
        let x_buf = stream.clone_htod(&make_x(k))?;
        let xv = view(&x_buf, stream, 0, [1, k as u32], [k as u64, 1])?;
        let gate_buf = stream.clone_htod(&vec![guard; n + 16])?;
        let mut gate_out = TensorMut(view(&gate_buf, stream, 8, [1, n as u32], [n as u64, 1])?);
        ops.gemm(stream, gate_c, gate_s, gate_g, xv, &mut gate_out)?;
        let gate_data = check_guard(&stream.clone_dtoh(&gate_buf)?, n)?;
        let up_buf = stream.clone_htod(&vec![guard; n + 16])?;
        let mut up_out = TensorMut(view(&up_buf, stream, 8, [1, n as u32], [n as u64, 1])?);
        ops.gemm(stream, up_c, up_s, up_g, xv, &mut up_out)?;
        let up_data = check_guard(&stream.clone_dtoh(&up_buf)?, n)?;
        ensure!(
            bit_diffs(&gate_data, &up_data)? > 0,
            "gate/up fixture weights coincide at {n}x{k}"
        );
        let act_buf = stream.clone_htod(&vec![guard; n + 16])?;
        let gate_h = view(
            &gate_buf,
            stream,
            8,
            [1, 1, n as u32],
            [n as u64, n as u64, 1],
        )?;
        let up_h = view(
            &up_buf,
            stream,
            8,
            [1, 1, n as u32],
            [n as u64, n as u64, 1],
        )?;
        let mut act_out = TensorMut(view(
            &act_buf,
            stream,
            8,
            [1, 1, n as u32],
            [n as u64, n as u64, 1],
        )?);
        common
            .gate
            .swiglu(stream, domain, gate_h, up_h, &mut act_out)?;
        let act_data = check_guard(&stream.clone_dtoh(&act_buf)?, n)?;
        let fused_buf = stream.clone_htod(&vec![guard; n + 16])?;
        let mut fused_out = TensorMut(view(&fused_buf, stream, 8, [1, n as u32], [n as u64, 1])?);
        ops.gemm_swiglu(stream, gate_w, up_w, xv, &mut fused_out)?;
        let fused_data = check_guard(&stream.clone_dtoh(&fused_buf)?, n)?;
        let diffs = bit_diffs(&fused_data, &act_data)?;
        ensure!(diffs == 0, "swiglu mismatch at {n}x{k}: {diffs} bit diffs");
        let swap_buf = stream.clone_htod(&vec![guard; n + 16])?;
        let mut swap_out = TensorMut(view(&swap_buf, stream, 8, [1, n as u32], [n as u64, 1])?);
        ops.gemm_swiglu(stream, up_w, gate_w, xv, &mut swap_out)?;
        let swap_data = check_guard(&stream.clone_dtoh(&swap_buf)?, n)?;
        let swap_diffs = bit_diffs(&swap_data, &fused_data)?;
        ensure!(swap_diffs > 0, "swapped gate/up control at {n}x{k}");
        let common_once = crate::backend::gpu::ops::common::CommonOpsRef::new_with_swiglu_rounding(
            &d.ctx,
            crate::model_spec::SwigluRounding::Once,
            0.0,
        )?;
        let once_buf = stream.clone_htod(&vec![guard; n + 16])?;
        let mut once_out = TensorMut(view(
            &once_buf,
            stream,
            8,
            [1, 1, n as u32],
            [n as u64, n as u64, 1],
        )?);
        common_once
            .gate
            .swiglu(stream, domain, gate_h, up_h, &mut once_out)?;
        let once_data = check_guard(&stream.clone_dtoh(&once_buf)?, n)?;
        let once_diffs = bit_diffs(&once_data, &fused_data)?;
        ensure!(once_diffs > 0, "single-round control at {n}x{k}");
        let bad = stream.alloc_zeros::<bf16>(n)?;
        let mut bad_out = TensorMut(view(
            &bad,
            stream,
            0,
            [1, (n - 4) as u32],
            [(n - 4) as u64, 1],
        )?);
        ensure!(
            ops.gemm_swiglu(stream, gate_w, up_w, xv, &mut bad_out)
                .is_err(),
            "swiglu shape guard at {n}x{k}"
        );
        eprintln!(
            "NVFP4_STRIPE_SWIGLU n={n} k={k} bit_diffs={diffs} swap_diffs={swap_diffs} once_diffs={once_diffs}"
        );
    }
    for sizes in [&[10240usize, 6144][..], &[12288usize, 1024, 1024][..]] {
        let k = 5120usize;
        let x_buf = stream.clone_htod(&make_x(k))?;
        let xv = view(&x_buf, stream, 0, [1, k as u32], [k as u64, 1])?;
        let mut storages = Vec::with_capacity(3);
        let mut weights = Vec::new();
        for (salt, &n) in sizes.iter().enumerate() {
            let (codes, scales, gain) = make_weight(n, k, salt)?;
            let codes_v = view(
                &codes,
                stream,
                0,
                [n as u32, (k / 2) as u32],
                [(k / 2) as u64, 1],
            )?;
            let scales_v = view(
                &scales,
                stream,
                0,
                [n as u32, (k / 16) as u32],
                [(k / 16) as u64, 1],
            )?;
            let gain_v = view(&gain, stream, 0, [1], [1])?;
            storages.push((codes, scales, gain));
            weights.push(LinearWeightRef::NvFp4 {
                codes: codes_v,
                scale: scales_v,
                global_scale: gain_v,
            });
        }
        let mut refs = Vec::new();
        for (index, &n) in sizes.iter().enumerate() {
            let buf = stream.clone_htod(&vec![guard; n + 16])?;
            let mut out = TensorMut(view(&buf, stream, 8, [1, n as u32], [n as u64, 1])?);
            let LinearWeightRef::NvFp4 {
                codes,
                scale,
                global_scale,
            } = weights[index]
            else {
                unreachable!()
            };
            ops.gemm(stream, codes, scale, global_scale, xv, &mut out)?;
            let data = check_guard(&stream.clone_dtoh(&buf)?, n)?;
            refs.push(data);
        }
        let mut fused_bufs = Vec::with_capacity(sizes.len());
        for &n in sizes {
            fused_bufs.push(stream.clone_htod(&vec![guard; n + 16])?);
        }
        let mut outs = Vec::with_capacity(sizes.len());
        for (index, &n) in sizes.iter().enumerate() {
            outs.push(TensorMut(view(
                &fused_bufs[index],
                stream,
                8,
                [1, n as u32],
                [n as u64, 1],
            )?));
        }
        ops.gemm_group(stream, &weights, xv, &outs)?;
        let mut total_diffs = 0usize;
        for (index, &n) in sizes.iter().enumerate() {
            let data = check_guard(&stream.clone_dtoh(&fused_bufs[index])?, n)?;
            total_diffs += bit_diffs(&data, &refs[index])?;
        }
        ensure!(
            total_diffs == 0,
            "group mismatch sizes={sizes:?}: {total_diffs} bit diffs"
        );
        let perm: Vec<usize> = if sizes.len() == 3 {
            vec![0, 2, 1]
        } else {
            vec![1, 0]
        };
        let permuted: Vec<LinearWeightRef> = perm.iter().map(|&i| weights[i]).collect();
        let mut perm_bufs = Vec::with_capacity(sizes.len());
        let mut perm_outs = Vec::with_capacity(sizes.len());
        for &source in &perm {
            let n = sizes[source];
            perm_bufs.push(stream.clone_htod(&vec![guard; n + 16])?);
            perm_outs.push(TensorMut(view(
                &perm_bufs[perm_outs.len()],
                stream,
                8,
                [1, n as u32],
                [n as u64, 1],
            )?));
        }
        ops.gemm_group(stream, &permuted, xv, &perm_outs)?;
        let mut perm_diffs = 0usize;
        let mut wrong_diffs = 0usize;
        for (position, &source) in perm.iter().enumerate() {
            let n = sizes[source];
            let data = check_guard(&stream.clone_dtoh(&perm_bufs[position])?, n)?;
            perm_diffs += bit_diffs(&data, &refs[source])?;
            let other = sizes[position];
            let compare = other.min(n);
            wrong_diffs += bit_diffs(&data[..compare], &refs[position][..compare])?;
        }
        ensure!(
            perm_diffs == 0,
            "group permuted reference mismatch sizes={sizes:?}: {perm_diffs}"
        );
        ensure!(
            wrong_diffs > 0,
            "group matrix-association control sizes={sizes:?}"
        );
        if sizes.len() == 2 {
            let mut bad_bufs = Vec::new();
            for &source in &perm {
                bad_bufs.push(stream.alloc_zeros::<bf16>(sizes[source])?);
            }
            let mut bad = Vec::new();
            for (index, &source) in perm.iter().enumerate() {
                let n = sizes[source];
                bad.push(TensorMut(view(
                    &bad_bufs[index],
                    stream,
                    0,
                    [1, n as u32],
                    [n as u64, 1],
                )?));
            }
            ensure!(
                ops.gemm_group(stream, &weights, xv, &bad).is_err(),
                "group shape guard sizes={sizes:?}"
            );
        }
        let one = [weights[0]];
        ensure!(
            ops.gemm_group(stream, &one, xv, &outs[..1]).is_err(),
            "group arity guard sizes={sizes:?}"
        );
        eprintln!(
            "NVFP4_STRIPE_GROUP sizes={sizes:?} bit_diffs={total_diffs} perm_diffs={perm_diffs} wrong_diffs={wrong_diffs}"
        );
    }
    {
        let (n, k) = (5120usize, 17408usize);
        let (down_codes, down_scales, down_gain) = make_weight(n, k, 0)?;
        let down_c = view(
            &down_codes,
            stream,
            0,
            [n as u32, (k / 2) as u32],
            [(k / 2) as u64, 1],
        )?;
        let down_s = view(
            &down_scales,
            stream,
            0,
            [n as u32, (k / 16) as u32],
            [(k / 16) as u64, 1],
        )?;
        let down_g = view(&down_gain, stream, 0, [1], [1])?;
        let down_w = LinearWeightRef::NvFp4 {
            codes: down_c,
            scale: down_s,
            global_scale: down_g,
        };
        let x_buf = stream.clone_htod(&make_x(k))?;
        let xv = view(&x_buf, stream, 0, [1, k as u32], [k as u64, 1])?;
        let down_buf = stream.alloc_zeros::<bf16>(n)?;
        let mut down_out = TensorMut(view(&down_buf, stream, 0, [1, n as u32], [n as u64, 1])?);
        ops.gemm(stream, down_c, down_s, down_g, xv, &mut down_out)?;
        let down_only = stream.clone_dtoh(&down_buf)?;
        let residual_values: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32(((i * 29 % 107) as f32 - 53.) / 32.))
            .collect();
        let mut residual_ref = stream.clone_htod(&residual_values)?;
        let residual_ops = Ops::new(&d.ctx)?;
        unsafe {
            stream
                .launch_builder(&residual_ops.residual)
                .arg(&mut residual_ref)
                .arg(&down_buf)
                .arg(&(n as i32))
                .launch(crate::backend::gpu::ops::common::flat(n))?;
        }
        let expected = stream.clone_dtoh(&residual_ref)?;
        let mut fused_buf = stream.clone_htod(&vec![guard; n + 16])?;
        stream.memcpy_htod(&residual_values, &mut fused_buf.slice_mut(8..8 + n))?;
        let mut fused_out = TensorMut(view(&fused_buf, stream, 8, [1, n as u32], [n as u64, 1])?);
        ops.gemm_residual(stream, down_w, xv, &mut fused_out)?;
        let fused_data = check_guard(&stream.clone_dtoh(&fused_buf)?, n)?;
        let diffs = bit_diffs(&fused_data, &expected)?;
        ensure!(diffs == 0, "residual fusion mismatch: {diffs} bit diffs");
        let down_control = bit_diffs(&fused_data, &down_only)?;
        let old_control = bit_diffs(&fused_data, &residual_values)?;
        ensure!(
            down_control > 0 && old_control > 0,
            "residual fusion controls: down={down_control} old={old_control}"
        );
        let bad = stream.alloc_zeros::<bf16>(n)?;
        let mut bad_out = TensorMut(view(
            &bad,
            stream,
            0,
            [1, (n - 8) as u32],
            [(n - 8) as u64, 1],
        )?);
        ensure!(
            ops.gemm_residual(stream, down_w, xv, &mut bad_out).is_err(),
            "residual shape guard"
        );
        eprintln!(
            "NVFP4_STRIPE_RESIDUAL n={n} k={k} bit_diffs={diffs} wrong_down_diffs={down_control} wrong_residual_diffs={old_control}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn nvfp4_stripe_guard_child(mode: &str) -> Result<()> {
    let d = Device::new(0)?;
    let s = &d.stream;
    let outcome = (|| -> Result<()> {
        match mode {
            "swiglu-block" | "swiglu-align" | "swiglu-grid" | "swiglu-shape" | "group-block"
            | "group-align" | "group-grid" | "group-shape" | "group-missing" | "residual-block"
            | "residual-align" | "residual-grid" | "residual-shape" => {
                let ops = NvFp4Ops::new(&d)?;
                let stripe = ops
                    .shared_stripe
                    .as_ref()
                    .context("NVFP4 shared stripe unavailable")?;
                let (n, k) = (8usize, 1024usize);
                let codes = s.alloc_zeros::<u8>(n * k / 2)?;
                let scales = s.alloc_zeros::<u8>(n * k / 16)?;
                let gain = s.clone_htod(&[0.015625f32])?;
                let x = s.alloc_zeros::<bf16>(k)?;
                let y = s.alloc_zeros::<bf16>(n)?;
                let w_p = codes.device_ptr(s).0;
                let sc_p = scales.device_ptr(s).0;
                let g_p = gain.device_ptr(s).0;
                let x_p = x.device_ptr(s).0;
                let y_p = y.device_ptr(s).0;
                if mode.starts_with("swiglu") {
                    let (block, grid, x_arg, n_arg) = match mode {
                        "swiglu-block" => (128u32, (n / 4) as u32, x_p, n as i32),
                        "swiglu-align" => (256, (n / 4) as u32, x_p + 2, n as i32),
                        "swiglu-grid" => (256, (n / 4 + 1) as u32, x_p, n as i32),
                        _ => (256, 1, x_p, 6i32),
                    };
                    let k_arg = k as i32;
                    unsafe {
                        s.launch_builder(&stripe.swiglu)
                            .arg(&w_p)
                            .arg(&sc_p)
                            .arg(&g_p)
                            .arg(&w_p)
                            .arg(&sc_p)
                            .arg(&g_p)
                            .arg(&x_arg)
                            .arg(&y_p)
                            .arg(&n_arg)
                            .arg(&k_arg)
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (grid, 1, 1),
                                block_dim: (block, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                } else if mode.starts_with("residual") {
                    let (block, grid, x_arg, n_arg) = match mode {
                        "residual-block" => (64u32, (n / 4) as u32, x_p, n as i32),
                        "residual-align" => (128, (n / 4) as u32, x_p + 2, n as i32),
                        "residual-grid" => (128, (n / 4 + 1) as u32, x_p, n as i32),
                        _ => (128, 1, x_p, 6i32),
                    };
                    let k_arg = k as i32;
                    unsafe {
                        s.launch_builder(&stripe.residual)
                            .arg(&w_p)
                            .arg(&sc_p)
                            .arg(&g_p)
                            .arg(&x_arg)
                            .arg(&y_p)
                            .arg(&n_arg)
                            .arg(&k_arg)
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (grid, 1, 1),
                                block_dim: (block, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                } else {
                    let (block, grid, x_arg, n0, n1, w1) = match mode {
                        "group-block" => (128u32, 2u32, x_p, 8i32, 8i32, w_p),
                        "group-align" => (256, 2, x_p + 2, 8, 8, w_p),
                        "group-grid" => (256, 1, x_p, 8, 8, w_p),
                        "group-shape" => (256, 2, x_p, 12, 8, w_p),
                        _ => (256, 2, x_p, 8, 8, 0),
                    };
                    let n2 = 0i32;
                    let zero = 0u64;
                    let k_arg = k as i32;
                    unsafe {
                        s.launch_builder(&stripe.group)
                            .arg(&w_p)
                            .arg(&sc_p)
                            .arg(&g_p)
                            .arg(&y_p)
                            .arg(&n0)
                            .arg(&w1)
                            .arg(&sc_p)
                            .arg(&g_p)
                            .arg(&y_p)
                            .arg(&n1)
                            .arg(&zero)
                            .arg(&zero)
                            .arg(&zero)
                            .arg(&zero)
                            .arg(&n2)
                            .arg(&x_arg)
                            .arg(&k_arg)
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (grid, 1, 1),
                                block_dim: (block, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                }
                s.synchronize().context("synchronize NVFP4 guard")
            }
            _ => anyhow::bail!("unknown NVFP4 guard mode {mode}"),
        }
    })();
    match outcome {
        Err(err) if crate::backend::gpu::testing::is_device_trap(&err) => std::process::exit(3),
        Err(err) => Err(err),
        Ok(()) => anyhow::bail!("NVFP4 guard {mode} did not trap"),
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn nvfp4_stripe_guard_traps_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    if let Ok(mode) = std::env::var("FF_NVFP4_GUARD") {
        return nvfp4_stripe_guard_child(&mode);
    }
    for mode in [
        "swiglu-block",
        "swiglu-align",
        "swiglu-grid",
        "swiglu-shape",
        "group-block",
        "group-align",
        "group-grid",
        "group-shape",
        "group-missing",
        "residual-block",
        "residual-align",
        "residual-grid",
        "residual-shape",
    ] {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "nvfp4_stripe_guard_traps_gpu",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(crate::test_support::GPU_WINDOW, "granted")
            .env("FF_NVFP4_GUARD", mode)
            .status()?;
        ensure!(
            status.code() == Some(3),
            "NVFP4 guard {mode} child exit {:?} != 3",
            status.code()
        );
        println!("PASS NVFP4_GUARD mode={mode} child_exit=3");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn sm90_fp8_wgmma_tma_eligibility_and_layout() -> Result<()> {
    use crate::backend::gpu::tma::u8_matrix_geometry;
    let hopper = |sm, optin| DeviceArchitecture::Cuda(sm).hopper(optin);
    assert_eq!(std::mem::size_of::<TensorMapArg>(), 128);
    assert!(std::mem::align_of::<TensorMapArg>() >= 64);
    assert!(sm90_fp8_wgmma_eligible(
        hopper(90, 232_448),
        17,
        4096,
        0x1000,
        0x2000
    ));
    assert!(!sm90_fp8_wgmma_eligible(
        hopper(89, 232_448),
        17,
        4096,
        0x1000,
        0x2000
    ));
    assert!(!sm90_fp8_wgmma_eligible(
        hopper(90, 101_376),
        17,
        4096,
        0x1000,
        0x2000
    ));
    assert!(!sm90_fp8_wgmma_eligible(
        hopper(90, 232_448),
        8,
        4096,
        0x1000,
        0x2000
    ));
    assert!(!sm90_fp8_wgmma_eligible(
        hopper(90, 232_448),
        17,
        261,
        0x1000,
        0x2000
    ));
    assert!(!sm90_fp8_wgmma_eligible(
        hopper(90, 232_448),
        17,
        4096,
        0x1008,
        0x2000
    ));
    assert_eq!(
        u8_matrix_geometry(0x1000, 4096, 1536, 128)?,
        ([4096, 1536], [4096], [128, 128])
    );
    assert!(u8_matrix_geometry(0, 4096, 1536, 128).is_err());
    assert!(u8_matrix_geometry(0x1008, 4096, 1536, 128).is_err());
    assert!(u8_matrix_geometry(0x1000, 261, 259, 128).is_err());

    assert!(sm120_fp8_eligible(9, 16, 0x1000, 0x2000));
    assert!(!sm120_fp8_eligible(8, 128, 0x1000, 0x2000));
    assert!(!sm120_fp8_eligible(16, 261, 0x1000, 0x2000));
    assert!(!sm120_fp8_eligible(16, 128, 0x1008, 0x2000));
    assert_eq!(sm120_fp8_grid_blocks(65, 129), 4);
    assert_eq!(fp8_dequant_grid_blocks(129, 272, true), 9);
    assert_eq!(fp8_dequant_grid_blocks(129, 257, true), 130);
    assert_eq!(fp8_dequant_grid_blocks(152_064, 5120, true), 65535);
    assert_eq!(fp8_dequant_grid_blocks(256, 256, false), 256);
    Ok(())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window required"]
fn nvfp4_hopper_identity_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::view;
    crate::test_support::gpu_window("GPU window required")?;
    let d = Device::new(0)?;
    let stream = &d.stream;
    let module = crate::backend::gpu::cubin::module(&d.ctx, "nvfp4_linear")?;
    let m64 = module.load_function("nvfp4_mma_bf16_m64")?;
    let m128 = module.load_function("nvfp4_mma_bf16_m128")?;
    let triple = NvFp4Ops::three_stage(&d.ctx, &module, [&m64, &m128])?;
    let hopper = HopperNvFp4::bind(&d)?;
    let fp16 = d.info.arch.fp16_stored_half();
    let word = |value: f32| {
        if fp16 {
            half::f16::from_f32(value).to_bits()
        } else {
            bf16::from_f32(value).to_bits()
        }
    };
    let gain = 0.013183594f32;
    let weight = |code: u8, block: u8| {
        word(
            crate::numerics::fp8::decode_e2m1(code)
                * (crate::numerics::fp8::decode_e4m3(block) * gain),
        )
    };
    for (m, n, k) in [
        (64usize, 128usize, 64usize),
        (128, 128, 192),
        (17, 131, 64),
        (127, 129, 80),
    ] {
        let scale: Vec<u8> = (0..n * k / 16)
            .map(|i| 0x31 + ((i * 13 + i / (k / 16)) % 28) as u8)
            .collect();
        let codes: Vec<u8> = (0..n * k / 2)
            .map(|i| (i * 73 + i / 17 + 31) as u8)
            .collect();
        let select = |r: usize| (r % 64 + 64 * (r % k.div_ceil(64))) % k;
        let input: Vec<_> = (0..m * k)
            .map(|i| bf16::from_bits(word(if i % k == select(i / k) { 1. } else { 0. })))
            .collect();
        let w = stream.clone_htod(&codes)?;
        let s = stream.clone_htod(&scale)?;
        let g = stream.clone_htod(&[gain])?;
        let x = stream.clone_htod(&input)?;
        let mut y = stream.alloc_zeros::<bf16>(m * n)?;
        let idx = usize::from(m > 64);
        let parent = if idx == 0 { &m64 } else { &m128 };
        let bm = if idx == 0 { 64 } else { 128 };
        let config = crate::backend::gpu::LaunchConfig {
            grid_dim: ((n.div_ceil(128) * m.div_ceil(bm)) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(parent)
                .arg(&w)
                .arg(&s)
                .arg(&g)
                .arg(&x)
                .arg(&mut y)
                .arg(&(m as i32))
                .arg(&(n as i32))
                .arg(&(k as i32))
                .launch(config)?;
        }
        let baseline = stream.clone_dtoh(&y)?;
        let mut candidates = Vec::new();
        if let Some(fns) = &triple {
            let mut dest = stream.alloc_zeros::<bf16>(m * n)?;
            unsafe {
                stream
                    .launch_builder(&fns[idx])
                    .arg(&w)
                    .arg(&s)
                    .arg(&g)
                    .arg(&x)
                    .arg(&mut dest)
                    .arg(&(m as i32))
                    .arg(&(n as i32))
                    .arg(&(k as i32))
                    .launch(crate::backend::gpu::LaunchConfig {
                        shared_mem_bytes: NvFp4Ops::THREE_BYTES[idx],
                        ..config
                    })?;
            }
            candidates.push(stream.clone_dtoh(&dest)?);
        }
        if let Some(h) = &hopper
            && m.is_multiple_of(64)
            && n.is_multiple_of(128)
            && k.is_multiple_of(64)
        {
            let (m32, n32, k32) = (m as u32, n as u32, k as u32);
            let dest = stream.alloc_zeros::<bf16>(m * n)?;
            h.run(
                stream,
                view(&w, stream, 0, [n32, k32 / 2], [u64::from(k32 / 2), 1])?,
                view(&s, stream, 0, [n32, k32 / 16], [u64::from(k32 / 16), 1])?,
                view(&g, stream, 0, [1], [1])?,
                view(&x, stream, 0, [m32, k32], [u64::from(k32), 1])?,
                &mut TensorMut(view(&dest, stream, 0, [m32, n32], [u64::from(n32), 1])?),
            )?;
            candidates.push(stream.clone_dtoh(&dest)?);
        }
        if candidates.is_empty() {
            candidates.push(baseline.clone());
        }
        for got in &candidates {
            let mut control = 0;
            for r in 0..m {
                for o in 0..n {
                    let col = select(r);
                    let nib = (codes[(o * k + col) / 2] >> (4 * (col % 2))) & 15;
                    let group = o * (k / 16) + col / 16;
                    let expected = weight(nib, scale[group]);
                    let wrong = weight(nib, scale[o * (k / 16) + (col / 16 + 1) % (k / 16)]);
                    control += usize::from(expected != wrong);
                    let actual = got[r * n + o].to_bits();
                    ensure!(
                        actual == expected && actual == baseline[r * n + o].to_bits(),
                        "NVFP4 tile differs at ({r},{o}) K={k} group={group}"
                    );
                }
            }
            ensure!(control > 0, "group permutation control failed");
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn nvfp4_materialize_vector_words_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::view;
    use cudarc::driver::{DriverError, sys::CUresult};
    use std::process::Command;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    device.finish_upload()?;
    let s = &device.stream;
    let half = device.info.arch.fp16_stored_half();
    let ops = NvFp4Ops::new(&device)?;
    let fault = std::env::var("FF_NVFP4_DEQUANT_FAULT").ok();
    let word = |value: f32| {
        if half {
            half::f16::from_f32(value).to_bits()
        } else {
            bf16::from_f32(value).to_bits()
        }
    };
    let decode = |code: u8, scale: u8, global: f32| {
        let mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
        let value = if code > 8 { -mag } else { mag };
        word(value * (crate::numerics::fp8::decode_e4m3(scale) * global))
    };
    let guard = bf16::from_bits(0x7fb1);
    let mut control = 0;
    let mut seen = [[false; 16]; 256];
    for (n, k) in [(1usize, 16usize), (127, 16), (129, 16), (3, 17408)] {
        let mut codes = vec![0u8; n * k / 2];
        let mut scales = vec![0u8; n * k / 16];
        let global = match fault.as_deref() {
            Some("global") => f32::INFINITY,
            Some("range") => 65_520.0,
            _ => -0.875,
        };
        for (g, (chunk, scale)) in codes
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(&mut scales)
            .enumerate()
        {
            let code = (g * 73 + 5) as u8;
            *scale = if code & 127 == 127 { code - 1 } else { code };
            for (j, b) in chunk.iter_mut().enumerate() {
                let lo = ((g * 7 + j * 2) & 15) as u8;
                let hi = (lo + 1) & 15;
                *b = lo | (hi << 4);
                seen[usize::from(*scale)][usize::from(lo)] = true;
                seen[usize::from(*scale)][usize::from(hi)] = true;
            }
        }
        if fault.as_deref() == Some("range") {
            scales[0] = 0x38;
            codes[0] = 0x22;
        }
        if fault.as_deref() == Some("scale") {
            scales[0] = 0x7f;
        }
        let w = s.clone_htod(&codes)?;
        let scales_dev = s.clone_htod(&scales)?;
        let scalar = s.clone_htod(&[global])?;
        let wv = view(&w, s, 0, [n as u32, (k / 2) as u32], [(k / 2) as u64, 1])?;
        let sv = view(
            &scales_dev,
            s,
            0,
            [n as u32, (k / 16) as u32],
            [(k / 16) as u64, 1],
        )?;
        let gv = view(&scalar, s, 0, [1], [1])?;
        for single_block in [false, true] {
            let dst = s.clone_htod(&vec![guard; n * k + 16])?;
            let mut y = TensorMut(view(&dst, s, 8, [n as u32, k as u32], [k as u64, 1])?);
            let issue = if single_block {
                // The single CTA traverses the complete extent by grid stride.
                unsafe {
                    s.launch_builder(&ops.dequant)
                        .arg(&wv.ptr)
                        .arg(&sv.ptr)
                        .arg(&gv.ptr)
                        .arg(&y.0.ptr)
                        .arg(&(n as i32))
                        .arg(&(k as i32))
                        .launch(crate::backend::gpu::ops::common::grid(1, 256))
                        .map(|_| ())
                        .map_err(anyhow::Error::from)
                }
            } else {
                ops.materialize(s, wv, sv, gv, &mut y)
            };
            let result = issue.and_then(|_| Ok(s.synchronize()?));
            if let Some(arm) = &fault {
                let error = result.expect_err("invalid NVFP4 input was accepted");
                if arm == "global" {
                    let code = error
                        .downcast_ref::<DriverError>()
                        .context("unexpected NVFP4 error type")?
                        .0;
                    ensure!(
                        matches!(
                            code,
                            CUresult::CUDA_ERROR_LAUNCH_FAILED
                                | CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION
                        ),
                        "unexpected CUDA result {code:?} for {arm}"
                    );
                } else {
                    let msg = format!("{error:#}");
                    ensure!(
                        msg.contains("NVFP4 projection FP16 output is non-finite or above 65504"),
                        "unexpected NVFP4 latch error for {arm}: {msg}"
                    );
                    let safe_g = s.clone_htod(&[-0.875f32])?;
                    let mut safe_scales = scales.clone();
                    safe_scales[0] = 0x38;
                    let safe_s = s.clone_htod(&safe_scales)?;
                    let sv_ok = view(
                        &safe_s,
                        s,
                        0,
                        [n as u32, (k / 16) as u32],
                        [(k / 16) as u64, 1],
                    )?;
                    let gv_ok = view(&safe_g, s, 0, [1], [1])?;
                    ops.materialize(s, wv, sv_ok, gv_ok, &mut y)?;
                    crate::backend::gpu::testing::capture(s, || {
                        ops.materialize(s, wv, sv, gv, &mut y)
                    })?
                    .launch()
                    .expect_err("NVFP4 graph replay overflow escaped");
                    ops.materialize(s, wv, sv_ok, gv_ok, &mut y)?;
                }
                std::process::exit(42);
            }
            result?;
            let actual = s.clone_dtoh(&dst)?;
            assert!(
                actual[..8]
                    .iter()
                    .chain(&actual[8 + n * k..])
                    .all(|v| v.to_bits() == guard.to_bits())
            );
            for (i, v) in actual[8..8 + n * k].iter().enumerate() {
                let shift = (i % 2) * 4;
                let packed = codes[i / 2];
                let target = decode((packed >> shift) & 15, scales[i / 16], global);
                assert_eq!(
                    v.to_bits(),
                    target,
                    "n={n} k={k} i={i} single_cta={single_block}"
                );
                control += usize::from(
                    target != decode((packed >> (4 - shift)) & 15, scales[i / 16], global),
                );
            }
        }
    }
    for (scale, values) in seen.iter().enumerate() {
        if scale & 127 != 127 {
            assert!(
                values.iter().all(|&v| v),
                "missing nibble for scale {scale}"
            );
        }
    }
    assert!(control > 0);
    let path = concat!(module_path!(), "::nvfp4_materialize_vector_words_gpu");
    let name = path.split_once("::").context("test crate module")?.1;
    for arm in ["global", "range", "scale"] {
        if !half && arm != "global" {
            continue;
        }
        let status = Command::new(std::env::current_exe()?)
            .args([name, "--exact", "--include-ignored", "--test-threads=1"])
            .env("FF_NVFP4_DEQUANT_FAULT", arm)
            .status()?;
        ensure!(
            status.code() == Some(42),
            "invalid NVFP4 {arm} child returned {status}"
        );
    }
    println!(
        "NVFP4_VECTOR_WORDS_PASS shapes=8 finite_scale_codes=254 nibbles=16 swapped_differences={control} physical_fp16={half}"
    );
    Ok(())
}

#[test]
fn linear_bounds_and_scale_guards() -> Result<()> {
    use crate::numerics::fp8::Fp8BlockScale;
    use crate::test_support::tensor;
    use safetensors::Dtype;
    let x = tensor::<bf16, 2>(0x100000, [16, 5120])?;
    let w = tensor::<bf16, 2>(0x1000000, [512, 5120])?;
    let y = tensor::<f32, 2>(0x2000000, [16, 512])?;
    assert_eq!(bf16_f32_shape(x, w, y)?, [16, 512, 5120]);
    assert!(
        bf16_f32_shape(
            tensor(0x100000, [17, 5120])?,
            w,
            tensor(0x2000000, [17, 512])?
        )
        .is_err()
    );
    assert!(bf16_f32_shape(tensor(0x100000, [16, 5118])?, w, y).is_err());
    assert!(bf16_f32_shape(x, w, tensor(0x100000, [16, 512])?).is_err());
    assert!(
        tensor::<bf16, 2>(0x100002, [16, 5120])
            .and_then(|v| bf16_f32_shape(v, w, y))
            .is_err()
    );

    let codes = tensor::<u8, 2>(0x1000, [129, 257])?;
    for (dtype, block) in [
        (Dtype::BF16, [128, 128]),
        (Dtype::F32, [128, 128]),
        (Dtype::F8_E8M0, [32, 32]),
    ] {
        let layout = Fp8ScaleLayout::Block(Fp8BlockScale::new(block, dtype)?);
        let shape = layout.scale_shape(129, 257).map(|n| n as u32);
        let bytes = u64::from(shape[0]) * u64::from(shape[1]) * (dtype.bitsize() / 8) as u64;
        let scale = unsafe { Fp8ScaleRef::new(0x1_0000_0000, shape, bytes, dtype)? };
        scale.validate(&codes, layout)?;
        assert_eq!(
            Fp8Ops::check(&codes, scale, layout).is_ok(),
            dtype == Dtype::BF16
        );
        assert!(
            unsafe { Fp8ScaleRef::new(codes.ptr, shape, bytes, dtype)? }
                .validate(&codes, layout)
                .is_err()
        );
        assert!(
            unsafe { Fp8ScaleRef::new(0x1_0000_0000, shape, bytes + 16, dtype)? }
                .validate(&codes, layout)
                .is_err()
        );
        let wrong_dtype = if dtype == Dtype::BF16 {
            Dtype::F32
        } else {
            Dtype::BF16
        };
        let wb = u64::from(shape[0]) * u64::from(shape[1]) * (wrong_dtype.bitsize() / 8) as u64;
        assert!(
            unsafe { Fp8ScaleRef::new(0x1_0000_0000, shape, wb, wrong_dtype)? }
                .validate(&codes, layout)
                .is_err()
        );
    }
    let pc = unsafe { Fp8ScaleRef::new(0x1_0000_0000, [129, 1], 258, Dtype::BF16)? };
    pc.validate(&codes, Fp8ScaleLayout::PerChannel)?;
    assert!(unsafe { Fp8ScaleRef::new(0x1001, [1, 1], 4, Dtype::F32) }.is_err());
    assert!(unsafe { Fp8ScaleRef::new(0x1000, [1, 1], 1, Dtype::F8_E4M3) }.is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU lease; vectorized and scalar FP8 BF16 dequant parity and control"]
fn fp8_dequant_vectorized_parity_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::view;
    use crate::numerics::fp8::effective_weight;
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp8 = Fp8Ops::published(&device.ctx, 1)?;
    let scale_vals = [
        1.0078125f32,
        -0.03125,
        3.140625,
        -0.50390625,
        2.015625,
        -1.5,
        0.25,
    ];
    for layout in [
        Fp8ScaleLayout::Block(crate::numerics::fp8::Fp8BlockScale::new(
            [128, 128],
            safetensors::Dtype::BF16,
        )?),
        Fp8ScaleLayout::PerChannel,
    ] {
        for (n, k) in [(1u32, 256u32), (129, 272), (129, 257), (5120, 5120)] {
            let codes: Vec<u8> = if n == 1 && k == 256 {
                (0..=255u8).collect()
            } else {
                (0..(n as usize * k as usize))
                    .map(|i| ((i.wrapping_mul(19).wrapping_add(7)) % 251) as u8)
                    .collect()
            };
            let shape = layout.scale_shape(n, k).map(|v| v as u32);
            let scales: Vec<bf16> = (0..(shape[0] as usize * shape[1] as usize))
                .map(|i| bf16::from_f32(scale_vals[i % scale_vals.len()]))
                .collect();
            let wb = s.clone_htod(&codes)?;
            let mut sb = s.clone_htod(&scales)?;
            let y = s.alloc_zeros::<bf16>((n as usize) * (k as usize))?;
            let w = view(&wb, s, 0, [n, k], [u64::from(k), 1])?;
            let sc = view(&sb, s, 0, shape, [u64::from(shape[1]), 1])?;
            let mut out = TensorMut(view(&y, s, 0, [n, k], [u64::from(k), 1])?);
            fp8.materialize(s, w, Fp8ScaleRef::Bf16(sc), layout, &mut out)?;
            let got = s.clone_dtoh(&y)?;
            let k_blocks = k.div_ceil(128);
            for row in 0..n {
                for col in 0..k {
                    let i = (row as usize) * (k as usize) + (col as usize);
                    let sc_idx = match layout {
                        Fp8ScaleLayout::Block(_) => ((row / 128) * k_blocks + (col / 128)) as usize,
                        Fp8ScaleLayout::PerChannel => row as usize,
                    };
                    let want = effective_weight(codes[i], scales[sc_idx]);
                    ensure!(
                        if want.to_f32().is_nan() {
                            got[i].to_f32().is_nan()
                        } else {
                            got[i].to_bits() == want.to_bits()
                        },
                        "dequant mismatch at {n}x{k} ({row},{col}) layout={layout:?}"
                    );
                }
            }
            if (n, k) == (129, 272) {
                let mut permuted = scales.clone();
                permuted.rotate_left(1);
                s.memcpy_htod(&permuted, &mut sb)?;
                fp8.materialize(s, w, Fp8ScaleRef::Bf16(sc), layout, &mut out)?;
                let wrong = s.clone_dtoh(&y)?;
                let differences = got
                    .iter()
                    .zip(&wrong)
                    .filter(|(a, b)| a.is_finite() && b.is_finite() && a.to_bits() != b.to_bits())
                    .count();
                ensure!(
                    differences > 0,
                    "FP8 rotated-scale control undetected for {layout:?}"
                );
            }
        }
    }
    println!("PASS fp8_dequant_vectorized_parity_gpu layouts=2 shapes=4 controls=2");
    Ok(())
}

#[test]
#[ignore = "requires GPU lease; native BF16 weights with FP32 projection output"]
fn bf16_f32_projection_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::view;
    const K: usize = 5120;
    const N: usize = 512;
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let stream = ctx.new_stream()?;
    let inputs: Vec<i32> = (0..16 * K)
        .map(|i| ((i % K * 37 + i / K * 17) % 251 % 15) as i32 - 7)
        .collect();
    let weights: Vec<i32> = (0..N * K)
        .map(|i| ((i % K * 29 + i / K * 13) % 241 % 15) as i32 - 7)
        .collect();
    let mut oracle = Vec::with_capacity(16 * N);
    for row in 0..16 {
        for col in 0..N {
            let sum: i64 = inputs[row * K..(row + 1) * K]
                .iter()
                .zip(&weights[col * K..(col + 1) * K])
                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                .sum();
            // Every product is an integer multiple of 1/256; absolute partial sum <=5120*49<2^24.
            ensure!(sum.abs() < (1 << 24), "projection exact oracle range");
            oracle.push(sum as f32 / 256.0);
        }
    }
    let x = stream.clone_htod(
        &inputs
            .iter()
            .map(|&n| bf16::from_f32(n as f32 / 16.0))
            .collect::<Vec<_>>(),
    )?;
    let w = stream.clone_htod(
        &weights
            .iter()
            .map(|&n| bf16::from_f32(n as f32 / 16.0))
            .collect::<Vec<_>>(),
    )?;
    let mut cells = 0;
    for rows in [1u32, 8, 16] {
        let output = stream.clone_htod(&vec![127.0f32; rows as usize * N + 16])?;
        let xv = view(&x, &stream, 0, [rows, K as u32], [K as u64, 1])?;
        let wv = view(&w, &stream, 0, [N as u32, K as u32], [K as u64, 1])?;
        let yv = view(&output, &stream, 0, [rows, N as u32], [N as u64, 1])?;
        let plan = Bf16F32Plan::new(&ctx, xv, wv, yv)?;
        plan.run(&stream)?;
        let eager = stream.clone_dtoh(&output)?;
        ensure!(
            eager[..rows as usize * N] == oracle[..rows as usize * N]
                && eager[rows as usize * N..].iter().all(|&v| v == 127.0),
            "BF16 F32 projection exact/guard DEFECT rows={rows}"
        );
        crate::backend::gpu::testing::capture(&stream, || plan.run(&stream))?.launch()?;
        ensure!(
            stream.clone_dtoh(&output)? == eager,
            "F32 projection graph bits DEFECT rows={rows}"
        );
        // 2026-10-29: the control rounds measured FP32 output; it does not execute BF16 WMMA.
        let rounded: Vec<_> = eager[..rows as usize * N]
            .iter()
            .map(|&value| bf16::from_f32(value))
            .collect();
        let premature = rounded
            .iter()
            .zip(&oracle)
            .filter(|(a, b)| a.to_f32() != **b)
            .count();
        ensure!(
            premature > 0,
            "premature BF16 store control escaped rows={rows}"
        );
        println!(
            "BF16_F32_PROJECTION rows={rows} weights_bf16=[512,5120] input=[{rows},5120] output=[{rows},512] fp64_bits=0 graph_bits=0 premature_round_mismatches={premature}"
        );
        cells += 1;
    }
    println!(
        "PASS BF16_F32_PROJECTION cases={cells} exact_dyadic_fp64=true shape_bits=0 graph_bits=0 guards=true premature_round_controls={cells}"
    );
    Ok(())
}

fn native_block_oracle(
    codes: [&[u8]; 2],
    scales: [&[f32]; 2],
    shape: [usize; 3],
    block: usize,
    wrong_scale_cell: bool,
) -> Vec<(f64, f64)> {
    let [m, n, k] = shape;
    let groups = k.div_ceil(block);
    (0..m * n)
        .map(|index| {
            let row = index / n;
            let col = index % n;
            let scale_row = if wrong_scale_cell {
                (col / block + 1) % n.div_ceil(block)
            } else {
                col / block
            };
            let mut sum = 0.0;
            let mut absolute = 0.0;
            for inner in 0..k {
                let weight =
                    f64::from(crate::numerics::fp8::decode_e4m3(codes[0][col * k + inner]))
                        * f64::from(scales[0][scale_row * groups + inner / block]);
                let input = f64::from(crate::numerics::fp8::decode_e4m3(codes[1][row * k + inner]))
                    * f64::from(scales[1][row * groups + inner / block]);
                let product = weight * input;
                sum += product;
                absolute += product.abs();
            }
            // FP32 reduction bound plus one BF16 rounding unit and FP64 reference roundoff.
            let epsilon = f64::from(f32::EPSILON);
            let gamma =
                (k + 2 * groups) as f64 * epsilon / (1.0 - (k + 2 * groups) as f64 * epsilon);
            let bound = gamma * absolute + sum.abs() / 256.0 + 1.0e-30;
            (sum, bound)
        })
        .collect()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA lease"]
fn w8a8_block128_runtime_words_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::view;
    use crate::numerics::fp8::Fp8BlockScale;
    use cudarc::driver::sys::CUresult;
    use safetensors::Dtype;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let control = std::env::var("FF_W8A8_RANGE_CHILD").ok();
    let cases = match control.as_deref() {
        None => vec![(1usize, 129usize), (8, 129), (9, 4096), (16, 4096)],
        Some("decode") if fp16 => vec![(1, 129)],
        Some("mma") if fp16 => vec![(9, 129)],
        Some("quant") if fp16 => vec![(1, 129)],
        _ => anyhow::bail!("unknown W8A8 control or device"),
    };
    let s = &device.stream;
    let ops = Fp8Ops::new(&device.ctx)?;
    let store = |v: f32| {
        if fp16 {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let layout = Fp8ScaleLayout::Block(Fp8BlockScale::new([128, 128], Dtype::F32)?);
    for (m, k) in cases {
        let n = 33usize;
        let groups = k.div_ceil(128);
        let magnitude = |row: usize, g: usize| (1u32 << ((row + g) % 3)) as f32;
        let value = |row: usize, g: usize| {
            if (row + g).is_multiple_of(2) {
                magnitude(row, g)
            } else {
                -magnitude(row, g)
            }
        };
        let column = |col: usize| [0, k / 2, k - 1][col % 3];
        let mut wc = vec![0u8; n * k];
        for col in 0..n {
            wc[col * k + column(col)] = 0x38;
        }
        let w = s.clone_htod(&wc)?;
        let weight_scale = if matches!(control.as_deref(), Some("decode" | "mma")) {
            65536.0f32
        } else {
            1.0
        };
        let ws = s.clone_htod(&vec![weight_scale; groups])?;
        let weight = LinearWeightRef::Fp8 {
            codes: view(&w, s, 0, [n as u32, k as u32], [k as u64, 1])?,
            scale: Fp8ScaleRef::F32(view(&ws, s, 0, [1, groups as u32], [groups as u64, 1])?),
            layout,
        };
        let sentinel = bf16::from_bits(0x55aa);
        let y = s.clone_htod(&vec![sentinel; m * n + 16])?;
        let output = TensorMut(view(&y, s, 0, [m as u32, n as u32], [n as u64, 1])?);
        let direct_codes = s.clone_htod(&vec![0x38u8; m * k])?;
        let direct_scales = s.clone_htod(&vec![1.0f32; m * groups])?;
        let epilogue = ops.bind_block(
            weight,
            view(&direct_codes, s, 0, [m as u32, k as u32], [k as u64, 1])?,
            Fp8ScaleRef::F32(view(
                &direct_scales,
                s,
                0,
                [m as u32, groups as u32],
                [groups as u64, 1],
            )?),
            &output,
        )?;
        let input = (0..m * k)
            .map(|i| store(value(i / k, i % k / 128)))
            .collect::<Vec<_>>();
        let x = s.clone_htod(&input)?;
        if let Some(case) = control.as_deref() {
            s.synchronize()?;
            if case == "quant" {
                let invalid = s.clone_htod(&vec![bf16::from_bits(0x7e00); m * k])?;
                let mut codes = s.alloc_zeros::<u8>(m * k)?;
                let mut scales = s.alloc_zeros::<f32>(m * groups)?;
                unsafe {
                    s.launch_builder(&ops.quant_block_f32)
                        .arg(&invalid)
                        .arg(&mut codes)
                        .arg(&mut scales)
                        .arg(&(m as i32))
                        .arg(&(k as i32))
                        .launch(crate::backend::gpu::ops::common::grid(
                            (m * groups).div_ceil(4),
                            128,
                        ))?;
                }
            } else {
                epilogue.run(s)?;
            }
            let error = s.synchronize().expect_err("W8A8 range control escaped");
            ensure!(
                matches!(
                    error.0,
                    CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION | CUresult::CUDA_ERROR_LAUNCH_FAILED
                ),
                "unrelated CUDA error {error:?}"
            );
            std::process::exit(83);
        }
        epilogue.run(s)?;
        let direct = s.clone_dtoh(&y)?;
        assert!(direct[..m * n].iter().all(|&v| v == store(1.0)));
        assert!(direct[m * n..].iter().all(|&v| v == sentinel));
        let x_view = view(&x, s, 0, [m as u32, k as u32], [k as u64, 1])?;
        let projection = NativeProjection::new(&ops, s, weight, m as u32)?;
        projection.run(&ops, s, x_view, &output)?;
        let codes = s.clone_dtoh(&projection.buffers.codes)?;
        let scales = s.clone_dtoh(&projection.buffers.scales)?;
        let result = s.clone_dtoh(&y)?;
        for row in 0..m {
            for g in 0..groups {
                assert_eq!(
                    scales[row * groups + g].to_bits(),
                    (magnitude(row, g) * (1.0f32 / 448.0)).to_bits()
                );
                let code = if value(row, g) > 0.0 { 0x7e } else { 0xfe };
                assert!(
                    codes[row * k + g * 128..row * k + ((g + 1) * 128).min(k)]
                        .iter()
                        .all(|&x| x == code)
                );
            }
            for col in 0..n {
                assert_eq!(
                    result[row * n + col].to_bits(),
                    store(value(row, column(col) / 128)).to_bits()
                );
            }
        }
        assert!(result[m * n..].iter().all(|&v| v == sentinel));
    }
    if fp16 {
        let test_name = concat!(module_path!(), "::w8a8_block128_runtime_words_gpu")
            .split_once("::")
            .expect("test crate module")
            .1;
        for case in ["quant", "decode", "mma"] {
            let child = std::process::Command::new(std::env::current_exe()?)
                .args([test_name, "--exact", "--ignored", "--test-threads=1"])
                .env("FF_W8A8_RANGE_CHILD", case)
                .status()?;
            assert_eq!(child.code(), Some(83), "W8A8 {case} control");
        }
    }
    Ok(())
}

#[test]
#[ignore = "GPU native FP8 block-scale linear correctness"]
fn fp8_native_block_linear_matches_fp64() -> Result<()> {
    use crate::numerics::fp8::Fp8BlockScale;
    use safetensors::Dtype;
    let device = Device::new(0)?;
    let stream = &device.stream;
    let ops = Fp8Ops::new(&device.ctx)?;
    let mut defects = 0;
    let mut cases = 0;
    for (dtype, block, production) in [
        (Dtype::F32, 128usize, [1536usize, 4096usize]),
        (Dtype::F8_E8M0, 32usize, [1280usize, 5120usize]),
    ] {
        let layout = Fp8ScaleLayout::Block(Fp8BlockScale::new([block as u32; 2], dtype)?);
        let physical = dtype == Dtype::F32 && device.info.arch.fp16_stored_half();
        let decode = |value: bf16| {
            if physical {
                half::f16::from_bits(value.to_bits()).to_f32()
            } else {
                value.to_f32()
            }
        };
        for [n, k] in [[block * 2 + 3, block * 2 + 5], [block * 2, 32], production] {
            let groups = k.div_ceil(block);
            let weight: Vec<_> = (0..n * k)
                .map(|i| ((i * 37 + 11) % 67) as u8 | (((i * 13 + 7) % 5 < 2) as u8 * 128))
                .collect();
            let weight_scales: Vec<_> = (0..n.div_ceil(block) * groups)
                .map(|i| {
                    let value = 2.0f32.powi(((i * 17 + 3) % 7) as i32 - 4);
                    if dtype == Dtype::F32 {
                        value * (1.0 + (i * 23 % 11) as f32 / 31.0)
                    } else {
                        value
                    }
                })
                .collect();
            let weight_scale_bytes: Vec<u8> = if dtype == Dtype::F32 {
                weight_scales.iter().flat_map(|v| v.to_le_bytes()).collect()
            } else {
                weight_scales
                    .iter()
                    .map(|v| (v.log2() as i32 + 127) as u8)
                    .collect()
            };
            let wc = stream.clone_htod(&weight)?;
            let ws = stream.clone_htod(&weight_scale_bytes)?;
            let wc_view = unsafe {
                Tensor::new(
                    wc.device_ptr(stream).0,
                    [n as u32, k as u32],
                    [k as u64, 1],
                    (n * k) as u64,
                )?
            };
            let ws_view = unsafe {
                Fp8ScaleRef::new(
                    ws.device_ptr(stream).0,
                    [n.div_ceil(block) as u32, groups as u32],
                    weight_scale_bytes.len() as u64,
                    dtype,
                )?
            };
            let rows: &[usize] = if [n, k] == production {
                &[1, 17]
            } else if [n, k] == [block * 2, 32] {
                &[16]
            } else {
                &[1, 9, 33]
            };
            for &m in rows {
                let input: Vec<_> = (0..m * k)
                    .map(|i| ((i * 43 + 19) % 71) as u8 | (((i * 11 + 5) % 7 < 3) as u8 * 128))
                    .collect();
                let input_scales: Vec<_> = (0..m * groups)
                    .map(|i| {
                        let value = 2.0f32.powi(((i * 19 + 2) % 5) as i32 - 5);
                        if dtype == Dtype::F32 {
                            value * (1.0 + (i * 29 % 13) as f32 / 37.0)
                        } else {
                            value
                        }
                    })
                    .collect();
                let input_scale_bytes: Vec<u8> = if dtype == Dtype::F32 {
                    input_scales.iter().flat_map(|v| v.to_le_bytes()).collect()
                } else {
                    input_scales
                        .iter()
                        .map(|v| (v.log2() as i32 + 127) as u8)
                        .collect()
                };
                let oracle = native_block_oracle(
                    [&weight, &input],
                    [&weight_scales, &input_scales],
                    [m, n, k],
                    block,
                    false,
                );
                let mutant = native_block_oracle(
                    [&weight, &input],
                    [&weight_scales, &input_scales],
                    [m, n, k],
                    block,
                    true,
                );
                let control = oracle
                    .iter()
                    .zip(&mutant)
                    .filter(|((reference, bound), (wrong, _))| (reference - wrong).abs() > *bound)
                    .count();
                ensure!(control > 0, "wrong scale-cell control not discriminating");
                let xc = stream.clone_htod(&input)?;
                let xs = stream.clone_htod(&input_scale_bytes)?;
                let canary = bf16::from_bits(0x7fc1);
                let output = stream.clone_htod(&vec![canary; m * n + 16])?;
                let xc_view = unsafe {
                    Tensor::new(
                        xc.device_ptr(stream).0,
                        [m as u32, k as u32],
                        [k as u64, 1],
                        (m * k) as u64,
                    )?
                };
                let xs_view = unsafe {
                    Fp8ScaleRef::new(
                        xs.device_ptr(stream).0,
                        [m as u32, groups as u32],
                        input_scale_bytes.len() as u64,
                        dtype,
                    )?
                };
                let output_view = unsafe {
                    TensorMut::new(
                        output.device_ptr(stream).0,
                        [m as u32, n as u32],
                        [n as u64, 1],
                        (m * n * 2) as u64,
                    )?
                };
                let plan = ops.bind_block(
                    LinearWeightRef::Fp8 {
                        codes: wc_view,
                        scale: ws_view,
                        layout,
                    },
                    xc_view,
                    xs_view,
                    &output_view,
                )?;
                device.finish_upload()?;
                for graph in [false, true] {
                    if graph {
                        crate::backend::gpu::testing::capture(stream, || plan.run(stream))?
                            .launch()?;
                    } else {
                        plan.run(stream)?;
                    }
                    stream.synchronize()?;
                    let got = stream.clone_dtoh(&output)?;
                    ensure!(
                        got[..m * n].iter().all(|&v| decode(v).is_finite()),
                        "non-finite native FP8 output"
                    );
                    ensure!(
                        got[m * n..].iter().all(|v| v.to_bits() == canary.to_bits()),
                        "native FP8 output guard overwritten"
                    );
                    let bad = got
                        .iter()
                        .zip(&oracle)
                        .filter(|(value, (reference, bound))| {
                            (f64::from(decode(**value)) - reference).abs() > *bound
                        })
                        .count();
                    defects += bad;
                    cases += 1;
                    println!(
                        "FP8_NATIVE_BLOCK_CELL dtype={dtype:?} block={block} weight=[{n},{k}] input=[{m},{k}] graph={graph} defects={bad} scale_cell_control={control}"
                    );
                }
                if dtype == Dtype::F32 {
                    let values: Vec<_> = (0..m * k)
                        .map(|i| bf16::from_f32(((i * 19 + 3) % 251) as f32 / 32.0 - 4.0))
                        .collect();
                    let mut codes = Vec::with_capacity(m * k);
                    let mut scales = Vec::with_capacity(m * groups);
                    for row in values.chunks_exact(k) {
                        for cell in row.chunks(128) {
                            let maximum =
                                cell.iter().map(|v| v.to_f32().abs()).fold(0.0f32, f32::max);
                            let scale = maximum * (1.0f32 / 448.0);
                            scales.push(scale);
                            codes.extend(cell.iter().map(|v| {
                                crate::numerics::fp8::encode_e4m3(
                                    (v.to_f32() / scale.max(1e-12)).clamp(-448.0, 448.0),
                                )
                            }));
                        }
                    }
                    let oracle = native_block_oracle(
                        [&weight, &codes],
                        [&weight_scales, &scales],
                        [m, n, k],
                        block,
                        false,
                    );
                    let mut stored = values;
                    if physical {
                        crate::format::tensors::bf16_table_to_runtime_half(
                            "W8A8 activation fixture",
                            &mut stored,
                        )?;
                    }
                    let x = stream.clone_htod(&stored)?;
                    let x_view = crate::backend::gpu::contracts::view(
                        &x,
                        stream,
                        0,
                        [m as u32, k as u32],
                        [k as u64, 1],
                    )?;
                    let native = NativeProjection::new(
                        &ops,
                        stream,
                        LinearWeightRef::Fp8 {
                            codes: wc_view,
                            scale: ws_view,
                            layout,
                        },
                        m as u32,
                    )?;
                    device.finish_upload()?;
                    for graph in [false, true] {
                        let run = || native.run(&ops, stream, x_view, &output_view);
                        if graph {
                            crate::backend::gpu::testing::capture(stream, run)?.launch()?;
                        } else {
                            run()?;
                        }
                        let actual_codes = stream.clone_dtoh(&native.buffers.codes)?;
                        let actual_scales = stream.clone_dtoh(&native.buffers.scales)?;
                        ensure!(
                            actual_codes == codes
                                && actual_scales
                                    .iter()
                                    .zip(&scales)
                                    .all(|(a, b)| { a.to_bits() == b.to_bits() }),
                            "native BF16-input FP8 quantization codes/scale bits DEFECT"
                        );
                        let got = stream.clone_dtoh(&output)?;
                        ensure!(
                            got[..m * n].iter().all(|&v| decode(v).is_finite())
                                && got[m * n..].iter().all(|v| v.to_bits() == canary.to_bits()),
                            "native BF16-input FP8 output finite/guard DEFECT"
                        );
                        let bad = got
                            .iter()
                            .zip(&oracle)
                            .filter(|(value, (reference, bound))| {
                                (f64::from(decode(**value)) - reference).abs() > *bound
                            })
                            .count();
                        defects += bad;
                        cases += 1;
                        println!(
                            "FP8_NATIVE_QUANTIZED_CELL weight=[{n},{k}] input=[{m},{k}] graph={graph} codes_equal=true scale_bits_equal=true defects={bad} oracle=f64"
                        );
                    }
                }
            }
        }
    }
    let (m, n, k) = (5usize, 8usize, 64usize);
    let mut input = vec![0u8; m * k];
    let mut weight = vec![0u8; n * k];
    for row in input.chunks_exact_mut(k) {
        row[0] = 0x38;
        row[1] = 0x18;
        row[32] = 0x38;
    }
    for (col, row) in weight.chunks_exact_mut(k).enumerate() {
        let sign = if col % 4 >= 2 { 128 } else { 0 };
        row[0] = 0x38 | sign;
        row[1] = 0x18 | sign;
        row[32] = 0x38 | if matches!(col % 4, 1 | 2) { 128 } else { 0 };
    }
    let xc = stream.clone_htod(&input)?;
    let wc = stream.clone_htod(&weight)?;
    let xs = stream.clone_htod(&[127u8, 97].repeat(m))?;
    let ws = stream.clone_htod(&[127u8, 127])?;
    let canary = bf16::from_bits(0x7fc1);
    let output = stream.clone_htod(&vec![canary; m * n + 16])?;
    let codes =
        crate::backend::gpu::contracts::view(&xc, stream, 0, [m as u32, k as u32], [k as u64, 1])?;
    let weight = LinearWeightRef::Fp8 {
        codes: crate::backend::gpu::contracts::view(
            &wc,
            stream,
            0,
            [n as u32, k as u32],
            [k as u64, 1],
        )?,
        scale: Fp8ScaleRef::E8m0(crate::backend::gpu::contracts::view(
            &ws,
            stream,
            0,
            [1, 2],
            [2, 1],
        )?),
        layout: Fp8ScaleLayout::Block(Fp8BlockScale::new([32, 32], Dtype::F8_E8M0)?),
    };
    let scales = Fp8ScaleRef::E8m0(crate::backend::gpu::contracts::view(
        &xs,
        stream,
        0,
        [m as u32, 2],
        [2, 1],
    )?);
    let out = TensorMut(crate::backend::gpu::contracts::view(
        &output,
        stream,
        0,
        [m as u32, n as u32],
        [n as u64, 1],
    )?);
    let exact = ops.bind_accurate_block(weight, codes, scales, &out)?;
    let mut rounded = ops.bind_block(weight, codes, scales, &out)?;
    rounded.kernel = crate::backend::gpu::cubin::module(&device.ctx, "fp8_linear")?
        .load_function("fp8_block_e8m0_32_compensated")?;
    let expected: Vec<_> = (0..m * n)
        .map(|i| bf16::from_f32([1.0078125, 1.0, -1.0078125, -1.0][i % 4]))
        .collect();
    device.finish_upload()?;
    rounded.run(stream)?;
    let control = stream.clone_dtoh(&output)?[..m * n]
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(control == 20, "FP32 midpoint control did not discriminate");
    for graph in [false, true] {
        if graph {
            crate::backend::gpu::testing::capture(stream, || exact.run(stream))?.launch()?;
        } else {
            exact.run(stream)?;
        }
        let got = stream.clone_dtoh(&output)?;
        ensure!(
            got[..m * n] == expected
                && got[m * n..].iter().all(|v| v.to_bits() == canary.to_bits()),
            "exact FP8 midpoint/guard defect"
        );
        cases += 1;
        println!(
            "FP8_EXACT_MIDPOINT rows=5 columns=8 input=64 graph={graph} values=40 bit_defects=0 rounded_control={control}"
        );
    }
    {
        use crate::backend::gpu::contracts::view;
        let (m, groups, rank, k) = (5usize, 8usize, 1024usize, 4096usize);
        let n = groups * rank;
        let mut input = vec![0u8; m * groups * k];
        for row in input.chunks_exact_mut(k) {
            for (pair, values) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let value = 0x30 + (pair % 17) as u8;
                values.copy_from_slice(&[value, value | 128]);
            }
            row[0] = 0x38;
            row[1] = 0x18;
            row[32] = 0x38;
            row[33] = 0;
        }
        let mut weight = vec![0u8; n * k];
        for (col, row) in weight.chunks_exact_mut(k).enumerate() {
            let sign = if col % 4 >= 2 { 128 } else { 0 };
            for (pair, values) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let value = (0x30 + ((pair * 7 + col * 3) % 17) as u8) | sign;
                values.fill(value);
            }
            row[0] = 0x38 | sign;
            row[1] = 0x18 | sign;
            row[32] = 0x38 | if matches!(col % 4, 1 | 2) { 128 } else { 0 };
        }
        let mut scales = vec![0u8; m * groups * (k / 32)];
        for (row, values) in scales.chunks_exact_mut(k / 32).enumerate() {
            let exponent = (row / groups + row % groups) as u8;
            for (block, value) in values.iter_mut().enumerate() {
                *value = 127 + ((block * 5 + row * 3) % 7) as u8;
            }
            values[0] = 127 + exponent;
            values[1] = 97 + exponent;
        }
        let xc = stream.clone_htod(&input)?;
        let wc = stream.clone_htod(&weight)?;
        let xs = stream.clone_htod(&scales)?;
        let ws = stream.clone_htod(&vec![127u8; (n / 32) * (k / 32)])?;
        let output = stream.clone_htod(&vec![canary; m * n + 16])?;
        let codes = view(
            &xc,
            stream,
            0,
            [m as u32, groups as u32, k as u32],
            [(groups * k) as u64, k as u64, 1],
        )?;
        let scales = view(
            &xs,
            stream,
            0,
            [m as u32, groups as u32, (k / 32) as u32],
            [(groups * k / 32) as u64, (k / 32) as u64, 1],
        )?;
        let weights = view(&wc, stream, 0, [n as u32, k as u32], [k as u64, 1])?;
        let weight_scales = view(
            &ws,
            stream,
            0,
            [(n / 32) as u32, (k / 32) as u32],
            [(k / 32) as u64, 1],
        )?;
        let out = TensorMut(view(
            &output,
            stream,
            0,
            [m as u32, n as u32],
            [n as u64, 1],
        )?);
        let operation =
            crate::backend::gpu::ops::attention::latent_window::LatentWindowAttention::new(
                &device.ctx,
            )?;
        let expected: Vec<_> = (0..m * n)
            .map(|index| {
                let row = index / n;
                let col = index % n;
                let exponent = (row + col / rank) as i32;
                bf16::from_f32([1.0078125, 1.0, -1.0078125, -1.0][col % 4] * 2f32.powi(exponent))
            })
            .collect();
        device.finish_upload()?;
        let run = |exact| {
            if exact {
                operation.group_project::<true>(
                    stream,
                    codes,
                    scales,
                    weights,
                    weight_scales,
                    &mut TensorMut(out.0),
                )
            } else {
                operation.group_project::<false>(
                    stream,
                    codes,
                    scales,
                    weights,
                    weight_scales,
                    &mut TensorMut(out.0),
                )
            }
        };
        run(false)?;
        let control = stream.clone_dtoh(&output)?[..m * n]
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(control == 20480, "grouped FP32 midpoint control");
        for graph in [false, true] {
            if graph {
                crate::backend::gpu::testing::capture(stream, || run(true))?.launch()?;
            } else {
                run(true)?;
            }
            let actual = stream.clone_dtoh(&output)?;
            ensure!(
                actual[..m * n] == expected
                    && actual[m * n..]
                        .iter()
                        .all(|v| v.to_bits() == canary.to_bits()),
                "grouped exact FP8 midpoint/index/guard defect"
            );
            cases += 1;
            println!(
                "FP8_EXACT_GROUPED input=[5,8,4096] weight=[8192,4096] graph={graph} values=40960 bit_defects=0 rounded_control={control}"
            );
        }
    }
    println!(
        "{} FP8_NATIVE_BLOCK cases={cases} defects={defects} fp64=true scale_cell_control=true graph_eager=true no_materialization=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "native FP8 block linear defects={defects}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn invariant_rows(
    device: &Device,
    blas: &Blas,
    ops: &Ops,
    weight: LinearWeightRef,
    shape: (usize, usize),
) -> Result<usize> {
    use crate::backend::gpu::contracts::view;
    use crate::plan::op_contract::ExecutionPhase;
    let (n, k) = shape;
    let rows = crate::plan::linear::MAX_SKINNY_ROWS;
    let format = match weight {
        LinearWeightRef::Bf16(_) => "BF16",
        LinearWeightRef::Fp8 { layout, .. } => match layout {
            Fp8ScaleLayout::Block(_) => "FP8_BLOCK",
            Fp8ScaleLayout::PerChannel => "FP8_PER_CHANNEL",
        },
        LinearWeightRef::NvFp4 { .. } => "NVFP4",
    };
    let stream = &device.stream;
    let materialized = match weight {
        LinearWeightRef::Bf16(_) => None,
        LinearWeightRef::Fp8 { .. } | LinearWeightRef::NvFp4 { .. } => {
            Some(stream.alloc_zeros::<bf16>(n * k)?)
        }
    };
    let prefill = match weight {
        LinearWeightRef::Bf16(w) => w,
        LinearWeightRef::Fp8 {
            codes,
            scale,
            layout,
        } => {
            let mut output = TensorMut(view(
                materialized.as_ref().context("FP8 test arena missing")?,
                stream,
                0,
                [n as u32, k as u32],
                [k as u64, 1],
            )?);
            blas.fp8_ops()?
                .materialize(stream, codes, scale, layout, &mut output)?;
            output.read()
        }
        LinearWeightRef::NvFp4 {
            codes,
            scale,
            global_scale,
        } => {
            let mut output = TensorMut(view(
                materialized.as_ref().context("NVFP4 test arena missing")?,
                stream,
                0,
                [n as u32, k as u32],
                [k as u64, 1],
            )?);
            blas.nvfp4_ops()?
                .materialize(stream, codes, scale, global_scale, &mut output)?;
            output.read()
        }
    };
    let layer = LayerLinearPlan {
        projections: [(
            "projection.weight".into(),
            BoundProjection {
                resident: weight,
                prefill: Some(prefill),
                native: Default::default(),
                invariant_rows: 0,
                family_rows: 0,
            },
        )]
        .into(),
        materialize: Vec::new(),
    };
    layer.prepare(blas, 1)?;
    let values: Vec<_> = (0..rows * k)
        .map(|i| {
            bf16::from_f32((((i / k) * 71 + (i % k) * 13) % 509) as f32 / 256.0 - 254.0 / 256.0)
        })
        .collect();
    let input = stream.clone_htod(&values)?;
    let input_stride = k.next_multiple_of(16 / size_of::<bf16>());
    let mut serial_values = vec![bf16::ZERO; rows * input_stride];
    for row in 0..rows {
        serial_values[row * input_stride..row * input_stride + k]
            .copy_from_slice(&values[row * k..(row + 1) * k]);
    }
    let serial_input = stream.clone_htod(&serial_values)?;
    let serial_stride = n.next_multiple_of(16 / size_of::<bf16>());
    let expected = stream.alloc_zeros::<bf16>(rows * serial_stride)?;
    let canary = bf16::from_bits(0x7fc1);
    let output = stream.clone_htod(&vec![canary; (rows + 1) * n])?;
    let serial_ids = stream.alloc_zeros::<u32>(rows)?;
    let predictions = stream.clone_htod(&vec![u32::MAX; rows + 1])?;
    let mut valid = stream.clone_htod(&[0i32])?;
    let serial_ptr = serial_ids.device_ptr(stream).0;
    let predicted_ptr = predictions.device_ptr(stream).0;
    let output_ptr = output.device_ptr(stream).0;
    let valid_ptr = valid.device_ptr(stream).0;
    device.finish_upload()?;
    for row in 0..rows {
        layer.run(
            blas,
            "projection.weight",
            ExecutionPhase::Decode,
            view(
                &serial_input,
                stream,
                row * input_stride,
                [1, k as u32],
                [k as u64, 1],
            )?,
            &mut TensorMut(view(
                &expected,
                stream,
                row * serial_stride,
                [1, n as u32],
                [n as u64, 1],
            )?),
        )?;
        let input_ptr =
            expected.device_ptr(stream).0 + (row * serial_stride * size_of::<bf16>()) as u64;
        let token_ptr = serial_ptr + (row * size_of::<u32>()) as u64;
        // SAFETY: each M1 input covers n logits and each output covers one token.
        unsafe {
            stream
                .launch_builder(&ops.argmax)
                .arg(&input_ptr)
                .arg(&token_ptr)
                .arg(&(n as i32))
                .launch(crate::backend::gpu::ops::common::grid(1, 1024))?;
        }
    }
    let expected: Vec<_> = stream
        .clone_dtoh(&expected)?
        .chunks_exact(serial_stride)
        .flat_map(|row| row[..n].iter().copied())
        .collect();
    let expected_ids = stream.clone_dtoh(&serial_ids)?;
    for (row, &id) in expected.chunks_exact(n).zip(&expected_ids) {
        let (want, _) = row.iter().enumerate().fold(
            (0usize, f32::NEG_INFINITY),
            |(index, value), (next, &logit)| {
                if logit.to_f32() > value {
                    (next, logit.to_f32())
                } else {
                    (index, value)
                }
            },
        );
        ensure!(
            id as usize == want,
            "M1 argmax tie/index oracle id={id} expected={want}"
        );
    }
    let mut defects = 0;
    for m in [1u32, 2, 5, 8, rows as u32] {
        stream.memcpy_htod(&[m as i32], &mut valid)?;
        let x = view(&input, stream, 0, [m, k as u32], [k as u64, 1])?;
        let mut y = TensorMut(view(&output, stream, 0, [m, n as u32], [n as u64, 1])?);
        let mut execute = || -> Result<()> {
            layer.run(
                blas,
                "projection.weight",
                ExecutionPhase::Prefill,
                x,
                &mut y,
            )?;
            // SAFETY: the logits and token slabs cover all rows; valid contains the live extent.
            unsafe {
                stream
                    .launch_builder(&ops.argmax_rows)
                    .arg(&output_ptr)
                    .arg(&predicted_ptr)
                    .arg(&(n as i32))
                    .arg(&valid_ptr)
                    .launch(crate::backend::gpu::ops::common::grid(rows, 1024))?;
            }
            Ok(())
        };
        for graph in [false, true] {
            if graph {
                stream.synchronize()?;
                crate::backend::gpu::testing::capture(stream, &mut execute)?.launch()?;
            } else {
                execute()?;
            }
            let got = stream.clone_dtoh(&output)?;
            ensure!(
                got[..m as usize * n].iter().all(|v| v.is_finite()),
                "nonfinite invariant linear {shape:?} rows={m}"
            );
            ensure!(
                got[m as usize * n..]
                    .iter()
                    .all(|v| v.to_bits() == canary.to_bits()),
                "invariant linear wrote past rows={m} weight={shape:?}"
            );
            let mismatches = got[..m as usize * n]
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let ids = stream.clone_dtoh(&predictions)?;
            ensure!(
                ids[m as usize..].iter().all(|&id| id == u32::MAX),
                "argmax wrote past rows={m}"
            );
            let id_mismatches = ids[..m as usize]
                .iter()
                .zip(&expected_ids)
                .filter(|(a, b)| a != b)
                .count();
            defects += usize::from(mismatches != 0 || id_mismatches != 0);
            println!(
                "{} INVARIANT_LINEAR consumer=layer_plan format={format} weight=[{n},{k}] rows={m} graph={graph} bit_mismatches={mismatches} argmax_id_mismatches={id_mismatches}",
                if mismatches == 0 && id_mismatches == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                }
            );
        }
    }
    let mut wrong = values.clone();
    for row in 1..rows {
        wrong[row * k..(row + 1) * k].copy_from_slice(&values[..k]);
    }
    let wrong = stream.clone_htod(&wrong)?;
    layer.run(
        blas,
        "projection.weight",
        ExecutionPhase::Prefill,
        view(&wrong, stream, 0, [rows as u32, k as u32], [k as u64, 1])?,
        &mut TensorMut(view(
            &output,
            stream,
            0,
            [rows as u32, n as u32],
            [n as u64, 1],
        )?),
    )?;
    let got = stream.clone_dtoh(&output)?;
    let mismatches = got
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        mismatches > 0,
        "row0-reuse control escaped invariant linear {shape:?}"
    );
    println!(
        "PASS INVARIANT_LINEAR_CONTROL format={format} weight=[{n},{k}] row0_reuse=true bit_mismatches={mismatches}"
    );
    Ok(defects)
}

#[cfg(feature = "cuda")]
fn invariant_linears(device: &Device, root: &std::path::Path) -> Result<()> {
    use crate::backend::gpu::contracts::view;
    let stream = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let mut blas = Blas::new(
        device,
        &ops,
        root,
        Rc::new(Closure::new(false, "invariant linear gate".into())),
    )?;
    blas.enable_fp8(&device.ctx)?;
    blas.bind_invariant(&device.ctx, crate::plan::linear::MAX_SKINNY_ROWS)?;
    let mut bind_first = Blas::new(
        device,
        &ops,
        root,
        Rc::new(Closure::new(false, "invariant linear gate".into())),
    )?;
    bind_first.bind_invariant(&device.ctx, crate::plan::linear::MAX_SKINNY_ROWS)?;
    bind_first.enable_fp8(&device.ctx)?;
    bind_first
        .fp8_ops()?
        .require_rows(crate::plan::linear::MAX_SKINNY_ROWS)?;
    let mut defects = 0;
    for (n, k) in [(8192, 2048), (248144, 2048), (63, 2048), (32, 130)] {
        {
            let values: Vec<_> = (0..n * k)
                .map(|i| {
                    bf16::from_f32(((i * 37 + i / k * 71) % 257) as f32 / 512.0 - 128.0 / 512.0)
                })
                .collect();
            let weight = stream.clone_htod(&values)?;
            let weight = LinearWeightRef::Bf16(view(
                &weight,
                stream,
                0,
                [n as u32, k as u32],
                [k as u64, 1],
            )?);
            defects += invariant_rows(device, &blas, &ops, weight, (n, k))?;
        }
        if n < 128 || !k.is_multiple_of(128) {
            continue;
        }
        {
            let codes: Vec<_> = (0..n * k)
                .map(|i| {
                    (0x10 + (i * 37 + i / k * 71) % 80) as u8
                        | if (i / 257) & 1 == 1 { 0x80 } else { 0 }
                })
                .collect();
            let codes = stream.clone_htod(&codes)?;
            for layout in [
                Fp8ScaleLayout::Block(
                    crate::numerics::fp8::Fp8BlockScale::new([128, 128], safetensors::Dtype::BF16)
                        .expect("valid BF16 block scale"),
                ),
                Fp8ScaleLayout::PerChannel,
            ] {
                let [scale_rows, scale_cols] = layout.scale_shape(n as u32, k as u32);
                let scales: Vec<_> = (0..scale_rows * scale_cols)
                    .map(|i| bf16::from_f32(2f32.powi(-7 + (i % 3) as i32)))
                    .collect();
                let scale = stream.clone_htod(&scales)?;
                let weight = LinearWeightRef::Fp8 {
                    codes: view(&codes, stream, 0, [n as u32, k as u32], [k as u64, 1])?,
                    scale: Fp8ScaleRef::Bf16(view(
                        &scale,
                        stream,
                        0,
                        [scale_rows as u32, scale_cols as u32],
                        [scale_cols as u64, 1],
                    )?),
                    layout,
                };
                let bound = match layout {
                    Fp8ScaleLayout::Block(_) => &blas,
                    Fp8ScaleLayout::PerChannel => &bind_first,
                };
                defects += invariant_rows(device, bound, &ops, weight, (n, k))?;
            }
        }
    }
    println!(
        "INVARIANT_LINEAR_SUMMARY shapes=4 bf16_shapes=4 fp8_shapes=2 eager_graph=true defects={defects}"
    );
    ensure!(defects == 0, "invariant linear DEFECT cells={defects}");
    Ok(())
}

/// Words whose bits differ from `want`.
#[cfg(feature = "cuda")]
fn differing_words(got: &[bf16], want: &[u32]) -> usize {
    got.iter()
        .zip(want)
        .filter(|(got, want)| u32::from(got.to_bits()) != **want)
        .count()
}

/// The F16 store fault of an fp8_linear module instance: its four bytes, cleared when `clear` is set.
#[cfg(feature = "cuda")]
fn stored_half_fault(
    stream: &Arc<CudaStream>,
    module: &Arc<crate::backend::gpu::CudaModule>,
    clear: bool,
) -> Result<[u8; 4]> {
    let mut symbol = module.get_global("ff_fp16_store_fault", stream)?;
    let bytes = stream.clone_dtoh(&symbol)?;
    if clear {
        stream.memcpy_htod(&[0u8; 4], &mut symbol)?;
    }
    bytes.try_into().map_err(|bytes: Vec<u8>| {
        anyhow::anyhow!("the fault symbol holds {} bytes, not 4", bytes.len())
    })
}

/// Executes an FP8 stored-half launch eagerly or as a captured graph and checks fault reporting:
/// `flags = (fault_checked, expect_fault, graph)`.
#[cfg(feature = "cuda")]
fn check_fp8_store_fault(
    stream: &Arc<CudaStream>,
    module: &Arc<crate::backend::gpu::CudaModule>,
    flags: (bool, bool, bool),
    label: &str,
    launch: impl FnOnce() -> Result<()>,
) -> Result<bool> {
    let (fault_checked, expect_fault, graph) = flags;
    let run_result = if graph {
        crate::backend::gpu::testing::capture(stream, launch)?.launch()
    } else {
        launch()
    };
    if run_result.is_ok() {
        stream.synchronize()?;
    }
    let raw_set = stored_half_fault(stream, module, true)? != [0u8; 4];
    let reported = match &run_result {
        Ok(()) => false,
        Err(err) => {
            ensure!(
                format!("{err:#}").contains("FP8 linear FP16 output is non-finite or above 65504"),
                "unexpected FP8 fault error ({label} graph={graph}): {err:#}"
            );
            true
        }
    };
    Ok(if fault_checked {
        reported == expect_fault && !raw_set
    } else {
        !reported && raw_set == expect_fault
    })
}

/// The bits of `value` stored as F16.
#[cfg(feature = "cuda")]
fn f16_bits(value: f32) -> u32 {
    u32::from(half::f16::from_f32(value).to_bits())
}

#[test]
#[ignore = "GPU window required; the per-channel kernels' F16 forms against the F32 reference"]
#[cfg(feature = "cuda")]
fn channel_stored_half_gpu() -> Result<()> {
    use crate::backend::gpu::testing::view;
    use crate::numerics::fp8::effective_weight;
    use crate::numerics::fp8::fake_quant_reference;
    use crate::numerics::fp8::gemv_reference_f32;
    use crate::numerics::fp8::gemv_splits;
    use cudarc::driver::sys::CUdevice_attribute;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    unsafe {
        device.ctx.disable_event_tracking();
    }
    let stream = &device.stream;
    let sms = usize::try_from(
        device
            .ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
    )?;
    let rows = crate::plan::linear::MAX_SKINNY_ROWS;
    let published = Fp8Ops::in_half(
        &device.ctx,
        rows,
        false,
        device.info.memory_bytes_per_second,
    )?;
    let stored = Fp8Ops::in_half(&device.ctx, rows, true, device.info.memory_bytes_per_second)?;
    let mut bits = 0x243f_6a88_85a3_08d3u64;
    let mut next = move || {
        bits ^= bits << 13;
        bits ^= bits >> 7;
        bits ^= bits << 17;
        bits
    };
    let mut defects = 0usize;
    let mut controls = 0usize;
    for (op, n, k, full) in [
        ("q", 8192usize, 2048usize, true),
        ("down", 2048, 512, true),
        ("split_3tile", 128, 6144, false),
        ("tail_k", 320, 640, false),
    ] {
        let m_cap = if full { rows } else { 1 };
        let codes: Vec<u8> = (0..n * k)
            .map(|_| (next() % 127) as u8 | ((next() & 1) as u8) << 7)
            .collect();
        let scales: Vec<bf16> = (0..n)
            .map(|row| bf16::from_f32((128 + row % 64) as f32 * 2f32.powi(-15)))
            .collect();
        let inputs: Vec<bf16> = (0..m_cap * k)
            .map(|_| bf16::from_f32((next() % 2001) as f32 / 250.0 - 4.0))
            .collect();
        let halves: Vec<bf16> = inputs
            .iter()
            .map(|value| bf16::from_bits(half::f16::from_f32(value.to_f32()).to_bits()))
            .collect();
        let weight: Vec<bf16> = codes
            .chunks(k)
            .zip(&scales)
            .flat_map(|(row, scale)| row.iter().map(move |&code| effective_weight(code, *scale)))
            .collect();
        let codes = stream.clone_htod(&codes)?;
        let scales = stream.clone_htod(&scales)?;
        let codes_view = || view(&codes, stream, [n as u32, k as u32], [k as u64, 1]);
        let scale_view = || -> Result<Fp8ScaleRef> {
            Ok(Fp8ScaleRef::Bf16(view(
                &scales,
                stream,
                [n as u32, 1],
                [1, 1],
            )?))
        };
        if full {
            let wants = [
                (
                    &published,
                    weight
                        .iter()
                        .map(|value| u32::from(value.to_bits()))
                        .collect::<Vec<_>>(),
                ),
                (
                    &stored,
                    weight
                        .iter()
                        .map(|value| f16_bits(value.to_f32()))
                        .collect(),
                ),
            ];
            for (ops, want) in wants {
                let out = stream.alloc_zeros::<bf16>(n * k)?;
                ops.materialize(
                    stream,
                    codes_view()?,
                    scale_view()?,
                    Fp8ScaleLayout::PerChannel,
                    &mut TensorMut(view(&out, stream, [n as u32, k as u32], [k as u64, 1])?),
                )?;
                let got = stream.clone_dtoh(&out)?;
                let bad = differing_words(&got, &want);
                println!("FP8_STORED_HALF op={op} form=dequant bits_bad={bad}");
                defects += bad;
            }
        }
        let x = stream.clone_htod(&inputs)?;
        let x_halves = stream.clone_htod(&halves)?;
        let project = |ops: &Fp8Ops, x: &CudaSlice<bf16>, m: usize| -> Result<Vec<bf16>> {
            let y = stream.alloc_zeros::<bf16>(m * n)?;
            ops.small_gemm(
                stream,
                codes_view()?,
                scale_view()?,
                Fp8ScaleLayout::PerChannel,
                view(x, stream, [m as u32, k as u32], [k as u64, 1])?,
                &mut TensorMut(view(&y, stream, [m as u32, n as u32], [n as u64, 1])?),
            )?;
            Ok(stream.clone_dtoh(&y)?)
        };
        let row_set: &[usize] = if full { &[1, 2, 4, 8, rows] } else { &[1] };
        for &m in row_set {
            let splits = gemv_splits(n, k, sms);
            let reference = (0..m)
                .map(|row| gemv_reference_f32(&weight, &inputs[row * k..(row + 1) * k], k, splits))
                .collect::<Result<Vec<_>>>()?
                .concat();
            let (want_bf16, want_f16): (Vec<u32>, Vec<u32>) = reference
                .iter()
                .map(|sum| (u32::from(bf16::from_f32(*sum).to_bits()), f16_bits(*sum)))
                .unzip();
            let bad = differing_words(&project(&published, &x, m)?, &want_bf16);
            let stored_bad = differing_words(&project(&stored, &x_halves, m)?, &want_f16);
            let control = differing_words(&project(&published, &x_halves, m)?, &want_bf16);
            println!(
                "FP8_STORED_HALF op={op} rows={m} form={} splits={splits} published_bits_bad={bad} f16_bits_bad={stored_bad} control_bits_bad={control}",
                if m == 1 { "gemv" } else { "skinny" }
            );
            defects += bad + stored_bad;
            controls += usize::from(control == 0);
        }
        if full && k.is_multiple_of(2048) {
            let reference = gemv_reference_f32(&weight, &inputs[..k], k, 4)?;
            let (want_bf16, want_f16): (Vec<u32>, Vec<u32>) = reference
                .iter()
                .map(|sum| (u32::from(bf16::from_f32(*sum).to_bits()), f16_bits(*sum)))
                .unzip();
            let mut forced = [
                Fp8Ops::in_half(
                    &device.ctx,
                    rows,
                    false,
                    device.info.memory_bytes_per_second,
                )?,
                Fp8Ops::in_half(&device.ctx, rows, true, device.info.memory_bytes_per_second)?,
            ];
            for ops in &mut forced {
                ops.split_forced = true;
                ops.parts = (
                    stream.alloc_zeros::<f32>(4 * n)?,
                    stream.alloc_zeros::<u32>(n)?,
                );
            }
            let (mut bad, mut stored_bad, mut control) = (0, 0, 0);
            for _ in 0..2 {
                bad += differing_words(&project(&forced[0], &x, 1)?, &want_bf16);
                stored_bad += differing_words(&project(&forced[1], &x_halves, 1)?, &want_f16);
                control = differing_words(&project(&forced[0], &x_halves, 1)?, &want_bf16);
            }
            println!(
                "FP8_STORED_HALF op={op} rows=1 form=split4 runs=2 published_bits_bad={bad} f16_bits_bad={stored_bad} control_bits_bad={control}"
            );
            defects += bad + stored_bad;
            controls += usize::from(control == 0);
        }
        if full {
            let mut want_bf16 = Vec::with_capacity(rows * k);
            let mut want_f16 = Vec::with_capacity(rows * k);
            for input in inputs.chunks_exact(k) {
                let fake = fake_quant_reference(input)?.2;
                want_bf16.extend(fake.iter().map(|value| u32::from(value.to_bits())));
                want_f16.extend(fake.iter().map(|value| f16_bits(value.to_f32())));
            }
            let quantize = |ops: &Fp8Ops, values: &[bf16]| -> Result<Vec<bf16>> {
                let x = stream.clone_htod(values)?;
                ops.fake_quant(
                    stream,
                    &mut TensorMut(view(&x, stream, [rows as u32, k as u32], [k as u64, 1])?),
                    None,
                )?;
                let quantized = stream.clone_dtoh(&x)?;
                Ok(quantized)
            };
            let bad = differing_words(&quantize(&published, &inputs)?, &want_bf16);
            let stored_bad = differing_words(&quantize(&stored, &halves)?, &want_f16);
            let control = differing_words(&quantize(&published, &halves)?, &want_bf16);
            println!(
                "FP8_STORED_HALF op={op} form=fake_quant published_bits_bad={bad} f16_bits_bad={stored_bad} control_bits_bad={control}"
            );
            defects += bad + stored_bad;
            controls += usize::from(control == 0);
        }
    }
    let fault_checked = device.info.arch.fp16_stored_half();
    stored_half_fault(stream, &stored.module, true)?;
    let (n, k) = (512usize, 2048usize);
    let codes = stream.clone_htod(&vec![0x38u8; n * k])?;
    let one = bf16::from_bits(half::f16::from_f32(1.0).to_bits());
    let x = stream.clone_htod(&vec![one; 2 * k])?;
    for (form, count, scale, latched) in [
        ("dequant", 0usize, 2f32.powi(20), true),
        ("gemv", 1, 2f32.powi(20), true),
        ("skinny", 2, 2f32.powi(20), true),
        ("dequant", 0, 1.0, false),
        ("gemv", 1, 1.0, false),
        ("skinny", 2, 1.0, false),
    ] {
        let mut values = vec![bf16::from_f32(1.0); n];
        values[0] = bf16::from_f32(scale);
        let scales = stream.clone_htod(&values)?;
        for graph in [false, true] {
            let out = stream.alloc_zeros::<bf16>(if count == 0 { n * k } else { count * n })?;
            let ok = check_fp8_store_fault(
                stream,
                &stored.module,
                (fault_checked, latched, graph),
                &format!("form={form} scale={scale}"),
                || {
                    let codes = view(&codes, stream, [n as u32, k as u32], [k as u64, 1])?;
                    let scales = Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?);
                    if count == 0 {
                        stored.materialize(
                            stream,
                            codes,
                            scales,
                            Fp8ScaleLayout::PerChannel,
                            &mut TensorMut(view(
                                &out,
                                stream,
                                [n as u32, k as u32],
                                [k as u64, 1],
                            )?),
                        )
                    } else {
                        stored.small_gemm(
                            stream,
                            codes,
                            scales,
                            Fp8ScaleLayout::PerChannel,
                            view(&x, stream, [count as u32, k as u32], [k as u64, 1])?,
                            &mut TensorMut(view(
                                &out,
                                stream,
                                [count as u32, n as u32],
                                [n as u64, 1],
                            )?),
                        )
                    }
                },
            )?;
            println!(
                "FP8_STORED_HALF op=fault form={form} scale={scale} graph={graph} fault_checked={fault_checked} ok={ok}"
            );
            defects += usize::from(!ok);
        }
    }
    // A forced four-way split refuses a row whose columns are not a multiple of four.
    let (n, k) = (2usize, 6usize);
    let codes = stream.clone_htod(&vec![0x38u8; n * k])?;
    let scales = stream.clone_htod(&vec![bf16::from_f32(1.0); n])?;
    let inputs = stream.clone_htod(&vec![bf16::from_f32(0.5); k])?;
    let mut forced = Fp8Ops::in_half(&device.ctx, rows, true, device.info.memory_bytes_per_second)?;
    forced.split_forced = true;
    let y = stream.alloc_zeros::<bf16>(n)?;
    let refused = forced.small_gemm(
        stream,
        view(&codes, stream, [n as u32, k as u32], [k as u64, 1])?,
        Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?),
        Fp8ScaleLayout::PerChannel,
        view(&inputs, stream, [1, k as u32], [k as u64, 1])?,
        &mut TensorMut(view(&y, stream, [1, n as u32], [n as u64, 1])?),
    );
    defects += usize::from(refused.is_ok());
    let failed = defects > 0 || controls > 0;
    println!(
        "{} fp8_stored_half shapes=4 rows={rows} forms=dequant,gemv,split4,skinny,fake_quant,fault,split_refused defects={defects} controls_failed={controls}",
        if failed { "DEFECT" } else { "PASS" }
    );
    ensure!(
        defects == 0 && controls == 0,
        "DEFECT stored-half forms: {defects} words differ from the F32 reference or faults not latched, {controls} controls failed"
    );
    Ok(())
}

/// Exact F32 reduction tree of `fp8_gemv_block` and `fp8_skinny` for one activation row.
#[cfg(feature = "cuda")]
fn block128_gemv_reference_f32(weights: &[f32], x: &[f32], k: usize) -> Vec<f32> {
    weights
        .chunks_exact(k)
        .map(|row| {
            let mut lanes = [0.0f32; 32];
            if k.is_multiple_of(1024) {
                for (lane, slot) in lanes.iter_mut().enumerate() {
                    let mut a = [0.0f32; 4];
                    for base in (0..k).step_by(1024) {
                        let col = base + lane * 16;
                        for j in 0..4 {
                            for byte in 0..4 {
                                let i0 = col + 4 * j + byte;
                                let i1 = i0 + 512;
                                a[byte] = row[i0].mul_add(x[i0], a[byte]);
                                a[(byte + 2) & 3] = row[i1].mul_add(x[i1], a[(byte + 2) & 3]);
                            }
                        }
                    }
                    *slot = (a[0] + a[1]) + (a[2] + a[3]);
                }
            } else {
                for (lane, slot) in lanes.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for col in (lane..k).step_by(32) {
                        acc = row[col].mul_add(x[col], acc);
                    }
                    *slot = acc;
                }
            }
            let mut shift = 16usize;
            while shift > 0 {
                for lane in 0..shift {
                    lanes[lane] += lanes[lane + shift];
                }
                shift /= 2;
            }
            lanes[0]
        })
        .collect()
}

#[test]
#[ignore = "GPU window required; block-128 FP8 stored-half kernels and weight/accum overflow faults"]
#[cfg(feature = "cuda")]
fn block128_stored_half_gpu() -> Result<()> {
    use crate::backend::gpu::testing::view;
    use crate::numerics::fp8::{Fp8BlockScale, effective_weight};
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    unsafe {
        device.ctx.disable_event_tracking();
    }
    let stream = &device.stream;
    let layout = Fp8ScaleLayout::Block(Fp8BlockScale::new([128, 128], safetensors::Dtype::BF16)?);
    let rows = crate::plan::linear::MAX_SKINNY_ROWS;
    let published = Fp8Ops::in_half(
        &device.ctx,
        rows,
        false,
        device.info.memory_bytes_per_second,
    )?;
    let stored = Fp8Ops::in_half(&device.ctx, rows, true, device.info.memory_bytes_per_second)?;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut defects = 0usize;
    let mut controls = 0usize;
    for (label, n, k) in [
        ("vec_1024", 256usize, 1024usize),
        ("tail_133x261", 133, 261),
        ("multi_260x512", 260, 512),
    ] {
        let nb = n.div_ceil(128);
        let kb = k.div_ceil(128);
        let codes: Vec<u8> = (0..n * k)
            .map(|_| (next() % 127) as u8 | ((next() & 1) as u8) << 7)
            .collect();
        // Distinct scales per [128, 128] block so any block-index bug fails immediately.
        let scales: Vec<bf16> = (0..nb * kb)
            .map(|idx| bf16::from_f32((96 + (idx * 17) % 96) as f32 * 2f32.powi(-15)))
            .collect();
        let inputs: Vec<bf16> = (0..rows * k)
            .map(|_| bf16::from_f32((next() % 1001) as f32 / 250.0 - 2.0))
            .collect();
        let halves: Vec<bf16> = inputs
            .iter()
            .map(|v| bf16::from_bits(half::f16::from_f32(v.to_f32()).to_bits()))
            .collect();
        let mut w_bf16 = Vec::with_capacity(n * k);
        let mut w_f16 = Vec::with_capacity(n * k);
        for r in 0..n {
            for c in 0..k {
                let s = scales[(r / 128) * kb + c / 128];
                let eff = effective_weight(codes[r * k + c], s);
                w_bf16.push(eff);
                w_f16.push(half::f16::from_f32(eff.to_f32()));
            }
        }
        let w_bf16_f32: Vec<f32> = w_bf16.iter().map(|v| v.to_f32()).collect();
        let w_f16_f32: Vec<f32> = w_f16.iter().map(|v| v.to_f32()).collect();
        let x_bf16_f32: Vec<f32> = inputs.iter().map(|v| v.to_f32()).collect();
        let x_f16_f32: Vec<f32> = halves
            .iter()
            .map(|v| half::f16::from_bits(v.to_bits()).to_f32())
            .collect();
        let codes_dev = stream.clone_htod(&codes)?;
        let scales_dev = stream.clone_htod(&scales)?;
        let codes_view = || view(&codes_dev, stream, [n as u32, k as u32], [k as u64, 1]);
        let scale_view = || -> Result<Fp8ScaleRef> {
            Ok(Fp8ScaleRef::Bf16(view(
                &scales_dev,
                stream,
                [nb as u32, kb as u32],
                [kb as u64, 1],
            )?))
        };
        let want_deq_bf16: Vec<u32> = w_bf16.iter().map(|v| u32::from(v.to_bits())).collect();
        let want_deq_f16: Vec<u32> = w_f16.iter().map(|v| u32::from(v.to_bits())).collect();
        for (form, ops, want) in [
            ("bf16", &published, &want_deq_bf16),
            ("f16", &stored, &want_deq_f16),
        ] {
            let out = stream.alloc_zeros::<bf16>(n * k)?;
            ops.materialize(
                stream,
                codes_view()?,
                scale_view()?,
                layout,
                &mut TensorMut(view(&out, stream, [n as u32, k as u32], [k as u64, 1])?),
            )?;
            let got = stream.clone_dtoh(&out)?;
            let bad = differing_words(&got, want);
            if form == "bf16" {
                controls += usize::from(differing_words(&got, &want_deq_f16) == 0);
            }
            println!(
                "FP8_BLOCK128_STORED_HALF shape={label} op=dequant form={form} bits_bad={bad}"
            );
            defects += bad;
        }
        let x_dev = stream.clone_htod(&inputs)?;
        let x_f16_dev = stream.clone_htod(&halves)?;
        let project = |ops: &Fp8Ops, x: &CudaSlice<bf16>, m: usize| -> Result<Vec<bf16>> {
            let y = stream.alloc_zeros::<bf16>(m * n)?;
            ops.small_gemm(
                stream,
                codes_view()?,
                scale_view()?,
                layout,
                view(x, stream, [m as u32, k as u32], [k as u64, 1])?,
                &mut TensorMut(view(&y, stream, [m as u32, n as u32], [n as u64, 1])?),
            )?;
            Ok(stream.clone_dtoh(&y)?)
        };
        for &m in &[1usize, 2, 4, 8, rows] {
            let want_bf16: Vec<u32> = (0..m)
                .flat_map(|row| {
                    block128_gemv_reference_f32(&w_bf16_f32, &x_bf16_f32[row * k..(row + 1) * k], k)
                })
                .map(|sum| u32::from(bf16::from_f32(sum).to_bits()))
                .collect();
            let want_f16: Vec<u32> = (0..m)
                .flat_map(|row| {
                    block128_gemv_reference_f32(&w_f16_f32, &x_f16_f32[row * k..(row + 1) * k], k)
                })
                .map(f16_bits)
                .collect();
            let bad = differing_words(&project(&published, &x_dev, m)?, &want_bf16);
            let stored_bad = differing_words(&project(&stored, &x_f16_dev, m)?, &want_f16);
            let control = differing_words(&project(&published, &x_f16_dev, m)?, &want_bf16);
            println!(
                "FP8_BLOCK128_STORED_HALF shape={label} rows={m} published_bits_bad={bad} f16_bits_bad={stored_bad} control_bits_bad={control}"
            );
            defects += bad + stored_bad;
            controls += usize::from(control == 0);
        }
    }
    let fault_checked = device.info.arch.fp16_stored_half();
    stored_half_fault(stream, &stored.module, true)?;
    let n = 128usize;
    let one_f16 = bf16::from_bits(half::f16::from_f32(1.0).to_bits());
    let zero_f16 = bf16::from_bits(0);
    // Weight overflow (448 * 256 = 114688 > 65504, x=0 so only weight conversion can fault),
    // accumulation overflow (every weight = 256 <= 65504, dequant clean, dot = 256*k > 65504),
    // and clean recovery, on both vectorized (k=1024) and scalar (k=384) paths, eager and graph.
    for (case, k, code, scale_val, x_word, form, count, expect_fault) in [
        (
            "weight_vec",
            1024usize,
            0x7eu8,
            256.0f32,
            zero_f16,
            "dequant",
            0usize,
            true,
        ),
        ("weight_vec", 1024, 0x7e, 256.0, zero_f16, "gemv", 1, true),
        ("weight_vec", 1024, 0x7e, 256.0, zero_f16, "skinny", 2, true),
        (
            "weight_scalar",
            384,
            0x7e,
            256.0,
            zero_f16,
            "dequant",
            0,
            true,
        ),
        ("weight_scalar", 384, 0x7e, 256.0, zero_f16, "gemv", 1, true),
        (
            "weight_scalar",
            384,
            0x7e,
            256.0,
            zero_f16,
            "skinny",
            2,
            true,
        ),
        ("accum_vec", 1024, 0x78, 1.0, one_f16, "dequant", 0, false),
        ("accum_vec", 1024, 0x78, 1.0, one_f16, "gemv", 1, true),
        ("accum_vec", 1024, 0x78, 1.0, one_f16, "skinny", 2, true),
        ("accum_scalar", 384, 0x78, 1.0, one_f16, "dequant", 0, false),
        ("accum_scalar", 384, 0x78, 1.0, one_f16, "gemv", 1, true),
        ("accum_scalar", 384, 0x78, 1.0, one_f16, "skinny", 2, true),
        ("clean_vec", 1024, 0x38, 1.0, one_f16, "dequant", 0, false),
        ("clean_vec", 1024, 0x38, 1.0, one_f16, "gemv", 1, false),
        ("clean_vec", 1024, 0x38, 1.0, one_f16, "skinny", 2, false),
    ] {
        let nb = n.div_ceil(128);
        let kb = k.div_ceil(128);
        let codes = stream.clone_htod(&vec![code; n * k])?;
        let mut scale_host = vec![bf16::from_f32(1.0); nb * kb];
        scale_host[0] = bf16::from_f32(scale_val);
        let scales = stream.clone_htod(&scale_host)?;
        let x = stream.clone_htod(&vec![x_word; count.max(1) * k])?;
        for graph in [false, true] {
            let out = stream.alloc_zeros::<bf16>(if count == 0 { n * k } else { count * n })?;
            let ok = check_fp8_store_fault(
                stream,
                &stored.module,
                (fault_checked, expect_fault, graph),
                &format!("case={case} form={form}"),
                || {
                    let codes = view(&codes, stream, [n as u32, k as u32], [k as u64, 1])?;
                    let scales = Fp8ScaleRef::Bf16(view(
                        &scales,
                        stream,
                        [nb as u32, kb as u32],
                        [kb as u64, 1],
                    )?);
                    if count == 0 {
                        stored.materialize(
                            stream,
                            codes,
                            scales,
                            layout,
                            &mut TensorMut(view(
                                &out,
                                stream,
                                [n as u32, k as u32],
                                [k as u64, 1],
                            )?),
                        )
                    } else {
                        stored.small_gemm(
                            stream,
                            codes,
                            scales,
                            layout,
                            view(&x, stream, [count as u32, k as u32], [k as u64, 1])?,
                            &mut TensorMut(view(
                                &out,
                                stream,
                                [count as u32, n as u32],
                                [n as u64, 1],
                            )?),
                        )
                    }
                },
            )?;
            println!(
                "FP8_BLOCK128_FAULT case={case} form={form} k={k} graph={graph} fault_checked={fault_checked} expect_fault={expect_fault} ok={ok}"
            );
            defects += usize::from(!ok);
        }
    }
    let failed = defects > 0 || controls > 0;
    println!(
        "{} fp8_block128_stored_half shapes=3 rows={rows} defects={defects} controls_failed={controls}",
        if failed { "DEFECT" } else { "PASS" }
    );
    ensure!(
        defects == 0 && controls == 0,
        "DEFECT block-128 stored-half: {defects} mismatches or missing faults, {controls} controls failed"
    );
    Ok(())
}

/// The rounding of the device's stored half: 2^-11 in F16, 2^-8 in BF16.
#[cfg(feature = "cuda")]
fn stored_half_unit(stored: bool) -> f64 {
    if stored {
        2f64.powi(-11)
    } else {
        2f64.powi(-8)
    }
}

/// `value` as a word of the device's stored half: F16 below sm_80, where `stored` is set, and
/// BF16 from sm_80 on.
#[cfg(feature = "cuda")]
fn stored_half_word(value: bf16, stored: bool) -> bf16 {
    if stored {
        bf16::from_bits(half::f16::from_f32(value.to_f32()).to_bits())
    } else {
        value
    }
}

/// `word` of the device's stored half as F64.
#[cfg(feature = "cuda")]
fn stored_half_value(word: bf16, stored: bool) -> f64 {
    if stored {
        f64::from(half::f16::from_bits(word.to_bits()).to_f32())
    } else {
        f64::from(word.to_f32())
    }
}

/// Whether a cell of the fused kernel lies outside its bound: an error beyond the absolute sum
/// of its products times 2^-14 and the sum's magnitude times `output_unit`, the rounding of the
/// stored half.
#[cfg(feature = "cuda")]
fn fused_cell_out_of_bound(value: f64, sum: f64, abs_sum: f64, output_unit: f64) -> bool {
    let error = (value - sum).abs();
    !error.is_finite() || error > abs_sum * 2f64.powi(-14) + sum.abs() * output_unit
}

/// F64 sums of `rows` activation rows with the weights `[n, k]`, each beside the absolute sum of
/// its products: `[(sum, abs_sum)]` in `[n, rows]` order. Every word is a BF16, or an F16 when
/// `stored` is set.
#[cfg(feature = "cuda")]
fn channel_mma_oracle(
    weight: &[bf16],
    x: &[bf16],
    rows: usize,
    k: usize,
    stored: bool,
) -> Vec<(f64, f64)> {
    let word = |value: bf16| -> f32 {
        if stored {
            half::f16::from_bits(value.to_bits()).to_f32()
        } else {
            value.to_f32()
        }
    };
    let lanes = std::thread::available_parallelism().map_or(1, usize::from);
    let per = (weight.len() / k).div_ceil(lanes);
    std::thread::scope(|scope| {
        let parts: Vec<_> = weight
            .chunks(per * k)
            .map(|part| {
                scope.spawn(move || {
                    part.chunks_exact(k)
                        .flat_map(|row| {
                            (0..rows).map(move |r| {
                                let input = &x[r * k..r * k + k];
                                let mut sum = 0.0f64;
                                let mut abs_sum = 0.0f64;
                                for (column, &value) in row.iter().enumerate() {
                                    let product =
                                        f64::from(word(value)) * f64::from(word(input[column]));
                                    sum += product;
                                    abs_sum += product.abs();
                                }
                                (sum, abs_sum)
                            })
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        parts
            .into_iter()
            .flat_map(|part| part.join().expect("an oracle thread panicked"))
            .collect()
    })
}

/// The per-channel rows of `Fp8Ops::small_gemm` against an F64 oracle: one row on the GEMV, the rows
/// of the operator's skinny table on the skinny kernels, the rows above them up to the plan's last row
/// on the fused MMA kernel, eager and captured, and the Blas dispatcher on the first row above the
/// table, 65 and the last row. The stored half of the device holds the
/// activations, the weights and the output: BF16 from sm80 on, F16 below. A cell's error is bounded by
/// `abs_sum * 2^-14 + |sum| * 2^-8`, or `2^-11` in the F16 form: at most 512 k16 steps of F32
/// accumulation, then the rounding of the stored output. On sm75, where the fused kernel reads its
/// weights from a table a row, a scale that overflows the unused codes of a row latches no fault,
/// and a NaN code or an overflowing code in a weight stores NaN and latches it.
#[test]
#[ignore = "GPU window required; the fused per-channel MMA kernels"]
#[cfg(feature = "cuda")]
fn channel_mma_gpu() -> Result<()> {
    use crate::backend::gpu::testing::capture;
    use crate::backend::gpu::testing::view;
    use crate::numerics::fp8::effective_weight;
    crate::test_support::gpu_window("GPU window required")?;
    let root = std::env::temp_dir().join(format!("ff-fp8-channel-mma-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let result = (|| -> Result<()> {
        let device = Device::new(0)?;
        unsafe {
            device.ctx.disable_event_tracking();
        }
        let stream = &device.stream;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            &device,
            &ops,
            &root,
            Rc::new(Closure::new(false, "fused per-channel MMA gate".into())),
        )?;
        blas.enable_fp8(&device.ctx)?;
        blas.bind_invariant(&device.ctx, crate::plan::linear::MAX_SKINNY_ROWS)?;
        let fp8 = blas.fp8_ops()?;
        ensure!(
            fp8.small[0].len() == crate::plan::linear::MAX_SKINNY_ROWS
                && fp8.small[1].len() == crate::plan::linear::MAX_SKINNY_ROWS,
            "skinny tables incomplete: block={} channel={}",
            fp8.small[0].len(),
            fp8.small[1].len()
        );
        let plan = &fp8
            .channel_mma
            .as_ref()
            .context("the fused per-channel MMA kernels are not loaded")?
            .plan;
        let direct = fp8.channel_direct_rows();
        ensure!(
            direct == plan.direct_rows() && direct > crate::plan::linear::MAX_SKINNY_ROWS,
            "the per-channel direct bound {direct} does not come from a loaded fused kernel"
        );
        let stored = device.info.arch.fp16_stored_half();
        let output_unit = stored_half_unit(stored);
        let stored_half = |value: bf16| stored_half_word(value, stored);
        let output_value = |word: bf16| stored_half_value(word, stored);
        let out_of_bound = |value: f64, sum: f64, abs_sum: f64| {
            fused_cell_out_of_bound(value, sum, abs_sum, output_unit)
        };
        let mut bits = 0x243f_6a88_85a3_08d3u64;
        let mut next = move || {
            bits ^= bits << 13;
            bits ^= bits >> 7;
            bits ^= bits << 17;
            bits
        };
        let mut defects = 0usize;
        let mut cells = 0usize;
        let mut worst = 0.0f64;
        for (name, n, k) in [
            ("q", 8192usize, 2048usize),
            ("k_tail", 512, 2064),
            ("both_tails", 100, 16),
        ] {
            let codes: Vec<u8> = (0..n * k)
                .map(|_| (next() % 127) as u8 | ((next() & 1) as u8) << 7)
                .collect();
            let scales: Vec<bf16> = (0..n)
                .map(|row| {
                    bf16::from_f32((128 + 56 * (row % 2) + (row % 61) % 8) as f32 * 2f32.powi(-15))
                })
                .collect();
            let inputs: Vec<bf16> = (0..direct * k)
                .map(|_| stored_half(bf16::from_f32((next() % 2001) as f32 / 250.0 - 4.0)))
                .collect();
            let weight: Vec<bf16> = codes
                .chunks(k)
                .zip(&scales)
                .flat_map(|(row, scale)| {
                    row.iter()
                        .map(move |&code| stored_half(effective_weight(code, *scale)))
                })
                .collect();
            let oracle = channel_mma_oracle(&weight, &inputs, direct, k, stored);
            let codes = stream.clone_htod(&codes)?;
            let scales = stream.clone_htod(&scales)?;
            let inputs = stream.clone_htod(&inputs)?;
            let codes_view = || view(&codes, stream, [n as u32, k as u32], [k as u64, 1]);
            let scale_view = || -> Result<Fp8ScaleRef> {
                Ok(Fp8ScaleRef::Bf16(view(
                    &scales,
                    stream,
                    [n as u32, 1],
                    [1, 1],
                )?))
            };
            let mut rows_list: Vec<usize> = [
                1,
                crate::plan::linear::MAX_SKINNY_ROWS,
                crate::plan::linear::MAX_SKINNY_ROWS + 1,
                64,
                65,
                direct,
            ]
            .into_iter()
            .filter(|&rows| rows <= direct)
            .collect();
            rows_list.sort_unstable();
            rows_list.dedup();
            for &rows in &rows_list {
                let canary = bf16::from_bits(0x7fc1);
                let y = stream.clone_htod(&vec![canary; rows * n])?;
                let x_view = view(&inputs, stream, [rows as u32, k as u32], [k as u64, 1])?;
                let y_view = || -> Result<TensorMut<bf16, 2>> {
                    Ok(TensorMut(view(
                        &y,
                        stream,
                        [rows as u32, n as u32],
                        [n as u64, 1],
                    )?))
                };
                let mut paths = vec![(false, false), (false, true)];
                if [crate::plan::linear::MAX_SKINNY_ROWS + 1, 65, direct].contains(&rows) {
                    paths.push((true, false));
                }
                for (dispatcher, graph) in paths {
                    let execute = || -> Result<()> {
                        if dispatcher {
                            blas.linear_typed_bound(
                                ExecutionPhase::Prefill,
                                LinearWeightRef::Fp8 {
                                    codes: codes_view()?,
                                    scale: scale_view()?,
                                    layout: Fp8ScaleLayout::PerChannel,
                                },
                                x_view,
                                &mut y_view()?,
                                0,
                            )
                        } else {
                            fp8.small_gemm(
                                stream,
                                codes_view()?,
                                scale_view()?,
                                Fp8ScaleLayout::PerChannel,
                                x_view,
                                &mut y_view()?,
                            )
                        }
                    };
                    if graph {
                        capture(stream, execute)?.launch()?;
                    } else {
                        execute()?;
                    }
                    stream.synchronize()?;
                    let got = stream.clone_dtoh(&y)?;
                    let mut bad = 0usize;
                    for r in 0..rows {
                        for c in 0..n {
                            let (sum, abs_sum) = oracle[c * direct + r];
                            let value = output_value(got[r * n + c]);
                            let error = (value - sum).abs();
                            if out_of_bound(value, sum, abs_sum) {
                                bad += 1;
                            } else if abs_sum > 0.0 {
                                worst = worst.max(error / abs_sum);
                            }
                        }
                    }
                    println!(
                        "FP8_CHANNEL_MMA op={name} weight=[{n},{k}] rows={rows} dispatcher={dispatcher} graph={graph} cells_out_of_bound={bad} {}",
                        if bad > 0 { "DEFECT" } else { "PASS" }
                    );
                    defects += bad;
                    cells += 1;
                }
            }
        }
        if stored {
            let (n, k, rows) = (256usize, 2048usize, direct.min(64));
            let scales: Vec<bf16> = (0..n)
                .map(|row| bf16::from_f32(if row % 3 == 0 { 256.0 } else { 2f32.powi(-7) }))
                .collect();
            let codes: Vec<u8> = (0..n * k)
                .map(|index| {
                    let code = (next() % 127) as u8 | ((next() & 1) as u8) << 7;
                    if (index / k) % 3 == 0 {
                        code & 0x9f
                    } else {
                        code
                    }
                })
                .collect();
            let inputs: Vec<bf16> = (0..rows * k)
                .map(|_| stored_half(bf16::from_f32((next() % 2001) as f32 / 250.0 - 4.0)))
                .collect();
            let weight: Vec<bf16> = codes
                .chunks(k)
                .zip(&scales)
                .flat_map(|(row, scale)| {
                    row.iter()
                        .map(move |&code| stored_half(effective_weight(code, *scale)))
                })
                .collect();
            let oracle = channel_mma_oracle(&weight, &inputs, rows, k, true);
            let scales = stream.clone_htod(&scales)?;
            let inputs = stream.clone_htod(&inputs)?;
            let x_view = view(&inputs, stream, [rows as u32, k as u32], [k as u64, 1])?;
            let project = |codes: &CudaSlice<u8>| -> Result<Vec<bf16>> {
                let y = stream.alloc_zeros::<bf16>(rows * n)?;
                fp8.small_gemm(
                    stream,
                    view(codes, stream, [n as u32, k as u32], [k as u64, 1])?,
                    Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?),
                    Fp8ScaleLayout::PerChannel,
                    x_view,
                    &mut TensorMut(view(&y, stream, [rows as u32, n as u32], [n as u64, 1])?),
                )?;
                stream.synchronize()?;
                Ok(stream.clone_dtoh(&y)?)
            };
            stored_half_fault(stream, &fp8.module, true)?;
            let got = project(&stream.clone_htod(&codes)?)?;
            let mut bad = 0usize;
            for r in 0..rows {
                for c in 0..n {
                    let (sum, abs_sum) = oracle[c * rows + r];
                    bad += usize::from(out_of_bound(output_value(got[r * n + c]), sum, abs_sum));
                }
            }
            let latched = stored_half_fault(stream, &fp8.module, true)? != [0u8; 4];
            defects += bad + usize::from(latched);
            let is_nan = |word: bf16| {
                let bits = u32::from(word.to_bits());
                (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0
            };
            for (row, code) in [(1usize, 0x7fu8), (3, 0x7eu8)] {
                let mut poisoned = codes.clone();
                poisoned[row * k + 7] = code;
                let poisoned_dev = stream.clone_htod(&poisoned)?;
                for graph in [false, true] {
                    let y = stream.alloc_zeros::<bf16>(rows * n)?;
                    let ok = check_fp8_store_fault(
                        stream,
                        &fp8.module,
                        (true, true, graph),
                        &format!("channel_mma code={code:#x}"),
                        || {
                            fp8.small_gemm(
                                stream,
                                view(&poisoned_dev, stream, [n as u32, k as u32], [k as u64, 1])?,
                                Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?),
                                Fp8ScaleLayout::PerChannel,
                                x_view,
                                &mut TensorMut(view(
                                    &y,
                                    stream,
                                    [rows as u32, n as u32],
                                    [n as u64, 1],
                                )?),
                            )
                        },
                    )?;
                    let got = stream.clone_dtoh(&y)?;
                    let nan_outputs = (0..rows).filter(|&r| is_nan(got[r * n + row])).count();
                    defects += rows - nan_outputs + usize::from(!ok);
                }
            }
            let got_after = project(&stream.clone_htod(&codes)?)?;
            let mut after_bad = 0usize;
            for r in 0..rows {
                for c in 0..n {
                    let (sum, abs_sum) = oracle[c * rows + r];
                    after_bad += usize::from(out_of_bound(
                        output_value(got_after[r * n + c]),
                        sum,
                        abs_sum,
                    ));
                }
            }
            let after_latched = stored_half_fault(stream, &fp8.module, true)? != [0u8; 4];
            defects += after_bad + usize::from(after_latched);
        }
        // Direct bound enforcement, materializes_at, arena-elided plan, and half-matching load gate.
        let past = direct + 1;
        let (n, k) = (256usize, 64usize);
        let codes_dev = stream.clone_htod(&vec![0x38u8; n * k])?;
        let scales_dev = stream.clone_htod(&vec![bf16::from_f32(1.0); n])?;
        let inputs_dev = stream.clone_htod(&vec![bf16::from_f32(0.5); past * k])?;
        let codes_v = view(&codes_dev, stream, [n as u32, k as u32], [k as u64, 1])?;
        let scale_v = Fp8ScaleRef::Bf16(view(&scales_dev, stream, [n as u32, 1], [1, 1])?);
        let inputs_v = view(&inputs_dev, stream, [past as u32, k as u32], [k as u64, 1])?;
        let y = stream.alloc_zeros::<bf16>(past * n)?;
        let mut output = TensorMut(view(&y, stream, [past as u32, n as u32], [n as u64, 1])?);
        let weight = LinearWeightRef::Fp8 {
            codes: codes_v,
            scale: scale_v,
            layout: Fp8ScaleLayout::PerChannel,
        };
        ensure!(
            fp8.small_gemm(
                stream,
                codes_v,
                scale_v,
                Fp8ScaleLayout::PerChannel,
                inputs_v,
                &mut output,
            )
            .is_err()
                && blas
                    .linear_typed_bound(ExecutionPhase::Prefill, weight, inputs_v, &mut output, 0)
                    .is_err(),
            "one row past direct bound {direct} must be refused"
        );
        let arena = stream.alloc_zeros::<bf16>(n * k)?;
        let arena_v = view(&arena, stream, [n as u32, k as u32], [k as u64, 1])?;
        let layer_with_arena = LayerLinearPlan {
            projections: [(
                "projection.weight".to_owned(),
                BoundProjection {
                    resident: weight,
                    prefill: Some(arena_v),
                    native: Default::default(),
                    invariant_rows: crate::plan::linear::MAX_SKINNY_ROWS,
                    family_rows: 0,
                },
            )]
            .into(),
            materialize: vec![(weight, TensorMut(arena_v))],
        };
        ensure!(
            !layer_with_arena.materializes_at(&blas, 1)?
                && !layer_with_arena.materializes_at(&blas, direct)?
                && layer_with_arena.materializes_at(&blas, past)?,
            "materializes_at boundary mismatch around direct={direct}"
        );
        let role = "self_attn.q_proj.weight";
        let name = format!("model.layers.0.{role}");
        let scale_name = format!("model.layers.0.{role}_scale");
        let code_bytes = n * k;
        let scale_bytes = n * std::mem::size_of::<bf16>();
        let mk_entry = |dtype, shape, bytes, r: String, sn| TensorEntry {
            dtype,
            shape,
            shard: "synthetic.safetensors".into(),
            bytes,
            load: true,
            data_start: 0,
            data_offsets: [0, bytes as u64],
            scope: TensorScope::Text,
            layer: Some(0),
            role: r,
            scale_name: sn,
            quant: None,
            swap_halves: false,
        };
        let manifest = TensorManifest {
            entries: [
                (
                    name.clone(),
                    mk_entry(
                        safetensors::Dtype::F8_E4M3,
                        vec![n, k],
                        code_bytes,
                        role.into(),
                        Some(scale_name.clone()),
                    ),
                ),
                (
                    scale_name.clone(),
                    mk_entry(
                        safetensors::Dtype::BF16,
                        vec![n, 1],
                        scale_bytes,
                        format!("{role}_scale"),
                        None,
                    ),
                ),
            ]
            .into(),
            resident_bytes: code_bytes + scale_bytes,
        };
        let dequant_plan = crate::plan::linear::LayerDequantPlan::from_manifest(
            &manifest,
            0,
            crate::model_spec::LinearFormat::Fp8E4m3Channel,
        )?;
        let catalog = WeightCatalog {
            #[cfg(feature = "cuda")]
            dense: None,
            linear_format: crate::model_spec::LinearFormat::Fp8E4m3Channel,
            tensors: [
                (name, StoredTensor::Bytes(codes_dev)),
                (scale_name, StoredTensor::Bf16(scales_dev)),
            ]
            .into(),
            manifest,
            bytes: code_bytes + scale_bytes,
            upload_content_sha256: None,
            upload_hashed_bytes: None,
            load_wall_ms: 0.0,
            classic: None,
        };
        let elided = LayerLinearPlan::bind(&dequant_plan, &catalog, None, stream)?;
        ensure!(
            elided.materialize.is_empty()
                && !elided.materializes_at(&blas, direct)?
                && !elided.materializes_at(&blas, past)?,
            "arena-elided per-channel layer must carry no materialization entries"
        );
        elided.prepare_native(blas.fp8_ops()?, stream, direct as u32)?;
        elided.prepare(&blas, direct as u32)?;
        for rows in [1usize, direct] {
            let out_r = stream.alloc_zeros::<bf16>(rows * n)?;
            elided.run(
                &blas,
                role,
                ExecutionPhase::Prefill,
                view(&inputs_dev, stream, [rows as u32, k as u32], [k as u64, 1])?,
                &mut TensorMut(view(
                    &out_r,
                    stream,
                    [rows as u32, n as u32],
                    [n as u64, 1],
                )?),
            )?;
        }
        ensure!(
            elided
                .run(&blas, role, ExecutionPhase::Prefill, inputs_v, &mut output)
                .is_err(),
            "arena-elided layer must refuse {past} rows"
        );
        let sm = crate::backend::gpu::cubin::capability(&device.ctx)?;
        let pub_ops = Fp8Ops::in_half(&device.ctx, 5, false, device.info.memory_bytes_per_second)?;
        let st_ops = Fp8Ops::in_half(&device.ctx, 5, true, device.info.memory_bytes_per_second)?;
        ensure!(
            pub_ops.channel_mma.is_some() == (sm >= 80)
                && st_ops.channel_mma.is_some() == (sm == 75)
                && if sm >= 80 {
                    st_ops.channel_direct_rows() == 5
                } else {
                    sm != 75 || pub_ops.channel_direct_rows() == 5
                },
            "fused per-channel MMA capability mismatch on sm={sm}"
        );
        println!(
            "{} FP8_CHANNEL_MMA direct_rows={direct} cells={cells} defects={defects} worst_error_over_abs_sum={worst:e}",
            if defects == 0 { "PASS" } else { "DEFECT" },
        );
        ensure!(
            defects == 0,
            "fused per-channel MMA DEFECT cells={defects} of {cells}"
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}

fn fake_quant_stored_reference(row: &[bf16], stored: bool) -> Result<Vec<bf16>> {
    let values: Vec<f32> = row
        .iter()
        .map(|&v| crate::backend::gpu::testing::widen_half(v, stored))
        .collect();
    let (_, _, fake) = crate::numerics::fp8::fake_quant_reference_f32(&values)?;
    Ok(fake
        .into_iter()
        .map(|v| crate::backend::gpu::testing::physical_half(v.to_f32(), stored))
        .collect())
}

#[test]
#[ignore = "GPU window required"]
fn token_quantization_live_rows_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::SeqRef;
    use crate::backend::gpu::testing::capture;
    use crate::backend::gpu::testing::physical_half;
    use crate::backend::gpu::testing::view;
    use crate::backend::gpu::testing::widen_half;
    use crate::numerics::fp8::fake_quant_reference_f32;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let stored = device.info.arch.fp16_stored_half();
    let stream = &device.stream;
    let op = Fp8Ops::new(&device.ctx)?;
    let (rows, width) = (32usize, 257usize);
    // Zero, negative-zero, sub-epsilon and denormal rows with eps negative control (unmasked).
    let tiny = bf16::from_f32(bf16::EPSILON.to_f32() * 0.5);
    let edge_values: Vec<bf16> = (0..9 * width)
        .map(|i| match i / width {
            0 => physical_half(0.0, stored),
            1 => physical_half(-0.0, stored),
            2 => {
                if i.is_multiple_of(17) {
                    physical_half(tiny.to_f32() / 262144.0, stored)
                } else if i.is_multiple_of(2) {
                    physical_half(tiny.to_f32(), stored)
                } else {
                    physical_half(-tiny.to_f32(), stored)
                }
            }
            // Bit patterns 1..=127 exercise stored subnormals in BF16 or FP16.
            3 => bf16::from_bits((i % 127 + 1) as u16),
            _ => physical_half(((i * 37 % 101) as f32 - 50.0) / 32.0, stored),
        })
        .collect();
    let control_row = if stored { 3 } else { 2 };
    let right = fake_quant_stored_reference(
        &edge_values[control_row * width..(control_row + 1) * width],
        stored,
    )?;
    let mut wrong_input = edge_values[control_row * width..(control_row + 1) * width].to_vec();
    wrong_input.push(physical_half(bf16::EPSILON.to_f32(), stored));
    let wrong = fake_quant_stored_reference(&wrong_input, stored)?;
    ensure!(
        right
            .iter()
            .zip(&wrong)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "max(amax,eps) output control is not discriminating"
    );
    let mut edge_want = Vec::with_capacity(edge_values.len());
    for row in edge_values.chunks_exact(width) {
        edge_want.extend(fake_quant_stored_reference(row, stored)?);
    }
    ensure!(
        edge_want
            .iter()
            .zip(&edge_values)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "edge fake-quant output control is indistinguishable from identity"
    );
    let mut defects = 0;
    let mut cases = 0;
    for graph in [false, true] {
        let x = stream.clone_htod(&edge_values)?;
        let x_view = view(&x, stream, [9, width as u32], [width as u64, 1])?;
        device.finish_upload()?;
        let execute = || op.fake_quant(stream, &mut TensorMut(x_view), None);
        if graph {
            capture(stream, execute)?.launch()?;
        } else {
            execute()?;
        }
        stream.synchronize()?;
        let got = stream.clone_dtoh(&x)?;
        ensure!(
            got.iter().all(|&v| widen_half(v, stored).is_finite()),
            "nonfinite fake-quant output"
        );
        if stored {
            let mut bf16_wrong = Vec::with_capacity(edge_values.len());
            for row in edge_values.chunks_exact(width) {
                bf16_wrong.extend(fake_quant_stored_reference(row, false)?);
            }
            ensure!(
                got.iter()
                    .zip(&bf16_wrong)
                    .any(|(a, b)| a.to_bits() != b.to_bits()),
                "edge fake-quant sm75 FP16 control escaped: BF16 output would match"
            );
        }
        let bad = got
            .iter()
            .zip(&edge_want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        defects += usize::from(bad != 0);
        cases += 1;
    }
    let scale_sentinel = bf16::from_bits(0x7fc5);
    let mut live_controls = 0usize;
    for (row_base, row_capacity) in [(0u32, 32u32), (3, 17)] {
        let values = (0..rows * width)
            .map(|i| {
                let row = i / width;
                if row < row_base as usize || row >= 20 {
                    scale_sentinel
                } else {
                    physical_half(
                        (((row * 37 + (i % width) * 11) % 103) as f32 - 51.0) / 32.0,
                        stored,
                    )
                }
            })
            .collect::<Vec<_>>();
        ensure!(
            values[20 * width..].iter().all(|v| v.is_nan()),
            "live-row inactive-NaN fixture invalid"
        );
        for graph in [false, true] {
            let mut x = stream.clone_htod(&values)?;
            let mut metadata = stream.clone_htod(&[3i32, 1, 4, 64, 1, 0, 0, 0])?;
            let domain = RowDomain {
                meta: SeqRef {
                    ptr: metadata.device_ptr(stream).0,
                },
                row_base,
                row_capacity,
            };
            let x_view = view(&x, stream, [rows as u32, width as u32], [width as u64, 1])?;
            device.finish_upload()?;
            let execute = || op.fake_quant(stream, &mut TensorMut(x_view), Some(domain));
            let captured = if graph {
                Some(capture(stream, execute)?)
            } else {
                None
            };
            for valid in [1i32, 17, 20, 5] {
                stream.memcpy_htod(&values, &mut x)?;
                stream.memcpy_htod(&[3, valid, 3 + valid, 64, 1, 0, 0, 0], &mut metadata)?;
                if let Some(captured) = &captured {
                    captured.launch()?;
                } else {
                    execute()?;
                }
                stream.synchronize()?;
                let got = stream.clone_dtoh(&x)?;
                let mut bad = 0;
                for row in 0..rows {
                    let range = row * width..(row + 1) * width;
                    let active = row >= row_base as usize
                        && row < (row_base + row_capacity) as usize
                        && row < valid as usize;
                    if active {
                        let f = fake_quant_stored_reference(&values[range.clone()], stored)?;
                        ensure!(
                            got[range.clone()]
                                .iter()
                                .all(|&v| widen_half(v, stored).is_finite()),
                            "nonfinite active quantization output"
                        );
                        live_controls += usize::from(
                            got[range.clone()]
                                .iter()
                                .zip(&values[range.clone()])
                                .any(|(a, b)| a.to_bits() != b.to_bits()),
                        );
                        if stored {
                            let row_f32: Vec<f32> = values[range.clone()]
                                .iter()
                                .map(|&v| widen_half(v, true))
                                .collect();
                            let bf16_wrong = fake_quant_reference_f32(&row_f32)?.2;
                            ensure!(
                                got[range.clone()]
                                    .iter()
                                    .zip(&bf16_wrong)
                                    .any(|(a, b)| a.to_bits() != b.to_bits()),
                                "live-row sm75 FP16 control escaped at row={row}"
                            );
                        }
                        bad += got[range]
                            .iter()
                            .zip(&f)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                    } else {
                        bad += got[range.clone()]
                            .iter()
                            .zip(&values[range])
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                    }
                }
                println!(
                    "E4M3_LIVE_ROWS stored_input=[{rows},{width}] row_base={row_base} row_capacity={row_capacity} valid={valid} graph={graph} bit_mismatches={bad} {}",
                    if bad == 0 { "PASS" } else { "DEFECT" }
                );
                defects += usize::from(bad != 0);
                cases += 1;
            }
        }
    }
    ensure!(
        live_controls > 0,
        "live-row kernel-activity control escaped: no active row changed"
    );
    println!("E4M3_LIVE_ROWS_SUMMARY cases={cases} defects={defects}");
    ensure!(defects == 0, "live-row quantization DEFECT cases={defects}");
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn moe_ffn_binding_uses_native_router_and_shared_layouts() -> Result<()> {
    let spec = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let shapes = [
        (glm5_next::GLM_MLP_GATE, [256, 2048]),
        ("mlp.shared_expert.gate_proj.weight", [512, 2048]),
        ("mlp.shared_expert.up_proj.weight", [512, 2048]),
        ("mlp.shared_expert.down_proj.weight", [2048, 512]),
        ("mlp.shared_expert_gate.weight", [1, 2048]),
    ];
    for wrong in std::iter::once(None).chain((0..shapes.len()).map(Some)) {
        let mut linear = LayerLinearPlan {
            projections: std::collections::BTreeMap::new(),
            materialize: Vec::new(),
        };
        let mut ptr = 0x1000u64;
        for (index, (role, mut shape)) in shapes.iter().copied().enumerate() {
            if wrong == Some(index) {
                shape[1] /= 2;
            }
            let bytes = u64::from(shape[0]) * u64::from(shape[1]) * 2;
            let weight = unsafe { Tensor::new(ptr, shape, [u64::from(shape[1]), 1], bytes)? };
            linear.projections.insert(
                role.into(),
                BoundProjection {
                    resident: LinearWeightRef::Bf16(weight),
                    prefill: Some(weight),
                    native: Default::default(),
                    invariant_rows: 0,
                    family_rows: 0,
                },
            );
            ptr += bytes;
        }
        let bound = BoundFfn::bind(&spec, &mut linear);
        if let Some(index) = wrong {
            ensure!(
                bound.is_err(),
                "accepted wrong FFN layout: projection={index}"
            );
        } else {
            let BoundFfn::Moe {
                router,
                ref shared,
                shared_gate,
                ..
            } = bound?
            else {
                anyhow::bail!("MoE layer selected the dense FFN plan");
            };
            let shared_gate = shared_gate.context("test FFN plan has no shared-expert gate")?;
            assert_eq!(router.shape, [256, 2048]);
            assert_eq!(
                shared.map(|weight| weight.shape),
                [[512, 2048], [512, 2048], [2048, 512]]
            );
            assert_eq!(shared_gate.shape, [2048]);
            assert_eq!(shared[0].ptr, router.ptr + router.span_bytes);
            assert_eq!(shared[1].ptr, shared[0].ptr + shared[0].span_bytes);
            assert_eq!(shared[2].ptr, shared[1].ptr + shared[1].span_bytes);
            assert_eq!(shared_gate.ptr, shared[2].ptr + shared[2].span_bytes);
            assert!(linear.projections.is_empty());
            assert!(linear.materialize.is_empty());
        }
    }
    Ok(())
}

#[test]
#[ignore = "GPU window required"]
#[cfg(feature = "cuda")]
fn mixer_geometry_linear_gpu() -> Result<()> {
    use crate::backend::gpu::testing::capture;
    use crate::backend::gpu::testing::view;
    crate::test_support::gpu_window("GPU window required")?;
    let root = std::env::temp_dir().join(format!("ff-mixer-linear-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let result = (|| -> Result<()> {
        let device = Device::new(0)?;
        let stream = &device.stream;
        invariant_linears(&device, &root)?;
        let ops = Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            &root,
            Rc::new(Closure::new(false, "native BF16 mixer gate".into())),
        )?;
        let mut defects = 0;
        let mut cases = 0;
        for (n, k) in [(8192u32, 2048u32), (32, 2048), (129, 257)] {
            let role = "linear_attn.in_proj_qkv.weight";
            let name = format!("model.language_model.layers.0.{role}");
            let values: Vec<_> = (0..n as usize * k as usize)
                .map(|i| {
                    bf16::from_f32(
                        (((i / k as usize) * 37 + i % k as usize * 11) % 53) as f32 / 32.0
                            - 26.0 / 32.0,
                    )
                })
                .collect();
            let weight = stream.clone_htod(&values)?;
            let bytes = values.len() * 2;
            let manifest = TensorManifest {
                entries: [(
                    name.clone(),
                    TensorEntry {
                        dtype: safetensors::Dtype::BF16,
                        shape: vec![n as usize, k as usize],
                        shard: "synthetic.safetensors".into(),
                        bytes,
                        load: true,
                        data_start: 0,
                        data_offsets: [0, bytes as u64],
                        scope: TensorScope::Text,
                        layer: Some(0),
                        role: role.into(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                )]
                .into(),
                resident_bytes: bytes,
            };
            let catalog = WeightCatalog {
                #[cfg(feature = "cuda")]
                dense: None,
                linear_format: crate::model_spec::LinearFormat::Bf16,
                tensors: [(name.clone(), StoredTensor::Bf16(weight))].into(),
                manifest,
                bytes,
                upload_content_sha256: None,
                upload_hashed_bytes: None,
                load_wall_ms: 0.0,
                classic: None,
            };
            let dequant = crate::plan::linear::LayerDequantPlan::from_manifest(
                &catalog.manifest,
                0,
                crate::model_spec::LinearFormat::Bf16,
            )?;
            ensure!(
                dequant.bytes == 0 && dequant.slots.is_empty(),
                "native BF16 fixture allocated materialization storage"
            );
            let plan = LayerLinearPlan::bind(&dequant, &catalog, None, stream)?;
            for m in [1u32, 5, 4096] {
                plan.prepare(&blas, m)?;
                let mut inputs = vec![bf16::ZERO; m as usize * k as usize];
                for row in 0..m as usize {
                    inputs[row * k as usize + (row * 17 + 13) % k as usize] = bf16::ONE;
                }
                let input_store = stream.clone_htod(&inputs)?;
                let output = stream.alloc_zeros::<bf16>(m as usize * n as usize)?;
                let input = view(&input_store, stream, [m, k], [u64::from(k), 1])?;
                let target = view(&output, stream, [m, n], [u64::from(n), 1])?;
                device.finish_upload()?;
                for (phase, graph) in [
                    (ExecutionPhase::Prefill, false),
                    (ExecutionPhase::Prefill, true),
                ]
                .into_iter()
                .chain((m == 1).then_some((ExecutionPhase::Decode, false)))
                {
                    let execute = || plan.run(&blas, role, phase, input, &mut TensorMut(target));
                    if graph {
                        capture(stream, execute)?.launch()?;
                    } else {
                        execute()?;
                    }
                    stream.synchronize()?;
                    let got = stream.clone_dtoh(&output)?;
                    ensure!(
                        got.iter().all(|v| v.is_finite()),
                        "nonfinite native BF16 linear output"
                    );
                    let mismatches = got
                        .iter()
                        .enumerate()
                        .filter(|(i, v)| {
                            let row = *i / n as usize;
                            let column = (row * 17 + 13) % k as usize;
                            v.to_bits() != values[(*i % n as usize) * k as usize + column].to_bits()
                        })
                        .count();
                    defects += usize::from(mismatches != 0);
                    cases += 1;
                }
            }
        }
        println!("BF16_LINEAR_SUMMARY cases={cases} defects={defects}");
        ensure!(defects == 0, "BF16_LINEAR DEFECT cases={defects}");
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}

#[test]
fn fuse_pair_requires_manifest_and_device_contiguity() -> Result<()> {
    use crate::format::checkpoint::TensorEntry;
    use crate::format::checkpoint::TensorManifest;
    use crate::format::checkpoint::TensorScope;
    use crate::model_spec::LinearFormat;
    use crate::plan::linear::LayerDequantPlan;
    use safetensors::Dtype;
    let prefix = "model.language_model.layers.5.";
    let q_bytes = 4096 * 2560 * 2;
    let v_bytes = 1024 * 2560 * 2;
    let manifest = TensorManifest {
        entries: [
            (
                format!("{prefix}self_attn.q_proj.weight"),
                TensorEntry {
                    dtype: Dtype::BF16,
                    shape: vec![4096, 2560],
                    shard: "model.safetensors".into(),
                    bytes: q_bytes,
                    load: true,
                    data_start: 512,
                    data_offsets: [0, q_bytes as u64],
                    scope: TensorScope::Text,
                    layer: Some(5),
                    role: glm5_next::GLM_ATTN_Q_PROJ.into(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            ),
            (
                format!("{prefix}self_attn.v_proj.weight"),
                TensorEntry {
                    dtype: Dtype::BF16,
                    shape: vec![1024, 2560],
                    shard: "model.safetensors".into(),
                    bytes: v_bytes,
                    load: true,
                    data_start: 512,
                    data_offsets: [q_bytes as u64, (q_bytes + v_bytes) as u64],
                    scope: TensorScope::Text,
                    layer: Some(5),
                    role: glm5_next::GLM_ATTN_V_PROJ.into(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            ),
        ]
        .into(),
        resident_bytes: q_bytes + v_bytes,
    };
    let dequant = LayerDequantPlan::from_manifest(&manifest, 5, LinearFormat::Bf16)?;
    let make_plan = |v_ptr: u64| -> Result<LayerLinearPlan> {
        let tq = unsafe { Tensor::new(0x10_0000, [4096, 2560], [2560, 1], q_bytes as u64)? };
        let tv = unsafe { Tensor::new(v_ptr, [1024, 2560], [2560, 1], v_bytes as u64)? };
        Ok(LayerLinearPlan {
            projections: [
                (
                    glm5_next::GLM_ATTN_Q_PROJ.to_owned(),
                    BoundProjection {
                        resident: LinearWeightRef::Bf16(tq),
                        #[cfg(feature = "cuda")]
                        prefill: Some(tq),
                        native: Default::default(),
                        #[cfg(feature = "rocm")]
                        calls: Default::default(),
                        invariant_rows: 0,
                        #[cfg(feature = "cuda")]
                        family_rows: 0,
                    },
                ),
                (
                    glm5_next::GLM_ATTN_V_PROJ.to_owned(),
                    BoundProjection {
                        resident: LinearWeightRef::Bf16(tv),
                        #[cfg(feature = "cuda")]
                        prefill: Some(tv),
                        native: Default::default(),
                        #[cfg(feature = "rocm")]
                        calls: Default::default(),
                        invariant_rows: 0,
                        #[cfg(feature = "cuda")]
                        family_rows: 0,
                    },
                ),
            ]
            .into(),
            #[cfg(feature = "cuda")]
            materialize: Vec::new(),
        })
    };
    let mut contiguous = make_plan(0x10_0000 + q_bytes as u64)?;
    contiguous.fuse_pair(
        &dequant,
        &manifest,
        glm5_next::GLM_ATTN_Q_PROJ,
        glm5_next::GLM_ATTN_V_PROJ,
        glm5_next::GLM_ATTN_QV_PROJ,
    )?;
    assert!(
        !contiguous
            .projections
            .contains_key(glm5_next::GLM_ATTN_Q_PROJ)
    );
    assert!(
        !contiguous
            .projections
            .contains_key(glm5_next::GLM_ATTN_V_PROJ)
    );
    let LinearWeightRef::Bf16(fused) = contiguous.projections[glm5_next::GLM_ATTN_QV_PROJ].resident
    else {
        panic!("expected BF16 fused projection");
    };
    assert_eq!(fused.ptr, 0x10_0000);
    assert_eq!(fused.shape, [5120, 2560]);
    assert_eq!(fused.span_bytes, (q_bytes + v_bytes) as u64);

    let mut disjoint = make_plan(0x10_0000 + q_bytes as u64 + 4096)?;
    let err = disjoint
        .fuse_pair(
            &dequant,
            &manifest,
            glm5_next::GLM_ATTN_Q_PROJ,
            glm5_next::GLM_ATTN_V_PROJ,
            glm5_next::GLM_ATTN_QV_PROJ,
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("layer 5")
            && err.contains("model.language_model.layers.5.self_attn.q_proj.weight")
            && err.contains("model.language_model.layers.5.self_attn.v_proj.weight"),
        "{err}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn q4_0_synthetic_blocks(count: usize) -> Vec<u8> {
    const SCALES: [u16; 8] = [
        0x3c00, 0x4000, 0x3800, 0x3eaa, 0x3d55, 0x42f6, 0x392a, 0x459c,
    ];
    (0..count * 18)
        .map(|i| {
            let block = i / 18;
            let byte = i % 18;
            let salt = ((block as u32).wrapping_mul(0x9E37_79B1) >> 27) as u8;
            if byte < 2 {
                (SCALES[usize::from(salt & 7)] >> (8 * byte)) as u8
            } else {
                let k = (byte - 2) as u8;
                let low = salt.wrapping_add(k.wrapping_mul(3)) & 0x0f;
                let high = salt.wrapping_add(k.wrapping_mul(11)).wrapping_add(3) & 0x0f;
                low | (high << 4)
            }
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn q4_0_flat_f32(blocks: &[u8], high_nibble_first: bool) -> Vec<f32> {
    blocks
        .as_chunks::<18>()
        .0
        .iter()
        .flat_map(|block| q4_0_block_f32(block, high_nibble_first))
        .collect()
}

#[cfg(feature = "cuda")]
fn q4_0_swap_halves_f32(blocks: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let per_row = cols / 32;
    let half = rows / 2;
    let mut out = vec![0.0f32; rows * cols];
    for source in 0..rows {
        let dest = if source < half {
            source + half
        } else {
            source - half
        };
        for column in 0..per_row {
            let start = (source * per_row + column) * 18;
            out[dest * cols + column * 32..dest * cols + column * 32 + 32]
                .copy_from_slice(&q4_0_block_f32(&blocks[start..start + 18], false));
        }
    }
    out
}

#[cfg(feature = "cuda")]
fn q4_0_f16_bits() -> Vec<u16> {
    (0..31u16)
        .flat_map(|exponent| {
            [0u16, 1, 0x40, 0x41, 0x7f, 0x80, 0xc0, 0x3ff]
                .into_iter()
                .map(move |mantissa| (exponent << 10) | mantissa)
        })
        .chain([0x0000, 0x8000, 0x7c00, 0xfc00, 0x0001, 0x03ff, 0x7bff])
        .collect()
}

/// The first `blocks` Q4_0 blocks of a real target tensor, read from the published file.
#[cfg(feature = "cuda")]
fn real_q4_0_blocks(
    file: &crate::format::gguf::GgufFile,
    tensor: &str,
    blocks: usize,
) -> Result<Vec<u8>> {
    let t = file
        .tensor(tensor)
        .with_context(|| format!("GGUF has no tensor {tensor}"))?;
    ensure!(
        t.ggml_type == crate::format::gguf::GgmlType::Q4_0,
        "{tensor} is {:?}, not Q4_0",
        t.ggml_type
    );
    let bytes = blocks * 18;
    ensure!(
        t.nbytes >= bytes,
        "{tensor} has {} bytes, need {bytes}",
        t.nbytes
    );
    let start = file.data_start() as usize + t.offset as usize;
    Ok(file.data()[start..start + bytes].to_vec())
}

#[cfg(feature = "cuda")]
fn q4_0_guarded_output<T: crate::backend::gpu::DeviceRepr + Copy + Eq>(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    source: &crate::backend::gpu::CudaView<'_, u8>,
    dims: &[i64],
    expected: &[T],
    canary: T,
    prefix: usize,
) -> Result<()> {
    let end = prefix + expected.len();
    let mut output = stream.clone_htod(&vec![canary; end + 8])?;
    {
        let mut view = output.slice_mut(prefix..end);
        let mut args = stream.launch_builder(kernel);
        args.arg(source).arg(&mut view);
        for dim in dims {
            args.arg(dim);
        }
        unsafe {
            args.launch(crate::backend::gpu::ops::common::flat(expected.len() / 32))?;
        }
    }
    let actual = stream.clone_dtoh(&output)?;
    ensure!(
        actual[..prefix]
            .iter()
            .chain(&actual[end..])
            .all(|&v| v == canary),
        "dequant wrote past its destination"
    );
    if let Some(i) = actual[prefix..end]
        .iter()
        .zip(expected)
        .position(|(a, b)| a != b)
    {
        anyhow::bail!("dequant bit mismatch at element {i}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window required; FF_H3_GGUF, FF_H3_GGUF_GOLDEN; Q4_0 dequant kernels vs CPU golden"]
fn q4_0_dequant_kernels_match_cpu_golden() -> Result<()> {
    let device = Device::new(0)?;
    if device.info.arch.fp16_stored_half() {
        return q4_0_fp16_kernel_golden(&device);
    }
    let stream = &device.stream;
    let module = crate::backend::gpu::cubin::module(&device.ctx, "q4_0_linear")?;
    let launch = |count: i64| crate::backend::gpu::ops::common::flat(count as usize);
    let dequant_bf16 = module.load_function("q4_0_dequant_bf16")?;
    let dequant_f32 = module.load_function("q4_0_dequant_f32")?;
    let swap = module.load_function("q4_0_dequant_swap_halves_bf16")?;
    let tail_shapes = [1usize, 2, 3, 7, 16, 257].into_iter().map(|count| {
        let rows = if count.is_multiple_of(2) { 2 } else { 1 };
        (rows, count * 32 / rows)
    });
    for (rows, cols) in tail_shapes.chain([(8, 128), (2, 5376), (2, 14336)]) {
        let count = rows * cols / 32;
        let blocks = q4_0_synthetic_blocks(count);
        let flat = q4_0_flat_f32(&blocks, false);
        let rounded = |v: f32| bf16::from_f32(v).to_bits();
        let bf16_words: Vec<_> = flat.iter().copied().map(rounded).collect();
        let f32_words: Vec<_> = flat.into_iter().map(f32::to_bits).collect();
        let swap_words = rows.is_multiple_of(2).then(|| {
            q4_0_swap_halves_f32(&blocks, rows, cols)
                .into_iter()
                .map(rounded)
                .collect::<Vec<_>>()
        });
        for (displacement, prefix) in [(0, 4), (1, 5), (18, 4)] {
            let mut input = vec![0xd3; displacement];
            input.extend_from_slice(&blocks);
            let source = stream.clone_htod(&input)?;
            let view = source.slice(displacement..);
            let dims = [count as i64];
            let context =
                || format!("rows={rows} cols={cols} src_byte={displacement} dst_word={prefix}");
            q4_0_guarded_output(
                stream,
                &dequant_bf16,
                &view,
                &dims,
                &bf16_words,
                0x7fc1,
                prefix,
            )
            .with_context(|| format!("BF16 {}", context()))?;
            q4_0_guarded_output(
                stream,
                &dequant_f32,
                &view,
                &dims,
                &f32_words,
                0x7fc00001,
                prefix,
            )
            .with_context(|| format!("F32 {}", context()))?;
            if let Some(expected) = &swap_words {
                q4_0_guarded_output(
                    stream,
                    &swap,
                    &view,
                    &[rows as i64, cols as i64],
                    expected,
                    0x7fc1,
                    prefix,
                )
                .with_context(|| format!("half swap {}", context()))?;
            }
        }
    }
    println!(
        "H3_GGUF_Q4_0_BOUNDS blocks=1..257 widths=5376,14336 alignments=5 bit_mismatches=0 guard_changes=0"
    );

    let f16_bits = q4_0_f16_bits();
    let f16_device = stream.clone_htod(&f16_bits)?;
    let cast_function = module.load_function("f16_to_bf16")?;
    let mut cast = stream.alloc_zeros::<bf16>(f16_bits.len())?;
    let count = f16_bits.len() as i64;
    unsafe {
        stream
            .launch_builder(&cast_function)
            .arg(&f16_device)
            .arg(&mut cast)
            .arg(&count)
            .launch(launch(count))?;
    }
    let actual = stream.clone_dtoh(&cast)?;
    let expected: Vec<bf16> = f16_bits
        .iter()
        .map(|&bits| bf16::from_f32(half::f16::from_bits(bits).to_f32()))
        .collect();
    ensure!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "f16_to_bf16 bit mismatch"
    );

    let gguf_path = std::env::var_os("FF_H3_GGUF")
        .map(std::path::PathBuf::from)
        .context("FF_H3_GGUF missing")?;
    let golden_path = std::env::var_os("FF_H3_GGUF_GOLDEN")
        .map(std::path::PathBuf::from)
        .context("FF_H3_GGUF_GOLDEN missing")?;
    let file = crate::format::gguf::GgufFile::open(&gguf_path)?;
    let qkv = file
        .tensor("blocks.0.attn.qkv_proj.weight")
        .context("GGUF has no blocks.0.attn.qkv_proj.weight")?;
    let row_blocks = (qkv.dims[0] / 32) as usize;
    let real = real_q4_0_blocks(&file, "blocks.0.attn.qkv_proj.weight", row_blocks)?;
    let real_flat = q4_0_flat_f32(&real, false);
    let real_device = stream.clone_htod(&real)?;
    let real_count = (real.len() / 18) as i64;
    let mut real_bf16 = stream.alloc_zeros::<bf16>(real_flat.len())?;
    unsafe {
        stream
            .launch_builder(&dequant_bf16)
            .arg(&real_device)
            .arg(&mut real_bf16)
            .arg(&real_count)
            .launch(launch(real_count))?;
    }
    let actual = stream.clone_dtoh(&real_bf16)?;
    let expected: Vec<bf16> = real_flat
        .iter()
        .map(|&value| bf16::from_f32(value))
        .collect();
    ensure!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "q4_0_dequant_bf16 bit mismatch on real target blocks"
    );
    let mut real_f32_out = stream.alloc_zeros::<f32>(real_flat.len())?;
    unsafe {
        stream
            .launch_builder(&dequant_f32)
            .arg(&real_device)
            .arg(&mut real_f32_out)
            .arg(&real_count)
            .launch(launch(real_count))?;
    }
    let actual_f32 = stream.clone_dtoh(&real_f32_out)?;
    ensure!(
        actual_f32
            .iter()
            .zip(&real_flat)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "q4_0_dequant_f32 bit mismatch on real target blocks"
    );
    let golden = std::fs::read(&golden_path)?;
    let (golden, rest) = golden.as_chunks::<4>();
    ensure!(
        rest.is_empty() && golden.len() == actual_f32.len(),
        "FF_H3_GGUF_GOLDEN holds {} values, the GPU produced {}",
        golden.len(),
        actual_f32.len()
    );
    ensure!(
        actual_f32
            .iter()
            .zip(golden)
            .all(|(a, b)| a.to_bits() == u32::from_le_bytes(*b)),
        "the real target blocks differ from the gguf-py golden"
    );
    let nibble_mutant: Vec<bf16> = q4_0_flat_f32(&real, true)
        .iter()
        .map(|&value| bf16::from_f32(value))
        .collect();
    ensure!(
        actual != nibble_mutant,
        "the nibble-order mutant escaped on real target blocks"
    );

    let fc1 = file
        .tensor("blocks.0.mlp.fc1.weight")
        .context("GGUF has no blocks.0.mlp.fc1.weight")?;
    let (rows, cols) = (fc1.dims[1] as i64, fc1.dims[0] as i64);
    let fc1_blocks = real_q4_0_blocks(
        &file,
        "blocks.0.mlp.fc1.weight",
        (rows * cols / 32) as usize,
    )?;
    let fc1_device = stream.clone_htod(&fc1_blocks)?;
    let swapped = q4_0_swap_halves_f32(&fc1_blocks, rows as usize, cols as usize);
    let mut fc1_out = stream.alloc_zeros::<bf16>(swapped.len())?;
    unsafe {
        stream
            .launch_builder(&swap)
            .arg(&fc1_device)
            .arg(&mut fc1_out)
            .arg(&rows)
            .arg(&cols)
            .launch(launch(rows * cols / 32))?;
    }
    let actual = stream.clone_dtoh(&fc1_out)?;
    let expected: Vec<bf16> = swapped.iter().map(|&value| bf16::from_f32(value)).collect();
    ensure!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "q4_0_dequant_swap_halves_bf16 bit mismatch on real target blocks"
    );
    let swap_mutant: Vec<bf16> = q4_0_flat_f32(&fc1_blocks, false)
        .iter()
        .map(|&value| bf16::from_f32(value))
        .collect();
    ensure!(
        actual != swap_mutant,
        "the half-swap mutant escaped on real target blocks"
    );
    println!(
        "H3_GGUF_Q4_0_REAL flat_blocks={} swap_blocks={} bit_mismatches=0 mutants=FAIL_AS_REQUIRED",
        real.len() / 18,
        fc1_blocks.len() / 18
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn q4_0_fp16_kernel_golden(device: &Device) -> Result<()> {
    let s = &device.stream;
    let module = crate::backend::gpu::cubin::module(&device.ctx, "q4_0_linear")?;
    let cast = module.load_function("f16_to_bf16")?;
    let half = module.load_function("q4_0_dequant_bf16")?;
    let wide = module.load_function("q4_0_dequant_f32")?;
    let swap = module.load_function("q4_0_dequant_swap_halves_bf16")?;
    let finite: Vec<u16> = (0..=u16::MAX).filter(|w| w & 0x7c00 != 0x7c00).collect();
    let words = s.clone_htod(&finite)?;
    let mut result = s.alloc_zeros::<u16>(finite.len())?;
    unsafe {
        s.launch_builder(&cast)
            .arg(&words)
            .arg(&mut result)
            .arg(&(finite.len() as i64))
            .launch(crate::backend::gpu::ops::common::flat(finite.len()))?;
    }
    ensure!(
        s.clone_dtoh(&result)? == finite && finite.len() == 63488,
        "FP16 identity"
    );
    let gguf = crate::format::gguf::GgufFile::open(
        std::env::var_os("FF_H3_GGUF")
            .context("FF_H3_GGUF")?
            .as_ref(),
    )?;
    let real = real_q4_0_blocks(&gguf, "blocks.0.attn.qkv_proj.weight", 5376 / 32)?;
    let golden =
        std::fs::read(std::env::var_os("FF_H3_GGUF_GOLDEN").context("FF_H3_GGUF_GOLDEN")?)?;
    let f32_words = q4_0_flat_f32(&real, false);
    ensure!(
        f32_words.iter().flat_map(|v| v.to_le_bytes()).eq(golden),
        "published QKV row reference"
    );
    let configs = [1usize, 2, 3, 7, 16, 257]
        .into_iter()
        .map(|b| (if b.is_multiple_of(2) { 2 } else { 1 }, b))
        .chain([
            (2, 2 * 5376 / 32),
            (2, 2 * 14336 / 32),
            (1, real.len() / 18),
        ]);
    for (rows, blocks) in configs {
        let raw = if rows == 1 && blocks == real.len() / 18 {
            real.clone()
        } else {
            q4_0_synthetic_blocks(blocks)
        };
        let cols = blocks * 32 / rows;
        let flat = q4_0_flat_f32(&raw, false);
        let round = |v| half::f16::from_f32(v).to_bits();
        let expected: Vec<_> = flat.iter().copied().map(round).collect();
        ensure!(
            q4_0_flat_f32(&raw, true)
                .into_iter()
                .map(round)
                .ne(expected.iter().copied()),
            "nibble-order control escaped"
        );
        for (offset, prefix) in [(0, 4), (1, 5), (18, 4)] {
            let mut padded = vec![0xc3u8; offset];
            padded.extend_from_slice(&raw);
            let packed = s.clone_htod(&padded)?;
            let src = packed.slice(offset..);
            let mut packed_half = s.clone_htod(&vec![0x7e01u16; prefix + flat.len() + 4])?;
            let mut packed_f32 = s.clone_htod(&vec![0x7fc00001u32; prefix + flat.len() + 4])?;
            let n = blocks as i64;
            let cfg = crate::backend::gpu::ops::common::flat(blocks);
            {
                let mut h = packed_half.slice_mut(prefix..prefix + flat.len());
                let mut f = packed_f32.slice_mut(prefix..prefix + flat.len());
                unsafe {
                    s.launch_builder(&half)
                        .arg(&src)
                        .arg(&mut h)
                        .arg(&n)
                        .launch(cfg)?;
                    s.launch_builder(&wide)
                        .arg(&src)
                        .arg(&mut f)
                        .arg(&n)
                        .launch(cfg)?;
                }
            }
            let h = s.clone_dtoh(&packed_half)?;
            let f = s.clone_dtoh(&packed_f32)?;
            let end = prefix + flat.len();
            ensure!(
                h[prefix..end] == expected
                    && f[prefix..end]
                        .iter()
                        .copied()
                        .eq(flat.iter().map(|v| v.to_bits())),
                "Q4_0 output at {blocks} blocks"
            );
            ensure!(
                h[..prefix].iter().chain(&h[end..]).all(|w| *w == 0x7e01)
                    && f[..prefix]
                        .iter()
                        .chain(&f[end..])
                        .all(|w| *w == 0x7fc00001),
                "Q4_0 overwrite"
            );
            if rows == 2 {
                let mut h = packed_half.slice_mut(prefix..end);
                unsafe {
                    s.launch_builder(&swap)
                        .arg(&src)
                        .arg(&mut h)
                        .arg(&(rows as i64))
                        .arg(&(cols as i64))
                        .launch(cfg)?;
                }
                let h = s.clone_dtoh(&packed_half)?;
                let control = q4_0_swap_halves_f32(&raw, rows, cols);
                ensure!(
                    h[prefix..end]
                        .iter()
                        .copied()
                        .eq(control.into_iter().map(round)),
                    "Q4_0 swapped FP16"
                );
                ensure!(
                    h[..prefix].iter().chain(&h[end..]).all(|w| *w == 0x7e01),
                    "Q4_0 swap overwrite"
                );
            }
        }
    }
    println!(
        "GGUF_FP16_WORDS_PASS finite=63488 block_counts=257 widths=5376,14336 word_diffs=0 guard_diffs=0 nibble_control=detected"
    );
    Ok(())
}

#[test]
#[ignore = "GPU window required"]
#[cfg(feature = "cuda")]
fn nvfp4_dequant_gemv_skinny_lt_and_controls_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::testing::capture;
    use crate::numerics::fp8::nvfp4_effective_weight;
    use crate::numerics::fp8::nvfp4_linear_reference;
    use std::io::Write;

    crate::test_support::gpu_window("GPU window required")?;
    let root = std::env::temp_dir().join(format!("ff-nvfp4-gate-a-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;

    let result = (|| -> Result<()> {
        let mut paired_words = std::env::var_os("FF_NVFP4_GATE_BF16_OUT")
            .map(std::fs::File::create_new)
            .transpose()?;
        let mut record_words = |values: &[bf16]| -> Result<()> {
            if let Some(file) = paired_words.as_mut() {
                file.write_all(&(values.len() as u64).to_le_bytes())?;
                let bytes: Vec<u8> = values
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect();
                file.write_all(&bytes)?;
            }
            Ok(())
        };
        let device = Device::new(0)?;
        let stream = &device.stream;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            &device,
            &ops,
            &root,
            Rc::new(Closure::new(false, "nvfp4 linear gate A".into())),
        )?;
        blas.enable_nvfp4(&device)?;
        blas.bind_invariant(&device.ctx, crate::plan::linear::MAX_SKINNY_ROWS)?;
        device.finish_upload()?;
        if device.info.arch.fp16_stored_half() {
            return super::tests::nvfp4_f16::projection(&blas);
        }
        let m_max = blas.nvfp4_ops()?.plan.m_max;
        ensure!(
            m_max > crate::plan::linear::MAX_SKINNY_ROWS
                && *blas.direct_quant_rows().end() + 1 == m_max,
            "invalid NVFP4 m_max={m_max}"
        );
        let dequant_host =
            |codes: &[u8], scales: &[u8], n: usize, k: usize, ws2: f32| -> Vec<bf16> {
                (0..n)
                    .flat_map(|r| {
                        let rc = &codes[r * (k / 2)..(r + 1) * (k / 2)];
                        let rs = &scales[r * (k / 16)..(r + 1) * (k / 16)];
                        (0..k).map(move |c| {
                            let b = rc[c / 2];
                            let nib = if c.is_multiple_of(2) {
                                b & 0x0f
                            } else {
                                b >> 4
                            };
                            nvfp4_effective_weight(nib, rs[c / 16], ws2)
                        })
                    })
                    .collect()
            };
        let nvfp4_weight = |c: &CudaSlice<u8>,
                            s: &CudaSlice<u8>,
                            g: &CudaSlice<f32>,
                            n: usize,
                            k: usize|
         -> Result<LinearWeightRef> {
            Ok(LinearWeightRef::NvFp4 {
                codes: view(
                    c,
                    stream,
                    0,
                    [n as u32, (k / 2) as u32],
                    [(k / 2) as u64, 1],
                )?,
                scale: view(
                    s,
                    stream,
                    0,
                    [n as u32, (k / 16) as u32],
                    [(k / 16) as u64, 1],
                )?,
                global_scale: view(g, stream, 0, [1], [1])?,
            })
        };

        let mut defects = 0usize;
        for (n, k) in [(67usize, 48usize), (1024, 5120)] {
            let codes_host: Vec<u8> = (0..n * (k / 2))
                .map(|i| {
                    let lo = ((i * 37 + (i / (k / 2)) * 71) % 16) as u8;
                    let hi = ((i * 97 + (i / (k / 2)) * 131 + 5) % 16) as u8;
                    lo | (hi << 4)
                })
                .collect();
            let scales_host: Vec<u8> = (0..n * (k / 16))
                .map(|i| {
                    let exp = 5u8 + ((i * 29 + 3) % 4) as u8;
                    let mant = ((i * 53 + 1) % 8) as u8;
                    let sign = if (i * 17).is_multiple_of(11) {
                        0x80u8
                    } else {
                        0u8
                    };
                    sign | (exp << 3) | mant
                })
                .collect();
            let codes_dev = stream.clone_htod(&codes_host)?;
            let scales_dev = stream.clone_htod(&scales_host)?;
            let ws2_dev = stream.clone_htod(&[0.003_906_25f32])?;
            let weight = nvfp4_weight(&codes_dev, &scales_dev, &ws2_dev, n, k)?;
            defects += invariant_rows(&device, &blas, &ops, weight, (n, k))?;
        }
        ensure!(defects == 0, "nvfp4 invariant_rows defects={defects}");

        let (n, k, rows) = (256usize, 5120usize, 32usize);
        let codes_host: Vec<u8> = (0..n * (k / 2))
            .map(|i| (((i * 41 + 3) % 16) as u8) | ((((i * 83 + 9) % 16) as u8) << 4))
            .collect();
        let scales_host: Vec<u8> = (0..n * (k / 16))
            .map(|i| {
                let exp = 5u8 + ((i * 31) % 3) as u8;
                let mant = ((i * 19 + 2) % 8) as u8;
                let sign = if (i * 23).is_multiple_of(7) {
                    0x80u8
                } else {
                    0u8
                };
                sign | (exp << 3) | mant
            })
            .collect();
        let ws2 = 0.002_929_687_5f32;
        let weight_host = dequant_host(&codes_host, &scales_host, n, k, ws2);
        let x_host: Vec<bf16> = (0..rows * k)
            .map(|i| bf16::from_f32((((i * 43 + (i / k) * 67) % 251) as f32 - 125.0) / 128.0))
            .collect();
        let ref_m32 = nvfp4_linear_reference(&weight_host, &x_host, k)?;

        let name = "model.language_model.layers.0.mlp.gate_proj.weight".to_owned();
        let scale_name = "model.language_model.layers.0.mlp.gate_proj.weight_scale".to_owned();
        let ws2_name = "model.language_model.layers.0.mlp.gate_proj.weight_scale_2".to_owned();
        let in_scale_name = "model.language_model.layers.0.mlp.gate_proj.input_scale".to_owned();
        let mk_entry = |dtype, shape: Vec<usize>, bytes, role: &str, sname| TensorEntry {
            dtype,
            shape,
            shard: "model.safetensors".into(),
            bytes,
            load: true,
            data_start: 1024,
            data_offsets: [0, bytes as u64],
            scope: TensorScope::Text,
            layer: Some(0),
            role: role.into(),
            scale_name: sname,
            quant: None,
            swap_halves: false,
        };
        let total_bytes = codes_host.len() + scales_host.len() + 8;
        let small_manifest = TensorManifest {
            entries: [
                (
                    name.clone(),
                    mk_entry(
                        safetensors::Dtype::U8,
                        vec![n, k / 2],
                        codes_host.len(),
                        glm5_next::GLM_MLP_GATE_PROJ,
                        Some(scale_name.clone()),
                    ),
                ),
                (
                    scale_name.clone(),
                    mk_entry(
                        safetensors::Dtype::F8_E4M3,
                        vec![n, k / 16],
                        scales_host.len(),
                        "mlp.gate_proj.weight_scale",
                        None,
                    ),
                ),
                (
                    ws2_name.clone(),
                    mk_entry(
                        safetensors::Dtype::F32,
                        vec![],
                        4,
                        "mlp.gate_proj.weight_scale_2",
                        None,
                    ),
                ),
                (
                    in_scale_name.clone(),
                    mk_entry(
                        safetensors::Dtype::F32,
                        vec![],
                        4,
                        "mlp.gate_proj.input_scale",
                        None,
                    ),
                ),
            ]
            .into(),
            resident_bytes: total_bytes,
        };
        let dequant_plan = crate::plan::linear::LayerDequantPlan::from_manifest(
            &small_manifest,
            0,
            crate::model_spec::LinearFormat::NvFp4,
        )?;
        let catalog = WeightCatalog {
            #[cfg(feature = "cuda")]
            dense: None,
            linear_format: crate::model_spec::LinearFormat::NvFp4,
            tensors: [
                (name, StoredTensor::Bytes(stream.clone_htod(&codes_host)?)),
                (
                    scale_name,
                    StoredTensor::Bytes(stream.clone_htod(&scales_host)?),
                ),
                (
                    ws2_name,
                    StoredTensor::Bytes(stream.clone_htod(&ws2.to_le_bytes())?),
                ),
                (
                    in_scale_name,
                    StoredTensor::Bytes(stream.clone_htod(&1.0f32.to_le_bytes())?),
                ),
            ]
            .into(),
            manifest: small_manifest,
            bytes: total_bytes,
            upload_content_sha256: None,
            upload_hashed_bytes: None,
            load_wall_ms: 0.0,
            classic: None,
        };
        let arena = stream.alloc_zeros::<u8>(dequant_plan.bytes as usize)?;
        let scratch = Scratch {
            ptr: arena.device_ptr(stream).0,
            bytes: arena.len() as u64,
        };
        let mut layer = LayerLinearPlan::bind(&dequant_plan, &catalog, Some(&scratch), stream)?;
        layer.prepare(&blas, rows as u32)?;
        let x_dev = stream.clone_htod(&x_host)?;
        let y_dev = stream.alloc_zeros::<bf16>(rows * n)?;
        for &m in &[1usize, 8, 12, 32] {
            if m >= m_max {
                layer.materialize(&blas, stream)?;
            }
            let mut y_view = TensorMut(view(
                &y_dev,
                stream,
                0,
                [m as u32, n as u32],
                [n as u64, 1],
            )?);
            layer.run(
                &blas,
                glm5_next::GLM_MLP_GATE_PROJ,
                if m == 1 {
                    ExecutionPhase::Decode
                } else {
                    ExecutionPhase::Prefill
                },
                view(&x_dev, stream, 0, [m as u32, k as u32], [k as u64, 1])?,
                &mut y_view,
            )?;
            let got = stream.clone_dtoh(&y_dev)?;
            let total = m * n;
            let bit_mismatches = crate::numerics::verify::bit_mismatches(
                "nvfp4.skinny",
                &got[..total],
                &ref_m32[..total],
            )?;
            let (max_abs, rmse) = crate::numerics::verify::max_abs_rmse(
                "nvfp4.skinny",
                &got[..total],
                &ref_m32[..total],
            )?;
            if m <= crate::plan::linear::MAX_SKINNY_ROWS {
                ensure!(
                    bit_mismatches == 0,
                    "nvfp4 M={m} direct kernel bit_mismatches={bit_mismatches}/{total}"
                );
            } else {
                ensure!(
                    max_abs <= 0.03125 && rmse <= 0.004,
                    "nvfp4 M={m} numerical bound exceeded: max_abs={max_abs} rmse={rmse}"
                );
            }
        }

        let codes_dev = stream.clone_htod(&codes_host)?;
        let swapped_dev = stream.clone_htod(
            &codes_host
                .iter()
                .map(|&b| b.rotate_left(4))
                .collect::<Vec<_>>(),
        )?;
        let scales_dev = stream.clone_htod(&scales_host)?;
        let ws2_dev = stream.clone_htod(&[ws2])?;
        let bad_ws2_dev = stream.clone_htod(&[ws2 * 1.25])?;
        for (label, c_dev, g_dev) in [
            ("nibble-swap", &swapped_dev, &ws2_dev),
            ("ws2-perturb", &codes_dev, &bad_ws2_dev),
        ] {
            let mut bad_y = TensorMut(view(&y_dev, stream, 0, [1, n as u32], [n as u64, 1])?);
            blas.linear_typed_bound(
                ExecutionPhase::Decode,
                nvfp4_weight(c_dev, &scales_dev, g_dev, n, k)?,
                view(&x_dev, stream, 0, [1, k as u32], [k as u64, 1])?,
                &mut bad_y,
                crate::plan::linear::MAX_SKINNY_ROWS,
            )?;
            let bad_got = stream.clone_dtoh(&y_dev)?;
            let mismatches = (0..n)
                .filter(|&i| bad_got[i].to_bits() != ref_m32[i].to_bits())
                .count();
            ensure!(
                mismatches >= 240,
                "{label} control escaped: {mismatches}/{n}"
            );
        }

        let parallel_ref = |w_host: &[bf16],
                            x_all: &[bf16],
                            rows_total: usize,
                            width: usize|
         -> Result<Vec<bf16>> {
            let out_cols = w_host.len() / width;
            let workers = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(4)
                .min(16)
                .min(rows_total.max(1));
            let chunk_rows = rows_total.div_ceil(workers);
            let mut out = vec![bf16::ZERO; rows_total * out_cols];
            std::thread::scope(|s| -> Result<()> {
                let mut handles = Vec::new();
                for (x_chunk, out_chunk) in x_all
                    .chunks(chunk_rows * width)
                    .zip(out.chunks_mut(chunk_rows * out_cols))
                {
                    handles.push(s.spawn(move || -> Result<()> {
                        let part = nvfp4_linear_reference(w_host, x_chunk, width)?;
                        out_chunk.copy_from_slice(&part);
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("nvfp4_linear_reference thread panicked"))??;
                }
                Ok(())
            })?;
            Ok(out)
        };
        let rounding_bf16 = |r: usize, c: usize, phase: usize| -> bf16 {
            let biased_exp = (121 + ((r * 31 + c * 23 + 7 + phase * 5) % 29) % 9) as u16;
            let frac = (((r * 83 + c * 59 + 19 + phase * 13) % 251) & 0x7f) as u16;
            let sign = if (r * 19 + c * 3 + 5 + phase * 17) % 199 < 99 {
                0x8000u16
            } else {
                0u16
            };
            bf16::from_bits(sign | (biased_exp << 7) | frac)
        };
        let score_and_bits = |cand: &[bf16], want: &[bf16]| -> Result<(usize, f64, f64)> {
            let bits = crate::numerics::verify::bit_mismatches("nvfp4", cand, want)?;
            let (max_abs, rmse) = crate::numerics::verify::max_abs_rmse("nvfp4", cand, want)?;
            Ok((bits, max_abs, rmse))
        };

        let canary = bf16::from_bits(0x7fc1);
        let mut mma_defects = 0usize;
        for (set_name, is_rounding) in [("exact", false), ("rounding", true)] {
            let mut set_lt_bits = 0usize;
            let mut set_fp64_bits = 0usize;
            for (n_s, k_s) in [(67usize, 48usize), (512, 17408), (127, 48), (129, 5120)] {
                let s_codes: Vec<u8> = (0..n_s * (k_s / 2))
                    .map(|i| {
                        let r = i / (k_s / 2);
                        let lo = ((i * 37 + r * 71 + 3) % 16) as u8;
                        let hi = ((i * 97 + r * 131 + 11) % 16) as u8;
                        lo | (hi << 4)
                    })
                    .collect();
                let s_scales: Vec<u8> = (0..n_s * (k_s / 16))
                    .map(|i| {
                        let r = i / (k_s / 16);
                        let g = i % (k_s / 16);
                        let (exp, sign) = if is_rounding {
                            (
                                2u8 + (((r * 13 + g * 7 + 1) % 19) % 9) as u8,
                                if (i * 17 + g) % 103 < 51 { 0x80u8 } else { 0u8 },
                            )
                        } else {
                            (
                                5u8 + ((r * 13 + g * 3 + 1) % 4) as u8,
                                if (i * 17 + g).is_multiple_of(11) {
                                    0x80u8
                                } else {
                                    0u8
                                },
                            )
                        };
                        let mant = ((r * 29 + g * 5 + 2) % 8) as u8;
                        sign | (exp << 3) | mant
                    })
                    .collect();
                let s_ws2 = if is_rounding {
                    1.0f32 / 2903.0
                } else {
                    0.003_906_25
                };
                let s_weight_host = dequant_host(&s_codes, &s_scales, n_s, k_s, s_ws2);
                let panel_boundary = (127..=129).contains(&n_s);
                let rows: &[usize] = if panel_boundary {
                    &[64, 65, 127, 128, 129]
                } else if (n_s, k_s) == (512, 17408) {
                    &[17, 64, 256, 3543]
                } else {
                    &[17, 64, 256]
                };
                let max_m = *rows.last().unwrap();
                let s_x_host: Vec<bf16> = (0..max_m * k_s)
                    .map(|i| {
                        let (r, c) = (i / k_s, i % k_s);
                        if is_rounding {
                            rounding_bf16(r, c, 0)
                        } else {
                            bf16::from_f32((((r * 67 + c * 43 + 19) % 251) as f32 - 125.0) / 128.0)
                        }
                    })
                    .collect();
                if is_rounding {
                    let (mut exp_mask, mut frac_seen) = (0u16, [0u64; 2]);
                    for &v in &s_x_host {
                        let b = v.to_bits();
                        let e = (b >> 7) & 0xff;
                        ensure!(
                            (121..=129).contains(&e),
                            "rounding set exponent {e} outside 2^-6..2^2"
                        );
                        exp_mask |= 1u16 << (e - 121);
                        let f = (b & 0x7f) as usize;
                        frac_seen[f >> 6] |= 1u64 << (f & 63);
                    }
                    ensure!(
                        exp_mask == 0x1ff && frac_seen == [u64::MAX, u64::MAX],
                        "rounding set incomplete BF16 coverage [{n_s},{k_s}]: exp_mask={exp_mask:#x}"
                    );
                }
                let s_ref_fp64 = parallel_ref(&s_weight_host, &s_x_host, max_m, k_s)?;
                let s_codes_dev = stream.clone_htod(&s_codes)?;
                let s_scales_dev = stream.clone_htod(&s_scales)?;
                let s_ws2_dev = stream.clone_htod(&[s_ws2])?;
                let s_x_dev = stream.clone_htod(&s_x_host)?;
                let s_mat_dev = stream.alloc_zeros::<bf16>(n_s * k_s)?;
                let codes_v = view(
                    &s_codes_dev,
                    stream,
                    0,
                    [n_s as u32, (k_s / 2) as u32],
                    [(k_s / 2) as u64, 1],
                )?;
                let scales_v = view(
                    &s_scales_dev,
                    stream,
                    0,
                    [n_s as u32, (k_s / 16) as u32],
                    [(k_s / 16) as u64, 1],
                )?;
                let ws2_v = view(&s_ws2_dev, stream, 0, [1], [1])?;
                let mat_v = view(
                    &s_mat_dev,
                    stream,
                    0,
                    [n_s as u32, k_s as u32],
                    [k_s as u64, 1],
                )?;
                blas.nvfp4_ops()?.materialize(
                    stream,
                    codes_v,
                    scales_v,
                    ws2_v,
                    &mut TensorMut(mat_v),
                )?;

                let mut m64_reference = Vec::new();
                if panel_boundary {
                    let block = 43;
                    let reference = stream.alloc_zeros::<bf16>(block * n_s)?;
                    for row in (0..max_m).step_by(block) {
                        blas.nvfp4_ops()?.gemm(
                            stream,
                            codes_v,
                            scales_v,
                            ws2_v,
                            view(
                                &s_x_dev,
                                stream,
                                row * k_s,
                                [block as u32, k_s as u32],
                                [k_s as u64, 1],
                            )?,
                            &mut TensorMut(view(
                                &reference,
                                stream,
                                0,
                                [block as u32, n_s as u32],
                                [n_s as u64, 1],
                            )?),
                        )?;
                        m64_reference.extend(stream.clone_dtoh(&reference)?);
                    }
                }
                for &m_s in rows {
                    blas.prepare_fixed(m_s as u32, n_s as u32, k_s as u32)?;
                    let x_v = view(
                        &s_x_dev,
                        stream,
                        0,
                        [m_s as u32, k_s as u32],
                        [k_s as u64, 1],
                    )?;
                    let lt_dev = stream.alloc_zeros::<bf16>(m_s * n_s)?;
                    blas.linear_typed(
                        ExecutionPhase::Prefill,
                        LinearWeightRef::Bf16(mat_v),
                        x_v,
                        &mut TensorMut(view(
                            &lt_dev,
                            stream,
                            0,
                            [m_s as u32, n_s as u32],
                            [n_s as u64, 1],
                        )?),
                    )?;
                    let got_lt = stream.clone_dtoh(&lt_dev)?;

                    let prefix = 8;
                    let guarded = vec![canary; prefix + (m_s + 1) * n_s];
                    let eager_dev = stream.clone_htod(&guarded)?;
                    let graph_dev = stream.clone_htod(&guarded)?;
                    let eager_v = view(
                        &eager_dev,
                        stream,
                        prefix,
                        [m_s as u32, n_s as u32],
                        [n_s as u64, 1],
                    )?;
                    let graph_v = view(
                        &graph_dev,
                        stream,
                        prefix,
                        [m_s as u32, n_s as u32],
                        [n_s as u64, 1],
                    )?;
                    device.finish_upload()?;
                    blas.nvfp4_ops()?.gemm(
                        stream,
                        codes_v,
                        scales_v,
                        ws2_v,
                        x_v,
                        &mut TensorMut(eager_v),
                    )?;
                    stream.synchronize()?;
                    capture(stream, || {
                        blas.nvfp4_ops()?.gemm(
                            stream,
                            codes_v,
                            scales_v,
                            ws2_v,
                            x_v,
                            &mut TensorMut(graph_v),
                        )
                    })?
                    .launch()?;
                    stream.synchronize()?;
                    let got_eager = stream.clone_dtoh(&eager_dev)?;
                    let got_graph = stream.clone_dtoh(&graph_dev)?;
                    let (eager_guard, got_eager) = got_eager.split_at(prefix);
                    let (graph_guard, got_graph) = got_graph.split_at(prefix);
                    let count = m_s * n_s;
                    ensure!(
                        got_eager[..count].iter().all(|v| v.is_finite())
                            && got_graph[..count].iter().all(|v| v.is_finite()),
                        "nonfinite NVFP4 MMA output set={set_name} [{n_s},{k_s}] m={m_s}"
                    );
                    ensure!(
                        eager_guard
                            .iter()
                            .chain(graph_guard)
                            .chain(&got_eager[count..])
                            .chain(&got_graph[count..])
                            .all(|v| v.to_bits() == canary.to_bits()),
                        "NVFP4 MMA overwrote a canary set={set_name} [{n_s},{k_s}] m={m_s}"
                    );
                    if panel_boundary {
                        let mismatches = crate::numerics::verify::bit_mismatches(
                            "nvfp4.m64",
                            &got_eager[..count],
                            &m64_reference[..count],
                        )?;
                        mma_defects += usize::from(mismatches != 0);
                        record_words(&got_eager[..count])?;
                    }
                    if !is_rounding && (m_s, n_s, k_s) == (129, 129, 5120) {
                        let swapped = stream.clone_htod(
                            &s_codes.iter().map(|b| b.rotate_left(4)).collect::<Vec<_>>(),
                        )?;
                        blas.nvfp4_ops()?.gemm(
                            stream,
                            view(&swapped, stream, 0, codes_v.shape, codes_v.stride)?,
                            scales_v,
                            ws2_v,
                            x_v,
                            &mut TensorMut(eager_v),
                        )?;
                        let mutant = stream.clone_dtoh(&eager_dev)?;
                        let bits = crate::numerics::verify::bit_mismatches(
                            "nvfp4.m128.swapped",
                            &mutant[prefix..prefix + count],
                            &got_eager[..count],
                        )?;
                        ensure!(bits > 0, "NVFP4 M128 nibble-swap control escaped");
                    }
                    let graph_bits = crate::numerics::verify::bit_mismatches(
                        "nvfp4.graph",
                        &got_eager[..count],
                        &got_graph[..count],
                    )?;
                    let (lt_bits, max_lt, rmse_lt) = score_and_bits(&got_eager[..count], &got_lt)?;
                    let (fp64_bits, max_fp64, rmse_fp64) =
                        score_and_bits(&got_eager[..count], &s_ref_fp64[..count])?;
                    set_lt_bits += lt_bits;
                    set_fp64_bits += fp64_bits;
                    mma_defects += usize::from(
                        graph_bits != 0
                            || max_lt > 0.03125
                            || rmse_lt > 0.004
                            || max_fp64 > 0.03125
                            || rmse_fp64 > 0.004,
                    );
                }

                if (n_s, k_s) == (512, 17408) {
                    let groups = k_s / 16;
                    let mut rot_scales = s_scales.clone();
                    for r in 0..n_s {
                        for q in rot_scales[r * groups..(r + 1) * groups]
                            .as_chunks_mut::<4>()
                            .0
                        {
                            q.rotate_left(1);
                        }
                    }
                    let rot_dev = stream.clone_htod(&rot_scales)?;
                    let rot_v = view(
                        &rot_dev,
                        stream,
                        0,
                        [n_s as u32, groups as u32],
                        [groups as u64, 1],
                    )?;
                    for m_ctrl in [64usize, 256] {
                        let ctrl_out = stream.alloc_zeros::<bf16>(m_ctrl * n_s)?;
                        blas.nvfp4_ops()?.gemm(
                            stream,
                            codes_v,
                            rot_v,
                            ws2_v,
                            view(
                                &s_x_dev,
                                stream,
                                0,
                                [m_ctrl as u32, k_s as u32],
                                [k_s as u64, 1],
                            )?,
                            &mut TensorMut(view(
                                &ctrl_out,
                                stream,
                                0,
                                [m_ctrl as u32, n_s as u32],
                                [n_s as u64, 1],
                            )?),
                        )?;
                        let got_ctrl = stream.clone_dtoh(&ctrl_out)?;
                        let (_, max_abs, rmse) =
                            score_and_bits(&got_ctrl, &s_ref_fp64[..m_ctrl * n_s])?;
                        ensure!(
                            max_abs >= 0.3125 && rmse >= 0.040,
                            "NVFP4 MMA scale-quartet control escaped set={set_name} m={m_ctrl}: max_abs={max_abs} rmse={rmse}"
                        );
                    }
                }
            }
            if is_rounding {
                ensure!(
                    set_lt_bits > 0 && set_fp64_bits > 0,
                    "rounding set failed to exercise accumulation order: lt_bits={set_lt_bits} fp64_bits={set_fp64_bits}"
                );
            }

            for (n_inv, k_inv) in [(67usize, 48usize), (256, 5120)] {
                let b_codes: Vec<u8> = (0..n_inv * (k_inv / 2))
                    .map(|i| (((i * 53 + 7) % 16) as u8) | ((((i * 89 + 13) % 16) as u8) << 4))
                    .collect();
                let b_scales: Vec<u8> = (0..n_inv * (k_inv / 16))
                    .map(|i| {
                        let (exp, sign) = if is_rounding {
                            (
                                2u8 + (((i * 23 + 2) % 19) % 9) as u8,
                                if (i * 19) % 103 < 51 { 0x80u8 } else { 0u8 },
                            )
                        } else {
                            (
                                5u8 + ((i * 23 + 2) % 4) as u8,
                                if (i * 19).is_multiple_of(9) {
                                    0x80u8
                                } else {
                                    0u8
                                },
                            )
                        };
                        let mant = ((i * 41 + 3) % 8) as u8;
                        sign | (exp << 3) | mant
                    })
                    .collect();
                let b_ws2 = if is_rounding {
                    1.0f32 / 2903.0
                } else {
                    0.003_906_25
                };
                let b_codes_dev = stream.clone_htod(&b_codes)?;
                let b_scales_dev = stream.clone_htod(&b_scales)?;
                let b_ws2_dev = stream.clone_htod(&[b_ws2])?;
                let codes_v = view(
                    &b_codes_dev,
                    stream,
                    0,
                    [n_inv as u32, (k_inv / 2) as u32],
                    [(k_inv / 2) as u64, 1],
                )?;
                let scales_v = view(
                    &b_scales_dev,
                    stream,
                    0,
                    [n_inv as u32, (k_inv / 16) as u32],
                    [(k_inv / 16) as u64, 1],
                )?;
                let ws2_v = view(&b_ws2_dev, stream, 0, [1], [1])?;
                let x_probe: Vec<bf16> = (0..k_inv)
                    .map(|c| {
                        if is_rounding {
                            rounding_bf16(0, c, 1)
                        } else {
                            bf16::from_f32((((c * 73 + 29) % 251) as f32 - 125.0) / 128.0)
                        }
                    })
                    .collect();
                let x_bg: Vec<bf16> = (0..256 * k_inv)
                    .map(|i| {
                        let (q, c) = (i / k_inv, i % k_inv);
                        if is_rounding {
                            rounding_bf16(q + 1, c, 2)
                        } else {
                            bf16::from_f32((((q * 131 + c * 59 + 11) % 241) as f32 - 120.0) / 128.0)
                        }
                    })
                    .collect();
                let mut x_batch_dev = stream.alloc_zeros::<bf16>(256 * k_inv)?;
                let y_batch_dev = stream.alloc_zeros::<bf16>(256 * n_inv)?;
                let mut x_init = x_bg[..17 * k_inv].to_vec();
                x_init[..k_inv].copy_from_slice(&x_probe);
                stream.memcpy_htod(&x_init, &mut x_batch_dev.slice_mut(..17 * k_inv))?;
                blas.nvfp4_ops()?.gemm(
                    stream,
                    codes_v,
                    scales_v,
                    ws2_v,
                    view(
                        &x_batch_dev,
                        stream,
                        0,
                        [17, k_inv as u32],
                        [k_inv as u64, 1],
                    )?,
                    &mut TensorMut(view(
                        &y_batch_dev,
                        stream,
                        0,
                        [17, n_inv as u32],
                        [n_inv as u64, 1],
                    )?),
                )?;
                let ref_row = stream.clone_dtoh(&y_batch_dev.slice(..n_inv))?;
                let mut diff_bits = 0usize;
                for m_b in [17usize, 64, 65, 128, 129, 256] {
                    let mut rows_to_check: Vec<usize> = [0, 1, 16, 63, 64, m_b / 2, m_b - 1]
                        .into_iter()
                        .filter(|&r| r < m_b)
                        .collect();
                    rows_to_check.sort_unstable();
                    rows_to_check.dedup();
                    for r in rows_to_check {
                        let mut x_buf = x_bg[..m_b * k_inv].to_vec();
                        x_buf[r * k_inv..(r + 1) * k_inv].copy_from_slice(&x_probe);
                        stream.memcpy_htod(&x_buf, &mut x_batch_dev.slice_mut(..m_b * k_inv))?;
                        blas.nvfp4_ops()?.gemm(
                            stream,
                            codes_v,
                            scales_v,
                            ws2_v,
                            view(
                                &x_batch_dev,
                                stream,
                                0,
                                [m_b as u32, k_inv as u32],
                                [k_inv as u64, 1],
                            )?,
                            &mut TensorMut(view(
                                &y_batch_dev,
                                stream,
                                0,
                                [m_b as u32, n_inv as u32],
                                [n_inv as u64, 1],
                            )?),
                        )?;
                        let got = stream.clone_dtoh(&y_batch_dev.slice(..m_b * n_inv))?;
                        let row_got = &got[r * n_inv..(r + 1) * n_inv];
                        let other_got = &got[((r + 1) % m_b) * n_inv..((r + 1) % m_b + 1) * n_inv];
                        ensure!(
                            row_got
                                .iter()
                                .zip(other_got)
                                .any(|(a, b)| a.to_bits() != b.to_bits()),
                            "batch-invariance background row aliased probe row set={set_name} [{n_inv},{k_inv}] m={m_b} r={r}"
                        );
                        diff_bits += row_got
                            .iter()
                            .zip(&ref_row)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                    }
                }
                ensure!(
                    diff_bits == 0,
                    "NVFP4 MMA batch invariance failed set={set_name} [{n_inv},{k_inv}]: diff_bits={diff_bits}"
                );
            }
        }
        ensure!(mma_defects == 0, "NVFP4 MMA sweep defects={mma_defects}");

        let (m_below, m_at) = (m_max - 1, m_max);
        let x_bound_host: Vec<bf16> = (0..m_at * k)
            .map(|i| bf16::from_f32((((i * 47 + (i / k) * 61) % 251) as f32 - 125.0) / 128.0))
            .collect();
        let ref_bound = parallel_ref(&weight_host, &x_bound_host, m_at, k)?;
        let x_bound_dev = stream.clone_htod(&x_bound_host)?;
        let y_bound_dev = stream.alloc_zeros::<bf16>(m_at * n)?;
        let run_bound = |plan: &LayerLinearPlan, m: usize| -> Result<()> {
            plan.run(
                &blas,
                glm5_next::GLM_MLP_GATE_PROJ,
                ExecutionPhase::Prefill,
                view(&x_bound_dev, stream, 0, [m as u32, k as u32], [k as u64, 1])?,
                &mut TensorMut(view(
                    &y_bound_dev,
                    stream,
                    0,
                    [m as u32, n as u32],
                    [n as u64, 1],
                )?),
            )
        };
        let layer_no_arena = LayerLinearPlan::bind(&dequant_plan, &catalog, None, stream)?;
        layer_no_arena.prepare(&blas, m_below as u32)?;
        run_bound(&layer_no_arena, m_below)?;
        let got_no_arena = stream.clone_dtoh(&y_bound_dev.slice(..m_below * n))?;
        let (max_no_arena, rmse_no_arena) = crate::numerics::verify::max_abs_rmse(
            "nvfp4.no_arena",
            &got_no_arena,
            &ref_bound[..m_below * n],
        )?;
        ensure!(
            max_no_arena <= 0.03125 && rmse_no_arena <= 0.004,
            "arena=None m_max-1={m_below} out of bounds: max_abs={max_no_arena} rmse={rmse_no_arena}"
        );
        ensure!(
            run_bound(&layer_no_arena, m_at).is_err(),
            "arena=None accepted m_max={m_at}"
        );
        ensure!(
            blas.linear_typed_bound(
                ExecutionPhase::Prefill,
                nvfp4_weight(&codes_dev, &scales_dev, &ws2_dev, n, k)?,
                view(
                    &x_bound_dev,
                    stream,
                    0,
                    [m_at as u32, k as u32],
                    [k as u64, 1]
                )?,
                &mut TensorMut(view(
                    &y_bound_dev,
                    stream,
                    0,
                    [m_at as u32, n as u32],
                    [n as u64, 1],
                )?),
                0,
            )
            .is_err(),
            "Blas::linear_typed_bound accepted direct NVFP4 at m_max={m_at}"
        );

        let arena_zero = stream.alloc_zeros::<u8>(dequant_plan.bytes as usize)?;
        let scratch_zero = Scratch {
            ptr: arena_zero.device_ptr(stream).0,
            bytes: arena_zero.len() as u64,
        };
        let mut layer_zero =
            LayerLinearPlan::bind(&dequant_plan, &catalog, Some(&scratch_zero), stream)?;
        layer_zero.prepare(&blas, m_below as u32)?;
        layer_zero.prepare(&blas, m_at as u32)?;
        run_bound(&layer_zero, m_below)?;
        ensure!(
            stream.clone_dtoh(&arena_zero)?.iter().all(|&b| b == 0),
            "m_max-1={m_below} modified materialization arena"
        );
        let got_below = stream.clone_dtoh(&y_bound_dev.slice(..m_below * n))?;
        ensure!(
            got_below
                .iter()
                .zip(&got_no_arena)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "arena=Some(zero) m_max-1={m_below} differed from arena=None"
        );
        run_bound(&layer_zero, m_at)?;
        ensure!(
            stream
                .clone_dtoh(&y_bound_dev)?
                .iter()
                .all(|v| v.to_f32() == 0.0),
            "m_max={m_at} did not dispatch cuBLASLt on materialization arena"
        );
        layer_zero.materialize(&blas, stream)?;
        run_bound(&layer_zero, m_at)?;
        let got_mat_at = stream.clone_dtoh(&y_bound_dev)?;
        record_words(&got_below)?;
        record_words(&got_mat_at)?;
        let (max_at, rmse_at) =
            crate::numerics::verify::max_abs_rmse("nvfp4.mat_at", &got_mat_at, &ref_bound)?;
        ensure!(
            max_at <= 0.03125 && rmse_at <= 0.004,
            "m_max={m_at} materialized cuBLASLt out of bounds: max_abs={max_at} rmse={rmse_at}"
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}

mod local;
#[cfg(feature = "cuda")]
mod nvfp4_f16;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn q4_0_dequant_fp16_fault_controls_gpu() -> Result<()> {
    use crate::backend::gpu::weights::{DequantCopy, QuantKernels};
    use crate::format::gguf::GgmlType;
    use safetensors::Dtype;
    crate::test_support::gpu_window("GPU window required")?;
    let d = Device::new(0)?;
    if !d.info.arch.fp16_stored_half() {
        return Ok(());
    }
    d.finish_upload()?;
    let s = &d.stream;
    let qk = QuantKernels::new(&d.ctx)?;
    let make_entry =
        |quant: GgmlType, shape: Vec<usize>, bytes: usize, swap_halves: bool| TensorEntry {
            dtype: Dtype::BF16,
            shape,
            shard: String::new(),
            bytes,
            load: true,
            data_start: 0,
            data_offsets: [0, bytes as u64],
            scope: TensorScope::Text,
            layer: None,
            role: String::new(),
            scale_name: None,
            quant: Some(quant),
            swap_halves,
        };
    let dst = s.alloc_zeros::<u16>(64)?;
    let dst_ptr = dst.device_ptr(s).0;
    let run_q4 = |scale_f32: f32, swap: bool, graph: bool| -> Result<()> {
        let scale_bits = if scale_f32.is_nan() {
            0x7e00u16
        } else if scale_f32.is_infinite() {
            if scale_f32.is_sign_positive() {
                0x7c00
            } else {
                0xfc00
            }
        } else {
            half::f16::from_f32(scale_f32).to_bits()
        };
        let mut block = Vec::with_capacity(36);
        for _ in 0..2 {
            block.extend_from_slice(&scale_bits.to_le_bytes());
            block.extend([0x00u8; 16]);
        }
        let src = s.clone_htod(&block)?;
        let entry = make_entry(GgmlType::Q4_0, vec![2, 32], 36, swap);
        let copy = DequantCopy {
            source: src.device_ptr(s).0,
            destination: dst_ptr,
            elements: 64,
            dtype: Dtype::BF16,
        };
        if graph {
            crate::backend::gpu::testing::capture(s, || qk.dequant(s, "q4_ctrl", &entry, copy))?
                .launch()?;
        } else {
            qk.dequant(s, "q4_ctrl", &entry, copy)?;
        }
        Ok(())
    };
    for swap in [false, true] {
        run_q4(-8188.0, swap, false)?;
        run_q4(8188.0, swap, true)?;
        for (label, bad_scale) in [
            ("pos_overflow", -8192.0f32),
            ("neg_overflow", 8192.0),
            ("nan", f32::NAN),
            ("pos_inf", f32::INFINITY),
        ] {
            for graph in [false, true] {
                let err = run_q4(bad_scale, swap, graph)
                    .expect_err("Q4_0 dequant overflow/nonfinite escaped");
                ensure!(
                    format!("{err:#}")
                        .contains("GGUF dequant FP16 output is non-finite or above 65504"),
                    "unexpected Q4_0 fault {label} swap={swap} graph={graph}: {err:#}"
                );
                run_q4(-8188.0, swap, graph)?;
            }
        }
    }
    let f16_ok = s.clone_htod(&vec![half::f16::from_f32(65504.0).to_bits(); 32])?;
    let f16_entry = make_entry(GgmlType::F16, vec![1, 32], 64, false);
    qk.dequant(
        s,
        "f16_ctrl",
        &f16_entry,
        DequantCopy {
            source: f16_ok.device_ptr(s).0,
            destination: dst_ptr,
            elements: 32,
            dtype: Dtype::BF16,
        },
    )?;
    for bad_bits in [0x7e00u16, 0x7c00u16, 0xfc00u16] {
        let f16_bad = s.clone_htod(&vec![bad_bits; 32])?;
        for graph in [false, true] {
            let copy = DequantCopy {
                source: f16_bad.device_ptr(s).0,
                destination: dst_ptr,
                elements: 32,
                dtype: Dtype::BF16,
            };
            let err = if graph {
                crate::backend::gpu::testing::capture(s, || {
                    qk.dequant(s, "f16_ctrl", &f16_entry, copy)
                })?
                .launch()
                .expect_err("F16 GGUF nonfinite graph escaped")
            } else {
                qk.dequant(s, "f16_ctrl", &f16_entry, copy)
                    .expect_err("F16 GGUF nonfinite escaped")
            };
            ensure!(
                format!("{err:#}")
                    .contains("GGUF dequant FP16 output is non-finite or above 65504"),
                "unexpected F16 GGUF fault {bad_bits:#x} graph={graph}: {err:#}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn fp8_checked_prefill_half_fault_controls_gpu() -> Result<()> {
    use crate::numerics::fp8::Fp8BlockScale;
    use safetensors::Dtype;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    if !device.info.arch.fp16_stored_half() {
        return Ok(());
    }
    let s = &device.stream;
    let ops = Fp8Ops::new(&device.ctx)?;
    let (m, n, k) = (2usize, 128usize, 128usize);
    let layout = Fp8ScaleLayout::Block(Fp8BlockScale::new([128, 128], Dtype::F32)?);
    let mut wc_host = vec![0u8; n * k];
    wc_host[0] = 0x38;
    let wc = s.clone_htod(&wc_host)?;
    let mut xc_host = vec![0u8; m * k];
    xc_host[0] = 0x38;
    let xc = s.clone_htod(&xc_host)?;
    let xs = s.clone_htod(&vec![1.0f32; m])?;
    let y = s.alloc_zeros::<bf16>(m * n)?;
    let run_scale = |w_scale: f32, graph: bool| -> Result<()> {
        let ws = s.clone_htod(&[w_scale])?;
        let wc_view = unsafe {
            Tensor::new(
                wc.device_ptr(s).0,
                [n as u32, k as u32],
                [k as u64, 1],
                (n * k) as u64,
            )?
        };
        let ws_view = unsafe { Fp8ScaleRef::new(ws.device_ptr(s).0, [1, 1], 4, Dtype::F32)? };
        let xc_view = unsafe {
            Tensor::new(
                xc.device_ptr(s).0,
                [m as u32, k as u32],
                [k as u64, 1],
                (m * k) as u64,
            )?
        };
        let xs_view = unsafe {
            Fp8ScaleRef::new(
                xs.device_ptr(s).0,
                [m as u32, 1],
                (m * 4) as u64,
                Dtype::F32,
            )?
        };
        let out_view = unsafe {
            TensorMut::new(
                y.device_ptr(s).0,
                [m as u32, n as u32],
                [n as u64, 1],
                (m * n * 2) as u64,
            )?
        };
        let plan = ops.bind_block(
            LinearWeightRef::Fp8 {
                codes: wc_view,
                scale: ws_view,
                layout,
            },
            xc_view,
            xs_view,
            &out_view,
        )?;
        device.finish_upload()?;
        if graph {
            crate::backend::gpu::testing::capture(s, || plan.run(s))?.launch()?;
        } else {
            plan.run(s)?;
        }
        Ok(())
    };
    run_scale(65504.0, false)?;
    run_scale(-65504.0, true)?;
    for (label, bad) in [
        ("pos_overflow", 65520.0f32),
        ("neg_overflow", -70000.0),
        ("nan", f32::NAN),
        ("pos_inf", f32::INFINITY),
    ] {
        for graph in [false, true] {
            let err =
                run_scale(bad, graph).expect_err("FP8 prefill half overflow/nonfinite escaped");
            let msg = format!("{err:#}");
            ensure!(
                msg.contains("FP16 output is non-finite or above 65504"),
                "unexpected FP8 prefill half fault {label} graph={graph}: {msg}"
            );
            run_scale(65504.0, graph)?;
        }
    }
    Ok(())
}
