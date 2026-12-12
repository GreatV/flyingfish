#[cfg(feature = "cuda")]
use super::*;
#[cfg(feature = "cuda")]
use anyhow::ensure;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window; FF_Q38_GPU_WINDOW=granted required"]
fn norm_unrounded_and_sigmoid_dispatch_gpu() -> Result<()> {
    use crate::backend::cuda::contracts::view;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = crate::backend::cuda::Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let fp16_store = device.info.arch.fp16_stored_half();
    let half_word = |v: f32| {
        if fp16_store {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let half_value = |w: bf16| {
        if fp16_store {
            half::f16::from_bits(w.to_bits()).to_f32()
        } else {
            w.to_f32()
        }
    };
    let mut cases = 0;
    for width in [512usize, 5120] {
        for rows in [1usize, 3] {
            let pattern = |count, phase| -> Vec<bf16> {
                (0..count)
                    .map(|i| half_word(((i * 37 + phase) % 251) as f32 / 64.0 - 2.0))
                    .collect()
            };
            let input = pattern(rows * width, 11);
            let weight = pattern(width, 17);
            let gate = pattern(rows * width, 83);
            let w = s.clone_htod(&weight)?;
            let z = s.clone_htod(&gate)?;
            let metadata = s.clone_htod(&[0i32, rows as i32, rows as i32, 16, 0, 0, 0, 0])?;
            let domain = RowDomain {
                meta: crate::backend::cuda::contracts::SeqRef {
                    ptr: view(&metadata, s, 0, [8], [1])?.ptr,
                },
                row_base: 0,
                row_capacity: rows as u32,
            };
            let shape = [rows as u32, 1, width as u32];
            let stride = [width as u64, width as u64, 1];
            for sigmoid in [false, true] {
                for in_place in [false, true] {
                    let x = s.clone_htod(&input)?;
                    let output = s.alloc_zeros::<bf16>(rows * width)?;
                    let xv = view(&x, s, 0, shape, stride)?;
                    let mut yv = TensorMut(view(
                        if in_place { &x } else { &output },
                        s,
                        0,
                        shape,
                        stride,
                    )?);
                    let wv = view(&w, s, 0, [width as u32], [1])?;
                    if sigmoid {
                        common.norm.rms_gated(
                            s,
                            domain,
                            GatedRmsInput {
                                x: xv,
                                weight: wv,
                                gate: view(&z, s, 0, shape, stride)?,
                                mode: GatedRmsMode::SigmoidF32,
                            },
                            &mut yv,
                            1e-6,
                        )?;
                    } else {
                        common.norm.rms_with(
                            s,
                            domain,
                            xv,
                            wv,
                            &mut yv,
                            RmsOptions {
                                mode: RmsMode::Unrounded,
                                eps: 1e-6,
                            },
                        )?;
                    }
                    s.synchronize().context("norm dispatcher launch failed")?;
                    let got = s.clone_dtoh(if in_place { &x } else { &output })?;
                    let unit = f32::EPSILON / 2.0;
                    let operations = (2 * width + 16) as f32;
                    let gamma = operations * unit / (1.0 - operations * unit);
                    let mut outside = 0;
                    let mut gate_control = 0;
                    for row in 0..rows {
                        let values = &input[row * width..(row + 1) * width];
                        let sum: f32 = values
                            .iter()
                            .map(|&v| {
                                let x = half_value(v);
                                x * x
                            })
                            .sum();
                        let inv = (sum / width as f32 + 1e-6).sqrt().recip();
                        for col in 0..width {
                            let index = row * width + col;
                            let ungated = (half_value(values[col]) * inv) * half_value(weight[col]);
                            let expected = if sigmoid {
                                ungated / (1.0 + (-half_value(gate[index])).exp())
                            } else {
                                ungated
                            };
                            let bound = expected.abs() * (1.0 / 256.0 + gamma) + f32::MIN_POSITIVE;
                            let decoded = half_value(got[index]);
                            outside += usize::from(
                                !decoded.is_finite() || (decoded - expected).abs() > bound,
                            );
                            gate_control += usize::from((ungated - expected).abs() > bound);
                        }
                    }
                    ensure!(
                        outside == 0,
                        "norm dispatcher outside={outside} width={width} rows={rows} sigmoid={sigmoid} in_place={in_place}"
                    );
                    ensure!(!sigmoid || gate_control > 0, "ungated control escaped");
                    println!(
                        "PASS NORM_DISPATCH shape=[{rows},1,{width}] sigmoid={sigmoid} in_place={in_place} outside={outside} ungated_control={gate_control}"
                    );
                    cases += 1;
                }
            }
        }
    }
    println!("PASS NORM_DISPATCH cases={cases}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window; FF_Q38_GPU_WINDOW=granted required"]
fn lm_head_f32_matches_fp64_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = crate::backend::cuda::Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    for (vocab, hidden) in [(129_280usize, 5120usize), (257, 128)] {
        let input: Vec<_> = (0..hidden)
            .map(|k| bf16::from_f32(((k * 11) % 127 + 1) as f32 / 128.0))
            .collect();
        let weights: Vec<_> = (0..vocab * hidden)
            .map(|i| {
                let (row, k) = (i / hidden, i % hidden);
                bf16::from_f32(((row * 17 + k * 29) % 127 + 1) as f32 / 128.0)
            })
            .collect();
        let exact: Vec<f64> = (0..127)
            .map(|row| {
                input
                    .iter()
                    .enumerate()
                    .map(|(k, x)| {
                        f64::from(x.to_f32()) * f64::from(weights[row * hidden + k].to_f32())
                    })
                    .sum()
            })
            .collect();
        let unit = f64::from(f32::EPSILON) / 2.0;
        let gamma = hidden as f64 * unit / (1.0 - hidden as f64 * unit);
        let x = s.clone_htod(&input)?;
        let w = s.clone_htod(&weights)?;
        drop(weights);
        let mut logits = s.alloc_zeros::<f32>(vocab)?;
        device.finish_upload()?;
        ops.lm_head_f32(s, &x.as_view(), &w, &mut logits)?;
        let eager = s.clone_dtoh(&logits)?;
        let mut outside = 0;
        let mut rounded_control = 0;
        let mut max_error = 0.0f64;
        for (row, &got) in eager.iter().enumerate() {
            let want = exact[row % 127];
            let bound = gamma * want.abs();
            let error = (f64::from(got) - want).abs();
            outside += usize::from(!got.is_finite() || error > bound);
            max_error = max_error.max(error);
            rounded_control +=
                usize::from((f64::from(bf16::from_f32(got).to_f32()) - want).abs() > bound);
        }
        ensure!(
            outside == 0,
            "FP32 head {outside}/{vocab} outside gamma_{hidden}"
        );
        ensure!(rounded_control > 0, "BF16 logit store control escaped");
        crate::backend::cuda::testing::capture(s, || {
            ops.lm_head_f32(s, &x.as_view(), &w, &mut logits)
        })?
        .launch()?;
        let replay = s.clone_dtoh(&logits)?;
        let bits = eager
            .iter()
            .zip(&replay)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(bits == 0, "FP32 head graph differs at {bits}/{vocab}");
        println!(
            "PASS LM_HEAD_F32 shape=[{vocab},{hidden}] fp64_outside={outside} max_error={max_error:.12e} gamma={gamma:.12e} graph_bits={bits} bf16_store_control={rounded_control}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window; FF_Q38_GPU_WINDOW=granted required"]
fn argmax_f32_covers_all_launch_warps_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = crate::backend::cuda::Device::new(0)?;
    let stream = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let vocab = 150_144;

    let mut unique = vec![0f32; vocab];
    unique[300] = 1.0;
    let logits = stream.clone_htod(&unique)?;
    let mut token = stream.alloc_zeros::<u32>(1)?;
    ops.argmax_f32(stream, &logits, &mut token)?;
    let actual = stream.clone_dtoh(&token)?[0];
    ensure!(actual == 300, "warp-9 argmax mismatch: {actual}");

    let mut tied = vec![0f32; vocab];
    tied[200] = 1.0;
    tied[1200] = 1.0;
    let logits = stream.clone_htod(&tied)?;
    let mut token = stream.alloc_zeros::<u32>(1)?;
    ops.argmax_f32(stream, &logits, &mut token)?;
    let actual = stream.clone_dtoh(&token)?[0];
    ensure!(actual == 200, "tied argmax mismatch: {actual}");

    println!("ARGMAX_F32 unique=300 tie=200 PASS");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window; FF_Q38_GPU_WINDOW=granted required"]
fn sm75_fp16_store_fault_drains_eager_batch_and_graph_gpu() -> Result<()> {
    use crate::backend::cuda::contracts::view;
    use anyhow::Context;
    use half::f16;

    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = crate::backend::cuda::Device::new(0)?;
    let s = &device.stream;
    let fp16_store = device.info.arch.fp16_stored_half();
    let half_word = |v: f32| {
        if fp16_store {
            bf16::from_bits(f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };

    let ops = Ops::new(&device.ctx)?;
    let common = CommonOpsRef::new(&device.ctx)?;
    let clamped = CommonOpsRef::new_with_swiglu_rounding(
        &device.ctx,
        crate::model_spec::SwigluRounding::ClampedTwice,
        100_000.0,
    )?;
    let _mhc = crate::backend::cuda::ops::mhc::MhcOps::new(&device.ctx)?;
    let _lw = crate::backend::cuda::ops::attention::latent_window::LatentWindowAttention::new(
        &device.ctx,
    )?;
    let _fp8 = crate::backend::cuda::ops::linear::Fp8Ops::new(&device.ctx)?;
    ensure!(ops.embed_fault().is_some() == fp16_store);
    ensure!(ops.embed_rmsnorm_fault().is_some() == fp16_store);
    ensure!(ops.norm_fault().is_some() == fp16_store);
    ensure!(ops.rope_fault().is_some() == fp16_store);
    ensure!(ops.rope_kv_fault().is_some() == fp16_store);
    ensure!(ops.act_fault().is_some() == fp16_store);
    ensure!(common.norm.q38_fault.is_some() == fp16_store);

    let meta = s.clone_htod(&[0i32, 1, 1, 16, 1, 0, 0, 0])?;
    let domain = RowDomain {
        meta: crate::backend::cuda::contracts::SeqRef {
            ptr: view(&meta, s, 0, [8], [1])?.ptr,
        },
        row_base: 0,
        row_capacity: 1,
    };
    let shape = [1u32, 1, 8];
    let stride = [8u64, 8, 1];
    let ok_x = vec![half_word(1.0); 8];
    let ok_u = vec![half_word(2.0); 8];
    let ov_word = vec![half_word(300.0); 8];

    let x = s.clone_htod(&ok_x)?;
    let u = s.clone_htod(&ok_u)?;
    let y = s.alloc_zeros::<bf16>(8)?;
    let run_swiglu =
        |gate_ops: &GateOps, xd: &CudaSlice<bf16>, ud: &CudaSlice<bf16>| -> Result<()> {
            let mut yv = TensorMut(view(&y, s, 0, shape, stride)?);
            gate_ops.swiglu(
                s,
                domain,
                view(xd, s, 0, shape, stride)?,
                view(ud, s, 0, shape, stride)?,
                &mut yv,
            )
        };
    run_swiglu(&clamped.gate, &x, &u)?;

    let ov_x = s.clone_htod(&ov_word)?;
    let ov_u = s.clone_htod(&ov_word)?;
    let unbatched = run_swiglu(&clamped.gate, &ov_x, &ov_u);
    if fp16_store {
        let msg = format!(
            "{:#}",
            unbatched.expect_err("act overflow must fault on sm75")
        );
        ensure!(msg.contains("act FP16 output"), "unexpected act err: {msg}");
    } else {
        unbatched?;
    }
    run_swiglu(&clamped.gate, &x, &u)?;

    {
        let _abandoned = begin_fp16_batch(fp16_store, s)?;
    }
    let after_drop = run_swiglu(&clamped.gate, &ov_x, &ov_u);
    ensure!(after_drop.is_err() == fp16_store);
    run_swiglu(&clamped.gate, &x, &u)?;

    let batch = begin_fp16_batch(fp16_store, s)?;
    run_swiglu(&clamped.gate, &ov_x, &ov_u)
        .context("overflow launch inside EagerBatch must defer drain until finish")?;
    run_swiglu(&common.gate, &x, &u)?;
    let finish = batch.finish();
    if fp16_store {
        let msg = format!("{:#}", finish.expect_err("EagerBatch must drain act fault"));
        ensure!(
            msg.contains("act FP16 output"),
            "unexpected batch err: {msg}"
        );
    } else {
        finish?;
    }
    run_swiglu(&clamped.gate, &x, &u)?;

    let gate_zero = s.alloc_zeros::<bf16>(8)?;
    {
        let mut yv = TensorMut(view(&y, s, 0, shape, stride)?);
        common.gate.sigmoid_mul(
            s,
            domain,
            view(&x, s, 0, shape, stride)?,
            view(&gate_zero, s, 0, shape, stride)?,
            &mut yv,
        )?;
    }
    let sig_out = s.clone_dtoh(&y)?;
    ensure!(
        sig_out == vec![half_word(0.5); 8],
        "sigmoid_mul runtime half mismatch: got {:?}, want {:?}",
        sig_out.first(),
        half_word(0.5)
    );
    let q38_ov = run_swiglu(&common.gate, &ov_x, &ov_u);
    if fp16_store {
        let msg = format!(
            "{:#}",
            q38_ov.expect_err("q38_gate overflow must fault on sm75")
        );
        ensure!(
            msg.contains("q38_common FP16 output"),
            "unexpected q38_gate err: {msg}"
        );
    } else {
        q38_ov?;
    }

    let cap_shape = [1u32, 1, 2048];
    let cap_stride = [2048u64, 2048, 1];
    let cap_ok = vec![half_word(1.0); 2048];
    let cap_ov = vec![half_word(40_000.0); 2048];
    let cx = s.clone_htod(&cap_ov)?;
    let cr = s.clone_htod(&cap_ov)?;
    let cw = s.clone_htod(&cap_ok)?;
    let cy = s.alloc_zeros::<bf16>(2048)?;
    let ct = s.alloc_zeros::<bf16>(2048)?;
    let batch = begin_fp16_batch(fp16_store, s)?;
    {
        let mut cxv = TensorMut(view(&cx, s, 0, cap_shape, cap_stride)?);
        let mut cyv = TensorMut(view(&cy, s, 0, cap_shape, cap_stride)?);
        let mut ctv = TensorMut(view(&ct, s, 0, cap_shape, cap_stride)?);
        ops.add_rmsnorm_capture(
            s,
            Some(domain),
            ResidualRmsCapture {
                input: ResidualRmsInput {
                    x: &mut cxv,
                    residual: view(&cr, s, 0, cap_shape, cap_stride)?,
                    weight: view(&cw, s, 0, [2048], [1])?,
                },
                capture: &mut ctv,
                slot: 0,
            },
            &mut cyv,
            RmsOptions {
                mode: RmsMode::Standard,
                eps: 1e-6,
            },
        )?;
    }
    let finish = batch.finish();
    if fp16_store {
        let msg = format!(
            "{:#}",
            finish.expect_err("add_rmsnorm_capture overflow must fault on sm75")
        );
        ensure!(
            msg.contains("add_rmsnorm_capture FP16 output"),
            "unexpected capture err: {msg}"
        );
    } else {
        finish?;
    }
    let cx_ok = s.clone_htod(&cap_ok)?;
    let cr_ok = s.clone_htod(&cap_ok)?;
    {
        let mut cxv = TensorMut(view(&cx_ok, s, 0, cap_shape, cap_stride)?);
        let mut cyv = TensorMut(view(&cy, s, 0, cap_shape, cap_stride)?);
        let mut ctv = TensorMut(view(&ct, s, 0, cap_shape, cap_stride)?);
        ops.add_rmsnorm_capture(
            s,
            Some(domain),
            ResidualRmsCapture {
                input: ResidualRmsInput {
                    x: &mut cxv,
                    residual: view(&cr_ok, s, 0, cap_shape, cap_stride)?,
                    weight: view(&cw, s, 0, [2048], [1])?,
                },
                capture: &mut ctv,
                slot: 0,
            },
            &mut cyv,
            RmsOptions {
                mode: RmsMode::Standard,
                eps: 1e-6,
            },
        )?;
    }

    let mut qkv_host = vec![half_word(1.0); 24];
    for (idx, val) in [
        50_000.0f32,
        -50_000.0,
        50_000.0,
        -50_000.0,
        -50_000.0,
        50_000.0,
        -50_000.0,
        50_000.0,
    ]
    .into_iter()
    .enumerate()
    {
        qkv_host[idx] = half_word(val);
        qkv_host[8 + idx] = half_word(val);
    }
    let mut qkv = s.clone_htod(&qkv_host)?;
    let mut kv_k = s.alloc_zeros::<bf16>(32)?;
    let mut kv_v = s.alloc_zeros::<bf16>(32)?;
    let pos = s.clone_htod(&[1i32])?;
    let rope_res = run_fp16_fault(ops.rope_kv_fault(), s, || unsafe {
        s.launch_builder(&ops.rope_kv)
            .arg(&mut qkv)
            .arg(&mut kv_k)
            .arg(&mut kv_v)
            .arg(&pos)
            .arg(&1i32)
            .arg(&1i32)
            .arg(&1i32)
            .arg(&8i32)
            .arg(&10_000.0f32)
            .arg(&4i32)
            .launch(flat(12))?;
        Ok(())
    });
    if fp16_store {
        let msg = format!(
            "{:#}",
            rope_res.expect_err("rope_kv rotation overflow must fault on sm75")
        );
        ensure!(
            msg.contains("rope_kv FP16 output"),
            "unexpected rope_kv err: {msg}"
        );
    } else {
        rope_res?;
    }

    let mut gx = s.clone_htod(&ok_x)?;
    let mut gu = s.clone_htod(&ok_u)?;
    let gy = s.alloc_zeros::<bf16>(8)?;
    let gx_view = view(&gx, s, 0, shape, stride)?;
    let gu_view = view(&gu, s, 0, shape, stride)?;
    let mut gy_view = TensorMut(view(&gy, s, 0, shape, stride)?);
    s.synchronize()?;
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    clamped
        .gate
        .swiglu(s, domain, gx_view, gu_view, &mut gy_view)?;
    let graph = crate::backend::cuda::ops::linear::skinny_fault::end_capture(
        s.clone(),
        cudarc::driver::sys::CUgraphInstantiate_flags(0),
    )?
    .context("expected captured CUDA graph")?;
    graph.launch()?;

    s.memcpy_htod(&ov_word, &mut gx)?;
    s.memcpy_htod(&ov_word, &mut gu)?;
    s.synchronize()?;
    let replay = graph.launch();
    if fp16_store {
        let msg = format!(
            "{:#}",
            replay.expect_err("graph replay overflow must fault on sm75")
        );
        ensure!(
            msg.contains("act FP16 output"),
            "unexpected graph replay err: {msg}"
        );
    } else {
        replay?;
    }

    s.memcpy_htod(&ok_x, &mut gx)?;
    s.memcpy_htod(&ok_u, &mut gu)?;
    s.synchronize()?;
    graph.launch()?;

    s.synchronize()?;
    println!("SM75_FP16_STORE_FAULT fp16_store={fp16_store} PASS");
    Ok(())
}

#[test]
#[ignore = "requires a CUDA or HIP device"]
fn transpose_word_tile_gpu() -> anyhow::Result<()> {
    use crate::backend::gpu::{DevicePtr, PushKernelArg};
    use anyhow::ensure;
    const CHANNELS: usize = 64;
    const PAD: usize = 16;
    const GUARD: u16 = 0xa55a;
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let s = ctx.new_stream()?;
    let module = crate::backend::cuda::cubin::module(&ctx, "q38_common")?;
    let flat = module.load_function("transpose_bf16")?;
    let tiled = module.load_function("transpose_bf16_tile16")?;
    let mut controls = 0;
    for length in [17usize, 86] {
        let count = CHANNELS * length;
        let mut input = vec![GUARD; PAD + 2 * count + PAD];
        let mut expected = input.clone();
        for half in 0..2 {
            let start = PAD + half * count;
            for c in 0..CHANNELS {
                for t in 0..length {
                    let index = c * length + t;
                    let raw = match index {
                        0 => 0,
                        1 => 0x8000,
                        2 => 0x7fc1,
                        3 => 0xffd5,
                        _ => ((half * count + index) as u16)
                            .wrapping_mul(251)
                            .wrapping_add(4093),
                    };
                    input[start + index] = raw;
                    expected[start + t * CHANNELS + c] = raw;
                }
            }
        }
        let source = s.clone_htod(&input)?;
        let mut dest = s.clone_htod(&vec![GUARD; input.len()])?;
        let base_in = source.device_ptr(&s).0;
        let base_out = dest.device_ptr(&s).0;
        let launch = |kernel, reversed| -> anyhow::Result<()> {
            let (c, t) = if reversed {
                (length, CHANNELS)
            } else {
                (CHANNELS, length)
            };
            for half in 0..2 {
                let bytes = ((PAD + half * count) * 2) as u64;
                unsafe {
                    s.launch_builder(kernel)
                        .arg(&(base_in + bytes))
                        .arg(&(base_out + bytes))
                        .arg(&(c as i64))
                        .arg(&(t as i64))
                        .launch(crate::backend::cuda::ops::common::flat(count))?;
                }
            }
            Ok(())
        };
        for kernel in [&flat, &tiled] {
            for graph in [false, true] {
                s.memcpy_htod(&vec![GUARD; input.len()], &mut dest)?;
                if graph {
                    crate::backend::cuda::testing::capture(&s, || launch(kernel, false))?
                        .launch()?;
                } else {
                    launch(kernel, false)?;
                }
                ensure!(
                    s.clone_dtoh(&dest)? == expected,
                    "raw transpose mismatch length={length} graph={graph}"
                );
            }
        }
        launch(&flat, true)?;
        ensure!(
            s.clone_dtoh(&dest)? != expected,
            "swapped-axis control escaped length={length}"
        );
        controls += 1;
        ensure!(s.clone_dtoh(&source)? == input, "input guard changed");
    }
    ensure!(controls == 2, "transpose control coverage");
    #[cfg(feature = "cuda")]
    {
        use crate::backend::cuda::Device;
        use crate::backend::cuda::engine::models::music3::syn::Music3Syn;
        use crate::backend::setup::DeviceArchitecture;
        let device = Device::new(0)?;
        let missing =
            std::env::temp_dir().join(format!("ff-music3-syn-absent-{}", std::process::id()));
        for (sm, refused) in [(75, true), (89, false)] {
            let mut d = device.clone();
            d.info.arch = DeviceArchitecture::Cuda(sm);
            let error = format!(
                "{:#}",
                Music3Syn::load(&missing, &d, 86)
                    .err()
                    .ok_or_else(|| anyhow::anyhow!("sm{sm} loaded from missing dir"))?
            );
            ensure!(
                error.contains("requires native BF16 support") == refused,
                "sm{sm}: {error}"
            );
        }
    }
    println!(
        "PASS TRANSPOSE_WORD_TILE lengths=2 stereo=true cases=8 bit_diffs=0 swapped_axes=2 guards=true"
    );
    Ok(())
}
