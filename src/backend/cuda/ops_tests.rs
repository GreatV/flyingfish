use super::*;
use anyhow::ensure;

#[test]
#[ignore = "GPU window; FF_Q38_GPU_WINDOW=granted required"]
fn norm_unrounded_and_sigmoid_dispatch_gpu() -> Result<()> {
    use super::super::contracts::view;
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let device = super::super::Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut cases = 0;
    for width in [512usize, 1280, 5120] {
        for rows in [1usize, 3] {
            let pattern = |count, phase| -> Vec<bf16> {
                (0..count)
                    .map(|i| bf16::from_f32(((i * 37 + phase) % 251) as f32 / 64.0 - 2.0))
                    .collect()
            };
            let input = pattern(rows * width, 11);
            let weight = pattern(width, 17);
            let gate = pattern(rows * width, 83);
            let w = s.clone_htod(&weight)?;
            let z = s.clone_htod(&gate)?;
            let metadata = s.clone_htod(&[0i32, rows as i32, rows as i32, 16, 0, 0, 0, 0])?;
            let domain = RowDomain {
                meta: super::super::contracts::SeqRef {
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
                        let sum: f32 = values.iter().map(|v| v.to_f32() * v.to_f32()).sum();
                        let inv = (sum / width as f32 + 1e-6).sqrt().recip();
                        for col in 0..width {
                            let index = row * width + col;
                            let ungated = (values[col].to_f32() * inv) * weight[col].to_f32();
                            let expected = if sigmoid {
                                ungated / (1.0 + (-gate[index].to_f32()).exp())
                            } else {
                                ungated
                            };
                            let bound = expected.abs() * (1.0 / 256.0 + gamma) + f32::MIN_POSITIVE;
                            outside += usize::from(
                                !got[index].is_finite()
                                    || (got[index].to_f32() - expected).abs() > bound,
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

#[test]
#[ignore = "GPU window; FF_Q38_GPU_WINDOW=granted required"]
fn lm_head_f32_matches_fp64_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let device = super::super::Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    for (vocab, hidden) in [(129_280usize, 5120usize), (150_144, 2048)] {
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
        s.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        ops.lm_head_f32(s, &x.as_view(), &w, &mut logits)?;
        let graph = s
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .context("empty FP32 head graph")?;
        graph.launch()?;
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

#[test]
#[ignore = "GPU window; FF_Q38_GPU_WINDOW=granted required"]
fn argmax_f32_covers_all_launch_warps_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let device = super::super::Device::new(0)?;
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
