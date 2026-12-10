use super::*;

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545f4914f6cdd1d)
}

pub(in crate::backend::cuda) fn next_f32_unit(state: &mut u64) -> f32 {
    ((next_u64(state) >> 40) as f32) * (1.0 / 16777216.0)
}

fn invariant_gated_norm(device: &Device) -> Result<()> {
    let rows = crate::plan::linear::MAX_SKINNY_ROWS;
    let (heads, width) = (32usize, 128usize);
    let row_words = heads * width;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let x: Vec<_> = (0..rows * row_words)
        .map(|i| {
            bf16::from_f32(((i * 17 + i / row_words * 71) % 509) as f32 / 128.0 - 254.0 / 128.0)
        })
        .collect();
    let z: Vec<_> = (0..rows * row_words)
        .map(|i| bf16::from_f32(((i * 13 + i / row_words * 37) % 257) as f32 / 128.0 - 1.0))
        .collect();
    let weight: Vec<_> = (0..width)
        .map(|i| bf16::from_f32((i % 127) as f32 / 128.0 + 0.5))
        .collect();
    let xb = s.clone_htod(&x)?;
    let zb = s.clone_htod(&z)?;
    let wb = s.clone_htod(&weight)?;
    let expected = s.alloc_zeros::<bf16>(rows * row_words)?;
    let output = s.clone_htod(&vec![bf16::from_bits(0x7fc1); (rows + 1) * row_words])?;
    let tensor = |buffer: &CudaSlice<bf16>, offset, n| {
        super::super::super::engine::contracts::view(
            buffer,
            s,
            offset,
            [n, heads as u32, width as u32],
            [row_words as u64, width as u64, 1],
        )
    };
    let weight = view(&wb, s, [width as u32], [1])?;
    let (_one, one_meta) = meta(s, 0, 1, 32)?;
    let one = RowDomain {
        meta: one_meta,
        row_base: 0,
        row_capacity: 1,
    };
    device.finish_upload()?;
    for r in 0..rows {
        common.norm.rms_gated(
            s,
            one,
            GatedRmsInput {
                mode: super::super::super::ops::common::GatedRmsMode::SiluBf16,
                x: tensor(&xb, r * row_words, 1)?,
                weight,
                gate: tensor(&zb, r * row_words, 1)?,
            },
            &mut TensorMut(tensor(&expected, r * row_words, 1)?),
            1e-6,
        )?;
    }
    let expected = s.clone_dtoh(&expected)?;
    let mut defects = 0;
    for m in [1u32, 4, rows as u32] {
        let (_metadata, seq) = meta(s, 0, m as i32, 32)?;
        let domain = RowDomain {
            meta: seq,
            row_base: 0,
            row_capacity: m,
        };
        let x = tensor(&xb, 0, m)?;
        let gate = tensor(&zb, 0, m)?;
        let mut y = TensorMut(tensor(&output, 0, m)?);
        let mut execute = || {
            common.norm.rms_gated(
                s,
                domain,
                GatedRmsInput {
                    mode: super::super::super::ops::common::GatedRmsMode::SiluBf16,
                    x,
                    weight,
                    gate,
                },
                &mut y,
                1e-6,
            )
        };
        for graph in [false, true] {
            if graph {
                super::super::super::moe::testing::capture(s, &mut execute)?.launch()?;
            } else {
                execute()?;
            }
            let got = s.clone_dtoh(&output)?;
            let count = m as usize * row_words;
            ensure!(
                got[..count].iter().all(|v| v.is_finite())
                    && got[count..].iter().all(|v| v.to_bits() == 0x7fc1),
                "invariant gated norm finite/tail"
            );
            let mismatches = crate::test_support::bit_diff(&got[..count], &expected[..count]);
            defects += usize::from(mismatches != 0);
            println!(
                "{} INVARIANT_GATED_NORM x=[{m},{heads},{width}] graph={graph} bit_mismatches={mismatches}",
                if mismatches == 0 { "PASS" } else { "DEFECT" }
            );
        }
    }
    let mut wrong = z.clone();
    for r in 1..rows {
        wrong[r * row_words..(r + 1) * row_words].copy_from_slice(&z[..row_words]);
    }
    let wrong = s.clone_htod(&wrong)?;
    let (_metadata, seq) = meta(s, 0, rows as i32, 32)?;
    common.norm.rms_gated(
        s,
        RowDomain {
            meta: seq,
            row_base: 0,
            row_capacity: rows as u32,
        },
        GatedRmsInput {
            mode: super::super::super::ops::common::GatedRmsMode::SiluBf16,
            x: tensor(&xb, 0, rows as u32)?,
            weight,
            gate: tensor(&wrong, 0, rows as u32)?,
        },
        &mut TensorMut(tensor(&output, 0, rows as u32)?),
        1e-6,
    )?;
    let mismatches = s
        .clone_dtoh(&output)?
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(mismatches > 0, "gated norm row0-reuse control escaped");
    println!("PASS INVARIANT_GATED_NORM_CONTROL row0_reuse=true bit_mismatches={mismatches}");
    println!("INVARIANT_GATED_NORM_SUMMARY rows=1..16 eager_graph=true defects={defects}");
    ensure!(defects == 0, "invariant gated norm DEFECT cells={defects}");
    Ok(())
}

#[test]
#[ignore = "requires GPU window and FF_Q38_GPU_WINDOW=granted"]
fn residual_rms_capture_gpu() -> Result<()> {
    use super::super::super::ops::common::ResidualRmsCapture;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    invariant_gated_norm(&device)?;
    let stream = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let common = CommonOpsRef::new(&device.ctx)?;
    let sentinel = bf16::from_f32(-17.0);
    let mut cells = 0;
    let mut controls = 0;
    let mut defects = 0;
    for hidden in [2048usize, 5120] {
        for rows in [1usize, 17, 4096] {
            for mode in [RmsMode::Standard, RmsMode::ZeroCentered] {
                let total = rows + 2;
                let active = if rows == 1 { 1 } else { rows - 1 };
                let (_metadata, sequence) =
                    meta(stream, 7, (active + 1) as i32, (total + 8) as i32)?;
                let domain = RowDomain {
                    meta: sequence,
                    row_base: 1,
                    row_capacity: rows as u32,
                };
                let pattern = |i: usize, layer: usize| {
                    bf16::from_f32((((i + layer * 17) % 257) as f32 - 128.0) / 128.0)
                };
                let addend_host: Vec<_> = (0..total * hidden).map(|i| pattern(i, 3)).collect();
                let residual_host: Vec<_> = (0..total * hidden)
                    .map(|i| bf16::from_f32(((i % 263) as f32 - 131.0) / 256.0))
                    .collect();
                let weight_host: Vec<_> = (0..hidden)
                    .map(|i| bf16::from_f32((i % 251) as f32 / 256.0 + 0.5))
                    .collect();
                let addend = stream.clone_htod(&addend_host)?;
                let weights = stream.clone_htod(&weight_host)?;
                let mut residual = stream.clone_htod(&residual_host)?;
                let baseline = stream.clone_htod(&residual_host)?;
                let mut normalized = stream.clone_htod(&vec![sentinel; total * hidden])?;
                let baseline_normalized = stream.clone_htod(&vec![sentinel; total * hidden])?;
                let mut capture = stream.clone_htod(&vec![sentinel; total * 5 * hidden])?;
                let shape = [total as u32, 1, hidden as u32];
                let strides = [hidden as u64, hidden as u64, 1];
                let addend_view = view(&addend, stream, shape, strides)?;
                let weight_view = view(&weights, stream, [hidden as u32], [1])?;
                let mut residual_view = TensorMut(view(&residual, stream, shape, strides)?);
                let mut normalized_view = TensorMut(view(&normalized, stream, shape, strides)?);
                let mut capture_view = TensorMut(view(
                    &capture,
                    stream,
                    [total as u32, 5, hidden as u32],
                    [(5 * hidden) as u64, hidden as u64, 1],
                )?);
                let baseline_view = TensorMut(view(&baseline, stream, shape, strides)?);
                let mut baseline_output =
                    TensorMut(view(&baseline_normalized, stream, shape, strides)?);
                let options = RmsOptions { mode, eps: 1e-6 };
                let (_one_metadata, one_sequence) = meta(stream, 0, 1, 32)?;
                let one_domain = RowDomain {
                    meta: one_sequence,
                    row_base: 0,
                    row_capacity: 1,
                };
                match mode {
                    RmsMode::ZeroCentered => {
                        let offset = (hidden * std::mem::size_of::<bf16>()) as u64;
                        let rp = baseline_view.0.ptr + offset;
                        let xp = addend_view.ptr + offset;
                        unsafe {
                            stream
                                .launch_builder(&ops.residual)
                                .arg(&rp)
                                .arg(&xp)
                                .arg(&((rows * hidden) as i32))
                                .launch(super::super::super::ops::common::flat(rows * hidden))?;
                        }
                        for row in 1..=active {
                            let offset = (row * hidden * size_of::<bf16>()) as u64;
                            // SAFETY: each retained row is inside the original dense allocation.
                            let (input, mut output) = unsafe {
                                (
                                    Tensor::new(
                                        baseline_view.0.ptr + offset,
                                        [1, 1, hidden as u32],
                                        strides,
                                        (hidden * 2) as u64,
                                    )?,
                                    TensorMut(Tensor::new(
                                        baseline_output.0.ptr + offset,
                                        [1, 1, hidden as u32],
                                        strides,
                                        (hidden * 2) as u64,
                                    )?),
                                )
                            };
                            common.norm.rms_with(
                                stream,
                                one_domain,
                                input,
                                weight_view,
                                &mut output,
                                options,
                            )?;
                        }
                    }
                    RmsMode::Standard | RmsMode::Unrounded => {
                        for row in 1..=active {
                            let offset = (row * hidden * size_of::<bf16>()) as u64;
                            let rp = baseline_view.0.ptr + offset;
                            let xp = addend_view.ptr + offset;
                            let yp = baseline_output.0.ptr + offset;
                            // SAFETY: pointers cover this one row in the preallocated baseline buffers.
                            unsafe {
                                stream
                                    .launch_builder(&ops.add_norm)
                                    .arg(&xp)
                                    .arg(&rp)
                                    .arg(&weight_view.ptr)
                                    .arg(&yp)
                                    .arg(&rp)
                                    .arg(&1i32)
                                    .arg(&(hidden as i32))
                                    .arg(&options.eps)
                                    .launch(grid(1, 256))?;
                            }
                        }
                    }
                }
                let mut launch = || {
                    ops.add_rmsnorm_capture(
                        stream,
                        Some(domain),
                        ResidualRmsCapture {
                            input: ResidualRmsInput {
                                x: &mut residual_view,
                                residual: addend_view,
                                weight: weight_view,
                            },
                            capture: &mut capture_view,
                            slot: 2,
                        },
                        &mut normalized_view,
                        options,
                    )
                };
                launch()?;
                stream.synchronize()?;
                let expected_residual = stream.clone_dtoh(&baseline)?;
                let expected_normalized = stream.clone_dtoh(&baseline_normalized)?;
                let actual_residual = stream.clone_dtoh(&residual)?;
                let actual_normalized = stream.clone_dtoh(&normalized)?;
                let actual_capture = stream.clone_dtoh(&capture)?;
                let check = |name: &str, actual: &[bf16], expected: &[bf16]| -> Result<usize> {
                    ensure!(
                        actual.len() == expected.len(),
                        "capture comparison shape {name}"
                    );
                    ensure!(
                        actual
                            .iter()
                            .chain(expected)
                            .all(|x| x.to_f32().is_finite()),
                        "non-finite capture comparison {name} hidden={hidden} rows={rows} mode={mode:?}"
                    );
                    let mismatch = crate::test_support::bit_diff(actual, expected);
                    if mismatch != 0 {
                        println!(
                            "DEFECT CAPTURE_OP hidden={hidden} rows={rows} mode={mode:?} value={name} bit_mismatches={mismatch} bound=0"
                        );
                    }
                    Ok(usize::from(mismatch != 0))
                };
                let cell_before = defects;
                if matches!(mode, RmsMode::ZeroCentered) {
                    common.norm.rms_with(
                        stream,
                        domain,
                        baseline_view.0,
                        weight_view,
                        &mut baseline_output,
                        options,
                    )?;
                    defects += check(
                        "batch_rms_vs_M1",
                        &stream.clone_dtoh(&baseline_normalized)?,
                        &expected_normalized,
                    )?;
                }
                defects += check("residual", &actual_residual, &expected_residual)?;
                defects += check("normalization", &actual_normalized, &expected_normalized)?;
                let mut expected_capture = vec![sentinel; total * 5 * hidden];
                for row in 1..=active {
                    let offset = row * 5 * hidden + 2 * hidden;
                    expected_capture[offset..offset + hidden]
                        .copy_from_slice(&expected_residual[row * hidden..(row + 1) * hidden]);
                }
                defects += check("capture_layout", &actual_capture, &expected_capture)?;
                let graph = super::super::super::moe::testing::capture(stream, &mut launch)?;
                stream.memcpy_htod(&residual_host, &mut residual)?;
                stream.memcpy_htod(&vec![sentinel; total * hidden], &mut normalized)?;
                stream.memcpy_htod(&vec![sentinel; total * 5 * hidden], &mut capture)?;
                graph.launch()?;
                stream.synchronize()?;
                defects += check(
                    "graph_residual",
                    &stream.clone_dtoh(&residual)?,
                    &expected_residual,
                )?;
                defects += check(
                    "graph_normalization",
                    &stream.clone_dtoh(&normalized)?,
                    &expected_normalized,
                )?;
                defects += check(
                    "graph_capture",
                    &stream.clone_dtoh(&capture)?,
                    &expected_capture,
                )?;
                if rows == 17 {
                    let wrong: Vec<_> = (0..total * hidden).map(|i| pattern(i, 4)).collect();
                    let wrong = stream.clone_htod(&wrong)?;
                    stream.memcpy_htod(&residual_host, &mut residual)?;
                    let wrong_view = view(&wrong, stream, shape, strides)?;
                    ops.add_rmsnorm_capture(
                        stream,
                        Some(domain),
                        ResidualRmsCapture {
                            input: ResidualRmsInput {
                                x: &mut residual_view,
                                residual: wrong_view,
                                weight: weight_view,
                            },
                            capture: &mut capture_view,
                            slot: 2,
                        },
                        &mut normalized_view,
                        options,
                    )?;
                    stream.synchronize()?;
                    let wrong_capture = stream.clone_dtoh(&capture)?;
                    ensure!(
                        wrong_capture.iter().all(|x| x.to_f32().is_finite()),
                        "non-finite wrong-layer capture control"
                    );
                    let mismatch = crate::test_support::bit_diff(&wrong_capture, &expected_capture);
                    defects += usize::from(mismatch == 0);
                    println!(
                        "CAPTURE_WRONG_LAYER hidden={hidden} rows={rows} mode={mode:?} bit_mismatches={mismatch} {}",
                        if mismatch > 0 { "PASS" } else { "DEFECT" }
                    );
                    controls += 1;
                }
                println!(
                    "CAPTURE_OP hidden={hidden} rows={rows} active={active} taps=5 mode={mode:?} residual/norm/capture/graph_bits {}",
                    if defects == cell_before {
                        "PASS"
                    } else {
                        "DEFECT"
                    }
                );
                cells += 1;
            }
        }
    }
    println!(
        "RESIDUAL_RMS_CAPTURE cells={cells} wrong_layer_controls={controls} graph_replays={cells} defects={defects} {}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "capture candidate has {defects} defects");
    Ok(())
}
