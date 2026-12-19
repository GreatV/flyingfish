use super::*;

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545f4914f6cdd1d)
}

pub(in crate::backend::gpu) fn next_f32_unit(state: &mut u64) -> f32 {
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
        crate::backend::gpu::contracts::view(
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
                mode: crate::backend::gpu::ops::common::GatedRmsMode::SiluBf16,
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
                    mode: crate::backend::gpu::ops::common::GatedRmsMode::SiluBf16,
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
                crate::backend::gpu::testing::capture(s, &mut execute)?.launch()?;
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
            mode: crate::backend::gpu::ops::common::GatedRmsMode::SiluBf16,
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
    use crate::backend::gpu::ops::common::ResidualRmsCapture;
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
                                .launch(crate::backend::gpu::ops::common::flat(rows * hidden))?;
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
                let graph = crate::backend::gpu::testing::capture(stream, &mut launch)?;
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

#[derive(Clone, Copy)]
struct Q38NormCall {
    x: u64,
    w: u64,
    z: u64,
    y: u64,
    meta: u64,
    mode: i32,
    width: u32,
    heads: u32,
    rows: u32,
    block: u32,
    grid_x: u32,
}

fn launch_q38_norm(
    s: &Arc<CudaStream>,
    f: &crate::backend::gpu::CudaFunction,
    call: Q38NormCall,
) -> Result<()> {
    let Q38NormCall {
        x,
        w,
        z,
        y,
        meta,
        mode,
        width,
        heads,
        rows,
        block,
        grid_x,
    } = call;
    let row_base = 0u32;
    let xs0 = u64::from(width);
    let xs1 = u64::from(width);
    let one = 1u64;
    let eps = 1e-6f32;
    unsafe {
        s.launch_builder(f)
            .arg(&x)
            .arg(&w)
            .arg(&z)
            .arg(&y)
            .arg(&meta)
            .arg(&row_base)
            .arg(&rows)
            .arg(&heads)
            .arg(&width)
            .arg(&xs0)
            .arg(&xs1)
            .arg(&one)
            .arg(&xs0)
            .arg(&xs1)
            .arg(&one)
            .arg(&xs0)
            .arg(&xs1)
            .arg(&one)
            .arg(&mode)
            .arg(&eps)
            .launch(crate::backend::gpu::LaunchConfig {
                grid_dim: (grid_x, 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    s.synchronize().context("synchronize q38_norm launch")
}

#[cfg(feature = "cuda")]
fn q38_norm_vec5120_guard_child(mode: &str) -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "q38_common")?;
    let vec = module.load_function("q38_norm_vec5120")?;
    let width = 5120usize;
    let x = s.alloc_zeros::<bf16>(width)?;
    let w = s.alloc_zeros::<bf16>(width)?;
    let z = s.alloc_zeros::<bf16>(width)?;
    let y = s.alloc_zeros::<bf16>(width)?;
    let (_meta_buf, meta_ref) = meta(s, 0, 1, 8)?;
    let xp = x.device_ptr(s).0;
    let wp = w.device_ptr(s).0;
    let zp = z.device_ptr(s).0;
    let yp = y.device_ptr(s).0;
    let mp = meta_ref.ptr;
    let (block, grid, x_arg, width_arg, heads, rows_cap, mode_arg) = match mode {
        "vec-block" => (128u32, 1u32, xp, 5120u32, 1u32, 1u32, 1i32),
        "vec-align" => (256, 1, xp + 2, 5120, 1, 1, 1),
        "vec-width" => (256, 1, xp, 5112, 1, 1, 1),
        "vec-mode" => (256, 1, xp, 5120, 1, 1, 0),
        "vec-shape" => (256, 1, xp, 5120, 1, 2, 1),
        _ => (256, 2, xp, 5120, 1, 1, 1),
    };
    let outcome = launch_q38_norm(
        s,
        &vec,
        Q38NormCall {
            x: x_arg,
            w: wp,
            z: zp,
            y: yp,
            meta: mp,
            mode: mode_arg,
            width: width_arg,
            heads,
            rows: rows_cap,
            block,
            grid_x: grid,
        },
    );
    match outcome {
        Err(err) if crate::backend::gpu::testing::is_device_trap(&err) => std::process::exit(3),
        Err(err) => Err(err),
        Ok(()) => anyhow::bail!("q38_norm_vec5120 guard {mode} did not trap"),
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn q38_norm_vec5120_bitwise_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let width = 5120usize;
    let module = cubin::module(&device.ctx, "q38_common")?;
    let old = module.load_function("q38_norm")?;
    let new = module.load_function("q38_norm_vec5120")?;
    let (_meta_buf, meta_ref) = meta(s, 0, 1, 8)?;
    let mp = meta_ref.ptr;
    let xh: Vec<_> = (0..width)
        .map(|i| bf16::from_f32((((i * 37 + 11) % 509) as f32 - 254.0) / 128.0))
        .collect();
    let zh: Vec<_> = (0..width)
        .map(|i| bf16::from_f32((((i * 29 + 7) % 257) as f32 - 128.0) / 256.0))
        .collect();
    let wh: Vec<_> = (0..width)
        .map(|i| bf16::from_f32(0.5 + ((i * 17 + 5) % 101) as f32 / 128.0))
        .collect();
    let zb = s.clone_htod(&zh)?;
    let wb = s.clone_htod(&wh)?;
    let common = CommonOpsRef::new(&device.ctx)?;
    let domain = RowDomain {
        meta: meta_ref,
        row_base: 0,
        row_capacity: 1,
    };
    let wp = wb.device_ptr(s).0;
    let zp = zb.device_ptr(s).0;
    let mut checked = 0usize;
    for mode in [1i32, 4] {
        let yo = s.alloc_zeros::<bf16>(width)?;
        let yn = s.alloc_zeros::<bf16>(width)?;
        let yh = s.alloc_zeros::<bf16>(width)?;
        let xo = s.clone_htod(&xh)?;
        let xn = s.clone_htod(&xh)?;
        launch_q38_norm(
            s,
            &old,
            Q38NormCall {
                x: xo.device_ptr(s).0,
                w: wp,
                z: if mode == 4 { zp } else { 0 },
                y: yo.device_ptr(s).0,
                meta: mp,
                mode,
                width: width as u32,
                heads: 1,
                rows: 1,
                block: 256,
                grid_x: 1,
            },
        )?;
        launch_q38_norm(
            s,
            &new,
            Q38NormCall {
                x: xn.device_ptr(s).0,
                w: wp,
                z: if mode == 4 { zp } else { 0 },
                y: yn.device_ptr(s).0,
                meta: mp,
                mode,
                width: width as u32,
                heads: 1,
                rows: 1,
                block: 256,
                grid_x: 1,
            },
        )?;
        let xhb = s.clone_htod(&xh)?;
        let xv = view(
            &xhb,
            s,
            [1, 1, width as u32],
            [width as u64, width as u64, 1],
        )?;
        let zv = view(
            &zb,
            s,
            [1, 1, width as u32],
            [width as u64, width as u64, 1],
        )?;
        let wv = view(&wb, s, [width as u32], [1])?;
        let mut yv = TensorMut(view(
            &yh,
            s,
            [1, 1, width as u32],
            [width as u64, width as u64, 1],
        )?);
        if mode == 1 {
            common.norm.rms_with(
                s,
                domain,
                xv,
                wv,
                &mut yv,
                RmsOptions {
                    mode: RmsMode::ZeroCentered,
                    eps: 1e-6,
                },
            )?;
        } else {
            let mut xv_mut = TensorMut(xv);
            common.norm.rms_add_with(
                s,
                domain,
                ResidualRmsInput {
                    x: &mut xv_mut,
                    residual: zv,
                    weight: wv,
                },
                &mut yv,
                RmsOptions {
                    mode: RmsMode::ZeroCentered,
                    eps: 1e-6,
                },
            )?;
        }
        let old_out = s.clone_dtoh(&yo)?;
        let new_out = s.clone_dtoh(&yn)?;
        let host_out = s.clone_dtoh(&yh)?;
        let old_new = crate::test_support::bit_diff(&old_out, &new_out);
        let new_host = crate::test_support::bit_diff(&new_out, &host_out);
        ensure!(
            old_new == 0 && new_host == 0,
            "q38_norm_vec5120 mode={mode} old_new={old_new} new_host={new_host}"
        );
        checked += width;
        // Tail-vector signal control: only the final uint4 group differs.
        let mut tail = xh.clone();
        tail[width - 8..].fill(bf16::from_f32(1.75));
        let xt_old = s.clone_htod(&tail)?;
        let xt_new = s.clone_htod(&tail)?;
        let yt_old = s.alloc_zeros::<bf16>(width)?;
        let yt_new = s.alloc_zeros::<bf16>(width)?;
        launch_q38_norm(
            s,
            &old,
            Q38NormCall {
                x: xt_old.device_ptr(s).0,
                w: wp,
                z: if mode == 4 { zp } else { 0 },
                y: yt_old.device_ptr(s).0,
                meta: mp,
                mode,
                width: width as u32,
                heads: 1,
                rows: 1,
                block: 256,
                grid_x: 1,
            },
        )?;
        launch_q38_norm(
            s,
            &new,
            Q38NormCall {
                x: xt_new.device_ptr(s).0,
                w: wp,
                z: if mode == 4 { zp } else { 0 },
                y: yt_new.device_ptr(s).0,
                meta: mp,
                mode,
                width: width as u32,
                heads: 1,
                rows: 1,
                block: 256,
                grid_x: 1,
            },
        )?;
        let tail_old = s.clone_dtoh(&yt_old)?;
        let tail_new = s.clone_dtoh(&yt_new)?;
        ensure!(
            crate::test_support::bit_diff(&tail_old, &tail_new) == 0
                && crate::test_support::bit_diff(&tail_old, &old_out) > 0,
            "q38_norm_vec5120 tail control mode={mode}"
        );
        let mut wrong_w = wh.clone();
        wrong_w[width - 1] = bf16::from_f32(3.0);
        let ww = s.clone_htod(&wrong_w)?;
        let xw = s.clone_htod(&xh)?;
        let yw = s.alloc_zeros::<bf16>(width)?;
        launch_q38_norm(
            s,
            &new,
            Q38NormCall {
                x: xw.device_ptr(s).0,
                w: ww.device_ptr(s).0,
                z: if mode == 4 { zp } else { 0 },
                y: yw.device_ptr(s).0,
                meta: mp,
                mode,
                width: width as u32,
                heads: 1,
                rows: 1,
                block: 256,
                grid_x: 1,
            },
        )?;
        let wrong_out = s.clone_dtoh(&yw)?;
        ensure!(
            crate::test_support::bit_diff(&wrong_out, &new_out) > 0,
            "q38_norm_vec5120 wrong-weight control mode={mode}"
        );
        if mode == 4 {
            let mut wrong_z = zh.clone();
            wrong_z[width - 8] = bf16::from_f32(1.5);
            let zw = s.clone_htod(&wrong_z)?;
            let xz = s.clone_htod(&xh)?;
            let yz = s.alloc_zeros::<bf16>(width)?;
            launch_q38_norm(
                s,
                &new,
                Q38NormCall {
                    x: xz.device_ptr(s).0,
                    w: wp,
                    z: zw.device_ptr(s).0,
                    y: yz.device_ptr(s).0,
                    meta: mp,
                    mode,
                    width: width as u32,
                    heads: 1,
                    rows: 1,
                    block: 256,
                    grid_x: 1,
                },
            )?;
            let wrong_z_out = s.clone_dtoh(&yz)?;
            ensure!(
                crate::test_support::bit_diff(&wrong_z_out, &new_out) > 0,
                "q38_norm_vec5120 wrong-residual control"
            );
        }
    }
    eprintln!(
        "PASS Q38_NORM_VEC5120 elements={checked} modes=1,4 old_new=0 host=0 controls=tail+weight+residual"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn q38_norm_vec5120_guard_traps_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    if let Ok(mode) = std::env::var("FF_Q38_NORM_GUARD") {
        return q38_norm_vec5120_guard_child(&mode);
    }
    for mode in [
        "vec-block",
        "vec-align",
        "vec-width",
        "vec-mode",
        "vec-shape",
        "vec-grid",
    ] {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "q38_norm_vec5120_guard_traps_gpu",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(crate::test_support::GPU_WINDOW, "granted")
            .env("FF_Q38_NORM_GUARD", mode)
            .status()?;
        ensure!(
            status.code() == Some(3),
            "q38_norm_vec5120 guard {mode} child exit {:?} != 3",
            status.code()
        );
        println!("PASS Q38_NORM_GUARD mode={mode} child_exit=3");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window and FF_Q38_GPU_WINDOW=granted"]
fn q38_norm_prefill5120_bitwise_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let generic = cubin::module(&device.ctx, "q38_common")?.load_function("q38_norm")?;
    let common = CommonOpsRef::new(&device.ctx)?;
    let (rows, width) = (19u32, 5120u32);
    let (_metadata, sequence) = meta(s, 0, 18, 19)?;
    let domain = RowDomain {
        meta: sequence,
        row_base: 0,
        row_capacity: rows,
    };
    let shape = [rows, 1, width];
    let strides = [u64::from(width), u64::from(width), 1];
    let pattern = |n: u32, shift: u32| {
        (0..n)
            .map(|i| bf16::from_f32((((i * 37 + shift) % 509) as f32 - 254.0) / 128.0))
            .collect::<Vec<_>>()
    };
    let x = pattern(rows * width, 11);
    let z = s.clone_htod(&pattern(rows * width, 27))?;
    let mut weights = pattern(width, 19);
    let w = s.clone_htod(&weights)?;
    weights[width as usize - 1] = bf16::from_f32(3.0);
    let wrong = s.clone_htod(&weights)?;
    let sentinel = vec![bf16::from_f32(-17.0); x.len()];
    let options = RmsOptions {
        mode: RmsMode::ZeroCentered,
        eps: 1e-6,
    };
    for mode in [1, 4] {
        let base = s.clone_htod(&x)?;
        let out = s.clone_htod(&sentinel)?;
        launch_q38_norm(
            s,
            &generic,
            Q38NormCall {
                x: base.device_ptr(s).0,
                w: w.device_ptr(s).0,
                z: if mode == 4 { z.device_ptr(s).0 } else { 0 },
                y: out.device_ptr(s).0,
                meta: sequence.ptr,
                mode,
                width,
                heads: 1,
                rows,
                block: 256,
                grid_x: rows.div_ceil(4),
            },
        )?;
        let expected = s.clone_dtoh(&out)?;
        let residual = s.clone_dtoh(&base)?;
        let end = 18 * width as usize;
        ensure!(
            expected[end..] == sentinel[end..] && residual[end..] == x[end..],
            "inactive row modified"
        );
        for (weight, control) in [(&w, false), (&wrong, true)] {
            let input = s.clone_htod(&x)?;
            let output = s.clone_htod(&sentinel)?;
            let xv = view(&input, s, shape, strides)?;
            let wv = view(weight, s, [width], [1])?;
            let mut yv = TensorMut(view(&output, s, shape, strides)?);
            if mode == 1 {
                common.norm.rms_with(s, domain, xv, wv, &mut yv, options)?;
            } else {
                common.norm.rms_add_with(
                    s,
                    domain,
                    ResidualRmsInput {
                        x: &mut TensorMut(xv),
                        residual: view(&z, s, shape, strides)?,
                        weight: wv,
                    },
                    &mut yv,
                    options,
                )?;
            }
            s.synchronize()?;
            let y = s.clone_dtoh(&output)?;
            let updated = s.clone_dtoh(&input)?;
            ensure!(
                updated
                    .iter()
                    .zip(&residual)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "residual mode {mode}"
            );
            let mut changed = 0;
            for (i, (a, b)) in y.iter().zip(&expected).enumerate() {
                if a.to_bits() != b.to_bits() {
                    ensure!(
                        control && i < end && (i + 1).is_multiple_of(width as usize),
                        "norm mode {mode} at {i}"
                    );
                    changed += 1;
                }
            }
            ensure!(!control || changed > 0, "weight control mode {mode}");
        }
    }
    Ok(())
}
