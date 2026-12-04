use super::*;
use crate::backend::gpu::contracts::{TensorMut, view};

fn fp64_product(blas: &Blas, shape: LinearShape, w: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    let s = &blas.stream;
    let a = s.clone_htod(w)?;
    let b = s.clone_htod(x)?;
    let mut c = s.alloc_zeros::<f64>(shape.rows * shape.output)?;
    let (ap, _a) = a.device_ptr(s);
    let (bp, _b) = b.device_ptr(s);
    let (cp, _c) = c.device_ptr_mut(s);
    let (alpha, beta) = (1f64, 0f64);
    unsafe {
        check(
            hipblasGemmEx(
                blas.handles.handle,
                112,
                111,
                shape.output as i32,
                shape.rows as i32,
                shape.input as i32,
                (&alpha as *const f64).cast(),
                ap as *const c_void,
                1,
                shape.input as i32,
                bp as *const c_void,
                1,
                shape.input as i32,
                (&beta as *const f64).cast(),
                cp as Handle,
                1,
                shape.output as i32,
                7,
                160,
            ),
            "HIP audit FP64 product",
        )?;
    }
    let result = s.clone_dtoh(&c)?;
    for row in [0, shape.rows / 2, shape.rows - 1] {
        for col in [0, shape.output / 2, shape.output - 1] {
            let pairs = w[col * shape.input..(col + 1) * shape.input]
                .iter()
                .zip(&x[row * shape.input..(row + 1) * shape.input]);
            let (sum, magnitude) = pairs.fold((0.0, 0.0), |(sum, mag), (a, b)| {
                (sum + a * b, mag + (a * b).abs())
            });
            let nu = shape.input as f64 * 2f64.powi(-53);
            ensure!(
                (result[row * shape.output + col] - sum).abs() <= 2.0 * nu / (1.0 - nu) * magnitude,
                "Runner FAIL FP64 product disagrees with independent CPU dot"
            );
        }
    }
    Ok(result)
}

fn interval_distance(dot: f64, value: f32, bf16_output: bool) -> f64 {
    if !bf16_output {
        return (dot - f64::from(value)).abs();
    }
    let bits = bf16::from_f32(value).to_bits();
    let (below, above) = if value == 0.0 {
        (
            -f64::from(bf16::from_bits(1).to_f32()),
            f64::from(bf16::from_bits(1).to_f32()),
        )
    } else {
        let (lo, hi) = if value > 0.0 {
            (bits - 1, bits + 1)
        } else {
            (bits + 1, bits - 1)
        };
        (
            f64::from(bf16::from_bits(lo).to_f32()),
            f64::from(bf16::from_bits(hi).to_f32()),
        )
    };
    let lo = (below + f64::from(value)) * 0.5;
    let hi = (above + f64::from(value)) * 0.5;
    (lo - dot).max(dot - hi).max(0.0)
}

fn audit(
    blas: &Blas,
    shape: LinearShape,
    operands: [&[f32]; 2],
    actual: &[f32],
    bf16_output: bool,
) -> Result<usize> {
    let [w, x] = operands.map(|values| values.iter().copied().map(f64::from).collect::<Vec<_>>());
    let dot = fp64_product(blas, shape, &w, &x)?;
    let sums = fp64_product(
        blas,
        shape,
        &w.iter().map(|v| v.abs()).collect::<Vec<_>>(),
        &x.iter().map(|v| v.abs()).collect::<Vec<_>>(),
    )?;
    let nu = shape.input as f64 * 2f64.powi(-24);
    let gamma = nu / (1.0 - nu);
    let mut outside = 0;
    let mut mutant = 0;
    for (index, ((value, exact), magnitude)) in actual.iter().zip(&dot).zip(&sums).enumerate() {
        ensure!(
            value.is_finite() && exact.is_finite() && magnitude.is_finite(),
            "Runner FAIL audit nonfinite value"
        );
        outside += usize::from(interval_distance(*exact, *value, bf16_output) > gamma * magnitude);
        let wrong = actual[(index + shape.output) % actual.len()];
        mutant += usize::from(interval_distance(*exact, wrong, bf16_output) > gamma * magnitude);
    }
    println!(
        "HIP_OWN_OPERAND_FP64 shape=[{},{},{}] bf16_output={bf16_output} entries={} outside={outside} gamma_K={gamma} row_mutant_outside={mutant}",
        shape.rows,
        shape.output,
        shape.input,
        actual.len()
    );
    if shape.rows > 1 {
        ensure!(
            mutant > 0,
            "Runner FAIL own-operand row mutant was not detected"
        );
    }
    Ok(outside)
}

fn fixture(count: usize, seed: usize, bf16_input: bool) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let v = ((i * seed % 4099) as f32 - 2049.0) / 719.0;
            let v = if i % 17 == 3 { v * 1_048_576.0 } else { v };
            if bf16_input {
                bf16::from_f32(v).to_f32()
            } else {
                v
            }
        })
        .collect()
}

#[test]
#[ignore = "authorized HIP window; production projection shapes and own-operand FP64 bounds"]
fn linear_own_operand_fp64_gpu() -> Result<()> {
    let device = crate::backend::cuda::Device::new(0)?;
    let s = &device.stream;
    let mut blas = Blas::new(s.clone())?;
    let mut cells = 0;
    let mut defects = 0;
    for (bf16_input, geometry) in [
        (
            true,
            &[
                (1024, 588),
                (4096, 1024),
                (1024, 2048),
                (6144, 1024),
                (1024, 3072),
            ][..],
        ),
        (
            false,
            &[(1536, 1024), (1536, 1536), (256, 1536), (1, 256)][..],
        ),
    ] {
        for &(output, input) in geometry {
            for rows in [551, 2040] {
                let shape = LinearShape {
                    rows,
                    output,
                    input,
                };
                let w = fixture(output * input, 37, bf16_input);
                let x = fixture(rows * input, 53, bf16_input);
                let actual = if bf16_input {
                    let dw =
                        s.clone_htod(&w.iter().map(|v| bf16::from_f32(*v)).collect::<Vec<_>>())?;
                    let dx =
                        s.clone_htod(&x.iter().map(|v| bf16::from_f32(*v)).collect::<Vec<_>>())?;
                    let mut dy = s.alloc_zeros::<bf16>(rows * output)?;
                    if input == 588 {
                        let bias = s.alloc_zeros::<bf16>(output)?;
                        let bias = view(&bias, s, 0, [output as u32], [1])?;
                        blas.prepare_biased(
                            rows as u32,
                            output as u32,
                            input as u32,
                            bias,
                            LinearBiasMode::AfterOutputRound,
                        )?;
                        blas.linear_biased(
                            view(&dw, s, 0, [output as u32, input as u32], [input as u64, 1])?,
                            bias,
                            view(&dx, s, 0, [rows as u32, input as u32], [input as u64, 1])?,
                            &mut TensorMut(view(
                                &dy,
                                s,
                                0,
                                [rows as u32, output as u32],
                                [output as u64, 1],
                            )?),
                            LinearBiasMode::AfterOutputRound,
                        )?;
                        println!(
                            "HIP_AUDIT_PATCH shape={shape:?} compute=FP32 output=FP32 bias=AfterOutputRound zero_bias=true"
                        );
                    } else {
                        let choice = blas.prepare_choice(shape, None, None)?;
                        println!("HIP_AUDIT_CHOICE {}", serde_json::to_string(&choice)?);
                        blas.linear_with_bias(shape, None, &dw, &dx, &mut dy)?;
                    }
                    s.clone_dtoh(&dy)?
                        .into_iter()
                        .map(bf16::to_f32)
                        .collect::<Vec<_>>()
                } else {
                    fp32_cell(&blas, shape, &w, &x)?
                };
                defects += audit(&blas, shape, [&w, &x], &actual, bf16_input)?;
                cells += 1;
            }
        }
    }
    let shape = LinearShape {
        rows: 1,
        output: 256,
        input: 1536,
    };
    let w = fixture(shape.output * shape.input, 37, false);
    let x = fixture(shape.input, 53, false);
    let actual = fp32_cell(&blas, shape, &w, &x)?;
    defects += audit(&blas, shape, [&w, &x], &actual, false)?;
    cells += 1;
    println!(
        "HIP_LINEAR_AUDIT cells={cells} defects={defects} limits=gamma_K_sum_abs_products frozen=true"
    );
    ensure!(
        defects == 0,
        "DEFECT HIP own-operand FP64 audit entries={defects}"
    );
    Ok(())
}

fn fp32_cell(blas: &Blas, shape: LinearShape, w: &[f32], x: &[f32]) -> Result<Vec<f32>> {
    let s = &blas.stream;
    let dw = s.clone_htod(w)?;
    let dx = s.clone_htod(x)?;
    let dy = s.alloc_zeros::<f32>(shape.rows * shape.output)?;
    let weight = view(
        &dw,
        s,
        0,
        [shape.output as u32, shape.input as u32],
        [shape.input as u64, 1],
    )?;
    let input = view(
        &dx,
        s,
        0,
        [shape.rows as u32, shape.input as u32],
        [shape.input as u64, 1],
    )?;
    let mut output = TensorMut(view(
        &dy,
        s,
        0,
        [shape.rows as u32, shape.output as u32],
        [shape.output as u64, 1],
    )?);
    blas.linear_f32(weight, input, &mut output)?;
    let eager = s.clone_dtoh(&dy)?;
    let capture = s.begin_capture()?;
    blas.linear_f32(weight, input, &mut output)?;
    let graph = capture.finish()?;
    for _ in 0..2 {
        graph.launch()?;
        let replay = s.clone_dtoh(&dy)?;
        ensure!(
            eager
                .iter()
                .zip(replay)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "DEFECT FP32 graph/repeat bits"
        );
    }
    Ok(eager)
}

#[test]
#[ignore = "authorized HIP window; H3 BLAS parity and hipBLASLt plan controls"]
fn rocm_blas_parity_gpu() -> Result<()> {
    let device = crate::backend::cuda::Device::new(0)?;
    let s = &device.stream;
    let blas = Blas::new(s.clone())?;

    // 1) linear_bf16 & linear_bf16_to_f32 (including pitched x/y) vs FP64 reference + graph capture
    for &(rows, output, input, x_ld, y_ld) in &[
        (1usize, 128usize, 256usize, 256usize, 128usize),
        (19, 192, 320, 384, 256),
    ] {
        let w_f32 = fixture(output * input, 29, true);
        let x_pad_f32 = fixture(rows * x_ld, 47, true);
        let dw = s.clone_htod(&w_f32.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>())?;
        let dx = s.clone_htod(
            &x_pad_f32
                .iter()
                .map(|&v| bf16::from_f32(v))
                .collect::<Vec<_>>(),
        )?;
        let mut x_logical = vec![0.0f64; rows * input];
        for r in 0..rows {
            for c in 0..input {
                x_logical[r * input + c] = f64::from(x_pad_f32[r * x_ld + c]);
            }
        }
        let w_f64: Vec<f64> = w_f32.iter().map(|&v| f64::from(v)).collect();
        let shape = LinearShape {
            rows,
            output,
            input,
        };
        let exact = fp64_product(&blas, shape, &w_f64, &x_logical)?;

        let w_t = view(&dw, s, 0, [output as u32, input as u32], [input as u64, 1])?;
        let x_t = view(&dx, s, 0, [rows as u32, input as u32], [x_ld as u64, 1])?;
        let dy_bf16 = s.alloc_zeros::<bf16>(rows * y_ld)?;
        let mut y_bf16 = TensorMut(view(
            &dy_bf16,
            s,
            0,
            [rows as u32, output as u32],
            [y_ld as u64, 1],
        )?);
        blas.linear_bf16(w_t, x_t, &mut y_bf16)?;
        let got_bf16 = s.clone_dtoh(&dy_bf16)?;

        let dy_f32 = s.alloc_zeros::<f32>(rows * y_ld)?;
        let mut y_f32 = TensorMut(view(
            &dy_f32,
            s,
            0,
            [rows as u32, output as u32],
            [y_ld as u64, 1],
        )?);
        blas.linear_bf16_to_f32(w_t, x_t, &mut y_f32)?;
        let got_f32 = s.clone_dtoh(&dy_f32)?;

        let capture = s.begin_capture()?;
        blas.linear_bf16(w_t, x_t, &mut y_bf16)?;
        let graph = capture.finish()?;
        graph.launch()?;
        let graph_bf16 = s.clone_dtoh(&dy_bf16)?;

        for r in 0..rows {
            for o in 0..output {
                let ref_val = exact[r * output + o];
                let mag: f64 = (0..input)
                    .map(|k| (w_f64[o * input + k] * x_logical[r * input + k]).abs())
                    .sum();
                let nu = input as f64 * 2f64.powi(-24);
                let f32_tol = (nu / (1.0 - nu)) * mag + 1e-6;
                let b = got_bf16[r * y_ld + o];
                let f = got_f32[r * y_ld + o];
                ensure!(
                    b == graph_bf16[r * y_ld + o],
                    "linear_bf16 graph mismatch at [{r},{o}]"
                );
                ensure!(
                    f64::from(f - ref_val as f32).abs() <= f32_tol,
                    "linear_bf16_to_f32 error at [{r},{o}]: got={f} ref={ref_val} tol={f32_tol}"
                );
                ensure!(
                    interval_distance(ref_val, b.to_f32(), true) <= f32_tol,
                    "linear_bf16 error at [{r},{o}]: got={} ref={ref_val} tol={f32_tol}",
                    b.to_f32()
                );
            }
        }
    }

    // 2) linear_accumulate (alpha != 1, beta = 1, pitched rows)
    {
        let (rows, output, input, x_ld, y_ld) = (7usize, 64usize, 128usize, 160usize, 96usize);
        let alpha = 0.375f32;
        let w_f32 = fixture(output * input, 19, true);
        let x_f32 = fixture(rows * x_ld, 31, true);
        let init_f32 = fixture(rows * y_ld, 41, true);
        let dw = s.clone_htod(&w_f32.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>())?;
        let dx = s.clone_htod(&x_f32.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>())?;
        let dy = s.clone_htod(
            &init_f32
                .iter()
                .map(|&v| bf16::from_f32(v))
                .collect::<Vec<_>>(),
        )?;
        let w_t = view(&dw, s, 0, [output as u32, input as u32], [input as u64, 1])?;
        let x_t = view(&dx, s, 0, [rows as u32, input as u32], [x_ld as u64, 1])?;
        let mut y_t = TensorMut(view(
            &dy,
            s,
            0,
            [rows as u32, output as u32],
            [y_ld as u64, 1],
        )?);
        blas.linear_accumulate(w_t, x_t, &mut y_t, alpha)?;
        let got = s.clone_dtoh(&dy)?;
        let mut x_logical = vec![0.0f64; rows * input];
        for r in 0..rows {
            for c in 0..input {
                x_logical[r * input + c] = f64::from(x_f32[r * x_ld + c]);
            }
        }
        let w_f64: Vec<f64> = w_f32.iter().map(|&v| f64::from(v)).collect();
        let exact = fp64_product(
            &blas,
            LinearShape {
                rows,
                output,
                input,
            },
            &w_f64,
            &x_logical,
        )?;
        for r in 0..rows {
            for o in 0..output {
                let y0 = f64::from(bf16::from_f32(init_f32[r * y_ld + o]).to_f32());
                let expected = y0 + f64::from(alpha) * exact[r * output + o];
                let mag = y0.abs()
                    + f64::from(alpha).abs()
                        * (0..input)
                            .map(|k| (w_f64[o * input + k] * x_logical[r * input + k]).abs())
                            .sum::<f64>();
                let tol =
                    ((input as f64 + 2.0) * 2f64.powi(-24)) * mag + expected.abs() * 1e-2 + 1e-5;
                let observed = got[r * y_ld + o].to_f32();
                ensure!(
                    (f64::from(observed) - expected).abs() <= tol,
                    "linear_accumulate mismatch [{r},{o}]: got={observed} exp={expected} tol={tol}"
                );
            }
        }
    }

    // 3) prepare_fixed_b_ld & linear_bf16_b_ld with poisoned padding columns
    {
        let (rows, output, input, b_ld) = (17usize, 128usize, 256usize, 384usize);
        blas.prepare_fixed_b_ld(rows as u32, output as u32, input as u32, b_ld as u32)?;
        ensure!(blas.prepare_fixed_b_ld(17, 128, 256, 128).is_err());
        let w_f32 = fixture(output * input, 23, true);
        let mut x_host = vec![bf16::from_f32(500.0); rows * b_ld];
        let mut x_logical = Vec::with_capacity(rows * input);
        for r in 0..rows {
            for c in 0..input {
                let v = bf16::from_f32((((r * 31 + c * 17) % 101) as f32 - 50.0) / 64.0);
                x_host[r * b_ld + c] = v;
                x_logical.push(f64::from(v.to_f32()));
            }
        }
        let dw = s.clone_htod(&w_f32.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>())?;
        let dx = s.clone_htod(&x_host)?;
        let dy = s.alloc_zeros::<bf16>(rows * output)?;
        let w_t = view(&dw, s, 0, [output as u32, input as u32], [input as u64, 1])?;
        let x_t = view(&dx, s, 0, [rows as u32, input as u32], [b_ld as u64, 1])?;
        let mut y_t = TensorMut(view(
            &dy,
            s,
            0,
            [rows as u32, output as u32],
            [output as u64, 1],
        )?);
        blas.linear_bf16_b_ld(w_t, x_t, &mut y_t, b_ld)?;
        let got = s.clone_dtoh(&dy)?;
        let w_f64: Vec<f64> = w_f32.iter().map(|&v| f64::from(v)).collect();
        let exact = fp64_product(
            &blas,
            LinearShape {
                rows,
                output,
                input,
            },
            &w_f64,
            &x_logical,
        )?;
        for (i, (&obs, &exp)) in got.iter().zip(&exact).enumerate() {
            ensure!(
                (f64::from(obs.to_f32()) - exp).abs() <= exp.abs() * 0.02 + 0.05,
                "linear_bf16_b_ld poison leak or mismatch at {i}: got={} exp={exp}",
                obs.to_f32()
            );
        }
    }

    // 4) Row family binding + preservation + workspace + lower wave + fixed_plan_cost
    {
        let (output, input) = (3072usize, 1536usize);
        let ord_shape = LinearShape {
            rows: 64,
            output,
            input,
        };
        blas.prepare_fixed(64, output as u32, input as u32)?;
        blas.bind_row_family(LinearShape {
            rows: 64,
            output,
            input,
        })?;
        ensure!(
            blas.bind_row_family(LinearShape {
                rows: 32,
                output,
                input
            })
            .is_err()
        );
        for rows in [1usize, 17, 64] {
            blas.prepare_row_family(LinearShape {
                rows,
                output,
                input,
            })?;
            blas.fixed_workspace(
                LinearShape {
                    rows,
                    output,
                    input,
                },
                true,
            )?;
        }
        blas.bind_workspace(blas.workspace_bytes().max(8 * 1024 * 1024))?;
        ensure!(blas.workspace_bytes() >= 8 * 1024 * 1024);

        // Ordinary plan must still work unmodified and preserve receipt.
        blas.prepare(64, output, input)?;
        let dw = s.clone_htod(
            &(0..output * input)
                .map(|i| bf16::from_f32(((i * 13 % 89) as f32 - 44.0) / 128.0))
                .collect::<Vec<_>>(),
        )?;
        let dx = s.clone_htod(
            &(0..17 * input)
                .map(|i| bf16::from_f32(((i * 7 % 83) as f32 - 41.0) / 64.0))
                .collect::<Vec<_>>(),
        )?;
        let init: Vec<bf16> = (0..17 * output)
            .map(|i| bf16::from_f32(((i * 11 % 61) as f32 - 30.0) / 32.0))
            .collect();
        let dy_zero = s.alloc_zeros::<bf16>(17 * output)?;
        let dy_acc = s.clone_htod(&init)?;
        let w_t = view(&dw, s, 0, [output as u32, input as u32], [input as u64, 1])?;
        let x_t = view(&dx, s, 0, [17, input as u32], [input as u64, 1])?;
        let mut y0 = TensorMut(view(
            &dy_zero,
            s,
            0,
            [17, output as u32],
            [output as u64, 1],
        )?);
        let mut y1 = TensorMut(view(
            &dy_acc,
            s,
            0,
            [17, output as u32],
            [output as u64, 1],
        )?);
        blas.linear_row_family(w_t, x_t, &mut y0, 1.0, 0.0)?;
        blas.linear_row_family(w_t, x_t, &mut y1, 0.5, 1.0)?;
        let got0 = s.clone_dtoh(&dy_zero)?;
        let got1 = s.clone_dtoh(&dy_acc)?;
        for i in 0..got0.len() {
            let exp1 = f64::from(init[i].to_f32()) + 0.5 * f64::from(got0[i].to_f32());
            ensure!(
                (f64::from(got1[i].to_f32()) - exp1).abs() <= exp1.abs() * 0.03 + 0.05,
                "row_family beta=1 mismatch at {i}: got={} exp={exp1}",
                got1[i].to_f32()
            );
        }
        // Reject beta != 0/1 and unaligned pointer.
        ensure!(
            blas.linear_row_family(w_t, x_t, &mut y0, 1.0, 0.25)
                .is_err()
        );
        let dy_unaligned = s.alloc_zeros::<bf16>(17 * output + 8)?;
        let mut bad_y = TensorMut(view(
            &dy_unaligned,
            s,
            8,
            [17, output as u32],
            [output as u64, 1],
        )?);
        ensure!(
            blas.linear_row_family(w_t, x_t, &mut bad_y, 1.0, 0.0)
                .is_err()
        );

        blas.bind_lower_wave(ord_shape)?;
        let (mult, split_k) = blas.fixed_plan_cost(ord_shape, true, false)?;
        let (fam_mult, fam_split_k) = blas.fixed_plan_cost(
            LinearShape {
                rows: 17,
                output,
                input,
            },
            true,
            true,
        )?;
        ensure!(mult.is_finite() && mult >= 1.0 && fam_mult.is_finite() && fam_mult >= 1.0);
        // Probe H3 production shapes to inspect hipBLASLt solution/kernel names & waves on gfx1100.
        for &probe in &[
            LinearShape {
                rows: 1,
                output: 3072,
                input: 14336,
            },
            LinearShape {
                rows: 64,
                output: 3072,
                input: 14336,
            },
            LinearShape {
                rows: 1024,
                output: 5376,
                input: 3072,
            },
        ] {
            let probe_plan = blas.build_lt_plan(probe, probe.input, 0, &[0.0])?;
            let (sol, kern) = blas.algo_names(&probe_plan.algorithm)?;
            println!(
                "HIP_LT_PROBE shape=[{},{},{}] algo={:?} waves={} algos={} ws={} sol={sol} kern={kern}",
                probe.rows,
                probe.output,
                probe.input,
                probe_plan.choice.algorithm,
                probe_plan.waves,
                probe_plan.algo_count,
                probe_plan.choice.workspace
            );
        }
        let receipt = blas.bound_plan_receipt()?;
        println!(
            "PASS rocm_blas_parity ord_mult={mult:.4} split_k={split_k} fam_mult={fam_mult:.4} fam_split_k={fam_split_k} ws={} receipt={receipt}",
            blas.workspace_bytes()
        );
    }
    Ok(())
}
