use super::*;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;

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
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let mut blas = Blas::new(s.clone())?;
    let mut cells = 0;
    let mut defects = 0;
    for (bf16_input, geometry) in [
        (true, &[(1024, 588), (6144, 1024), (1024, 3072)][..]),
        (false, &[(1536, 1536), (1, 256)][..]),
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
    graph.launch()?;
    let replay = s.clone_dtoh(&dy)?;
    ensure!(
        eager
            .iter()
            .zip(replay)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "DEFECT FP32 graph/repeat bits"
    );
    Ok(eager)
}

#[test]
#[ignore = "authorized HIP window; H3 BLAS parity and hipBLASLt plan controls"]
fn rocm_blas_parity_gpu() -> Result<()> {
    let device = crate::backend::gpu::Device::new(0)?;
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
        blas.accumulate_bound(w_t, x_t, &mut y_t, alpha, 1.0, false)?;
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
        let receipt = blas.bound_plan_receipt()?;
        println!(
            "PASS rocm_blas_parity ord_mult={mult:.4} split_k={split_k} fam_mult={fam_mult:.4} fam_split_k={fam_split_k} ws={} receipt={receipt}",
            blas.workspace_bytes()
        );
    }
    Ok(())
}

#[test]
fn parse_stagger_u_extracts_tensile_su_token() {
    assert_eq!(
        parse_stagger_u("Cijk_Alik_Bljk_BBS_MT96x96x32_GSU1_SS1_SU32_SUM0_SUS256_SK0_WG32_4_1"),
        32
    );
    assert_eq!(
        parse_stagger_u("Cijk_Alik_Bljk_BBS_MT96x96x32_GSU1_SS1_SU0_SUM0_SUS256_SK0"),
        0
    );
    assert_eq!(
        parse_stagger_u("Cijk_Alik_Bljk_BBS_MT96x96x32_GSU1_SUM0_SUS256_SK0"),
        0
    );
}

#[test]
fn row_invariant_swz_uses_rectangular_tiles() {
    assert_eq!(
        Blas::row_invariant_swz(
            LinearShape {
                rows: 4103,
                output: 28_672,
                input: 5376,
            },
            64,
            128,
        ),
        8
    );
    assert_eq!(
        Blas::row_invariant_swz(
            LinearShape {
                rows: 4103,
                output: 5376,
                input: 14_336,
            },
            128,
            64,
        ),
        4
    );
}

fn check_pitched_ffn(blas: &Blas, weight: Tensor<bf16, 2>) -> Result<()> {
    let rows = 4103;
    let [output, input] = weight.shape.map(|v| v as usize);
    ensure!(
        blas.pad_ffn_input(output, input),
        "pitched FFN not selected"
    );
    let s = &blas.stream;
    let act = crate::backend::gpu::cubin::module(s.context(), "act")?;
    let gu = s.clone_htod(&super::super::row_invariance_half(
        0xb415,
        rows * 2 * input,
        false,
    ))?;
    let (ptr, _guard) = gu.device_ptr(s);
    let run = |name, pitch: usize| -> Result<_> {
        let gated = s.alloc_zeros::<bf16>(rows * pitch)?;
        let x = view(&gated, s, 0, [rows as u32, input as u32], [pitch as u64, 1])?;
        let cfg = crate::backend::gpu::ops::common::silu_mul_grid(rows, input, ptr, x.ptr)?;
        unsafe {
            s.launch_builder(&act.load_function(name)?)
                .arg(&ptr)
                .arg(&x.ptr)
                .arg(&(rows as i32))
                .arg(&(input as i32))
                .arg(&3i32)
                .launch(cfg)?;
        }
        let y = s.alloc_zeros::<bf16>(rows * output)?;
        let mut out = TensorMut(view(
            &y,
            s,
            0,
            [rows as u32, output as u32],
            [output as u64, 1],
        )?);
        blas.linear_row_family(weight, x, &mut out, 1.0, 0.0)?;
        let values = s.clone_dtoh(&y)?;
        if pitch != input {
            let mut short = x;
            short.span_bytes -= 1;
            ensure!(
                blas.linear_row_family(weight, short, &mut out, 1.0, 0.0)
                    .is_err(),
                "short pitched span accepted"
            );
            let mut wrong = x;
            wrong.stride[0] = input as u64;
            blas.linear_row_family(weight, wrong, &mut out, 1.0, 0.0)?;
            ensure!(values != s.clone_dtoh(&y)?, "wrong pitch undetected");
        }
        Ok(values)
    };
    let a = run("silu_mul", input)?;
    let b = run("silu_mul_pad128", input + 128)?;
    ensure!(
        a.iter()
            .zip(&b)
            .all(|(l, r)| l.is_finite() && l.to_bits() == r.to_bits()),
        "pitched FFN differs"
    );
    eprintln!(
        "FFN_PAD rows={rows} input={input} output={output} bit_equal=true short_rejected=true wrong_detected=true"
    );
    Ok(())
}

#[test]
#[ignore = "authorized HIP window; base FFN row-family row-offset and row-count invariance"]
fn base_ffn_row_family_invariance_gpu() -> Result<()> {
    const SHAPES: [(usize, usize, bool); 2] = [(28_672, 5376, false), (5376, 14_336, true)];
    const ROWS_A: usize = 1008;
    const ROWS_B: usize = 663;
    const OFF_A: usize = 317;
    const OFF_B: usize = 70;
    const CHECK_ROWS: usize = 64;

    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let blas = Blas::new(s.clone())?;
    ensure!(
        blas.bf16_row_family(),
        "HIP BF16 row family must be enabled"
    );
    if s.context().supports_wmma() {
        for (name, opt) in [
            ("128x128", blas.row_invariant_128.as_ref()),
            ("64x64x64", blas.row_invariant_64_bk64.as_ref()),
            ("64x128x64_pad", blas.row_invariant_64x128_bk64_pad.as_ref()),
            ("128x64x64_pad", blas.row_invariant_128x64_bk64_pad.as_ref()),
        ] {
            let kernel =
                opt.with_context(|| format!("HIP {name} row-invariant kernel must bind"))?;
            ensure!(
                kernel.local_size_bytes()? == 0,
                "HIP {name} row-invariant kernel reported non-zero local spills"
            );
        }
    }

    for (idx, &(output, input, lower_wave)) in SHAPES.iter().enumerate() {
        blas.bind_base_ffn_family(
            LinearShape {
                rows: ROWS_A,
                output,
                input,
            },
            lower_wave,
        )?;
        let mut ids = std::collections::BTreeSet::new();
        for rows in [
            1usize, 3, 17, 137, 311, ROWS_B, ROWS_A, 1024, 2048, 4103, 7189,
        ] {
            let shape = LinearShape {
                rows,
                output,
                input,
            };
            blas.prepare_row_family(shape)?;
            if !lower_wave {
                blas.qualify_row_family_gemm_ex(shape, 10_000, (59.392e12, 256e9), None)?;
            }
            ids.insert(blas.row_family_identity(shape)?);
        }
        let identity = if !lower_wave && s.context().architecture() == "gfx1151" {
            for (rows, want) in [
                (&[1usize, 3, 17, 311, 2048][..], "gemm_bf16_row_invariant"),
                (&[ROWS_A, 4103, 7189][..], "hipblasGemmEx"),
            ] {
                for &r in rows {
                    let got = blas.row_family_identity(LinearShape {
                        rows: r,
                        output,
                        input,
                    })?;
                    ensure!(got == want, "gfx1151 FF_IN rows={r}: got={got} want={want}");
                }
            }
            "gemm_bf16_row_invariant+hipblasGemmEx".to_owned()
        } else {
            ensure!(ids.len() == 1, "multiple row-family identities: {ids:?}");
            ids.into_iter().next().context("missing identity")?
        };

        let w_host = crate::backend::gpu::ops::blas::row_invariance_half(
            0x1357_9BDFu32.wrapping_add(idx as u32 * 17),
            output * input,
            false,
        );
        let xa_host = crate::backend::gpu::ops::blas::row_invariance_half(
            0x2468_ACE0u32.wrapping_add(idx as u32 * 31),
            ROWS_A * input,
            false,
        );
        let mut xb_host = crate::backend::gpu::ops::blas::row_invariance_half(
            0xFDB9_7531u32.wrapping_add(idx as u32 * 43),
            ROWS_B * input,
            false,
        );
        xb_host[OFF_B * input..(OFF_B + CHECK_ROWS) * input]
            .copy_from_slice(&xa_host[OFF_A * input..(OFF_A + CHECK_ROWS) * input]);

        let w_dev = s.clone_htod(&w_host)?;
        let xa_dev = s.clone_htod(&xa_host)?;
        let xb_dev = s.clone_htod(&xb_host)?;
        let ya_dev = s.alloc_zeros::<bf16>(ROWS_A * output)?;
        let yb_dev = s.alloc_zeros::<bf16>(ROWS_B * output)?;

        let w_t = view(
            &w_dev,
            s,
            0,
            [output as u32, input as u32],
            [input as u64, 1],
        )?;
        if lower_wave && s.context().architecture() == "gfx1151" {
            check_pitched_ffn(&blas, w_t)?;
            let ffo_shape = LinearShape {
                rows: 4103,
                output: 128,
                input,
            };
            blas.bind_row_family(ffo_shape)?;
            blas.prepare_row_family(ffo_shape)?;
            let ffo_host = super::super::row_invariance_half(0x1357_9BDF, 128 * input, false);
            let ffo_dev = s.clone_htod(&ffo_host)?;
            let ffo_t = view(&ffo_dev, s, 0, [128, input as u32], [input as u64, 1])?;
            check_pitched_ffn(&blas, ffo_t)?;
        }
        let xa_t = view(
            &xa_dev,
            s,
            0,
            [ROWS_A as u32, input as u32],
            [input as u64, 1],
        )?;
        let xb_t = view(
            &xb_dev,
            s,
            0,
            [ROWS_B as u32, input as u32],
            [input as u64, 1],
        )?;
        let mut ya_t = TensorMut(view(
            &ya_dev,
            s,
            0,
            [ROWS_A as u32, output as u32],
            [output as u64, 1],
        )?);
        let mut yb_t = TensorMut(view(
            &yb_dev,
            s,
            0,
            [ROWS_B as u32, output as u32],
            [output as u64, 1],
        )?);

        blas.linear_row_family(w_t, xa_t, &mut ya_t, 1.0, 0.0)?;
        blas.linear_row_family(w_t, xb_t, &mut yb_t, 1.0, 0.0)?;
        let len = CHECK_ROWS * output;
        let ya = s.clone_dtoh(&ya_dev.slice(OFF_A * output..OFF_A * output + len))?;
        let yb = s.clone_dtoh(&yb_dev.slice(OFF_B * output..OFF_B * output + len))?;
        let bit_diffs = ya
            .iter()
            .zip(&yb)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();

        let mut small_diffs = 0usize;
        for small in [1usize, 3, 17, 137, 311, 1024] {
            let copy_rows = small.min(CHECK_ROWS);
            let off = if small >= 137 { 37 } else { 0 };
            let mut xs_host = crate::backend::gpu::ops::blas::row_invariance_half(
                0x5577_99BBu32.wrapping_add(small as u32 + idx as u32 * 13),
                small * input,
                false,
            );
            xs_host[off * input..(off + copy_rows) * input]
                .copy_from_slice(&xa_host[OFF_A * input..(OFF_A + copy_rows) * input]);
            let xs_dev = s.clone_htod(&xs_host)?;
            let ys_dev = s.alloc_zeros::<bf16>(small * output)?;
            let xs_t = view(
                &xs_dev,
                s,
                0,
                [small as u32, input as u32],
                [input as u64, 1],
            )?;
            let mut ys_t = TensorMut(view(
                &ys_dev,
                s,
                0,
                [small as u32, output as u32],
                [output as u64, 1],
            )?);
            blas.linear_row_family(w_t, xs_t, &mut ys_t, 1.0, 0.0)?;
            let ys = s.clone_dtoh(&ys_dev.slice(off * output..(off + copy_rows) * output))?;
            small_diffs += ys
                .iter()
                .zip(&ya[..copy_rows * output])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }

        // Negative control 1: perturb one input element inside the checked window.
        let mut xbc_host = xb_host;
        xbc_host[OFF_B * input] = bf16::from_f32(-xbc_host[OFF_B * input].to_f32());
        let xbc_dev = s.clone_htod(&xbc_host)?;
        let ybc_dev = s.alloc_zeros::<bf16>(ROWS_B * output)?;
        let xbc_t = view(
            &xbc_dev,
            s,
            0,
            [ROWS_B as u32, input as u32],
            [input as u64, 1],
        )?;
        let mut ybc_t = TensorMut(view(
            &ybc_dev,
            s,
            0,
            [ROWS_B as u32, output as u32],
            [output as u64, 1],
        )?);
        blas.linear_row_family(w_t, xbc_t, &mut ybc_t, 1.0, 0.0)?;
        let ybc = s.clone_dtoh(&ybc_dev.slice(OFF_B * output..OFF_B * output + len))?;
        let perturbed_diffs = ya
            .iter()
            .zip(&ybc)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();

        // Negative control 2: unfixed hipBLASLt prepare_fixed + linear_typed on the same inputs.
        blas.prepare_fixed(ROWS_A as u32, output as u32, input as u32)?;
        blas.prepare_fixed(ROWS_B as u32, output as u32, input as u32)?;
        let yla_dev = s.alloc_zeros::<bf16>(ROWS_A * output)?;
        let ylb_dev = s.alloc_zeros::<bf16>(ROWS_B * output)?;
        let mut yla_t = TensorMut(view(
            &yla_dev,
            s,
            0,
            [ROWS_A as u32, output as u32],
            [output as u64, 1],
        )?);
        let mut ylb_t = TensorMut(view(
            &ylb_dev,
            s,
            0,
            [ROWS_B as u32, output as u32],
            [output as u64, 1],
        )?);
        blas.linear_typed(
            crate::plan::op_contract::ExecutionPhase::Prefill,
            crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(w_t),
            xa_t,
            &mut yla_t,
        )?;
        blas.linear_typed(
            crate::plan::op_contract::ExecutionPhase::Prefill,
            crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(w_t),
            xb_t,
            &mut ylb_t,
        )?;
        let yla = s.clone_dtoh(&yla_dev.slice(OFF_A * output..OFF_A * output + len))?;
        let ylb = s.clone_dtoh(&ylb_dev.slice(OFF_B * output..OFF_B * output + len))?;
        let lt_rank0_diffs = yla
            .iter()
            .zip(&ylb)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();

        println!(
            "HIP_BASE_ROW_FAMILY output={output} input={input} identity={identity} bit_diffs={bit_diffs} small_diffs={small_diffs} perturbed_diffs={perturbed_diffs} hipblaslt_rank0_diffs={lt_rank0_diffs}"
        );
        ensure!(
            bit_diffs == 0 && small_diffs == 0,
            "HIP base row family ({output}, {input}) differed: bit_diffs={bit_diffs} small_diffs={small_diffs}"
        );
        ensure!(
            perturbed_diffs > 0,
            "HIP base row family ({output}, {input}) missed perturbed input control"
        );
        for large in [2048usize, 4103, 7189] {
            let mut offsets = vec![0usize, 70, 317, 814];
            if large > 2049 + CHECK_ROWS {
                offsets.push(2049);
            }
            let mut xl_host = crate::backend::gpu::ops::blas::row_invariance_half(
                0xA5A5_5A5Au32.wrapping_add(large as u32 + idx as u32 * 53),
                large * input,
                false,
            );
            for &off in &offsets {
                xl_host[off * input..(off + CHECK_ROWS) * input]
                    .copy_from_slice(&xa_host[OFF_A * input..(OFF_A + CHECK_ROWS) * input]);
            }
            let xl_dev = s.clone_htod(&xl_host)?;
            let yl_dev = s.alloc_zeros::<bf16>(large * output)?;
            let xl_t = view(
                &xl_dev,
                s,
                0,
                [large as u32, input as u32],
                [input as u64, 1],
            )?;
            let mut yl_t = TensorMut(view(
                &yl_dev,
                s,
                0,
                [large as u32, output as u32],
                [output as u64, 1],
            )?);
            blas.linear_row_family(w_t, xl_t, &mut yl_t, 1.0, 0.0)?;
            for &off in &offsets {
                let got = s.clone_dtoh(&yl_dev.slice(off * output..off * output + len))?;
                let diffs = ya
                    .iter()
                    .zip(&got)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                ensure!(
                    diffs == 0,
                    "HIP base row family ({output}, {input}) rows={large} off={off} bit_diffs={diffs}"
                );
            }
        }
        if !identity.starts_with("hipblaslt:") {
            ensure!(
                lt_rank0_diffs > 0,
                "HIP base row family ({output}, {input}) expected staggered hipBLASLt rank0 diffs"
            );
        }
    }
    check_wmma_bias_and_beta_cpu(s, &blas, 65, 321, 257, "epilogue_64")?;
    check_wmma_bias_and_beta_cpu(s, &blas, 520, 1283, 521, "epilogue_128_odd_tail")?;
    check_wmma_bias_and_beta_cpu(s, &blas, 520, 1283, 2051, "epilogue_bk64_odd_tail")?;
    check_wmma_bias_and_beta_cpu(s, &blas, 520, 2823, 2048, "epilogue_64x128_bk64_edge")?;
    check_wmma_bias_and_beta_cpu(s, &blas, 520, 2823, 2051, "epilogue_64x128_bk64_odd_tail")?;
    check_wmma_bias_and_beta_cpu(s, &blas, 1027, 1283, 2051, "epilogue_128x64_bk64_odd_tail")?;
    println!("HIP_BASE_ROW_FAMILY PASS shapes=2");
    Ok(())
}

#[test]
#[ignore = "authorized HIP window; vision invariant BLAS gating across production row pairs"]
fn vision_invariant_blas_gpu() -> Result<()> {
    use crate::backend::gpu::ops::linear::{
        LinearBiasMode::{AfterOutputRound, BeforeOutputRound},
        LinearWeightRef::Bf16,
    };
    use crate::plan::op_contract::ExecutionPhase::Prefill;

    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    const CANON: usize = 4096;

    type VisionCase = (
        &'static str,
        usize,
        usize,
        usize,
        usize,
        Option<LinearBiasMode>,
        bool,
    );
    let cases: &[VisionCase] = &[
        (
            "tower_fc2_128_4096",
            1152,
            4304,
            128,
            4096,
            Some(BeforeOutputRound),
            true,
        ),
        (
            "tower_fc2_64_4096",
            1152,
            4304,
            64,
            4096,
            Some(BeforeOutputRound),
            true,
        ),
        ("minicpm_patch_unbiased", 1152, 588, 1008, 4096, None, true),
        (
            "minicpm_patch_before",
            1152,
            588,
            1008,
            4096,
            Some(BeforeOutputRound),
            true,
        ),
        (
            "minicpm_patch_after",
            1152,
            588,
            1008,
            4096,
            Some(AfterOutputRound),
            false,
        ),
        ("vision_unbiased", 1152, 1536, 4032, 8064, None, false),
        (
            "vision_before_round",
            1152,
            1536,
            4032,
            8064,
            Some(BeforeOutputRound),
            false,
        ),
        (
            "vision_after_round",
            1152,
            1536,
            4032,
            8064,
            Some(AfterOutputRound),
            false,
        ),
    ];

    for (idx, &(label, output, input, rows_a, rows_b, mode_opt, expect_heuristic_diff)) in
        cases.iter().enumerate()
    {
        let w_host = crate::backend::gpu::ops::blas::row_invariance_half(
            0x1122_3344u32.wrapping_add(idx as u32 * 19),
            output * input,
            false,
        );
        let xa_host = crate::backend::gpu::ops::blas::row_invariance_half(
            0x5566_7788u32.wrapping_add(idx as u32 * 37),
            rows_a * input,
            false,
        );
        let mut xb_host = crate::backend::gpu::ops::blas::row_invariance_half(
            0x99AA_BBCCu32.wrapping_add(idx as u32 * 53),
            rows_b * input,
            false,
        );
        xb_host[..rows_a * input].copy_from_slice(&xa_host);
        let mut xb_off_host = xb_host.clone();
        let off_b = rows_b - rows_a;
        let check_rows = rows_a.min(64);
        xb_off_host[off_b * input..(off_b + check_rows) * input]
            .copy_from_slice(&xa_host[..check_rows * input]);

        let b_host = vec![bf16::from_f32(0.125); output];
        let w_dev = s.clone_htod(&w_host)?;
        let xa_dev = s.clone_htod(&xa_host)?;
        let xb_dev = s.clone_htod(&xb_host)?;
        let xb_off_dev = s.clone_htod(&xb_off_host)?;
        let b_dev = s.clone_htod(&b_host)?;
        let ya_dev = s.alloc_zeros::<bf16>(rows_a * output)?;
        let yb_dev = s.alloc_zeros::<bf16>(rows_b * output)?;
        let yb_off_dev = s.alloc_zeros::<bf16>(rows_b * output)?;

        let w_t = view(
            &w_dev,
            s,
            0,
            [output as u32, input as u32],
            [input as u64, 1],
        )?;
        let xa_t = view(
            &xa_dev,
            s,
            0,
            [rows_a as u32, input as u32],
            [input as u64, 1],
        )?;
        let xb_t = view(
            &xb_dev,
            s,
            0,
            [rows_b as u32, input as u32],
            [input as u64, 1],
        )?;
        let xb_off_t = view(
            &xb_off_dev,
            s,
            0,
            [rows_b as u32, input as u32],
            [input as u64, 1],
        )?;
        let b_t = view(&b_dev, s, 0, [output as u32], [1])?;
        let mut ya_t = TensorMut(view(
            &ya_dev,
            s,
            0,
            [rows_a as u32, output as u32],
            [output as u64, 1],
        )?);
        let mut yb_t = TensorMut(view(
            &yb_dev,
            s,
            0,
            [rows_b as u32, output as u32],
            [output as u64, 1],
        )?);
        let mut yb_off_t = TensorMut(view(
            &yb_off_dev,
            s,
            0,
            [rows_b as u32, output as u32],
            [output as u64, 1],
        )?);

        let mut blas_a = Blas::new(s.clone())?;
        let mut blas_b = Blas::new(s.clone())?;
        match mode_opt {
            None => {
                blas_a.prepare_request_invariant((rows_a, CANON), [output as u32, input as u32])?;
                blas_b.prepare_request_invariant((rows_b, CANON), [output as u32, input as u32])?;
                blas_a.linear_typed(Prefill, Bf16(w_t), xa_t, &mut ya_t)?;
                blas_b.linear_typed(Prefill, Bf16(w_t), xb_t, &mut yb_t)?;
                blas_b.linear_typed(Prefill, Bf16(w_t), xb_off_t, &mut yb_off_t)?;
            }
            Some(mode) => {
                blas_a.prepare_biased_invariant(
                    (rows_a, CANON),
                    [output as u32, input as u32],
                    b_t,
                    mode,
                )?;
                blas_b.prepare_biased_invariant(
                    (rows_b, CANON),
                    [output as u32, input as u32],
                    b_t,
                    mode,
                )?;
                blas_a.linear_biased(w_t, b_t, xa_t, &mut ya_t, mode)?;
                blas_b.linear_biased(w_t, b_t, xb_t, &mut yb_t, mode)?;
                blas_b.linear_biased(w_t, b_t, xb_off_t, &mut yb_off_t, mode)?;
            }
        }
        let got_a = s.clone_dtoh(&ya_dev)?;
        let got_b = s.clone_dtoh(&yb_dev.slice(0..rows_a * output))?;
        let got_off =
            s.clone_dtoh(&yb_off_dev.slice(off_b * output..(off_b + check_rows) * output))?;
        let diffs = got_a
            .iter()
            .zip(&got_b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let off_diffs = got_a[..check_rows * output]
            .iter()
            .zip(&got_off)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let nonzero = got_a.iter().any(|v| v.to_f32() != 0.0);

        let control_diffs = if expect_heuristic_diff {
            let mut heur_a = Blas::new(s.clone())?;
            let mut heur_b = Blas::new(s.clone())?;
            let ya_ctrl_dev = s.alloc_zeros::<bf16>(rows_a * output)?;
            let yb_ctrl_dev = s.alloc_zeros::<bf16>(rows_b * output)?;
            let mut ya_ctrl_t = TensorMut(view(
                &ya_ctrl_dev,
                s,
                0,
                [rows_a as u32, output as u32],
                [output as u64, 1],
            )?);
            let mut yb_ctrl_t = TensorMut(view(
                &yb_ctrl_dev,
                s,
                0,
                [rows_b as u32, output as u32],
                [output as u64, 1],
            )?);
            match mode_opt {
                None => {
                    heur_a.prepare_request_fixed(rows_a as u32, output as u32, input as u32)?;
                    heur_b.prepare_request_fixed(rows_b as u32, output as u32, input as u32)?;
                    heur_a.linear_typed(Prefill, Bf16(w_t), xa_t, &mut ya_ctrl_t)?;
                    heur_b.linear_typed(Prefill, Bf16(w_t), xb_t, &mut yb_ctrl_t)?;
                }
                Some(mode) => {
                    heur_a.prepare_biased(rows_a as u32, output as u32, input as u32, b_t, mode)?;
                    heur_b.prepare_biased(rows_b as u32, output as u32, input as u32, b_t, mode)?;
                    heur_a.linear_biased(w_t, b_t, xa_t, &mut ya_ctrl_t, mode)?;
                    heur_b.linear_biased(w_t, b_t, xb_t, &mut yb_ctrl_t, mode)?;
                }
            }
            let ha = s.clone_dtoh(&ya_ctrl_dev)?;
            let hb = s.clone_dtoh(&yb_ctrl_dev.slice(0..rows_a * output))?;
            Some(
                ha.iter()
                    .zip(&hb)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count(),
            )
        } else {
            None
        };

        println!(
            "HIP_VISION_INVARIANT case={label} output={output} input={input} rows=({rows_a},{rows_b}) mode={mode_opt:?} bit_diffs={diffs} offset_diffs={off_diffs} nonzero={nonzero} heuristic_control_diffs={control_diffs:?}"
        );
        ensure!(nonzero, "vision invariant {label} produced all zeros");
        ensure!(
            diffs == 0 && off_diffs == 0,
            "vision invariant {label} differed: bit_diffs={diffs} offset_diffs={off_diffs}"
        );
        if let Some(ctrl) = control_diffs {
            ensure!(
                ctrl > 0,
                "vision invariant {label} heuristic control expected nonzero diffs"
            );
        }
    }
    println!("HIP_VISION_INVARIANT PASS cases={}", cases.len());
    Ok(())
}

fn check_wmma_bias_and_beta_cpu(
    s: &Arc<CudaStream>,
    blas: &Blas,
    rows: usize,
    output: usize,
    input: usize,
    label: &str,
) -> Result<()> {
    let w_h =
        crate::backend::gpu::ops::blas::row_invariance_half(0x1122_3344, output * input, false);
    let x_h = crate::backend::gpu::ops::blas::row_invariance_half(0x5566_7788, rows * input, false);
    let y0_h =
        crate::backend::gpu::ops::blas::row_invariance_half(0x99AA_BBCC, rows * output, false);
    let b_h = crate::backend::gpu::ops::blas::row_invariance_half(0xDDEE_FF00, output, false);
    let w_dev = s.clone_htod(&w_h)?;
    let x_dev = s.clone_htod(&x_h)?;
    let b_dev = s.clone_htod(&b_h)?;
    let sample_rows = [0, 15.min(rows - 1), rows / 2, rows - 1];
    let sample_cols = [0, 15.min(output - 1), output / 2, output - 1];
    for &(alpha, beta, bias_mode) in &[(0.75f32, 1.0f32, 0i32), (1.0, 0.0, 1), (1.0, 0.0, 2)] {
        let mut y_dev = s.clone_htod(&y0_h)?;
        {
            let (wp, _gw) = w_dev.device_ptr(s);
            let (xp, _gx) = x_dev.device_ptr(s);
            let (yp, _gy) = y_dev.device_ptr_mut(s);
            let (bp, _gb) = b_dev.device_ptr(s);
            let bias_ptr = if bias_mode == 0 { 0 } else { bp };
            let sh = LinearShape {
                rows,
                output,
                input,
            };
            blas.launch_row_invariant_wmma(
                [sh, sh],
                [wp, xp, yp],
                [alpha, beta],
                bias_ptr,
                bias_mode,
                None,
            )?;
        }
        let got = s.clone_dtoh(&y_dev)?;
        let mut max_rel = 0.0f32;
        for &r in &sample_rows {
            for &o in &sample_cols {
                let dot: f64 = (0..input)
                    .map(|k| {
                        w_h[o * input + k].to_f32() as f64 * x_h[r * input + k].to_f32() as f64
                    })
                    .sum();
                let mut val = alpha * dot as f32;
                if beta != 0.0 {
                    val += beta * y0_h[r * output + o].to_f32();
                }
                if bias_mode == 1 {
                    val += b_h[o].to_f32();
                }
                let expected = if bias_mode == 2 {
                    bf16::from_f32(bf16::from_f32(val).to_f32() + b_h[o].to_f32())
                } else {
                    bf16::from_f32(val)
                };
                let got_v = got[r * output + o].to_f32();
                ensure!(got_v.is_finite(), "{label} non-finite at ({r},{o})");
                let exp_v = expected.to_f32();
                let err = (got_v - exp_v).abs();
                ensure!(
                    err <= (exp_v.abs() / 64.0) + 0.05,
                    "{label} (rows={rows},out={output},in={input}) beta={beta} bias_mode={bias_mode} got={got_v} exp={exp_v} err={err}"
                );
                max_rel = max_rel.max(err / exp_v.abs().max(1.0));
            }
        }
        println!(
            "OPTIONB_EPILOGUE {label} rows={rows} out={output} in={input} alpha={alpha} beta={beta} bias_mode={bias_mode} max_rel={max_rel:.5}"
        );
    }
    Ok(())
}

#[test]
fn dense_selection_cache_key_and_eligibility_cpu() -> Result<()> {
    assert!(!Blas::dense_shape_eligible(LinearShape {
        rows: 1,
        output: 7168,
        input: 5376,
    }));
    assert!(!Blas::dense_shape_eligible(LinearShape {
        rows: 255,
        output: 7168,
        input: 5376,
    }));
    assert!(!Blas::dense_shape_eligible(LinearShape {
        rows: 4096,
        output: 1152,
        input: 588,
    }));
    assert!(Blas::dense_shape_eligible(LinearShape {
        rows: 4103,
        output: 7168,
        input: 5376,
    }));
    assert!(Blas::dense_shape_eligible(LinearShape {
        rows: 7189,
        output: 5376,
        input: 7168,
    }));

    let id = Identity {
        backend: "hip".into(),
        architecture: "gfx1151".into(),
        device_uuid: "00".into(),
        driver: 1,
        runtime: 1,
        library: 1,
        revision: "rev".into(),
        binary: "hash64-0123456789abcdef".into(),
    };
    let shape = LinearShape {
        rows: 4103,
        output: 7168,
        input: 5376,
    };
    let desc = DenseDescriptor {
        identity: id.clone(),
        shape,
        workspace: 4 * 1024 * 1024,
        row_invariant: true,
    };
    let root = std::env::temp_dir().join("ff_hip_dense_cpu_test");
    let p1 = Blas::dense_cache_path(&root, &desc)?;
    let sel = DenseSelection {
        descriptor: desc.clone(),
        winner: DenseBackend::GemmEx,
        incumbent_ms: 11.2,
        winner_ms: 7.9,
        margin: Some(0.2946),
        trials: vec![("lt:6834".into(), 11.2), ("hipblasGemmEx".into(), 7.9)],
    };
    let serialized = serde_json::to_string(&sel)?;
    let desc_bytes = serde_json::to_vec(&desc)?;
    assert!(serialized.contains(std::str::from_utf8(&desc_bytes)?));
    let round: DenseSelection = serde_json::from_str(&serialized)?;
    assert_eq!(round, sel);
    assert_eq!(p1, Blas::dense_cache_path(&root, &round.descriptor)?);
    let mut altered = id;
    altered.binary = "hash64-fedcba9876543210".into();
    let p2 = Blas::dense_cache_path(
        &root,
        &DenseDescriptor {
            identity: altered,
            ..desc
        },
    )?;
    assert_ne!(p1, p2);
    Ok(())
}

#[test]
#[ignore = "authorized HIP window; PR-C setup-timed dense selection and GemmEx cache gate"]
fn dense_setup_selection_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let unique = format!(
        "ff-prc-dense-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    );
    let rt_dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&rt_dir)?;
    let result = (|| -> Result<()> {
        let mut blas = Blas::new(s.clone())?;
        blas.set_runtime(&rt_dir);

        let shapes = [(4103usize, 7168usize, 5376usize), (4103, 5376, 7168)];
        let mut first_outputs: Vec<Vec<bf16>> = Vec::with_capacity(shapes.len());
        let mut first_receipt = None;

        for &(rows, output, input) in &shapes {
            let shape = LinearShape {
                rows,
                output,
                input,
            };
            blas.prepare_fixed(rows as u32, output as u32, input as u32)?;
            let receipt = blas.bound_plan_receipt()?;
            let entry = receipt["lt"]
                .as_array()
                .context("receipt lt array")?
                .iter()
                .find(|e| {
                    e["rows"] == rows
                        && e["output"] == output
                        && e["input"] == input
                        && e["row_family"] == false
                })
                .context("prepared fixed shape missing from receipt")?;
            assert_eq!(entry["algo_index"], serde_json::Value::Null);
            assert_eq!(entry["solution"], "hipblasGemmEx");
            first_receipt = Some(receipt);

            let w_h = crate::backend::gpu::ops::blas::row_invariance_half(
                0x1357_9BDF,
                output * input,
                false,
            );
            let x_h = crate::backend::gpu::ops::blas::row_invariance_half(
                0x2468_ACE0,
                rows * input,
                false,
            );
            let dw = s.clone_htod(&w_h)?;
            let dx = s.clone_htod(&x_h)?;
            let dy_tuned = s.alloc_zeros::<bf16>(rows * output)?;
            let dy_ref = s.alloc_zeros::<bf16>(rows * output)?;
            let w_t = view(&dw, s, 0, [output as u32, input as u32], [input as u64, 1])?;
            let x_t = view(&dx, s, 0, [rows as u32, input as u32], [input as u64, 1])?;
            let mut y_t = TensorMut(view(
                &dy_tuned,
                s,
                0,
                [rows as u32, output as u32],
                [output as u64, 1],
            )?);
            blas.linear_typed(
                crate::plan::op_contract::ExecutionPhase::Prefill,
                crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(w_t),
                x_t,
                &mut y_t,
            )?;
            let got = s.clone_dtoh(&dy_tuned)?;
            first_outputs.push(got.clone());

            let lt_ref = Blas::new(s.clone())?;
            lt_ref.prepare_fixed(rows as u32, output as u32, input as u32)?;
            let mut y_r = TensorMut(view(
                &dy_ref,
                s,
                0,
                [rows as u32, output as u32],
                [output as u64, 1],
            )?);
            lt_ref.linear_typed(
                crate::plan::op_contract::ExecutionPhase::Prefill,
                crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(w_t),
                x_t,
                &mut y_r,
            )?;
            let ref_got = s.clone_dtoh(&dy_ref)?;
            let bound = crate::backend::gpu::bf16_chain_bound(1, &[input]);
            let mut max_diff = 0.0f64;
            for (g, r) in got.iter().zip(&ref_got) {
                let (gf, rf) = (f64::from(g.to_f32()), f64::from(r.to_f32()));
                ensure!(gf.is_finite() && rf.is_finite(), "nonfinite tuned output");
                let diff = (gf - rf).abs();
                max_diff = max_diff.max(diff);
                ensure!(
                    diff <= 4.0 * bound * (rf.abs() + (input as f64).sqrt()) + 0.05,
                    "tuned GemmEx diverged from Lt ref for {shape:?}: diff={diff}"
                );
            }
            println!(
                "HIP_DENSE_TUNE shape=[{rows},{output},{input}] winner=hipblasGemmEx max_diff={max_diff:.6}"
            );
        }

        let cache_before: std::collections::BTreeMap<_, _> = std::fs::read_dir(&rt_dir)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .map(|e| {
                let name = e.file_name();
                let bytes = std::fs::read(e.path()).unwrap_or_default();
                (name, bytes)
            })
            .collect();
        let json_count = cache_before
            .keys()
            .filter(|k| k.to_string_lossy().ends_with(".json"))
            .count();
        ensure!(
            json_count == shapes.len(),
            "expected {} cache files, got {json_count}",
            shapes.len()
        );

        let mut blas2 = Blas::new(s.clone())?;
        blas2.set_runtime(&rt_dir);
        for (idx, &(rows, output, input)) in shapes.iter().enumerate() {
            blas2.prepare_fixed(rows as u32, output as u32, input as u32)?;
            let w_h = crate::backend::gpu::ops::blas::row_invariance_half(
                0x1357_9BDF,
                output * input,
                false,
            );
            let x_h = crate::backend::gpu::ops::blas::row_invariance_half(
                0x2468_ACE0,
                rows * input,
                false,
            );
            let dw = s.clone_htod(&w_h)?;
            let dx = s.clone_htod(&x_h)?;
            let dy = s.alloc_zeros::<bf16>(rows * output)?;
            let w_t = view(&dw, s, 0, [output as u32, input as u32], [input as u64, 1])?;
            let x_t = view(&dx, s, 0, [rows as u32, input as u32], [input as u64, 1])?;
            let mut y_t = TensorMut(view(
                &dy,
                s,
                0,
                [rows as u32, output as u32],
                [output as u64, 1],
            )?);
            blas2.linear_typed(
                crate::plan::op_contract::ExecutionPhase::Prefill,
                crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(w_t),
                x_t,
                &mut y_t,
            )?;
            let got2 = s.clone_dtoh(&dy)?;
            let diffs = got2
                .iter()
                .zip(&first_outputs[idx])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(
                diffs == 0,
                "cached GemmEx output differed on shape idx={idx}: diffs={diffs}"
            );
        }
        assert_eq!(first_receipt, Some(blas2.bound_plan_receipt()?));

        let cache_after: std::collections::BTreeMap<_, _> = std::fs::read_dir(&rt_dir)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .map(|e| {
                let name = e.file_name();
                let bytes = std::fs::read(e.path()).unwrap_or_default();
                (name, bytes)
            })
            .collect();
        ensure!(
            cache_before == cache_after,
            "cache hit wrote unexpected runtime files"
        );

        // Verify prepare_choice(..., Some(frozen)) honors Library with algorithm=None.
        let frozen_gemm_ex = Choice {
            identity: blas2.identity().clone(),
            shape: LinearShape {
                rows: 64,
                output: 256,
                input: 256,
            },
            bias: false,
            algorithm: None,
            workspace: 0,
            implementation: Implementation::Library,
            setup_median_ms: None,
        };
        let rebound = blas2.prepare_choice(frozen_gemm_ex.shape, None, Some(&frozen_gemm_ex))?;
        ensure!(rebound == frozen_gemm_ex, "frozen GemmEx rebind mismatch");
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&rt_dir);
    result
}

#[test]
#[ignore = "GPU window required; contiguous b_ld dense routing and padded isolation"]
fn b_ld_contiguous_uses_dense_selection_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let unique = format!(
        "ff-prn-bld-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    );
    let rt_dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&rt_dir)?;
    let result = (|| -> Result<()> {
        let mut blas = Blas::new(s.clone())?;
        blas.set_runtime(&rt_dir);

        let (rows, output, input) = (256usize, 2816usize, 4096usize);
        blas.prepare_fixed_b_ld(rows as u32, output as u32, input as u32, input as u32)?;
        let cache_count = || -> usize {
            std::fs::read_dir(&rt_dir)
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|ext| ext == "json"))
                .count()
        };
        ensure!(
            cache_count() == 1,
            "contiguous prepare_fixed_b_ld must populate dense-v1 cache; count={}",
            cache_count()
        );
        let receipt = blas.bound_plan_receipt()?;
        let entry = receipt["lt"]
            .as_array()
            .context("receipt lt array")?
            .iter()
            .find(|e| {
                e["rows"] == rows
                    && e["output"] == output
                    && e["input"] == input
                    && e["row_family"] == false
            })
            .context("contiguous b_ld shape missing from dense receipt")?;
        let is_row_invariant =
            entry["algo_index"].is_null() && entry["solution"] == "gemm_bf16_row_invariant";
        let is_fast_lt = entry["algo_index"].as_u64().is_some_and(|id| id != 6834)
            && !entry["solution"].as_str().unwrap_or("").is_empty();
        ensure!(
            is_row_invariant || is_fast_lt,
            "expected non-GemmEx fast winner on M=256 K=4096, got {entry}"
        );

        let w_h =
            crate::backend::gpu::ops::blas::row_invariance_half(0x1357_9BDF, output * input, false);
        let x_h =
            crate::backend::gpu::ops::blas::row_invariance_half(0x2468_ACE0, rows * input, false);
        let dw = s.clone_htod(&w_h)?;
        let dx = s.clone_htod(&x_h)?;
        let dy = s.alloc_zeros::<bf16>(rows * output)?;
        let w_t = view(&dw, s, 0, [output as u32, input as u32], [input as u64, 1])?;
        let x_t = view(&dx, s, 0, [rows as u32, input as u32], [input as u64, 1])?;
        let mut y_t = TensorMut(view(
            &dy,
            s,
            0,
            [rows as u32, output as u32],
            [output as u64, 1],
        )?);
        blas.linear_bf16_b_ld(w_t, x_t, &mut y_t, input)?;
        let got = s.clone_dtoh(&dy)?;
        let w_f64: Vec<f64> = w_h.iter().map(|v| f64::from(v.to_f32())).collect();
        let x_f64: Vec<f64> = x_h.iter().map(|v| f64::from(v.to_f32())).collect();
        let exact = fp64_product(
            &blas,
            LinearShape {
                rows,
                output,
                input,
            },
            &w_f64,
            &x_f64,
        )?;
        let mut diffs = 0usize;
        for (&g, &exp) in got.iter().zip(&exact) {
            if (f64::from(g.to_f32()) - exp).abs() > exp.abs() * 0.02 + 0.05 {
                diffs += 1;
            }
        }
        ensure!(diffs == 0, "contiguous b_ld output diverged: diffs={diffs}");

        // Padded execution on the contiguous-prepared shape must fail loudly.
        let pad_extra = input + 64;
        let dx_bad = s.alloc_zeros::<bf16>(rows * pad_extra)?;
        let x_bad_t = view(
            &dx_bad,
            s,
            0,
            [rows as u32, input as u32],
            [pad_extra as u64, 1],
        )?;
        ensure!(
            blas.linear_bf16_b_ld(w_t, x_bad_t, &mut y_t, pad_extra)
                .is_err()
        );

        // Unprepared padded execution and padded prepare_fixed_b_ld stay on pitched_b without touching dense-v1.
        let (bad_ld, pad_out, pad_in) = (1280usize, 1024usize, 1024usize);
        let dwp = s.alloc_zeros::<bf16>(pad_out * pad_in)?;
        let dxp = s.alloc_zeros::<bf16>(rows * bad_ld)?;
        let dyp = s.alloc_zeros::<bf16>(rows * pad_out)?;
        let wp_t = view(
            &dwp,
            s,
            0,
            [pad_out as u32, pad_in as u32],
            [pad_in as u64, 1],
        )?;
        let xp_t = view(&dxp, s, 0, [rows as u32, pad_in as u32], [bad_ld as u64, 1])?;
        let mut yp_t = TensorMut(view(
            &dyp,
            s,
            0,
            [rows as u32, pad_out as u32],
            [pad_out as u64, 1],
        )?);
        ensure!(
            blas.linear_bf16_b_ld(wp_t, xp_t, &mut yp_t, bad_ld)
                .is_err()
        );

        // Padded prepare_fixed_b_ld stays on pitched_b without touching dense-v1 cache,
        // and unprepared contiguous execution on that shape must fail loudly.
        blas.prepare_fixed_b_ld(rows as u32, pad_out as u32, pad_in as u32, bad_ld as u32)?;
        ensure!(
            cache_count() == 1,
            "padded prepare_fixed_b_ld unexpectedly wrote dense cache; count={}",
            cache_count()
        );
        blas.linear_bf16_b_ld(wp_t, xp_t, &mut yp_t, bad_ld)?;
        let xc_t = view(&dxp, s, 0, [rows as u32, pad_in as u32], [pad_in as u64, 1])?;
        ensure!(
            blas.linear_bf16_b_ld(wp_t, xc_t, &mut yp_t, pad_in)
                .is_err()
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&rt_dir);
    result
}

#[test]
fn positive_compute_units_rejects_zero_and_negative() -> Result<()> {
    assert_eq!(positive_compute_units(40)?, 40);
    assert!(positive_compute_units(0).is_err());
    assert!(positive_compute_units(-1).is_err());
    Ok(())
}

#[test]
fn pad_biased_input_requires_wmma_row_family() {
    let library = RowFamily::Library {
        algorithm: Algorithm::default(),
        index: 0,
    };
    for input in [2048, 8192] {
        assert!(!Blas::pad_biased_eligible(true, input, Some(library)));
        assert!(!Blas::pad_biased_eligible(true, input, None));
        assert!(!Blas::pad_biased_eligible(
            false,
            input,
            Some(RowFamily::Wmma)
        ));
        assert!(Blas::pad_biased_eligible(
            true,
            input,
            Some(RowFamily::Wmma)
        ));
    }
    assert!(!Blas::pad_biased_eligible(
        true,
        1024,
        Some(RowFamily::Wmma)
    ));
}

#[test]
fn row_family_gemm_ex_rules_and_cost() -> Result<()> {
    assert!(row_family_gemm_ex_eligible("gfx1151", false));
    assert!(
        !row_family_gemm_ex_eligible("gfx1100", false)
            && !row_family_gemm_ex_eligible("gfx1151", true)
    );
    for (ex, pad, a, b, want) in [
        (true, false, 1.0, 0.0, true),
        (false, false, 1.0, 0.0, false),
        (true, true, 1.0, 0.0, false),
        (true, false, 0.5, 0.0, false),
        (true, false, 1.0, 1.0, false),
    ] {
        assert_eq!(row_family_gemm_ex_dispatch(ex, pad, a, b), want);
    }
    let (rates, out, inp) = ((59.392e12, 256e9), 28_672usize, 5_376usize);
    let sh = |rows: usize| LinearShape {
        rows,
        output: out,
        input: inp,
    };
    for (rows, n, want) in [
        (39_747usize, 400usize, true),
        (1_020, 400, false),
        (515, 2, false),
        (4_103, 336, false),
        (4_103, 672, true),
        (7_189, 672, true),
    ] {
        let w = (out.div_ceil(64) * rows.div_ceil(64)) as f64 / 20.0;
        assert_eq!(
            Blas::row_family_gemm_ex_worth(sh(rows), n, wave_multiplier(w)?, rates),
            want
        );
    }
    assert!(!Blas::row_family_gemm_ex_worth(
        sh(39_747),
        400,
        1.0,
        (0.0, 256e9)
    ));
    Ok(())
}

#[test]
#[ignore = "authorized HIP window; FF_IN GemmEx live qualification, 39747 full-matrix check & controls"]
fn ffin_gemm_ex_qualification_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    if s.context().architecture() != "gfx1151" {
        return Ok(());
    }
    let (blas, rates) = (Blas::new(s.clone())?, (59.392e12, 256e9));
    let ffin = |rows| LinearShape {
        rows,
        output: 28_672,
        input: 5_376,
    };
    let ffout = LinearShape {
        rows: 39_747,
        output: 5_376,
        input: 14_336,
    };
    let mat = |b: &CudaSlice<bf16>, r, c| view(b, s, 0, [r as u32, c as u32], [c as u64, 1]);
    blas.bind_base_ffn_family(ffin(1024), false)?;
    blas.bind_base_ffn_family(ffout, true)?;

    for (rows, n) in [(515, 2), (1020, 400), (4103, 336), (7189, 336)] {
        blas.prepare_row_family(ffin(rows))?;
        ensure!(blas.row_family_identity(ffin(rows))? == "gemm_bf16_row_invariant");
        ensure!(!blas.qualify_row_family_gemm_ex(ffin(rows), n, rates, None)?);
    }
    let sh39 = ffin(39_747);
    blas.prepare_row_family(sh39)?;
    blas.prepare_row_family(ffout)?;
    ensure!(!blas.qualify_row_family_gemm_ex(ffout, 10_000, rates, None)?);
    ensure!(blas.row_family_gemm_ex.borrow().is_empty());
    ensure!(!blas.pad_ffn_input(28_672, 5_376) && blas.pad_ffn_input(5_376, 14_336));

    for (rows, want) in [(2048, "gemm_bf16_row_invariant"), (1008, "hipblasGemmEx")] {
        blas.prepare_row_family(ffin(rows))?;
        let t0 = std::time::Instant::now();
        blas.qualify_row_family_gemm_ex(ffin(rows), 100_000, rates, None)?;
        let got = blas.row_family_identity(ffin(rows))?;
        println!(
            "FFIN_QUAL rows={rows} selected={got} wall_ms={:.2}",
            t0.elapsed().as_secs_f64() * 1e3
        );
        ensure!(got == want);
    }

    let w39 = s.alloc_zeros::<bf16>(sh39.output * sh39.input)?;
    let x39 = s.alloc_zeros::<bf16>(sh39.rows * sh39.input)?;
    let y_ref = s.alloc_zeros::<bf16>(sh39.rows * sh39.output)?;
    let mut y_got = s.alloc_zeros::<bf16>(sh39.rows * sh39.output)?;
    let sc = [
        (w39.device_ptr(s).0, w39.len() * 2),
        (x39.device_ptr(s).0, x39.len() * 2),
        (y_got.device_ptr(s).0, y_got.len() * 2),
    ];
    ensure!(
        blas.qualify_row_family_gemm_ex(sh39, 400, rates, Some([sc[0], sc[0], sc[2]]))
            .is_err()
    );
    let t0 = std::time::Instant::now();
    ensure!(blas.qualify_row_family_gemm_ex(sh39, 400, rates, Some(sc))?);
    println!(
        "FFIN_QUAL rows=39747 selected={} wall_ms={:.2} borrowed=true",
        blas.row_family_identity(sh39)?,
        t0.elapsed().as_secs_f64() * 1e3
    );

    let (ev0, ev1) = (s.context().new_event(None)?, s.context().new_event(None)?);
    let ptrs39 = [
        w39.device_ptr(s).0,
        x39.device_ptr(s).0,
        y_ref.device_ptr(s).0,
    ];
    let wmma_ms = |r: usize| -> Result<f64> {
        ev0.record(s)?;
        blas.launch_row_invariant_wmma([sh39, ffin(r)], ptrs39, [1.0, 0.0], 0, 0, None)?;
        ev1.record(s)?;
        ev1.synchronize()?;
        Ok(f64::from(ev0.elapsed_ms(&ev1)?))
    };
    let (ref2048_ms, full_ms) = (wmma_ms(2048)?, wmma_ms(39_747)?);
    let est_ms = ref2048_ms * (39_747.0 / 2048.0) * 0.98;
    println!(
        "FFIN_EXTRAP_CHECK ref2048={ref2048_ms:.3} est={est_ms:.3} full={full_ms:.3} ratio={:.4}",
        est_ms / full_ms
    );
    ensure!(est_ms < full_ms);

    let as_ex = blas.fixed_plan_cost(sh39, false, true)?;
    blas.row_family_gemm_ex.borrow_mut().insert(sh39, false);
    ensure!(
        as_ex == blas.fixed_plan_cost(sh39, false, true)? && blas.fixed_workspace(sh39, true)? == 0
    );
    blas.row_family_gemm_ex.borrow_mut().insert(sh39, true);
    let receipt = blas.bound_plan_receipt()?;
    let entries = receipt["lt"].as_array().context("receipt lt")?;
    for (rows, want) in [(2048, "gemm_bf16_row_invariant"), (39_747, "hipblasGemmEx")] {
        let e = entries
            .iter()
            .find(|e| e["rows"] == rows && e["output"] == 28_672 && e["row_family"] == true)
            .context("receipt row")?;
        ensure!(e["solution"] == want && e["kernel"] == want);
    }
    let alt = Blas::empty_projections(blas.workspace_bytes());
    blas.exchange_projections(&alt);
    blas.bind_base_ffn_family(ffin(1024), false)?;
    blas.prepare_row_family(sh39)?;
    ensure!(blas.row_family_identity(sh39)? == "hipblasGemmEx");
    blas.exchange_projections(&alt);

    let (wt39, xt39, yp) = (
        mat(&w39, 28_672, 5_376)?,
        mat(&x39, 39_747, 5_376)?,
        y_got.device_ptr(s).0,
    );
    let mut yt39 = TensorMut(mat(&y_got, 39_747, 28_672)?);
    blas.linear_row_family(wt39, xt39, &mut yt39, 1.0, 0.0)?;
    let [d, nf, nz] = blas.compare_row_repeat_bf16(yp, &y_ref, [39_747, 28_672, 39_747])?;
    ensure!(d == 0 && nf == 0 && nz > 0);
    let mut yt1 = TensorMut(mat(&y_got, 1008, 28_672)?);
    for (a, b) in [(1.0f32, 1.0f32), (0.5f32, 0.0f32)] {
        blas.linear_row_family(wt39, mat(&x39, 1008, 5_376)?, &mut yt1, a, b)?;
        ensure!(blas.compare_row_repeat_bf16(yp, &y_ref, [1008, 28_672, 64])?[0] > 0);
    }
    blas.linear_row_family(wt39, xt39, &mut yt39, 1.0, 0.0)?;
    let idx = 128usize * 28_672 + 137;
    let orig = s.clone_dtoh(&y_got.slice(idx..idx + 1))?[0];
    for (bits, col) in [(orig.to_bits() ^ 1, 0usize), (0x7f80, 1)] {
        s.memcpy_htod(&[bf16::from_bits(bits)], &mut y_got.slice_mut(idx..idx + 1))?;
        ensure!(blas.compare_row_repeat_bf16(yp, &y_ref, [39_747, 28_672, 64])?[col] == 1);
    }
    for _ in 0..2 {
        blas.linear_row_family(wt39, xt39, &mut yt39, 1.0, 0.0)?;
    }
    s.synchronize()?;
    println!("FFIN_GEMM_EX_QUAL PASS");
    Ok(())
}
