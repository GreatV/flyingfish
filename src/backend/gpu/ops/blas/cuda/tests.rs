use super::*;
use half::f16;

#[test]
#[ignore = "GPU window required"]
fn skinny_staging_row_buckets_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::ops::linear::Bf16F32Plan;
    crate::test_support::gpu_window("GPU window required")?;
    let d = Device::new(0)?;
    let ops = Ops::new(&d.ctx)?;
    let b = Blas::new(
        &d,
        &ops,
        &std::env::temp_dir(),
        Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "skinny staging".into(),
        )),
    )?;
    let stream = &d.stream;
    let narrow = |v: f32| {
        if d.info.arch.fp16_stored_half() {
            bf16::from_bits(f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let (n, k) = (67usize, 512usize);
    let w = stream.clone_htod(
        &(0..n * k)
            .map(|i| narrow(((i * 17 + i / k) % 11) as f32 - 5.))
            .collect::<Vec<_>>(),
    )?;
    let x = stream.clone_htod(
        &(0..16 * k)
            .map(|i| narrow(((i * 19 + i / k) % 7) as f32 - 3.))
            .collect::<Vec<_>>(),
    )?;
    for m in [8, 9, 1, 16, 8] {
        let shape = LinearShape {
            rows: m,
            output: n,
            input: k,
        };
        b.prepare_skinny(shape)?;
        let mut y = stream.alloc_zeros::<bf16>(m * n)?;
        let wide = stream.alloc_zeros::<f32>(m * n)?;
        let xf = view(&x, stream, 0, [m as u32, k as u32], [k as u64, 1])?;
        let wf = view(&w, stream, 0, [n as u32, k as u32], [k as u64, 1])?;
        let yf = view(&wide, stream, 0, [m as u32, n as u32], [n as u64, 1])?;
        let wide_plan = Bf16F32Plan::new(&d.ctx, xf, wf, yf)?;
        d.finish_upload()?;
        for graph in [false, true] {
            let mut launch = || -> Result<()> {
                b.skinny(&w, &x.slice(..m * k), &mut y.slice_mut(..), shape)?;
                wide_plan.run(stream)
            };
            if graph {
                stream.synchronize()?;
                crate::backend::gpu::testing::capture(stream, launch)?.launch()?;
            } else {
                launch()?;
            }
            let small = stream.clone_dtoh(&y)?;
            let large = stream.clone_dtoh(&wide)?;
            for r in 0..m {
                for o in 0..n {
                    let expected = (0..k)
                        .map(|c| {
                            ((((o * k + c) * 17 + o) % 11) as i32 - 5)
                                * ((((r * k + c) * 19 + r) % 7) as i32 - 3)
                        })
                        .sum::<i32>() as f32;
                    ensure!(
                        large[r * n + o].to_bits() == expected.to_bits()
                            && small[r * n + o].to_bits() == narrow(expected).to_bits(),
                        "skinny m={m} r={r} o={o}"
                    );
                }
            }
            ensure!(
                m == 1 || small[..n] != small[n..2 * n],
                "row displacement control"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "exclusive CUDA window and an empty FLYINGFISH_RUNTIME_DIR"]
fn m1_calibration_binds_skinny_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    ensure!(
        std::fs::read_dir(&runtime)?.next().is_none(),
        "runtime must be empty"
    );
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let stream = &device.stream;
    for output in [32, 2048] {
        let shape = LinearShape {
            rows: 1,
            output,
            input: 2048,
        };
        let mut cold = Blas::new(
            &device,
            &ops,
            &runtime,
            Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                true,
                "cold M1 gate".into(),
            )),
        )?;
        cold.prepare(128, output, shape.input)?;
        assert!(cold.skinny_plans.borrow().is_empty());
        let w = stream.clone_htod(&crate::backend::gpu::random(output * shape.input, 13))?;
        let x = stream.clone_htod(&crate::backend::gpu::random(shape.input, 17))?;
        cold.calibrate_shape(&w, &x.slice(..), shape, &mut None)?;
        let mut y = stream.alloc_zeros::<bf16>(output)?;
        cold.skinny(&w, &x.slice(..), &mut y.slice_mut(..), shape)?;
        let expected = stream.clone_dtoh(&y)?;
        ensure!(
            expected.iter().all(|v| v.is_finite()),
            "nonfinite M1 reference"
        );
        let path = cold.choice_path(shape);
        let mut cache: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let skinny = serde_json::to_value(LinearImpl::Skinny)?;
        for trial in cache["trials"]
            .as_array_mut()
            .context("linear trials missing")?
        {
            let median = if trial["implementation"] == skinny {
                1.0
            } else {
                2.0
            };
            for key in ["median_us", "p10_us", "p90_us"] {
                trial[key] = median.into();
            }
        }
        cache["choice"]["implementation"] = skinny;
        cache["choice"]["median_us"] = 1.0.into();
        let frozen = serde_json::to_vec(&cache)?;
        std::fs::write(&path, &frozen)?;
        for cached_calibration in [false, true] {
            let mut loaded = Blas::new(
                &device,
                &ops,
                &runtime,
                Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                    false,
                    "frozen M1 gate".into(),
                )),
            )?;
            assert!(loaded.skinny_plans.borrow().is_empty());
            if cached_calibration {
                let mut scratch = None;
                loaded.calibrate_shape(&w, &x.slice(..), shape, &mut scratch)?;
                assert!(scratch.is_none());
            } else {
                loaded.load_choices(&std::collections::BTreeSet::from([shape]))?;
            }
            for graph in [false, true] {
                let mut launch = || {
                    loaded.linear(
                        &w,
                        &x.slice(..),
                        &mut y.slice_mut(..),
                        1,
                        output,
                        shape.input,
                    )
                };
                if graph {
                    crate::backend::gpu::testing::capture(stream, launch)?.launch()?;
                } else {
                    launch()?;
                }
                let actual = stream.clone_dtoh(&y)?;
                ensure!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "DEFECT M1 frozen Skinny output changed: {shape:?} cached_calibration={cached_calibration} graph={graph}"
                );
            }
            ensure!(std::fs::read(&path)? == frozen, "frozen M1 cache changed");
        }
        println!(
            "PASS M1_SKINNY_BINDING weight=[{output},2048] cold=true cached_calibration=true frozen_load=true eager_graph_bits=0 fixture=planted_frozen_skinny"
        );
    }
    Ok(())
}

#[test]
fn algorithm_identity_survives_heuristic_reordering() -> Result<()> {
    let a = LtAlgorithm {
        id: 7,
        tile: 20,
        split_k: 1,
        reduction: 0,
        swizzle: 0,
        custom: 0,
        stages: 16,
        inner: 0,
        cluster: 0,
    };
    let b = LtAlgorithm { tile: 21, ..a };
    let original = [LinearImpl::CublasLt(a), LinearImpl::CublasLt(b)];
    let reordered = [original[1].clone(), original[0].clone()];
    assert_eq!(algorithm_index(&original, &original[0])?, 0);
    assert_eq!(algorithm_index(&reordered, &original[0])?, 1);
    for wrong in [
        LtAlgorithm { id: 8, ..a },
        LtAlgorithm { tile: 22, ..a },
        LtAlgorithm { stages: 17, ..a },
    ] {
        assert!(algorithm_index(&original, &LinearImpl::CublasLt(wrong)).is_err());
    }
    assert!(algorithm_index(&[original[0].clone(), original[0].clone()], &original[0]).is_err());
    Ok(())
}

/// Only the i32-cast paths (rows == 1 cuBLAS and skinny) are bounded.
#[test]
fn linear_dimensions_must_fit_i32() {
    use crate::backend::setup::DeviceArchitecture::Cuda;
    assert_eq!(Blas::initial_lt_workspace_bytes(&Cuda(89)), 4 * 1024 * 1024);
    assert_eq!(
        Blas::initial_lt_workspace_bytes(&Cuda(90)),
        32 * 1024 * 1024
    );
    checked_dims(1, 5120, 17408).expect("Q38 M1 shape");
    checked_dims(16, 17408, 5120).expect("skinny-bounded rows");
    checked_dims(2048, 17408, 5120).expect("multi-row Lt shape passes the pure check");
    assert!(checked_dims(1, (i32::MAX as usize) + 1, 17408).is_err());
    assert!(checked_dims(1, 5120, (i32::MAX as usize) + 1).is_err());
    assert!(checked_dims(0, 5120, 17408).is_err());
    for (output, input, tiny) in [(32, 2, true), (65, 256, false)] {
        for rows in [1, 16] {
            let launch = Blas::skinny_launch(
                LinearShape {
                    rows,
                    output,
                    input,
                },
                tiny,
            )
            .expect("supported skinny shape");
            assert_eq!(
                launch.grid_dim.0 as usize,
                if tiny { output } else { output.div_ceil(16) }
            );
            assert_eq!(
                launch.shared_mem_bytes,
                if tiny {
                    16
                } else if rows <= 8 {
                    27_648
                } else {
                    36_864
                }
            );
        }
    }
    for (rows, output, input, tiny) in [
        (1, 32, 129, true),
        (1, 65, 128, false),
        (1, 32, 128, false),
        (0, 32, 128, true),
        (17, 32, 128, true),
    ] {
        assert!(
            Blas::skinny_launch(
                LinearShape {
                    rows,
                    output,
                    input
                },
                tiny
            )
            .is_err()
        );
    }
}

struct Floor {
    name: &'static str,
    m: i32,
    out: i32,
    k: i32,
    tiny: i32,
    pad_k: i32,
    tile: bool,
    max_abs: f64,
    rmse: f64,
}

// Twice the 2026-11-19T10:35:51Z floor. eps_min 1e-6 / 1e-7 does not bind.
const FLOOR: &[Floor] = &[
    Floor {
        name: "tiny1",
        m: 1,
        out: 8,
        k: 32,
        tiny: 1,
        pad_k: 0,
        tile: false,
        max_abs: 0.015625,
        rmse: 0.0126576966,
    },
    Floor {
        name: "full16",
        m: 16,
        out: 48,
        k: 256,
        tiny: 0,
        pad_k: 0,
        tile: false,
        max_abs: 1.0,
        rmse: 0.167570942,
    },
    Floor {
        name: "m17",
        m: 17,
        out: 32,
        k: 256,
        tiny: 0,
        pad_k: 0,
        tile: true,
        max_abs: 0.5,
        rmse: 0.154278528,
    },
    Floor {
        name: "prod64",
        m: 64,
        out: 5376,
        k: 5376,
        tiny: 0,
        pad_k: 0,
        tile: true,
        max_abs: 4.0,
        rmse: 0.73971736,
    },
    Floor {
        name: "tail12",
        m: 8,
        out: 32,
        k: 12,
        tiny: 0,
        pad_k: 256,
        tile: true,
        max_abs: 0.125,
        rmse: 0.037559314,
    },
];

struct Draw(u32);

impl Draw {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 * (1.0 / 16777216.0) * 6.0 - 3.0
    }
}

struct Row {
    w: u64,
    x: u64,
    y: u64,
    out: i32,
    k: i32,
    m: i32,
    tiny: i32,
}

fn launch_row(stream: &Arc<CudaStream>, function: &CudaFunction, row: Row) -> Result<()> {
    let (grid_x, grid_y, smem) = if row.tiny != 0 {
        (row.out as u32, row.m as u32, 16)
    } else {
        (
            (row.out as u32).div_ceil(16),
            1,
            crate::backend::gpu::ops::linear::skinny_stage_bytes(row.m as usize),
        )
    };
    unsafe {
        stream
            .launch_builder(function)
            .arg(&row.w)
            .arg(&row.x)
            .arg(&row.y)
            .arg(&row.out)
            .arg(&row.k)
            .arg(&(i64::from(row.k)))
            .arg(&row.m)
            .arg(&row.tiny)
            .launch(LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: smem,
            })?;
    }
    Ok(())
}

fn rounded_pair(draw: &mut Draw, rows: i32, cols: i32, live: i32) -> (Vec<bf16>, Vec<f16>) {
    let mut b = Vec::with_capacity((rows as usize) * (cols as usize));
    let mut f = Vec::with_capacity((rows as usize) * (cols as usize));
    for _row in 0..rows {
        for col in 0..cols {
            let v = if col < live { draw.next() } else { 0.0 };
            let bits = bf16::from_f32(v);
            b.push(bits);
            f.push(f16::from_f32(bits.to_f32()));
        }
    }
    (b, f)
}

fn distance(fp: &[f16], bf: &[bf16]) -> (f64, f64) {
    let mut max_abs = 0.0f64;
    let mut sse = 0.0f64;
    for (a, b) in fp.iter().zip(bf) {
        let d = f64::from(a.to_f32()) - f64::from(b.to_f32());
        max_abs = max_abs.max(d.abs());
        sse += d * d;
    }
    (max_abs, (sse / fp.len() as f64).sqrt())
}

fn score_cell(
    stream: &Arc<CudaStream>,
    bf16_fn: &CudaFunction,
    fp16_fn: &CudaFunction,
    draw: &mut Draw,
    cell: &Floor,
) -> Result<bool> {
    let bf_k = if cell.pad_k > 0 { cell.pad_k } else { cell.k };
    let y_n = (cell.m as usize)
        .checked_mul(cell.out as usize)
        .context("output extent")?;
    let (hw, fw) = rounded_pair(draw, cell.out, bf_k, cell.k);
    let (hx, fx) = rounded_pair(draw, cell.m, bf_k, cell.k);
    let dw = stream.clone_htod(&hw)?;
    let dx = stream.clone_htod(&hx)?;
    let mut dy = stream.alloc_zeros::<bf16>(y_n)?;
    {
        let (wp, _wg) = dw.device_ptr(stream);
        let (xp, _xg) = dx.device_ptr(stream);
        let (yp, _yg) = dy.device_ptr_mut(stream);
        if cell.tile {
            let mut m0 = 0i32;
            while m0 < cell.m {
                let mt = (cell.m - m0).min(16);
                launch_row(
                    stream,
                    bf16_fn,
                    Row {
                        w: wp,
                        x: xp + (m0 as u64) * (bf_k as u64) * 2,
                        y: yp + (m0 as u64) * (cell.out as u64) * 2,
                        out: cell.out,
                        k: bf_k,
                        m: mt,
                        tiny: 0,
                    },
                )?;
                m0 += 16;
            }
        } else {
            launch_row(
                stream,
                bf16_fn,
                Row {
                    w: wp,
                    x: xp,
                    y: yp,
                    out: cell.out,
                    k: bf_k,
                    m: cell.m,
                    tiny: cell.tiny,
                },
            )?;
        }
    }
    let (mut ew, ex, fp_k) = if cell.pad_k > 0 {
        let mut pw = Vec::new();
        let mut px = Vec::new();
        for row in 0..cell.out as usize {
            let start = row * bf_k as usize;
            pw.extend_from_slice(&fw[start..start + cell.k as usize]);
        }
        for row in 0..cell.m as usize {
            let start = row * bf_k as usize;
            px.extend_from_slice(&fx[start..start + cell.k as usize]);
        }
        (stream.clone_htod(&pw)?, stream.clone_htod(&px)?, cell.k)
    } else {
        (stream.clone_htod(&fw)?, stream.clone_htod(&fx)?, bf_k)
    };
    let mut ey = stream.alloc_zeros::<f16>(y_n)?;
    {
        let (ewp, _ewg) = ew.device_ptr(stream);
        let (exp, _exg) = ex.device_ptr(stream);
        let (eyp, _eyg) = ey.device_ptr_mut(stream);
        launch_row(
            stream,
            fp16_fn,
            Row {
                w: ewp,
                x: exp,
                y: eyp,
                out: cell.out,
                k: fp_k,
                m: cell.m,
                tiny: cell.tiny,
            },
        )?;
    }
    let hy = stream.clone_dtoh(&dy)?;
    let fy = stream.clone_dtoh(&ey)?;
    ensure!(
        hy.iter().all(|v| v.is_finite()) && fy.iter().all(|v| v.is_finite()),
        "non-finite output {}",
        cell.name
    );
    if cell.name == "full16" {
        let mut flipped = fw;
        let before = flipped[3].to_bits();
        flipped[3] = f16::from_f32(flipped[3].to_f32() + 1.0);
        ensure!(flipped[3].to_bits() != before, "bit flip no-op");
        stream.memcpy_htod(&flipped, &mut ew)?;
        {
            let (ewp, _ewg) = ew.device_ptr(stream);
            let (exp, _exg) = ex.device_ptr(stream);
            let (eyp, _eyg) = ey.device_ptr_mut(stream);
            launch_row(
                stream,
                fp16_fn,
                Row {
                    w: ewp,
                    x: exp,
                    y: eyp,
                    out: cell.out,
                    k: fp_k,
                    m: cell.m,
                    tiny: cell.tiny,
                },
            )?;
        }
        let fy1 = stream.clone_dtoh(&ey)?;
        let changed = fy
            .iter()
            .zip(&fy1)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("FLIP full16 changed={changed} of {y_n}");
        ensure!(changed > 0, "bit flip left the output unchanged");
    }
    let (max_abs, rmse) = distance(&fy, &hy);
    let pass = max_abs <= cell.max_abs && rmse <= cell.rmse;
    println!(
        "CASE {} m={} out={} in={} tiny={} max_abs={max_abs:.8} rmse={rmse:.8} n={y_n} bound_abs={} bound_rmse={} {}",
        cell.name,
        cell.m,
        cell.out,
        cell.k,
        cell.tiny,
        cell.max_abs,
        cell.rmse,
        if pass { "PASS" } else { "DEFECT" }
    );
    Ok(pass)
}

fn check_skinny_range(
    stream: &Arc<CudaStream>,
    module: &Arc<cudarc::driver::CudaModule>,
    fp16_store: bool,
) -> Result<()> {
    use crate::backend::gpu::ops::linear::skinny_fault::StoreFault;
    let store = StoreFault::new(module.clone(), stream)?;
    let half = module.load_function("gemm_skinny_bf16")?;
    let wide = module.load_function("gemm_skinny_bf16_f32")?;
    let (out, k) = (32usize, 256usize);
    let mut weights = vec![f16::ZERO; out * k];
    for row in weights.chunks_exact_mut(k) {
        row[0] = f16::from_f32(256.0);
        row[1] = f16::ONE;
    }
    let weights = stream.clone_htod(&weights)?;
    let (wp, _wg) = weights.device_ptr(stream);
    for m in [1usize, 16] {
        let mut x = stream.alloc_zeros::<f16>(m * k)?;
        let safe = stream.alloc_zeros::<f16>(m * k)?;
        let mut y = stream.alloc_zeros::<f16>(m * out)?;
        let mut safe_y = stream.alloc_zeros::<f16>(m * out)?;
        let mut wide_y = stream.alloc_zeros::<f32>(m * out)?;
        let xp = x.device_ptr(stream).0;
        let safe_xp = safe.device_ptr(stream).0;
        let yp = y.device_ptr_mut(stream).0;
        let safe_yp = safe_y.device_ptr_mut(stream).0;
        let wide_yp = wide_y.device_ptr_mut(stream).0;
        for tiny in [0, 1] {
            let project = |x, y| {
                store.run(stream, || {
                    launch_row(
                        stream,
                        &half,
                        Row {
                            w: wp,
                            x,
                            y,
                            out: out as i32,
                            k: k as i32,
                            m: m as i32,
                            tiny,
                        },
                    )
                })
            };
            stream.synchronize()?;
            let graph = crate::backend::gpu::testing::capture(stream, || {
                project(xp, yp)?;
                project(safe_xp, safe_yp)
            })?;
            for replay in [false, true] {
                for (first, second, valid) in [
                    (256.0, -32.0, true),
                    (256.0, 0.0, false),
                    (256.0, -32.0, true),
                    (-256.0, 0.0, false),
                    (-256.0, 32.0, true),
                    (f32::NAN, 0.0, false),
                    (256.0, -32.0, true),
                ] {
                    let mut input = vec![f16::ZERO; m * k];
                    for row in input.chunks_exact_mut(k) {
                        row[0] = f16::from_f32(first);
                        row[1] = f16::from_f32(second);
                    }
                    stream.memcpy_htod(&input, &mut x)?;
                    let result = if replay {
                        graph.launch()
                    } else {
                        project(xp, yp)
                    };
                    if valid {
                        result?;
                        let expected = f16::from_f32(first * 256.0 + second);
                        ensure!(
                            stream.clone_dtoh(&y)?.iter().all(|v| *v == expected),
                            "skinny store value m={m} tiny={tiny} replay={replay} expected={expected}"
                        );
                    } else {
                        let err = result.expect_err("skinny GEMM accepted overflow or NaN");
                        ensure!(
                            err.to_string().contains("skinny GEMM FP16 output"),
                            "unexpected skinny error: {err:#}"
                        );
                    }
                    if first == 256.0 && second == 0.0 && !valid && !replay && tiny == 0 {
                        unsafe {
                            stream
                                .launch_builder(&wide)
                                .arg(&wp)
                                .arg(&xp)
                                .arg(&wide_yp)
                                .arg(&(out as i32))
                                .arg(&(k as i32))
                                .arg(&(k as i64))
                                .arg(&(m as i32))
                                .launch(Blas::skinny_launch(
                                    LinearShape {
                                        rows: m,
                                        output: out,
                                        input: k,
                                    },
                                    false,
                                )?)?;
                        }
                        ensure!(
                            stream.clone_dtoh(&wide_y)?.iter().all(|&v| v == 65_536.0),
                            "F32 skinny GEMM lost exact +65536 at m={m}"
                        );
                    }
                }
            }
        }
    }
    if fp16_store && let Ok(mixed) = module.load_function("gemm_skinny_bf16_weight_f16_input_f32") {
        let x = stream.clone_htod(&vec![f16::ZERO; k])?;
        let mut w_buf = stream.alloc_zeros::<bf16>(out * k)?;
        let mut y_buf = stream.alloc_zeros::<f32>(out)?;
        let mut run_mixed = |w_val: bf16, w_buf: &mut CudaSlice<bf16>| -> Result<()> {
            let mut host = vec![bf16::ZERO; out * k];
            host[0] = w_val;
            stream.memcpy_htod(&host, w_buf)?;
            store.run(stream, || unsafe {
                stream
                    .launch_builder(&mixed)
                    .arg(&w_buf.device_ptr(stream).0)
                    .arg(&x.device_ptr(stream).0)
                    .arg(&y_buf.device_ptr_mut(stream).0)
                    .arg(&(out as i32))
                    .arg(&(k as i32))
                    .arg(&(k as i64))
                    .arg(&1i32)
                    .launch(Blas::skinny_launch(
                        LinearShape {
                            rows: 1,
                            output: out,
                            input: k,
                        },
                        false,
                    )?)?;
                Ok(())
            })
        };
        run_mixed(bf16::from_f32(65280.0), &mut w_buf)?;
        for bad in [
            bf16::from_f32(65536.0),
            bf16::from_f32(-73728.0),
            bf16::NAN,
            bf16::INFINITY,
        ] {
            let err = run_mixed(bad, &mut w_buf)
                .expect_err("skinny mixed weight decode overflow escaped");
            ensure!(
                err.to_string().contains("skinny GEMM FP16 output"),
                "unexpected mixed skinny error: {err:#}"
            );
        }
        run_mixed(bf16::from_f32(65280.0), &mut w_buf)?;
    }
    Ok(())
}

#[test]
#[ignore = "FP16 skinny GEMM boundaries and BF16 production floor"]
fn gemm_skinny_fp16_matches_bf16_floor_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let sm = cubin::capability(&device.ctx)?;
    let name = if sm == 75 {
        "gemm_skinny"
    } else {
        "gemm_skinny_fp16"
    };
    let fp16_module = cubin::module(&device.ctx, name)?;
    let stream = &device.stream;
    check_skinny_range(stream, &fp16_module, sm == 75)?;
    println!("SKINNY_FP16_RANGE_SUMMARY sm={sm} half_cases=56 wide_cases=2 defects=0");
    if sm == 75 {
        return Ok(());
    }
    let fp16 = fp16_module.load_function("gemm_skinny_bf16")?;
    let bf16_module = cubin::module(&device.ctx, "gemm_skinny")?;
    let bf16_fn = bf16_module.load_function("gemm_skinny_bf16")?;
    println!("GPU sm_{sm}");
    let mut draw = Draw(1);
    let mut defects = 0usize;
    for cell in FLOOR {
        if !score_cell(stream, &bf16_fn, &fp16, &mut draw, cell)? {
            defects += 1;
        }
    }
    ensure!(defects == 0, "FP16_GEMM defects={defects}");
    println!("FP16_GEMM cells={} defects={defects}", FLOOR.len());
    Ok(())
}

struct Dot {
    rows: usize,
    output: usize,
    input: usize,
    scale: f32,
}

fn cycle(index: usize, step: usize) -> f32 {
    const VALUES: [f32; 4] = [0.5, 1.0, 2.0, -1.0];
    VALUES[(index * step) % 4]
}

fn fill_weight(output: usize, input: usize) -> Vec<f32> {
    let mut weight = Vec::with_capacity(output * input);
    for o in 0..output {
        for k in 0..input {
            weight.push(cycle(o + k, 3));
        }
    }
    weight
}

fn fill_x(rows: usize, input: usize) -> Vec<f32> {
    let mut x = Vec::with_capacity(rows * input);
    for r in 0..rows {
        for k in 0..input {
            x.push(cycle(r + k, 1));
        }
    }
    x
}

fn fill_bias(output: usize) -> Vec<f32> {
    (0..output)
        .map(|o| if o % 2 == 0 { 1.0 } else { -1.0 })
        .collect()
}

/// Bit patterns in the device's stored half type.
fn stored(values: &[f32], half_dtype: sys::cudaDataType_t) -> Vec<half::bf16> {
    values
        .iter()
        .map(|&value| match half_dtype {
            sys::cudaDataType_t::CUDA_R_16F => {
                half::bf16::from_bits(f16::from_f32(value).to_bits())
            }
            _ => half::bf16::from_f32(value),
        })
        .collect()
}

fn host_dot(weight: &[f32], x: &[f32], bias: Option<&[f32]>, dot: Dot) -> Vec<f32> {
    let mut y = vec![0f32; dot.rows * dot.output];
    for r in 0..dot.rows {
        let xrow = &x[r * dot.input..(r + 1) * dot.input];
        for o in 0..dot.output {
            let wrow = &weight[o * dot.input..(o + 1) * dot.input];
            let mut acc = 0f32;
            for (wv, xv) in wrow.iter().zip(xrow) {
                acc += wv * xv;
            }
            acc *= dot.scale;
            if let Some(values) = bias {
                acc += values[o];
            }
            y[r * dot.output + o] = acc;
        }
    }
    y
}

fn mat2<T: Copy>(
    ptr: u64,
    rows: usize,
    cols: usize,
) -> Result<crate::backend::gpu::contracts::Tensor<T, 2>> {
    unsafe {
        crate::backend::gpu::contracts::Tensor::new(
            ptr,
            [rows as u32, cols as u32],
            [cols as u64, 1],
            (rows * cols * std::mem::size_of::<T>()) as u64,
        )
    }
}

fn mat2_mut<T: Copy>(
    ptr: u64,
    rows: usize,
    cols: usize,
) -> Result<crate::backend::gpu::contracts::TensorMut<T, 2>> {
    unsafe {
        crate::backend::gpu::contracts::TensorMut::new(
            ptr,
            [rows as u32, cols as u32],
            [cols as u64, 1],
            (rows * cols * std::mem::size_of::<T>()) as u64,
        )
    }
}

fn vec1<T: Copy>(ptr: u64, n: usize) -> Result<crate::backend::gpu::contracts::Tensor<T, 1>> {
    unsafe {
        crate::backend::gpu::contracts::Tensor::new(
            ptr,
            [n as u32],
            [1],
            (n * std::mem::size_of::<T>()) as u64,
        )
    }
}

enum WideMode<'a> {
    Host,
    Device(f32),
    Biased(&'a CudaSlice<half::bf16>, &'a [f32]),
}

struct WideCheck<'a> {
    blas: &'a Blas,
    stream: &'a Arc<CudaStream>,
    rows: usize,
    output: usize,
    max_abs: f64,
    rmse: f64,
}

impl WideCheck<'_> {
    fn run(&self, label: &str, input: usize, mode: WideMode<'_>) -> Result<()> {
        let weight_f32 = fill_weight(self.output, input);
        let x_f32 = fill_x(self.rows, input);
        let (scale, bias_f32) = match mode {
            WideMode::Host => (1.0, None),
            WideMode::Device(s) => (s, None),
            WideMode::Biased(_, b) => (1.0, Some(b)),
        };
        let expected = host_dot(
            &weight_f32,
            &x_f32,
            bias_f32,
            Dot {
                rows: self.rows,
                output: self.output,
                input,
                scale,
            },
        );
        let w = self
            .stream
            .clone_htod(&stored(&weight_f32, self.blas.half_dtype))?;
        let xv = self
            .stream
            .clone_htod(&stored(&x_f32, self.blas.half_dtype))?;
        let mut y = self.stream.alloc_zeros::<f32>(self.rows * self.output)?;
        match mode {
            WideMode::Host => {
                self.blas
                    .prepare_wide_f32(self.rows, self.output, input, false)?;
                let wt = mat2::<half::bf16>(w.device_ptr(self.stream).0, self.output, input)?;
                let xt = mat2::<half::bf16>(xv.device_ptr(self.stream).0, self.rows, input)?;
                let mut yt =
                    mat2_mut::<f32>(y.device_ptr_mut(self.stream).0, self.rows, self.output)?;
                self.blas.linear_wide_f32(wt, xt, &mut yt)?;
            }
            WideMode::Device(s) => {
                let alpha = self.stream.clone_htod(&[s])?;
                let beta = self.stream.clone_htod(&[0f32])?;
                self.blas
                    .prepare_wide_f32(self.rows, self.output, input, true)?;
                let wt = mat2::<half::bf16>(w.device_ptr(self.stream).0, self.output, input)?;
                let xt = mat2::<half::bf16>(xv.device_ptr(self.stream).0, self.rows, input)?;
                let mut yt =
                    mat2_mut::<f32>(y.device_ptr_mut(self.stream).0, self.rows, self.output)?;
                let ap = alpha.device_ptr(self.stream).0;
                let bp = beta.device_ptr(self.stream).0;
                self.blas.linear_wide_f32_device(wt, xt, &mut yt, ap, bp)?;
            }
            WideMode::Biased(bias_dev, _) => {
                let bias = vec1::<half::bf16>(bias_dev.device_ptr(self.stream).0, self.output)?;
                self.blas.prepare_biased_f32(
                    u32::try_from(self.rows)?,
                    u32::try_from(self.output)?,
                    u32::try_from(input)?,
                    bias,
                )?;
                let wt = mat2::<half::bf16>(w.device_ptr(self.stream).0, self.output, input)?;
                let xt = mat2::<half::bf16>(xv.device_ptr(self.stream).0, self.rows, input)?;
                let mut yt =
                    mat2_mut::<f32>(y.device_ptr_mut(self.stream).0, self.rows, self.output)?;
                self.blas.linear_biased_f32(wt, bias, xt, &mut yt)?;
            }
        }
        self.stream.synchronize()?;
        let actual = self.stream.clone_dtoh(&y)?;
        let (max_abs, rmse) = crate::numerics::verify::max_abs_rmse(label, &actual, &expected)?;
        println!("f32_output_lt {label} input={input} max_abs={max_abs} rmse={rmse}");
        ensure!(
            max_abs <= self.max_abs && rmse <= self.rmse,
            "{label} max_abs={max_abs} rmse={rmse}"
        );
        Ok(())
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn stored_bias_rounding_gpu() -> Result<()> {
    use crate::backend::gpu::ops::linear::LinearBiasMode::AfterOutputRound;
    use crate::backend::gpu::ops::linear::LinearBiasMode::BeforeOutputRound;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let s = &device.stream;
    let native = cuda_lt_dtype(device.info.arch.published_bf16_lt());
    let mut dtypes = vec![native, sys::cudaDataType_t::CUDA_R_16F];
    dtypes.dedup();
    for dtype in dtypes {
        for reference in [false, true] {
            let mut blas = Blas::new(
                &device,
                &ops,
                &std::env::temp_dir(),
                Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                    true,
                    "bias rounding".into(),
                )),
            )?;
            blas.half_dtype = dtype;
            for (rows, width, input) in [(5, 72, 8), (1, 1024, 588)] {
                let mut w = vec![0.0; width * input];
                let mut x = vec![0.0; rows * input];
                let mut b = vec![1.0; width];
                for (col, row) in w.chunks_exact_mut(input).enumerate() {
                    row[0] = 1.0;
                    if col % 2 == 1 {
                        row[1] = 1.0;
                        b[col] = -1.0;
                    }
                }
                for row in x.chunks_exact_mut(input) {
                    row[0] = 1.0;
                    row[1] = 1.0 / 2048.0;
                }
                let weights = s.clone_htod(&stored(&w, dtype))?;
                let pixels = s.clone_htod(&stored(&x, dtype))?;
                let bias = s.clone_htod(&stored(&b, dtype))?;
                let guard = bf16::from_bits(0x42f6);
                let output = s.clone_htod(&vec![guard; rows * width + 16])?;
                let w = mat2(weights.device_ptr(s).0, width, input)?;
                let x = mat2(pixels.device_ptr(s).0, rows, input)?;
                let b = vec1(bias.device_ptr(s).0, width)?;
                let mut y = mat2_mut(output.device_ptr(s).0, rows, width)?;
                for mode in [AfterOutputRound, BeforeOutputRound] {
                    if reference {
                        blas.prepare_biased_reference(
                            rows as u32,
                            width as u32,
                            input as u32,
                            b,
                            mode,
                        )?;
                    } else {
                        blas.prepare_biased(rows as u32, width as u32, input as u32, b, mode)?;
                    }
                    let odd = if mode == AfterOutputRound {
                        0.0
                    } else {
                        1.0 / 2048.0
                    };
                    let expected = stored(&[2.0, odd], dtype);
                    for graph in [false, true] {
                        if graph {
                            crate::backend::gpu::testing::capture(s, || {
                                blas.linear_biased(w, b, x, &mut y, mode)
                            })?
                            .launch()?;
                        } else {
                            blas.linear_biased(w, b, x, &mut y, mode)?;
                        }
                        let got = s.clone_dtoh(&output)?;
                        ensure!(
                            got[..rows * width]
                                .iter()
                                .enumerate()
                                .all(|(i, v)| v.to_bits() == expected[i % 2].to_bits())
                                && got[rows * width..]
                                    .iter()
                                    .all(|v| v.to_bits() == guard.to_bits()),
                            "bias rounding {dtype:?} reference={reference} {mode:?} graph={graph} shape={rows}x{width}x{input}"
                        );
                    }
                }
            }
            if !reference {
                const FULL: usize = 1024;
                const PART: usize = 317;
                const WIDTH: usize = 1024;
                const INPUT: usize = 512;
                const OFF_A: usize = 269;
                const OFF_B: usize = 36;
                const CHECK: usize = 64;
                let w_host = super::output::wide_probe_half(0x1357_9BDF, WIDTH * INPUT, dtype)?;
                let xa_host = super::output::wide_probe_half(0x2468_ACE0, FULL * INPUT, dtype)?;
                let mut xb_host = super::output::wide_probe_half(0xFDB9_7531, PART * INPUT, dtype)?;
                xb_host[OFF_B * INPUT..(OFF_B + CHECK) * INPUT]
                    .copy_from_slice(&xa_host[OFF_A * INPUT..(OFF_A + CHECK) * INPUT]);
                let b_host = super::output::wide_probe_half(0x55AA_33CC, WIDTH, dtype)?;
                let w_dev = s.clone_htod(&w_host)?;
                let xa_dev = s.clone_htod(&xa_host)?;
                let xb_dev = s.clone_htod(&xb_host)?;
                let b_dev = s.clone_htod(&b_host)?;
                let ya_dev = s.alloc_zeros::<bf16>(FULL * WIDTH)?;
                let yb_dev = s.alloc_zeros::<bf16>(PART * WIDTH)?;
                let w_t = mat2(w_dev.device_ptr(s).0, WIDTH, INPUT)?;
                let xa_t = mat2(xa_dev.device_ptr(s).0, FULL, INPUT)?;
                let xb_t = mat2(xb_dev.device_ptr(s).0, PART, INPUT)?;
                let b_t = vec1(b_dev.device_ptr(s).0, WIDTH)?;
                let mut ya_t = mat2_mut(ya_dev.device_ptr(s).0, FULL, WIDTH)?;
                let mut yb_t = mat2_mut(yb_dev.device_ptr(s).0, PART, WIDTH)?;
                blas.prepare_biased_group((PART, FULL), [WIDTH as u32, INPUT as u32], b_t)?;
                blas.linear_biased(w_t, b_t, xa_t, &mut ya_t, BeforeOutputRound)?;
                blas.linear_biased(w_t, b_t, xb_t, &mut yb_t, BeforeOutputRound)?;
                let len = CHECK * WIDTH;
                let got_a = s.clone_dtoh(&ya_dev.slice(OFF_A * WIDTH..OFF_A * WIDTH + len))?;
                let got_b = s.clone_dtoh(&yb_dev.slice(OFF_B * WIDTH..OFF_B * WIDTH + len))?;
                let diffs = got_a
                    .iter()
                    .zip(&got_b)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                ensure!(
                    diffs == 0,
                    "biased group {dtype:?} differed in {diffs} half words across ({FULL},{PART})"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn vision_invariant_blas_gpu() -> Result<()> {
    use crate::backend::gpu::ops::linear::LinearBiasMode::{AfterOutputRound, BeforeOutputRound};
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let s = &device.stream;
    let dtype = cuda_lt_dtype(device.info.arch.published_bf16_lt());
    const CANON: usize = 4096;
    const VISION_A: usize = 4032;
    const VISION_B: usize = 8064;
    const V_WIDTH: usize = 1152;
    const V_INPUT: usize = 1536;
    let fp16 = dtype == sys::cudaDataType_t::CUDA_R_16F;
    let make_blas = || -> Result<Blas> {
        let mut b = Blas::new(
            &device,
            &ops,
            &std::env::temp_dir(),
            Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                true,
                "vision batch invariance".into(),
            )),
        )?;
        b.half_dtype = dtype;
        Ok(b)
    };
    let encode = |v: f32| -> bf16 {
        if fp16 {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let scale = |host: Vec<bf16>| -> Vec<bf16> {
        host.into_iter()
            .map(|v| {
                let f = if fp16 {
                    half::f16::from_bits(v.to_bits()).to_f32()
                } else {
                    v.to_f32()
                };
                encode(0.0625 * f)
            })
            .collect()
    };
    let w_host = scale(super::output::wide_probe_half(
        0x1122_3344,
        V_WIDTH * V_INPUT,
        dtype,
    )?);
    let xa_host = scale(super::output::wide_probe_half(
        0x5566_7788,
        VISION_A * V_INPUT,
        dtype,
    )?);
    let mut xb_host = scale(super::output::wide_probe_half(
        0x99AA_BBCC,
        VISION_B * V_INPUT,
        dtype,
    )?);
    xb_host[..VISION_A * V_INPUT].copy_from_slice(&xa_host);
    let b_host = vec![encode(0.125); V_WIDTH];
    let w_dev = s.clone_htod(&w_host)?;
    let xa_dev = s.clone_htod(&xa_host)?;
    let xb_dev = s.clone_htod(&xb_host)?;
    let b_dev = s.clone_htod(&b_host)?;
    let ya_dev = s.alloc_zeros::<bf16>(VISION_A * V_WIDTH)?;
    let yb_dev = s.alloc_zeros::<bf16>(VISION_B * V_WIDTH)?;
    let b_t = vec1(b_dev.device_ptr(s).0, V_WIDTH)?;
    for (kind, mode_opt, width_in) in [
        ("unbiased", None, V_INPUT),
        ("before_round", Some(BeforeOutputRound), V_WIDTH),
        ("after_round", Some(AfterOutputRound), V_WIDTH),
    ] {
        let blas_a = make_blas()?;
        let blas_b = make_blas()?;
        let w_t = mat2(w_dev.device_ptr(s).0, V_WIDTH, width_in)?;
        let xa_t = mat2(xa_dev.device_ptr(s).0, VISION_A, width_in)?;
        let xb_t = mat2(xb_dev.device_ptr(s).0, VISION_B, width_in)?;
        let mut ya_t = mat2_mut(ya_dev.device_ptr(s).0, VISION_A, V_WIDTH)?;
        let mut yb_t = mat2_mut(yb_dev.device_ptr(s).0, VISION_B, V_WIDTH)?;
        match mode_opt {
            None => {
                blas_a.prepare_request_invariant(
                    (VISION_A, CANON),
                    [V_WIDTH as u32, width_in as u32],
                )?;
                blas_b.prepare_request_invariant(
                    (VISION_B, CANON),
                    [V_WIDTH as u32, width_in as u32],
                )?;
                blas_a.linear_typed(
                    crate::plan::op_contract::ExecutionPhase::Prefill,
                    crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(w_t),
                    xa_t,
                    &mut ya_t,
                )?;
                blas_b.linear_typed(
                    crate::plan::op_contract::ExecutionPhase::Prefill,
                    crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(w_t),
                    xb_t,
                    &mut yb_t,
                )?;
            }
            Some(mode) => {
                let mut blas_a = blas_a;
                let mut blas_b = blas_b;
                blas_a.prepare_biased_invariant(
                    (VISION_A, CANON),
                    [V_WIDTH as u32, width_in as u32],
                    b_t,
                    mode,
                )?;
                blas_b.prepare_biased_invariant(
                    (VISION_B, CANON),
                    [V_WIDTH as u32, width_in as u32],
                    b_t,
                    mode,
                )?;
                blas_a.linear_biased(w_t, b_t, xa_t, &mut ya_t, mode)?;
                blas_b.linear_biased(w_t, b_t, xb_t, &mut yb_t, mode)?;
            }
        }
        let got_a = s.clone_dtoh(&ya_dev)?;
        let got_b = s.clone_dtoh(&yb_dev.slice(0..VISION_A * V_WIDTH))?;
        let diffs = got_a
            .iter()
            .zip(&got_b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            diffs == 0,
            "vision invariant {kind} {dtype:?} differed in {diffs} half words across ({VISION_A},{VISION_B})"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA sm75 device and isolated failure controls"]
fn stored_bias_range_sm75_gpu() -> Result<()> {
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    ensure!(
        cubin::capability(&ctx)? == 75,
        "sm75 required for checked FP16 bias stores"
    );
    unsafe {
        ctx.disable_event_tracking();
    }
    let pairs = [
        (65504.0f32, 16.0f32),
        (-65504.0, -16.0),
        (32768.0, 32768.0),
        (-36000.0, -36000.0),
        (f32::INFINITY, -1.0),
        (1.0, f32::NAN),
    ];
    let s = ctx.new_stream()?;
    let module = cubin::module(&ctx, "q38_common")?;
    let add = module.load_function("q38_bias_add_f16")?;
    let fault = crate::backend::gpu::ops::linear::skinny_fault::StoreFault::for_operation(
        module,
        &s,
        "linear bias add",
    )?;
    let run = |product: f32, bias: f32, graph: bool| -> Result<u16> {
        let y = s.clone_htod(&[f16::from_f32(product)])?;
        let b = s.clone_htod(&[f16::from_f32(bias)])?;
        let launch = || {
            fault.run(&s, || unsafe {
                s.launch_builder(&add)
                    .arg(&y)
                    .arg(&b)
                    .arg(&1u64)
                    .arg(&1u32)
                    .launch(crate::backend::gpu::ops::common::flat(1))?;
                Ok(())
            })
        };
        if graph {
            crate::backend::gpu::testing::capture(&s, launch)?.launch()?;
        } else {
            launch()?;
        }
        Ok(s.clone_dtoh(&y)?[0].to_bits())
    };
    ensure!(run(65504.0, 0.0, false)? == f16::from_f32(65504.0).to_bits());
    ensure!(run(-65504.0, 0.0, true)? == f16::from_f32(-65504.0).to_bits());
    for (product, bias) in pairs {
        for graph in [false, true] {
            let err = run(product, bias, graph).expect_err("invalid FP16 sum succeeded");
            let msg = format!("{err:#}");
            ensure!(
                msg.contains("linear bias add FP16 output is non-finite or above 65504"),
                "unexpected bias error for ({product}, {bias}) graph={graph}: {msg}"
            );
            ensure!(run(65504.0, 0.0, graph)? == f16::from_f32(65504.0).to_bits());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn lt_fp16_check_controls_sm75_gpu() -> Result<()> {
    use crate::backend::gpu::ops::linear::{LinearBiasMode::BeforeOutputRound, LinearWeightRef};
    use crate::plan::op_contract::ExecutionPhase::Prefill;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let s = &device.stream;
    let mut blas = Blas::new(
        &device,
        &ops,
        &std::env::temp_dir(),
        Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            true,
            "lt fp16 check".into(),
        )),
    )?;
    let (rows, width, input) = (32usize, 16usize, 16usize);
    let mut w_host = vec![0.0f32; width * input];
    for row in w_host.chunks_exact_mut(input) {
        row[0] = 256.0;
        row[1] = -1.0;
    }
    let w_dev = s.clone_htod(&stored(&w_host, blas.half_dtype))?;
    let b_dev = s.clone_htod(&stored(&vec![0.0f32; width], blas.half_dtype))?;
    let mut x_dev = s.clone_htod(&stored(&vec![0.0f32; rows * input], blas.half_dtype))?;
    let y_dev = s.alloc_zeros::<bf16>(rows * width)?;
    let w_t = mat2(w_dev.device_ptr(s).0, width, input)?;
    let b_t = vec1(b_dev.device_ptr(s).0, width)?;
    let x_t = mat2(x_dev.device_ptr(s).0, rows, input)?;
    let mut y_t = mat2_mut(y_dev.device_ptr(s).0, rows, width)?;
    blas.prepare_request_fixed(rows as u32, width as u32, input as u32)?;
    blas.prepare_biased(
        rows as u32,
        width as u32,
        input as u32,
        b_t,
        BeforeOutputRound,
    )?;
    device.finish_upload()?;
    let fp16_store = device.info.arch.fp16_stored_half();
    let expected_launches = usize::from(fp16_store);
    blas.reset_fp16_check_launches();
    let typed_graph = crate::backend::gpu::testing::capture(s, || {
        blas.linear_typed(Prefill, LinearWeightRef::Bf16(w_t), x_t, &mut y_t)
    })?;
    ensure!(
        blas.fp16_check_launches() == expected_launches,
        "typed capture launches={} != {expected_launches}",
        blas.fp16_check_launches()
    );
    blas.reset_fp16_check_launches();
    let biased_graph = crate::backend::gpu::testing::capture(s, || {
        blas.linear_biased(w_t, b_t, x_t, &mut y_t, BeforeOutputRound)
    })?;
    ensure!(
        blas.fp16_check_launches() == expected_launches,
        "biased capture launches={} != {expected_launches}",
        blas.fp16_check_launches()
    );
    for biased in [false, true] {
        for use_graph in [false, true] {
            let expected_runtime_launches = if use_graph { 0 } else { expected_launches };
            let mut set_x = |x0: f32, x1: f32| -> Result<()> {
                let mut host = vec![0.0f32; rows * input];
                for row in host.chunks_exact_mut(input) {
                    row[0] = x0;
                    row[1] = x1;
                }
                s.memcpy_htod(&stored(&host, blas.half_dtype), &mut x_dev)?;
                Ok(())
            };
            let mut run = || -> Result<()> {
                if use_graph {
                    if biased {
                        biased_graph.launch()
                    } else {
                        typed_graph.launch()
                    }
                } else if biased {
                    blas.linear_biased(w_t, b_t, x_t, &mut y_t, BeforeOutputRound)
                } else {
                    blas.linear_typed(Prefill, LinearWeightRef::Bf16(w_t), x_t, &mut y_t)
                }
            };
            set_x(256.0, 32.0)?;
            blas.reset_fp16_check_launches();
            run()?;
            ensure!(
                blas.fp16_check_launches() == expected_runtime_launches,
                "biased={biased} graph={use_graph} launches={} != {expected_runtime_launches}",
                blas.fp16_check_launches()
            );
            let want_boundary = stored(&[65504.0], blas.half_dtype)[0].to_bits();
            let got = s.clone_dtoh(&y_dev)?;
            ensure!(
                got.iter().all(|v| v.to_bits() == want_boundary),
                "boundary output mismatch"
            );
            if fp16_store {
                for x0 in [256.0, -256.0, f32::NAN] {
                    set_x(x0, 0.0)?;
                    blas.reset_fp16_check_launches();
                    let err = run().expect_err("Lt FP16 overflow/nonfinite escaped");
                    ensure!(
                        blas.fp16_check_launches() == expected_runtime_launches,
                        "failed check launch count mismatch for graph={use_graph}: {} != {expected_runtime_launches}",
                        blas.fp16_check_launches()
                    );
                    ensure!(
                        format!("{err:#}")
                            .contains("cuBLASLt FP16 FP16 output is non-finite or above 65504"),
                        "unexpected Lt FP16 error: {err:#}"
                    );
                }
                set_x(256.0, 32.0)?;
                blas.reset_fp16_check_launches();
                run()?;
                ensure!(
                    blas.fp16_check_launches() == expected_runtime_launches
                        && s.clone_dtoh(&y_dev)?
                            .iter()
                            .all(|v| v.to_bits() == want_boundary),
                    "Lt FP16 recovery failed"
                );
            }
        }
    }
    Ok(())
}

/// 263 by 5376. max abs 0.5, rmse 0.1.
#[test]
#[ignore = "exclusive CUDA window and an empty FLYINGFISH_RUNTIME_DIR"]
fn f32_output_lt_matches_the_host_dot() -> Result<()> {
    const MAX_ABS: f32 = 0.5;
    const RMSE: f32 = 0.1;
    const ROWS: usize = 263;
    const OUTPUT: usize = 5376;
    for value in [0.5f32, 1.0, 2.0, -1.0] {
        ensure!(
            half::bf16::from_f32(value).to_f32() == value,
            "{value} bf16"
        );
        ensure!(f16::from_f32(value).to_f32() == value, "{value} fp16");
    }
    crate::test_support::gpu_window("GPU window required")?;
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    ensure!(
        std::fs::read_dir(&runtime)?.next().is_none(),
        "runtime must be empty"
    );
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let stream = &device.stream;
    let blas = Blas::new(
        &device,
        &ops,
        &runtime,
        Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            true,
            "F32 output Lt".into(),
        )),
    )?;
    println!("f32_output_lt half={:?}", blas.half_dtype);
    let check = WideCheck {
        blas: &blas,
        stream,
        rows: ROWS,
        output: OUTPUT,
        max_abs: f64::from(MAX_ABS),
        rmse: f64::from(RMSE),
    };
    check.run("host_alpha", 7168, WideMode::Host)?;
    check.run("device_alpha", 14336, WideMode::Device(0.5))?;
    let bias_f32 = fill_bias(OUTPUT);
    let bias_dev = stream.clone_htod(&stored(&bias_f32, blas.half_dtype))?;
    check.run("biased", 7168, WideMode::Biased(&bias_dev, &bias_f32))?;
    Ok(())
}

#[test]
#[ignore = "GPU window required"]
fn f32_workspace_guard_preserves_gemm_gpu() -> Result<()> {
    use contracts::{TensorMut, view};

    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let stream = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("test runtime directory")?,
    );
    let sample = cubin::module(&device.ctx, "sample")?;
    let normal = sample.load_function("philox_normal_f32")?;
    let comparison = device.ctx.load_module(cudarc::nvrtc::Ptx::from_src(
        r#"
.version 8.0
.target sm_50
.address_size 64

.visible .entry different_words(
    .param .u64 left,
    .param .u64 right,
    .param .u64 total,
    .param .u32 words
) {
    .reg .pred %outside, %same;
    .reg .u32 %index, %a, %b, %count, %discard, %block, %width, %thread;
    .reg .u64 %left, %right, %offset, %total;
    ld.param.u32 %count, [words];
    mov.u32 %block, %ctaid.x;
    mov.u32 %width, %ntid.x;
    mov.u32 %thread, %tid.x;
    mad.lo.u32 %index, %block, %width, %thread;
    setp.ge.u32 %outside, %index, %count;
    @%outside ret;
    ld.param.u64 %left, [left];
    ld.param.u64 %right, [right];
    mul.wide.u32 %offset, %index, 4;
    add.u64 %left, %left, %offset;
    add.u64 %right, %right, %offset;
    ld.global.u32 %a, [%left];
    ld.global.u32 %b, [%right];
    setp.eq.u32 %same, %a, %b;
    @%same ret;
    ld.param.u64 %total, [total];
    atom.global.add.u32 %discard, [%total], 1;
    ret;
}
"#,
    ))?;
    let different_words = comparison.load_function("different_words")?;
    let (rows, outputs, inputs) = (414u32, 32u32, 5376u32);
    let blas = Blas::new(
        &device,
        &ops,
        &runtime,
        Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "F32 workspace guard".into(),
        )),
    )?;
    let seed = |words: u32, subsequence: u64| -> Result<_> {
        let buffer = stream.alloc_zeros::<f32>(words as usize)?;
        unsafe {
            stream
                .launch_builder(&normal)
                .arg(&17u64)
                .arg(&subsequence)
                .arg(&buffer)
                .arg(&i64::from(words))
                .launch(ops::flat((words as usize).div_ceil(4)))?;
        }
        Ok(buffer)
    };
    let activations = seed(rows * inputs, 0)?;
    let weights = seed(outputs * inputs, 1)?;
    let words = rows * outputs;
    let output = stream.alloc_zeros::<f32>(words as usize)?;
    let mut reference = stream.alloc_zeros::<f32>(words as usize)?;
    let mut differences = stream.alloc_zeros::<u32>(1)?;
    let x = view(
        &activations,
        stream,
        0,
        [rows, inputs],
        [u64::from(inputs), 1],
    )?;
    let w = view(
        &weights,
        stream,
        0,
        [outputs, inputs],
        [u64::from(inputs), 1],
    )?;
    let y = view(&output, stream, 0, [rows, outputs], [u64::from(outputs), 1])?;
    let gemm = || blas.linear_f32(w, x, &mut TensorMut(y));
    gemm()?;
    stream.memcpy_dtod(&output, &mut reference)?;
    let mut compare = || -> Result<u32> {
        stream.memset_zeros(&mut differences)?;
        unsafe {
            stream
                .launch_builder(&different_words)
                .arg(&reference)
                .arg(&output)
                .arg(&mut differences)
                .arg(&words)
                .launch(ops::flat(words as usize))?;
        }
        Ok(stream.clone_dtoh(&differences)?[0])
    };
    gemm()?;
    let repeat = compare()?;
    drop(blas.bind_f32_workspace()?);
    gemm()?;
    let restored = compare()?;
    println!(
        "F32_WORKSPACE_GEMM rows={rows} outputs={outputs} inputs={inputs} repeat={repeat} restored={restored}"
    );
    ensure!(
        repeat == 0,
        "unguarded F32 GEMM differs at [{rows},{outputs},{inputs}]"
    );
    ensure!(
        restored == 0,
        "post-guard F32 GEMM differs in {restored} words"
    );
    let guard = blas.bind_f32_workspace()?;
    let reentry = blas
        .bind_f32_workspace()
        .err()
        .context("re-entry accepted")?;
    assert_eq!(
        reentry.to_string(),
        "cuBLAS F32 workspace is already borrowed"
    );
    drop(guard);
    Ok(())
}

#[test]
#[ignore = "GPU window required"]
fn wide_f32_invariant_matches_across_row_offsets_and_counts_gpu() -> Result<()> {
    use contracts::{TensorMut, view};

    const SHAPES: [(usize, usize); 6] = [
        (128, 6912),
        (64, 3456),
        (64, 1728),
        (64, 128),
        (256, 6912),
        (12, 1728),
    ];
    const ROWS_A: usize = 1024;
    const ROWS_B: usize = 577;
    const OFF_A: usize = 317;
    const OFF_B: usize = 70;
    const CHECK_ROWS: usize = 64;

    crate::test_support::gpu_window("GPU window required")?;
    let runtime = crate::test_support::TempDir::new("ff-wide-f32-inv")?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let stream = &device.stream;
    let blas = Blas::new(
        &device,
        &ops,
        &runtime,
        Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "wide F32 row invariance".into(),
        )),
    )?;

    let mut control_diffs = 0usize;
    for (idx, &(output, input)) in SHAPES.iter().enumerate() {
        let w_host = super::output::wide_probe_half(
            0x1357_9BDFu32.wrapping_add(idx as u32 * 17),
            output * input,
            blas.half_dtype,
        )?;
        let xa_host = super::output::wide_probe_half(
            0x2468_ACE0u32.wrapping_add(idx as u32 * 31),
            ROWS_A * input,
            blas.half_dtype,
        )?;
        let mut xb_host = super::output::wide_probe_half(
            0xFDB9_7531u32.wrapping_add(idx as u32 * 43),
            ROWS_B * input,
            blas.half_dtype,
        )?;
        xb_host[OFF_B * input..(OFF_B + CHECK_ROWS) * input]
            .copy_from_slice(&xa_host[OFF_A * input..(OFF_A + CHECK_ROWS) * input]);

        let w_dev = stream.clone_htod(&w_host)?;
        let xa_dev = stream.clone_htod(&xa_host)?;
        let xb_dev = stream.clone_htod(&xb_host)?;
        let ya_dev = stream.alloc_zeros::<f32>(ROWS_A * output)?;
        let yb_dev = stream.alloc_zeros::<f32>(ROWS_B * output)?;

        let w_t = view(
            &w_dev,
            stream,
            0,
            [output as u32, input as u32],
            [input as u64, 1],
        )?;
        let xa_t = view(
            &xa_dev,
            stream,
            0,
            [ROWS_A as u32, input as u32],
            [input as u64, 1],
        )?;
        let xb_t = view(
            &xb_dev,
            stream,
            0,
            [ROWS_B as u32, input as u32],
            [input as u64, 1],
        )?;
        let mut ya_t = TensorMut(view(
            &ya_dev,
            stream,
            0,
            [ROWS_A as u32, output as u32],
            [output as u64, 1],
        )?);
        let mut yb_t = TensorMut(view(
            &yb_dev,
            stream,
            0,
            [ROWS_B as u32, output as u32],
            [output as u64, 1],
        )?);

        blas.linear_wide_f32_invariant(w_t, xa_t, &mut ya_t)?;
        blas.linear_wide_f32_invariant(w_t, xb_t, &mut yb_t)?;

        let len = CHECK_ROWS * output;
        let a = stream.clone_dtoh(&ya_dev.slice(OFF_A * output..OFF_A * output + len))?;
        let b = stream.clone_dtoh(&yb_dev.slice(OFF_B * output..OFF_B * output + len))?;
        ensure!(
            a.iter().all(|v| v.is_finite()) && a.iter().any(|&v| v != 0.0),
            "wide F32 invariant output non-finite or zero for ({output}, {input})"
        );
        let bit_diffs = a
            .iter()
            .zip(b.iter())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        println!(
            "WIDE_F32_INVARIANT_SHAPE output={output} input={input} rows=({ROWS_A},{ROWS_B}) off=({OFF_A},{OFF_B}) bit_diffs={bit_diffs}"
        );
        ensure!(
            bit_diffs == 0,
            "wide F32 invariant ({output}, {input}) differed in {bit_diffs} F32 words across off=({OFF_A},{OFF_B})"
        );

        if idx == 0 {
            let mut xb_ctrl = xb_host;
            let k = OFF_B * input;
            xb_ctrl[k] = half::bf16::from_bits(xb_ctrl[k].to_bits() ^ 0x8000);
            let xbc_dev = stream.clone_htod(&xb_ctrl)?;
            let ybc_dev = stream.alloc_zeros::<f32>(ROWS_B * output)?;
            let xbc_t = view(
                &xbc_dev,
                stream,
                0,
                [ROWS_B as u32, input as u32],
                [input as u64, 1],
            )?;
            let mut ybc_t = TensorMut(view(
                &ybc_dev,
                stream,
                0,
                [ROWS_B as u32, output as u32],
                [output as u64, 1],
            )?);
            blas.linear_wide_f32_invariant(w_t, xbc_t, &mut ybc_t)?;
            let bc = stream.clone_dtoh(&ybc_dev.slice(OFF_B * output..OFF_B * output + len))?;
            control_diffs = a
                .iter()
                .zip(bc.iter())
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            ensure!(
                control_diffs > 0,
                "wide F32 invariant negative control did not detect perturbed row"
            );
        }
    }
    println!(
        "WIDE_F32_INVARIANT PASS shapes={} half={:?} control_bit_diffs={control_diffs}",
        SHAPES.len(),
        blas.half_dtype
    );
    Ok(())
}

#[test]
fn row_family_cache_keys_isolate_inputs_and_reject_corrupt_or_mismatched_records() -> Result<()> {
    let base = RowFamilyDescriptor {
        key: crate::backend::setup::CacheKey {
            device_uuid: "GPU-a".into(),
            driver_version: "595.112.07".into(),
            binary_version: "hash64-01".into(),
            cublaslt_version: 130_401,
        },
        sm: 89,
        half_dtype: sys::cudaDataType_t::CUDA_R_16BF as u32,
        shape: LinearShape {
            rows: 1024,
            output: 28_672,
            input: 5_376,
        },
        biased: false,
        workspace: 162_779_136,
        lower_wave: false,
    };
    let algo = LtAlgorithm {
        id: 21,
        tile: 15,
        split_k: 1,
        reduction: 0,
        swizzle: 0,
        custom: 0,
        stages: 12,
        inner: 0,
        cluster: 0,
    };
    let record = RowFamilyRecord {
        descriptor: base.clone(),
        algorithm: algo,
        workspace: 0,
        picked_alt: false,
    };
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "ff-row-family-cache-cpu-{}-{stamp}",
        std::process::id()
    ));
    let _cleanup = (|| -> Result<()> {
        let mut variants = vec![
            {
                let mut d = base.clone();
                d.key.device_uuid = "GPU-b".into();
                d
            },
            {
                let mut d = base.clone();
                d.key.driver_version = "595.113.00".into();
                d
            },
            {
                let mut d = base.clone();
                d.key.binary_version = "hash64-02".into();
                d
            },
            {
                let mut d = base.clone();
                d.key.cublaslt_version += 1;
                d
            },
            {
                let mut d = base.clone();
                d.sm = 80;
                d
            },
            {
                let mut d = base.clone();
                d.half_dtype = sys::cudaDataType_t::CUDA_R_16F as u32;
                d
            },
            {
                let mut d = base.clone();
                d.shape.rows += 1;
                d
            },
            {
                let mut d = base.clone();
                d.shape.output += 128;
                d
            },
            {
                let mut d = base.clone();
                d.shape.input += 128;
                d
            },
            {
                let mut d = base.clone();
                d.biased = true;
                d
            },
            {
                let mut d = base.clone();
                d.workspace = 0;
                d
            },
            {
                let mut d = base.clone();
                d.lower_wave = true;
                d
            },
        ];
        let base_path = dense::cache_path(&dir, ROW_FAMILY_CACHE, &base)?;
        for variant in variants.drain(..) {
            let path = dense::cache_path(&dir, ROW_FAMILY_CACHE, &variant)?;
            assert_ne!(path, base_path, "key collision for {variant:?}");
        }
        let mut probes = 0usize;
        let (first, filled) = dense::cached_selection(
            &dir,
            ROW_FAMILY_CACHE,
            &base,
            || {
                probes += 1;
                Ok(record.clone())
            },
            |entry| entry.validate(&base),
        )?;
        assert!(filled);
        assert_eq!(probes, 1);
        assert_eq!(first, record);
        let (second, filled) = dense::cached_selection(
            &dir,
            ROW_FAMILY_CACHE,
            &base,
            || {
                probes += 1;
                Ok(record.clone())
            },
            |entry| entry.validate(&base),
        )?;
        assert!(!filled);
        assert_eq!(probes, 1);
        assert_eq!(second, record);

        let mut wrong_desc = record.clone();
        wrong_desc.descriptor.biased = true;
        crate::backend::gpu::calibrate::closure::write_cache(&base_path, &wrong_desc)?;
        let err = dense::cached_selection(
            &dir,
            ROW_FAMILY_CACHE,
            &base,
            || {
                probes += 1;
                Ok(record.clone())
            },
            |entry| entry.validate(&base),
        )
        .unwrap_err();
        let text = format!("{err:#}");
        assert!(
            text.contains(&base_path.display().to_string()),
            "mismatch error omits file path: {text}"
        );
        assert_eq!(probes, 1);

        let mut bad_ws = record.clone();
        bad_ws.workspace = base.workspace + 1;
        assert!(bad_ws.validate(&base).is_err());

        let mut bad_alt = record.clone();
        bad_alt.picked_alt = true;
        assert!(bad_alt.validate(&base).is_err());

        std::fs::write(&base_path, b"{not valid json")?;
        let err = dense::cached_selection(
            &dir,
            ROW_FAMILY_CACHE,
            &base,
            || {
                probes += 1;
                Ok(record.clone())
            },
            |entry| entry.validate(&base),
        )
        .unwrap_err();
        let text = format!("{err:#}");
        assert!(
            text.contains(&base_path.display().to_string()),
            "corrupt error omits file path: {text}"
        );
        assert_eq!(probes, 1);

        std::fs::remove_file(&base_path)?;
        let (_, filled) = dense::cached_selection(
            &dir,
            ROW_FAMILY_CACHE,
            &base,
            || {
                probes += 1;
                Ok(record.clone())
            },
            |entry| entry.validate(&base),
        )?;
        assert!(filled);
        assert_eq!(probes, 2);
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    _cleanup
}

#[test]
#[ignore = "CUDA window for row-family cache identity and corrupt-record gate"]
fn row_family_cache_matches_uncached_probe_and_rejects_corrupt_record() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let shape = LinearShape {
        rows: 1024,
        output: 28_672,
        input: 5_376,
    };
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "ff-row-family-cache-gpu-{}-{stamp}",
        std::process::id()
    ));
    let result = (|| -> Result<()> {
        let closure_a = Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "rf-a".into(),
        ));
        let blas_a = Blas::new(&device, &ops, &dir, closure_a)?;
        let (algo_miss, ws_miss, alt_miss) = blas_a.qualify_row_family(shape, None, false)?;
        let id_miss = algo_config(&algo_miss)?;

        let closure_b = Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "rf-b".into(),
        ));
        let blas_b = Blas::new(&device, &ops, &dir, closure_b)?;
        let (algo_hit, ws_hit, alt_hit) = blas_b.qualify_row_family(shape, None, false)?;
        let id_hit = algo_config(&algo_hit)?;
        ensure!(
            id_hit == id_miss && ws_hit == ws_miss && alt_hit == alt_miss,
            "cached row-family differs: hit=({id_hit:?},{ws_hit},{alt_hit}) miss=({id_miss:?},{ws_miss},{alt_miss})"
        );

        let desc = blas_b.row_family_descriptor(shape, false, false, blas_b.workspace_bytes())?;
        let path = dense::cache_path(&dir, ROW_FAMILY_CACHE, &desc)?;
        std::fs::write(&path, b"{corrupt")?;
        let closure_c = Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "rf-c".into(),
        ));
        let blas_c = Blas::new(&device, &ops, &dir, closure_c)?;
        let err = blas_c.qualify_row_family(shape, None, false).unwrap_err();
        let text = format!("{err:#}");
        ensure!(
            text.contains(&path.display().to_string()),
            "corrupt GPU row-family error omits file path: {text}"
        );
        std::fs::remove_file(&path)?;
        let (algo_reprobe, ws_reprobe, alt_reprobe) =
            blas_c.qualify_row_family(shape, None, false)?;
        ensure!(
            algo_config(&algo_reprobe)? == id_miss
                && ws_reprobe == ws_miss
                && alt_reprobe == alt_miss,
            "re-probed row-family differs after cache removal"
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}
#[test]
#[ignore = "GPU window required"]
fn lt_plan_receipt_follows_the_attributes_not_the_opaque_words() -> Result<()> {
    use crate::backend::gpu::calibrate::closure::Closure;
    use crate::backend::gpu::ops::linear::LinearBiasMode::BeforeOutputRound;
    use sys::cublasLtMatmulAlgoConfigAttributes_t as Cfg;
    use sys::cublasLtMatmulAlgoConfigSetAttribute as set_option;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let closure = Rc::new(Closure::new(false, "Lt plan receipt".into()));
    let mut blas = Blas::new(&device, &ops, &std::env::temp_dir(), closure)?;
    let bias = blas.stream.clone_htod(&vec![bf16::ZERO; 5376])?;
    let bias_vector = vec1(bias.device_ptr(&blas.stream).0, 5376)?;
    blas.prepare_fixed(1, 5376, 7168)?;
    blas.prepare_biased(1, 5376, 5120, bias_vector, BeforeOutputRound)?;
    let shape = LinearShape {
        rows: 1,
        output: 5376,
        input: 5120,
    };
    let first = blas.projection_receipt(shape)?;
    {
        let mut plans = blas.biased_plans.borrow_mut();
        let (_, plan) = plans.iter_mut().next().context("no biased plan")?;
        plan.algo.as_mut().context("no algorithm")?.data[4] ^= 0xdc1c_u64 << 16;
    }
    let flipped = blas.projection_receipt(shape)?;
    ensure!(
        flipped == first,
        "the receipt follows bits the library never writes"
    );
    let current = first["bias"]["custom"].as_i64().context("custom option")? as i32;
    let set_custom = |value: i32| -> Result<()> {
        let mut plans = blas.biased_plans.borrow_mut();
        let (_, plan) = plans.iter_mut().next().context("no biased plan")?;
        let algo = plan.algo.as_mut().context("no algorithm")?;
        let ptr = (&value as *const i32).cast();
        let opt = Cfg::CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION;
        unsafe { set_option(algo, opt, ptr, 4).result().map_err(Into::into) }
    };
    set_custom(if current == 73 { 74 } else { 73 })?;
    let other = blas.projection_receipt(shape)?;
    ensure!(other != first, "the receipt misses the custom option");
    set_custom(current)?;
    let restored = blas.projection_receipt(shape)?;
    ensure!(restored == first, "the custom option is not restored");
    Ok(())
}
