use super::*;
use half::f16;

#[test]
#[ignore = "GPU window required"]
fn skinny_staging_row_buckets_gpu() -> Result<()> {
    use super::super::contracts::view;
    use super::super::linear::Bf16F32Plan;
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let d = Device::new(0)?;
    let ops = Ops::new(&d.ctx)?;
    let b = Blas::new(
        &d,
        &ops,
        &std::env::temp_dir(),
        Rc::new(super::super::closure::Closure::new(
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
            if graph {
                stream.synchronize()?;
                stream.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
            }
            b.skinny(&w, &x.slice(..m * k), &mut y.slice_mut(..), shape)?;
            wide_plan.run(stream)?;
            if graph {
                crate::backend::cuda::skinny_fault::end_capture(
                    stream.clone(),
                    cudarc::driver::sys::CUgraphInstantiate_flags(0),
                )?
                .context("empty skinny graph")?
                .launch()?;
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
#[ignore = "requires a CUDA device"]
fn bind_workspace_is_refused_once_the_closure_is_ready() -> Result<()> {
    let runtime = std::env::temp_dir().join(format!("ff-bind-workspace-{}", std::process::id()));
    std::fs::create_dir_all(&runtime)?;
    let result = (|| -> Result<()> {
        let device = super::super::Device::new(0)?;
        let ops = super::super::ops::Ops::new(&device.ctx)?;
        let closure = Rc::new(super::super::closure::Closure::new(
            true,
            "bind workspace guard".into(),
        ));
        let blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
        let initial = blas.workspace_bytes();
        blas.bind_workspace(initial + 1024 * 1024)?;
        ensure!(
            blas.workspace.borrow().len() == initial + 1024 * 1024,
            "the workspace did not grow before Ready: {} against {initial}",
            blas.workspace.borrow().len()
        );
        closure.freeze_fixed()?;
        closure.ready(std::time::Instant::now())?;
        let error = blas
            .bind_workspace(initial + 2 * 1024 * 1024)
            .expect_err("bind_workspace ran after Ready");
        ensure!(error.to_string().contains("must precede Ready"), "{error}");
        ensure!(
            closure.assert_ready().is_err(),
            "the late binding was not recorded"
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&runtime);
    result
}

#[test]
fn lt_operand_maps_to_cublas_data_type() {
    use crate::backend::setup::{LtOperand, lt_compute_operand};
    assert_eq!(
        cuda_lt_dtype(LtOperand::F16),
        sys::cudaDataType_t::CUDA_R_16F
    );
    assert_eq!(
        cuda_lt_dtype(LtOperand::Bf16),
        sys::cudaDataType_t::CUDA_R_16BF
    );
    assert_eq!(
        cuda_lt_dtype(LtOperand::F32),
        sys::cudaDataType_t::CUDA_R_32F
    );
    assert_eq!(
        cuda_lt_dtype(lt_compute_operand()),
        sys::cudaDataType_t::CUDA_R_32F
    );
}

#[test]
fn grouped_biased_plan_keeps_the_fp16_operand() {
    let fp16 = sys::cudaDataType_t::CUDA_R_16F;
    assert_eq!(biased_group_dtypes(fp16), (fp16, fp16));
    let bf16 = sys::cudaDataType_t::CUDA_R_16BF;
    assert_eq!(biased_group_dtypes(bf16), (bf16, bf16));
}

#[test]
fn cublas_half_dtype_follows_stored_half_operand() -> Result<()> {
    assert_eq!(
        cuda_bs_dtype(sys::cudaDataType_t::CUDA_R_16F)?,
        bs::cudaDataType_t::CUDA_R_16F
    );
    assert_eq!(
        cuda_bs_dtype(sys::cudaDataType_t::CUDA_R_16BF)?,
        bs::cudaDataType_t::CUDA_R_16BF
    );
    assert!(cuda_bs_dtype(sys::cudaDataType_t::CUDA_R_32F).is_err());
    Ok(())
}

#[test]
#[ignore = "exclusive CUDA window and an empty FLYINGFISH_RUNTIME_DIR"]
fn m1_calibration_binds_skinny_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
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
            Rc::new(super::super::closure::Closure::new(
                true,
                "cold M1 gate".into(),
            )),
        )?;
        cold.prepare(128, output, shape.input)?;
        assert!(cold.skinny_plans.borrow().is_empty());
        let w = stream.clone_htod(&super::super::random(output * shape.input, 13))?;
        let x = stream.clone_htod(&super::super::random(shape.input, 17))?;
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
                Rc::new(super::super::closure::Closure::new(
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
                if graph {
                    stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                }
                let launch = loaded.linear(
                    &w,
                    &x.slice(..),
                    &mut y.slice_mut(..),
                    1,
                    output,
                    shape.input,
                );
                if graph {
                    let captured = crate::backend::cuda::skinny_fault::end_capture(
                        stream.clone(),
                        cudarc::driver::sys::CUgraphInstantiate_flags(0),
                    );
                    launch?;
                    captured?.context("M1 gate captured no graph")?.launch()?;
                } else {
                    launch?;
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
    checked_dims(1, 5120, 17408).expect("Q38 M1 shape");
    checked_dims(16, 17408, 5120).expect("skinny-bounded rows");
    checked_dims(2048, 17408, 5120).expect("multi-row Lt shape passes the pure check");
    assert!(checked_dims(1, (i32::MAX as usize) + 1, 17408).is_err());
    assert!(checked_dims(1, 5120, (i32::MAX as usize) + 1).is_err());
    assert!(checked_dims(0, 5120, 17408).is_err());
    for (output, input, tiny) in [
        (32, 2, true),
        (32, 128, true),
        (32, 130, true),
        (64, 130, true),
        (32, 2048, true),
        (48, 5120, true),
        (65, 256, false),
    ] {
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
        (1, 0, 128, true),
        (1, 32, 0, true),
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
        name: "tiny7",
        m: 7,
        out: 16,
        k: 128,
        tiny: 1,
        pad_k: 0,
        tile: false,
        max_abs: 0.5,
        rmse: 0.123593084,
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
        name: "m1",
        m: 1,
        out: 48,
        k: 256,
        tiny: 0,
        pad_k: 0,
        tile: false,
        max_abs: 0.375,
        rmse: 0.142660596,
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
        name: "m64",
        m: 64,
        out: 64,
        k: 512,
        tiny: 0,
        pad_k: 0,
        tile: true,
        max_abs: 1.0,
        rmse: 0.2326228,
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
            super::super::linear::skinny_stage_bytes(row.m as usize),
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
    let (ew, ex, fp_k) = if cell.pad_k > 0 {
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
) -> Result<()> {
    use crate::backend::cuda::skinny_fault::{StoreFault, end_capture};
    use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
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
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let captured = project(xp, yp).and_then(|()| project(safe_xp, safe_yp));
            let graph = end_capture(stream.clone(), CUgraphInstantiate_flags(0));
            captured?;
            let graph = graph?.context("skinny range graph is empty")?;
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
    Ok(())
}

#[test]
#[ignore = "FP16 skinny GEMM boundaries and BF16 production floor"]
fn gemm_skinny_fp16_matches_bf16_floor_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let device = Device::new(0)?;
    let sm = cubin::capability(&device.ctx)?;
    let name = if sm == 75 {
        "gemm_skinny"
    } else {
        "gemm_skinny_fp16"
    };
    let fp16_module = cubin::module(&device.ctx, name)?;
    let stream = &device.stream;
    check_skinny_range(stream, &fp16_module)?;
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
    let (m, out, k) = (16i32, 32i32, 256i32);
    let mut flip = Draw(99);
    let mut fw = Vec::new();
    for _ in 0..(out as usize) * (k as usize) {
        fw.push(f16::from_f32(flip.next()));
    }
    let mut fx = Vec::new();
    for _ in 0..(m as usize) * (k as usize) {
        fx.push(f16::from_f32(flip.next()));
    }
    let mut ew = stream.clone_htod(&fw)?;
    let ex = stream.clone_htod(&fx)?;
    let y_n = (m as usize) * (out as usize);
    let mut ey = stream.alloc_zeros::<f16>(y_n)?;
    {
        let (ewp, _ewg) = ew.device_ptr(stream);
        let (exp, _exg) = ex.device_ptr(stream);
        let (eyp, _eyg) = ey.device_ptr_mut(stream);
        launch_row(
            stream,
            &fp16,
            Row {
                w: ewp,
                x: exp,
                y: eyp,
                out,
                k,
                m,
                tiny: 0,
            },
        )?;
    }
    let fy0 = stream.clone_dtoh(&ey)?;
    let before = fw[3].to_bits();
    fw[3] = f16::from_f32(fw[3].to_f32() + 1.0);
    ensure!(
        fw[3].to_bits() != before,
        "bit flip did not change the input"
    );
    stream.memcpy_htod(&fw, &mut ew)?;
    {
        let (ewp, _ewg) = ew.device_ptr(stream);
        let (exp, _exg) = ex.device_ptr(stream);
        let (eyp, _eyg) = ey.device_ptr_mut(stream);
        launch_row(
            stream,
            &fp16,
            Row {
                w: ewp,
                x: exp,
                y: eyp,
                out,
                k,
                m,
                tiny: 0,
            },
        )?;
    }
    let fy1 = stream.clone_dtoh(&ey)?;
    let changed = fy0
        .iter()
        .zip(&fy1)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!("FLIP full16 changed={changed} of {y_n}");
    ensure!(changed > 0, "bit flip left the output unchanged");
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
) -> Result<crate::backend::cuda::contracts::Tensor<T, 2>> {
    unsafe {
        crate::backend::cuda::contracts::Tensor::new(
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
) -> Result<crate::backend::cuda::contracts::TensorMut<T, 2>> {
    unsafe {
        crate::backend::cuda::contracts::TensorMut::new(
            ptr,
            [rows as u32, cols as u32],
            [cols as u64, 1],
            (rows * cols * std::mem::size_of::<T>()) as u64,
        )
    }
}

fn vec1<T: Copy>(ptr: u64, n: usize) -> Result<crate::backend::cuda::contracts::Tensor<T, 1>> {
    unsafe {
        crate::backend::cuda::contracts::Tensor::new(
            ptr,
            [n as u32],
            [1],
            (n * std::mem::size_of::<T>()) as u64,
        )
    }
}

fn score_f32(
    label: &str,
    actual: &[f32],
    expected: &[f32],
    max_abs_limit: f32,
    rmse_limit: f32,
) -> Result<()> {
    ensure!(actual.len() == expected.len(), "{label} length");
    let mut max_abs = 0f32;
    let mut sse = 0f64;
    for (got, want) in actual.iter().zip(expected) {
        ensure!(got.is_finite() && want.is_finite(), "{label} non-finite");
        let delta = (got - want).abs();
        if delta > max_abs {
            max_abs = delta;
        }
        sse += f64::from(delta) * f64::from(delta);
    }
    let rmse = (sse / actual.len() as f64).sqrt();
    println!("f32_output_lt {label} max_abs={max_abs} rmse={rmse}");
    ensure!(max_abs <= max_abs_limit, "{label} max_abs {max_abs}");
    ensure!(rmse <= f64::from(rmse_limit), "{label} rmse {rmse}");
    Ok(())
}

struct WideMats {
    weight: Vec<half::bf16>,
    x: Vec<half::bf16>,
    weight_f32: Vec<f32>,
    x_f32: Vec<f32>,
}

struct WideCheck<'a> {
    blas: &'a Blas,
    stream: &'a Arc<CudaStream>,
    rows: usize,
    output: usize,
    max_abs: f32,
    rmse: f32,
}

impl WideCheck<'_> {
    fn operands(&self, input: usize) -> Result<WideMats> {
        let weight_f32 = fill_weight(self.output, input);
        let x_f32 = fill_x(self.rows, input);
        Ok(WideMats {
            weight: stored(&weight_f32, self.blas.half_dtype),
            x: stored(&x_f32, self.blas.half_dtype),
            weight_f32,
            x_f32,
        })
    }

    fn read_y(&self, y: &CudaSlice<f32>, label: &str, expected: &[f32]) -> Result<()> {
        self.stream.synchronize()?;
        let actual = self.stream.clone_dtoh(y)?;
        score_f32(label, &actual, expected, self.max_abs, self.rmse)
    }

    fn host(&self, input: usize) -> Result<()> {
        let label = format!("host_alpha input={input}");
        println!(
            "f32_output_lt {label} rows={} output={}",
            self.rows, self.output
        );
        let mats = self.operands(input)?;
        let expected = host_dot(
            &mats.weight_f32,
            &mats.x_f32,
            None,
            Dot {
                rows: self.rows,
                output: self.output,
                input,
                scale: 1.0,
            },
        );
        let w = self.stream.clone_htod(&mats.weight)?;
        let xv = self.stream.clone_htod(&mats.x)?;
        let mut y = self.stream.alloc_zeros::<f32>(self.rows * self.output)?;
        self.blas
            .prepare_wide_f32(self.rows, self.output, input, false)?;
        {
            let (wp, _wg) = w.device_ptr(self.stream);
            let (xp, _xg) = xv.device_ptr(self.stream);
            let (yp, _yg) = y.device_ptr_mut(self.stream);
            let wt = mat2::<half::bf16>(wp, self.output, input)?;
            let xt = mat2::<half::bf16>(xp, self.rows, input)?;
            let mut yt = mat2_mut::<f32>(yp, self.rows, self.output)?;
            self.blas.linear_wide_f32(wt, xt, &mut yt)?;
        }
        self.read_y(&y, &label, &expected)
    }

    fn device(&self, input: usize) -> Result<()> {
        let label = format!("device_alpha input={input}");
        println!(
            "f32_output_lt {label} rows={} output={}",
            self.rows, self.output
        );
        let mats = self.operands(input)?;
        let expected = host_dot(
            &mats.weight_f32,
            &mats.x_f32,
            None,
            Dot {
                rows: self.rows,
                output: self.output,
                input,
                scale: 0.5,
            },
        );
        let w = self.stream.clone_htod(&mats.weight)?;
        let xv = self.stream.clone_htod(&mats.x)?;
        let mut y = self.stream.alloc_zeros::<f32>(self.rows * self.output)?;
        let alpha = self.stream.clone_htod(&[0.5f32])?;
        let beta = self.stream.clone_htod(&[0f32])?;
        self.blas
            .prepare_wide_f32(self.rows, self.output, input, true)?;
        {
            let (wp, _wg) = w.device_ptr(self.stream);
            let (xp, _xg) = xv.device_ptr(self.stream);
            let (yp, _yg) = y.device_ptr_mut(self.stream);
            let (ap, _ag) = alpha.device_ptr(self.stream);
            let (bp, _bg) = beta.device_ptr(self.stream);
            let wt = mat2::<half::bf16>(wp, self.output, input)?;
            let xt = mat2::<half::bf16>(xp, self.rows, input)?;
            let mut yt = mat2_mut::<f32>(yp, self.rows, self.output)?;
            self.blas.linear_wide_f32_device(wt, xt, &mut yt, ap, bp)?;
        }
        self.read_y(&y, &label, &expected)
    }

    fn biased(
        &self,
        bias_dev: &CudaSlice<half::bf16>,
        bias_f32: &[f32],
        input: usize,
        step: u32,
    ) -> Result<()> {
        let label = format!("biased step={step} input={input}");
        println!(
            "f32_output_lt {label} rows={} output={}",
            self.rows, self.output
        );
        let mats = self.operands(input)?;
        let expected = host_dot(
            &mats.weight_f32,
            &mats.x_f32,
            Some(bias_f32),
            Dot {
                rows: self.rows,
                output: self.output,
                input,
                scale: 1.0,
            },
        );
        let w = self.stream.clone_htod(&mats.weight)?;
        let xv = self.stream.clone_htod(&mats.x)?;
        let mut y = self.stream.alloc_zeros::<f32>(self.rows * self.output)?;
        println!(
            "f32_output_lt step={step} prepare_biased_f32 rows={} output={} input={input}",
            self.rows, self.output
        );
        {
            let (bp, _bg) = bias_dev.device_ptr(self.stream);
            let bias = vec1::<half::bf16>(bp, self.output)?;
            self.blas.prepare_biased_f32(
                u32::try_from(self.rows)?,
                u32::try_from(self.output)?,
                u32::try_from(input)?,
                bias,
            )?;
            let (wp, _wg) = w.device_ptr(self.stream);
            let (xp, _xg) = xv.device_ptr(self.stream);
            let (yp, _yg) = y.device_ptr_mut(self.stream);
            let (bp, _bg) = bias_dev.device_ptr(self.stream);
            let wt = mat2::<half::bf16>(wp, self.output, input)?;
            let xt = mat2::<half::bf16>(xp, self.rows, input)?;
            let bias = vec1::<half::bf16>(bp, self.output)?;
            let mut yt = mat2_mut::<f32>(yp, self.rows, self.output)?;
            self.blas.linear_biased_f32(wt, bias, xt, &mut yt)?;
        }
        self.read_y(&y, &label, &expected)
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn stored_bias_rounding_gpu() -> Result<()> {
    use super::super::linear::LinearBiasMode::{AfterOutputRound, BeforeOutputRound};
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
                Rc::new(super::super::closure::Closure::new(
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
                            super::super::moe::testing::capture(s, || {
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
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA sm75 device and isolated failure controls"]
fn stored_bias_range_sm75_gpu() -> Result<()> {
    use std::io::Write;
    let ctx = cudarc::driver::CudaContext::new(0)?;
    ensure!(
        cubin::capability(&ctx)? == 75,
        "sm75 required for checked FP16 bias stores"
    );
    let pairs = [
        (65504.0, 1.0),
        (32768.0, 32768.0),
        (f32::INFINITY, -1.0),
        (1.0, f32::NAN),
    ];
    let Ok(case) = std::env::var("FF_TEST_BIAS_RANGE_CASE") else {
        for index in 0..pairs.len() * 2 {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "backend::cuda::blas::tests::stored_bias_range_sm75_gpu",
                    "--exact",
                    "--include-ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("FF_TEST_BIAS_RANGE_CASE", index.to_string())
                .output()?;
            ensure!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout)
                        .contains(&format!("BIAS_RANGE_REJECTED {index}")),
                "bias range case {index}: {:?} {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
        }
        return Ok(());
    };
    let index: usize = case.parse()?;
    let &(product, bias) = pairs.get(index / 2).context("invalid bias control")?;
    let s = ctx.new_stream()?;
    let y = s.clone_htod(&[f16::from_f32(product)])?;
    let b = s.clone_htod(&[f16::from_f32(bias)])?;
    let add = cubin::module(&ctx, "q38_common")?.load_function("q38_bias_add_f16")?;
    let launch = || -> Result<()> {
        unsafe {
            s.launch_builder(&add)
                .arg(&y)
                .arg(&b)
                .arg(&1u64)
                .arg(&1u32)
                .launch(super::super::ops::flat(1))?;
        }
        Ok(())
    };
    let _graph = if index % 2 == 1 {
        let graph = super::super::moe::testing::capture(&s, launch)?;
        graph.launch()?;
        Some(graph)
    } else {
        launch()?;
        None
    };
    let err = s.synchronize().expect_err("invalid FP16 sum succeeded");
    ensure!(
        err.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_ASSERT,
        "unexpected CUDA error {err:?}"
    );
    println!("BIAS_RANGE_REJECTED {index}");
    std::io::stdout().flush()?;
    std::process::exit(0);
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
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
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
        Rc::new(super::super::closure::Closure::new(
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
        max_abs: MAX_ABS,
        rmse: RMSE,
    };
    check.host(7168)?;
    check.device(14336)?;
    let bias_f32 = fill_bias(OUTPUT);
    let bias_dev = stream.clone_htod(&stored(&bias_f32, blas.half_dtype))?;
    check.biased(&bias_dev, &bias_f32, 7168, 3)?;
    check.biased(&bias_dev, &bias_f32, 5120, 4)?;
    Ok(())
}

#[test]
fn initial_lt_workspace_scales_for_hopper_and_blackwell() {
    use crate::backend::setup::DeviceArchitecture as Arch;
    for sm in [75, 80, 86, 89] {
        assert_eq!(Blas::initial_lt_workspace_bytes(&Arch::Cuda(sm)), 4 << 20);
    }
    for sm in [90, 120] {
        assert_eq!(Blas::initial_lt_workspace_bytes(&Arch::Cuda(sm)), 32 << 20);
    }
    assert_eq!(
        Blas::initial_lt_workspace_bytes(&Arch::Hip("gfx1100".into())),
        4 << 20
    );
}
