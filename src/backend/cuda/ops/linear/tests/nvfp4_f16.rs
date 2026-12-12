use super::super::BoundProjection;
use super::super::LayerLinearPlan;
use super::super::LinearWeightRef;
use super::super::TensorMut;
use crate::backend::cuda::contracts::view;
use crate::backend::cuda::ops::blas::Blas;
use crate::plan::op_contract::ExecutionPhase;
use anyhow::{Context, Result, ensure};
use cudarc::driver::sys;
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};

fn storage(value: f32) -> bf16 {
    bf16::from_bits(f16::from_f32(value).to_bits())
}

fn number(word: bf16) -> f32 {
    f16::from_bits(word.to_bits()).to_f32()
}

fn weight(codes: &[u8], scales: &[u8], global: f32, i: usize) -> bf16 {
    let code = (codes[i / 2] >> (4 * (i % 2))) & 15;
    let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
    let signed = if code > 8 { -magnitude } else { magnitude };
    storage(signed * (crate::numerics::fp8::decode_e4m3(scales[i / 16]) * global))
}

fn with_projection(
    blas: &Blas,
    [n, k]: [usize; 2],
    codes: &[u8],
    scales: &[u8],
    global: f32,
    check: impl FnOnce(&LayerLinearPlan, &[bf16]) -> Result<()>,
) -> Result<()> {
    ensure!(
        codes.len() == n * k / 2 && scales.len() == n * k / 16,
        "invalid reference weights"
    );
    let s = blas.stream();
    let w = s.clone_htod(codes)?;
    let scale = s.clone_htod(scales)?;
    let scalar = s.clone_htod(&[global])?;
    let guard = bf16::from_bits(0x7e01);
    let arena = s.clone_htod(&vec![guard; 16 + n * k])?;
    let resident = LinearWeightRef::NvFp4 {
        codes: view(&w, s, 0, [n as u32, (k / 2) as u32], [(k / 2) as u64, 1])?,
        scale: view(
            &scale,
            s,
            0,
            [n as u32, (k / 16) as u32],
            [(k / 16) as u64, 1],
        )?,
        global_scale: view(&scalar, s, 0, [1], [1])?,
    };
    let dense = view(&arena, s, 8, [n as u32, k as u32], [k as u64, 1])?;
    let mut layer = LayerLinearPlan {
        projections: [(
            "p".into(),
            BoundProjection {
                resident,
                prefill: Some(dense),
                native: Default::default(),
                invariant_rows: 0,
                family_rows: 0,
            },
        )]
        .into(),
        materialize: vec![(resident, TensorMut(dense))],
    };
    layer.materialize(blas, s)?;
    let words = s.clone_dtoh(&arena)?;
    ensure!(
        words[..8]
            .iter()
            .chain(&words[8 + n * k..])
            .all(|x| x.to_bits() == guard.to_bits()),
        "NVFP4 FP16 dequant overwrote guard"
    );
    check(&layer, &words[8..8 + n * k])
}

fn launch(
    blas: &Blas,
    layer: &LayerLinearPlan,
    x: &[bf16],
    [m, n, k]: [usize; 3],
    graph: bool,
) -> Result<Vec<bf16>> {
    ensure!(x.len() == m * k, "invalid reference activation extent");
    let s = blas.stream();
    layer.prepare(blas, m as u32)?;
    let inputs = s.clone_htod(x)?;
    let guard = bf16::from_bits(0x7e01);
    let target = s.clone_htod(&vec![guard; 16 + m * n])?;
    let input = view(&inputs, s, 0, [m as u32, k as u32], [k as u64, 1])?;
    let output = view(&target, s, 8, [m as u32, n as u32], [n as u64, 1])?;
    let phase = if m == 1 {
        ExecutionPhase::Decode
    } else {
        ExecutionPhase::Prefill
    };
    let execute = || layer.run(blas, "p", phase, input, &mut TensorMut(output));
    s.synchronize()?;
    let issued = if graph {
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = execute();
        let capture = s.end_capture(sys::CUgraphInstantiate_flags(0));
        result?;
        capture?
            .context("empty NVFP4 FP16 graph")?
            .launch()
            .map_err(anyhow::Error::from)
    } else {
        execute()
    };
    let completed = issued.and_then(|()| Ok(s.synchronize()?));
    if let (Err(error), Ok(arm)) = (&completed, std::env::var("FF_NVFP4_F16_FAULT")) {
        let message = format!("{error:?}");
        if message.contains("CUDA_ERROR_ASSERT") || message.contains("device-side assert triggered")
        {
            eprintln!("NVFP4_EXPECTED_DEVICE_ASSERT arm={arm} error={message}");
            std::process::exit(86);
        }
    }
    completed?;
    let words = s.clone_dtoh(&target)?;
    ensure!(
        words[..8]
            .iter()
            .chain(&words[8 + m * n..])
            .all(|x| x.to_bits() == guard.to_bits()),
        "NVFP4 FP16 projection overwrote guard"
    );
    Ok(words[8..8 + m * n].to_vec())
}

fn exact(blas: &Blas, cutoff: usize) -> Result<()> {
    let mut cases = 0;
    let mut defects = 0;
    let mut mismatched_control = 0;
    for (n, k) in [(127, 48), (129, 80), (128, 5120), (128, 6144), (127, 17408)] {
        let mut codes: Vec<u8> = (0..n * k / 2)
            .map(|i| {
                let lo = (i * 37 + i / 251 * 19 + i / (k / 2) * 11) % 16;
                let hi = (i * 13 + i / 257 * 23 + i / (k / 2) * 5 + 7) % 16;
                (lo | hi << 4) as u8
            })
            .collect();
        let mut scales: Vec<_> = (0..n * k / 16)
            .map(|i| [0x30, 0x38, 0x40, 0xb0, 0xb8, 0xc0][(i * 17 + i / 251) % 6])
            .collect();
        codes[0] = 0x72;
        scales[0] = 0x38;
        let mut rows = vec![1, 16, 17, 64, 65, 127, 128, 129];
        if k == 48 {
            rows.extend(2..16);
        }
        if n == 128 && k == 5120 {
            rows.extend([cutoff - 1, cutoff]);
        }
        rows.sort_unstable();
        rows.dedup();
        let mut mutant_ref = None;
        with_projection(blas, [n, k], &codes, &scales, 1.0, |layer, materialized| {
            ensure!(
                materialized[0].to_bits() == 0x3c00 && bf16::from_f32(1.0).to_bits() == 0x3f80,
                "NVFP4 +1 word control"
            );
            let incorrect = materialized
                .iter()
                .enumerate()
                .filter(|(i, w)| w.to_bits() != weight(&codes, &scales, 1.0, *i).to_bits())
                .count();
            defects += incorrect;
            for &m in &rows {
                let mut x = vec![storage(0.0); m * k];
                let mut expected = vec![0.0f32; m * n];
                for r in 0..m {
                    for panel in (0..k).step_by(64) {
                        let col = panel + (r * 37 + panel / 64 * 19 + 5) % ((k - panel).min(64));
                        let val = [0.5, -1.0, -2.0, 1.0, 2.0][(r * 11 + panel / 64 * 7) % 5];
                        x[r * k + col] = storage(val);
                        for j in 0..n {
                            expected[r * n + j] +=
                                val * number(weight(&codes, &scales, 1.0, j * k + col));
                        }
                    }
                }
                let expected: Vec<_> = expected.into_iter().map(storage).collect();
                for graph in [false, true] {
                    let got = launch(blas, layer, &x, [m, n, k], graph)?;
                    defects += got
                        .iter()
                        .zip(&expected)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    cases += 1;
                }
                if m == 65 && k == 80 {
                    mutant_ref = Some((x, expected));
                }
            }
            Ok(())
        })?;
        if let Some((x, expected)) = mutant_ref {
            let swapped: Vec<_> = codes.iter().map(|v| v.rotate_left(4)).collect();
            with_projection(blas, [n, k], &swapped, &scales, 1.0, |layer, _| {
                let got = launch(blas, layer, &x, [65, n, k], false)?;
                mismatched_control = got
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                Ok(())
            })?;
        }
    }
    println!(
        "NVFP4_FP16_EXACT cases={cases} word_diffs={defects} swapped_nibble_diffs={mismatched_control} fp16_one=3c00 bf16_one=3f80"
    );
    ensure!(
        defects == 0 && mismatched_control > 0,
        "NVFP4 FP16 exact or nibble control defect"
    );
    Ok(())
}

fn reference(blas: &Blas, source: &SafeTensors<'_>, packet: &SafeTensors<'_>) -> Result<()> {
    let mut defects = 0;
    let mut cells = 0;
    for stem in [
        "lm_head",
        "model__language_model__layers__0__linear_attn__in_proj_qkv",
        "model__language_model__layers__3__mlp__down_proj",
        "model__language_model__layers__3__self_attn__q_proj",
    ] {
        let q = source.tensor(&format!("{stem}__weight"))?;
        let scales = source.tensor(&format!("{stem}__weight_scale"))?;
        let ws2 = source.tensor(&format!("{stem}__weight_scale_2"))?;
        let global = f32::from_le_bytes(ws2.data().try_into()?);
        let [n, k2]: [usize; 2] = q.shape().try_into()?;
        let k = k2 * 2;
        ensure!(
            n == 2 && scales.shape() == [n, k / 16] && ws2.dtype() == Dtype::F32,
            "invalid reference weight {stem}"
        );
        let x = packet.tensor(&format!("{stem}__x"))?;
        ensure!(
            x.dtype() == Dtype::F16 && x.shape() == [129, k],
            "invalid reference input {stem}"
        );
        let x: Vec<_> = x
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&v| bf16::from_bits(u16::from_le_bytes(v)))
            .collect();
        with_projection(
            blas,
            [n, k],
            q.data(),
            scales.data(),
            global,
            |layer, mat| {
                defects += mat
                    .iter()
                    .enumerate()
                    .filter(|(i, w)| {
                        w.to_bits() != weight(q.data(), scales.data(), global, *i).to_bits()
                    })
                    .count();
                for m in [1, 16, 65, 129] {
                    let targets = ["fp16", "publisher"]
                        .map(|arm| packet.tensor(&format!("{stem}__m{m}__{arm}")));
                    let bounds = packet.tensor(&format!("{stem}__m{m}__bounds"))?;
                    ensure!(
                        bounds.dtype() == Dtype::F64 && bounds.shape() == [2, 2],
                        "invalid bounds {stem} M={m}"
                    );
                    let bounds: Vec<_> = bounds
                        .data()
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|&v| f64::from_le_bytes(v))
                        .collect();
                    ensure!(
                        bounds.iter().all(|v| v.is_finite() && *v >= 0.0),
                        "nonfinite reference floor"
                    );
                    let got = launch(blas, layer, &x[..m * k], [m, n, k], false)?;
                    ensure!(
                        got.iter().all(|w| number(*w).is_finite()),
                        "nonfinite candidate output {stem} M={m}"
                    );
                    for (arm, target) in targets.into_iter().enumerate() {
                        let target = target?;
                        ensure!(
                            target.dtype() == Dtype::F32 && target.shape() == [m, n],
                            "invalid reference output"
                        );
                        let mut max = 0.0f64;
                        let mut sq = 0.0;
                        for (word, bytes) in got.iter().zip(target.data().as_chunks::<4>().0) {
                            let wanted = f32::from_le_bytes(*bytes);
                            ensure!(wanted.is_finite(), "nonfinite reference output");
                            let delta = f64::from(number(*word)) - f64::from(wanted);
                            max = max.max(delta.abs());
                            sq += delta * delta;
                        }
                        let rmse = (sq / got.len() as f64).sqrt();
                        let fail = max > bounds[2 * arm] || rmse > bounds[2 * arm + 1];
                        defects += usize::from(fail);
                        cells += 1;
                        println!(
                            "NVFP4_FP16_SCORE stem={stem} m={m} arm={arm} max_abs={max} rmse={rmse} max_limit={} rmse_limit={} defect={fail}",
                            bounds[2 * arm],
                            bounds[2 * arm + 1]
                        );
                    }
                }
                Ok(())
            },
        )?;
    }
    println!("NVFP4_FP16_REFERENCE cells={cells} defects={defects}");
    ensure!(cells == 32 && defects == 0, "NVFP4 FP16 reference defect");
    Ok(())
}

fn fault(blas: &Blas, cutoff: usize, arm: &str) -> Result<()> {
    let m = match arm {
        "gemv-input" => 1,
        "skinny-output" => 9,
        "mma-input" => 65,
        "mma-output" => 17,
        "lt-input" | "lt-output" => cutoff,
        _ => anyhow::bail!("unknown FP16 control {arm}"),
    };
    let (n, k) = (128, 48);
    let mut x = vec![
        storage(if arm.ends_with("output") {
            65504.0
        } else {
            0.0
        });
        m * k
    ];
    if arm.ends_with("input") {
        x[m * k - 1] = bf16::from_bits(0x7e00);
    }
    with_projection(
        blas,
        [n, k],
        &vec![0x77; n * k / 2],
        &vec![0x38; n * k / 16],
        1.0,
        |layer, _| {
            launch(blas, layer, &x, [m, n, k], false)?;
            anyhow::bail!("FP16 control completed without device assertion: {arm}")
        },
    )
}

pub(super) fn projection(blas: &Blas) -> Result<()> {
    // 2026-12-11: prior N=2/32 (and N=128) reference arms ran cuBLAS split-K (splitKreduce_kernel)
    // and froze mis-specified 0.0 floors on lm_head/down_proj; refrozen symmetrically at model
    // width N=5120 (turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_tn / 128x256_ldg8_f2f_stages_32x1_tn
    // non-split-K on sm75, ampere_s16816gemm_fp16_128x64_ldg8_stages_32x6_tn on sm89).
    // sm89 fp16 2x spreads (old->new, m=1/16/65/129): lm_head 0->0, 0->1.221e-4/2.413e-5,
    // 0->4.883e-4/4.479e-5, 0->4.883e-4/3.605e-5; in_proj_qkv 0->0, 0->1.221e-4/2.158e-5,
    // 1.526e-5/1.338e-6->2.441e-4/2.398e-5, 1.526e-5/9.500e-7->9.766e-4/6.499e-5; down_proj 0->0,
    // 0->6.104e-5/1.079e-5, 0->6.104e-5/5.353e-6, 0->9.766e-4/6.291e-5; q_proj 0->0,
    // 3.052e-5/5.395e-6->9.766e-4/1.727e-4, 3.052e-5/2.678e-6->9.766e-4/8.645e-5,
    // 3.052e-5/1.900e-6->9.766e-4/6.161e-5. sm89 fp16+pub max_abs unchanged on all 16 cells.
    ensure!(
        !blas.stream().context().is_managing_stream_synchronization(),
        "NVFP4 FP16 graph capture requires event tracking disabled via Device::finish_upload"
    );
    let cutoff = blas.nvfp4_ops()?.plan.m_max;
    if let Ok(arm) = std::env::var("FF_NVFP4_F16_FAULT") {
        return fault(blas, cutoff, &arm);
    }
    let source = std::fs::read(std::env::var("FF_H3_IMAGE_PE_ORACLE_GOLDEN")?)?;
    let packet = std::fs::read(
        std::env::var("FF_NVFP4_FP16_REFERENCE")
            .context("frozen pre-run T4 reference packet required")?,
    )?;
    let source = SafeTensors::deserialize(&source)?;
    let packet = SafeTensors::deserialize(&packet)?;
    let device = packet.tensor("compute_capability")?;
    ensure!(
        device.dtype() == Dtype::U8 && device.shape() == [2] && device.data() == [7, 5],
        "reference packet must include T4 floors"
    );
    let ops = blas.nvfp4_ops()?;
    for (tile, f) in [(64, &ops.mma_m64), (128, &ops.mma_m128)] {
        let blocks = f.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
        let shared =
            f.get_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
        let local =
            f.get_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
        println!("NVFP4_T4_DEVICE tile={tile} blocks={blocks} shared={shared} local={local}");
        ensure!(blocks > 0 && local == 0, "T4 residency failed");
    }
    exact(blas, cutoff)?;
    reference(blas, &source, &packet)?;
    let current = std::thread::current();
    let test = current.name().context("missing GPU test name")?;
    for arm in [
        "gemv-input",
        "skinny-output",
        "mma-input",
        "mma-output",
        "lt-input",
        "lt-output",
    ] {
        let child = std::process::Command::new(std::env::current_exe()?)
            .args([
                test,
                "--exact",
                "--include-ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("FF_NVFP4_F16_FAULT", arm)
            .output()?;
        let log = String::from_utf8_lossy(&child.stderr);
        ensure!(
            child.status.code() == Some(86)
                && log.contains(&format!("NVFP4_EXPECTED_DEVICE_ASSERT arm={arm}")),
            "unexpected control result {arm}: {} {log}",
            child.status
        );
        println!("NVFP4_FP16_OVERFLOW arm={arm} device_assert=true");
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU window"]
fn nvfp4_store_fault_recovery_gpu() -> Result<()> {
    use crate::backend::cuda::{Device, calibrate::closure::Closure, ops::common::Ops};
    use std::rc::Rc;

    crate::test_support::gpu_window("GPU window required")?;
    let root = std::env::temp_dir().join(format!("ff-nvfp4-fault-a-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let run = (|| -> Result<()> {
        let device = Device::new(0)?;
        if !device.info.arch.fp16_stored_half() {
            return Ok(());
        }
        let s = &device.stream;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            &device,
            &ops,
            &root,
            Rc::new(Closure::new(false, "nvfp4 store fault test".into())),
        )?;
        blas.enable_nvfp4(&device)?;
        blas.bind_invariant(&device.ctx, crate::plan::linear::MAX_SKINNY_ROWS)?;
        device.finish_upload()?;
        let nvfp4 = blas.nvfp4_ops()?;
        let (n, k) = (128usize, 64usize);
        let codes_dev = s.clone_htod(&vec![0x22u8; n * k / 2])?;
        let scales_dev = s.clone_htod(&vec![0x38u8; n * k / 16])?;
        let mut global_dev = s.alloc_zeros::<f32>(1)?;
        let cv = view(
            &codes_dev,
            s,
            0,
            [n as u32, (k / 2) as u32],
            [(k / 2) as u64, 1],
        )?;
        let sv = view(
            &scales_dev,
            s,
            0,
            [n as u32, (k / 16) as u32],
            [(k / 16) as u64, 1],
        )?;
        let gv = view(&global_dev, s, 0, [1], [1])?;
        for m in [1usize, 9, 17] {
            let mut x_dev = s.alloc_zeros::<bf16>(m * k)?;
            let y_dev = s.alloc_zeros::<bf16>(m * n)?;
            let mut y_mut = TensorMut(view(&y_dev, s, 0, [m as u32, n as u32], [n as u64, 1])?);
            let mut run_with = |global: f32, x0: f32, x1: f32| -> Result<()> {
                let mut host = vec![storage(0.0); m * k];
                for row in host.chunks_exact_mut(k) {
                    row[0] = storage(x0);
                    row[1] = storage(x1);
                }
                s.memcpy_htod(&[global], &mut global_dev)?;
                s.memcpy_htod(&host, &mut x_dev)?;
                let xv = view(&x_dev, s, 0, [m as u32, k as u32], [k as u64, 1])?;
                nvfp4.gemm(s, cv, sv, gv, xv, &mut y_mut)
            };
            run_with(1.0, 32768.0, 32736.0)?;
            for (label, global, x0, x1) in [
                ("pos_weight", 65512.0, 1.0, 0.0),
                ("neg_weight", -65512.0, 1.0, 0.0),
                ("pos_accum", 1.0, 65504.0, 8.0),
                ("neg_accum", 1.0, -65504.0, -8.0),
            ] {
                let err = match run_with(global, x0, x1) {
                    Ok(()) => {
                        anyhow::bail!("NVFP4 (65504, 65519] overflow escaped: {label} m={m}")
                    }
                    Err(err) => err,
                };
                ensure!(
                    format!("{err:#}").contains("NVFP4 projection"),
                    "{label} m={m} error missing module: {err:#}"
                );
            }
            run_with(1.0, 32768.0, 32736.0)?;
        }
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    run
}
