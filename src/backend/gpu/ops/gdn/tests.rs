use super::prep_grids;
use crate::backend::gpu::{DevicePtr, LaunchConfig};

#[cfg(feature = "cuda")]
fn gdn_half_module(
    ctx: &Arc<CudaContext>,
    name: &str,
) -> Result<Arc<crate::backend::gpu::CudaModule>> {
    if cubin::capability(ctx)? < 80 {
        return cubin::module(ctx, name);
    }
    let dir = std::env::var_os("FF_GDN_COMPUTE75_PTX").context("missing compute_75 GDN modules")?;
    let file = std::path::PathBuf::from(dir).join(format!("{name}.ptx"));
    Ok(ctx.load_module(cudarc::nvrtc::Ptx::from_file(file))?)
}

#[cfg(feature = "cuda")]
/// One physical-FP16 cell (`compute_75` modules): checks output element 7 within `tolerance`
/// (`(ulps, 0)` = storage ulps; `(ulps, floor)` = `floor * ulp_bf16 + ulps * ulp_fp16`), state, history and snapshots.
fn gdn_half_rows(
    device: &crate::backend::gpu::Device,
    spec: GdnSpec,
    rows: u32,
    graph: bool,
    cw_p2: bool,
    tolerance: (u16, u16),
) -> Result<()> {
    let stream = &device.stream;
    let verify = rows == 4;
    let valid = if verify { 3 } else { rows };
    let hv = spec.hv as usize;
    let hk = spec.hk as usize;
    let cd = spec.conv_dim()? as usize;
    let word = |v: f32| bf16::from_bits(half::f16::from_f32(v).to_bits());
    let round = |v: f32| half::f16::from_f32(v).to_f32();
    let widen = |v: bf16| half::f16::from_bits(v.to_bits()).to_f32();
    let mut buffers = GeometryBuffers::new(stream, spec, rows, valid)?;
    let mut raw = vec![word(0.0); rows as usize * cd];
    for (r, row) in raw.chunks_exact_mut(cd).enumerate() {
        for h in 0..hk {
            row[128 * h + 3] = word(1.);
            row[(hk + h) * 128 + 3] = word(1.);
        }
        for h in 0..hv {
            row[(2 * hk + h) * 128 + 7] = word(if (r + h).is_multiple_of(2) { 1. } else { -1. });
        }
        row[0] = word(if r.is_multiple_of(2) { 65504. } else { -65504. });
    }
    let mut conv = vec![word(0.); cd * 4];
    for c in 1..cd {
        conv[c * 4 + 3] = bf16::ONE;
    }
    buffers.qkv = stream.clone_htod(&raw)?;
    buffers.conv = stream.clone_htod(&conv)?;
    buffers.history = stream.alloc_zeros(cd * 3)?;
    buffers.state = stream.alloc_zeros(hv * 128 * 128)?;
    buffers.a = stream.clone_htod(&vec![word(1.0); buffers.a.len()])?;
    buffers.b = stream.clone_htod(&vec![word(-1.0); buffers.b.len()])?;
    buffers.decay = match buffers.decay {
        GeometryDecay::Bf16(a, b) => GeometryDecay::Bf16(
            stream.clone_htod(&vec![bf16::from_f32(-0.25); a.len()])?,
            stream.clone_htod(&vec![bf16::from_f32(0.125); b.len()])?,
        ),
        GeometryDecay::F32(a, b) => GeometryDecay::F32(
            stream.clone_htod(&vec![-0.25; a.len()])?,
            stream.clone_htod(&vec![0.125; b.len()])?,
        ),
    };
    let bound = GdnOps::prepare_modules(
        &device.ctx,
        &spec,
        rows,
        buffers.bindings(stream, spec, rows, 0)?,
        cw_p2,
        true,
        |name| gdn_half_module(&device.ctx, name),
    )?;
    let plan = if verify {
        bound.for_rows(rows, Some(buffers.bind_snapshots(stream, spec)?))?
    } else {
        bound
    };
    let workspace = stream.alloc_zeros::<u8>(plan.ws.bytes as usize)?;
    let scratch = Scratch {
        ptr: workspace.device_ptr(stream).0,
        bytes: plan.ws.bytes,
    };
    let metadata = geometry_meta(stream, 0, valid)?;
    let meta = SeqRef {
        ptr: metadata.device_ptr(stream).0,
    };
    let norm = stream.clone_htod(&[bf16::ONE; 128])?;
    let z = stream.clone_htod(&vec![word(1.); rows as usize * hv * 128])?;
    let gated = GatedRmsInput {
        x: plan.bindings.core_out.0,
        weight: geometry_view(&norm, stream, [128], [1], 0)?,
        gate: geometry_view(
            &z,
            stream,
            [rows, spec.hv, 128],
            [u64::from(spec.hv) * 128, 128, 1],
            0,
        )?,
        mode: if hk == 64 {
            crate::backend::gpu::ops::common::GatedRmsMode::SigmoidF32
        } else {
            crate::backend::gpu::ops::common::GatedRmsMode::SiluBf16
        },
    };
    let execute = || -> Result<()> {
        let phase = if rows == 1 {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        ensure!(
            GdnOps::run_step(
                &plan,
                stream,
                meta,
                phase,
                scratch,
                verify,
                GdnStepFusions {
                    gated: Some(&gated),
                    gate_projection: None,
                },
            )?,
            "the compute_75 GDN step skipped its gated norm"
        );
        Ok(())
    };
    if graph {
        stream.synchronize()?;
        crate::backend::gpu::testing::capture(stream, execute)?.launch()?;
    } else {
        execute()?;
    }
    let output = stream.clone_dtoh(&buffers.out)?;
    let state = stream.clone_dtoh(&buffers.state)?;
    let history = stream.clone_dtoh(&buffers.history)?;
    let snapshots = buffers
        .snapshots
        .as_ref()
        .map(|(s, h)| -> Result<_> { Ok((stream.clone_dtoh(s)?, stream.clone_dtoh(h)?)) })
        .transpose()?;
    let sig = |x: f32| 1. / (1. + (-x).exp());
    // 2026-12-03: chunkwise cells hold the state to 2x the measured BF16 chunkwise-vs-recurrent state floor (hv 32
    // 3.03e-5, hv 48 1.42e-4, hv 64 1.4256e-4 with the per-channel chunkwise stages on tensor-core products);
    // recurrent and fused cells to 2e-5.
    let state_bound: f32 = match (cw_p2, hv) {
        (true, 32) => 6.06e-5,
        (true, 48 | 64) => 2.85e-4,
        (_, 32 | 48 | 64) => 2e-5,
        _ => anyhow::bail!("no GDN state bound for hv {hv}"),
    };
    let decay = (-(-0.25f32).exp() * 1.125f32.exp().ln_1p()).exp();
    let beta = round(sig(-1.0));
    let key = round(sig(1.));
    let k = key / (key * key + spec.l2_eps).sqrt();
    let (ulps, floor) = tolerance;
    let mut worst = 0u16;
    for h in 0..hv {
        let index = (h * 128 + 3) * 128 + 7;
        let mut cell = 0.0;
        for r in 0..valid as usize {
            let sign = if (r + h).is_multiple_of(2) { 1. } else { -1. };
            let v = round(sign * sig(sign));
            let decayed = decay * cell;
            cell = decayed + k * beta * (v - k * decayed);
            let o = round((k / 128f32.sqrt()) * cell);
            let scale = o / (o * o / 128. + spec.rms_eps).sqrt();
            let want = round(if hk == 64 {
                scale * sig(1.)
            } else {
                round(scale) * sig(1.)
            });
            let row = &output[(r * hv + h) * 128..(r * hv + h + 1) * 128];
            let distance = row[7].to_bits().abs_diff(word(want).to_bits());
            worst = worst.max(distance);
            let within = if floor == 0 {
                distance <= ulps
            } else {
                let spacing = |bits: u16, next: fn(u16) -> f32| (next(bits + 1) - next(bits)).abs();
                let w = widen(word(want));
                let fp16 = spacing(half::f16::from_f32(w.abs()).to_bits(), |b| {
                    half::f16::from_bits(b).to_f32()
                });
                let bf = spacing(bf16::from_f32(w.abs()).to_bits(), |b| {
                    bf16::from_bits(b).to_f32()
                });
                (widen(row[7]) - w).abs() <= f32::from(floor) * bf + f32::from(ulps) * fp16
            };
            ensure!(
                within
                    && row
                        .iter()
                        .enumerate()
                        .all(|(d, x)| d == 7 || x.to_bits() & 0x7fff == 0),
                "GDN output h={h} row={r} expected {want} bits={:04x}",
                row[7].to_bits()
            );
            if let Some((snap, _)) = &snapshots
                && r + 1 < valid as usize
            {
                ensure!(
                    (snap[r * state.len() + index] - cell).abs() < state_bound,
                    "GDN state snapshot {r}/{h}"
                );
            }
        }
        ensure!(
            (state[index] - cell).abs() < state_bound,
            "GDN state head {h}"
        );
        ensure!(
            state[h * 16384..(h + 1) * 16384]
                .iter()
                .enumerate()
                .all(|(i, &v)| i == 3 * 128 + 7 || v == 0.0)
        );
    }
    let check_history = |hist: &[f32], end: usize| -> Result<()> {
        for (c, lanes) in hist.as_chunks::<3>().0.iter().enumerate() {
            for (j, &value) in lanes.iter().enumerate() {
                let expected = (end + j)
                    .checked_sub(3)
                    .map_or(0., |r| widen(raw[r * cd + c]));
                ensure!(
                    value == expected,
                    "GDN history row {end} channel {c} tap {j} {value} != {expected}"
                );
            }
        }
        Ok(())
    };
    check_history(&history, valid as usize)?;
    if let Some((s, h)) = snapshots {
        let written = valid as usize - 1;
        for i in 0..written {
            check_history(&h[i * cd * 3..(i + 1) * cd * 3], i + 1)?;
        }
        ensure!(
            s[written * state.len()..]
                .iter()
                .chain(&h[written * cd * 3..])
                .all(|x| x.to_bits() == 0x7fc1_0001)
        );
    }
    println!(
        "PASS GDN FP16 channels={cd} rows={rows} valid={valid} graph={graph} cw_p2={cw_p2} worst_ulps={worst} output state history snapshot suffix"
    );
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires exclusive CUDA and compute_75 kernels on newer hardware"]
fn gdn_physical_half_rows_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not granted")?;
    let device = crate::backend::gpu::Device::new(0)?;
    ensure!(
        half::f16::from_bits(0x3c00).to_f32() == 1.
            && bf16::from_bits(0x3c00).to_f32() == 1. / 128.
    );
    for hv in [32, 48, 64] {
        let spec = GdnSpec {
            hv,
            rms_eps: if hv == 64 { 1e-5 } else { 1e-6 },
            hk: if hv == 64 { 64 } else { 16 },
            gate_mode: if hv == 64 {
                GdnGateMode::PerChannel { lower_bound: None }
            } else {
                GdnGateMode::PerHead
            },
            ..GdnSpec::q38()
        };
        for rows in [1, 4, 65, 4096] {
            for graph in [false, true] {
                for cw_p2 in [false, true] {
                    // The chunkwise core serves only the step sizes the planner gives it.
                    if cw_p2 && !crate::plan::gdn::GdnPolicy::P2.cw_p2_for_step(rows) {
                        continue;
                    }
                    // 2026-12-03 erratum: chunkwise cells within 2 BF16 ulps plus 1 FP16 ulp; recurrent cells within 1 ulp.
                    let bound = if cw_p2 { (1, 2) } else { (1, 0) };
                    gdn_half_rows(&device, spec, rows, graph, cw_p2, bound)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires CUDA and compute_75 GDN modules"]
fn gdn_block_half_gated_norm_gpu() -> Result<()> {
    use crate::backend::gpu::ops::common::CommonOpsRef;
    use crate::backend::gpu::ops::common::GatedRmsMode;
    crate::test_support::gpu_window("GPU window not granted")?;
    let device = crate::backend::gpu::Device::new(0)?;
    device.finish_upload()?;
    let s = &device.stream;
    let spec = GdnSpec {
        hk: 16,
        hv: 32,
        ..GdnSpec::q38()
    };
    let rows = 3;
    let width = (spec.hv * DV) as usize;
    let mut buffers = GeometryBuffers::new(s, spec, rows, 2)?;
    let x: Vec<_> = [0xbc00, 0x3c00, 0x4000]
        .into_iter()
        .flat_map(|bits| std::iter::repeat_n(bf16::from_bits(bits), width))
        .collect();
    buffers.out = s.clone_htod(&x)?;
    let bindings = buffers.bindings(s, spec, rows, 0)?;
    let (
        GdnGateInput::PerHead(a),
        GdnConvWeights::Fused(conv_weight),
        GdnDecayWeights::Bf16 { a_log, dt_bias },
    ) = (bindings.a, bindings.conv_weight, bindings.decay)
    else {
        anyhow::bail!("expected per-head Clover fixture");
    };
    let valid = s.clone_htod(&[1i32, 1, 0])?;
    let workspace = GdnWorkspace::new(&spec, rows, false)?;
    let scratch = s.alloc_zeros::<u8>(workspace.bytes as usize)?;
    let mut plan = GdnBlockPlan::prepare(
        &device.ctx,
        spec,
        GdnBlockBindings {
            qkv: bindings.qkv,
            a,
            conv_weight,
            decay: [a_log, dt_bias],
            valid: geometry_view(&valid, s, [rows], [1], 0)?,
            output: bindings.core_out,
        },
        GdnBlockMode::Commit {
            state: bindings.s,
            history: bindings.history,
            b: bindings.b,
        },
        Scratch {
            ptr: scratch.device_ptr(s).0,
            bytes: workspace.bytes,
        },
    )?;
    let native = cubin::capability(&device.ctx)? < 80;
    assert_eq!(plan.half_norm.is_some(), native);
    if !native {
        plan.half_norm = Some(
            gdn_half_module(&device.ctx, "gdn/gdn_prep_h32")?
                .load_function("gdn_half_gated_norm")?,
        );
    }
    let metadata = geometry_meta(s, 0, 2)?;
    let domain = RowDomain {
        meta: SeqRef {
            ptr: metadata.device_ptr(s).0,
        },
        row_base: 1,
        row_capacity: 2,
    };
    let weights = std::array::from_fn::<_, 128, _>(|i| {
        bf16::from_f32(if i.is_multiple_of(5) { 1.0 } else { 0.5 })
    });
    let w = s.clone_htod(&weights)?;
    let gate_values: Vec<_> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if i / width == 1 && ((i % width) / 128) % 5 == 1 {
                bf16::from_bits(0x4000)
            } else {
                v
            }
        })
        .collect();
    let z = s.clone_htod(&gate_values)?;
    let sentinel = bf16::from_bits(0x3555);
    let y = s.clone_htod(&vec![sentinel; x.len()])?;
    let shape = [rows, spec.hv, DV];
    let stride = [width as u64, u64::from(DV), 1];
    let input = || -> Result<_> {
        Ok(GatedRmsInput {
            x: plan.bindings.output.0,
            weight: geometry_view(&w, s, [DV], [1], 0)?,
            gate: geometry_view(&z, s, shape, stride, 0)?,
            mode: GatedRmsMode::SiluF32,
        })
    };
    let mut dst = TensorMut(geometry_view(&y, s, shape, stride, 0)?);
    let common = CommonOpsRef::new(&device.ctx)?;
    let expected = |i: usize| {
        let gate = half::f16::from_bits(gate_values[width + i].to_bits()).to_f32();
        half::f16::from_f32(
            weights[i % 128].to_f32() / (1.0 + spec.rms_eps).sqrt()
                * (gate / (1.0 + (-gate).exp())),
        )
        .to_bits()
    };
    plan.rms_gated(&common.norm, s, domain, input()?, &mut dst, spec.rms_eps)?;
    let result = s.clone_dtoh(&y)?;
    for (i, value) in result.iter().enumerate() {
        let bits = if i / width == 1 {
            expected(i % width)
        } else {
            sentinel.to_bits()
        };
        assert_eq!(value.to_bits(), bits, "Clover FP16 norm index {i}");
    }
    assert_eq!(s.clone_dtoh(&buffers.out)?, x);
    common
        .norm
        .rms_gated(s, domain, input()?, &mut dst, spec.rms_eps)?;
    let wrong = s.clone_dtoh(&y)?;
    assert!(
        wrong[width..2 * width]
            .iter()
            .enumerate()
            .all(|(i, v)| v.to_bits() != expected(i))
    );
    println!(
        "PASS Clover FP16 SiluF32 4096 raw output words, immutable input, 8192 masked words, BF16 wrong on 4096/4096"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn gdn_half_preview_commit(amplitude: f32) -> Result<()> {
    crate::test_support::gpu_window("GPU window not granted")?;
    let device = crate::backend::gpu::Device::new(0)?;
    device.finish_upload()?;
    let s = &device.stream;
    let module = gdn_half_module(&device.ctx, "gdn/gdn_conv_h32")?;
    let fault_check = if std::env::var_os("FF_GDN_RAW_FAULT").is_none() {
        Some(
            crate::backend::gpu::ops::linear::skinny_fault::StoreFault::for_operation(
                module.clone(),
                s,
                "GDN",
            )?,
        )
    } else {
        None
    };
    let cd = 8192usize;
    let word = |v| half::f16::from_f32(v).to_bits();
    let mut raw = vec![0u16; 3 * cd];
    let mut taps = vec![0u16; 4 * cd];
    raw[13] = word(amplitude);
    raw[cd + 13] = word(17.0);
    raw[2 * cd + 13] = word(-1.0);
    taps[13 * 4 + 3] = bf16::from_f32(2.0).to_bits();
    let raw = s.clone_htod(&raw)?;
    let taps = s.clone_htod(&taps)?;
    let right = s.alloc_zeros::<u16>(3 * cd)?;
    let hist = s.alloc_zeros::<f32>(3 * cd)?;
    let out = s.alloc_zeros::<u16>(3 * cd)?;
    let mask = s.clone_htod(&[1i32, 0, 1])?;
    let overflow = amplitude.abs() > 65504. / 2.;
    for preview in [!overflow, false] {
        let kernel = module.load_function(if preview {
            "gdn_conv_right_preview"
        } else {
            "gdn_conv_bf16_products_commit"
        })?;
        let launch_fn = || -> Result<()> {
            unsafe {
                let mut args = s.launch_builder(&kernel);
                args.arg(&raw).arg(&taps);
                if preview {
                    args.arg(&right);
                }
                args.arg(&hist)
                    .arg(&mask)
                    .arg(&out)
                    .arg(&3i32)
                    .launch(cfg(((cd / 256) as u32, if preview { 3 } else { 1 }, 1)))?;
            }
            Ok(())
        };
        if overflow {
            let fault_guard = fault_check.as_ref().context("GDN StoreFault")?;
            for graph in [false, true] {
                let err = if graph {
                    crate::backend::gpu::testing::capture(s, || fault_guard.run(s, launch_fn))?
                        .launch()
                        .expect_err("overflowing FP16 GDN graph succeeded")
                } else {
                    fault_guard
                        .run(s, launch_fn)
                        .expect_err("overflowing FP16 GDN store succeeded")
                };
                let msg = format!("{err:#}");
                ensure!(
                    msg.contains("GDN FP16 output is non-finite or above 65504"),
                    "unexpected GDN overflow error graph={graph}: {msg}"
                );
            }
            let safe = s.clone_htod(&{
                let mut host = vec![0u16; 3 * cd];
                host[13] = word(amplitude.signum() * 32752.0);
                host[cd + 13] = word(17.0);
                host[2 * cd + 13] = word(-1.0);
                host
            })?;
            let recovery_kernel = module.load_function("gdn_conv_bf16_products_commit")?;
            fault_check
                .as_ref()
                .context("GDN StoreFault")?
                .run(s, || unsafe {
                    s.launch_builder(&recovery_kernel)
                        .arg(&safe)
                        .arg(&taps)
                        .arg(&hist)
                        .arg(&mask)
                        .arg(&out)
                        .arg(&3i32)
                        .launch(cfg(((cd / 256) as u32, 1, 1)))?;
                    Ok(())
                })?;
            let x = amplitude.signum() * 65504.0;
            ensure!(s.clone_dtoh(&out)?[13] == word(x / (1.0 + (-x).exp())));
            println!("PASS GDN rejected signed FP16 intermediate {amplitude} * 2 and recovered");
            return Ok(());
        }
        launch_fn()?;
        s.synchronize()?;
        let h = s.clone_dtoh(&hist)?;
        let expected_history = if preview {
            [0., 0., 0.]
        } else {
            [0., amplitude, -1.]
        };
        ensure!(h[13 * 3..14 * 3] == expected_history);
        let output = s.clone_dtoh(&out)?;
        for (r, x) in [2. * amplitude, 0., -2.0].into_iter().enumerate() {
            let expected = word(x / (1. + (-x).exp()));
            ensure!(
                output[r * cd + 13].abs_diff(expected) <= 1,
                "GDN physical output mismatch at row {r} preview={preview}"
            );
        }
    }
    println!("PASS GDN preview preserves history and commit consumes only valid FP16 rows");
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires exclusive CUDA and compute_75 kernels on newer hardware"]
fn gdn_half_masked_preview_commit_gpu() -> Result<()> {
    gdn_half_preview_commit(1.)
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires an isolated CUDA context for the positive overflow fault"]
fn gdn_half_positive_overflow_gpu() -> Result<()> {
    gdn_half_preview_commit(65504.)
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires an isolated CUDA context for the negative overflow fault"]
fn gdn_half_negative_overflow_gpu() -> Result<()> {
    gdn_half_preview_commit(-65504.)
}

fn cfg(d: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim: d,
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[test]
fn every_prep_grid_is_a_function_of_the_live_rows_alone() -> Result<()> {
    let full = (cfg((2, 48, 2048)), cfg((1, 2048, 1)), cfg((1280, 16, 1)));
    for rows in [5u32, 7, 1021, 2047, 2048] {
        let (prep, beta, conv) = prep_grids(full.0, full.1, full.2, rows, CONV_ROWS)?;
        assert_eq!(prep.grid_dim, (full.0.grid_dim.0, full.0.grid_dim.1, rows));
        assert_eq!(beta.grid_dim, (full.1.grid_dim.0, rows, full.1.grid_dim.2));
        assert_eq!(
            conv.grid_dim,
            (
                full.2.grid_dim.0,
                rows.div_ceil(super::CONV_ROWS),
                full.2.grid_dim.2
            )
        );
    }
    prep_grids(full.0, full.1, full.2, CUDA_GRID_YZ_MAX, CONV_ROWS)?;
    assert!(prep_grids(full.0, full.1, full.2, CUDA_GRID_YZ_MAX + 1, CONV_ROWS).is_err());
    let spec = GdnSpec {
        hv: 32,
        ..GdnSpec::q38()
    };
    assert!(fused_step_geometry(&spec));
    for incompatible in [
        GdnSpec { hk: 8, ..spec },
        GdnSpec { dk: 64, ..spec },
        GdnSpec { dv: 64, ..spec },
        GdnSpec { hv: 48, ..spec },
        GdnSpec {
            gate_mode: GdnGateMode::PerChannel {
                lower_bound: Some(-5.0),
            },
            ..spec
        },
    ] {
        assert!(!fused_step_geometry(&incompatible));
    }
    let qwen = GdnSpec::q38();
    for (rows, want_chunks) in [(2048u32, 32u32), (16384, 256)] {
        let (a, h) = cw_p2_grids(rows, qwen.hv);
        assert_eq!(a.grid_dim, (want_chunks, qwen.hv, 1));
        assert_eq!(h.grid_dim, (4, qwen.hv, 1));
        for c in [a, h] {
            assert_eq!(c.block_dim, (P2_THREADS, 1, 1));
            assert_eq!(c.shared_mem_bytes, cw_p2::SMEM_BYTES as u32);
        }
    }
    assert_eq!(
        cw_p2_grids(5, qwen.hv).0.grid_dim,
        cw_p2_grids(64, qwen.hv).0.grid_dim
    );
    Ok(())
}

use super::*;
#[cfg(feature = "cuda")]
use crate::plan::gdn::cw_p2_bytes;

#[cfg(feature = "cuda")]
fn clover_state_transpose(source: &[f32]) -> Vec<f32> {
    (0..32 * 128 * 128)
        .map(|i| source[i / 16384 * 16384 + i % 128 * 128 + i % 16384 / 128])
        .collect()
}

#[cfg(feature = "cuda")]
fn clover_block_fixture(
    device: &crate::backend::gpu::Device,
    archive: &safetensors::SafeTensors<'_>,
    case: &serde_json::Value,
    control: u32,
    carry: Option<&std::collections::BTreeMap<String, Vec<f32>>>,
) -> Result<(std::collections::BTreeMap<String, Vec<f32>>, usize)> {
    use crate::backend::gpu::DevicePtr;
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::ops::common::CommonOpsRef;
    use crate::backend::gpu::ops::common::GatedRmsMode;
    use cudarc::driver::sys;
    let stream = &device.stream;
    let tag = case["tag"].as_str().context("Runner FAIL fixture tag")?;
    let rows = u32::try_from(case["rows"].as_u64().context("Runner FAIL fixture rows")?)?;
    let preview = case["preview"]
        .as_bool()
        .context("Runner FAIL fixture mode")?;
    let f32s = |name: &str| crate::test_support::read_f32(archive, &format!("{tag}.{name}"));
    let bf16s = |name: &str| crate::test_support::bf16_tensor(archive, &format!("{tag}.{name}"));
    let upload = |name: &str| -> Result<_> {
        let buf = stream.clone_htod(&bf16s(name))?;
        Ok(buf)
    };
    let qkv = upload("in_proj_qkv")?;
    let a = upload("in_proj_a")?;
    let b = if preview {
        None
    } else {
        Some(upload("in_proj_b")?)
    };
    let z = upload("in_proj_z")?;
    let w = upload("weight.conv1d.weight")?;
    let mut right_values = bf16s("weight.conv_right_weight");
    if control == 1 {
        right_values.fill(bf16::ZERO);
    }
    let right = stream.clone_htod(&right_values)?;
    let scale = upload("weight.bd_softmax_logit_scale")?;
    let bias = upload("weight.bd_softmax_history_bias")?;
    let mut history_c = bf16s("weight.bd_softmax_history_c");
    if control == 2 {
        history_c.fill(bf16::ZERO);
    }
    let history_c = stream.clone_htod(&history_c)?;
    let a_log = upload("weight.A_log")?;
    let dt = upload("weight.dt_bias")?;
    let norm_weight = upload("weight.norm.weight")?;
    let valid = archive.tensor(&format!("{tag}.valid"))?;
    ensure!(
        valid.dtype() == safetensors::Dtype::I32 && valid.shape() == [1, rows as usize],
        "Runner FAIL valid mask layout"
    );
    let valid_values: Vec<_> = valid
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| i32::from_le_bytes(*v))
        .collect();
    let valid = stream.clone_htod(&valid_values)?;
    let guard = f32::from_bits(0x7fc1_0001);
    let state_values = match carry {
        Some(previous) => previous
            .get("state")
            .context("missing committed state")?
            .clone(),
        None => f32s("state")?,
    };
    let mut initial_state = if control == 3 {
        state_values
    } else {
        clover_state_transpose(&state_values)
    };
    initial_state.extend([guard; 64]);
    let mut initial_history = match carry {
        Some(previous) => previous
            .get("history")
            .context("missing committed history")?
            .clone(),
        None => f32s("history")?,
    };
    initial_history.extend([guard; 64]);
    let mut state = stream.clone_htod(&initial_state)?;
    let mut history = stream.clone_htod(&initial_history)?;
    let words = rows as usize * 4096;
    let canary = bf16::from_bits(0x7fc1);
    let output = stream.clone_htod(&vec![canary; words + 64])?;
    let normalized = stream.clone_htod(&vec![canary; words + 64])?;
    let norm_input = stream.clone_htod(
        &f32s("bf.core")?
            .into_iter()
            .map(bf16::from_f32)
            .collect::<Vec<_>>(),
    )?;
    let norm_isolated = stream.clone_htod(&vec![canary; words + 64])?;
    let root = serde_json::from_str(include_str!("../../../../../tests/data/clover_config.json"))?;
    let model =
        crate::model_spec::ModelSpec::clover(&root, &serde_json::json!({"eos_token_id": 248044}))?;
    let spec = GdnSpec::from_model(&model)?;
    let workspace = GdnWorkspace::new(&spec, rows, false)?;
    let scratch = stream.clone_htod(&vec![0xa5u8; workspace.bytes as usize + 256])?;
    let scalar = |value| view(value, stream, 0, [32], [1]);
    let mode = if preview {
        GdnBlockMode::Preview {
            state: view(&state, stream, 0, [32, 128, 128], [16384, 128, 1])?,
            history: view(&history, stream, 0, [8192, 3], [3, 1])?,
            right: view(&right, stream, 0, [8192, 3], [3, 1])?,
            softmax: [scalar(&scale)?, scalar(&bias)?, scalar(&history_c)?],
        }
    } else {
        GdnBlockMode::Commit {
            state: TensorMut(view(&state, stream, 0, [32, 128, 128], [16384, 128, 1])?),
            history: TensorMut(view(&history, stream, 0, [8192, 3], [3, 1])?),
            b: view(
                b.as_ref().context("missing commit beta")?,
                stream,
                0,
                [rows, 32],
                [32, 1],
            )?,
        }
    };
    let plan = GdnBlockPlan::prepare(
        &device.ctx,
        spec,
        GdnBlockBindings {
            qkv: view(&qkv, stream, 0, [rows, 8192], [8192, 1])?,
            a: view(&a, stream, 0, [rows, 32], [32, 1])?,
            conv_weight: view(&w, stream, 0, [8192, 4], [4, 1])?,
            decay: [scalar(&a_log)?, scalar(&dt)?],
            valid: view(&valid, stream, 0, [rows], [1])?,
            output: TensorMut(view(&output, stream, 0, [rows, 32, 128], [4096, 128, 1])?),
        },
        mode,
        Scratch {
            ptr: scratch.device_ptr(stream).0,
            bytes: workspace.bytes,
        },
    )?;
    if control == 0 && rows == 32 {
        use sys::CUfunction_attribute as F;
        for (index, (kernel, config)) in plan.kernels.iter().zip(&plan.configs).enumerate() {
            println!(
                "GDN_BLOCK_RESOURCE tag={tag} stage={index} registers={} local_bytes={} static_shared={} dynamic_shared={} resident_blocks={}",
                kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
                kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
                kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
                config.shared_mem_bytes,
                kernel.occupancy_max_active_blocks_per_multiprocessor(
                    config.block_dim.0,
                    config.shared_mem_bytes as usize,
                    None
                )?
            );
        }
    }
    let metadata = stream.clone_htod(&[0i32, rows as i32, rows as i32, 128, 1, 0, 0, 0])?;
    let domain = RowDomain {
        meta: SeqRef {
            ptr: metadata.device_ptr(stream).0,
        },
        row_base: 0,
        row_capacity: rows,
    };
    let common = CommonOpsRef::new(&device.ctx)?;
    let norm_pairs = [(&output, &normalized), (&norm_input, &norm_isolated)]
        .into_iter()
        .map(|(input, destination)| -> Result<_> {
            Ok((
                view(input, stream, 0, [rows, 32, 128], [4096, 128, 1])?,
                view(destination, stream, 0, [rows, 32, 128], [4096, 128, 1])?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let norm_weight = view(&norm_weight, stream, 0, [128], [1])?;
    let norm_gate = view(&z, stream, 0, [rows, 32, 128], [4096, 128, 1])?;
    let execute = || -> Result<()> {
        plan.run(stream)?;
        for &(input, destination) in &norm_pairs {
            common.norm.rms_gated(
                stream,
                domain,
                GatedRmsInput {
                    x: input,
                    weight: norm_weight,
                    gate: norm_gate,
                    mode: if control == 4 {
                        GatedRmsMode::SiluBf16
                    } else {
                        GatedRmsMode::SiluF32
                    },
                },
                &mut TensorMut(destination),
                1e-6,
            )?;
        }
        Ok(())
    };
    let mut result = std::collections::BTreeMap::new();
    let mut structural_defects = 0;
    for graph in [false, true] {
        stream.memcpy_htod(&initial_state, &mut state)?;
        stream.memcpy_htod(&initial_history, &mut history)?;
        if graph {
            crate::backend::gpu::testing::capture(stream, execute)?.launch()?;
        } else {
            execute()?;
        }
        stream
            .synchronize()
            .context("Runner FAIL GDN block launch")?;
        let got_output = stream.clone_dtoh(&output)?;
        let got_norm = stream.clone_dtoh(&normalized)?;
        let got_isolated = stream.clone_dtoh(&norm_isolated)?;
        let isolated_guard = got_isolated[words..]
            .iter()
            .all(|v| v.to_bits() == canary.to_bits());
        let got_state = stream.clone_dtoh(&state)?;
        let got_history = stream.clone_dtoh(&history)?;
        let got_scratch = stream.clone_dtoh(&scratch)?;
        let guards = isolated_guard
            && got_output[words..]
                .iter()
                .chain(&got_norm[words..])
                .all(|v| v.to_bits() == canary.to_bits())
            && got_state[32 * 16384..]
                .iter()
                .chain(&got_history[8192 * 3..])
                .all(|v| v.to_bits() == guard.to_bits())
            && got_scratch[workspace.bytes as usize..]
                .iter()
                .all(|v| *v == 0xa5);
        structural_defects += usize::from(!guards);
        if preview {
            let immutable = got_state
                .iter()
                .zip(&initial_state)
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && got_history
                    .iter()
                    .zip(&initial_history)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            structural_defects += usize::from(!immutable);
            println!("CLOVER_GDN_CACHE tag={tag} graph={graph} immutable={immutable}");
        }
        let conv_start = workspace.conv_out.offset as usize;
        let conv_bytes = &got_scratch[conv_start..conv_start + rows as usize * 8192 * 2];
        for (name, values) in [
            (
                "conv",
                conv_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|v| bf16::from_bits(u16::from_le_bytes(*v)).to_f32())
                    .collect(),
            ),
            (
                "core",
                got_output[..words].iter().map(|v| v.to_f32()).collect(),
            ),
            (
                "norm",
                got_norm[..words].iter().map(|v| v.to_f32()).collect(),
            ),
            ("state", clover_state_transpose(&got_state[..32 * 16384])),
            (
                "norm_isolated",
                got_isolated[..words].iter().map(|v| v.to_f32()).collect(),
            ),
            ("history", got_history[..8192 * 3].to_vec()),
        ] {
            let values: Vec<f32> = values;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "Runner FAIL nonfinite {tag} {name}"
            );
            if graph {
                let eager: &Vec<f32> = result.get(name).context("missing eager result")?;
                let identical = values
                    .iter()
                    .zip(eager)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                structural_defects += usize::from(!identical);
                println!("CLOVER_GDN_GRAPH tag={tag} metric={name} identical={identical}");
            } else {
                result.insert(name.to_owned(), values);
            }
        }
    }
    if control == 5 {
        ensure!(
            !preview && valid_values.iter().all(|v| *v == 1),
            "rounding control requires all-valid commit"
        );
        stream.memcpy_htod(&initial_history, &mut history)?;
        let old = cubin::module(&device.ctx, "gdn/gdn_conv_h32")?.load_function("gdn_conv")?;
        unsafe {
            stream
                .launch_builder(&old)
                .arg(&qkv.device_ptr(stream).0)
                .arg(&w.device_ptr(stream).0)
                .arg(&history.device_ptr(stream).0)
                .arg(&(scratch.device_ptr(stream).0 + workspace.conv_out.offset))
                .arg(&metadata.device_ptr(stream).0)
                .arg(&8192i32)
                .launch(LaunchConfig {
                    grid_dim: (32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let bytes = stream.clone_dtoh(&scratch)?;
        let start = workspace.conv_out.offset as usize;
        result.insert(
            "conv".into(),
            bytes[start..start + rows as usize * 8192 * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| bf16::from_bits(u16::from_le_bytes(*v)).to_f32())
                .collect(),
        );
    }
    println!("CLOVER_GDN_STRUCTURE tag={tag} control={control} defects={structural_defects}");
    Ok((result, structural_defects))
}

#[cfg(feature = "cuda")]
fn clover_rounding_outside(values: &[f32], reference: &[f32]) -> Result<usize> {
    let candidate: Vec<_> = values.iter().copied().map(bf16::from_f32).collect();
    let wanted: Vec<_> = reference.iter().copied().map(bf16::from_f32).collect();
    let (max_ulp, _, _) =
        crate::numerics::verify::bf16_ulp_max("clover.gdn.rounding", &candidate, &wanted, None)?;
    Ok(usize::from(max_ulp > 1))
}

#[cfg(feature = "cuda")]
fn clover_score(
    values: &[f32],
    reference: &[f32],
    bound: &serde_json::Value,
) -> Result<(bool, f64, f64)> {
    let (max_abs, _) = crate::numerics::verify::max_abs_rmse("clover.gdn", values, reference)?;
    let mut squared = 0.0;
    let mut norm = 0.0;
    for (&value, &reference) in values.iter().zip(reference) {
        let delta = f64::from(value) - f64::from(reference);
        squared += delta * delta;
        norm += f64::from(reference).powi(2);
    }
    let relative_l2 = squared.sqrt() / norm.sqrt().max(1e-30);
    let passed = max_abs
        <= bound["max_abs"]
            .as_f64()
            .context("missing frozen max_abs")?
        && relative_l2
            <= bound["relative_l2"]
                .as_f64()
                .context("missing frozen relative_l2")?;
    Ok((passed, max_abs, relative_l2))
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "GPU window; FF_CLOVER_REFERENCE must name a create-exclusive frozen reference"]
fn clover_gdn_real_weight_preview_commit_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let root = std::path::PathBuf::from(
        std::env::var_os("FF_CLOVER_REFERENCE").context("FF_CLOVER_REFERENCE missing")?,
    );
    let table: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("thresholds.json"))?)?;
    ensure!(
        table["revision"] == "4b0402b65e523d0183a14c431955438714cb16ff"
            && table["schema_keys"] == 813,
        "Runner FAIL reference revision/schema"
    );
    let bytes = std::fs::read(root.join("gdn.safetensors"))?;
    let archive = safetensors::SafeTensors::deserialize(&bytes)?;
    let cases = table["cases"]
        .as_array()
        .context("Runner FAIL reference cases")?;
    ensure!(cases.len() == 16, "Runner FAIL reference case count");
    let device = crate::backend::gpu::Device::new(0)?;
    let mut defects = 0;
    let mut continuation = None;
    for case in cases {
        let tag = case["tag"].as_str().context("missing case tag")?;
        let carry = if tag == "case7.commit" {
            Some(
                continuation
                    .as_ref()
                    .context("missing first committed block")?,
            )
        } else {
            None
        };
        let (result, structural) = clover_block_fixture(&device, &archive, case, 0, carry)?;
        defects += structural;
        if tag == "case5.commit" {
            continuation = Some(result.clone());
        }
        for (name, values) in result {
            if name == "conv" || name == "norm_isolated" {
                let reference_name = if name == "norm_isolated" {
                    "norm"
                } else {
                    "conv"
                };
                let reference =
                    crate::test_support::read_f32(&archive, &format!("{tag}.bf.{reference_name}"))?;
                let outside = clover_rounding_outside(&values, &reference)?;
                defects += usize::from(outside != 0);
                println!(
                    "CLOVER_GDN_ROUNDING {} tag={tag} metric={name} outside_one_bf16_ulp={outside}",
                    if outside == 0 { "PASS" } else { "DEFECT" }
                );
                if name == "norm_isolated" {
                    continue;
                }
            }
            let reference = crate::test_support::read_f32(&archive, &format!("{tag}.fp.{name}"))?;
            let (passed, max_abs, relative_l2) =
                clover_score(&values, &reference, &case["bounds"][&name])?;
            defects += usize::from(!passed);
            println!(
                "CLOVER_GDN {} tag={tag} metric={name} max_abs={max_abs:.9e} relative_l2={relative_l2:.9e} bound={}",
                if passed { "PASS" } else { "DEFECT" },
                case["bounds"][&name]
            );
        }
    }
    let mut detected = 0;
    for (tag, control, metric) in [
        ("case0.preview", 1, "core"),
        ("case4.preview", 2, "core"),
        ("case4.preview", 3, "core"),
        ("case5.commit", 4, "norm_isolated"),
        ("case5.commit", 5, "conv"),
    ] {
        let case = cases
            .iter()
            .find(|case| case["tag"] == tag)
            .context("missing control case")?;
        let (result, structural) = clover_block_fixture(&device, &archive, case, control, None)?;
        defects += structural;
        if control >= 4 {
            let reference_name = if control == 4 { "norm" } else { "conv" };
            let reference =
                crate::test_support::read_f32(&archive, &format!("{tag}.bf.{reference_name}"))?;
            let outside = clover_rounding_outside(&result[metric], &reference)?;
            detected += usize::from(outside > 0);
            println!(
                "CLOVER_GDN_CONTROL tag={tag} control={control} metric={metric} detected={} outside_one_bf16_ulp={outside}",
                outside > 0
            );
            continue;
        }
        let reference = crate::test_support::read_f32(&archive, &format!("{tag}.fp.{metric}"))?;
        let (passed, max_abs, relative_l2) =
            clover_score(&result[metric], &reference, &case["bounds"][metric])?;
        detected += usize::from(!passed);
        println!(
            "CLOVER_GDN_CONTROL tag={tag} control={control} metric={metric} detected={} max_abs={max_abs:.9e} relative_l2={relative_l2:.9e}",
            !passed
        );
    }
    println!(
        "CLOVER_GDN {} cases={} graph_eager=true guards=true controls={detected}/5 defects={defects}",
        if defects == 0 && detected == 5 {
            "PASS"
        } else {
            "DEFECT"
        },
        cases.len()
    );
    ensure!(
        defects == 0 && detected == 5,
        "Clover GDN defects={defects} controls={detected}/5"
    );
    Ok(())
}

mod geometry;

mod gates;

mod verify;
use geometry::*;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn gdn_ops_store_fault_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    if !device.info.arch.fp16_stored_half() {
        return Ok(());
    }
    device.finish_upload()?;
    let stream = &device.stream;
    let word = |v: f32| bf16::from_bits(half::f16::from_f32(v).to_bits());
    let spec = GdnSpec {
        hv: 32,
        ..GdnSpec::q38()
    };
    let cd = spec.conv_dim()? as usize;
    let run_case = |rows: u32, cw_p2: bool, qkv0: bf16, conv0: bf16, graph: bool| -> Result<()> {
        let mut buffers = GeometryBuffers::new(stream, spec, rows, rows)?;
        let mut raw = vec![word(0.0); rows as usize * cd];
        raw[0] = qkv0;
        let mut conv = vec![word(0.0); cd * 4];
        conv[3] = conv0;
        buffers.qkv = stream.clone_htod(&raw)?;
        buffers.conv = stream.clone_htod(&conv)?;
        buffers.history = stream.alloc_zeros(cd * 3)?;
        buffers.state = stream.alloc_zeros(spec.hv as usize * 128 * 128)?;
        buffers.a = stream.clone_htod(&vec![word(1.0); buffers.a.len()])?;
        buffers.b = stream.clone_htod(&vec![word(-1.0); buffers.b.len()])?;
        if let GeometryDecay::Bf16(a, b) = &mut buffers.decay {
            *a = stream.clone_htod(&vec![bf16::from_f32(-0.25); a.len()])?;
            *b = stream.clone_htod(&vec![bf16::from_f32(0.125); b.len()])?;
        }
        let plan = GdnOps::prepare_modules(
            &device.ctx,
            &spec,
            rows,
            buffers.bindings(stream, spec, rows, 0)?,
            cw_p2,
            true,
            |name| cubin::module(&device.ctx, name),
        )?;
        let ws_buf = stream.alloc_zeros::<u8>(plan.ws.bytes as usize)?;
        let scratch = Scratch {
            ptr: ws_buf.device_ptr(stream).0,
            bytes: plan.ws.bytes,
        };
        let metadata = geometry_meta(stream, 0, rows)?;
        let meta = SeqRef {
            ptr: metadata.device_ptr(stream).0,
        };
        let norm = stream.clone_htod(&[bf16::ONE; 128])?;
        let z = stream.clone_htod(&vec![word(1.); rows as usize * spec.hv as usize * 128])?;
        let gated = GatedRmsInput {
            x: plan.bindings.core_out.0,
            weight: geometry_view(&norm, stream, [128], [1], 0)?,
            gate: geometry_view(
                &z,
                stream,
                [rows, spec.hv, 128],
                [u64::from(spec.hv) * 128, 128, 1],
                0,
            )?,
            mode: crate::backend::gpu::ops::common::GatedRmsMode::SiluBf16,
        };
        let phase = if rows == 1 {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        if graph {
            stream.synchronize()?;
            crate::backend::gpu::testing::capture(stream, || {
                GdnOps::run_step(
                    &plan,
                    stream,
                    meta,
                    phase,
                    scratch,
                    false,
                    GdnStepFusions {
                        gated: Some(&gated),
                        gate_projection: None,
                    },
                )?;
                Ok(())
            })?
            .launch()?;
        } else {
            GdnOps::run_step(
                &plan,
                stream,
                meta,
                phase,
                scratch,
                false,
                GdnStepFusions {
                    gated: Some(&gated),
                    gate_projection: None,
                },
            )?;
        }
        Ok(())
    };
    for (rows, cw_p2) in [(1u32, false), (2, false), (2, true)] {
        run_case(rows, cw_p2, word(65504.0), bf16::from_f32(1.0), false)?;
        run_case(rows, cw_p2, word(65504.0), bf16::from_f32(1.0), true)?;
        for (label, qkv0, conv0) in [
            ("pos_overflow", word(65504.0), bf16::from_f32(2.0)),
            ("neg_overflow", word(-65504.0), bf16::from_f32(2.0)),
            ("nan", bf16::from_bits(0x7e00), bf16::from_f32(1.0)),
            ("pos_inf", bf16::from_bits(0x7c00), bf16::from_f32(1.0)),
        ] {
            for graph in [false, true] {
                let err = run_case(rows, cw_p2, qkv0, conv0, graph)
                    .expect_err("GDN ops overflow/nonfinite escaped");
                let msg = format!("{err:#}");
                ensure!(
                    msg.contains("FP16 output is non-finite or above 65504"),
                    "unexpected GDN ops fault rows={rows} p2={cw_p2} {label} graph={graph}: {msg}"
                );
                run_case(rows, cw_p2, word(65504.0), bf16::from_f32(1.0), graph)?;
            }
        }
    }
    Ok(())
}
