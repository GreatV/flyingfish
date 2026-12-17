use super::*;

#[test]
#[ignore = "exclusive CUDA; bounded P2 against the original whole-span core"]
#[cfg(feature = "cuda")]
fn gdn_p2_groups_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    ensure!(
        GdnPolicy::for_device(&device.info).cw_p2_for_step(4096),
        "Runner FAIL P2 resource qualification"
    );
    let mut defects = 0;
    let mut cells = 0;
    for config in [
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )),
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/q38-config.json"
        )),
    ] {
        let root: serde_json::Value = serde_json::from_str(config)?;
        let model = if root["model_type"] == "minicpmv4_7" {
            crate::model_spec::ModelSpec::minicpm(
                &root,
                &serde_json::json!({"eos_token_id":[248044,248046]}),
            )?
        } else {
            crate::model_spec::ModelSpec::qwen(&root, &serde_json::Value::Null)?
        };
        let spec = GdnSpec::from_model(&model)?;
        let boundary = GdnWorkspace::new(&spec, 4096, true)?.p2_group_rows;
        let cases = [(5, 5), (65, 65), (4096, boundary - 1), (4096, 4096)];
        for (rows, valid) in cases {
            let whole = geometry_run(&device, spec, rows, valid, GeometryCore::P2Whole, false)?;
            let next = geometry_follow(&device, spec, 23 + valid, &whole)?;
            for graph in [false, true] {
                let bounded =
                    geometry_run(&device, spec, rows, valid, GeometryCore::Selected, graph)?;
                let out_mismatches = bounded
                    .out
                    .iter()
                    .zip(&whole.out)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let state_mismatches = bounded
                    .state
                    .iter()
                    .zip(&whole.state)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let history_mismatches = bounded
                    .history
                    .iter()
                    .zip(&whole.history)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let follow = geometry_follow(&device, spec, 23 + valid, &bounded)?;
                ensure!(
                    follow.len() == next.len(),
                    "Runner FAIL following decode extent"
                );
                let follow_mismatches = follow.iter().zip(&next).filter(|(a, b)| a != b).count();
                let passed =
                    out_mismatches + state_mismatches + history_mismatches + follow_mismatches == 0;
                defects += usize::from(!passed);
                cells += 1;
                println!(
                    "{} GDN_P2_GROUP_CELL hv={} input=[{rows},{}] state=[{},128,128] valid={valid} graph={graph} native_group_rows={boundary} output_bits={out_mismatches} state_bits={state_mismatches} history_bits={history_mismatches} following_decode_bits={follow_mismatches} tails=unchanged",
                    if passed { "PASS" } else { "DEFECT" },
                    spec.hv,
                    spec.conv_dim()?,
                    spec.hv
                );
            }
        }
    }
    println!(
        "{} GDN_P2_GROUPS cells={cells} defects={defects} output_state_history_bits=exact following_decode=true graph_eager=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "DEFECT bounded P2 cells={defects}");
    Ok(())
}

fn fused_step_identity(device: &crate::backend::gpu::Device, spec: GdnSpec) -> Result<()> {
    use crate::backend::gpu::ops::common::CommonOpsRef;
    let stream = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut defects = 0;
    let mut cells = 0;
    let mut previous = Vec::<f32>::new();
    for (rows, valid) in [(1, 1), (4, 4), (15, 15), (16, 16), (16, 5)] {
        for gated in [false, true] {
            let mut expected: Option<(Vec<u16>, Vec<u32>)> = None;
            for (fused, graph) in [(false, false), (true, false), (true, true)] {
                let buffers = GeometryBuffers::new(stream, spec, rows, valid)?;
                let weight_f32 = |i| 0.5 + (i % 113) as f32 / 128.0;
                let norm = stream.clone_htod(
                    &(0..128)
                        .map(|i| bf16::from_f32(weight_f32(i)))
                        .collect::<Vec<_>>(),
                )?;
                let norm_common = buffers
                    .fp16
                    .then(|| {
                        stream.clone_htod(
                            &(0..128)
                                .map(|i| storage_word(true, weight_f32(i)))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .transpose()?;
                let z = stream.clone_htod(
                    &(0..rows * spec.hv * 128)
                        .map(|i| storage_word(buffers.fp16, ((i * 17 % 263) as f32 - 131.0) / 64.0))
                        .collect::<Vec<_>>(),
                )?;
                let plan = GdnOps::prepare(
                    &device.ctx,
                    &spec,
                    rows,
                    buffers.bindings(stream, spec, rows, 0)?,
                    false,
                )?;
                let metadata = geometry_meta(stream, 23, valid)?;
                let meta = SeqRef {
                    ptr: metadata.device_ptr(stream).0,
                };
                let workspace = stream.alloc_zeros::<u8>(plan.ws.bytes as usize)?;
                let scratch = || Scratch {
                    ptr: workspace.device_ptr(stream).0,
                    bytes: plan.ws.bytes,
                };
                let input = |common_norm: bool| -> Result<GatedRmsInput> {
                    let weight = if common_norm {
                        norm_common.as_ref().unwrap_or(&norm)
                    } else {
                        &norm
                    };
                    Ok(GatedRmsInput {
                        mode: crate::backend::gpu::ops::common::GatedRmsMode::SiluBf16,
                        x: plan.bindings.core_out.read(),
                        weight: geometry_view(weight, stream, [128], [1], 0)?,
                        gate: geometry_view(
                            &z,
                            stream,
                            [rows, spec.hv, 128],
                            [u64::from(spec.hv * 128), 128, 1],
                            0,
                        )?,
                    })
                };
                device.finish_upload()?;
                let execute = || -> Result<()> {
                    let phase = if rows == 1 {
                        ExecutionPhase::Decode
                    } else {
                        ExecutionPhase::Prefill
                    };
                    if fused {
                        let norm_input = input(false)?;
                        ensure!(
                            GdnOps::run_step(
                                &plan,
                                stream,
                                meta,
                                phase,
                                scratch(),
                                rows != 1,
                                GdnStepFusions {
                                    gated: gated.then_some(&norm_input),
                                    gate_projection: None,
                                },
                            )? == gated,
                            "fused norm dispatch missing"
                        );
                    } else {
                        GdnOps::run_core(
                            &plan,
                            stream,
                            meta,
                            phase,
                            scratch(),
                            rows != 1,
                            &GdnStepFusions::default(),
                        )?;
                        if gated {
                            common.norm.rms_gated(
                                stream,
                                RowDomain {
                                    meta,
                                    row_base: 0,
                                    row_capacity: rows,
                                },
                                input(true)?,
                                &mut TensorMut(plan.bindings.core_out.read()),
                                spec.rms_eps,
                            )?;
                        }
                    }
                    Ok(())
                };
                if graph {
                    crate::backend::gpu::testing::capture(stream, execute)?.launch()?;
                } else {
                    execute()?;
                }
                stream.synchronize()?;
                let raw = stream.clone_dtoh(&buffers.out)?;
                ensure!(
                    raw[..(valid * spec.hv * 128) as usize]
                        .iter()
                        .all(|v| v.is_finite()),
                    "nonfinite fused GDN output"
                );
                let output = raw.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let state = stream.clone_dtoh(&buffers.state)?;
                let history = stream.clone_dtoh(&buffers.history)?;
                ensure!(
                    state.iter().chain(&history).all(|v| v.is_finite()),
                    "nonfinite fused GDN state/history"
                );
                let bits = state
                    .iter()
                    .chain(&history)
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>();
                if let Some((ref out, ref persistent)) = expected {
                    let mismatches = output.iter().zip(out).filter(|(a, b)| a != b).count()
                        + bits.iter().zip(persistent).filter(|(a, b)| a != b).count();
                    defects += usize::from(mismatches != 0);
                    cells += 1;
                    println!(
                        "{} GDN_FUSED_IDENTITY rows={rows} valid={valid} gated={gated} graph={graph} output_state_history_bit_mismatches={mismatches}",
                        if mismatches == 0 { "PASS" } else { "DEFECT" }
                    );
                } else {
                    expected = Some((output, bits));
                    if !gated && valid == rows {
                        if rows == 16 {
                            let mismatches = state
                                .iter()
                                .zip(&previous)
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count();
                            ensure!(mismatches > 0, "wrong accepted-row control escaped");
                            println!(
                                "PASS GDN_FUSED_CONTROL accepted_rows=15 expected=16 state_bit_mismatches={mismatches}"
                            );
                        }
                        previous = state;
                    }
                }
            }
        }
    }
    println!(
        "GDN_FUSED_SUMMARY cells={cells} defects={defects} byte_identity=true control=wrong_accepted_row"
    );
    ensure!(
        defects == 0,
        "DEFECT fused GDN byte identity cases={defects}"
    );
    Ok(())
}

/// The fused GDN step against the unfused one on MiniCPM's spec: the fused kernel serves 32
/// value heads.
#[test]
#[ignore = "requires an exclusive GPU window"]
fn gdn_fused_identity_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/minicpm-config.json"
    )))?;
    let minicpm = crate::model_spec::ModelSpec::minicpm(
        &root,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    fused_step_identity(&device, GdnSpec::from_model(&minicpm)?)
}

#[test]
#[ignore = "requires an exclusive CUDA window"]
#[cfg(feature = "cuda")]
fn mixer_smoke_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/minicpm-config.json"
    )))?;
    let model = crate::model_spec::ModelSpec::minicpm(
        &root,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let qwen_root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/q38-config.json"
    )))?;
    let qwen = crate::model_spec::ModelSpec::qwen(&qwen_root, &serde_json::Value::Null)?;
    let mut defects = 0;
    for spec in [GdnSpec::from_model(&model)?, GdnSpec::from_model(&qwen)?] {
        defects += invariant_gdn(&device, spec)?;
        for (rows, valid) in [(1, 1), (4, 4), (5, 5), (64, 37), (64, 64)] {
            for graph in [false, true] {
                let reference_core = if rows > crate::plan::gdn::MIN_VERIFY_ROWS {
                    GeometryCore::P1(4)
                } else {
                    GeometryCore::Chunked
                };
                let expected_phase = if rows > crate::plan::gdn::MIN_VERIFY_ROWS {
                    "chunkwise_p2"
                } else {
                    "chunked"
                };
                let reference = geometry_run(&device, spec, rows, valid, reference_core, false)?;
                take_phase_log();
                let candidate =
                    geometry_run(&device, spec, rows, valid, GeometryCore::Selected, graph)?;
                let phases = take_phase_log();
                let mismatches = geometry_mismatches(&candidate, &reference);
                let passed = mismatches == 0
                    && phases == [expected_phase]
                    && candidate.norm_ratio <= 1.0
                    && reference.norm_ratio <= 1.0;
                defects += usize::from(!passed);
                println!(
                    "{} GDN_SELECTED hv={} rows={rows} valid={valid} graph={graph} phase={phases:?} expected={expected_phase} mismatches={mismatches}",
                    if passed { "PASS" } else { "DEFECT" },
                    spec.hv
                );
            }
        }
    }
    let spec = GdnSpec::from_model(&model)?;
    let policy = GdnPolicy::for_model(&device.info, model.architecture);
    let (rows, valid) = (223, 223);
    let reference = geometry_run(&device, spec, rows, valid, GeometryCore::Chunked, false)?;
    let control = geometry_run(&device, spec, rows, valid, GeometryCore::P2, false)?;
    ensure!(
        geometry_mismatches(&reference, &control) > 0,
        "Runner FAIL GDN precision control did not discriminate"
    );
    let next = geometry_follow(&device, spec, 23 + valid, &reference)?;
    let core = if policy.cw_p2_for_step(rows) {
        GeometryCore::P2
    } else {
        GeometryCore::Chunked
    };
    for graph in [false, true] {
        take_phase_log();
        let candidate = geometry_run(&device, spec, rows, valid, core, graph)?;
        let phases = take_phase_log();
        let mismatches = geometry_mismatches(&candidate, &reference);
        let follows = geometry_follow(&device, spec, 23 + valid, &candidate)? == next;
        let passed = mismatches == 0 && follows && phases == ["chunked"];
        defects += usize::from(!passed);
        println!(
            "{} GDN_FP32 rows={rows} graph={graph} phase={phases:?} mismatches={mismatches} following_decode={follows}",
            if passed { "PASS" } else { "DEFECT" }
        );
    }
    let stream = &device.stream;
    let qwen_spec = GdnSpec::from_model(&qwen)?;
    let mut buffers = GeometryBuffers::new(stream, qwen_spec, 5, 5)?;
    let full = GdnOps::prepare(
        &device.ctx,
        &qwen_spec,
        5,
        buffers.bindings(stream, qwen_spec, 5, 0)?,
        true,
    )?;
    let ordinary = full.for_rows(5, None)?;
    ensure!(
        ordinary.cw_p2 && ordinary.ws.p2.bytes > 0,
        "M5 negative control did not carry P2"
    );
    let snap = full.for_rows(5, Some(buffers.bind_snapshots(stream, qwen_spec)?))?;
    ensure!(
        !snap.cw_p2 && snap.ws.p2.bytes == 0 && full.cw_p2 && full.ws.p2.bytes > 0,
        "snapshot-bound M5 plan mutated or retained chunkwise dispatch"
    );
    let meta = geometry_meta(stream, 17, 5)?;
    for (plan, want) in [(&snap, "chunked"), (&ordinary, "chunkwise_p2")] {
        let scratch = stream.alloc_zeros::<u8>(plan.ws.bytes as usize)?;
        take_phase_log();
        GdnOps::run(
            plan,
            stream,
            SeqRef {
                ptr: meta.device_ptr(stream).0,
            },
            ExecutionPhase::Prefill,
            Scratch {
                ptr: scratch.device_ptr(stream).0,
                bytes: plan.ws.bytes,
            },
        )?;
        stream.synchronize()?;
        ensure!(take_phase_log() == [want], "M5 plan route mismatch");
    }
    println!(
        "MIXER_SMOKE geometries=2 prefix=23 selected_rows=1,4,5,(64,37),64 graph_modes=2 defects={defects}"
    );
    ensure!(defects == 0, "mixer SMOKE DEFECT cases={defects}");
    Ok(())
}

fn per_channel_norm_gate(device: &crate::backend::gpu::Device) -> Result<usize> {
    use crate::backend::gpu::ops::common::CommonOpsRef;
    use crate::backend::gpu::ops::common::GatedRmsMode;
    let stream = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut defects = 0;
    for (rows, valid) in [(1u32, 1u32), (65, 63)] {
        let values: Vec<_> = (0..rows as usize * 8192)
            .map(|i| storage_word(fp16, ((i * 19 + 3) % 251) as f32 / 128.0 - 1.0))
            .collect();
        let gates: Vec<_> = (0..values.len())
            .map(|i| storage_word(fp16, ((i * 13 + 5) % 257) as f32 / 64.0 - 2.0))
            .collect();
        let weights: Vec<_> = (0..128)
            .map(|i| storage_word(fp16, ((i * 7 + 11) % 131) as f32 / 128.0 + 0.5))
            .collect();
        let x = stream.clone_htod(&values)?;
        let z = stream.clone_htod(&gates)?;
        let w = stream.clone_htod(&weights)?;
        let y = stream.clone_htod(&vec![bf16::from_bits(0x7fc1); values.len()])?;
        let metadata = geometry_meta(stream, 0, valid)?;
        let shape = [rows, 64, 128];
        let stride = [8192, 128, 1];
        let mut output = TensorMut(geometry_view(&y, stream, shape, stride, 0)?);
        let mut execute = || {
            common.norm.rms_gated(
                stream,
                RowDomain {
                    meta: SeqRef {
                        ptr: metadata.device_ptr(stream).0,
                    },
                    row_base: 0,
                    row_capacity: rows,
                },
                GatedRmsInput {
                    x: geometry_view(&x, stream, shape, stride, 0)?,
                    gate: geometry_view(&z, stream, shape, stride, 0)?,
                    weight: geometry_view(&w, stream, [128], [1], 0)?,
                    mode: GatedRmsMode::SigmoidF32,
                },
                &mut output,
                1e-5,
            )
        };
        device.finish_upload()?;
        for graph in [false, true] {
            if graph {
                crate::backend::gpu::testing::capture(stream, &mut execute)?.launch()?;
            } else {
                execute()?;
            }
            let actual = stream.clone_dtoh(&y)?;
            let mut worst = 0f64;
            let mut wrong = 0f64;
            for slice in 0..valid as usize * 64 {
                let start = slice * 128;
                let square_sum: f64 = values[start..start + 128]
                    .iter()
                    .map(|&v| f64::from(storage_value(fp16, v)).powi(2))
                    .sum();
                let inverse = (square_sum / 128.0 + 1e-5).sqrt().recip();
                for (d, &weight) in weights.iter().enumerate() {
                    let index = start + d;
                    let gate = f64::from(storage_value(fp16, gates[index]));
                    let expected = f64::from(storage_value(fp16, values[index]))
                        * inverse
                        * f64::from(storage_value(fp16, weight))
                        / (1.0 + (-gate).exp());
                    let value = f64::from(storage_value(fp16, actual[index]));
                    ensure!(value.is_finite(), "Runner FAIL nonfinite native gated norm");
                    worst = worst.max((value - expected).abs() / (1e-4 + expected.abs()));
                    wrong = wrong.max((value - expected * gate).abs() / (1e-4 + expected.abs()));
                }
            }
            let padding = actual[valid as usize * 8192..]
                .iter()
                .all(|v| v.to_bits() == 0x7fc1);
            let passed =
                worst <= PER_CHANNEL_ORACLE_LIMIT && wrong > PER_CHANNEL_ORACLE_LIMIT && padding;
            defects += usize::from(!passed);
            println!(
                "{} KDA_SIGMOID_NORM shape=[{rows},64,128] valid={valid} graph={graph} scaled={worst} wrong_silu_scaled={wrong} padding={padding} limit={PER_CHANNEL_ORACLE_LIMIT}",
                if passed { "PASS" } else { "DEFECT" }
            );
        }
    }
    Ok(defects)
}

#[test]
#[ignore = "exclusive GPU; per-channel gate oracle and negative control"]
fn gdn_per_channel_gates_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let spec = GdnSpec {
        hk: 64,
        hv: 64,
        rms_eps: 1e-5,
        gate_mode: crate::plan::op_contract::GdnGateMode::PerChannel {
            lower_bound: Some(-5.0),
        },
        ..GdnSpec::q38()
    };
    let rows = 65;
    let valid = 63;
    let hv = spec.hv as usize;
    let stream = &device.stream;
    let mut buffers = GeometryBuffers::new(stream, spec, rows, valid)?;
    let a = stream.clone_dtoh(&buffers.a)?;
    let b = stream.clone_dtoh(&buffers.b)?;
    let GeometryDecay::F32(a_log, dt) = &buffers.decay else {
        anyhow::bail!("per-channel fixture requires native F32 parameters");
    };
    let a_log = stream.clone_dtoh(a_log)?;
    let dt = stream.clone_dtoh(dt)?;
    let baseline = per_channel_gate_run(&device, spec, rows, valid, &buffers, Some(-5.0))?;
    let mut defects = per_channel_norm_gate(&device)?;
    for lower_bound in [Some(-5.0), None] {
        let actual = if lower_bound.is_some() {
            baseline.clone()
        } else {
            per_channel_gate_run(&device, spec, rows, valid, &buffers, lower_bound)?
        };
        let expected = per_channel_gate_reference(
            PerChannelGateFixture {
                a: &a,
                b: &b,
                fp16: buffers.fp16,
                a_log: &a_log,
                dt: &dt,
            },
            hv,
            rows as usize,
            valid as usize,
            lower_bound,
        );
        let mut worst = 0f64;
        let mut nonfinite = 0;
        for (actual, expected) in actual.0.iter().zip(&expected.0) {
            nonfinite += usize::from(!actual.is_finite());
            let expected = f64::from(*expected);
            worst =
                worst.max((f64::from(*actual) - expected).abs() / (2e-5 * (1.0 + expected.abs())));
        }
        let beta_mismatches = actual
            .1
            .iter()
            .zip(&expected.1)
            .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
            .count();
        ensure!(
            nonfinite == 0,
            "Runner FAIL nonfinite per-channel gate output"
        );
        let passed = worst <= 1.0 && beta_mismatches == 0;
        println!(
            "{} GDN_PER_CHANNEL_GATE lower_bound={lower_bound:?} input=[{rows},{hv},128] valid={valid} cumulative_block=64 scaled_error={worst} tolerance=2e-5 beta_bits={beta_mismatches} nonfinite={nonfinite}",
            if passed { "PASS" } else { "DEFECT" }
        );
        defects += usize::from(!passed);
    }
    let mut perturbed = a.clone();
    let index = (17 * hv + 3) * 128 + 91;
    perturbed[index] = storage_word(
        buffers.fp16,
        storage_value(buffers.fp16, perturbed[index]) + 0.25,
    );
    buffers.a = stream.clone_htod(&perturbed)?;
    let control = per_channel_gate_run(&device, spec, rows, valid, &buffers, Some(-5.0))?;
    let mut changed = 0;
    let mut wrong = 0;
    for (index, (before, after)) in baseline.0.iter().zip(&control.0).enumerate() {
        let row = index / (hv * 128);
        let head = index / 128 % hv;
        let channel = index % 128;
        let expected = (17..valid as usize).contains(&row) && head == 3 && channel == 91;
        let differs = before.to_bits() != after.to_bits();
        changed += usize::from(differs);
        wrong += usize::from(differs != expected);
    }
    let beta_mismatches = baseline
        .1
        .iter()
        .zip(&control.1)
        .filter(|(before, after)| before.to_bits() != after.to_bits())
        .count();
    let passed = changed == valid as usize - 17 && wrong == 0 && beta_mismatches == 0;
    println!(
        "{} GDN_PER_CHANNEL_GATE_CONTROL perturb=[17,3,91] changed={changed} expected={} wrong={wrong} beta_bits={beta_mismatches}",
        if passed { "PASS" } else { "DEFECT" },
        valid - 17
    );
    defects += usize::from(!passed);
    println!(
        "{} GDN_PER_CHANNEL_GATES cells=9 defects={defects} lower_bound_and_softplus=true negative_control=true sigmoid_norm=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "per-channel gate defects={defects}");
    Ok(())
}

#[test]
#[ignore = "exclusive GPU; production-shape per-channel GDN oracle"]
fn gdn_per_channel_geometry_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let spec = GdnSpec {
        hk: 64,
        hv: 64,
        rms_eps: 1e-5,
        gate_mode: crate::plan::op_contract::GdnGateMode::PerChannel {
            lower_bound: Some(-5.0),
        },
        ..GdnSpec::q38()
    };
    let mut defects = invariant_gdn(&device, spec)?;
    let mut cells = 0;
    for (core, row_cases) in [
        (GeometryCore::Replay, &[(1, 1), (5, 5)][..]),
        (GeometryCore::ChunkedSnapshot, &[(1, 1), (5, 2)][..]),
        (GeometryCore::RstepSnapshot, &[(1, 1), (5, 2)][..]),
        (GeometryCore::Chunked, &[(5, 5), (65, 63)][..]),
        (
            GeometryCore::P2,
            &[(5, 5), (64, 37), (65, 63), (4096, 4096)][..],
        ),
        (GeometryCore::Selected, &[(5, 5), (65, 63)][..]),
    ] {
        if !core.covered(&device) {
            continue;
        }
        for &(rows, valid) in row_cases {
            for graph in [false, true] {
                take_phase_log();
                let candidate = geometry_run(&device, spec, rows, valid, core, graph)?;
                let phases = take_phase_log();
                let expected = if GdnPolicy::for_device(&device.info).cw_p2_for_step(rows) {
                    "chunkwise_p2"
                } else {
                    "chunked"
                };
                let phase_ok = !matches!(core, GeometryCore::Selected) || phases == [expected];
                let passed = candidate.norm_ratio <= 1.0
                    && candidate.oracle_out <= PER_CHANNEL_ORACLE_LIMIT
                    && candidate.oracle_state <= PER_CHANNEL_ORACLE_LIMIT
                    && candidate.snapshot_mismatches == 0
                    && candidate.oracle_history == 0
                    && phase_ok;
                defects += usize::from(!passed);
                cells += 1;
                println!(
                    "{} GDN_PER_CHANNEL_CELL core={core:?} input=[{rows},24576] state=[64,128,128] valid={valid} graph={graph} phase={phases:?} out_scaled={} state_scaled={} history_bits={} limit={PER_CHANNEL_ORACLE_LIMIT} qk_ratio={}",
                    if passed { "PASS" } else { "DEFECT" },
                    candidate.oracle_out,
                    candidate.oracle_state,
                    candidate.oracle_history,
                    candidate.norm_ratio
                );
            }
        }
    }
    for core in [
        GeometryCore::Recurrent,
        GeometryCore::Chunked,
        GeometryCore::P2,
    ] {
        if !core.covered(&device) {
            continue;
        }
        for (rows, valid) in [(65, 63), (4096, 4096)] {
            // The production length runs on the core under test only.
            if rows == 4096 && !matches!(core, GeometryCore::P2) {
                continue;
            }
            for graph in [false, true] {
                let mut candidate = geometry_run_control(
                    &device,
                    spec,
                    rows,
                    valid,
                    core,
                    graph,
                    GeometryControl::StrongDecay,
                )?;
                if matches!(core, GeometryCore::Recurrent) {
                    let reference = geometry_run_control(
                        &device,
                        spec,
                        rows,
                        valid,
                        GeometryCore::Chunked,
                        false,
                        GeometryControl::StrongDecay,
                    )?;
                    let extent = valid as usize * 8192;
                    let decode = |words: &[bf16]| -> Vec<f32> {
                        words.iter().map(|&w| storage_value(fp16, w)).collect()
                    };
                    let out = &decode(&candidate.out[..extent]);
                    let reference_out = &decode(&reference.out[..extent]);
                    crate::numerics::verify::max_abs_rmse("gdn.key_decay.out", out, reference_out)?;
                    candidate.oracle_out = reference.oracle_out.max(
                        out.iter()
                            .zip(reference_out)
                            .map(|(a, b)| {
                                let (a, b) = (f64::from(*a), f64::from(*b));
                                (a - b).abs() / (1e-4 + b.abs())
                            })
                            .fold(0.0, f64::max),
                    );
                    crate::numerics::verify::max_abs_rmse(
                        "gdn.key_decay.state",
                        &candidate.state,
                        &reference.state,
                    )?;
                    candidate.oracle_state = reference.oracle_state.max(
                        candidate
                            .state
                            .iter()
                            .zip(&reference.state)
                            .map(|(a, b)| {
                                let (a, b) = (f64::from(*a), f64::from(*b));
                                (a - b).abs() / (1e-4 + b.abs())
                            })
                            .fold(0.0, f64::max),
                    );
                }
                let passed = candidate.oracle_out <= PER_CHANNEL_ORACLE_LIMIT
                    && candidate.oracle_state <= PER_CHANNEL_ORACLE_LIMIT
                    && candidate.oracle_history == 0
                    && candidate.snapshot_mismatches == 0;
                defects += usize::from(!passed);
                cells += 1;
                println!(
                    "{} GDN_KEY_STRONG_DECAY core={core:?} rows={rows} valid={valid} graph={graph} out_scaled={} state_scaled={} limit={PER_CHANNEL_ORACLE_LIMIT}",
                    if passed { "PASS" } else { "DEFECT" },
                    candidate.oracle_out,
                    candidate.oracle_state
                );
            }
        }
    }
    let selected = if GdnPolicy::for_device(&device.info).cw_p2_for_step(65) {
        GeometryCore::P2
    } else {
        GeometryCore::Chunked
    };
    let baseline = geometry_run(&device, spec, 65, 63, selected, false)?;
    let control = geometry_run_control(
        &device,
        spec,
        65,
        63,
        selected,
        false,
        GeometryControl::ValueInput,
    )?;
    let mut out_changed = 0;
    let mut out_wrong = 0;
    for row in 0..65usize {
        for head in 0..64usize {
            for channel in 0..128usize {
                let affected = (59..63).contains(&row) && head == 4 && channel == 91;
                let index = (row * 64 + head) * 128 + channel;
                let differs = baseline.out[index].to_bits() != control.out[index].to_bits();
                out_changed += usize::from(affected && differs);
                out_wrong += usize::from(!affected && differs);
            }
        }
    }
    let mut state_changed = 0;
    let mut state_wrong = 0;
    for head in 0..64usize {
        for d in 0..128usize {
            for channel in 0..128usize {
                let affected = head == 4 && channel == 91;
                let index = (head * 128 + d) * 128 + channel;
                let differs = baseline.state[index].to_bits() != control.state[index].to_bits();
                state_changed += usize::from(affected && differs);
                state_wrong += usize::from(affected != differs);
            }
        }
    }
    let history_mismatches = baseline
        .history
        .iter()
        .zip(&control.history)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    // 2026-10-27: BF16 rounding may preserve bits inside the causal region.
    let passed = out_changed > 0
        && state_changed == 128
        && out_wrong == 0
        && state_wrong == 0
        && history_mismatches == 0
        && control.oracle_out <= PER_CHANNEL_ORACLE_LIMIT
        && control.oracle_state <= PER_CHANNEL_ORACLE_LIMIT
        && control.oracle_history == 0;
    defects += usize::from(!passed);
    cells += 1;
    println!(
        "{} GDN_PER_CHANNEL_RECURRENCE_CONTROL perturb=[59,4,91] out_changed={out_changed} out_wrong={out_wrong} state_changed={state_changed} state_wrong={state_wrong} history_bits={history_mismatches}",
        if passed { "PASS" } else { "DEFECT" }
    );
    let expected_state = (-5.0 / (1.0 + 1.828125f64.exp())).exp();
    let value_axis_state = (-5.0 / (1.0 + 0.95703125f64.exp())).exp();
    let q = f64::from(storage_value(
        fp16,
        storage_word(fp16, 1.0 / (1.0 + (-1.0f32).exp())),
    ));
    let scaled_q = q / (q * q + 1e-6).sqrt() / 128.0f64.sqrt();
    let expected_out = expected_state * scaled_q;
    for (core, rows) in [
        (GeometryCore::Recurrent, 1),
        (GeometryCore::Replay, 1),
        (GeometryCore::Chunked, 1),
        (GeometryCore::P2, 5),
    ] {
        if !core.covered(&device) {
            continue;
        }
        for graph in [false, true] {
            cells += 1;
            let actual = geometry_run_control(
                &device,
                spec,
                rows,
                1,
                core,
                graph,
                GeometryControl::KeyDecay,
            )?;
            let state = f64::from(actual.state[(3 * 128 + 17) * 128 + 91]);
            let out = f64::from(storage_value(fp16, actual.out[3 * 128 + 91]));
            ensure!(
                state.is_finite() && out.is_finite(),
                "Runner FAIL nonfinite key-axis control"
            );
            let passed = (state - expected_state).abs() / (1e-4 + expected_state.abs())
                <= PER_CHANNEL_ORACLE_LIMIT
                && (out - expected_out).abs() / (1e-4 + expected_out.abs())
                    <= PER_CHANNEL_ORACLE_LIMIT
                && (state - value_axis_state).abs() / (1e-4 + expected_state.abs())
                    > PER_CHANNEL_ORACLE_LIMIT
                && (out - value_axis_state * scaled_q).abs() / (1e-4 + expected_out.abs())
                    > PER_CHANNEL_ORACLE_LIMIT;
            defects += usize::from(!passed);
        }
    }
    println!(
        "{} GDN_PER_CHANNEL_GEOMETRY cells={cells} defects={defects} oracle=f64-recurrence limit={PER_CHANNEL_ORACLE_LIMIT} snapshot_replay=true graph_eager=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "per-channel GDN defects={defects}");
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires an exclusive CUDA GPU window"]
fn gdn_decode_tail_fusions_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::SeqRef;
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::ops::common::GateOps;
    use crate::backend::gpu::ops::common::GdnGateBindings;
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let stream = &device.stream;
    let spec = GdnSpec::q38();
    let cd = spec.conv_dim()? as usize;
    ensure!(spec.hv == 48 && cd == 10240, "published Q38 GDN geometry");
    let prep_module = cubin::module(&device.ctx, "gdn/gdn_prep")?;
    let conv_module = cubin::module(&device.ctx, "gdn/gdn_conv")?;
    let conv = conv_module.load_function("gdn_conv")?;
    let hist_update = conv_module.load_function("gdn_conv_hist_update")?;
    let decode_commit = conv_module.load_function("gdn_conv_decode_commit")?;
    let prep = prep_module.load_function("gdn_prep_l2_fp32")?;
    let meta = stream.clone_htod(&[7i32, 1, 8, 16, 1, 0, 0, 0])?;
    let qkv_values: Vec<bf16> = (0..cd)
        .map(|i| bf16::from_f32(((i * 37 % 127) as f32 - 63.) / 16.))
        .collect();
    let weight_values: Vec<bf16> = (0..cd * 4)
        .map(|i| bf16::from_f32(((i * 13 % 63) as f32 - 31.) / 64.))
        .collect();
    let history_values: Vec<f32> = (0..cd * 3)
        .map(|i| ((i * 29 % 101) as f32 - 50.) / 32.)
        .collect();
    let qkv = stream.clone_htod(&qkv_values)?;
    let weight = stream.clone_htod(&weight_values)?;
    let conv_cfg = LaunchConfig {
        grid_dim: ((cd / 256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let qk_width = 48usize * 128;
    let mut history_ref = stream.clone_htod(&history_values)?;
    let mut out_ref = stream.alloc_zeros::<bf16>(cd)?;
    let mut q_ref = stream.alloc_zeros::<f32>(qk_width)?;
    let mut k_ref = stream.alloc_zeros::<f32>(qk_width)?;
    let mut v_ref = stream.alloc_zeros::<f32>(qk_width)?;
    let l2_eps = 1e-6f32;
    let prep_cfg = LaunchConfig {
        grid_dim: (1, 16, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let out_ref_ptr = out_ref.device_ptr(stream).0;
    let q_ptr = out_ref_ptr;
    let k_ptr = out_ref_ptr + (16 * 128 * 2) as u64;
    let v_ptr = out_ref_ptr + (2 * 16 * 128 * 2) as u64;
    unsafe {
        stream
            .launch_builder(&conv)
            .arg(&qkv)
            .arg(&weight)
            .arg(&history_ref)
            .arg(&mut out_ref)
            .arg(&meta)
            .arg(&(cd as i32))
            .launch(conv_cfg)?;
        stream
            .launch_builder(&hist_update)
            .arg(&qkv)
            .arg(&mut history_ref)
            .arg(&meta)
            .arg(&(cd as i32))
            .launch(conv_cfg)?;
        stream
            .launch_builder(&prep)
            .arg(&q_ptr)
            .arg(&k_ptr)
            .arg(&v_ptr)
            .arg(&mut q_ref)
            .arg(&mut k_ref)
            .arg(&mut v_ref)
            .arg(&(cd as u32))
            .arg(&meta)
            .arg(&l2_eps)
            .launch(prep_cfg)?;
    }
    let expected_out = stream.clone_dtoh(&out_ref)?;
    let expected_hist = stream.clone_dtoh(&history_ref)?;
    let expected_q = stream.clone_dtoh(&q_ref)?;
    let expected_k = stream.clone_dtoh(&k_ref)?;
    let expected_v = stream.clone_dtoh(&v_ref)?;
    let guard = bf16::from_bits(0x7fb1);
    let mut history_fused = stream.clone_htod(&history_values)?;
    let mut out_fused = stream.clone_htod(&vec![guard; cd + 16])?;
    let mut q_fused = stream.alloc_zeros::<f32>(qk_width)?;
    let mut k_fused = stream.alloc_zeros::<f32>(qk_width)?;
    let mut v_fused = stream.alloc_zeros::<f32>(qk_width)?;
    unsafe {
        stream
            .launch_builder(&decode_commit)
            .arg(&qkv)
            .arg(&weight)
            .arg(&mut history_fused)
            .arg(&mut out_fused.slice_mut(8..8 + cd))
            .arg(&meta)
            .arg(&(cd as i32))
            .arg(&mut q_fused)
            .arg(&mut k_fused)
            .arg(&mut v_fused)
            .arg(&l2_eps)
            .launch(conv_cfg)?;
    }
    let out_raw = stream.clone_dtoh(&out_fused)?;
    ensure!(
        out_raw[..8]
            .iter()
            .chain(&out_raw[cd + 8..])
            .all(|v| v.to_bits() == guard.to_bits()),
        "GDN decode conv output guard"
    );
    let actual_out = &out_raw[8..8 + cd];
    let actual_hist = stream.clone_dtoh(&history_fused)?;
    let actual_q = stream.clone_dtoh(&q_fused)?;
    let actual_k = stream.clone_dtoh(&k_fused)?;
    let actual_v = stream.clone_dtoh(&v_fused)?;
    let out_diffs = actual_out
        .iter()
        .zip(&expected_out)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let hist_diffs = actual_hist
        .iter()
        .zip(&expected_hist)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let q_diffs = actual_q
        .iter()
        .zip(&expected_q)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let k_diffs = actual_k
        .iter()
        .zip(&expected_k)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let v_diffs = actual_v
        .iter()
        .zip(&expected_v)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        out_diffs == 0 && hist_diffs == 0 && q_diffs == 0 && k_diffs == 0 && v_diffs == 0,
        "GDN decode conv/prep fusion out={out_diffs} hist={hist_diffs} q={q_diffs} k={k_diffs} v={v_diffs}"
    );
    let mut q_wrong = stream.alloc_zeros::<f32>(qk_width)?;
    let mut k_wrong = stream.alloc_zeros::<f32>(qk_width)?;
    let mut v_wrong = stream.alloc_zeros::<f32>(qk_width)?;
    unsafe {
        stream
            .launch_builder(&prep)
            .arg(&k_ptr)
            .arg(&q_ptr)
            .arg(&q_ptr)
            .arg(&mut q_wrong)
            .arg(&mut k_wrong)
            .arg(&mut v_wrong)
            .arg(&(cd as u32))
            .arg(&meta)
            .arg(&l2_eps)
            .launch(prep_cfg)?;
    }
    let q_wrong = stream.clone_dtoh(&q_wrong)?;
    let k_wrong = stream.clone_dtoh(&k_wrong)?;
    let v_wrong = stream.clone_dtoh(&v_wrong)?;
    let q_control = q_wrong
        .iter()
        .zip(&actual_q)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let k_control = k_wrong
        .iter()
        .zip(&actual_k)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let v_control = v_wrong
        .iter()
        .zip(&actual_v)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        q_control > 0 && k_control > 0 && v_control > 0,
        "GDN decode prep controls q={q_control} k={k_control} v={v_control}"
    );
    let expected_shift: Vec<f32> = (0..cd)
        .flat_map(|ch| {
            [
                history_values[ch * 3 + 1],
                history_values[ch * 3 + 2],
                qkv_values[ch].to_f32(),
            ]
        })
        .collect();
    let shift_diffs = actual_hist
        .iter()
        .zip(&expected_shift)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        shift_diffs == 0,
        "GDN decode history shift diffs={shift_diffs}"
    );
    let shifted_history = stream.clone_htod(&expected_shift)?;
    let mut shifted_out = stream.alloc_zeros::<bf16>(cd)?;
    unsafe {
        stream
            .launch_builder(&conv)
            .arg(&qkv)
            .arg(&weight)
            .arg(&shifted_history)
            .arg(&mut shifted_out)
            .arg(&meta)
            .arg(&(cd as i32))
            .launch(conv_cfg)?;
    }
    let shifted = stream.clone_dtoh(&shifted_out)?;
    let shuffle_control = shifted
        .iter()
        .zip(actual_out)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let stale_control = history_values
        .iter()
        .zip(&expected_shift)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        shuffle_control > 0 && stale_control > 0,
        "GDN decode conv controls shuffle={shuffle_control} stale={stale_control}"
    );

    let rows = 3u32;
    let heads = 48u32;
    let total = (rows * heads) as usize;
    let gate_meta = stream.clone_htod(&[11i32, rows as i32, 14, 16, 1, 0, 0, 0])?;
    let a_values: Vec<bf16> = (0..total)
        .map(|i| bf16::from_f32(((i * 19 % 127) as f32 - 63.) / 32.))
        .collect();
    let b_values: Vec<bf16> = (0..total)
        .map(|i| bf16::from_f32(((i * 41 % 127) as f32 - 63.) / 32.))
        .collect();
    let a_log_values: Vec<bf16> = (0..heads as usize)
        .map(|i| bf16::from_f32(((i * 7 % 23) as f32 - 11.) / 16.))
        .collect();
    let dt_values: Vec<bf16> = (0..heads as usize)
        .map(|i| bf16::from_f32(((i * 11 % 31) as f32 - 15.) / 32.))
        .collect();
    let a_buf = stream.clone_htod(&a_values)?;
    let b_buf = stream.clone_htod(&b_values)?;
    let a_log = stream.clone_htod(&a_log_values)?;
    let dt = stream.clone_htod(&dt_values)?;
    let f32_guard = f32::from_bits(0x7fc00001);
    let beta_buf = stream.clone_htod(&vec![bf16::ZERO; total + 8])?;
    let beta_fp32_buf = stream.clone_htod(&vec![f32_guard; total + 8])?;
    let g_buf = stream.clone_htod(&vec![f32_guard; total + 8])?;
    let domain = RowDomain {
        meta: SeqRef {
            ptr: gate_meta.device_ptr(stream).0,
        },
        row_base: 0,
        row_capacity: rows,
    };
    let gate_fn = cubin::module(&device.ctx, "q38_common")?.load_function("q38_gdn_gates")?;
    let mut beta_view = TensorMut(view(
        &beta_buf,
        stream,
        0,
        [rows, heads],
        [u64::from(heads), 1],
    )?);
    let mut beta_fp32_view = TensorMut(view(
        &beta_fp32_buf,
        stream,
        0,
        [rows, heads],
        [u64::from(heads), 1],
    )?);
    let mut g_view = TensorMut(view(
        &g_buf,
        stream,
        0,
        [rows, heads],
        [u64::from(heads), 1],
    )?);
    GateOps::gdn_gates_with(
        &gate_fn,
        stream,
        domain,
        GdnGateBindings {
            a: view(&a_buf, stream, 0, [rows, heads], [u64::from(heads), 1])?,
            b: view(&b_buf, stream, 0, [rows, heads], [u64::from(heads), 1])?,
            a_log: view(&a_log, stream, 0, [heads], [1])?,
            dt_bias: view(&dt, stream, 0, [heads], [1])?,
            beta: &mut beta_view,
            beta_fp32: &mut beta_fp32_view,
            g: &mut g_view,
        },
    )?;
    let beta_raw = stream.clone_dtoh(&beta_buf)?;
    let beta_fp32_raw = stream.clone_dtoh(&beta_fp32_buf)?;
    let g_raw = stream.clone_dtoh(&g_buf)?;
    ensure!(
        beta_fp32_raw[total..]
            .iter()
            .chain(&g_raw[total..])
            .all(|v| v.to_bits() == f32_guard.to_bits()),
        "GDN gate fusion guard"
    );
    let mut beta_ref_buf = stream.clone_htod(&vec![0f32; total + 8])?;
    let beta_widen = cubin::module(&device.ctx, "gdn/gdn_prep")?.load_function("gdn_beta_widen")?;
    unsafe {
        stream
            .launch_builder(&beta_widen)
            .arg(&beta_buf)
            .arg(&mut beta_ref_buf)
            .arg(&gate_meta)
            .launch(LaunchConfig {
                grid_dim: (heads.div_ceil(256), rows, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let beta_ref = stream.clone_dtoh(&beta_ref_buf)?;
    ensure!(
        beta_ref[total..].iter().all(|&v| v.to_bits() == 0),
        "GDN beta widen guard"
    );
    let beta_diffs = beta_fp32_raw[..total]
        .iter()
        .zip(&beta_ref)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(beta_diffs == 0, "GDN beta widen fusion diffs={beta_diffs}");
    let widened_from_bf16 = beta_raw[..total]
        .iter()
        .zip(&beta_fp32_raw[..total])
        .filter(|(b, f)| b.to_f32().to_bits() != f.to_bits())
        .count();
    ensure!(
        widened_from_bf16 == 0,
        "GDN beta fusion is not the BF16 value: {widened_from_bf16}"
    );
    let raw_sigmoid_diffs = b_values
        .iter()
        .zip(&beta_fp32_raw[..total])
        .filter(|(b, f)| {
            let x = b.to_f32();
            let sig = 1.0f32 / (1.0f32 + (-x).exp());
            sig.to_bits() != f.to_bits()
        })
        .count();
    let low_mantissa = beta_fp32_raw[..total]
        .iter()
        .filter(|f| f.to_bits() & 0xffff != 0)
        .count();
    ensure!(
        raw_sigmoid_diffs > 0 && low_mantissa == 0,
        "GDN beta widen controls raw={raw_sigmoid_diffs} low={low_mantissa}"
    );
    ensure!(
        g_raw[..total].iter().all(|v| v.is_finite()),
        "GDN gate fusion nonfinite g"
    );
    println!(
        "PASS GDN_DECODE_TAIL_FUSION conv_out_diffs={out_diffs} conv_hist_diffs={hist_diffs} q_diffs={q_diffs} k_diffs={k_diffs} v_diffs={v_diffs} shift_diffs={shift_diffs} shuffle_control={shuffle_control} stale_control={stale_control} prep_controls={q_control}/{k_control}/{v_control} beta_widen_diffs={beta_diffs} bf16_value_diffs={widened_from_bf16} raw_sigmoid_control={raw_sigmoid_diffs} low_mantissa={low_mantissa}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn gdn_decode_tail_guard_child(mode: &str) -> Result<()> {
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let outcome = (|| -> Result<()> {
        match mode {
            "conv-row" | "conv-block" | "conv-align" | "conv-qalign" => {
                let function = cubin::module(&device.ctx, "gdn/gdn_conv")?
                    .load_function("gdn_conv_decode_commit")?;
                let cd = 10240usize;
                let qkv = s.alloc_zeros::<bf16>(cd)?;
                let weight = s.alloc_zeros::<bf16>(cd * 4)?;
                let history = s.alloc_zeros::<f32>(cd * 3)?;
                let out = s.alloc_zeros::<bf16>(cd)?;
                let q_fp32 = s.alloc_zeros::<f32>(48 * 128)?;
                let k_fp32 = s.alloc_zeros::<f32>(48 * 128)?;
                let v_fp32 = s.alloc_zeros::<f32>(48 * 128)?;
                let meta_values: [i32; 8] = if mode == "conv-row" {
                    [0, 2, 2, 4, 1, 0, 0, 0]
                } else {
                    [0, 1, 1, 4, 1, 0, 0, 0]
                };
                let meta = s.clone_htod(&meta_values)?;
                let qkv_p = qkv.device_ptr(s).0;
                let weight_p = weight.device_ptr(s).0;
                let history_p = history.device_ptr(s).0;
                let out_p = out.device_ptr(s).0;
                let q_p = q_fp32.device_ptr(s).0;
                let k_p = k_fp32.device_ptr(s).0;
                let v_p = v_fp32.device_ptr(s).0;
                let meta_p = meta.device_ptr(s).0;
                let (block, qkv_arg, q_arg) = match mode {
                    "conv-block" => (128u32, qkv_p, q_p),
                    "conv-align" => (256, qkv_p + 2, q_p),
                    "conv-qalign" => (256, qkv_p, q_p + 2),
                    _ => (256, qkv_p, q_p),
                };
                let cd_arg = cd as i32;
                let eps = 1e-6f32;
                unsafe {
                    s.launch_builder(&function)
                        .arg(&qkv_arg)
                        .arg(&weight_p)
                        .arg(&history_p)
                        .arg(&out_p)
                        .arg(&meta_p)
                        .arg(&cd_arg)
                        .arg(&q_arg)
                        .arg(&k_p)
                        .arg(&v_p)
                        .arg(&eps)
                        .launch(LaunchConfig {
                            grid_dim: ((cd / 256) as u32, 1, 1),
                            block_dim: (block, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                s.synchronize().context("synchronize GDN conv guard")
            }
            "beta-null" | "beta-block" => {
                let function =
                    cubin::module(&device.ctx, "q38_common")?.load_function("q38_gdn_gates")?;
                let a = s.alloc_zeros::<bf16>(48)?;
                let b = s.alloc_zeros::<bf16>(48)?;
                let a_log = s.alloc_zeros::<bf16>(48)?;
                let dt = s.alloc_zeros::<bf16>(48)?;
                let beta = s.alloc_zeros::<bf16>(48)?;
                let beta_fp32 = s.alloc_zeros::<f32>(48)?;
                let g = s.alloc_zeros::<f32>(48)?;
                let meta = s.clone_htod(&[0i32, 1, 1, 1, 1, 0, 0, 0])?;
                let a_p = a.device_ptr(s).0;
                let b_p = b.device_ptr(s).0;
                let alog_p = a_log.device_ptr(s).0;
                let dt_p = dt.device_ptr(s).0;
                let beta_p = beta.device_ptr(s).0;
                let beta32_p = if mode == "beta-null" {
                    0u64
                } else {
                    beta_fp32.device_ptr(s).0
                };
                let g_p = g.device_ptr(s).0;
                let meta_p = meta.device_ptr(s).0;
                let block = if mode == "beta-block" { 128u32 } else { 256 };
                let row_base = 0u32;
                let row_capacity = 1u32;
                let stride = 48u64;
                unsafe {
                    s.launch_builder(&function)
                        .arg(&a_p)
                        .arg(&b_p)
                        .arg(&alog_p)
                        .arg(&dt_p)
                        .arg(&beta_p)
                        .arg(&beta32_p)
                        .arg(&g_p)
                        .arg(&meta_p)
                        .arg(&row_base)
                        .arg(&row_capacity)
                        .arg(&stride)
                        .arg(&stride)
                        .arg(&stride)
                        .arg(&stride)
                        .arg(&stride)
                        .launch(LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (block, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                s.synchronize().context("synchronize GDN gate guard")
            }
            _ => anyhow::bail!("unknown GDN guard mode {mode}"),
        }
    })();
    match outcome {
        Err(err) if crate::backend::gpu::testing::is_device_trap(&err) => std::process::exit(3),
        Err(err) => Err(err),
        Ok(()) => anyhow::bail!("GDN guard {mode} did not trap"),
    }
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn gdn_decode_tail_guard_traps_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    if let Ok(mode) = std::env::var("FF_GDN_TAIL_GUARD") {
        return gdn_decode_tail_guard_child(&mode);
    }
    for mode in [
        "conv-row",
        "conv-block",
        "conv-align",
        "conv-qalign",
        "beta-null",
        "beta-block",
    ] {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "gdn_decode_tail_guard_traps_gpu",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(crate::test_support::GPU_WINDOW, "granted")
            .env("FF_GDN_TAIL_GUARD", mode)
            .status()?;
        ensure!(
            status.code() == Some(3),
            "GDN guard {mode} child exit {:?} != 3",
            status.code()
        );
        println!("PASS GDN_GUARD mode={mode} child_exit=3");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn gdn_c5_guard_child(mode: &str) -> Result<()> {
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let outcome = (|| -> Result<()> {
        match mode {
            "gate-align" | "gate-grid" | "gate-null" => {
                let meta = s.clone_htod(&[0i32, 1, 1, 1, 1, 0, 0, 0])?;
                let x = s.alloc_zeros::<bf16>(5120)?;
                let wa = s.alloc_zeros::<bf16>(48 * 5120)?;
                let wb = s.alloc_zeros::<bf16>(48 * 5120)?;
                let a_log = s.alloc_zeros::<bf16>(48)?;
                let dt = s.alloc_zeros::<bf16>(48)?;
                let beta = s.alloc_zeros::<bf16>(48)?;
                let beta32 = s.alloc_zeros::<f32>(48)?;
                let g = s.alloc_zeros::<f32>(48)?;
                let mut x_p = x.device_ptr(s).0;
                let wa_p = wa.device_ptr(s).0;
                let wb_p = wb.device_ptr(s).0;
                let a_log_p = if mode == "gate-null" {
                    0u64
                } else {
                    a_log.device_ptr(s).0
                };
                let dt_p = dt.device_ptr(s).0;
                let beta_p = beta.device_ptr(s).0;
                let beta32_p = beta32.device_ptr(s).0;
                let g_p = g.device_ptr(s).0;
                let meta_p = meta.device_ptr(s).0;
                if mode == "gate-align" {
                    x_p += 2;
                }
                let grid = if mode == "gate-grid" { 47u32 } else { 48u32 };
                let kernel = cubin::module(&device.ctx, "gdn/gdn_prep")?
                    .load_function("gdn_gate_project_head48")?;
                unsafe {
                    s.launch_builder(&kernel)
                        .arg(&x_p)
                        .arg(&wa_p)
                        .arg(&wb_p)
                        .arg(&a_log_p)
                        .arg(&dt_p)
                        .arg(&beta_p)
                        .arg(&beta32_p)
                        .arg(&g_p)
                        .arg(&meta_p)
                        .launch(LaunchConfig {
                            grid_dim: (grid, 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                s.synchronize().context("synchronize GDN gate guard")
            }
            "norm-stale" | "norm-null-gate" | "norm-bad-eps" => {
                let meta = s.clone_htod(&[0i32, 1, 1, 1, 1, 0, 0, 0])?;
                let q = s.alloc_zeros::<f32>(48 * 128)?;
                let k = s.alloc_zeros::<f32>(48 * 128)?;
                let v = s.alloc_zeros::<f32>(48 * 128)?;
                let beta = s.alloc_zeros::<f32>(48)?;
                let g = s.alloc_zeros::<f32>(48)?;
                let state = s.alloc_zeros::<f32>(48 * 128 * 128)?;
                let out = s.alloc_zeros::<bf16>(48 * 128)?;
                let gate = s.alloc_zeros::<bf16>(48 * 128)?;
                let w = s.alloc_zeros::<bf16>(128)?;
                let mut counter_vals = vec![0u32; 48 * 4];
                if mode == "norm-stale" {
                    counter_vals[1] = 1;
                }
                let counters = s.clone_htod(&counter_vals)?;
                let kernel = cubin::module(&device.ctx, "gdn/gdn_recurrent")?
                    .load_function("gdn_recurrent_core_norm_v2")?;
                let q_p = q.device_ptr(s).0;
                let k_p = k.device_ptr(s).0;
                let v_p = v.device_ptr(s).0;
                let beta_p = beta.device_ptr(s).0;
                let g_p = g.device_ptr(s).0;
                let state_p = state.device_ptr(s).0;
                let out_p = out.device_ptr(s).0;
                let meta_p = meta.device_ptr(s).0;
                let gate_p = if mode == "norm-null-gate" {
                    0u64
                } else {
                    gate.device_ptr(s).0
                };
                let w_p = w.device_ptr(s).0;
                let eps = if mode == "norm-bad-eps" {
                    0.0f32
                } else {
                    1e-6f32
                };
                let counter_p = counters.device_ptr(s).0;
                unsafe {
                    s.launch_builder(&kernel)
                        .arg(&q_p)
                        .arg(&k_p)
                        .arg(&v_p)
                        .arg(&beta_p)
                        .arg(&g_p)
                        .arg(&state_p)
                        .arg(&out_p)
                        .arg(&meta_p)
                        .arg(&gate_p)
                        .arg(&w_p)
                        .arg(&eps)
                        .arg(&counter_p)
                        .launch(LaunchConfig {
                            grid_dim: (2, 48, 1),
                            block_dim: (512, 1, 1),
                            shared_mem_bytes: 4096,
                        })?;
                }
                s.synchronize().context("synchronize GDN norm guard")
            }
            _ => anyhow::bail!("unknown GDN C5 guard mode {mode}"),
        }
    })();
    match outcome {
        Ok(()) => anyhow::bail!("GDN C5 guard {mode} did not trap"),
        Err(err) if crate::backend::gpu::testing::is_device_trap(&err) => std::process::exit(3),
        Err(err) => Err(err),
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an exclusive CUDA GPU window"]
fn gdn_c5_decode_fusions_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::ops::common::CommonOpsRef;
    use crate::backend::gpu::ops::common::GateOps;
    use crate::backend::gpu::ops::common::GatedRmsInput;
    use crate::backend::gpu::ops::common::GatedRmsMode;
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let heads = 48usize;
    let dv = 128usize;
    let eps = 1e-6f32;

    let hidden = 5120usize;
    let x_vals: Vec<bf16> = (0..hidden)
        .map(|i| bf16::from_f32(((i * 37 % 251) as f32 - 125.0) / 128.0))
        .collect();
    let make_w = |salt: usize| -> Vec<bf16> {
        (0..heads * hidden)
            .map(|i| bf16::from_f32(((((i * 29 + salt * 17) % 257) as f32) - 128.0) / 128.0))
            .collect()
    };
    let wa_vals = make_w(0);
    let wb_vals = make_w(7);
    let a_log_vals: Vec<bf16> = (0..heads)
        .map(|i| bf16::from_f32(((i * 7 % 23) as f32 - 11.0) / 16.0))
        .collect();
    let dt_vals: Vec<bf16> = (0..heads)
        .map(|i| bf16::from_f32(((i * 11 % 31) as f32 - 15.0) / 32.0))
        .collect();
    let x = s.clone_htod(&x_vals)?;
    let wa = s.clone_htod(&wa_vals)?;
    let wb = s.clone_htod(&wb_vals)?;
    let a_log = s.clone_htod(&a_log_vals)?;
    let dt = s.clone_htod(&dt_vals)?;
    let meta = s.clone_htod(&[0i32, 1, 1, 1, 1, 0, 0, 0])?;
    let skinny = cubin::module(&device.ctx, "gemm_skinny")?.load_function("gemm_skinny_bf16")?;
    let a_ref = s.alloc_zeros::<bf16>(heads)?;
    let b_ref = s.alloc_zeros::<bf16>(heads)?;
    let x_p = x.device_ptr(s).0;
    let wa_p = wa.device_ptr(s).0;
    let wb_p = wb.device_ptr(s).0;
    let a_ref_p = a_ref.device_ptr(s).0;
    let b_ref_p = b_ref.device_ptr(s).0;
    let out_n = heads as i32;
    let in_k = hidden as i32;
    let ldw = hidden as i64;
    let one = 1i32;
    let tiny = 1i32;
    let skinny_cfg = LaunchConfig {
        grid_dim: (heads as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 16,
    };
    unsafe {
        s.launch_builder(&skinny)
            .arg(&wa_p)
            .arg(&x_p)
            .arg(&a_ref_p)
            .arg(&out_n)
            .arg(&in_k)
            .arg(&ldw)
            .arg(&one)
            .arg(&tiny)
            .launch(skinny_cfg)?;
        s.launch_builder(&skinny)
            .arg(&wb_p)
            .arg(&x_p)
            .arg(&b_ref_p)
            .arg(&out_n)
            .arg(&in_k)
            .arg(&ldw)
            .arg(&one)
            .arg(&tiny)
            .launch(skinny_cfg)?;
    }
    let beta_ref = s.alloc_zeros::<bf16>(heads)?;
    let beta_fp32_ref = s.alloc_zeros::<f32>(heads)?;
    let g_ref = s.alloc_zeros::<f32>(heads)?;
    let meta_p = meta.device_ptr(s).0;
    let domain = RowDomain {
        meta: SeqRef { ptr: meta_p },
        row_base: 0,
        row_capacity: 1,
    };
    let gate_fn = cubin::module(&device.ctx, "q38_common")?.load_function("q38_gdn_gates")?;
    let mut beta_ref_view = TensorMut(view(&beta_ref, s, 0, [1, heads as u32], [heads as u64, 1])?);
    let mut beta_fp32_ref_view = TensorMut(view(
        &beta_fp32_ref,
        s,
        0,
        [1, heads as u32],
        [heads as u64, 1],
    )?);
    let mut g_ref_view = TensorMut(view(&g_ref, s, 0, [1, heads as u32], [heads as u64, 1])?);
    GateOps::gdn_gates_with(
        &gate_fn,
        s,
        domain,
        GdnGateBindings {
            a: view(&a_ref, s, 0, [1, heads as u32], [heads as u64, 1])?,
            b: view(&b_ref, s, 0, [1, heads as u32], [heads as u64, 1])?,
            a_log: view(&a_log, s, 0, [heads as u32], [1])?,
            dt_bias: view(&dt, s, 0, [heads as u32], [1])?,
            beta: &mut beta_ref_view,
            beta_fp32: &mut beta_fp32_ref_view,
            g: &mut g_ref_view,
        },
    )?;
    let beta_f = s.alloc_zeros::<bf16>(heads)?;
    let beta_fp32_f = s.alloc_zeros::<f32>(heads)?;
    let g_f = s.alloc_zeros::<f32>(heads)?;
    let gate_project =
        cubin::module(&device.ctx, "gdn/gdn_prep")?.load_function("gdn_gate_project_head48")?;
    let a_log_p = a_log.device_ptr(s).0;
    let dt_p = dt.device_ptr(s).0;
    let launch_gate_project =
        |wa_ptr: u64, wb_ptr: u64, beta_ptr: u64, beta32_ptr: u64, g_ptr: u64| -> Result<()> {
            unsafe {
                s.launch_builder(&gate_project)
                    .arg(&x_p)
                    .arg(&wa_ptr)
                    .arg(&wb_ptr)
                    .arg(&a_log_p)
                    .arg(&dt_p)
                    .arg(&beta_ptr)
                    .arg(&beta32_ptr)
                    .arg(&g_ptr)
                    .arg(&meta_p)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            Ok(())
        };
    launch_gate_project(
        wa_p,
        wb_p,
        beta_f.device_ptr(s).0,
        beta_fp32_f.device_ptr(s).0,
        g_f.device_ptr(s).0,
    )?;
    let beta_ref_h = s.clone_dtoh(&beta_ref)?;
    let beta_fp32_ref_h = s.clone_dtoh(&beta_fp32_ref)?;
    let g_ref_h = s.clone_dtoh(&g_ref)?;
    let beta_f_h = s.clone_dtoh(&beta_f)?;
    let beta_fp32_f_h = s.clone_dtoh(&beta_fp32_f)?;
    let g_f_h = s.clone_dtoh(&g_f)?;
    let beta_diffs = beta_f_h
        .iter()
        .zip(&beta_ref_h)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let beta32_diffs = beta_fp32_f_h
        .iter()
        .zip(&beta_fp32_ref_h)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let g_diffs = g_f_h
        .iter()
        .zip(&g_ref_h)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        beta_diffs == 0 && beta32_diffs == 0 && g_diffs == 0,
        "GDN gate projection fusion beta={beta_diffs} beta32={beta32_diffs} g={g_diffs}"
    );
    let beta_sw = s.alloc_zeros::<bf16>(heads)?;
    let beta_fp32_sw = s.alloc_zeros::<f32>(heads)?;
    let g_sw = s.alloc_zeros::<f32>(heads)?;
    launch_gate_project(
        wb_p,
        wa_p,
        beta_sw.device_ptr(s).0,
        beta_fp32_sw.device_ptr(s).0,
        g_sw.device_ptr(s).0,
    )?;
    let beta_sw_h = s.clone_dtoh(&beta_sw)?;
    let g_sw_h = s.clone_dtoh(&g_sw)?;
    let beta_sw_diffs = beta_sw_h
        .iter()
        .zip(&beta_f_h)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let g_sw_diffs = g_sw_h
        .iter()
        .zip(&g_f_h)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        beta_sw_diffs > 0 && g_sw_diffs > 0,
        "GDN gate projection swap control beta={beta_sw_diffs} g={g_sw_diffs}"
    );

    let dk = 128usize;
    let q_vals: Vec<f32> = (0..heads * dk)
        .map(|i| ((i * 37 % 127) as f32 - 63.0) / 64.0)
        .collect();
    let k_vals: Vec<f32> = (0..heads * dk)
        .map(|i| ((i * 41 % 131) as f32 - 65.0) / 64.0)
        .collect();
    let v_vals: Vec<f32> = (0..heads * dk)
        .map(|i| ((i * 43 % 137) as f32 - 68.0) / 64.0)
        .collect();
    let beta_vals: Vec<f32> = (0..heads)
        .map(|i| ((i * 13 % 29) as f32 + 1.0) / 32.0)
        .collect();
    let g_vals: Vec<f32> = (0..heads)
        .map(|i| -(((i * 17 % 23) as f32 + 1.0) / 32.0))
        .collect();
    let state_vals: Vec<f32> = (0..heads * dk * dv)
        .map(|i| ((i * 11 % 101) as f32 - 50.0) / 1024.0)
        .collect();
    let gate_vals: Vec<bf16> = (0..heads * dv)
        .map(|i| bf16::from_f32(((i * 19 % 251) as f32 - 125.0) / 64.0))
        .collect();
    let weight_vals: Vec<bf16> = (0..dv)
        .map(|i| bf16::from_f32((((i * 23 % 47) as f32) + 1.0) / 32.0))
        .collect();
    let q_buf = s.clone_htod(&q_vals)?;
    let k_buf = s.clone_htod(&k_vals)?;
    let v_buf = s.clone_htod(&v_vals)?;
    let beta_buf = s.clone_htod(&beta_vals)?;
    let g_buf = s.clone_htod(&g_vals)?;
    let gate_buf = s.clone_htod(&gate_vals)?;
    let w_norm = s.clone_htod(&weight_vals)?;
    let q_p = q_buf.device_ptr(s).0;
    let k_p = k_buf.device_ptr(s).0;
    let v_p = v_buf.device_ptr(s).0;
    let beta_p = beta_buf.device_ptr(s).0;
    let g_p = g_buf.device_ptr(s).0;
    let gate_p = gate_buf.device_ptr(s).0;
    let w_p = w_norm.device_ptr(s).0;
    let core_cfg = LaunchConfig {
        grid_dim: (2, heads as u32, 1),
        block_dim: (512, 1, 1),
        shared_mem_bytes: 4096,
    };
    let core =
        cubin::module(&device.ctx, "gdn/gdn_recurrent")?.load_function("gdn_recurrent_core_v2")?;
    let run_old_core = |state: &mut crate::backend::gpu::CudaSlice<f32>,
                        out: &mut crate::backend::gpu::CudaSlice<bf16>|
     -> Result<()> {
        let state_p = state.device_ptr(s).0;
        let out_p = out.device_ptr(s).0;
        unsafe {
            s.launch_builder(&core)
                .arg(&q_p)
                .arg(&k_p)
                .arg(&v_p)
                .arg(&beta_p)
                .arg(&g_p)
                .arg(&state_p)
                .arg(&out_p)
                .arg(&meta_p)
                .launch(core_cfg)?;
        }
        Ok(())
    };
    let common = CommonOpsRef::new(&device.ctx)?;
    let apply_old_norm = |out: &mut crate::backend::gpu::CudaSlice<bf16>| -> Result<()> {
        let x = view(
            out,
            s,
            0,
            [1, heads as u32, dv as u32],
            [(heads * dv) as u64, dv as u64, 1],
        )?;
        let mut y = TensorMut(x);
        common.norm.rms_gated(
            s,
            domain,
            GatedRmsInput {
                x,
                weight: view(&w_norm, s, 0, [dv as u32], [1])?,
                gate: view(
                    &gate_buf,
                    s,
                    0,
                    [1, heads as u32, dv as u32],
                    [(heads * dv) as u64, dv as u64, 1],
                )?,
                mode: GatedRmsMode::SiluBf16,
            },
            &mut y,
            eps,
        )
    };
    let mut old_s = s.clone_htod(&state_vals)?;
    let mut old_out = s.alloc_zeros::<bf16>(heads * dv)?;
    run_old_core(&mut old_s, &mut old_out)?;
    let old_raw1 = s.clone_dtoh(&old_out)?;
    apply_old_norm(&mut old_out)?;
    let old_out1 = s.clone_dtoh(&old_out)?;
    let old_s1 = s.clone_dtoh(&old_s)?;
    run_old_core(&mut old_s, &mut old_out)?;
    apply_old_norm(&mut old_out)?;
    let old_out2 = s.clone_dtoh(&old_out)?;
    let old_s2 = s.clone_dtoh(&old_s)?;

    let norm_core = cubin::module(&device.ctx, "gdn/gdn_recurrent")?
        .load_function("gdn_recurrent_core_norm_v2")?;
    let launch_fused =
        |state_p: u64, out_p: u64, counter_p: u64, gate_arg: u64, weight_arg: u64| -> Result<()> {
            unsafe {
                s.launch_builder(&norm_core)
                    .arg(&q_p)
                    .arg(&k_p)
                    .arg(&v_p)
                    .arg(&beta_p)
                    .arg(&g_p)
                    .arg(&state_p)
                    .arg(&out_p)
                    .arg(&meta_p)
                    .arg(&gate_arg)
                    .arg(&weight_arg)
                    .arg(&eps)
                    .arg(&counter_p)
                    .launch(core_cfg)?;
            }
            Ok(())
        };
    let fused_s = s.clone_htod(&state_vals)?;
    let fused_out = s.alloc_zeros::<bf16>(heads * dv)?;
    let counters = s.alloc_zeros::<u32>(heads * 4)?;
    let (fused_state_p, _fused_state_guard) = fused_s.device_ptr(s);
    let (fused_out_p, _fused_out_guard) = fused_out.device_ptr(s);
    let (fused_counter_p, _fused_counter_guard) = counters.device_ptr(s);
    launch_fused(fused_state_p, fused_out_p, fused_counter_p, gate_p, w_p)?;
    let fused_out1 = s.clone_dtoh(&fused_out)?;
    let fused_s1 = s.clone_dtoh(&fused_s)?;
    let counters1 = s.clone_dtoh(&counters)?;
    launch_fused(fused_state_p, fused_out_p, fused_counter_p, gate_p, w_p)?;
    let fused_out2 = s.clone_dtoh(&fused_out)?;
    let fused_s2 = s.clone_dtoh(&fused_s)?;
    let counters2 = s.clone_dtoh(&counters)?;
    let bf_diffs = |a: &[bf16], b: &[bf16]| -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let f32_diffs = |a: &[f32], b: &[f32]| -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let out1_diffs = bf_diffs(&fused_out1, &old_out1);
    let state1_diffs = f32_diffs(&fused_s1, &old_s1);
    let out2_diffs = bf_diffs(&fused_out2, &old_out2);
    let state2_diffs = f32_diffs(&fused_s2, &old_s2);
    let gate_norm_control = bf_diffs(&old_raw1, &old_out1);
    ensure!(
        out1_diffs == 0
            && state1_diffs == 0
            && out2_diffs == 0
            && state2_diffs == 0
            && gate_norm_control > 0,
        "GDN norm fusion out1={out1_diffs} state1={state1_diffs} out2={out2_diffs} state2={state2_diffs} control={gate_norm_control}"
    );
    for (label, values) in [("step1", &counters1), ("step2", &counters2)] {
        for (head, chunk) in values.as_chunks::<4>().0.iter().enumerate() {
            ensure!(
                chunk[1] == 0 && chunk[2] == 0 && chunk[3] == 0,
                "GDN norm counter not reset {label} head={head}"
            );
        }
    }
    let graph_s = s.clone_htod(&state_vals)?;
    let graph_out = s.alloc_zeros::<bf16>(heads * dv)?;
    let graph_counters = s.alloc_zeros::<u32>(heads * 4)?;
    let (graph_state_p, _graph_state_guard) = graph_s.device_ptr(s);
    let (graph_out_p, _graph_out_guard) = graph_out.device_ptr(s);
    let (graph_counter_p, _graph_counter_guard) = graph_counters.device_ptr(s);
    s.synchronize()?;
    let graph = crate::backend::gpu::testing::capture(s, || {
        launch_fused(graph_state_p, graph_out_p, graph_counter_p, gate_p, w_p)
    })?;
    graph.launch()?;
    s.synchronize()?;
    let graph_out1 = s.clone_dtoh(&graph_out)?;
    let graph_s1 = s.clone_dtoh(&graph_s)?;
    graph.launch()?;
    s.synchronize()?;
    let graph_out2 = s.clone_dtoh(&graph_out)?;
    let graph_s2 = s.clone_dtoh(&graph_s)?;
    let graph_diffs = bf_diffs(&graph_out1, &old_out1)
        + bf_diffs(&graph_out2, &old_out2)
        + f32_diffs(&graph_s1, &old_s1)
        + f32_diffs(&graph_s2, &old_s2);
    ensure!(
        graph_diffs == 0,
        "GDN norm graph replay diffs={graph_diffs}"
    );
    let weight_alt_vals: Vec<bf16> = (0..dv)
        .map(|i| bf16::from_f32((((i * 29 % 53) as f32) + 1.0) / 16.0))
        .collect();
    let gate_alt_vals: Vec<bf16> = (0..heads * dv)
        .map(|i| bf16::from_f32((((i * 31 % 251) as f32) - 120.0) / 32.0))
        .collect();
    let weight_alt = s.clone_htod(&weight_alt_vals)?;
    let gate_alt_ctrl = s.clone_htod(&gate_alt_vals)?;
    let weight_alt_p = weight_alt.device_ptr(s).0;
    let gate_alt_p = gate_alt_ctrl.device_ptr(s).0;
    let alt_s = s.clone_htod(&state_vals)?;
    let alt_out = s.alloc_zeros::<bf16>(heads * dv)?;
    let alt_counters = s.alloc_zeros::<u32>(heads * 4)?;
    let (alt_state_p, _alt_state_guard) = alt_s.device_ptr(s);
    let (alt_out_p, _alt_out_guard) = alt_out.device_ptr(s);
    let (alt_counter_p, _alt_counter_guard) = alt_counters.device_ptr(s);
    launch_fused(alt_state_p, alt_out_p, alt_counter_p, gate_p, weight_alt_p)?;
    let alt_weight_out = s.clone_dtoh(&alt_out)?;
    let weight_control = bf_diffs(&alt_weight_out, &fused_out1);
    ensure!(
        weight_control > 0,
        "GDN norm weight control escaped control={weight_control}"
    );
    let alt_s2 = s.clone_htod(&state_vals)?;
    let alt_out2 = s.alloc_zeros::<bf16>(heads * dv)?;
    let alt_counters2 = s.alloc_zeros::<u32>(heads * 4)?;
    let (alt_state2_p, _alt_state2_guard) = alt_s2.device_ptr(s);
    let (alt_out2_p, _alt_out2_guard) = alt_out2.device_ptr(s);
    let (alt_counter2_p, _alt_counter2_guard) = alt_counters2.device_ptr(s);
    launch_fused(alt_state2_p, alt_out2_p, alt_counter2_p, gate_alt_p, w_p)?;
    let alt_gate_out = s.clone_dtoh(&alt_out2)?;
    let gate_control = bf_diffs(&alt_gate_out, &fused_out1);
    ensure!(
        gate_control > 0,
        "GDN norm gate control escaped control={gate_control}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an exclusive CUDA GPU window"]
fn gdn_c5_fusion_guard_traps_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    if let Ok(mode) = std::env::var("FF_GDN_C5_GUARD") {
        return gdn_c5_guard_child(&mode);
    }
    for mode in [
        "gate-align",
        "gate-grid",
        "gate-null",
        "norm-stale",
        "norm-null-gate",
        "norm-bad-eps",
    ] {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "gdn_c5_fusion_guard_traps_gpu",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(crate::test_support::GPU_WINDOW, "granted")
            .env("FF_GDN_C5_GUARD", mode)
            .status()?;
        ensure!(
            status.code() == Some(3),
            "GDN C5 guard {mode} child exit {:?} != 3",
            status.code()
        );
        println!("PASS GDN_C5_GUARD mode={mode} child_exit=3");
    }
    Ok(())
}
