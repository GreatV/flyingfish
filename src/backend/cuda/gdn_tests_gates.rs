#[test]
#[ignore = "exclusive CUDA; bounded P2 against the original whole-span core"]
#[cfg(feature = "cuda")]
fn gdn_p2_groups_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::cuda::Device::new(0)?;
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
        let cases = [
            (5, 5),
            (63, 63),
            (64, 64),
            (65, 65),
            (127, 127),
            (128, 128),
            (4096, boundary - 1),
            (4096, boundary),
            (4096, boundary + 1),
            (4096, 4096),
        ];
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

fn fused_step_identity(device: &crate::backend::cuda::Device, spec: GdnSpec) -> Result<()> {
    use super::super::ops::CommonOpsRef;
    let stream = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut defects = 0;
    let mut cells = 0;
    let mut previous = Vec::<f32>::new();
    for (rows, valid) in (1..=16).map(|r| (r, r)).chain([(16, 5)]) {
        for gated in [false, true] {
            let mut expected: Option<(Vec<u16>, Vec<u32>)> = None;
            for (fused, graph) in [(false, false), (true, false), (true, true)] {
                let buffers = GeometryBuffers::new(stream, spec, rows, valid)?;
                let norm = stream.clone_htod(
                    &(0..128)
                        .map(|i| bf16::from_f32(0.5 + (i % 113) as f32 / 128.0))
                        .collect::<Vec<_>>(),
                )?;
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
                let input = || -> Result<GatedRmsInput> {
                    Ok(GatedRmsInput {
                        mode: super::super::ops::GatedRmsMode::SiluBf16,
                        x: plan.bindings.core_out.read(),
                        weight: geometry_view(&norm, stream, [128], [1], 0)?,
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
                        let norm_input = input()?;
                        ensure!(
                            GdnOps::run_step(
                                &plan,
                                stream,
                                meta,
                                phase,
                                scratch(),
                                rows != 1,
                                gated.then_some(&norm_input)
                            )? == gated,
                            "fused norm dispatch missing"
                        );
                    } else {
                        GdnOps::run_core(&plan, stream, meta, phase, scratch(), rows != 1)?;
                        if gated {
                            common.norm.rms_gated(
                                stream,
                                RowDomain {
                                    meta,
                                    row_base: 0,
                                    row_capacity: rows,
                                },
                                input()?,
                                &mut TensorMut(plan.bindings.core_out.read()),
                                spec.rms_eps,
                            )?;
                        }
                    }
                    Ok(())
                };
                if graph {
                    #[cfg(feature = "cuda")]
                    {
                        use cudarc::driver::sys;
                        stream.begin_capture(
                            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                        )?;
                        let result = execute();
                        let capture = stream.end_capture(sys::CUgraphInstantiate_flags(0));
                        result?;
                        capture?.context("empty fused GDN graph")?.launch()?;
                    }
                    #[cfg(feature = "rocm")]
                    {
                        let capture = stream.begin_capture()?;
                        let result = execute();
                        let graph = capture.finish();
                        result?;
                        graph?.launch()?;
                    }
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
    let device = crate::backend::cuda::Device::new(0)?;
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
    let device = crate::backend::cuda::Device::new(0)?;
    let root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/minicpm-config.json"
    )))?;
    let model = crate::model_spec::ModelSpec::minicpm(
        &root,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    fused_step_identity(&device, GdnSpec::from_model(&model)?)?;
    let qwen_root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/q38-config.json"
    )))?;
    let qwen = crate::model_spec::ModelSpec::qwen(&qwen_root, &serde_json::Value::Null)?;
    let mut defects = 0;
    for spec in [GdnSpec::from_model(&model)?, GdnSpec::from_model(&qwen)?] {
        defects += invariant_gdn(&device, spec)?;
        for core in [
            GeometryCore::Recurrent,
            GeometryCore::Chunked,
            GeometryCore::P2,
        ] {
            for graph in [false, true] {
                let reference_core = if matches!(core, GeometryCore::P2) {
                    GeometryCore::P1(4)
                } else {
                    core
                };
                let reference = geometry_run(&device, spec, 2, 2, reference_core, false)?;
                let candidate = geometry_run(&device, spec, 2, 2, core, graph)?;
                defects += usize::from(
                    geometry_mismatches(&candidate, &reference) != 0
                        || candidate.norm_ratio > 1.0
                        || reference.norm_ratio > 1.0,
                );
            }
        }
        for rows in [1, 4, 5, 64] {
            for graph in [false, true] {
                let reference_core = if rows > crate::gdn_plan::MIN_VERIFY_ROWS {
                    GeometryCore::P1(4)
                } else {
                    GeometryCore::Chunked
                };
                let expected_phase = if rows > crate::gdn_plan::MIN_VERIFY_ROWS {
                    "chunkwise_p2"
                } else {
                    "chunked"
                };
                let reference = geometry_run(&device, spec, rows, rows, reference_core, false)?;
                take_phase_log();
                let candidate =
                    geometry_run(&device, spec, rows, rows, GeometryCore::Selected, graph)?;
                let phases = take_phase_log();
                let mismatches = geometry_mismatches(&candidate, &reference);
                let passed = mismatches == 0
                    && phases == [expected_phase]
                    && candidate.norm_ratio <= 1.0
                    && reference.norm_ratio <= 1.0;
                defects += usize::from(!passed);
                println!(
                    "{} GDN_SELECTED hv={} rows={rows} graph={graph} phase={phases:?} expected={expected_phase} mismatches={mismatches}",
                    if passed { "PASS" } else { "DEFECT" },
                    spec.hv
                );
            }
        }
    }
    println!(
        "MIXER_SMOKE geometries=2 prefix=23 selected_rows=1,4,5,64 graph_modes=2 defects={defects}"
    );
    ensure!(defects == 0, "mixer SMOKE DEFECT cases={defects}");
    Ok(())
}

#[test]
#[ignore = "exclusive GPU; native KDA key-axis model-definition control"]
fn gdn_per_channel_key_axis_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/glm53-flash-config.json"
    )))?;
    let model = crate::model_spec::ModelSpec::glm5_next(&root, &serde_json::Value::Null)?;
    let spec = GdnSpec::from_model(&model)?;
    let device = crate::backend::cuda::Device::new(0)?;
    let expected_state = (-5.0 / (1.0 + 1.828125f64.exp())).exp();
    let fp16 = device.info.arch.fp16_stored_half();
    let value_axis_state = (-5.0 / (1.0 + 0.95703125f64.exp())).exp();
    let q = f64::from(storage_value(
        fp16,
        storage_word(fp16, 1.0 / (1.0 + (-1.0f32).exp())),
    ));
    let scaled_q = q / (q * q + 1e-6).sqrt() / 128.0f64.sqrt();
    let expected_out = expected_state * scaled_q;
    let mut defects = 0;
    let mut cells = 0;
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
            let state_error = (state - expected_state).abs() / (1e-4 + expected_state.abs());
            let out_error = (out - expected_out).abs() / (1e-4 + expected_out.abs());
            let wrong_state_error =
                (state - value_axis_state).abs() / (1e-4 + expected_state.abs());
            let wrong_out_error =
                (out - value_axis_state * scaled_q).abs() / (1e-4 + expected_out.abs());
            let passed = state_error <= PER_CHANNEL_ORACLE_LIMIT
                && out_error <= PER_CHANNEL_ORACLE_LIMIT
                && wrong_state_error > PER_CHANNEL_ORACLE_LIMIT
                && wrong_out_error > PER_CHANNEL_ORACLE_LIMIT;
            defects += usize::from(!passed);
            println!(
                "{} KDA_KEY_AXIS core={core:?} graph={graph} key=17 value=91 state_scaled={state_error} out_scaled={out_error} value_axis_state_scaled={wrong_state_error} value_axis_out_scaled={wrong_out_error} limit={PER_CHANNEL_ORACLE_LIMIT}",
                if passed { "PASS" } else { "DEFECT" }
            );
        }
    }
    println!("KDA_KEY_AXIS_SUMMARY cells={cells} defects={defects} model_definition=key_axis");
    ensure!(defects == 0, "key-axis defects={defects}");
    Ok(())
}

fn per_channel_norm_gate(device: &crate::backend::cuda::Device) -> Result<usize> {
    use super::super::ops::{CommonOpsRef, GatedRmsMode};
    let stream = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut defects = 0;
    for (rows, valid) in [(1u32, 1u32), (5, 2), (65, 63)] {
        let values: Vec<_> = (0..rows as usize * 8192)
            .map(|i| bf16::from_f32(((i * 19 + 3) % 251) as f32 / 128.0 - 1.0))
            .collect();
        let gates: Vec<_> = (0..values.len())
            .map(|i| bf16::from_f32(((i * 13 + 5) % 257) as f32 / 64.0 - 2.0))
            .collect();
        let weights: Vec<_> = (0..128)
            .map(|i| bf16::from_f32(((i * 7 + 11) % 131) as f32 / 128.0 + 0.5))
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
                super::super::moe::testing::capture(stream, &mut execute)?.launch()?;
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
                    .map(|v| f64::from(v.to_f32()).powi(2))
                    .sum();
                let inverse = (square_sum / 128.0 + 1e-5).sqrt().recip();
                for (d, weight) in weights.iter().enumerate() {
                    let index = start + d;
                    let gate = f64::from(gates[index].to_f32());
                    let expected =
                        f64::from(values[index].to_f32()) * inverse * f64::from(weight.to_f32())
                            / (1.0 + (-gate).exp());
                    let value = f64::from(actual[index].to_f32());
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
    let device = crate::backend::cuda::Device::new(0)?;
    let spec = GdnSpec {
        hk: 64,
        hv: 64,
        rms_eps: 1e-5,
        gate_mode: crate::op_contract::GdnGateMode::PerChannel {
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
    let device = crate::backend::cuda::Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let spec = GdnSpec {
        hk: 64,
        hv: 64,
        rms_eps: 1e-5,
        gate_mode: crate::op_contract::GdnGateMode::PerChannel {
            lower_bound: Some(-5.0),
        },
        ..GdnSpec::q38()
    };
    let mut defects = invariant_gdn(&device, spec)?;
    let mut cells = 0;
    let sequential = geometry_run(&device, spec, 65, 63, GeometryCore::Recurrent, false)?;
    let chunked = geometry_run(&device, spec, 65, 63, GeometryCore::Chunked, false)?;
    let diagnostic = (7 * 64 + 63) * 128 + 127;
    println!(
        "GDN_PER_CHANNEL_CROSS_CORE row=7 head=63 channel=127 recurrent={} chunked={} oracle_scaled={}",
        storage_value(fp16, sequential.out[diagnostic]),
        storage_value(fp16, chunked.out[diagnostic]),
        chunked.oracle_out
    );
    for (core, row_cases) in [
        (GeometryCore::Replay, &[(1, 1), (2, 2), (5, 5)][..]),
        (GeometryCore::ChunkedSnapshot, &[(1, 1), (5, 2), (5, 5)][..]),
        (GeometryCore::RstepSnapshot, &[(1, 1), (5, 2), (5, 5)][..]),
        (
            GeometryCore::Chunked,
            &[
                (1, 1),
                (2, 2),
                (5, 5),
                (31, 31),
                (32, 32),
                (33, 33),
                (63, 63),
                (65, 63),
            ][..],
        ),
        (
            GeometryCore::P2,
            &[
                (5, 5),
                (6, 6),
                (7, 7),
                (8, 8),
                (16, 16),
                (31, 31),
                (32, 32),
                (33, 33),
                (63, 63),
                (64, 37),
                (65, 63),
                (127, 127),
                (129, 129),
                (512, 509),
                (4096, 4096),
            ][..],
        ),
        (GeometryCore::Selected, &[(5, 5), (65, 63), (512, 509)][..]),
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
        for (rows, valid) in [(65, 63), (129, 129), (4096, 4096)] {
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
                    crate::verify::max_abs_rmse("gdn.key_decay.out", out, reference_out)?;
                    candidate.oracle_out = reference.oracle_out.max(
                        out.iter()
                            .zip(reference_out)
                            .map(|(a, b)| {
                                let (a, b) = (f64::from(*a), f64::from(*b));
                                (a - b).abs() / (1e-4 + b.abs())
                            })
                            .fold(0.0, f64::max),
                    );
                    crate::verify::max_abs_rmse(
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
    println!(
        "{} GDN_PER_CHANNEL_GEOMETRY cells={cells} defects={defects} oracle=f64-recurrence limit={PER_CHANNEL_ORACLE_LIMIT} snapshot_replay=true graph_eager=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "per-channel GDN defects={defects}");
    Ok(())
}

#[test]
#[ignore = "exclusive GPU; small per-channel memcheck coverage"]
fn gdn_per_channel_memcheck_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::cuda::Device::new(0)?;
    let spec = GdnSpec {
        hk: 64,
        hv: 64,
        rms_eps: 1e-5,
        gate_mode: crate::op_contract::GdnGateMode::PerChannel {
            lower_bound: Some(-5.0),
        },
        ..GdnSpec::q38()
    };
    let mut cells = 0;
    let mut defects = 0;
    for (core, rows, valid) in [
        (GeometryCore::Recurrent, 5, 5),
        (GeometryCore::Replay, 5, 5),
        (GeometryCore::Verify, 5, 5),
        (GeometryCore::ChunkedSnapshot, 5, 2),
        (GeometryCore::Chunked, 65, 63),
        (GeometryCore::P2, 65, 63),
    ] {
        if !core.covered(&device) {
            continue;
        }
        let candidate = geometry_run(&device, spec, rows, valid, core, false)?;
        let passed = candidate.norm_ratio <= 1.0
            && candidate.oracle_out <= PER_CHANNEL_ORACLE_LIMIT
            && candidate.oracle_state <= PER_CHANNEL_ORACLE_LIMIT
            && candidate.oracle_history == 0
            && candidate.snapshot_mismatches == 0;
        defects += usize::from(!passed);
        cells += 1;
        println!(
            "{} GDN_PER_CHANNEL_MEMCHECK_CELL core={core:?} rows={rows} valid={valid} out_scaled={} state_scaled={} history_bits={}",
            if passed { "PASS" } else { "DEFECT" },
            candidate.oracle_out,
            candidate.oracle_state,
            candidate.oracle_history
        );
    }
    println!(
        "{} GDN_PER_CHANNEL_MEMCHECK cells={cells} defects={defects} available_core_types=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "per-channel memcheck defects={defects}");
    Ok(())
}

#[test]
#[ignore = "requires CUDA and FF_Q38_PROBE_DIR/gdn_prep_h32_wrong_stride_sm<arch>.cubin"]
#[cfg(feature = "cuda")]
fn mixer_geometry_gdn_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::cuda::Device::new(0)?;
    let root: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/minicpm-config.json"
    )))?;
    let model = crate::model_spec::ModelSpec::minicpm(
        &root,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let spec = GdnSpec::from_model(&model)?;
    let qwen_root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/q38-config.json"
    )))?;
    let qwen = crate::model_spec::ModelSpec::qwen(&qwen_root, &serde_json::Value::Null)?;
    let mut defects = 0;
    let mut cases = 0;
    for spec in [spec, GdnSpec::from_model(&qwen)?] {
        for (rows, valid) in [
            (1, 1),
            (2, 2),
            (5, 5),
            (5, 2),
            (7, 7),
            (8, 8),
            (9, 9),
            (31, 31),
            (32, 32),
            (33, 33),
            (37, 37),
            (64, 37),
            (63, 63),
            (64, 64),
            (65, 65),
            (127, 127),
            (128, 128),
            (129, 129),
            (512, 512),
            (512, 509),
            (4096, 4096),
        ] {
            let verify_tail = rows == 5 && valid == 2;
            let mut cores = if verify_tail {
                vec![GeometryCore::Verify]
            } else {
                vec![
                    GeometryCore::Chunked,
                    GeometryCore::Selected,
                    GeometryCore::P1(4),
                    GeometryCore::P1(8),
                    GeometryCore::P1(16),
                    GeometryCore::P2,
                ]
            };
            if rows <= 8 && !verify_tail {
                cores.push(GeometryCore::Recurrent);
            }
            if rows <= 5 && !verify_tail {
                cores.push(GeometryCore::Verify);
            }
            for core in cores {
                for graph in [false, true] {
                    let reference_core = match core {
                        GeometryCore::P2 => GeometryCore::P1(4),
                        GeometryCore::Selected if rows > crate::gdn_plan::MIN_VERIFY_ROWS => {
                            GeometryCore::P1(4)
                        }
                        GeometryCore::Selected => GeometryCore::Chunked,
                        GeometryCore::Verify => GeometryCore::Recurrent,
                        _ => core,
                    };
                    let reference =
                        geometry_run(&device, spec, rows, valid, reference_core, false)?;
                    let candidate = geometry_run(&device, spec, rows, valid, core, graph)?;
                    let mismatches = geometry_mismatches(&candidate, &reference);
                    let compact_mismatches = if matches!(core, GeometryCore::P2)
                        && spec.hv == 48
                        && rows > crate::gdn_plan::MIN_VERIFY_ROWS
                    {
                        let expanded = geometry_run(
                            &device,
                            spec,
                            rows,
                            valid,
                            GeometryCore::P2Expanded,
                            false,
                        )?;
                        let mismatches = geometry_mismatches(&candidate, &expanded)
                            + candidate
                                .p2_prepared
                                .iter()
                                .zip(&expanded.p2_prepared)
                                .filter(|(a, b)| a != b)
                                .count()
                            + candidate
                                .p2_slots
                                .iter()
                                .zip(&expanded.p2_slots)
                                .filter(|(a, b)| a != b)
                                .count();
                        ensure!(
                            candidate.p2_prepared.len() == expanded.p2_prepared.len()
                                && candidate.p2_slots.len() == expanded.p2_slots.len(),
                            "compact P2 comparison extent differs"
                        );
                        println!(
                            "{} GDN_COMPACT_BITS rows={rows} valid={valid} graph={graph} prepared_bytes={} slot_bytes={} mismatches={mismatches}",
                            if mismatches == 0 { "PASS" } else { "DEFECT" },
                            candidate.p2_prepared.len(),
                            candidate.p2_slots.len()
                        );
                        mismatches
                    } else {
                        0
                    };
                    let passed = mismatches == 0
                        && compact_mismatches == 0
                        && candidate.norm_ratio <= 1.0
                        && reference.norm_ratio <= 1.0;
                    println!(
                        "GDN_GEOMETRY hv={} core={core:?} rows={rows} valid={valid} prefix=23 graph={graph} mismatches={mismatches} {}",
                        spec.hv,
                        if passed { "PASS" } else { "DEFECT" }
                    );
                    defects += usize::from(!passed);
                    cases += 1;
                }
            }
        }
    }
    println!("GDN_GEOMETRY_SUMMARY cases={cases} defects={defects}");
    let reference = geometry_run(&device, spec, 37, 37, GeometryCore::Chunked, false)?;
    let control = geometry_run(&device, spec, 37, 37, GeometryCore::WrongHeadStride, false)?;
    let mismatches = geometry_mismatches(&control, &reference);
    ensure!(
        mismatches > 0 || control.norm_ratio > 1.0,
        "wrong-head-stride GDN control escaped"
    );
    println!(
        "PASS GDN_GEOMETRY_CONTROL wrong_head_stride rows=37 mismatches={mismatches} norm_ratio={}",
        control.norm_ratio
    );
    ensure!(defects == 0, "GDN_GEOMETRY DEFECT cases={defects}");
    Ok(())
}

#[test]
#[ignore = "requires an exclusive CUDA window"]
#[cfg(feature = "cuda")]
fn gdn_operation_timing_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::cuda::Device::new(0)?;
    let stream = &device.stream;
    let mut cells = Vec::new();
    for config in [
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/q38-config.json"
        )),
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )),
    ] {
        let root: serde_json::Value = serde_json::from_str(config)?;
        let model = if root["model_type"] == "minicpmv4_7" {
            crate::model_spec::ModelSpec::minicpm(
                &root,
                &serde_json::json!({"eos_token_id": [248044, 248046]}),
            )?
        } else {
            crate::model_spec::ModelSpec::qwen(&root, &serde_json::Value::Null)?
        };
        let spec = GdnSpec::from_model(&model)?;
        for rows in [512, 4096] {
            cells.push((spec, rows, [GeometryCore::Chunked, GeometryCore::P2]));
        }
        for rows in 1..=5 {
            cells.push((
                spec,
                rows,
                [GeometryCore::ChunkedSnapshot, GeometryCore::RstepSnapshot],
            ));
        }
    }
    let mut defects = 0;
    for &(spec, rows, cores) in &cells {
        for core in cores {
            let reference_core = match core {
                GeometryCore::P2 => GeometryCore::P1(4),
                GeometryCore::RstepSnapshot => GeometryCore::Recurrent,
                _ => core,
            };
            let reference = geometry_run(&device, spec, rows, rows, reference_core, false)?;
            for graph in [false, true] {
                let actual = geometry_run(&device, spec, rows, rows, core, graph)?;
                let mismatches = geometry_mismatches(&actual, &reference);
                let passed =
                    mismatches == 0 && actual.norm_ratio <= 1.0 && reference.norm_ratio <= 1.0;
                defects += usize::from(!passed);
                println!(
                    "{} GDN_DECISION_CORRECT hv={} rows={rows} core={core:?} graph={graph} mismatches={mismatches}",
                    if passed { "PASS" } else { "DEFECT" },
                    spec.hv
                );
            }
        }
    }
    ensure!(
        defects == 0,
        "GDN_DECISION correctness DEFECT cells={defects}"
    );
    for (spec, rows, cores) in cells {
        let metadata = geometry_meta(stream, 23, rows)?;
        let meta = SeqRef {
            ptr: metadata.device_ptr(stream).0,
        };
        let initial_state = geometry_state(spec.hv as usize);
        let mut arms = Vec::new();
        for core in cores {
            let mut buffers = GeometryBuffers::new(stream, spec, rows, rows)?;
            let initial_history = stream.clone_dtoh(&buffers.history)?;
            let plan = geometry_plan(&device, spec, rows, 0, &mut buffers, core)?;
            let bytes = plan.ws.bytes;
            let workspace = stream.alloc_zeros::<u8>(bytes as usize)?;
            arms.push((core, buffers, plan, workspace, initial_history));
        }
        device.finish_upload()?;
        let mut ratios = Vec::new();
        for block in 0..6 {
            let mut elapsed = [0.0; 4];
            for (position, arm) in [0usize, 1, 1, 0].into_iter().enumerate() {
                let (core, buffers, plan, workspace, initial_history) = &mut arms[arm];
                let ptr = workspace.device_ptr(stream).0;
                let bytes = workspace.len() as u64;
                let mean_ms = crate::backend::cuda::time_prepared_operation(
                    stream,
                    || {
                        stream.memcpy_htod(&initial_state, &mut buffers.state)?;
                        stream.memcpy_htod(initial_history, &mut buffers.history)?;
                        Ok(())
                    },
                    || {
                        GdnOps::run_core(
                            plan,
                            stream,
                            meta,
                            ExecutionPhase::Prefill,
                            Scratch { ptr, bytes },
                            matches!(
                                core,
                                GeometryCore::ChunkedSnapshot | GeometryCore::RstepSnapshot
                            ),
                        )
                    },
                )?;
                ensure!(
                    mean_ms.is_finite() && mean_ms > 0.0,
                    "invalid GDN decision timing"
                );
                elapsed[position] = mean_ms;
                println!(
                    "GDN_DECISION_SAMPLE {}",
                    serde_json::json!({
                        "arch":device.info.arch,"hv":spec.hv,"rows":rows,"core":format!("{core:?}"),
                        "block":block + 1,"position":position + 1,"arm":arm,"mean_ms":mean_ms,
                        "warm":16,"calls":32,"graph":false,"synthetic":true,
                    })
                );
            }
            if block != 0 {
                ratios
                    .push(((elapsed[1] / elapsed[0]).ln() + (elapsed[2] / elapsed[3]).ln()) / 2.0);
            }
        }
        let mean = ratios.iter().sum::<f64>() / 5.0;
        let variance = ratios
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / 4.0;
        let half = 2.7764451051977987 * (variance / 5.0).sqrt();
        println!(
            "GDN_DECISION_RESULT {}",
            serde_json::json!({
                "arch":device.info.arch,"hv":spec.hv,"rows":rows,
                "A":format!("{:?}",cores[0]),"B":format!("{:?}",cores[1]),
                "ratio_B_over_A":mean.exp(),"ci95":[(mean-half).exp(),(mean+half).exp()],
                "blocks":6,"discard":1,"df":4,"graph":false,"synthetic":true,
            })
        );
    }
    println!("PASS GDN_DECISION completed_cells=14 graph=false synthetic=true");
    Ok(())
}
