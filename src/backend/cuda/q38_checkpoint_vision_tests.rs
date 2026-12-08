fn checkpoint_rejected_prefixes(device: &Device) -> Result<()> {
    let root = serde_json::from_str(include_str!("../../../tests/data/minicpm-config.json"))?;
    let spec = crate::model_spec::ModelSpec::minicpm(
        &root,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let capacity = 37;
    let rows = 16;
    let stream = &device.stream;
    let mut state = super::state::StateStore::new(&spec, capacity, stream)?;
    let token = stream.clone_htod(&[97u32])?;
    let mut checkpoint = super::state::StateCheckpoint::new(&state, &spec, rows, stream)?;
    let gdn = crate::op_contract::GdnSpec::from_model(&spec)?;
    let image = |layer: usize, row: usize, count: usize| {
        (0..count)
            .map(|i| {
                ((i * 17 % 251) as f32 - 125.0) / 128.0 + layer as f32 * 4.0 + row as f32 / 8.0
            })
            .collect::<Vec<_>>()
    };
    let mut prefixes = state
        .gdn
        .iter()
        .map(|live| {
            Ok(super::state::GdnState {
                s: stream.alloc_zeros((rows - 1) * live.s.len())?,
                history: stream.alloc_zeros((rows - 1) * live.history.len())?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    for (layer, (prefix, live)) in prefixes.iter_mut().zip(&state.gdn).enumerate() {
        for (images, count) in [
            (&mut prefix.s, live.s.len()),
            (&mut prefix.history, live.history.len()),
        ] {
            for row in 0..rows - 1 {
                stream.memcpy_htod(
                    &image(layer, row + 1, count),
                    &mut images.slice_mut(row * count..(row + 1) * count),
                )?;
            }
        }
    }
    let bytes = checkpoint.bytes()
        + prefixes
            .iter()
            .map(|p| (p.s.len() + p.history.len()) * size_of::<f32>())
            .sum::<usize>();
    let planned = crate::mtp::checkpoint_bytes(&spec, rows)?
        + gdn.image_bytes()? as usize * state.gdn.len() * (rows - 1);
    ensure!(
        bytes == planned,
        "checkpoint/prefix allocation={bytes} differs from planned={planned}"
    );
    let upload_gdn = |state: &mut super::state::StateStore, row| -> Result<()> {
        for (layer, live) in state.gdn.iter_mut().enumerate() {
            stream.memcpy_htod(&image(layer, row, live.s.len()), &mut live.s)?;
            stream.memcpy_htod(&image(layer, row, live.history.len()), &mut live.history)?;
        }
        Ok(())
    };
    let dim = spec.head_dim as usize;
    let elements = spec.kv_heads as usize * capacity * dim;
    let original: Vec<_> = (0..elements)
        .map(|i| bf16::from_f32(((i * 17 % 251) as f32 - 125.0) / 128.0))
        .collect();
    let verified: Vec<_> = original
        .iter()
        .map(|value| bf16::from_f32(value.to_f32() + 4.0))
        .collect();
    let upload = |state: &mut super::state::StateStore, values: &[bf16]| -> Result<()> {
        for kv in &mut state.kv {
            stream.memcpy_htod(values, &mut kv.k)?;
            stream.memcpy_htod(values, &mut kv.v)?;
        }
        Ok(())
    };
    let mut cases = 0;
    for prefix in [5, capacity - rows] {
        state.set_sequence(stream, prefix as u32, rows as u32, rows as u32)?;
        upload(&mut state, &original)?;
        upload_gdn(&mut state, 0)?;
        checkpoint.save(&state, &token, prefix, stream, None)?;
        let sequence = stream.clone_dtoh(state.sequence.as_ref().context("sequence missing")?)?;
        for accepted in 0..=rows {
            upload(&mut state, &verified)?;
            upload_gdn(&mut state, rows)?;
            checkpoint.select_prefix(&mut state, &prefixes, accepted, stream)?;
            for (layer, live) in state.gdn.iter().enumerate() {
                for buffer in [&live.s, &live.history] {
                    let expected = image(layer, accepted, buffer.len());
                    ensure!(
                        stream
                            .clone_dtoh(buffer)?
                            .iter()
                            .zip(&expected)
                            .all(|(actual, expected)| actual.to_bits() == expected.to_bits()),
                        "GDN prefix={prefix} accepted={accepted} layer={layer}"
                    );
                }
            }
            for kv in &state.kv {
                for buffer in [&kv.k, &kv.v] {
                    for (i, value) in stream.clone_dtoh(buffer)?.iter().enumerate() {
                        let position = (i / dim) % capacity;
                        let rejected = (prefix + accepted..prefix + rows).contains(&position);
                        let expected = if rejected { original[i] } else { verified[i] };
                        ensure!(
                            value.to_bits() == expected.to_bits(),
                            "rejected KV prefix={prefix} accepted={accepted} index={i} position={position}"
                        );
                    }
                }
            }
            ensure!(
                stream.clone_dtoh(state.sequence.as_ref().context("sequence missing")?)?
                    == sequence
                    && stream.clone_dtoh(&token)? == [97],
                "KV suffix restore changed sequence/token"
            );
            cases += 1;
        }
        ensure!(
            checkpoint
                .select_prefix(&mut state, &prefixes, rows + 1, stream)
                .is_err(),
            "checkpoint accepted more rows than its saved window"
        );
        upload(&mut state, &verified)?;
        upload_gdn(&mut state, rows)?;
        checkpoint.select_prefix(&mut state, &prefixes, rows / 2 + 1, stream)?;
        let wrong = stream.clone_dtoh(&state.kv[0].k)?;
        let slot = (prefix + rows / 2) * dim;
        ensure!(
            wrong[slot..slot + dim] != original[slot..slot + dim],
            "wrong accepted-prefix row escaped the KV oracle"
        );
        ensure!(
            stream.clone_dtoh(&state.gdn[0].s.slice(..64))? != image(0, rows / 2, 64),
            "wrong accepted-prefix row escaped the recurrent-state oracle"
        );
        let sub_verified = 4usize;
        upload(&mut state, &verified)?;
        upload_gdn(&mut state, sub_verified)?;
        checkpoint.restore_for_replay(&mut state, sub_verified, sub_verified, stream)?;
        ensure!(
            stream.clone_dtoh(&state.gdn[0].s)? == image(0, sub_verified, state.gdn[0].s.len())
                && stream.clone_dtoh(&state.gdn[0].history)?
                    == image(0, sub_verified, state.gdn[0].history.len()),
            "full acceptance at verified_rows < active_rows clobbered GDN state"
        );
        checkpoint.restore_for_replay(&mut state, 2, sub_verified, stream)?;
        ensure!(
            stream.clone_dtoh(&state.gdn[0].s)? == image(0, 0, state.gdn[0].s.len())
                && stream.clone_dtoh(&state.gdn[0].history)?
                    == image(0, 0, state.gdn[0].history.len()),
            "partial acceptance at verified_rows < active_rows did not restore origin GDN state"
        );
        let restored_k = stream.clone_dtoh(&state.kv[0].k)?;
        let accepted_slot = (prefix + 1) * dim;
        let rejected_slot = (prefix + 2) * dim;
        ensure!(
            restored_k[accepted_slot..accepted_slot + dim]
                == verified[accepted_slot..accepted_slot + dim]
                && restored_k[rejected_slot..rejected_slot + dim]
                    == original[rejected_slot..rejected_slot + dim],
            "partial acceptance at verified_rows < active_rows restored wrong KV range"
        );
    }
    println!(
        "PASS CHECKPOINT_PREFIX S=[15,{},{},{}] history=[15,{},{}] kv=[{},37,{}] window_rows={rows} accepted=0..16 prefixes=5,21 cases={cases} transaction_bytes={bytes} bit_mismatches=0 wrong_prefix_control=true",
        gdn.hv,
        gdn.dk,
        gdn.dv,
        gdn.conv_dim()?,
        gdn.history_width,
        spec.kv_heads,
        spec.head_dim
    );
    Ok(())
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn q38_state_checkpoint_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let d = Device::new(0)?;
    let dense = super::profile::Range::new(true, c"q38_state_checkpoint_dense");
    let s = &d.stream;
    let root: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?;
    let spec = crate::model_spec::ModelSpec::qwen(&root, &serde_json::Value::Null)?;
    let mut state = super::state::StateStore::new(&spec, 32, s)?;
    ensure!(
        state.gdn.len() == 48 && state.kv.len() == 16,
        "state mapping mismatch"
    );
    ensure!(
        state.bytes() == 48 * (3145728 + 122880) + 16 * 2 * 4 * 32 * 256 * 2 + 32,
        "state byte accounting mismatch"
    );
    state.seq_ref(s)?.validate()?;
    state.set_sequence(s, 5, 1, 1)?;
    for (i, st) in state.gdn.iter_mut().enumerate() {
        s.memcpy_htod(&vec![i as f32 + 1.0; st.s.len()], &mut st.s)?;
        s.memcpy_htod(&vec![i as f32 + 11.0; st.history.len()], &mut st.history)?;
    }
    for kv in &mut state.kv {
        s.memcpy_htod(&vec![bf16::from_f32(-2.0); kv.k.len()], &mut kv.k)?;
        s.memcpy_htod(&vec![bf16::from_f32(3.0); kv.v.len()], &mut kv.v)?;
    }
    let mut token = s.clone_htod(&[42u32])?;
    let mut checkpoint = super::state::StateCheckpoint::new(&state, &spec, 1, s)?;
    ensure!(
        checkpoint.bytes() == 48 * (3145728 + 122880) + 16 * 2 * 4 * 256 * 2 + 36,
        "checkpoint byte accounting mismatch"
    );
    ensure!(
        checkpoint.restore(&mut state, &mut token, s).is_err(),
        "empty snapshot restored"
    );
    ensure!(
        checkpoint.save(&state, &token, 4, s, None).is_err(),
        "stale host prefix accepted"
    );
    checkpoint.save(&state, &token, 5, s, None)?;
    state.reset(s)?;
    for kv in &mut state.kv {
        s.memset_zeros(&mut kv.k)?;
        s.memset_zeros(&mut kv.v)?;
    }
    s.memcpy_htod(&[99u32], &mut token)?;
    checkpoint.restore(&mut state, &mut token, s)?;
    for (i, st) in state.gdn.iter().enumerate() {
        ensure!(
            s.clone_dtoh(&st.s)?.iter().all(|&v| v == i as f32 + 1.0),
            "S state mixed across layers"
        );
        ensure!(
            s.clone_dtoh(&st.history)?
                .iter()
                .all(|&v| v == i as f32 + 11.0),
            "history state mixed across layers"
        );
    }
    for kv in &state.kv {
        for (buf, value) in [(&kv.k, -2.0f32), (&kv.v, 3.0)] {
            let got = s.clone_dtoh(buf)?;
            for (i, v) in got.iter().enumerate() {
                let position = (i / 256) % 32;
                ensure!(
                    v.to_f32() == if position == 5 { value } else { 0.0 },
                    "checkpoint wrote outside saved KV window"
                );
            }
        }
    }
    ensure!(
        s.clone_dtoh(state.sequence.as_ref().unwrap())? == [5, 1, 6, 32, 1, 0, 0, 0],
        "sequence metadata not restored"
    );
    ensure!(s.clone_dtoh(&token)? == [42], "token not restored");
    state.reset(s)?;
    for st in &state.gdn {
        ensure!(
            s.clone_dtoh(&st.s)?
                .iter()
                .chain(s.clone_dtoh(&st.history)?.iter())
                .all(|&v| v == 0.0),
            "reset retained GDN state"
        );
    }
    ensure!(
        s.clone_dtoh(state.sequence.as_ref().unwrap())? == [0, 1, 1, 32, 1, 0, 0, 0],
        "reset metadata mismatch"
    );
    // Decode metadata advances on the device, including across repeated replays.
    state.set_sequence(s, 5, 1, 1)?;
    let advance = super::cubin::module(&d.ctx, "q38_common")?.load_function("q38_advance")?;
    let seq = state.seq_ref(s)?;
    let null = 0u64;
    use cudarc::driver::PushKernelArg;
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let launched = unsafe {
        s.launch_builder(&advance)
            .arg(&seq.ptr)
            .arg(&null)
            .arg(&null)
            .launch(super::ops::grid(1, 1))
    };
    let captured = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
    launched?;
    let graph = captured?.ok_or_else(|| anyhow::anyhow!("empty metadata graph"))?;
    for prefix in [6, 7, 8] {
        graph.launch()?;
        ensure!(
            s.clone_dtoh(state.sequence.as_ref().unwrap())?
                == [prefix, 1, prefix + 1, 32, 1, 0, 0, 0],
            "graph reused stale sequence prefix"
        );
    }
    checkpoint.restore(&mut state, &mut token, s)?;
    ensure!(
        s.clone_dtoh(state.sequence.as_ref().unwrap())? == [5, 1, 6, 32, 1, 0, 0, 0],
        "checkpoint did not restore graph-mutated metadata"
    );
    let common = super::cubin::module(&d.ctx, "q38_common")?;
    let check = common.load_function("q38_sequence_check")?;
    let stage = common.load_function("q38_stage_inputs")?;
    let mut flag = s.alloc_zeros::<u32>(8)?;
    let flag_view = view(&flag, s, [8], [1])?;
    let flag_ptr = flag_view.element_ptr(7)?;
    checkpoint.save(&state, &token, 4, s, Some((&check, flag_view)))?;
    ensure!(
        s.clone_dtoh(&flag.slice(7..8))? == [0x8000_0000],
        "device checkpoint accepted a stale prefix"
    );
    s.memset_zeros(&mut flag)?;
    checkpoint.save(&state, &token, 5, s, Some((&check, flag_view)))?;
    ensure!(
        s.clone_dtoh(&flag.slice(7..8))? == [0],
        "valid device checkpoint rejected"
    );
    let mut damaged_controls = 1;
    for field in 0..8 {
        let mut values = [5i32, 1, 6, 32, 1, 0, 0, 0];
        values[field] = match field {
            0 => 4,
            1 => 0,
            2 => 7,
            3 => 31,
            4 => 0,
            _ => 1,
        };
        s.memcpy_htod(
            &values,
            state.sequence.as_mut().context("sequence missing")?,
        )?;
        s.memset_zeros(&mut flag)?;
        unsafe {
            s.launch_builder(&check)
                .arg(&seq.ptr)
                .arg(&5i32)
                .arg(&32i32)
                .arg(&1i32)
                .arg(&flag_ptr)
                .launch(super::ops::grid(1, 1))?;
        }
        ensure!(
            s.clone_dtoh(&flag.slice(7..8))? == [0x8000_0000],
            "device sequence field {field} escaped validation"
        );
        damaged_controls += 1;
    }
    let mut staged = s.clone_htod(&[u32::MAX; 8])?;
    let mut axes = s.clone_htod(&[-9i32; 24])?;
    for rows in 1..=4usize {
        let values: Vec<_> = (0..rows).map(|i| (i * 97 + 13) as u32).collect();
        let mut source_values = vec![u32::MAX];
        source_values.extend_from_slice(&values);
        let source = s.clone_htod(&source_values)?;
        let source_ptr = view(&source, s, [(rows + 1) as u32], [1])?.element_ptr(1)?;
        s.memcpy_htod(&[u32::MAX; 8], &mut staged)?;
        s.memcpy_htod(&[-9i32; 24], &mut axes)?;
        s.memset_zeros(&mut flag)?;
        unsafe {
            s.launch_builder(&stage)
                .arg(&source_ptr)
                .arg(&mut staged)
                .arg(&mut axes)
                .arg(&seq.ptr)
                .arg(&(rows as u32))
                .arg(&5i32)
                .arg(&32i32)
                .arg(&248320u32)
                .arg(&flag_ptr)
                .launch(super::ops::flat(rows))?;
        }
        let ids = s.clone_dtoh(&staged)?;
        ensure!(
            ids[..rows] == values && ids[rows..].iter().all(|&t| t == u32::MAX),
            "staged ID extent/tail mismatch"
        );
        let got = s.clone_dtoh(&axes)?;
        ensure!(
            got[..3 * rows]
                == (0..rows)
                    .flat_map(|i| [6 + i as i32; 3])
                    .collect::<Vec<_>>()
                && got[3 * rows..].iter().all(|&v| v == -9),
            "staged RoPE axes/tail mismatch"
        );
        ensure!(
            s.clone_dtoh(state.sequence.as_ref().context("sequence missing")?)?
                == [5, rows as i32, 5 + rows as i32, 32, 1, 0, 0, 0],
            "staged sequence mismatch"
        );
        ensure!(
            s.clone_dtoh(&flag.slice(7..8))? == [0],
            "valid staged input rejected"
        );
        let bad = s.clone_htod(&[248320u32])?;
        unsafe {
            s.launch_builder(&stage)
                .arg(&bad)
                .arg(&mut staged)
                .arg(&mut axes)
                .arg(&seq.ptr)
                .arg(&1u32)
                .arg(&5i32)
                .arg(&32i32)
                .arg(&248320u32)
                .arg(&flag_ptr)
                .launch(super::ops::flat(1))?;
        }
        ensure!(
            s.clone_dtoh(&flag.slice(7..8))? == [0x4000_0000] && s.clone_dtoh(&staged)?[0] == 0,
            "invalid device ID was not quarantined"
        );
        unsafe {
            s.launch_builder(&stage)
                .arg(&source_ptr)
                .arg(&mut staged)
                .arg(&mut axes)
                .arg(&seq.ptr)
                .arg(&(rows as u32))
                .arg(&5i32)
                .arg(&32i32)
                .arg(&248320u32)
                .arg(&flag_ptr)
                .launch(super::ops::flat(rows))?;
        }
        ensure!(
            s.clone_dtoh(&flag.slice(7..8))? == [0x4000_0000],
            "device input error flag was cleared"
        );
        damaged_controls += 1;
    }
    let count = 3 * spec.hidden as usize;
    let mut values: Vec<_> = (0..count + 16)
        .map(|i| {
            if i < count {
                bf16::from_f32((i % 131) as f32 * 0.03125)
            } else {
                bf16::NAN
            }
        })
        .collect();
    let mut hidden = s.clone_htod(&values)?;
    let ops = Ops::new(&d.ctx)?;
    let hidden_view = view(&hidden, s, [3, spec.hidden], [u64::from(spec.hidden), 1])?;
    s.memset_zeros(&mut flag)?;
    ops.finite(s, hidden_view, flag_view)?;
    ensure!(
        s.clone_dtoh(&flag.slice(7..8))? == [0],
        "finite check read inactive hidden tail"
    );
    values[count - 1] = bf16::NAN;
    s.memcpy_htod(&values, &mut hidden)?;
    ops.finite(s, hidden_view, flag_view)?;
    ensure!(
        s.clone_dtoh(&flag.slice(7..8))? == [1],
        "finite check missed the last active hidden element"
    );
    damaged_controls += 1;
    let short_flag = s.clone_htod(&[0x1357u32, 0])?;
    let short_view = view(&short_flag, s, [2], [1])?;
    values[count - 1] = bf16::from_f32(0.5);
    s.memcpy_htod(&values, &mut hidden)?;
    ops.finite(s, hidden_view, short_view)?;
    ensure!(
        s.clone_dtoh(&short_flag)? == [0x1357, 0],
        "finite check wrote outside bootstrap status word"
    );
    values[count - 1] = bf16::NAN;
    s.memcpy_htod(&values, &mut hidden)?;
    ops.finite(s, hidden_view, short_view)?;
    ensure!(
        s.clone_dtoh(&short_flag)? == [0x1357, 1],
        "finite check missed bootstrap status word"
    );
    damaged_controls += 1;
    eprintln!(
        "Q38_MTP_DEVICE_BOUNDARY_PASS staged_shapes=4 hidden_shape=[3,{}] damaged_controls={damaged_controls} sticky_status=true source_word_offset=1 status_word_offsets=[1,7]",
        spec.hidden
    );
    eprintln!(
        "Q38_STATE_PROBE mapping/byte_accounting/nonzero_prefix/S/history/KV_window/token/reset/repeated_metadata_graph PASS"
    );
    drop(dense);
    checkpoint_rejected_prefixes(&d)?;
    Ok(())
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn q38_vision_common_gpu() -> Result<()> {
    use super::{linear::LinearBiasMode, ops::GeluMode};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let ops = Ops::new(&device.ctx)?;
    let closure = Rc::new(Closure::new(false, "explicit common-op probe".into()));
    let mut blas = Blas::new(&device, &ops, &std::env::temp_dir(), closure)?;
    // A nonzero mean distinguishes LayerNorm from RMS; constant row must equal bias.
    let width = 1152usize;
    let host: Vec<_> = (0..2 * width)
        .map(|i| {
            bf16::from_f32(if i < width {
                if i % 2 == 0 { 1.0 } else { 5.0 }
            } else {
                7.0
            })
        })
        .collect();
    let x = s.clone_htod(&host)?;
    let weight = s.clone_htod(&vec![bf16::from_f32(0.5); width])?;
    let bias = s.clone_htod(&vec![bf16::from_f32(0.25); width])?;
    let out = s.clone_htod(&vec![bf16::NAN; 2 * width])?;
    let xv = view(&x, s, [2, 1, width as u32], [width as u64, width as u64, 1])?;
    let yv = view(
        &out,
        s,
        [2, 1, width as u32],
        [width as u64, width as u64, 1],
    )?;
    let wv = view(&weight, s, [width as u32], [1])?;
    let bv = view(&bias, s, [width as u32], [1])?;
    common
        .norm
        .layer_norm(s, xv, wv, bv, &mut TensorMut(yv), 1e-6)?;
    let expected: Vec<_> = (0..2 * width)
        .map(|i| {
            bf16::from_f32(if i >= width {
                0.25
            } else if i % 2 == 0 {
                -0.25
            } else {
                0.75
            })
        })
        .collect();
    ensure!(
        s.clone_dtoh(&out)? == expected,
        "LayerNorm affine/centered variance mismatch"
    );
    common
        .norm
        .layer_norm(s, xv, wv, bv, &mut TensorMut(xv), 1e-6)?;
    ensure!(s.clone_dtoh(&x)? == expected, "in-place LayerNorm mismatch");
    // erf gold values use the mathematical CDF, not the device tanh approximation.
    let inputs = [-3f32, -2., -1., 0., 1., 2., 3., 0.5];
    let exact = [
        -0.00404969409489031,
        -0.04550026389635842,
        -0.15865525393145707,
        0.,
        0.8413447460685429,
        1.9544997361036416,
        2.99595030590511,
        0.34573123063700656,
    ];
    let gx = s.clone_htod(&inputs.map(bf16::from_f32))?;
    let gy = s.clone_htod(&[bf16::NAN; 8])?;
    let gv = view(&gx, s, [1, 1, 8], [8, 8, 1])?;
    let gyv = view(&gy, s, [1, 1, 8], [8, 8, 1])?;
    common
        .gate
        .gelu(s, gv, &mut TensorMut(gyv), GeluMode::Exact)?;
    let got_exact = s.clone_dtoh(&gy)?;
    ensure!(
        got_exact == exact.map(bf16::from_f64),
        "exact GELU mismatch"
    );
    common
        .gate
        .gelu(s, gv, &mut TensorMut(gyv), GeluMode::Tanh)?;
    let got_tanh = s.clone_dtoh(&gy)?;
    let tanh = inputs.map(|v| {
        let v = f64::from(v);
        bf16::from_f64(
            0.5 * v
                * (1. + ((2. / std::f64::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh()),
        )
    });
    ensure!(
        got_tanh == tanh && got_exact[0] != got_tanh[0],
        "GELU modes not distinguished"
    );
    // 1.0078125^2 - 1.015625 = 2^-14 before BF16 rounding; after-round add is zero.
    let mut wh = vec![bf16::ZERO; 32 * 128];
    for row in 0..32 {
        wh[row * 128] = bf16::from_f32(1.0078125);
    }
    let mut xh = vec![bf16::ZERO; 2 * 128];
    xh[0] = bf16::from_f32(1.0078125);
    xh[128] = xh[0];
    let lw = s.clone_htod(&wh)?;
    let lx = s.clone_htod(&xh)?;
    let lb = s.clone_htod(&[bf16::from_f32(-1.015625); 32])?;
    let ly = s.clone_htod(&[bf16::NAN; 64])?;
    let lwv = view(&lw, s, [32, 128], [128, 1])?;
    let lxv = view(&lx, s, [2, 128], [128, 1])?;
    let lbv = view(&lb, s, [32], [1])?;
    let lyv = view(&ly, s, [2, 32], [32, 1])?;
    for (mode, expected) in [
        (
            LinearBiasMode::BeforeOutputRound,
            bf16::from_f32(2f32.powi(-14)),
        ),
        (LinearBiasMode::AfterOutputRound, bf16::ZERO),
    ] {
        blas.prepare_biased(2, 32, 128, lbv, mode)?;
        blas.linear_biased(lwv, lbv, lxv, &mut TensorMut(lyv), mode)?;
        ensure!(
            s.clone_dtoh(&ly)?.iter().all(|v| *v == expected),
            "bias rounding mode {mode:?} mismatch"
        );
    }
    // Prepared descriptors and common ops must capture without setup or allocation.
    device.finish_upload()?;
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let launches = (|| -> Result<()> {
        common
            .gate
            .gelu(s, gv, &mut TensorMut(gyv), GeluMode::Exact)?;
        blas.linear_biased(
            lwv,
            lbv,
            lxv,
            &mut TensorMut(lyv),
            LinearBiasMode::BeforeOutputRound,
        )
    })();
    let captured = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
    launches?;
    let graph = captured?.ok_or_else(|| anyhow::anyhow!("empty common-op graph"))?;
    graph.launch()?;
    ensure!(s.clone_dtoh(&gy)? == got_exact, "GELU graph/eager mismatch");
    ensure!(
        s.clone_dtoh(&ly)?
            .iter()
            .all(|v| *v == bf16::from_f32(2f32.powi(-14))),
        "bias graph/eager mismatch"
    );
    if let Some(dir) = std::env::var_os("FF_Q38_OPREF_DIR") {
        vision_opref_diagnostics(&device, &common, &mut blas, &std::path::PathBuf::from(dir))?;
    }
    eprintln!(
        "Q38_VISION_COMMON_PROBE LayerNorm/alias/GELU_modes/bias_rounding/graph PASS; reference qualification requires per-case limits"
    );
    Ok(())
}

fn vision_opref_diagnostics(
    d: &Device,
    common: &CommonOpsRef,
    blas: &mut Blas,
    dir: &std::path::Path,
) -> Result<()> {
    use super::{linear::LinearBiasMode, ops::GeluMode};
    use safetensors::tensor::TensorView;
    let s = &d.stream;
    let dump = std::env::var_os("FF_Q38_OPREF_DUMP").map(std::path::PathBuf::from);
    let selected = std::env::var("FF_Q38_OPREF_KINDS").unwrap_or_else(|_| "linear,ln,gelu".into());
    ensure!(
        !selected.is_empty()
            && selected
                .split(',')
                .all(|k| matches!(k, "linear" | "ln" | "gelu")),
        "invalid OpRef operator selection"
    );
    if let Some(path) = &dump {
        std::fs::create_dir_all(path)?;
    }
    for (kind, expected_cases) in [("linear", 8), ("ln", 10), ("gelu", 6)] {
        if !selected.split(',').any(|k| k == kind) {
            continue;
        }
        let mut outputs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let file = std::fs::File::open(dir.join(format!("opref-vision-{kind}.sm89.safetensors")))?;
        let mapped = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let tensors = safetensors::SafeTensors::deserialize(&mapped)?;
        let load = |name: &str| -> Result<Vec<bf16>> {
            let t = tensors.tensor(name)?;
            ensure!(
                t.dtype() == safetensors::Dtype::BF16,
                "OpRef tensor is not BF16: {name}"
            );
            Ok(t.data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| bf16::from_bits(u16::from_le_bytes([v[0], v[1]])))
                .collect())
        };
        let mut cases: Vec<_> = tensors
            .names()
            .iter()
            .filter_map(|n| n.strip_suffix(".x").map(str::to_owned))
            .collect();
        cases.sort();
        ensure!(
            cases.len() == expected_cases,
            "partial OpRef fixture {kind}: {} cases",
            cases.len()
        );
        for case in cases {
            let shape = tensors.tensor(&format!("{case}.x"))?.shape().to_vec();
            ensure!(
                shape.len() == 2 && shape.iter().all(|&v| v > 0),
                "OpRef must contain nonempty row matrices"
            );
            let (rows, width) = (shape[0] as u32, shape[1] as u32);
            let x = s.clone_htod(&load(&format!("{case}.x"))?)?;
            let gold = load(&format!(
                "{case}.{}",
                if kind == "linear" { "out_runtime" } else { "y" }
            ))?;
            let output_width = u32::try_from(gold.len() / rows as usize)?;
            ensure!(
                gold.len() == rows as usize * output_width as usize,
                "OpRef output shape mismatch"
            );
            let out = s.clone_htod(&vec![bf16::NAN; gold.len()])?;
            if kind == "linear" {
                let w = s.clone_htod(&load(&format!("{case}.w"))?)?;
                let b = s.clone_htod(&load(&format!("{case}.b"))?)?;
                let bias = view(&b, s, [output_width], [1])?;
                blas.prepare_biased(
                    rows,
                    output_width,
                    width,
                    bias,
                    LinearBiasMode::BeforeOutputRound,
                )?;
                blas.linear_biased(
                    view(&w, s, [output_width, width], [u64::from(width), 1])?,
                    bias,
                    view(&x, s, [rows, width], [u64::from(width), 1])?,
                    &mut TensorMut(view(
                        &out,
                        s,
                        [rows, output_width],
                        [u64::from(output_width), 1],
                    )?),
                    LinearBiasMode::BeforeOutputRound,
                )?;
                s.synchronize()?;
            } else {
                ensure!(
                    output_width == width,
                    "OpRef pointwise output width mismatch"
                );
                let xv = view(
                    &x,
                    s,
                    [rows, 1, width],
                    [u64::from(width), u64::from(width), 1],
                )?;
                let mut y = TensorMut(view(
                    &out,
                    s,
                    [rows, 1, width],
                    [u64::from(width), u64::from(width), 1],
                )?);
                if kind == "ln" {
                    let w = s.clone_htod(&load(&format!("{case}.weight"))?)?;
                    let b = s.clone_htod(&load(&format!("{case}.bias"))?)?;
                    common.norm.layer_norm(
                        s,
                        xv,
                        view(&w, s, [width], [1])?,
                        view(&b, s, [width], [1])?,
                        &mut y,
                        1e-6,
                    )?;
                    s.synchronize()?;
                } else {
                    let mode = if case.contains("gelu_exact") {
                        GeluMode::Exact
                    } else {
                        ensure!(case.contains("gelu_tanh"), "unknown GELU OpRef mode");
                        GeluMode::Tanh
                    };
                    common.gate.gelu(s, xv, &mut y, mode)?;
                }
            }
            let got = s.clone_dtoh(&out)?;
            let (max_abs, _) =
                crate::verify::max_abs_rmse(&format!("q38.opref.{kind}.{case}"), &got, &gold)?;
            let equal = got
                .iter()
                .zip(&gold)
                .filter(|(a, b)| a.to_bits() == b.to_bits())
                .count();
            if kind == "gelu" && equal != gold.len() {
                let input = s.clone_dtoh(&x)?;
                let mut seen = std::collections::BTreeSet::new();
                for ((a, b), v) in got.iter().zip(&gold).zip(input) {
                    if a.to_bits() != b.to_bits() && seen.insert(v.to_bits()) {
                        eprintln!(
                            "Q38_GELU_DIFF case={case} x={} got={} ref={} got_bits={} ref_bits={}",
                            v.to_f32(),
                            a.to_f32(),
                            b.to_f32(),
                            a.to_bits(),
                            b.to_bits()
                        );
                    }
                }
            }
            eprintln!(
                "Q38_VISION_OPREF DIAGNOSTIC kind={kind} case={case} equal={equal}/{} max_abs={max_abs:e}; acceptance requires per-case reference limits",
                gold.len()
            );
            if dump.is_some() {
                outputs.push((
                    format!("{case}.candidate"),
                    vec![rows as usize, output_width as usize],
                    got.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect(),
                ));
                if kind == "linear" {
                    let w = s.clone_htod(&load(&format!("{case}.w"))?)?;
                    let b = s.clone_htod(&load(&format!("{case}.b"))?)?;
                    let bias = view(&b, s, [output_width], [1])?;
                    blas.prepare_biased(
                        rows,
                        output_width,
                        width,
                        bias,
                        LinearBiasMode::AfterOutputRound,
                    )?;
                    blas.linear_biased(
                        view(&w, s, [output_width, width], [u64::from(width), 1])?,
                        bias,
                        view(&x, s, [rows, width], [u64::from(width), 1])?,
                        &mut TensorMut(view(
                            &out,
                            s,
                            [rows, output_width],
                            [u64::from(output_width), 1],
                        )?),
                        LinearBiasMode::AfterOutputRound,
                    )?;
                    s.synchronize()?;
                } else {
                    let xv = view(
                        &x,
                        s,
                        [rows, 1, width],
                        [u64::from(width), u64::from(width), 1],
                    )?;
                    let mut y = TensorMut(view(
                        &out,
                        s,
                        [rows, 1, width],
                        [u64::from(width), u64::from(width), 1],
                    )?);
                    if kind == "ln" {
                        let w = s.clone_htod(&load(&format!("{case}.weight"))?)?;
                        let b = s.clone_htod(&load(&format!("{case}.bias"))?)?;
                        common.norm.layer_norm(
                            s,
                            xv,
                            view(&w, s, [width], [1])?,
                            view(&b, s, [width], [1])?,
                            &mut y,
                            1.0,
                        )?;
                        s.synchronize()?;
                    } else {
                        let wrong = if case.contains("gelu_exact") {
                            GeluMode::Tanh
                        } else {
                            GeluMode::Exact
                        };
                        common.gate.gelu(s, xv, &mut y, wrong)?;
                    }
                }
                let control = s.clone_dtoh(&out)?;
                ensure!(
                    control.iter().all(|v| v.is_finite()),
                    "negative control failed to produce finite outputs"
                );
                outputs.push((
                    format!("{case}.control"),
                    vec![rows as usize, output_width as usize],
                    control
                        .iter()
                        .flat_map(|v| v.to_bits().to_le_bytes())
                        .collect(),
                ));
            }
        }
        if let Some(path) = &dump {
            let tensors = outputs
                .iter()
                .map(|(name, shape, data)| {
                    Ok((
                        name.as_str(),
                        TensorView::new(safetensors::Dtype::BF16, shape.clone(), data)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            safetensors::serialize_to_file(
                tensors,
                None,
                &path.join(format!("{kind}.safetensors")),
            )?;
            eprintln!(
                "Q38_OPREF_DUMP kind={kind} tensors={} candidate+control; numerical verdict pending frozen rules",
                outputs.len()
            );
        }
    }
    Ok(())
}
