use super::*;

fn checkpoint_rejected_prefixes(device: &Device) -> Result<()> {
    let root = serde_json::from_str(include_str!(
        "../../../../../tests/data/minicpm-config.json"
    ))?;
    let spec = crate::model_spec::ModelSpec::minicpm(
        &root,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let capacity = 37;
    let rows = 16;
    let stream = &device.stream;
    let mut state =
        crate::backend::gpu::engine::mixer_state::StateStore::new(&spec, capacity, stream)?;
    let token = stream.clone_htod(&[97u32])?;
    let mut checkpoint = crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
        &state, &spec, rows, stream,
    )?;
    let gdn = crate::plan::op_contract::GdnSpec::from_model(&spec)?;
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
            Ok(crate::backend::gpu::engine::mixer_state::GdnState {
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
    let planned = crate::generate::mtp::checkpoint_bytes(&spec, rows)?
        + gdn.image_bytes()? as usize * state.gdn.len() * (rows - 1);
    ensure!(
        bytes == planned,
        "checkpoint/prefix allocation={bytes} differs from planned={planned}"
    );
    let upload_gdn =
        |state: &mut crate::backend::gpu::engine::mixer_state::StateStore, row| -> Result<()> {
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
    let upload = |state: &mut crate::backend::gpu::engine::mixer_state::StateStore,
                  values: &[bf16]|
     -> Result<()> {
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
        for accepted in [0, 1, rows / 2, rows] {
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
    let dense = crate::backend::gpu::profile::Range::new(true, c"q38_state_checkpoint_dense");
    let s = &d.stream;
    let root: serde_json::Value =
        serde_json::from_str(include_str!("../../../../../tests/data/q38-config.json"))?;
    let spec = crate::model_spec::ModelSpec::qwen(&root, &serde_json::Value::Null)?;
    let mut state = crate::backend::gpu::engine::mixer_state::StateStore::new(&spec, 32, s)?;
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
    let mut checkpoint =
        crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(&state, &spec, 1, s)?;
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
    let advance =
        crate::backend::gpu::cubin::module(&d.ctx, "q38_common")?.load_function("q38_advance")?;
    let seq = state.seq_ref(s)?;
    let null = 0u64;
    let graph = crate::backend::gpu::testing::capture(s, || {
        unsafe {
            s.launch_builder(&advance)
                .arg(&seq.ptr)
                .arg(&null)
                .arg(&null)
                .launch(crate::backend::gpu::ops::common::grid(1, 1))
        }
        .context("q38_advance launch")?;
        Ok(())
    })?;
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
    let common = crate::backend::gpu::cubin::module(&d.ctx, "q38_common")?;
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
                .launch(crate::backend::gpu::ops::common::grid(1, 1))?;
        }
        ensure!(
            s.clone_dtoh(&flag.slice(7..8))? == [0x8000_0000],
            "device sequence field {field} escaped validation"
        );
        damaged_controls += 1;
    }
    let mut staged = s.clone_htod(&[u32::MAX; 8])?;
    let mut axes = s.clone_htod(&[-9i32; 24])?;
    for rows in [1usize, 4] {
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
                .launch(crate::backend::gpu::ops::common::flat(rows))?;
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
                .launch(crate::backend::gpu::ops::common::flat(1))?;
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
                .launch(crate::backend::gpu::ops::common::flat(rows))?;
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
    use crate::backend::gpu::ops::common::GeluMode;
    use half::f16;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let store = |v: f32| {
        if fp16 {
            bf16::from_bits(f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let store_f64 = |v: f64| {
        if fp16 {
            bf16::from_bits(f16::from_f64(v).to_bits())
        } else {
            bf16::from_f64(v)
        }
    };
    // A nonzero mean distinguishes LayerNorm from RMS; constant row must equal bias.
    let width = 1152usize;
    let host: Vec<_> = (0..2 * width)
        .map(|i| {
            store(if i < width {
                if i % 2 == 0 { 1.0 } else { 5.0 }
            } else {
                7.0
            })
        })
        .collect();
    let x = s.clone_htod(&host)?;
    let weight = s.clone_htod(&vec![store(0.5); width])?;
    let bias = s.clone_htod(&vec![store(0.25); width])?;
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
            store(if i >= width {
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
    let gx = s.clone_htod(&inputs.map(store))?;
    let gy = s.clone_htod(&[bf16::NAN; 8])?;
    let gv = view(&gx, s, [1, 1, 8], [8, 8, 1])?;
    let gyv = view(&gy, s, [1, 1, 8], [8, 8, 1])?;
    common
        .gate
        .gelu(s, gv, &mut TensorMut(gyv), GeluMode::Exact)?;
    let got_exact = s.clone_dtoh(&gy)?;
    ensure!(got_exact == exact.map(store_f64), "exact GELU mismatch");
    common
        .gate
        .gelu(s, gv, &mut TensorMut(gyv), GeluMode::Tanh)?;
    let got_tanh = s.clone_dtoh(&gy)?;
    let tanh = inputs.map(|v| {
        let v = f64::from(v);
        store_f64(
            0.5 * v
                * (1. + ((2. / std::f64::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh()),
        )
    });
    ensure!(
        got_tanh == tanh && got_exact[0] != got_tanh[0],
        "GELU modes not distinguished"
    );
    device.finish_upload()?;
    let graph = crate::backend::gpu::testing::capture(s, || {
        common
            .gate
            .gelu(s, gv, &mut TensorMut(gyv), GeluMode::Exact)
    })?;
    graph.launch()?;
    ensure!(s.clone_dtoh(&gy)? == got_exact, "GELU graph/eager mismatch");
    if fp16 {
        let max_half = store(65504.0);
        let mut lx = s.clone_htod(&[store(1.0); 8])?;
        let lw = s.clone_htod(&[store(32.0); 8])?;
        let lb = s.clone_htod(&[max_half; 8])?;
        let ly = s.clone_htod(&[bf16::ZERO; 8])?;
        let lxv = view(&lx, s, [1, 1, 8], [8, 8, 1])?;
        let lyv = view(&ly, s, [1, 1, 8], [8, 8, 1])?;
        let lwv = view(&lw, s, [8], [1])?;
        let lbv = view(&lb, s, [8], [1])?;
        let ln_graph = crate::backend::gpu::testing::capture(s, || {
            common
                .norm
                .layer_norm(s, lxv, lwv, lbv, &mut TensorMut(lyv), 1e-6)
        })?;
        for use_graph in [false, true] {
            let run_ln = || -> Result<()> {
                if use_graph {
                    ln_graph.launch()
                } else {
                    common
                        .norm
                        .layer_norm(s, lxv, lwv, lbv, &mut TensorMut(lyv), 1e-6)
                }
            };
            s.memcpy_htod(&[store(1.0); 8], &mut lx)?;
            run_ln()?;
            ensure!(
                s.clone_dtoh(&ly)? == [max_half; 8],
                "LayerNorm FP16 boundary mismatch"
            );
            let bad = [
                store(-1.0),
                store(1.0),
                store(-1.0),
                store(1.0),
                store(-1.0),
                store(1.0),
                store(-1.0),
                store(1.0),
            ];
            s.memcpy_htod(&bad, &mut lx)?;
            let err = run_ln().expect_err("LayerNorm FP16 overflow escaped");
            ensure!(
                format!("{err:#}").contains("q38_common FP16 output is non-finite or above 65504"),
                "unexpected LayerNorm FP16 overflow error: {err:#}"
            );
            s.memcpy_htod(&[store(1.0); 8], &mut lx)?;
            run_ln()?;
            ensure!(
                s.clone_dtoh(&ly)? == [max_half; 8],
                "LayerNorm FP16 recovery mismatch"
            );
        }
        let mut g_in = s.clone_htod(&[max_half; 8])?;
        let g_out = s.clone_htod(&[bf16::ZERO; 8])?;
        let giv = view(&g_in, s, [1, 1, 8], [8, 8, 1])?;
        let gov = view(&g_out, s, [1, 1, 8], [8, 8, 1])?;
        for mode in [GeluMode::Exact, GeluMode::Tanh] {
            let gelu_graph = crate::backend::gpu::testing::capture(s, || {
                common.gate.gelu(s, giv, &mut TensorMut(gov), mode)
            })?;
            for use_graph in [false, true] {
                let run_gelu = || -> Result<()> {
                    if use_graph {
                        gelu_graph.launch()
                    } else {
                        common.gate.gelu(s, giv, &mut TensorMut(gov), mode)
                    }
                };
                s.memcpy_htod(&[max_half; 8], &mut g_in)?;
                run_gelu()?;
                ensure!(
                    s.clone_dtoh(&g_out)? == [max_half; 8],
                    "GELU FP16 boundary mismatch"
                );
                for bits in [f16::INFINITY.to_bits(), f16::NAN.to_bits()] {
                    s.memcpy_htod(&[bf16::from_bits(bits); 8], &mut g_in)?;
                    let err = run_gelu().expect_err("non-finite GELU FP16 escaped");
                    ensure!(
                        format!("{err:#}")
                            .contains("q38_common FP16 output is non-finite or above 65504"),
                        "unexpected GELU FP16 error: {err:#}"
                    );
                }
                s.memcpy_htod(&[max_half; 8], &mut g_in)?;
                run_gelu()?;
                ensure!(
                    s.clone_dtoh(&g_out)? == [max_half; 8],
                    "GELU FP16 recovery mismatch"
                );
            }
        }
    }
    eprintln!("Q38_VISION_COMMON_PROBE LayerNorm/alias/GELU_modes/graph PASS");
    Ok(())
}
