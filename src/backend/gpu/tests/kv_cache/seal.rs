use super::*;

#[test]
fn compact_binding_rejects_wrong_geometry_and_alignment() -> Result<()> {
    let view = CacheView {
        k_code: 256,
        v_code: 512,
        k_stats: 768,
        v_stats: 1024,
        k_ring: 1280,
        v_ring: 1536,
        cursor: 1792,
        capacity: 16640,
        ring: crate::generate::kv::RING_TOKENS as i32,
    };
    view.validate(16640, 4)?;
    assert!(
        CacheView {
            ring: view.ring - 1,
            ..view
        }
        .validate(16640, 4)
        .is_err()
    );
    assert!(
        CacheView {
            k_stats: 769,
            ..view
        }
        .validate(16640, 4)
        .is_err()
    );
    assert!(view.validate(16640, 0).is_err());
    assert!(
        view.validate(16640, crate::generate::mtp::MAX_VERIFY_ROWS as u32 + 1)
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "GPU window required"]
fn kv_cache_k_seal_exact_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let fault = std::env::var_os("FF_TEST_K_SEAL_NAN").is_some();
    if !fault {
        let child = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                concat!(module_path!(), "::kv_cache_k_seal_exact_gpu")
                    .split_once("::")
                    .expect("test crate module")
                    .1,
                "--include-ignored",
                "--nocapture",
            ])
            .env("FF_TEST_K_SEAL_NAN", "1")
            .output()?;
        ensure!(
            child.status.success()
                && String::from_utf8_lossy(&child.stdout).contains("K_SEAL_NONFINITE_TRAP"),
            "K seal nonfinite control failed: {:?}",
            child.status
        );
    }
    let d = Device::new(0)?;
    let s = &d.stream;
    let pack = cubin::module(&d.ctx, "tcmqa_d256")?.load_function("kv_cache_pack")?;
    use cudarc::driver::sys::CUfunction_attribute as F;
    ensure!(
        pack.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? == 0
            && pack.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)? >= 2,
        "K seal resource gate"
    );
    let cap = 2304usize;
    let ring = cap.min(crate::generate::kv::RING_TOKENS);
    let layout = KvFormat::Affine8.layout(cap, 4, 256)?;
    let val = |h: usize, r: usize, c: usize| match c {
        0 => -0f32,
        1 => 1.0,
        2 => -1.5,
        _ => (((h * 13 + r * 61 + c * 43) % 251) as f32 - 125.) * 0.5,
    };
    for full in [true, false] {
        let pitch = if full { cap } else { ring };
        let mut src = vec![0u16; 4 * pitch * 256];
        for h in 0..4 {
            for r in 0..128 {
                for c in 0..256 {
                    let v = if fault && (h, r, c) == (1, 57, 43) {
                        f32::NAN
                    } else {
                        val(h, r, c)
                    };
                    src[(h * pitch + r) * 256 + c] = if d.info.arch.fp16_stored_half() {
                        half::f16::from_f32(v).to_bits()
                    } else {
                        bf16::from_f32(v).to_bits()
                    };
                }
            }
        }
        let input = s.clone_htod(&src)?;
        let zeros = s.alloc_zeros::<u16>(src.len())?;
        for end in [2175, 2176, 2177] {
            let kc = s.alloc_zeros::<u8>(layout.codes)?;
            let vc = s.alloc_zeros::<u8>(layout.codes)?;
            let ks = s.alloc_zeros::<f32>(layout.k_stats)?;
            let vs = s.alloc_zeros::<f32>(layout.v_stats)?;
            let cur = s.alloc_zeros::<i32>(4)?;
            let meta = s.clone_htod(&[end, 1, end, 0])?;
            let xp = input.device_ptr(s).0;
            let zp = zeros.device_ptr(s).0;
            let b = CacheView {
                k_code: kc.device_ptr(s).0,
                v_code: vc.device_ptr(s).0,
                k_stats: ks.device_ptr(s).0,
                v_stats: vs.device_ptr(s).0,
                k_ring: xp,
                v_ring: zp,
                cursor: cur.device_ptr(s).0,
                capacity: cap as i32,
                ring: ring as i32,
            };
            unsafe {
                s.launch_builder(&pack)
                    .arg(&b)
                    .arg(&(if full { xp } else { 0 }))
                    .arg(&(if full { zp } else { 0 }))
                    .arg(&meta)
                    .arg(&1i32)
                    .launch(LaunchConfig {
                        grid_dim: (1, 4, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            let sync = s.synchronize();
            if fault && end == 2176 {
                let err = sync.expect_err("nonfinite K was accepted");
                assert!(
                    format!("{err:?}").contains("LAUNCH_FAILED")
                        || format!("{err:?}").contains("ILLEGAL_INSTRUCTION")
                );
                println!("K_SEAL_NONFINITE_TRAP");
                std::process::exit(0);
            }
            sync?;
            let codes = s.clone_dtoh(&kc)?;
            let stats = s.clone_dtoh(&ks)?;
            if end == 2175 {
                assert!(codes.iter().all(|&v| v == 0) && stats.iter().all(|&v| v == 0.));
                continue;
            }
            let mut moved = 0;
            for h in 0..4 {
                for c in 0..256 {
                    let v: Vec<_> = (0..128).map(|r| bf16::from_f32(val(h, r, c))).collect();
                    let (expected, params) = affine_codes(&v);
                    let at = 2 * (h * cap.div_ceil(128) * 256 + c);
                    assert_eq!(stats[at].to_bits(), params[0].to_bits());
                    assert_eq!(stats[at + 1].to_bits(), params[1].to_bits());
                    for (r, code) in expected.into_iter().enumerate() {
                        let row = (h * cap + r) * 256;
                        assert_eq!(codes[row + c], code);
                        moved += usize::from(codes[row + (c ^ 1)] != code);
                    }
                }
            }
            ensure!(moved > 0, "K channel displacement control");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA for full and ring affine KV sealing"]
fn affine_v_seal_matches_row_codes_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let cap = 2304usize;
    let end = 2176usize;
    let model = crate::model_spec::ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../../../tests/data/q38-config.json"))?,
        &Value::Null,
    )?;
    let model = crate::generate::mtp::component_spec(&model)?;
    let physical = |v: bf16| {
        if device.info.arch.fp16_stored_half() {
            bf16::from_bits(half::f16::from_f32(v.to_f32()).to_bits())
        } else {
            v
        }
    };
    let value = |h: usize, p: usize, d: usize| {
        bf16::from_f32(match (p % 7, d % 64) {
            (0, _) => -0.0,
            (1, _) => 1.25,
            (_, 0) => 0.0,
            (_, 1) => 255.0,
            (_, 2) => 0.5,
            (_, 3) => 1.5,
            _ => ((h * 41 + p * 23 + d * 37) % 251) as f32,
        })
    };
    let source = |shift: usize| {
        (0..4 * cap * 256)
            .map(|i| {
                physical(value(
                    i / (cap * 256),
                    i / 256 % cap,
                    (i % 256 + shift) % 256,
                ))
            })
            .collect::<Vec<_>>()
    };
    let k = s.clone_htod(&source(17))?;
    let v = s.clone_htod(&source(0))?;
    let mut full = StateStore::new_with_format(&model, cap, KvFormat::Affine8, s)?;
    full.set_sequence(s, 0, end as u32, end as u32)?;
    let kv = &full.kv[0];
    let c = kv.compact.as_ref().context("missing compact KV")?;
    c.finish(
        c.view(&kv.k, &kv.v, s),
        full.seq_ref(s)?,
        Some((&k, &v, end)),
        true,
        s,
    )?;
    let reference = CommittedKv::capture(kv, end, s)?;
    let mut ring = StateStore::new_with_format(&model, cap, KvFormat::Affine8, s)?;
    let kv = &mut ring.kv[0];
    let pitch = reference.layout.ring;
    for (src, dst) in [(&k, &mut kv.k), (&v, &mut kv.v)] {
        for h in 0..4 {
            s.memcpy_dtod(
                &src.slice(h * cap * 256..(h * cap + end) * 256),
                &mut dst.slice_mut(h * pitch * 256..(h * pitch + end) * 256),
            )?;
        }
    }
    ring.set_sequence(s, end as u32, 1, 1)?;
    ring.compact_commit(s, true)?;
    assert_eq!(reference.differences(&ring.kv[0], s)?, 0);
    let mut rotated_differences = 0;
    for h in 0..4 {
        for p in 0..crate::generate::kv::GROUP_TOKENS {
            let values: Vec<_> = (0..256).map(|d| value(h, p, d)).collect();
            let (codes, stats) = affine_codes(&values);
            let row = h * cap + p;
            let at = row * 256;
            assert_eq!(&reference.codes[1][at..at + 256], codes.as_slice());
            assert_eq!(reference.stats[1][2 * row].to_bits(), stats[0].to_bits());
            assert_eq!(
                reference.stats[1][2 * row + 1].to_bits(),
                stats[1].to_bits()
            );
            rotated_differences += (0..256)
                .filter(|&d| codes[d] != reference.codes[1][at + (d ^ 1)])
                .count();
        }
    }
    assert!(rotated_differences > 0);
    Ok(())
}

#[test]
#[ignore = "local GPU window required"]
fn kv_cache_five_row_wrap_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let cap = 16640;
    let prefix = 4095;
    let rows = crate::generate::mtp::MAX_VERIFY_ROWS;
    ensure!(rows == 5, "five-row regression geometry changed");
    let spec = crate::model_spec::ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../../../tests/data/q38-config.json"))?,
        &Value::Null,
    )?;
    ensure!(
        spec.kv_heads == 4 && spec.head_dim == 256,
        "Qwen KV geometry"
    );
    let spec = crate::generate::mtp::component_spec(&spec)?;
    let values = |shift: usize| {
        (0..4 * cap * 256)
            .map(|i| {
                let d = i % 256;
                let p = i / 256 % cap;
                let h = i / (256 * cap);
                bf16::from_f32(((p * 17 + d * 29 + h * 43 + shift) % 251) as f32 / 64.0 - 2.0)
            })
            .collect::<Vec<_>>()
    };
    let mut k_src = s.clone_htod(&values(3))?;
    let v_src = s.clone_htod(&values(19))?;
    let mut state = StateStore::new_with_format(&spec, cap, KvFormat::Affine8, s)?;
    state.set_sequence(s, 0, prefix as u32, prefix as u32)?;
    let kv = &state.kv[0];
    let c = kv.compact.as_ref().context("compact wrap cache missing")?;
    let cache = c.view(&kv.k, &kv.v, s);
    c.finish(
        cache,
        state.seq_ref(s)?,
        Some((&k_src, &v_src, prefix)),
        true,
        s,
    )?;
    let before = CommittedKv::capture(kv, prefix, s)?;
    let mut split = StateStore::new_with_format(&spec, cap, KvFormat::Affine8, s)?;
    let mut transfer = unsafe { device.ctx.alloc_pinned_with_flags::<u8>(1 << 20, 0)? };
    let append = |store: &mut StateStore,
                  begin: usize,
                  end: usize,
                  k: &CudaSlice<bf16>,
                  v: &CudaSlice<bf16>|
     -> Result<()> {
        let count = end - begin;
        store.set_sequence(s, begin as u32, count as u32, count as u32)?;
        let kv = &store.kv[0];
        let c = kv.compact.as_ref().context("split compact cache missing")?;
        c.finish(
            c.view(&kv.k, &kv.v, s),
            store.seq_ref(s)?,
            Some((k, v, count)),
            true,
            s,
        )
    };
    append(&mut split, 0, prefix, &v_src, &k_src)?;
    split.reset(s)?;
    let mut begin = 0;
    for end in [63, 64, 127, 255, 2176, 2245] {
        append(&mut split, begin, end, &k_src, &v_src)?;
        begin = end;
    }
    let mut restored = StateStore::new_with_format(&spec, cap, KvFormat::Affine8, s)?;
    for start in (0..begin).step_by(256) {
        let span = start..begin.min(start + 256);
        let payload =
            split.kv[0].compact_prefix_block(span.clone(), begin, s, &mut transfer, None)?;
        restored.kv[0].compact_prefix_block(span, begin, s, &mut transfer, Some(&payload))?;
    }
    restored.set_sequence(s, begin as u32, 1, 1)?;
    let kv = &restored.kv[0];
    let c = kv
        .compact
        .as_ref()
        .context("restored compact cache missing")?;
    c.cursor_mode(c.view(&kv.k, &kv.v, s), restored.seq_ref(s)?, 2, s)?;
    let sink = s.clone_dtoh(&k_src.slice(..1))?;
    s.memcpy_htod(&[bf16::from_f32(47.0)], &mut k_src.slice_mut(..1))?;
    append(&mut restored, begin, prefix, &k_src, &v_src)?;
    s.memcpy_htod(&sink, &mut k_src.slice_mut(..1))?;
    assert_eq!(before.differences(&restored.kv[0], s)?, 0);
    state = restored;
    let kv = &state.kv[0];
    let c = kv.compact.as_ref().context("compact wrap cache missing")?;
    let cache = c.view(&kv.k, &kv.v, s);
    let k_full = s.alloc_zeros::<bf16>(4 * cap * 256)?;
    let v_full = s.alloc_zeros::<bf16>(4 * cap * 256)?;
    state.set_sequence(s, prefix as u32, rows as u32, rows as u32)?;
    let kv = &state.kv[0];
    let c = kv.compact.as_ref().context("compact wrap cache missing")?;
    c.dequant_prefix(cache, state.seq_ref(s)?, &k_full, &v_full, prefix, s)?;
    let projection = |shift: usize| {
        (0..rows * 1024)
            .map(|i| bf16::from_f32(((i * 31 + shift) % 257) as f32 / 128.0 - 1.0))
            .collect::<Vec<_>>()
    };
    let k = s.clone_htod(&projection(11))?;
    let v = s.clone_htod(&projection(23))?;
    let module = cubin::module(&device.ctx, "tcmqa_d256")?;
    let writer = module.load_function("tcmqa_d256_write_ring")?;
    let scatter_k = module.load_function("tcmqa_d256_rope_k_scatter")?;
    let scatter_v = module.load_function("tcmqa_d256_v_scatter")?;
    let meta = state.seq_ref(s)?.ptr;
    let (kp, vp) = (k.device_ptr(s).0, v.device_ptr(s).0);
    let (kf, vf) = (k_full.device_ptr(s).0, v_full.device_ptr(s).0);
    let (stride, head, dim, axes) = (1024i32, (cap * 256) as i32, 256i32, 0u64);
    let write_rows = || -> Result<()> {
        unsafe {
            s.launch_builder(&writer)
                .arg(&kp)
                .arg(&vp)
                .arg(&meta)
                .arg(&axes)
                .arg(&stride)
                .arg(&stride)
                .arg(&cache)
                .launch(flat(rows * 1024))?;
            s.launch_builder(&scatter_k)
                .arg(&kp)
                .arg(&kf)
                .arg(&meta)
                .arg(&stride)
                .arg(&head)
                .arg(&dim)
                .launch(flat(rows * 1024))?;
            s.launch_builder(&scatter_v)
                .arg(&vp)
                .arg(&vf)
                .arg(&meta)
                .arg(&stride)
                .arg(&head)
                .arg(&dim)
                .launch(flat(rows * 1024))?;
        }
        Ok(())
    };
    write_rows()?;
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let launches = write_rows();
    let graph = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
    launches?;
    let graph = graph?.context("empty five-row writer graph")?;
    graph.launch()?;
    let q = s.clone_htod(
        &(0..rows * 6144)
            .map(|i| bf16::from_f32(((i * 7) % 251) as f32 / 512.0 - 0.25))
            .collect::<Vec<_>>(),
    )?;
    let core = Core {
        device: &device,
        q: &q,
        k: &kv.k,
        v: &kv.v,
        compact: Some(cache),
    };
    let eager = core.run(prefix, rows as u32, 0, false)?;
    let actual = core.run(prefix, rows as u32, 0, true)?;
    let expected = Core {
        device: &device,
        q: &q,
        k: &k_full,
        v: &v_full,
        compact: None,
    }
    .run(prefix, rows as u32, 0, true)?;
    let attention_differences = actual
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    state.set_sequence(s, (prefix + rows) as u32, 1, rows as u32)?;
    state.compact_commit(s, true)?;
    let committed_differences = before.differences(&state.kv[0], s)?;
    let graph_differences = eager
        .iter()
        .zip(&actual)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let different = attention_differences + committed_differences + graph_differences;
    let verdict = if different == 0 { "PASS" } else { "DEFECT" };
    println!(
        "T24_KV_FIVE_ROW_WRAP {verdict} prefix={prefix} rows={rows} attention_differences={attention_differences} committed_differences={committed_differences} graph_differences={graph_differences}"
    );
    ensure!(different == 0, "five-row KV wrap DEFECT");
    Ok(())
}

#[test]
#[ignore = "requires CUDA for compact cache module accounting"]
fn compact_kernels_load_once_per_store_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let spec = crate::model_spec::ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../../../tests/data/q38-config.json"))?,
        &Value::Null,
    )?;
    let component = crate::generate::mtp::component_spec(&spec)?;
    let other = StateStore::new_with_format(&component, 64, KvFormat::Affine8, s)?;
    cudarc::driver::profiler_start()?;
    let result = StateStore::new_with_format(&spec, 64, KvFormat::Affine8, s);
    cudarc::driver::profiler_stop()?;
    let mut store = result?;
    assert_eq!(store.kv.len(), 16);
    store.set_sequence(s, 7, 1, 1)?;
    let kv = &store.kv[0];
    let first = kv.compact.as_ref().context("missing compact layer")?;
    first.cursor_mode(first.view(&kv.k, &kv.v, s), store.seq_ref(s)?, 2, s)?;
    assert_eq!(s.clone_dtoh(&first.cursor)?, [7, 0, 0, 0]);
    for kv in store.kv.iter().skip(1).chain(&other.kv) {
        let c = kv.compact.as_ref().context("missing other compact layer")?;
        assert_eq!(s.clone_dtoh(&c.cursor)?, [0; 4]);
        assert_ne!(first.k_code.device_ptr(s).0, c.k_code.device_ptr(s).0);
    }
    Ok(())
}
