use super::*;

#[test]
fn conditioner_resident_blocks_follow_placement() -> Result<()> {
    let layer_bytes = 975_175_680;
    let layers = [layer_bytes; 50];
    let name = |i| format!("model.language_model.layers.{i}");
    let expected = |count| (0..count).map(|i| (i, name(i))).collect::<Vec<_>>();
    for kept in [0, 19, 21] {
        let plan = crate::prefill::DensePlacement::new(&layers, None, (kept + 2) * layer_bytes, 0)?;
        assert_eq!(resident_block_names(50, Some(&plan), name), expected(kept));
        assert_eq!(plan.disk_bytes, (50 - kept) * layer_bytes);
    }
    assert_eq!(resident_block_names(50, None, name), expected(50));
    let mut mixed =
        crate::prefill::DensePlacement::new(&layers, None, 3 * layer_bytes, layer_bytes)?;
    mixed.slots.swap(0, 31);
    mixed.host.swap(0, 31);
    assert_eq!(
        resident_block_names(50, Some(&mixed), name),
        [(31, name(31))]
    );
    Ok(())
}

#[test]
fn conditioner_ring_keeps_published_projection_offsets() -> Result<()> {
    let block = "model.language_model.layers.17";
    let projections = [
        ("mlp.down_proj.weight", [5120, 25600], 0),
        ("mlp.gate_proj.weight", [25600, 5120], 262_144_000),
        ("mlp.up_proj.weight", [25600, 5120], 524_288_000),
        ("self_attn.k_proj.weight", [1024, 5120], 786_432_000),
        ("self_attn.o_proj.weight", [5120, 8192], 796_917_760),
        ("self_attn.q_proj.weight", [8192, 5120], 880_803_840),
        ("self_attn.v_proj.weight", [1024, 5120], 964_689_920),
    ];
    let mut manifest = TensorManifest {
        entries: BTreeMap::new(),
        resident_bytes: 0,
    };
    for (i, (role, shape, _)) in projections.iter().enumerate() {
        let bytes = 2 * shape[0] * shape[1];
        let start = (i as u64 + 1) * 300_000_000 + 258;
        manifest.entries.insert(
            format!("{block}.{role}"),
            TensorEntry {
                dtype: Dtype::BF16,
                shape: shape.to_vec(),
                bytes,
                load: true,
                data_start: 64,
                data_offsets: [start, start + bytes as u64],
                shard: format!("shard-{}", i % 3),
                scope: crate::checkpoint::TensorScope::Text,
                layer: Some(17),
                role: role.to_string(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        );
    }
    let (layout, elements) = matrix_layout(&manifest, block, &TEXT_ROLES)?;
    assert_eq!(2 * elements, 975_175_680);
    assert!(matrix_layout(&manifest, block, &LINEAR_ROLES).is_err());
    let at = 0x1_0000_0100;
    for (fp16, cast) in [(false, FillCast::Raw), (true, FillCast::Bf16ToFp16)] {
        let base = Source::new(Path::new("."), &manifest, fp16);
        let mut requests = Vec::new();
        dense_ring_requests(&base, block, &layout, at, &mut requests)?;
        assert_eq!(requests.len(), projections.len());
        for (request, &(role, shape, offset)) in requests.iter().zip(&projections) {
            assert_eq!(request.name, format!("{block}.{role}"));
            let published = &manifest.entries[&request.name];
            assert_eq!(request.entry.shard, published.shard);
            assert_eq!(request.entry.data_offsets, published.data_offsets);
            assert_eq!(request.destination, at + offset);
            assert_eq!(request.dest_len, 2 * shape[0] * shape[1]);
            assert_eq!(request.cast, cast);
        }
        let mut chunks = build_resident_chunks(&requests, 32 << 20)?;
        let placed = |chunks: &[ResidentChunk]| {
            chunks.iter().all(|chunk| {
                chunk.dst_ptr == at + projections[chunk.request].2 + chunk.src_offset as u64
                    && chunk.dst_len == chunk.src_len
            })
        };
        assert!(placed(&chunks));
        let gate = chunks
            .iter_mut()
            .find(|c| c.request == 1 && c.src_offset > 0)
            .context("missing interior gate chunk")?;
        gate.dst_ptr = at + projections[2].2 + gate.src_offset as u64;
        assert!(!placed(&chunks), "a gate chunk in the up half passed");
    }
    Ok(())
}

#[test]
fn direct_batch_matches_the_serial_read() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ff-h3-direct-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let shard = dir.join("shard.bin");
    let align = 4096usize;
    let len = 64 * align;
    let file: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
    std::fs::write(&shard, &file)?;
    let entry = |start: u64, bytes: usize| TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![bytes / 2],
        shard: "shard.bin".to_owned(),
        bytes,
        load: true,
        data_start: start,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let entries = [
        entry(align as u64 + 96, 5 * align / 2),
        entry(32 * align as u64 + 33, 3 * align),
    ];
    let mut reader = EntryReader::new(&dir);
    // Packed destinations at arbitrary offsets, as the dense fill produces.
    let mut offsets = [0usize; 2];
    let mut cursor = 0usize;
    for (index, entry) in entries.iter().enumerate() {
        offsets[index] = cursor + 123;
        cursor += entry.bytes + 123;
    }
    let total = cursor + 2 * align;
    let mut arena = AlignedBytes::new(total, align)?;
    let mut requests = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        requests.push(DirectRead {
            name: "t",
            entry,
            dest: unsafe { arena.as_mut().as_mut_ptr().add(offsets[index]) },
            dest_len: entry.bytes,
            cast: FillCast::Raw,
        });
    }
    reader.read_many_direct(&mut requests, 1)?;
    for (index, entry) in entries.iter().enumerate() {
        let got = &arena.as_mut()[offsets[index]..offsets[index] + entry.bytes];
        let want = &file[entry.data_start as usize..entry.data_start as usize + entry.bytes];
        ensure!(got == want, "tensor {index}: batch bytes differ");
    }
    reader.read_many_direct(&mut [], 1)?;
    let entry = &entries[0];
    let mut overlap = [
        DirectRead {
            name: "t",
            entry,
            dest: arena.as_mut().as_mut_ptr(),
            dest_len: total,
            cast: FillCast::Raw,
        },
        DirectRead {
            name: "t",
            entry,
            dest: unsafe { arena.as_mut().as_mut_ptr().add(offsets[0]) },
            dest_len: entry.bytes,
            cast: FillCast::Raw,
        },
    ];
    ensure!(
        reader.read_many_direct(&mut overlap, 1).is_err(),
        "overlapping destination windows accepted"
    );
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

fn owned(entry: TensorEntry, arena: &mut AlignedBytes, at: usize) -> OwnedRead {
    OwnedRead::new(
        "t",
        &entry,
        unsafe { arena.as_mut().as_mut_ptr().add(at) },
        entry.bytes,
        FillCast::Raw,
    )
}

#[test]
fn background_fill_failure_propagates_the_readers_text() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ff-h3-fillfail-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let align = 4096usize;
    let entry = TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![align / 2],
        shard: "missing.bin".to_owned(),
        bytes: align,
        load: true,
        data_start: 0,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let mut arena = AlignedBytes::new(2 * align, align)?;
    let request = owned(entry, &mut arena, 0);
    let mut thread = FillThread::spawn(&dir, vec![request.clone()])?;
    let error = thread
        .join()
        .expect_err("fill of a missing shard succeeded");
    let text = format!("{error:#}");
    ensure!(
        text.contains("open native shard") && text.contains("missing.bin"),
        "background fill error lacks the reader's text: {text}"
    );
    let error = run_fill_batch(&dir, std::slice::from_ref(&request))
        .expect_err("serial fill of a missing shard succeeded");
    ensure!(
        format!("{error:#}").contains("open native shard"),
        "serial fill error lacks the reader's text: {error:#}"
    );
    // A failed pending fill stays failed: every later entry replays the reader's text.
    let mut pending = PendingFill {
        thread: Some(FillThread::spawn(&dir, vec![request.clone()])?),
        bounce: 0,
        checks: Vec::new(),
        failure: None,
    };
    let first = format!(
        "{:#}",
        pending.join_fill().expect_err("first entry succeeded")
    );
    let second = format!(
        "{:#}",
        pending.join_fill().expect_err("second entry succeeded")
    );
    ensure!(
        first == second && first.contains("open native shard"),
        "replayed fill error differs: first={first} second={second}"
    );
    // The resident-session form: after a successful join the pending is spent, so a
    // second entry finds the joined tier without rejoining or erroring.
    let mut arena_ok = AlignedBytes::new(2 * align, align)?;
    let good = TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![align],
        shard: "shard.bin".to_owned(),
        bytes: 2 * align,
        load: true,
        data_start: align as u64,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let file: Vec<u8> = (0..16 * align).map(|i| (i % 251) as u8).collect();
    std::fs::write(dir.join("shard.bin"), &file)?;
    let mut spent = PendingFill {
        thread: Some(FillThread::spawn(
            &dir,
            vec![owned(good, &mut arena_ok, 0)],
        )?),
        bounce: 0,
        checks: Vec::new(),
        failure: None,
    };
    spent.join_fill()?;
    ensure!(spent.thread.is_none(), "successful join kept the thread");
    spent.join_fill()?;
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

/// The arena a blocked fill writes into must not free before the fill joins. A FIFO
/// shard blocks the worker in its O_DIRECT open until a writer appears, so the owner's
/// drop is observed in two orders: the tier's (join first) and the freed-arena-first
/// control that mirrors the reversed declaration order.
#[test]
fn dropping_a_tier_joins_its_fill_before_the_arena_frees() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ff-h3-filldrop-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let fifo = dir.join("blocked.bin");
    let path = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes())
        .context("fifo path encoding")?;
    let rc = unsafe { libc::mkfifo(path.as_ptr(), 0o600) };
    ensure!(rc == 0, "mkfifo {fifo:?} failed: {rc}");
    let align = 4096usize;
    let entry = TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![align / 2],
        shard: "blocked.bin".to_owned(),
        bytes: align,
        load: true,
        data_start: 0,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    struct ArenaFreed(std::sync::Arc<std::sync::atomic::AtomicBool>);
    impl Drop for ArenaFreed {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    /// Mirrors `DenseTier`: the pending fill joins before the arena drops.
    struct TierOrder {
        fill: Option<PendingFill>,
        arena: ArenaFreed,
    }
    impl Drop for TierOrder {
        fn drop(&mut self) {
            self.fill.take();
        }
    }
    /// The reversed order: the arena frees while the fill has not joined.
    struct TierFreedFirst {
        arena: ArenaFreed,
        fill: Option<PendingFill>,
    }
    let spawn_pending = |arena: &mut AlignedBytes| -> Result<PendingFill> {
        Ok(PendingFill {
            thread: Some(FillThread::spawn(
                &dir,
                vec![owned(entry.clone(), arena, 0)],
            )?),
            bounce: 0,
            checks: Vec::new(),
            failure: None,
        })
    };

    let mut arena = AlignedBytes::new(2 * align, align)?;
    let freed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let tier = TierOrder {
        fill: Some(spawn_pending(&mut arena)?),
        arena: ArenaFreed(std::sync::Arc::clone(&freed)),
    };
    ensure!(
        tier.fill.is_some() && !tier.arena.0.load(std::sync::atomic::Ordering::SeqCst),
        "tier starts with a pending fill over a live arena"
    );
    let joined = std::thread::spawn(move || drop(tier));
    for _ in 0..150 {
        ensure!(
            !freed.load(std::sync::atomic::Ordering::SeqCst),
            "arena freed while the fill had not joined"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    let mut control_arena = AlignedBytes::new(2 * align, align)?;
    let control_freed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let control = TierFreedFirst {
        arena: ArenaFreed(std::sync::Arc::clone(&control_freed)),
        fill: Some(spawn_pending(&mut control_arena)?),
    };
    ensure!(
        control.fill.is_some() && !control.arena.0.load(std::sync::atomic::Ordering::SeqCst),
        "control starts with a pending fill over a live arena"
    );
    let control_joined = std::thread::spawn(move || drop(control));
    let mut observed = false;
    for _ in 0..200 {
        if control_freed.load(std::sync::atomic::Ordering::SeqCst) {
            observed = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    ensure!(
        observed,
        "control order never freed the arena; the observation is blind"
    );

    std::fs::OpenOptions::new()
        .write(true)
        .open(&fifo)
        .context("open fifo writer")?;
    joined
        .join()
        .map_err(|_| anyhow::anyhow!("tier dropper panicked"))?;
    control_joined
        .join()
        .map_err(|_| anyhow::anyhow!("control dropper panicked"))?;
    ensure!(
        freed.load(std::sync::atomic::Ordering::SeqCst),
        "arena not freed after the fill joined"
    );
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

#[test]
fn resident_raw_finite_rejects_nan_kept_as_f32() -> Result<()> {
    let entry = |dtype: Dtype| TensorEntry {
        dtype,
        shape: vec![8],
        shard: "s".to_owned(),
        bytes: 32,
        load: true,
        data_start: 0,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let mut nan = vec![0u8; 32];
    nan[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    resident_raw_finite("t", &entry(Dtype::F32), FillCast::Raw, &nan)
        .expect_err("nonfinite raw F32 accepted");
    let finite = vec![0u8; 32];
    resident_raw_finite("t", &entry(Dtype::F32), FillCast::Raw, &finite)?;
    // The narrowed form validates inside the cast, not here.
    resident_raw_finite("t", &entry(Dtype::F32), FillCast::F32ToBf16, &nan)?;
    Ok(())
}

#[test]
fn width2_finite_mask_follows_the_element() {
    let word = |bits: u16| bits.to_le_bytes();
    assert!(!runtime_half_finite(&word(0x7c00), Dtype::F16));
    assert!(!runtime_half_finite(&word(0x7f80), Dtype::BF16));
    let finite_fp16 = 0x7bffu16;
    assert_eq!(finite_fp16 & 0x7f80, 0x7b80);
    assert!(runtime_half_finite(&word(finite_fp16), Dtype::F16));
    assert!(runtime_half_finite(&word(0x7c00), Dtype::BF16));
    assert_eq!(
        fill_element_dtype(FillCast::F32ToFp16, Dtype::F32),
        Dtype::F16
    );
    assert_eq!(
        fill_element_dtype(FillCast::Bf16ToFp16, Dtype::BF16),
        Dtype::F16
    );
    assert_eq!(
        fill_element_dtype(FillCast::F32ToBf16, Dtype::F32),
        Dtype::BF16
    );
    assert_eq!(fill_element_dtype(FillCast::Raw, Dtype::BF16), Dtype::BF16);
}

#[test]
fn converted_fill_narrows_f32_to_bf16_and_rejects_overflow() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ff-h3-fillcast-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let align = 4096usize;
    let values: Vec<f32> = (0..2048).map(|i| (i as f32) * 0.25 - 128.0).collect();
    let mut source = Vec::with_capacity(values.len() * 4);
    for value in &values {
        source.extend_from_slice(&value.to_le_bytes());
    }
    while source.len() < 2 * align {
        source.extend_from_slice(&0.0f32.to_le_bytes());
    }
    std::fs::write(dir.join("shard.bin"), &source)?;
    let entry = |shard: &str| TensorEntry {
        dtype: Dtype::F32,
        shape: vec![source.len() / 4],
        shard: shard.to_owned(),
        bytes: source.len(),
        load: true,
        data_start: 0,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let mut arena = AlignedBytes::new(align, align)?;
    let request = OwnedRead::new(
        "narrow",
        &entry("shard.bin"),
        arena.as_mut().as_mut_ptr(),
        align,
        FillCast::F32ToBf16,
    );
    let dir2 = dir.clone();
    let mut thread = FillThread::spawn(&dir2, vec![request])?;
    thread.join()?;
    let bytes = arena.as_mut();
    for (index, value) in values.iter().enumerate() {
        let got = bf16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]);
        ensure!(got == bf16::from_f32(*value), "element {index}: {got}");
    }
    // The overflow arm: a value beyond BF16 range must fail with the loader's text.
    let mut hot = source.clone();
    hot[..4].copy_from_slice(&f32::MAX.to_le_bytes());
    std::fs::write(dir.join("shard.bin"), &hot)?;
    let mut overflow = AlignedBytes::new(align, align)?;
    let request = OwnedRead::new(
        "narrow",
        &entry("shard.bin"),
        overflow.as_mut().as_mut_ptr(),
        align,
        FillCast::F32ToBf16,
    );
    let mut thread = FillThread::spawn(&dir, vec![request])?;
    let error = thread.join().expect_err("overflowing F32 narrowed to BF16");
    ensure!(
        format!("{error:#}").contains("BF16 overflow for narrow"),
        "overflow error lacks the loader's text: {error:#}"
    );
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

#[test]
fn fill_schedule_keeps_serial_when_the_derived_host_budget_does_not_fit() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ff-h3-fillsched-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let align = 4096usize;
    let file: Vec<u8> = (0..16 * align).map(|i| (i % 251) as u8).collect();
    std::fs::write(dir.join("shard.bin"), &file)?;
    let entry = TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![align],
        shard: "shard.bin".to_owned(),
        bytes: 2 * align,
        load: true,
        data_start: align as u64,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let mut arena = AlignedBytes::new(4 * align, align)?;
    let request = owned(entry, &mut arena, 0);
    let (schedule, bounce) = schedule_fill("gate", &dir, Vec::new(), 0)?;
    ensure!(
        matches!(schedule, FillSchedule::Serial(_)) && bounce == 0,
        "empty batch scheduled in the background"
    );
    let (schedule, _) = schedule_fill("gate", &dir, vec![request.clone()], usize::MAX / 2)?;
    ensure!(
        matches!(schedule, FillSchedule::Serial(_)),
        "unusable host budget scheduled in the background"
    );
    let before = LIVE_FILL_BOUNCE_BYTES.load(std::sync::atomic::Ordering::SeqCst);
    let (schedule, bounce) = schedule_fill("gate", &dir, vec![request], 0)?;
    match schedule {
        FillSchedule::Background(mut thread) => {
            ensure!(bounce > 0, "background fill reserved no bounce bound");
            ensure!(
                LIVE_FILL_BOUNCE_BYTES.load(std::sync::atomic::Ordering::SeqCst) == before + bounce,
                "background fill did not reserve its bounce bound"
            );
            thread.join()?;
            LIVE_FILL_BOUNCE_BYTES.fetch_sub(bounce, std::sync::atomic::Ordering::SeqCst);
        }
        FillSchedule::Serial(_) => bail!("zero reserve stayed serial on a healthy host"),
    }
    ensure!(
        LIVE_FILL_BOUNCE_BYTES.load(std::sync::atomic::Ordering::SeqCst) == before,
        "fill bounce reservation leaked"
    );
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

#[test]
fn prefer_hyperflow_bf16_follows_arch_and_memory_fit() -> Result<()> {
    let mut spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    spec.hyperflow_gate = Some(0.25);
    spec.dropped_blocks = Some(vec![6, 21, 22]);
    spec.lowrank_ranks = Some(std::collections::BTreeMap::from([(
        "transformer_blocks.1.attn.to_q".to_owned(),
        1024usize,
    )]));
    let geometry = crate::minimax_h3::Geometry::resolve(&spec, 768, 1280, 124)?;
    let weights = 27_433_807_488u64;
    let activations = crate::minimax_h3::unchunked_activation_bytes(&spec, &geometry)?;
    let need = weights + activations;
    let gfx11 = crate::backend::setup::DeviceArchitecture::Hip("gfx1100".into());
    let sm89 = crate::backend::setup::DeviceArchitecture::Cuda(89);
    assert!(bf16_preferred_for_device(
        &gfx11, &spec, &geometry, need, weights
    )?);
    assert!(!bf16_preferred_for_device(
        &gfx11,
        &spec,
        &geometry,
        need - 1,
        weights
    )?);
    assert!(!bf16_preferred_for_device(
        &sm89, &spec, &geometry, need, weights
    )?);
    Ok(())
}

#[test]
fn bf16_to_fp16_fill_flushes_and_rejects_overflow() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ff-h3-fp16-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let align = 4096usize;
    let name = "model.language_model.layers.1.mlp.gate_proj.weight";
    let mut source = vec![0u8; 2 * align];
    let store = |source: &mut [u8], index: usize, bits: u16| {
        let bytes = bits.to_le_bytes();
        source[2 * index] = bytes[0];
        source[2 * index + 1] = bytes[1];
    };
    store(&mut source, 0, 142 << 7);
    store(&mut source, 1, (1 << 15) | (102 << 7) | 127);
    store(&mut source, 2, 103 << 7);
    store(&mut source, 3, 1 << 15);
    std::fs::write(dir.join("shard.bin"), &source)?;
    let entry = TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![source.len() / 2],
        shard: "shard.bin".into(),
        bytes: source.len(),
        load: true,
        data_start: 0,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let nbytes = source.len();
    let read = |arena: &mut AlignedBytes, cast: FillCast| {
        OwnedRead::new(name, &entry, arena.as_mut().as_mut_ptr(), nbytes, cast)
    };
    let mut raw = AlignedBytes::new(source.len(), align)?;
    let mut raw_thread = FillThread::spawn(&dir, vec![read(&mut raw, FillCast::Raw)])?;
    raw_thread.join()?;
    ensure!(
        u16::from_le_bytes([raw.as_mut()[2], raw.as_mut()[3]]) == (1 << 15) | (102 << 7) | 127,
        "raw fill rewrote BF16 bits"
    );
    let mut arena = AlignedBytes::new(source.len(), align)?;
    let mut thread = FillThread::spawn(&dir, vec![read(&mut arena, FillCast::Bf16ToFp16)])?;
    thread.join()?;
    let word =
        |bytes: &[u8], index: usize| u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]);
    let got = arena.as_mut();
    ensure!(word(got, 0) == 0x7800, "exponent 142");
    ensure!(word(got, 1) == 0, "exponent 102");
    ensure!(word(got, 2) == 1, "exponent 103");
    ensure!(word(got, 3) == 0x8000, "negative zero");
    store(&mut source, 0, 143 << 7);
    std::fs::write(dir.join("shard.bin"), &source)?;
    let mut overflow = AlignedBytes::new(source.len(), align)?;
    let mut thread = FillThread::spawn(&dir, vec![read(&mut overflow, FillCast::Bf16ToFp16)])?;
    let error = thread.join().expect_err("BF16 exponent 143");
    ensure!(
        format!("{error:#}").contains(name),
        "overflow error lacks the tensor name: {error:#}"
    );
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

#[test]
fn disk_worker_pick_takes_the_smallest_candidate_near_the_best_rate() -> Result<()> {
    use super::pick_disk_workers;
    use crate::prefill::READER_COUNTS;
    assert_eq!(pick_disk_workers(&[1.0e9, 5.0e9, 8.0e9, 7.0e9])?, 4);
    assert_eq!(pick_disk_workers(&[1.0e9, 7.6e9, 8.0e9, 7.9e9])?, 2);
    assert_eq!(pick_disk_workers(&[6.0e9, 7.0e9, 8.0e9, 7.5e9])?, 4);
    assert_eq!(pick_disk_workers(&[2.0e9, 2.0e9, 2.0e9, 2.0e9])?, 1);
    assert!(pick_disk_workers(&[0.0, 1.0e9, 1.0e9, 1.0e9]).is_err());
    assert!(pick_disk_workers(&[f64::NAN, 1.0e9, 1.0e9, 1.0e9]).is_err());
    assert_eq!(READER_COUNTS, [1, 2, 4, 8]);
    Ok(())
}

#[test]
fn persisted_disk_calibration_is_read_without_a_probe() -> Result<()> {
    let root = std::env::temp_dir().join(format!("ff-disk-calibration-{}", std::process::id()));
    std::fs::create_dir_all(root.join("model"))?;
    let runtime = root.join("runtime");
    let result = (|| -> Result<()> {
        let dir = root.join("model");
        let manifest = TensorManifest {
            entries: BTreeMap::new(),
            resident_bytes: 0,
        };
        // Without a persisted calibration the probe reads a sample tensor, and the
        // manifest holds none; the runtime directory is created before that.
        let absent = disk_reader_calibration(&dir, &manifest, Some(&runtime))
            .unwrap_err()
            .to_string();
        ensure!(
            absent.contains("resident disk rate needs a published conditioner read sample"),
            "{absent}"
        );
        ensure!(runtime.is_dir(), "runtime directory not created");
        // Writes the calibration of `directory` under the runtime directory.
        fn record(
            runtime: &Path,
            directory: &Path,
            probe_bytes: usize,
            rates: [f64; 4],
            workers: usize,
        ) -> Result<()> {
            use std::os::unix::fs::MetadataExt;
            let metadata = std::fs::metadata(directory)?;
            std::fs::write(
                runtime.join(format!(
                    "disk-read-workers-v{DISK_READ_SCHEMA}-{}-{}.json",
                    metadata.dev(),
                    metadata.ino()
                )),
                serde_json::to_vec(&DiskReadWorkers {
                    schema: DISK_READ_SCHEMA,
                    st_dev: metadata.dev(),
                    st_ino: metadata.ino(),
                    probe_bytes,
                    rates,
                    workers,
                })?,
            )?;
            Ok(())
        }
        record(&runtime, &dir, 83_886_080, [2.0; 4], 1)?;
        let calibration = disk_reader_calibration(&dir, &manifest, Some(&runtime))?;
        ensure!(
            calibration == (83_886_080, 2.0, 1),
            "persisted calibration read back as {calibration:?}"
        );
        // A second shard directory on the same device keeps its own record and rate.
        let other = root.join("other");
        std::fs::create_dir_all(&other)?;
        record(&runtime, &other, 41_943_040, [0.5, 3.0e9, 3.0e9, 3.0e9], 2)?;
        let calibration = disk_reader_calibration(&other, &manifest, Some(&runtime))?;
        ensure!(
            calibration == (41_943_040, 3.0e9, 2),
            "the second directory's calibration read back as {calibration:?}"
        );
        let calibration = disk_reader_calibration(&dir, &manifest, Some(&runtime))?;
        ensure!(
            calibration == (83_886_080, 2.0, 1),
            "the second directory's record replaced the first's: {calibration:?}"
        );
        let records = std::fs::read_dir(&runtime)?
            .map(|entry| entry.map(|entry| entry.file_name()))
            .collect::<std::io::Result<Vec<_>>>()?;
        ensure!(
            records.len() == 2,
            "two shard directories left {} calibration records",
            records.len()
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn stage_probe_windows_are_aligned_and_every_prefix_is_spread() {
    use super::{STAGE_READ_WINDOW, stage_windows, van_der_corput};
    let fraction = |index: u64| {
        let (numerator, shift) = van_der_corput(index);
        numerator as f64 / 2f64.powi(shift as i32)
    };
    let got: Vec<f64> = (0..10).map(fraction).collect();
    let want = [
        0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625,
    ];
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-15),
        "{got:?}"
    );
    // The probe reads at most 256 windows a shard; beyond 53 bits the fraction rounds.
    assert!((1..256u64).all(|index| fraction(index) < 1.0));
    let (len, count, window, align) = (5_331_906_296u64, 12, STAGE_READ_WINDOW, 4096);
    let windows = stage_windows(len, count, window, align);
    assert_eq!(windows.len(), count);
    for &(at, width) in &windows {
        assert!(at.is_multiple_of(align) && width == window && at + width <= len);
    }
    assert_eq!(windows[0].0, 0);
    let span = len - window;
    assert!((windows[1].0 as f64 - span as f64 / 2.0).abs() < align as f64);
    // The greatest gap between neighbouring windows of a prefix is at most twice the gap
    // of an even spread of that prefix.
    for prefix in 2..=count {
        let mut at: Vec<u64> = windows[..prefix].iter().map(|w| w.0).collect();
        at.push(len);
        at.sort_unstable();
        let gap = at.windows(2).map(|pair| pair[1] - pair[0]).max().unwrap();
        assert!(
            gap as f64 <= 2.0 * len as f64 / prefix as f64,
            "prefix {prefix}: gap {gap}"
        );
    }
    // A shard no longer than a window is read once, whole; none gives no window.
    assert_eq!(stage_windows(4097, count, window, align), vec![(0, 4097)]);
    assert_eq!(
        stage_windows(window, count, window, align),
        vec![(0, window)]
    );
    assert!(stage_windows(0, count, window, align).is_empty());
    assert!(stage_windows(len, 0, window, align).is_empty());
}

#[test]
fn stage_windows_beside_the_points_stay_in_their_shard() {
    use super::{STAGE_READ_WINDOW, stage_neighbours, stage_windows};
    let (window, align) = (STAGE_READ_WINDOW, 4096);
    let len = 5_331_906_296;
    // Every point of the spread holds the window after it.
    let points = stage_windows(len, 12, window, align);
    assert_eq!(
        stage_neighbours(&points, len, window),
        points
            .iter()
            .map(|&(at, width)| (at + window, width))
            .collect::<Vec<_>>()
    );
    // A point near the end takes the window before it.
    let last = len - window;
    assert_eq!(
        stage_neighbours(
            &[
                (last, window),
                (last - window, window),
                (window / 2, window)
            ],
            len,
            window,
        ),
        vec![
            (last - window, window),
            (last, window),
            (window / 2 + window, window)
        ]
    );
    // Points that hold no window after or before them are their own neighbours.
    let points = stage_windows(9 << 20, 2, window, align);
    assert_eq!(stage_neighbours(&points, 9 << 20, window), points);
    assert_eq!(
        stage_neighbours(&[(0, 4097)], 4097, window),
        vec![(0, 4097)]
    );
}

#[test]
fn a_slow_class_needs_two_windows_below_half_the_fastest_and_a_tenth_of_the_bytes() {
    use super::{bounded, kept, slow_windows};
    let mib = |bytes: u64, rates: &[f64]| -> Vec<(u64, f64)> {
        rates.iter().map(|&rate| (bytes, rate)).collect()
    };
    let near = |got: Option<(f64, f64)>, share: f64, bound: f64| {
        got.is_some_and(|(s, b)| (s - share).abs() < 1e-12 && (b - bound).abs() < 1e-12)
    };
    // No window reads below half the fastest.
    assert_eq!(slow_windows(&mib(8 << 20, &[5.9, 3.0, 4.1, 5.4])), None);
    // Half the fastest is not below half.
    assert_eq!(slow_windows(&mib(8 << 20, &[2.0, 1.0, 1.0, 1.0])), None);
    // One slow window is no class.
    assert_eq!(slow_windows(&mib(8 << 20, &[5.9, 0.65, 5.4, 5.1])), None);
    // Two of twenty-five windows hold less than a tenth of the bytes.
    assert_eq!(
        slow_windows(&mib(
            8 << 20,
            &[
                5.9, 0.65, 0.62, 5.4, 5.1, 5.3, 5.0, 5.2, 5.5, 5.6, 5.7, 5.8, 5.9, 5.2, 5.3, 5.4,
                5.5, 5.6, 5.7, 5.8, 5.9, 5.0, 5.1, 5.2, 5.3
            ]
        )),
        None
    );
    // Two of eight: a quarter of the bytes, the mean of two rates.
    assert!(near(
        slow_windows(&mib(8 << 20, &[5.9, 0.65, 5.4, 0.62, 5.1, 5.3, 5.0, 5.2])),
        0.25,
        0.635
    ));
    // Four of six: the mean of the two middle rates.
    assert!(near(
        slow_windows(&mib(8 << 20, &[6.0, 0.8, 0.6, 0.9, 0.7, 6.0])),
        4.0 / 6.0,
        0.75
    ));
    // Five of nine: the middle rate.
    assert!(near(
        slow_windows(&mib(
            8 << 20,
            &[6.0, 0.8, 0.6, 0.9, 0.7, 0.65, 6.0, 6.0, 6.0]
        )),
        5.0 / 9.0,
        0.7
    ));
    // The share counts bytes: two slow windows of four MiB among five of eight.
    let windows = [
        (8 << 20, 6.0),
        (4 << 20, 0.5),
        (8 << 20, 6.0),
        (4 << 20, 0.5),
        (8 << 20, 6.0),
        (8 << 20, 6.0),
        (8 << 20, 6.0),
    ];
    assert!(near(slow_windows(&windows), 8.0 / 48.0, 0.5));
    assert_eq!(slow_windows(&[]), None);
    // Behind a record of other shards: the rate it held lowers a found class's bound and
    // never raises it; no class stays none.
    assert!(near(bounded(Some((0.3, 0.8)), Some(0.5)), 0.3, 0.5));
    assert!(near(bounded(Some((0.3, 0.8)), Some(2.0)), 0.3, 0.8));
    assert!(near(bounded(Some((0.3, 0.8)), None), 0.3, 0.8));
    assert_eq!(bounded(None, Some(0.5)), None);
    // Behind a record of the same shards: a found class takes the lesser of its median and
    // the recorded bound; a recorded class survives a probe that finds none; without a
    // recorded class the found one stands.
    assert!(near(kept(Some((0.4, 0.8)), Some((0.3, 0.5))), 0.4, 0.5));
    assert!(near(kept(Some((0.4, 0.3)), Some((0.3, 0.5))), 0.4, 0.3));
    assert!(near(kept(None, Some((0.3, 0.5))), 0.3, 0.5));
    assert!(near(kept(Some((0.4, 0.8)), None), 0.4, 0.8));
    assert_eq!(kept(None, None), None);
}

#[test]
fn stage_read_measures_at_every_setup_and_keeps_a_recorded_class() -> Result<()> {
    use super::{
        STAGE_READ_SCHEMA, StageRead, plant_stage_bound, stage_files, stage_probe, stage_read,
    };
    let root = std::env::temp_dir().join(format!("ff-stage-read-{}", std::process::id()));
    std::fs::create_dir_all(root.join("model"))?;
    std::fs::create_dir_all(root.join("runtime"))?;
    let result = (|| -> Result<()> {
        let dir = root.join("model");
        let runtime = root.join("runtime");
        // Two shards a window longer than the probe's window give four windows each; a
        // short shard gives one of its whole length.
        let write = |sizes: [(&str, usize); 3]| -> Result<TensorManifest> {
            let mut entries = BTreeMap::new();
            for ((shard, bytes), layer) in sizes.into_iter().zip(0..) {
                std::fs::write(dir.join(shard), vec![layer as u8 + 1; bytes])?;
                // A direct read of a range held dirty waits for its write.
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(dir.join(shard))?
                    .sync_all()?;
                entries.insert(
                    shard.to_owned(),
                    TensorEntry {
                        dtype: Dtype::BF16,
                        shape: vec![bytes / 2],
                        shard: shard.to_owned(),
                        bytes,
                        load: true,
                        data_start: 0,
                        data_offsets: [0, bytes as u64],
                        scope: crate::checkpoint::TensorScope::Text,
                        layer: Some(layer),
                        role: shard.to_owned(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                );
            }
            Ok(TensorManifest {
                entries,
                resident_bytes: 0,
            })
        };
        let manifest = write([("a.bin", 9 << 20), ("b.bin", 9 << 20), ("s.bin", 4097)])?;
        let files = stage_files(&dir, &manifest)?;
        assert_eq!(
            files
                .iter()
                .map(|(name, len, _)| (name.as_str(), *len))
                .collect::<Vec<_>>(),
            [("a.bin", 9 << 20), ("b.bin", 9 << 20), ("s.bin", 4097)]
        );
        // A pass the test expects complete runs without a limit: no elapsed time exceeds
        // Duration::MAX, so what the pass reads does not depend on the drive's rate.
        let whole = std::time::Duration::MAX;
        // Each pass reads rounds of one window a shard: three, then two, two and two. The
        // short shard's window is read and is no member of a class.
        let probe = stage_probe(&dir, &files, (2, 4), (false, whole))?;
        ensure!(
            probe.windows == 18
                && probe.read == 18
                && !probe.partial()
                && probe.alone.len() == 8
                && probe.alone.iter().all(|&(bytes, rate)| {
                    bytes == super::STAGE_READ_WINDOW && rate.is_finite() && rate > 0.0
                })
                && probe.aggregate.is_finite()
                && probe.aggregate > 0.0,
            "{probe:?}"
        );
        // A limit of zero plants a reader slower than any limit: every read ends after it.
        // Each pass still reads its first round, one window of every shard, and that round
        // is the measurement: one reader reads exactly the six windows, more readers leave
        // one window in flight each at most.
        for workers in [1, 2, 3] {
            let slow = stage_probe(
                &dir,
                &files,
                (workers, 4),
                (false, std::time::Duration::ZERO),
            )?;
            ensure!(
                slow.partial()
                    && slow.windows == 18
                    && slow.read >= 6
                    && slow.read < 6 + workers
                    && slow.alone.len() == 2
                    && slow.alone.iter().all(|&(bytes, rate)| {
                        bytes == super::STAGE_READ_WINDOW && rate.is_finite() && rate > 0.0
                    })
                    && slow.aggregate.is_finite()
                    && slow.aggregate > 0.0,
                "workers {workers}: {slow:?}"
            );
        }
        // A probe out of time in both passes keeps what it read: 1,024 windows of every long
        // shard in each pass, three readers and 20 ms leave 4,098 planned, the first round of
        // each pass read and more.
        let partial = stage_probe(
            &dir,
            &files,
            (3, 1024),
            (false, std::time::Duration::from_millis(20)),
        )?;
        ensure!(
            partial.partial()
                && partial.windows == 4098
                && partial.read >= 6
                && !partial.alone.is_empty(),
            "{partial:?}"
        );
        // A pass read together reads its first round, one window of every shard, whole
        // whatever the limit, at every reader count.
        let readers = [
            SpanReader::open(&dir.join("a.bin"), true)?,
            SpanReader::open(&dir.join("b.bin"), true)?,
            SpanReader::open(&dir.join("s.bin"), true)?,
        ];
        let first_round = [(0, 0, 8 << 20), (1, 0, 8 << 20), (2, 0, 4097)];
        let alignment = readers
            .iter()
            .map(|reader| reader.alignment as usize)
            .max()
            .unwrap_or(4096);
        for count in [1, 2, 4, 8] {
            let (read, rate) = read_together(
                &readers,
                &first_round,
                (count, 3, alignment),
                std::time::Duration::ZERO,
            )?;
            ensure!(
                read == 3 && rate.is_finite() && rate > 0.0,
                "count {count}: {read} windows at {rate}"
            );
        }
        // Every reader count: before the second pass its first round is read at each of the
        // four counts. Four readers and 20 ms plan 12 windows more, 4,110, and read the four
        // rounds beside the first round of each pass.
        let counted = stage_probe(
            &dir,
            &files,
            (4, 1024),
            (true, std::time::Duration::from_millis(20)),
        )?;
        let rounds = counted
            .rounds
            .filter(|rounds| {
                rounds
                    .iter()
                    .all(|&(_, rate)| rate.is_finite() && rate > 0.0)
            })
            .map(|rounds| rounds.map(|(count, _)| count));
        ensure!(
            rounds == Some([1, 2, 4, 8])
                && counted.windows == 4110
                && counted.read >= 18
                && counted.read <= 4110,
            "{counted:?}"
        );
        ensure!(
            stage_probe(
                &dir,
                &files,
                (3, 4),
                (true, std::time::Duration::from_secs(60))
            )
            .is_err(),
            "a worker count outside the reader counts probed every count"
        );
        // A count's rate is the aggregate scaled by its first-round rate over the calibrated
        // count's.
        assert_eq!(
            anchored_rates(6.0, [(1, 2.0), (2, 4.0), (4, 5.0), (8, 3.0)], 2),
            [3.0, 6.0, 7.5, 4.5]
        );
        // Measured and kept first. One leaf drive behind the directory: a pass still reads
        // the least 48 windows, 16 of every long shard. The record carries the rate at every
        // reader count, its own at the calibrated count; the file keeps none of them.
        let first = stage_read(&dir, &manifest, &runtime, (2, 1), whole, true)?;
        ensure!(
            first.windows == 66 + 4 * 3
                && first.read == 66 + 4 * 3
                && first.aggregate > 0.0
                && first.rounds.is_some_and(|rounds| {
                    rounds[1] == first.rate()
                        && rounds.iter().all(|&rate| rate.is_finite() && rate > 0.0)
                }),
            "{first:?}"
        );
        let record = runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{}-{}.json",
            first.st_dev, first.st_ino
        ));
        let kept_record =
            || -> Result<StageRead> { Ok(serde_json::from_slice(&std::fs::read(&record)?)?) };
        ensure!(
            kept_record()?.rounds.is_none(),
            "the record file keeps the rates of the reader counts"
        );
        // Shards no longer than a window are read whole, so no probe of them finds a class.
        let short = write([("a.bin", 5 << 20), ("b.bin", 4 << 20), ("s.bin", 4097)])?;
        // A recorded class survives a later probe of the same shards that finds none, in the
        // session and in the record, and that probe is a new measurement.
        plant_stage_bound(&runtime, &dir, &short, (0.25, 0.5))?;
        let again = stage_read(&dir, &short, &runtime, (2, 4), whole, true)?;
        ensure!(
            again.windows == 18
                && again.read == 18
                && again.aggregate > 0.5
                && again.slow == Some((0.25, 0.5))
                && again.rate() == 0.5
                && kept_record()?.rate() == 0.5
                // Under a kept class every count's rate is the bound scaled by its round rate.
                && again.rounds.is_some_and(|rounds| {
                    rounds[1] == 0.5 && rounds.iter().all(|&rate| rate > 0.0)
                }),
            "{again:?}"
        );
        // Without a recorded class the stage is priced at what the probe measured.
        let mut bare: StageRead = kept_record()?;
        bare.slow = None;
        std::fs::write(&record, serde_json::to_vec(&bare)?)?;
        let again = stage_read(&dir, &short, &runtime, (2, 4), whole, false)?;
        ensure!(
            again.windows == 6
                && again.read == 6
                && again.slow.is_none()
                && again.rate() == again.aggregate,
            "{again:?}"
        );
        // A changed shard is measured again and keeps no class of the old shards.
        plant_stage_bound(&runtime, &dir, &short, (0.25, 0.5))?;
        let mut more = std::fs::read(dir.join("s.bin"))?;
        more.push(0);
        std::fs::write(dir.join("s.bin"), &more)?;
        let remeasured = stage_read(&dir, &short, &runtime, (2, 8), whole, false)?;
        ensure!(
            remeasured.windows == 6
                && remeasured.read == 6
                && remeasured.aggregate > 0.5
                && remeasured.slow.is_none()
                && kept_record()?.files == remeasured.files,
            "{remeasured:?}"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn disk_probe_samples_hold_one_request_per_reader() -> Result<()> {
    let mib = 1usize << 20;
    let kib = 1usize << 10;
    let entry = |name: &str, shard: &str, bytes: usize, load: bool| {
        (
            name.to_owned(),
            TensorEntry {
                dtype: Dtype::BF16,
                shape: vec![bytes / 2],
                shard: shard.to_owned(),
                bytes,
                load,
                data_start: 0,
                data_offsets: [0, 0],
                scope: crate::checkpoint::TensorScope::Text,
                layer: None,
                role: String::new(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        )
    };
    let manifest = |entries: &[(&str, &str, usize, bool)]| TensorManifest {
        entries: entries
            .iter()
            .map(|&(name, shard, bytes, load)| entry(name, shard, bytes, load))
            .collect(),
        resident_bytes: 0,
    };
    fn names(manifest: &TensorManifest) -> Result<Vec<&str>> {
        Ok(super::disk_read_samples(manifest)?
            .iter()
            .map(|(name, _)| *name)
            .collect())
    }
    // Two shards of five window tensors: one per shard and round, largest first. Tensors
    // of the other classes, above every class and not loaded stay out.
    let entries = [
        ("a.0", "a", 10 * mib, true),
        ("a.1", "a", 20 * mib, true),
        ("a.2", "a", 30 * mib, true),
        ("a.3", "a", 40 * mib, true),
        ("a.4", "a", 50 * mib, true),
        ("b.0", "b", 12 * mib, true),
        ("b.1", "b", 22 * mib, true),
        ("b.2", "b", 32 * mib, true),
        ("b.3", "b", 42 * mib, true),
        ("b.4", "b", 52 * mib, true),
        ("huge", "a", 200 * mib, true),
        ("large", "a", 70 * mib, true),
        ("tiny", "a", mib, true),
        ("skip", "a", 30 * mib, false),
    ];
    assert_eq!(
        names(&manifest(&entries))?,
        ["a.4", "b.4", "a.3", "b.3", "a.2", "b.2", "a.1", "b.1"]
    );
    // Three sample tensors repeat to one request per reader.
    assert_eq!(
        names(&manifest(&[
            ("t0", "a", 10 * mib, true),
            ("t1", "a", 20 * mib, true),
            ("t2", "a", 30 * mib, true),
        ]))?,
        ["t2", "t1", "t0", "t2", "t1", "t0", "t2", "t1"]
    );
    // Without a window tensor the larger class comes first, then the small one.
    assert_eq!(
        names(&manifest(&[
            ("l.0", "a", 70 * mib, true),
            ("l.1", "a", 80 * mib, true),
            ("s.0", "a", 512 * kib, true),
            ("s.1", "a", 700 * kib, true),
            ("s.2", "a", 900 * kib, true),
            ("s.3", "a", mib, true),
        ]))?,
        ["l.1", "l.0", "s.3", "s.2", "s.1", "s.0", "l.1", "l.0"]
    );
    assert!(
        super::disk_read_samples(&manifest(&[("huge", "a", 200 * mib, true)])).is_err(),
        "a manifest without a sample tensor yielded samples"
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU and a dense streaming window; runs alone, it seeds the worker count"]
fn dense_loaded_disk_layer_ends_its_read_ahead_gpu() -> Result<()> {
    use crate::backend::cuda::weights::DenseStreaming;
    use crate::prefill::DensePlacement;
    use std::io::Write;
    let root = std::env::temp_dir().join(format!("ff-dense-loaded-{}", std::process::id()));
    std::fs::create_dir_all(root.join("runtime"))?;
    let result = (|| -> Result<()> {
        let device = Device::new(0)?;
        let shape = [384usize, 64];
        let bytes = shape.iter().product::<usize>() * 2;
        let per_layer = bytes * 3;
        let mut header = serde_json::Map::new();
        let mut entries = BTreeMap::new();
        let mut offset = 0usize;
        for layer in 0..3u32 {
            for tensor in 0..3 {
                let name = format!("model.layers.{layer}.matrix{tensor}.weight");
                header.insert(
                    name.clone(),
                    serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + bytes]}),
                );
                entries.insert(
                    name,
                    TensorEntry {
                        dtype: Dtype::BF16,
                        shape: shape.to_vec(),
                        shard: "model.safetensors".into(),
                        bytes,
                        load: true,
                        data_start: 0,
                        data_offsets: [offset as u64, (offset + bytes) as u64],
                        scope: crate::checkpoint::TensorScope::Text,
                        layer: Some(layer),
                        role: format!("matrix{tensor}.weight"),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                );
                offset += bytes;
            }
        }
        let mut header = serde_json::to_vec(&header)?;
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        for entry in entries.values_mut() {
            entry.data_start = 8 + header.len() as u64;
        }
        let expected: Vec<Vec<u8>> = (0..3)
            .map(|layer| {
                (0..per_layer / 2)
                    .flat_map(|i| {
                        (0x3c00u16 + ((i * 19 + layer * 173) % 1009) as u16).to_le_bytes()
                    })
                    .collect()
            })
            .collect();
        let mut file = std::fs::File::create(root.join("model.safetensors"))?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        for bytes in &expected {
            file.write_all(bytes)?;
        }
        drop(file);
        let manifest = TensorManifest {
            entries,
            resident_bytes: per_layer * 3,
        };
        // One supply worker from the persisted calibration of the fixture's device.
        let runtime = root.join("runtime");
        plant_reader_calibration(&runtime, &root, [1.0; 4])?;
        let (_, _, workers) = seed_dense_supply_workers(&root, &manifest, &runtime)?;
        ensure!(
            workers == 1,
            "the supply worker count is already seeded at {workers}; this test runs alone"
        );
        let plan = DensePlacement::new(&[per_layer; 3], None, 2 * per_layer, 0)?;
        ensure!(
            plan.slots == [Some(0), Some(1), Some(0)],
            "loaded-layer test slots: {:?}",
            plan.slots
        );
        let mut dense = DenseStreaming::new(
            &root,
            &manifest,
            plan,
            &device,
            None,
            Some(3),
            dense_supply_workers(&root, &manifest)?,
        )?;
        ensure!(
            dense.supply_workers() == 1,
            "the supply spawned {} workers",
            dense.supply_workers()
        );
        let stream = &device.stream;
        let output = stream.alloc_zeros::<u8>(per_layer)?;
        for repeat in 0..3 {
            for layer in 0..3 {
                dense.begin(layer, stream)?;
                let source = dense.pointer(layer, 0, per_layer)?;
                unsafe {
                    crate::backend::cuda::copy::dtod_raw(
                        output.device_ptr(stream).0,
                        source,
                        per_layer,
                        stream,
                    )?;
                }
                dense.end(layer, stream)?;
                let actual = stream.clone_dtoh(&output)?;
                ensure!(
                    actual == expected[layer],
                    "dense slot bytes differ: repeat={repeat} layer={layer}"
                );
                ensure!(
                    actual != expected[(layer + 1) % 3],
                    "wrong-layer control is not discriminating"
                );
            }
        }
        // Layer 1 stays in device slot 1 after its first upload and is read once; layers 0
        // and 2 alternate in slot 0: three uploads in the first repeat, two in each later
        // one. Seven reads in all, each retired by its upload: a layer is read once per visit.
        let (published, retired) = dense.flush_ring_counts()?;
        ensure!(
            retired == 7 && published == 7,
            "loaded-layer read-ahead counts: published={published} retired={retired}"
        );
        drop(dense);
        println!(
            "PASS dense_loaded_disk_layer layers=3 slots=[0,1,0] workers=1 repeats=3 published={published} retired=7 byte_mismatches=0 wrong_layer=detected"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn resident_ring_derivation_scales_by_drives_and_host_memory() -> Result<()> {
    let root = std::env::temp_dir().join(format!("ff-h3-ring-derive-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    let result = (|| -> Result<()> {
        // 1. Synthetic sysfs topologies: 1-drive partition (T4), 2 partitions on 1 disk,
        //    3-drive LVM (4090), tmpfs, and missing sysfs node error.
        let sys_block = root.join("sys/dev/block");
        let devices = root.join("sys/devices");
        std::fs::create_dir_all(&sys_block)?;
        // Disk sda (8:0) with two partitions sda1 (8:1) and sda2 (8:2).
        let sda = devices.join("sda");
        let sda1 = sda.join("sda1");
        let sda2 = sda.join("sda2");
        std::fs::create_dir_all(&sda1)?;
        std::fs::create_dir_all(&sda2)?;
        std::fs::write(sda.join("dev"), "8:0\n")?;
        std::fs::write(sda1.join("dev"), "8:1\n")?;
        std::fs::write(sda1.join("partition"), "1\n")?;
        std::fs::write(sda2.join("dev"), "8:2\n")?;
        std::fs::write(sda2.join("partition"), "2\n")?;
        std::os::unix::fs::symlink(&sda, sys_block.join("8:0"))?;
        std::os::unix::fs::symlink(&sda1, sys_block.join("8:1"))?;
        std::os::unix::fs::symlink(&sda2, sys_block.join("8:2"))?;
        // LVM dm-1 (252:1) spanning sda1 + sda2 -> 1 physical disk.
        let dm1 = devices.join("dm-1");
        std::fs::create_dir_all(dm1.join("slaves"))?;
        std::fs::write(dm1.join("dev"), "252:1\n")?;
        std::os::unix::fs::symlink(&sda1, dm1.join("slaves/sda1"))?;
        std::os::unix::fs::symlink(&sda2, dm1.join("slaves/sda2"))?;
        std::os::unix::fs::symlink(&dm1, sys_block.join("252:1"))?;
        // 3-NVMe LVM dm-0 (252:0): nvme0n1 (259:0), nvme1n1p3 (259:5 -> nvme1n1 259:2), nvme2n1 (259:1).
        let nvme0 = devices.join("nvme0n1");
        let nvme1 = devices.join("nvme1n1");
        let nvme1p3 = nvme1.join("nvme1n1p3");
        let nvme2 = devices.join("nvme2n1");
        for d in [&nvme0, &nvme1p3, &nvme2] {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(nvme0.join("dev"), "259:0\n")?;
        std::fs::write(nvme1.join("dev"), "259:2\n")?;
        std::fs::write(nvme1p3.join("dev"), "259:5\n")?;
        std::fs::write(nvme1p3.join("partition"), "3\n")?;
        std::fs::write(nvme2.join("dev"), "259:1\n")?;
        std::os::unix::fs::symlink(&nvme0, sys_block.join("259:0"))?;
        std::os::unix::fs::symlink(&nvme1, sys_block.join("259:2"))?;
        std::os::unix::fs::symlink(&nvme1p3, sys_block.join("259:5"))?;
        std::os::unix::fs::symlink(&nvme2, sys_block.join("259:1"))?;
        let dm0 = devices.join("dm-0");
        std::fs::create_dir_all(dm0.join("slaves"))?;
        std::fs::write(dm0.join("dev"), "252:0\n")?;
        std::os::unix::fs::symlink(&nvme0, dm0.join("slaves/nvme0n1"))?;
        std::os::unix::fs::symlink(&nvme1p3, dm0.join("slaves/nvme1n1p3"))?;
        std::os::unix::fs::symlink(&nvme2, dm0.join("slaves/nvme2n1"))?;
        std::os::unix::fs::symlink(&dm0, sys_block.join("252:0"))?;
        std::fs::create_dir_all(root.join("proc/self"))?;
        let existing_upper = root.join("existing_upper");
        std::fs::create_dir_all(&existing_upper)?;
        std::fs::write(root.join("not_a_dir"), b"x")?;
        std::fs::write(
            root.join("proc/self/mountinfo"),
            concat!(
                "28 24 0:25 / /run rw - tmpfs tmpfs rw\n",
                "29 24 0:26 / /content rw - overlay overlay rw,upperdir=/missing/host/upper,lowerdir=/missing/host/lower\n",
                "30 24 0:27 / /bad rw - overlay overlay rw,upperdir=/not_a_dir/upper,lowerdir=/missing/host/lower\n",
                "31 24 0:28 / /resolved rw - overlay overlay rw,upperdir=/existing_upper,lowerdir=/missing/host/lower\n",
                "32 24 0:29 /@ /btrfs_single rw - btrfs /dev/dm-0 rw,subvol=/@\n",
                "33 24 0:30 /@ /btrfs_multi rw - btrfs /dev/nvme0n1 rw,subvol=/@\n",
                "34 24 0:31 / /zfs_models rw - zfs rpool/models rw\n",
                "35 24 0:32 / /btrfs_bad rw - btrfs /not_a_dir/dev rw\n",
                "36 24 0:33 / /btrfs_missing rw - btrfs /dev/missing_btrfs_dev rw\n",
            ),
        )?;
        let btrfs_features = root.join("sys/fs/btrfs/features");
        std::fs::create_dir_all(&btrfs_features)?;
        std::fs::write(root.join("sys/fs/btrfs/attr"), b"1\n")?;
        let btrfs_devs = root.join("sys/fs/btrfs/11111111-2222-3333-4444-555555555555/devices");
        std::fs::create_dir_all(&btrfs_devs)?;
        std::os::unix::fs::symlink(&nvme0, btrfs_devs.join("nvme0n1"))?;
        std::os::unix::fs::symlink(&nvme2, btrfs_devs.join("nvme2n1"))?;
        let makedev = |maj: u64, min: u64| libc::makedev(maj as u32, min as u32);
        assert_eq!(
            block_drive_count_for_dev(makedev(8, 1), &root, &root)?,
            (1, "sysfs_block".into())
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(252, 1), &root, &root)?,
            (1, "sysfs_block".into())
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(252, 0), &root, &root)?,
            (3, "sysfs_block".into())
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(0, 25), &root, &root)?,
            (1, "virtual_fs".into())
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(0, 26), &root, &root)?,
            (1, "overlay_backing_unresolved".into())
        );
        let non_enoent = block_drive_count_for_dev(makedev(0, 27), &root, &root)
            .err()
            .context("ENOTDIR overlay backing stat must error")?;
        assert!(
            non_enoent.to_string().contains("not_a_dir/upper"),
            "unexpected ENOTDIR error: {non_enoent:#}"
        );
        assert_eq!(
            block_drive_count_for_dev_with(makedev(0, 28), &root, &root, &|path| {
                assert_eq!(path, existing_upper.as_path());
                Ok(PathStat {
                    dev: makedev(252, 0),
                    rdev: 0,
                    is_block: false,
                })
            })?,
            (3, "sysfs_block".into())
        );
        assert_eq!(
            block_drive_count_for_dev_with(makedev(0, 29), &root, &root, &|path| {
                assert_eq!(path, root.join("dev/dm-0").as_path());
                Ok(PathStat {
                    dev: makedev(0, 5),
                    rdev: makedev(252, 0),
                    is_block: true,
                })
            })?,
            (3, "mount_source".into())
        );
        assert_eq!(
            block_drive_count_for_dev_with(makedev(0, 30), &root, &root, &|path| {
                assert_eq!(path, root.join("dev/nvme0n1").as_path());
                Ok(PathStat {
                    dev: makedev(0, 5),
                    rdev: makedev(259, 0),
                    is_block: true,
                })
            })?,
            (2, "btrfs_devices".into())
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(0, 31), &root, &root)?,
            (1, "unresolved_fs:zfs".into())
        );
        let bad_src = block_drive_count_for_dev(makedev(0, 32), &root, &root)
            .err()
            .context("ENOTDIR mount source stat must error")?;
        assert!(
            bad_src.to_string().contains("not_a_dir/dev"),
            "unexpected ENOTDIR mount source error: {bad_src:#}"
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(0, 33), &root, &root)?,
            (1, "unresolved_fs:btrfs".into())
        );
        {
            use std::os::unix::fs::MetadataExt;
            let upper_dev = std::fs::metadata(&existing_upper)?.dev();
            let (umaj, umin) = (
                u64::from(libc::major(upper_dev)),
                u64::from(libc::minor(upper_dev)),
            );
            if umaj != 0 {
                let ov_root = root.join("overlay_real_stat");
                let ov_sys_block = ov_root.join("sys/dev/block");
                let ov_devs = ov_root.join("sys/devices");
                let leaf_maj = if umaj == 259 { 258 } else { 259 };
                std::fs::create_dir_all(&ov_sys_block)?;
                let dm_ov = ov_devs.join("dm-ov");
                std::fs::create_dir_all(dm_ov.join("slaves"))?;
                std::fs::write(dm_ov.join("dev"), format!("{umaj}:{umin}\n"))?;
                for (idx, min_id) in [0u64, 1, 2].into_iter().enumerate() {
                    let leaf = ov_devs.join(format!("disk{idx}"));
                    std::fs::create_dir_all(&leaf)?;
                    std::fs::write(leaf.join("dev"), format!("{leaf_maj}:{min_id}\n"))?;
                    std::os::unix::fs::symlink(
                        &leaf,
                        ov_sys_block.join(format!("{leaf_maj}:{min_id}")),
                    )?;
                    std::os::unix::fs::symlink(&leaf, dm_ov.join(format!("slaves/disk{idx}")))?;
                }
                std::os::unix::fs::symlink(&dm_ov, ov_sys_block.join(format!("{umaj}:{umin}")))?;
                std::fs::create_dir_all(ov_root.join("proc/self"))?;
                std::fs::create_dir_all(ov_root.join("existing_upper"))?;
                std::fs::write(
                    ov_root.join("proc/self/mountinfo"),
                    "31 24 0:28 / /resolved rw - overlay overlay rw,upperdir=/existing_upper,lowerdir=/missing/host/lower\n",
                )?;
                assert_eq!(
                    block_drive_count_for_dev(makedev(0, 28), &ov_root, &ov_root)?,
                    (3, "sysfs_block".into())
                );
            }
        }
        assert!(block_drive_count_for_dev(makedev(8, 99), &root, &root).is_err());

        // 2. Ring derivation for 4090 (drives=3) and T4 12.7 GiB (drives=1) across host budgets.
        let gib = 1usize << 30;
        let mib = 1usize << 20;
        let dit_specs = vec![
            ResidentRingSpec {
                src_bytes: 308 * mib,
                cast: FillCast::Raw,
            };
            12
        ];
        let vae_specs = vec![
            ResidentRingSpec {
                src_bytes: 128 * mib,
                cast: FillCast::F32ToBf16,
            };
            32
        ];
        // 4090 cold one-shot: drives=3, 43 GiB available -> in_flight=6, chunk=32 MiB.
        let p4090_dit = derive_resident_ring(
            &dit_specs,
            (3, 3),
            (43 * gib, RESIDENT_RING_HOST_RESERVE),
            4096,
        )?;
        assert!(p4090_dit.ring);
        assert_eq!(p4090_dit.in_flight, 6);
        assert_eq!(p4090_dit.chunk_bytes, 32 * mib);
        assert_eq!(p4090_dit.slot_bytes, 32 * mib);
        assert_eq!(p4090_dit.ring_bytes, 192 * mib);
        let p4090_vae = derive_resident_ring(
            &vae_specs,
            (3, 3),
            (6 * gib + 440 * mib, RESIDENT_RING_HOST_RESERVE),
            4096,
        )?;
        assert!(p4090_vae.ring);
        assert_eq!(p4090_vae.in_flight, 6);
        assert_eq!(p4090_vae.chunk_bytes, 32 * mib);
        assert_eq!(p4090_vae.slot_bytes, 16 * mib);
        assert_eq!(p4090_vae.ring_bytes, 96 * mib);

        // Colab T4 12.7 GiB (drives=1): fresh (10.5 GiB), tight (4.5 GiB), very tight (4.10 GiB),
        // extreme (4.02 GiB), and sub-minimum (4.005 GiB).
        let t4_specs = vec![
            ResidentRingSpec {
                src_bytes: 154 * mib,
                cast: FillCast::Bf16ToFp16,
            };
            12
        ];
        let t4_fresh = derive_resident_ring(
            &t4_specs,
            (1, 3),
            (10 * gib + 512 * mib, RESIDENT_RING_HOST_RESERVE),
            4096,
        )?;
        assert!(t4_fresh.ring);
        assert_eq!(t4_fresh.in_flight, 4);
        assert_eq!(t4_fresh.chunk_bytes, 32 * mib);
        assert_eq!(t4_fresh.ring_bytes, 128 * mib);

        let t4_tight = derive_resident_ring(
            &t4_specs,
            (1, 3),
            (4 * gib + 512 * mib, RESIDENT_RING_HOST_RESERVE),
            4096,
        )?;
        assert!(t4_tight.ring);
        assert_eq!(t4_tight.in_flight, 4);
        assert_eq!(t4_tight.chunk_bytes, 8 * mib);

        let t4_very_tight = derive_resident_ring(
            &t4_specs,
            (1, 3),
            (4 * gib + 100 * mib, RESIDENT_RING_HOST_RESERVE),
            4096,
        )?;
        assert!(t4_very_tight.ring);
        assert_eq!(t4_very_tight.in_flight, 4);
        assert_eq!(t4_very_tight.chunk_bytes, 8 * mib);

        let t4_min_chunk = derive_resident_ring(
            &t4_specs,
            (1, 3),
            (4 * gib + 40 * mib, RESIDENT_RING_HOST_RESERVE),
            4096,
        )?;
        assert!(t4_min_chunk.ring);
        assert_eq!(t4_min_chunk.in_flight, 4);
        assert_eq!(t4_min_chunk.chunk_bytes, 4 * mib);

        let t4_extreme = derive_resident_ring(
            &t4_specs,
            (1, 3),
            (4 * gib + 20 * mib, RESIDENT_RING_HOST_RESERVE),
            4096,
        )?;
        assert!(t4_extreme.ring);
        assert_eq!(t4_extreme.in_flight, 2);
        assert_eq!(t4_extreme.chunk_bytes, 4 * mib);

        let t4_serial = derive_resident_ring(
            &t4_specs,
            (1, 3),
            (4 * gib + 5 * mib, RESIDENT_RING_HOST_RESERVE),
            4096,
        )?;
        assert!(!t4_serial.ring);
        assert_eq!(t4_serial.in_flight, 1);

        // Small batch caps in_flight to chunk count.
        let two_chunks = vec![
            ResidentRingSpec {
                src_bytes: 64 * mib,
                cast: FillCast::Raw,
            };
            1
        ];
        let p_small = derive_resident_ring(
            &two_chunks,
            (3, 1),
            (43 * gib, RESIDENT_RING_HOST_RESERVE),
            4096,
        )?;
        assert!(p_small.ring);
        assert_eq!(p_small.chunks, 2);
        assert_eq!(p_small.in_flight, 2);
        Ok(())
    })();
    std::fs::remove_dir_all(&root).ok();
    result
}

#[test]
fn resident_planner_keeps_vae_preload_ring_on_4090_and_tight_budgets() -> Result<()> {
    use crate::prefill::{DenseStage, try_price_dense_stages};
    const MIB: usize = 1 << 20;
    const PAGE: usize = 2 << 20;

    // Recorded 4090 HyperFlow (#360 q3-B1) host/device budgets and stage geometries.
    let avail_4090 = 46_762_835_968usize;
    let rgb_staging = 33_554_432usize;
    let host_budget_4090 = avail_4090 - RESIDENT_RING_HOST_RESERVE - rgb_staging;
    let device_budget_4090 = 12_679_979_008usize;
    let rates_4090 = (19_185_568_991.886_97, 5_278_244_568.499_23);
    let cond_layer = 975_175_680usize;
    let cond_scratch = 262_144_000usize;
    let cond_layers = [cond_layer; 50];
    let dit_source = [
        385_351_680,
        308_252_672,
        462_414_848,
        385_351_680,
        77_059_584,
        385_351_680,
        77_070_336,
        77_052_416,
        77_063_168,
        115_551_744,
        77_056_000,
        77_052_416,
        115_540_992,
        115_576_832,
        115_591_168,
        192_665_088,
        115_540_992,
        115_562_496,
        385_351_680,
        308_224_000,
        77_052_416,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        385_351_680,
        423_872_512,
    ];
    let dit_device: Vec<usize> = dit_source.iter().map(|&b| b + 6_815_744).collect();
    let dit_fill_largest = [
        154_140_672,
        94_158_848,
        179_888_128,
        154_140_672,
        23_367_680,
        154_140_672,
        24_170_496,
        32_112_640,
        32_141_312,
        42_377_216,
        20_701_184,
        31_023_104,
        42_090_496,
        44_900_352,
        44_126_208,
        65_572_864,
        42_692_608,
        40_628_224,
        154_140_672,
        87_764_992,
        32_141_312,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
        154_140_672,
    ];
    let dec_device = [134_295_552usize; 36];
    let dec_source = [268_591_104usize; 36];
    let vae_specs = vec![
        ResidentRingSpec {
            src_bytes: 128 * MIB,
            cast: FillCast::F32ToBf16,
        };
        72
    ];
    let vae_ring_floor = resident_ring_floor_bytes_for(&vae_specs, 3, 4096)?;
    assert_eq!(vae_ring_floor, 6 * (2 * MIB + 4 * MIB + 4096));

    let build_stages = |fill_workers: usize, preload_bytes: usize| {
        [
            DenseStage {
                device: &cond_layers,
                source: &cond_layers,
                visits: 1,
                load_scratch: cond_scratch,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
            DenseStage {
                device: &dit_device,
                source: &dit_source,
                visits: 6,
                load_scratch: 154_140_672,
                device_staging: 0,
                fill_largest: &dit_fill_largest,
                fill_workers,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
            DenseStage {
                device: &dec_device,
                source: &dec_source,
                visits: 35,
                load_scratch: 134_217_728,
                device_staging: 268_591_104,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: preload_bytes,
                compute_floor: 0.0,
            },
        ]
    };

    // Control: omitting live DiT fill bounce and VAE preload ring pins 31 conditioner layers,
    // leaving VideoDecoder::with_plan below the 4 GiB reserve so derive_resident_ring falls to serial.
    let uncounted = try_price_dense_stages(
        build_stages(0, 0),
        (device_budget_4090, host_budget_4090, PAGE),
        rates_4090,
        0.0,
        [2; 3],
    )?
    .context("uncounted 4090 plan")?;
    let uncounted_cond_host = uncounted.plans[0].host.iter().filter(|&&h| h).count();
    assert_eq!(uncounted_cond_host, 31);
    let uncounted_dit_bounce = 6 * uncounted.plans[1]
        .host
        .iter()
        .zip(&dit_fill_largest)
        .filter_map(|(&h, &b)| h.then_some(b))
        .max()
        .unwrap_or(0);
    assert_eq!(uncounted_dit_bounce, 924_844_032);
    let uncounted_vae_avail = avail_4090
        .saturating_sub(uncounted.plans[1].host_bytes)
        .saturating_sub(uncounted.plans[0].host_bytes)
        .saturating_sub(2 * cond_layer)
        .saturating_sub(uncounted_dit_bounce);
    let uncounted_ring = derive_resident_ring(
        &vae_specs,
        (3, 3),
        (uncounted_vae_avail, RESIDENT_RING_HOST_RESERVE),
        4096,
    )?;
    assert!(!uncounted_ring.ring);

    // Fixed planner: counts live DiT fill bounce (924.8 MB) and VAE preload ring (37.8 MB),
    // declines the 31st conditioner layer (pins 30), keeps 12 resident DiT blocks and full 6-worker ring.
    let fixed = try_price_dense_stages(
        build_stages(6, vae_ring_floor),
        (device_budget_4090, host_budget_4090, PAGE),
        rates_4090,
        0.0,
        [2; 3],
    )?
    .context("fixed 4090 plan")?;
    assert!(fixed.keeps_preload_ring);
    let fixed_cond_host = fixed.plans[0].host.iter().filter(|&&h| h).count();
    let fixed_dit_res = fixed.plans[1].slots.iter().filter(|s| s.is_none()).count();
    assert_eq!(fixed_dit_res, 12);
    assert_eq!(fixed.plans[1].host_bytes, 9_363_594_240);
    assert_eq!(fixed.plans[2].slot_bytes, 0);
    assert_eq!(fixed_cond_host, 30);
    // Even subtracting 160 MiB of pinned-page-table/CUDA overhead observed on 4090, the ring holds.
    let fixed_vae_avail = avail_4090
        - fixed.plans[1].host_bytes
        - fixed.plans[0].host_bytes
        - 2 * cond_layer
        - 160 * MIB
        - uncounted_dit_bounce;
    let fixed_ring = derive_resident_ring(
        &vae_specs,
        (3, 3),
        (fixed_vae_avail, RESIDENT_RING_HOST_RESERVE),
        4096,
    )?;
    assert!(fixed_ring.ring);
    assert_eq!(fixed_ring.in_flight, 6);

    // Planted tight-budget boundary: 1 B below the ring-preserving threshold for 2 conditioner
    // layers declines the 2nd layer to keep the ring; +1 B admits it and still keeps the ring.
    let tight_cond = [100 * MIB; 6];
    let tight_dit = [80 * MIB; 4];
    let tight_dit_largest = [20 * MIB; 4];
    let tight_dec = [40 * MIB; 2];
    let tight_stages = [
        DenseStage {
            device: &tight_cond,
            source: &tight_cond,
            visits: 1,
            load_scratch: 10 * MIB,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        },
        DenseStage {
            device: &tight_dit,
            source: &tight_dit,
            visits: 6,
            load_scratch: 20 * MIB,
            device_staging: 0,
            fill_largest: &tight_dit_largest,
            fill_workers: 4,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        },
        DenseStage {
            device: &tight_dec,
            source: &tight_dec,
            visits: 1,
            load_scratch: 10 * MIB,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: vae_ring_floor,
            compute_floor: 0.0,
        },
    ];
    // Device fits decoder resident (80 MiB) + dit 2 slots (164 MiB) + cond 2 slots (204 MiB)
    // + 10 mapping pages (20 MiB), leaving no room for any resident dit or cond layer.
    let tight_dev = 448 * MIB + 10 * PAGE;
    // 2 cond pinned (200 MiB) + 2 cond supply (220 MiB) + 4 dit pinned (320 MiB)
    // + dit bounce (4 * 20 MiB = 80 MiB) + vae_ring_floor.
    let exact_for_two =
        2 * 100 * MIB + 2 * 110 * MIB + 4 * 80 * MIB + 4 * 20 * MIB + vae_ring_floor;
    let one_short = try_price_dense_stages(
        tight_stages,
        (tight_dev, exact_for_two - 1, PAGE),
        (19.0e9, 4.0e9),
        0.0,
        [2; 3],
    )?
    .context("tight one-short plan")?;
    assert!(one_short.keeps_preload_ring);
    assert_eq!(one_short.plans[0].host.iter().filter(|&&h| h).count(), 1);
    assert_eq!(one_short.plans[1].host.iter().filter(|&&h| h).count(), 4);
    let one_short_avail = RESIDENT_RING_HOST_RESERVE + (exact_for_two - 1)
        - one_short.plans[0].host_bytes
        - 2 * 110 * MIB
        - one_short.plans[1].host_bytes
        - 4 * 20 * MIB;
    let one_short_ring = derive_resident_ring(
        &vae_specs,
        (3, 3),
        (one_short_avail, RESIDENT_RING_HOST_RESERVE),
        4096,
    )?;
    assert!(one_short_ring.ring);
    assert_eq!(one_short_ring.in_flight, 6);

    let exact = try_price_dense_stages(
        tight_stages,
        (tight_dev, exact_for_two, PAGE),
        (19.0e9, 4.0e9),
        0.0,
        [2; 3],
    )?
    .context("tight exact plan")?;
    assert!(exact.keeps_preload_ring);
    assert_eq!(exact.plans[0].host.iter().filter(|&&h| h).count(), 2);
    assert_eq!(exact.plans[1].host.iter().filter(|&&h| h).count(), 4);
    let exact_avail = RESIDENT_RING_HOST_RESERVE + exact_for_two
        - exact.plans[0].host_bytes
        - 2 * 110 * MIB
        - exact.plans[1].host_bytes
        - 4 * 20 * MIB;
    let exact_ring = derive_resident_ring(
        &vae_specs,
        (3, 3),
        (exact_avail, RESIDENT_RING_HOST_RESERVE),
        4096,
    )?;
    assert!(exact_ring.ring);
    assert_eq!(exact_ring.in_flight, 6);

    // Extreme tight budget: fits disk-only supplies (2*110 + 2*100 = 420 MiB) but not vae_ring_floor.
    let disk_only_budget = 2 * 110 * MIB + 2 * 100 * MIB;
    let extreme = try_price_dense_stages(
        tight_stages,
        (tight_dev, disk_only_budget, PAGE),
        (19.0e9, 4.0e9),
        0.0,
        [2; 3],
    )?
    .context("extreme tight budget must fall back instead of failing init")?;
    assert!(!extreme.keeps_preload_ring);
    assert_eq!(extreme.plans[0].host_bytes, 0);
    assert_eq!(extreme.plans[1].host_bytes, 0);
    assert_eq!(extreme.plans[2].slot_bytes, 0);
    Ok(())
}

#[test]
fn resident_ring_chunks_cover_every_byte_and_validate_every_chunk() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ff-h3-ring-chunks-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir)?;
    let result = (|| -> Result<()> {
        let unaligned = 137usize;
        let chunk_bytes = 4096usize;
        // Build 3 shards with coprime byte patterns across BF16, I8, and F32 tensors (> 3 chunks each).
        let bf16_elems = 7000usize;
        let bf16_bytes = bf16_elems * 2;
        let i8_bytes = 14003usize;
        let f32_elems = 3500usize;
        let f32_bytes = f32_elems * 4;

        let mut shard0 = vec![0x5au8; unaligned];
        for i in 0..bf16_elems {
            let v = bf16::from_f32(((i % 251) as f32 - 125.0) * 0.125);
            shard0.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        shard0.resize(shard0.len().next_multiple_of(4096) + 4096, 0);
        std::fs::write(dir.join("s0.bin"), &shard0)?;

        let mut shard1 = vec![0x3cu8; unaligned + 64];
        for i in 0..i8_bytes {
            shard1.push(((i * 7 + 13) % 251) as u8);
        }
        shard1.resize(shard1.len().next_multiple_of(4096) + 4096, 0);
        std::fs::write(dir.join("s1.bin"), &shard1)?;

        let mut shard2 = vec![0x7eu8; unaligned + 128];
        for i in 0..f32_elems {
            let v = ((i % 257) as f32 - 128.0) * 0.0625;
            shard2.extend_from_slice(&v.to_le_bytes());
        }
        shard2.resize(shard2.len().next_multiple_of(4096) + 4096, 0);
        std::fs::write(dir.join("s2.bin"), &shard2)?;

        let mk_entry = |shard: &str, dtype: Dtype, start: usize, bytes: usize| TensorEntry {
            dtype,
            shape: vec![bytes],
            shard: shard.to_owned(),
            bytes,
            load: true,
            data_start: start as u64,
            data_offsets: [0, bytes as u64],
            scope: crate::checkpoint::TensorScope::Text,
            layer: None,
            role: String::new(),
            scale_name: None,
            quant: None,
            swap_halves: false,
        };
        let e_bf16 = mk_entry("s0.bin", Dtype::BF16, unaligned, bf16_bytes);
        let e_i8 = mk_entry("s1.bin", Dtype::I8, unaligned + 64, i8_bytes);
        let e_f32 = mk_entry("s2.bin", Dtype::F32, unaligned + 128, f32_bytes);

        let requests = vec![
            ResidentRingRequest {
                name: "blk.dense.weight".into(),
                entry: e_bf16.clone(),
                destination: 0,
                dest_len: bf16_bytes,
                cast: FillCast::Raw,
            },
            ResidentRingRequest {
                name: "blk.dense.fp16".into(),
                entry: e_bf16.clone(),
                destination: 0,
                dest_len: bf16_bytes,
                cast: FillCast::Bf16ToFp16,
            },
            ResidentRingRequest {
                name: "blk.int8.qweight".into(),
                entry: e_i8.clone(),
                destination: 0,
                dest_len: i8_bytes,
                cast: FillCast::Raw,
            },
            ResidentRingRequest {
                name: "vae.f32.weight".into(),
                entry: e_f32.clone(),
                destination: 0,
                dest_len: f32_bytes,
                cast: FillCast::Raw,
            },
            ResidentRingRequest {
                name: "vae.bf16.weight".into(),
                entry: e_f32.clone(),
                destination: 0,
                dest_len: f32_bytes / 2,
                cast: FillCast::F32ToBf16,
            },
            ResidentRingRequest {
                name: "vae.fp16.weight".into(),
                entry: e_f32.clone(),
                destination: 0,
                dest_len: f32_bytes / 2,
                cast: FillCast::F32ToFp16,
            },
        ];
        let chunks = build_resident_chunks(&requests, chunk_bytes)?;
        ensure!(chunks.len() >= 20, "expected >= 3 chunks per tensor");

        let mut reader = EntryReader::new(&dir);
        let readers = reader.open_shards(["s0.bin", "s1.bin", "s2.bin"].into_iter())?;
        let mut bounce = AlignedBytes::new(4096, 4096)?;

        // Full-tensor references + chunked reassembly parity.
        let mut refs: Vec<Vec<u8>> = Vec::new();
        let mut got: Vec<Vec<u8>> = Vec::new();
        for req in &requests {
            let mut full = vec![0u8; req.dest_len];
            EntryReader::read_bounced(
                readers,
                &req.name,
                &req.entry,
                req.cast,
                &mut full,
                &mut bounce,
            )?;
            resident_raw_finite(&req.name, &req.entry, req.cast, &full)?;
            refs.push(full);
            got.push(vec![0u8; req.dest_len]);
        }
        for chunk in &chunks {
            let req = &requests[chunk.request];
            let dst_off = usize::try_from(chunk.dst_ptr)?;
            let slice = &mut got[chunk.request][dst_off..dst_off + chunk.dst_len];
            EntryReader::read_bounced_range(
                readers,
                &req.name,
                &req.entry,
                (chunk.src_offset, chunk.src_len),
                req.cast,
                slice,
                &mut bounce,
            )?;
            resident_raw_finite(&req.name, &req.entry, req.cast, slice)?;
        }
        for (req, (expected, actual)) in requests.iter().zip(refs.iter().zip(&got)) {
            ensure!(
                expected == actual,
                "{}: chunked reassembly differed",
                req.name
            );
        }

        // Discriminating control: misplace chunk 1 destination offset by +2 bytes.
        let mut bad_chunks = chunks.clone();
        bad_chunks[1].dst_ptr += 2;
        let mut bad = vec![0u8; bf16_bytes];
        for chunk in bad_chunks.iter().filter(|c| c.request == 0) {
            let dst_off = usize::try_from(chunk.dst_ptr)?;
            let slice = &mut bad[dst_off..dst_off + chunk.dst_len];
            EntryReader::read_bounced_range(
                readers,
                &requests[0].name,
                &requests[0].entry,
                (chunk.src_offset, chunk.src_len),
                requests[0].cast,
                slice,
                &mut bounce,
            )?;
        }
        ensure!(bad != refs[0], "misplaced chunk offset went undetected");

        // Planted non-finite BF16 (NaN) in final chunk -> rejected naming tensor.
        let mut bad_s0 = shard0.clone();
        let last_elem_off = unaligned + 2 * (bf16_elems - 1);
        bad_s0[last_elem_off..last_elem_off + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        std::fs::write(dir.join("s0_nan.bin"), &bad_s0)?;
        let e_nan = mk_entry("s0_nan.bin", Dtype::BF16, unaligned, bf16_bytes);
        // Planted sm75 BF16->FP16 overflow (65536.0 = 0x4780) in chunk 2 -> rejected naming tensor.
        let mut ovf_s0 = shard0.clone();
        let mid_elem_off = unaligned + 2 * chunk_bytes + 16;
        ovf_s0[mid_elem_off..mid_elem_off + 2]
            .copy_from_slice(&bf16::from_f32(65_536.0).to_bits().to_le_bytes());
        std::fs::write(dir.join("s0_ovf.bin"), &ovf_s0)?;
        let e_ovf = mk_entry("s0_ovf.bin", Dtype::BF16, unaligned, bf16_bytes);
        // Planted F32 +Inf and F32->FP16 overflow (70000.0) in middle chunk -> rejected naming tensor.
        let mut bad_s2 = shard2.clone();
        let f32_mid = unaligned + 128 + chunk_bytes + 16;
        bad_s2[f32_mid..f32_mid + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        std::fs::write(dir.join("s2_inf.bin"), &bad_s2)?;
        let e_inf = mk_entry("s2_inf.bin", Dtype::F32, unaligned + 128, f32_bytes);
        let mut ovf_s2 = shard2.clone();
        ovf_s2[f32_mid..f32_mid + 4].copy_from_slice(&70_000.0f32.to_le_bytes());
        std::fs::write(dir.join("s2_fp16_ovf.bin"), &ovf_s2)?;
        let e_f32_ovf = mk_entry("s2_fp16_ovf.bin", Dtype::F32, unaligned + 128, f32_bytes);

        let mut check_reader = EntryReader::new(&dir);
        let check_readers = check_reader.open_shards(
            ["s0_nan.bin", "s0_ovf.bin", "s2_inf.bin", "s2_fp16_ovf.bin"].into_iter(),
        )?;
        let mut verify_reject = |name: &str, entry: &TensorEntry, cast: FillCast| -> Result<()> {
            let req = vec![ResidentRingRequest {
                name: name.to_owned(),
                entry: entry.clone(),
                destination: 0,
                dest_len: dest_bytes_for_src_chunk(cast, entry.bytes)?,
                cast,
            }];
            let chunks = build_resident_chunks(&req, chunk_bytes)?;
            let mut err_seen = None;
            for chunk in &chunks {
                let mut buf = vec![0u8; chunk.dst_len];
                let res = EntryReader::read_bounced_range(
                    check_readers,
                    name,
                    entry,
                    (chunk.src_offset, chunk.src_len),
                    cast,
                    &mut buf,
                    &mut bounce,
                )
                .and_then(|()| resident_raw_finite(name, entry, cast, &buf));
                if let Err(error) = res {
                    err_seen = Some(error);
                    break;
                }
            }
            let error = err_seen.with_context(|| format!("{name} fault was not rejected"))?;
            ensure!(
                format!("{error:#}").contains(name),
                "error did not name tensor {name}: {error:#}"
            );
            Ok(())
        };
        verify_reject("planted.bf16.nan", &e_nan, FillCast::Raw)?;
        verify_reject("planted.sm75.bf16_ovf", &e_ovf, FillCast::Bf16ToFp16)?;
        verify_reject("planted.f32.inf_raw", &e_inf, FillCast::Raw)?;
        verify_reject("planted.f32.inf_narrow", &e_inf, FillCast::F32ToBf16)?;
        verify_reject("planted.sm75.f32_ovf", &e_f32_ovf, FillCast::F32ToFp16)?;
        Ok(())
    })();
    std::fs::remove_dir_all(&dir).ok();
    result
}

#[test]
#[ignore = "requires a reserved GPU window"]
fn resident_ring_upload_matches_serial_and_catches_misplaced_chunk() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let dir = std::env::temp_dir().join(format!("ff-h3-ring-gpu-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir)?;
    let result = (|| -> Result<()> {
        let chunk_bytes = 64 * 1024usize;
        let unaligned = 259usize;
        let bf16_elems = 100_000usize;
        let bf16_bytes = bf16_elems * 2;
        let lr_rows = 31usize;
        let lr_pitch = crate::minimax_h3::stored_low_rank_pitch(lr_rows);
        let lr_cols = 4096usize;
        let lr_bytes = lr_rows * lr_cols * 2;
        let i8_bytes = 205_003usize;
        let f32_elems = 50_000usize;
        let f32_bytes = f32_elems * 4;

        let mut s0 = vec![0x11u8; unaligned];
        for i in 0..bf16_elems {
            let v = bf16::from_f32(((i % 251) as f32 - 125.0) * 0.25);
            s0.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let lr_start = s0.len();
        for i in 0..(lr_rows * lr_cols) {
            let v = bf16::from_f32(((i % 197) as f32 - 98.0) * 0.5);
            s0.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        s0.resize(s0.len().next_multiple_of(4096) + 4096, 0);
        std::fs::write(dir.join("s0.bin"), &s0)?;

        let mut s1 = vec![0x22u8; unaligned + 32];
        for i in 0..i8_bytes {
            s1.push(((i * 11 + 5) % 251) as u8);
        }
        s1.resize(s1.len().next_multiple_of(4096) + 4096, 0);
        std::fs::write(dir.join("s1.bin"), &s1)?;

        let mut s2 = vec![0x33u8; unaligned + 96];
        for i in 0..f32_elems {
            let v = ((i % 257) as f32 - 128.0) * 0.125;
            s2.extend_from_slice(&v.to_le_bytes());
        }
        s2.resize(s2.len().next_multiple_of(4096) + 4096, 0);
        std::fs::write(dir.join("s2.bin"), &s2)?;

        let mk = |shard: &str, dtype: Dtype, start: usize, bytes: usize| TensorEntry {
            dtype,
            shape: vec![bytes],
            shard: shard.to_owned(),
            bytes,
            load: true,
            data_start: start as u64,
            data_offsets: [0, bytes as u64],
            scope: crate::checkpoint::TensorScope::Text,
            layer: None,
            role: String::new(),
            scale_name: None,
            quant: None,
            swap_halves: false,
        };
        let e_bf16 = mk("s0.bin", Dtype::BF16, unaligned, bf16_bytes);
        let e_lr = mk("s0.bin", Dtype::BF16, lr_start, lr_bytes);
        let e_i8 = mk("s1.bin", Dtype::I8, unaligned + 32, i8_bytes);
        let e_f32 = mk("s2.bin", Dtype::F32, unaligned + 96, f32_bytes);

        let d_bf16 = unsafe { s.alloc::<u8>(bf16_bytes)? };
        let d_bf16_fp16 = unsafe { s.alloc::<u8>(bf16_bytes)? };
        let d_lr = s.alloc_zeros::<u8>(lr_pitch * lr_cols * 2)?;
        let d_i8 = unsafe { s.alloc::<u8>(i8_bytes)? };
        let d_f32_bf16 = unsafe { s.alloc::<u8>(f32_bytes / 2)? };

        let requests = vec![
            ResidentRingRequest {
                name: "gpu.bf16.raw".into(),
                entry: e_bf16.clone(),
                destination: pointer(&d_bf16, s),
                dest_len: bf16_bytes,
                cast: FillCast::Raw,
            },
            ResidentRingRequest {
                name: "gpu.bf16.sm75".into(),
                entry: e_bf16.clone(),
                destination: pointer(&d_bf16_fp16, s),
                dest_len: bf16_bytes,
                cast: FillCast::Bf16ToFp16,
            },
            ResidentRingRequest {
                name: "gpu.lowrank.down".into(),
                entry: e_lr.clone(),
                destination: pointer(&d_lr, s),
                dest_len: lr_bytes,
                cast: FillCast::Raw,
            },
            ResidentRingRequest {
                name: "gpu.i8.qweight".into(),
                entry: e_i8.clone(),
                destination: pointer(&d_i8, s),
                dest_len: i8_bytes,
                cast: FillCast::Raw,
            },
            ResidentRingRequest {
                name: "gpu.f32.bf16".into(),
                entry: e_f32.clone(),
                destination: pointer(&d_f32_bf16, s),
                dest_len: f32_bytes / 2,
                cast: FillCast::F32ToBf16,
            },
        ];
        let chunks = build_resident_chunks(&requests, chunk_bytes)?;
        let plan = ResidentRingPlan {
            ring: true,
            drives: 3,
            shards: 3,
            tensors: requests.len(),
            chunks: chunks.len(),
            in_flight: 4,
            chunk_bytes,
            slot_bytes: chunk_bytes,
            ring_bytes: 4 * chunk_bytes,
            bounce_bound_bytes: 4 * (chunk_bytes + 4096),
            host_available_bytes: 16 << 30,
            host_reserve_bytes: RESIDENT_RING_HOST_RESERVE,
        };
        execute_resident_ring(&device, &dir, &requests, &chunks, &plan)?;

        let mut reader = EntryReader::new(&dir);
        let readers = reader.open_shards(["s0.bin", "s1.bin", "s2.bin"].into_iter())?;
        let mut bounce = AlignedBytes::new(4096, 4096)?;
        let got_slices = [
            s.clone_dtoh(&d_bf16)?,
            s.clone_dtoh(&d_bf16_fp16)?,
            s.clone_dtoh(&d_lr)?,
            s.clone_dtoh(&d_i8)?,
            s.clone_dtoh(&d_f32_bf16)?,
        ];
        for (index, (req, got)) in requests.iter().zip(&got_slices).enumerate() {
            let mut expected = vec![0u8; req.dest_len];
            EntryReader::read_bounced(
                readers,
                &req.name,
                &req.entry,
                req.cast,
                &mut expected,
                &mut bounce,
            )?;
            ensure!(
                &got[..req.dest_len] == expected.as_slice(),
                "{}: GPU ring bytes differed from serial",
                req.name
            );
            if index == 2 {
                ensure!(
                    got[lr_bytes..].iter().all(|&b| b == 0),
                    "low-rank over-read tail was overwritten"
                );
            }
        }

        // Discriminating control: swap chunk 0 and chunk 1 destination offsets (disjoint, deterministic).
        let mut bad_chunks = chunks.clone();
        let p0 = bad_chunks[0].dst_ptr;
        bad_chunks[0].dst_ptr = bad_chunks[1].dst_ptr;
        bad_chunks[1].dst_ptr = p0;
        execute_resident_ring(&device, &dir, &requests, &bad_chunks, &plan)?;
        let got_bad = s.clone_dtoh(&d_bf16)?;
        ensure!(
            got_bad != got_slices[0],
            "misplaced GPU chunk offset matched serial reference"
        );

        // GPU chunk-level validation controls: NaN (BF16 Raw) and sm75 FP16 overflow in chunk 2.
        let mut s0_nan = s0.clone();
        let pos = unaligned + 2 * chunk_bytes + 8;
        s0_nan[pos..pos + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        std::fs::write(dir.join("s0_nan.bin"), &s0_nan)?;
        let nan_req = vec![ResidentRingRequest {
            name: "gpu.planted.nan".into(),
            entry: mk("s0_nan.bin", Dtype::BF16, unaligned, bf16_bytes),
            destination: pointer(&d_bf16, s),
            dest_len: bf16_bytes,
            cast: FillCast::Raw,
        }];
        let nan_chunks = build_resident_chunks(&nan_req, chunk_bytes)?;
        let err = execute_resident_ring(&device, &dir, &nan_req, &nan_chunks, &plan)
            .expect_err("GPU ring accepted NaN in chunk 2");
        ensure!(format!("{err:#}").contains("gpu.planted.nan"), "{err:#}");

        let mut s0_ovf = s0.clone();
        s0_ovf[pos..pos + 2].copy_from_slice(&bf16::from_f32(65_536.0).to_bits().to_le_bytes());
        std::fs::write(dir.join("s0_ovf.bin"), &s0_ovf)?;
        let ovf_req = vec![ResidentRingRequest {
            name: "gpu.planted.sm75_ovf".into(),
            entry: mk("s0_ovf.bin", Dtype::BF16, unaligned, bf16_bytes),
            destination: pointer(&d_bf16_fp16, s),
            dest_len: bf16_bytes,
            cast: FillCast::Bf16ToFp16,
        }];
        let ovf_chunks = build_resident_chunks(&ovf_req, chunk_bytes)?;
        let err = execute_resident_ring(&device, &dir, &ovf_req, &ovf_chunks, &plan)
            .expect_err("GPU ring accepted sm75 FP16 overflow in chunk 2");
        ensure!(
            format!("{err:#}").contains("gpu.planted.sm75_ovf"),
            "{err:#}"
        );
        println!(
            "PASS resident_ring_upload tensors={} chunks={} misplaced_chunk=detected nan_chunk=rejected sm75_ovf_chunk=rejected",
            requests.len(),
            chunks.len()
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&dir).ok();
    result
}
