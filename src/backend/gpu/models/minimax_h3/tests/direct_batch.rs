use super::super::*;

#[test]
fn conditioner_resident_blocks_follow_placement() -> Result<()> {
    let layer_bytes = 975_175_680;
    let layers = [layer_bytes; 50];
    let name = |i| format!("model.language_model.layers.{i}");
    let expected = |count: usize| {
        let m = 50 - count;
        let streamed: Vec<usize> = (0..m).map(|j| 49 - (m - 1 - j) * 50 / m).collect();
        (0..50)
            .filter(|i| !streamed.contains(i))
            .map(|i| (i, name(i)))
            .collect::<Vec<_>>()
    };
    for kept in [0, 19, 21] {
        let plan = crate::generate::prefill::DensePlacement::new(
            &layers,
            None,
            (kept + 2) * layer_bytes,
            0,
        )?;
        assert_eq!(resident_block_names(50, Some(&plan), name), expected(kept));
        assert_eq!(plan.disk_bytes, (50 - kept) * layer_bytes);
    }
    assert_eq!(resident_block_names(50, None, name), expected(50));
    let mut mixed =
        crate::generate::prefill::DensePlacement::new(&layers, None, 3 * layer_bytes, layer_bytes)?;
    assert_eq!(resident_block_names(50, Some(&mixed), name), [(0, name(0))]);
    mixed.slots.swap(0, 31);
    mixed.host.swap(0, 31);
    assert_eq!(
        resident_block_names(50, Some(&mixed), name),
        [(31, name(31))]
    );
    Ok(())
}

/// The published layout of one conditioner layer: seven projections in manifest name order, each
/// at a shard offset that is no multiple of the disk alignment.
const LAYER_PROJECTIONS: [(&str, [usize; 2], u64); 7] = [
    ("mlp.down_proj.weight", [5120, 25600], 0),
    ("mlp.gate_proj.weight", [25600, 5120], 262_144_000),
    ("mlp.up_proj.weight", [25600, 5120], 524_288_000),
    ("self_attn.k_proj.weight", [1024, 5120], 786_432_000),
    ("self_attn.o_proj.weight", [5120, 8192], 796_917_760),
    ("self_attn.q_proj.weight", [8192, 5120], 880_803_840),
    ("self_attn.v_proj.weight", [1024, 5120], 964_689_920),
];

/// The manifest of one conditioner layer that holds `LAYER_PROJECTIONS`.
fn layer_seventeen_manifest() -> (String, TensorManifest) {
    let block = "model.language_model.layers.17";
    let mut manifest = TensorManifest {
        entries: BTreeMap::new(),
        resident_bytes: 0,
    };
    for (i, (role, shape, _)) in LAYER_PROJECTIONS.iter().enumerate() {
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
                scope: crate::format::checkpoint::TensorScope::Text,
                layer: Some(17),
                role: role.to_string(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        );
    }
    (block.to_owned(), manifest)
}

#[test]
fn conditioner_ring_keeps_published_projection_offsets() -> Result<()> {
    let (block, manifest) = layer_seventeen_manifest();
    let projections = LAYER_PROJECTIONS;
    let (layout, elements) = matrix_layout(&manifest, &block, &TEXT_ROLES)?;
    assert_eq!(2 * elements, 975_175_680);
    assert!(matrix_layout(&manifest, &block, &LINEAR_ROLES).is_err());
    let at = 0x1_0000_0100;
    for (fp16, cast) in [(false, FillCast::Raw), (true, FillCast::Bf16ToFp16)] {
        let base = Source::new(Path::new("."), &manifest, fp16);
        let mut requests = Vec::new();
        dense_ring_requests(&base, &block, &layout, at, &mut requests)?;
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

/// An in-place layer's view table follows the published layout, and its views exist only between
/// a `bind` and the `unbind` that follows: unbound they are an error naming the layer and the
/// matrix, bound they equal the views of a fixed layer at the same address.
#[test]
fn conditioner_in_place_views_follow_the_slot_only_between_bind_and_unbind() -> Result<()> {
    let (block, manifest) = layer_seventeen_manifest();
    let (layout, _) = matrix_layout(&manifest, &block, &TEXT_ROLES)?;
    // The layout counts elements; the table gives bytes.
    let offset = |role: &str| {
        LAYER_PROJECTIONS
            .iter()
            .find(|p| p.0 == role)
            .map(|p| p.2 as usize / 2)
            .context("projection missing")
    };
    let shapes = matrix_shapes(&block, &layout)?;
    assert_eq!(
        shapes,
        [
            (offset("self_attn.q_proj.weight")?, [8192, 5120]),
            (offset("self_attn.k_proj.weight")?, [1024, 5120]),
            (offset("self_attn.v_proj.weight")?, [1024, 5120]),
            (offset("self_attn.o_proj.weight")?, [5120, 8192]),
            (offset("mlp.gate_proj.weight")?, [51200, 5120]),
            (offset("mlp.down_proj.weight")?, [5120, 25600]),
        ]
    );
    // Two 2 MiB-aligned supply slots.
    let (first, second) = (0x2_0000_0000u64, 0x2_0200_0000u64);
    let mut fixed = MatrixViews::fixed(&block, first, &shapes)?;
    let mut rebound = MatrixViews::in_place(&block, shapes);
    assert!(!fixed.is_in_place() && rebound.is_in_place());
    let matrices = [
        Matrix::Q,
        Matrix::K,
        Matrix::V,
        Matrix::O,
        Matrix::GateUp,
        Matrix::Down,
    ];
    for matrix in matrices {
        let error = format!(
            "{:#}",
            rebound
                .matrix(matrix)
                .expect_err("an unbound layer returned a view")
        );
        assert!(
            error.contains(&block) && error.contains(matrix.name()),
            "{error}"
        );
    }
    assert!(
        fixed.bind(second).is_err(),
        "a layer with a fixed address rebound its views"
    );
    for (at, shift) in [(first, 0), (second, second - first)] {
        rebound.bind(at)?;
        for matrix in matrices {
            let (view, reference) = (rebound.matrix(matrix)?, fixed.matrix(matrix)?);
            assert_eq!(
                (view.ptr, view.shape, view.stride),
                (reference.ptr + shift, reference.shape, reference.stride)
            );
        }
        rebound.unbind();
        assert!(
            matrices
                .iter()
                .all(|matrix| rebound.matrix(*matrix).is_err()),
            "a view outlived its visit"
        );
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
        data_offsets: [0, bytes as u64],
        scope: crate::format::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let starts = [align + 96, 32 * align + 33];
    let entries = starts.map(|offset| {
        let bytes = 5 * align / 2;
        let mut tensor = entry(align as u64, bytes);
        let relative = (offset - align) as u64;
        tensor.data_offsets = [relative, relative + bytes as u64];
        tensor
    });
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
            finite: None,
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
        let start = starts[index];
        let want = &file[start..start + entry.bytes];
        ensure!(got == want, "tensor {index}: batch bytes differ");
        let other = &entries[1 - index];
        assert_eq!(reader.read("serial", entry)?, want);
        assert_ne!(reader.read("swapped", other)?, want);
    }
    let size = 40 << 20;
    let mut payload = vec![0u8; size + align];
    for (i, dst) in payload[137..137 + size]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        dst.copy_from_slice(&(1.0 + (i % 251) as f32 / 256.0).to_le_bytes());
    }
    std::fs::write(&shard, payload)?;
    let mut reader = EntryReader::new(&dir);
    let readers = reader.open_shards(["shard.bin"].into_iter())?;
    let alignment = readers["shard.bin"].alignment as usize;
    let window = budget_fill::fill_window_bytes(size, alignment)?;
    assert_eq!(window, 32 << 20);
    assert!(budget_fill::fill_window_bytes(size, window).is_err());
    let mut tensor = entry(137, size);
    for cast in [
        FillCast::Raw,
        FillCast::Bf16ToFp16,
        FillCast::F32ToBf16,
        FillCast::F32ToFp16,
    ] {
        let n = dest_bytes_for_src_chunk(cast, size)?;
        if n < size {
            tensor.dtype = Dtype::F32;
            tensor.shape = vec![size / 4];
        }
        let mut got = vec![0u8; n];
        let mut full = got.clone();
        let mut bounce = AlignedBytes::new(window, alignment)?;
        EntryReader::read_bounced(readers, "split", &tensor, cast, &mut got, &mut bounce)?;
        assert_eq!(bounce.len(), window);
        EntryReader::read_bounced_range(
            readers,
            "whole",
            &tensor,
            (0, size),
            cast,
            &mut full,
            &mut bounce,
        )?;
        ensure!(got == full, "segmented {cast:?}");
    }
    let mut invalid = entry(0, align);
    invalid.data_offsets[1] -= 1;
    assert!(reader.read_range("truncated", &invalid, 0, 2).is_err());
    let overflow = entry(u64::MAX - 1, align);
    assert!(reader.read_range("overflow", &overflow, 0, 1).is_err());
    reader.read_many_direct(&mut [], 1)?;
    let entry = &entries[0];
    let mut overlap = [
        DirectRead {
            finite: None,
            name: "t",
            entry,
            dest: arena.as_mut().as_mut_ptr(),
            dest_len: total,
            cast: FillCast::Raw,
        },
        DirectRead {
            finite: None,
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
        data_offsets: [0, align as u64],
        scope: crate::format::checkpoint::TensorScope::Text,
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
    let mut pending = PendingFill::spawn(&dir, vec![request.clone()], FillBounce::reserve(0))?;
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
    let mut tensor = TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![align / 2],
        shard: "shard.bin".to_owned(),
        bytes: align,
        load: true,
        data_start: align as u64,
        data_offsets: [0, align as u64],
        scope: crate::format::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let mut file = vec![0u8; 4 * align];
    let last = 3 * align - 2;
    file[last..last + 2].copy_from_slice(&0x7f7fu16.to_le_bytes());
    std::fs::write(dir.join("shard.bin"), &file)?;
    let mut windows = Vec::new();
    let base = arena_ok.as_mut().as_mut_ptr();
    for (index, name) in ["first", "second"].into_iter().enumerate() {
        tensor.data_start = ((index + 1) * align) as u64;
        // SAFETY: the two disjoint windows stay live through both joins.
        let dest = unsafe { base.add(index * align) };
        windows.push(OwnedRead::new(name, &tensor, dest, align, FillCast::Raw).checked());
    }
    let mut spent = PendingFill::spawn(&dir, windows.clone(), FillBounce::reserve(0))?;
    spent.join_fill()?;
    ensure!(spent.thread.is_none(), "successful join kept the thread");
    spent.join_fill()?;
    file[last..last + 2].copy_from_slice(&0x7f80u16.to_le_bytes());
    std::fs::write(dir.join("shard.bin"), &file)?;
    let serial = run_fill_batch(&dir, &windows).expect_err("serial fill accepted infinity");
    let mut pending = PendingFill::spawn(&dir, windows, FillBounce::reserve(0))?;
    for _ in 0..2 {
        let err = pending
            .join_fill()
            .expect_err("background fill accepted infinity");
        ensure!(
            format!("{err:#}") == format!("{serial:#}")
                && format!("{err:#}").contains("second: nonfinite value"),
            "wrong host fill failure: {err:#} vs {serial:#}"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

/// The arena a blocked fill writes into must not free before the fill joins. A FIFO
/// shard blocks the worker in its O_DIRECT open until a writer appears, so the owner's
/// drop is observed in two orders: the tier's (join first) and the freed-arena-first
/// control that mirrors the reversed declaration order. Each fill reads its own FIFO:
/// a writer's open of one FIFO waits for that FIFO's reader alone, whatever the order
/// the two workers reach their opens in.
#[test]
fn dropping_a_tier_joins_its_fill_before_the_arena_frees() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ff-h3-filldrop-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let tier_fifo = dir.join("tier.bin");
    let control_fifo = dir.join("control.bin");
    for fifo in [&tier_fifo, &control_fifo] {
        let path = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes())
            .context("fifo path encoding")?;
        let rc = unsafe { libc::mkfifo(path.as_ptr(), 0o600) };
        ensure!(rc == 0, "mkfifo {fifo:?} failed: {rc}");
    }
    let align = 4096usize;
    let entry = |shard: &str| TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![align / 2],
        shard: shard.to_owned(),
        bytes: align,
        load: true,
        data_start: 0,
        data_offsets: [0, align as u64],
        scope: crate::format::checkpoint::TensorScope::Text,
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
    let spawn_pending = |arena: &mut AlignedBytes, shard: &str| -> Result<PendingFill> {
        PendingFill::spawn(
            &dir,
            vec![owned(entry(shard), arena, 0)],
            FillBounce::reserve(0),
        )
    };

    let mut arena = AlignedBytes::new(2 * align, align)?;
    let freed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let tier = TierOrder {
        fill: Some(spawn_pending(&mut arena, "tier.bin")?),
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
        fill: Some(spawn_pending(&mut control_arena, "control.bin")?),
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

    let tier_writer = std::fs::OpenOptions::new()
        .write(true)
        .open(&tier_fifo)
        .context("open tier fifo writer")?;
    let control_writer = std::fs::OpenOptions::new()
        .write(true)
        .open(&control_fifo)
        .context("open control fifo writer")?;
    drop((tier_writer, control_writer));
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
fn fill_finite_mask_follows_the_element() {
    use crate::format::tensors::runtime_half_finite;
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
fn bf16_to_fp16_fill_flushes_and_rejects_overflow() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ff-h3-fillcast-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let align = 4096usize;
    let entry = |dtype: Dtype, bytes: usize, elem: usize| TensorEntry {
        dtype,
        shape: vec![bytes / elem],
        shard: "shard.bin".to_owned(),
        bytes,
        load: true,
        data_start: 0,
        data_offsets: [0, bytes as u64],
        scope: crate::format::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    // The one tensor of `shard.bin` as written, filled into a new arena of `out_bytes` with `cast`.
    let fill = |name: &str,
                entry: &TensorEntry,
                out_bytes: usize,
                cast: FillCast|
     -> Result<(FillThread, AlignedBytes)> {
        let mut arena = AlignedBytes::new(out_bytes, align)?;
        let request = OwnedRead::new(name, entry, arena.as_mut().as_mut_ptr(), out_bytes, cast);
        Ok((FillThread::spawn(&dir, vec![request])?, arena))
    };

    // F32ToBf16 on 2048 values; `f32::MAX` in place of the first is the overflow arm.
    let values: Vec<f32> = (0..2048).map(|i| (i as f32) * 0.25 - 128.0).collect();
    let mut source = Vec::with_capacity(values.len() * 4);
    for value in &values {
        source.extend_from_slice(&value.to_le_bytes());
    }
    while source.len() < 2 * align {
        source.extend_from_slice(&0.0f32.to_le_bytes());
    }
    std::fs::write(dir.join("shard.bin"), &source)?;
    let narrow = entry(Dtype::F32, source.len(), 4);
    let (mut thread, mut arena) = fill("narrow", &narrow, align, FillCast::F32ToBf16)?;
    thread.join()?;
    let bytes = arena.as_mut();
    for (index, value) in values.iter().enumerate() {
        let got = bf16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]);
        ensure!(
            got == bf16::from_f32(*value),
            "F32ToBf16 element {index}: {got}"
        );
    }
    source[..4].copy_from_slice(&f32::MAX.to_le_bytes());
    std::fs::write(dir.join("shard.bin"), &source)?;
    let (mut thread, _overflow) = fill("narrow", &narrow, align, FillCast::F32ToBf16)?;
    let error = thread.join().expect_err("overflowing F32 narrowed to BF16");
    ensure!(
        format!("{error:#}").contains("BF16 overflow for narrow"),
        "F32ToBf16 overflow error lacks the loader's text: {error:#}"
    );

    // Raw and Bf16ToFp16 on four stored words; exponent 143 in place of the first is the overflow arm.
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
    let half = entry(Dtype::BF16, source.len(), 2);
    let word =
        |bytes: &[u8], index: usize| u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]);
    let (mut thread, mut raw) = fill(name, &half, source.len(), FillCast::Raw)?;
    thread.join()?;
    ensure!(
        word(raw.as_mut(), 1) == (1 << 15) | (102 << 7) | 127,
        "Raw fill rewrote BF16 bits"
    );
    let (mut thread, mut arena) = fill(name, &half, source.len(), FillCast::Bf16ToFp16)?;
    thread.join()?;
    let got = arena.as_mut();
    ensure!(word(got, 0) == 0x7800, "Bf16ToFp16 exponent 142");
    ensure!(word(got, 1) == 0, "Bf16ToFp16 exponent 102");
    ensure!(word(got, 2) == 1, "Bf16ToFp16 exponent 103");
    ensure!(word(got, 3) == 0x8000, "Bf16ToFp16 negative zero");
    store(&mut source, 0, 143 << 7);
    std::fs::write(dir.join("shard.bin"), &source)?;
    let (mut thread, _overflow) = fill(name, &half, source.len(), FillCast::Bf16ToFp16)?;
    let error = thread.join().expect_err("BF16 exponent 143");
    ensure!(
        format!("{error:#}").contains(name),
        "Bf16ToFp16 overflow error lacks the tensor name: {error:#}"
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
        data_offsets: [0, (2 * align) as u64],
        scope: crate::format::checkpoint::TensorScope::Text,
        layer: None,
        role: String::new(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let mut arena = AlignedBytes::new(4 * align, align)?;
    let request = owned(entry, &mut arena, 0);
    let counter = || LIVE_FILL_BOUNCE_BYTES.load(std::sync::atomic::Ordering::SeqCst);
    let before = counter();
    let host_remaining = 16usize << 30;
    let schedule = schedule_fill("gate", &dir, Vec::new(), host_remaining, 0)?;
    ensure!(
        matches!(schedule, FillSchedule::Serial(_)),
        "empty batch scheduled in the background"
    );
    let schedule = schedule_fill(
        "gate",
        &dir,
        vec![request.clone()],
        host_remaining,
        usize::MAX / 2,
    )?;
    ensure!(
        matches!(schedule, FillSchedule::Serial(_)),
        "unusable host budget scheduled in the background"
    );
    ensure!(
        counter() == before,
        "a serial fill kept a bounce reservation"
    );
    match schedule_fill("gate", &dir, vec![request], host_remaining, 0)? {
        FillSchedule::Background(fill) => {
            ensure!(
                counter() > before,
                "background fill reserved no bounce bound"
            );
            drop(fill);
        }
        FillSchedule::Serial(_) => bail!("zero reserve stayed serial on a healthy host"),
    }
    ensure!(
        counter() == before,
        "fill bounce reservation outlived its fill"
    );
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

#[test]
fn prefer_hyperflow_bf16_follows_arch_and_memory_fit() -> Result<()> {
    let mut spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    spec.hyperflow_gate = Some(0.25);
    spec.dropped_blocks = Some(vec![6, 21, 22]);
    spec.lowrank_ranks = Some(std::collections::BTreeMap::from([(
        "transformer_blocks.1.attn.to_q".to_owned(),
        1024usize,
    )]));
    let geometry = crate::models::minimax_h3::Geometry::resolve(&spec, 768, 1280, 124)?;
    let weights = 27_433_807_488u64;
    let activations = crate::models::minimax_h3::unchunked_activation_bytes(&spec, &geometry)?;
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
#[ignore = "requires GPU and a dense streaming window"]
fn dense_loaded_disk_layer_ends_its_read_ahead_gpu() -> Result<()> {
    use crate::backend::gpu::weights::DenseStreaming;
    use crate::generate::prefill::DensePlacement;
    use std::io::Write;
    let root = std::env::temp_dir().join(format!("ff-dense-loaded-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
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
                        scope: crate::format::checkpoint::TensorScope::Text,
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
        let mut expected: Vec<Vec<u8>> = (0..3)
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
        if device.info.arch.fp16_stored_half() {
            for bytes in &mut expected {
                crate::format::tensors::bf16_weight_to_fp16("expected", bytes, false)?;
            }
        }
        let manifest = TensorManifest {
            entries,
            resident_bytes: per_layer * 3,
        };
        // One supply worker.
        let plan = DensePlacement::new(&[per_layer; 3], None, 2 * per_layer, 0)?;
        ensure!(
            plan.slots == [Some(0), Some(1), Some(0)],
            "loaded-layer test slots: {:?}",
            plan.slots
        );
        let mut dense = DenseStreaming::new(&root, &manifest, plan, &device, None, Some(3), 1)?;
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
                    crate::backend::gpu::copy::dtod_raw(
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
    // Ring derivation for 4090 (drives=3) and T4 12.7 GiB (drives=1) across host budgets.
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
    let reserve = crate::generate::prefill::host_reserve(16 << 30);
    let p4090_dit = derive_resident_ring(&dit_specs, (3, 3), (43 * gib, reserve), 4096)?;
    assert!(p4090_dit.ring);
    assert_eq!(p4090_dit.in_flight, 6);
    assert_eq!(p4090_dit.chunk_bytes, 32 * mib);
    assert_eq!(p4090_dit.slot_bytes, 32 * mib);
    assert_eq!(p4090_dit.ring_bytes, 192 * mib);
    let mut budget = H3Budget::from_measured(8 * gib, 8 * gib, 1, 16 * gib)?;
    let live = 3 * mib;
    let keep = live + 4 * (p4090_dit.ring_bytes + p4090_dit.bounce_bound_bytes);
    let slot = 930 * mib;
    let need = keep + slot + crate::generate::prefill::pinned_host_overhead(slot);
    budget.host_remaining = need - 1;
    assert!(!budget.charge_upload_slot(slot, 3, 4096, live)?);
    assert_eq!(budget.host_remaining, need - 1);
    budget.host_remaining = need;
    assert!(budget.charge_upload_slot(slot, 3, 4096, live)?);
    assert_eq!(budget.host_remaining, keep);
    let p4090_vae = derive_resident_ring(&vae_specs, (3, 3), (6 * gib + 440 * mib, reserve), 4096)?;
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
    let t4_fresh = derive_resident_ring(&t4_specs, (1, 3), (10 * gib + 512 * mib, reserve), 4096)?;
    assert!(t4_fresh.ring);
    assert_eq!(t4_fresh.in_flight, 4);
    assert_eq!(t4_fresh.chunk_bytes, 32 * mib);
    assert_eq!(t4_fresh.ring_bytes, 128 * mib);

    let t4_tight = derive_resident_ring(&t4_specs, (1, 3), (4 * gib + 512 * mib, reserve), 4096)?;
    assert!(t4_tight.ring);
    assert_eq!(t4_tight.in_flight, 4);
    assert_eq!(t4_tight.chunk_bytes, 8 * mib);

    let t4_very_tight =
        derive_resident_ring(&t4_specs, (1, 3), (4 * gib + 100 * mib, reserve), 4096)?;
    assert!(t4_very_tight.ring);
    assert_eq!(t4_very_tight.in_flight, 4);
    assert_eq!(t4_very_tight.chunk_bytes, 8 * mib);

    let t4_min_chunk =
        derive_resident_ring(&t4_specs, (1, 3), (4 * gib + 40 * mib, reserve), 4096)?;
    assert!(t4_min_chunk.ring);
    assert_eq!(t4_min_chunk.in_flight, 4);
    assert_eq!(t4_min_chunk.chunk_bytes, 4 * mib);

    let t4_extreme = derive_resident_ring(&t4_specs, (1, 3), (4 * gib + 20 * mib, reserve), 4096)?;
    assert!(t4_extreme.ring);
    assert_eq!(t4_extreme.in_flight, 2);
    assert_eq!(t4_extreme.chunk_bytes, 4 * mib);

    let t4_serial = derive_resident_ring(&t4_specs, (1, 3), (4 * gib + 5 * mib, reserve), 4096)?;
    assert!(!t4_serial.ring);
    assert_eq!(t4_serial.in_flight, 1);

    let exact = 2 * (2 * 4 * mib + 4096);
    let at = derive_resident_ring(&t4_specs, (1, 3), (reserve + exact, reserve), 4096)?;
    assert!(at.ring);
    assert_eq!(at.ring_bytes + at.bounce_bound_bytes, exact);
    assert!(!derive_resident_ring(&t4_specs, (1, 3), (reserve + exact - 1, reserve), 4096)?.ring);

    // Small batch caps in_flight to chunk count.
    let two_chunks = vec![
        ResidentRingSpec {
            src_bytes: 64 * mib,
            cast: FillCast::Raw,
        };
        1
    ];
    let p_small = derive_resident_ring(&two_chunks, (3, 1), (43 * gib, reserve), 4096)?;
    assert!(p_small.ring);
    assert_eq!(p_small.chunks, 2);
    assert_eq!(p_small.in_flight, 2);
    Ok(())
}

#[test]
fn resident_planner_keeps_vae_preload_ring_on_4090_and_tight_budgets() -> Result<()> {
    use crate::generate::prefill::DenseStage;
    use crate::generate::prefill::try_price_dense_stages;
    const MIB: usize = 1 << 20;
    const PAGE: usize = 2 << 20;

    // Recorded 4090 HyperFlow (#360 q3-B1) host/device budgets and stage geometries.
    let avail_4090 = 46_762_835_968usize;
    let rgb_staging = 33_554_432usize;
    let host_budget_4090 =
        avail_4090 - crate::generate::prefill::host_reserve(16 << 30) - rgb_staging;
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
                read_cost: &[],
                in_place: false,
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
                read_cost: &[],
                in_place: false,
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
                read_cost: &[],
                in_place: false,
            },
        ]
    };

    // Control: omitting live DiT fill bounce and VAE preload ring pins 31 conditioner layers,
    // leaving VideoDecoder::with_plan below the 4 GiB reserve so derive_resident_ring falls to serial.
    let uncounted = try_price_dense_stages(
        false,
        build_stages(0, 0),
        (device_budget_4090, host_budget_4090, PAGE),
        rates_4090,
        0.0,
        [2; 3],
        false,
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
        (
            uncounted_vae_avail,
            crate::generate::prefill::host_reserve(16 << 30),
        ),
        4096,
    )?;
    assert!(!uncounted_ring.ring);

    // Fixed planner: counts live DiT fill bounce (924.8 MB) and VAE preload ring (37.8 MB),
    // declines the 31st conditioner layer (pins 30), keeps 12 resident DiT blocks and full 6-worker ring.
    let fixed = try_price_dense_stages(
        false,
        build_stages(6, vae_ring_floor),
        (device_budget_4090, host_budget_4090, PAGE),
        rates_4090,
        0.0,
        [2; 3],
        false,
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
        (
            fixed_vae_avail,
            crate::generate::prefill::host_reserve(16 << 30),
        ),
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
            read_cost: &[],
            in_place: false,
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
            read_cost: &[],
            in_place: false,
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
            read_cost: &[],
            in_place: false,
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
        false,
        tight_stages,
        (tight_dev, exact_for_two - 1, PAGE),
        (19.0e9, 4.0e9),
        0.0,
        [2; 3],
        false,
    )?
    .context("tight one-short plan")?;
    assert!(one_short.keeps_preload_ring);
    assert_eq!(one_short.plans[0].host.iter().filter(|&&h| h).count(), 1);
    assert_eq!(one_short.plans[1].host.iter().filter(|&&h| h).count(), 4);
    let one_short_avail = crate::generate::prefill::host_reserve(16 << 30) + (exact_for_two - 1)
        - one_short.plans[0].host_bytes
        - 2 * 110 * MIB
        - one_short.plans[1].host_bytes
        - 4 * 20 * MIB;
    let one_short_ring = derive_resident_ring(
        &vae_specs,
        (3, 3),
        (
            one_short_avail,
            crate::generate::prefill::host_reserve(16 << 30),
        ),
        4096,
    )?;
    assert!(one_short_ring.ring);
    assert_eq!(one_short_ring.in_flight, 6);

    let exact = try_price_dense_stages(
        false,
        tight_stages,
        (tight_dev, exact_for_two, PAGE),
        (19.0e9, 4.0e9),
        0.0,
        [2; 3],
        false,
    )?
    .context("tight exact plan")?;
    assert!(exact.keeps_preload_ring);
    assert_eq!(exact.plans[0].host.iter().filter(|&&h| h).count(), 2);
    assert_eq!(exact.plans[1].host.iter().filter(|&&h| h).count(), 4);
    let exact_avail = crate::generate::prefill::host_reserve(16 << 30) + exact_for_two
        - exact.plans[0].host_bytes
        - 2 * 110 * MIB
        - exact.plans[1].host_bytes
        - 4 * 20 * MIB;
    let exact_ring = derive_resident_ring(
        &vae_specs,
        (3, 3),
        (
            exact_avail,
            crate::generate::prefill::host_reserve(16 << 30),
        ),
        4096,
    )?;
    assert!(exact_ring.ring);
    assert_eq!(exact_ring.in_flight, 6);

    // Extreme tight budget: fits disk-only supplies (2*110 + 2*100 = 420 MiB) but not vae_ring_floor.
    let disk_only_budget = 2 * 110 * MIB + 2 * 100 * MIB;
    let extreme = try_price_dense_stages(
        false,
        tight_stages,
        (tight_dev, disk_only_budget, PAGE),
        (19.0e9, 4.0e9),
        0.0,
        [2; 3],
        false,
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
            scope: crate::format::checkpoint::TensorScope::Text,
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
        let align = readers
            .values()
            .map(|r| r.alignment as usize)
            .max()
            .unwrap();
        let limit = chunk_bytes.next_multiple_of(align) + align;
        let mut bounce = AlignedBytes::new(limit, align)?;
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
            ensure!(
                bounce.len() == limit,
                "chunk exceeded bounce budget {limit}"
            );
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
        let lr_pitch = crate::models::minimax_h3::stored_low_rank_pitch(lr_rows);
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
            scope: crate::format::checkpoint::TensorScope::Text,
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
            host_reserve_bytes: crate::generate::prefill::host_reserve(16 << 30),
        };
        execute_resident_ring(
            &device,
            &dir,
            &requests,
            &chunks,
            &plan,
            requests.len(),
            |_| Ok(()),
        )?;

        let mut tail = s0.clone();
        let last = unaligned + bf16_bytes - 2;
        tail[last..last + 2].copy_from_slice(&bf16::INFINITY.to_bits().to_le_bytes());
        for (case, data) in [("inf", &tail[..]), ("short", &tail[..last])] {
            let mut bad = requests[0].clone();
            bad.name = format!("tail.{case}");
            bad.entry.shard = format!("tail.{case}.bin");
            std::fs::write(dir.join(&bad.entry.shard), data)?;
            let sequence = [requests[0].clone(), bad];
            let chunks = build_resident_chunks(&sequence, chunk_bytes)?;
            let mut consumed = 0;
            let error = execute_resident_ring(&device, &dir, &sequence, &chunks, &plan, 1, |_| {
                consumed += 1;
                Ok(())
            })
            .expect_err("tail accepted");
            ensure!(
                format!("{error:#}").contains(&sequence[1].name) && consumed <= 1,
                "{error:#}, consumed={consumed}"
            );
            println!("REJECT {error:#}");
        }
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
        execute_resident_ring(
            &device,
            &dir,
            &requests,
            &bad_chunks,
            &plan,
            requests.len(),
            |_| Ok(()),
        )?;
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
        let err = execute_resident_ring(
            &device,
            &dir,
            &nan_req,
            &nan_chunks,
            &plan,
            nan_req.len(),
            |_| Ok(()),
        )
        .expect_err("GPU ring accepted NaN in chunk 2");
        ensure!(format!("{err:#}").contains("gpu.planted.nan"), "{err:#}");

        let block = "transformer_blocks.13";
        let bad_role = "ff.net.2.weight";
        let mut entries = BTreeMap::new();
        for role in LINEAR_ROLES {
            let shard = if role == bad_role {
                "s0_nan.bin"
            } else {
                "s0.bin"
            };
            let mut entry = mk(shard, Dtype::BF16, unaligned, bf16_bytes);
            entry.shape = vec![100, bf16_elems / 100];
            entries.insert(format!("{block}.{role}"), entry);
        }
        let manifest = TensorManifest {
            entries,
            resident_bytes: bf16_bytes * LINEAR_ROLES.len(),
        };
        let resident = Source::new(&dir, &manifest, false);
        let err = placement::preload_resident_dense_storage(
            (&device, &H3Budget::sample(&device)?),
            &resident,
            &[(13, block.into())],
            &LINEAR_ROLES,
            "dit-resident",
        )
        .err()
        .context("resident block accepted NaN")?;
        ensure!(
            format!("{err:#}").contains(&format!("{block}.{bad_role}: nonfinite value")),
            "{err:#}"
        );

        println!("H3_RESIDENT_REJECTED {err:#}");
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
        let err = execute_resident_ring(
            &device,
            &dir,
            &ovf_req,
            &ovf_chunks,
            &plan,
            ovf_req.len(),
            |_| Ok(()),
        )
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

/// A deferred tier registers its host layers after the fill on either schedule and leaks none.
#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires a CUDA device"]
fn deferred_host_layers_register_after_their_fill_in_either_schedule() -> Result<()> {
    use crate::backend::gpu::calibrate::host_registration_supported;
    use crate::backend::gpu::weights::{DENSE_REGISTRATION, DenseStreaming};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let root = crate::test_support::TempDir::new("ff-h3-deferred")?;
    let single = std::thread::available_parallelism().is_ok_and(|n| n.get() < 2);
    if device.unified_pool()? || single || !host_registration_supported(&device)? {
        return Ok(());
    }
    let page = 40usize << 20;
    let entry = |layer: u32| TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![page / 128, 64],
        shard: "m".to_owned(),
        bytes: page,
        load: true,
        data_start: 0,
        data_offsets: [0, page as u64],
        scope: crate::format::checkpoint::TensorScope::Text,
        layer: Some(layer),
        role: "attn.weight".to_owned(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let entries = BTreeMap::from([("w0".to_owned(), entry(0)), ("w1".to_owned(), entry(1))]);
    let order = vec![vec!["w0".to_owned()], vec!["w1".to_owned()]];
    let manifest = TensorManifest {
        resident_bytes: 0,
        entries,
    };
    let plan = crate::generate::prefill::DensePlacement {
        slots: vec![Some(0), Some(1)],
        host: vec![true; 2],
        slot_bytes: page,
        resident_bytes: 0,
        host_bytes: 2 * page,
        disk_bytes: 0,
    };
    let file: Vec<u8> = (0..page).map(|i| (i % 113 + 1) as u8).collect();
    std::fs::write(root.path().join("m"), &file)?;
    let mut arenas: Vec<_> = (0..8).map(|_| vec![0u8; page]).collect();
    let mut batch = Vec::new();
    for (i, dst) in arenas.iter_mut().enumerate() {
        let mut e = entry(i as u32);
        e.shard = i.to_string();
        std::fs::hard_link(root.path().join("m"), root.path().join(&e.shard))?;
        batch.push(OwnedRead::new(
            "w",
            &e,
            dst.as_mut_ptr(),
            page,
            FillCast::Raw,
        ));
    }
    assert_eq!(fill_bounce_bound(root.path(), &batch)?.2, 268_435_456);
    let FillSchedule::Background(mut fill) =
        schedule_fill("dit", root.path(), batch, 357_340_709, 0)?
    else {
        bail!("A4000 host fill serialized");
    };
    fill.join_fill()?;
    ensure!(
        arenas.iter().all(|dst| dst == &file),
        "background host copy"
    );
    drop(arenas);
    let slots = (2, page, page);
    let (ok, leak) = (Some((usize::MAX, 2, 2)), Some((1, 1, 1)));
    let schedule = |limit: usize, short: bool| -> Result<DenseTier> {
        DENSE_REGISTRATION.set(Some((limit, 0, 0)));
        let mut dense = DenseStreaming::new_in_place_ordered(
            root.path(),
            &manifest,
            plan.clone(),
            &device,
            (Some(&order), None, true),
            None,
            (0, false),
        )?;
        let begun = format!("{:#}", dense.begin(0, &device.stream).unwrap_err());
        ensure!(begun.contains("not registered"), "began: {begun}");
        let mut requests = Vec::with_capacity(2);
        for layer in 0..2 {
            let dest = dense.host_layer(layer)?.context("host layer")?.as_mut_ptr();
            let request = OwnedRead::new("w", &entry(layer as u32), dest, page, FillCast::Raw);
            requests.push(request);
        }
        let mut budget = H3Budget::sample(&device)?;
        let (_, _, bound) = fill_bounce_bound(root.path(), &requests)?;
        assert_eq!(bound, 2 * (32 << 20));
        budget.host_remaining = live_fill_bounce_bytes() + bound - usize::from(short);
        DenseTier::schedule("deferred", dense, root.path(), requests, slots, &budget)
    };
    for (name, short, background, layer) in [("exact", false, true, 0), ("short", true, false, 1)] {
        let mut tier = schedule(usize::MAX, short)?;
        ensure!(tier.fill.is_some() == background, "{name}: fill schedule");
        let dense = tier.ready()?;
        let bytes = dense.host_layer(layer)?.context("host layer")?;
        ensure!(bytes[..] == file[..], "{name}: filled bytes");
        dense.begin(0, &device.stream)?;
        drop(tier);
        ensure!(DENSE_REGISTRATION.replace(None) == ok, "{name}: releases");
        let failed = schedule(1, short).and_then(|mut tier| tier.ready().map(|_| ()));
        let failed = format!("{:#}", failed.unwrap_err());
        ensure!(failed.contains("dense host layer 1"), "failed: {failed}");
        ensure!(DENSE_REGISTRATION.replace(None) == leak, "{name}: leak");
    }
    println!("PASS deferred_host exact=background short=serial released=2,1");
    Ok(())
}
