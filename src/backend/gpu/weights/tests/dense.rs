use super::*;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn qwen_dense_global_half_upload_gpu() -> Result<()> {
    use crate::backend::gpu::DevicePtr;
    use crate::backend::setup::DeviceArchitecture;
    let device = Device::new(0)?;
    let root = TempDir::new("ff-qwen-dense-global")?;
    let config = serde_json::from_str(include_str!(
        "../../../../../tests/data/music3-qwen3-config.json"
    ))?;
    let spec = crate::model_spec::ModelSpec::qwen3(&config)?;
    for (case, tied, bad) in [(0, true, false), (1, false, false), (2, true, true)] {
        let dir = root.path().join(case.to_string());
        std::fs::create_dir(&dir)?;
        let mut tensors = crate::format::tensors::Tensors::default();
        let mut entries = BTreeMap::new();
        for (name, values) in [
            (
                "model.embed_tokens.weight",
                vec![1.0, -1.0, 65280.0, -65280.0],
            ),
            (
                "model.norm.weight",
                vec![if bad { -65536.0 } else { 1.0 }, 2.0],
            ),
            ("lm_head.weight", vec![2.0, -2.0, 3.0, -3.0]),
        ] {
            if tied && name == "lm_head.weight" {
                continue;
            }
            let shape = if values.len() == 4 {
                vec![2, 2]
            } else {
                vec![2]
            };
            let words: Vec<_> = values.into_iter().map(bf16::from_f32).collect();
            tensors.bf16(name.to_owned(), shape.clone(), &words)?;
            let mut e = test_entry(
                "model.safetensors",
                Dtype::BF16,
                shape,
                words.len() * 2,
                None,
                name,
            );
            e.data_offsets = [0, 0];
            entries.insert(name.to_owned(), e);
        }
        tensors.save_new(&dir.join("model.safetensors"), Default::default())?;
        let mapped = MappedCheckpoint::open(&dir)?;
        let manifest = TensorManifest {
            resident_bytes: entries.values().map(|e| e.bytes).sum(),
            entries,
        };
        for arch in [DeviceArchitecture::Cuda(75), device.info.arch.clone()] {
            let loaded = checkpoint_mapped(&mapped, &device, None, false, |loader| {
                WeightCatalog::select_dense_half(
                    loader,
                    &manifest,
                    &spec,
                    &arch,
                    crate::format::checkpoint::LoadPolicy::TextOnly,
                );
                manifest
                    .entries
                    .iter()
                    .map(|(name, entry)| {
                        let q38 = spec.architecture == crate::model_spec::Architecture::Qwen35Text;
                        Ok((name.clone(), StoredTensor::load(loader, name, entry, q38)?))
                    })
                    .collect::<Result<BTreeMap<_, _>>>()
            });
            if bad && arch.fp16_stored_half() {
                let error = loaded.err().context("overflowing norm accepted")?;
                ensure!(
                    format!("{error:#}").contains("model.norm.weight"),
                    "{error:#}"
                );
                continue;
            }
            let mut catalog = WeightCatalog {
                dense: None,
                classic: None,
                linear_format: spec.linear_format,
                tensors: loaded?.0,
                manifest: manifest.clone(),
                bytes: manifest.resident_bytes,
                upload_content_sha256: None,
                upload_hashed_bytes: None,
                load_wall_ms: 0.0,
            };
            let globals = catalog.take_globals()?;
            let embedding = globals.embedding();
            assert_eq!(
                embedding.device_ptr(&device.stream).0 == globals.head.device_ptr(&device.stream).0,
                tied
            );
            let words = device.stream.clone_dtoh(embedding)?;
            let bits = words.into_iter().map(bf16::to_bits).collect::<Vec<_>>();
            if arch.fp16_stored_half() {
                assert_eq!(bits, [0x3c00, 0xbc00, 0x7bf8, 0xfbf8]);
            } else {
                assert_eq!(bits, [0x3f80, 0xbf80, 0x477f, 0xc77f]);
            }
        }
    }
    Ok(())
}

/// E4M3 chunks reject only 0x7f/0xff; BF16 chunks reject odd lengths and non-finite values.
#[test]
fn published_chunks_are_checked_in_their_own_dtype() -> Result<()> {
    let codes: Vec<u8> = (0u8..=255).filter(|c| c & 0x7f != 0x7f).collect();
    assert!(published_chunk_finite("w", Dtype::F8_E4M3, &codes)?);
    for nan in [0x7f, 0xff] {
        let planted = [0x38, nan, 0x38, 0x38];
        assert!(!published_chunk_finite("w", Dtype::F8_E4M3, &planted)?);
        assert!(published_chunk_finite("w", Dtype::BF16, &planted)?);
    }
    assert!(published_chunk_finite("w", Dtype::BF16, &[0x80, 0x3f, 0x00]).is_err());
    assert!(!published_chunk_finite("w", Dtype::BF16, &[0x80, 0x7f])?);
    #[cfg(feature = "cuda")]
    {
        use crate::model_spec::LinearFormat;
        assert_eq!(streamed_matrix_dtypes(LinearFormat::Bf16)?, [Dtype::BF16]);
        assert_eq!(
            streamed_matrix_dtypes(LinearFormat::fp8_block([128, 128], Dtype::BF16)?)?,
            [Dtype::F8_E4M3, Dtype::BF16]
        );
        assert!(streamed_matrix_dtypes(LinearFormat::Fp8E4m3Channel).is_err());
        assert!(streamed_matrix_dtypes(LinearFormat::NvFp4).is_err());
    }
    Ok(())
}

/// A block-FP8 Q38-family checkpoint (F8_E4M3 projections, BF16 `[n/128, k/128]` scales, BF16
/// `linear_attn.in_proj_a`/`in_proj_b`) with its forced budget derived from the sensed topology. Two
/// pools: four layers and room for the fixed tensors and three layers. One pool: the readers' staging
/// comes out of the same bytes as the layers, so the room is two slots and the readers' staging beside
/// the largest layer, the checkpoint carries enough layers to outweigh that room, and the streamed
/// plan's slots, resident layers and readers' staging must fit the room with no layer pinned. Each
/// streamed layer binds FP8 block and BF16 slot references whose bytes after `begin` equal the
/// published ones. Control: the checkpoint rewritten in its own directory with a 0x7f code in the
/// plan's first streamed FP8 matrix fails the load through the streamed check; the load holds the
/// directory's reader calibration of the first load, so its plan is the streamed plan. The largest
/// layer's dequant arena counts against the device: room for the fixed tensors, every layer and the
/// arena keeps every layer resident, and one byte less streams. With an sm75 architecture the
/// streamed load is refused; sm80 and sm89 stream.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn block_fp8_dense_layers_stream_published_bytes_gpu() -> Result<()> {
    use crate::backend::gpu::ops::linear::LinearWeightRef;
    use crate::format::checkpoint::LoadPolicy;
    use crate::format::checkpoint::MappedCheckpoint;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let (root, spec, expected, data) = super::super::synthetic_block_fp8_q38((2, 1), (1, 2), 4)?;
    let scratch = TempDir::new("ff-block-fp8-stream")?;
    let (dir, runtime) = (scratch.path().join("model"), scratch.path().join("runtime"));
    super::super::write_synthetic_q38(&dir, &root, &expected, &data)?;
    std::fs::create_dir_all(&runtime)?;
    let device = crate::backend::gpu::Device::new(0)?;
    let s = device.stream.clone();
    let (root, spec, expected, data, one_pool) = if device.unified_pool()? {
        let manifest = MappedCheckpoint::open(&dir)?.manifest(&spec, LoadPolicy::TextOnly)?;
        let (layers, room) = super::super::one_pool_dense_budget(&dir, &manifest, &runtime)?;
        let checkpoint = super::super::synthetic_block_fp8_q38((2, 1), (1, 2), layers)?;
        super::super::write_synthetic_q38(&dir, &checkpoint.0, &checkpoint.2, &checkpoint.3)?;
        let (root, spec, expected, data) = checkpoint;
        (root, spec, expected, data, Some(room))
    } else {
        (root, spec, expected, data, None)
    };
    let manifest = MappedCheckpoint::open(&dir)?.manifest(&spec, LoadPolicy::TextOnly)?;
    let fixed = WeightCatalog::dense_fixed_bytes(&manifest)?;
    let mut layers = vec![0usize; spec.layers.len()];
    for entry in manifest.entries.values() {
        if entry.load
            && entry.is_linear_projection()
            && let Some(layer) = entry.layer
        {
            layers[layer as usize] += entry.bytes;
        }
    }
    let largest = *layers.iter().max().context("no layers")?;
    let arena = (0..spec.layers.len()).try_fold(0usize, |most, layer| -> Result<usize> {
        let plan =
            crate::plan::linear::LayerDequantPlan::from_model(&manifest, layer as u32, &spec)?;
        Ok(most.max(usize::try_from(plan.bytes)?))
    })?;
    ensure!(arena > 0, "RUNNER_FAIL block-FP8 layers dequantize nothing");
    let (_, total) = device.ctx.mem_get_info()?;
    let reserve = crate::generate::prefill::device_reserve(total);
    let free = reserve + fixed + arena + one_pool.unwrap_or(3 * largest);
    let load = |dir: &Path, free: usize| {
        WeightCatalog::load_dense_measured(
            (dir, &runtime),
            &spec,
            &device,
            (0, 0, 0),
            (false, None),
            (free, total, 64 << 30),
        )
    };
    for (sm, refused) in [(75, true), (89, false)] {
        let mut d = device.clone();
        d.info.arch = crate::backend::setup::DeviceArchitecture::Cuda(sm);
        let outcome = WeightCatalog::load_dense_measured(
            (&dir, &runtime),
            &spec,
            &d,
            (0, 0, 0),
            (false, None),
            (free, total, 64 << 30),
        );
        let refusal = outcome
            .as_ref()
            .err()
            .is_some_and(|e| format!("{e:#}").contains("requires BF16 storage"));
        ensure!(
            refusal == refused && (refused || outcome.is_ok()),
            "sm{sm} block-FP8 streaming: {:?}",
            outcome.err()
        );
    }
    println!("BLOCK_FP8_DENSE_SM75_REFUSAL sm75=refused sm89=streamed PASS");
    let all: usize = layers.iter().sum();
    let resident = load(&dir, reserve + fixed + all + arena)?.dense.is_none();
    let streams_one_short = load(&dir, reserve + fixed + all + arena - 1)?
        .dense
        .is_some();
    println!(
        "BLOCK_FP8_DENSE_ARENA arena={arena} resident={resident} streams_one_short={streams_one_short} {}",
        if resident && streams_one_short {
            "PASS"
        } else {
            "FAIL"
        }
    );
    ensure!(
        resident && streams_one_short,
        "the dense placement does not count the {arena}-byte dequant arena"
    );
    let mut catalog = load(&dir, free)?;
    if let Some(room) = one_pool {
        // One pool: the slots, the resident layers and the readers' staging share the room, and
        // no layer is pinned. The plan is measured from the manifest the loader planned with.
        let plan = &catalog.dense.as_ref().context("no layer streamed")?.plan;
        let facts = super::super::dense_stream_facts(&dir, &catalog.manifest, &runtime)?;
        let held = super::super::one_pool_plan_bytes(plan, &facts)?;
        let fits = held <= room && plan.host_bytes == 0;
        println!(
            "BLOCK_FP8_DENSE_ONE_POOL layers={} room={room} readers={} largest={} staging={} plan_bytes={held} pinned_bytes={} {}",
            spec.layers.len(),
            facts.2,
            facts.0.iter().max().unwrap_or(&0),
            facts.1.iter().max().unwrap_or(&0),
            plan.host_bytes,
            if fits { "PASS" } else { "FAIL" }
        );
        ensure!(
            fits,
            "one pool: the streamed plan holds {held} bytes with {} pinned of a room of {room}",
            plan.host_bytes
        );
    }
    let slots = catalog
        .dense
        .as_ref()
        .context("no layer streamed")?
        .plan
        .slots
        .clone();
    let (mut fp8, mut half, mut planted) = (0usize, 0usize, None);
    for (layer, slot) in slots.iter().enumerate() {
        catalog.dense.as_mut().context("dense")?.begin(layer, &s)?;
        s.synchronize()?;
        if slot.is_some() {
            for (name, entry) in &catalog.manifest.entries {
                if entry.layer != Some(layer as u32) || !entry.is_linear_projection() {
                    continue;
                }
                let Some(StoredTensor::Slot { pointer, bytes }) = catalog.tensors.get(name) else {
                    bail!("streamed {name} is not a slot reference");
                };
                let mut host = vec![0u8; *bytes];
                unsafe {
                    crate::backend::gpu::copy::dtoh_raw(
                        host.as_mut_ptr().cast(),
                        *pointer,
                        *bytes,
                        &s,
                    )?;
                }
                s.synchronize()?;
                ensure!(
                    host == data[name],
                    "slot bytes of {name} differ from the file"
                );
                match (entry.dtype, catalog.linear_ref(name, &s)?) {
                    (
                        Dtype::F8_E4M3,
                        LinearWeightRef::Fp8 {
                            layout: crate::numerics::fp8::Fp8ScaleLayout::Block(_),
                            ..
                        },
                    ) => {
                        fp8 += 1;
                        planted.get_or_insert_with(|| name.clone());
                    }
                    (Dtype::BF16, LinearWeightRef::Bf16(_)) => half += 1,
                    (dtype, _) => bail!("{name} ({dtype:?}) bound to the wrong reference"),
                }
            }
        }
        catalog.dense.as_mut().context("dense")?.end(layer, &s)?;
    }
    s.synchronize()?;
    ensure!(fp8 > 0 && half > 0, "streamed FP8 {fp8}, BF16 {half}");
    println!("BLOCK_FP8_DENSE_STREAM streamed_fp8={fp8} streamed_bf16={half} PASS");
    drop(catalog);
    let name = planted.context("no streamed FP8 matrix")?;
    let mut poisoned = data.clone();
    poisoned.get_mut(&name).context("planted tensor")?[5] = 0x7f;
    super::super::write_synthetic_q38(&dir, &root, &expected, &poisoned)?;
    let error = match load(&dir, free) {
        Ok(_) => bail!("a 0x7f code in {name} loaded"),
        Err(error) => format!("{error:#}"),
    };
    ensure!(
        error.contains(&format!("nonfinite F8_E4M3 tensor {name}")),
        "control failed for another reason: {error}"
    );
    println!("BLOCK_FP8_DENSE_STREAM_CONTROL {name} rejected PASS");
    Ok(())
}

/// The supply's published reads that no upload retired and that wait in no slot.
pub(in crate::backend::gpu::weights) fn released_entries(dense: &DenseStreaming) -> u64 {
    dense.supply.as_ref().map_or(0, |supply| {
        let state = supply.shared.state.lock().expect("dense supply lock");
        let waiting = state
            .layer
            .iter()
            .filter(|layer| matches!(layer, SupplyLayer::Ready(_)))
            .count() as u64;
        state.published - state.retired - waiting
    })
}

#[cfg(feature = "cuda")]
#[test]
fn demand_cursor_layer_is_admitted_under_capacity() {
    let fresh = || SupplyState {
        layer: vec![SupplyLayer::Waiting; 4],
        reads: vec![0; 4],
        visits: Some(3),
        held: vec![0; 4],
        demanded: vec![false; 4],
        pending: std::collections::VecDeque::new(),
        free: vec![true; 1],
        next_slot: None,
        outstanding: 0,
        reserved: 0,
        failure: None,
        published: 0,
        retired: 0,
    };
    let chain = |index: usize| (index < 3).then_some(index + 1);
    let sweep = |state: &mut SupplyState, cursor: &mut Option<usize>| {
        while let Some(index) = *cursor {
            if !state.admit(index, 1, false, false) {
                break;
            }
            *cursor = chain(index);
        }
    };
    // Admission owns the cursor: every layer at or ahead of it is admitted or in flight
    // before the cursor moves on.
    let mut state = fresh();
    let mut cursor = Some(0);
    sweep(&mut state, &mut cursor);
    assert!(
        !matches!(state.layer[0], SupplyLayer::Waiting),
        "layer 0 left waiting behind the demand cursor"
    );
    assert_eq!(state.pending.front(), Some(&0));
    assert!(
        state
            .ready(0)
            .expect("an admitted layer has a read in flight")
            .is_none()
    );
    // Negative control: a cursor advanced past layer 0 before any admission strands it.
    let mut stranded = fresh();
    let mut skip = chain(0);
    sweep(&mut stranded, &mut skip);
    assert!(matches!(stranded.layer[0], SupplyLayer::Waiting));
    assert_eq!(stranded.pending.front(), Some(&1));
    assert!(stranded.ready(0).is_err());
    stranded.layer[1] = SupplyLayer::Consumed;
    stranded.reads[1] = 1;
    assert!(stranded.ready(1).is_err());
    // A published entry holds its capacity until its upload releases it.
    let mut loaded = fresh();
    assert!(loaded.admit(0, 1, false, false));
    loaded.pending.clear();
    loaded.layer[0] = SupplyLayer::Ready(0);
    loaded.free[0] = false;
    assert!(
        !loaded.admit(1, 1, false, false),
        "a published entry left its capacity to the next layer"
    );
    loaded
        .release(0)
        .expect("a published entry releases after its upload");
    assert!(
        matches!(loaded.layer[0], SupplyLayer::Consumed) && loaded.free[0],
        "a released published entry frees its slot"
    );
    assert_eq!(loaded.outstanding, 0);
    assert!(loaded.admit(1, 1, false, false));
    assert_eq!(loaded.pending.front(), Some(&1));
    assert!(
        loaded.release(1).is_err(),
        "a queued entry released without its upload"
    );
    // A layer held in its device slot queues no read. One that another streamed layer
    // displaces reserves the capacity of one read; the upload into its slot queues that
    // read ahead of the queued ones.
    let mut held = fresh();
    assert!(held.admit(0, 2, true, false));
    assert!(matches!(held.layer[0], SupplyLayer::Waiting));
    assert!(held.admit(1, 2, true, true));
    assert!(matches!(held.layer[1], SupplyLayer::Reserved));
    assert_eq!((held.outstanding, held.reserved), (0, 1));
    assert!(held.pending.is_empty());
    assert!(
        held.ready(1).is_err(),
        "a reserved layer has no read queued or in flight"
    );
    assert!(held.admit(2, 2, false, false));
    assert!(
        !held.admit(3, 2, false, false),
        "a reserved read left its capacity to the next layer"
    );
    assert!(!held.displace(0));
    assert!(held.displace(1));
    assert_eq!(held.pending.front(), Some(&1));
    assert_eq!((held.outstanding, held.reserved), (2, 0));
    assert!(!held.displace(1));
    // A layer is read once per visit. Four layers, four slots, one visit: after the four
    // reads are retired a turn of the chain queues nothing. A stage with no count, or with
    // visits left, queues the four again.
    let read_again = |visits: Option<usize>| {
        let mut once = SupplyState {
            visits,
            free: vec![true; 4],
            ..fresh()
        };
        let ring = |index: usize| Some((index + 1) % 4);
        let mut cursor = Some(0);
        for _ in 0..4 {
            let index = cursor.expect("the chain holds four layers");
            assert!(once.admit(index, 4, false, false));
            cursor = ring(index);
        }
        assert_eq!(once.pending.len(), 4);
        for layer in 0..4 {
            once.pending.pop_front();
            once.layer[layer] = SupplyLayer::Ready(layer);
            once.reads[layer] = 1;
            once.release(layer)
                .expect("a published read releases after its upload");
        }
        let turn = cursor;
        while let Some(index) = cursor {
            assert!(
                once.admit(index, 4, false, false),
                "four slots hold four reads"
            );
            cursor = ring(index);
            if cursor == turn {
                break;
            }
        }
        once.pending.len()
    };
    assert_eq!(
        read_again(Some(1)),
        0,
        "a layer was read past the stage's visit count"
    );
    assert_eq!(read_again(Some(3)), 4);
    assert_eq!(read_again(None), 4);
    // Two visits of four layers at a capacity below the layer count: the cursor reads ahead
    // across the visits, each layer is read exactly twice, nothing is read after the last
    // visit, and no demand meets a layer without a read queued or in flight.
    let two_visits = |capacity: usize| {
        let mut state = SupplyState {
            visits: Some(2),
            free: vec![true; capacity],
            ..fresh()
        };
        let ring = |index: usize| Some((index + 1) % 4);
        let mut cursor = Some(0);
        let pump = |state: &mut SupplyState, cursor: &mut Option<usize>| {
            let turn = *cursor;
            while let Some(index) = *cursor {
                if !state.admit(index, capacity, false, false) {
                    break;
                }
                *cursor = ring(index);
                if *cursor == turn {
                    break;
                }
            }
        };
        pump(&mut state, &mut cursor);
        for _ in 0..2 {
            for layer in 0..4 {
                // `begin` pumps before its demand and `end` pumps after its upload.
                pump(&mut state, &mut cursor);
                match state.ready(layer) {
                    Ok(Some(_)) => {}
                    Ok(None) => {
                        assert_eq!(
                            state.pending.pop_front(),
                            Some(layer),
                            "layer {layer} is not the next read"
                        );
                        let slot = state
                            .free
                            .iter()
                            .position(|&free| free)
                            .expect("a free supply slot");
                        state.free[slot] = false;
                        state.layer[layer] = SupplyLayer::Ready(slot);
                        state.reads[layer] += 1;
                    }
                    Err(error) => panic!("layer {layer} is demanded with no read: {error:#}"),
                }
                state
                    .release(layer)
                    .expect("a published read releases after its upload");
                pump(&mut state, &mut cursor);
            }
        }
        pump(&mut state, &mut cursor);
        assert_eq!(state.reads, [2; 4]);
        assert_eq!(
            (state.pending.len(), state.outstanding),
            (0, 0),
            "a layer was read after the last visit"
        );
    };
    two_visits(1);
    two_visits(2);
    // The read of a visit that `end` preloaded was demanded before the visit began; a visit
    // that finds the layer loaded with no read demanded since its last visit holds it.
    let mut visits = fresh();
    visits.visits = Some(1);
    visits.visit(0, false);
    visits.demanded[0] = true;
    visits.visit(0, true);
    assert_eq!((visits.held[0], visits.demanded[0]), (0, false));
    visits.visit(0, true);
    assert_eq!(visits.held[0], 1);
    assert!(visits.read_settled(0));
    // A layer whose reads and held visits reach the count is consumed after its last visit;
    // a demand for one more visit errors at the read.
    visits.layer[0] = SupplyLayer::Consumed;
    assert!(visits.ready(0).is_err());
    // A reservation the layer no longer needs is dropped at its displacement.
    let mut settled = fresh();
    settled.visits = Some(1);
    settled.layer[0] = SupplyLayer::Reserved;
    settled.reserved = 1;
    settled.reads[0] = 1;
    assert!(!settled.displace(0));
    assert_eq!(
        (settled.reserved, settled.outstanding, settled.pending.len()),
        (0, 0, 0)
    );
    assert!(matches!(settled.layer[0], SupplyLayer::Consumed));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU; worker drop wake and failed spawn slot unregistration"]
fn supply_drop_wakes_a_worker_parking_before_its_wait_gpu() -> Result<()> {
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::time::Duration;
    let root = TempDir::new("ff-dense-supply-drop")?;
    std::fs::write(root.path().join("model.safetensors"), vec![0u8; 8192])?;
    // Park holds the worker for 200 ms between abort check and wait; drop starts at 50 ms.
    SUPPLY_WAIT_PARK_MICROS.store(200_000, Ordering::SeqCst);
    let (spawned, did_spawn) = mpsc::channel::<()>();
    let (reported, reports) = mpsc::channel::<Result<(), String>>();
    let dir = root.path().to_path_buf();
    std::thread::spawn(move || {
        let outcome = (|| -> Result<()> {
            let device = crate::backend::gpu::Device::new(0)?;
            let shard: Arc<str> = "model.safetensors".into();
            let unified = device.unified_pool()?;
            let supply = LayerSupply::spawn(
                (1, false),
                None,
                vec![vec![SupplyRange {
                    source_offset: 0,
                    shard,
                    offset: 0,
                    len: 4096,
                }]],
                vec![4096],
                4096,
                &dir,
                (&device, unified, !unified),
            )?;
            let _ = spawned.send(());
            std::thread::sleep(Duration::from_millis(50));
            drop(supply);
            Ok(())
        })();
        let _ = reported.send(outcome.map_err(|error| format!("{error:#}")));
    });
    did_spawn
        .recv_timeout(Duration::from_secs(60))
        .context("the supply was not created within 60 s")?;
    let dropped = reports.recv_timeout(Duration::from_secs(5));
    SUPPLY_WAIT_PARK_MICROS.store(0, Ordering::SeqCst);
    match dropped {
        Ok(Ok(())) => {}
        Ok(Err(error)) => anyhow::bail!("{error}"),
        Err(_) => anyhow::bail!(
            "the supply's drop did not return within 5 s: a worker parked between its abort check and its wait was not woken"
        ),
    }
    let device = crate::backend::gpu::Device::new(0)?;
    let shard: Arc<str> = "model.safetensors".into();
    let range = |offset: u64| SupplyRange {
        source_offset: 0,
        shard: shard.clone(),
        offset,
        len: 4096,
    };
    let spawn = |bytes, extra| {
        LayerSupply::spawn(
            (2, extra),
            Some(1),
            vec![vec![range(0)], vec![range(4096)], vec![range(0)]],
            vec![4096; 3],
            bytes,
            root.path(),
            (&device, false, true),
        )
    };
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    if !device.unified_pool()?
        && std::thread::available_parallelism()?.get() > 1
        && crate::backend::gpu::calibrate::host_registration_supported(&device)?
    {
        let forced = |limit| {
            DENSE_REGISTRATION.set(Some((limit, 0, 0)));
            let failed = spawn(65536, true).err();
            let counts = DENSE_REGISTRATION.replace(None);
            (failed, counts)
        };
        let (failure, counts) = forced(1);
        let failure = failure.context("registration 2 did not fail")?;
        ensure!(
            format!("{failure:#}")
                .contains("dense supply slot 1 (65536 bytes): register dense host layer")
                && counts == Some((1, 1, 1)),
            "{failure:#} {counts:?}"
        );
        let (failure, counts) = forced(2);
        let failure = failure.context("registration 3 did not fail")?;
        ensure!(
            format!("{failure:#}").contains("dense supply slot 2") && counts == Some((2, 2, 2)),
            "{failure:#} {counts:?}"
        );
        SUPPLY_SPAWN_FAIL_SLOT.store(1, Ordering::SeqCst);
        let (failure, counts) = forced(usize::MAX);
        SUPPLY_SPAWN_FAIL_SLOT.store(usize::MAX, Ordering::SeqCst);
        let failure = failure.context("spawn 2 did not fail")?;
        ensure!(
            format!("{failure:#}").contains("is refused") && counts == Some((usize::MAX, 3, 3)),
            "{failure:#} {counts:?}"
        );
        println!(
            "DENSE_SUPPLY_FAILURES register2_released=1 register3_released=2 spawn2_released=3"
        );
    }
    SUPPLY_SPAWN_FAIL_SLOT.store(1, Ordering::SeqCst);
    SUPPLY_UNREGISTERS.store(0, Ordering::SeqCst);
    let failed = spawn(4096, false);
    SUPPLY_SPAWN_FAIL_SLOT.store(usize::MAX, Ordering::SeqCst);
    let unregistered = SUPPLY_UNREGISTERS.load(Ordering::SeqCst);
    let error = format!(
        "{:#}",
        failed
            .err()
            .context("a refused worker spawn built a dense supply")?
    );
    ensure!(
        error.contains("is refused"),
        "the supply's spawn failed elsewhere: {error}"
    );
    ensure!(
        unregistered == 2,
        "a failed dense supply spawn unregistered {unregistered} of 2 registered slots"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn classic_streamed_slots_bind_fused_order_per_layer() -> Result<()> {
    use crate::format::checkpoint::TensorManifest;
    use crate::format::checkpoint::classic_layer_names;
    let h = 64usize;
    let kv = 32usize;
    let f = 96usize;
    let rows = [h, kv, kv, f, f, h, h];
    let widths = [h, h, h, h, h, h, f];
    let mut entries = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    let mut order = Vec::new();
    for layer in 0..2usize {
        let names = classic_layer_names(layer).to_vec();
        let base = 0x1000u64 + (layer as u64) * 0x10000;
        let mut offset = 0usize;
        for (index, name) in names.iter().enumerate() {
            let shape = vec![rows[index], widths[index]];
            let bytes = rows[index] * widths[index] * 2;
            entries.insert(
                name.clone(),
                test_entry("", Dtype::BF16, shape, bytes, Some(layer as u32), name),
            );
            tensors.insert(
                name.clone(),
                StoredTensor::Slot {
                    pointer: base + offset as u64,
                    bytes,
                },
            );
            offset += bytes;
        }
        let qkv_bytes = (0..3).map(|i| rows[i] * widths[i] * 2).sum::<usize>();
        let gu_bytes = (3..5).map(|i| rows[i] * widths[i] * 2).sum::<usize>();
        tensors.insert(
            classic_qkv_name(layer),
            StoredTensor::Slot {
                pointer: base,
                bytes: qkv_bytes,
            },
        );
        tensors.insert(
            classic_gu_name(layer),
            StoredTensor::Slot {
                pointer: base + qkv_bytes as u64,
                bytes: gu_bytes,
            },
        );
        order.push(names);
    }
    let catalog = WeightCatalog {
        dense: None,
        classic: Some(ClassicCatalog {
            order: order.clone(),
            bindings: Vec::new(),
        }),
        linear_format: crate::model_spec::LinearFormat::Bf16,
        tensors,
        manifest: TensorManifest {
            entries,
            resident_bytes: 0,
        },
        bytes: 0,
        upload_content_sha256: None,
        upload_hashed_bytes: None,
        load_wall_ms: 0.0,
    };
    let mut pointers = Vec::new();
    for (layer, names) in order.iter().enumerate() {
        let fused = classic_fused_specs(&catalog.manifest, names, layer)?;
        let qkv_rows: usize = fused.qkv.iter().map(|(_, s)| s[0]).sum();
        let gu_rows: usize = fused.gu.iter().map(|(_, s)| s[0]).sum();
        let base = 0x1000u64 + (layer as u64) * 0x10000;
        let qkv_bytes = (0..3).map(|i| rows[i] * widths[i] * 2).sum::<usize>();
        let gu_bytes = (3..5).map(|i| rows[i] * widths[i] * 2).sum::<usize>();
        let o_bytes = h * h * 2;
        let expected = [
            (classic_qkv_name(layer), [qkv_rows, h], base),
            (
                classic_gu_name(layer),
                [gu_rows, h],
                base + qkv_bytes as u64,
            ),
            (
                names[5].clone(),
                [h, h],
                base + (qkv_bytes + gu_bytes) as u64,
            ),
            (
                names[6].clone(),
                [h, f],
                base + (qkv_bytes + gu_bytes + o_bytes) as u64,
            ),
        ];
        for (name, shape, pointer) in expected {
            let crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(weight) =
                catalog.classic_weight(&name, shape)?
            else {
                bail!("classic slot binding is not BF16: {name}");
            };
            assert_eq!(weight.ptr, pointer, "slot pointer for {name}");
            assert_eq!(
                weight.shape,
                [shape[0] as u32, shape[1] as u32],
                "slot shape for {name}"
            );
            pointers.push(weight.ptr);
        }
    }
    assert_ne!(
        pointers[0], pointers[4],
        "layer 0 and layer 1 must bind different slots"
    );
    let mut swapped = order[1].clone();
    swapped.swap(0, 1);
    assert!(
        classic_fused_specs(&catalog.manifest, &swapped, 1).is_err(),
        "q/k swap must be rejected"
    );
    Ok(())
}

#[test]
fn dense_physical_half_tiers_validate_source() -> Result<()> {
    let name = "model.layers.0.self_attn.q_proj.weight";
    let raw = [0x3cddu16, 0x3f80, 0x8000, 0x8001, 0x477f];
    let bytes: Vec<_> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();
    for sm in [75, 89] {
        let fp16 = crate::backend::setup::DeviceArchitecture::Cuda(sm).fp16_stored_half();
        let mut pinned = vec![0xcd; bytes.len() + 4];
        stage_dense_bf16(name, &bytes, Some(&mut pinned[2..2 + bytes.len()]), fp16)?;
        stage_dense_bf16(name, &bytes, None, fp16)?;
        let words: Vec<_> = pinned[2..2 + bytes.len()]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| u16::from_le_bytes(*w))
            .collect();
        if fp16 {
            assert_eq!(words, [0x26e8, 0x3c00, 0x8000, 0, 0x7bf8]);
        } else {
            assert_eq!(words, raw);
        }
        assert_eq!(pinned[..2], [0xcd; 2]);
        assert_eq!(pinned[bytes.len() + 2..], [0xcd; 2]);
        for bits in [0x4780u16, 0xc780, 0x7f80, 0xff80, 0x7fc1] {
            let mut dst = [0; 2];
            for target in [None, Some(&mut dst[..])] {
                let result = stage_dense_bf16(name, &bits.to_le_bytes(), target, fp16);
                if fp16 || bits & 0x7f80 == 0x7f80 {
                    assert!(result.unwrap_err().to_string().contains(name));
                } else {
                    result?;
                }
            }
        }
    }
    assert!(WeightCatalog::backbone_half(
        None,
        "model.embed_tokens.weight"
    ));
    assert!(WeightCatalog::backbone_half(
        Some(3),
        "self_attn.q_norm.weight"
    ));
    assert!(!WeightCatalog::backbone_half(Some(3), "linear_attn.A_log"));
    let config: Config = serde_json::from_value(serde_json::json!({
        "model_type":"llama", "hidden_size":2048,"intermediate_size":6144,
        "num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":2,
        "head_dim":128,"vocab_size":130560,"max_position_embeddings":131072,
        "rms_norm_eps":1e-6,"rope_theta":5000000.0,"hidden_act":"silu",
        "tie_word_embeddings":false,"torch_dtype":"bfloat16","eos_token_id":[1]
    }))?;
    let mut spec = crate::model_spec::ModelSpec::from_llama(&config)?;
    let missing = std::env::temp_dir().join(format!("ff-classic-absent-{}", std::process::id()));
    assert!(classic_order(&missing, &spec).is_err());
    spec.linear_format = crate::model_spec::LinearFormat::fp8_block([128, 128], Dtype::BF16)?;
    assert!(classic_order(&missing, &spec)?.is_none());
    Ok(())
}

#[test]
fn minicpm_moe_select_dense_half_matches_sm75_and_preserves_bf16_on_sm80() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    use crate::format::checkpoint::{TensorEntry, TensorScope};
    use crate::model_spec::{LinearFormat, ModelSpec};

    let root: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/minicpm-config.json"
    )))?;
    let spec_bf16 = ModelSpec::minicpm(
        &root,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let mut spec_fp8 = spec_bf16.clone();
    spec_fp8.linear_format = LinearFormat::Fp8E4m3Channel;

    let entry =
        |scope: TensorScope, layer: Option<u32>, role: &str, shape: Vec<usize>, dtype: Dtype| {
            TensorEntry {
                dtype,
                bytes: shape.iter().product::<usize>() * dtype.bitsize() / 8,
                shape,
                shard: "model.safetensors".into(),
                load: true,
                data_start: 0,
                data_offsets: [0, 0],
                scope,
                layer,
                role: role.into(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            }
        };

    let should_convert = [
        (
            "model.language_model.embed_tokens.weight",
            entry(
                TensorScope::Text,
                None,
                "model.language_model.embed_tokens.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.norm.weight",
            entry(
                TensorScope::Text,
                None,
                "model.language_model.norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "lm_head.weight",
            entry(
                TensorScope::Text,
                None,
                "lm_head.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.input_layernorm.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "input_layernorm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.post_attention_layernorm.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "post_attention_layernorm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.3.self_attn.q_norm.weight",
            entry(
                TensorScope::Text,
                Some(3),
                "self_attn.q_norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.3.self_attn.k_norm.weight",
            entry(
                TensorScope::Text,
                Some(3),
                "self_attn.k_norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.in_proj_qkv.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.out_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.3.self_attn.q_proj.weight",
            entry(
                TensorScope::Text,
                Some(3),
                "self_attn.q_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
    ];

    let must_preserve = [
        (
            "model.language_model.layers.0.mlp.gate.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "mlp.gate.weight",
                vec![8, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "mlp.shared_expert.gate_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "mlp.shared_expert.up_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "mlp.shared_expert.down_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.mlp.shared_expert_gate.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "mlp.shared_expert_gate.weight",
                vec![1, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "mlp.experts.0.gate_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            entry(
                TensorScope::Text,
                Some(0),
                "mlp.experts.gate_up_proj",
                vec![8, 32, 16],
                Dtype::U8,
            ),
        ),
        (
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.conv1d.weight",
                vec![16, 1, 4],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.linear_attn.A_log",
            entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.A_log",
                vec![8],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.linear_attn.dt_bias",
            entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.dt_bias",
                vec![8],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.linear_attn.norm.weight",
            entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.3.self_attn.q_proj.weight.fp8",
            entry(
                TensorScope::Text,
                Some(3),
                "self_attn.q_proj.weight",
                vec![16, 16],
                Dtype::F8_E4M3,
            ),
        ),
        (
            "model.language_model.layers.3.self_attn.q_proj.weight_scale",
            entry(
                TensorScope::Text,
                Some(3),
                "self_attn.q_proj.weight_scale",
                vec![16],
                Dtype::F32,
            ),
        ),
        (
            "model.visual.blocks.0.attn.qkv.weight",
            entry(
                TensorScope::Vision,
                Some(0),
                "attn.qkv.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "mtp.layers.0.self_attn.q_proj.weight",
            entry(
                TensorScope::Mtp,
                Some(0),
                "self_attn.q_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
    ];

    for spec in [&spec_bf16, &spec_fp8] {
        for (name, e) in &should_convert {
            assert!(
                WeightCatalog::dense_half_role(
                    spec,
                    &DeviceArchitecture::Cuda(75),
                    (crate::format::checkpoint::LoadPolicy::TextOnly, e.scope),
                    e.layer,
                    &e.role,
                    e.dtype,
                    e.is_linear_projection(),
                ),
                "sm75 expected dense half conversion for {name}"
            );
            assert!(
                !WeightCatalog::dense_half_role(
                    spec,
                    &DeviceArchitecture::Cuda(80),
                    (crate::format::checkpoint::LoadPolicy::TextOnly, e.scope),
                    e.layer,
                    &e.role,
                    e.dtype,
                    e.is_linear_projection(),
                ),
                "sm80 must keep BF16 for {name}"
            );
        }
        for (name, e) in &must_preserve {
            assert!(
                !WeightCatalog::dense_half_role(
                    spec,
                    &DeviceArchitecture::Cuda(75),
                    (crate::format::checkpoint::LoadPolicy::TextOnly, e.scope),
                    e.layer,
                    &e.role,
                    e.dtype,
                    e.is_linear_projection(),
                ),
                "sm75 must preserve published dtype for {name}"
            );
            assert!(
                !WeightCatalog::dense_half_role(
                    spec,
                    &DeviceArchitecture::Cuda(80),
                    (crate::format::checkpoint::LoadPolicy::TextOnly, e.scope),
                    e.layer,
                    &e.role,
                    e.dtype,
                    e.is_linear_projection(),
                ),
                "sm80 must preserve published dtype for {name}"
            );
        }
    }

    let qwen_dense = {
        let mut s = spec_bf16;
        s.architecture = crate::model_spec::Architecture::Qwen3;
        s.moe = None;
        s
    };
    let dense_mlp = entry(
        TensorScope::Text,
        Some(0),
        "mlp.gate_proj.weight",
        vec![16, 16],
        Dtype::BF16,
    );
    assert!(WeightCatalog::dense_half_role(
        &qwen_dense,
        &DeviceArchitecture::Cuda(75),
        (
            crate::format::checkpoint::LoadPolicy::TextOnly,
            dense_mlp.scope
        ),
        dense_mlp.layer,
        &dense_mlp.role,
        dense_mlp.dtype,
        dense_mlp.is_linear_projection(),
    ));
    let qwen_fp8 = {
        let mut s = qwen_dense;
        s.architecture = crate::model_spec::Architecture::Qwen35Text;
        s.linear_format = LinearFormat::fp8_block([128, 128], Dtype::BF16)?;
        s
    };
    assert!(!WeightCatalog::dense_half_role(
        &qwen_fp8,
        &DeviceArchitecture::Cuda(75),
        (
            crate::format::checkpoint::LoadPolicy::TextOnly,
            dense_mlp.scope
        ),
        dense_mlp.layer,
        &dense_mlp.role,
        dense_mlp.dtype,
        dense_mlp.is_linear_projection(),
    ));
    Ok(())
}

fn synthetic_entry(
    scope: crate::format::checkpoint::TensorScope,
    layer: Option<u32>,
    role: &str,
    shape: Vec<usize>,
    dtype: Dtype,
) -> crate::format::checkpoint::TensorEntry {
    crate::format::checkpoint::TensorEntry {
        dtype,
        bytes: shape.iter().product::<usize>() * dtype.bitsize() / 8,
        shape,
        shard: "model.safetensors".into(),
        load: true,
        data_start: 0,
        data_offsets: [0, 0],
        scope,
        layer,
        role: role.into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    }
}

fn assert_dense_half_matrix(
    spec: &crate::model_spec::ModelSpec,
    policy: crate::format::checkpoint::LoadPolicy,
    should_convert: &[(&str, crate::format::checkpoint::TensorEntry)],
    must_preserve: &[(&str, crate::format::checkpoint::TensorEntry)],
) {
    use crate::backend::setup::DeviceArchitecture;
    for (name, e) in should_convert {
        assert!(
            WeightCatalog::dense_half_role(
                spec,
                &DeviceArchitecture::Cuda(75),
                (policy, e.scope),
                e.layer,
                &e.role,
                e.dtype,
                e.is_linear_projection(),
            ),
            "sm75 expected dense half conversion for {name}"
        );
        assert!(
            !WeightCatalog::dense_half_role(
                spec,
                &DeviceArchitecture::Cuda(80),
                (policy, e.scope),
                e.layer,
                &e.role,
                e.dtype,
                e.is_linear_projection(),
            ),
            "sm80 must keep BF16 for {name}"
        );
    }
    for (name, e) in must_preserve {
        assert!(
            !WeightCatalog::dense_half_role(
                spec,
                &DeviceArchitecture::Cuda(75),
                (policy, e.scope),
                e.layer,
                &e.role,
                e.dtype,
                e.is_linear_projection(),
            ),
            "sm75 must preserve published dtype for {name}"
        );
        assert!(
            !WeightCatalog::dense_half_role(
                spec,
                &DeviceArchitecture::Cuda(80),
                (policy, e.scope),
                e.layer,
                &e.role,
                e.dtype,
                e.is_linear_projection(),
            ),
            "sm80 must preserve published dtype for {name}"
        );
    }
}

#[test]
fn flint_select_dense_half_matches_sm75_and_preserves_bf16_on_sm80() -> Result<()> {
    use crate::format::checkpoint::{LoadPolicy, TensorScope};
    use crate::model_spec::ModelSpec;

    let root: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/flint-config.json"
    )))?;
    let spec = ModelSpec::flint(
        &root,
        &serde_json::json!({"eos_token_id": [150001, 150003, 150005, 150018]}),
    )?;
    let should_convert = [
        (
            "model.embed_tokens.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "model.embed_tokens.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.norm.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "model.norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "lm_head.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "lm_head.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "input_layernorm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "post_attention_layernorm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.self_attn.q_norm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "self_attn.q_norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.self_attn.k_norm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "self_attn.k_norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "self_attn.q_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "self_attn.o_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
    ];
    let must_preserve = [
        (
            "model.layers.0.mlp.gate.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "mlp.gate.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.mlp.shared_expert_gate.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "mlp.shared_expert_gate.weight",
                vec![1, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "mlp.shared_expert.gate_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "mlp.experts.0.gate_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.self_attn.softmax_offset",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "self_attn.softmax_offset",
                vec![32],
                Dtype::BF16,
            ),
        ),
    ];
    assert_dense_half_matrix(&spec, LoadPolicy::TextOnly, &should_convert, &must_preserve);
    Ok(())
}

#[test]
fn clover_select_dense_half_matches_sm75_and_preserves_bf16_on_sm80() -> Result<()> {
    use crate::format::checkpoint::{LoadPolicy, TensorScope};
    use crate::model_spec::ModelSpec;

    let root: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/clover_config.json"
    )))?;
    let spec = ModelSpec::clover(
        &root,
        &serde_json::json!({"eos_token_id": [248046, 248044]}),
    )?;
    let should_convert = [
        (
            "model.embed_tokens.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "model.embed_tokens.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.norm.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "model.norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "lm_head.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "lm_head.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "input_layernorm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "post_attention_layernorm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.3.self_attn.q_norm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(3),
                "self_attn.q_norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.3.self_attn.q_proj.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(3),
                "self_attn.q_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.in_proj_qkv.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.linear_attn.in_proj_a.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.in_proj_a.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.linear_attn.out_proj.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.out_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
    ];
    let must_preserve = [
        (
            "model.layers.0.mlp.gate.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "mlp.gate.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "mlp.experts.gate_up_proj",
                vec![4, 16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.mlp.shared_expert.down_proj.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "mlp.shared_expert.down_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.linear_attn.conv1d.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.conv1d.weight",
                vec![16, 1, 4],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.linear_attn.conv_right_weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.conv_right_weight",
                vec![16, 1, 3],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.linear_attn.A_log",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.A_log",
                vec![32],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.linear_attn.bd_softmax_logit_scale",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.bd_softmax_logit_scale",
                vec![32],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.linear_attn.norm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "linear_attn.norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
    ];
    assert_dense_half_matrix(&spec, LoadPolicy::TextOnly, &should_convert, &must_preserve);
    Ok(())
}

#[test]
fn llama_select_dense_half_matches_sm75_and_preserves_bf16_on_sm80() -> Result<()> {
    use crate::format::checkpoint::{LoadPolicy, TensorScope};
    use crate::model_spec::ModelSpec;

    let config: Config = serde_json::from_value(serde_json::json!({
        "model_type": "llama", "hidden_size": 2048, "intermediate_size": 6144,
        "num_hidden_layers": 2, "num_attention_heads": 16, "num_key_value_heads": 2,
        "head_dim": 128, "vocab_size": 130560, "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-6, "rope_theta": 5000000.0, "hidden_act": "silu",
        "tie_word_embeddings": false, "torch_dtype": "bfloat16", "eos_token_id": [1]
    }))?;
    let spec = ModelSpec::from_llama(&config)?;
    let should_convert = [
        (
            "model.embed_tokens.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "model.embed_tokens.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.norm.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "model.norm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "lm_head.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "lm_head.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "input_layernorm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "post_attention_layernorm.weight",
                vec![16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "self_attn.q_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "mlp.down_proj.weight",
                vec![16, 16],
                Dtype::BF16,
            ),
        ),
    ];
    let must_preserve = [(
        "model.layers.0.self_attn.q_proj.weight[f32]",
        synthetic_entry(
            TensorScope::Text,
            Some(0),
            "self_attn.q_proj.weight",
            vec![16, 16],
            Dtype::F32,
        ),
    )];
    assert_dense_half_matrix(&spec, LoadPolicy::TextOnly, &should_convert, &must_preserve);
    Ok(())
}

#[test]
fn loopvl_select_dense_half_matches_sm75_and_preserves_bf16_on_sm80() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    use crate::format::checkpoint::{LoadPolicy, MappedCheckpoint, TensorScope, split_layer_role};
    use crate::model_spec::ModelSpec;

    let root: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/loopvl-config.json"
    )))?;
    let spec = ModelSpec::loopvl(&root, &serde_json::Value::Null)?;
    let mut expected = BTreeMap::new();
    MappedCheckpoint::loopvl_entries(&mut expected);

    let mut text_bf16 = 0usize;
    let mut vision_bf16 = 0usize;
    let mut vision_f32 = 0usize;
    for (name, (dtype, shape, scope)) in &expected {
        let (layer, role) = split_layer_role(name)?;
        let e = synthetic_entry(*scope, layer, &role, shape.clone(), *dtype);
        let text_sm75 = WeightCatalog::dense_half_role(
            &spec,
            &DeviceArchitecture::Cuda(75),
            (LoadPolicy::TextOnly, e.scope),
            e.layer,
            &e.role,
            e.dtype,
            e.is_linear_projection(),
        );
        let vision_sm75 = WeightCatalog::dense_half_role(
            &spec,
            &DeviceArchitecture::Cuda(75),
            (LoadPolicy::VisionOnly, e.scope),
            e.layer,
            &e.role,
            e.dtype,
            e.is_linear_projection(),
        );
        match (*scope, *dtype) {
            (TensorScope::Text, Dtype::BF16) => {
                text_bf16 += 1;
                assert!(text_sm75, "LoopVL TextOnly sm75 must convert {name}");
                assert!(!vision_sm75, "LoopVL VisionOnly must preserve {name}");
            }
            (TensorScope::Vision, Dtype::BF16) => {
                vision_bf16 += 1;
                assert!(vision_sm75, "LoopVL VisionOnly sm75 must convert {name}");
                assert!(!text_sm75, "LoopVL TextOnly must preserve {name}");
            }
            (TensorScope::Vision, Dtype::F32) => {
                vision_f32 += 1;
                assert!(
                    !text_sm75 && !vision_sm75,
                    "F32 tensor must stay F32: {name}"
                );
            }
            other => anyhow::bail!("unexpected LoopVL entry {name}: {other:?}"),
        }
    }
    assert_eq!((text_bf16, vision_bf16, vision_f32), (259, 311, 10));
    Ok(())
}

#[test]
fn loopvl_layer_prefixes_preserve_sm80_layout_and_formats() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    use crate::format::checkpoint::{LoadPolicy, MappedCheckpoint, TensorScope, split_layer_role};
    use crate::model_spec::ModelSpec;

    let root: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/loopvl-config.json"
    )))?;
    let spec = ModelSpec::loopvl(&root, &serde_json::Value::Null)?;
    let mut expected = BTreeMap::new();
    MappedCheckpoint::loopvl_entries(&mut expected);

    let sm80 = DeviceArchitecture::Cuda(80);
    for (name, (dtype, shape, scope)) in &expected {
        let (layer_after, role_after) = split_layer_role(name)?;
        if name.starts_with("language_model.model.L_module.layers.")
            || name.starts_with("language_model.model.H_module.layers.")
            || name.starts_with("vision_encoder.model.encoder.layers.")
        {
            assert!(layer_after.is_some(), "expected layer index for {name}");
            assert!(
                !role_after.starts_with("language_model.")
                    && !role_after.starts_with("vision_encoder.")
            );
        } else {
            assert_eq!(
                layer_after, None,
                "global tensor must remain unlayered: {name}"
            );
            assert_eq!(&role_after, name);
        }
        let before = synthetic_entry(*scope, None, name, shape.clone(), *dtype);
        let after = synthetic_entry(*scope, layer_after, &role_after, shape.clone(), *dtype);
        assert_eq!(before.bytes, after.bytes, "byte size changed for {name}");
        assert_eq!(before.dtype, after.dtype, "dtype changed for {name}");
        assert_eq!(before.is_routed_expert(), after.is_routed_expert());
        assert_eq!(before.native_byte_storage(), after.native_byte_storage());
        for policy in [
            LoadPolicy::TextOnly,
            LoadPolicy::VisionOnly,
            LoadPolicy::TextWithVision,
        ] {
            let convert_before = WeightCatalog::dense_half_role(
                &spec,
                &sm80,
                (policy, before.scope),
                before.layer,
                &before.role,
                before.dtype,
                before.is_linear_projection(),
            );
            let convert_after = WeightCatalog::dense_half_role(
                &spec,
                &sm80,
                (policy, after.scope),
                after.layer,
                &after.role,
                after.dtype,
                after.is_linear_projection(),
            );
            assert!(
                !convert_before && !convert_after,
                "sm80 must never convert LoopVL tensor {name} under {policy:?}"
            );
            assert_eq!(
                policy.selects(TensorScope::Text) && *scope == TensorScope::Text,
                policy.selects(after.scope) && after.scope == TensorScope::Text
            );
        }
    }
    Ok(())
}

#[test]
fn q38_block_fp8_dense_half_role_covers_mtp_and_head_on_sm75() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    use crate::format::checkpoint::{LoadPolicy, TensorScope};
    use crate::model_spec::{Architecture, LinearFormat, ModelSpec};

    let root: serde_json::Value =
        serde_json::from_str(include_str!("../../../../../tests/data/q38-config.json"))?;
    let q38_fp8 = ModelSpec::qwen(&root, &serde_json::Value::Null)?;
    assert_eq!(q38_fp8.architecture, Architecture::Qwen35Text);
    assert!(matches!(
        q38_fp8.linear_format,
        LinearFormat::Fp8E4m3Block { .. }
    ));

    let mtp_convert = [
        (
            "model.language_model.embed_tokens.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "model.language_model.embed_tokens.weight",
                vec![248_320, 5120],
                Dtype::BF16,
            ),
        ),
        (
            "lm_head.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "lm_head.weight",
                vec![248_320, 5120],
                Dtype::BF16,
            ),
        ),
        (
            "mtp.fc.weight",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.fc.weight",
                vec![5120, 10_240],
                Dtype::BF16,
            ),
        ),
        (
            "mtp.norm.weight",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.norm.weight",
                vec![5120],
                Dtype::BF16,
            ),
        ),
        (
            "mtp.pre_fc_norm_embedding.weight",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.pre_fc_norm_embedding.weight",
                vec![5120],
                Dtype::BF16,
            ),
        ),
        (
            "mtp.pre_fc_norm_hidden.weight",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.pre_fc_norm_hidden.weight",
                vec![5120],
                Dtype::BF16,
            ),
        ),
        (
            "mtp.layers.0.input_layernorm.weight",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.layers.0.input_layernorm.weight",
                vec![5120],
                Dtype::BF16,
            ),
        ),
        (
            "mtp.layers.0.post_attention_layernorm.weight",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.layers.0.post_attention_layernorm.weight",
                vec![5120],
                Dtype::BF16,
            ),
        ),
        (
            "mtp.layers.0.self_attn.q_norm.weight",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.layers.0.self_attn.q_norm.weight",
                vec![256],
                Dtype::BF16,
            ),
        ),
        (
            "mtp.layers.0.self_attn.k_norm.weight",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.layers.0.self_attn.k_norm.weight",
                vec![256],
                Dtype::BF16,
            ),
        ),
    ];
    let mtp_preserve = [
        (
            "mtp.layers.0.self_attn.q_proj.weight",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.layers.0.self_attn.q_proj.weight",
                vec![12_288, 5120],
                Dtype::F8_E4M3,
            ),
        ),
        (
            "mtp.layers.0.self_attn.q_proj.weight_scale_inv",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.layers.0.self_attn.q_proj.weight_scale_inv",
                vec![96, 40],
                Dtype::BF16,
            ),
        ),
        (
            "mtp.layers.0.mlp.down_proj.weight_scale_inv",
            synthetic_entry(
                TensorScope::Mtp,
                None,
                "mtp.layers.0.mlp.down_proj.weight_scale_inv",
                vec![40, 136],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.norm.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "model.language_model.norm.weight",
                vec![5120],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.layers.0.input_layernorm.weight",
            synthetic_entry(
                TensorScope::Text,
                Some(0),
                "input_layernorm.weight",
                vec![5120],
                Dtype::BF16,
            ),
        ),
    ];
    assert_dense_half_matrix(&q38_fp8, LoadPolicy::MtpProbe, &mtp_convert, &mtp_preserve);

    // BF16 Qwen3.5 MTP projections also convert on sm75 under MtpOnly/TextWithMtp.
    let mut q38_bf16 = q38_fp8.clone();
    q38_bf16.linear_format = LinearFormat::Bf16;
    let bf16_mtp_proj = synthetic_entry(
        TensorScope::Mtp,
        None,
        "mtp.layers.0.self_attn.q_proj.weight",
        vec![12_288, 5120],
        Dtype::BF16,
    );
    assert!(WeightCatalog::dense_half_role(
        &q38_bf16,
        &DeviceArchitecture::Cuda(75),
        (LoadPolicy::MtpOnly, bf16_mtp_proj.scope),
        bf16_mtp_proj.layer,
        &bf16_mtp_proj.role,
        bf16_mtp_proj.dtype,
        bf16_mtp_proj.is_linear_projection(),
    ));

    // MoE block-FP8 (GLM-5.3) stays preserved on sm75.
    let glm_root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../tests/data/glm53-flash-config.json"
    ))?;
    let glm_spec = ModelSpec::glm5_next(
        &glm_root,
        &serde_json::json!({"eos_token_id": [154820, 154827, 154829]}),
    )?;
    assert!(!WeightCatalog::dense_half_role(
        &glm_spec,
        &DeviceArchitecture::Cuda(75),
        (LoadPolicy::MtpOnly, TensorScope::Mtp),
        None,
        "mtp.fc.weight",
        Dtype::BF16,
        true,
    ));
    Ok(())
}

#[test]
fn q38_vision_only_selects_fp16_and_preserves_bf16_position_tables_on_sm75() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    use crate::format::checkpoint::{LoadPolicy, TensorScope, split_layer_role};
    use crate::format::tensors::bf16_weight_to_fp16;
    use crate::model_spec::{Architecture, LinearFormat, ModelSpec};

    let root: serde_json::Value =
        serde_json::from_str(include_str!("../../../../../tests/data/q38-config.json"))?;
    let q38_fp8 = ModelSpec::qwen(&root, &serde_json::Value::Null)?;
    let mut qwen3_vl = q38_fp8.clone();
    qwen3_vl.architecture = Architecture::Qwen3Vl;
    qwen3_vl.linear_format = LinearFormat::Bf16;
    if let Some(vision) = qwen3_vl.vision.as_mut() {
        vision.deepstack = vec![8, 16, 24];
    }

    let convert = [
        (
            "model.visual.patch_embed.proj.weight",
            vec![1152, 3, 2, 16, 16],
        ),
        ("model.visual.blocks.0.norm1.weight", vec![1152]),
        ("model.visual.blocks.0.norm1.bias", vec![1152]),
        ("model.visual.blocks.0.attn.qkv.weight", vec![3456, 1152]),
        ("model.visual.blocks.0.attn.qkv.bias", vec![3456]),
        ("model.visual.blocks.0.attn.proj.weight", vec![1152, 1152]),
        ("model.visual.blocks.0.attn.proj.bias", vec![1152]),
        ("model.visual.blocks.0.norm2.weight", vec![1152]),
        ("model.visual.blocks.0.norm2.bias", vec![1152]),
        (
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            vec![4304, 1152],
        ),
        ("model.visual.blocks.0.mlp.linear_fc1.bias", vec![4304]),
        (
            "model.visual.blocks.0.mlp.linear_fc2.weight",
            vec![1152, 4304],
        ),
        ("model.visual.blocks.0.mlp.linear_fc2.bias", vec![1152]),
        ("model.visual.merger.norm.weight", vec![1152]),
        ("model.visual.merger.norm.bias", vec![1152]),
        ("model.visual.merger.linear_fc1.weight", vec![4608, 4608]),
        ("model.visual.merger.linear_fc1.bias", vec![4608]),
        ("model.visual.merger.linear_fc2.weight", vec![5120, 4608]),
        ("model.visual.merger.linear_fc2.bias", vec![5120]),
        (
            "model.visual.deepstack_merger_list.0.norm.weight",
            vec![4608],
        ),
        ("model.visual.deepstack_merger_list.0.norm.bias", vec![4608]),
        (
            "model.visual.deepstack_merger_list.0.linear_fc1.weight",
            vec![4608, 4608],
        ),
        (
            "model.visual.deepstack_merger_list.0.linear_fc1.bias",
            vec![4608],
        ),
        (
            "model.visual.deepstack_merger_list.0.linear_fc2.weight",
            vec![5120, 4608],
        ),
        (
            "model.visual.deepstack_merger_list.0.linear_fc2.bias",
            vec![5120],
        ),
    ]
    .into_iter()
    .map(|(name, shape)| -> Result<_> {
        let (layer, role) = split_layer_role(name)?;
        Ok((
            name,
            synthetic_entry(TensorScope::Vision, layer, &role, shape, Dtype::BF16),
        ))
    })
    .collect::<Result<Vec<_>>>()?;

    let preserve = [
        (
            "model.visual.pos_embed.weight",
            synthetic_entry(
                TensorScope::Vision,
                None,
                "model.visual.pos_embed.weight",
                vec![2304, 1152],
                Dtype::BF16,
            ),
        ),
        (
            "model.visual.patch_embed.proj.bias",
            synthetic_entry(
                TensorScope::Vision,
                None,
                "model.visual.patch_embed.proj.bias",
                vec![1152],
                Dtype::BF16,
            ),
        ),
        (
            "model.language_model.embed_tokens.weight",
            synthetic_entry(
                TensorScope::Text,
                None,
                "model.language_model.embed_tokens.weight",
                vec![248_320, 5120],
                Dtype::BF16,
            ),
        ),
    ];

    for spec in [&q38_fp8, &qwen3_vl] {
        assert_dense_half_matrix(spec, LoadPolicy::VisionOnly, &convert, &preserve);
        assert!(!WeightCatalog::dense_half_role(
            spec,
            &DeviceArchitecture::Cuda(75),
            (LoadPolicy::TextOnly, TensorScope::Vision),
            None,
            "model.visual.blocks.0.attn.qkv.weight",
            Dtype::BF16,
            true,
        ));
    }

    let max_ok = bf16::from_f32(65280.0).to_bits().to_le_bytes();
    let mut ok_bytes = max_ok.to_vec();
    bf16_weight_to_fp16(
        "model.visual.blocks.0.attn.qkv.weight",
        &mut ok_bytes,
        false,
    )?;
    assert_eq!(
        ok_bytes,
        half::f16::from_f32(65280.0).to_bits().to_le_bytes()
    );
    for out_of_range in [65536.0f32, f32::NAN] {
        let mut bad_bytes = bf16::from_f32(out_of_range)
            .to_bits()
            .to_le_bytes()
            .to_vec();
        let err = bf16_weight_to_fp16(
            "model.visual.blocks.0.attn.qkv.weight",
            &mut bad_bytes,
            false,
        )
        .expect_err("out-of-range BF16 vision weight succeeded");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("model.visual.blocks.0.attn.qkv.weight") && msg.contains("above 65504"),
            "unexpected weight error: {msg}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn dense_narrow_f32_fp16_fault_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let fp16_store = device.info.arch.fp16_stored_half();
    let scratch = TempDir::new("ff-dense-narrow-f32-fault")?;
    let values = [65504.0f32, 65519.0, 65520.0, -70000.0, 65504.0];
    let elems = 16usize;
    let src_bytes = elems * 4;
    let dst_bytes = elems * 2;
    let mut entries = BTreeMap::new();
    let mut order = Vec::with_capacity(values.len());
    for i in 0..values.len() {
        let name = format!("layer{i}.w");
        let entry = test_entry(
            "model.safetensors",
            Dtype::F32,
            vec![4, 4],
            src_bytes,
            None,
            &name,
        );
        entries.insert(name.clone(), entry);
        order.push(vec![name]);
    }
    let manifest = TensorManifest {
        resident_bytes: 0,
        entries,
    };
    let plan = crate::generate::prefill::DensePlacement {
        slots: (0..values.len()).map(Some).collect(),
        host: vec![true; values.len()],
        slot_bytes: dst_bytes,
        resident_bytes: 0,
        host_bytes: values.len() * src_bytes,
        disk_bytes: 0,
    };
    let mut dense = DenseStreaming::with_f32_cast(
        scratch.path(),
        &manifest,
        plan,
        &device,
        &order,
        |_| true,
        (None, 0),
    )?;
    for (i, &val) in values.iter().enumerate() {
        let dst = dense.host_layer(i)?.context("missing host layer")?;
        let mut bytes = Vec::with_capacity(src_bytes);
        for _ in 0..elems {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        dst.copy_from_slice(&bytes);
    }
    for (i, &val) in values.iter().enumerate() {
        let res = dense.begin(i, &device.stream);
        let expect_fault = fp16_store && val.abs() > 65504.0;
        if expect_fault {
            let err = res.expect_err("dense narrow_f32 FP16 store fault escaped");
            ensure!(
                format!("{err:#}").contains("dense weight narrow_f32"),
                "layer {i} ({val}) error missing dense weight narrow_f32: {err:#}"
            );
        } else {
            res?;
        }
    }
    dense.end(values.len() - 1, &device.stream)?;
    device.stream.synchronize()?;
    Ok(())
}
