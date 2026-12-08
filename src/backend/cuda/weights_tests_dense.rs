#[test]
fn qwen_dense_backbone_half_roles() {
    for role in [
        "model.embed_tokens.weight",
        "lm_head.weight",
        "lm.embed_tokens.weight",
        "lm.norm.weight",
    ] {
        assert!(WeightCatalog::qwen_backbone_half(None, role));
        assert!(!WeightCatalog::qwen_backbone_half(Some(3), role));
    }
    for role in [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    ] {
        assert!(WeightCatalog::qwen_backbone_half(Some(3), role));
        assert!(!WeightCatalog::qwen_backbone_half(None, role));
    }
    for role in [
        "linear_attn.conv1d.weight",
        "linear_attn.A_log",
        "linear_attn.dt_bias",
        "linear_attn.norm.weight",
    ] {
        assert!(!WeightCatalog::qwen_backbone_half(Some(3), role));
    }
    assert!(!WeightCatalog::qwen_backbone_half(
        None,
        "codec.embed_tokens.weight"
    ));
    assert!(!WeightCatalog::qwen_backbone_half(
        Some(0),
        "self_attn.A_log"
    ));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn qwen_dense_global_half_upload_gpu() -> Result<()> {
    use crate::backend::gpu::DevicePtr;
    use crate::backend::setup::DeviceArchitecture;
    let device = Device::new(0)?;
    let mut root = std::env::temp_dir();
    root.push(format!("ff-qwen-dense-global-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        let config =
            serde_json::from_str(include_str!("../../../tests/data/music3-qwen3-config.json"))?;
        let spec = crate::model_spec::ModelSpec::qwen3(&config)?;
        for (case, tied, bad) in [(0, true, false), (1, false, false), (2, true, true)] {
            let dir = root.join(case.to_string());
            std::fs::create_dir(&dir)?;
            let mut tensors = crate::tensors::Tensors::default();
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
                entries.insert(
                    name.to_owned(),
                    TensorEntry {
                        dtype: Dtype::BF16,
                        shape,
                        bytes: words.len() * 2,
                        shard: "model.safetensors".into(),
                        load: true,
                        data_start: 0,
                        data_offsets: [0, 0],
                        scope: crate::checkpoint::TensorScope::Text,
                        layer: None,
                        role: name.into(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                );
            }
            tensors.save_new(&dir.join("model.safetensors"), Default::default())?;
            let mapped = MappedCheckpoint::open(&dir)?;
            let manifest = TensorManifest {
                resident_bytes: entries.values().map(|e| e.bytes).sum(),
                entries,
            };
            for arch in [DeviceArchitecture::Cuda(75), device.info.arch.clone()] {
                let loaded = checkpoint_mapped(&mapped, &device, None, false, |loader| {
                    WeightCatalog::select_dense_half(loader, &manifest, &spec, &arch);
                    manifest
                        .entries
                        .iter()
                        .map(|(name, entry)| {
                            let q38 =
                                spec.architecture == crate::model_spec::Architecture::Qwen35Text;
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
                    embedding.device_ptr(&device.stream).0
                        == globals.head.device_ptr(&device.stream).0,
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
    })();
    std::fs::remove_dir_all(root)?;
    result
}

#[cfg(feature = "cuda")]
#[test]
fn fp8_dense_layers_stream_as_published_bytes() -> Result<()> {
    use crate::model_spec::LinearFormat;
    use crate::prefill::DensePlacement;
    assert_eq!(streamed_matrix_dtypes(LinearFormat::Bf16)?, [Dtype::BF16]);
    assert_eq!(
        streamed_matrix_dtypes(LinearFormat::fp8_block([128, 128], Dtype::BF16)?)?,
        [Dtype::F8_E4M3, Dtype::BF16]
    );
    assert!(streamed_matrix_dtypes(LinearFormat::Fp8E4m3Channel).is_err());
    assert!(streamed_matrix_dtypes(LinearFormat::NvFp4).is_err());
    // 64 layers of 380,000,000 FP8 codes (one byte each) on a 17 GB layer budget.
    let elements = 380_000_000usize;
    let resident = |plan: &DensePlacement| plan.slots.iter().filter(|s| s.is_none()).count();
    let fp8 = DensePlacement::new(&[elements; 64], None, 17_000_000_000, 0)?;
    // Planted mutant: FP8 slots sized at two bytes an element.
    let mutant = DensePlacement::new(&[2 * elements; 64], None, 17_000_000_000, 0)?;
    assert_eq!((resident(&fp8), resident(&mutant)), (42, 20));
    assert_eq!(fp8.slot_bytes, elements);
    Ok(())
}

/// E4M3 chunks reject only the NaN codes 0x7f and 0xff, which a BF16 scan of the same bytes
/// accepts; BF16 chunks reject odd lengths and non-finite values.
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
    Ok(())
}

/// A block-FP8 Q38-family checkpoint (F8_E4M3 projections, BF16 `[n/128, k/128]` scales, BF16
/// `linear_attn.in_proj_a`/`in_proj_b`) with its forced budget derived from the sensed topology. Two
/// pools: four layers and room for the fixed tensors and three layers. One pool: the readers' staging
/// comes out of the same bytes as the layers, so the room is two slots and the readers' staging beside
/// the largest layer, the checkpoint carries enough layers to outweigh that room, and the streamed
/// plan's slots, resident layers and readers' staging must fit the room with no layer pinned. Each
/// streamed layer binds FP8 block and BF16 slot references whose bytes after `begin` equal the
/// published ones. Control: the first streamed FP8 code set of the plan with a 0x7f code fails the
/// load, through the streamed check or, when the control checkpoint's own plan keeps that layer
/// resident, through the native upload check. The largest layer's
/// dequant arena counts against the device: room for the fixed tensors, every layer and the arena
/// keeps every layer resident, and one byte less streams. With an sm75 architecture the streamed load
/// is refused; sm80 and sm89 stream.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn block_fp8_dense_layers_stream_published_bytes_gpu() -> Result<()> {
    use super::super::linear::LinearWeightRef;
    use crate::checkpoint::{LoadPolicy, MappedCheckpoint};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let (root, spec, expected, data) = super::synthetic_block_fp8_q38((2, 1), (1, 2), 4)?;
    let scratch = std::env::temp_dir().join(format!("ff-block-fp8-stream-{}", std::process::id()));
    ensure!(!scratch.exists(), "{} exists", scratch.display());
    let result = (|| -> Result<()> {
        let (dir, runtime) = (scratch.join("model"), scratch.join("runtime"));
        super::write_synthetic_q38(&dir, &root, &expected, &data)?;
        std::fs::create_dir_all(&runtime)?;
        let device = crate::backend::cuda::Device::new(0)?;
        let s = device.stream.clone();
        let (root, spec, expected, data, one_pool) = if device.unified_pool()? {
            let manifest = MappedCheckpoint::open(&dir)?.manifest(&spec, LoadPolicy::TextOnly)?;
            let (layers, room) = super::one_pool_dense_budget(&dir, &manifest, &runtime)?;
            let checkpoint = super::synthetic_block_fp8_q38((2, 1), (1, 2), layers)?;
            super::write_synthetic_q38(&dir, &checkpoint.0, &checkpoint.2, &checkpoint.3)?;
            let (root, spec, expected, data) = checkpoint;
            (root, spec, expected, data, Some(room))
        } else {
            (root, spec, expected, data, None)
        };
        let mapped = MappedCheckpoint::open(&dir)?;
        let manifest = mapped.manifest(&spec, LoadPolicy::TextOnly)?;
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
                crate::linear_plan::LayerDequantPlan::from_model(&manifest, layer as u32, &spec)?;
            Ok(most.max(usize::try_from(plan.bytes)?))
        })?;
        ensure!(arena > 0, "RUNNER_FAIL block-FP8 layers dequantize nothing");
        let (_, total) = device.ctx.mem_get_info()?;
        let reserve = crate::prefill::device_reserve(total);
        let free = reserve + fixed + arena + one_pool.unwrap_or(3 * largest);
        let load = |dir: &Path, free: usize| {
            WeightCatalog::load_dense_measured(
                (dir, &runtime),
                &spec,
                &device,
                (0, 0, 0),
                false,
                (free, total, 64 << 30),
            )
        };
        for (sm, refused) in [(75, true), (80, false), (89, false)] {
            let mut d = device.clone();
            d.info.arch = crate::backend::setup::DeviceArchitecture::Cuda(sm);
            let outcome = WeightCatalog::load_dense_measured(
                (&dir, &runtime),
                &spec,
                &d,
                (0, 0, 0),
                false,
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
        println!("BLOCK_FP8_DENSE_SM75_REFUSAL sm75=refused sm80=streamed sm89=streamed PASS");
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
            let facts = super::dense_stream_facts(&dir, &catalog.manifest, &runtime)?;
            let held = super::one_pool_plan_bytes(plan, &facts)?;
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
                    let Some(StoredTensor::Slot { pointer, bytes }) = catalog.tensors.get(name)
                    else {
                        bail!("streamed {name} is not a slot reference");
                    };
                    let mut host = vec![0u8; *bytes];
                    unsafe {
                        super::super::copy::dtoh_raw(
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
                                layout: crate::fp8::Fp8ScaleLayout::Block(_),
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
        let control = scratch.join("control");
        super::write_synthetic_q38(&control, &root, &expected, &poisoned)?;
        let error = match load(&control, free) {
            Ok(_) => bail!("a 0x7f code in {name} loaded"),
            Err(error) => format!("{error:#}"),
        };
        // The control checkpoint is calibrated on its own, so on one pool its plan may keep the
        // planted layer resident: the native upload rejects the code there.
        ensure!(
            error.contains(&format!("nonfinite F8_E4M3 tensor {name}"))
                || error.contains(&format!("nonfinite native value in {name}")),
            "control failed for another reason: {error}"
        );
        println!("BLOCK_FP8_DENSE_STREAM_CONTROL {name} rejected PASS");
        Ok(())
    })();
    std::fs::remove_dir_all(&scratch)?;
    result
}

/// FP8 Llama projections take no BF16 classic fusion order; BF16 Llama reads its config for one.
#[test]
fn classic_order_is_bf16_llama_only() -> Result<()> {
    let config: Config = serde_json::from_value(serde_json::json!({
        "model_type":"llama", "hidden_size":2048,"intermediate_size":6144,
        "num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":2,
        "head_dim":128,"vocab_size":130560,"max_position_embeddings":131072,
        "rms_norm_eps":1e-6,"rope_theta":5000000.0,"hidden_act":"silu",
        "tie_word_embeddings":false,"torch_dtype":"bfloat16","eos_token_id":[1]
    }))?;
    let mut spec = crate::model_spec::ModelSpec::from_llama(&config)?;
    let missing = std::env::temp_dir().join(format!("ff-classic-absent-{}", std::process::id()));
    ensure!(!missing.exists(), "{} exists", missing.display());
    assert!(classic_order(&missing, &spec).is_err());
    spec.linear_format = crate::model_spec::LinearFormat::fp8_block([128, 128], Dtype::BF16)?;
    assert!(classic_order(&missing, &spec)?.is_none());
    Ok(())
}

/// The supply's published reads that no upload retired and that wait in no slot.
fn released_entries(dense: &DenseStreaming) -> u64 {
    dense.supply.as_ref().map_or(0, |supply| {
        released_count(&supply.shared.state.lock().expect("dense supply lock"))
    })
}

/// `published` less the retired entries and the entries waiting in a slot.
fn released_count(state: &SupplyState) -> u64 {
    let waiting = state
        .layer
        .iter()
        .filter(|layer| matches!(layer, SupplyLayer::Ready(_)))
        .count() as u64;
    state.published - state.retired - waiting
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
    // A demand for a layer with no read queued or in flight errors naming layer and visit.
    let error = format!(
        "{:#}",
        stranded
            .ready(0)
            .expect_err("a layer behind the cursor has no read")
    );
    assert!(
        error.contains("layer 0") && error.contains("visit 1"),
        "{error}"
    );
    stranded.layer[1] = SupplyLayer::Consumed;
    stranded.reads[1] = 1;
    let error = format!(
        "{:#}",
        stranded
            .ready(1)
            .expect_err("a consumed layer behind the cursor has no read")
    );
    assert!(
        error.contains("layer 1") && error.contains("visit 2"),
        "{error}"
    );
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
    // Of the published entries, those neither retired nor waiting in a slot were released.
    let mut counted = fresh();
    counted.published = 3;
    counted.retired = 1;
    counted.outstanding = 1;
    counted.layer[0] = SupplyLayer::Ready(0);
    counted.free[0] = false;
    assert_eq!(released_count(&counted), 1);
    counted
        .release(0)
        .expect("a published entry releases after its upload");
    assert_eq!(released_count(&counted), 2);
    assert!(counted.admit(1, 1, false, false));
    assert_eq!(released_count(&counted), 2);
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
    let error = visits
        .ready(0)
        .expect_err("a visit past the count holds a read");
    assert!(
        format!("{error:#}").contains("layer 0 is demanded on visit"),
        "{error:#}"
    );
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
#[ignore = "requires GPU; a worker parked between its abort check and its wait must be woken by the drop"]
fn supply_drop_wakes_a_worker_parking_before_its_wait_gpu() -> Result<()> {
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::time::Duration;
    let root = std::env::temp_dir().join(format!("ff-dense-supply-drop-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("model.safetensors"), vec![0u8; 8192])?;
    // The park holds the worker on the state for 200 ms between its abort check and its
    // wait. The supply is created, parked and dropped on one thread; the drop starts 50 ms
    // after the spawn, inside the park, and must return well inside 5 s.
    SUPPLY_WAIT_PARK_MICROS.store(200_000, Ordering::SeqCst);
    let (spawned, did_spawn) = mpsc::channel::<()>();
    let (reported, reports) = mpsc::channel::<Result<(), String>>();
    let dir = root.clone();
    std::thread::spawn(move || {
        let outcome = (|| -> Result<()> {
            let device = crate::backend::cuda::Device::new(0)?;
            let shard: Arc<str> = "model.safetensors".into();
            let unified = device.unified_pool()?;
            let supply = LayerSupply::spawn(
                1,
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
                (&device.ctx, unified, !unified),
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
    std::fs::remove_dir_all(&root)?;
    match dropped {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => anyhow::bail!("{error}"),
        Err(_) => anyhow::bail!(
            "the supply's drop did not return within 5 s: a worker parked between its abort check and its wait was not woken"
        ),
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU; a failed supply spawn must unregister the slots it registered"]
fn supply_spawn_failure_unregisters_its_slots_gpu() -> Result<()> {
    use std::sync::atomic::Ordering;
    let root = std::env::temp_dir().join(format!("ff-dense-supply-spawn-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("model.safetensors"), vec![0u8; 8192])?;
    let device = crate::backend::cuda::Device::new(0)?;
    let shard: Arc<str> = "model.safetensors".into();
    let range = |offset: u64| SupplyRange {
        source_offset: 0,
        shard: shard.clone(),
        offset,
        len: 4096,
    };
    // Both slots are registered before the second worker's spawn is refused.
    SUPPLY_SPAWN_FAIL_SLOT.store(1, Ordering::SeqCst);
    SUPPLY_UNREGISTERS.store(0, Ordering::SeqCst);
    let failed = LayerSupply::spawn(
        2,
        None,
        vec![vec![range(0)], vec![range(4096)]],
        vec![4096; 2],
        4096,
        &root,
        (&device.ctx, false, true),
    );
    SUPPLY_SPAWN_FAIL_SLOT.store(usize::MAX, Ordering::SeqCst);
    let unregistered = SUPPLY_UNREGISTERS.load(Ordering::SeqCst);
    std::fs::remove_dir_all(&root)?;
    let error = failed
        .err()
        .context("a refused worker spawn built a dense supply")?;
    let error = format!("{error:#}");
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
    use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope, classic_layer_names};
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
                TensorEntry {
                    dtype: Dtype::BF16,
                    shape,
                    shard: String::new(),
                    bytes,
                    load: true,
                    data_start: 0,
                    data_offsets: [0, bytes as u64],
                    scope: TensorScope::Text,
                    layer: Some(layer as u32),
                    role: name.clone(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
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
            let crate::backend::cuda::linear::LinearWeightRef::Bf16(weight) =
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
    for sm in [75, 80, 86, 89, 90, 120] {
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
    Ok(())
}

