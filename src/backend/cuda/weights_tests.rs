use super::*;
use half::bf16;
use sha2::{Digest, Sha256};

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

#[test]
#[ignore = "requires GPU and a dense streaming window"]
fn dense_slots_preserve_native_bytes_across_host_disk_reuse_gpu() -> Result<()> {
    #[cfg(feature = "cuda")]
    use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, sys as bs};
    use std::io::Write;
    let root = std::env::temp_dir().join(format!("ff-dense-slots-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        let device = Device::new(0)?;
        let shapes = [vec![257, 264], vec![15360, 3840]];
        let per_layer = shapes
            .iter()
            .map(|s| s.iter().product::<usize>() * 2)
            .sum::<usize>();
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut entries = BTreeMap::new();
        for layer in 0..4u32 {
            for (tensor, shape) in shapes.iter().enumerate() {
                let name = format!("model.layers.{layer}.matrix{tensor}.weight");
                let bytes = shape.iter().product::<usize>() * 2;
                header.insert(name.clone(), serde_json::json!({"dtype":"BF16", "shape":shape, "data_offsets":[offset, offset + bytes]}));
                entries.insert(
                    name,
                    TensorEntry {
                        dtype: Dtype::BF16,
                        shape: shape.clone(),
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
        let raw_expected: Vec<Vec<u8>> = (0..4)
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
        for bytes in &raw_expected {
            file.write_all(bytes)?;
        }
        file.sync_all()?;
        drop(file);
        let weight_map: BTreeMap<String, String> = entries
            .keys()
            .map(|name| (name.clone(), "model.safetensors".to_owned()))
            .collect();
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "metadata": {"total_size": per_layer * 4},
                "weight_map": weight_map
            }))?,
        )?;
        let manifest = TensorManifest {
            entries,
            resident_bytes: per_layer * 4,
        };
        let mapped = MappedCheckpoint::open(&root)?;
        let fp16 = device.info.arch.fp16_stored_half();
        let expected: Vec<Vec<u8>> = raw_expected
            .iter()
            .map(|data| {
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|word| {
                        let raw = u16::from_le_bytes(*word);
                        if fp16 {
                            half::f16::from_f32(bf16::from_bits(raw).to_f32())
                                .to_bits()
                                .to_le_bytes()
                        } else {
                            *word
                        }
                    })
                    .collect()
            })
            .collect();
        let (resident, _) =
            checkpoint_mapped(&mapped, &device, Some(&manifest), false, |loader| {
                if fp16 {
                    loader.select_fp16(&manifest, TensorEntry::is_linear_projection);
                }
                (0..4)
                    .map(|layer| {
                        let specs = manifest
                            .entries
                            .iter()
                            .filter(|(_, e)| e.layer == Some(layer))
                            .map(|(name, e)| (name.clone(), e.shape.clone()))
                            .collect::<Vec<_>>();
                        loader.load(&specs)
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
        let populate = |dense: &mut DenseStreaming| -> Result<()> {
            let mut offsets = [0usize; 4];
            checkpoint_mapped(&mapped, &device, Some(&manifest), false, |loader| {
                for (name, entry) in &manifest.entries {
                    let layer = entry.layer.context("test layer missing")? as usize;
                    let offset = offsets[layer];
                    offsets[layer] += entry.bytes;
                    dense.defer(loader, name, entry, layer, offset)?;
                }
                Ok(())
            })?;
            Ok(())
        };
        let shard_alignment =
            crate::experts::disk::SpanReader::open(&root.join("model.safetensors"), true)?
                .alignment;
        let mut ranges = Vec::new();
        let mut max_staging = 0usize;
        for entry in manifest.entries.values() {
            let layer = entry.layer.context("test layer missing")? as usize;
            let offset = entry
                .data_start
                .checked_add(entry.data_offsets[0])
                .context("test source offset overflow")?;
            let staging = crate::experts::disk::DiskReader::aligned_staging_bytes(
                offset,
                entry.bytes as u64,
                shard_alignment,
            )?;
            max_staging = max_staging.max(staging);
            ranges.push((layer, offset, entry.bytes as u64, shard_alignment));
        }
        ensure!(
            max_staging > UPLOAD_CHUNK_BYTES,
            "test largest tensor staging {max_staging} does not exceed UPLOAD_CHUNK_BYTES"
        );
        let host_only_avail = (1 << 30) + 4 * per_layer;
        let host_only_reserve = crate::prefill::host_reserve(host_only_avail);
        let (host_fixed, host_only_plan) = WeightCatalog::dense_host_fixed(
            &[per_layer; 4],
            &ranges,
            2 * per_layer,
            host_only_avail,
            1,
            false,
        )?;
        ensure!(
            host_fixed == host_only_reserve
                && host_only_plan.host_bytes == 4 * per_layer
                && host_only_plan.disk_bytes == 0,
            "host-only placement reserved disk staging bytes: host_fixed={host_fixed} plan={host_only_plan:?}"
        );
        let disk_avail = (1 << 30) + per_layer + max_staging;
        let disk_reserve = crate::prefill::host_reserve(disk_avail);
        let (disk_fixed, disk_plan) = WeightCatalog::dense_host_fixed(
            &[per_layer; 4],
            &ranges,
            2 * per_layer,
            disk_avail,
            1,
            false,
        )?;
        ensure!(
            disk_fixed == disk_reserve + per_layer + max_staging
                && disk_plan.host_bytes == 0
                && disk_plan.disk_bytes == 4 * per_layer,
            "disk-spill placement did not reserve the spawned supply slot and bounce: disk_fixed={disk_fixed} max_staging={max_staging} plan={disk_plan:?}"
        );
        let stream = &device.stream;
        let mut outputs = (0..4)
            .map(|_| stream.alloc_zeros::<u8>(per_layer))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        #[cfg(feature = "cuda")]
        let blas = CudaBlas::new(stream.clone())?;
        let (n, k) = (shapes[1][0], shapes[1][1]);
        #[cfg(feature = "rocm")]
        let blas = {
            let blas = super::super::blas::Blas::new(stream.clone())?;
            for rows in [1u32, 17] {
                blas.prepare_fixed(rows, n as u32, k as u32)?;
            }
            blas
        };
        let input = stream.clone_htod(
            &(0..18 * k)
                .map(|i| {
                    let x = bf16::from_f32(((i * 37 % 997) as f32 - 498.0) / 512.0);
                    if fp16 {
                        bf16::from_bits(half::f16::from_f32(x.to_f32()).to_bits())
                    } else {
                        x
                    }
                })
                .collect::<Vec<_>>(),
        )?;
        let mut products = (0..4)
            .map(|_| stream.alloc_zeros::<bf16>(18 * n))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        #[cfg(feature = "cuda")]
        fn cuda_product<T: Copy + crate::backend::gpu::DeviceRepr>(
            blas: &CudaBlas,
            weights: &CudaSlice<u8>,
            input: &CudaSlice<bf16>,
            output: &mut CudaSlice<bf16>,
            shape: [usize; 3],
            scalars: [T; 2],
        ) -> Result<()>
        where
            CudaBlas: Gemm<T>,
        {
            let [offset, n, k] = shape;
            let [alpha, beta] = scalars;
            let w = unsafe { weights.transmute::<T>(weights.len() / 2) }
                .context("dense matrix extent")?;
            let x = unsafe { input.transmute::<T>(input.len()) }.context("dense input extent")?;
            let mut y =
                unsafe { output.transmute_mut::<T>(18 * n) }.context("dense product extent")?;
            for (start, rows) in [(0, 1), (1, 17)] {
                let cfg = GemmConfig {
                    transa: bs::cublasOperation_t::CUBLAS_OP_T,
                    transb: bs::cublasOperation_t::CUBLAS_OP_N,
                    m: n as i32,
                    n: rows as i32,
                    k: k as i32,
                    alpha,
                    lda: k as i32,
                    ldb: k as i32,
                    beta,
                    ldc: n as i32,
                };
                unsafe {
                    blas.gemm(
                        cfg,
                        &w.slice(offset..offset + n * k),
                        &x.slice(start * k..(start + rows) * k),
                        &mut y.slice_mut(start * n..(start + rows) * n),
                    )?;
                }
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        let product = |w: &CudaSlice<u8>, out: &mut CudaSlice<bf16>| {
            let shape = [shapes[0].iter().product(), n, k];
            if fp16 {
                cuda_product(
                    &blas,
                    w,
                    &input,
                    out,
                    shape,
                    [half::f16::ONE, half::f16::ZERO],
                )
            } else {
                cuda_product(&blas, w, &input, out, shape, [bf16::ONE, bf16::ZERO])
            }
        };
        #[cfg(feature = "rocm")]
        let product = |weight_base: u64, output: &mut CudaSlice<bf16>| -> Result<()> {
            let matrix0_elems = shapes[0].iter().product::<usize>();
            let weight_ptr = weight_base + (matrix0_elems * size_of::<bf16>()) as u64;
            let weight = unsafe {
                super::super::contracts::Tensor::new(
                    weight_ptr,
                    [n as u32, k as u32],
                    [k as u64, 1],
                    (n * k * size_of::<bf16>()) as u64,
                )?
            };
            let input_ptr = input.device_ptr(stream).0;
            let out_ptr = output.device_ptr(stream).0;
            for (start, rows) in [(0usize, 1usize), (1usize, 17usize)] {
                let x = unsafe {
                    super::super::contracts::Tensor::new(
                        input_ptr + (start * k * size_of::<bf16>()) as u64,
                        [rows as u32, k as u32],
                        [k as u64, 1],
                        (rows * k * size_of::<bf16>()) as u64,
                    )?
                };
                let mut y = super::super::contracts::TensorMut(unsafe {
                    super::super::contracts::Tensor::new(
                        out_ptr + (start * n * size_of::<bf16>()) as u64,
                        [rows as u32, n as u32],
                        [n as u64, 1],
                        (rows * n * size_of::<bf16>()) as u64,
                    )?
                });
                blas.linear_bf16(weight, x, &mut y)?;
            }
            Ok(())
        };
        let mut resident_products = Vec::new();
        for (layer, (values, output)) in expected.iter().zip(&mut outputs).enumerate() {
            unsafe {
                super::super::copy::dtod_raw(
                    output.device_ptr(stream).0,
                    resident[layer].device_ptr(stream).0,
                    per_layer,
                    stream,
                )?;
            }
            ensure!(
                stream.clone_dtoh(output)? == *values,
                "resident native byte baseline differs"
            );
            #[cfg(feature = "cuda")]
            product(output, &mut products[layer])?;
            #[cfg(feature = "rocm")]
            product(output.device_ptr(stream).0, &mut products[layer])?;
            let values = stream.clone_dtoh(&products[layer])?;
            ensure!(
                values.iter().all(|v| if fp16 {
                    half::f16::from_bits(v.to_bits()).is_finite()
                } else {
                    v.is_finite()
                }),
                "nonfinite resident product"
            );
            resident_products.push(values);
        }
        println!("PASS dense_resident layers=4 layer_bytes={per_layer} byte_mismatches=0");
        // Control: with the pump admitting a disk layer while its device slot holds it, the
        // disk layer of three host layers is admitted between its upload and its own `begin`,
        // in a stage with a visit left to make, and meets the loaded-layer check there.
        SUPPLY_ADMITS_LOADED.store(true, std::sync::atomic::Ordering::SeqCst);
        let control = DenseStreaming::new(
            &root,
            &manifest,
            crate::prefill::DensePlacement::new(
                &[per_layer; 4],
                None,
                2 * per_layer,
                3 * per_layer,
            )?,
            &device,
            None,
            Some(2),
            crate::backend::cuda::disk_read::dense_supply_workers(&root, &manifest, None)?.workers,
        )
        .and_then(|mut dense| {
            populate(&mut dense)?;
            for slot in &mut dense.slots {
                slot.device = device.upload.clone_htod(&vec![0xcdu8; per_layer + 64])?;
            }
            dense.prime()?;
            let mut refused = String::new();
            for layer in 0..4 {
                match dense.begin(layer, stream) {
                    Ok(()) => dense.end(layer, stream)?,
                    Err(error) => {
                        refused = format!("{error:#}");
                        break;
                    }
                }
            }
            Ok(refused)
        })
        .unwrap_or_else(|error| format!("{error:#}"));
        SUPPLY_ADMITS_LOADED.store(false, std::sync::atomic::Ordering::SeqCst);
        ensure!(
            control.contains("layer 3 holds")
                && control.contains("while its device slot is loaded"),
            "the pump without the skip did not meet the loaded-layer check: {control}"
        );
        println!("PASS dense_slots_loaded_control");
        // Nine visits at a declared count of nine are three requests of three through one
        // supply, the lifetime of a resident session.
        for (host_layers, repeats) in [(0, 3), (2, 3), (3, 3), (4, 3), (0, 9), (3, 9)] {
            let plan = crate::prefill::DensePlacement::new(
                &[per_layer; 4],
                None,
                2 * per_layer,
                host_layers * per_layer,
            )?;
            ensure!(
                plan.slots.iter().all(Option::is_some),
                "streaming gate has a resident layer"
            );
            let mut dense = DenseStreaming::new(
                &root,
                &manifest,
                plan,
                &device,
                None,
                Some(repeats),
                crate::backend::cuda::disk_read::dense_supply_workers(&root, &manifest, None)?
                    .workers,
            )?;
            if host_layers == 4 {
                ensure!(
                    dense.supply.is_none(),
                    "host-only placement allocated disk ring resources"
                );
            }
            populate(&mut dense)?;
            for slot in &mut dense.slots {
                slot.device = device.upload.clone_htod(&vec![0xcdu8; per_layer + 64])?;
            }
            dense.prime()?;
            ensure!(
                dense.pointer(0, per_layer, 2).is_err(),
                "slot overflow control was admitted"
            );
            for repeat in 0..repeats {
                for (layer, output) in outputs.iter_mut().enumerate() {
                    dense.begin(layer, stream)?;
                    let source = dense.pointer(layer, 0, per_layer)?;
                    let target = output.device_ptr(stream).0;
                    unsafe {
                        super::super::copy::dtod_raw(target, source, per_layer, stream)?;
                    }
                    #[cfg(feature = "cuda")]
                    {
                        let slot = dense.plan.slots[layer].context("streamed test slot missing")?;
                        product(&dense.slots[slot].device, &mut products[layer])?;
                    }
                    #[cfg(feature = "rocm")]
                    product(source, &mut products[layer])?;
                    dense.end(layer, stream)?;
                }
                for (layer, output) in outputs.iter().enumerate() {
                    let actual = stream.clone_dtoh(output)?;
                    ensure!(
                        actual == expected[layer],
                        "dense slot bytes differ: host_layers={host_layers} repeat={repeat} layer={layer}"
                    );
                    ensure!(
                        actual != expected[(layer + 2) % 4],
                        "wrong-slot-generation control is not discriminating"
                    );
                    let actual = stream.clone_dtoh(&products[layer])?;
                    ensure!(
                        actual == resident_products[layer],
                        "dense resident/streamed products differ: host_layers={host_layers} repeat={repeat} layer={layer}"
                    );
                    ensure!(
                        actual != resident_products[(layer + 2) % 4],
                        "wrong-generation product control is not discriminating"
                    );
                }
                device.upload.synchronize()?;
                for slot in &dense.slots {
                    let guard = device.upload.clone_dtoh(&slot.device.slice(per_layer..))?;
                    ensure!(
                        guard == [0xcd; 64],
                        "dense upload overwrote unused slot capacity"
                    );
                }
            }
            let (claims, reclaims) = dense.flush_ring_counts()?;
            let released = released_entries(&dense);
            let slot_count = dense
                .supply
                .as_ref()
                .map_or(0, |supply| supply.handles.len() as u64);
            if host_layers == 4 {
                ensure!(
                    claims == 0 && reclaims == 0,
                    "host-only placement claimed disk ring slots: claims={claims} reclaims={reclaims}"
                );
            } else {
                // A layer is read once per visit: every repeat of every disk layer, every
                // published read retired by its upload and none waiting in a slot. The pump
                // queues no read for a layer whose device slot still holds it: the upload of
                // another streamed layer into that slot queues the read it reserved.
                ensure!(
                    claims == (repeats * (4 - host_layers)) as u64
                        && reclaims == claims
                        && released == 0,
                    "disk ring claim/reclaim/release mismatch: host_layers={host_layers} repeats={repeats} claims={claims} reclaims={reclaims} released={released} slots={slot_count}"
                );
            }
            println!(
                "PASS dense_slots host_layers={host_layers} disk_layers={} layers=4 repeats={repeats} slot_bytes={per_layer} claims={claims} reclaims={reclaims} released={released} byte_mismatches=0 product_rows=1,17 product_bits=0 wrong_generation=detected bounds=detected tail_guards=preserved",
                4 - host_layers
            );
        }
        let plan = crate::prefill::DensePlacement::new(
            &[per_layer; 4],
            None,
            2 * per_layer,
            2 * per_layer,
        )?;
        let mut dense = DenseStreaming::new(
            &root,
            &manifest,
            plan,
            &device,
            None,
            None,
            crate::backend::cuda::disk_read::dense_supply_workers(&root, &manifest, None)?.workers,
        )?;
        let layer = dense
            .layers
            .iter()
            .position(|layer| layer.slot.is_some() && layer.host.is_none())
            .context("mixed dense test needs a disk layer")?;
        let supply = dense
            .supply
            .as_ref()
            .context("mixed dense test lost the supply")?;
        for _ in 0..2 {
            let mut cursor = Some(layer);
            supply.pump(&mut cursor, |_| None, |_| false, |_| true);
            let (base, slot) = supply.demand(layer)?;
            let bytes = unsafe { std::slice::from_raw_parts(base, per_layer) };
            ensure!(
                bytes == raw_expected[layer],
                "repeated disk key read different bytes"
            );
            supply.retire(layer, slot, &dense.upload)?;
        }
        ensure!(
            dense.flush_ring_counts()? == (2, 2),
            "repeated disk key did not retire both copies"
        );
        drop(dense);
        println!("PASS dense_repeated_disk_key published=2 retired=2 byte_mismatches=0");

        unsafe extern "C" fn wait_for_gate(user_data: *mut std::ffi::c_void) {
            let gate = unsafe { &*(user_data as *const std::sync::atomic::AtomicU32) };
            while gate.load(std::sync::atomic::Ordering::Acquire) == 0 {
                std::hint::spin_loop();
            }
        }
        {
            let window = (per_layer / 2).min(4 << 20);
            let data_start = manifest
                .entries
                .values()
                .next()
                .context("dense test entries")?
                .data_start;
            let ranges = (0..3usize)
                .map(|layer| {
                    vec![SupplyRange {
                        source_offset: 0,
                        shard: "model.safetensors".into(),
                        offset: data_start + (layer as u64) * (per_layer as u64),
                        len: window as u64,
                    }]
                })
                .collect::<Vec<_>>();
            let source_bytes = vec![window; 3];
            let supply = LayerSupply::spawn(
                1,
                None,
                ranges,
                source_bytes,
                window,
                &root,
                (&device.ctx, device.unified_pool()?, true),
            )?;
            let uploaded = device.upload.clone_htod(&vec![0u8; window])?;
            let gate = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
            unsafe {
                super::super::launch_host_func(
                    &device.upload,
                    wait_for_gate,
                    std::sync::Arc::as_ptr(&gate) as *mut std::ffi::c_void,
                )
                .context("hold dense upload stream")?;
            }
            let chain = |index: usize| (index < 2).then_some(index + 1);
            let mut cursor = Some(0);
            supply.pump(&mut cursor, chain, |_| false, |_| true);
            let (base, slot) = supply.demand(0)?;
            unsafe {
                super::super::copy::htod_async(
                    uploaded.device_ptr(&device.upload).0,
                    std::slice::from_raw_parts(base, window),
                    &device.upload,
                )?;
            }
            supply.retire(0, slot, &device.upload)?;
            supply.pump(&mut cursor, chain, |_| false, |_| true);
            let release = std::sync::Arc::clone(&gate);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(200));
                release.store(1, std::sync::atomic::Ordering::Release);
            });
            let (next, _) = supply.demand(1)?;
            let overwritten = unsafe { std::slice::from_raw_parts(next, window) };
            ensure!(
                overwritten == &raw_expected[1][..window],
                "reused supply slot did not hold the next layer"
            );
            drop(supply);
            device.upload.synchronize()?;
            let actual = stream.clone_dtoh(&uploaded)?;
            ensure!(
                actual == raw_expected[0][..window].to_vec(),
                "retired supply slot was rewritten before its upload completed"
            );
        }
        println!(
            "PASS dense_reclaim_control held_upload_preserved=true slot_reuse_after_event=true"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
#[ignore = "requires GPU"]
fn dense_streaming_staging_dequant_cast_and_preloaded_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let stream = &device.stream;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let root = std::env::temp_dir().join(format!("ff-dense-stage-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let result = (|| -> Result<()> {
        let entry = |shape: Vec<usize>,
                     bytes: usize,
                     dtype: Dtype,
                     quant: Option<GgmlType>,
                     swap_halves: bool,
                     layer: u32,
                     role: &str| TensorEntry {
            dtype,
            bytes,
            shape,
            shard: "model.safetensors".into(),
            load: true,
            data_start: 0,
            data_offsets: [0, bytes as u64],
            scope: crate::checkpoint::TensorScope::Text,
            layer: Some(layer),
            role: role.into(),
            scale_name: None,
            quant,
            swap_halves,
        };

        // 1) with_f32_cast + passthrough BF16 + shift_source_offset negative control + nonfinite reject
        let elems = 32usize;
        let mut cast_entries = BTreeMap::new();
        let mut order = Vec::new();
        for l in 0..3u32 {
            let cast_name = format!("model.layers.{l}.cast.weight");
            let pass_name = format!("model.layers.{l}.pass.weight");
            cast_entries.insert(
                cast_name.clone(),
                entry(
                    vec![4, 8],
                    elems * 4,
                    Dtype::F32,
                    None,
                    false,
                    l,
                    "cast.weight",
                ),
            );
            cast_entries.insert(
                pass_name.clone(),
                entry(
                    vec![4, 8],
                    elems * 2,
                    Dtype::BF16,
                    None,
                    false,
                    l,
                    "pass.weight",
                ),
            );
            order.push(vec![cast_name, pass_name]);
        }
        let cast_manifest = TensorManifest {
            entries: cast_entries,
            resident_bytes: 0,
        };
        let per_layer_slot = elems * 2 + elems * 2;
        let per_layer_host = elems * 4 + elems * 2;
        let cast_plan = crate::prefill::DensePlacement::with_allocations(
            &[per_layer_slot; 3],
            &[per_layer_slot; 3],
            Some(&[per_layer_host; 3]),
            2 * per_layer_slot,
            3 * per_layer_host,
            0,
            2,
        )?;
        ensure!(
            cast_plan.slots == [Some(0), Some(1), Some(0)] && cast_plan.disk_bytes == 0,
            "expected 3 host layers sharing 2 slots: {cast_plan:?}"
        );
        let mut cast_dense = DenseStreaming::with_f32_cast(
            &root,
            &cast_manifest,
            cast_plan.clone(),
            &device,
            &order,
            |name| name.ends_with(".cast.weight"),
            (None, 1),
        )?;
        let mut f32_inputs = Vec::new();
        let mut bf16_inputs = Vec::new();
        for l in 0..3usize {
            let host = cast_dense
                .host_layer(l)?
                .context("missing cast host layer")?;
            let floats: Vec<f32> = (0..elems)
                .map(|i| {
                    let raw = if i % 7 == 0 && l == 0 {
                        0x3f80_8000u32
                    } else {
                        let v = ((i as f32 - 15.5) * 0.125) + (l as f32) * 1.375;
                        v.to_bits()
                    };
                    f32::from_bits(raw)
                })
                .collect();
            for (i, &val) in floats.iter().enumerate() {
                host[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
            let pass: Vec<u16> = (0..elems)
                .map(|i| 0x3c00u16 + ((i * 11 + l * 43) % 199) as u16)
                .collect();
            let base = elems * 4;
            for (i, &w) in pass.iter().enumerate() {
                host[base + i * 2..base + (i + 1) * 2].copy_from_slice(&w.to_le_bytes());
            }
            f32_inputs.push(floats);
            bf16_inputs.push(pass);
        }
        for l in 0..3usize {
            cast_dense.begin(l, stream)?;
            let cast_ptr = cast_dense.pointer(l, 0, elems * 2)?;
            let pass_ptr = cast_dense.pointer(l, elems * 2, elems * 2)?;
            let mut got_cast = vec![0u16; elems];
            let mut got_pass = vec![0u16; elems];
            unsafe {
                super::super::copy::dtoh_async(&mut got_cast, cast_ptr, stream)?;
                super::super::copy::dtoh_async(&mut got_pass, pass_ptr, stream)?;
            }
            stream.synchronize()?;
            cast_dense.end(l, stream)?;
            let exp_cast: Vec<u16> = f32_inputs[l]
                .iter()
                .map(|&v| bf16::from_f32(v).to_bits())
                .collect();
            ensure!(
                got_cast == exp_cast,
                "F32->BF16 streamed cast bits differ on layer {l}"
            );
            ensure!(
                got_pass == bf16_inputs[l],
                "BF16 passthrough bits differ on layer {l}"
            );
        }
        // Negative control: shift layer 0 cast offset by 4 bytes while slot 0 holds layer 1.
        cast_dense.shift_source_offset(0, "model.layers.0.cast.weight", 4)?;
        cast_dense.begin(0, stream)?;
        let mut shifted_cast = vec![0u16; elems];
        unsafe {
            super::super::copy::dtoh_async(
                &mut shifted_cast,
                cast_dense.pointer(0, 0, elems * 2)?,
                stream,
            )?;
        }
        stream.synchronize()?;
        cast_dense.end(0, stream)?;
        let exp_cast0: Vec<u16> = f32_inputs[0]
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect();
        ensure!(
            shifted_cast != exp_cast0 && shifted_cast[0] == exp_cast0[1],
            "shift_source_offset negative control did not shift layer 0 cast output"
        );
        // Non-finite F32 rejection in unchecked host_layer.
        let mut nan_dense = DenseStreaming::with_f32_cast(
            &root,
            &cast_manifest,
            cast_plan,
            &device,
            &order,
            |name| name.ends_with(".cast.weight"),
            (None, 1),
        )?;
        nan_dense.host_layer(0)?.context("nan host")?[0..4]
            .copy_from_slice(&f32::NAN.to_le_bytes());
        ensure!(
            nan_dense.begin(0, stream).is_err(),
            "non-finite F32 cast input must be rejected"
        );

        // 2) Q4_0 / Q4_0 swap_halves / F16 dequant via DenseStreaming + Q4_0->F32 via QuantKernels
        let mut q_entries = BTreeMap::new();
        let q4_name = "model.layers.0.q4.weight".to_owned();
        let swap_name = "model.layers.0.swap.weight".to_owned();
        let f16_name = "model.layers.0.f16.weight".to_owned();
        let q4_shape = vec![2usize, 64];
        let swap_shape = vec![4usize, 32];
        let f16_shape = vec![2usize, 16];
        q_entries.insert(
            f16_name.clone(),
            entry(
                f16_shape.clone(),
                64,
                Dtype::BF16,
                Some(GgmlType::F16),
                false,
                0,
                "f16.weight",
            ),
        );
        q_entries.insert(
            q4_name.clone(),
            entry(
                q4_shape.clone(),
                72,
                Dtype::BF16,
                Some(GgmlType::Q4_0),
                false,
                0,
                "q4.weight",
            ),
        );
        q_entries.insert(
            swap_name.clone(),
            entry(
                swap_shape.clone(),
                72,
                Dtype::BF16,
                Some(GgmlType::Q4_0),
                true,
                0,
                "swap.weight",
            ),
        );
        for l in 1..3u32 {
            let extra = format!("model.layers.{l}.q4.weight");
            q_entries.insert(
                extra.clone(),
                entry(
                    q4_shape.clone(),
                    72,
                    Dtype::BF16,
                    Some(GgmlType::Q4_0),
                    false,
                    l,
                    "q4.weight",
                ),
            );
        }
        let q_manifest = TensorManifest {
            entries: q_entries,
            resident_bytes: 0,
        };
        let q_order = [
            vec![q4_name.clone(), swap_name.clone(), f16_name.clone()],
            vec!["model.layers.1.q4.weight".to_owned()],
            vec!["model.layers.2.q4.weight".to_owned()],
        ];
        let q_slot_bytes = 2 * (128 + 128 + 32);
        let q_host_bytes = 72 + 72 + 64;
        let q_plan = crate::prefill::DensePlacement::with_allocations(
            &[q_slot_bytes; 3],
            &[q_slot_bytes; 3],
            Some(&[q_host_bytes, 72, 72]),
            2 * q_slot_bytes,
            q_host_bytes + 144,
            0,
            2,
        )?;
        ensure!(
            q_plan.slots == [Some(0), Some(1), Some(0)] && q_plan.disk_bytes == 0,
            "expected quant test 3 host layers across 2 streaming slots: {q_plan:?}"
        );
        let mut q_dense =
            DenseStreaming::new(&root, &q_manifest, q_plan, &device, Some(&q_order), None, 1)?;
        let make_q4_blocks = |blocks: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
            let scales = [0x3c00u16, 0x3800, 0xbc00, 0x4000];
            let mut raw = vec![0u8; blocks * 18];
            let mut f32_ref = vec![0.0f32; blocks * 32];
            for b in 0..blocks {
                let sb = scales[(b + seed) % scales.len()];
                let d = half::f16::from_bits(sb).to_f32();
                raw[b * 18..b * 18 + 2].copy_from_slice(&sb.to_le_bytes());
                for j in 0..16 {
                    let lo = ((j * 3 + b + seed) % 16) as u8;
                    let hi = ((j * 5 + b * 2 + seed) % 16) as u8;
                    raw[b * 18 + 2 + j] = lo | (hi << 4);
                    f32_ref[b * 32 + j] = f32::from(i16::from(lo) - 8) * d;
                    f32_ref[b * 32 + 16 + j] = f32::from(i16::from(hi) - 8) * d;
                }
            }
            (raw, f32_ref)
        };
        let (q4_raw, q4_f32) = make_q4_blocks(4, 1);
        let (swap_raw, swap_f32) = make_q4_blocks(4, 3);
        let f16_bits: Vec<u16> = (0..32)
            .map(|i| half::f16::from_f32(((i as f32) - 12.0) * 0.25).to_bits())
            .collect();
        {
            let host = q_dense.host_layer(0)?.context("missing quant host layer")?;
            host[..72].copy_from_slice(&q4_raw);
            host[72..144].copy_from_slice(&swap_raw);
            for (i, &bits) in f16_bits.iter().enumerate() {
                host[144 + i * 2..144 + (i + 1) * 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        q_dense.begin(0, stream)?;
        let mut got_q4 = vec![0u16; 128];
        let mut got_swap = vec![0u16; 128];
        let mut got_f16 = vec![0u16; 32];
        unsafe {
            super::super::copy::dtoh_async(&mut got_q4, q_dense.pointer(0, 0, 256)?, stream)?;
            super::super::copy::dtoh_async(&mut got_swap, q_dense.pointer(0, 256, 256)?, stream)?;
            super::super::copy::dtoh_async(&mut got_f16, q_dense.pointer(0, 512, 64)?, stream)?;
        }
        stream.synchronize()?;
        q_dense.end(0, stream)?;
        let word = |v| {
            if device.info.arch.fp16_stored_half() {
                half::f16::from_f32(v).to_bits()
            } else {
                bf16::from_f32(v).to_bits()
            }
        };
        let exp_q4: Vec<u16> = q4_f32.iter().copied().map(word).collect();
        ensure!(got_q4 == exp_q4, "Q4_0 -> BF16 dequant bits differ");
        let mut exp_swap = vec![0u16; 128];
        for row in 0..4usize {
            let dst_row = if row < 2 { row + 2 } else { row - 2 };
            for c in 0..32usize {
                exp_swap[dst_row * 32 + c] = word(swap_f32[row * 32 + c]);
            }
        }
        ensure!(got_swap == exp_swap, "Q4_0 swap_halves dequant bits differ");
        let exp_f16: Vec<u16> = f16_bits
            .iter()
            .map(|&b| word(half::f16::from_bits(b).to_f32()))
            .collect();
        ensure!(got_f16 == exp_f16, "F16 -> BF16 dequant bits differ");

        // Also verify QuantKernels F32 dequant path.
        let quant = QuantKernels::new(&device.ctx)?;
        let dev_src = stream.clone_htod(&q4_raw)?;
        let dev_dst = stream.alloc_zeros::<f32>(128)?;
        quant.dequant(
            stream,
            "q4_f32",
            &entry(
                q4_shape,
                72,
                Dtype::F32,
                Some(GgmlType::Q4_0),
                false,
                0,
                "q4.weight",
            ),
            DequantCopy {
                source: dev_src.device_ptr(stream).0,
                destination: dev_dst.device_ptr(stream).0,
                elements: 128,
                dtype: Dtype::F32,
            },
        )?;
        let got_f32 = stream.clone_dtoh(&dev_dst)?;
        ensure!(
            got_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                == q4_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Q4_0 -> F32 dequant bits differ"
        );

        // 3) DenseStreaming::new_preloaded
        let pre_bytes = 64usize;
        let pre_plan = crate::prefill::DensePlacement::with_allocations(
            &[pre_bytes; 3],
            &[pre_bytes; 3],
            None,
            2 * pre_bytes,
            3 * pre_bytes,
            0,
            2,
        )?;
        let mut pre = DenseStreaming::new_preloaded(&root, pre_plan, &device, &[pre_bytes; 3])?;
        let p0: Vec<u8> = (0..pre_bytes)
            .map(|i| (i as u8).wrapping_mul(3).wrapping_add(1))
            .collect();
        let p1: Vec<u8> = (0..pre_bytes)
            .map(|i| (i as u8).wrapping_mul(7).wrapping_add(5))
            .collect();
        let p2: Vec<u8> = (0..pre_bytes)
            .map(|i| (i as u8).wrapping_mul(11).wrapping_add(9))
            .collect();
        pre.host_layer(0)?
            .context("pre host 0")?
            .copy_from_slice(&p0);
        pre.host_layer(1)?
            .context("pre host 1")?
            .copy_from_slice(&p1);
        pre.host_layer(2)?
            .context("pre host 2")?
            .copy_from_slice(&p2);
        for (layer, expected) in [(0usize, &p0), (1, &p1), (2, &p2), (0, &p0)] {
            pre.begin(layer, stream)?;
            let mut got = vec![0u8; pre_bytes];
            unsafe {
                super::super::copy::dtoh_async(
                    &mut got,
                    pre.pointer(layer, 0, pre_bytes)?,
                    stream,
                )?;
            }
            stream.synchronize()?;
            pre.end(layer, stream)?;
            ensure!(got == *expected, "new_preloaded layer {layer} bytes differ");
        }
        println!(
            "PASS dense_streaming_staging_dequant_cast_and_preloaded f32_cast=exact q4_bf16=exact q4_swap=exact q4_f32=exact f16_bf16=exact preloaded=exact shift_control=detected nan_control=rejected"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[cfg(feature = "cuda")]
fn expert_storage_case(geometry: crate::experts::catalogue::ExpertGeometry) -> Result<()> {
    use crate::experts::plan::Capacity;
    use cudarc::driver::result;
    let expert_layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &geometry,
    )?;
    let slot_bytes = expert_layout.slot_bytes();
    let mut counts = vec![1; geometry.layers as usize];
    counts[0] += 1;
    let capacity = Capacity {
        layout: expert_layout,
        span_rows: 8,
        wave_rows: 2,
        device_expert_bytes: u64::from(geometry.layers + 1) * slot_bytes,
        peer_expert_bytes: 0,
        gpu0_layers: geometry.layers,
        host_expert_bytes: 3 * slot_bytes,
        slots_per_layer: counts.clone(),
        host_blocks: 2,
        spare_blocks: 1,
        disk_bytes: 0,
        worker_count: 1,
        disk_workers: 0,
        prefill_staging_slots: 2,
        pinned: true,
    };
    let device = crate::backend::cuda::Device::new(0)?;
    let mut storage =
        ExpertStorage::new(&device.stream, &device.upload, None, geometry, &capacity)?;
    let host = storage.host().context("host expert arena missing")?.clone();
    let elements = slot_bytes as usize / size_of::<bf16>();
    let pattern = |i: usize, block: u32| {
        bf16::from_bits(0x3c00 | ((i * 17 + block as usize * 59) % 251) as u16)
    };
    for block in 0..host.blocks() {
        let mut claim = host.claim(block)?;
        for (index, value) in claim.slice()?.iter_mut().enumerate() {
            *value = pattern(index, block);
        }
    }
    storage.register_host()?;
    let (registered, registered_bytes) = host.host_span();
    assert_eq!(registered_bytes, 3 * slot_bytes as usize);
    let mut flags = u32::MAX;
    unsafe { sys::cuMemHostGetFlags(&mut flags, registered as *mut std::ffi::c_void).result() }
        .context("read expert host registration flags")?;
    let unified_addressing = device
        .ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING)?
        != 0;
    let host_page_tables = device.ctx.attribute(
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
    )? != 0;
    // A registration's flags word on a device with CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
    // set carries CU_MEMHOSTREGISTER_READ_ONLY beside the requested flags (GB10: 10 for flags 0).
    let allowed_host_flags = match (unified_addressing, host_page_tables) {
        (true, true) => sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTREGISTER_READ_ONLY,
        (true, false) => sys::CU_MEMHOSTALLOC_DEVICEMAP,
        (false, _) => 0,
    };
    ensure!(
        flags & !allowed_host_flags == 0,
        "expert host registration flags={flags} allowed={allowed_host_flags} unified_addressing={unified_addressing} host_page_tables={host_page_tables} portable_bit={} writecombined_bit={}",
        flags & sys::CU_MEMHOSTALLOC_PORTABLE,
        flags & sys::CU_MEMHOSTALLOC_WRITECOMBINED
    );
    // The flags word tells a registered range from one that was never registered; no production path reads it.
    let unregistered = vec![0u8; 1 << 20];
    let mut unregistered_flags = 0;
    let unregistered_read = unsafe {
        sys::cuMemHostGetFlags(
            &mut unregistered_flags,
            unregistered.as_ptr() as *mut std::ffi::c_void,
        )
    };
    ensure!(
        unregistered_read == sys::CUresult::CUDA_ERROR_INVALID_VALUE,
        "expert host registration control: the flags of a range that was never registered read as {unregistered_read:?}, expected CUDA_ERROR_INVALID_VALUE"
    );
    println!(
        "PASS expert_storage_registration flags={flags} allowed={allowed_host_flags} unified_addressing={unified_addressing} host_page_tables={host_page_tables} unregistered=CUDA_ERROR_INVALID_VALUE portable=false writecombined=false"
    );
    let upload = &device.upload;
    let stream = &device.stream;
    let (first, first_down) = storage.slot(0, 0)?;
    assert_eq!(first_down - first, capacity.layout.down_offset());
    let lease = host.lease(&[0])?;
    // SAFETY: the registered block is leased through completion and the destination owns a full slot.
    unsafe { result::memcpy_htod_async(first, lease.read(0)?, upload.cu_stream())? };
    let ready = upload.record_event(None)?;
    assert!(host.claim(0).is_err());
    stream.wait(&ready)?;
    let first_range = storage.layout().resident_slot(0, 0)?;
    let observed = stream.clone_dtoh(
        &storage
            .device
            .slice(first_range.start / 2..first_range.end / 2),
    )?;
    assert!(
        observed
            .iter()
            .enumerate()
            .all(|(i, &value)| value == pattern(i, 0))
    );
    ready.synchronize()?;
    drop(lease);
    let claim = host.claim(2)?;
    // SAFETY: this exact registered destination block is writer-claimed through the copy event.
    unsafe {
        sys::cuMemcpyDtoHAsync_v2(
            claim.pointer()? as *mut std::ffi::c_void,
            first,
            slot_bytes as usize,
            upload.cu_stream(),
        )
        .result()?
    };
    let written = upload.record_event(None)?;
    assert!(host.lease(&[2]).is_err());
    written.synchronize()?;
    drop(claim);
    let lease = host.lease(&[2])?;
    assert!(
        lease
            .read(2)?
            .iter()
            .enumerate()
            .all(|(i, &value)| value == pattern(i, 0))
    );
    drop(lease);
    let staged = storage.staging(1)?;
    let lease = host.lease(&[1])?;
    // SAFETY: the source lease and both full-slot destination ranges remain live through completion.
    unsafe {
        result::memcpy_htod_async(staged.0, lease.read(1)?, upload.cu_stream())?;
        result::memcpy_htod_async(storage.slot(0, 1)?.0, lease.read(1)?, upload.cu_stream())?;
    }
    let ready = upload.record_event(None)?;
    stream.wait(&ready)?;
    let mut ledger = crate::experts::plan::TierLedger::new(
        SlotLayout::new(geometry, &capacity)?,
        0,
        &(0..geometry.layers)
            .map(|layer| if layer == 0 { vec![0, 1] } else { vec![0] })
            .collect::<Vec<_>>(),
    )?;
    assert_eq!(ledger.borrow_tail(1, 0)?.experts, vec![(0, 1)]);
    let (borrowed, borrowed_bytes) = storage.borrowed_tail(1)?;
    assert_eq!(borrowed, storage.slot(0, 1)?.0);
    assert_eq!(borrowed_bytes, slot_bytes as usize);
    // SAFETY: the ledger evicted the tail, the stream waits for its last writer, and the storage is live.
    unsafe { result::memset_d8_async(borrowed, 0x5a, borrowed_bytes, stream.cu_stream())? };
    let staged_range = storage.layout().staging_slot(1)?;
    let staged_values = stream.clone_dtoh(
        &storage
            .device
            .slice(staged_range.start / 2..staged_range.end / 2),
    )?;
    assert!(
        staged_values
            .iter()
            .enumerate()
            .all(|(i, &value)| value == pattern(i, 1))
    );
    let first_values = stream.clone_dtoh(
        &storage
            .device
            .slice(first_range.start / 2..first_range.end / 2),
    )?;
    assert_eq!(first_values, observed);
    let tail = storage.layout().borrowed_tail(1)?;
    let tail_values = stream.clone_dtoh(&storage.device.slice(tail.start / 2..tail.end / 2))?;
    assert!(tail_values.iter().all(|value| value.to_bits() == 0x5a5a));
    ready.synchronize()?;
    drop(lease);
    storage.finish()?;
    storage.register_host()?;
    storage.finish()?;
    let lease = host.lease(&[0])?;
    let mut ring = unsafe { device.ctx.alloc_pinned::<bf16>(elements)? };
    ring.as_mut_slice()?.copy_from_slice(lease.read(0)?);
    drop(lease);
    let mut destination = storage
        .device
        .slice_mut(first_range.start / 2..first_range.end / 2);
    upload.memcpy_htod(&ring, &mut destination)?;
    stream.wait(&upload.record_event(None)?)?;
    let pageable_values = stream.clone_dtoh(&destination)?;
    assert_eq!(pageable_values, observed);
    storage.finish()?;
    device.ctx.check_err()?;
    println!(
        "PASS expert_storage_case layers={} hidden={} intermediate={} native_slot_bytes={slot_bytes} pinned=true pageable_staging=true tail_staging_disjoint=true leases=true re_register=true",
        geometry.layers, geometry.hidden, geometry.intermediate
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn expert_storage_smoke_gpu() -> Result<()> {
    expert_storage_case(crate::experts::catalogue::ExpertGeometry {
        first_layer: 0,
        layers: 3,
        experts: 8,
        hidden: 128,
        intermediate: 64,
        top_k: 2,
    })
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn expert_storage_native_gpu() -> Result<()> {
    let path =
        std::env::var_os("FF_MODEL").context("FF_MODEL is required for native expert geometry")?;
    let spec = crate::model_spec::ModelSpec::read(std::path::Path::new(&path))?;
    expert_storage_case(crate::experts::catalogue::ExpertGeometry::from_model(
        &spec,
    )?)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn native_f32_upload_gpu() -> Result<()> {
    use std::io::Write;
    let root = std::env::temp_dir().join(format!("ff-f32-upload-{}", std::process::id()));
    let result = (|| {
        std::fs::create_dir_all(&root)?;
        let mut header = serde_json::to_vec(&serde_json::json!({
            "scale": {"dtype":"F32", "shape":[2,2], "data_offsets":[0,16]}
        }))?;
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let data: Vec<u8> = [1.0f32, -2.0, 0.5, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut file = std::fs::File::create(root.join("model.safetensors"))?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        file.write_all(&data)?;
        drop(file);
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "metadata":{"total_size":16},
                "weight_map":{"scale":"model.safetensors"}
            }))?,
        )?;
        let data_start = 8 + header.len() as u64;
        let entry = TensorEntry {
            dtype: Dtype::F32,
            shape: vec![2, 2],
            shard: "model.safetensors".into(),
            bytes: 16,
            load: true,
            data_start,
            data_offsets: [0, 16],
            scope: crate::checkpoint::TensorScope::Text,
            layer: None,
            role: "scale".into(),
            scale_name: None,
            quant: None,
            swap_halves: false,
        };
        let manifest = TensorManifest {
            entries: [("scale".to_owned(), entry)].into(),
            resident_bytes: 16,
        };
        let mapped = MappedCheckpoint::open(&root)?;
        let device = crate::backend::cuda::Device::new(0)?;
        let (uploaded, _) =
            checkpoint_mapped(&mapped, &device, Some(&manifest), false, |loader| {
                let StoredTensor::Bytes(uploaded) =
                    StoredTensor::load(loader, "scale", &manifest.entries["scale"], false)?
                else {
                    anyhow::bail!("native F32 upload used typed storage");
                };
                ensure!(loader.bytes == 16, "F32 upload accounting mismatch");
                Ok(uploaded)
            })?;
        let observed = device.upload.clone_dtoh(&uploaded)?;
        ensure!(
            observed.as_slice() == data,
            "F32 native upload changed the published bytes"
        );
        println!("PASS native_f32_upload shape=[2,2] bytes=16");
        for role in [glm5_next::GLM_HC_ATTN_FN, glm5_next::GLM_HC_FFN_FN] {
            let model = crate::model_spec::ModelSpec::glm5_next(
                &serde_json::from_str(include_str!("../../../tests/data/glm53-flash-config.json"))?,
                &serde_json::Value::Null,
            )?;
            let mult = model
                .glm5_next
                .as_ref()
                .context("mHC spec missing")?
                .hc_mult as usize;
            let shape = vec![mult * (mult + 2), mult * model.hidden as usize];
            let data: Vec<u8> = (0..shape.iter().product::<usize>())
                .flat_map(|i| {
                    bf16::from_f32(((i * 37 + 11) % 251) as f32 / 64.0 - 2.0)
                        .to_bits()
                        .to_le_bytes()
                })
                .collect();
            let name = format!("model.language_model.layers.0.{role}");
            let mut header = serde_json::to_vec(&serde_json::json!({
                &name: {"dtype":"BF16", "shape":shape, "data_offsets":[0,data.len()]}
            }))?;
            while !header.len().is_multiple_of(8) {
                header.push(b' ');
            }
            let mut file = std::fs::File::create(root.join("model.safetensors"))?;
            file.write_all(&(header.len() as u64).to_le_bytes())?;
            file.write_all(&header)?;
            file.write_all(&data)?;
            drop(file);
            std::fs::write(
                root.join("model.safetensors.index.json"),
                serde_json::to_vec(&serde_json::json!({
                    "metadata":{"total_size":data.len()}, "weight_map":{&name:"model.safetensors"}
                }))?,
            )?;
            let entry = TensorEntry {
                dtype: Dtype::BF16,
                shape: shape.clone(),
                shard: "model.safetensors".into(),
                bytes: data.len(),
                load: true,
                data_start: 8 + header.len() as u64,
                data_offsets: [0, data.len() as u64],
                scope: crate::checkpoint::TensorScope::Text,
                layer: Some(0),
                role: role.into(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            };
            let manifest = TensorManifest {
                entries: [(name.clone(), entry)].into(),
                resident_bytes: data.len(),
            };
            let mapped = MappedCheckpoint::open(&root)?;
            let (uploaded, _) =
                checkpoint_mapped(&mapped, &device, Some(&manifest), false, |loader| {
                    let value = StoredTensor::load(loader, &name, &manifest.entries[&name], false)?;
                    let StoredTensor::Bytes(uploaded) = value else {
                        anyhow::bail!("mHC BF16 upload used typed storage: {role}");
                    };
                    ensure!(
                        loader.bytes == data.len(),
                        "mHC upload byte accounting mismatch"
                    );
                    Ok(uploaded)
                })?;
            ensure!(
                device.upload.clone_dtoh(&uploaded)? == data,
                "mHC native bytes changed: {role}"
            );
            println!(
                "PASS native_mhc_upload role={role} dtype=BF16 shape={shape:?} bytes={} bit_changes=0",
                data.len()
            );
        }
        Ok(())
    })();
    let cleanup = std::fs::remove_dir_all(&root);
    result?;
    cleanup?;
    Ok(())
}

#[test]
fn expert_upload_partition_preserves_other_three_dimensional_weights() {
    let entries = [
        ("mlp.experts.gate_up_proj", vec![2, 4, 4], true, Dtype::BF16),
        ("mlp.experts.down_proj", vec![2, 4, 2], true, Dtype::BF16),
        (
            "mlp.experts.2.gate_proj.weight",
            vec![4, 4],
            true,
            Dtype::F8_E4M3,
        ),
        (
            "mlp.experts.2.gate_proj.weight_scale",
            vec![4, 1],
            true,
            Dtype::BF16,
        ),
        (
            "linear_attn.conv1d.weight",
            vec![4, 1, 4],
            true,
            Dtype::BF16,
        ),
        (glm5_next::GLM_MLP_GATE, vec![2, 4], true, Dtype::BF16),
        ("vision.projection.weight", vec![4, 4], false, Dtype::BF16),
    ]
    .map(|(role, shape, load, dtype)| TensorEntry {
        dtype,
        bytes: shape.iter().product::<usize>() * dtype.bitsize() / 8,
        shape,
        shard: "native.safetensors".into(),
        load,
        data_start: 0,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: Some(0),
        role: role.into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    });
    let uploaded = entries
        .iter()
        .filter(|entry| upload_entry(entry))
        .collect::<Vec<_>>();
    assert_eq!(uploaded.iter().map(|entry| entry.bytes).sum::<usize>(), 48);
    assert_eq!(
        uploaded
            .iter()
            .map(|entry| entry.role.as_str())
            .collect::<Vec<_>>(),
        ["linear_attn.conv1d.weight", glm5_next::GLM_MLP_GATE]
    );
    assert_eq!(
        entries
            .iter()
            .filter(|entry| entry.load && !upload_entry(entry))
            .map(|entry| entry.bytes)
            .sum::<usize>(),
        120
    );
}
#[test]
fn checkpoint_bytes_preserve_bf16_bits() {
    let bits = [0u16, 0x8000, 0x0001, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc1];
    let mut bytes: Vec<_> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes.push(0xab);
    let mut values = vec![bf16::ZERO; bits.len()];
    decode_bf16(&bytes, &mut values);
    assert_eq!(values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), bits);
}

#[test]
fn quantized_device_slot_and_source_finite_checks() {
    let entry = |shape: Vec<usize>, bytes: usize, quant: Option<GgmlType>| TensorEntry {
        dtype: Dtype::BF16,
        bytes,
        shape,
        shard: "model.gguf".into(),
        load: true,
        data_start: 0,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: Some(0),
        role: glm5_next::GLM_MLP_GATE_PROJ.into(),
        scale_name: None,
        quant,
        swap_halves: false,
    };
    let shape = vec![64usize, 32];
    let elements = 64 * 32;
    for quant in [Some(GgmlType::Q4_0), Some(GgmlType::F16)] {
        let bytes = if quant == Some(GgmlType::F16) {
            2 * elements
        } else {
            18 * elements / 32
        };
        let slot = device_slot_bytes("t", &entry(shape.clone(), bytes, quant)).unwrap();
        assert_eq!(slot, 2 * elements, "{quant:?} slot");
    }
    for quant in [None, Some(GgmlType::F32), Some(GgmlType::Bf16)] {
        let slot = device_slot_bytes("t", &entry(shape.clone(), 4 * elements, quant)).unwrap();
        assert_eq!(slot, 4 * elements, "{quant:?} slot");
    }
    for quant in [
        Some(GgmlType::Other(8)),
        Some(GgmlType::Other(12)),
        Some(GgmlType::Other(9)),
    ] {
        assert!(
            device_slot_bytes("t", &entry(shape.clone(), 18 * elements / 32, quant)).is_err(),
            "{quant:?} has no device path"
        );
    }
    let mut native = entry(vec![2], 8, None);
    native.dtype = safetensors::Dtype::F32;
    let finite: Vec<_> = [0.15625001f32, -1.0000001]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert!(quant_source_finite("f32", &native, &finite, false).is_ok());
    let invalid: Vec<_> = [1.0f32, f32::NAN]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert!(quant_source_finite("f32", &native, &invalid, false).is_err());
    assert!(quant_source_finite("f32", &native, &finite[..7], false).is_err());
    let nan = 0x7e00u16.to_le_bytes();
    let mut f16 = vec![0u8; 8];
    f16[2..4].copy_from_slice(&nan);
    assert!(
        quant_source_finite("t", &entry(vec![], 8, Some(GgmlType::F16)), &f16, false).is_err(),
        "NaN F16 value accepted"
    );
    let mut q4 = vec![0u8; 18 * 2];
    q4[18..20].copy_from_slice(&nan);
    assert!(
        quant_source_finite(
            "t",
            &entry(vec![], 18 * 2, Some(GgmlType::Q4_0)),
            &q4,
            false
        )
        .is_err(),
        "NaN Q4_0 scale accepted"
    );
    let tensor = entry(vec![2, 32], q4.len(), Some(GgmlType::Q4_0));
    for bits in [0x7c00u16, 0xfc00, 0x7e01, 0xfe01] {
        f16.fill(0);
        f16[..2].copy_from_slice(&bits.to_le_bytes());
        assert!(
            quant_source_finite("half", &entry(vec![4], 8, Some(GgmlType::F16)), &f16, true)
                .is_err()
        );
        q4[18..20].copy_from_slice(&bits.to_le_bytes());
        assert!(
            quant_source_finite("bad.scale", &tensor, &q4, true)
                .unwrap_err()
                .to_string()
                .contains("block 1")
        );
    }
    q4[18..20].copy_from_slice(&half::f16::from_f32(8192.0).to_le_bytes());
    q4[20..].fill(0xf8);
    assert!(quant_source_finite("large.safe", &tensor, &q4, true).is_ok());
    for (byte, lane) in [(0xf0, 0), (0x08, 16)] {
        q4[20] = byte;
        let error = quant_source_finite("large.weight", &tensor, &q4, true)
            .unwrap_err()
            .to_string();
        assert!(error.contains(&format!("large.weight: Q4_0 block 1 lane {lane}")));
        assert!(quant_source_finite("modern", &tensor, &q4, false).is_ok());
        let mut wide = tensor.clone();
        wide.dtype = Dtype::F32;
        assert!(quant_source_finite("wide", &wide, &q4, true).is_ok());
        assert_eq!(device_slot_bytes("wide", &wide).unwrap(), 4 * 64);
    }
    q4[18..20].copy_from_slice(&0x3c00u16.to_le_bytes());
    assert!(
        quant_source_finite(
            "t",
            &entry(vec![], 18 * 2, Some(GgmlType::Q4_0)),
            &q4,
            false
        )
        .is_ok(),
        "finite Q4_0 scale rejected"
    );
    assert!(
        quant_source_finite("t", &entry(vec![], 8, None), &f16, false).is_ok(),
        "unquantized source checked"
    );
}

#[test]
fn upload_hash_worker_hashes_exact_tensor_bytes() {
    let worker = UploadHashWorker::new();
    worker.begin("tensor.a").unwrap();
    worker.bytes(b"abc").unwrap();
    worker.begin("tensor.b").unwrap();
    worker.bytes(b"de").unwrap();
    let (count, digest) = worker.finish().unwrap();
    let mut expected = Sha256::new();
    expected.update(b"tensor.a");
    expected.update([0]);
    expected.update(b"abc");
    expected.update([0]);
    expected.update(b"tensor.b");
    expected.update([0]);
    expected.update(b"de");
    expected.update([0]);
    assert_eq!(count, 5);
    assert_eq!(digest, format!("{:x}", expected.finalize()));
}

#[cfg(feature = "cuda")]
thread_local! {
    pub(super) static DENY_DENSE_DIRECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and a resident BF16 dense model"]
fn dense_resident_fit_needs_no_direct_shard_gpu() -> Result<()> {
    use crate::prefill::DensePlacement;
    let directory = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL")?);
    let runtime = std::env::temp_dir();
    let paths = (directory.as_path(), runtime.as_path());
    let spec = crate::model_spec::ModelSpec::read(&directory)?;
    let device = Device::new(0)?;
    let mapped = MappedCheckpoint::open(&directory)?;
    let manifest = mapped.manifest(&spec, crate::checkpoint::LoadPolicy::TextOnly)?;
    let expected_bytes = manifest.resident_bytes;
    let reference = WeightCatalog::load_for_prefix_cache(&directory, &spec, &device)?;
    let expected_hash = reference
        .upload_content_sha256
        .clone()
        .context("resident reference digest")?;
    assert_eq!(reference.upload_hashed_bytes, Some(expected_bytes));
    drop(reference);
    DENY_DENSE_DIRECT.set(true);
    let result = (|| -> Result<()> {
        let fit = WeightCatalog::load_dense(paths, &spec, &device, 0, 0, true, 0)?;
        assert!(fit.dense.is_none());
        assert_eq!(
            (fit.bytes, fit.upload_hashed_bytes),
            (expected_bytes, Some(expected_bytes))
        );
        assert_eq!(
            fit.upload_content_sha256.as_deref(),
            Some(expected_hash.as_str())
        );
        let norm = device.stream.clone_dtoh(fit.bf16("model.norm.weight")?)?;
        let bytes: Vec<u8> = norm.iter().flat_map(|value| value.to_le_bytes()).collect();
        assert_eq!(bytes, mapped.tensor("model.norm.weight")?.data());
        drop(fit);
        let (free, total) = device.ctx.mem_get_info()?;
        let fixed = WeightCatalog::dense_fixed_bytes(&manifest)?;
        let available = DensePlacement::device_budget(free, total, fixed, 0, 0)?;
        let projection: usize = manifest
            .entries
            .values()
            .filter(|e| e.layer.is_some() && e.is_linear_projection())
            .map(|e| e.bytes)
            .sum();
        let transient = available
            .checked_sub(projection / 2)
            .context("resident gate budget")?;
        let failure = WeightCatalog::load_dense(paths, &spec, &device, transient, 0, false, 0)
            .err()
            .context("forced streaming skipped the direct open")?;
        assert_eq!(
            failure
                .downcast_ref::<std::io::Error>()
                .and_then(std::io::Error::raw_os_error),
            Some(libc::EOPNOTSUPP)
        );
        let reason = failure.to_string();
        assert!(
            manifest.entries.values().any(|e| reason.contains(&e.shard)),
            "{reason}"
        );
        println!(
            "PASS dense_resident_direct resident_bytes={expected_bytes} prefix_digest=exact norm_bytes=exact forced_stream_errno=EOPNOTSUPP"
        );
        Ok(())
    })();
    DENY_DENSE_DIRECT.set(false);
    result
}

#[test]
fn dense_host_fixed_reserves_shard_aligned_staging_extent() -> Result<()> {
    let per_layer = 200_000_000usize;
    let offset = 4096u64;
    let len = 100_000_000u64;
    let staging_4096 = crate::experts::disk::DiskReader::aligned_staging_bytes(offset, len, 4096)?;
    let staging_8192 = crate::experts::disk::DiskReader::aligned_staging_bytes(offset, len, 8192)?;
    assert_eq!(staging_4096, 100_003_840);
    assert_eq!(staging_8192, staging_4096 + 4096);
    let base_reserve = 1usize << 30;
    let layers = [per_layer; 16];
    for (alignment, staging) in [(8192u64, staging_8192), (4096, staging_4096)] {
        let ranges: [(_, u64, u64, u64); 16] =
            std::array::from_fn(|layer| (layer, offset, len, alignment));
        for workers in [1usize, 2, 4, 8] {
            // Every layer on disk: one slot and one bounce per worker the plan spawns.
            let spawned = workers.min(16) * (per_layer + staging);
            let avail_all_disk = base_reserve + spawned;
            assert_eq!(crate::prefill::host_reserve(avail_all_disk), base_reserve);
            let (fixed, plan) = WeightCatalog::dense_host_fixed(
                &layers,
                &ranges,
                2 * per_layer,
                avail_all_disk,
                workers,
                false,
            )?;
            assert_eq!(
                plan.host_bytes, 0,
                "workers {workers} alignment {alignment}"
            );
            assert_eq!(
                fixed,
                base_reserve + spawned,
                "workers {workers} alignment {alignment}"
            );
            // One layer above the charge for fifteen disk layers at the 4096 extent: that
            // layer stays on the host tier only while every bounce holds the 4096 extent.
            let available = base_reserve + workers.min(15) * (per_layer + staging_4096) + per_layer;
            assert_eq!(crate::prefill::host_reserve(available), base_reserve);
            let (fixed, plan) = WeightCatalog::dense_host_fixed(
                &layers,
                &ranges,
                2 * per_layer,
                available,
                workers,
                false,
            )?;
            let (host, disk_layers) = if alignment == 4096 {
                (per_layer, 15)
            } else {
                (0, 16)
            };
            assert_eq!(
                plan.host_bytes, host,
                "workers {workers} alignment {alignment}"
            );
            assert_eq!(
                fixed,
                base_reserve + workers.min(disk_layers) * (per_layer + staging),
                "workers {workers} alignment {alignment}"
            );
        }
    }
    // One pool: no layer is pinned, the staging comes out of the device budget, and a device
    // budget without room for the staging is an error.
    let ranges: [(_, u64, u64, u64); 16] = std::array::from_fn(|layer| (layer, offset, len, 4096));
    let spawned = 4 * (per_layer + staging_4096);
    let available = base_reserve + spawned + per_layer;
    let (fixed, plan) = WeightCatalog::dense_host_fixed(
        &layers,
        &ranges,
        2 * per_layer + spawned,
        available,
        4,
        true,
    )?;
    assert_eq!(
        (fixed, plan.host_bytes, plan.resident_bytes, plan.disk_bytes),
        (base_reserve + spawned, 0, 0, 16 * per_layer)
    );
    let (_, plan) = WeightCatalog::dense_host_fixed(
        &layers,
        &ranges,
        3 * per_layer + spawned,
        available,
        4,
        true,
    )?;
    assert_eq!(
        (plan.host_bytes, plan.resident_bytes, plan.disk_bytes),
        (0, per_layer, 15 * per_layer)
    );
    let error =
        WeightCatalog::dense_host_fixed(&layers, &ranges, 2 * per_layer, available, 4, true)
            .err()
            .context("a device budget without room for the staging placed the layers")?
            .to_string();
    assert!(
        error.contains("exceeds the device budget of one pool"),
        "{error}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn partial_cohort_wave_retires_the_submitted_source_gpu() -> Result<()> {
    use crate::experts::{plan::cohort_capacity, runtime::tests::staged};
    unsafe extern "C" fn hold(data: *mut std::ffi::c_void) {
        let release = unsafe { Box::from_raw(data.cast::<mpsc::Receiver<()>>()) };
        let _ = release.recv();
    }

    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 8,
        hidden: 128,
        intermediate: 32,
        top_k: 2,
    };
    let (directory, catalogue) = staged(geometry)?;
    let slot = catalogue.slot_bytes();
    let (capacity, admission) = cohort_capacity(
        geometry,
        catalogue.layout().clone(),
        2,
        8 * slot,
        11 * slot,
        2,
        2,
    )?;
    let device = Device::new(0)?;
    let mut store =
        CohortStorage::load(&device, directory.path(), catalogue, &capacity, admission)?;
    let path = directory.path().join("shard-0.safetensors");
    let archive = std::fs::read(&path)?;
    let gate = 2 * 32 * 128 * 2usize;
    let down = 128 * 32 * 2usize;
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)?
        .set_len((8 * gate + 6 * down) as u64)?;
    let stale = device.upload.record_event(None)?;
    stale.synchronize()?;
    let (release, wait) = mpsc::channel();
    let wait = Box::into_raw(Box::new(wait));
    // The callback owns the receiver; dropping the sender on any exit releases it.
    if let Err(err) = unsafe { super::super::launch_host_func(&device.upload, hold, wait.cast()) } {
        drop(unsafe { Box::from_raw(wait) });
        return Err(err);
    }
    let failed = store
        .stage(&device.stream, 0, &[4, 7])
        .expect_err("truncated expert was accepted");
    assert!(format!("{failed:#}").contains("expert 7"), "{failed:#}");
    assert_eq!(store.claims.len(), 1);
    assert!(stale.is_complete());
    assert!(
        !store.ready.is_complete(),
        "failed wave still exposes the completed prior event"
    );
    release.send(())?;
    store.ready.synchronize()?;
    std::fs::write(&path, &archive)?;
    let mut observed = vec![0u8; slot as usize];
    for expert in [4usize, 7] {
        if expert == 7 {
            assert_eq!(store.stage(&device.stream, 0, &[7])?, [0, slot]);
        }
        let (address, _) = store.staged(0)?;
        unsafe { super::super::copy::dtoh_async(&mut observed, address, &device.stream)? };
        device.stream.synchronize()?;
        assert_eq!(
            &observed[..gate],
            &archive[expert * gate..(expert + 1) * gate]
        );
        assert_eq!(
            &observed[gate..],
            &archive[8 * gate + expert * down..8 * gate + (expert + 1) * down]
        );
    }
    println!(
        "PASS partial_cohort_wave disk_reads=2 failed_expert=7 stale_event_detected=true generations=2 byte_mismatches=0"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn checkpoint_manifestless_upload_waits_for_staging_dma_gpu() -> Result<()> {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    use safetensors::tensor::{TensorView, serialize_to_file};

    struct ScratchDir(std::path::PathBuf);
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const SPIN_PTX: &str = "\
.version 7.0
.target sm_80
.address_size 64
.visible .entry spin_ns(.param .u64 duration_ns) {
.reg .pred %p;
.reg .u64 %start, %now, %elapsed, %limit;
ld.param.u64 %limit, [duration_ns];
mov.u64 %start, %globaltimer;
LOOP:
mov.u64 %now, %globaltimer;
sub.u64 %elapsed, %now, %start;
setp.lt.u64 %p, %elapsed, %limit;
@%p bra LOOP;
ret;
}
";

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let dir = ScratchDir(std::env::temp_dir().join(format!(
        "ff-manifestless-upload-{}-{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0)?;
    let shard_path = dir.0.join("model.safetensors");

    let chunk_words = UPLOAD_CHUNK_BYTES / size_of::<bf16>();
    let b_words = 65_537usize;
    let mut a_bytes = vec![0u8; 2 * chunk_words * size_of::<bf16>()];
    for i in 0..chunk_words {
        let w0 = 0x3c00u16 | ((i % 251) as u16);
        a_bytes[2 * i..2 * i + 2].copy_from_slice(&w0.to_le_bytes());
        let j = chunk_words + i;
        let w1 = 0x4000u16 | (((i + 37) % 241) as u16);
        a_bytes[2 * j..2 * j + 2].copy_from_slice(&w1.to_le_bytes());
    }
    let mut b_bytes = vec![0u8; b_words * size_of::<bf16>()];
    for i in 0..b_words {
        let wb = 0x4200u16 | (((i + 97) % 239) as u16);
        b_bytes[2 * i..2 * i + 2].copy_from_slice(&wb.to_le_bytes());
    }
    serialize_to_file(
        [
            (
                "a",
                TensorView::new(Dtype::BF16, vec![2, chunk_words], &a_bytes)?,
            ),
            ("b", TensorView::new(Dtype::BF16, vec![b_words], &b_bytes)?),
        ],
        None,
        &shard_path,
    )?;

    let raw_file = std::fs::read(&shard_path)?;
    let file_tensors = safetensors::SafeTensors::deserialize(&raw_file)?;
    let expected_a = file_tensors.tensor("a")?.data();
    let expected_b = file_tensors.tensor("b")?.data();

    let device = crate::backend::cuda::Device::new(0)?;
    let spin = device
        .ctx
        .load_module(cudarc::nvrtc::Ptx::from_src(SPIN_PTX))?
        .load_function("spin_ns")?;
    let duration_ns = 500_000_000u64;
    let launch_cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };

    for (pass, expected_tracking) in [(0usize, true), (1usize, false)] {
        ensure!(
            device.ctx.is_event_tracking() == expected_tracking,
            "pass={pass} expected event_tracking={expected_tracking}, observed={}",
            device.ctx.is_event_tracking()
        );
        unsafe {
            device
                .upload
                .launch_builder(&spin)
                .arg(&duration_ns)
                .launch(launch_cfg)?;
        }
        let (a_dev, b_dev) = checkpoint(&dir.0, &device, |l| {
            let a = l.load(&[("a".into(), vec![2, chunk_words])])?;
            let b = l.load(&[("b".into(), vec![b_words])])?;
            Ok((a, b))
        })?;
        let got_a = device.stream.clone_dtoh(&a_dev)?;
        let got_b = device.stream.clone_dtoh(&b_dev)?;
        let mismatch_bytes = |got: &[bf16], expected: &[u8]| -> usize {
            got.iter()
                .zip(expected.as_chunks::<2>().0)
                .map(|(word, bytes)| {
                    let actual = word.to_bits().to_le_bytes();
                    usize::from(actual[0] != bytes[0]) + usize::from(actual[1] != bytes[1])
                })
                .sum()
        };
        let a_mismatches = mismatch_bytes(&got_a, expected_a);
        let b_mismatches = mismatch_bytes(&got_b, expected_b);
        ensure!(
            a_mismatches == 0 && b_mismatches == 0,
            "manifest-less upload byte mismatch pass={pass} event_tracking={expected_tracking} a_byte_mismatches={a_mismatches} b_byte_mismatches={b_mismatches}"
        );
    }
    println!(
        "PASS checkpoint_manifestless_upload passes=2 chunk_bytes={UPLOAD_CHUNK_BYTES} a_bytes={} b_bytes={} byte_mismatches=0",
        expected_a.len(),
        expected_b.len()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn smaps_anon_huge_kb(addr: usize) -> Result<usize> {
    let smaps = std::fs::read_to_string("/proc/self/smaps")?;
    let mut in_vma = false;
    let mut anon_huge_kb = 0usize;
    for line in smaps.lines() {
        if let Some((range, _)) = line.split_once(' ')
            && let Some((lo, hi)) = range.split_once('-')
            && let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16))
        {
            if in_vma {
                break;
            }
            in_vma = addr >= lo && addr < hi;
            continue;
        }
        if in_vma
            && let Some(rest) = line.strip_prefix("AnonHugePages:")
            && let Some(kb) = rest.split_whitespace().next()
        {
            anon_huge_kb = kb.parse()?;
        }
    }
    Ok(anon_huge_kb)
}

/// On a unified pool, `DenseStreaming` layers needing F32->BF16 cast or Q4_0 dequant read straight
/// from 2 MiB-aligned `MADV_HUGEPAGE` disk supply slots with zero `cuMemHostRegister`, zero
/// device staging allocation and zero staging H2D copies; on discrete devices the staging buffer
/// and registered slots stay unchanged.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn dense_streaming_zero_copy_staging_gpu() -> Result<()> {
    use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
    use crate::gguf::GgmlType;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let unified = device.unified_pool()?;
    let stream = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let word = |v: f32| {
        if fp16 {
            half::f16::from_f32(v).to_bits()
        } else {
            bf16::from_f32(v).to_bits()
        }
    };
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let root =
        std::env::temp_dir().join(format!("ff-zero-copy-stage-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let result = (|| -> Result<()> {
        let layers = 3usize;
        let (rows, cols) = (512usize, 1024usize);
        let elems = rows * cols;
        let pass_elems = 64 * 512;
        let pass_bytes = pass_elems * 2;
        let make_entry = |shard: &str,
                          shape: Vec<usize>,
                          offset: u64,
                          bytes: usize,
                          dtype: Dtype,
                          quant: Option<GgmlType>,
                          layer: u32,
                          role: &str| TensorEntry {
            dtype,
            bytes,
            shape,
            shard: shard.into(),
            load: true,
            data_start: 0,
            data_offsets: [offset, offset + bytes as u64],
            scope: TensorScope::Text,
            layer: Some(layer),
            role: role.into(),
            scale_name: None,
            quant,
            swap_halves: false,
        };

        // 1) Pure F32 -> BF16 cast (>= 2 MiB per disk layer for THP + unregistered supply check).
        let f32_bytes = elems * 4;
        let f32_dev_bytes = elems * 2;
        let mix_layer_src = f32_bytes + pass_bytes;
        let mix_layer_dev = f32_dev_bytes + pass_bytes;
        let mut f32_shard = Vec::with_capacity(layers * f32_bytes);
        let mut f32_entries = BTreeMap::new();
        let mut f32_order = Vec::with_capacity(layers);
        let mut mix_shard = Vec::with_capacity(layers * mix_layer_src);
        let mut mix_entries = BTreeMap::new();
        let mut mix_order = Vec::with_capacity(layers);
        let mut f32_exp = Vec::with_capacity(layers);
        let mut pass_exp = Vec::with_capacity(layers);
        for l in 0..layers {
            let mut layer_f32 = Vec::with_capacity(elems);
            let off_pure = f32_shard.len() as u64;
            let off_a = mix_shard.len() as u64;
            for i in 0..elems {
                let v = (((l * 97 + i * 13 + 5) % 251) as f32) * 0.03125 - 4.0;
                let le = v.to_le_bytes();
                f32_shard.extend_from_slice(&le);
                mix_shard.extend_from_slice(&le);
                layer_f32.push(word(v));
            }
            let off_b = mix_shard.len() as u64;
            let mut layer_pass = Vec::with_capacity(pass_elems);
            for i in 0..pass_elems {
                let v = (((l * 53 + i * 7 + 3) % 199) as f32) * 0.0625 - 6.0;
                let w = word(v);
                mix_shard.extend_from_slice(&w.to_le_bytes());
                layer_pass.push(w);
            }
            let na = format!("model.layers.{l}.f32.weight");
            let nb = format!("model.layers.{l}.bf16.weight");
            f32_entries.insert(
                na.clone(),
                make_entry(
                    "f32.bin",
                    vec![rows, cols],
                    off_pure,
                    f32_bytes,
                    Dtype::F32,
                    None,
                    l as u32,
                    "f32.weight",
                ),
            );
            f32_order.push(vec![na.clone()]);
            mix_entries.insert(
                na.clone(),
                make_entry(
                    "mix.bin",
                    vec![rows, cols],
                    off_a,
                    f32_bytes,
                    Dtype::F32,
                    None,
                    l as u32,
                    "f32.weight",
                ),
            );
            mix_entries.insert(
                nb.clone(),
                make_entry(
                    "mix.bin",
                    vec![64, 512],
                    off_b,
                    pass_bytes,
                    if fp16 { Dtype::F16 } else { Dtype::BF16 },
                    None,
                    l as u32,
                    "bf16.weight",
                ),
            );
            mix_order.push(vec![na, nb]);
            f32_exp.push(layer_f32);
            pass_exp.push(layer_pass);
        }
        std::fs::write(root.join("f32.bin"), &f32_shard)?;
        let f32_manifest = TensorManifest {
            entries: f32_entries,
            resident_bytes: 0,
        };
        let f32_plan = crate::prefill::DensePlacement::with_allocations(
            &vec![f32_dev_bytes; layers],
            &vec![f32_dev_bytes; layers],
            Some(&vec![f32_bytes; layers]),
            2 * f32_dev_bytes,
            0,
            0,
            2,
        )?;
        let mut f32_dense = DenseStreaming::with_f32_cast(
            &root,
            &f32_manifest,
            f32_plan,
            &device,
            &f32_order,
            |name| name.ends_with(".f32.weight"),
            (Some(1), 2),
        )?;
        for (l, expected) in f32_exp.iter().enumerate() {
            f32_dense.begin(l, stream)?;
            let mut got_a = vec![0u16; elems];
            unsafe {
                super::super::copy::dtoh_async(
                    &mut got_a,
                    f32_dense.pointer(l, 0, f32_dev_bytes)?,
                    stream,
                )?;
            }
            stream.synchronize()?;
            f32_dense.end(l, stream)?;
            ensure!(
                got_a == *expected,
                "layer {l} pure F32->BF16 cast bits differ"
            );
        }

        // 2) Pure Q4_0 dequant from real disk shard.
        let blocks = elems / 32;
        let q4_bytes = blocks * 18;
        let scales = [0x3c00u16, 0x3800, 0xbc00, 0x4000];
        let mut q4_shard = Vec::with_capacity(layers * q4_bytes);
        let mut q4_entries = BTreeMap::new();
        let mut q4_order = Vec::with_capacity(layers);
        let mut q4_exp = Vec::with_capacity(layers);
        for l in 0..layers {
            let off_a = q4_shard.len() as u64;
            let mut expected = vec![0u16; elems];
            for b in 0..blocks {
                let sb = scales[(b + l) % scales.len()];
                let d = half::f16::from_bits(sb).to_f32();
                q4_shard.extend_from_slice(&sb.to_le_bytes());
                for j in 0..16usize {
                    let lo = ((j * 3 + b + l) % 16) as u8;
                    let hi = ((j * 5 + b * 2 + l) % 16) as u8;
                    q4_shard.push(lo | (hi << 4));
                    expected[b * 32 + j] = word(f32::from(i16::from(lo) - 8) * d);
                    expected[b * 32 + 16 + j] = word(f32::from(i16::from(hi) - 8) * d);
                }
            }
            let na = format!("model.layers.{l}.q4.weight");
            q4_entries.insert(
                na.clone(),
                make_entry(
                    "q4.bin",
                    vec![rows, cols],
                    off_a,
                    q4_bytes,
                    Dtype::BF16,
                    Some(GgmlType::Q4_0),
                    l as u32,
                    "q4.weight",
                ),
            );
            q4_order.push(vec![na]);
            q4_exp.push(expected);
        }
        std::fs::write(root.join("q4.bin"), &q4_shard)?;
        let q4_manifest = TensorManifest {
            entries: q4_entries,
            resident_bytes: 0,
        };
        let q4_plan = crate::prefill::DensePlacement::with_allocations(
            &vec![f32_dev_bytes; layers],
            &vec![f32_dev_bytes; layers],
            Some(&vec![q4_bytes; layers]),
            2 * f32_dev_bytes,
            0,
            0,
            2,
        )?;
        let mut q4_dense = DenseStreaming::new(
            &root,
            &q4_manifest,
            q4_plan,
            &device,
            Some(&q4_order),
            Some(1),
            2,
        )?;
        for (l, expected) in q4_exp.iter().enumerate() {
            q4_dense.begin(l, stream)?;
            let mut got_a = vec![0u16; elems];
            unsafe {
                super::super::copy::dtoh_async(
                    &mut got_a,
                    q4_dense.pointer(l, 0, f32_dev_bytes)?,
                    stream,
                )?;
            }
            stream.synchronize()?;
            q4_dense.end(l, stream)?;
            ensure!(
                got_a == *expected,
                "layer {l} pure Q4_0 dequant bits differ"
            );
        }

        // 3) Mixed F32 -> BF16 + BF16 passthrough: zero device staging, passthrough htod_async stays registered.
        std::fs::write(root.join("mix.bin"), &mix_shard)?;
        let mix_manifest = TensorManifest {
            entries: mix_entries,
            resident_bytes: 0,
        };
        let mix_plan = crate::prefill::DensePlacement::with_allocations(
            &vec![mix_layer_dev; layers],
            &vec![mix_layer_dev; layers],
            Some(&vec![mix_layer_src; layers]),
            2 * mix_layer_dev,
            0,
            0,
            2,
        )?;
        let mut mix_dense = DenseStreaming::with_f32_cast(
            &root,
            &mix_manifest,
            mix_plan,
            &device,
            &mix_order,
            |name| name.ends_with(".f32.weight"),
            (Some(1), 2),
        )?;
        for l in 0..layers {
            mix_dense.begin(l, stream)?;
            let mut got_a = vec![0u16; elems];
            let mut got_b = vec![0u16; pass_elems];
            unsafe {
                super::super::copy::dtoh_async(
                    &mut got_a,
                    mix_dense.pointer(l, 0, f32_dev_bytes)?,
                    stream,
                )?;
                super::super::copy::dtoh_async(
                    &mut got_b,
                    mix_dense.pointer(l, f32_dev_bytes, pass_bytes)?,
                    stream,
                )?;
            }
            stream.synchronize()?;
            mix_dense.end(l, stream)?;
            ensure!(
                got_a == f32_exp[l],
                "layer {l} mixed F32->BF16 cast bits differ"
            );
            ensure!(
                got_b == pass_exp[l],
                "layer {l} mixed BF16 passthrough bits differ"
            );
        }

        let mut thp_kb_total = 0usize;
        if unified {
            ensure!(
                f32_dense.staging_device_bytes == 0
                    && q4_dense.staging_device_bytes == 0
                    && mix_dense.staging_device_bytes == 0,
                "one pool allocated device staging bytes: f32={} q4={} mix={}",
                f32_dense.staging_device_bytes,
                q4_dense.staging_device_bytes,
                mix_dense.staging_device_bytes
            );
            ensure!(
                f32_dense.staging_htod_bytes == 0
                    && q4_dense.staging_htod_bytes == 0
                    && mix_dense.staging_htod_bytes == 0,
                "one pool copied staging bytes over H2D: f32={} q4={} mix={}",
                f32_dense.staging_htod_bytes,
                q4_dense.staging_htod_bytes,
                mix_dense.staging_htod_bytes
            );
            ensure!(
                f32_dense.supply_registered_slots() == 0
                    && q4_dense.supply_registered_slots() == 0
                    && mix_dense.supply_registered_slots() == 2,
                "one pool slot registration mismatch: f32={} q4={} mix={}",
                f32_dense.supply_registered_slots(),
                q4_dense.supply_registered_slots(),
                mix_dense.supply_registered_slots()
            );
            let enabled = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
                .unwrap_or_default();
            for (addr, _) in f32_dense
                .supply_slot_pointers()
                .into_iter()
                .chain(q4_dense.supply_slot_pointers())
                .chain(mix_dense.supply_slot_pointers())
            {
                ensure!(
                    addr % (2 << 20) == 0,
                    "supply slot {addr:#x} not 2 MiB-aligned"
                );
            }
            for (addr, _) in f32_dense.supply_slot_pointers() {
                let kb = smaps_anon_huge_kb(addr)?;
                thp_kb_total += kb;
                if !enabled.contains("[never]") {
                    ensure!(kb > 0, "F32 supply slot {addr:#x} has 0 kB AnonHugePages");
                }
            }
        } else {
            ensure!(
                f32_dense.staging_device_bytes == f32_bytes
                    && f32_dense.staging_htod_bytes == layers * f32_bytes,
                "discrete F32 staging mismatch: dev={} htod={}",
                f32_dense.staging_device_bytes,
                f32_dense.staging_htod_bytes
            );
            ensure!(
                q4_dense.staging_device_bytes == q4_bytes
                    && q4_dense.staging_htod_bytes == layers * q4_bytes,
                "discrete Q4 staging mismatch: dev={} htod={}",
                q4_dense.staging_device_bytes,
                q4_dense.staging_htod_bytes
            );
            ensure!(
                mix_dense.staging_device_bytes == mix_layer_src
                    && mix_dense.staging_htod_bytes == layers * mix_layer_src,
                "discrete mixed staging mismatch: dev={} htod={}",
                mix_dense.staging_device_bytes,
                mix_dense.staging_htod_bytes
            );
            ensure!(
                f32_dense.supply_registered_slots() == 2
                    && q4_dense.supply_registered_slots() == 2
                    && mix_dense.supply_registered_slots() == 2,
                "discrete registered slots mismatch: f32={} q4={} mix={}",
                f32_dense.supply_registered_slots(),
                q4_dense.supply_registered_slots(),
                mix_dense.supply_registered_slots()
            );
        }
        println!(
            "DENSE_ZERO_COPY_STAGING unified_pool={unified} f32_staging_dev={} f32_staging_htod={} f32_registered={} q4_staging_dev={} q4_staging_htod={} q4_registered={} mix_staging_dev={} mix_registered={} thp_kb={thp_kb_total} PASS",
            f32_dense.staging_device_bytes,
            f32_dense.staging_htod_bytes,
            f32_dense.supply_registered_slots(),
            q4_dense.staging_device_bytes,
            q4_dense.staging_htod_bytes,
            q4_dense.supply_registered_slots(),
            mix_dense.staging_device_bytes,
            mix_dense.supply_registered_slots()
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}
