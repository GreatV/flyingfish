use super::default_chunk;

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires CUDA and the compute_75 softcap PTX fixture"]
fn qwen_gemma_cached_logits_physical_gpu() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    let device = crate::backend::gpu::Device::new(0)?;
    let stream = &device.stream;
    let cap = 30.0f32;
    let values = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        1.0009766,
        0.125,
        3.5,
        30.0,
        -65504.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for sm in [75, 89] {
        if sm >= 80 && device.info.arch.fp16_stored_half() {
            continue;
        }
        let arch = DeviceArchitecture::Cuda(sm);
        let half = arch.fp16_stored_half();
        let encode = |x| {
            if half {
                half::f16::from_f32(x).to_bits()
            } else {
                bf16::from_f32(x).to_bits()
            }
        };
        let decode = |u| {
            if half {
                half::f16::from_bits(u).to_f32()
            } else {
                bf16::from_bits(u).to_f32()
            }
        };
        let round = |x| decode(encode(x));
        let words = values.map(|x| bf16::from_bits(encode(x)));
        let cache = stream.clone_htod(&words)?;
        let module = if half && !device.info.arch.fp16_stored_half() {
            let path = std::env::var_os("FF_SM75_ACT_PTX")
                .context("compute_75 act PTX fixture missing")?;
            device
                .ctx
                .load_module(cudarc::nvrtc::Ptx::from_file(std::path::PathBuf::from(
                    path,
                )))?
        } else {
            crate::backend::gpu::cubin::module(&device.ctx, "act")?
        };
        let kernel = module.load_function("softcap")?;
        let raw = Engine::read_cached_logits(stream, &cache.slice(..), &arch, None)?;
        let capped =
            Engine::read_cached_logits(stream, &cache.slice(..), &arch, Some((&kernel, cap)))?;
        for ((&x, y), z) in values.iter().zip(raw).zip(capped) {
            assert_eq!(y.to_bits(), round(x).to_bits());
            let expected = round(round(round(round(x) / cap).tanh()) * cap);
            assert_eq!(z.to_bits(), expected.to_bits());
        }
        assert_eq!(
            stream
                .clone_dtoh(&cache)?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            words.map(bf16::to_bits)
        );
        if half {
            assert_eq!(words[2].to_bits(), 0x3c00);
            assert_eq!(words[9].to_bits(), 0x7c00);
            assert_ne!(words[2].to_f32(), 1.0);
            assert!(words[9].is_finite());
        }
        println!(
            "PASS physical logit reads sm_{sm}: regular, staged softcap, nonfinite and unchanged cache words"
        );
    }
    Ok(())
}

/// A synthetic block-FP8 Q38 checkpoint (16 query and 2 KV heads, 16 key and 32 value GDN heads) prefilled layer-major with a
/// 300-token prompt in 128-row chunks, once resident and once with a dense budget derived from the sensed
/// topology: three layers beside four layers on two pools; on one pool two slots and the readers' staging
/// beside the largest layer, beside enough layers to outweigh that room, and the streamed plan's slots,
/// resident layers and readers' staging must fit the room with no layer pinned, with every layer
/// streamed. The streamed prefill begins and ends every layer once, and its first token and logits equal
/// the resident run's bits.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn streamed_block_fp8_layer_major_prefill_ends_every_layer_gpu() -> anyhow::Result<()> {
    use crate::backend::gpu::engine::Engine;
    use crate::backend::gpu::engine::SetupMode;
    use crate::backend::gpu::weights::{
        DENSE_BUDGET, dense_stream_facts, one_pool_dense_budget, one_pool_plan_bytes,
        synthetic_block_fp8_q38, write_synthetic_q38,
    };
    use crate::backend::{Settings, SpecBudget, TreeBuilder};
    use crate::format::checkpoint::LoadPolicy;
    use crate::format::checkpoint::MappedCheckpoint;
    use anyhow::{Context, ensure};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let (root, spec, expected, data) = synthetic_block_fp8_q38((16, 2), (16, 32), 4)?;
    let scratch = std::env::temp_dir().join(format!("ff-block-fp8-prefill-{}", std::process::id()));
    ensure!(!scratch.exists(), "{} exists", scratch.display());
    let result = (|| -> anyhow::Result<()> {
        let (dir, runtime) = (scratch.join("model"), scratch.join("runtime"));
        write_synthetic_q38(&dir, &root, &expected, &data)?;
        std::fs::create_dir_all(&runtime)?;
        let manifest = MappedCheckpoint::open(&dir)?.manifest(&spec, LoadPolicy::TextOnly)?;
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
        let (spec, one_pool) = if crate::backend::gpu::Device::new(0)?.unified_pool()? {
            let (layers, room) = one_pool_dense_budget(&dir, &manifest, &runtime)?;
            let checkpoint = synthetic_block_fp8_q38((16, 2), (16, 32), layers)?;
            write_synthetic_q38(&dir, &checkpoint.0, &checkpoint.2, &checkpoint.3)?;
            (checkpoint.1, Some(room))
        } else {
            (spec, None)
        };
        let streamed_room = one_pool.unwrap_or(3 * largest);
        let settings = Settings {
            tree_builder: TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            runtime_dir: Some(runtime.clone()),
            prefix_cache: false,
            kv_format: crate::generate::kv::KvFormat::Bf16,
            device_budget_gib: None,
        };
        let ids: Vec<u32> = (0..300u32).map(|i| 10 + (i * 7919) % 1000).collect();
        // `(first token, logits, streamed layers, begins and ends during the prefill, on one pool the
        // streamed plan's bytes, its readers, the largest layer, the largest staging extent and its
        // pinned bytes)`.
        let run = |mode: SetupMode, budget: Option<usize>| {
            DENSE_BUDGET.with(|replaced| replaced.set(budget));
            let loaded = Engine::load_kind_for(&dir, 0, 512, Some(128), settings.clone(), mode);
            DENSE_BUDGET.with(|replaced| replaced.set(None));
            let mut engine = loaded?;
            let q = engine.qwen.as_ref().context("Q38 runtime missing")?;
            ensure!(
                q.prompt.is_some(),
                "RUNNER_FAIL layer-major prefill is not planned"
            );
            let counts = |engine: &Engine| {
                engine
                    .qwen
                    .as_ref()
                    .and_then(|q| q.catalog.dense.as_ref())
                    .map_or((0, 0, 0), |d| {
                        (d.plan.slots.iter().flatten().count(), d.begins, d.ends)
                    })
            };
            // One pool: the plan is measured from the manifest the loader planned with.
            let plan_bytes = match (one_pool, budget) {
                (Some(_), Some(_)) => {
                    let catalog = &engine.qwen.as_ref().context("Q38 runtime missing")?.catalog;
                    let dense = catalog.dense.as_ref().context(
                        "RUNNER_FAIL the forced dense budget streamed no layer on one pool",
                    )?;
                    let facts = dense_stream_facts(&dir, &catalog.manifest, &runtime)?;
                    Some((
                        one_pool_plan_bytes(&dense.plan, &facts)?,
                        facts.2,
                        *facts.0.iter().max().unwrap_or(&0),
                        *facts.1.iter().max().unwrap_or(&0),
                        dense.plan.host_bytes,
                    ))
                }
                _ => None,
            };
            let (streamed, begins, ends) = counts(&engine);
            let token = engine.prefill(&ids, None)?;
            let logits = engine.decode_logits()?;
            let (_, begins_after, ends_after) = counts(&engine);
            ensure!(
                logits.iter().all(|v| v.is_finite()),
                "RUNNER_FAIL nonfinite logits"
            );
            anyhow::Ok((
                token,
                logits,
                streamed,
                begins_after - begins,
                ends_after - ends,
                plan_bytes,
            ))
        };
        // Calibration for both placements; a Prepare engine is not Ready to run.
        for budget in [None, Some(streamed_room)] {
            DENSE_BUDGET.with(|replaced| replaced.set(budget));
            let prepared = Engine::load_kind_for(
                &dir,
                0,
                512,
                Some(128),
                settings.clone(),
                SetupMode::Prepare,
            );
            DENSE_BUDGET.with(|replaced| replaced.set(None));
            drop(prepared?);
        }
        let (token, logits, resident_streamed, ..) = run(SetupMode::Ready, None)?;
        ensure!(
            resident_streamed == 0,
            "RUNNER_FAIL the resident run streams"
        );
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let streamed_run = {
            use crate::backend::gpu::weights::DENSE_REGISTRATION;
            // SAFETY: sysconf takes no pointer arguments.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            ensure!(page > 0, "invalid host page size {page}");
            if one_pool.is_none()
                && page == 4096
                && std::thread::available_parallelism()?.get() > 1
                && crate::backend::gpu::calibrate::host_registration_supported(
                    &crate::backend::gpu::Device::new(0)?,
                )?
            {
                let forced = |limit| {
                    DENSE_REGISTRATION.set(Some((limit, 0, 0)));
                    let result = run(SetupMode::Ready, Some(streamed_room));
                    let (_, registered, released) = DENSE_REGISTRATION
                        .replace(None)
                        .expect("registration counters");
                    (result, registered, released)
                };
                let (result, registered, released) = forced(usize::MAX);
                let result = result?;
                ensure!(
                    registered >= 2 && released == registered,
                    "registered={registered} released={released}"
                );
                let (refused, prior, cleaned) = forced(1);
                let error = refused
                    .err()
                    .context("failed registration published a host tier")?;
                ensure!(
                    format!("{error:#}").contains("register dense host layer")
                        && prior == 1
                        && cleaned == 1,
                    "host registration failure: {error:#}, registered={prior} released={cleaned}"
                );
                println!(
                    "DENSE_REGISTER_CONTROL registered={registered} released={released} prior={prior} cleaned={cleaned} refused={error:#}"
                );
                Ok(result)
            } else {
                run(SetupMode::Ready, Some(streamed_room))
            }
        };
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        let streamed_run = run(SetupMode::Ready, Some(streamed_room));
        let (streamed_token, streamed_logits, streamed, begins, ends, plan_bytes) = streamed_run?;
        ensure!(
            streamed > 0,
            "RUNNER_FAIL the forced dense budget streams no layer"
        );
        // One pool: every layer streams; the slots, the resident layers and the readers' staging
        // share the room, and no layer is pinned.
        let fits_one_pool = match (one_pool, plan_bytes) {
            (Some(room), Some((held, readers, largest, staging, pinned))) => {
                let fits = held <= room && pinned == 0 && streamed == spec.layers.len();
                println!(
                    "BLOCK_FP8_LAYER_MAJOR_ONE_POOL layers={} streamed={streamed} room={room} readers={readers} largest={largest} staging={staging} plan_bytes={held} pinned_bytes={pinned} {}",
                    spec.layers.len(),
                    if fits { "PASS" } else { "FAIL" }
                );
                fits
            }
            (None, None) => true,
            _ => false,
        };
        let differing = logits
            .iter()
            .zip(&streamed_logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let pass = fits_one_pool
            && begins == spec.layers.len()
            && ends == spec.layers.len()
            && token == streamed_token
            && differing == 0;
        println!(
            "BLOCK_FP8_LAYER_MAJOR_STREAM streamed={streamed} begins={begins} ends={ends} layers={} token={token} streamed_token={streamed_token} logits={} differing={differing} {}",
            spec.layers.len(),
            logits.len(),
            if pass { "PASS" } else { "FAIL" }
        );
        ensure!(
            pass,
            "streamed layer-major prefill: streamed={streamed} layers={} begins={begins} ends={ends} differing={differing}; every layer streams on one pool and its plan fits the room, every layer begins and ends once, and the logits equal the resident run's",
            spec.layers.len()
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&scratch)?;
    result
}

/// Synthetic block-FP8 Q38 prefix-cache identity, save/restore bitwise agreement, and mismatched-weight-hash rejection.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn text_prefix_cache_identity_and_restore_gpu() -> anyhow::Result<()> {
    use crate::backend::gpu::engine::{
        Engine, SetupMode, TextPrefixRestoreIntent, TextPrefixSaveRequest,
    };
    use crate::backend::gpu::weights::{synthetic_block_fp8_q38, write_synthetic_q38};
    use crate::backend::{Settings, SpecBudget, TreeBuilder};
    use anyhow::ensure;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let (root, _spec, expected, data) = synthetic_block_fp8_q38((16, 2), (16, 32), 4)?;
    let scratch = std::env::temp_dir().join(format!("ff-prefix-cache-{}", std::process::id()));
    ensure!(!scratch.exists(), "{} exists", scratch.display());
    let result = (|| -> anyhow::Result<()> {
        let (dir, runtime) = (scratch.join("model"), scratch.join("runtime"));
        write_synthetic_q38(&dir, &root, &expected, &data)?;
        std::fs::write(dir.join("tokenizer.json"), "{}")?;
        std::fs::write(dir.join("tokenizer_config.json"), "{}")?;
        std::fs::create_dir_all(&runtime)?;
        let settings = Settings {
            tree_builder: TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            runtime_dir: Some(runtime.clone()),
            prefix_cache: true,
            kv_format: crate::generate::kv::KvFormat::Bf16,
            device_budget_gib: None,
        };
        let load = |mode: SetupMode| -> anyhow::Result<Engine> {
            Engine::load_kind_for(&dir, 0, 64, Some(32), settings.clone(), mode)
        };
        // Warm calibration closure once, then run both save and restore in SetupMode::Ready.
        drop(load(SetupMode::Prepare)?);
        let prefix: Vec<u32> = (1..=16).collect();
        let mut saver = load(SetupMode::Ready)?;
        let pending = saver.prefill(&prefix, None)?;
        let saved = saver.save_text_prefix(TextPrefixSaveRequest {
            prefix_ids: &prefix,
            block_tokens: 16,
            transfer_bytes: 1 << 20,
        })?;
        saver.step(false)?;
        let want_logits = saver.decode_logits()?;
        drop(saver);

        let mut restorer = load(SetupMode::Ready)?;
        let _receipt = restorer.restore_text_prefix(
            &saved.snapshot,
            TextPrefixRestoreIntent {
                prefix_ids: &prefix,
                pending_next_token: pending,
                transfer_bytes: 1 << 20,
            },
        )?;
        restorer.step(false)?;
        let got_logits = restorer.decode_logits()?;
        let differing = want_logits
            .iter()
            .zip(&got_logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();

        let mut bad = saved.snapshot;
        bad.manifest.identity.model_revision = "0".repeat(64);
        let mismatch_rejected = restorer
            .restore_text_prefix(
                &bad,
                TextPrefixRestoreIntent {
                    prefix_ids: &prefix,
                    pending_next_token: pending,
                    transfer_bytes: 1 << 20,
                },
            )
            .is_err();

        let pass = differing == 0 && mismatch_rejected;
        println!(
            "PREFIX_CACHE_IDENTITY_RESTORE pending={pending} logits={} differing={differing} mismatch_rejected={mismatch_rejected} {}",
            want_logits.len(),
            if pass { "PASS" } else { "FAIL" }
        );
        ensure!(pass, "prefix cache restore or identity control failed");
        Ok(())
    })();
    std::fs::remove_dir_all(&scratch)?;
    result
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "exclusive CUDA; native KDA projection binding"]
fn kda_native_projections_gpu() -> anyhow::Result<()> {
    use super::*;
    use crate::backend::gpu::calibrate::closure::Closure;
    use crate::backend::gpu::ops::blas::Blas;
    use crate::backend::gpu::ops::common::Ops;
    use crate::backend::gpu::weights::StoredTensor;
    use crate::format::checkpoint::TensorEntry;
    use crate::format::checkpoint::TensorManifest;
    use crate::format::checkpoint::TensorScope;
    use std::collections::BTreeMap;
    crate::test_support::gpu_window("GPU window required")?;
    let root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/glm53-flash-config.json"
    )))?;
    let model = crate::model_spec::ModelSpec::glm5_next(&root, &serde_json::Value::Null)?;
    let spec = GdnSpec::from_model(&model)?;
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let width = (spec.hv * spec.dv) as usize;
    let hidden = model.hidden as usize;
    let definitions = [
        ("q_proj", width, hidden),
        ("k_proj", width, hidden),
        ("v_proj", width, hidden),
        ("f_a_proj", 128, hidden),
        ("f_b_proj", width, 128),
        ("g_a_proj", 128, hidden),
        ("g_b_proj", width, 128),
        ("b_proj", 64, hidden),
    ];
    let mut entries = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    let mut bytes = 0;
    for (seed, (role, n, k)) in definitions.iter().copied().enumerate() {
        let mut weight = vec![bf16::ZERO; n * k];
        for row in 0..n {
            weight[row * k + (row * 17 + seed * 29) % k] =
                bf16::from_f32((row % 7 + 1) as f32 / 8.0);
        }
        let role = format!("self_attn.{role}.weight");
        let name = format!("model.language_model.layers.2.{role}");
        let size = weight.len() * 2;
        entries.insert(
            name.clone(),
            TensorEntry {
                dtype: safetensors::Dtype::BF16,
                shape: vec![n, k],
                shard: "native-kda.safetensors".into(),
                bytes: size,
                load: true,
                data_start: 0,
                data_offsets: [0, size as u64],
                scope: TensorScope::Text,
                layer: Some(2),
                role,
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        );
        tensors.insert(name, StoredTensor::Bf16(s.clone_htod(&weight)?));
        bytes += size;
    }
    let catalog = WeightCatalog {
        #[cfg(feature = "cuda")]
        dense: None,
        linear_format: crate::model_spec::LinearFormat::Bf16,
        tensors,
        manifest: TensorManifest {
            entries,
            resident_bytes: bytes,
        },
        bytes,
        upload_content_sha256: None,
        upload_hashed_bytes: None,
        load_wall_ms: 0.0,
        classic: None,
    };
    let dequant = LayerDequantPlan::from_manifest(&catalog.manifest, 2, catalog.linear_format)?;
    let linear = LayerLinearPlan::bind(&dequant, &catalog, None, s)?;
    let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    let blas = Blas::new(
        &device,
        &Ops::new(&device.ctx)?,
        &runtime,
        std::rc::Rc::new(Closure::new(false, "native KDA binding".into())),
    )?;
    let capacity = 65;
    let mut work = Work::new(s, &model, capacity)?;
    let input: Vec<_> = (0..capacity * hidden)
        .map(|i| bf16::from_f32(((i * 11 + 3) % 251) as f32 / 128.0 - 1.0))
        .collect();
    s.memcpy_htod(&input, &mut work.n)?;
    let project = |seed: usize, values: &[bf16]| -> Vec<bf16> {
        let (_, n, k) = definitions[seed];
        (0..values.len() / k * n)
            .map(|i| {
                let row = i / n;
                let output = i % n;
                bf16::from_f32(
                    values[row * k + (output * 17 + seed * 29) % k].to_f32()
                        * (output % 7 + 1) as f32
                        / 8.0,
                )
            })
            .collect()
    };
    let expected: Vec<_> = (0..3).map(|seed| project(seed, &input)).collect();
    let a = project(4, &project(3, &input));
    let z = project(6, &project(5, &input));
    let b = project(7, &input);
    let mut defects = 0;
    let mut cells = 0;
    for rows in [1, 2, 5, 31, 33, 65] {
        linear.prepare(&blas, rows as u32)?;
        for phase in [ExecutionPhase::Prefill, ExecutionPhase::Decode] {
            if phase == ExecutionPhase::Decode && rows != 1 {
                continue;
            }
            for graph in [false, true] {
                device.finish_upload()?;
                if graph {
                    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                }
                let launched = project_kda(
                    &linear,
                    &blas,
                    s,
                    phase,
                    &mut work,
                    spec,
                    [rows, capacity, hidden],
                );
                if graph {
                    let captured = crate::backend::gpu::ops::linear::skinny_fault::end_capture(
                        s.clone(),
                        cudarc::driver::sys::CUgraphInstantiate_flags(0),
                    );
                    launched?;
                    captured?
                        .context("empty native projection graph")?
                        .launch()?;
                } else {
                    launched?;
                }
                let qkv = s.clone_dtoh(&work.qkv)?;
                let mixer = work.mixer.as_ref().context("native mixer workspace")?;
                let ab = s.clone_dtoh(&mixer.ab)?;
                let gate = s.clone_dtoh(&mixer.gate)?;
                let mut mismatches = 0;
                let mut wrong_segment = 0;
                for row in 0..rows {
                    for part in 0..3 {
                        for d in 0..width {
                            let actual = qkv[(row * 3 + part) * width + d].to_bits();
                            mismatches +=
                                usize::from(actual != expected[part][row * width + d].to_bits());
                            wrong_segment += usize::from(
                                actual != expected[(part + 1) % 3][row * width + d].to_bits(),
                            );
                        }
                    }
                }
                for (actual, expected) in [
                    (&ab[..rows * width], &a[..rows * width]),
                    (&gate[..rows * width], &z[..rows * width]),
                    (
                        &ab[capacity * width..capacity * width + rows * 64],
                        &b[..rows * 64],
                    ),
                ] {
                    mismatches += actual
                        .iter()
                        .zip(expected)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
                let passed = mismatches == 0 && wrong_segment > 0;
                defects += usize::from(!passed);
                cells += 1;
                println!(
                    "{} KDA_NATIVE_PROJECTIONS layer=2 rows={rows} graph={graph} phase={phase:?} qkv=[{rows},24576] mismatches={mismatches} wrong_segment={wrong_segment} native_bf16=true copies=3",
                    if passed { "PASS" } else { "DEFECT" }
                );
            }
        }
    }
    println!("KDA_NATIVE_PROJECTIONS_SUMMARY cells={cells} defects={defects}");
    ensure!(defects == 0, "native projection binding defects={defects}");
    Ok(())
}

fn geometry() -> crate::model_spec::ModelSpec {
    crate::model_spec::ModelSpec::qwen(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/q38-config.json"
        )))
        .unwrap(),
        &serde_json::json!({}),
    )
    .unwrap()
}

#[test]
fn capability_check_matches_compiled_mixer_geometries() -> Result<()> {
    let qwen: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/q38-config.json"
    )))?;
    let spec = crate::model_spec::ModelSpec::qwen(&qwen, &serde_json::json!({}))?;
    require_qwen35_geometry(&spec)?;
    let minicpm = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    require_qwen35_geometry(&minicpm)?;
    for original in [&spec, &minicpm] {
        for field in [
            "head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "gdn",
            "architecture",
        ] {
            let mut bad = original.clone();
            match field {
                "head_dim" => bad.head_dim += 1,
                "linear_num_key_heads" => bad.gdn.as_mut().unwrap().key_heads += 1,
                "linear_num_value_heads" => bad.gdn.as_mut().unwrap().value_heads += 1,
                "linear_key_head_dim" => bad.gdn.as_mut().unwrap().key_head_dim += 1,
                "linear_value_head_dim" => bad.gdn.as_mut().unwrap().value_head_dim += 1,
                "linear_conv_kernel_dim" => bad.gdn.as_mut().unwrap().conv_kernel += 1,
                "gdn" => bad.gdn = None,
                "architecture" => bad.architecture = crate::model_spec::Architecture::Llama,
                _ => unreachable!(),
            }
            require_qwen35_geometry(&bad).unwrap_err();
        }
    }
    let error = Engine::load_qwen(
        Path::new("unused-model"),
        0,
        32,
        Some(1),
        Settings {
            tree_builder: crate::backend::TreeBuilder::Waves,
            spec_budget: crate::backend::SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            prefix_cache: false,
            device_budget_gib: None,
            kv_format: crate::generate::kv::KvFormat::Bf16,
            runtime_dir: None,
        },
        crate::backend::gpu::engine::SetupMode::Prepare,
        minicpm,
    )
    .err()
    .context("MoE model reached device setup without a runtime directory")?;
    assert!(error.to_string().contains("runtime directory"), "{error}");
    Ok(())
}

#[test]
fn the_default_chunk_is_bounded_by_the_cuda_grid_yz_limit() {
    assert_eq!(default_chunk(100_000), 65_504);
    assert_eq!(default_chunk(100_000) % 32, 0);
    assert_eq!(default_chunk(500), 500);
}

/// An admission of 65536 rows selects 65504, a multiple of the budget alignment.
#[test]
fn the_default_chunk_cap_preserves_the_budget_alignment() -> Result<()> {
    let budget = WorkspaceBudget::new(
        WorkspaceRequest {
            capacity: 70000,
            requested: None,
            free_after_resident: 1 << 40,
            total: 1 << 40,
            alignment: super::CHUNK_ALIGNMENT,
            row_bytes: 1,
            fixed_transient_bytes: 0,
        },
        |rows| Ok(rows * 4),
        |admitted| Ok(default_chunk(admitted)),
    )?;
    assert_eq!(budget.plan.chunk, 65_504);
    assert_eq!(budget.plan.chunk % super::CHUNK_ALIGNMENT, 0);
    Ok(())
}

use super::*;
use crate::generate::prefill::WorkspaceBudget;
use crate::generate::prefill::WorkspaceRequest;

#[test]
fn prefill_linear_rows_use_setup_bound_buckets() -> Result<()> {
    for (rows, workspace, bound) in [
        (1u32, 2048u32, 1u32),
        (7, 2048, 7),
        (16, 2048, 16),
        (17, 2048, 32),
        (31, 2048, 32),
        (2037, 2048, 2048),
        (17, 20, 20),
    ] {
        assert_eq!(bucketed_prefill_rows(rows, workspace)?, bound);
    }
    assert!(bucketed_prefill_rows(0, 2048).is_err());
    assert!(bucketed_prefill_rows(2049, 2048).is_err());
    use crate::backend::setup::DeviceArchitecture::Cuda;
    let ada = Nvfp4Buckets::for_arch(&Cuda(89));
    let full = Nvfp4Buckets::for_arch(&Cuda(121));
    let none = Nvfp4Buckets::for_arch(&Cuda(120));
    for (rows, bound) in [
        (1025, 1280),
        (1280, 1280),
        (1281, 1536),
        (1536, 1536),
        (1537, 2048),
        (2049, 2304),
        (2304, 2304),
        (2305, 3072),
        (3072, 3072),
        (3073, 3328),
        (3328, 3328),
        (3329, 4096),
        (4097, 4608),
        (4608, 4608),
        (4609, 4864),
        (4864, 4864),
        (4865, 6144),
        (6144, 6144),
        (6145, 6400),
        (6400, 6400),
        (6401, 6656),
        (6656, 6656),
        (6657, 6912),
        (6912, 6912),
        (6913, 8192),
    ] {
        for policy in [ada, full] {
            assert_eq!(prefill_bound(rows, 8192, policy)?, bound);
            assert!(prefill_bound(rows, rows - 256, policy).is_err());
        }
    }
    for (rows, gates) in [(2049, 4096), (4097, 8192), (6145, 8192)] {
        let bound = prefill_bound(rows, 8192, ada)? as usize;
        assert_eq!(ada.gdn_prefill_rows(bound, 8192), gates);
        assert_eq!(full.gdn_prefill_rows(bound, 8192), bound);
    }
    for workspace in [
        17, 1024, 1100, 1152, 1280, 1281, 1535, 1536, 1537, 2047, 2048, 2233, 2817, 3072, 3073,
        3201, 3327, 3328, 3329, 4095, 4097, 4737, 4863, 4864, 4865, 5633, 6143, 6144, 6273, 6399,
        6400, 6401, 6529, 6655, 6656, 6657, 6785, 6911, 6912, 6913, 8191, 8192, 65504,
    ] {
        let mut last = 0;
        for rows in 1..=workspace {
            let old = bucketed_prefill_rows(rows, workspace)?;
            assert_eq!(prefill_bound(rows, workspace, none)?, old);
            let bound = prefill_bound(rows, workspace, full)?;
            let expected = if workspace >= 2048 && (1025..=1280).contains(&rows) {
                1280
            } else if workspace >= 2048 && (1281..=1536).contains(&rows) {
                1536
            } else {
                [
                    2304, 3072, 3328, 4608, 4864, 6144, 6400, 6656, 6912, 9216, 18432, 36864,
                ]
                .into_iter()
                .find(|&extra| rows <= extra && extra < old)
                .unwrap_or(old)
            };
            assert_eq!(bound, expected);
            let narrow = prefill_bound(rows, workspace, ada)?;
            assert_eq!(narrow, if rows <= 6912 { expected } else { old });
            assert!((rows..=workspace).contains(&narrow));
            assert_eq!(
                ada.gdn_prefill_rows(narrow as usize, workspace as usize),
                old as usize
            );
            let gates = if matches!(bound, 1280 | 1536) && workspace >= 2048 {
                2048
            } else {
                bound
            };
            assert_eq!(
                full.gdn_prefill_rows(bound as usize, workspace as usize),
                gates as usize
            );
            assert!(bound >= last && (rows..=workspace).contains(&bound));
            assert!(bound == old || bound.is_multiple_of(256));
            if rows > last {
                last = bound;
            }
            assert_eq!(bound, last);
        }
        assert_eq!(last, workspace);
        assert!(prefill_bound(workspace + 1, workspace, full).is_err());
        assert!(prefill_bound(workspace + 1, workspace, ada).is_err());
    }
    Ok(())
}

#[test]
fn non_gemma_workspace_admission_is_unchanged() -> Result<()> {
    fn expected(
        spec: &crate::model_spec::ModelSpec,
        rows: usize,
        capacity: usize,
        verify_rows: usize,
    ) -> Result<usize> {
        let attention = if spec.architecture == crate::model_spec::Architecture::Glm5Next {
            None
        } else {
            Some(FullAttentionSpec::from_model(spec)?)
        };
        let (prefill, decode, verify) = if let Some(attention) = attention.as_ref() {
            (
                if cfg!(feature = "rocm") {
                    FullAttentionOps::workspace(attention, limits(rows, capacity)?)?.bytes
                } else {
                    FullAttentionOps::preprocess_workspace(attention, limits(rows, capacity)?)?
                        .bytes
                },
                FullAttentionOps::decode_workspace(attention, 1, capacity as u32)?.bytes,
                if cfg!(feature = "rocm") {
                    FullAttentionOps::decode_workspace(
                        attention,
                        rows.min(verify_rows) as u32,
                        capacity as u32,
                    )?
                    .bytes
                } else {
                    FullAttentionOps::workspace(attention, limits(verify_rows, capacity)?)?.bytes
                },
            )
        } else {
            (0, 0, 0)
        };
        let gdn = GdnSpec::from_model(spec)?;
        let prefill_gdn = GdnOps::workspace(&gdn, rows as u32, GdnPolicy::P2)?.bytes;
        let decode_gdn = GdnOps::workspace(&gdn, 1, GdnPolicy::P2)?.bytes;
        Ok(usize::try_from(
            prefill
                .max(decode)
                .max(verify)
                .max(prefill_gdn)
                .max(decode_gdn),
        )?)
    }
    let minicpm = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let loopvl = crate::model_spec::ModelSpec::loopvl(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/loopvl-config.json"
        )))?,
        &serde_json::json!({}),
    )?;
    let glm = crate::model_spec::ModelSpec::glm5_next(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/glm53-flash-config.json"
        )))?,
        &serde_json::json!({}),
    )?;
    for (spec, rows, capacity) in [(geometry(), 17, 4096), (minicpm, 33, 2048), (glm, 17, 4096)] {
        let actual = Runtime::workspace(&spec, rows, capacity, GdnPolicy::P2, (5, false), None)?;
        let expected = expected(&spec, rows, capacity, 5)?;
        ensure!(
            actual == expected,
            "non-Gemma admission changed for {:?}: actual={actual} expected={expected}",
            spec.architecture
        );
    }
    ensure!(
        Runtime::workspace(&loopvl, 65, 4096, GdnPolicy::P2, (5, false), None).is_err(),
        "LoopVL full-attention admission was accepted"
    );
    Ok(())
}

#[test]
fn small_prefill_plans_select_structural_rows_without_rebinding() -> Result<()> {
    for capacity in [1, 2, 3, 4, 5, 16, 2048, 4096] {
        let narrow = |&full: &usize, rows: u32| {
            assert_eq!(full, capacity);
            Ok(rows as usize)
        };
        let plans = PrefillPlans::bind(capacity, (capacity, 5), narrow)?;
        assert_eq!(plans.small, (1..=5.min(capacity)).collect::<Vec<_>>());
        for rows in 1..=capacity {
            assert_eq!(*plans.select(rows, &narrow)?, rows);
        }
        for rows in 1..=5.min(capacity) {
            ensure!(
                matches!(plans.select(rows, &narrow)?, Narrowed::Borrowed(_)),
                "small extent {rows} did not select a prebound plan"
            );
        }
        assert!(plans.select(0, &narrow).is_err());
        assert!(plans.select(capacity + 1, &narrow).is_err());
        assert!(plans.select(usize::MAX, &narrow).is_err());
        let budget =
            Runtime::workspace(&geometry(), capacity, 4096, GdnPolicy::P2, (5, false), None)?
                as u64;
        for rows in 1..=5.min(capacity) {
            assert!(
                GdnOps::workspace(
                    &crate::plan::op_contract::GdnSpec::q38(),
                    rows as u32,
                    GdnPolicy::P2
                )?
                .bytes
                    <= budget
            );
            assert!(
                FullAttentionOps::preprocess_workspace(
                    &FullAttentionSpec::q38(),
                    limits(rows, 4096)?
                )?
                .bytes
                    <= budget
            );
        }
    }
    assert!(PrefillPlans::bind(0, (0, 5), |_, rows| Ok(rows as usize)).is_err());
    let plans = PrefillPlans::bind(4096, (4096, 16), |_, rows| Ok(rows as usize))?;
    for rows in 1..=16 {
        assert!(matches!(
            plans.select(rows, &|_, row| Ok(row as usize))?,
            Narrowed::Borrowed(_)
        ));
    }
    assert!(PrefillPlans::bind(32, (32, 17), |_, rows| Ok(rows as usize)).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn nested_verify_routes_only_small_rows_to_tcmqa() -> Result<()> {
    for rows in [1, 4, 65, 2048] {
        assert!(!nested_verify_tcmqa(false, rows, 5)?);
    }
    for rows in 1..=5 {
        assert!(nested_verify_tcmqa(true, rows, 5)?);
    }
    assert!(nested_verify_tcmqa(true, 0, 5).is_err());
    assert!(nested_verify_tcmqa(true, 6, 5).is_err());
    for rows in 1..=16 {
        assert!(nested_verify_tcmqa(true, rows, 16)?);
    }
    assert!(nested_verify_tcmqa(true, 17, 16).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
impl Runtime {
    pub(in crate::backend::gpu::engine) fn mtp_split_defects(
        &self,
        compact: bool,
    ) -> Result<usize> {
        let mut layers = 0;
        let mut defects = 0;
        for (index, layer) in self.layers.iter().enumerate() {
            let BoundMixer::Attention {
                text_prefill,
                compact_small,
                decode,
                ..
            } = &layer.mixer
            else {
                continue;
            };
            layers += 1;
            ensure!(
                compact_small.is_some() == compact,
                "unexpected MTP cache format"
            );
            let plans = compact_small.as_ref().unwrap_or(text_prefill);
            ensure!(plans.small.len() == 5, "incomplete MTP attention bindings");
            for (row, plan) in plans.small.iter().enumerate() {
                let matches = plan.key_chunk() == decode.key_chunk()
                    && plan.max_parts() == decode.max_parts();
                defects += usize::from(!matches);
                println!(
                    "{} mtp_split layer={index} compact={compact} rows={} verify={}/{} decode={}/{} workspace={} scratch={}",
                    if matches { "PASS" } else { "DEFECT" },
                    row + 1,
                    plan.key_chunk(),
                    plan.max_parts(),
                    decode.key_chunk(),
                    decode.max_parts(),
                    plan.workspace().bytes,
                    self.scratch.len()
                );
            }
        }
        ensure!(layers > 0, "missing MTP attention layers");
        Ok(defects)
    }
}

#[test]
fn workspace_binds_nested_verify_tcmqa_rows() -> Result<()> {
    for round_partial_rope in [false, true] {
        let attention = FullAttentionSpec {
            round_partial_rope,
            hq: 16,
            hkv: 2,
            ..FullAttentionSpec::q38()
        };
        assert_eq!(
            Runtime::verify_workspace(&attention, 8, 4384, true)?.bytes,
            4_631_552
        );
        assert_eq!(
            Runtime::verify_workspace(&attention, 8, 4384, false)?.bytes,
            if cfg!(feature = "rocm") {
                4_631_552
            } else {
                2_385_920
            }
        );
    }

    let spec = crate::model_spec::ModelSpec::qwen(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/q38-config.json"
        )))?,
        &serde_json::json!({}),
    )?;
    for capacity in [256, 320, 2304, 16_832] {
        let required =
            FullAttentionOps::decode_workspace(&FullAttentionSpec::q38(), 5, capacity as u32)?;
        assert_eq!(
            Runtime::verify_workspace(
                &FullAttentionSpec::q38(),
                5,
                capacity,
                Runtime::mtp_decode_split(&spec)
            )?
            .bytes,
            required.bytes
        );
        let allocated =
            Runtime::workspace(&geometry(), 5, capacity, GdnPolicy::P2, (5, false), None)?;
        ensure!(
            required.bytes <= allocated as u64,
            "nested verify workspace {required:?} exceeds allocation {allocated}"
        );
        let mtp = crate::generate::mtp::AttachmentBudget::new(&spec, capacity)?;
        let row_bytes = Runtime::row_bytes(&spec)? + mtp.row_bytes;
        let fixed = Runtime::fixed_bytes(&spec, capacity)? + mtp.fixed_bytes;
        let workspace = |rows| {
            Ok(
                Runtime::workspace(&geometry(), rows, capacity, GdnPolicy::P2, (5, false), None)?
                    + mtp.workspace(rows)?,
            )
        };
        let total = 24usize << 30;
        let request = WorkspaceRequest {
            capacity,
            requested: Some(5),
            free_after_resident: total / 16 + fixed + 5 * row_bytes + workspace(5)?,
            total,
            alignment: 32,
            row_bytes,
            fixed_transient_bytes: fixed,
        };
        let budget = WorkspaceBudget::new(request, workspace, Ok)?;
        assert_eq!(budget.plan.chunk, 5);
        assert_eq!(budget.plan.row_limit, 5);
        assert_eq!(
            budget.planned_transient_bytes + budget.plan.reserve_bytes,
            request.free_after_resident
        );
        assert!(
            WorkspaceBudget::new(
                WorkspaceRequest {
                    free_after_resident: request.free_after_resident - 1,
                    ..request
                },
                workspace,
                Ok,
            )
            .is_err()
        );
        let admitted = WorkspaceBudget::new(
            WorkspaceRequest {
                requested: None,
                free_after_resident: total / 4,
                ..request
            },
            workspace,
            |rows| Ok(default_chunk(rows)),
        )?;
        assert!(admitted.plan.chunk >= 5);
        assert!(admitted.planned_transient_bytes + admitted.plan.reserve_bytes <= total / 4);
        println!(
            "MTP_M5_ADMISSION_PASS capacity={capacity} total={total} free_after_resident={} minimum_free={} chunk={} row_limit={} planned_transient={} reserve={}",
            total / 4,
            request.free_after_resident,
            admitted.plan.chunk,
            admitted.plan.row_limit,
            admitted.planned_transient_bytes,
            admitted.plan.reserve_bytes,
        );
    }
    Ok(())
}

#[test]
fn scan_budget_accounts_for_every_prebound_bucket() -> Result<()> {
    let spec = crate::model_spec::ModelSpec::qwen(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/q38-config.json"
        )))?,
        &serde_json::json!({}),
    )?;
    let work_row_bytes = crate::plan::work_layout::RowWorkSpec::new(&spec)?.row_bytes()?;
    let row_bytes = Runtime::row_bytes(&spec)?;
    let policy = GdnPolicy::P2;
    // (capacity, total, fixed transient bytes, requested rows); the first admission itemizes the
    // FA2 LSE and per-row integer bytes of every row, the second takes the runtime's row bytes.
    let admissions: [(usize, usize, usize, &[usize], bool); 2] = [
        (
            256,
            1 << 30,
            spec.vocab as usize * 2 + 12 + 64 * size_of::<u64>() + 256 * 12,
            &[1, 65, 128],
            true,
        ),
        (
            8192,
            8 << 30,
            Runtime::fixed_bytes(&spec, 8192)?,
            &[512, 513, 1021, 1024, 2048, 4096, 8192],
            false,
        ),
    ];
    for (capacity, total, fixed, rows, itemized) in admissions {
        for &rows in rows {
            let scratch =
                Runtime::workspace(&geometry(), rows, capacity, policy, (5, false), None)?;
            let allocated = if itemized {
                rows * work_row_bytes + rows * 24 * 4 + rows * 12 + fixed + scratch
            } else {
                rows * row_bytes + fixed + scratch
            };
            let request = WorkspaceRequest {
                capacity,
                requested: Some(rows),
                free_after_resident: total / 16 + allocated,
                total,
                alignment: 32,
                row_bytes,
                fixed_transient_bytes: fixed,
            };
            let budget = WorkspaceBudget::new(
                request,
                |r| Runtime::workspace(&geometry(), r, capacity, policy, (5, false), None),
                Ok,
            )?;
            assert_eq!(budget.planned_transient_bytes, allocated);
            if itemized {
                for required in [
                    FullAttentionOps::preprocess_workspace(
                        &FullAttentionSpec::q38(),
                        limits(rows, capacity)?,
                    )?,
                    FullAttentionOps::workspace(&FullAttentionSpec::q38(), limits(1, capacity)?)?,
                    GdnOps::workspace(
                        &crate::plan::op_contract::GdnSpec::q38(),
                        rows as u32,
                        policy,
                    )?,
                    GdnOps::workspace(&crate::plan::op_contract::GdnSpec::q38(), 1, policy)?,
                ] {
                    ensure!(
                        scratch as u64 >= required.bytes,
                        "operator scratch underbudgeted at {rows} rows, capacity {capacity}"
                    );
                }
                assert_eq!(budget.plan.row_limit, rows);
            } else {
                let gdn =
                    policy.workspace(&crate::plan::op_contract::GdnSpec::q38(), rows as u32)?;
                assert!(
                    scratch as u64 >= gdn.bytes,
                    "{rows} rows, capacity {capacity}"
                );
                assert_eq!(budget.plan.chunk, rows);
                assert_eq!(budget.operator_workspace_bytes, scratch);
            }
            // The same request must fail if even one byte of the allocation is missing.
            assert!(
                WorkspaceBudget::new(
                    WorkspaceRequest {
                        free_after_resident: request.free_after_resident - 1,
                        ..request
                    },
                    |r| Runtime::workspace(&geometry(), r, capacity, policy, (5, false), None),
                    Ok,
                )
                .is_err(),
                "{rows} rows, capacity {capacity}"
            );
        }
    }
    Ok(())
}

fn zero_flint_sinks(engine: &mut Engine) -> Result<()> {
    let stream = engine.device.stream.clone();
    let runtime = engine
        .qwen
        .as_mut()
        .context("Flint runtime missing for sink control")?;
    for layer in &mut runtime.layers {
        if let BoundMixer::Flint { sinks, .. } = &mut layer.mixer {
            let zeros = vec![bf16::ZERO; sinks.len()];
            stream.memcpy_htod(&zeros, &mut sinks.slice_mut(..))?;
        }
    }
    stream.synchronize()?;
    Ok(())
}

fn decode_window(
    engine: &mut Engine,
    prefix: &[u32],
    targets: &[u32],
    graph: bool,
) -> Result<Vec<Vec<f32>>> {
    engine.reset()?;
    engine.prefill(prefix, None)?;
    let mut rows = Vec::new();
    for target in targets {
        engine.set_token(*target)?;
        engine.decode(graph, None)?;
        rows.push(engine.decode_logits()?);
    }
    Ok(rows)
}

fn graph_eager_window(
    engine: &mut Engine,
    prefix: &[u32],
    targets: &[u32],
) -> Result<(Vec<Vec<f32>>, u64, u32)> {
    engine.reset()?;
    engine.prefill(prefix, None)?;
    let stream = engine.device.stream.clone();
    let mut checkpoint = crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
        &engine.state,
        &engine.model_spec,
        1,
        &stream,
    )?;
    let mut rows = Vec::new();
    let mut bits = 0u64;
    let mut differing_rows = 0u32;
    for target in targets {
        engine.set_token(*target)?;
        let position = engine.position;
        let saved_position = stream.clone_dtoh(&engine.work.position)?;
        let saved_length = stream.clone_dtoh(&engine.work.length)?;
        let saved_pending = engine.pending_token;
        let saved_committed = engine.committed_prefix_ids.clone();
        let saved_resident_len = engine.resident_ids_len;
        let saved_input_kind = engine.last_input_kind;
        checkpoint.save(&engine.state, &engine.work.token, position, &stream, None)?;
        engine
            .moe_prefill
            .as_ref()
            .context("Flint prefill missing for graph/eager reseed")?
            .reseed_request(
                engine
                    .moe_slots
                    .as_mut()
                    .context("Flint slots missing for graph/eager reseed")?,
            )?;
        engine.refresh_verify_schedule()?;
        engine
            .moe_slots
            .as_mut()
            .context("Flint slots missing for graph/eager freeze")?
            .freeze_probe_admissions()?;
        engine.decode(true, None)?;
        let graph = engine.decode_logits()?;
        checkpoint.restore(&mut engine.state, &mut engine.work.token, &stream)?;
        stream.memcpy_htod(&saved_position, &mut engine.work.position)?;
        stream.memcpy_htod(&saved_length, &mut engine.work.length)?;
        engine.position = position;
        engine.pending_token = saved_pending;
        engine.committed_prefix_ids = saved_committed;
        engine.resident_ids_len = saved_resident_len;
        engine.last_input_kind = saved_input_kind;
        engine.decode(false, None)?;
        let eager = engine.decode_logits()?;
        let row_bits = graph
            .iter()
            .zip(&eager)
            .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
            .count() as u64;
        bits += row_bits;
        if graph
            .iter()
            .zip(&eager)
            .any(|(actual, expected)| actual.to_bits() != expected.to_bits())
        {
            differing_rows += 1;
        }
        rows.push(eager);
    }
    Ok((rows, bits, differing_rows))
}

fn graph_eager_forced_prefix(
    engine: &mut Engine,
    ids: &[u32],
) -> Result<(f64, Vec<Vec<f32>>, u64, u32)> {
    engine.reset()?;
    engine.prefill(&ids[..1], None)?;
    let stream = engine.device.stream.clone();
    let mut checkpoint = crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
        &engine.state,
        &engine.model_spec,
        1,
        &stream,
    )?;
    let mut rows = vec![engine.decode_logits()?];
    let mut total_nll = 0f64;
    let mut bits = 0u64;
    let mut differing_rows = 0u32;
    for target in &ids[1..] {
        let logits = engine.decode_logits()?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let logsumexp = logits
            .iter()
            .map(|value| (value - max).exp())
            .sum::<f32>()
            .ln();
        total_nll += f64::from(max + logsumexp - logits[*target as usize]);
        engine.set_token(*target)?;
        let position = engine.position;
        let saved_position = stream.clone_dtoh(&engine.work.position)?;
        let saved_length = stream.clone_dtoh(&engine.work.length)?;
        let saved_pending = engine.pending_token;
        let saved_committed = engine.committed_prefix_ids.clone();
        let saved_resident_len = engine.resident_ids_len;
        let saved_input_kind = engine.last_input_kind;
        checkpoint.save(&engine.state, &engine.work.token, position, &stream, None)?;
        engine
            .moe_prefill
            .as_ref()
            .context("Flint prefill missing for graph/eager reseed")?
            .reseed_request(
                engine
                    .moe_slots
                    .as_mut()
                    .context("Flint slots missing for graph/eager reseed")?,
            )?;
        engine.refresh_verify_schedule()?;
        engine
            .moe_slots
            .as_mut()
            .context("Flint slots missing for graph/eager freeze")?
            .freeze_probe_admissions()?;
        engine.decode(true, None)?;
        let graph = engine.decode_logits()?;
        checkpoint.restore(&mut engine.state, &mut engine.work.token, &stream)?;
        stream.memcpy_htod(&saved_position, &mut engine.work.position)?;
        stream.memcpy_htod(&saved_length, &mut engine.work.length)?;
        engine.position = position;
        engine.pending_token = saved_pending;
        engine.committed_prefix_ids = saved_committed;
        engine.resident_ids_len = saved_resident_len;
        engine.last_input_kind = saved_input_kind;
        engine.decode(false, None)?;
        let eager = engine.decode_logits()?;
        let row_bits = graph
            .iter()
            .zip(&eager)
            .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
            .count() as u64;
        if row_bits != 0 {
            differing_rows += 1;
        }
        bits += row_bits;
        rows.push(eager);
    }
    Ok((
        total_nll / (ids.len() - 1) as f64,
        rows,
        bits,
        differing_rows,
    ))
}

fn forced_prefix(
    engine: &mut Engine,
    ids: &[u32],
    graph: bool,
    expected: Option<&[Vec<f32>]>,
) -> Result<(f64, Vec<Vec<f32>>, u64, u32)> {
    engine.reset()?;
    engine.prefill(&ids[..1], None)?;
    let mut total_nll = 0f64;
    let mut rows = Vec::new();
    let mut bit_mismatches = 0u64;
    let mut max_ulp = 0u32;
    let read_logits = |engine: &Engine| -> Result<Vec<f32>> { engine.decode_logits() };
    for target in &ids[1..] {
        let logits = read_logits(engine)?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let logsumexp = logits
            .iter()
            .map(|value| (value - max).exp())
            .sum::<f32>()
            .ln();
        total_nll += f64::from(max + logsumexp - logits[*target as usize]);
        if let Some(expected) = expected {
            let row_bits = logits
                .iter()
                .zip(expected[rows.len()].iter())
                .filter(|(actual, reference)| actual.to_bits() != reference.to_bits())
                .count();
            bit_mismatches += u64::try_from(row_bits)?;
            if row_bits != 0 {
                max_ulp += 1;
            }
        }
        rows.push(logits);
        engine.set_token(*target)?;
        engine.decode(graph, None)?;
    }
    let final_logits = read_logits(engine)?;
    if let Some(expected) = expected {
        let row_bits = final_logits
            .iter()
            .zip(expected[rows.len()].iter())
            .filter(|(actual, reference)| actual.to_bits() != reference.to_bits())
            .count();
        bit_mismatches += u64::try_from(row_bits)?;
        if row_bits != 0 {
            max_ulp += 1;
        }
    }
    rows.push(final_logits);
    Ok((
        total_nll / (ids.len() - 1) as f64,
        rows,
        bit_mismatches,
        max_ulp,
    ))
}

#[test]
#[ignore = "GPU window; FF_MODEL, FLYINGFISH_RUNTIME_DIR and FF_FLINT_PASSAGE required"]
fn flint_engine_controls_and_graph_eager_nll_gpu() -> Result<()> {
    use crate::backend::{Backend, Settings};
    use std::{env, fs::File};

    let dir = PathBuf::from(env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let runtime = PathBuf::from(env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?);
    let passage = PathBuf::from(env::var_os("FF_FLINT_PASSAGE").context("passage missing")?);
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let reference_metrics = PathBuf::from(
        env::var_os("FF_FLINT_REFERENCE_METRICS").context("FF_FLINT_REFERENCE_METRICS missing")?,
    );
    let settings = Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: crate::backend::TreeBuilder::Serial,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
    };
    let passage: serde_json::Value =
        serde_json::from_reader(File::open(passage).context("open passage")?)?;
    let mut ids = passage["input_ids"]
        .as_array()
        .context("input_ids missing")?
        .iter()
        .map(|value| value.as_u64().and_then(|value| u32::try_from(value).ok()))
        .collect::<Option<Vec<_>>>()
        .context("invalid passage token id")?;
    ids.truncate(600);
    let reference_document: serde_json::Value =
        serde_json::from_reader(File::open(reference_metrics).context("open reference metrics")?)?;
    let reference_runs = reference_document
        .as_array()
        .cloned()
        .unwrap_or_else(|| vec![reference_document]);
    let reference_nlls = reference_runs
        .iter()
        .map(|reference| {
            reference["metrics"]["per_position_nll"]
                .as_array()
                .context("reference per-position NLL missing")?
                .iter()
                .map(|value| value.as_f64().context("invalid reference per-position NLL"))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        reference_nlls.len() == 4 && reference_nlls.iter().all(|values| values.len() >= 599),
        "expected four measured Flint reference runs"
    );
    let prediction_nll = |rows: &[Vec<f32>], start: usize, end: usize| -> Result<f64> {
        ensure!(
            rows.len() >= end && ids.len() > end,
            "prediction NLL rows={} end={end} differ",
            rows.len()
        );
        let mut total = 0f64;
        for position in start..end {
            let logits = &rows[position];
            let target = ids[position + 1] as usize;
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let logsumexp = logits
                .iter()
                .map(|value| (value - max).exp())
                .sum::<f32>()
                .ln();
            total += f64::from(max + logsumexp - logits[target]);
        }
        Ok(total / (end - start) as f64)
    };
    let mut ring_engine = Backend::calibrate(&dir, 0, 600, Some(520), settings.clone())?
        .context("Flint ring calibration missing")?;
    let ring_ids = &ids[..520];
    let sliding_state = ring_engine.model_spec.layers[3].state_index as usize;
    let ring = ring_engine.state.kv_ring(sliding_state)?;
    ensure!(
        ring_engine.chunk > ring,
        "ring gate chunk={} does not exceed ring={ring}",
        ring_engine.chunk
    );
    ring_engine.trace_layer = 3;
    let mut ring_trace = Trace::default();
    ring_engine.prefill(ring_ids, Some(&mut ring_trace))?;
    let ring_attention = ring_trace.values("prefill.0.debug.mixer_out")?;
    let prefill_logits = ring_engine.decode_logits()?;
    ensure!(
        prefill_logits.iter().all(|value| value.is_finite()),
        "interleaved sliding-ring prefill has nonfinite logits"
    );
    ring_engine.reset()?;
    ring_engine.flint_legacy_overflow_prefill = true;
    let mut legacy_trace = Trace::default();
    ring_engine.prefill(ring_ids, Some(&mut legacy_trace))?;
    let legacy_attention = legacy_trace.values("prefill.0.debug.mixer_out")?;
    ensure!(
        ring_attention.len() == ring_ids.len() * ring_engine.model_spec.q_width as usize
            && legacy_attention.len() == ring_attention.len(),
        "ring control attention extent differs"
    );
    let attention_bits = legacy_attention
        .iter()
        .zip(&ring_attention)
        .filter(|(actual, reference)| actual.to_bits() != reference.to_bits())
        .count();
    let legacy_logits = ring_engine.decode_logits()?;
    let legacy_bits = legacy_logits
        .iter()
        .zip(&prefill_logits)
        .filter(|(actual, reference)| actual.to_bits() != reference.to_bits())
        .count();
    ensure!(
        attention_bits > 0 && legacy_bits > 0,
        "legacy ring-overwrite control does not discriminate: differing_attention={attention_bits} differing_logits={legacy_bits}"
    );
    println!(
        "FLINT_SLIDING_RING_PREFILL chunk={} rows=520 ring={ring} interleaved_finite=true legacy_differing_attention={attention_bits} legacy_differing_logits={legacy_bits} PASS",
        ring_engine.chunk
    );
    drop(ring_engine);

    let mut engine = Backend::calibrate(&dir, 0, 600, None, settings.clone())?
        .context("Flint calibration missing")?;

    let (graph_nll, graph_logits, bit_mismatches, max_ulp) =
        graph_eager_forced_prefix(&mut engine, &ids)?;
    let eager_nll = graph_nll;

    engine.reset()?;
    zero_flint_sinks(&mut engine)?;
    let (sinks_off_nll, _, _, _) = forced_prefix(&mut engine, &ids, true, None)?;
    ensure!(
        (sinks_off_nll - graph_nll).abs() > 0.01 && sinks_off_nll - graph_nll >= 0.001,
        "sinks-off control does not discriminate: candidate={graph_nll} control={sinks_off_nll}"
    );
    drop(engine);
    let window_on_tail = prediction_nll(&graph_logits, 512, 599)?;
    let reference_means = reference_nlls
        .iter()
        .map(|values| values[..599].iter().sum::<f64>() / 599.0)
        .collect::<Vec<_>>();
    let reference_tails = reference_nlls
        .iter()
        .map(|values| values[512..599].iter().sum::<f64>() / 87.0)
        .collect::<Vec<_>>();
    let reference_spread = reference_tails
        .iter()
        .flat_map(|a| reference_tails.iter().map(move |b| (a - b).abs()))
        .fold(0f64, f64::max);
    let tail_tolerance = 0.01f64.max(2.0 * reference_spread);
    for (index, &reference_mean) in reference_means.iter().enumerate() {
        ensure!(
            (graph_nll - reference_mean).abs() <= tail_tolerance,
            "graph NLL differs from reference {index}: graph={graph_nll} reference={reference_mean} tolerance={tail_tolerance}"
        );
    }
    for (index, &reference_tail) in reference_tails.iter().enumerate() {
        ensure!(
            (window_on_tail - reference_tail).abs() <= tail_tolerance,
            "window-on tail NLL differs from reference {index}: on={window_on_tail} reference={reference_tail} tolerance={tail_tolerance}"
        );
    }
    ensure!(
        bit_mismatches == 0 && max_ulp == 0,
        "graph/eager NLL differs: graph={graph_nll} eager={eager_nll} bits={bit_mismatches} max_ulp={max_ulp}"
    );
    println!(
        "FLINT_ENGINE_CONTROLS graph_nll={graph_nll:.9} eager_nll={eager_nll:.9} graph_eager_bits=0 sinks_off_nll={sinks_off_nll:.9} tail_on={window_on_tail:.9} reference_spread={reference_spread:.9} tail_tolerance={tail_tolerance:.9} reference_means={reference_means:?} tail_refs={reference_tails:?} PASS"
    );
    Ok(())
}

#[test]
#[ignore = "GPU window; FF_MODEL, FLYINGFISH_RUNTIME_DIR and FF_FLINT_PASSAGE required"]
fn flint_decode_graph_length_gpu() -> Result<()> {
    use crate::backend::{Backend, Settings};
    use std::{env, fs::File, path::PathBuf};

    let dir = PathBuf::from(env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let runtime = PathBuf::from(env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?);
    let passage = PathBuf::from(env::var_os("FF_FLINT_PASSAGE").context("passage missing")?);
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let settings = Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: crate::backend::TreeBuilder::Serial,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
    };
    let passage: serde_json::Value =
        serde_json::from_reader(File::open(passage).context("open passage")?)?;
    let ids = passage["input_ids"]
        .as_array()
        .context("input_ids missing")?
        .iter()
        .map(|value| value.as_u64().and_then(|value| u32::try_from(value).ok()))
        .collect::<Option<Vec<_>>>()
        .context("invalid passage token id")?;
    let mut engine = Backend::calibrate(&dir, 0, 1100, None, settings.clone())?
        .context("Flint calibration missing")?;
    let compare = |graph: Vec<Vec<f32>>, eager: &[Vec<f32>]| -> (u64, u32) {
        let mut bits = 0u64;
        let mut ulp = 0u32;
        for (actual_row, expected_row) in graph.iter().zip(eager) {
            bits += actual_row
                .iter()
                .zip(expected_row)
                .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
                .count() as u64;
            if actual_row
                .iter()
                .zip(expected_row)
                .any(|(actual, expected)| actual.to_bits() != expected.to_bits())
            {
                ulp += 1;
            }
        }
        (bits, ulp)
    };

    let (eager_512, bits_512, ulp_512) =
        graph_eager_window(&mut engine, &ids[..510], &ids[510..530])?;
    ensure!(
        ulp_512 <= 1,
        "graph/eager decode differs across 512/513: bits={bits_512} max_ulp={ulp_512}"
    );
    let (_eager_1024, bits_1024, ulp_1024) =
        graph_eager_window(&mut engine, &ids[..1020], &ids[1020..1040])?;
    ensure!(
        ulp_1024 <= 1,
        "graph/eager decode differs across 1024: bits={bits_1024} max_ulp={ulp_1024}"
    );

    drop(engine);
    let frozen_spec = crate::model_spec::ModelSpec::read(&dir)?;
    let mut frozen_engine = Engine::load_qwen(
        &dir,
        0,
        1100,
        None,
        settings,
        crate::backend::gpu::engine::SetupMode::Prepare,
        frozen_spec,
    )?;
    frozen_engine.flint_frozen_decode_length = true;
    frozen_engine.finish_flint_calibration(&dir, std::time::Instant::now())?;
    let frozen = decode_window(&mut frozen_engine, &ids[..510], &ids[510..530], true)?;
    let (frozen_bits, frozen_ulp) = compare(frozen, &eager_512);
    ensure!(
        frozen_bits > 0 && frozen_ulp > 1,
        "frozen-length negative control was not detected: bits={frozen_bits} max_ulp={frozen_ulp}"
    );
    println!(
        "FLINT_DECODE_GRAPH_LENGTH rows_512=20 bits_512={bits_512} differing_rows_512={ulp_512} rows_1024=20 bits_1024={bits_1024} differing_rows_1024={ulp_1024} frozen_bits={frozen_bits} frozen_differing_rows={frozen_ulp} PASS"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn nvfp4_gate_settings(runtime: std::path::PathBuf) -> crate::backend::Settings {
    crate::backend::Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: crate::backend::TreeBuilder::Serial,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
    }
}

#[cfg(feature = "cuda")]
fn nvfp4_load_engine(
    dir: &std::path::Path,
    capacity: usize,
    chunk: usize,
    runtime: std::path::PathBuf,
) -> anyhow::Result<super::Engine> {
    let settings = nvfp4_gate_settings(runtime);
    let calibrated = super::Engine::calibrate(dir, 0, capacity, Some(chunk), settings.clone())?;
    anyhow::ensure!(
        calibrated.is_none(),
        "Runner FAIL Qwen35Text calibrate returned engine"
    );
    let engine = super::Engine::load(dir, 0, capacity, Some(chunk), settings)?;
    anyhow::ensure!(
        engine.graph.is_some(),
        "Runner FAIL decode graph not captured"
    );
    Ok(engine)
}

#[cfg(feature = "cuda")]
fn nvfp4_st_bf16(
    st: &safetensors::SafeTensors<'_>,
    name: &str,
    shape: &[usize],
) -> anyhow::Result<Vec<half::bf16>> {
    use anyhow::ensure;
    let t = st.tensor(name)?;
    ensure!(
        t.dtype() == safetensors::Dtype::BF16 && t.shape() == shape,
        "Runner FAIL fixture {name} shape={:?} dtype={:?} expected={shape:?}",
        t.shape(),
        t.dtype()
    );
    Ok(t.data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| half::bf16::from_bits(u16::from_le_bytes(*b)))
        .collect())
}

#[cfg(feature = "cuda")]
fn nvfp4_st_f32(
    st: &safetensors::SafeTensors<'_>,
    name: &str,
    shape: &[usize],
) -> anyhow::Result<Vec<f32>> {
    use anyhow::ensure;
    let t = st.tensor(name)?;
    ensure!(
        t.dtype() == safetensors::Dtype::F32 && t.shape() == shape,
        "Runner FAIL fixture {name} shape={:?} dtype={:?} expected={shape:?}",
        t.shape(),
        t.dtype()
    );
    Ok(t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

#[cfg(feature = "cuda")]
fn nvfp4_st_u32(st: &safetensors::SafeTensors<'_>, name: &str) -> anyhow::Result<Vec<u32>> {
    use anyhow::ensure;
    let t = st.tensor(name)?;
    ensure!(
        t.dtype() == safetensors::Dtype::I64 && t.shape().len() == 1,
        "Runner FAIL fixture {name} shape={:?} dtype={:?}",
        t.shape(),
        t.dtype()
    );
    t.data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| Ok(u32::try_from(i64::from_le_bytes(*b))?))
        .collect()
}

#[cfg(feature = "cuda")]
#[cfg(feature = "cuda")]
fn nvfp4_score_cell(
    cell: &str,
    actual: &[f32],
    reference: &[f32],
    tau: (f64, f64),
) -> anyhow::Result<usize> {
    let (max_abs, rmse) = crate::numerics::verify::max_abs_rmse(cell, actual, reference)?;
    let ok = max_abs <= tau.0 && rmse <= tau.1;
    println!(
        "{} {cell} max_abs={max_abs:.6} tau_max_abs={:.6} rmse={rmse:.6} tau_rmse={:.6}",
        if ok { "PASS" } else { "DEFECT" },
        tau.0,
        tau.1
    );
    Ok(usize::from(!ok))
}

#[cfg(feature = "cuda")]
#[cfg(feature = "cuda")]
fn nvfp4_scale_ws2(
    engine: &mut super::Engine,
    ws2_name: &str,
    factor: f32,
) -> anyhow::Result<[u8; 4]> {
    use crate::backend::gpu::weights::StoredTensor;
    use anyhow::{Context, ensure};
    let s = engine.device.stream.clone();
    let q = engine
        .qwen
        .as_mut()
        .context("Runner FAIL qwen runtime missing")?;
    let StoredTensor::Bytes(slice) = q
        .catalog
        .tensors
        .get_mut(ws2_name)
        .with_context(|| format!("Runner FAIL missing tensor {ws2_name}"))?
    else {
        anyhow::bail!("Runner FAIL {ws2_name} not stored as Bytes");
    };
    let orig_vec = s.clone_dtoh(slice)?;
    ensure!(
        orig_vec.len() == 4,
        "Runner FAIL {ws2_name} byte length != 4"
    );
    let orig: [u8; 4] = [orig_vec[0], orig_vec[1], orig_vec[2], orig_vec[3]];
    let scaled = (f32::from_le_bytes(orig) * factor).to_le_bytes();
    s.memcpy_htod(&scaled, slice)?;
    s.synchronize()?;
    Ok(orig)
}

#[cfg(feature = "cuda")]
fn nvfp4_restore_ws2(
    engine: &mut super::Engine,
    ws2_name: &str,
    orig: [u8; 4],
) -> anyhow::Result<()> {
    use crate::backend::gpu::weights::StoredTensor;
    use anyhow::{Context, ensure};
    let s = engine.device.stream.clone();
    let q = engine
        .qwen
        .as_mut()
        .context("Runner FAIL qwen runtime missing")?;
    let StoredTensor::Bytes(slice) = q
        .catalog
        .tensors
        .get_mut(ws2_name)
        .with_context(|| format!("Runner FAIL missing tensor {ws2_name}"))?
    else {
        anyhow::bail!("Runner FAIL {ws2_name} not stored as Bytes");
    };
    s.memcpy_htod(&orig, slice)?;
    s.synchronize()?;
    let verify = s.clone_dtoh(slice)?;
    ensure!(
        verify.as_slice() == orig,
        "Runner FAIL {ws2_name} restore mismatch"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn nvfp4_run_isolated_layer(
    engine: &mut super::Engine,
    layer: usize,
    m: usize,
    use_token_input: bool,
    h_in: &[half::bf16],
) -> anyhow::Result<Vec<f32>> {
    use crate::backend::{Head, Input, Mask, Step};
    let hidden = engine.model_spec.hidden as usize;
    anyhow::ensure!(
        h_in.len() == m * hidden,
        "Runner FAIL layer input extent mismatch"
    );
    engine.reset()?;
    let pos: Vec<i32> = (0..m as i32).collect();
    engine.inject_moe_test_positions([&pos, &pos, &pos])?;
    let s = engine.device.stream.clone();
    s.memcpy_htod(&[m as i32], &mut engine.work.length)?;
    s.memcpy_htod(h_in, &mut engine.work.x.slice_mut(..m * hidden))?;
    let step = Step {
        rows: m,
        input: if use_token_input {
            Input::Token
        } else {
            Input::Ids
        },
        head: Head::None,
        mask: Mask::Causal,
    };
    engine.run_layer(layer, step, &mut None)?;
    s.synchronize()?;
    Ok(s.clone_dtoh(&engine.work.x.slice(..m * hidden))?
        .into_iter()
        .map(half::bf16::to_f32)
        .collect())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window; FF_H3_IMAGE_PE_MODEL, FF_H3_IMAGE_PE_REF_DIR and FLYINGFISH_RUNTIME_DIR required"]
fn nvfp4_h3_image_pe_layer_and_head_cells_gpu() -> anyhow::Result<()> {
    use super::*;
    use crate::backend::{Head, Input, Mask, Operator, Step};
    use crate::model_spec::Mixer;
    use anyhow::{Context, ensure};
    use std::{env, path::PathBuf};

    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir =
        PathBuf::from(env::var_os("FF_H3_IMAGE_PE_MODEL").context("FF_H3_IMAGE_PE_MODEL missing")?);
    let ref_dir = PathBuf::from(
        env::var_os("FF_H3_IMAGE_PE_REF_DIR").context("FF_H3_IMAGE_PE_REF_DIR missing")?,
    );
    let runtime = PathBuf::from(
        env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let bytes = std::fs::read(ref_dir.join("gate_b_cells.safetensors"))?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;

    let mut engine = nvfp4_load_engine(&dir, 256, 64, runtime.clone())?;
    let hidden = engine.model_spec.hidden as usize;
    let vocab = engine.model_spec.vocab as usize;
    ensure!(
        hidden == 5120
            && vocab == 248_320
            && engine.model_spec.layers[0].mixer == Mixer::Gdn
            && engine.model_spec.layers[3].mixer == Mixer::FullAttention,
        "Runner FAIL unexpected H3-Image-PE geometry"
    );

    let mut defects = 0usize;
    for (layer, prefix, taus) in [
        (
            0usize,
            "l0",
            [
                (1usize, (0.5f64, 0.007_369_748_523_537_401f64)),
                (8usize, (0.5f64, 0.005_263_472_828_650_147f64)),
                (32usize, (1.0f64, 0.010_933_345_252_500_845f64)),
            ],
        ),
        (
            3usize,
            "l3",
            [
                (1usize, (1.0f64, 0.019_613_759_358_206_92f64)),
                (8usize, (0.5f64, 0.014_407_169_116_847_11f64)),
                (32usize, (0.5f64, 0.016_981_050_243_082_985f64)),
            ],
        ),
    ] {
        for (m, tau) in taus {
            let h_in = nvfp4_st_bf16(&st, &format!("{prefix}_in_m{m}"), &[m, hidden])?;
            let h_ref = nvfp4_st_f32(&st, &format!("{prefix}_out_m{m}"), &[m, hidden])?;
            if m == 1 {
                let got_tok = nvfp4_run_isolated_layer(&mut engine, layer, 1, true, &h_in)?;
                defects +=
                    nvfp4_score_cell(&format!("{prefix}_out_m1_token"), &got_tok, &h_ref, tau)?;
            }
            let got_ids = nvfp4_run_isolated_layer(&mut engine, layer, m, false, &h_in)?;
            defects += nvfp4_score_cell(&format!("{prefix}_out_m{m}"), &got_ids, &h_ref, tau)?;
        }
    }

    let s = engine.device.stream.clone();
    let head_taus = [
        (1usize, (0.0625f64, 0.010_989_904_723_567_09f64)),
        (8usize, (0.0625f64, 0.010_930_538_381_105_371f64)),
        (32usize, (0.125f64, 0.012_967_681_312_480_682f64)),
    ];
    for (m, tau) in head_taus {
        let h_in = nvfp4_st_bf16(&st, &format!("head_in_m{m}"), &[m, hidden])?;
        let l_ref = nvfp4_st_f32(&st, &format!("head_logits_m{m}"), &[m, vocab])?;
        engine.reset()?;
        let pos: Vec<i32> = (0..m as i32).collect();
        engine.inject_moe_test_positions([&pos, &pos, &pos])?;
        s.memcpy_htod(&[m as i32], &mut engine.work.length)?;
        s.memcpy_htod(&h_in, &mut engine.work.x.slice_mut(..m * hidden))?;
        let step = Step {
            rows: m,
            input: if m == 1 { Input::Token } else { Input::Ids },
            head: Head::Last,
            mask: Mask::Causal,
        };
        engine.qwen_operator(Operator::Head, 0, step, &mut None)?;
        s.synchronize()?;
        let last_got = engine.read_decode_logits_f32()?;
        let last_ref = &l_ref[(m - 1) * vocab..m * vocab];
        defects += nvfp4_score_cell(&format!("head_last_m{m}"), &last_got, last_ref, tau)?;

        ensure!(
            engine
                .qwen
                .as_ref()
                .context("Runner FAIL qwen runtime missing")?
                .arena
                .is_none(),
            "Runner FAIL chunk=64 NVFP4 engine allocated a materialization arena"
        );
        let head_ref = engine
            .qwen
            .as_ref()
            .context("Runner FAIL qwen runtime missing")?
            .head
            .context("Runner FAIL NVFP4 head missing")?;
        if m == 8 || m == 32 {
            let out_m = s.alloc_zeros::<bf16>(m * vocab)?;
            engine.blas.linear_typed(
                crate::plan::op_contract::ExecutionPhase::Prefill,
                head_ref,
                matrix(&engine.work.n, &s, 0, m, hidden)?,
                &mut TensorMut(matrix(&out_m, &s, 0, m, vocab)?),
            )?;
            s.synchronize()?;
            let got_m: Vec<f32> = s
                .clone_dtoh(&out_m)?
                .into_iter()
                .map(bf16::to_f32)
                .collect();
            defects += nvfp4_score_cell(&format!("head_logits_m{m}"), &got_m, &l_ref, tau)?;
        }
    }

    let ws2_ctrl = "model.language_model.layers.0.mlp.down_proj.weight_scale_2";
    let l0_in_m8 = nvfp4_st_bf16(&st, "l0_in_m8", &[8, hidden])?;
    let l0_ref_m8 = nvfp4_st_f32(&st, "l0_out_m8", &[8, hidden])?;
    let l0_m8_tau = (0.5f64, 0.005_263_472_828_650_147f64);
    let orig_ws2 = nvfp4_scale_ws2(&mut engine, ws2_ctrl, 2.0)?;
    let ctrl_res = nvfp4_run_isolated_layer(&mut engine, 0, 8, false, &l0_in_m8);
    nvfp4_restore_ws2(&mut engine, ws2_ctrl, orig_ws2)?;
    let ctrl_got = ctrl_res?;
    let (ctrl_max_abs, ctrl_rmse) =
        crate::numerics::verify::max_abs_rmse("qwen.nvfp4.l0.ctrl", &ctrl_got, &l0_ref_m8)?;
    let ctrl_detected = ctrl_rmse > 10.0 * l0_m8_tau.1 && ctrl_max_abs > l0_m8_tau.0;
    defects += usize::from(!ctrl_detected);
    println!(
        "{} GATE_B_CONTROL ws2=2.0x max_abs={ctrl_max_abs:.6} rmse={ctrl_rmse:.6} detected={ctrl_detected}",
        if ctrl_detected { "PASS" } else { "DEFECT" }
    );

    let restored_got = nvfp4_run_isolated_layer(&mut engine, 0, 8, false, &l0_in_m8)?;
    defects += nvfp4_score_cell(
        "l0_out_m8_after_restore",
        &restored_got,
        &l0_ref_m8,
        l0_m8_tau,
    )?;

    println!(
        "{} GATE_B_SUMMARY defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "Gate B candidate defects={defects}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window; FF_H3_IMAGE_PE_MODEL, FF_H3_IMAGE_PE_REF_DIR and FLYINGFISH_RUNTIME_DIR required"]
fn nvfp4_h3_image_pe_text_and_t2i_gpu() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::{env, path::PathBuf};

    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir =
        PathBuf::from(env::var_os("FF_H3_IMAGE_PE_MODEL").context("FF_H3_IMAGE_PE_MODEL missing")?);
    let ref_dir = PathBuf::from(
        env::var_os("FF_H3_IMAGE_PE_REF_DIR").context("FF_H3_IMAGE_PE_REF_DIR missing")?,
    );
    let runtime = PathBuf::from(
        env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let bytes = std::fs::read(ref_dir.join("gate_c_text.safetensors"))?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;

    let mut engine = nvfp4_load_engine(&dir, 5120, 512, runtime)?;
    let vocab = engine.model_spec.vocab as usize;
    let mut defects = 0usize;

    let c1_ids = nvfp4_st_u32(&st, "c1_ids")?;
    let c1_ref = nvfp4_st_f32(&st, "c1_logits", &[vocab])?;
    engine.reset()?;
    engine.prefill(&c1_ids, None)?;
    let c1_got = engine.decode_logits()?;
    defects += nvfp4_score_cell(
        "c1_logits",
        &c1_got,
        &c1_ref,
        (0.375f64, 0.071_592_448_053_410_43f64),
    )?;

    let c2_ids = nvfp4_st_u32(&st, "c2_ids")?;
    let c2_ref = nvfp4_st_f32(&st, "c2_logits", &[vocab])?;
    let c2_ref_gen = nvfp4_st_u32(&st, "c2_gen_ids")?;
    let c2_ref_margins = nvfp4_st_f32(&st, "c2_margins", &[16])?;
    let c2_tau = (0.3125f64, 0.062_559_873_842_800_9f64);

    let mut c2_eager_logits = Vec::with_capacity(16);
    let mut c2_eager_ids = Vec::with_capacity(16);
    let mut c2_eager_margins = Vec::with_capacity(16);
    engine.reset()?;
    let mut tok = engine.prefill(&c2_ids, None)?;
    let step0 = engine.decode_logits()?;
    defects += nvfp4_score_cell("c2_logits", &step0, &c2_ref, c2_tau)?;
    c2_eager_margins.push(crate::numerics::verify::top_two("qwen.nvfp4.c2.s0", &step0)?.1);
    c2_eager_logits.push(step0);
    c2_eager_ids.push(tok);
    for _ in 1..16 {
        tok = engine.decode(false, None)?;
        let l = engine.decode_logits()?;
        c2_eager_margins.push(crate::numerics::verify::top_two("qwen.nvfp4.c2", &l)?.1);
        c2_eager_logits.push(l);
        c2_eager_ids.push(tok);
    }

    engine.reset()?;
    let mut g_tok = engine.prefill(&c2_ids, None)?;
    let mut c2_graph_ids = vec![g_tok];
    let mut c2_graph_bits = engine
        .decode_logits()?
        .iter()
        .zip(&c2_eager_logits[0])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    for eager_row in c2_eager_logits.iter().skip(1) {
        g_tok = engine.decode(true, None)?;
        c2_graph_ids.push(g_tok);
        let gl = engine.decode_logits()?;
        c2_graph_bits += gl
            .iter()
            .zip(eager_row)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    let c2_graph_ok = c2_graph_bits == 0 && c2_graph_ids == c2_eager_ids;
    defects += usize::from(!c2_graph_ok);
    let c2_step0_qual =
        c2_ref_margins[0] <= (2.0 * c2_tau.0 as f32) || c2_eager_ids[0] == c2_ref_gen[0];
    defects += usize::from(!c2_step0_qual);
    let c2_text = crate::format::tokenizer::decode(&dir, &c2_eager_ids)?;
    let c2_min_margin = c2_eager_margins
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let c2_zero_margin_steps: Vec<usize> = c2_eager_margins
        .iter()
        .enumerate()
        .filter_map(|(idx, &m)| (m == 0.0).then_some(idx))
        .collect();
    println!(
        "{} c2_decode graph_eager_bits={c2_graph_bits} step0_qual={c2_step0_qual} min_margin={c2_min_margin:.6} zero_margin_steps={c2_zero_margin_steps:?} ids={c2_eager_ids:?} text={c2_text:?}",
        if c2_graph_ok && c2_step0_qual {
            "PASS"
        } else {
            "DEFECT"
        }
    );

    let c3_ids = nvfp4_st_u32(&st, "c3_ids")?;
    let c3_ref_last = nvfp4_st_f32(&st, "c3_last_logits", &[vocab])?;
    let c3_tau = (0.375f64, 0.051_356_795_179_759_065f64);
    let c3_r0_nll = 3.926_017_207_975_613f64;
    let c3_tau_nll = 0.024_222_480_764_762_19f64;

    engine.reset()?;
    engine.prefill(&c3_ids, None)?;
    let c3_prefill_last = engine.decode_logits()?;
    defects += nvfp4_score_cell(
        "c3_last_logits_prefill",
        &c3_prefill_last,
        &c3_ref_last,
        c3_tau,
    )?;

    let (c3_eager_nll, c3_eager_rows, _, _) = forced_prefix(&mut engine, &c3_ids, false, None)?;
    let (c3_graph_nll, _c3_graph_rows, c3_bits, c3_ulp_rows) =
        forced_prefix(&mut engine, &c3_ids, true, Some(&c3_eager_rows))?;
    defects += nvfp4_score_cell(
        "c3_last_logits_forced",
        c3_eager_rows.last().context("Runner FAIL empty c3 rows")?,
        &c3_ref_last,
        c3_tau,
    )?;
    let c3_nll_diff = (c3_graph_nll - c3_r0_nll).abs();
    let c3_ok = c3_bits == 0 && c3_ulp_rows == 0 && c3_nll_diff <= c3_tau_nll;
    defects += usize::from(!c3_ok);
    println!(
        "{} c3_nll eager_nll={c3_eager_nll:.9} graph_nll={c3_graph_nll:.9} r0_nll={c3_r0_nll:.9} abs_diff={c3_nll_diff:.9} tau_nll={c3_tau_nll:.9} graph_eager_bits={c3_bits}",
        if c3_ok { "PASS" } else { "DEFECT" }
    );

    let c4_ids = nvfp4_st_u32(&st, "c4_t2i_ids")?;
    let c4_ref = nvfp4_st_f32(&st, "c4_t2i_logits", &[vocab])?;
    let c4_tau = (1.28125f64, 0.215_598_593_189_485_3f64);
    ensure!(
        c4_ids.len() == 3543,
        "Runner FAIL unexpected c4_t2i_ids length"
    );
    engine.reset()?;
    let mut t2i_tok = engine.prefill(&c4_ids, None)?;
    let c4_got = engine.decode_logits()?;
    defects += nvfp4_score_cell("c4_t2i_logits", &c4_got, &c4_ref, c4_tau)?;
    let mut c4_gen = vec![t2i_tok];
    let mut c4_margins = vec![crate::numerics::verify::top_two("qwen.nvfp4.c4.s0", &c4_got)?.1];
    if !engine.model_spec.eos.contains(&t2i_tok) {
        for _ in 1..1536 {
            t2i_tok = engine.decode(true, None)?;
            let l = engine.decode_logits()?;
            c4_margins.push(crate::numerics::verify::top_two("qwen.nvfp4.c4", &l)?.1);
            c4_gen.push(t2i_tok);
            if engine.model_spec.eos.contains(&t2i_tok) {
                break;
            }
        }
    }
    let hit_eos = c4_gen
        .last()
        .is_some_and(|id| engine.model_spec.eos.contains(id));
    let content_len = c4_gen
        .iter()
        .position(|id| engine.model_spec.eos.contains(id))
        .unwrap_or(c4_gen.len());
    let c4_text = crate::format::tokenizer::decode(&dir, &c4_gen[..content_len])?;
    let parts: Vec<&str> = c4_text.split("</think>").collect();
    let valid_t2i = hit_eos
        && parts.len() == 2
        && !parts[0].trim().is_empty()
        && serde_json::from_str::<serde_json::Value>(parts[1].trim())
            .ok()
            .is_some_and(|v| {
                v.as_object().is_some_and(|obj| {
                    obj.len() == 2
                        && obj
                            .get("expanded_caption")
                            .and_then(|s| s.as_str())
                            .is_some_and(|s| s.len() >= 40)
                        && obj.get("aspect_ratio").and_then(|s| s.as_str()) == Some("1:1")
                })
            });
    let text_vision_calls = engine
        .qwen
        .as_ref()
        .context("Runner FAIL qwen runtime missing")?
        .vision_encode_calls;
    let c4_ok = valid_t2i && text_vision_calls == 0;
    defects += usize::from(!c4_ok);
    let c4_min_margin = c4_margins.iter().copied().fold(f64::INFINITY, f64::min);
    let c4_zero_margin_steps: Vec<usize> = c4_margins
        .iter()
        .enumerate()
        .filter_map(|(idx, &m)| (m == 0.0).then_some(idx))
        .collect();
    let json_tail = parts.get(1).map(|s| s.trim()).unwrap_or("");
    println!(
        "{} c4_t2i gen_len={} hit_eos={hit_eos} valid_json={valid_t2i} vision_calls={text_vision_calls} min_margin={c4_min_margin:.6} zero_margin_steps={c4_zero_margin_steps:?} json={json_tail:?}",
        if c4_ok { "PASS" } else { "DEFECT" },
        c4_gen.len()
    );

    let ws2_ctrl = "lm_head.weight_scale_2";
    let orig_ws2 = nvfp4_scale_ws2(&mut engine, ws2_ctrl, -2.0)?;
    let ctrl_res = (|| -> anyhow::Result<(f64, Vec<f32>)> {
        let (nll, rows, _, _) = forced_prefix(&mut engine, &c3_ids, true, None)?;
        Ok((
            nll,
            rows.last().context("Runner FAIL empty ctrl rows")?.clone(),
        ))
    })();
    nvfp4_restore_ws2(&mut engine, ws2_ctrl, orig_ws2)?;
    let (ctrl_nll, ctrl_last) = ctrl_res?;
    let (ctrl_max_abs, ctrl_rmse) =
        crate::numerics::verify::max_abs_rmse("qwen.nvfp4.c3.ctrl", &ctrl_last, &c3_ref_last)?;
    let ctrl_nll_diff = (ctrl_nll - c3_r0_nll).abs();
    let ctrl_max_ratio = ctrl_max_abs / c3_tau.0;
    let ctrl_rmse_ratio = ctrl_rmse / c3_tau.1;
    let ctrl_nll_ratio = ctrl_nll_diff / c3_tau_nll;
    let ctrl_detected = ctrl_max_abs >= 10.0 * c3_tau.0
        && ctrl_rmse >= 10.0 * c3_tau.1
        && ctrl_nll_diff >= 10.0 * c3_tau_nll;
    defects += usize::from(!ctrl_detected);
    println!(
        "{} GATE_C_CONTROL plant=lm_head_ws2=-2.0x ctrl_nll={ctrl_nll:.9} nll_diff={ctrl_nll_diff:.9} nll_ratio={ctrl_nll_ratio:.2}x max_abs={ctrl_max_abs:.6} max_abs_ratio={ctrl_max_ratio:.2}x rmse={ctrl_rmse:.6} rmse_ratio={ctrl_rmse_ratio:.2}x detected={ctrl_detected}",
        if ctrl_detected { "PASS" } else { "DEFECT" }
    );

    let (restored_nll, _, _, _) = forced_prefix(&mut engine, &c3_ids, true, None)?;
    let restored_ok = (restored_nll - c3_graph_nll).abs() == 0.0;
    defects += usize::from(!restored_ok);
    println!(
        "{} GATE_C_SUMMARY defects={defects} restored_exact={restored_ok}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "Gate C candidate defects={defects}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window; FF_H3_IMAGE_PE_MODEL, FF_H3_IMAGE_PE_REF_DIR, FF_H3_IMAGE_PE_MEDIA_DIR and FLYINGFISH_RUNTIME_DIR required"]
fn nvfp4_h3_image_pe_multimodal_vision_gpu() -> anyhow::Result<()> {
    use crate::media::image::{Processor, decode_image};
    use crate::media::vision_input::ImageGrid;
    use crate::media::vision_input::MultimodalInput;
    use anyhow::{Context, ensure};
    use std::{env, path::PathBuf};

    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir =
        PathBuf::from(env::var_os("FF_H3_IMAGE_PE_MODEL").context("FF_H3_IMAGE_PE_MODEL missing")?);
    let ref_dir = PathBuf::from(
        env::var_os("FF_H3_IMAGE_PE_REF_DIR").context("FF_H3_IMAGE_PE_REF_DIR missing")?,
    );
    let media_dir = PathBuf::from(
        env::var_os("FF_H3_IMAGE_PE_MEDIA_DIR").context("FF_H3_IMAGE_PE_MEDIA_DIR missing")?,
    );
    let runtime = PathBuf::from(
        env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let bytes = std::fs::read(ref_dir.join("gate_d_mm.safetensors"))?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let processor = Processor::load(&dir, None)?.context("Runner FAIL processor missing")?;
    let mut engine = nvfp4_load_engine(&dir, 256, 256, runtime)?;
    let vocab = engine.model_spec.vocab as usize;
    let image_token = engine
        .model_spec
        .vision
        .as_ref()
        .context("Runner FAIL vision spec missing")?
        .image_token;

    struct GateDCase {
        ids: Vec<u32>,
        modality: Vec<u8>,
        pixel_values: Vec<f32>,
        grids: Vec<ImageGrid>,
        ref_logits: Vec<f32>,
        logits: Vec<f32>,
        gen_ids: Vec<u32>,
        text: String,
    }
    let mut defects = 0usize;
    let mut case_outputs: Vec<GateDCase> = Vec::new();

    for (tag, file, tau) in [
        ("img_a", "img_a.png", (1.0f64, 0.204_632_093_203_926_83f64)),
        (
            "img_b",
            "img_b.png",
            (2.140_625f64, 0.211_321_968_926_511_8f64),
        ),
    ] {
        let ref_ids = nvfp4_st_u32(&st, &format!("{tag}__input_ids"))?;
        let ref_mod_u32 = nvfp4_st_u32(&st, &format!("{tag}__mm_token_type_ids"))?;
        let ref_mod: Vec<u8> = ref_mod_u32
            .iter()
            .map(|&v| Ok(u8::try_from(v)?))
            .collect::<anyhow::Result<_>>()?;
        let ref_grid_u32 = nvfp4_st_u32(&st, &format!("{tag}__image_grid_thw"))?;
        ensure!(ref_grid_u32.len() == 3, "Runner FAIL invalid grid_thw");
        let ref_grid = ImageGrid {
            t: ref_grid_u32[0],
            h: ref_grid_u32[1],
            w: ref_grid_u32[2],
        };
        let patches = (ref_grid.t * ref_grid.h * ref_grid.w) as usize;
        let ref_pixels = nvfp4_st_f32(&st, &format!("{tag}__pixel_values_fp32"), &[patches, 1536])?;
        let ref_logits = nvfp4_st_f32(&st, &format!("{tag}__logits"), &[vocab])?;
        let ref_gen = nvfp4_st_u32(&st, &format!("{tag}__gen_ids"))?;
        let ref_margins = nvfp4_st_f32(&st, &format!("{tag}__margins"), &[32])?;

        let mut unexpanded = Vec::new();
        let mut seen_image = false;
        for (&id, &m) in ref_ids.iter().zip(&ref_mod) {
            if m == 1 {
                ensure!(id == image_token, "Runner FAIL modality/token mismatch");
                if !seen_image {
                    unexpanded.push(image_token);
                    seen_image = true;
                }
            } else {
                unexpanded.push(id);
            }
        }

        let png_bytes = std::fs::read(media_dir.join(file))?;
        let rgb = decode_image(&png_bytes, Some("image/png"))?;
        let packed = processor.prepare_rgb(&rgb)?;
        let (expanded_ids, prepared) =
            processor.expand(&unexpanded, vec![packed], Vec::new(), 256)?;
        ensure!(
            expanded_ids == ref_ids
                && prepared.modality_ids == ref_mod
                && prepared.grids == [ref_grid],
            "Runner FAIL processor expand mismatch for {tag}"
        );
        let (pix_max_abs, _) = crate::numerics::verify::max_abs_rmse(
            "qwen.nvfp4.pixels",
            &prepared.pixel_values,
            &ref_pixels,
        )?;
        ensure!(
            pix_max_abs <= 1e-5,
            "Runner FAIL processor pixel_values mismatch for {tag}: max_abs={pix_max_abs}"
        );

        let mm_input = prepared.input(&expanded_ids);
        engine.reset()?;
        let mut tok = engine.prefill_multimodal(&mm_input, None)?;
        let calls_eager = engine
            .qwen
            .as_ref()
            .context("Runner FAIL qwen runtime missing")?
            .vision_encode_calls;
        let got_logits = engine.decode_logits()?;
        defects += nvfp4_score_cell(&format!("{tag}__logits"), &got_logits, &ref_logits, tau)?;

        let mut eager_logits = vec![got_logits.clone()];
        let mut eager_gen = vec![tok];
        let mut eager_margins =
            vec![crate::numerics::verify::top_two(&format!("qwen.nvfp4.{tag}.s0"), &got_logits)?.1];
        for _ in 1..32 {
            tok = engine.decode(false, None)?;
            let l = engine.decode_logits()?;
            eager_margins
                .push(crate::numerics::verify::top_two(&format!("qwen.nvfp4.{tag}"), &l)?.1);
            eager_logits.push(l);
            eager_gen.push(tok);
        }

        engine.reset()?;
        let mut g_tok = engine.prefill_multimodal(&mm_input, None)?;
        let calls_graph = engine
            .qwen
            .as_ref()
            .context("Runner FAIL qwen runtime missing")?
            .vision_encode_calls;
        let mut graph_gen = vec![g_tok];
        let mut graph_bits = engine
            .decode_logits()?
            .iter()
            .zip(&eager_logits[0])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        for eager_row in eager_logits.iter().skip(1) {
            g_tok = engine.decode(true, None)?;
            graph_gen.push(g_tok);
            let gl = engine.decode_logits()?;
            graph_bits += gl
                .iter()
                .zip(eager_row)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }

        let step0_qual = ref_margins[0] <= (2.0 * tau.0 as f32) || eager_gen[0] == ref_gen[0];
        let calls_ok = calls_eager == 1 && calls_graph == 1;
        let graph_ok = graph_bits == 0 && graph_gen == eager_gen;
        let decoded_text = crate::format::tokenizer::decode(&dir, &eager_gen)?;
        let text_ok = !decoded_text.trim().is_empty();
        let case_ok = calls_ok && graph_ok && step0_qual && text_ok;
        defects += usize::from(!case_ok);
        let min_margin = eager_margins.iter().copied().fold(f64::INFINITY, f64::min);
        let exact_prefix = eager_gen
            .iter()
            .zip(&ref_gen)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "{} {tag}_mm vision_calls={calls_eager},{calls_graph} graph_eager_bits={graph_bits} step0_qual={step0_qual} exact_prefix={exact_prefix}/32 min_margin={min_margin:.6} text={decoded_text:?}",
            if case_ok { "PASS" } else { "DEFECT" }
        );
        case_outputs.push(GateDCase {
            ids: expanded_ids,
            modality: prepared.modality_ids,
            pixel_values: prepared.pixel_values,
            grids: prepared.grids,
            ref_logits,
            logits: got_logits,
            gen_ids: eager_gen,
            text: decoded_text,
        });
    }

    let case_a = &case_outputs[0];
    let case_b = &case_outputs[1];
    let (two_max_abs, two_rmse) = crate::numerics::verify::max_abs_rmse(
        "qwen.nvfp4.ab.logits",
        &case_a.logits,
        &case_b.logits,
    )?;
    let two_media_ok = two_max_abs > 3.0 * 1.0
        && two_rmse > 3.0 * 0.204_632_093_203_926_83
        && case_a.gen_ids != case_b.gen_ids
        && case_a.text != case_b.text;
    defects += usize::from(!two_media_ok);
    println!(
        "{} GATE_D_TWO_MEDIA max_abs={two_max_abs:.6} rmse={two_rmse:.6} distinct_gen={} distinct_text={}",
        if two_media_ok { "PASS" } else { "DEFECT" },
        case_a.gen_ids != case_b.gen_ids,
        case_a.text != case_b.text
    );

    let s = engine.device.stream.clone();
    let orig_norm = {
        let norm_slice = engine
            .weights
            .norm
            .as_ref()
            .context("Runner FAIL final norm missing")?;
        s.clone_dtoh(norm_slice)?
    };
    let flipped_norm: Vec<half::bf16> = orig_norm
        .iter()
        .map(|w| half::bf16::from_f32(-2.0 - w.to_f32()))
        .collect();
    {
        let norm_slice = engine
            .weights
            .norm
            .as_mut()
            .context("Runner FAIL final norm missing")?;
        s.memcpy_htod(&flipped_norm, norm_slice)?;
        s.synchronize()?;
    }
    let ctrl_mm_input = MultimodalInput {
        audio: &[],
        input_ids: &case_a.ids,
        modality_ids: &case_a.modality,
        pixel_values: &case_a.pixel_values,
        grids: &case_a.grids,
    };
    let ctrl_res = (|| -> anyhow::Result<(u32, Vec<f32>)> {
        engine.reset()?;
        let tok = engine.prefill_multimodal(&ctrl_mm_input, None)?;
        let logits = engine.decode_logits()?;
        Ok((tok, logits))
    })();
    {
        let norm_slice = engine
            .weights
            .norm
            .as_mut()
            .context("Runner FAIL final norm missing")?;
        s.memcpy_htod(&orig_norm, norm_slice)?;
        s.synchronize()?;
        let verify = s.clone_dtoh(norm_slice)?;
        ensure!(
            verify
                .iter()
                .zip(&orig_norm)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "Runner FAIL final norm restore mismatch"
        );
    }
    let (ctrl_tok, ctrl_logits) = ctrl_res?;
    let tau_a = (1.0f64, 0.204_632_093_203_926_83f64);
    let (ctrl_max_abs, ctrl_rmse) = crate::numerics::verify::max_abs_rmse(
        "qwen.nvfp4.ctrl.logits",
        &ctrl_logits,
        &case_a.ref_logits,
    )?;
    let ctrl_max_ratio = ctrl_max_abs / tau_a.0;
    let ctrl_rmse_ratio = ctrl_rmse / tau_a.1;
    let ctrl_ok = ctrl_max_abs >= 10.0 * tau_a.0
        && ctrl_rmse >= 10.0 * tau_a.1
        && ctrl_tok != case_a.gen_ids[0];
    defects += usize::from(!ctrl_ok);
    println!(
        "{} GATE_D_CONTROL plant=final_norm_neg max_abs={ctrl_max_abs:.6} max_abs_ratio={ctrl_max_ratio:.2}x rmse={ctrl_rmse:.6} rmse_ratio={ctrl_rmse_ratio:.2}x distinct_step0={}",
        if ctrl_ok { "PASS" } else { "DEFECT" },
        ctrl_tok != case_a.gen_ids[0]
    );

    engine.reset()?;
    let restored_tok = engine.prefill_multimodal(&ctrl_mm_input, None)?;
    let restored_logits = engine.decode_logits()?;
    let restored_bits = restored_logits
        .iter()
        .zip(&case_a.logits)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let restored_ok = restored_bits == 0 && restored_tok == case_a.gen_ids[0];
    defects += usize::from(!restored_ok);

    println!(
        "{} GATE_D_SUMMARY defects={defects} restored_exact={restored_ok}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "Gate D candidate defects={defects}");
    Ok(())
}

#[cfg(feature = "cuda")]
mod glm;

#[test]
#[cfg(feature = "cuda")]
fn single_row_head_preserves_speculative_plans() {
    use crate::backend::gpu::engine::SetupMode;
    use crate::backend::setup::DeviceArchitecture::Cuda;
    use crate::model_spec::Architecture::Qwen35Text;
    let eligible = |sm, mode, draft, resident| {
        super::load::qualify_head(&Cuda(sm), Qwen35Text, mode, draft, resident)
    };
    for mode in [SetupMode::Prepare, SetupMode::Ready] {
        assert!(eligible(121, mode, false, true));
        assert!(!eligible(121, mode, true, true));
        assert!(!eligible(121, mode, false, false));
        for sm in [75, 80, 86, 89, 90, 120] {
            assert!(!eligible(sm, mode, false, true));
        }
    }
    let mtp = SetupMode::Mtp { verify_rows: 4 };
    assert!(!eligible(121, mtp, false, true));
}

#[test]
fn gemma4_and_embedding_gemma2_reject_fp16_stored_half_arch() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    use crate::model_spec::Architecture;
    let sm75 = DeviceArchitecture::Cuda(75);
    for (model, label) in [
        (Architecture::Gemma4, "Gemma4"),
        (Architecture::EmbeddingGemma2, "EmbeddingGemma2"),
        (Architecture::Glm5Next, "Glm5Next"),
    ] {
        let err = super::load::check_qwen_path_arch(&sm75, model)
            .expect_err("sm75 must be rejected for Gemma4/EmbeddingGemma2/Glm5Next");
        let msg = format!("{err:#}");
        ensure!(
            msg.contains(label) && msg.contains(&sm75.to_string()),
            "unexpected {label} arch error: {msg}"
        );
        super::load::check_qwen_path_arch(&DeviceArchitecture::Cuda(80), model)?;
        super::load::check_qwen_path_arch(&DeviceArchitecture::Cuda(89), model)?;
        super::load::check_qwen_path_arch(&DeviceArchitecture::Hip("gfx1100".into()), model)?;
    }
    super::load::check_qwen_path_arch(&sm75, Architecture::Qwen3)?;
    super::load::check_qwen_path_arch(&sm75, Architecture::Qwen35Text)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn flint_qknorm_rope_fp16_fault_controls_gpu() -> Result<()> {
    use super::mixer::FlintQkNormArgs;
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::testing::physical_half;

    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let (q_heads, kv_heads, dim, capacity) = (32usize, 4usize, 128usize, 4usize);
    let q_width = q_heads * dim;
    let kv_width = kv_heads * dim;
    let rope_module = Some(cubin::module(&device.ctx, "rope")?);
    let fault = crate::backend::gpu::ops::common::fp16_fault(
        &device.ctx,
        rope_module.as_ref().context("rope module")?,
        "Flint QK-norm RoPE",
    )?;
    let mut q_norm_buf = s.clone_htod(&vec![physical_half(1.0, fp16); dim])?;
    let k_norm_buf = s.clone_htod(&vec![physical_half(1.0, fp16); dim])?;
    let mut tensors = std::collections::BTreeMap::new();
    tensors.insert(
        "l0.self_attn.softmax_offset".to_owned(),
        crate::backend::gpu::weights::StoredTensor::Bf16(s.alloc_zeros::<bf16>(q_heads)?),
    );
    let catalog = crate::backend::gpu::weights::WeightCatalog {
        dense: None,
        classic: None,
        linear_format: crate::model_spec::LinearFormat::Bf16,
        tensors,
        manifest: crate::format::checkpoint::TensorManifest {
            entries: Default::default(),
            resident_bytes: 0,
        },
        bytes: 0,
        upload_content_sha256: None,
        upload_hashed_bytes: None,
        load_wall_ms: 0.0,
    };
    let mixer =
        Runtime::new_flint_mixer(&rope_module, Some(&fault), &catalog, "l0.", s, &|name| {
            if name == "self_attn.q_norm.weight" {
                view(&q_norm_buf, s, 0, [dim as u32], [1])
            } else {
                view(&k_norm_buf, s, 0, [dim as u32], [1])
            }
        })?;
    let mut qkv = s.alloc_zeros::<bf16>(q_width + 2 * kv_width)?;
    let mut k = s.alloc_zeros::<bf16>(kv_heads * capacity * dim)?;
    let mut v = s.alloc_zeros::<bf16>(kv_heads * capacity * dim)?;
    let position = s.clone_htod(&[0i32])?;
    let mut run = |use_rope: bool, q_val: f32, gain: f32| -> Result<()> {
        let mut qkv_h = vec![physical_half(0.0, fp16); q_width + 2 * kv_width];
        qkv_h[0] = physical_half(q_val, fp16);
        s.memcpy_htod(&qkv_h, &mut qkv)?;
        s.memcpy_htod(&vec![physical_half(gain, fp16); dim], &mut q_norm_buf)?;
        mixer.launch_flint_qknorm(
            s,
            FlintQkNormArgs {
                qkv: &mut qkv,
                k: &mut k,
                v: &mut v,
                position: &position,
                use_rope,
                dims: [
                    -1,
                    1,
                    q_heads as i32,
                    kv_heads as i32,
                    dim as i32,
                    capacity as i32,
                    0,
                ],
                theta_eps: [10000.0, 1e-6],
                strides: [
                    q_width as u64,
                    q_width as u64,
                    kv_width as u64,
                    (q_width + kv_width) as u64,
                ],
            },
        )
    };
    for use_rope in [true, false] {
        run(use_rope, 1.0, 1.0)?;
        for (label, q_val, gain) in [
            ("pos_overflow", 1.0f32, 8192.0f32),
            ("neg_overflow", -1.0, 8192.0),
            ("nan", f32::NAN, 1.0),
        ] {
            let res = run(use_rope, q_val, gain);
            if fp16 {
                let err = res.expect_err("Flint QK-norm FP16 store fault escaped");
                ensure!(
                    format!("{err:#}").contains("Flint QK-norm RoPE"),
                    "use_rope={use_rope} {label} error missing Flint QK-norm RoPE: {err:#}"
                );
            } else {
                res?;
            }
        }
        run(use_rope, 1.0, 1.0)?;
    }
    s.synchronize()?;
    Ok(())
}

#[test]
fn embed_dispatch_skips_only_preloaded_and_rejects_empty_table() -> Result<()> {
    assert!(!super::operator::should_launch_embed(true, false)?);
    assert!(!super::operator::should_launch_embed(true, true)?);
    assert!(super::operator::should_launch_embed(false, true)?);
    let err = super::operator::should_launch_embed(false, false)
        .expect_err("empty embedding table without embed_source must fail");
    assert!(format!("{err:#}").contains("embedding table is empty"));
    Ok(())
}
