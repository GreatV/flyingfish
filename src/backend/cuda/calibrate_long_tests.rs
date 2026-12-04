use super::*;

#[test]
#[cfg(feature = "cuda")]
fn uniform_attention_error_maps_query_heads_to_kv_heads() {
    let c = Config {
        model_type: "llama".into(),
        hidden_size: 2048,
        intermediate_size: 8192,
        num_hidden_layers: 1,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 128,
        vocab_size: 128,
        max_position_embeddings: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        rope_scaling: None,
        hidden_act: "silu".into(),
        tie_word_embeddings: false,
        torch_dtype: "bfloat16".into(),
        eos_token_id: vec![1],
        attention_bias: false,
        mlp_bias: false,
    };
    let expected: Vec<_> = (0..c.num_key_value_heads)
        .flat_map(|head| vec![f64::from(head as u32); c.head_dim])
        .collect();
    let actual: Vec<_> = (0..c.num_attention_heads)
        .flat_map(|head| vec![bf16::from_f32(head as f32); c.head_dim])
        .collect();
    let (max_error, _) = uniform_attention_error(
        &c,
        actual.iter().map(|v| v.to_f32()),
        &expected,
        c.head_dim,
        1,
        1.0,
    );
    assert_eq!(max_error, 14.0);
    let fine = half::f16::from_bits(0x3c01).to_f32();
    let (max_error, _) = uniform_attention_error(
        &c,
        std::iter::repeat_n(fine, c.hidden_size),
        &vec![1.0; c.kv_dim()],
        c.head_dim,
        1,
        1.0,
    );
    assert_eq!(max_error, 1.0 / 1024.0);
}

#[test]
fn expert_cells_guard_capacity_inputs() -> Result<()> {
    use crate::experts::{catalogue::ExpertGeometry, plan::ServiceCell};
    for limit in 0..=17 {
        let measured = registration_extent(17, |slots| Ok((slots <= limit).then_some(slots)))?;
        assert_eq!(measured.map(|(slots, _)| slots).unwrap_or(0), limit);
        assert!(measured.is_none_or(|(slots, value)| slots == value));
    }
    let mut attempts = 0;
    assert_eq!(
        registration_extent(17, |_| {
            attempts += 1;
            Ok(Some(()))
        })?,
        Some((17, ()))
    );
    assert_eq!(attempts, 1);
    assert!(registration_extent::<()>(0, |_| panic!("zero extent must not register"))?.is_none());
    assert!(registration_extent::<()>(17, |_| anyhow::bail!("register failed")).is_err());
    println!(
        "PASS host_registration_search maximum_slots=17 exact_limits=0..17 fatal_error=propagated"
    );
    let mut bytes: Vec<u8> = (0..4096).map(|index| (index % 251) as u8).collect();
    check_expert_transfer(&bytes)?;
    bytes[2048] ^= 1;
    assert!(check_expert_transfer(&bytes).is_err());
    let key = CacheKey {
        device_uuid: "fixture".into(),
        driver_version: "fixture".into(),
        binary_version: "fixture".into(),
        cublaslt_version: 130201,
    };
    #[cfg(feature = "rocm")]
    {
        let mut long = key.clone();
        long.driver_version = "identity".repeat(128);
        let path = expert_cache_path(Path::new(""), &long, "0123456789abcdef");
        assert!(path.as_os_str().len() < 255);
        long.driver_version.push('1');
        assert_ne!(
            path,
            expert_cache_path(Path::new(""), &long, "0123456789abcdef")
        );
    }
    #[cfg(feature = "cuda")]
    assert_eq!(
        expert_cache_path(Path::new(""), &key, "0123456789abcdef"),
        PathBuf::from(format!("experts-v4-{}-0123456789abcdef.json", key.tag()))
    );
    let host = ExpertHost {
        cpu: "fixture".into(),
        isa: "fixture".into(),
        affinity: "0-1".into(),
        threads: 2,
        llc_bytes: 128,
    };
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 8,
        hidden: 16,
        intermediate: 8,
        top_k: 2,
    };
    let slot_bytes = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &geometry,
    )?
    .slot_bytes();
    let mut cache = ExpertCache {
        schema: 4,
        form: Form::Lane16,
        expert_format: crate::model_spec::ExpertFormat::Bf16,
        slot_bytes,
        key: key.clone(),
        peer_key: None,
        host: host.clone(),
        geometry,
        copy_engines: 2,
        ring_experts: host.ring_experts(&geometry, slot_bytes)?,
        host_registration_bytes: 16 * slot_bytes,
        host_registration_seconds: [0.001; 3],
        transfers: [768, 1536]
            .map(|bytes| ExpertTransfer {
                bytes,
                h2d_seconds: [0.001; 5],
                d2h_seconds: [0.002; 5],
            })
            .into(),
        peer_transfers: Vec::new(),
        service: [1, 2]
            .into_iter()
            .flat_map(|workers| {
                EXPERT_SERVICE_ROWS.into_iter().flat_map(move |rows| {
                    [1, 2].into_iter().map(move |experts| ServiceCell {
                        workers,
                        rows,
                        experts,
                        seconds: 0.001,
                    })
                })
            })
            .collect(),
    };
    let serialized = serde_json::to_vec(&cache)?;
    let decoded: ExpertCache = serde_json::from_slice(&serialized)?;
    assert_eq!(decoded.form, Form::Lane16);
    let bf16 = crate::model_spec::ExpertFormat::Bf16;
    let mismatch = decoded
        .check(&key, None, &host, &geometry, bf16, Form::Lane8)
        .err()
        .context("mismatched expert calibration form accepted")?;
    assert!(format!("{mismatch:#}").contains("expert calibration form"));
    let measured = cache.check(&key, None, &host, &geometry, bf16, Form::Lane16)?;
    cache.host_registration_bytes = 0;
    cache.host_registration_seconds = [0.001, 0.0, 0.0];
    assert_eq!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)?
            .host_registration_bytes,
        0
    );
    cache.host_registration_bytes = 16 * slot_bytes;
    cache.host_registration_seconds = [0.001; 3];
    let mut invalid_registration = serde_json::to_value(&cache)?;
    invalid_registration["host_registration_bytes"] = serde_json::json!(u64::MAX);
    let invalid_registration: ExpertCache = serde_json::from_value(invalid_registration)?;
    assert!(
        invalid_registration
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    assert_eq!(measured.host_registration_bytes, 16 * slot_bytes);
    for seconds in [[f64::NAN, 0.001, 0.001], [0.001, 0.0, 0.001]] {
        cache.host_registration_seconds = seconds;
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
    }
    cache.host_registration_seconds = [0.001; 3];
    cache.expert_format = crate::model_spec::ExpertFormat::Fp8W8a16;
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.expert_format = crate::model_spec::ExpertFormat::Bf16;
    cache.slot_bytes += 16;
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.slot_bytes = slot_bytes;
    assert_eq!(measured.h2d_bytes_per_second, 768000.0);
    assert_eq!(measured.d2h_bytes_per_second, 384000.0);
    assert_eq!(measured.copy_engines, 2);
    assert_eq!(measured.service.seconds(1, 1, 1)?, 0.001);
    assert_eq!(measured.service.seconds(64, 1, 1)?, 0.001);
    let large = cache.service.iter().position(|c| c.rows == 64).unwrap();
    let cell = cache.service.remove(large);
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.service.insert(large, cell);
    cache.transfers[0].d2h_seconds[0] = f64::NAN;
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.transfers[0].d2h_seconds[0] = 0.0;
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.transfers[0].d2h_seconds[0] = 0.002;
    cache.service[0].experts = 2;
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.service[0].experts = 1;
    cache.copy_engines = 0;
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.copy_engines = 2;
    cache.host.affinity = "2-3".into();
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.host = host.clone();
    cache.geometry.hidden += 4;
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.geometry = geometry;
    cache.key.binary_version = "changed".into();
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.key = key.clone();
    cache.transfers[0].bytes -= 1;
    assert!(
        cache
            .check(&key, None, &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.transfers[0].bytes += 1;
    cache.peer_key = Some(key.clone());
    assert!(
        cache
            .check(&key, Some(&key), &host, &geometry, bf16, Form::Lane16)
            .is_err()
    );
    cache.peer_transfers = PEER_TRANSFER_BYTES
        .map(|bytes| ExpertTransfer {
            bytes,
            h2d_seconds: [0.001; 5],
            d2h_seconds: [0.002; 5],
        })
        .into();
    let peer_measured = cache.check(&key, Some(&key), &host, &geometry, bf16, Form::Lane16)?;
    assert_eq!(peer_measured.peer_transfers.len(), 3);
    Ok(())
}

#[test]
#[ignore = "requires exclusive CUDA calibration"]
#[cfg(feature = "cuda")]
fn expert_setup_smoke_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let untimed_begin = device
        .upload
        .record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
    let untimed_end = device
        .upload
        .record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
    let untimed_error = untimed_begin
        .elapsed_ms(&untimed_end)
        .expect_err("untimed events produced elapsed time");
    ensure!(
        untimed_error.0 == sys::cudaError_enum::CUDA_ERROR_INVALID_HANDLE,
        "untimed expert transfer events returned {untimed_error:?}, expected CUDA_ERROR_INVALID_HANDLE"
    );
    println!("PASS expert_setup_event_control untimed=CUDA_ERROR_INVALID_HANDLE");
    measure_expert_transfer(&device, 4096)?;
    let host = ExpertHost::read()?;
    let cells = crate::cpu::expert_ffn::measure_service_table(
        crate::cpu::expert_ffn::Shape::new(16, 8)?,
        12,
        &[1],
        &[1],
        &[1],
        crate::model_spec::ExpertFormat::Bf16,
        Form::Lane8,
    )?;
    let table = crate::experts::plan::ServiceTable::new(&host.isa, cells)?;
    ensure!(
        table.seconds(1, 1, 1)? > 0.0,
        "invalid CPU smoke service time"
    );
    println!(
        "PASS expert_setup_smoke transfer_bytes=4096 directions=2 CPU_cells=1 host={}",
        serde_json::to_string(&host)?
    );
    Ok(())
}

#[test]
#[ignore = "requires exclusive CUDA calibration and an empty runtime directory"]
#[cfg(feature = "cuda")]
fn expert_setup_measurements_gpu() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let runtime = runtime_dir(&runtime, &model, true)?;
    ensure!(
        std::fs::read_dir(&runtime)?.next().is_none(),
        "expert measurement gate runtime directory must be empty: {}",
        runtime.display()
    );
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    let geometry = crate::experts::catalogue::ExpertGeometry::from_model(&spec)?;
    let slot_bytes = crate::experts::catalogue::ExpertLayout::new(
        spec.expert_format.context("MoE expert_format missing")?,
        &geometry,
    )?
    .slot_bytes();
    super::super::engine::Engine::calibrate(
        &model,
        0,
        32,
        None,
        crate::backend::Settings {
            tree_builder: crate::backend::TreeBuilder::Waves,
            spec_budget: crate::backend::SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            prefix_cache: false,
            device_budget_gib: None,
            kv_format: crate::kv::KvFormat::Bf16,
            runtime_dir: Some(runtime.clone()),
        },
    )?;
    let entries = std::fs::read_dir(&runtime)?.collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        entries.len() == 1,
        "expert measurement gate wrote {} files",
        entries.len()
    );
    let path = entries[0].path();
    let bytes = std::fs::read(&path)?;
    let modified = std::fs::metadata(&path)?.modified()?;
    let device = Device::new(0)?;
    let peer = device.peer()?;
    let measured: ExpertCache = serde_json::from_slice(&bytes)?;
    let measured = measured.check(
        &device.key,
        peer.as_ref().map(|p| &p.key),
        &ExpertHost::read()?,
        &geometry,
        spec.expert_format.context("MoE expert_format missing")?,
        Form::Lane8,
    )?;
    let reader = super::super::closure::Closure::new(false, "calibrate".into());
    let reused = load_experts(
        &device,
        &runtime,
        geometry,
        spec.expert_format.context("MoE expert_format missing")?,
        Form::Lane8,
        &reader,
    )?;
    assert_eq!(measured.h2d_bytes_per_second, reused.h2d_bytes_per_second);
    assert_eq!(measured.d2h_bytes_per_second, reused.d2h_bytes_per_second);
    assert_eq!(measured.copy_engines, reused.copy_engines);
    assert_eq!(
        measured.host_registration_bytes,
        reused.host_registration_bytes
    );
    assert_eq!(measured.service, reused.service);
    assert_eq!(std::fs::read(&path)?, bytes);
    assert_eq!(std::fs::metadata(&path)?.modified()?, modified);
    let (device_free, device_total) = device.ctx.mem_get_info()?;
    let available = crate::backend::setup::host_memory(Path::new("/"))?;
    let copies = measured.copy_engines.min(2);
    let reserves = crate::experts::plan::Reserves {
        device_fixed_bytes: device_total as u64 / 16,
        host_fixed_bytes: available / 16,
        residual_row_bytes: 0,
        normalized_row_bytes: 0,
        contribution_row_bytes: 0,
        done_row_bytes: 0,
        route_row_bytes: 0,
        prefill_staging_slots: copies,
        disk_ring_slots: copies,
    };
    let capacity = crate::experts::plan::capacity(
        &crate::experts::plan::PlanInputs {
            geometry,
            layout: crate::experts::catalogue::ExpertLayout::new(
                spec.expert_format.context("MoE expert_format missing")?,
                &geometry,
            )?,
            device_free_bytes: device_free as u64,
            host_available_bytes: available,
            h2d_bytes_per_second: measured.h2d_bytes_per_second,
            d2h_bytes_per_second: measured.d2h_bytes_per_second,
            copy_engines: measured.copy_engines,
            disk_readers: copies,
            host_registration_bytes: measured.host_registration_bytes,
            service: &measured.service,
            reserves: &reserves,
            span_rows: 1,
            wave_rows: 1,
        },
        1,
    )?;
    println!(
        "PASS expert_setup_capacity_probe {}",
        serde_json::json!({"pinned":capacity.pinned,"geometry":geometry,
            "slot_bytes":slot_bytes,"registered_bytes":measured.host_registration_bytes,
            "host_blocks":capacity.host_blocks,"spare_blocks":capacity.spare_blocks,
            "disk_bytes":capacity.disk_bytes,"device_free_bytes":device_free,
            "device_fixed_bytes":reserves.device_fixed_bytes,
            "host_available_bytes":available,"host_fixed_bytes":reserves.host_fixed_bytes,
            "prefill_staging_slots":copies,"disk_ring_slots":copies,
            "span_rows":1,"wave_rows":1,"admission_cap":1,
            "scope":"calibration capacity probe; model weights and inference workspace not loaded"})
    );
    let mut invalid: ExpertCache = serde_json::from_slice(&bytes)?;
    invalid.form = Form::Lane16;
    std::fs::write(&path, serde_json::to_vec(&invalid)?)?;
    let wrong_form = load_experts(
        &device,
        &runtime,
        geometry,
        spec.expert_format.context("MoE expert_format missing")?,
        Form::Lane8,
        &reader,
    );
    let error = wrong_form
        .err()
        .context("mismatched calibration form accepted at load")?;
    ensure!(
        format!("{error:#}").contains("expert calibration form"),
        "unexpected calibration error: {error:#}"
    );
    println!("PASS expert_setup_form_control measured=Lane8 mismatched=Lane16 rejected={error}");
    invalid.form = Form::Lane8;
    invalid.transfers[0].d2h_seconds[0] = 0.0;
    std::fs::write(&path, serde_json::to_vec(&invalid)?)?;
    let rejected = load_experts(
        &device,
        &runtime,
        geometry,
        spec.expert_format.context("MoE expert_format missing")?,
        Form::Lane8,
        &reader,
    );
    std::fs::write(&path, &bytes)?;
    assert!(rejected.is_err());
    device.upload.synchronize()?;
    device.stream.synchronize()?;
    println!(
        "PASS expert_setup_measurements cold_cells=true cache_reuse=byte_identical invalid_d2h=rejected"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn calibration_expected(
    c: &Config,
    values: &[bf16],
    shape: crate::backend::setup::MultiShape,
    prefix: usize,
    tree: bool,
) -> Vec<f64> {
    let mut expected = vec![0.0; shape.rows * c.kv_dim()];
    let mut masks = vec![1u64; shape.rows];
    for row in 1..shape.rows {
        masks[row] = masks[(row - 1) / 4] | (1u64 << row);
    }
    for head in 0..c.num_key_value_heads {
        for dim in 0..c.head_dim {
            let value = |position: usize| {
                values[(head * shape.capacity + position) * c.head_dim + dim].to_f32() as f64
            };
            let sum: f64 = (0..prefix).map(value).sum();
            for row in 0..shape.rows {
                let (extra, count) = if shape.rows == 1 {
                    (0.0, 0)
                } else if tree {
                    let positions = (0..shape.rows).filter(|&col| masks[row] & (1u64 << col) != 0);
                    (
                        positions.map(|col| value(prefix + col)).sum(),
                        masks[row].count_ones() as usize,
                    )
                } else {
                    let count = if shape.causal { row + 1 } else { shape.rows };
                    ((0..count).map(|col| value(prefix + col)).sum(), count)
                };
                expected[(row * c.num_key_value_heads + head) * c.head_dim + dim] =
                    (sum + extra) / (prefix + count) as f64;
            }
        }
    }
    expected
}

#[cfg(feature = "cuda")]
fn calibration_attention_cell(
    d: &Device,
    ops: &Ops,
    c: &Config,
    dir: &Path,
    shape: crate::backend::setup::MultiShape,
    tree: bool,
) -> Result<()> {
    use super::super::{flash::Shape, verification::Verification};
    use crate::backend::setup::attention_lengths;
    let crate::backend::setup::MultiShape {
        capacity,
        rows,
        causal,
    } = shape;
    let lengths = attention_lengths(capacity, if rows == 1 { 0 } else { rows })?;
    let bucket = attention_bucket(capacity)?;
    let writer = super::super::closure::Closure::new(true, "capacity calibration gate".into());
    let reader = super::super::closure::Closure::new(false, "capacity calibration gate".into());
    let cold = Instant::now();
    let (plan, mut decode, mut multi, path) = if rows == 1 {
        let calibrated = load(d, ops, c, dir, capacity, &writer)?;
        let plan = calibrated.choose(capacity)?.0;
        let path = cache_path(dir, &d.key, bucket, capacity, head_geometry(c));
        let bytes = std::fs::read(&path)?;
        let hit = load(d, ops, c, dir, capacity, &reader)?;
        ensure!(
            hit.hit && std::fs::read(&path)? == bytes,
            "decode cache hit changed bytes"
        );
        let wrong = if capacity == 131072 {
            capacity - 1
        } else {
            capacity + 1
        };
        ensure!(
            hit.choose(wrong).is_err(),
            "decode accepted another capacity"
        );
        (
            plan,
            Some(Attention::candidate(
                &d.ctx, &d.stream, c, capacity, plan, false,
            )?),
            None,
            path,
        )
    } else {
        let calibrated = if tree {
            super::super::multi_calibrate::load_tree(d, ops, c, dir, rows, capacity, &writer)?
        } else {
            super::super::multi_calibrate::load(d, ops, c, dir, shape, &writer)?
        };
        let plan = calibrated.choose(capacity)?.0;
        let path = super::super::multi_calibrate::cache_path(
            dir,
            &d.key,
            bucket,
            shape,
            tree,
            head_geometry(c),
        );
        let bytes = std::fs::read(&path)?;
        let hit = if tree {
            super::super::multi_calibrate::load_tree(d, ops, c, dir, rows, capacity, &reader)?
        } else {
            super::super::multi_calibrate::load(d, ops, c, dir, shape, &reader)?
        };
        ensure!(
            std::fs::read(&path)? == bytes,
            "multi cache hit changed bytes"
        );
        let wrong = if capacity == 131072 {
            capacity - 1
        } else {
            capacity + 1
        };
        ensure!(
            hit.choose(wrong).is_err(),
            "multi accepted another capacity"
        );
        (
            plan.launch,
            None,
            Some(Verification::with_plan(&d.ctx, &d.stream, c, shape, plan)?),
            path,
        )
    };
    let cold_and_reload_s = cold.elapsed().as_secs_f64();
    let cache: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(
        cache["capacity"].as_u64() == Some(capacity as u64),
        "calibration capacity differs from allocation"
    );
    let cold_ms = cache["wall_ms"]
        .as_f64()
        .context("calibration wall_ms missing")?;
    let s = &d.stream;
    let q = s.alloc_zeros::<bf16>(rows * c.qkv_dim())?;
    let k = s.alloc_zeros::<bf16>(capacity * c.kv_dim())?;
    let values: Vec<_> = (0..capacity * c.kv_dim())
        .map(|i| bf16::from_f32(((i * 37 + i / 128 * 11) % 263) as f32 / 512.0 - 131.0 / 512.0))
        .collect();
    let v = s.clone_htod(&values)?;
    let mut out = s.alloc_zeros::<bf16>(rows * c.hidden_size)?;
    let mut prefix = s.alloc_zeros::<i32>(1)?;
    let mut masks = vec![1u64; rows];
    for row in 1..rows {
        masks[row] = masks[(row - 1) / 4] | (1u64 << row);
    }
    let ancestors = s.clone_htod(&masks)?;
    for length in lengths {
        ensure!(
            length + if rows == 1 { 0 } else { rows } <= capacity,
            "calibration evaluation exceeds capacity"
        );
        s.memcpy_htod(&[length as i32], &mut prefix)?;
        let mut launch = |out: &mut cudarc::driver::CudaSlice<bf16>| -> Result<()> {
            if let Some(op) = &mut decode {
                return op.run(s, &q, &k, &v, out, &prefix);
            }
            let op = multi.as_mut().context("multi operation missing")?;
            let geometry = Shape {
                rows,
                start: 0,
                q_heads: c.num_attention_heads,
                kv_heads: c.num_key_value_heads,
                capacity,
                head_dim: c.head_dim,
                causal,
                window_left: None,
            };
            if tree {
                op.run_tree(
                    super::super::verification::Query {
                        qkv: &q,
                        k: &k,
                        v: &v,
                        out,
                        prefix: &prefix,
                        shape: geometry,
                    },
                    &ancestors,
                )
            } else {
                op.run(&q, &k, &v, out, &prefix, geometry)
            }
        };
        launch(&mut out)?;
        let eager = s.clone_dtoh(&out)?;
        ensure!(
            eager.iter().all(|v| v.is_finite()),
            "nonfinite selected attention output"
        );
        let expected = calibration_expected(c, &values, shape, length, tree);
        let (error, ratio) = uniform_attention_error(
            c,
            eager.iter().map(|v| v.to_f32()),
            &expected,
            plan.chunk,
            length + if rows == 1 { 0 } else { rows },
            0.5,
        );
        ensure!(
            ratio <= 1.0,
            "DEFECT selected calibration attention error={error} error/bound={ratio} C={capacity} R={rows} tree={tree}"
        );
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let launch_result = launch(&mut out);
        let graph = s.end_capture(sys::CUgraphInstantiate_flags(0));
        launch_result?;
        let graph = graph?.context("selected attention graph missing")?;
        graph.launch()?;
        let actual = s.clone_dtoh(&out)?;
        ensure!(
            actual
                .iter()
                .zip(&eager)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "DEFECT selected attention graph/eager bits differ"
        );
    }
    println!(
        "PASS calibration_attention_capacity C={capacity} R={rows} causal={causal} tree={tree} lengths={lengths:?} kv=[2,{capacity},128] cold_ms={cold_ms} cold_and_reload_s={cold_and_reload_s} cache_reuse=byte_identical uniform_bound=1 graph_eager_bits=0"
    );
    Ok(())
}

#[test]
#[ignore = "exclusive CUDA, FF_ARGMAX_MODEL and an empty FLYINGFISH_RUNTIME_DIR"]
#[cfg(feature = "cuda")]
fn calibration_identity_capacity_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let model =
        PathBuf::from(std::env::var_os("FF_ARGMAX_MODEL").context("FF_ARGMAX_MODEL missing")?);
    let c = Config::read(&model)?;
    ensure!(
        c.hidden_size == 2048
            && c.num_attention_heads == 16
            && c.num_key_value_heads == 2
            && c.head_dim == 128,
        "calibration gate requires native MiniCPM5-2B geometry"
    );
    let dir = runtime_dir(
        &PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        ),
        &model,
        true,
    )?;
    let d = Device::new(0)?;
    let ops = Ops::new(&d.ctx)?;
    d.finish_upload()?;
    let mut defects = 0;
    let mut cells = 0;
    for capacity in [1, 64, 257, 1023, 1312, 2049, 16385, 49153, 98305, 131072] {
        for (rows, causal, tree) in [
            (1, false, false),
            (7, false, false),
            (8, true, false),
            (16, false, true),
            (64, false, true),
        ] {
            if capacity < rows {
                continue;
            }
            cells += 1;
            let shape = crate::backend::setup::MultiShape {
                capacity,
                rows,
                causal,
            };
            if let Err(error) = calibration_attention_cell(&d, &ops, &c, &dir, shape, tree) {
                let message = format!("{error:#}");
                ensure!(
                    message.contains("DEFECT") || message.contains("reference mismatch"),
                    "RUNNER FAIL calibration C={capacity} R={rows} tree={tree}: {message}"
                );
                defects += 1;
                println!(
                    "DEFECT calibration_attention_capacity C={capacity} R={rows} causal={causal} tree={tree} error={error:#}"
                );
            }
        }
    }
    if let Err(error) = super::super::blas::Blas::calibration_identity_gate(&d, &ops, &dir) {
        ensure!(
            format!("{error:#}").contains("DEFECT"),
            "RUNNER FAIL Lt identity: {error:#}"
        );
        defects += 1;
        println!("DEFECT calibration_lt_identity error={error:#}");
    }
    d.stream.synchronize()?;
    println!(
        "{} calibration_identity_capacity cells={cells} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "DEFECT calibration gate cells={defects}");
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn qpack_candidates_derive_from_gqa_ratio() {
    assert_eq!(qpack_candidates(8), vec![2, 4]);
    assert_eq!(qpack_candidates(4), vec![2, 4]);
    assert_eq!(qpack_candidates(16), vec![2, 4]);
    assert_eq!(qpack_candidates(2), vec![2]);
    assert_eq!(qpack_candidates(7), vec![1]);
    assert_eq!(qpack_candidates(1), vec![1]);
    for bucket in 0..crate::backend::setup::ATTENTION_CAPACITIES.len() {
        let mut baseline = Vec::new();
        for &chunk in attention_chunks(bucket) {
            for qpack in [2, 4] {
                for threads in [128, 256] {
                    for merge_threads in [256, 512] {
                        baseline.push(AttentionPlan {
                            chunk,
                            qpack,
                            threads,
                            merge_threads,
                        });
                    }
                }
            }
        }
        assert_eq!(plans(bucket, 8), baseline, "GQA 8 baseline unchanged");
        let gqa7 = plans(bucket, 7);
        assert_eq!(
            gqa7.len(),
            baseline.len() / 2,
            "GQA 7 has one candidate set"
        );
        assert!(gqa7.iter().all(|p| p.qpack == 1), "GQA 7 admits only QP=1");
    }
}

#[test]
#[cfg(feature = "cuda")]
fn cache_requires_measured_bucket_and_complete_candidates() -> Result<()> {
    let gqa = 8usize;
    let q_heads = 16usize;
    let config = |q_heads: usize, kv_heads: usize| -> Result<Config> {
        Ok(serde_json::from_value(serde_json::json!({
            "model_type": "test", "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 1, "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads, "head_dim": 128, "vocab_size": 32,
            "max_position_embeddings": 131072, "rms_norm_eps": 1e-6, "rope_theta": 1e6,
            "rope_scaling": null, "hidden_act": "silu", "tie_word_embeddings": false,
            "torch_dtype": "bfloat16", "eos_token_id": 1
        }))?)
    };
    let heads = head_geometry(&config(q_heads, q_heads / gqa)?);
    let more_q = head_geometry(&config(2 * q_heads, q_heads / gqa)?);
    let more_kv = head_geometry(&config(q_heads, 2 * q_heads / gqa)?);
    let mut narrow = config(q_heads, q_heads / gqa)?;
    narrow.head_dim = 64;
    let narrow = head_geometry(&narrow);
    assert_eq!(heads, [16, 2, 256]);
    assert_eq!(
        driver_release(
            "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64 595.99.02 Release Build"
        )?,
        "595.99.02"
    );
    assert!(driver_release("NVRM version: unavailable").is_err());
    assert!(driver_release("GCC version: 13.3.0").is_err());
    for (bucket, &capacity) in crate::backend::setup::ATTENTION_CAPACITIES
        .iter()
        .enumerate()
    {
        let lengths = attention_lengths(capacity, 0)?;
        let length = lengths[0];
        let key = CacheKey {
            device_uuid: "test".into(),
            driver_version: "test".into(),
            binary_version: "test".into(),
            cublaslt_version: 130201,
        };
        let mut trials = Vec::new();
        let mut phase1 = Vec::new();
        for plan in plans(bucket, gqa) {
            if bucket >= 3 {
                let o = Occupancy {
                    plan,
                    blocks: capacity.div_ceil(plan.chunk) * (q_heads / plan.qpack),
                    active_per_sm: 8,
                };
                let fits = o.fits(128);
                phase1.push(o);
                if !fits {
                    continue;
                }
            }
            let median_us = (trials.len() + 1) as f64;
            trials.push(Trial {
                length,
                plan,
                samples: 1,
                median_us,
                p10_us: median_us,
                p90_us: median_us,
                wall_ms: 1.0,
                max_abs_error: 0.0,
                evaluation_lengths: lengths,
            });
        }
        let mut cache = Cache {
            schema: 4,
            heads,
            key,
            winner: trials[0].plan,
            bucket,
            capacity,
            lengths: LENGTHS,
            trials,
            sms: 128,
            phase1,
            wall_ms: 1.0,
        };
        check(&cache, &cache.key, capacity, heads)?;
        assert!(check(&cache, &cache.key, capacity - 1, heads).is_err());
        let mut stale = cache.key.clone();
        stale.cublaslt_version += 1;
        assert!(check(&cache, &stale, capacity, heads).is_err());
        let winner = cache.winner;
        cache.winner = cache.trials[1].plan;
        assert!(check(&cache, &cache.key, capacity, heads).is_err());
        cache.winner = winner;
        if bucket >= 3 {
            cache.phase1[0].blocks += 1;
            assert!(check(&cache, &cache.key, capacity, heads).is_err());
            cache.phase1[0].blocks -= 1;
        }
        cache.schema = 3;
        assert!(check(&cache, &cache.key, capacity, heads).is_err());
        cache.schema = 4;
        for other in [more_q, more_kv, narrow] {
            assert!(check(&cache, &cache.key, capacity, other).is_err());
            assert_ne!(
                cache_path(Path::new(""), &cache.key, bucket, capacity, heads),
                cache_path(Path::new(""), &cache.key, bucket, capacity, other)
            );
        }
        cache.trials[0].evaluation_lengths[3] = capacity + 1;
        assert!(check(&cache, &cache.key, capacity, heads).is_err());
        cache.trials[0].evaluation_lengths = lengths;
        cache.trials.pop();
        assert!(check(&cache, &cache.key, capacity, heads).is_err());
    }
    Ok(())
}
