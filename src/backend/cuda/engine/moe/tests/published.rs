use super::*;

pub(in crate::backend::cuda::engine::moe) fn placement_compare(
    label: &str,
    a: &[f32],
    b: &[f32],
    bf16_ulp_limit: Option<u16>,
) -> Result<usize> {
    let (max_abs, _) = crate::numerics::verify::max_abs_rmse(label, a, b)?;
    let mismatches = crate::numerics::verify::bit_mismatches(label, a, b)?;
    let first = a
        .iter()
        .zip(b)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    let candidate: Vec<bf16> = a.iter().copied().map(bf16::from_f32).collect();
    let reference: Vec<bf16> = b.iter().copied().map(bf16::from_f32).collect();
    let (max_bf16_ulp, _, _) =
        crate::numerics::verify::bf16_ulp_max(label, &candidate, &reference, None)?;
    let passed = match bf16_ulp_limit {
        Some(limit) => max_bf16_ulp <= limit,
        None => mismatches == 0,
    };
    println!(
        "{} placement_comparison {}",
        if passed { "PASS" } else { "DEFECT" },
        serde_json::json!({
            "label":label,"elements":a.len(),"bit_mismatches":mismatches,"first":first,
            "first_a":first.map(|i|a[i]),"first_b":first.map(|i|b[i]),"max_abs":max_abs,"max_bf16_ulp":max_bf16_ulp,
            "strict_bits":bf16_ulp_limit.is_none(),"bf16_ulp_limit":bf16_ulp_limit,"passed":passed
        })
    );
    Ok(usize::from(!passed))
}

fn placement_graph(
    stream: &Arc<CudaStream>,
    launch: impl FnOnce() -> Result<()>,
) -> Result<CudaGraph> {
    stream.synchronize()?;
    #[cfg(feature = "cuda")]
    stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    #[cfg(feature = "rocm")]
    let capture = stream.begin_capture()?;
    let launched = launch();
    #[cfg(feature = "cuda")]
    let captured = crate::backend::cuda::ops::linear::skinny_fault::end_capture(
        stream.clone(),
        sys::CUgraphInstantiate_flags(0),
    );
    #[cfg(feature = "rocm")]
    let captured = capture.finish().map(Some);
    launched?;
    let graph = captured?.context("Runner FAIL empty placement graph")?;
    graph.upload()?;
    stream.synchronize()?;
    Ok(graph)
}

pub(in crate::backend::cuda::engine::moe) fn placement_components(
    engine: &Engine,
    model: &Path,
) -> Result<usize> {
    use crate::experts::{
        catalogue::ExpertCatalogue,
        disk::{DiskExperts, DiskReader},
    };
    let device = &engine.device;
    let stream = &device.stream;
    let format = engine
        .model_spec
        .expert_format
        .context("placement expert_format missing")?;
    let geometry = ExpertGeometry::from_model(&engine.model_spec)?;
    ensure!(
        geometry.hidden == 2048
            && geometry.intermediate == 512
            && geometry.top_k == 8
            && geometry.experts == 256,
        "Runner FAIL placement geometry {geometry:?}"
    );
    let manifest = crate::format::checkpoint::MappedCheckpoint::open(model)?.manifest(
        &engine.model_spec,
        crate::format::checkpoint::LoadPolicy::TextOnly,
    )?;
    let catalogue = Arc::new(ExpertCatalogue::from_manifest(&manifest, geometry, format)?);
    let reader = DiskReader::open(&catalogue, model, 1)?;
    let elements = usize::try_from(catalogue.slot_bytes() / 2)?;
    let host = HostBlocks::new(1, elements)?;
    let mut gpu_weights = Vec::new();
    for expert in 0..8 {
        let index = reader.read_expert(0, expert, &catalogue, catalogue.slot_bytes())?;
        let lease = reader.values(index)?;
        if expert == 0 {
            host.claim(0)?.slice()?.copy_from_slice(&lease);
        }
        gpu_weights.push(stream.clone_htod(lease.values())?);
    }
    let mut gate_ptrs = vec![0u64; 256];
    let mut down_ptrs = vec![0u64; 256];
    let mut valid = vec![0u32; 256];
    let mut generations = vec![0u64; 256];
    for (expert, weights) in gpu_weights.iter().enumerate() {
        gate_ptrs[expert] = weights.device_ptr(stream).0;
        down_ptrs[expert] = gate_ptrs[expert] + catalogue.layout().down_offset();
        valid[expert] = 1;
        generations[expert] = 1;
    }
    let gates = stream.clone_htod(&gate_ptrs)?;
    let downs = stream.clone_htod(&down_ptrs)?;
    let valid = stream.clone_htod(&valid)?;
    let generations = stream.clone_htod(&generations)?;
    let table = SlotBindings {
        gate_up: view(&gates, stream, 0, [256], [1])?,
        down: view(&downs, stream, 0, [256], [1])?,
        valid: view(&valid, stream, 0, [256], [1])?,
        generation: view(&generations, stream, 0, [256], [1])?,
    };
    let input = (0..2048)
        .map(|index| bf16::from_f32(((index * 37 % 131) as f32 - 65.0) / 128.0))
        .collect::<Vec<_>>();
    let x_buffer = stream.clone_htod(&input)?;
    let mut y = stream.alloc_zeros::<bf16>(2048)?;
    let x = crate::backend::cuda::engine::models::qwen::matrix(&x_buffer, stream, 0, 1, 2048)?;
    let mut y_view = TensorMut(crate::backend::cuda::engine::models::qwen::matrix(
        &y, stream, 0, 1, 2048,
    )?);
    let ffn = engine.moe_ffn_binding(0)?;
    let mut decode = placement_decode(engine)?;
    let ids = (0..8).collect::<Vec<i32>>();
    let weights = [bf16::from_f32(0.125); 8];
    stream.memcpy_htod(&ids, &mut decode.ids)?;
    stream.memcpy_htod(&weights, &mut decode.weights)?;
    stream.memcpy_htod(&[1u32; 8], &mut decode.active)?;
    stream.memcpy_htod(&[1u64; 8], &mut decode.generation)?;
    decode.contribute_device(device, 0, ffn.clone(), table, x)?;
    decode.combine_device(device, 0, ffn.clone(), x, &mut y_view)?;
    let route = placement_graph(stream, || decode.route_device(device, 0, &ffn, x))?;
    let contribute = placement_graph(stream, || {
        decode.contribute_device(device, 0, ffn.clone(), table, x)
    })?;
    let join = placement_graph(stream, || {
        decode.combine_device(device, 0, ffn.clone(), x, &mut y_view)
    })?;
    decode.segments.push(graphs::Segments {
        route,
        contribute,
        join,
    });
    let native = [ExpertWeights::from_slot(
        Shape::new(2048, 512)?,
        host.block_range(0)?,
        catalogue.layout(),
    )?];
    let mut disk = DiskExperts::new(catalogue.clone(), model, 1, 1)?;
    let assignment = [Assignment {
        row: 0,
        choice: 0,
        expert: 0,
        weight: weights[0].to_f32(),
    }];
    let disk_route = [crate::experts::runtime::Route {
        row: 0,
        choice: 0,
        expert: 0,
        weight: weights[0].to_f32(),
    }];
    let mut defects = 0;
    let mut eager = Vec::new();
    for tier in 0..3 {
        let mut reference: Option<Vec<f32>> = None;
        for (repeat, graph) in [
            (0, false),
            (1, false),
            (2, false),
            (0, true),
            (1, true),
            (2, true),
        ] {
            stream.memcpy_htod(&ids, &mut decode.ids)?;
            stream.memcpy_htod(&weights, &mut decode.weights)?;
            let active = if tier == 0 {
                [1; 8]
            } else {
                [0, 1, 1, 1, 1, 1, 1, 1]
            };
            decode.read_route(device, 0, &ffn, x)?;
            let dispatch = Dispatch {
                active: &active,
                generation: &[1; 8],
                host: Some(host.clone()),
                experts: &native,
                assignments: if tier == 1 { &assignment } else { &[] },
                miss_rows: if tier == 0 { &[] } else { &[0] },
                host_dma: None,
                disk: if tier == 2 { &disk_route } else { &[] },
                disk_cpu: Some(&mut disk),
                layer: 0,
            };
            let before = decode.stats;
            let _range = super::super::super::super::engine::profile::Range::new(
                cfg!(feature = "cuda"),
                c"placement_component",
            );
            stream.memset_zeros(&mut y)?;
            decode.finish_with(
                device,
                ffn.clone(),
                table,
                dispatch,
                (x, &mut y_view),
                graph.then_some(0),
            )?;
            stream.synchronize()?;
            ensure!(
                decode.stats[1] - before[1] == if tier == 0 { 8 } else { 7 }
                    && decode.stats[2] - before[2] == u64::from(tier != 0),
                "Runner FAIL forced tier coverage"
            );
            let done = stream.clone_dtoh(&decode.done)?;
            ensure!(done == [1; 8], "Runner FAIL placement completion words");
            ensure!(
                stream.clone_dtoh(&decode.ids)? == ids
                    && stream.clone_dtoh(&decode.weights)? == weights,
                "Runner FAIL placement changed frozen routing"
            );
            let mut values = stream
                .clone_dtoh(&decode.contributions)?
                .into_iter()
                .map(bf16::to_f32)
                .collect::<Vec<_>>();
            values.extend(stream.clone_dtoh(&y)?.into_iter().map(bf16::to_f32));
            println!(
                "PASS placement_path tier={tier} graph={graph} repeat={repeat} gpu_choices={} cpu_choices={} disk_choices={} graph_launches={} input=[1,2048] contributions=[1,8,2048] output=[1,2048]",
                decode.stats[1] - before[1],
                u64::from(tier == 1),
                u64::from(tier == 2),
                if graph { 2 } else { 0 }
            );
            if let Some(previous) = &reference {
                defects += placement_compare(
                    &format!(
                        "tier{tier}_{}",
                        if graph { "graph_eager" } else { "self_repeat" }
                    ),
                    previous,
                    &values,
                    None,
                )?;
            } else {
                reference = Some(values);
            }
        }
        eager.push(reference.context("missing eager placement")?);
    }
    defects += placement_compare(
        "gpu_host_contribution",
        &eager[0][..2048],
        &eager[1][..2048],
        Some(1),
    )?;
    defects += placement_compare(
        "host_disk_contribution",
        &eager[1][..2048],
        &eager[2][..2048],
        None,
    )?;
    defects += placement_compare(
        "gpu_host_output",
        &eager[0][16384..],
        &eager[1][16384..],
        Some(1),
    )?;
    defects += placement_compare(
        "host_disk_output",
        &eager[1][16384..],
        &eager[2][16384..],
        None,
    )?;
    Ok(defects)
}

fn placement_decode(engine: &Engine) -> Result<Decode> {
    let geometry = ExpertGeometry::from_model(&engine.model_spec)?;
    let format = engine
        .model_spec
        .expert_format
        .context("placement expert format")?;
    let device = &engine.device;
    Decode::new(
        device,
        DecodeOptions {
            peer: None,
            geometry,
            residual_output: engine.model_spec.architecture
                != crate::model_spec::Architecture::Flint,
            max_rows: 1,
            workers: 1,
            cpu_bounds: (1, 8),
            participants: crate::experts::plan::ParticipantTable::uniform(1, 8, 1)?,
            format,
            shared_intermediate: engine
                .model_spec
                .moe
                .context("MoE shared geometry missing")?
                .shared_intermediate,
            swiglu_rounding: engine.model_spec.swiglu_rounding(),
            swiglu_limit: engine.model_spec.swiglu_limit(),
            routed_weight: engine.model_spec.routed_weight_boundary(),
        },
    )
}

fn published_residency(engine: &Engine, model: &Path) -> Result<usize> {
    use crate::experts::{catalogue::ExpertCatalogue, plan::Tier};
    let device = &engine.device;
    let stream = &device.stream;
    let geometry = ExpertGeometry::from_model(&engine.model_spec)?;
    let format = engine
        .model_spec
        .expert_format
        .context("published expert format")?;
    let manifest = crate::format::checkpoint::MappedCheckpoint::open(model)?.manifest(
        &engine.model_spec,
        crate::format::checkpoint::LoadPolicy::TextOnly,
    )?;
    let catalogue = Arc::new(ExpertCatalogue::from_manifest(&manifest, geometry, format)?);
    let slot = catalogue.slot_bytes();
    let capacity = Capacity {
        layout: catalogue.layout().clone(),
        span_rows: 8,
        wave_rows: 8,
        device_expert_bytes: slot * u64::from(geometry.layers * 4),
        peer_expert_bytes: 0,
        gpu0_layers: geometry.layers,
        host_expert_bytes: slot * u64::from(geometry.layers * 4 + 2),
        slots_per_layer: vec![4; geometry.layers as usize],
        host_blocks: geometry.layers * 4,
        spare_blocks: 2,
        disk_bytes: slot * u64::from(geometry.layers * (geometry.experts - 8)),
        worker_count: 1,
        disk_workers: 1,
        prefill_staging_slots: 0,
        pinned: true,
    };
    let initial = vec![vec![0, 1, 2, 3]; geometry.layers as usize];
    let mut slots = Slots::load(
        device,
        None,
        geometry,
        residency::Load {
            capacity: &capacity,
            admission: crate::experts::plan::Admission {
                budget_bytes_per_token: slot * 2,
            },
            initial: &initial,
            catalogue,
            directory: model,
            engines: 2,
            disk_depth: 2,
            max_rows: 1,
            swiglu_rounding: engine.model_spec.swiglu_rounding(),
            swiglu_limit: engine.model_spec.swiglu_limit(),
            routed_weight: engine.model_spec.routed_weight_boundary(),
        },
    )?;
    device.finish_upload()?;
    slots.freeze_probe_admissions()?;
    let mut decode = placement_decode(engine)?;
    let ffn = engine.moe_ffn_binding(0)?;
    let input = (0..2048)
        .map(|i| bf16::from_f32(((i * 37 % 131) as f32 - 65.0) / 128.0))
        .collect::<Vec<_>>();
    let x = stream.clone_htod(&input)?;
    let mut y = stream.alloc_zeros::<bf16>(2048)?;
    let x = crate::backend::cuda::engine::models::qwen::matrix(&x, stream, 0, 1, 2048)?;
    let mut out = TensorMut(crate::backend::cuda::engine::models::qwen::matrix(
        &y, stream, 0, 1, 2048,
    )?);
    let ids = [0i32, 3, 4, 7, 8, 11, 12, 15];
    let weights = [bf16::from_f32(0.125); 8];
    let reference_slots = engine
        .moe_slots
        .as_ref()
        .context("resident reference slots")?;
    ensure!(
        reference_slots.all_resident(),
        "Runner FAIL published reference is not resident"
    );
    let generations = ids.map(|id| reference_slots.published[id as usize]);
    stream.memcpy_htod(&ids, &mut decode.ids)?;
    stream.memcpy_htod(&weights, &mut decode.weights)?;
    stream.memcpy_htod(&[1u32; 8], &mut decode.active)?;
    stream.memcpy_htod(&generations, &mut decode.generation)?;
    decode.contribute_device(
        device,
        0,
        ffn.clone(),
        reference_slots.bindings(0, stream)?,
        x,
    )?;
    let reference = stream
        .clone_dtoh(&decode.contributions)?
        .into_iter()
        .map(bf16::to_f32)
        .collect::<Vec<_>>();
    stream.memcpy_htod(&[0u32; 8], &mut decode.active)?;
    let table = slots.bindings(0, stream)?;
    let route = placement_graph(stream, || decode.route_device(device, 0, &ffn, x))?;
    let contribute = placement_graph(stream, || {
        decode.contribute_device(device, 0, ffn.clone(), table, x)
    })?;
    let join = placement_graph(stream, || {
        decode.combine_device(device, 0, ffn.clone(), x, &mut out)
    })?;
    decode.segments.push(graphs::Segments {
        route,
        contribute,
        join,
    });
    let mut defects = 0;
    let mut previous_generation = Vec::new();
    for (request, target) in [[0u32, 1, 2, 3], [8, 9, 10, 11], [12, 13, 14, 15]]
        .into_iter()
        .enumerate()
    {
        let mut frequency = vec![vec![0.0; geometry.experts as usize]; geometry.layers as usize];
        for layer in &mut frequency {
            layer[..4].fill(1.0);
        }
        frequency[0].fill(0.0);
        for id in target {
            frequency[0][id as usize] = 1.0;
        }
        slots.delay_copies();
        slots.begin_request(&frequency)?;
        let placement = slots.capture_placement()?;
        let tiers = ids.map(|id| placement[id as usize].0);
        ensure!(
            tiers.contains(&Tier::Gpu) && tiers.iter().any(|tier| *tier != Tier::Gpu),
            "Runner FAIL forced mixed placement request={request} tiers={tiers:?}"
        );
        if request == 0 {
            ensure!(
                tiers.contains(&Tier::Host) && tiers.contains(&Tier::Disk),
                "Runner FAIL native host/disk tiers absent"
            );
        }
        let mut eager: Option<Vec<f32>> = None;
        for graph in [false, true] {
            for repeat in 0..3 {
                slots.begin_token()?;
                stream.memcpy_htod(&ids, &mut decode.ids)?;
                stream.memcpy_htod(&weights, &mut decode.weights)?;
                stream.memset_zeros(&mut y)?;
                if graph {
                    slots.run_graph(device, &mut decode, 0, 0, ffn.clone(), (x, &mut out))?;
                } else {
                    decode.read_route(device, 0, &ffn, x)?;
                    slots.finish_routed(device, &mut decode, 0, ffn.clone(), (x, &mut out))?;
                }
                let values = stream
                    .clone_dtoh(&decode.contributions)?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect::<Vec<_>>();
                ensure!(
                    stream.clone_dtoh(&decode.done)? == [1; 8],
                    "Runner FAIL native completion words"
                );
                defects += placement_compare(
                    "published_resident_vs_forced",
                    &reference,
                    &values,
                    Some(1),
                )?;
                if let Some(expected) = &eager {
                    defects +=
                        placement_compare("published_tier_repeat_graph", expected, &values, None)?;
                } else {
                    eager = Some(values);
                }

                slots.finish_token()?;
                println!(
                    "PASS published_residency request={request} graph={graph} repeat={repeat} tiers={tiers:?} native_slot_bytes={slot} input=[1,2048] contributions=[1,8,2048]"
                );
            }
        }
        if request > 0 {
            ensure!(
                slots.published != previous_generation,
                "DEFECT request refill did not advance generations"
            );
        }
        previous_generation.clone_from(&slots.published);
        slots.end_request()?;
    }
    let mut trace = Trace::default();
    slots.trace(&mut trace)?;
    ensure!(
        trace.values("stats.copy_wait_pending")?[0] > 0.0,
        "Runner FAIL publication delay was not observed"
    );
    println!(
        "PUBLISHED_RESIDENCY cells=18 defects={defects} pinned=true requests=3 refill_generation=true"
    );
    Ok(defects)
}

#[test]
#[ignore = "GPU lease, published MiniCPM-V-4.7 FP8 and pinned FLYINGFISH_RUNTIME_DIR"]
fn published_residency_gpu() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("published model missing")?);
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("published runtime missing")?,
    );
    let settings = Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        kv_format: crate::generate::kv::KvFormat::Bf16,
    };
    let engine = Engine::load(&model, 0, 8192, Some(129), settings)?;
    engine.check_ready()?;
    let mut defects = placement_components(&engine, &model)?;
    defects += published_residency(&engine, &model)?;
    ensure!(defects == 0, "DEFECT published residency cells={defects}");
    Ok(())
}

std::thread_local! {
    pub(in crate::backend::cuda::engine::moe) static MEMORY_BUDGET: std::cell::Cell<Option<(usize, u64)>> = const { std::cell::Cell::new(None) };
}

#[test]
#[ignore = "GPU lease, published FP8 model, frozen model-definition outputs and pinned runtime"]
fn published_streamed_model_gpu() -> Result<()> {
    let fixtures: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/minicpm_reference.json"
    )))?;
    let cases = fixtures["cases"]
        .as_array()
        .context("published reference cases")?;
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("published model missing")?);
    let reference = PathBuf::from(
        std::env::var_os("FF_DENSE_REFERENCE").context("published reference missing")?,
    );
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("published runtime missing")?,
    );
    let settings = Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        kv_format: crate::generate::kv::KvFormat::Bf16,
    };
    MEMORY_BUDGET.set(Some((24 << 30, 4 << 30)));
    let loaded = Engine::load(&model, 0, 8192, Some(129), settings);
    MEMORY_BUDGET.set(None);
    let mut engine = loaded?;
    engine.check_ready()?;
    let cap = &engine
        .moe_prefill
        .as_ref()
        .context("streamed prefill missing")?
        .capacity;
    ensure!(
        cap.pinned
            && cap.disk_bytes > 0
            && cap.host_blocks > 0
            && cap.slots_per_layer.iter().all(|&n| n < 256),
        "Runner FAIL forced planner did not produce pinned-host/disk partial residency: {cap:?}"
    );
    println!(
        "PUBLISHED_STREAMED_PLAN slots={:?} host_blocks={} disk_bytes={} pinned={} device_limit={} host_limit={}",
        cap.slots_per_layer,
        cap.host_blocks,
        cap.disk_bytes,
        cap.pinned,
        24u64 << 30,
        4u64 << 30
    );
    let mut defects = 0;
    let mut cells = 0;
    for rows in [1024usize, 4096] {
        let case = cases
            .iter()
            .find(|case| case["rows"].as_u64() == Some(rows as u64))
            .context("published fixture rows")?;
        let max_limit = case["limits"]["max_normalized"]
            .as_f64()
            .context("frozen max limit")?;
        let rms_limit = case["limits"]["rms_normalized"]
            .as_f64()
            .context("frozen RMS limit")?;
        ensure!(
            max_limit.is_finite() && max_limit > 0.0 && rms_limit.is_finite() && rms_limit > 0.0,
            "Runner FAIL invalid frozen limits"
        );
        let bytes =
            std::fs::read(reference.join(format!("text{rows}-chunk{rows}-repeat0.safetensors")))?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        let tensor = tensors.tensor("logits")?;
        ensure!(
            tensor.dtype() == safetensors::Dtype::F32 && tensor.shape() == [4, 248144],
            "Runner FAIL reference must be F32[4,248144]"
        );
        let expected = tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| f32::from_le_bytes(word))
            .collect::<Vec<_>>();
        ensure!(
            expected.iter().all(|v| v.is_finite()),
            "Runner FAIL reference nonfinite"
        );
        let ids = (0..rows)
            .map(|i| ((i * 269 + 23) % 248144) as u32)
            .collect::<Vec<_>>();
        let mut eager = Vec::new();
        for (repeat, graph) in [false, true, false].into_iter().enumerate() {
            engine.reset()?;
            let mut token = engine.prefill(&ids, None)?;
            let mut maximum = 0.0f64;
            let mut rms = 0.0f64;
            let mut min_margin = f32::INFINITY;
            let mut cell_defects = 0;
            for step in 0..4 {
                if step > 0 {
                    engine.set_token([115, 1301, 3809][step - 1])?;
                    token = engine.decode(graph, None)?;
                }
                ensure!(
                    engine.position == rows + step,
                    "DEFECT streamed absolute position"
                );
                let logits = engine.decode_logits()?;
                ensure!(logits.len() == 248144, "Runner FAIL streamed logits");
                let bits = logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                if repeat == 0 {
                    eager.push((token, bits));
                } else {
                    cell_defects += usize::from(eager[step] != (token, bits));
                }
                let reference = &expected[step * 248144..(step + 1) * 248144];
                let scale = (reference.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()
                    / 248144.0)
                    .sqrt();
                ensure!(
                    scale.is_finite() && scale > 0.0,
                    "Runner FAIL reference scale"
                );
                let (error_max, error_rmse) = crate::numerics::verify::max_abs_rmse(
                    &format!("moe.stream.r{rows}.s{step}"),
                    &logits,
                    reference,
                )?;
                maximum = maximum.max(error_max / scale);
                rms = rms.max(error_rmse / scale);
                let mut order = (0..248144).collect::<Vec<_>>();
                order.sort_unstable_by(|&a, &b| {
                    reference[b].total_cmp(&reference[a]).then(a.cmp(&b))
                });
                let margin = reference[order[0]] - reference[order[1]];
                min_margin = min_margin.min(margin);
                cell_defects += usize::from(
                    token as usize != order[0] && f64::from(margin) > 2.0 * max_limit * scale,
                );
            }
            cell_defects += usize::from(maximum > max_limit || rms > rms_limit);
            let position = engine.position;
            ensure!(
                engine
                    .prefill(&vec![1; engine.capacity - position + 1], None)
                    .is_err()
                    && engine.position == position,
                "DEFECT streamed prefill exceeded capacity or mutated position"
            );
            let stats = engine
                .moe_prefill
                .as_ref()
                .context("streamed prefill stats")?
                .stats;
            ensure!(
                stats[2] > 0 && stats[6] + stats[7] > 0,
                "Runner FAIL native streaming/refill not exercised: {stats:?}"
            );
            engine.check_ready()?;
            defects += cell_defects;
            cells += 1;
            println!(
                "PUBLISHED_STREAMED_MODEL rows={rows} decode_prefix={rows} graph={graph} repeat={repeat} max_normalized={maximum:e} rms_normalized={rms:e} max_limit={max_limit} rms_limit={rms_limit} min_margin={min_margin} stats={stats:?} defects={cell_defects}"
            );
        }
    }
    println!(
        "PUBLISHED_STREAMED_MODEL cells={cells} defects={defects} frozen_model_definition_limits=true"
    );
    ensure!(defects == 0, "DEFECT streamed model cells={defects}");
    Ok(())
}

pub(in crate::backend::cuda::engine::moe) fn chain_state(model: &Engine) -> Result<Vec<u8>> {
    let stream = &model.device.stream;
    let mut values = Vec::new();
    for layer in &model.state.gdn {
        for buffer in [&layer.s, &layer.history] {
            for value in stream.clone_dtoh(buffer)? {
                ensure!(value.is_finite(), "nonfinite chain recurrent state");
                values.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
    }
    for cache in &model.state.kv {
        for buffer in [&cache.k, &cache.v] {
            for value in stream.clone_dtoh(buffer)? {
                ensure!(value.is_finite(), "nonfinite chain KV");
                values.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
    }
    Ok(values)
}

pub(in crate::backend::cuda::engine::moe) fn restore_chain_state(
    model: &mut Engine,
    mut values: &[u8],
) -> Result<()> {
    let stream = &model.device.stream;
    for layer in &mut model.state.gdn {
        for buffer in [&mut layer.s, &mut layer.history] {
            let (saved, tail) = values
                .split_at_checked(buffer.len() * size_of::<f32>())
                .context("chain recurrent state restore extent")?;
            let saved: Vec<_> = saved
                .as_chunks::<4>()
                .0
                .iter()
                .map(|value| f32::from_le_bytes(*value))
                .collect();
            stream.memcpy_htod(&saved, buffer)?;
            values = tail;
        }
    }
    for cache in &mut model.state.kv {
        for buffer in [&mut cache.k, &mut cache.v] {
            let (saved, tail) = values
                .split_at_checked(buffer.len() * size_of::<bf16>())
                .context("chain KV restore extent")?;
            let saved: Vec<_> = saved
                .as_chunks::<2>()
                .0
                .iter()
                .map(|value| bf16::from_bits(u16::from_le_bytes(*value)))
                .collect();
            stream.memcpy_htod(&saved, buffer)?;
            values = tail;
        }
    }
    ensure!(values.is_empty(), "chain state restore has trailing bytes");
    Ok(())
}

#[test]
#[ignore = "requires GPU, published target/draft and an owned FLYINGFISH_RUNTIME_DIR"]
fn minicpm_chain_verify_gpu() -> Result<()> {
    let mut defects = 0;
    for chunk in [33, 9, 17] {
        if let Err(error) = minicpm_chain_verify(chunk) {
            if !error.to_string().starts_with("DEFECT") {
                return Err(error);
            }
            println!("DEFECT minicpm_chain_chunk chunk={chunk} error={error}");
            defects += 1;
        }
    }
    ensure!(defects == 0, "DEFECT hybrid chain chunks={defects}");
    Ok(())
}

fn minicpm_chain_verify(chunk: usize) -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let target = PathBuf::from(std::env::var("FF_MODEL")?);
    let draft = PathBuf::from(std::env::var("FF_ARGMAX_DRAFT")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        draft_model: Some(draft),
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::generate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&target, 0, 256, Some(chunk), settings.clone())?;
    let mut model = Engine::load(&target, 0, 256, Some(chunk), settings)?;
    let stream = model.device.stream.clone();
    let (rows, draft_rows, taps) = {
        let spec = model.spec.as_ref().context("chain draft missing")?;
        (
            spec.max_verify_rows,
            spec.draft.config.verify_rows()?,
            spec.draft.config.target_layer_ids.clone(),
        )
    };
    ensure!(
        rows == 8 && draft_rows == 16 && model.model_spec.moe.is_some(),
        "production block15 MoE fixture required"
    );
    let snapshots = model
        .state
        .gdn
        .iter()
        .map(|live| {
            Ok(super::super::super::super::engine::mixer_state::GdnState {
                s: stream.alloc_zeros((rows - 1) * live.s.len())?,
                history: stream.alloc_zeros((rows - 1) * live.history.len())?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let h = model.config.hidden_size;
    let width = h * taps.len();
    ensure!(
        chain_state(&model)?.iter().all(|&value| value == 0),
        "graph setup changed initial target state"
    );
    let mut initial_draft = Trace::default();
    model
        .spec
        .as_ref()
        .context("chain missing")?
        .draft
        .snapshot_kv(&mut initial_draft, 0, draft_rows)?;
    for layer in 0..model
        .spec
        .as_ref()
        .context("chain missing")?
        .draft
        .config
        .num_hidden_layers
    {
        for name in [format!("kv_k_{layer}"), format!("kv_v_{layer}")] {
            ensure!(
                initial_draft
                    .values(&name)?
                    .iter()
                    .all(|value| value.to_bits() == 0),
                "graph setup changed initial draft KV layer={layer}"
            );
        }
    }
    let mut defects = 0;
    let mut wrong_layer = 0;
    let mut perturbed_gdn_control = 0;
    for prefix in [7usize, 17, 65, 125, 129] {
        model.reset()?;
        let ids: Vec<_> = (0..prefix).map(|row| (row * 263 + 17) as u32).collect();
        let mut trace = Trace::all_layers();
        if prefix <= model.chunk {
            model.prefill_tail(&ids, &mut trace, ids.len())?;
            let capture = model
                .hidden_capture
                .as_ref()
                .context("prefill tap binding missing")?;
            let values = stream.clone_dtoh(&capture.values.slice(..prefix * width))?;
            for (slot, layer) in taps.iter().enumerate() {
                let expected = trace.values(&format!("layer.{layer}"))?;
                ensure!(
                    expected.len() == prefix * h,
                    "prefill trace extent mismatch"
                );
                defects += values
                    .chunks_exact(width)
                    .enumerate()
                    .map(|(row, values)| {
                        values[slot * h..(slot + 1) * h]
                            .iter()
                            .zip(&expected[row * h..(row + 1) * h])
                            .filter(|(a, b)| a.to_bits() != bf16::from_f32(**b).to_bits())
                            .count()
                    })
                    .sum::<usize>();
            }
            let saved = values;
            let first = taps[0];
            let capture = model
                .hidden_capture
                .as_mut()
                .context("tap control binding missing")?;
            ensure!(
                capture.layer_slots[first + 1].is_none(),
                "wrong-layer control overlaps a tap"
            );
            capture.layer_slots[first] = None;
            capture.layer_slots[first + 1] = Some(0);
            model.reset()?;
            model.prefill(&ids, None)?;
            let capture = model
                .hidden_capture
                .as_mut()
                .context("tap control binding missing")?;
            let changed = stream.clone_dtoh(&capture.values.slice(..prefix * width))?;
            wrong_layer += changed
                .chunks_exact(width)
                .zip(saved.chunks_exact(width))
                .map(|(a, b)| {
                    a[..h]
                        .iter()
                        .zip(&b[..h])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count()
                })
                .sum::<usize>();
            capture.layer_slots[first + 1] = None;
            capture.layer_slots[first] = Some(0);
            model.reset()?;
            model.prefill(&ids, None)?;
        } else {
            model.prefill(&ids, None)?;
        }
        let inputs: Vec<_> = (0..rows)
            .map(|row| ((prefix + row) * 541 + 37) as u32)
            .collect();
        model.set_token(inputs[0])?;
        model
            .spec
            .as_mut()
            .context("chain missing")?
            .checkpoint
            .as_mut()
            .context("chain checkpoint missing")?
            .save(&model.state, &model.work.token, prefix, &stream, None)?;
        let mut expected_states = vec![chain_state(&model)?];
        let mut logits = Vec::new();
        let mut captures = Vec::new();
        let mut predictions = Vec::new();
        let mut scalar_trace = Trace::all_layers();
        for (row, token) in inputs.iter().enumerate() {
            model.set_token(*token)?;
            model.advance(false, (row == 0).then_some((&mut scalar_trace, "scalar")))?;
            logits.extend(stream.clone_dtoh(&model.work.logits)?);
            predictions.push(model.token()?);
            captures.extend(
                stream.clone_dtoh(
                    &model
                        .hidden_capture
                        .as_ref()
                        .context("decode taps missing")?
                        .values
                        .slice(..width),
                )?,
            );
            expected_states.push(chain_state(&model)?);
        }
        model
            .spec
            .as_ref()
            .context("chain missing")?
            .checkpoint
            .as_ref()
            .context("chain checkpoint missing")?
            .restore(&mut model.state, &mut model.work.token, &stream)?;
        model.bind_gdn_snapshots(&snapshots, rows)?;
        model.position = prefix;
        model.committed_prefix_ids.truncate(prefix);
        model.set_token(inputs[0])?;
        stream.memcpy_htod(&[prefix as i32], &mut model.work.position)?;
        stream.memcpy_htod(&[prefix as i32 + 1], &mut model.work.length)?;
        stream.memcpy_htod(&inputs, &mut model.work.ids.slice_mut(..rows))?;
        model.run_step(
            crate::backend::Step {
                rows,
                input: crate::backend::Input::Ids,
                mask: crate::backend::Mask::Causal,
                head: Head::All,
            },
            None,
        )?;
        model
            .spec
            .as_ref()
            .context("chain missing")?
            .checkpoint
            .as_ref()
            .context("chain checkpoint missing")?
            .restore(&mut model.state, &mut model.work.token, &stream)?;
        model.bind_gdn_verify_inputs(rows)?;
        let mut batch_trace = Trace::all_layers();
        model.position = prefix;
        model.committed_prefix_ids.truncate(prefix);
        model.set_token(inputs[0])?;
        stream.memcpy_htod(&[prefix as i32], &mut model.work.position)?;
        stream.memcpy_htod(&[prefix as i32 + 1], &mut model.work.length)?;
        stream.memcpy_htod(&inputs, &mut model.work.ids.slice_mut(..rows))?;
        model.run_step(
            crate::backend::Step {
                rows,
                input: crate::backend::Input::Ids,
                mask: crate::backend::Mask::Causal,
                head: Head::All,
            },
            Some(Target {
                trace: &mut batch_trace,
                prefix: "batch",
                skip: 0,
            }),
        )?;
        let full_verify_state = chain_state(&model)?;
        for layer in 0..model.model_spec.layers.len() {
            for point in ["norm1", "mixer_out", "o_proj", "post_attention", "norm2"] {
                let expected = scalar_trace.values(&format!("scalar.{layer}.debug.{point}"))?;
                let actual = batch_trace.values(&format!("batch.{layer}.debug.{point}"))?;
                ensure!(
                    actual.len() == rows * expected.len(),
                    "chain boundary trace extent"
                );
                let row0 = &actual[..expected.len()];
                let cell = format!("moe.chain.boundary.c{chunk}.p{prefix}.l{layer}.{point}");
                let mismatches = crate::numerics::verify::bit_mismatches(&cell, row0, &expected)?;
                let (maximum, _) = crate::numerics::verify::max_abs_rmse(&cell, row0, &expected)?;
                println!(
                    "CHAIN_BOUNDARY chunk={chunk} prefix={prefix} layer={layer} point={point} row0_mismatches={mismatches} max_abs={maximum}"
                );
                defects += mismatches;
            }
        }
        let spec = model.spec.as_ref().context("chain missing")?;
        let actual = stream.clone_dtoh(&spec.logits)?;
        let logit_mismatches = actual
            .iter()
            .zip(&logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let actual = stream.clone_dtoh(
            &model
                .hidden_capture
                .as_ref()
                .context("verify taps missing")?
                .values
                .slice(..rows * width),
        )?;
        let tap_mismatches = actual
            .iter()
            .zip(&captures)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let id_mismatches = stream
            .clone_dtoh(&spec.predictions)?
            .iter()
            .zip(&predictions)
            .filter(|(a, b)| a != b)
            .count();
        defects += logit_mismatches + tap_mismatches + id_mismatches;
        for accepted in (0..=rows).rev() {
            restore_chain_state(&mut model, &full_verify_state)?;
            let spec = model.spec.as_ref().context("chain missing")?;
            spec.checkpoint
                .as_ref()
                .context("chain checkpoint missing")?
                .select_prefix(&mut model.state, &snapshots, accepted, &stream)?;
            let snapshot_gdn = model
                .state
                .gdn
                .iter()
                .map(|g| Ok((stream.clone_dtoh(&g.s)?, stream.clone_dtoh(&g.history)?)))
                .collect::<Result<Vec<_>>>()?;
            restore_chain_state(&mut model, &full_verify_state)?;
            let spec = model.spec.as_ref().context("chain missing")?;
            spec.checkpoint
                .as_ref()
                .context("chain checkpoint missing")?
                .restore_for_replay(&mut model.state, accepted, rows, &stream)?;
            if accepted > 0 && accepted < rows {
                model.replay_gdn_prefix(prefix, accepted)?;
            }
            let mut snapshot_mismatches = 0;
            for (live, (exp_s, exp_h)) in model.state.gdn.iter().zip(&snapshot_gdn) {
                let live_s = stream.clone_dtoh(&live.s)?;
                let live_h = stream.clone_dtoh(&live.history)?;
                snapshot_mismatches += live_s
                    .iter()
                    .zip(exp_s)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
                    + live_h
                        .iter()
                        .zip(exp_h)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
            }
            let actual = chain_state(&model)?;
            let mismatches = actual
                .iter()
                .zip(&expected_states[accepted])
                .filter(|(a, b)| a != b)
                .count();
            defects += mismatches + snapshot_mismatches;
            println!(
                "{} minicpm_chain_prefix prefix={prefix} accepted={accepted} state_bit_mismatches={mismatches} snapshot_gdn_bit_mismatches={snapshot_mismatches}",
                if mismatches + snapshot_mismatches == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                }
            );
            if accepted == crate::plan::gdn::MIN_VERIFY_ROWS as usize + 1 {
                let conv_dim = crate::plan::op_contract::GdnSpec::from_model(&model.model_spec)?
                    .conv_dim()? as usize;
                let word_idx = (accepted - 1) * conv_dim;
                let orig = {
                    let qkv = &mut model.spec.as_mut().context("chain missing")?.gdn_inputs[0].qkv;
                    let orig = stream.clone_dtoh(&qkv.slice(word_idx..word_idx + 1))?;
                    let flipped = [bf16::from_f32(orig[0].to_f32() + 1.0)];
                    stream.memcpy_htod(&flipped, &mut qkv.slice_mut(word_idx..word_idx + 1))?;
                    orig
                };
                model
                    .spec
                    .as_ref()
                    .context("chain missing")?
                    .checkpoint
                    .as_ref()
                    .context("chain checkpoint missing")?
                    .restore_for_replay(&mut model.state, accepted, rows, &stream)?;
                model.replay_gdn_prefix(prefix, accepted)?;
                let perturbed_s = stream.clone_dtoh(&model.state.gdn[0].s)?;
                let perturbed_h = stream.clone_dtoh(&model.state.gdn[0].history)?;
                let control_diff = perturbed_s
                    .iter()
                    .zip(&snapshot_gdn[0].0)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
                    + perturbed_h
                        .iter()
                        .zip(&snapshot_gdn[0].1)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                perturbed_gdn_control += control_diff;
                stream.memcpy_htod(
                    &orig,
                    &mut model.spec.as_mut().context("chain missing")?.gdn_inputs[0]
                        .qkv
                        .slice_mut(word_idx..word_idx + 1),
                )?;
            }
        }
        println!(
            "{} minicpm_chain_verify prefix={prefix} rows={rows} logits_bit_mismatches={logit_mismatches} capture_bit_mismatches={tap_mismatches} id_mismatches={id_mismatches}",
            if logit_mismatches + tap_mismatches + id_mismatches == 0 {
                "PASS"
            } else {
                "DEFECT"
            }
        );
    }
    let mut ids = crate::serve::detok::Shared::load(&target)?.encode(
        "Explain the thermodynamic efficiency limit of a regenerative Brayton cycle, \
         derive the pressure ratio that maximizes specific work for an ideal gas with gamma = 1.4, \
         and write a Rust function `fn optimal_pressure_ratio(t_min: f64, t_max: f64, gamma: f64) -> f64` \
         with unit assertions. Then compare SQLite WAL checkpointing against PostgreSQL MVCC vacuuming \
         under concurrent read-heavy OLTP workloads, summarize the Byzantine fault tolerance safety proof \
         for three-phase commit vs HotStuff quorum certificates, and translate the summary into concise \
         Chinese, Japanese, and French bullet points with numerical latency examples. Finally, analyze \
         CRISPR-Cas9 off-target cleavage kinetics using Michaelis-Menten enzyme rate equations, derive \
         the discrete Fourier transform convolution theorem over finite cyclic groups Z/NZ, implement \
         an iterative Cooley-Tukey radix-2 FFT butterfly loop in C99, outline the Black-Scholes-Merton \
         partial differential equation boundary conditions for a European call option under constant volatility, \
         and discuss tectonic plate subduction zone seismic wave attenuation across oceanic lithosphere.",
    )?;
    ids.truncate(224);
    ensure!(
        ids.len() == 224,
        "chain verify prompt too short: {}",
        ids.len()
    );
    model.reset()?;
    model.prefill(&ids, None)?;
    let mut greedy = Vec::new();
    let mut greedy_states = vec![chain_state(&model)?];
    let mut greedy_logits = Vec::new();
    let mut greedy_taps = Vec::new();
    model
        .spec
        .as_mut()
        .context("chain missing")?
        .checkpoint
        .as_mut()
        .context("checkpoint missing")?
        .save(&model.state, &model.work.token, ids.len(), &stream, None)?;
    let mut greedy_trace = Trace::all_layers();
    for row in 0..rows {
        greedy.push(model.decode(false, (row == 2).then_some((&mut greedy_trace, "greedy")))?);
        greedy_states.push(chain_state(&model)?);
        greedy_logits.push(stream.clone_dtoh(&model.work.logits)?);
        greedy_taps.extend(
            stream.clone_dtoh(
                &model
                    .hidden_capture
                    .as_ref()
                    .context("greedy taps missing")?
                    .values
                    .slice(..width),
            )?,
        );
    }
    let greedy_taps = stream.clone_htod(&greedy_taps)?;
    let (cold_schedule, schedule) = {
        let spec = model.spec.as_ref().context("chain missing")?;
        (spec.cold_verify_schedule, spec.verify_schedule)
    };
    let slots_layout = model
        .moe_slots
        .as_ref()
        .context("chain slots missing")?
        .storage
        .layout();
    let slots_total: u32 = (0..model.model_spec.layers.len())
        .map(|layer| slots_layout.slot_count(layer as u32))
        .sum::<Result<u32>>()?;
    let total_experts = u32::try_from(model.model_spec.layers.len())?
        * model.model_spec.moe.context("chain MoE missing")?.experts;
    let k_max = schedule.max_rows;
    println!(
        "minicpm_chain_schedule {}",
        serde_json::json!({
            "expert_format": model.model_spec.expert_format,
            "slots_total": slots_total,
            "total_experts": total_experts,
            "cold_schedule": cold_schedule,
            "prefill_schedule": schedule,
        })
    );
    ensure!(
        slots_total == total_experts || schedule != cold_schedule,
        "Runner FAIL prefill did not refresh verify_schedule from cold prior: {schedule:?}"
    );
    ensure!(
        crate::models::dspark::select_verify_rows(
            &[1.0; 15],
            crate::models::dspark::MIN_MOE_VERIFY_ROWS,
            &schedule,
        )? == k_max,
        "Runner FAIL schedule max_rows={k_max} not enforced at unit confidence"
    );
    if model.model_spec.expert_format == Some(crate::model_spec::ExpertFormat::Fp8W8a16) {
        ensure!(
            k_max == rows,
            "Runner FAIL FP8 chain schedule capped max_rows={k_max} below {rows}"
        );
    } else if slots_total < total_experts {
        ensure!(
            (crate::models::dspark::MIN_MOE_VERIFY_ROWS..rows).contains(&k_max),
            "Runner FAIL partial-residency BF16 schedule did not cap max_rows below {rows}: {schedule:?}"
        );
    }
    let max_forced = if k_max < rows { k_max + 1 } else { rows };
    let cases: Vec<(Option<usize>, usize, usize, Option<u32>)> = if k_max == rows {
        vec![
            (Some(2), 1, 8, None),
            (Some(3), 2, 8, None),
            (Some(4), 3, 8, None),
            (Some(5), 2, 8, None),
            (Some(5), 4, 8, None),
            (Some(6), 5, 8, None),
            (Some(7), 6, 8, None),
            (Some(8), 0, 8, None),
            (Some(8), 3, 8, None),
            (Some(8), 7, 8, None),
            (Some(8), 7, 1, None),
            (Some(8), 7, 4, None),
            (Some(8), 7, 8, Some(greedy[3])),
            (None, 8, 8, None),
        ]
    } else {
        let mut list = Vec::new();
        for w in crate::models::dspark::MIN_MOE_VERIFY_ROWS..=k_max {
            list.push((Some(w), w - 1, rows, None));
        }
        list.push((Some(k_max), 0, rows, None));
        list.push((Some(k_max), k_max / 2, rows, None));
        list.push((Some(k_max), k_max - 1, 1, None));
        list.push((Some(k_max), k_max - 1, (k_max / 2).max(1), None));
        list.push((
            Some(k_max),
            k_max - 1,
            rows,
            Some(greedy[(k_max / 2).min(k_max - 1)]),
        ));
        list.push((Some(k_max + 1), k_max, rows, None));
        list.push((Some(k_max + 1), 1, rows, None));
        list.push((None, rows, rows, None));
        list
    };
    let mut executed_graph_widths = std::collections::BTreeSet::new();
    let mut dynamic_widths = std::collections::BTreeSet::new();
    for graph in [false, true, false] {
        model.set_spec_graph(graph)?;
        for &(verify_width, matched, limit, eos) in &cases {
            model.reset()?;
            model.prefill(&ids, None)?;
            ensure!(
                model
                    .spec
                    .as_ref()
                    .context("chain missing")?
                    .verify_schedule
                    == schedule,
                "Runner FAIL post-prefill verify_schedule drifted across resets"
            );
            model
                .spec
                .as_ref()
                .context("chain missing")?
                .checkpoint
                .as_ref()
                .context("checkpoint missing")?
                .restore(&mut model.state, &mut model.work.token, &stream)?;
            let anchor = model.token()?;
            model.set_token(anchor)?;
            model.set_spec_eos(&eos.into_iter().collect::<Vec<_>>())?;
            if let Some(w) = verify_width {
                let mut proposals = greedy[..w - 1].to_vec();
                if matched < w - 1 {
                    proposals[matched] = (proposals[matched] + 1) % model.model_spec.vocab;
                }
                model
                    .spec
                    .as_mut()
                    .context("chain missing")?
                    .forced_proposals = Some(proposals);
            }
            let graph_range = super::super::super::super::engine::profile::Range::new(
                graph && cfg!(feature = "cuda"),
                c"minicpm_chain_graph",
            );
            let traced = !graph && verify_width == Some(5) && matched == 2;
            let mut commit_trace = Trace::all_layers();
            let round = model.spec_round(limit, traced.then_some(&mut commit_trace), "chain")?;
            if traced {
                let names = (0..model.model_spec.layers.len())
                    .flat_map(|layer| {
                        ["norm1", "mixer_out", "o_proj", "post_attention", "norm2"]
                            .map(move |point| format!("{layer}.debug.{point}"))
                    })
                    .chain(std::iter::once("norm".to_owned()));
                for name in names {
                    let expected = greedy_trace.values(&format!("greedy.{name}"))?;
                    let actual = commit_trace.values(&format!("chain.{name}"))?;
                    ensure!(
                        actual.len() == 5 * expected.len(),
                        "commit boundary trace extent"
                    );
                    let actual = &actual[2 * expected.len()..3 * expected.len()];
                    let cell = format!("moe.chain.commit.c{chunk}.{name}");
                    let mismatches =
                        crate::numerics::verify::bit_mismatches(&cell, actual, &expected)?;
                    let (maximum, _) =
                        crate::numerics::verify::max_abs_rmse(&cell, actual, &expected)?;
                    println!(
                        "CHAIN_COMMIT_BOUNDARY chunk={chunk} row=2 point={name} mismatches={mismatches} max_abs={maximum}"
                    );
                    defects += mismatches;
                }
            }
            drop(graph_range);
            let actual_width = round.predictions.len();
            if let Some(w) = verify_width {
                ensure!(
                    actual_width == w,
                    "Runner FAIL verify width mismatch: got {actual_width} expected {w}"
                );
            } else {
                ensure!(
                    (crate::models::dspark::MIN_MOE_VERIFY_ROWS..=k_max).contains(&actual_width),
                    "Runner FAIL dynamic verify width {actual_width} exceeded schedule max_rows={k_max}"
                );
                dynamic_widths.insert(actual_width);
            }
            if graph {
                executed_graph_widths.insert(actual_width);
            }
            let committed = round.output.len();
            ensure!(
                committed > 0 && committed <= actual_width,
                "Runner FAIL transaction committed extent"
            );
            let mut expected = if let Some(w) = verify_width {
                greedy[..(matched + 1).min(w).min(limit)].to_vec()
            } else {
                greedy[..committed].to_vec()
            };
            if let Some(index) = expected.iter().position(|id| Some(*id) == eos) {
                expected.truncate(index + 1);
            }
            let output_mismatches = usize::from(round.output != expected)
                + usize::from(round.accepted + 1 != committed);
            let boundary_mismatches = usize::from(model.position != ids.len() + committed)
                + usize::from(model.pending_token != expected.last().copied())
                + usize::from(
                    model.committed_prefix_ids
                        != ids
                            .iter()
                            .copied()
                            .chain(std::iter::once(anchor))
                            .chain(expected.iter().copied().take(committed - 1))
                            .collect::<Vec<_>>(),
                );
            let actual = chain_state(&model)?;
            let state_mismatches = actual
                .iter()
                .zip(&greedy_states[committed])
                .filter(|(a, b)| a != b)
                .count();
            let actual = stream.clone_dtoh(&model.work.logits)?;
            let logit_mismatches = actual
                .iter()
                .zip(&greedy_logits[committed - 1])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let draft = &mut model.spec.as_mut().context("chain missing")?.draft;
            let mut actual = Trace::default();
            draft.snapshot_kv(&mut actual, ids.len(), draft_rows)?;
            draft.restore_kv(ids.len(), 0)?;
            draft.inject(
                &greedy_taps,
                committed,
                ids.len(),
                super::super::super::super::ops::draft::Compute {
                    ops: &model.ops,
                    blas: &mut model.blas,
                },
                None,
            )?;
            let mut expected_kv = Trace::default();
            draft.snapshot_kv(&mut expected_kv, ids.len(), draft_rows)?;
            let mut draft_mismatches = 0;
            for layer in 0..draft.config.num_hidden_layers {
                for name in [format!("kv_k_{layer}"), format!("kv_v_{layer}")] {
                    draft_mismatches += actual
                        .values(&name)?
                        .iter()
                        .zip(expected_kv.values(&name)?)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
            }
            let mismatches = output_mismatches
                + boundary_mismatches
                + state_mismatches
                + logit_mismatches
                + draft_mismatches;
            defects += mismatches;
            println!(
                "{} minicpm_chain_commit graph={graph} verify_width={actual_width} forced={verify_width:?} matched={matched} limit={limit} eos={eos:?} accepted={} committed={committed} output_mismatches={output_mismatches} boundary_mismatches={boundary_mismatches} state_bit_mismatches={state_mismatches} logits_bit_mismatches={logit_mismatches} draft_kv_bit_mismatches={draft_mismatches}",
                if mismatches == 0 { "PASS" } else { "DEFECT" },
                round.accepted
            );
        }
    }
    ensure!(
        executed_graph_widths
            == (crate::models::dspark::MIN_MOE_VERIFY_ROWS..=max_forced).collect(),
        "Runner FAIL not all expected verify widths 2..={max_forced} executed in graph mode: {executed_graph_widths:?}"
    );
    if k_max < rows {
        ensure!(
            !dynamic_widths.contains(&(k_max + 1)),
            "Runner FAIL dynamic selection chose forced-only width {} above k_max={k_max}",
            k_max + 1
        );
    }
    for graph in [false, true, false] {
        model.set_spec_graph(graph)?;
        model.reset()?;
        model.prefill(&ids, None)?;
        let before = chain_state(&model)?;
        let mut draft_before = Trace::default();
        model
            .spec
            .as_ref()
            .context("chain missing")?
            .draft
            .snapshot_kv(&mut draft_before, ids.len(), draft_rows)?;
        let pending = model.pending_token;
        let missing = if graph {
            model
                .spec
                .as_mut()
                .context("chain missing")?
                .forced_proposals = Some(greedy[..rows - 1].to_vec());
            model.spec.as_mut().context("chain missing")?.inject_graphs[7].take()
        } else {
            model.capture_fail_after_layer = Some((0, 1));
            None
        };
        let error = model
            .spec_round(8, None, "chain_error")
            .err()
            .context("Runner FAIL transaction fault was ignored")?;
        if graph {
            ensure!(
                error
                    .to_string()
                    .contains("MoE commit graph rows=8 missing before Ready"),
                "Runner FAIL graph fault reached a different failure: {error}"
            );
            model.spec.as_mut().context("chain missing")?.inject_graphs[7] = missing;
        } else {
            ensure!(
                error.to_string().contains("injected capture failure"),
                "Runner FAIL eager fault reached a different failure: {error}"
            );
        }
        model.capture_fail_after_layer = None;
        ensure!(
            model.poisoned,
            "Runner FAIL transaction fault was not exposed"
        );
        let mut error_mismatches = usize::from(chain_state(&model)? != before)
            + usize::from(
                model.position != ids.len()
                    || model.pending_token != pending
                    || model.committed_prefix_ids != ids,
            );
        let mut draft_after = Trace::default();
        let draft = &model.spec.as_ref().context("chain missing")?.draft;
        draft.snapshot_kv(&mut draft_after, ids.len(), draft_rows)?;
        for layer in 0..draft.config.num_hidden_layers {
            for name in [format!("kv_k_{layer}"), format!("kv_v_{layer}")] {
                error_mismatches += draft_before
                    .values(&name)?
                    .iter()
                    .zip(draft_after.values(&name)?)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
        }
        defects += error_mismatches;
        println!(
            "{} minicpm_chain_error graph={graph} restored_bit_mismatches={error_mismatches} poisoned=true",
            if error_mismatches == 0 {
                "PASS"
            } else {
                "DEFECT"
            }
        );
        model.reset()?;
    }
    ensure!(
        wrong_layer > 0,
        "Runner FAIL wrong-layer capture control was not detected"
    );
    ensure!(
        perturbed_gdn_control > 0,
        "Runner FAIL planted gdn_inputs perturbation control was not detected"
    );
    println!(
        "{} minicpm_chain_verify_end chunk={chunk} rows=8 graph_widths=2..={max_forced} prefixes=7,17,65,125,129,224 accepted=0..8 wrong_layer_mismatches={wrong_layer} perturbed_gdn_mismatches={perturbed_gdn_control} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(
        defects == 0,
        "DEFECT production chain verification cells={defects}"
    );
    Ok(())
}

#[test]
#[ignore = "GPU lease, published hybrid FP8, media fixtures/reference, output and pinned runtime"]
fn hybrid_media_identity_gpu() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("media model missing")?);
    let specification = crate::model_spec::ModelSpec::read(&model)?;
    let qwen = specification.architecture == crate::model_spec::Architecture::Qwen35Text;
    ensure!(
        qwen || specification.architecture == crate::model_spec::Architecture::MiniCpmV47,
        "media gate architecture unsupported"
    );
    let vocab = specification.vocab as usize;
    let cases: &[&str] = if qwen {
        &["image_hockey", "image_boat"]
    } else {
        &[
            "image_hockey_16x",
            "image_boat_16x",
            "video_football_16x",
            "video_control_same_grid_16x",
            "video_control_clip2_16x",
        ]
    };
    let input_dir = PathBuf::from(
        std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("media inputs missing")?,
    );
    let reference =
        PathBuf::from(std::env::var_os("FF_DENSE_REFERENCE").context("media reference missing")?);
    let output =
        PathBuf::from(std::env::var_os("FF_DENSE_CAPTURE_DIR").context("FF_DENSE_CAPTURE_DIR")?);
    let settings = Settings {
        runtime_dir: Some(PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("media runtime missing")?,
        )),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        kv_format: crate::generate::kv::KvFormat::Bf16,
    };
    #[cfg(feature = "rocm")]
    let limits: serde_json::Value = serde_json::from_str(if qwen {
        include_str!("../../../../../../tests/fixtures/q38_reference.json")
    } else {
        include_str!("../../../../../../tests/fixtures/minicpm_reference.json")
    })?;
    #[cfg(feature = "rocm")]
    ensure!(
        limits["media_limits"].is_object(),
        "media limits are not frozen"
    );
    Engine::calibrate(&model, 0, 4352, Some(129), settings.clone())?;
    let mut engine = Engine::load(&model, 0, 4352, Some(129), settings)?;
    ensure!(
        engine.model_spec.vocab as usize == vocab,
        "media vocabulary mismatch"
    );
    let mut first_logits = Vec::new();
    let mut defects = 0;
    for &case in cases {
        let filename = if qwen {
            format!("{case}-input.safetensors")
        } else {
            format!("{case}.safetensors")
        };
        let bytes = std::fs::read(input_dir.join(filename))?;
        let input = Input::read(&SafeTensors::deserialize(&bytes)?, case)?;
        let bytes = std::fs::read(reference.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        ensure!(
            source.tensor("logits")?.shape() == [32, vocab],
            "media reference logits must be [32,vocab]"
        );
        let expected = floats(&source, "logits")?;
        let forced = integers(&source, "tokens")?;
        ensure!(
            forced.len() == 32 && forced.iter().all(|&id| id < vocab as u32),
            "media reference token extent/range"
        );
        let mut eager = Vec::new();
        for (repeat, graph) in [false, true, false].into_iter().enumerate() {
            engine.reset()?;
            let mut token = engine.prefill_multimodal(&input.packed(), None)?;
            let mut captured = Vec::with_capacity(expected.len());
            let mut predictions = Vec::with_capacity(32);
            let (mut max_error, mut rms_error) = (0.0f64, 0.0f64);
            let mut min_margin = f32::INFINITY;
            let mut cell_defects = 0;
            for step in 0..32 {
                if step > 0 {
                    engine.set_token(forced[step - 1])?;
                    token = engine.decode(graph, None)?;
                }
                ensure!(
                    engine.position == input.ids.len() + step,
                    "media absolute position mismatch"
                );
                let actual = engine.decode_logits()?;
                ensure!(
                    actual.len() == vocab && actual.iter().all(|v| v.is_finite()),
                    "nonfinite or incomplete media logits"
                );
                let bits = actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                if repeat == 0 {
                    eager.push((token, bits));
                } else {
                    cell_defects += usize::from(eager[step] != (token, bits));
                }
                let wanted = &expected[step * vocab..(step + 1) * vocab];
                let scale = (wanted.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()
                    / vocab as f64)
                    .sqrt();
                ensure!(scale.is_finite() && scale > 0.0, "media reference RMS");
                let (mut largest, mut square) = (0.0f64, 0.0f64);
                let mut top = [f32::NEG_INFINITY; 2];
                for (&a, &b) in actual.iter().zip(wanted) {
                    let error = f64::from(a) - f64::from(b);
                    largest = largest.max(error.abs());
                    square += error * error;
                    if b > top[0] {
                        top = [b, top[0]];
                    } else if b > top[1] {
                        top[1] = b;
                    }
                }
                max_error = max_error.max(largest / scale);
                rms_error = rms_error.max((square / vocab as f64).sqrt() / scale);
                min_margin = min_margin.min(top[0] - top[1]);
                predictions.push(token);
                captured.extend(actual);
            }
            #[cfg(feature = "rocm")]
            {
                let bound = &limits["media_limits"][case];
                let maximum = bound["max_normalized"]
                    .as_f64()
                    .context("media max bound")?;
                let rms = bound["rms_normalized"]
                    .as_f64()
                    .context("media RMS bound")?;
                ensure!(
                    maximum.is_finite() && rms.is_finite(),
                    "nonfinite media bounds"
                );
                cell_defects += usize::from(max_error > maximum || rms_error > rms);
            }
            let calls = engine
                .qwen
                .as_ref()
                .context("media runtime absent")?
                .vision_encode_calls;
            ensure!(
                calls == 1,
                "media encoder calls={calls}, expected one per request"
            );
            engine.check_ready()?;
            if repeat == 0 {
                first_logits.push(captured[..vocab].to_vec());
                println!(
                    "MEDIA_DECODED {case} {:?}",
                    crate::format::tokenizer::decode(&model, &predictions)?
                );
            }
            let mut trace = Trace::default();
            trace.set_device(&engine.device.info.name)?;
            trace.add("logits".into(), vec![32, vocab], captured)?;
            trace.add(
                "tokens".into(),
                vec![32],
                predictions.iter().map(|&v| v as f32).collect(),
            )?;
            trace.save(&output.join(format!("{case}-repeat{repeat}.safetensors")))?;
            println!(
                "MEDIA_IDENTITY case={case} graph={graph} repeat={repeat} encoder_calls={calls} steps=32 max_normalized={max_error:e} rms_normalized={rms_error:e} min_reference_margin={min_margin} defects={cell_defects}"
            );
            defects += cell_defects;
        }
    }
    ensure!(
        first_logits
            .iter()
            .enumerate()
            .all(|(i, a)| first_logits[i + 1..].iter().all(|b| a != b)),
        "different media produced identical full-vocabulary outputs"
    );
    println!(
        "MEDIA_IDENTITY cells={} defects={defects} media_inputs={} encoder_calls={} graph_eager_repeat=true",
        3 * cases.len(),
        cases.len(),
        3 * cases.len()
    );
    ensure!(defects == 0, "media identity or model-definition DEFECT");
    Ok(())
}

pub(in crate::backend::cuda::engine::moe) fn floats(
    source: &SafeTensors<'_>,
    name: &str,
) -> Result<Vec<f32>> {
    let tensor = source.tensor(name)?;
    let values = match tensor.dtype() {
        Dtype::BF16 => tensor
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_bits(u16::from_le_bytes(*v)).to_f32())
            .collect::<Vec<_>>(),
        Dtype::F32 => tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect(),
        dtype => anyhow::bail!("reference {name} has floating dtype {dtype:?}"),
    };
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite reference {name}"
    );
    Ok(values)
}

pub(in crate::backend::cuda::engine::moe) fn integers(
    source: &SafeTensors<'_>,
    name: &str,
) -> Result<Vec<u32>> {
    let tensor = source.tensor(name)?;
    match tensor.dtype() {
        Dtype::I64 => tensor
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|v| Ok(u32::try_from(i64::from_le_bytes(*v))?))
            .collect(),
        Dtype::I32 => tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| Ok(u32::try_from(i32::from_le_bytes(*v))?))
            .collect(),
        dtype => anyhow::bail!("reference {name} has integer dtype {dtype:?}"),
    }
}

pub(in crate::backend::cuda::engine::moe) struct Input {
    pub(in crate::backend::cuda::engine::moe) ids: Vec<u32>,
    pub(in crate::backend::cuda::engine::moe) modalities: Vec<u8>,
    pub(in crate::backend::cuda::engine::moe) pixels: Vec<f32>,
    pub(in crate::backend::cuda::engine::moe) grids: Vec<ImageGrid>,
}

impl Input {
    pub(in crate::backend::cuda::engine::moe) fn read(
        source: &SafeTensors<'_>,
        case: &str,
    ) -> Result<Self> {
        let ids = integers(source, "input_ids")?;
        ensure!(
            source.tensor("input_ids")?.shape() == [1, ids.len()],
            "input ids layout"
        );
        let mut input = Self {
            ids,
            modalities: Vec::new(),
            pixels: Vec::new(),
            grids: Vec::new(),
        };
        let (pixels, sizes) = match case.split('_').next() {
            Some("text") => return Ok(input),
            Some("image") => ("pixel_values", "target_sizes"),
            Some("video") => ("pixel_values_videos", "target_sizes_videos"),
            _ => anyhow::bail!("unknown native fixture case={case}"),
        };
        input.modalities = integers(source, "mm_token_type_ids")?
            .into_iter()
            .map(|v| Ok(u8::try_from(v)?))
            .collect::<Result<_>>()?;
        input.pixels = floats(source, pixels)?;
        let sizes = integers(source, sizes)?;
        ensure!(
            sizes.len().is_multiple_of(2),
            "reference target_sizes layout"
        );
        input.grids = sizes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| ImageGrid {
                t: 1,
                h: s[0],
                w: s[1],
            })
            .collect();
        Ok(input)
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda::engine::moe) fn video(
        source: &SafeTensors<'_>,
        model: &Path,
        case: &str,
    ) -> Result<Self> {
        use crate::serve::{
            detok::Shared,
            image::{Processor, VideoOptions},
        };
        let reference = Self::read(source, case)?;
        let directory = PathBuf::from(
            std::env::var_os("FF_VIDEO_REF_DIR").context("FF_VIDEO_REF_DIR missing")?,
        );
        let clip = match case {
            "video_football_16x" => "football_4s",
            "video_control_clip2_16x" => "sample_demo_1",
            "video_control_same_grid_16x" => "boat_pan_4s",
            _ => anyhow::bail!("unknown video fixture case={case}"),
        };
        let floor: serde_json::Value = serde_json::from_slice(&std::fs::read(
            directory.join("preprocess_video_noise_floor.json"),
        )?)?;
        let measured = floor["cases"]
            .as_object()
            .context("video pixel floor cases missing")?;
        ensure!(!measured.is_empty(), "video pixel floor has no cases");
        let tolerance = measured
            .iter()
            .try_fold(0.0f64, |bound, (name, cell)| -> Result<f64> {
                Ok(bound.max(
                    cell["tv_vs_pil_diff"]["max_abs"]
                        .as_f64()
                        .with_context(|| format!("video pixel floor {name} max_abs missing"))?,
                ))
            })? as f32
            + 4.0 * f32::EPSILON;
        ensure!(
            tolerance.is_finite() && tolerance > 0.0,
            "invalid video pixel floor {case}"
        );
        let spec = crate::model_spec::ModelSpec::read(model)?;
        let vision = spec.vision.as_ref().context("video vision spec missing")?;
        let first = reference
            .ids
            .iter()
            .position(|&id| id == vision.start_token)
            .context("video opening marker missing")?;
        let last = reference
            .ids
            .iter()
            .rposition(|&id| id == vision.end_token)
            .context("video closing marker missing")?;
        ensure!(first < last, "video marker extent {case}");
        let mut prompt = reference.ids[..first].to_vec();
        prompt.push(vision.video_token);
        prompt.extend_from_slice(&reference.ids[last + 1..]);
        let tokenizer = Shared::load(model)?;
        let processor =
            Processor::load(model, Some(&tokenizer))?.context("video processor missing")?;
        let bytes = std::fs::read(directory.join("inputs").join(format!("{clip}.mp4")))?;
        let url = format!("data:video/mp4;base64,{}", base64::encode(bytes));
        let planned = processor.plan_video(
            &url,
            VideoOptions {
                max_num_frames: 4,
                stack_frames: 1,
                max_slice_nums: Some(1),
            },
            4352,
        )?;
        let video = processor.prepare_planned_video(planned)?;
        let frames = video.frames.len();
        let (ids, prepared) = processor.expand(&prompt, Vec::new(), vec![video], 4352)?;
        let input = Self {
            ids,
            modalities: prepared.modality_ids,
            pixels: prepared.pixel_values,
            grids: prepared.grids,
        };
        ensure!(
            input.ids == reference.ids
                && input.modalities == reference.modalities
                && input.grids == reference.grids,
            "video preprocessing ids/modality/grid mismatch {case}"
        );
        ensure!(
            input.pixels.len() == reference.pixels.len()
                && input.pixels.iter().all(|value| value.is_finite()),
            "video pixel extent/finite check {case}"
        );
        let (error, _) = crate::numerics::verify::max_abs_rmse(
            &format!("moe.video.{case}"),
            &input.pixels,
            &reference.pixels,
        )?;
        ensure!(
            error <= f64::from(tolerance),
            "video preprocess {case} pixel max={error} > {tolerance}"
        );
        let axes = input.packed().validate(&spec, 4352)?.packed_axes()?;
        let expected = integers(source, "canvas_position_ids")?;
        ensure!(
            expected.len() == 3 * input.ids.len(),
            "video reference canvas extent {case}"
        );
        ensure!(
            (0..3).all(
                |axis| (0..input.ids.len()).all(|row| i64::from(axes[3 * row + axis])
                    == i64::from(expected[axis * input.ids.len() + row]))
            ),
            "video canvas mismatch {case}"
        );
        ensure!(
            frames == integers(source, "sampled_frame_indices")?.len(),
            "video frame count mismatch {case}"
        );
        println!(
            "PASS minicpm_video_preprocess {case} frames={frames} modality=2 ids={} pixel_max={error} measured_floor={tolerance}",
            input.ids.len()
        );
        Ok(input)
    }

    pub(in crate::backend::cuda::engine::moe) fn packed(&self) -> MultimodalInput<'_> {
        MultimodalInput {
            audio: &[],
            input_ids: &self.ids,
            modality_ids: &self.modalities,
            pixel_values: &self.pixels,
            grids: &self.grids,
        }
    }
}
