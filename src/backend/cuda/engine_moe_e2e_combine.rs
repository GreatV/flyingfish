#[test]
#[ignore = "requires 2 GPUs, published MiniCPM FF_MODEL and FLYINGFISH_RUNTIME_DIR"]
fn minicpm_two_gpu_split_combine_invariance_gpu() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("split combine model missing")?);
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("split combine runtime missing")?,
    );
    ensure!(
        CudaContext::device_count()? >= 2,
        "Runner FAIL minicpm_two_gpu_split_combine_invariance_gpu requires >= 2 CUDA devices"
    );
    let forced: Vec<u32> =
        serde_json::from_slice(&std::fs::read(runtime.join("placement-prefix.json"))?)?;
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    let format = spec
        .expert_format
        .context("Runner FAIL split combine expert format missing")?;
    ensure!(
        forced.len() >= 16 && forced.iter().all(|&id| id < spec.vocab),
        "Runner FAIL split combine forced prefix"
    );
    let settings = Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    let load_invariant = |disable_peer: bool| -> Result<Engine> {
        crate::backend::cuda::DISABLE_PEER
            .store(disable_peer, std::sync::atomic::Ordering::Relaxed);
        let started = Instant::now();
        let loaded = Engine::load_kind(&model, 0, 4352, None, settings.clone(), true);
        crate::backend::cuda::DISABLE_PEER.store(false, std::sync::atomic::Ordering::Relaxed);
        let mut engine = loaded?;
        engine.bind_invariant_arithmetic()?;
        engine.reset()?;
        engine.prepare_graphs()?;
        engine.closure.expect_captures(engine.graphs.len())?;
        engine.check_graphs()?;
        engine.reset()?;
        engine.closure.ready(started)?;
        engine.check_ready()?;
        Ok(engine)
    };
    let geometry = crate::experts::catalogue::ExpertGeometry::from_model(&spec)?;
    let freq = vec![vec![1.0; geometry.experts as usize]; geometry.layers as usize];
    let run_seq = |engine: &mut Engine, graph: bool| -> Result<(Vec<f32>, Vec<u32>, [u64; 5])> {
        engine.reset()?;
        let slots = engine
            .moe_slots
            .as_mut()
            .context("split combine slots missing")?;
        slots.begin_request(&freq)?;
        slots.freeze_probe_admissions()?;
        let before = engine
            .moe
            .as_ref()
            .context("split combine decode missing")?
            .stats;
        for &id in &forced[..16] {
            engine.set_token(id)?;
            engine.decode(graph, None)?;
        }
        engine.device.stream.synchronize()?;
        let after = engine
            .moe
            .as_ref()
            .context("split combine decode missing")?
            .stats;
        let mut delta = [0u64; 5];
        for i in 0..5 {
            delta[i] = after[i] - before[i];
        }
        Ok((
            engine.decode_logits()?,
            super::tests::graph_state(engine)?,
            delta,
        ))
    };
    let total_layers = spec.layers.len() as u32;
    let mut single = load_invariant(true)?;
    let single_slots = single.moe_slots.as_ref().context("single slots missing")?;
    let single_layout = single_slots.storage.layout();
    let single_gpu0_slots: u32 = (0..single_layout.gpu0_layers().min(total_layers))
        .map(|l| single_layout.slot_count(l))
        .sum::<Result<u32>>()?;
    let single_gpu1_slots: u32 = (single_layout.gpu0_layers().min(total_layers)..total_layers)
        .map(|l| single_layout.slot_count(l))
        .sum::<Result<u32>>()?;
    let single_engaged = single_slots.storage.has_peer() || single_gpu1_slots > 0;
    ensure!(
        !single_engaged && single.has_moe_segments() && !single_slots.all_resident(),
        "Runner FAIL single-GPU partial residency invariant"
    );
    println!(
        "PASS t29_topology_placement arm=single_gpu gpu0_layers={} gpu0_slots={single_gpu0_slots} gpu1_slots={single_gpu1_slots} host_blocks={} multi_device_engaged={single_engaged}",
        single_layout.gpu0_layers(),
        single_layout.host_blocks(),
    );
    let (ref_logits, ref_state, single_eager_stats) = run_seq(&mut single, false)?;
    let (single_graph_logits, single_graph_state, single_graph_stats) = run_seq(&mut single, true)?;
    ensure!(
        single_eager_stats[2] > 0 && single_graph_stats[2] > 0,
        "Runner FAIL single-GPU partial residency executed zero CPU misses eager={single_eager_stats:?} graph={single_graph_stats:?}"
    );
    drop(single);

    let mut two_gpu = load_invariant(false)?;
    let two_slots = two_gpu
        .moe_slots
        .as_ref()
        .context("two-GPU slots missing")?;
    let two_layout = two_slots.storage.layout();
    let two_gpu0_slots: u32 = (0..two_layout.gpu0_layers().min(total_layers))
        .map(|l| two_layout.slot_count(l))
        .sum::<Result<u32>>()?;
    let two_gpu1_slots: u32 = (two_layout.gpu0_layers().min(total_layers)..total_layers)
        .map(|l| two_layout.slot_count(l))
        .sum::<Result<u32>>()?;
    let two_engaged = two_slots.storage.has_peer() && two_gpu1_slots > 0;
    let two_full = two_slots.all_resident();
    let two_graph_ok = if two_full {
        two_gpu.graph.is_some() && !two_gpu.has_moe_segments() && !two_gpu.has_moe_peer_tail()
    } else {
        two_layout.gpu0_layers() < total_layers
            && two_gpu.graph.is_none()
            && two_gpu.has_moe_segments()
            && two_gpu.has_moe_peer_tail()
    };
    ensure!(
        two_engaged
            && two_graph_ok
            && two_gpu
                .moe
                .as_ref()
                .context("two-GPU decode missing")?
                .peer
                .is_some(),
        "Runner FAIL two-GPU graph invariant full={two_full}"
    );
    println!(
        "PASS t29_topology_placement arm=two_gpu gpu0_layers={} gpu0_slots={two_gpu0_slots} gpu1_slots={two_gpu1_slots} host_blocks={} full_residency={two_full} peer_tail={} multi_device_engaged={two_engaged}",
        two_layout.gpu0_layers(),
        two_layout.host_blocks(),
        two_gpu.has_moe_peer_tail(),
    );
    let (peer_eager_logits, peer_eager_state, peer_eager_stats) = run_seq(&mut two_gpu, false)?;
    let (peer_graph_logits, peer_graph_state, peer_graph_stats) = run_seq(&mut two_gpu, true)?;
    let expected_choices = 16 * u64::from(total_layers) * 8;
    let peer_stats_ok = if two_full {
        peer_eager_stats[1] == expected_choices && peer_eager_stats[2] == 0
    } else {
        peer_eager_stats[1] + peer_eager_stats[2] == expected_choices
            && peer_eager_stats[2] < single_eager_stats[2]
    };
    ensure!(
        peer_stats_ok && peer_graph_stats == peer_eager_stats,
        "Runner FAIL two-GPU residency stats full={two_full} single={single_eager_stats:?} eager={peer_eager_stats:?} graph={peer_graph_stats:?}"
    );
    let mut defects = 0;
    for (label, logits, state) in [
        (
            "single_graph_vs_eager",
            &single_graph_logits,
            &single_graph_state,
        ),
        (
            "two_gpu_eager_vs_single",
            &peer_eager_logits,
            &peer_eager_state,
        ),
        (
            "two_gpu_graph_vs_single",
            &peer_graph_logits,
            &peer_graph_state,
        ),
    ] {
        defects += placement_compare(label, &ref_logits, logits, None)?;
        let state_diff = ref_state.iter().zip(state).filter(|(a, b)| a != b).count()
            + ref_state.len().abs_diff(state.len());
        defects += usize::from(state_diff != 0);
        println!(
            "{} split_combine_full_state arm={label} words={} bit_mismatches={state_diff}",
            if state_diff == 0 { "PASS" } else { "DEFECT" },
            state.len()
        );
    }

    two_gpu
        .moe
        .as_mut()
        .context("two-GPU decode missing")?
        .peer
        .as_mut()
        .context("two-GPU peer missing")?
        .perturb_word = Some((0, 0x7bff));
    two_gpu.clear_moe_graphs();
    two_gpu.closure = Rc::new(crate::backend::cuda::closure::Closure::new(
        false,
        "minicpm_two_gpu_split_combine".into(),
    ));
    two_gpu.closure.freeze_fixed()?;
    two_gpu.reset()?;
    two_gpu.declare_graphs()?;
    two_gpu.prepare_graphs()?;
    two_gpu.closure.expect_captures(two_gpu.graphs.len())?;
    two_gpu.check_graphs()?;
    two_gpu.reset()?;
    two_gpu.closure.ready(Instant::now())?;
    for (label, graph) in [("perturbed_eager", false), ("perturbed_graph", true)] {
        let (logits, state, _) = run_seq(&mut two_gpu, graph)?;
        let logit_diff = ref_logits
            .iter()
            .zip(&logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let state_diff = ref_state.iter().zip(&state).filter(|(a, b)| a != b).count();
        ensure!(
            logit_diff > 0 && state_diff > 0,
            "Runner FAIL planted routed_peer perturbation was not detected in {label}"
        );
        println!(
            "PASS split_combine_full_control arm={label} logit_bit_mismatches={logit_diff} state_bit_mismatches={state_diff}"
        );
    }
    println!(
        "{} minicpm_two_gpu_split_combine_invariance format={format:?} steps=16 eager_graph_bitwise=true perturbed_routed_peer_detected=true defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(
        defects == 0,
        "DEFECT minicpm_two_gpu_split_combine_invariance={defects}"
    );
    Ok(())
}

fn run_prefill_combine_case(
    engine: &mut Engine,
    case: &str,
    ids: &[u32],
    probe_dir: Option<&Path>,
) -> Result<usize> {
    let hidden = engine.model_spec.hidden as usize;
    let total_layers = engine.model_spec.layers.len() as u32;
    let (gpu0_layers, span_rows, wave_rows, slots_per_layer, has_peer) = {
        let slots = engine
            .moe_slots
            .as_ref()
            .context("prefill combine slots missing")?;
        let layout = slots.storage.layout();
        let counts = (0..total_layers)
            .map(|l| layout.slot_count(l))
            .collect::<Result<Vec<_>>>()?;
        let prefill = engine
            .moe_prefill
            .as_ref()
            .context("prefill combine executor missing")?;
        (
            prefill.capacity.gpu0_layers,
            prefill.capacity.span_rows,
            prefill.capacity.wave_rows,
            counts,
            slots.storage.has_peer(),
        )
    };
    if CudaContext::device_count()? >= 2 {
        ensure!(
            has_peer && gpu0_layers < total_layers,
            "Runner FAIL 2-GPU peer prefill was not engaged: has_peer={has_peer} gpu0_layers={gpu0_layers}"
        );
    }
    let keep = ids.len().min(64);
    engine.reset()?;
    let mut trace = Trace::default();
    let mut capture_bits = Vec::new();
    let first_req0 = engine.prefill_moe_chunks(ids, Some(&mut trace), keep, &mut |eng, wave| {
        if let Some(capture) = &eng.hidden_capture {
            let ctx_rows = capture.values.len() / capture.width;
            let base = eng.committed_prefix_ids.len() % ctx_rows;
            let start = base * capture.width;
            let end = (base + wave.len()) * capture.width;
            let slice = eng
                .device
                .stream
                .clone_dtoh(&capture.values.slice(start..end))?;
            capture_bits.extend(slice.into_iter().map(bf16::to_bits));
        }
        Ok(())
    })?;
    let logits_req0: Vec<u32> = engine
        .decode_logits()?
        .into_iter()
        .map(|v| {
            ensure!(v.is_finite(), "Runner FAIL nonfinite req0 logits {case}");
            Ok(v.to_bits())
        })
        .collect::<Result<_>>()?;
    let mut layer_tail_bits = Vec::with_capacity(total_layers as usize * keep * hidden);
    for layer in 0..total_layers as usize {
        for v in tail(&trace, &format!("layer.{layer}"), keep * hidden)? {
            ensure!(
                v.is_finite(),
                "Runner FAIL nonfinite layer.{layer} trace {case}"
            );
            layer_tail_bits.push(bf16::from_f32(v).to_bits());
        }
    }
    let norm_tail_bits: Vec<u16> = tail(&trace, "norm", keep * hidden)?
        .into_iter()
        .map(|v| {
            ensure!(v.is_finite(), "Runner FAIL nonfinite norm trace {case}");
            Ok(bf16::from_f32(v).to_bits())
        })
        .collect::<Result<_>>()?;
    if let Some(capture) = &engine.hidden_capture {
        ensure!(
            capture_bits.len() == ids.len() * capture.width,
            "Runner FAIL hidden_capture extent {}/{} for {case}",
            capture_bits.len(),
            ids.len() * capture.width
        );
    }

    engine.reset()?;
    let profile = probe_dir.is_none();
    if profile {
        engine.profiler_start()?;
    }
    let prefill_range = super::super::super::profile::Range::new(profile, c"t33_prefill");
    let first_req1 = engine.prefill(ids, None)?;
    engine.device.stream.synchronize()?;
    drop(prefill_range);
    let logits_req1: Vec<u32> = engine
        .decode_logits()?
        .into_iter()
        .map(|v| {
            ensure!(v.is_finite(), "Runner FAIL nonfinite req1 logits {case}");
            Ok(v.to_bits())
        })
        .collect::<Result<_>>()?;
    let decode_range = super::super::super::profile::Range::new(profile, c"t33_eager_decode");
    let tok1 = engine.decode(false, None)?;
    engine.set_token(tok1)?;
    let tok2 = engine.decode(false, None)?;
    engine.device.stream.synchronize()?;
    drop(decode_range);
    if profile {
        engine.profiler_stop()?;
    }
    engine.check_logits()?;
    let logits_decode: Vec<u32> = engine
        .decode_logits()?
        .into_iter()
        .map(|v| {
            ensure!(v.is_finite(), "Runner FAIL nonfinite decode logits {case}");
            Ok(v.to_bits())
        })
        .collect::<Result<_>>()?;
    ensure!(
        first_req0 == first_req1,
        "DEFECT cold vs warm prefill first token mismatch {case}: {first_req0} != {first_req1}"
    );

    let Some(dir) = probe_dir else {
        println!(
            "PASS minicpm_prefill_combine_profile {}",
            serde_json::json!({
                "case": case,
                "rows": ids.len(),
                "capacity": engine.capacity,
                "chunk_rows": engine.chunk,
                "span_rows": span_rows,
                "wave_rows": wave_rows,
                "gpu0_layers": gpu0_layers,
                "has_peer": has_peer,
                "first_token": first_req1,
                "eager_decode_tokens": [tok1, tok2],
            })
        );
        return Ok(0);
    };

    let meta_path = dir.join(format!("{case}.json"));
    let bin_path = dir.join(format!("{case}.bin"));
    let mut payload = Vec::with_capacity(
        (layer_tail_bits.len() + norm_tail_bits.len() + capture_bits.len()) * 2
            + (logits_req0.len() + logits_req1.len() + logits_decode.len()) * 4,
    );
    for &w in layer_tail_bits
        .iter()
        .chain(&norm_tail_bits)
        .chain(&capture_bits)
    {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    for &w in logits_req0.iter().chain(&logits_req1).chain(&logits_decode) {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    let meta = serde_json::json!({
        "case": case,
        "rows": ids.len(),
        "keep": keep,
        "capacity": engine.capacity,
        "chunk_rows": engine.chunk,
        "span_rows": span_rows,
        "wave_rows": wave_rows,
        "gpu0_layers": gpu0_layers,
        "has_peer": has_peer,
        "slots_per_layer": slots_per_layer,
        "layer_tail_len": layer_tail_bits.len(),
        "norm_tail_len": norm_tail_bits.len(),
        "capture_len": capture_bits.len(),
        "logits_len": logits_req0.len(),
        "first_token": first_req1,
        "eager_decode_tokens": [tok1, tok2],
    });
    if !meta_path.exists() {
        std::fs::write(&bin_path, &payload)?;
        std::fs::write(&meta_path, serde_json::to_vec_pretty(&meta)?)?;
        println!("PASS minicpm_prefill_combine_probe_write {meta}");
        return Ok(0);
    }

    let expected_meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&meta_path)?)?;
    for key in [
        "rows",
        "keep",
        "capacity",
        "chunk_rows",
        "span_rows",
        "wave_rows",
        "gpu0_layers",
        "has_peer",
        "layer_tail_len",
        "norm_tail_len",
        "capture_len",
        "logits_len",
    ] {
        ensure!(
            meta[key] == expected_meta[key],
            "Runner FAIL probe geometry mismatch on {case}.{key}: candidate={} vs baseline={}",
            meta[key],
            expected_meta[key]
        );
    }
    let expected_bytes = std::fs::read(&bin_path)?;
    ensure!(
        expected_bytes.len() == payload.len(),
        "Runner FAIL probe byte length mismatch on {case}: {} vs {}",
        payload.len(),
        expected_bytes.len()
    );
    let mut cursor = 0usize;
    let mut take_u16 = |len: usize| -> Vec<u16> {
        let slice = &expected_bytes[cursor..cursor + len * 2];
        cursor += len * 2;
        slice
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect()
    };
    let exp_layer = take_u16(layer_tail_bits.len());
    let exp_norm = take_u16(norm_tail_bits.len());
    let exp_capture = take_u16(capture_bits.len());
    let mut take_u32 = |len: usize| -> Vec<u32> {
        let slice = &expected_bytes[cursor..cursor + len * 4];
        cursor += len * 4;
        slice
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    };
    let exp_req0 = take_u32(logits_req0.len());
    let exp_req1 = take_u32(logits_req1.len());
    let exp_dec = take_u32(logits_decode.len());

    let diff_u16 = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    let diff_u32 = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    let layer_diff = diff_u16(&layer_tail_bits, &exp_layer);
    let norm_diff = diff_u16(&norm_tail_bits, &exp_norm);
    let capture_diff = diff_u16(&capture_bits, &exp_capture);
    let req0_diff = diff_u32(&logits_req0, &exp_req0);
    let req1_diff = diff_u32(&logits_req1, &exp_req1);
    let dec_diff = diff_u32(&logits_decode, &exp_dec);

    let mut perturbed_layer = layer_tail_bits.clone();
    perturbed_layer[0] ^= 1;
    let mut perturbed_logits = logits_req1.clone();
    perturbed_logits[0] ^= 1;
    ensure!(
        diff_u16(&perturbed_layer, &exp_layer) > 0 && diff_u32(&perturbed_logits, &exp_req1) > 0,
        "Runner FAIL negative control perturbation was not detected on {case}"
    );

    let defects = layer_diff + norm_diff + capture_diff + req0_diff + req1_diff + dec_diff;
    println!(
        "{} minicpm_prefill_combine_bit_identity {}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        serde_json::json!({
            "case": case,
            "rows": ids.len(),
            "keep": keep,
            "capacity": engine.capacity,
            "chunk_rows": engine.chunk,
            "span_rows": span_rows,
            "wave_rows": wave_rows,
            "gpu0_layers": gpu0_layers,
            "has_peer": has_peer,
            "slots_per_layer": slots_per_layer,
            "baseline_slots_per_layer": expected_meta["slots_per_layer"],
            "layer_tail_elements": layer_tail_bits.len(),
            "layer_tail_bit_mismatches": layer_diff,
            "norm_tail_elements": norm_tail_bits.len(),
            "norm_tail_bit_mismatches": norm_diff,
            "capture_tap_elements": capture_bits.len(),
            "capture_tap_bit_mismatches": capture_diff,
            "logits_elements": logits_req0.len(),
            "logits_req0_bit_mismatches": req0_diff,
            "logits_req1_bit_mismatches": req1_diff,
            "logits_decode_bit_mismatches": dec_diff,
            "first_token": first_req1,
            "negative_control_detected": true,
        })
    );
    Ok(usize::from(defects != 0))
}

fn decode_combine_probe(engine: &mut Engine, ids: &[u32], graph: bool) -> Result<DecodeProbe> {
    engine.reset()?;
    let flint = engine.model_spec.architecture == crate::model_spec::Architecture::Flint;
    let directory = flint
        .then(|| std::env::var_os("FF_Q38_PROBE_DIR"))
        .flatten()
        .map(PathBuf::from);
    let mut trace = directory.as_ref().map(|_| Trace::all_layers());
    let mut tokens = vec![engine.prefill(ids, trace.as_mut())?];
    let prefill_position = engine.position;
    let prefill_logits = if flint {
        engine
            .decode_logits()?
            .into_iter()
            .map(|value| {
                ensure!(value.is_finite(), "Runner FAIL nonfinite prefill logits");
                Ok(value.to_bits())
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let prefill_state = if flint {
        let mut snapshot = Vec::new();
        let dim = engine.model_spec.head_dim as usize;
        let heads = engine.model_spec.kv_heads as usize;
        for (layer, cache) in engine.state.kv.iter().enumerate() {
            let ring = engine.state.kv_ring(layer)?;
            ensure!(prefill_position <= ring, "Flint prefill exceeds KV ring");
            for buffer in [&cache.k, &cache.v] {
                let values = engine.device.stream.clone_dtoh(buffer)?;
                ensure!(
                    values.len() == heads * ring * dim,
                    "Flint KV layout differs"
                );
                for head in 0..heads {
                    let start = head * ring * dim;
                    for value in &values[start..start + prefill_position * dim] {
                        ensure!(value.is_finite(), "Runner FAIL nonfinite prefill KV");
                        snapshot.extend_from_slice(&value.to_bits().to_le_bytes());
                    }
                }
            }
        }
        snapshot
    } else {
        Vec::new()
    };
    if let (Some(directory), Some(trace)) = (directory, trace) {
        std::fs::create_dir_all(&directory)?;
        let completed_layers = engine.moe.as_ref().context("Flint executor missing")?.stats[4];
        trace.save(&directory.join(format!("prefill-{completed_layers}.safetensors")))?;
        println!(
            "T43_FLINT_PREFILL_CAPTURE completed_decode_layers={} position={} cpu_choices={} source_state_bytes={} live_state_bytes={}",
            completed_layers,
            prefill_position,
            engine
                .moe_prefill
                .as_ref()
                .map_or(0, |prefill| prefill.stats[3]),
            engine
                .state
                .kv
                .iter()
                .map(|cache| (cache.k.len() + cache.v.len()) * 2)
                .sum::<usize>(),
            prefill_state.len()
        );
    }
    let mut logits = Vec::with_capacity(8 * engine.model_spec.vocab as usize);
    for _ in 0..8 {
        let token = engine.decode(graph, None)?;
        tokens.push(token);
        logits.extend(
            engine
                .decode_logits()?
                .into_iter()
                .map(|value| {
                    ensure!(value.is_finite(), "Runner FAIL nonfinite decode logits");
                    Ok(value.to_bits())
                })
                .collect::<Result<Vec<_>>>()?,
        );
        if tokens.len() <= 8 {
            engine.set_token(token)?;
        }
    }
    let state = chain_state(engine)?;
    Ok(DecodeProbe {
        tokens,
        logits,
        state,
        prefill_position,
        prefill_logits,
        prefill_state,
    })
}

struct DecodeProbe {
    tokens: Vec<u32>,
    logits: Vec<u32>,
    state: Vec<u8>,
    prefill_position: usize,
    prefill_logits: Vec<u32>,
    prefill_state: Vec<u8>,
}

fn run_decode_combine_case(
    engine: &mut Engine,
    case: &str,
    ids: &[u32],
    probe_dir: Option<&Path>,
) -> Result<usize> {
    let eager_range = super::super::super::profile::Range::new(true, c"t38_decode_eager");
    let eager = decode_combine_probe(engine, ids, false)?;
    drop(eager_range);
    let graph_range = super::super::super::profile::Range::new(true, c"t38_decode_graph");
    let graph = decode_combine_probe(engine, ids, true)?;
    drop(graph_range);
    ensure!(
        engine.has_moe_segments(),
        "Runner FAIL decode graph segments missing for {case}"
    );
    let logits_elements = eager.logits.len();
    let state_bytes = eager.state.len();
    let mut defects = usize::from(eager.tokens != graph.tokens)
        + usize::from(eager.logits != graph.logits)
        + usize::from(eager.state != graph.state);
    println!(
        "{} decode_combine_graph_eager {} tokens={} logits={} state_bytes={} defects={}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        case,
        eager.tokens.len(),
        logits_elements,
        state_bytes,
        defects
    );
    let Some(dir) = probe_dir else {
        anyhow::bail!("Runner FAIL decode combine identity has no probe directory");
    };
    let json_path = dir.join(format!("t38-decode-{case}.json"));
    let write_mode = !json_path.exists();
    if write_mode {
        let meta = serde_json::json!({
            "tokens": eager.tokens,
            "logits_elements": logits_elements,
            "state_bytes": state_bytes,
        });
        std::fs::create_dir_all(dir)?;
        std::fs::write(&json_path, serde_json::to_vec_pretty(&meta)?)?;
        for (name, probe) in [("eager", &eager), ("graph", &graph)] {
            let logits_path = dir.join(format!("t38-decode-{case}-{name}.logits"));
            let state_path = dir.join(format!("t38-decode-{case}-{name}.state"));
            let mut logits_bytes = Vec::with_capacity(probe.logits.len() * 4);
            for bits in &probe.logits {
                logits_bytes.extend_from_slice(&bits.to_le_bytes());
            }
            std::fs::write(logits_path, logits_bytes)?;
            std::fs::write(state_path, &probe.state)?;
        }
        return Ok(defects);
    }
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&json_path)?)?;
    let expected_tokens = meta["tokens"]
        .as_array()
        .context("decode probe tokens missing")?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .context("decode probe token invalid")
        })
        .collect::<Result<Vec<_>>>()?;
    let expected_logits_elements = meta["logits_elements"]
        .as_u64()
        .context("decode probe logits extent missing")? as usize;
    let expected_state_bytes = meta["state_bytes"]
        .as_u64()
        .context("decode probe state extent missing")? as usize;
    ensure!(
        expected_logits_elements == logits_elements && expected_state_bytes == state_bytes,
        "Runner FAIL decode probe geometry differs for {case}: logits={logits_elements}/{expected_logits_elements} state={state_bytes}/{expected_state_bytes}"
    );
    let load_logits = |name: &str| -> Result<Vec<u32>> {
        Ok(
            std::fs::read(dir.join(format!("t38-decode-{case}-{name}.logits")))?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| u32::from_le_bytes(*bytes))
                .collect(),
        )
    };
    let token_diff = usize::from(eager.tokens != expected_tokens);
    let mut logit_diff = 0usize;
    let mut state_diff = 0usize;
    for (name, probe) in [("eager", &eager), ("graph", &graph)] {
        let expected_logits = load_logits(name)?;
        let expected_state = std::fs::read(dir.join(format!("t38-decode-{case}-{name}.state")))?;
        logit_diff += probe
            .logits
            .iter()
            .zip(&expected_logits)
            .filter(|(a, b)| a != b)
            .count()
            + usize::from(probe.logits.len() != expected_logits.len());
        state_diff += probe
            .state
            .iter()
            .zip(&expected_state)
            .filter(|(a, b)| a != b)
            .count()
            + usize::from(probe.state.len() != expected_state.len());
    }
    defects += token_diff + logit_diff + state_diff;
    println!(
        "{} t38_decode_combine_identity {} token_bit_mismatches={} logits_bit_mismatches={} state_byte_mismatches={}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        case,
        token_diff,
        logit_diff,
        state_diff
    );
    Ok(defects)
}

#[test]
#[ignore = "requires CUDA, published MiniCPM, pinned runtime, reference fixtures and FF_Q38_PROBE_DIR"]
fn minicpm_decode_key_split_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let model = PathBuf::from(std::env::var("FF_MODEL")?);
    let fixtures = PathBuf::from(std::env::var("FF_MINICPM_REFERENCE_DIR")?);
    let output = PathBuf::from(std::env::var("FF_Q38_PROBE_DIR")?);
    std::fs::create_dir_all(&output)?;
    let settings = Settings {
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    let mut records = Vec::new();
    let mut defects = 0;
    for case in ["text_1k", "text_4k", "text_16k"] {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let ids = integers(&tensors, "input_ids")?;
        let capacity = (ids.len() + 288).next_multiple_of(32);
        let mut engine = Engine::load(&model, 0, capacity, None, settings.clone())?;
        engine.check_ready()?;
        engine.reset()?;
        let prefill_range =
            super::super::super::profile::Range::new(true, c"attention_split_prefill");
        engine.prefill(&ids, None)?;
        engine.synchronize()?;
        drop(prefill_range);
        let prefill_logits = engine.decode_logits()?;
        let oracle_error = if tensors.names().contains(&"prefill_last_logits_bf16") {
            let reference = floats(&tensors, "prefill_last_logits_bf16")?;
            ensure!(
                reference.len() == prefill_logits.len(),
                "reference logit extent"
            );
            let (error, _) = crate::verify::max_abs_rmse(
                &format!("minicpm.split.{case}.prefill"),
                &prefill_logits,
                &reference,
            )?;
            Some(error)
        } else {
            ensure!(case == "text_16k", "required reference logits missing");
            None
        };
        let forced = if tensors.names().contains(&"greedy_token_ids") {
            integers(&tensors, "greedy_token_ids")?[..8].to_vec()
        } else {
            ids[..8].to_vec()
        };
        let mut expected = Vec::<Vec<f32>>::new();
        let mut expected_state = None;
        for (run, graph) in [false, true, false].into_iter().enumerate() {
            engine.reset()?;
            engine.prefill(&ids[..ids.len() - 1], None)?;
            engine.set_token(*ids.last().context("empty split fixture")?)?;
            let mut margins = Vec::new();
            let mut predictions = Vec::new();
            let mut shape_variation = 0.0f64;
            for step in 0..9 {
                let range =
                    super::super::super::profile::Range::new(!graph, c"attention_split_decode");
                let prediction = engine.decode(graph, None)?;
                engine.synchronize()?;
                drop(range);
                let logits = engine.decode_logits()?;
                ensure!(
                    logits.iter().all(|x| x.is_finite()),
                    "nonfinite split logits"
                );
                if step == 0 {
                    let (variation, _) = crate::verify::max_abs_rmse(
                        &format!("minicpm.split.{case}.shape"),
                        &logits,
                        &prefill_logits,
                    )?;
                    shape_variation = variation;
                }
                let mut top = [f32::NEG_INFINITY; 2];
                for &v in &logits {
                    if v > top[0] {
                        top[1] = top[0];
                        top[0] = v;
                    } else if v > top[1] {
                        top[1] = v;
                    }
                }
                margins.push(top[0] - top[1]);
                predictions.push(prediction);
                if run == 0 {
                    std::fs::write(
                        output.join(format!("{case}-{step}.logits")),
                        logits
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>(),
                    )?;
                    expected.push(logits);
                } else {
                    defects += logits
                        .iter()
                        .zip(&expected[step])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
                if let Some(&token) = forced.get(step) {
                    engine.set_token(token)?;
                }
            }
            let state = super::tests::graph_state(&engine)?;
            if let Some(previous) = expected_state.as_ref() {
                defects += usize::from(&state != previous);
            } else {
                expected_state = Some(state);
            }
            records.push(
                serde_json::json!({"case":case,"run":run,"graph":graph,"capacity":capacity,
                "rows":ids.len(),"oracle_error":oracle_error,"shape_variation":shape_variation,
                "predictions":predictions,"margins":margins,"forced":forced,"cumulative_defects":defects}),
            );
        }
    }
    std::fs::write(
        output.join("decode-key-split-model.json"),
        serde_json::to_vec_pretty(&records)?,
    )?;
    println!(
        "{} minicpm_decode_key_split cells={} repeats=3 defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        records.len()
    );
    ensure!(defects == 0, "DEFECT split decode graph/repeat identity");
    Ok(())
}

#[test]
#[ignore = "requires CUDA, published MiniCPM FF_MODEL, FF_MINICPM_REFERENCE_DIR and FLYINGFISH_RUNTIME_DIR"]
fn minicpm_prefill_combine_bit_identity_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = PathBuf::from(std::env::var("FF_MODEL")?);
    let fixtures = PathBuf::from(std::env::var("FF_MINICPM_REFERENCE_DIR")?);
    let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    let draft_model = std::env::var_os("FF_ARGMAX_DRAFT").map(PathBuf::from);
    let probe_dir = std::env::var_os("FF_Q38_PROBE_DIR").map(PathBuf::from);
    if let Some(dir) = &probe_dir {
        std::fs::create_dir_all(dir)?;
    }
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    ensure!(
        spec.hidden == 2048
            && spec.vocab == 248144
            && spec.layers.len() == 40
            && spec.expert_format.is_some(),
        "Runner FAIL published MiniCPM geometry required"
    );
    let mut inputs = Vec::new();
    for case in ["text_1k", "text_4k", "text_16k"] {
        let path = fixtures.join(format!("{case}.safetensors"));
        let bytes = std::fs::read(&path)
            .with_context(|| format!("Runner FAIL required fixture {}", path.display()))?;
        let source = SafeTensors::deserialize(&bytes)?;
        let ids = integers(&source, "input_ids")?;
        ensure!(
            !ids.is_empty() && ids.iter().all(|&id| id < spec.vocab),
            "Runner FAIL fixture {case} token extent/vocabulary"
        );
        inputs.push((case, ids));
    }
    let draft_rows = match &draft_model {
        Some(draft) => {
            crate::dspark::DraftConfig::read(draft, &spec.config())?.target_rows(&spec)?
        }
        None => 0,
    };
    let settings = Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model,
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    let mut defects = 0;
    for (case, ids) in &inputs {
        let capacity = (ids.len() + 32 + draft_rows).next_multiple_of(32);
        let write_mode = probe_dir
            .as_ref()
            .is_some_and(|dir| !dir.join(format!("{case}.json")).exists());
        if write_mode {
            Engine::calibrate(&model, 0, capacity, None, settings.clone())?;
        }
        let mut engine = Engine::load(&model, 0, capacity, None, settings.clone())?;
        defects += run_prefill_combine_case(&mut engine, case, ids, probe_dir.as_deref())?;
    }
    ensure!(
        defects == 0,
        "DEFECT minicpm_prefill_combine_bit_identity={defects}"
    );
    Ok(())
}

/// T43 acceptance: two requests with a reset between them, on a tree whose `Engine::reset` does
/// NOT restore the setup placement. The numbers must still agree, because the host tier now
/// computes the same bits as the resident tier for the form the engine would select.
#[test]
#[ignore = "exclusive CUDA, published MiniCPM FF_MODEL, text fixtures and pinned runtime"]
fn minicpm_decode_reset_sequence_identity_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = PathBuf::from(std::env::var("FF_MODEL")?);
    let fixtures = PathBuf::from(std::env::var("FF_MINICPM_REFERENCE_DIR")?);
    let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    ensure!(
        spec.architecture == crate::model_spec::Architecture::MiniCpmV47
            && spec.hidden == 2048
            && spec.layers.len() == 40
            && spec.vocab == 248144,
        "Runner FAIL published MiniCPM decode geometry required"
    );
    let bytes = std::fs::read(fixtures.join("text_1k.safetensors"))?;
    let source = SafeTensors::deserialize(&bytes)?;
    let ids = integers(&source, "input_ids")?;
    ensure!(
        ids.len() == 1024 && ids.iter().all(|&id| id < spec.vocab),
        "Runner FAIL text_1k decode fixture extent/vocabulary"
    );
    let settings = Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&model, 0, ids.len() + 32, None, settings.clone())?;
    let mut engine = Engine::load(&model, 0, ids.len() + 32, None, settings)?;
    let setup = engine
        .moe_slots
        .as_ref()
        .context("decode reset slots missing")?
        .capture_placement()?;
    let first = decode_combine_probe(&mut engine, &ids, false)?;
    let after_first = engine
        .moe_slots
        .as_ref()
        .context("decode reset slots missing")?
        .capture_placement()?;
    engine.reset()?;
    let after_reset = engine
        .moe_slots
        .as_ref()
        .context("decode reset slots missing")?
        .capture_placement()?;
    ensure!(
        after_reset == after_first,
        "Runner FAIL reset changed expert placement"
    );
    let second = decode_combine_probe(&mut engine, &ids, true)?;
    let moved = setup
        .iter()
        .zip(&after_first)
        .filter(|((left, _), (right, _))| {
            (*left == crate::experts::plan::Tier::Gpu)
                != (*right == crate::experts::plan::Tier::Gpu)
        })
        .count();
    ensure!(
        moved > 0,
        "Runner FAIL reset sequence did not change GPU placement"
    );
    ensure!(
        first.tokens.len() == second.tokens.len()
            && first.logits.len() == second.logits.len()
            && first.state.len() == second.state.len(),
        "Runner FAIL reset sequence extents differ"
    );
    let token_mismatches = first
        .tokens
        .iter()
        .zip(&second.tokens)
        .filter(|(a, b)| a != b)
        .count();
    let logit_mismatches = first
        .logits
        .iter()
        .zip(&second.logits)
        .filter(|(a, b)| a != b)
        .count();
    let state_mismatches = first
        .state
        .iter()
        .zip(&second.state)
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "RESET_SEQUENCE placement_moved={moved} tokens={} logits={} state_bytes={} token_mismatches={token_mismatches} logit_mismatches={logit_mismatches} state_byte_mismatches={state_mismatches}",
        first.tokens.len(),
        first.logits.len(),
        first.state.len()
    );
    ensure!(
        token_mismatches == 0 && logit_mismatches == 0 && state_mismatches == 0,
        "DEFECT reset_sequence token={token_mismatches} logits={logit_mismatches} state={state_mismatches}"
    );
    println!("PASS RESET_SEQUENCE identity=true placement_independent=true");
    Ok(())
}

#[test]
#[ignore = "requires CUDA, published MiniCPM FF_MODEL, text_1k fixture and FLYINGFISH_RUNTIME_DIR"]
fn minicpm_decode_combine_identity_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = PathBuf::from(std::env::var("FF_MODEL")?);
    let fixtures = PathBuf::from(std::env::var("FF_MINICPM_REFERENCE_DIR")?);
    let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    let probe_dir =
        PathBuf::from(std::env::var_os("FF_Q38_PROBE_DIR").context("probe directory missing")?);
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    ensure!(
        spec.architecture == crate::model_spec::Architecture::MiniCpmV47
            && spec.hidden == 2048
            && spec.layers.len() == 40
            && spec.vocab == 248144,
        "Runner FAIL published MiniCPM decode geometry required"
    );
    let bytes = std::fs::read(fixtures.join("text_1k.safetensors"))?;
    let source = SafeTensors::deserialize(&bytes)?;
    let ids = integers(&source, "input_ids")?;
    ensure!(
        ids.len() == 1024 && ids.iter().all(|&id| id < spec.vocab),
        "Runner FAIL text_1k decode fixture extent/vocabulary"
    );
    let settings = Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&model, 0, ids.len() + 32, None, settings.clone())?;
    let mut engine = Engine::load(&model, 0, ids.len() + 32, None, settings)?;
    if CudaContext::device_count()? >= 2 {
        let peer = engine
            .moe
            .as_ref()
            .context("MiniCPM peer decode executor missing")?
            .peer
            .as_ref()
            .context("MiniCPM two-GPU peer missing")?;
        ensure!(
            peer.gpu0_layers > 0 && peer.gpu0_layers < engine.model_spec.layers.len() as u32,
            "Runner FAIL MiniCPM peer tail not engaged gpu0_layers={}",
            peer.gpu0_layers
        );
    }
    let defects = run_decode_combine_case(&mut engine, "minicpm-text-1k", &ids, Some(&probe_dir))?;
    ensure!(
        defects == 0,
        "DEFECT minicpm_decode_combine_identity={defects}"
    );
    Ok(())
}

fn flint_live_state(engine: &Engine, state: &[u8], live: usize) -> Result<Vec<u8>> {
    let dim = engine.model_spec.head_dim as usize;
    let mut values = Vec::new();
    let mut offset = 0usize;
    for layer in 0..engine.state.kv.len() {
        let ring = engine.state.kv_ring(layer)?;
        for _ in ["k", "v"] {
            for _ in 0..engine.model_spec.kv_heads {
                let live_len = live * dim * 2;
                let ring_len = ring * dim * 2;
                let end = offset
                    .checked_add(ring_len)
                    .context("Flint state extent overflow")?;
                ensure!(end <= state.len(), "Flint state extent is short");
                values.extend_from_slice(&state[offset..offset + live_len]);
                offset = end;
            }
        }
    }
    ensure!(
        offset == state.len(),
        "Flint state trailing bytes differ: consumed={offset} total={}",
        state.len()
    );
    Ok(values)
}

fn flint_order_difference(
    engine: &Engine,
    first: &DecodeProbe,
    second: &DecodeProbe,
    prefill: bool,
) -> Result<serde_json::Value> {
    let (first_logits, second_logits, first_bytes, second_bytes, live, tokens) = if prefill {
        ensure!(
            first.prefill_position == second.prefill_position,
            "Runner FAIL Flint prefill positions differ"
        );
        (
            &first.prefill_logits,
            &second.prefill_logits,
            &first.prefill_state,
            &second.prefill_state,
            first.prefill_position,
            1,
        )
    } else {
        (
            &first.logits,
            &second.logits,
            &first.state,
            &second.state,
            engine.position,
            first.tokens.len(),
        )
    };
    ensure!(
        first.tokens.len() == second.tokens.len() && first_logits.len() == second_logits.len(),
        "Runner FAIL Flint order-control logit extents differ"
    );
    let first_state = if prefill {
        first_bytes.to_vec()
    } else {
        flint_live_state(engine, first_bytes, live)?
    };
    let second_state = if prefill {
        second_bytes.to_vec()
    } else {
        flint_live_state(engine, second_bytes, live)?
    };
    ensure!(
        first_state.len() == second_state.len(),
        "Runner FAIL Flint order-control state extents differ"
    );
    let token_mismatches = first.tokens[..tokens]
        .iter()
        .zip(&second.tokens[..tokens])
        .filter(|(a, b)| a != b)
        .count();
    let logit_mismatches = first_logits
        .iter()
        .zip(second_logits)
        .filter(|(a, b)| a != b)
        .count();
    let mut state_mismatches = 0;
    let mut first_state_location = None;
    let mut offset = 0;
    let dim = engine.model_spec.head_dim as usize;
    ensure!(
        first_state.len()
            == engine.state.kv.len() * 2 * engine.model_spec.kv_heads as usize * live * dim * 2,
        "Runner FAIL Flint live KV extent differs"
    );
    for layer in 0..engine.state.kv.len() {
        for tensor in ["k", "v"] {
            for head in 0..engine.model_spec.kv_heads {
                let segment_len = live * dim * 2;
                for (relative, (a, b)) in first_state[offset..offset + segment_len]
                    .iter()
                    .zip(&second_state[offset..offset + segment_len])
                    .enumerate()
                {
                    if a != b {
                        state_mismatches += 1;
                        first_state_location.get_or_insert((
                            layer,
                            tensor,
                            head,
                            relative / (dim * 2),
                            relative / 2 % dim,
                        ));
                    }
                }
                offset += segment_len;
            }
        }
    }
    let (layer, tensor, head, position, dim) =
        first_state_location.unwrap_or((usize::MAX, "", 0, 0, 0));
    Ok(serde_json::json!({
        "token_mismatches": token_mismatches,
        "logit_mismatches": logit_mismatches,
        "logit_elements": first_logits.len(),
        "state_mismatches": state_mismatches,
        "state_bytes": first_state.len(),
        "first_state": if first_state_location.is_some() {
            serde_json::json!({
                "layer": layer,
                "tensor": tensor,
                "head": head,
                "position": position,
                "dim": dim,
            })
        } else {
            serde_json::Value::Null
        }
    }))
}

#[test]
#[ignore = "requires CUDA, published Flint FF_MODEL and FLYINGFISH_RUNTIME_DIR"]
fn flint_decode_combine_identity_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = PathBuf::from(std::env::var("FF_MODEL")?);
    let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    ensure!(
        spec.architecture == crate::model_spec::Architecture::Flint
            && spec.hidden == 2048
            && spec.layers.len() == 49,
        "Runner FAIL published Flint decode geometry required"
    );
    let ids = [150000u32, 1, 2, 3, 4, 5, 6, 7];
    let settings = Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: TreeBuilder::Serial,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&model, 0, 600, None, settings.clone())?;
    let mut engine = Engine::load(&model, 0, 600, None, settings)?;
    let mut order_defects = 0;
    for (first_mode, second_mode) in [(false, false), (false, true), (true, false), (true, true)] {
        let first = decode_combine_probe(&mut engine, &ids, first_mode)?;
        let placement = engine
            .moe_slots
            .as_ref()
            .context("Flint placement slots missing")?
            .capture_placement()?;
        engine.reset()?;
        let after_reset = engine
            .moe_slots
            .as_ref()
            .context("Flint placement slots missing")?
            .capture_placement()?;
        ensure!(
            placement == after_reset,
            "Runner FAIL Flint reset changed placement"
        );
        let second = decode_combine_probe(&mut engine, &ids, second_mode)?;
        let prefill_difference = flint_order_difference(&engine, &first, &second, true)?;
        let prefill_passed = prefill_difference["token_mismatches"] == 0
            && prefill_difference["logit_mismatches"] == 0
            && prefill_difference["state_mismatches"] == 0;
        println!(
            "{} T43_FLINT_PREFILL first={} second={} {}",
            if prefill_passed { "PASS" } else { "DEFECT" },
            first_mode,
            second_mode,
            prefill_difference
        );
        let difference = flint_order_difference(&engine, &first, &second, false)?;
        let passed = prefill_passed
            && difference["token_mismatches"] == 0
            && difference["logit_mismatches"] == 0
            && difference["state_mismatches"] == 0;
        order_defects += usize::from(!passed);
        println!(
            "{} T43_FLINT_ORDER first={} second={} reset_preserves_placement=true {}",
            if passed { "PASS" } else { "DEFECT" },
            first_mode,
            second_mode,
            difference
        );
    }
    ensure!(
        order_defects == 0,
        "DEFECT flint_decode_combine_identity order={order_defects}"
    );
    Ok(())
}
