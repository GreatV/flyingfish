//! Published-checkpoint text, media and teacher-forced decode acceptance gate.
use super::*;
use safetensors::{Dtype, SafeTensors};

use super::tests::{
    Input, chain_state, floats, integers, placement_compare, placement_components,
    restore_chain_state,
};

#[test]
#[ignore = "exclusive CUDA, published BF16 FF_MODEL, text fixtures and pinned runtime/placement-prefix.json"]
fn minicpm_placement_invariance_gpu() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("placement model missing")?);
    let fixtures = PathBuf::from(
        std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("placement fixtures missing")?,
    );
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("placement runtime missing")?,
    );
    let forced: Vec<u32> =
        serde_json::from_slice(&std::fs::read(runtime.join("placement-prefix.json"))?)?;
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    ensure!(
        matches!(
            spec.expert_format,
            Some(crate::model_spec::ExpertFormat::Bf16)
                | Some(crate::model_spec::ExpertFormat::Fp8W8a16)
        ) && forced.len() == 201
            && forced.iter().all(|&id| id < spec.vocab),
        "Runner FAIL placement prefix/format"
    );
    let source_bytes = std::fs::read(fixtures.join("text_1k.safetensors"))?;
    let source = SafeTensors::deserialize(&source_bytes)?;
    let input = Input::read(&source, "text_1k")?;
    ensure!(
        input.ids.len() == 1024,
        "Runner FAIL placement text_1k extent"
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
    let mut engine = Engine::load(&model, 0, 4352, None, settings)?;
    engine.check_ready()?;
    ensure!(
        engine.has_moe_segments()
            || (engine
                .moe_slots
                .as_ref()
                .is_some_and(super::residency::Slots::all_resident)
                && engine.graph.is_some()),
        "Runner FAIL placement graph segments absent"
    );
    let component_range = super::super::super::profile::Range::new(true, c"placement_components");
    let mut defects = placement_components(&engine, &model)?;
    drop(component_range);
    engine.reset()?;
    engine.prefill(&input.ids, None)?;
    for &id in &forced[..200] {
        engine.set_token(id)?;
        engine.decode(false, None)?;
    }
    engine.set_token(forced[200])?;
    engine.device.stream.synchronize()?;
    engine
        .moe_prefill
        .as_ref()
        .context("placement prefill missing")?
        .reseed_request(
            engine
                .moe_slots
                .as_mut()
                .context("placement slots missing")?,
        )?;
    engine.refresh_verify_schedule()?;
    engine
        .moe_slots
        .as_mut()
        .context("placement slots missing")?
        .freeze_probe_admissions()?;
    let stream = engine.device.stream.clone();
    let mut saved = super::super::super::state::StateCheckpoint::new(
        &engine.state,
        &engine.model_spec,
        1,
        &stream,
    )?;
    saved.save(
        &engine.state,
        &engine.work.token,
        engine.position,
        &stream,
        None,
    )?;
    let host_boundary = (
        engine.position,
        engine.pending_token,
        engine.resident_ids_len,
        engine.last_input_kind,
        engine.committed_prefix_ids.clone(),
        engine.qwen_device_prefix,
    );
    let position = stream.clone_dtoh(&engine.work.position)?;
    let length = stream.clone_dtoh(&engine.work.length)?;
    let placement = |engine: &Engine| -> Result<_> {
        let slots = engine
            .moe_slots
            .as_ref()
            .context("placement slots missing")?;
        let mut trace = Trace::default();
        slots.trace(&mut trace)?;
        Ok((
            slots.capture_placement()?,
            trace.values("residency.generation")?.to_vec(),
        ))
    };
    let initial = placement(&engine)?;
    let mut expected: Option<(Vec<f32>, Vec<u32>)> = None;
    for graph in [false, true] {
        if graph {
            engine
                .moe_prefill
                .as_ref()
                .context("placement prefill missing")?
                .reseed_request(
                    engine
                        .moe_slots
                        .as_mut()
                        .context("placement slots missing")?,
                )?;
            engine.refresh_verify_schedule()?;
            saved.restore(&mut engine.state, &mut engine.work.token, &stream)?;
            engine.position = host_boundary.0;
            engine.pending_token = host_boundary.1;
            engine.resident_ids_len = host_boundary.2;
            engine.last_input_kind = host_boundary.3;
            engine.committed_prefix_ids.clone_from(&host_boundary.4);
            engine.qwen_device_prefix = host_boundary.5;
            stream.memcpy_htod(&position, &mut engine.work.position)?;
            stream.memcpy_htod(&length, &mut engine.work.length)?;
        }
        ensure!(
            placement(&engine)? == initial,
            "Runner FAIL full decoder placement/generation changed before arm"
        );
        engine.decode(graph, None)?;
        stream.synchronize()?;
        ensure!(
            placement(&engine)? == initial,
            "Runner FAIL full decoder placement/generation changed during arm"
        );
        let logits = engine.decode_logits()?;
        ensure!(logits.len() == 248144, "Runner FAIL placement logit extent");
        let state = super::tests::graph_state(&engine)?;
        let mut top = [f32::NEG_INFINITY; 2];
        for &value in &logits {
            if value > top[0] {
                top[1] = top[0];
                top[0] = value;
            } else if value > top[1] {
                top[1] = value;
            }
        }
        println!(
            "PASS placement_full_arm graph={graph} prefix={} teacher_ids=201 prediction={} top2_margin={} graph_segments={} admission_moves=0",
            host_boundary.0,
            engine.token()?,
            top[0] - top[1],
            engine.graphs.len()
        );
        if let Some((a, previous)) = &expected {
            defects += placement_compare("full_graph_eager_logits", a, &logits, None)?;
            ensure!(
                previous.len() == state.len(),
                "Runner FAIL placement state extent"
            );
            let mismatch = previous.iter().zip(&state).filter(|(a, b)| a != b).count();
            defects += usize::from(mismatch != 0);
            println!(
                "{} placement_full_state words={} bit_mismatches={mismatch}",
                if mismatch == 0 { "PASS" } else { "DEFECT" },
                state.len()
            );
        } else {
            expected = Some((logits, state));
        }
    }
    let format_tag = match spec.expert_format {
        Some(crate::model_spec::ExpertFormat::Bf16) => "BF16",
        Some(crate::model_spec::ExpertFormat::Fp8W8a16) => "FP8",
        Some(crate::model_spec::ExpertFormat::Fp8W8a16Block { .. }) => "FP8_BLOCK",
        _ => "UNSUPPORTED",
    };
    println!(
        "{} placement_invariance comparisons_complete=true identity_defects={defects} format={format_tag} rows=1 graph_eager=true tiers=GPU,Host,Disk strict_graph_eager_host_disk_repeat=true gpu_cpu_max_bf16_ulp=1",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(
        defects == 0,
        "DEFECT placement identity comparisons={defects}"
    );
    Ok(())
}

include!("engine_moe_e2e_reference.rs");

#[test]
#[ignore = "exclusive CUDA profiling, native FP8 FF_MODEL, FF_MINICPM_REFERENCE_DIR, FF_VIDEO_REF_DIR and FLYINGFISH_RUNTIME_DIR required"]
fn minicpm_native_prefill_profile_gpu() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("FP8 model missing")?);
    let fixtures = PathBuf::from(
        std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("profile input directory missing")?,
    );
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("profile runtime missing")?,
    );
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    ensure!(
        spec.expert_format == Some(crate::model_spec::ExpertFormat::Fp8W8a16)
            && spec.hidden == 2048
            && spec.layers.len() == 40,
        "native FP8 profile requires the published MiniCPM geometry"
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
    Engine::calibrate(&model, 0, 4352, None, settings.clone())?;
    let mut engine = Engine::load(&model, 0, 4352, None, settings)?;
    let cases = native_cases(crate::model_spec::ExpertFormat::Fp8W8a16)?;
    check_fixtures(&fixtures, &model, cases)?;
    for &case in cases {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        let input = if case.starts_with("video_") {
            Input::video(&source, &model, case)?
        } else {
            Input::read(&source, case)?
        };
        for capture in [false, true] {
            engine.reset()?;
            if capture {
                engine.profiler_start()?;
            }
            let started = Instant::now();
            let result = if input.grids.is_empty() {
                engine.prefill(&input.ids, None)
            } else {
                engine.prefill_multimodal(&input.packed(), None)
            };
            engine.device.stream.synchronize()?;
            let seconds = started.elapsed().as_secs_f64();
            if capture {
                engine.profiler_stop()?;
            }
            result?;
            ensure!(
                engine
                    .decode_logits()?
                    .iter()
                    .all(|value| value.is_finite()),
                "nonfinite native prefill output {case}"
            );
            if capture {
                println!(
                    "{}",
                    serde_json::json!({"minicpm_native_prefill_profile": {
                        "case":case,"input_layout":[1,input.ids.len()],"hidden":spec.hidden,
                        "graphs":false,"seconds":seconds,"warm_requests":1,
                        "region":"native full-model media and text prefill; setup and warm request excluded"
                    }})
                );
            }
        }
    }
    println!(
        "PASS minicpm_native_prefill_profile cases={} graphs=false finite=true capture=cudaProfilerApi",
        cases.len()
    );
    Ok(())
}

#[test]
#[ignore = "exclusive CUDA timing, BF16 FF_MODEL, FF_MINICPM_REFERENCE_DIR and pinned FLYINGFISH_RUNTIME_DIR required"]
fn minicpm_bf16_timing_arm_gpu() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("BF16 timing model missing")?);
    let fixtures = PathBuf::from(
        std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("BF16 timing reference missing")?,
    );
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("BF16 timing runtime missing")?,
    );
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    ensure!(
        spec.expert_format == Some(crate::model_spec::ExpertFormat::Bf16)
            && spec.hidden == 2048
            && spec.layers.len() == 40,
        "BF16 timing requires the published MiniCPM geometry"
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
    let mut engine = Engine::load(&model, 0, 4352, None, settings)?;
    ensure!(
        !engine.graphs.is_empty(),
        "BF16 timing requires segmented graphs"
    );
    let read_bytes = || -> Result<u64> {
        std::fs::read_to_string("/proc/self/io")?
            .lines()
            .find_map(|line| line.strip_prefix("read_bytes:"))
            .context("BF16 timing process has no physical read counter")?
            .trim()
            .parse()
            .context("invalid BF16 timing physical read counter")
    };
    for case in ["text_32", "text_1k"] {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        let input = Input::read(&source, case)?;
        let forced = integers(&source, "greedy_token_ids")?;
        let margins = floats(&source, "step_top2_margin")?;
        ensure!(
            forced.len() >= 32 && margins.len() >= 32 && input.ids.len() <= 4096,
            "BF16 timing fixture extent: {case}"
        );
        for run in 0..3 {
            engine.device.stream.synchronize()?;
            let reads_before = read_bytes()?;
            let started = Instant::now();
            engine.reset()?;
            let mut predictions = vec![engine.prefill(&input.ids, None)?];
            for &token in &forced[..31] {
                engine.set_token(token)?;
                predictions.push(engine.decode(true, None)?);
            }
            engine.device.stream.synchronize()?;
            let seconds = started.elapsed().as_secs_f64();
            let reads = read_bytes()?
                .checked_sub(reads_before)
                .context("BF16 timing physical read counter decreased")?;
            ensure!(
                engine.decode_logits()?.iter().all(|v| v.is_finite()),
                "BF16 timing nonfinite output: {case}"
            );
            println!(
                "{}",
                serde_json::json!({"minicpm_bf16_timing_arm":{
                    "case":case,"run":run,"measured":run>0,"seconds":seconds,
                    "read_bytes":reads,
                    "prompt_tokens":input.ids.len(),"teacher_steps":32,"predictions":predictions,
                    "reference_top2_margins":&margins[..32],"graph_segments":engine.graphs.len(),
                    "region":"reset+prefill+31 forced graph decodes; synchronization and token transfers included; load/calibration excluded"
                }})
            );
        }
    }
    let mut stats = Trace::default();
    engine.record_test_stats(&mut stats)?;
    println!(
        "{}",
        serde_json::json!({"minicpm_bf16_timing_modes":{
            "resident_hits":stats.values("stats.gpu_resident_hits")?[0],
            "cpu_misses":stats.values("stats.cpu_worker_misses")?[0],
            "disk_experts":stats.values("residency.tier")?.iter().filter(|&&tier| tier==2.0).count(),
            "graph_segments":engine.graphs.len()
        }})
    );
    Ok(())
}

fn chain_replay(
    model: &mut Engine,
    round: &crate::dspark::Round,
    origin: usize,
    anchor: u32,
) -> Result<usize> {
    let stream = model.device.stream.clone();
    let actual = chain_state(model)?;
    model.check_logits()?;
    let verified = stream.clone_dtoh(&model.spec.as_ref().context("chain missing")?.logits)?;
    ensure!(
        verified.iter().all(|value| value.is_finite()),
        "nonfinite chain verification logits"
    );
    let logits = stream.clone_dtoh(&model.work.logits)?;
    let sequence = stream.clone_dtoh(
        model
            .state
            .sequence
            .as_ref()
            .context("chain sequence missing")?,
    )?;
    let position = stream.clone_dtoh(&model.work.position)?;
    let length = stream.clone_dtoh(&model.work.length)?;
    let token = model.token()?;
    let boundary = (
        model.position,
        model.pending_token,
        model.resident_ids_len,
        model.last_input_kind,
        model.committed_prefix_ids.clone(),
    );
    model
        .spec
        .as_ref()
        .context("chain missing")?
        .checkpoint
        .as_ref()
        .context("chain checkpoint missing")?
        .restore(&mut model.state, &mut model.work.token, &stream)?;
    model.position = origin;
    model.committed_prefix_ids.truncate(origin);
    stream.memcpy_htod(&[origin as i32], &mut model.work.position)?;
    stream.memcpy_htod(&[origin as i32 + 1], &mut model.work.length)?;
    let mut predictions = Vec::new();
    for input in
        std::iter::once(anchor).chain(round.output.iter().copied().take(round.committed - 1))
    {
        model.set_token(input)?;
        predictions.push(model.decode(false, None)?);
    }
    let expected = chain_state(model)?;
    ensure!(actual.len() == expected.len(), "chain replay state extent");
    let state_mismatches = actual
        .iter()
        .zip(expected)
        .filter(|(a, b)| **a != *b)
        .count();
    let replay_logits = stream.clone_dtoh(&model.work.logits)?;
    let logit_mismatches = logits
        .iter()
        .zip(replay_logits)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let metadata_mismatches = usize::from(
        boundary.0 != model.position
            || boundary.1 != model.pending_token
            || boundary.4 != model.committed_prefix_ids
            || token != model.token()?
            || position != stream.clone_dtoh(&model.work.position)?
            || length != stream.clone_dtoh(&model.work.length)?
            || sequence
                != stream.clone_dtoh(
                    model
                        .state
                        .sequence
                        .as_ref()
                        .context("chain sequence missing")?,
                )?,
    );
    let output_mismatches = usize::from(predictions != round.output);
    let acceptance_mismatches = usize::from(round.accepted + 1 != round.committed);
    let mismatches = state_mismatches
        + logit_mismatches
        + metadata_mismatches
        + output_mismatches
        + acceptance_mismatches;
    println!(
        "{} minicpm_chain_boundary origin={origin} committed={} state_bit_mismatches={state_mismatches} logits_bit_mismatches={logit_mismatches} metadata_mismatches={metadata_mismatches} output_mismatches={output_mismatches} acceptance_mismatches={acceptance_mismatches}",
        if mismatches == 0 { "PASS" } else { "DEFECT" },
        round.committed
    );
    restore_chain_state(model, &actual)?;
    stream.memcpy_htod(
        &sequence,
        model
            .state
            .sequence
            .as_mut()
            .context("chain sequence missing")?,
    )?;
    stream.memcpy_htod(&position, &mut model.work.position)?;
    stream.memcpy_htod(&length, &mut model.work.length)?;
    stream.memcpy_htod(&logits, &mut model.work.logits)?;
    model.set_token(token)?;
    model.position = boundary.0;
    model.pending_token = boundary.1;
    model.resident_ids_len = boundary.2;
    model.last_input_kind = boundary.3;
    model.committed_prefix_ids = boundary.4;
    Ok(mismatches)
}

#[test]
#[ignore = "requires CUDA, published target/draft, five T0 fixtures and owned runtime"]
fn minicpm_chain_decode_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let target = PathBuf::from(std::env::var("FF_MODEL")?);
    let draft = PathBuf::from(std::env::var("FF_ARGMAX_DRAFT")?);
    let fixtures = PathBuf::from(std::env::var("FF_MINICPM_REFERENCE_DIR")?);
    let cases = [
        "text_32",
        "text_1k",
        "text_4k",
        "image_hockey_16x",
        "image_boat_16x",
    ];
    let mut inputs = Vec::new();
    for case in cases {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        inputs.push(Input::read(&source, case)?);
    }
    let target_spec = crate::model_spec::ModelSpec::read(&target)?;
    let rows = crate::dspark::DraftConfig::read(&draft, &target_spec.config())?
        .target_rows(&target_spec)?;
    let capacity = (inputs
        .iter()
        .map(|input| input.ids.len())
        .max()
        .context("no chain inputs")?
        + 256
        + rows)
        .next_multiple_of(32);
    let mut settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        draft_model: None,
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&target, 0, capacity, None, settings.clone())?;
    let mut plain = Engine::load(&target, 0, capacity, None, settings.clone())?;
    ensure!(plain.spec.is_none(), "plain baseline loaded a draft");
    let layout = plain
        .moe_slots
        .as_ref()
        .context("plain slots missing")?
        .storage
        .layout();
    let plain_slots = (0..plain.model_spec.layers.len())
        .map(|layer| layout.slot_count(layer as u32))
        .collect::<Result<Vec<_>>>()?;
    let eos = plain.model_spec.eos.clone();
    let mut plain_only = Vec::new();
    for (case, input) in cases.iter().zip(&inputs) {
        plain.reset()?;
        if !input.grids.is_empty() {
            plain.prepare_multimodal(&input.packed(), None)?;
        }
        let mut ids = vec![plain.prefill(&input.ids, None)?];
        while ids.len() < 256 && !eos.contains(ids.last().context("plain output missing")?) {
            ids.push(plain.decode(false, None)?);
        }
        plain.check_logits()?;
        ensure!(
            plain
                .qwen
                .as_ref()
                .context("plain runtime missing")?
                .vision_encode_calls
                == usize::from(!input.grids.is_empty()),
            "plain encoder count {case}"
        );
        println!(
            "minicpm_chain_plain_only case={case} tokens={} ids={ids:?} decoded={:?}",
            ids.len(),
            crate::tokenizer::decode(&target, &ids)?
        );
        plain_only.push(ids);
    }
    plain.synchronize()?;
    drop(plain);
    settings.draft_model = Some(draft);
    Engine::calibrate(&target, 0, capacity, None, settings.clone())?;
    let mut model = Engine::load(&target, 0, capacity, None, settings.clone())?;
    ensure!(model.spec.is_some(), "chain target has no attached draft");
    model.set_spec_eos(&eos)?;
    let mut baseline = Vec::new();
    for (case, input) in cases.iter().zip(&inputs) {
        model.reset()?;
        if !input.grids.is_empty() {
            model.prepare_multimodal(&input.packed(), None)?;
        }
        let mut ids = vec![model.prefill(&input.ids, None)?];
        while ids.len() < 256 && !eos.contains(ids.last().context("M1 output missing")?) {
            ids.push(model.decode(false, None)?);
        }
        model.check_logits()?;
        ensure!(
            model
                .qwen
                .as_ref()
                .context("M1 runtime missing")?
                .vision_encode_calls
                == usize::from(!input.grids.is_empty()),
            "M1 encoder count {case}"
        );
        println!(
            "PASS minicpm_chain_m1 case={case} draft_attached=true tokens={} ids={ids:?} decoded={:?}",
            ids.len(),
            crate::tokenizer::decode(&target, &ids)?
        );
        baseline.push(ids);
    }
    let layout = model
        .moe_slots
        .as_ref()
        .context("chain slots missing")?
        .storage
        .layout();
    let chain_slots = (0..model.model_spec.layers.len())
        .map(|layer| layout.slot_count(layer as u32))
        .collect::<Result<Vec<_>>>()?;
    println!(
        "minicpm_chain_deployment capacity={capacity} rows={rows} plain_slots={plain_slots:?} chain_slots={chain_slots:?} slot_delta={}",
        i64::from(chain_slots.iter().sum::<u32>()) - i64::from(plain_slots.iter().sum::<u32>())
    );
    let mut defects = 0;
    for graph in [false, true] {
        model.set_spec_graph(graph)?;
        let mut media_outputs = Vec::new();
        for (((case, input), expected), ordinary) in
            cases.iter().zip(&inputs).zip(&baseline).zip(&plain_only)
        {
            model.reset()?;
            if !input.grids.is_empty() {
                model.prepare_multimodal(&input.packed(), None)?;
            }
            let mut ids = vec![model.prefill(&input.ids, None)?];
            let (mut rounds, mut accepted, mut committed) = (0, 0, 0);
            while ids.len() < 256 && !eos.contains(ids.last().context("chain output missing")?) {
                let origin = model.position;
                let anchor = model.token()?;
                let round = model.spec_round(256 - ids.len(), None, case)?;
                ensure!(
                    round.committed > 0
                        && round.committed == round.output.len()
                        && round.committed <= rows,
                    "chain committed extent {case}"
                );
                defects += chain_replay(&mut model, &round, origin, anchor)?;
                println!(
                    "minicpm_chain_round case={case} graph={graph} round={rounds} accepted={} committed={} output={:?}",
                    round.accepted, round.committed, round.output
                );
                accepted += round.accepted;
                committed += round.committed;
                rounds += 1;
                ids.extend(&round.output);
            }
            let calls = model
                .qwen
                .as_ref()
                .context("chain runtime missing")?
                .vision_encode_calls;
            ensure!(
                calls == usize::from(!input.grids.is_empty()),
                "chain encoder count {case}"
            );
            let mismatches = ids.iter().zip(expected).filter(|(a, b)| a != b).count()
                + ids.len().abs_diff(expected.len());
            defects += mismatches;
            println!(
                "{} minicpm_chain_lossless case={case} graph={graph} tokens={} expected_tokens={} token_mismatches={mismatches} rounds={rounds} accepted={accepted} committed={committed} encoder_calls={calls} ids={ids:?} decoded={:?} baseline=draft_attached_m1",
                if mismatches == 0 { "PASS" } else { "DEFECT" },
                ids.len(),
                expected.len(),
                crate::tokenizer::decode(&target, &ids)?
            );
            let agreement = ids.iter().zip(ordinary).filter(|(a, b)| a == b).count();
            println!(
                "minicpm_chain_plain_only_agreement case={case} graph={graph} exact={} matching_positions={agreement} dspark_tokens={} plain_only_tokens={} descriptive=true",
                ids == *ordinary,
                ids.len(),
                ordinary.len()
            );
            if !input.grids.is_empty() {
                media_outputs.push(ids);
            }
        }
        let distinct = media_outputs.len() == 2 && media_outputs[0] != media_outputs[1];
        defects += usize::from(!distinct);
        println!(
            "{} minicpm_chain_two_media graph={graph} distinct_ids={distinct}",
            if distinct { "PASS" } else { "DEFECT" }
        );
    }
    model.synchronize()?;
    drop(model);
    let options = crate::spec::Options {
        device: 0,
        capacity,
        chunk: None,
        backend: settings,
        count: rows + 1,
        ignore_eos: false,
    };
    let mut public =
        crate::model::Model::load(&target, 0, capacity, None, options.backend.clone())?;
    let first = baseline[0][0];
    let eos_index = baseline[0]
        .iter()
        .take(rows)
        .position(|&token| token != first)
        .context("Runner FAIL EOS fixture has no distinct decode token")?;
    let committed_counts = |output: &crate::spec::Output| {
        output.rounds.iter().all(|round| {
            round.accepted + 1 == round.committed && round.committed == round.output.len()
        })
    };
    for graph in [false, true] {
        public.set_spec_graph(graph)?;
        public.config.eos_token_id = vec![baseline[0][eos_index]];
        let output = crate::spec::produce_events(
            &mut public,
            &inputs[0].ids,
            None,
            &options,
            None,
            &mut |_| true,
        )?;
        let pass = output.ids == baseline[0][..=eos_index] && committed_counts(&output);
        defects += usize::from(!pass);
        println!(
            "{} minicpm_chain_production_eos graph={graph} tokens={} expected_tokens={} ids={:?}",
            if pass { "PASS" } else { "DEFECT" },
            output.ids.len(),
            eos_index + 1,
            output.ids
        );
        ensure!(
            public.rewind(public.position(), public.token()?).is_err(),
            "Runner FAIL old scalar EOS rewind control did not reject recurrent state"
        );
        public.config.eos_token_id = eos.clone();
        for index in [3, 4] {
            let input = &inputs[index];
            let output = crate::spec::produce_events(
                &mut public,
                &input.ids,
                Some(&input.packed()),
                &options,
                None,
                &mut |_| true,
            )?;
            let expected = &baseline[index][..options.count.min(baseline[index].len())];
            let pass = output.ids == expected && committed_counts(&output);
            defects += usize::from(!pass);
            println!(
                "{} minicpm_chain_production_media case={} graph={graph} tokens={} token_equal={pass} decoded={:?}",
                if pass { "PASS" } else { "DEFECT" },
                cases[index],
                output.ids.len(),
                crate::tokenizer::decode(&target, &output.ids)?
            );
        }
    }
    println!(
        "{} minicpm_chain_decode_end cases=5 modes=2 horizon=256 natural_eos=true exact_tokens=true exact_boundaries=true production_eos_and_media=true defects={defects} lossless_scope=draft_attached_m1",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "DEFECT MiniCPM chain decode count={defects}");
    Ok(())
}

#[test]
#[ignore = "exclusive CUDA; FF_MODEL, FLYINGFISH_RUNTIME_DIR and FF_FLINT_PASSAGE required"]
fn flint_ttft_timing_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let target = PathBuf::from(std::env::var("FF_MODEL")?);
    let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    let passage = PathBuf::from(std::env::var("FF_FLINT_PASSAGE")?);
    let source: serde_json::Value = serde_json::from_slice(&std::fs::read(passage)?)?;
    let source = source["input_ids"]
        .as_array()
        .context("Flint timing passage has no input_ids")?
        .iter()
        .map(|value| value.as_u64().and_then(|v| u32::try_from(v).ok()))
        .collect::<Option<Vec<_>>>()
        .context("invalid Flint timing token id")?;
    ensure!(!source.is_empty(), "empty Flint timing passage");
    let row_cases: Vec<usize> = std::env::var("FF_FLINT_TIMING_ROWS")
        .map(|value| {
            value
                .split(',')
                .map(|part| part.parse::<usize>().context("invalid timing row count"))
                .collect::<Result<Vec<_>>>()
        })
        .unwrap_or(Ok(vec![2048, 16384]))?;
    ensure!(
        row_cases.iter().all(|&rows| rows > 0 && rows <= 16384),
        "timing rows must be positive and no greater than 16384"
    );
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
    let mut model = crate::backend::Backend::calibrate(&target, 0, 16384, None, settings)?
        .context("Flint TTFT calibration missing")?;
    for rows in row_cases {
        let ids: Vec<_> = source.iter().cycle().take(rows).copied().collect();
        for run in 0..2 {
            model.reset()?;
            let timer = Instant::now();
            let first = model.prefill(&ids, None)?;
            model.synchronize()?;
            let ttft_seconds = timer.elapsed().as_secs_f64();
            ensure!(
                ttft_seconds.is_finite() && ttft_seconds > 0.0,
                "invalid Flint TTFT"
            );
            model.check_logits()?;
            println!(
                "PASS flint_ttft_timing {}",
                serde_json::json!({
                    "case": rows,
                    "input_layout": [1, rows],
                    "run": run,
                    "measured": run == 1,
                    "ttft_seconds": ttft_seconds,
                    "first_token": first,
                    "chunk": model.chunk(),
                    "graph_decode": false
                })
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "exclusive CUDA; native BF16 fixtures and pinned runtime/decode-prefix.json"]
fn minicpm_gdn_workspace_timing_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let target = PathBuf::from(std::env::var("FF_MODEL")?);
    let fixtures = PathBuf::from(std::env::var("FF_MINICPM_REFERENCE_DIR")?);
    let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    let forced: Vec<u32> =
        serde_json::from_slice(&std::fs::read(runtime.join("decode-prefix.json"))?)?;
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
    let mut model = Engine::load(&target, 0, 4096, None, settings)?;
    ensure!(
        forced.len() == 256 && forced.iter().all(|&id| id < model.model_spec.vocab),
        "GDN timing forced prefix extent/vocabulary"
    );
    ensure!(
        model.model_spec.hidden == 2048
            && model.model_spec.layers.len() == 40
            && model.model_spec.expert_format == Some(crate::model_spec::ExpertFormat::Bf16),
        "GDN workspace timing requires native BF16 MiniCPM"
    );
    let slots = model
        .moe_slots
        .as_ref()
        .context("GDN timing slots missing")?
        .storage
        .layout();
    let slots = (0..40)
        .map(|layer| slots.slot_count(layer))
        .collect::<Result<Vec<_>>>()?;
    let operator_bytes = model
        .qwen
        .as_ref()
        .context("GDN timing runtime missing")?
        .allocated_workspace_bytes();
    let moe_bytes = model
        .moe_prefill
        .as_ref()
        .context("GDN timing prefill missing")?
        .allocated_workspace_bytes();
    let (free, total) = model.device.ctx.mem_get_info()?;
    let mut peak_sampled_device_bytes = total - free;
    println!(
        "minicpm_gdn_workspace_plan {}",
        serde_json::json!({
        "capacity":4096,"slots_per_layer":slots,"gpu_slots":slots.iter().sum::<u32>(),
        "allocated_operator_workspace_bytes":operator_bytes,
        "allocated_moe_prefill_workspace_bytes":moe_bytes,
        "simultaneously_live_operator_and_moe_bytes":operator_bytes+moe_bytes,
        "device_live_bytes_after_setup":peak_sampled_device_bytes})
    );
    for (case, rows, decode) in [("text_1k", 1024, true), ("text_4k", 4096, false)] {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let input = integers(&tensors, "input_ids")?;
        ensure!(input.len() == rows, "GDN timing fixture extent {case}");
        for run in 0..2 {
            model.reset()?;
            let range = super::super::super::profile::Range::new(
                run == 1 && !decode,
                c"minicpm_gdn_workspace_prefill",
            );
            let timer = Instant::now();
            let first = model.prefill(&input, None)?;
            model.synchronize()?;
            let ttft_seconds = timer.elapsed().as_secs_f64();
            drop(range);
            let mut ids = vec![first];
            let timer = Instant::now();
            if decode {
                while ids.len() < 256 {
                    model.set_token(forced[ids.len() - 1])?;
                    ids.push(model.decode(true, None)?);
                }
                model.synchronize()?;
            }
            let seconds = timer.elapsed().as_secs_f64();
            model.check_logits()?;
            ensure!(
                ttft_seconds.is_finite()
                    && ttft_seconds > 0.0
                    && seconds.is_finite()
                    && seconds > 0.0,
                "invalid GDN request timing"
            );
            let (free, total) = model.device.ctx.mem_get_info()?;
            peak_sampled_device_bytes = peak_sampled_device_bytes.max(total - free);
            println!(
                "PASS minicpm_gdn_workspace_timing {}",
                serde_json::json!({
                "case":case,"input_layout":[1,rows],"run":run,"measured":run==1,
                "ttft_seconds":ttft_seconds,"decode_seconds":decode.then_some(seconds),
                "output_tokens":ids.len(),"decode_tokens":if decode {255} else {0},
                "decode_ms_per_token":decode.then_some(seconds*1000.0/255.0),
                    "ids":ids,"graph_decode":decode,"forced_feedback_tokens":if decode {255} else {0},
                    "peak_sampled_device_bytes":peak_sampled_device_bytes})
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA, T0 fixtures, pinned calibration and explicit draft/graph timing arms"]
fn minicpm_chain_decode_timing_gpu() -> Result<()> {
    // One deployment arm runs text1k/text4k with one warmup and three measured decodes each.
    chain_decode_timing(&["text_1k", "text_4k"], 4, false)
}

#[test]
#[ignore = "exclusive CUDA, native FF_MODEL, text_1k reference and pinned calibration required"]
fn minicpm_expert_swap_identity_gpu() -> Result<()> {
    let cases: &[&str] = if std::env::var_os("FF_ARGMAX_DRAFT").is_some()
        && std::env::var_os("FF_Q38_PROBE_DIR").is_none()
    {
        &["text_1k", "text_4k"]
    } else {
        &["text_1k"]
    };
    chain_decode_timing(cases, 1, true)
}

#[test]
#[ignore = "exclusive CUDA timing, native FF_MODEL, text_1k reference and pinned calibration required"]
fn minicpm_expert_swap_timing_gpu() -> Result<()> {
    chain_decode_timing(&["text_1k"], 2, false)
}

fn chain_decode_timing(cases: &[&str], runs: usize, margins: bool) -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let target = PathBuf::from(std::env::var("FF_MODEL")?);
    let fixtures = PathBuf::from(std::env::var("FF_MINICPM_REFERENCE_DIR")?);
    let graph = match std::env::var("FF_MINICPM_DECODE_GRAPH")?.as_str() {
        "graph" => true,
        "eager" => false,
        value => anyhow::bail!("chain timing graph mode={value}"),
    };
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        draft_model: std::env::var_os("FF_ARGMAX_DRAFT").map(PathBuf::from),
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    let mut inputs = Vec::new();
    for &case in cases {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        inputs.push((case, integers(&tensors, "input_ids")?));
    }
    let capacity = (inputs
        .iter()
        .map(|(_, ids)| ids.len())
        .max()
        .context("no timing inputs")?
        + 256
        + crate::linear_plan::MAX_SKINNY_ROWS)
        .next_multiple_of(32);
    let identity_output = if margins {
        std::env::var_os("FF_Q38_PROBE_DIR").map(PathBuf::from)
    } else {
        None
    };
    if let Some(path) = &identity_output {
        std::fs::create_dir_all(path)?;
        Engine::calibrate(&target, 0, capacity, None, settings.clone())?;
    }
    let setup = Instant::now();
    let mut model = Engine::load(&target, 0, capacity, None, settings)?;
    let setup_seconds = setup.elapsed().as_secs_f64();
    let eos = model.model_spec.eos.clone();
    let with_draft = model.spec.is_some();
    let spec_steps = with_draft && (!margins || identity_output.is_some());
    if spec_steps {
        model.set_spec_graph(graph)?;
        model.set_spec_eos(&eos)?;
    }
    let slots = model
        .moe_slots
        .as_ref()
        .context("chain timing requires MoE slots")?
        .storage
        .layout();
    let slots = (0..model.model_spec.layers.len())
        .map(|layer| slots.slot_count(layer as u32))
        .collect::<Result<Vec<_>>>()?;
    let operator_bytes = model
        .qwen
        .as_ref()
        .context("chain timing runtime missing")?
        .allocated_workspace_bytes();
    let (free, total) = model.device.ctx.mem_get_info()?;
    let verify_segment_widths = model.moe.as_ref().map_or(0, |m| m.verify_segments.len());
    let verify_segments: usize = model
        .moe
        .as_ref()
        .map_or(0, |m| m.verify_segments.values().map(|v| v.len() * 3).sum());
    println!(
        "minicpm_chain_timing_plan {}",
        serde_json::json!({"with_draft":with_draft,
        "capacity":capacity,"slots_per_layer":slots,"gpu_slots":slots.iter().sum::<u32>(),
        "declared_graphs":model.graphs.len(),"verify_segment_widths":verify_segment_widths,
        "verify_segments":verify_segments,
        "allocated_operator_workspace_bytes":operator_bytes,
        "device_live_bytes_after_setup":total-free,"setup_seconds":setup_seconds,
        "cold_verify_schedule":model.spec.as_ref().map(|s| s.cold_verify_schedule)})
    );
    let mut defects = 0;
    let margin = |model: &mut Engine| -> Result<f32> {
        let logits = model.decode_logits()?;
        ensure!(
            logits.iter().all(|x| x.is_finite()),
            "nonfinite swap identity logits"
        );
        let mut top = [f32::NEG_INFINITY; 2];
        for value in logits {
            if value > top[0] {
                top[1] = top[0];
                top[0] = value;
            } else if value > top[1] {
                top[1] = value;
            }
        }
        Ok(top[0] - top[1])
    };
    for (case, input) in inputs {
        let mut expected = None;
        for run in 0..runs {
            model.reset()?;
            let prefill = Instant::now();
            let first = model.prefill(&input, None)?;
            model.synchronize()?;
            let prefill_seconds = prefill.elapsed().as_secs_f64();
            let mut ids = vec![first];
            let mut top2_margins = Vec::new();
            if margins {
                top2_margins.push(margin(&mut model)?);
            }
            let mut rounds = Vec::new();
            let snapshot = |model: &mut Engine, step: usize| -> Result<()> {
                if let Some(path) = &identity_output {
                    std::fs::write(
                        path.join(format!("{case}-{run}-{step}.state")),
                        chain_state(model)?,
                    )?;
                    let logits = model.decode_logits()?;
                    ensure!(
                        logits.iter().all(|x| x.is_finite()),
                        "nonfinite identity logits"
                    );
                    let bytes: Vec<_> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                    std::fs::write(path.join(format!("{case}-{run}-{step}.logits")), bytes)?;
                }
                Ok(())
            };
            snapshot(&mut model, 0)?;
            let mut steps = 0;
            let range = super::super::super::profile::Range::new(run > 0, c"minicpm_chain_decode");
            let timer = Instant::now();
            while ids.len() < 256 && !eos.contains(ids.last().context("timing output missing")?) {
                if spec_steps {
                    let round = model.spec_round(256 - ids.len(), None, "timing")?;
                    if margins {
                        top2_margins.push(margin(&mut model)?);
                    }
                    ids.extend(&round.output);
                    rounds.push(round);
                } else {
                    ids.push(model.decode(if with_draft { false } else { graph }, None)?);
                    if margins {
                        top2_margins.push(margin(&mut model)?);
                    }
                }
                steps += 1;
                if steps <= 2 {
                    snapshot(&mut model, steps)?;
                }
            }
            model.synchronize()?;
            let seconds = timer.elapsed().as_secs_f64();
            drop(range);
            snapshot(&mut model, steps)?;
            model.check_logits()?;
            ensure!(
                seconds.is_finite() && seconds > 0.0,
                "nonfinite/nonpositive chain timing"
            );
            let same = expected.as_ref().is_none_or(|expected| *expected == ids);
            ensure!(
                !margins
                    || top2_margins.len()
                        == if spec_steps {
                            rounds.len() + 1
                        } else {
                            ids.len()
                        },
                "swap identity margin extent"
            );
            let decode_tokens = ids.len() - 1;
            let ms_per_token = seconds * 1000.0 / decode_tokens as f64;
            let mut k_histogram = std::collections::BTreeMap::new();
            for round in &rounds {
                *k_histogram.entry(round.predictions.len()).or_insert(0usize) += 1;
            }
            defects += usize::from(!same);
            println!(
                "{} minicpm_chain_decode_timing {}",
                if same { "PASS" } else { "DEFECT" },
                serde_json::json!({"case":case,"run":run,"measured":run>0,"with_draft":with_draft,
                    "graph":graph,"seconds":seconds,"prefill_seconds":prefill_seconds,
                    "tokens":ids.len(),"ids":ids,"rounds":rounds,"k_histogram":k_histogram,
                    "decode_tokens":decode_tokens,"ms_per_token":ms_per_token,
                    "verify_schedule":model.spec.as_ref().map(|s| s.verify_schedule),
                    "margin_collection":margins,"top2_margins":top2_margins,
                    "margin_scope":if spec_steps {"last_logits_per_round"} else {"per_output"}})
            );
            if expected.is_none() {
                expected = Some(ids);
            }
        }
    }
    ensure!(
        defects == 0,
        "DEFECT chain timing output changed across repeats count={defects}"
    );
    Ok(())
}

include!("engine_moe_e2e_combine.rs");
