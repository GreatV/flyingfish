//! Published-checkpoint text, media and teacher-forced decode acceptance gate.
use super::*;
use safetensors::{Dtype, SafeTensors};

use super::tests::{Input, floats, integers};
#[cfg(feature = "cuda")]
use super::tests::{chain_state, placement_compare, placement_components, restore_chain_state};

#[cfg(feature = "cuda")]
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
        kv_format: crate::generate::kv::KvFormat::Bf16,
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
    let component_range = crate::backend::gpu::profile::Range::new(true, c"placement_components");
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
    let mut saved = crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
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

mod reference;

#[cfg(feature = "cuda")]
fn chain_replay(
    model: &mut Engine,
    round: &crate::models::dspark::Round,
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

#[cfg(feature = "cuda")]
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
    let rows = crate::models::dspark::DraftConfig::read(&draft, &target_spec.config())?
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
        kv_format: crate::generate::kv::KvFormat::Bf16,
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
            crate::format::tokenizer::decode(&target, &ids)?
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
            crate::format::tokenizer::decode(&target, &ids)?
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
    let mut boundary_defects = 0;
    let mut token_defects = 0;
    let mut media_defects = 0;
    let mut production_defects = 0;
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
                boundary_defects += chain_replay(&mut model, &round, origin, anchor)?;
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
            token_defects += mismatches;
            println!(
                "{} minicpm_chain_lossless case={case} graph={graph} tokens={} expected_tokens={} token_mismatches={mismatches} rounds={rounds} accepted={accepted} committed={committed} encoder_calls={calls} ids={ids:?} decoded={:?} baseline=draft_attached_m1",
                if mismatches == 0 { "PASS" } else { "DEFECT" },
                ids.len(),
                expected.len(),
                crate::format::tokenizer::decode(&target, &ids)?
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
        media_defects += usize::from(!distinct);
        println!(
            "{} minicpm_chain_two_media graph={graph} distinct_ids={distinct}",
            if distinct { "PASS" } else { "DEFECT" }
        );
    }
    model.synchronize()?;
    drop(model);
    let options = crate::generate::speculative::Options {
        device: 0,
        capacity,
        chunk: None,
        backend: settings,
        count: rows + 1,
        ignore_eos: false,
    };
    let mut public =
        crate::generate::model::Model::load(&target, 0, capacity, None, options.backend.clone())?;
    let first = baseline[0][0];
    let eos_index = baseline[0]
        .iter()
        .take(rows)
        .position(|&token| token != first)
        .context("Runner FAIL EOS fixture has no distinct decode token")?;
    let committed_counts = |output: &crate::generate::speculative::Output| {
        output.rounds.iter().all(|round| {
            round.accepted + 1 == round.committed && round.committed == round.output.len()
        })
    };
    for graph in [false, true] {
        public.set_spec_graph(graph)?;
        public.config.eos_token_id = vec![baseline[0][eos_index]];
        let output = crate::generate::speculative::produce_events(
            &mut public,
            &inputs[0].ids,
            None,
            &options,
            None,
            &mut |_| true,
        )?;
        let pass = output.ids == baseline[0][..=eos_index] && committed_counts(&output);
        production_defects += usize::from(!pass);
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
            let output = crate::generate::speculative::produce_events(
                &mut public,
                &input.ids,
                Some(&input.packed()),
                &options,
                None,
                &mut |_| true,
            )?;
            let expected = &baseline[index][..options.count.min(baseline[index].len())];
            let pass = output.ids == expected && committed_counts(&output);
            production_defects += usize::from(!pass);
            println!(
                "{} minicpm_chain_production_media case={} graph={graph} tokens={} token_equal={pass} decoded={:?}",
                if pass { "PASS" } else { "DEFECT" },
                cases[index],
                output.ids.len(),
                crate::format::tokenizer::decode(&target, &output.ids)?
            );
        }
    }
    let defects = boundary_defects + token_defects + media_defects + production_defects;
    println!(
        "{} minicpm_chain_decode_end cases=5 modes=2 horizon=256 natural_eos=true exact_tokens={} exact_boundaries={} production_eos_and_media={} defects={defects} lossless_scope=draft_attached_m1",
        if defects == 0 { "PASS" } else { "DEFECT" },
        token_defects == 0,
        boundary_defects == 0,
        production_defects == 0 && media_defects == 0
    );
    ensure!(defects == 0, "DEFECT MiniCPM chain decode count={defects}");
    Ok(())
}

#[cfg(feature = "cuda")]
mod combine;
#[cfg(feature = "cuda")]
pub(super) use reference::*;
