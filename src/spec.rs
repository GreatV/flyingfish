use crate::{backend::Settings, dspark::Round, model::Model, tokenizer, trace::Trace};
use anyhow::{Context, Result, ensure};
use std::{path::Path, time::Instant};

#[derive(Clone)]
pub struct Options {
    pub device: usize,
    pub capacity: usize,
    pub chunk: Option<usize>,
    pub backend: Settings,
    pub count: usize,
    pub ignore_eos: bool,
}

pub struct Output {
    pub ids: Vec<u32>,
    pub rounds: Vec<Round>,
    pub decode_ms: f64,
    pub prefill_ms: f64,
}

pub fn check_tree_greedy(
    target: &Path,
    draft: &Path,
    ids: &[u32],
    options: &Options,
    report: &Path,
) -> Result<()> {
    ensure!(
        options.backend.spec_budget.is_tree(),
        "check-tree-greedy requires --spec-budget tree16, tree32 or tree64"
    );
    ensure!(
        options.ignore_eos,
        "strict tree greedy check requires --ignore-eos"
    );
    ensure!(
        options.count > 1,
        "strict tree greedy check requires count > 1 to execute at least one speculative round"
    );
    let mut model = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        options.backend.with_draft(draft),
    )?;
    check(ids, options, model.draft_config()?)?;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(report)?;

    let mut plain_settings = options.backend.clone();
    plain_settings.draft_model = None;
    plain_settings.spec_budget = crate::backend::SpecBudget::Chain;
    let mut plain = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        plain_settings,
    )?;
    let first = model.prefill(ids, None)?;
    let ordinary = plain.prefill(ids, None)?;
    plain.capture()?;
    let mut generated = vec![first];
    let mut ordinary_ids = vec![ordinary];
    let mut divergence = if first != ordinary {
        Some(serde_json::json!({"step":0,"actual":first,"expected":ordinary,"common_prefix":[]}))
    } else {
        None
    };
    let mut rounds = Vec::new();
    while divergence.is_none() && generated.len() < options.count {
        let round = model.spec_round(options.count - generated.len(), None, "")?;
        for &actual in &round.output {
            let expected = plain.decode(true, None)?;
            let step = generated.len();
            generated.push(actual);
            ordinary_ids.push(expected);
            if actual != expected {
                divergence = Some(
                    serde_json::json!({"step":step,"actual":actual,"expected":expected,"common_prefix":&ordinary_ids[..step]}),
                );
                break;
            }
        }
        rounds.push(round);
    }
    ensure!(
        !rounds.is_empty() || divergence.is_some(),
        "strict tree greedy check executed zero speculative rounds"
    );
    let count = rounds.len().max(1) as f64;
    let result = serde_json::json!({"schema":"m6-strict-greedy-v1","budget":options.backend.spec_budget,"strict":true,"ignore_eos":true,
        "ordinary_ids":ordinary_ids,"generated_ids":generated,"rounds":rounds,
        "mean_accepted_including_bonus":rounds.iter().map(|r|r.accepted+1).sum::<usize>() as f64/count,
        "mean_committed":rounds.iter().map(|r|r.committed).sum::<usize>() as f64/count,"first_divergence":divergence,"pass":divergence.is_none()});
    serde_json::to_writer_pretty(&mut file, &result)?;
    use std::io::Write;
    file.write_all(b"\n")?;
    file.sync_all()?;
    println!(
        "{}",
        serde_json::json!({"tree_greedy_report":report,"pass":divergence.is_none(),"compared_tokens":generated.len()})
    );
    ensure!(
        divergence.is_none(),
        "strict tree greedy mismatch; first divergence saved in {}",
        report.display()
    );
    Ok(())
}

pub fn compare_padding(
    target: &Path,
    draft: &Path,
    ids: &[u32],
    options: &Options,
    nodes: usize,
) -> Result<()> {
    ensure!(
        options.backend.spec_budget.is_tree()
            && nodes > 1
            && nodes < options.backend.spec_budget.rows(),
        "padding comparison requires 1 < N < tree budget"
    );
    let mut model = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        options.backend.with_draft(draft),
    )?;
    check(ids, options, model.draft_config()?)?;

    let anchor = model.prefill(ids, None)?;
    let mut tokens = vec![anchor];
    tokens.extend((1..nodes).map(|i| ((anchor as usize + i) % model.config.vocab_size) as u32));
    let parents: Vec<i32> = (0..nodes)
        .map(|i| if i == 0 { -1 } else { ((i - 1) / 2) as i32 })
        .collect();
    let tree = crate::tree::Tree::edges(&tokens, &parents, ids.len(), options.capacity)?;
    let expected = model.verify_tree(&tree, None)?;
    let hidden = model.tree_hidden()?;
    let logits = (0..nodes)
        .map(|i| model.verification_logits(i))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        hidden
            .iter()
            .chain(logits.iter().flatten())
            .all(|v| v.is_finite()),
        "nonfinite unpoisoned tree output"
    );
    model.poison_tree_padding(&tree)?;
    let got = model.verify_tree(&tree, None)?;
    ensure!(got == expected, "padding poison changed target predictions");
    let poisoned_hidden = model.tree_hidden()?;
    ensure!(
        hidden.len() == poisoned_hidden.len()
            && hidden
                .iter()
                .zip(&poisoned_hidden)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "padding poison changed valid hidden bits"
    );
    for (row, old) in logits.iter().enumerate() {
        let new = model.verification_logits(row)?;
        ensure!(
            old.len() == new.len()
                && old
                    .iter()
                    .zip(&new)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "padding poison changed valid logits at row {row}"
        );
    }
    let poison_desc = format!(
        "all {} layers K/V [L+N,L+budget) BF16 NaN",
        model.config.num_hidden_layers
    );
    println!(
        "{}",
        serde_json::json!({"tree_padding_compare":{"N":nodes,"budget":options.backend.spec_budget.rows(),
        "graph":options.backend.spec_graph,"poison":poison_desc,"finite":true,"bitwise":true,"pass":true,
        "scope":"structural negative control; no generated accuracy reference"}})
    );
    Ok(())
}

pub fn compare_graph(target: &Path, draft: &Path, ids: &[u32], options: &Options) -> Result<()> {
    ensure!(
        options.backend.spec_graph,
        "compare-graph requires --spec-graph true"
    );
    ensure!(
        options.count > 1,
        "compare-graph requires count > 1 to execute at least one speculative round"
    );
    let mut model = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        options.backend.with_draft(draft),
    )?;
    check(ids, options, model.draft_config()?)?;

    model.set_spec_graph(false)?;
    model.reset()?;
    let first = model.prefill(ids, None)?;
    let first_logits = model.decode_logits()?;
    let mut eager = Vec::new();
    let mut emitted = 1;
    while emitted < options.count {
        let start = model.position();
        let round = model.spec_round(options.count - emitted, None, "")?;
        let bits = model.spec_state_bits(start, round.committed)?;
        emitted += round.committed;
        eager.push((round, bits));
    }
    model.set_spec_graph(true)?;
    model.reset()?;
    ensure!(
        model.prefill(ids, None)? == first,
        "Graph/eager prefill token mismatch"
    );
    let logits = model.decode_logits()?;
    ensure!(
        logits.len() == first_logits.len()
            && logits
                .iter()
                .zip(&first_logits)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "Graph/eager prefill logits differ bitwise"
    );
    emitted = 1;
    for (index, (expected, bits)) in eager.iter().enumerate() {
        let start = model.position();
        let actual = model.spec_round(options.count - emitted, None, "")?;
        ensure!(
            actual.proposals == expected.proposals
                && actual.predictions == expected.predictions
                && actual.accepted == expected.accepted
                && actual.committed == expected.committed
                && actual.output == expected.output
                && actual.position == expected.position
                && actual.logits_rows == expected.logits_rows,
            "Graph/eager token/commit mismatch in round {index}"
        );
        let got = model.spec_state_bits(start, actual.committed)?;
        let mismatch = got.iter().zip(bits).position(|(a, b)| a != b);
        ensure!(
            got.len() == bits.len() && mismatch.is_none(),
            "Graph/eager numerical byte mismatch in round {index}: offset {mismatch:?}"
        );
        emitted += actual.committed;
        println!(
            "{}",
            serde_json::json!({"spec_graph_compare_round":index,"bitwise":true,"compared_bytes":got.len(),"committed":actual.committed,"position":actual.position,"pass":true})
        );
    }
    ensure!(
        emitted == options.count,
        "Graph comparison output count mismatch"
    );
    println!(
        "{}",
        serde_json::json!({"spec_graph_compare":{"prompt_tokens":ids.len(),"output_tokens":emitted,"rounds":eager.len(),"scope":"draft H/B/s, all verification target logits, current logits, newly committed target/draft KV, device token/position/length, proposals/predictions/commit state","bitwise":true,"pass":true}})
    );
    Ok(())
}

fn produce(
    m: &mut Model,
    ids: &[u32],
    options: &Options,
    trace: Option<&mut Trace>,
) -> Result<Output> {
    produce_events(m, ids, None, options, trace, &mut |_| true)
}

/// One emission step of `produce_events`: the prefill's first token, then
/// each committed round.
pub enum Step<'a> {
    First(u32),
    Round(&'a Round),
}

fn check_committed_round(round: &Round, eos: &[u32]) -> Result<()> {
    let (_, prefix) = round.output.split_last().context("empty committed round")?;
    ensure!(
        round.committed == round.output.len() && round.position >= round.committed,
        "invalid committed round boundary"
    );
    ensure!(
        !prefix.iter().any(|token| eos.contains(token)),
        "backend committed tokens after EOS"
    );
    Ok(())
}

fn rate_tok_s(tokens: usize, ms: f64) -> Option<f64> {
    (tokens > 0 && ms.is_finite() && ms > 0.0).then(|| tokens as f64 * 1000.0 / ms)
}

/// `on_step` runs for the first emitted token and after each committed
/// round; returning false stops the loop (abort) and the returned Output
/// reflects the rounds completed.
pub fn produce_events(
    m: &mut Model,
    ids: &[u32],
    media: Option<&crate::vision_input::MultimodalInput<'_>>,
    options: &Options,
    mut trace: Option<&mut Trace>,
    on_step: &mut dyn FnMut(Step) -> bool,
) -> Result<Output> {
    check(ids, options, m.draft_config()?)?;
    let eos = if options.ignore_eos {
        Vec::new()
    } else {
        m.config.eos_token_id.clone()
    };
    m.set_spec_eos(&eos)?;
    m.reset()?;
    let start = Instant::now();
    let first = match media {
        Some(input) => {
            ensure!(input.input_ids == ids, "DSpark media prompt ids differ");
            ensure!(
                !input.modality_ids.contains(&2),
                "DSpark does not support video input"
            );
            m.prefill_multimodal(input, None)?
        }
        None => m.prefill(ids, None)?,
    };
    let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut output = vec![first];
    if !on_step(Step::First(first)) {
        m.synchronize()?;
        m.check_logits()?;
        m.check_ready()?;
        return Ok(Output {
            ids: output,
            rounds: Vec::new(),
            decode_ms: 0.0,
            prefill_ms,
        });
    }
    let mut rounds = Vec::new();
    let start = Instant::now();
    while output.len() < options.count
        && (options.ignore_eos
            || !m
                .config
                .eos_token_id
                .contains(output.last().expect("nonempty output")))
    {
        let prefix = if trace.is_some() {
            format!("round{}", rounds.len() + 1)
        } else {
            String::new()
        };
        let round = m.spec_round(options.count - output.len(), trace.as_deref_mut(), &prefix)?;
        check_committed_round(&round, &eos)?;
        output.extend(&round.output);
        let stop = !on_step(Step::Round(&round));
        rounds.push(round);
        if stop {
            break;
        }
    }
    m.synchronize()?;
    let decode_ms = start.elapsed().as_secs_f64() * 1000.0;
    m.check_logits()?;
    m.check_ready()?;
    Ok(Output {
        ids: output,
        rounds,
        decode_ms,
        prefill_ms,
    })
}

pub fn check(ids: &[u32], options: &Options, draft: &crate::dspark::DraftConfig) -> Result<()> {
    ensure!(
        !ids.is_empty() && options.count > 0,
        "spec input and output count must be positive"
    );
    let budget = options.backend.spec_budget;
    let headroom = if budget.is_tree() {
        budget.rows()
    } else {
        draft.block_size
    };
    let required = ids
        .len()
        .checked_add(options.count)
        .and_then(|v| v.checked_add(headroom))
        .ok_or_else(|| {
            anyhow::anyhow!("spec budget {budget:?} required KV capacity overflows usize")
        })?;
    ensure!(
        required <= options.capacity,
        "spec budget {budget:?} requires KV capacity {required} (prompt {} + output {} + scratch {headroom}), got {}",
        ids.len(),
        options.count,
        options.capacity
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{SpecBudget, TreeBuilder};

    fn options(budget: SpecBudget, capacity: usize) -> Options {
        Options {
            device: 0,
            capacity,
            chunk: None,
            backend: Settings {
                tree_builder: TreeBuilder::Waves,
                spec_budget: budget,
                spec_graph: true,
                draft_model: None,
                runtime_dir: None,
                prefix_cache: false,
                device_budget_gib: None,
                kv_format: crate::kv::KvFormat::Bf16,
            },
            count: 256,
            ignore_eos: true,
        }
    }

    fn draft(block_size: usize) -> crate::dspark::DraftConfig {
        crate::dspark::DraftConfig {
            model_type: "qwen3".into(),
            architectures: vec!["Qwen3DSparkModel".into()],
            dtype: "bfloat16".into(),
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 5,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 130560,
            draft_vocab_size: 130560,
            rms_norm_eps: 1e-6,
            block_size,
            mask_token_id: 75982,
            target_layer_ids: vec![1, 10, 20, 30, 39],
            num_target_layers: 42,
            markov_rank: 256,
            markov_head_type: "vanilla".into(),
            projector_type: "dspark".into(),
            rope_parameters: crate::dspark::Rope {
                rope_theta: 5000000.0,
                rope_type: "default".into(),
                rope_dim: None,
            },
            staged: None,
        }
    }
    #[test]
    fn budget_capacity_accepts_exact_fit_and_rejects_one_row_short() -> Result<()> {
        let ids = [1, 2, 3];
        for block in [7, 15] {
            let draft = draft(block);
            for (budget, headroom) in [
                (SpecBudget::Chain, block),
                (SpecBudget::Tree16, 16),
                (SpecBudget::Tree32, 32),
                (SpecBudget::Tree64, 64),
            ] {
                let required = ids.len() + 256 + headroom;
                check(&ids, &options(budget, required), &draft)?;
                let error = check(&ids, &options(budget, required - 1), &draft)
                    .expect_err("one-row-short capacity must fail")
                    .to_string();
                assert!(error.contains(&format!("{budget:?}")));
                assert!(error.contains(&format!("requires KV capacity {required}")));
                assert!(error.contains(&format!("got {}", required - 1)));
            }
        }
        Ok(())
    }
    #[test]
    fn budget_capacity_rejects_overflow() {
        let mut options = options(SpecBudget::Tree64, usize::MAX);
        options.count = usize::MAX;
        let error = check(&[1], &options, &draft(7))
            .expect_err("overflow must fail")
            .to_string();
        assert!(error.contains("Tree64") && error.contains("overflows usize"));
    }

    #[test]
    fn committed_round_requires_a_valid_eos_boundary() -> Result<()> {
        let mut round = Round {
            proposals: vec![10, 2, 12],
            predictions: vec![10, 2, 13, 14],
            accepted: 1,
            committed: 2,
            output: vec![10, 2],
            position: 102,
            logits_rows: vec![0, 1],
            draft_ms: 0.0,
            verify_ms: 0.0,
            inject_ms: 0.0,
            tree: None,
        };
        check_committed_round(&round, &[2])?;
        assert!(check_committed_round(&round, &[10]).is_err());
        round.position = 1;
        assert!(check_committed_round(&round, &[2]).is_err());
        round.position = 102;
        round.committed = 3;
        assert!(check_committed_round(&round, &[2]).is_err());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a GPU and published MiniCPM5 target and DSpark draft"]
    fn dense_chain_events_commit_the_eos_logits_row() -> Result<()> {
        use std::path::PathBuf;

        let target = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
        let draft = PathBuf::from(std::env::var("FF_ARGMAX_DRAFT")?);
        let mut opts = options(SpecBudget::Chain, 96);
        opts.count = 24;
        opts.chunk = Some(16);
        opts.backend.draft_model = Some(draft);
        opts.backend.runtime_dir = Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?));
        let ids = tokenizer::encode(&target, "The days of the week are Monday, Tuesday,")?;
        Model::calibrate(&target, 0, opts.capacity, opts.chunk, opts.backend.clone())?;
        let mut model = Model::load(&target, 0, opts.capacity, opts.chunk, opts.backend.clone())?;
        let full = produce_events(&mut model, &ids, None, &opts, None, &mut |_| true)?;
        let mut offset = 1;
        let mut boundary = None;
        for round in &full.rounds {
            let prefix = &round.output[..round.committed - 1];
            if let Some(row) = prefix
                .iter()
                .enumerate()
                .find_map(|(row, token)| (!full.ids[..offset + row].contains(token)).then_some(row))
            {
                boundary = Some((offset + row, row));
                break;
            }
            offset += round.committed;
        }
        let (end, row) = boundary.context("reference has no distinct mid-round EOS control")?;
        model.config.eos_token_id = vec![full.ids[end]];
        opts.ignore_eos = false;
        let got = produce_events(&mut model, &ids, None, &opts, None, &mut |_| true)?;
        assert_eq!(got.ids, full.ids[..=end]);
        assert_eq!(
            got.rounds.last().context("missing EOS round")?.committed,
            row + 1
        );
        assert_eq!(model.position(), ids.len() + end);
        model.check_logits()?;
        let logits = model.decode_logits()?;
        assert_eq!(logits, model.verification_logits(row)?);
        assert_ne!(logits, model.verification_logits(row + 1)?);
        Ok(())
    }

    #[test]
    fn exact_f32_parsing_errors_and_rates_reject_edge_cases() -> Result<()> {
        assert_eq!(parse_exact_f32_usize("pos", 16_777_216.0)?, 16_777_216);
        for bad in [-1.0, 1.5, f32::NAN, f32::INFINITY, 16_777_218.0, 1e30] {
            assert!(parse_exact_f32_usize("pos", bad).is_err());
        }
        assert_eq!(parse_f32_token("tok", 7.0, 10)?, 7);
        assert!(parse_f32_token("tok", 10.0, 10).is_err());
        assert!(parse_f32_token("tok", f32::NAN, 10).is_err());

        assert_eq!(rate_tok_s(0, 0.0), None);
        assert_eq!(rate_tok_s(10, 0.0), None);
        assert_eq!(rate_tok_s(10, f64::NAN), None);
        assert_eq!(rate_tok_s(10, 1000.0), Some(10.0));

        let (mean, max, rel, peak) = errors_and_peak("zero_ref", &[0.0, 0.0], &[0.0, 0.0])?;
        assert_eq!((mean, max, rel, peak), (0.0, 0.0, 0.0, (0, 0.0, 0.0)));
        let (_, _, rel_inf, _) = errors_and_peak("zero_ref_nz", &[1.0, 0.0], &[0.0, 0.0])?;
        assert!(rel_inf.is_infinite());
        assert!(errors_and_peak("nan", &[f32::NAN], &[0.0]).is_err());
        assert!(errors_and_peak("shape", &[0.0], &[0.0, 0.0]).is_err());
        Ok(())
    }
}

pub fn generate(
    target: &Path,
    draft: &Path,
    ids: &[u32],
    media: Option<&crate::vision_input::MultimodalInput<'_>>,
    options: &Options,
    dump: Option<&Path>,
) -> Result<()> {
    let mut model = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        options.backend.with_draft(draft),
    )?;
    check(ids, options, model.draft_config()?)?;

    let mut trace = Trace::default();
    trace.set_device(&model.device_info().name)?;
    let result = produce_events(
        &mut model,
        ids,
        media,
        options,
        dump.map(|_| &mut trace),
        &mut |_| true,
    )?;
    if let Some(dump) = dump {
        trace.save(dump)?;
    }
    for (i, round) in result.rounds.iter().enumerate() {
        println!("{}", serde_json::json!({"spec_round":i,"stats":round}));
    }
    // SGLang acceptance = output tokens / verify rounds, including the first prefill token.
    let sglang_accept_len = result.ids.len() as f64 / result.rounds.len().max(1) as f64;
    let decode_tok_s = rate_tok_s(result.ids.len().saturating_sub(1), result.decode_ms);
    let end_to_end_tok_s = rate_tok_s(result.ids.len(), result.prefill_ms + result.decode_ms);
    println!(
        "{}",
        serde_json::json!({"spec_generation":{"mode":"draft","mtp_depth":0,"input_ids":ids,"generated_ids":result.ids,"text":tokenizer::decode(target,&result.ids)?,"prefill_ms":result.prefill_ms,"decode_ms":result.decode_ms,"decode_tok_s":decode_tok_s,"sglang_accept_len":sglang_accept_len,"end_to_end_tok_s":end_to_end_tok_s,"mean_accept_including_bonus":result.rounds.iter().map(|r|r.accepted+1).sum::<usize>() as f64/result.rounds.len().max(1) as f64,"ignore_eos":options.ignore_eos,"draft_attention":"noncausal full block","verify_attention":model.verification_impl()}})
    );
    Ok(())
}

pub fn bench(
    target: &Path,
    draft: &Path,
    ids: &[u32],
    options: &Options,
    runs: usize,
) -> Result<()> {
    ensure!(
        runs > 0 && options.count >= 200 && options.ignore_eos,
        "spec bench needs >=200 output tokens, positive runs and ignore EOS"
    );
    let mut model = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        options.backend.with_draft(draft),
    )?;
    check(ids, options, model.draft_config()?)?;

    produce(&mut model, ids, options, None)?;
    let mut times = Vec::new();
    let mut end_to_end = Vec::new();
    let mut all_rounds = Vec::new();
    for run in 0..runs {
        let result = produce(&mut model, ids, options, None)?;
        times.push(result.decode_ms);
        end_to_end.push(result.prefill_ms + result.decode_ms);
        for (i, round) in result.rounds.into_iter().enumerate() {
            println!(
                "{}",
                serde_json::json!({"spec_bench_round":i,"run":run,"stats":round})
            );
            all_rounds.push(round);
        }
        println!(
            "{}",
            serde_json::json!({"spec_bench_run":run,"decode_ms":result.decode_ms,"prefill_ms":result.prefill_ms,"generated_ids":result.ids})
        );
    }
    times.sort_by(f64::total_cmp);
    let middle = (times.len() - 1) as f64 / 2.0;
    let ms = (times[middle.floor() as usize] + times[middle.ceil() as usize]) / 2.0;
    end_to_end.sort_by(f64::total_cmp);
    let total_ms = (end_to_end[middle.floor() as usize] + end_to_end[middle.ceil() as usize]) / 2.0;
    let rounds = all_rounds.len() as f64;
    // SGLang acceptance = output tokens / verify rounds, including the first prefill token.
    let sglang_accept_len = options.count as f64 * runs as f64 / rounds;
    let trees: Vec<_> = all_rounds.iter().filter_map(|r| r.tree.as_ref()).collect();
    let tree_rounds = trees.len() as f64;
    let tree_summary = (!trees.is_empty()).then(|| serde_json::json!({
        "builder": options.backend.tree_builder,
        "base_ms_per_round": trees.iter().map(|t| t.base_ms).sum::<f64>() / tree_rounds,
        "build_ms_per_round": trees.iter().map(|t| t.build_ms).sum::<f64>() / tree_rounds,
        "waves_per_round": trees.iter().map(|t| t.waves).sum::<usize>() as f64 / tree_rounds,
        "requests_per_round": trees.iter().map(|t| t.requests).sum::<usize>() as f64 / tree_rounds,
        "used_requests_per_round": trees.iter().map(|t| t.used_requests).sum::<usize>() as f64 / tree_rounds,
    }));
    println!(
        "{}",
        serde_json::json!({"spec_benchmark":{"prompt_tokens":ids.len(),"output_tokens":options.count,"runs":runs,"warmup_runs":1,"decode_wall_ms_median":ms,"end_to_end_ms_median":total_ms,"end_to_end_tok_s":rate_tok_s(options.count, total_ms),"sglang_accept_len":sglang_accept_len,"decode_tok_s":rate_tok_s(options.count.saturating_sub(1), ms),"mean_accept_including_bonus":all_rounds.iter().map(|r|r.accepted+1).sum::<usize>() as f64/rounds,"mean_emitted":all_rounds.iter().map(|r|r.committed).sum::<usize>() as f64/rounds,"draft_ms_per_round":all_rounds.iter().map(|r|r.draft_ms).sum::<f64>()/rounds,"verify_ms_per_round":all_rounds.iter().map(|r|r.verify_ms).sum::<f64>()/rounds,"inject_ms_per_round":all_rounds.iter().map(|r|r.inject_ms).sum::<f64>()/rounds,"timing":"wall time; token transfers and synchronization included; initial prefill excluded","draft_attention":"full block","verify":model.verification_impl(),"confidence_budget":"full_block","proposal_rows":all_rounds.first().map(|round|round.proposals.len()),"tree_build":tree_summary}})
    );
    Ok(())
}

pub fn compare_builders(target: &Path, draft: &Path, ids: &[u32], options: &Options) -> Result<()> {
    ensure!(
        options.backend.spec_budget.is_tree(),
        "builder comparison requires a tree budget"
    );
    ensure!(
        options.count > 1,
        "builder comparison requires count > 1 to execute at least one speculative round"
    );
    let mut model = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        options.backend.with_draft(draft),
    )?;
    check(ids, options, model.draft_config()?)?;

    model.compare_tree_builders(true)?;
    let result = produce(&mut model, ids, options, None)?;
    ensure!(
        !result.rounds.is_empty(),
        "builder comparison executed zero speculative rounds"
    );
    for (index, round) in result.rounds.iter().enumerate() {
        let tree = round
            .tree
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing tree comparison stats"))?;
        ensure!(
            tree.compared_serial,
            "serial/wave tree comparison was not performed"
        );
        println!(
            "{}",
            serde_json::json!({"tree_builder_compare_round": index,"stats":tree,"pass":true})
        );
    }
    println!(
        "{}",
        serde_json::json!({"tree_builder_compare":{"budget": options.backend.spec_budget,
        "prompt_tokens":ids.len(),"output_tokens":result.ids.len(),"rounds":result.rounds.len(),
        "scope":"same actual draft B; independent real Markov GPU requests; nodes and f64 logp bits equal", "pass":true}})
    );
    Ok(())
}

pub fn profile(target: &Path, draft: &Path, ids: &[u32], options: &Options) -> Result<()> {
    ensure!(
        !cfg!(feature = "rocm"),
        "HIP speculative round profiling is unsupported"
    );
    let mut model = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        options.backend.with_draft(draft),
    )?;
    check(ids, options, model.draft_config()?)?;

    let rows = model.draft_config()?.verify_rows()?;
    model.prefill(ids, None)?;
    model.spec_round(rows, None, "")?;
    model.reset()?;
    model.prefill(ids, None)?;
    model.synchronize()?;
    model.profile_rounds(true);
    let round = model.spec_round(rows, None, "")?;
    model.profile_rounds(false);
    model.check_logits()?;
    println!(
        "{}",
        serde_json::json!({"profile_spec_round":round,"prompt_tokens":ids.len(),"warmup_rounds":1})
    );
    Ok(())
}

pub fn verify_greedy(
    target: &Path,
    draft: &Path,
    ids: &[u32],
    options: &Options,
    limits: &[f64],
    reference: Option<&Path>,
    rules: Option<&crate::verify::Rules>,
) -> Result<()> {
    ensure!(
        limits.len() >= options.count,
        "greedy comparison needs per-step max_abs thresholds"
    );
    ensure!(
        limits.iter().all(|v| v.is_finite() && *v >= 0.0),
        "invalid max_abs threshold"
    );
    let reference = reference
        .map(|path| {
            crate::verify::GreedyReference::read(
                path,
                crate::config::Config::read(target)?.vocab_size,
                options.count,
            )
        })
        .transpose()?;
    if let Some(r) = &reference {
        ensure!(
            r.input == ids,
            "FP32 reference input_ids differ from the requested prompt"
        );
    }
    ensure!(
        rules.is_none() || reference.is_some(),
        "formal logits gates require the FP32 reference fixture"
    );
    let mut plain_settings = options.backend.clone();
    plain_settings.draft_model = None;
    plain_settings.spec_budget = crate::backend::SpecBudget::Chain;
    let mut plain = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        plain_settings,
    )?;
    let mut spec = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        options.backend.with_draft(draft),
    )?;
    check(ids, options, spec.draft_config()?)?;

    let first = plain.prefill(ids, None)?;
    let spec_first = spec.prefill(ids, None)?;
    let mut logit_metrics = Vec::new();
    if let (Some(rules), Some(reference)) = (rules, reference.as_ref()) {
        logit_metrics.push(rules.check_step(&spec.decode_logits()?, reference, 0, spec_first)?);
    }
    let expected_first = reference.as_ref().map_or(first, |r| r.tokens[0]);
    let first_near = if let Some(r) = reference.as_ref() {
        (r.margins[0] as f64) < limits[0]
    } else if first != spec_first {
        let (_, first_margin) =
            crate::verify::top_two("spec.verify.step0", &plain.decode_logits()?)?;
        first_margin < limits[0]
    } else {
        false
    };
    ensure!(
        (first == expected_first && spec_first == expected_first) || first_near,
        "plain/spec prefill first token differs from reference outside near-tie"
    );
    plain.set_token(expected_first)?;
    spec.set_token(expected_first)?;
    plain.capture()?;
    let mut emitted = 1;
    let mut rounds = 0;
    let mut near_ties = usize::from(spec_first != expected_first);
    let mut ordinary_near_ties = usize::from(first != expected_first);
    while emitted < options.count {
        let start = spec.position();
        let round = spec.spec_round(options.count - emitted, None, "")?;
        let mut committed = 0;
        for (row, &actual) in round.output.iter().enumerate() {
            if let (Some(rules), Some(reference)) = (rules, reference.as_ref()) {
                logit_metrics.push(rules.check_step(
                    &spec.verification_logits(round.logits_rows[row])?,
                    reference,
                    emitted,
                    actual,
                )?);
            }
            let ordinary = plain.decode(true, None)?;
            let logits = plain.decode_logits()?;
            let (_, ordinary_margin) =
                crate::verify::top_two(&format!("spec.verify.step{emitted}"), &logits)?;
            let (expected, margin) = reference.as_ref().map_or((ordinary, ordinary_margin), |r| {
                (r.tokens[emitted], r.margins[emitted] as f64)
            });
            let exact = actual == expected;
            let near = !exact && margin < limits[emitted];
            let ordinary_exact = ordinary == expected;
            let ordinary_near = !ordinary_exact && margin < limits[emitted];
            println!(
                "{}",
                serde_json::json!({"spec_greedy_step":emitted,"actual":actual,"expected":expected,"margin":margin,"ordinary_token":ordinary,"ordinary_margin":ordinary_margin,"ordinary_near_tie":ordinary_near,"max_abs_threshold":limits[emitted],"near_tie":near,"pass":(exact||near)&&(ordinary_exact||ordinary_near)})
            );
            ensure!(
                (exact || near) && (ordinary_exact || ordinary_near),
                "spec greedy mismatch at step {emitted}: margin={margin}"
            );
            if near {
                near_ties += 1;
                spec.rewind(plain.position(), expected)?;
            }
            if ordinary_near {
                ordinary_near_ties += 1;
                plain.set_token(expected)?;
            }
            emitted += 1;
            committed += 1;
            if near {
                break;
            }
        }
        ensure!(
            spec.position() == plain.position(),
            "spec/ordinary valid KV length mismatch"
        );
        let a = spec.kv_snapshot(start, committed)?;
        let b = plain.kv_snapshot(start, committed)?;
        let (_, max, rel, _) = errors_and_peak(&format!("spec.kv.round{rounds}"), &a, &b)?;
        println!(
            "{}",
            serde_json::json!({"spec_kv_round":rounds,"position":spec.position(),"rows":committed,"rel_rmse":rel.is_finite().then_some(rel),"max_abs":max,"gate":"diagnostic; peer numerical thresholds pending"})
        );
        rounds += 1;
    }
    if let Some(rules) = rules {
        ensure!(
            rules.systematic(&logit_metrics)?,
            "formal speculative logits distribution gates failed"
        );
    }
    println!(
        "{}",
        serde_json::json!({"spec_greedy_summary":{"pass":true,"output_tokens":emitted,"rounds":rounds,"near_tie_exceptions":near_ties,"ordinary_near_tie_exceptions":ordinary_near_ties,"margin_source":if reference.is_some() { "peer FP32 fixture" } else { "ordinary engine BF16 logits; FP32 reference margin recheck pending" },"reference_path":"at a permitted near-tie the speculative block is truncated and both models continue with the reference token"}})
    );
    Ok(())
}

#[derive(serde::Deserialize)]
pub struct Replay {
    pub initial: std::path::PathBuf,
    pub rounds: Vec<ReplayRound>,
}

#[derive(serde::Deserialize)]
pub struct ReplayRound {
    pub draft: std::path::PathBuf,
    pub inject: std::path::PathBuf,
}

const MAX_EXACT_F32_INT: f32 = 16_777_216.0;

fn parse_exact_f32_usize(label: &str, value: f32) -> Result<usize> {
    ensure!(
        value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value <= MAX_EXACT_F32_INT,
        "invalid integer {label}: {value}"
    );
    Ok(value as usize)
}

fn parse_f32_token(label: &str, value: f32, vocab_size: usize) -> Result<u32> {
    let id = parse_exact_f32_usize(label, value)?;
    ensure!(
        id < vocab_size,
        "{label} token {id} outside vocab {vocab_size}"
    );
    u32::try_from(id).map_err(|_| anyhow::anyhow!("{label} token {id} exceeds u32"))
}

type PeakError = (usize, f32, f32);

fn errors_and_peak(cell: &str, a: &[f32], b: &[f32]) -> Result<(f64, f64, f64, PeakError)> {
    ensure!(
        !a.is_empty() && a.len() == b.len(),
        "Runner FAIL {cell}: shape mismatch ({} vs {})",
        a.len(),
        b.len()
    );
    let mut sum_abs = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut square = 0.0f64;
    let mut norm = 0.0f64;
    let mut peak = (0usize, a[0], b[0]);
    for (index, (&av, &bv)) in a.iter().zip(b).enumerate() {
        ensure!(
            av.is_finite() && bv.is_finite(),
            "Runner FAIL {cell}: non-finite value at [{index}] ({av}, {bv})"
        );
        let af = f64::from(av);
        let bf = f64::from(bv);
        let diff = (af - bf).abs();
        sum_abs += diff;
        square += diff * diff;
        norm += bf * bf;
        if index == 0 || diff > max_abs {
            max_abs = diff;
            peak = (index, av, bv);
        }
    }
    ensure!(
        sum_abs.is_finite() && square.is_finite() && norm.is_finite(),
        "Runner FAIL {cell}: error accumulator overflow"
    );
    let mean = sum_abs / a.len() as f64;
    let rel = if norm == 0.0 {
        if square == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        square.sqrt() / norm.sqrt()
    };
    Ok((mean, max_abs, rel, peak))
}

fn inject_reference(m: &mut Model, path: &Path, rules: &crate::dspark::Rules) -> Result<usize> {
    let draft = m.draft_config()?;
    let capture_width = draft.capture_width();
    let num_layers = draft.num_hidden_layers;
    let kv_dim = draft.kv_dim();
    let data = Trace::read(path)?;
    let hidden = data.values("inject_hidden")?;
    let positions = data.values("inject_positions")?;
    let hidden_shape = data.shape("inject_hidden")?;
    ensure!(
        !hidden_shape.is_empty(),
        "invalid injection hidden tensor rank"
    );
    let rows = hidden_shape[0];
    let commit_values = data.values("inject_commit_lens")?;
    ensure!(
        commit_values.len() == 1,
        "invalid injection commit length count"
    );
    let commit = parse_exact_f32_usize("inject_commit_lens", commit_values[0])?;
    ensure!(
        positions.len() == rows && commit > 0 && commit <= rows,
        "invalid injection positions/commit length"
    );
    let start = parse_exact_f32_usize("inject_positions[0]", positions[0])?;
    let end_pos = start
        .checked_add(rows)
        .ok_or_else(|| anyhow::anyhow!("injection position range overflow"))?;
    ensure!(
        end_pos <= MAX_EXACT_F32_INT as usize,
        "injection positions exceed exact f32 integer range"
    );
    ensure!(
        positions
            .iter()
            .enumerate()
            .all(|(i, &v)| v.is_finite() && v == (start + i) as f32),
        "replay requires contiguous integer injection positions"
    );
    let trailing_width = hidden_shape[1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| anyhow::anyhow!("injection hidden width overflow"))?;
    let total_hidden_elems = rows
        .checked_mul(capture_width)
        .ok_or_else(|| anyhow::anyhow!("injection hidden total extent overflow"))?;
    ensure!(
        trailing_width == capture_width && hidden.len() == total_hidden_elems,
        "reference inject_hidden shape {:?} ({} values) does not match [{rows}, {capture_width}]",
        hidden_shape,
        hidden.len()
    );
    let hidden_elems = commit
        .checked_mul(capture_width)
        .ok_or_else(|| anyhow::anyhow!("injection hidden slice extent overflow"))?;
    let kv_elems = commit
        .checked_mul(kv_dim)
        .ok_or_else(|| anyhow::anyhow!("injection KV slice extent overflow"))?;
    m.inject_hidden(&hidden[..hidden_elems], start, commit)?;
    let mut actual = Trace::default();
    m.draft_kv(&mut actual, start, commit)?;
    for layer in 0..num_layers {
        for kind in ["k", "v"] {
            let name = format!("kv_{kind}_{layer}");
            let expected = data.values(&name)?;
            let kv_shape = data.shape(&name)?;
            ensure!(
                !kv_shape.is_empty() && (kv_shape[0] == rows || kv_shape[0] == commit),
                "reference {name} shape {:?} row extent does not match {rows} or {commit}",
                kv_shape
            );
            let kv_trailing = kv_shape[1..]
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| anyhow::anyhow!("reference {name} shape overflow"))?;
            ensure!(
                kv_trailing == kv_dim && kv_shape[0].checked_mul(kv_dim) == Some(expected.len()),
                "reference {name} shape {:?} ({} values) does not match [{}, {kv_dim}]",
                kv_shape,
                expected.len(),
                kv_shape[0]
            );
            let (mean, max, rel, _) = errors_and_peak(
                &format!("spec.kv.{name}"),
                &actual.values(&name)?,
                &expected[..kv_elems],
            )?;
            let pass = rel <= rules.kv_rel;
            println!(
                "{}",
                serde_json::json!({"replay_inject":path,"tensor":name,"mean_abs":mean,"max_abs":max,"rel_rmse":rel.is_finite().then_some(rel),"rel_limit":rules.kv_rel,"gate":"hard","pass":pass})
            );
            ensure!(
                pass,
                "DSpark injection {} {name} rel_rmse {rel} exceeds {}",
                path.display(),
                rules.kv_rel
            );
        }
    }
    Ok(start + commit)
}

pub fn replay(
    target: &Path,
    draft: &Path,
    options: &Options,
    plan: &Path,
    thresholds: &Path,
) -> Result<()> {
    let replay: Replay = serde_json::from_slice(&std::fs::read(plan)?)?;
    let rules = crate::dspark::Rules::read(thresholds)?;
    println!(
        "{}",
        serde_json::json!({"dspark_rules":rules,"source":thresholds})
    );
    let mut model = Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        options.backend.with_draft(draft),
    )?;
    let block_size = model.draft_config()?.block_size;
    let vocab_size = model.config.vocab_size;
    let expected_scores = block_size
        .checked_mul(vocab_size)
        .ok_or_else(|| anyhow::anyhow!("draft replay score extent overflow"))?;
    let mut position = inject_reference(&mut model, &replay.initial, &rules)?;
    let mut near = 0;
    let mut exact = 0;
    let mut pass = true;
    for (index, round) in replay.rounds.iter().enumerate() {
        let expected = Trace::read(&round.draft)?;
        let block = expected.values("draft_block_ids")?;
        let proposals = expected.values("proposals")?;
        let scores = expected.values("s")?;
        ensure!(
            block.len() == block_size
                && proposals.len() == block_size
                && scores.len() == expected_scores,
            "invalid draft replay block"
        );
        let seed_token = parse_f32_token("draft_block_ids[0]", block[0], vocab_size)?;
        let reference_tokens = proposals
            .iter()
            .enumerate()
            .map(|(row, &v)| parse_f32_token(&format!("proposals[{row}]"), v, vocab_size))
            .collect::<Result<Vec<u32>>>()?;
        let mut actual = Trace::default();
        let got = model.draft_proposals(
            seed_token,
            position,
            &mut actual,
            "draft",
            Some(&reference_tokens),
        )?;
        ensure!(
            got.len() == block_size,
            "draft proposals returned {} tokens, expected {block_size}",
            got.len()
        );
        for (name, reference) in [("H", "draft_hidden"), ("B", "B"), ("s", "s")] {
            let actual_values = actual.values(&format!("draft.{name}"))?;
            let owned_expected;
            let expected_values: &[f32] = if reference == "s" {
                &scores
            } else {
                owned_expected = expected.values(reference)?;
                &owned_expected
            };
            let (mean, max, rel, (peak_idx, peak_actual, peak_ref)) = errors_and_peak(
                &format!("spec.draft.{name}.r{index}"),
                &actual_values,
                expected_values,
            )?;
            let peak =
                serde_json::json!({"index":peak_idx,"actual":peak_actual,"reference":peak_ref});
            println!(
                "{}",
                serde_json::json!({"replay_peak":name,"round":index,"value":peak})
            );
            let gate = match name {
                "H" => mean <= rules.h_mean && rel <= rules.h_rel,
                "B" => mean <= rules.b_mean,
                "s" => mean <= rules.s_mean,
                _ => unreachable!(),
            };
            pass &= gate;
            println!(
                "{}",
                serde_json::json!({"replay_round":index,"tensor":name,"mean_abs":mean,"max_abs":max,"rel_rmse":rel.is_finite().then_some(rel),"pass":gate,"gate":"formal §13; max_abs diagnostic"})
            );
        }
        for (row, &expected_token) in reference_tokens.iter().enumerate() {
            let s = &scores[row * vocab_size..(row + 1) * vocab_size];
            let (_, margin) = crate::verify::top_two(&format!("spec.replay.r{index}.row{row}"), s)?;
            let matched = got[row] == expected_token;
            let tie = !matched && margin < rules.margin;
            if matched {
                exact += 1;
            }
            if tie {
                near += 1;
            }
            pass &= matched || tie;
            println!(
                "{}",
                serde_json::json!({"replay_round":index,"proposal_row":row,"actual":got[row],"expected":expected_token,"margin":margin,"near_tie":tie,"pass":matched||tie})
            );
        }
        position = inject_reference(&mut model, &round.inject, &rules)?;
    }
    println!(
        "{}",
        serde_json::json!({"replay_summary":{"rounds":replay.rounds.len(),"exact_proposals":exact,"near_tie_exceptions":near,"pass":pass,"path":"SGLang prefix+injected-hidden+Markov predecessor teacher forcing"}})
    );
    ensure!(pass, "SGLang draft replay failed");
    Ok(())
}
