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
