use super::*;

fn small(rows: usize) -> MoeDims {
    MoeDims::new(rows, 16, 4, 128, 64)
}

#[test]
fn fixture_pins_exact_and_near_ties_inside_top_k() {
    let fx = fixture(small(2), 0);
    let exact = route_row(&fx, fx.exact_tie_row);
    let (a, b) = fx.exact_tie_experts;
    assert_eq!(exact.probs[a].to_bits(), exact.probs[b].to_bits());
    let pa = exact.ids.iter().position(|&id| id as usize == a).unwrap();
    let pb = exact.ids.iter().position(|&id| id as usize == b).unwrap();
    assert!(pa < pb, "exact tie must order by lower expert id");
    let near = route_row(&fx, fx.near_tie_row);
    let (c, d) = fx.near_tie_experts;
    assert_eq!(
        (near.probs[c] - near.probs[d]).abs().to_bits(),
        fx.near_tie_margin.to_bits()
    );
    assert!(near.margin > 0.0, "top-k cut must stay unambiguous");
}

#[test]
fn choice_subset_drops_only_named_contributions() {
    let fx = fixture(small(2), 5);
    let full = moe_row(&fx, 1);
    let routed = route_row(&fx, 1);
    let drop = routed
        .ids
        .iter()
        .enumerate()
        .max_by_key(|&(_c, &id)| id)
        .unwrap()
        .0;
    let keep: Vec<usize> = (0..fx.dims.top_k).filter(|&c| c != drop).collect();
    let sub = moe_row_choices(&fx, 1, &keep);
    let (maxdiff, _) = crate::verify::max_abs_rmse("moe.reference.drop", &full, &sub).unwrap();
    assert!(maxdiff > 0.0, "dropping a contribution must change the row");
}

#[test]
fn finite_end_bin_and_malformed_floors() -> Result<()> {
    let gap = bf16::from_bits(0x7f7f).to_f32() - bf16::from_bits(0x7f7e).to_f32();
    for word in [0x7f7e, 0x7f7f, 0xff7f] {
        assert_eq!(bf16_ulp(bf16::from_bits(word).to_f32())?, gap);
    }
    assert!(bf16_ulp(f32::NAN).is_err());
    assert!(
        CombineNoise {
            ascending_vs_descending: f32::NAN,
            ascending_vs_fp32: 0.0,
            max_abs: 1.0
        }
        .tolerance()
        .is_err()
    );
    for table in [
        serde_json::json!({"max_abs":0}),
        serde_json::json!({"max_abs":-1,"relative_l2":0}),
    ] {
        assert!(score_bounds(&table).is_err());
    }
    Ok(())
}

#[test]
fn combine_order_noise_is_pinned() {
    let fx = fixture(MoeDims::minicpm47(8), 0);
    let noise = combine_noise(&fx, &[0, 1]).unwrap();
    assert_eq!(
        noise.ascending_vs_descending.to_bits(),
        0.001953125f32.to_bits()
    );
    assert_eq!(noise.ascending_vs_fp32.to_bits(), 0.0009765625f32.to_bits());
}

#[derive(serde::Deserialize)]
struct TopKFixture {
    scores: Vec<f32>,
    k: usize,
    ids: Vec<i32>,
}
#[derive(serde::Deserialize)]
struct RouterFixture {
    mode: String,
    logits: Vec<f32>,
    bias: Vec<f32>,
    top_k: usize,
    scale: f32,
    ids: Vec<i32>,
    weights: Vec<f32>,
}
#[derive(serde::Deserialize)]
struct SharedFixture {
    topk: TopKFixture,
    routers: Vec<RouterFixture>,
}

fn shared_fixture() -> SharedFixture {
    serde_json::from_str(include_str!("../../../../tests/data/shared-ops.json")).unwrap()
}

#[test]
fn bounded_topk_matches_model_definition_order() -> Result<()> {
    let fixture = shared_fixture().topk;
    let mut selected = BoundedTopK::new(fixture.k)?;
    for (id, score) in fixture.scores.iter().copied().enumerate() {
        selected.push(ScoredId {
            id: i32::try_from(id)?,
            score,
        })?;
    }
    let selected = selected.finish();
    let ids: Vec<_> = selected.iter().map(|item| item.id).collect();
    assert_eq!(ids, fixture.ids);
    for pair in selected.windows(2) {
        let [a, b] = pair else { unreachable!() };
        assert!(
            a.score > b.score || (a.score == b.score && a.id < b.id),
            "selection order is not score-descending/id-ascending: {a:?} {b:?}"
        );
    }
    let mut tied = BoundedTopK::new(2)?;
    for id in [2, 1, 0] {
        tied.push(ScoredId { id, score: 1.0 })?;
    }
    let ids: Vec<_> = tied.finish().into_iter().map(|item| item.id).collect();
    assert_eq!(ids, [0, 1]);
    Ok(())
}

#[test]
fn noaux_tc_modes_match_model_definition_weights() -> Result<()> {
    for fixture in shared_fixture().routers {
        let mode = match fixture.mode.as_str() {
            "sigmoid" => crate::model_spec::RouterScore::Sigmoid,
            "sqrtsoftplus" => crate::model_spec::RouterScore::SqrtSoftplus,
            other => anyhow::bail!("unknown score mode {other}"),
        };
        let (ids, weights) = noaux_tc_route(
            &fixture.logits,
            &fixture.bias,
            fixture.top_k,
            mode,
            fixture.scale,
        )?;
        assert_eq!(ids, fixture.ids, "{}", fixture.mode);
        for (index, (&actual, &expected)) in weights.iter().zip(&fixture.weights).enumerate() {
            let tolerance = 2e-6 * expected.abs().max(1.0);
            ensure!(
                (actual - expected).abs() <= tolerance,
                "{} weight {index}: actual={actual} expected={expected} tolerance={tolerance}",
                fixture.mode
            );
        }
        ensure!(
            weights.iter().all(|weight| weight.is_finite()),
            "nonfinite route weight"
        );
        let sum: f32 = weights.iter().sum();
        ensure!(
            (sum - fixture.scale).abs() < 1e-4,
            "{} normalized scale {sum} differs from {}",
            fixture.mode,
            fixture.scale
        );
    }
    let (ids, weights) = noaux_tc_route(
        &[0.1, -0.2],
        &[0.0, 0.0],
        2,
        crate::model_spec::RouterScore::Sigmoid,
        1.0,
    )?;
    assert_eq!(ids.len(), 2);
    assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    Ok(())
}
