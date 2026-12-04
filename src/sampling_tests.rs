use super::*;

#[test]
fn distribution_masks_scales_and_seeds_are_deterministic() -> Result<()> {
    let sampling = Sampling::new(2.0, 3, 0.8, 1.0)?;
    let logits = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let probabilities = sampling.probabilities(&logits, &[], (6, 6), None)?;
    assert!(probabilities[6] == 0.0 && probabilities[4] == 0.0);
    assert!(probabilities[7] > 0.0 && probabilities[5] > 0.0);
    assert!(probabilities[..5].iter().all(|value| *value == 0.0));
    let sum: f32 = probabilities.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
    let ratio = probabilities[7] / probabilities[5];
    assert!((ratio - std::f32::consts::E).abs() < 1e-5, "{ratio}");
    assert_eq!(
        probabilities,
        sampling.probabilities(&logits, &[], (6, 6), None)?
    );
    let a = philox_words(7, 1, 3);
    assert_eq!(a, philox_words(7, 1, 3));
    assert_ne!(a, philox_words(8, 1, 3));
    assert_ne!(a, philox_words(7, 0, 3));
    assert!(Sampling::new(0.0, 50, 1.0, 1.0).is_err());
    assert!(Sampling::new(0.9, 0, 1.0, 1.0).is_err());
    assert!(Sampling::new(0.9, 50, 0.0, 1.0).is_err());
    assert!(Sampling::new(0.9, 50, 1.0, 0.0).is_err());
    Ok(())
}

#[test]
fn breeze_repetition_penalty_matches_publisher_fixture() -> Result<()> {
    use anyhow::Context;

    let doc: serde_json::Value =
        serde_json::from_str(include_str!("../tests/fixtures/breeze_sampling.json"))?;
    let probability_limit = doc["probability_max_abs"]
        .as_f64()
        .context("probability bar")?;
    let mutant_limit = doc["mutant_min_abs"].as_f64().context("mutant bar")?;
    for case in doc["cases"].as_array().context("sampler cases")? {
        let name = case["name"].as_str().context("case name")?;
        let logits = case["logits"]
            .as_array()
            .context("logits")?
            .iter()
            .map(|value| value.as_f64().context("logit").map(|v| v as f32))
            .collect::<Result<Vec<_>>>()?;
        let history = case["history"]
            .as_array()
            .context("history")?
            .iter()
            .map(|value| u32::try_from(value.as_u64().context("history id")?).context("id"))
            .collect::<Result<Vec<_>>>()?;
        let expected = case["probabilities"]
            .as_array()
            .context("probabilities")?
            .iter()
            .map(|value| value.as_f64().context("probability").map(|v| v as f32))
            .collect::<Result<Vec<_>>>()?;
        let penalty = if name == "depth_repeats" { 1.0 } else { 1.1 };
        let top_k = case["top_k"].as_u64().unwrap_or(6) as usize;
        let top_p = case["top_p"].as_f64().unwrap_or(0.9) as f32;
        let sampling = Sampling::new(0.9, top_k, top_p, penalty)?;
        let actual = sampling.probabilities(&logits, &history, (14, 14), Some(15))?;
        let maximum = actual
            .iter()
            .zip(&expected)
            .map(|(got, want)| (got - want).abs())
            .fold(0.0f32, f32::max);
        ensure!(
            f64::from(maximum) <= probability_limit,
            "{name} probability max={maximum} bar={probability_limit}"
        );
        let uniform = case["uniform"].as_f64().context("uniform")?;
        let mut cumulative = 0.0f64;
        let picked = actual
            .iter()
            .position(|value| {
                cumulative += f64::from(*value);
                cumulative >= uniform
            })
            .context("sampled token")?;
        ensure!(
            picked == case["picked"].as_u64().context("picked")? as usize,
            "{name} picked={picked}"
        );
        if name == "backbone_repeats" {
            let mutant = Sampling::new(0.9, 6, 0.9, 1.0)?.probabilities(
                &logits,
                &history,
                (14, 14),
                Some(15),
            )?;
            let detected = mutant
                .iter()
                .zip(&expected)
                .map(|(got, want)| (got - want).abs())
                .fold(0.0f32, f32::max);
            ensure!(
                f64::from(detected) > mutant_limit,
                "omit-penalty mutant max={detected} bar={mutant_limit}"
            );
        }
        if name == "backbone_kth_tie" {
            let mut exact_k = actual.clone();
            exact_k[2] = 0.0;
            let retained: f32 = exact_k.iter().sum();
            for value in &mut exact_k {
                *value /= retained;
            }
            let detected = exact_k
                .iter()
                .zip(&expected)
                .map(|(got, want)| (got - want).abs())
                .fold(0.0f32, f32::max);
            ensure!(
                f64::from(detected) > mutant_limit,
                "exact-k mutant max={detected} bar={mutant_limit}"
            );
        }
    }
    Ok(())
}

#[test]
fn sampling_guards_extreme_temperature_and_top_p_one_ulp_drift() -> Result<()> {
    let extreme = Sampling::new(1e-20, 4, 1.0, 1.0)?;
    let probs = extreme.probabilities(&[1e30, 1e29, -1e30, 0.0], &[], (99, 99), None)?;
    assert_eq!(probs[0], 1.0);
    assert!(probs.iter().all(|v| v.is_finite()));

    // Uniform 257-way distribution: naive cumulative += w / total exceeds 1.0 via rounding.
    let logits = vec![0.0f32; 257];
    let uniform =
        Sampling::new(1.0, 257, 1.0, 1.0)?.probabilities(&logits, &[], (9999, 9999), None)?;
    assert!(uniform.iter().all(|&p| p > 0.0));
    let sum: f64 = uniform.iter().map(|&p| f64::from(p)).sum();
    assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
    Ok(())
}
