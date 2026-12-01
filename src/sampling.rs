use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

impl Sampling {
    pub fn new(
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
    ) -> Result<Self> {
        ensure!(
            temperature.is_finite() && temperature > 0.0,
            "invalid sampling temperature {temperature}"
        );
        ensure!(top_k > 0, "sampling top-k is zero");
        ensure!(
            top_p.is_finite() && (0.0..=1.0).contains(&top_p) && top_p > 0.0,
            "invalid sampling top-p {top_p}"
        );
        ensure!(
            repetition_penalty.is_finite() && repetition_penalty > 0.0,
            "invalid repetition penalty {repetition_penalty}"
        );
        Ok(Self {
            temperature,
            top_k,
            top_p,
            repetition_penalty,
        })
    }

    pub fn probabilities(
        self,
        logits: &[f32],
        generated: &[u32],
        reserved: (u32, u32),
        allow: Option<u32>,
    ) -> Result<Vec<f32>> {
        ensure!(
            !logits.is_empty() && logits.len() <= 4096,
            "sampling vocabulary"
        );
        let apply_penalty = self.repetition_penalty != 1.0 && !generated.is_empty();
        let mut seen = [0u64; 64];
        for &id in generated {
            let idx = id as usize;
            ensure!(idx < logits.len(), "sampling history id {id}");
            if apply_penalty {
                seen[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        let penalty = f64::from(self.repetition_penalty);
        let mut ranked = Vec::with_capacity(logits.len());
        for (id, &logit) in logits.iter().enumerate() {
            let id_u32 = u32::try_from(id)?;
            let masked = id_u32 >= reserved.0 && id_u32 <= reserved.1 && allow != Some(id_u32);
            if masked {
                continue;
            }
            ensure!(logit.is_finite(), "non-finite sampling logit at {id_u32}");
            let value = f64::from(logit);
            let penalized = if apply_penalty && (seen[id >> 6] & (1u64 << (id & 63))) != 0 {
                if value < 0.0 {
                    value * penalty
                } else {
                    value / penalty
                }
            } else {
                value
            };
            ranked.push((id_u32, penalized));
        }
        ensure!(!ranked.is_empty(), "sampling vocabulary is fully masked");
        let cmp = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let k = self.top_k.min(ranked.len());
        if k < ranked.len() {
            let (_, nth, rest) = ranked.select_nth_unstable_by(k - 1, cmp);
            let cutoff = nth.1;
            let mut keep_len = k;
            for i in 0..rest.len() {
                if rest[i].1 >= cutoff {
                    rest.swap(keep_len - k, i);
                    keep_len += 1;
                }
            }
            ranked.truncate(keep_len);
        }
        ranked.sort_unstable_by(cmp);
        let max = ranked[0].1;
        let temperature = f64::from(self.temperature);
        let mut weights: Vec<(u32, f64)> = ranked
            .into_iter()
            .map(|(id, logit)| (id, ((logit - max) / temperature).exp()))
            .collect();
        let total: f64 = weights.iter().map(|item| item.1).sum();
        ensure!(total.is_finite() && total > 0.0, "sampling normalization");
        let retained = if self.top_p < 1.0 {
            let threshold = f64::from(self.top_p) * total;
            let mut cumulative = 0.0;
            let mut keep = 0usize;
            for &(_, weight) in &weights {
                cumulative += weight;
                keep += 1;
                if cumulative > threshold {
                    break;
                }
            }
            weights.truncate(keep);
            cumulative
        } else {
            total
        };
        ensure!(
            retained.is_finite() && retained > 0.0,
            "sampling top-p mass"
        );
        let mut probabilities = vec![0.0f32; logits.len()];
        for (id, weight) in weights {
            probabilities[id as usize] = (weight / retained) as f32;
        }
        Ok(probabilities)
    }
}

#[inline]
pub fn philox_words(seed: u64, stream: u64, counter: u64) -> [u32; 4] {
    let mut key = [seed as u32, (seed >> 32) as u32];
    let mut state = [
        stream as u32,
        (stream >> 32) as u32,
        counter as u32,
        (counter >> 32) as u32,
    ];
    for round in 0..10 {
        if round > 0 {
            key[0] = key[0].wrapping_add(0x9E37_79B9);
            key[1] = key[1].wrapping_add(0xBB67_AE85);
        }
        let mul = |a: u32, b: u32| {
            let product = u64::from(a) * u64::from(b);
            ((product >> 32) as u32, product as u32)
        };
        let (hi0, lo0) = mul(0xD251_1F53, state[0]);
        let (hi1, lo1) = mul(0xCD9E_8D57, state[2]);
        state = [hi1 ^ state[1] ^ key[0], lo1, hi0 ^ state[3] ^ key[1], lo0];
    }
    state
}

#[cfg(test)]
mod tests {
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
        let probs = extreme.probabilities(&[1e30, 1e30 - 1.0, -1e30, 0.0], &[], (99, 99), None)?;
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
}
