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
#[path = "sampling_tests.rs"]
mod tests;
