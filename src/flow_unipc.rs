//! Multistep UniPC (UniPC, Zhao et al. 2023: data prediction, B(h) = e^h - 1 "bh2") on a
//! flow-matching schedule, `lower_order_final`, in F32 as the publisher's scheduler computes it
//! (MAGI-2-preview inference/pipeline/sampler.py `FlowUniPCMultistepScheduler`, model definition).
//! Sigma `s` gives `alpha = 1 - s`, `lambda = ln(alpha) - ln(s)`; a model output `v` gives the data
//! prediction `x - s * v`.
use anyhow::{Result, ensure};

/// Training timesteps of the flow schedule.
const TRAIN_STEPS: usize = 1000;

pub struct FlowUniPc {
    sigmas: Vec<f32>,
    timesteps: Vec<i64>,
    order: usize,
    /// Data predictions of the last `order` steps, oldest first.
    outputs: Vec<Option<Vec<f32>>>,
    lower_order_nums: usize,
    this_order: usize,
    last_sample: Option<Vec<f32>>,
    step_index: Option<usize>,
}

/// `ln(1 - s) - ln(s)` in F32.
fn lambda(sigma: f32) -> f32 {
    (1.0 - sigma).ln() - sigma.ln()
}

/// `[1, ..., 1]` row and `[rk, ..., 1]` row of the order-`k` system and its right-hand side
/// `b_i = h phi_i(h) i! / B(h)` with `phi` from `hh = -h`.
fn coefficients(h: f32, rks: &[f32], order: usize) -> (Vec<Vec<f32>>, Vec<f32>, f32, f32) {
    let hh = -h;
    let h_phi_1 = hh.exp_m1();
    let mut h_phi_k = h_phi_1 / hh - 1.0;
    let mut factorial = 1.0f32;
    let b_h = hh.exp_m1();
    let (mut r, mut b) = (Vec::with_capacity(order), Vec::with_capacity(order));
    for i in 1..=order {
        r.push(rks.iter().map(|&rk| rk.powi(i as i32 - 1)).collect());
        b.push(h_phi_k * factorial / b_h);
        factorial *= (i + 1) as f32;
        h_phi_k = h_phi_k / hh - 1.0 / factorial;
    }
    (r, b, h_phi_1, b_h)
}

/// `a x = b` for 2x2 `a` by LU with partial pivoting in F32 (LAPACK `sgesv`: the multiplier
/// scaled by the pivot reciprocal).
fn solve2(a: &[Vec<f32>], b: &[f32]) -> [f32; 2] {
    let (p, q) = if a[1][0].abs() > a[0][0].abs() {
        (1, 0)
    } else {
        (0, 1)
    };
    let l = a[q][0] * (1.0 / a[p][0]);
    let u11 = a[q][1] - l * a[p][1];
    let y1 = b[q] - l * b[p];
    let x1 = y1 / u11;
    let x0 = (b[p] - a[p][1] * x1) / a[p][0];
    [x0, x1]
}

impl FlowUniPc {
    /// `steps` sigmas linearly spaced in F64 from the schedule's first sigma (F32 `0.999`) towards
    /// 0, shifted by `s' = shift s / (1 + (shift - 1) s)`, stored F32 with a final 0; timesteps
    /// `s' * 1000` truncated. `order` is 1 or 2.
    pub fn new(steps: usize, shift: f64, order: usize) -> Result<Self> {
        ensure!(
            steps > 1 && (1..=2).contains(&order) && shift > 0.0,
            "UniPC {steps} steps, order {order}, shift {shift}"
        );
        let sigma_max = f64::from((1.0 - 1.0 / TRAIN_STEPS as f64) as f32);
        let step = -sigma_max / steps as f64;
        let shifted: Vec<f64> = (0..steps)
            .map(|i| {
                let s = i as f64 * step + sigma_max;
                shift * s / (1.0 + (shift - 1.0) * s)
            })
            .collect();
        let timesteps = shifted
            .iter()
            .map(|&s| (s * TRAIN_STEPS as f64) as i64)
            .collect();
        let mut sigmas: Vec<f32> = shifted.iter().map(|&s| s as f32).collect();
        sigmas.push(0.0);
        Ok(Self {
            sigmas,
            timesteps,
            order,
            outputs: vec![None; order],
            lower_order_nums: 0,
            this_order: 0,
            last_sample: None,
            step_index: None,
        })
    }

    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    pub fn timesteps(&self) -> &[i64] {
        &self.timesteps
    }

    /// One step from `sample` with model output `output` at `timestep`: the corrector on the
    /// previous step's prediction (from the second step on), then the predictor.
    pub fn step(&mut self, output: &[f32], timestep: i64, sample: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            output.len() == sample.len(),
            "UniPC output {} for sample {}",
            output.len(),
            sample.len()
        );
        let index = match self.step_index {
            Some(index) => index,
            None => {
                let hits: Vec<usize> = (0..self.timesteps.len())
                    .filter(|&i| self.timesteps[i] == timestep)
                    .collect();
                *hits
                    .get(usize::from(hits.len() > 1))
                    .ok_or_else(|| anyhow::anyhow!("timestep {timestep} not in the schedule"))?
            }
        };
        ensure!(
            index < self.timesteps.len(),
            "UniPC stepped past {} steps",
            self.timesteps.len()
        );
        self.step_index = Some(index);
        let sigma = self.sigmas[index];
        let converted: Vec<f32> = sample
            .iter()
            .zip(output)
            .map(|(&x, &v)| x - sigma * v)
            .collect();
        let sample = match self.last_sample.take() {
            Some(last) if index > 0 => self.correct(&converted, &last, index)?,
            _ => sample.to_vec(),
        };
        self.outputs.rotate_left(1);
        *self
            .outputs
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("UniPC order 0"))? = Some(converted);
        let this_order = self.order.min(self.timesteps.len() - index);
        self.this_order = this_order.min(self.lower_order_nums + 1);
        let next = self.predict(&sample, index)?;
        self.last_sample = Some(sample);
        if self.lower_order_nums < self.order {
            self.lower_order_nums += 1;
        }
        self.step_index = Some(index + 1);
        Ok(next)
    }

    fn output(&self, back: usize) -> Result<&[f32]> {
        self.outputs[self.outputs.len() - 1 - back]
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("UniPC history lacks step -{back}"))
    }

    /// The predictor `x_{index+1}` from `x` at `index` with the newest data prediction `m0`.
    fn predict(&self, x: &[f32], index: usize) -> Result<Vec<f32>> {
        let (sigma_t, sigma_s0) = (self.sigmas[index + 1], self.sigmas[index]);
        let alpha_t = 1.0 - sigma_t;
        let lambda_s0 = lambda(sigma_s0);
        let h = lambda(sigma_t) - lambda_s0;
        let m0 = self.output(0)?;
        let mut rks = Vec::new();
        let mut d1 = None;
        if self.this_order == 2 {
            let rk = (lambda(self.sigmas[index - 1]) - lambda_s0) / h;
            rks.push(rk);
            let m1 = self.output(1)?;
            d1 = Some(
                m1.iter()
                    .zip(m0)
                    .map(|(&a, &b)| (a - b) / rk)
                    .collect::<Vec<f32>>(),
            );
        }
        rks.push(1.0);
        let (_, _, h_phi_1, b_h) = coefficients(h, &rks, self.this_order);
        let (ratio, scale, residual) = (sigma_t / sigma_s0, alpha_t * h_phi_1, alpha_t * b_h);
        Ok(x.iter()
            .zip(m0)
            .enumerate()
            .map(|(i, (&x, &m))| {
                let base = ratio * x - scale * m;
                match &d1 {
                    Some(d) => base - residual * (0.5 * d[i]),
                    None => base,
                }
            })
            .collect())
    }

    /// The corrected sample at `index` from `last` (the sample at `index - 1`), the newest stored
    /// prediction `m0` and this step's prediction `model_t`.
    fn correct(&self, model_t: &[f32], last: &[f32], index: usize) -> Result<Vec<f32>> {
        let (sigma_t, sigma_s0) = (self.sigmas[index], self.sigmas[index - 1]);
        let alpha_t = 1.0 - sigma_t;
        let lambda_s0 = lambda(sigma_s0);
        let h = lambda(sigma_t) - lambda_s0;
        let m0 = self.output(0)?;
        let order = self.this_order;
        let mut rks = Vec::new();
        let mut d1 = None;
        if order == 2 {
            let rk = (lambda(self.sigmas[index - 2]) - lambda_s0) / h;
            rks.push(rk);
            let m1 = self.output(1)?;
            d1 = Some(
                m1.iter()
                    .zip(m0)
                    .map(|(&a, &b)| (a - b) / rk)
                    .collect::<Vec<f32>>(),
            );
        }
        rks.push(1.0);
        let (r, b, h_phi_1, b_h) = coefficients(h, &rks, order);
        let rhos = if order == 1 {
            [0.0, 0.5]
        } else {
            solve2(&r, &b)
        };
        let (ratio, scale, residual) = (sigma_t / sigma_s0, alpha_t * h_phi_1, alpha_t * b_h);
        Ok(last
            .iter()
            .zip(m0)
            .zip(model_t)
            .enumerate()
            .map(|(i, ((&x, &m), &mt))| {
                let base = ratio * x - scale * m;
                let d1_t = mt - m;
                let correction = match &d1 {
                    Some(d) => rhos[0] * d[i] + rhos[1] * d1_t,
                    None => rhos[1] * d1_t,
                };
                base - residual * correction
            })
            .collect())
    }
}

/// Classifier-free guidance `uncond + scale * (cond - uncond)` in F32.
pub fn guide(cond: &[f32], uncond: &[f32], scale: f32) -> Result<Vec<f32>> {
    ensure!(
        cond.len() == uncond.len(),
        "guidance over {} and {} values",
        cond.len(),
        uncond.len()
    );
    Ok(cond
        .iter()
        .zip(uncond)
        .map(|(&c, &u)| u + scale * (c - u))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::FlowUniPc;
    use anyhow::{Context, Result, ensure};
    use safetensors::SafeTensors;

    /// Max over steps of the sample `rel_l2`: 2 × the publisher scheduler's F32-vs-F64 floor
    /// (2.1171e-6, order 2, 100 steps, shift 7, 4096 values, seed 7).
    const UNIPC_LIMIT: f64 = 4.234e-6;

    fn floats(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
        Ok(tensors
            .tensor(name)?
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// The largest per-step `rel_l2` of `order` steps over the fixture's velocities from its `x0`
    /// against the fixture's samples.
    fn worst(tensors: &SafeTensors<'_>, order: usize) -> Result<f64> {
        let x0 = floats(tensors, "x0")?;
        let velocities = floats(tensors, "velocities")?;
        let reference = floats(tensors, "samples")?;
        let mut unipc = FlowUniPc::new(100, 7.0, order)?;
        let sigmas = floats(tensors, "sigmas")?;
        ensure!(
            unipc.sigmas() == sigmas.as_slice(),
            "UniPC sigmas differ from the publisher's"
        );
        let timesteps: Vec<i64> = tensors
            .tensor("timesteps")?
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect();
        ensure!(
            unipc.timesteps() == timesteps.as_slice(),
            "UniPC timesteps differ from the publisher's"
        );
        let n = x0.len();
        let mut sample = x0;
        let mut worst = 0.0f64;
        for (k, &t) in timesteps.iter().enumerate() {
            sample = unipc.step(&velocities[k * n..(k + 1) * n], t, &sample)?;
            let r = &reference[k * n..(k + 1) * n];
            let (diff, norm) = sample.iter().zip(r).fold((0.0, 0.0), |(d, m), (&c, &r)| {
                let e = f64::from(c) - f64::from(r);
                (d + e * e, m + f64::from(r) * f64::from(r))
            });
            worst = worst.max((diff / norm).sqrt());
        }
        Ok(worst)
    }

    /// Order-2 UniPC over the publisher's fixed model outputs stays within the limit of the
    /// publisher's F32 samples at every step. Control: order 1 exceeds it.
    #[test]
    #[ignore = "fixture; FF_MAGI2_UNIPC (the publisher scheduler's order2-f32.safetensors)"]
    fn order2_matches_the_publisher_scheduler() -> Result<()> {
        let path = std::env::var_os("FF_MAGI2_UNIPC").context("FF_MAGI2_UNIPC missing")?;
        let bytes = std::fs::read(&path)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let candidate = worst(&tensors, 2)?;
        let control = worst(&tensors, 1)?;
        let pass = candidate <= UNIPC_LIMIT && control > UNIPC_LIMIT;
        println!(
            "MAGI2_UNIPC rel_l2={candidate:.4e} limit={UNIPC_LIMIT:.4e} control_order1={control:.4e} {}",
            if pass { "PASS" } else { "FAIL" }
        );
        ensure!(
            pass,
            "UniPC exceeds its limit or the order-1 control stays within it"
        );
        Ok(())
    }
}
