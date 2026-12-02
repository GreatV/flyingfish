use crate::{model::Model, trace::Trace};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

const STEPS: usize = 64;

mod scalar_sealed {
    pub trait Sealed {}

    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for half::bf16 {}
    impl Sealed for half::f16 {}
}

pub trait Scalar: scalar_sealed::Sealed + Copy + std::fmt::Display {
    fn to_f64(self) -> f64;
    fn is_finite_scalar(self) -> bool;
    fn bits_eq(self, other: Self) -> bool;
}

macro_rules! impl_scalar {
    ($type:ty) => {
        impl Scalar for $type {
            fn to_f64(self) -> f64 {
                self as f64
            }

            fn is_finite_scalar(self) -> bool {
                self.is_finite()
            }

            fn bits_eq(self, other: Self) -> bool {
                self.to_bits() == other.to_bits()
            }
        }
    };
}

impl_scalar!(f32);
impl_scalar!(f64);

macro_rules! impl_half_scalar {
    ($type:ty) => {
        impl Scalar for $type {
            fn to_f64(self) -> f64 {
                f64::from(self.to_f32())
            }

            fn is_finite_scalar(self) -> bool {
                self.is_finite()
            }

            fn bits_eq(self, other: Self) -> bool {
                self.to_bits() == other.to_bits()
            }
        }
    };
}

impl_half_scalar!(bf16);
impl_half_scalar!(f16);

fn ensure_pair<A, B>(cell: &str, candidate: &[A], reference: &[B]) -> Result<()> {
    ensure!(
        !candidate.is_empty(),
        "Runner FAIL {cell}: empty comparison"
    );
    ensure!(
        candidate.len() == reference.len(),
        "Runner FAIL {cell}: length mismatch {} vs {}",
        candidate.len(),
        reference.len()
    );
    Ok(())
}

fn ensure_finite<T: Scalar>(cell: &str, side: &str, index: usize, value: T) -> Result<()> {
    ensure!(
        value.is_finite_scalar(),
        "Runner FAIL {cell}: non-finite {side}[{index}]={value}"
    );
    Ok(())
}

pub struct Rules {
    hidden: Option<HiddenRules>,
    logits_mean: Vec<f64>,
    logits_max: Vec<f64>,
    logits_source: String,
    systematic: SystemRule,
}

#[derive(Serialize)]
struct HiddenRules {
    limits: Vec<LayerLimit>,
    source: String,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
struct Gates {
    ratio_median_max: f64,
    ratio_p90_max: f64,
    outlier_binomial: Binomial,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
struct Binomial {
    p: f64,
    alpha: f64,
}

struct SystemRule {
    gates: Gates,
    mean: Vec<f64>,
    max: Vec<f64>,
}

pub(crate) fn percentile(cell: &str, values: &[f64], q: f64) -> Result<f64> {
    ensure!(!values.is_empty(), "Runner FAIL {cell}: empty percentile");
    ensure!(
        q.is_finite() && (0.0..=1.0).contains(&q),
        "Runner FAIL {cell}: invalid percentile q={q}"
    );
    for (index, &value) in values.iter().enumerate() {
        ensure_finite(cell, "value", index, value)?;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let index = q * (sorted.len() - 1) as f64;
    let lo = sorted[index.floor() as usize];
    let hi = sorted[index.ceil() as usize];
    let frac = index - index.floor();
    let value = if lo == hi || frac == 0.0 {
        lo
    } else if frac == 1.0 {
        hi
    } else {
        lo * (1.0 - frac) + hi * frac
    };
    ensure!(
        value.is_finite(),
        "Runner FAIL {cell}: non-finite percentile result"
    );
    Ok(value)
}

/// Derived systematic-ratio percentile. `+inf` is the ordered zero-probe sentinel; NaN, `-inf`,
/// empty input and invalid `q` fail. Raw candidate/reference comparisons reject every non-finite value.
fn systematic_percentile(cell: &str, values: &[f64], q: f64) -> Result<f64> {
    ensure!(!values.is_empty(), "Runner FAIL {cell}: empty percentile");
    ensure!(
        q.is_finite() && (0.0..=1.0).contains(&q),
        "Runner FAIL {cell}: invalid percentile q={q}"
    );
    let mut finite = Vec::with_capacity(values.len());
    for (index, &value) in values.iter().enumerate() {
        ensure!(
            !value.is_nan() && value != f64::NEG_INFINITY,
            "Runner FAIL {cell}: invalid ratio[{index}]={value}"
        );
        if value.is_finite() {
            finite.push(value);
        }
    }
    finite.sort_by(f64::total_cmp);
    let index = q * (values.len() - 1) as f64;
    let lo = finite
        .get(index.floor() as usize)
        .copied()
        .unwrap_or(f64::INFINITY);
    let hi = finite
        .get(index.ceil() as usize)
        .copied()
        .unwrap_or(f64::INFINITY);
    let frac = index - index.floor();
    let value = if lo == hi || frac == 0.0 {
        lo
    } else if frac == 1.0 {
        hi
    } else {
        lo * (1.0 - frac) + hi * frac
    };
    ensure!(!value.is_nan(), "Runner FAIL {cell}: NaN percentile result");
    Ok(value)
}

fn logits_steps(value: &serde_json::Value) -> Result<usize> {
    Ok(value
        .as_array()
        .context("logit limits must be arrays")?
        .len())
}

fn ln_factorial(n: usize) -> f64 {
    if n <= 20 {
        let mut fact = 1u64;
        for i in 2..=n as u64 {
            fact *= i;
        }
        return (fact as f64).ln();
    }
    let x = n as f64;
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let series = inv
        * (1.0 / 12.0
            + inv2
                * (-1.0 / 360.0
                    + inv2 * (1.0 / 1260.0 + inv2 * (-1.0 / 1680.0 + inv2 * (1.0 / 1188.0)))));
    (x + 0.5) * x.ln() - x + 0.5 * std::f64::consts::TAU.ln() + series
}

fn log_binomial_pmf(n: usize, k: usize, ln_p: f64, ln_q: f64) -> f64 {
    ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k)
        + k as f64 * ln_p
        + (n - k) as f64 * ln_q
}

fn outlier_p_value(steps: usize, count: usize, rate: f64) -> Result<f64> {
    ensure!(
        steps > 0 && steps <= i32::MAX as usize && count <= steps,
        "invalid binomial step/count range"
    );
    if count == 0 {
        return Ok(1.0);
    }
    ensure!(
        rate.is_finite() && rate > 0.0 && rate < 1.0,
        "invalid binomial expected rate"
    );
    let q = 1.0 - rate;
    let ln_p = rate.ln();
    let ln_q = (-rate).ln_1p();
    if count as f64 >= (steps + 1) as f64 * rate {
        let log_p0 = log_binomial_pmf(steps, count, ln_p, ln_q);
        let ratio = rate / q;
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in (count + 1)..=steps {
            term *= (steps - k + 1) as f64 / k as f64 * ratio;
            sum += term;
            if term <= sum * 1e-17 {
                break;
            }
        }
        Ok((log_p0 + sum.ln()).exp().clamp(0.0, 1.0))
    } else {
        let start = count - 1;
        let log_p0 = log_binomial_pmf(steps, start, ln_p, ln_q);
        let ratio = q / rate;
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in (0..start).rev() {
            term *= (k + 1) as f64 / (steps - k) as f64 * ratio;
            sum += term;
            if term <= sum * 1e-17 {
                break;
            }
        }
        let lower = (log_p0 + sum.ln()).exp().clamp(0.0, 1.0);
        Ok((1.0 - lower).clamp(0.0, 1.0))
    }
}

#[derive(Clone, Copy, Deserialize, Serialize)]
struct LayerLimit {
    rel: f64,
    cos_min: f64,
}

impl LayerLimit {
    fn accepts(&self, m: &Metrics) -> bool {
        m.rel_rmse <= self.rel && m.cosine >= self.cos_min
    }
}

impl Rules {
    pub fn check_step(
        &self,
        actual: &[f32],
        reference: &GreedyReference,
        step: usize,
        token: u32,
    ) -> Result<Metrics> {
        ensure!(
            step < reference.tokens.len() && step < self.logits_mean.len(),
            "logit step outside reference/rules"
        );
        let vocab = reference.logits.len() / reference.tokens.len();
        let m = metrics(
            &format!("logits.step.{step}"),
            actual,
            &reference.logits[step * vocab..(step + 1) * vocab],
        )?;
        ensure!(
            top_two(&format!("logits.step.{step}"), actual)?.0 == token,
            "verification argmax disagrees with logits at step {step}"
        );
        let exact = token == reference.tokens[step];
        let near = !exact && (reference.margins[step] as f64) < self.logits_max[step];
        println!(
            "{}",
            serde_json::json!({"step":step,"logits":m,"actual_token":token,
            "expected_token":reference.tokens[step],"reference_margin":reference.margins[step],
            "mean_abs_limit":self.logits_mean[step],"max_abs_limit":self.logits_max[step],
            "exact_match":exact,"near_tie_exception":near,"pass":exact||near})
        );
        ensure!(
            exact || near,
            "verification token differs outside near-tie at step {step}"
        );
        Ok(m)
    }
    /// `hidden_path` is absent only for callers that never compare hidden states.
    pub fn read(
        hidden_path: Option<&Path>,
        logit_path: &Path,
        fixture: &Path,
        layers: usize,
    ) -> Result<Self> {
        let stem = fixture
            .file_stem()
            .and_then(|s| s.to_str())
            .context("invalid fixture stem")?;
        let hidden = match hidden_path {
            Some(path) => {
                let table: BTreeMap<String, BTreeMap<usize, LayerLimit>> =
                    serde_json::from_slice(&std::fs::read(path)?)?;
                let values = table
                    .get(stem)
                    .with_context(|| format!("hidden limit table missing {stem}"))?;
                ensure!(
                    values.keys().copied().eq(0..layers + 1),
                    "hidden limit table {stem} must contain each layer 0..={layers}"
                );
                let limits: Vec<LayerLimit> = values.values().copied().collect();
                ensure!(
                    limits.iter().all(|v| v.rel.is_finite()
                        && v.rel >= 0.0
                        && v.cos_min.is_finite()
                        && (-1.0..=1.0).contains(&v.cos_min)),
                    "invalid per-layer hidden limits"
                );
                Some(HiddenRules {
                    limits,
                    source: path.display().to_string(),
                })
            }
            None => None,
        };
        let (logits_mean, logits_max, logits_source, systematic) = {
            let path = logit_path;
            let table: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
            let item = table
                .get(stem)
                .with_context(|| format!("logit limit table missing {stem}"))?;
            let mean: Vec<f64> = serde_json::from_value(
                item.get("mean_abs")
                    .context("mean_abs limits missing")?
                    .clone(),
            )?;
            let max: Vec<f64> = serde_json::from_value(
                item.get("max_abs")
                    .context("max_abs limits missing")?
                    .clone(),
            )?;
            let systematic = {
                let gates = table
                    .get("gates")
                    .context("systematic logit gates missing")?;
                let gates: Gates = serde_json::from_value(gates.clone())?;
                ensure!(
                    gates.ratio_median_max.is_finite()
                        && gates.ratio_median_max >= 0.0
                        && gates.ratio_p90_max.is_finite()
                        && gates.ratio_p90_max >= 0.0,
                    "invalid systematic logit gates"
                );
                ensure!(
                    gates.outlier_binomial.p.is_finite()
                        && gates.outlier_binomial.p > 0.0
                        && gates.outlier_binomial.p < 1.0
                        && gates.outlier_binomial.alpha.is_finite()
                        && gates.outlier_binomial.alpha > 0.0
                        && gates.outlier_binomial.alpha < 1.0,
                    "invalid outlier binomial p/alpha"
                );
                let mean: Vec<f64> = serde_json::from_value(
                    item.get("probe_mean_abs")
                        .context("probe_mean_abs missing for systematic gates")?
                        .clone(),
                )?;
                let max: Vec<f64> = serde_json::from_value(
                    item.get("probe_max_abs")
                        .context("probe_max_abs missing for systematic gates")?
                        .clone(),
                )?;
                ensure!(
                    mean.len() == logits_steps(&item["mean_abs"])?
                        && max.len() == mean.len()
                        && mean.iter().chain(&max).all(|v| v.is_finite() && *v >= 0.0),
                    "systematic probes must match the prompt step count and be finite/nonnegative"
                );
                SystemRule { gates, mean, max }
            };
            (mean, max, path.display().to_string(), systematic)
        };
        ensure!(
            !logits_mean.is_empty() && logits_max.len() == logits_mean.len(),
            "logit limit arrays must cover the same nonempty step range"
        );
        ensure!(
            logits_mean.iter().all(|v| v.is_finite() && *v >= 0.0)
                && logits_max.iter().all(|v| v.is_finite() && *v > 0.0),
            "invalid logit limits"
        );
        Ok(Self {
            hidden,
            logits_mean,
            logits_max,
            logits_source,
            systematic,
        })
    }

    fn hidden_limits(&self) -> Result<&[LayerLimit]> {
        Ok(&self
            .hidden
            .as_ref()
            .context("hidden comparison requires --hidden-limits")?
            .limits)
    }

    pub fn systematic(&self, values: &[Metrics]) -> Result<bool> {
        ensure!(
            values.len() == self.logits_mean.len()
                && values.len() == self.logits_max.len()
                && values.len() == self.systematic.mean.len()
                && values.len() == self.systematic.max.len(),
            "systematic logits check must cover every prompt step"
        );
        let mut passed = true;
        let binomial = self.systematic.gates.outlier_binomial;
        type MetricCheck<'a> = (&'static str, fn(&Metrics) -> f64, &'a [f64], &'a [f64]);
        let metrics_table: [MetricCheck<'_>; 2] = [
            (
                "mean_abs",
                |m| m.mean_abs,
                &self.logits_mean,
                &self.systematic.mean,
            ),
            (
                "max_abs",
                |m| m.max_abs,
                &self.logits_max,
                &self.systematic.max,
            ),
        ];
        for (kind, get, limits, _) in metrics_table {
            let count = values
                .iter()
                .zip(limits)
                .filter(|(m, limit)| get(m) > **limit)
                .count();
            let probability = outlier_p_value(values.len(), count, binomial.p)?;
            let pass = probability >= binomial.alpha;
            passed &= pass;
            println!(
                "{}",
                serde_json::json!({"logit_outlier_rate":kind,"exceed_count":count,
                "steps":values.len(),"exceed_fraction":count as f64/values.len() as f64,
                "rule":"v3.4 binomial count","expected_rate":binomial.p,
                "alpha":binomial.alpha,"p_value":probability,"pass":pass})
            );
        }
        let rule = &self.systematic;
        let mut ratios = Vec::with_capacity(values.len());
        for (kind, get, _, probe) in metrics_table {
            ratios.clear();
            ratios.extend(
                values
                    .iter()
                    .zip(probe)
                    .map(|(m, p)| if *p > 0.0 { get(m) / *p } else { f64::INFINITY }),
            );
            let median = systematic_percentile(&format!("systematic.{kind}.median"), &ratios, 0.5)?;
            let p90 = systematic_percentile(&format!("systematic.{kind}.p90"), &ratios, 0.9)?;
            let pass = median <= rule.gates.ratio_median_max && p90 <= rule.gates.ratio_p90_max;
            passed &= pass;
            println!(
                "{}",
                serde_json::json!({"systematic_logits":kind,"ratio_median":median,
                "ratio_p90":p90,"limits":rule.gates,"pass":pass})
            );
        }
        Ok(passed)
    }

    fn print(&self) {
        println!(
            "{}",
            serde_json::json!({"hidden":self.hidden,"logits_source":self.logits_source,"logits_max_abs":self.logits_max,"logits_mean_abs":self.logits_mean})
        );
    }
}

#[derive(Serialize, Deserialize)]
pub struct Metrics {
    pub max_abs: f64,
    pub mean_abs: f64,
    #[serde(skip)]
    pub rmse: f64,
    pub rel_rmse: f64,
    pub cosine: f64,
    #[serde(skip)]
    pub peak_ref: f64,
    pub exact: bool,
}

/// Half a BF16 ulp at magnitude `x`: 2^(⌊log2 x⌋ − 8); 0 at `x <= 0`.
pub fn bf16_half_ulp(x: f64) -> f64 {
    if x > 0.0 {
        let biased_exp = (x.to_bits() >> 52) & 0x7ff;
        if biased_exp > 8 && biased_exp < 0x7ff {
            return f64::from_bits((biased_exp - 8) << 52);
        }
        f64::exp2((x.log2().floor() as i32 - 8) as f64)
    } else {
        0.0
    }
}

/// Largest per-element distance in half-BF16-ulp units of `max(|reference_i|, rms)`.
pub fn half_ulp_ratio(cell: &str, candidate: &[f32], reference: &[f32], rms: f32) -> Result<f64> {
    ensure_pair(cell, candidate, reference)?;
    ensure!(
        rms.is_finite() && rms >= 0.0,
        "Runner FAIL {cell}: invalid rms={rms}"
    );
    let mut worst = 0f64;
    for (index, (&c, &r)) in candidate.iter().zip(reference).enumerate() {
        ensure_finite(cell, "candidate", index, c)?;
        ensure_finite(cell, "reference", index, r)?;
        let scale = r.abs().max(rms).max(2f32.powi(-30));
        let distance = (f64::from(c) - f64::from(r)).abs() / bf16_half_ulp(f64::from(scale));
        ensure!(
            distance.is_finite(),
            "Runner FAIL {cell}: non-finite half-ULP distance at [{index}]"
        );
        worst = worst.max(distance);
    }
    Ok(worst)
}

pub fn max_abs_rmse<A: Scalar, B: Scalar>(
    cell: &str,
    candidate: &[A],
    reference: &[B],
) -> Result<(f64, f64)> {
    ensure_pair(cell, candidate, reference)?;
    let mut max_abs = 0f64;
    let mut sum_sq = 0f64;
    for (index, (&c, &r)) in candidate.iter().zip(reference).enumerate() {
        ensure_finite(cell, "candidate", index, c)?;
        ensure_finite(cell, "reference", index, r)?;
        let d = (c.to_f64() - r.to_f64()).abs();
        ensure!(
            d.is_finite(),
            "Runner FAIL {cell}: finite diff overflow at [{index}]"
        );
        max_abs = max_abs.max(d);
        sum_sq += d * d;
        ensure!(
            sum_sq.is_finite(),
            "Runner FAIL {cell}: finite squared-error overflow at [{index}]"
        );
    }
    Ok((max_abs, (sum_sq / candidate.len() as f64).sqrt()))
}

pub fn metrics<A: Scalar, B: Scalar>(
    cell: &str,
    candidate: &[A],
    reference: &[B],
) -> Result<Metrics> {
    ensure_pair(cell, candidate, reference)?;
    let mut max_abs = 0f64;
    let (mut sum_abs, mut square_error, mut square_ref, mut square_actual, mut dot) =
        (0f64, 0f64, 0f64, 0f64, 0f64);
    let mut peak_ref = 0f64;
    let mut exact = true;
    for (index, (&c, &r)) in candidate.iter().zip(reference).enumerate() {
        ensure_finite(cell, "candidate", index, c)?;
        ensure_finite(cell, "reference", index, r)?;
        let a = c.to_f64();
        let r = r.to_f64();
        let diff = a - r;
        let abs_diff = diff.abs();
        ensure!(
            abs_diff.is_finite(),
            "Runner FAIL {cell}: finite diff overflow at [{index}]"
        );
        max_abs = max_abs.max(abs_diff);
        sum_abs += abs_diff;
        ensure!(
            sum_abs.is_finite(),
            "Runner FAIL {cell}: absolute-sum overflow at [{index}]"
        );
        square_error += diff * diff;
        ensure!(
            square_error.is_finite(),
            "Runner FAIL {cell}: squared-error overflow at [{index}]"
        );
        square_ref += r * r;
        ensure!(
            square_ref.is_finite(),
            "Runner FAIL {cell}: squared-reference overflow at [{index}]"
        );
        square_actual += a * a;
        ensure!(
            square_actual.is_finite(),
            "Runner FAIL {cell}: squared-candidate overflow at [{index}]"
        );
        dot += a * r;
        ensure!(
            dot.is_finite(),
            "Runner FAIL {cell}: dot-product overflow at [{index}]"
        );
        peak_ref = peak_ref.max(r.abs());
        exact &= a.to_bits() == r.to_bits();
    }
    let rmse = (square_error / candidate.len() as f64).sqrt();
    let rel_rmse = if square_ref == 0.0 {
        if square_error == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (square_error / square_ref).sqrt()
    };
    let cosine = if square_actual == 0.0 || square_ref == 0.0 {
        if square_error == 0.0 { 1.0 } else { 0.0 }
    } else {
        let product = square_actual * square_ref;
        let norm = if product.is_finite() && product > 0.0 {
            product.sqrt()
        } else {
            square_actual.sqrt() * square_ref.sqrt()
        };
        ensure!(
            norm.is_finite() && norm > 0.0,
            "Runner FAIL {cell}: invalid norm product"
        );
        let cosine = dot / norm;
        ensure!(cosine.is_finite(), "Runner FAIL {cell}: non-finite cosine");
        cosine
    };
    Ok(Metrics {
        max_abs,
        mean_abs: sum_abs / candidate.len() as f64,
        rmse,
        rel_rmse,
        cosine,
        peak_ref,
        exact,
    })
}

pub fn bf16_ulp_max(
    cell: &str,
    candidate: &[bf16],
    reference: &[bf16],
    floor: Option<&[f32]>,
) -> Result<(u16, f64, usize)> {
    fn key(value: bf16) -> u32 {
        let bits = u32::from(value.to_bits());
        if bits & 0x8000 != 0 {
            0x8000 - (bits & 0x7fff)
        } else {
            0x8000 + bits
        }
    }

    ensure_pair(cell, candidate, reference)?;
    if let Some(floor) = floor {
        ensure_pair(cell, candidate, floor)?;
    }
    let mut max_ulp = 0u16;
    let mut max_abs = 0f64;
    let mut mismatches = 0usize;
    for (index, (&c, &r)) in candidate.iter().zip(reference).enumerate() {
        ensure_finite(cell, "candidate", index, c)?;
        ensure_finite(cell, "reference", index, r)?;
        if let Some(floor) = floor {
            ensure_finite(cell, "floor", index, floor[index])?;
        }
        max_ulp = max_ulp.max(key(c).abs_diff(key(r)) as u16);
        max_abs = max_abs.max((c.to_f64() - r.to_f64()).abs());
        mismatches += usize::from(!c.bits_eq(r));
    }
    Ok((max_ulp, max_abs, mismatches))
}

pub fn bit_mismatches<T: Scalar>(cell: &str, candidate: &[T], reference: &[T]) -> Result<usize> {
    ensure_pair(cell, candidate, reference)?;
    let mut mismatches = 0usize;
    for (index, (&c, &r)) in candidate.iter().zip(reference).enumerate() {
        ensure_finite(cell, "candidate", index, c)?;
        ensure_finite(cell, "reference", index, r)?;
        mismatches += usize::from(!c.bits_eq(r));
    }
    Ok(mismatches)
}

fn floats(t: TensorView<'_>) -> Result<Vec<f32>> {
    Ok(match t.dtype() {
        Dtype::F32 => t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect(),
        Dtype::BF16 => t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_bits(u16::from_le_bytes(*v)).to_f32())
            .collect(),
        dtype => anyhow::bail!("reference tensor has unsupported dtype {dtype:?}"),
    })
}

fn ids(t: TensorView<'_>) -> Result<Vec<u32>> {
    ensure!(t.dtype() == Dtype::I64, "reference token ids must be I64");
    t.data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|v| u32::try_from(i64::from_le_bytes(*v)).map_err(Into::into))
        .collect()
}

pub fn top_two<T: Scalar>(cell: &str, values: &[T]) -> Result<(u32, f64)> {
    ensure!(
        values.len() >= 2,
        "Runner FAIL {cell}: logits vocabulary is too small"
    );
    let (mut best, mut second, mut id) = (f64::NEG_INFINITY, f64::NEG_INFINITY, 0u32);
    for (index, &value) in values.iter().enumerate() {
        ensure_finite(cell, "value", index, value)?;
        let value = value.to_f64();
        if value > best {
            second = best;
            best = value;
            id = index as u32;
        } else if value > second {
            second = value;
        }
    }
    let margin = best - second;
    ensure!(
        margin.is_finite(),
        "Runner FAIL {cell}: non-finite top-two margin"
    );
    Ok((id, margin))
}

struct Reference {
    input: Vec<u32>,
    greedy: Vec<u32>,
    margins: Vec<f32>,
    logits: Vec<f32>,
}

pub struct GreedyReference {
    pub input: Vec<u32>,
    pub tokens: Vec<u32>,
    pub margins: Vec<f32>,
    logits: Vec<f32>,
}

impl GreedyReference {
    pub fn read(path: &Path, vocab: usize, steps: usize) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let reference = Reference::read_steps(&tensors, vocab, steps)?;
        Ok(Self {
            input: reference.input,
            tokens: reference.greedy,
            margins: reference.margins,
            logits: reference.logits,
        })
    }
}

impl Reference {
    fn read(t: &SafeTensors<'_>, vocab: usize) -> Result<Self> {
        Self::read_steps(t, vocab, STEPS)
    }

    fn read_steps(t: &SafeTensors<'_>, vocab: usize, steps: usize) -> Result<Self> {
        let input_tensor = t.tensor("input_ids")?;
        ensure!(
            input_tensor.shape().len() == 1,
            "input_ids must have shape [seq]"
        );
        let input = ids(input_tensor)?;
        ensure!(
            !input.is_empty() && input.iter().all(|&v| (v as usize) < vocab),
            "invalid reference input ids"
        );
        let greedy_tensor = t.tensor("greedy_ids")?;
        ensure!(
            greedy_tensor.shape() == [steps],
            "greedy_ids must have {steps} steps"
        );
        let greedy = ids(greedy_tensor)?;
        let margin_tensor = t.tensor("margins")?;
        ensure!(
            margin_tensor.dtype() == Dtype::F32 && margin_tensor.shape() == [steps],
            "margins must be FP32 [{steps}]"
        );
        let margins = floats(margin_tensor)?;
        ensure!(
            margins.iter().all(|v| v.is_finite() && *v >= 0.0),
            "margins must be finite and nonnegative"
        );
        let logits_tensor = t.tensor("logits_per_step")?;
        ensure!(
            logits_tensor.dtype() == Dtype::F32 && logits_tensor.shape() == [steps, vocab],
            "logits_per_step must be FP32 [{steps}, vocab]"
        );
        let logits = floats(logits_tensor)?;
        for step in 0..steps {
            let (token, margin) = top_two(
                &format!("reference.logits.step.{step}"),
                &logits[step * vocab..(step + 1) * vocab],
            )?;
            ensure!(
                token == greedy[step],
                "reference greedy_ids[{step}] disagrees with logits argmax"
            );
            ensure!(
                (margin as f32).to_bits() == margins[step].to_bits(),
                "reference margins[{step}] disagrees with top1-top2"
            );
        }
        Ok(Self {
            input,
            greedy,
            margins,
            logits,
        })
    }
}

fn hidden_compare(
    reference: &SafeTensors<'_>,
    trace: &Trace,
    rows: usize,
    width: usize,
    rules: &Rules,
) -> Result<bool> {
    let parts = trace.prefill_parts()?;
    let mut passed = true;
    let limits = rules.hidden_limits()?;
    for layer in 0..limits.len() {
        let tensor = reference.tensor(&format!("hidden_states.{layer}"))?;
        let shape = tensor.shape();
        ensure!(
            tensor.dtype() == Dtype::F32
                && shape.len() == 2
                && shape[1] == width
                && shape[0] > 0
                && shape[0] <= rows,
            "hidden_states.{layer} must be FP32 [full sequence or tail, hidden]"
        );
        let expected_rows = shape[0];
        let expected = floats(tensor)?;
        let suffix = if layer == 0 {
            "embed".into()
        } else if layer + 1 == limits.len() {
            "norm".into()
        } else {
            format!("layer.{}", layer - 1)
        };
        let expected_len = expected_rows * width;
        let full_len = rows * width;
        let actual_buf = if parts == 1 {
            let buf = trace.values(&format!("prefill.0.{suffix}"))?;
            ensure!(
                buf.len() == full_len || buf.len() == expected_len,
                "unexpected captured hidden length at layer {layer}"
            );
            buf
        } else {
            let mut total_len = 0usize;
            let mut tail = Vec::with_capacity(expected_len);
            for part in 0..parts {
                let chunk = trace.values(&format!("prefill.{part}.{suffix}"))?;
                total_len += chunk.len();
                if chunk.len() >= expected_len {
                    tail.clear();
                    tail.extend_from_slice(&chunk[chunk.len() - expected_len..]);
                } else {
                    let drop = (tail.len() + chunk.len()).saturating_sub(expected_len);
                    if drop > 0 {
                        tail.drain(..drop);
                    }
                    tail.extend_from_slice(&chunk);
                }
            }
            ensure!(
                total_len == full_len || total_len == expected_len,
                "unexpected captured hidden length at layer {layer}"
            );
            tail
        };
        let actual = &actual_buf[actual_buf.len() - expected_len..];
        let m = metrics(&format!("hidden_states.{layer}"), actual, &expected)?;
        let pass = if layer == 0 {
            m.exact
        } else {
            limits[layer].accepts(&m)
        };
        println!(
            "{}",
            serde_json::json!({"tensor":format!("hidden_states.{layer}"),"metrics":m,"rel_rmse_limit":limits[layer],"pass":pass})
        );
        passed &= pass;
    }
    Ok(passed)
}

fn logits_compare(
    actual: &[f32],
    reference: &Reference,
    step: usize,
    vocab: usize,
    token: u32,
    rules: &Rules,
) -> Result<(bool, bool, Metrics)> {
    ensure!(
        step < reference.greedy.len()
            && step < reference.margins.len()
            && step
                .checked_add(1)
                .and_then(|s| s.checked_mul(vocab))
                .is_some_and(|end| end <= reference.logits.len()),
        "logit step {step} outside reference"
    );
    let max_limit = *rules
        .logits_max
        .get(step)
        .with_context(|| format!("logit step {step} outside rules.logits_max"))?;
    let mean_limit = *rules
        .logits_mean
        .get(step)
        .with_context(|| format!("logit step {step} outside rules.logits_mean"))?;
    let m = metrics(
        &format!("logits.step.{step}"),
        actual,
        &reference.logits[step * vocab..(step + 1) * vocab],
    )?;
    ensure!(
        top_two(&format!("logits.step.{step}"), actual)?.0 == token,
        "device argmax disagrees with logits at step {step}"
    );
    let exact = token == reference.greedy[step];
    let near_tie = !exact && (reference.margins[step] as f64) < max_limit;
    let pass = exact || near_tie;
    println!(
        "{}",
        serde_json::json!({"step":step,"logits":m,"mean_abs_limit":mean_limit,"max_abs_limit":max_limit,"actual_token":token,"expected_token":reference.greedy[step],"reference_margin":reference.margins[step],"exact_match":exact,"near_tie_exception":near_tie,"pass":pass})
    );
    Ok((pass, near_tie, m))
}

pub fn compare_prefill(
    fixture: &Path,
    dump: &Path,
    vocab: usize,
    hidden: usize,
    rules: &Rules,
) -> Result<()> {
    let bytes = std::fs::read(fixture)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let reference = Reference::read(&tensors, vocab)?;
    let trace = Trace::read(dump)?;
    rules.print();
    let hidden_pass = hidden_compare(&tensors, &trace, reference.input.len(), hidden, rules)?;
    let last = trace.prefill_parts()? - 1;
    let logits = trace.values(&format!("prefill.{last}.logits"))?;
    ensure!(
        logits.len() >= vocab && logits.len().is_multiple_of(vocab),
        "invalid prefill logits shape"
    );
    let last_logits = &logits[logits.len() - vocab..];
    let (logits_pass, _, _) = logits_compare(
        last_logits,
        &reference,
        0,
        vocab,
        top_two("prefill.logits.step.0", last_logits)?.0,
        rules,
    )?;
    println!(
        "{}",
        serde_json::json!({"fixture":fixture,"dump":dump,"scope":"prefill_only","hidden_pass":hidden_pass,"logits_pass":logits_pass,"pass":hidden_pass && logits_pass})
    );
    ensure!(hidden_pass && logits_pass, "prefill comparison failed");
    Ok(())
}

pub fn run(model: &mut Model, fixture: &Path, rules: &Rules, graph: bool) -> Result<()> {
    let bytes = std::fs::read(fixture)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let vocab = model.config.vocab_size;
    let reference = Reference::read(&tensors, vocab)?;
    rules.print();
    let mut trace = Trace::default();
    let tail = tensors.tensor("hidden_states.0")?.shape()[0];
    let first = model.prefill_tail(&reference.input, &mut trace, tail)?;
    let mut passed = hidden_compare(
        &tensors,
        &trace,
        reference.input.len(),
        model.config.hidden_size,
        rules,
    )?;
    let last = trace.prefill_parts()? - 1;
    let first_logits = trace.values(&format!("prefill.{last}.logits"))?;
    let (pass, near, metrics) = logits_compare(
        &first_logits[first_logits.len() - vocab..],
        &reference,
        0,
        vocab,
        first,
        rules,
    )?;
    passed &= pass;
    let mut logit_metrics = vec![metrics];
    let mut near_ties = usize::from(near);
    if graph {
        model.capture()?;
    }
    for step in 1..STEPS {
        model.set_token(reference.greedy[step - 1])?;
        let token = model.decode(graph, None)?;
        let actual = model.decode_logits()?;
        let (pass, near, metrics) = logits_compare(&actual, &reference, step, vocab, token, rules)?;
        logit_metrics.push(metrics);
        passed &= pass;
        near_ties += usize::from(near);
    }
    passed &= rules.systematic(&logit_metrics)?;
    println!(
        "{}",
        serde_json::json!({"fixture":fixture,"teacher_forced":true,"steps":STEPS,"graph":graph,"near_tie_exceptions":near_ties,"pass":passed})
    );
    ensure!(passed, "fixture comparison failed");
    Ok(())
}

pub fn compare_saved(fixture: &Path, log: &Path, rules: &Rules) -> Result<()> {
    let text = std::fs::read_to_string(log)?;
    let limits = rules.hidden_limits()?;
    let mut hidden = BTreeMap::new();
    let mut logits = BTreeMap::new();
    let mut source = None;
    for line in text.lines().filter(|x| x.starts_with('{')) {
        let entry: serde_json::Value = serde_json::from_str(line)?;
        if let Some(name) = entry
            .get("tensor")
            .and_then(|v| v.as_str())
            .and_then(|x| x.strip_prefix("hidden_states."))
        {
            let index: usize = name.parse()?;
            let m: Metrics = serde_json::from_value(
                entry
                    .get("metrics")
                    .context("saved hidden metrics missing")?
                    .clone(),
            )?;
            ensure!(
                hidden.insert(index, m).is_none(),
                "duplicate saved hidden layer {index}"
            );
        } else if let Some(step) = entry.get("step").and_then(|v| v.as_u64()) {
            ensure!(
                logits.insert(step as usize, entry).is_none(),
                "duplicate saved logit step {step}"
            );
        } else if entry.get("teacher_forced").is_some() {
            source = Some(entry);
        }
    }
    ensure!(
        hidden.keys().copied().eq(0..limits.len()),
        "saved log must cover all hidden layers"
    );
    ensure!(
        logits.keys().copied().eq(0..STEPS),
        "saved log must cover all 64 logit steps"
    );
    let source = source.context("saved source summary missing")?;
    ensure!(
        source.get("teacher_forced").and_then(|v| v.as_bool()) == Some(true),
        "saved log must be teacher-forced"
    );
    let source_fixture = source
        .get("fixture")
        .and_then(|v| v.as_str())
        .context("source fixture path missing")?;
    ensure!(
        Path::new(source_fixture).canonicalize()? == fixture.canonicalize()?,
        "saved log fixture identity mismatch"
    );
    rules.print();
    let mut passed = true;
    let mut exact_tokens = 0usize;
    let mut near_ties = 0usize;
    for (layer, m) in &hidden {
        let pass = if *layer == 0 {
            m.exact
        } else {
            limits[*layer].accepts(m)
        };
        passed &= pass;
        println!(
            "{}",
            serde_json::json!({"saved_layer":layer,"metrics":m,"limit":limits[*layer],"pass":pass})
        );
    }
    let mut logit_metrics = Vec::with_capacity(STEPS);
    for (step, entry) in &logits {
        let m: Metrics = serde_json::from_value(
            entry
                .get("logits")
                .context("saved logit metrics missing")?
                .clone(),
        )?;
        let a = entry
            .get("actual_token")
            .and_then(|v| v.as_u64())
            .context("saved actual token missing")?;
        let e = entry
            .get("expected_token")
            .and_then(|v| v.as_u64())
            .context("saved expected token missing")?;
        let margin = entry
            .get("reference_margin")
            .and_then(|v| v.as_f64())
            .context("saved margin missing")?;
        ensure!(
            margin.is_finite() && margin >= 0.0,
            "invalid saved reference margin at step {step}"
        );
        let max_limit = *rules
            .logits_max
            .get(*step)
            .with_context(|| format!("saved logit step {step} outside rules.logits_max"))?;
        let mean_limit = *rules
            .logits_mean
            .get(*step)
            .with_context(|| format!("saved logit step {step} outside rules.logits_mean"))?;
        let exact = a == e;
        let near = !exact && margin < max_limit;
        let pass = exact || near;
        passed &= pass;
        exact_tokens += usize::from(exact);
        near_ties += usize::from(near);
        println!(
            "{}",
            serde_json::json!({"saved_step":step,"metrics":m,"mean_limit":mean_limit,"max_limit":max_limit,"exact_token":exact,"near_tie":near,"pass":pass})
        );
        logit_metrics.push(m);
    }
    passed &= rules.systematic(&logit_metrics)?;
    println!(
        "{}",
        serde_json::json!({"fixture":fixture,"saved_log":log,"scope":"cpu_recheck_saved_metrics","hidden_count":hidden.len(),"steps":logits.len(),"exact_token_matches":exact_tokens,"near_tie_exceptions":near_ties,"pass":passed})
    );
    ensure!(passed, "saved metric comparison failed");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 0.005;
    const ALPHA: f64 = 0.01;

    /// Rules with uniform (mean, max) step limits, (mean, max) probes and (median, p90) ratio gates.
    fn rules(steps: usize, limits: (f64, f64), probes: (f64, f64), ratios: (f64, f64)) -> Rules {
        Rules {
            hidden: None,
            logits_mean: vec![limits.0; steps],
            logits_max: vec![limits.1; steps],
            logits_source: "test".into(),
            systematic: SystemRule {
                gates: Gates {
                    ratio_median_max: ratios.0,
                    ratio_p90_max: ratios.1,
                    outlier_binomial: Binomial {
                        p: RATE,
                        alpha: ALPHA,
                    },
                },
                mean: vec![probes.0; steps],
                max: vec![probes.1; steps],
            },
        }
    }

    #[test]
    fn reference_byte_decoding_preserves_bits_and_id_bounds() -> Result<()> {
        let bits = [
            0u32, 0x80000000, 1, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc12345,
        ];
        let bytes: Vec<_> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor = TensorView::new(Dtype::F32, vec![bits.len()], &bytes)?;
        assert_eq!(
            floats(tensor)?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            bits
        );
        let bits = [0u16, 0x8000, 1, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc1];
        let bytes: Vec<_> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor = TensorView::new(Dtype::BF16, vec![bits.len()], &bytes)?;
        assert_eq!(
            floats(tensor)?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            bits.map(|v| u32::from(v) << 16)
        );
        let values = [0i64, 130559, i64::from(u32::MAX)];
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor = TensorView::new(Dtype::I64, vec![values.len()], &bytes)?;
        assert_eq!(ids(tensor)?, [0, 130559, u32::MAX]);
        for value in [-1i64, i64::from(u32::MAX) + 1] {
            let bytes = value.to_le_bytes();
            assert!(ids(TensorView::new(Dtype::I64, vec![1], &bytes)?).is_err());
        }
        Ok(())
    }

    #[test]
    fn systematic_gates_detect_small_but_persistent_errors() -> Result<()> {
        let rules = rules(STEPS, (0.1, 1.5), (0.01, 0.2), (1.5, 2.5));
        let make = |ratio: f64| Metrics {
            max_abs: 0.2 * ratio,
            mean_abs: 0.01 * ratio,
            rmse: 0.0,
            rel_rmse: 0.0,
            cosine: 1.0,
            peak_ref: 0.0,
            exact: false,
        };
        let mut values: Vec<_> = (0..STEPS).map(|_| make(1.25)).collect();
        assert!(rules.systematic(&values)?);
        values[0] = make(5.0);
        assert!(rules.systematic(&values)?);
        for item in &mut values[..8] {
            *item = make(3.0);
        }
        assert!(!rules.systematic(&values)?);
        let values: Vec<_> = (0..STEPS).map(|_| make(2.0)).collect();
        assert!(!rules.systematic(&values)?);
        Ok(())
    }

    #[test]
    fn per_layer_cosine_schema_controls_acceptance() -> Result<()> {
        let limit: LayerLimit = serde_json::from_str(r#"{"rel":0.2,"cos_min":0.99}"#)?;
        let strict: LayerLimit = serde_json::from_str(r#"{"rel":0.2,"cos_min":0.999}"#)?;
        let m = metrics("test.layer", &[1.0, 0.1], &[1.0, 0.0])?;
        assert!(limit.accepts(&m));
        assert!(!strict.accepts(&m));
        assert!(serde_json::from_str::<LayerLimit>("0.2").is_err());
        assert!(serde_json::from_str::<LayerLimit>(r#"{"rel":0.2}"#).is_err());
        Ok(())
    }

    #[test]
    fn outlier_scale_and_localized_error() -> Result<()> {
        let reference = [10000.0, 1.0, -1.0];
        let got = [10098.0, 1.0, -1.0];
        let m = metrics("test.localized", &got, &reference)?;
        assert_eq!(m.max_abs, 98.0);
        assert!(m.rel_rmse < 0.05 && m.cosine >= 0.999);
        let m = metrics("test.localized.control", &[0.0, 10.0, -1.0], &reference)?;
        assert!(m.rel_rmse > 0.05 || m.cosine < 0.999);
        Ok(())
    }

    #[test]
    fn near_tie_and_single_step_warnings_do_not_excuse_wrong_tokens() -> Result<()> {
        let rules = rules(64, (0.1, 1.5), (0.1, 1.5), (f64::INFINITY, f64::INFINITY));
        let r = Reference {
            input: vec![0],
            greedy: vec![0],
            margins: vec![0.05],
            logits: vec![1.0, 0.95],
        };
        assert!(logits_compare(&[0.96, 0.99], &r, 0, 2, 1, &rules)?.0);
        assert!(logits_compare(&[1.0, 3.0], &r, 0, 2, 1, &rules)?.0);
        let mut r = Reference {
            input: vec![0],
            greedy: vec![0],
            margins: vec![1.5],
            logits: vec![2.0, 0.5],
        };
        r.logits.resize(64, 0.0);
        let mut got = vec![0.0; 64];
        got[..2].copy_from_slice(&[1.2, 1.3]);
        assert!(!logits_compare(&got, &r, 0, 64, 1, &rules)?.0);
        Ok(())
    }

    #[test]
    fn outlier_counts_are_independent_per_metric_and_use_binomial_significance() -> Result<()> {
        let rules = rules(256, (0.1, 1.5), (0.1, 1.5), (f64::INFINITY, f64::INFINITY));
        let mut values: Vec<_> = (0..256)
            .map(|_| Metrics {
                max_abs: 1.0,
                mean_abs: 0.05,
                rmse: 0.0,
                rel_rmse: 0.0,
                cosine: 1.0,
                peak_ref: 0.0,
                exact: false,
            })
            .collect();
        for value in &mut values[..4] {
            value.mean_abs = 0.11;
        }
        for value in &mut values[4..8] {
            value.max_abs = 1.6;
        }
        assert!(rules.systematic(&values)?);
        values[8].mean_abs = 0.11;
        assert!(!rules.systematic(&values)?);
        values[8].mean_abs = 0.05;
        values[8].max_abs = 1.6;
        assert!(!rules.systematic(&values)?);
        Ok(())
    }

    #[test]
    fn binomial_count_cutoffs_match_the_approved_64_and_256_step_cases() -> Result<()> {
        assert!(outlier_p_value(64, 2, RATE)? > ALPHA);
        assert!(outlier_p_value(64, 3, RATE)? < ALPHA);
        assert!(outlier_p_value(256, 4, RATE)? > ALPHA);
        assert!(outlier_p_value(256, 5, RATE)? < ALPHA);
        assert_eq!(outlier_p_value(256, 0, RATE)?, 1.0);
        assert!(outlier_p_value(64, 65, RATE).is_err());
        Ok(())
    }

    #[test]
    fn ties_select_smallest_id_and_positive_margin() -> Result<()> {
        assert_eq!(top_two("test.ties", &[-2.0, -2.0, -3.0])?, (0, 0.0));
        assert_eq!(top_two("test.margin", &[-3.0, -1.0, -2.0])?, (1, 1.0));
        Ok(())
    }

    #[test]
    fn saved_metrics_keep_the_main_schema_and_compare_saved_rechecks_them() -> Result<()> {
        use std::collections::BTreeSet;
        use std::fmt::Write as _;

        let metric = Metrics {
            max_abs: 0.2,
            mean_abs: 0.01,
            rmse: 0.2,
            rel_rmse: 0.0,
            cosine: 1.0,
            peak_ref: 1.0,
            exact: true,
        };
        let record = serde_json::to_string(&metric)?;
        let fields: BTreeSet<_> = serde_json::from_str::<serde_json::Value>(&record)?
            .as_object()
            .context("serialized metrics are not an object")?
            .keys()
            .cloned()
            .collect();
        let expected: BTreeSet<_> = ["cosine", "exact", "max_abs", "mean_abs", "rel_rmse"]
            .into_iter()
            .map(str::to_string)
            .collect();
        assert_eq!(fields, expected);

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "flyingfish-verify-saved-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir(&directory)?;
        let fixture = directory.join("fixture.safetensors");
        let log_path = directory.join("saved.jsonl");
        std::fs::write(&fixture, [])?;
        let mut log = String::new();
        writeln!(
            log,
            "{{\"tensor\":\"hidden_states.0\",\"metrics\":{record}}}"
        )?;
        for step in 0..STEPS {
            writeln!(
                log,
                "{{\"step\":{step},\"logits\":{record},\"actual_token\":0,\"expected_token\":0,\"reference_margin\":1.0}}"
            )?;
        }
        writeln!(
            log,
            "{{\"teacher_forced\":true,\"fixture\":{}}}",
            serde_json::to_string(&fixture.to_string_lossy())?
        )?;
        std::fs::write(&log_path, log)?;
        let mut rules = rules(STEPS, (0.1, 1.5), (0.01, 0.2), (1.5, 2.5));
        rules.hidden = Some(HiddenRules {
            limits: vec![LayerLimit {
                rel: 0.2,
                cos_min: 0.99,
            }],
            source: "test".into(),
        });
        compare_saved(&fixture, &log_path, &rules)?;
        std::fs::remove_dir_all(directory)?;
        Ok(())
    }

    #[test]
    fn full_metrics_guard_large_f64_intermediates() -> Result<()> {
        let m = metrics("test.large.finite", &[1e100], &[1e100])?;
        assert_eq!(m.cosine, 1.0);
        assert_eq!(m.rel_rmse, 0.0);
        let error = metrics("test.large.overflow", &[1e200], &[1e200])
            .map(|_| ())
            .expect_err("squared f64 norms must not overflow silently")
            .to_string();
        assert!(
            error.contains("test.large.overflow")
                && error.contains("overflow")
                && error.contains("[0]"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn systematic_percentile_preserves_the_zero_probe_sentinel() -> Result<()> {
        let mut ratios = vec![1.0; 63];
        ratios.push(f64::INFINITY);
        assert_eq!(systematic_percentile("test.sentinel", &ratios, 0.5)?, 1.0);
        assert_eq!(systematic_percentile("test.sentinel", &ratios, 0.9)?, 1.0);
        assert!(systematic_percentile("test.sentinel", &[f64::NAN], 0.5).is_err());
        assert!(systematic_percentile("test.sentinel", &[], 0.5).is_err());
        assert!(percentile("test.raw", &[f64::INFINITY], 0.5).is_err());
        Ok(())
    }

    #[test]
    fn shared_comparisons_reject_nonfinite_candidate_and_reference_with_cell_and_index() {
        let cell = "shared.probe";
        let check_f32 = |candidate: &[f32], reference: &[f32], side: &str, index: usize| {
            let results = [
                max_abs_rmse(cell, candidate, reference).map(|_| ()),
                metrics(cell, candidate, reference).map(|_| ()),
                half_ulp_ratio(cell, candidate, reference, 0.0).map(|_| ()),
                bit_mismatches(cell, candidate, reference).map(|_| ()),
            ];
            for result in results {
                let message = result.expect_err("non-finite input passed").to_string();
                assert!(
                    message.contains("Runner FAIL shared.probe")
                        && message.contains(&format!("{side}[{index}]")),
                    "{message}"
                );
            }
        };
        check_f32(&[0.0, f32::NAN, 0.0], &[0.0, 1.0, 0.0], "candidate", 1);
        check_f32(&[0.0, 1.0, 0.0], &[0.0, 1.0, f32::INFINITY], "reference", 2);
        check_f32(
            &[0.0, 1.0, 0.0],
            &[0.0, 1.0, f32::NEG_INFINITY],
            "reference",
            2,
        );
        for (values, index) in [
            (&[0.0, f32::NAN, 0.0][..], 1),
            (&[0.0, 1.0, f32::INFINITY][..], 2),
            (&[0.0, 1.0, f32::NEG_INFINITY][..], 2),
        ] {
            let message = top_two(cell, values)
                .map(|_| ())
                .expect_err("non-finite top-two input passed")
                .to_string();
            assert!(
                message.contains("shared.probe") && message.contains(&format!("value[{index}]")),
                "{message}"
            );
        }
        let all_nan = max_abs_rmse(cell, &[f32::NAN; 2], &[0.0; 2])
            .map(|_| ())
            .expect_err("all-NaN candidate passed")
            .to_string();
        assert!(all_nan.contains("shared.probe") && all_nan.contains("candidate[0]"));

        let bf16_results = [
            bf16_ulp_max(
                cell,
                &[bf16::ZERO, bf16::NAN],
                &[bf16::ZERO, bf16::ONE],
                None,
            )
            .map(|_| ()),
            bit_mismatches(cell, &[bf16::ZERO, bf16::NAN], &[bf16::ZERO, bf16::ONE]).map(|_| ()),
        ];
        for result in bf16_results {
            let message = result.expect_err("BF16 NaN passed").to_string();
            assert!(message.contains("shared.probe") && message.contains("candidate[1]"));
        }
        let infinite = bf16_ulp_max(
            cell,
            &[bf16::MAX, bf16::MAX],
            &[bf16::MAX, bf16::INFINITY],
            None,
        )
        .map(|_| ())
        .expect_err("BF16 infinity compared as one ULP")
        .to_string();
        assert!(infinite.contains("shared.probe") && infinite.contains("reference[1]"));

        for result in [
            max_abs_rmse("shared.empty", &[] as &[f32], &[] as &[f32]).map(|_| ()),
            max_abs_rmse("shared.length", &[0.0], &[0.0, 1.0]).map(|_| ()),
            percentile("shared.percentile", &[0.0, f64::NAN], 0.5).map(|_| ()),
        ] {
            let message = result.expect_err("invalid comparison passed").to_string();
            assert!(message.contains("Runner FAIL shared."), "{message}");
        }

        let (max_abs, rmse) =
            max_abs_rmse(cell, &[1.0, 3.0], &[1.0, 1.0]).expect("finite comparison failed");
        assert_eq!((max_abs, rmse), (2.0, 2f64.sqrt()));
        let m = metrics(cell, &[1.0, 3.0], &[1.0, 1.0]).expect("finite metrics failed");
        assert_eq!(m.max_abs, 2.0);
        assert_eq!(m.mean_abs, 1.0);
        assert_eq!(m.rmse, 2f64.sqrt());
        assert_eq!(m.rel_rmse, 2f64.sqrt());
        assert_eq!(m.cosine, 4.0 / 20f64.sqrt());
        assert_eq!(m.peak_ref, 1.0);
        assert!(!m.exact);
        let (ulp, max_abs, mismatches) = bf16_ulp_max(
            cell,
            &[bf16::ONE, bf16::from_f32(2.0)],
            &[bf16::ONE, bf16::ONE],
            Some(&[0.0, 0.0]),
        )
        .expect("finite BF16 comparison failed");
        assert_eq!((ulp, max_abs, mismatches), (128, 1.0, 1));
        let (mixed, _) = max_abs_rmse(cell, &[f16::from_f32(2.0)], &[bf16::ONE])
            .expect("mixed half comparison failed");
        assert_eq!(mixed, 1.0);
    }

    #[test]
    fn variable_length_reference_validates_ids_and_margins() -> Result<()> {
        let input = 0i64.to_le_bytes();
        let logits: Vec<u8> = [1f32, 2.0, 2.0, -1.0, 0.0, 3.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let make = |tokens: [i64; 2], margins: [f32; 2]| -> Result<Vec<u8>> {
            let tokens: Vec<u8> = tokens.into_iter().flat_map(i64::to_le_bytes).collect();
            let margins: Vec<u8> = margins.into_iter().flat_map(f32::to_le_bytes).collect();
            Ok(safetensors::tensor::serialize(
                [
                    ("input_ids", TensorView::new(Dtype::I64, vec![1], &input)?),
                    ("greedy_ids", TensorView::new(Dtype::I64, vec![2], &tokens)?),
                    ("margins", TensorView::new(Dtype::F32, vec![2], &margins)?),
                    (
                        "logits_per_step",
                        TensorView::new(Dtype::F32, vec![2, 3], &logits)?,
                    ),
                ],
                None,
            )?)
        };
        let data = make([1, 2], [0.0, 3.0])?;
        let tensors = SafeTensors::deserialize(&data)?;
        assert_eq!(Reference::read_steps(&tensors, 3, 2)?.greedy, [1, 2]);
        assert!(Reference::read_steps(&tensors, 3, 64).is_err());
        let data = make([2, 2], [0.0, 3.0])?;
        assert!(Reference::read_steps(&SafeTensors::deserialize(&data)?, 3, 2).is_err());
        let data = make([1, 2], [1.0, 3.0])?;
        assert!(Reference::read_steps(&SafeTensors::deserialize(&data)?, 3, 2).is_err());
        Ok(())
    }

    #[test]
    fn outlier_p_value_handles_long_runs_without_underflow_and_edge_metrics_are_exact() -> Result<()>
    {
        // Long run where (1 - rate).powi(steps) underflows f64 to 0.0 must still reject 100% outliers.
        assert!(outlier_p_value(200_000, 200_000, RATE)? < 1e-100);
        assert!(outlier_p_value(200_000, 2_000, RATE)? < 1e-100);
        assert!(outlier_p_value(200_000, 500, RATE)? > 0.99);
        assert!((outlier_p_value(4, 2, 0.5)? - 11.0 / 16.0).abs() < 1e-14);
        assert!((outlier_p_value(4, 3, 0.5)? - 5.0 / 16.0).abs() < 1e-14);

        // Overflow-safe percentile across full f64 range.
        assert_eq!(percentile("test.wide", &[-1e308, 1e308], 0.5)?, 0.0);

        // Signed-zero vectors have rel_rmse == 0 and cosine == 1.0 (not 0.0), while exact tracks bits.
        let m = metrics("test.signed_zero", &[-0.0f32, 0.0], &[0.0f32, -0.0])?;
        assert_eq!(m.max_abs, 0.0);
        assert_eq!(m.rel_rmse, 0.0);
        assert_eq!(m.cosine, 1.0);
        assert!(!m.exact);

        // BF16 -0.0 and +0.0 are 0 ULP apart; +/- min_subnormal are 2 ULP apart.
        let (ulp, max_abs, mismatches) = bf16_ulp_max(
            "test.bf16.zero",
            &[bf16::from_bits(0x8000)],
            &[bf16::ZERO],
            None,
        )?;
        assert_eq!((ulp, max_abs, mismatches), (0, 0.0, 1));
        let (ulp_sub, _, _) = bf16_ulp_max(
            "test.bf16.sub",
            &[bf16::from_bits(0x8001)],
            &[bf16::from_bits(0x0001)],
            None,
        )?;
        assert_eq!(ulp_sub, 2);

        // Fast exponent bf16_half_ulp matches 2^(floor(log2(x)) - 8) across normal and subnormal ranges.
        for x in [
            f64::from_bits(1),
            2f64.powi(-1022),
            2f64.powi(-1015),
            2f64.powi(-1014),
            2f64.powi(-30),
            0.75,
            1.0,
            1.99999,
            2.0,
            1e300,
        ] {
            assert_eq!(
                bf16_half_ulp(x),
                f64::exp2((x.log2().floor() as i32 - 8) as f64)
            );
        }
        assert_eq!(bf16_half_ulp(0.0), 0.0);
        assert_eq!(bf16_half_ulp(-1.0), 0.0);

        // logits_compare returns Err instead of panicking when step >= rules.logits_max.len().
        let short_rules = rules(1, (0.1, 1.5), (0.1, 1.5), (1.5, 2.5));
        let r = Reference {
            input: vec![0],
            greedy: vec![0, 0],
            margins: vec![1.0, 1.0],
            logits: vec![2.0, 1.0, 2.0, 1.0],
        };
        assert!(logits_compare(&[2.0, 1.0], &r, 1, 2, 0, &short_rules).is_err());
        Ok(())
    }
}
