use anyhow::{Result, ensure};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};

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

pub(crate) fn ensure_pair<A, B>(cell: &str, candidate: &[A], reference: &[B]) -> Result<()> {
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

#[cfg(test)]
mod tests;
