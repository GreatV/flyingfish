//! Complex FFT in F32 (twiddles from F64): recursive mixed-radix Cooley-Tukey over factors 2, 3
//! and 5, Bluestein's chirp-z for any other remaining length. `resample` is
//! `scipy.signal.resample` along axis 0 for real input.
use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    fn scale(self, s: f32) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
}

/// `exp(sign * 2 pi i * j / n)`, computed in F64.
fn twiddle(j: usize, n: usize, sign: f64) -> Complex {
    let angle = sign * 2.0 * std::f64::consts::PI * (j % n) as f64 / n as f64;
    Complex {
        re: angle.cos() as f32,
        im: angle.sin() as f32,
    }
}

/// Unnormalised DFT `X_k = sum_j x_j exp(sign * 2 pi i j k / n)`.
fn fft(x: &[Complex], sign: f64) -> Vec<Complex> {
    let n = x.len();
    if n <= 1 {
        return x.to_vec();
    }
    let Some(p) = [2, 3, 5].into_iter().find(|p| n.is_multiple_of(*p)) else {
        return bluestein(x, sign);
    };
    let m = n / p;
    let subs: Vec<Vec<Complex>> = (0..p)
        .map(|r| {
            let part: Vec<Complex> = (0..m).map(|j| x[j * p + r]).collect();
            fft(&part, sign)
        })
        .collect();
    let mut out = vec![Complex::default(); n];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut sum = Complex::default();
        for (r, sub) in subs.iter().enumerate() {
            sum = sum.add(sub[k % m].mul(twiddle(r * k, n, sign)));
        }
        *slot = sum;
    }
    out
}

/// Chirp-z: `X_k = w_k * sum_j (x_j w_j) conj(w_{k-j})`, `w_j = exp(sign * pi i j^2 / n)`, by a
/// power-of-two circular convolution.
fn bluestein(x: &[Complex], sign: f64) -> Vec<Complex> {
    let n = x.len();
    let chirp: Vec<Complex> = (0..n)
        .map(|j| {
            let k = (j as u128 * j as u128 % (2 * n as u128)) as usize;
            let angle = sign * std::f64::consts::PI * k as f64 / n as f64;
            Complex {
                re: angle.cos() as f32,
                im: angle.sin() as f32,
            }
        })
        .collect();
    let size = (2 * n - 1).next_power_of_two();
    let mut a = vec![Complex::default(); size];
    let mut b = vec![Complex::default(); size];
    for j in 0..n {
        a[j] = x[j].mul(chirp[j]);
        b[j] = chirp[j].conj();
        if j > 0 {
            b[size - j] = chirp[j].conj();
        }
    }
    let (fa, fb) = (fft(&a, -1.0), fft(&b, -1.0));
    let product: Vec<Complex> = fa.iter().zip(&fb).map(|(&p, &q)| p.mul(q)).collect();
    let conv = fft(&product, 1.0);
    let inv = 1.0 / size as f32;
    (0..n).map(|k| chirp[k].mul(conv[k].scale(inv))).collect()
}

/// `scipy.signal.resample(x, num)` along axis 0 of real `x` `[rows, channels]` (row-major):
/// per channel `X = rfft(x)`; `Y[0..=min(num, rows) / 2] = X[..]`; when that length is even the
/// Nyquist bin is doubled on downsampling and halved on upsampling; `y = irfft(Y, num) * num /
/// rows`, the DC and Nyquist bins entering `irfft` by their real parts.
pub fn resample(x: &[f32], channels: usize, num: usize) -> Result<Vec<f32>> {
    ensure!(
        channels > 0 && x.len().is_multiple_of(channels) && num > 0,
        "resample of {} values over {channels} channels to {num}",
        x.len()
    );
    let rows = x.len() / channels;
    ensure!(rows > 0, "resample of an empty signal");
    let n = rows.min(num);
    let nyquist = n / 2;
    let mut out = vec![0f32; num * channels];
    for c in 0..channels {
        let column: Vec<Complex> = (0..rows)
            .map(|r| Complex {
                re: x[r * channels + c],
                im: 0.0,
            })
            .collect();
        let spectrum = fft(&column, -1.0);
        let mut y = vec![Complex::default(); num / 2 + 1];
        y[..=nyquist].copy_from_slice(&spectrum[..=nyquist]);
        if n.is_multiple_of(2) {
            if num < rows {
                y[nyquist] = y[nyquist].scale(2.0);
            } else if rows < num {
                y[nyquist] = y[nyquist].scale(0.5);
            }
        }
        let mut full = vec![Complex::default(); num];
        full[0] = Complex {
            re: y[0].re,
            im: 0.0,
        };
        for k in 1..y.len() {
            if 2 * k == num {
                full[k] = Complex {
                    re: y[k].re,
                    im: 0.0,
                };
            } else {
                full[k] = y[k];
                full[num - k] = y[k].conj();
            }
        }
        let signal = fft(&full, 1.0);
        let scale = 1.0 / num as f32;
        let ratio = num as f32 / rows as f32;
        for (r, v) in signal.iter().enumerate() {
            out[r * channels + c] = v.re * scale * ratio;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `scipy.signal.resample` for real input by direct F64 DFTs.
    fn direct(x: &[f64], num: usize) -> Vec<f64> {
        let rows = x.len();
        let tau = 2.0 * std::f64::consts::PI;
        let n = rows.min(num);
        let half = n / 2;
        let mut y: Vec<(f64, f64)> = (0..=half)
            .map(|k| {
                x.iter().enumerate().fold((0.0, 0.0), |(re, im), (j, &v)| {
                    let a = -tau * (j * k) as f64 / rows as f64;
                    (re + v * a.cos(), im + v * a.sin())
                })
            })
            .collect();
        if n.is_multiple_of(2) && num < rows {
            y[half] = (2.0 * y[half].0, 2.0 * y[half].1);
        } else if n.is_multiple_of(2) && rows < num {
            y[half] = (0.5 * y[half].0, 0.5 * y[half].1);
        }
        (0..num)
            .map(|t| {
                let mut v = y[0].0;
                for (k, &(re, im)) in y.iter().enumerate().skip(1) {
                    let a = tau * (k * t) as f64 / num as f64;
                    let term = re * a.cos() - im * a.sin();
                    v += if 2 * k == num {
                        re * a.cos()
                    } else {
                        2.0 * term
                    };
                }
                v / num as f64 * num as f64 / rows as f64
            })
            .collect()
    }

    #[test]
    fn resample_matches_the_scipy_definition() -> Result<()> {
        for &(rows, num) in &[
            (60usize, 44usize),
            (90, 46),
            (14, 10),
            (22, 12),
            (21, 14),
            (12, 18),
        ] {
            let signal: Vec<f32> = (0..rows * 2)
                .map(|i| ((i * 7919 + 13) % 97) as f32 / 48.0 - 1.0)
                .collect();
            let got = resample(&signal, 2, num)?;
            for c in 0..2 {
                let column: Vec<f64> = (0..rows).map(|r| f64::from(signal[r * 2 + c])).collect();
                let expected = direct(&column, num);
                let max = expected.iter().fold(0f64, |m, v| m.max(v.abs()));
                for (t, e) in expected.iter().enumerate() {
                    let err = (f64::from(got[t * 2 + c]) - e).abs();
                    ensure!(
                        err <= 1e-4 * max.max(1.0),
                        "rows {rows} num {num} channel {c} sample {t}: {} vs {e}",
                        got[t * 2 + c]
                    );
                }
            }
        }
        Ok(())
    }
}
