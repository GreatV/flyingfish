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
