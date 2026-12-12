use half::bf16;

pub(crate) fn pattern_075(seed: usize, phase: f64) -> f64 {
    (seed as f64 * 0.6180339887498949 + phase).sin() * 0.75
}

pub(crate) fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MhcOracle {
    pub(crate) mult: usize,
    pub(crate) hidden: usize,
    pub(crate) iters: usize,
    pub(crate) eps: f64,
    pub(crate) norm_eps: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MhcMixes {
    pub(crate) pre: Vec<f64>,
    pub(crate) post: Vec<f64>,
    pub(crate) comb: Vec<f64>,
}

impl MhcOracle {
    pub(crate) fn normalize_rows(matrix: &mut [Vec<f64>], eps: f64) {
        for row in matrix.iter_mut() {
            let sum: f64 = row.iter().sum();
            for value in row.iter_mut() {
                *value /= sum + eps;
            }
        }
    }

    pub(crate) fn normalize_columns(matrix: &mut [Vec<f64>], eps: f64) {
        let mut columns: Vec<Vec<f64>> = (0..matrix.len())
            .map(|k| matrix.iter().map(|row| row[k]).collect())
            .collect();
        for column in &mut columns {
            let sum: f64 = column.iter().sum();
            for value in column.iter_mut() {
                *value /= sum + eps;
            }
        }
        for (j, row) in matrix.iter_mut().enumerate() {
            for (k, value) in row.iter_mut().enumerate() {
                *value = columns[k][j];
            }
        }
    }

    pub(crate) fn mixes_f64(
        &self,
        stream: &[f64],
        fn_w: &[f32],
        base: &[f32],
        scale: &[f32],
    ) -> MhcMixes {
        let n = self.mult * self.hidden;
        let sumsq: f64 = stream.iter().map(|v| v * v).sum();
        let rsqrt = 1.0 / (sumsq / n as f64 + self.norm_eps).sqrt();
        let rows = (2 + self.mult) * self.mult;
        let mut m = vec![0.0f64; rows];
        for (c, value) in m.iter_mut().enumerate() {
            let row = &fn_w[c * n..(c + 1) * n];
            let acc: f64 = row.iter().zip(stream).map(|(w, v)| f64::from(*w) * v).sum();
            *value = acc * rsqrt;
        }
        let pre: Vec<f64> = (0..self.mult)
            .map(|j| sigmoid(m[j] * f64::from(scale[0]) + f64::from(base[j])) + self.eps)
            .collect();
        let post: Vec<f64> = (0..self.mult)
            .map(|j| {
                2.0 * sigmoid(
                    m[self.mult + j] * f64::from(scale[1]) + f64::from(base[self.mult + j]),
                )
            })
            .collect();
        let mut matrix: Vec<Vec<f64>> = (0..self.mult)
            .map(|j| {
                (0..self.mult)
                    .map(|k| {
                        let c = 2 * self.mult + j * self.mult + k;
                        m[c] * f64::from(scale[2]) + f64::from(base[c])
                    })
                    .collect()
            })
            .collect();
        for row in &mut matrix {
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0f64;
            for value in row.iter_mut() {
                *value = (*value - max).exp();
                sum += *value;
            }
            for value in row.iter_mut() {
                *value = *value / sum + self.eps;
            }
        }
        Self::normalize_columns(&mut matrix, self.eps);
        for _ in 1..self.iters {
            Self::normalize_rows(&mut matrix, self.eps);
            Self::normalize_columns(&mut matrix, self.eps);
        }
        MhcMixes {
            pre,
            post,
            comb: matrix.into_iter().flatten().collect(),
        }
    }

    pub(crate) fn mixes(
        &self,
        stream: &[bf16],
        fn_w: &[f32],
        base: &[f32],
        scale: &[f32],
    ) -> MhcMixes {
        let x: Vec<f64> = stream.iter().map(|v| f64::from(v.to_f32())).collect();
        self.mixes_f64(&x, fn_w, base, scale)
    }

    pub(crate) fn collapse_f64(&self, stream: &[f64], pre: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; self.hidden];
        for (h, value) in out.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (j, p) in pre.iter().enumerate() {
                acc += p * stream[j * self.hidden + h];
            }
            *value = acc;
        }
        out
    }

    pub(crate) fn collapse(&self, stream: &[bf16], pre: &[f64]) -> Vec<bf16> {
        let x: Vec<f64> = stream.iter().map(|v| f64::from(v.to_f32())).collect();
        self.collapse_f64(&x, pre)
            .into_iter()
            .map(|acc| bf16::from_f32(acc as f32))
            .collect()
    }
}
