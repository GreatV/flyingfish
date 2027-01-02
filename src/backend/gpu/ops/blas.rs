#[cfg(feature = "cuda")]
pub(crate) mod cuda;
#[cfg(feature = "cuda")]
pub(crate) use cuda::*;
#[cfg(feature = "cuda")]
pub use cuda::{Blas, LT_CANDIDATES};

#[cfg(feature = "rocm")]
mod hip;
#[cfg(feature = "rocm")]
pub(crate) use hip::ProjectionPlans;
#[cfg(feature = "rocm")]
pub use hip::{Blas, Choice, Identity};

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) const ROW_INVARIANCE_ROWS_A: usize = 577;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) const ROW_INVARIANCE_ROWS_B: usize = 317;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) const ROW_INVARIANCE_OFF_A: usize = 269;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) const ROW_INVARIANCE_OFF_B: usize = 36;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) const ROW_INVARIANCE_CHECK_ROWS: usize = 64;

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) trait InvarianceElement:
    crate::backend::gpu::DeviceRepr + crate::backend::gpu::ValidAsZeroBits + Copy
{
    fn all_finite(values: &[Self], fp16: bool) -> bool;
    fn is_nonzero_value(self, fp16: bool) -> bool;
    fn bit_eq(self, other: Self) -> bool;
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl InvarianceElement for f32 {
    fn all_finite(values: &[Self], _fp16: bool) -> bool {
        values.iter().all(|v| v.is_finite())
    }

    fn is_nonzero_value(self, _fp16: bool) -> bool {
        self != 0.0
    }

    fn bit_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl InvarianceElement for half::bf16 {
    fn all_finite(values: &[Self], fp16: bool) -> bool {
        crate::format::tensors::first_nonfinite_half(values, fp16).is_none()
    }

    fn is_nonzero_value(self, fp16: bool) -> bool {
        if fp16 {
            half::f16::from_bits(self.to_bits()).to_f32() != 0.0
        } else {
            self.to_f32() != 0.0
        }
    }

    fn bit_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn encode_probe_half(value: f32, fp16: bool) -> half::bf16 {
    if fp16 {
        half::bf16::from_bits(half::f16::from_f32(value).to_bits())
    } else {
        half::bf16::from_f32(value)
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn row_invariance_half_scaled(seed: u32, len: usize, fp16: bool, exp_bias: i32) -> Vec<half::bf16> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let exp_shift = ((state >> 28) & 7) as i32 - 5 + exp_bias;
        let mant = 1.0f32 + ((state >> 16) & 0x7f) as f32 / 128.0f32;
        let sign = if (state & 0x8000_0000) != 0 {
            -1.0f32
        } else {
            1.0f32
        };
        let value = sign * mant * 2f32.powi(exp_shift);
        out.push(encode_probe_half(value, fp16));
    }
    out
}

/// Deterministic wide-exponent stored-half values (`2^-5 .. 8`, finite in both BF16 and FP16).
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn row_invariance_half(seed: u32, len: usize, fp16: bool) -> Vec<half::bf16> {
    row_invariance_half_scaled(seed, len, fp16, 0)
}

/// Four disjoint K-cancellation anchor blocks (`±32`, peak partial sum `<= 2^15 < FP16_MAX`) over
/// a `2^-8`-scaled wide-exponent background (`2^-13 .. 2^-5`), leaving at least `input / 2`
/// background elements so any K-order change shifts FP32 rounding by multiple half ULPs.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn row_invariance_inputs(
    fp16: bool,
    output: usize,
    input: usize,
    [rows_a, rows_b]: [usize; 2],
) -> (Vec<half::bf16>, Vec<half::bf16>, Vec<half::bf16>) {
    let block_nz = std::num::NonZeroUsize::new((input / 8).min(32));
    let exp_bias = if block_nz.is_some() { -8 } else { 0 };
    let mut w_host = row_invariance_half_scaled(0x9E37_79B9, output * input, fp16, exp_bias);
    let mut xa_host = row_invariance_half_scaled(0x85EB_CA6B, rows_a * input, fp16, exp_bias);
    let mut xb_host = row_invariance_half_scaled(0xC2B2_AE35, rows_b * input, fp16, exp_bias);
    if let Some(block_nz) = block_nz {
        let block = block_nz.get();
        let big = encode_probe_half(32.0, fp16);
        let neg_big = encode_probe_half(-32.0, fp16);
        let zero = encode_probe_half(0.0, fp16);
        let quarter = ((input / 4) / block_nz).max(2);
        let anchors = [
            0usize,
            block,
            (4 * block).min(quarter * block),
            ((input / 2) / block_nz) * block,
        ];
        for &anchor in &anchors {
            for row in 0..rows_a {
                xa_host[row * input + anchor..row * input + anchor + block].fill(big);
            }
            for row in 0..rows_b {
                xb_host[row * input + anchor..row * input + anchor + block].fill(big);
            }
        }
        const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        for col in 0..output {
            let base = col * input;
            for &anchor in &anchors {
                w_host[base + anchor..base + anchor + block].fill(zero);
            }
            let (pos, neg) = PAIRS[col % PAIRS.len()];
            w_host[base + anchors[pos]..base + anchors[pos] + block].fill(big);
            w_host[base + anchors[neg]..base + anchors[neg] + block].fill(neg_big);
        }
    }
    if rows_b > 0 {
        let src = ROW_INVARIANCE_OFF_A * input
            ..(ROW_INVARIANCE_OFF_A + ROW_INVARIANCE_CHECK_ROWS) * input;
        let dst = ROW_INVARIANCE_OFF_B * input
            ..(ROW_INVARIANCE_OFF_B + ROW_INVARIANCE_CHECK_ROWS) * input;
        xb_host[dst].copy_from_slice(&xa_host[src]);
    }
    (w_host, xa_host, xb_host)
}

/// Setup-time row-offset and row-count bit-invariance probe shared by CUDA and ROCm BLAS.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) struct RowInvarianceProbe<Y> {
    weight: crate::backend::gpu::CudaSlice<half::bf16>,
    x_a: crate::backend::gpu::CudaSlice<half::bf16>,
    x_b: crate::backend::gpu::CudaSlice<half::bf16>,
    y_a: crate::backend::gpu::CudaSlice<Y>,
    y_b: crate::backend::gpu::CudaSlice<Y>,
    output: usize,
    fp16: bool,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl<Y: InvarianceElement> RowInvarianceProbe<Y> {
    pub(crate) fn new(
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        fp16: bool,
        output: usize,
        input: usize,
    ) -> anyhow::Result<Self> {
        let rows = [ROW_INVARIANCE_ROWS_A, ROW_INVARIANCE_ROWS_B];
        let (w_host, xa_host, xb_host) = row_invariance_inputs(fp16, output, input, rows);
        Ok(Self {
            weight: stream.clone_htod(&w_host)?,
            x_a: stream.clone_htod(&xa_host)?,
            x_b: stream.clone_htod(&xb_host)?,
            y_a: stream.alloc_zeros::<Y>(ROW_INVARIANCE_ROWS_A * output)?,
            y_b: stream.alloc_zeros::<Y>(ROW_INVARIANCE_ROWS_B * output)?,
            output,
            fp16,
        })
    }

    pub(crate) fn matches(
        &mut self,
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        mut launch: impl FnMut(usize, [u64; 3]) -> anyhow::Result<()>,
    ) -> anyhow::Result<bool> {
        use crate::backend::gpu::{DevicePtr, DevicePtrMut};
        stream.memset_zeros(&mut self.y_a)?;
        stream.memset_zeros(&mut self.y_b)?;
        {
            let (w_ptr, _gw) = self.weight.device_ptr(stream);
            let (xa_ptr, _gxa) = self.x_a.device_ptr(stream);
            let (xb_ptr, _gxb) = self.x_b.device_ptr(stream);
            let (ya_ptr, _gya) = self.y_a.device_ptr_mut(stream);
            let (yb_ptr, _gyb) = self.y_b.device_ptr_mut(stream);
            launch(ROW_INVARIANCE_ROWS_A, [w_ptr, xa_ptr, ya_ptr])?;
            launch(ROW_INVARIANCE_ROWS_B, [w_ptr, xb_ptr, yb_ptr])?;
        }
        let len = ROW_INVARIANCE_CHECK_ROWS * self.output;
        let a =
            stream.clone_dtoh(&self.y_a.slice(
                ROW_INVARIANCE_OFF_A * self.output..ROW_INVARIANCE_OFF_A * self.output + len,
            ))?;
        let b =
            stream.clone_dtoh(&self.y_b.slice(
                ROW_INVARIANCE_OFF_B * self.output..ROW_INVARIANCE_OFF_B * self.output + len,
            ))?;
        let all_finite = Y::all_finite(&a, self.fp16);
        let nonzero = a.iter().any(|v| v.is_nonzero_value(self.fp16));
        let bit_equal = a.iter().zip(b.iter()).all(|(&x, &y)| x.bit_eq(y));
        Ok(all_finite && nonzero && bit_equal)
    }
}

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
mod probe_tests {
    use super::*;

    fn decode(v: half::bf16, fp16: bool) -> f32 {
        if fp16 {
            half::f16::from_bits(v.to_bits()).to_f32()
        } else {
            v.to_f32()
        }
    }

    #[test]
    fn row_invariance_probe_inputs_are_finite_and_sensitive_to_k_order() {
        for fp16 in [false, true] {
            for input in [8usize, 16, 64, 128, 1024] {
                let output = 6usize;
                let rows = [ROW_INVARIANCE_ROWS_A, ROW_INVARIANCE_ROWS_B];
                let (w, xa, xb) = row_invariance_inputs(fp16, output, input, rows);
                assert!(half::bf16::all_finite(&w, fp16));
                assert!(half::bf16::all_finite(&xa, fp16));
                assert_eq!(
                    &xa[ROW_INVARIANCE_OFF_A * input
                        ..(ROW_INVARIANCE_OFF_A + ROW_INVARIANCE_CHECK_ROWS) * input],
                    &xb[ROW_INVARIANCE_OFF_B * input
                        ..(ROW_INVARIANCE_OFF_B + ROW_INVARIANCE_CHECK_ROWS) * input]
                );
                let mut diffs = 0usize;
                let mut nonzero = 0usize;
                for col in 0..output {
                    let w_col = &w[col * input..(col + 1) * input];
                    let x_row =
                        &xa[ROW_INVARIANCE_OFF_A * input..(ROW_INVARIANCE_OFF_A + 1) * input];
                    let mut fwd = 0.0f32;
                    for k in 0..input {
                        fwd += decode(w_col[k], fp16) * decode(x_row[k], fp16);
                    }
                    let mut rev = 0.0f32;
                    for k in (0..input).rev() {
                        rev += decode(w_col[k], fp16) * decode(x_row[k], fp16);
                    }
                    let ef = encode_probe_half(fwd, fp16);
                    let er = encode_probe_half(rev, fp16);
                    assert!(half::bf16::all_finite(&[ef, er], fp16));
                    if ef.is_nonzero_value(fp16) {
                        nonzero += 1;
                    }
                    if !ef.bit_eq(er) {
                        diffs += 1;
                    }
                }
                assert!(
                    nonzero > 0,
                    "fp16={fp16} input={input} produced zero outputs"
                );
                assert!(
                    diffs > 0,
                    "fp16={fp16} input={input} failed to detect reversed K order"
                );
            }
        }
    }
}
