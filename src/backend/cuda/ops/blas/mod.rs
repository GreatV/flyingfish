#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub(crate) use cuda::*;
#[cfg(feature = "cuda")]
pub use cuda::{Blas, LT_CANDIDATES};

#[cfg(feature = "rocm")]
mod hip;
#[cfg(feature = "rocm")]
pub use hip::{Blas, Choice, Identity, Implementation};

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
    fn is_finite_value(self) -> bool;
    fn is_nonzero_value(self) -> bool;
    fn bit_eq(self, other: Self) -> bool;
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl InvarianceElement for f32 {
    fn is_finite_value(self) -> bool {
        self.is_finite()
    }

    fn is_nonzero_value(self) -> bool {
        self != 0.0
    }

    fn bit_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl InvarianceElement for half::bf16 {
    fn is_finite_value(self) -> bool {
        self.is_finite()
    }

    fn is_nonzero_value(self) -> bool {
        self.to_f32() != 0.0
    }

    fn bit_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

/// Deterministic wide-exponent stored-half values (`2^-5 .. 8`, finite in both BF16 and FP16).
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn row_invariance_half(seed: u32, len: usize, fp16: bool) -> Vec<half::bf16> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let exp_shift = ((state >> 28) & 7) as i32 - 5;
        let mant = 1.0f32 + ((state >> 16) & 0x7f) as f32 / 128.0f32;
        let sign = if (state & 0x8000_0000) != 0 {
            -1.0f32
        } else {
            1.0f32
        };
        let value = sign * mant * 2f32.powi(exp_shift);
        let encoded = if fp16 {
            half::bf16::from_bits(half::f16::from_f32(value).to_bits())
        } else {
            half::bf16::from_f32(value)
        };
        out.push(encoded);
    }
    out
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
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl<Y: InvarianceElement> RowInvarianceProbe<Y> {
    pub(crate) fn new(
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        fp16: bool,
        output: usize,
        input: usize,
    ) -> anyhow::Result<Self> {
        let w_host = row_invariance_half(0x9E37_79B9, output * input, fp16);
        let xa_host = row_invariance_half(0x85EB_CA6B, ROW_INVARIANCE_ROWS_A * input, fp16);
        let mut xb_host = row_invariance_half(0xC2B2_AE35, ROW_INVARIANCE_ROWS_B * input, fp16);
        let src = ROW_INVARIANCE_OFF_A * input
            ..(ROW_INVARIANCE_OFF_A + ROW_INVARIANCE_CHECK_ROWS) * input;
        let dst = ROW_INVARIANCE_OFF_B * input
            ..(ROW_INVARIANCE_OFF_B + ROW_INVARIANCE_CHECK_ROWS) * input;
        xb_host[dst].copy_from_slice(&xa_host[src]);
        Ok(Self {
            weight: stream.clone_htod(&w_host)?,
            x_a: stream.clone_htod(&xa_host)?,
            x_b: stream.clone_htod(&xb_host)?,
            y_a: stream.alloc_zeros::<Y>(ROW_INVARIANCE_ROWS_A * output)?,
            y_b: stream.alloc_zeros::<Y>(ROW_INVARIANCE_ROWS_B * output)?,
            output,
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
        let all_finite = a.iter().all(|v| v.is_finite_value());
        let nonzero = a.iter().any(|v| v.is_nonzero_value());
        let bit_equal = a.iter().zip(b.iter()).all(|(&x, &y)| x.bit_eq(y));
        Ok(all_finite && nonzero && bit_equal)
    }
}
