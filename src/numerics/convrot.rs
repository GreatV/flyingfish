//! Int8 linear with a block-diagonal regular Hadamard rotate-quant prologue.
//! `y = bf16((q(x R) @ qweight^T) * s_x * wscale)`, int32 products.
//! `R` is `kron(H4 / 2, ...)` of `group` (a power of 4).
//! Below [`TENSOR_CORE_ROWS`], `x` is f32 cast to bf16, each rotated group is an f32 dot rounded
//! back to bf16, `s_x = max(|xR|, 1e-12) / 127`, and `q` is ties-to-even of `xR / s_x`.
//! At [`TENSOR_CORE_ROWS`] and above, `x` is bf16. The fused device kernel computes the Radix-4
//! regular Hadamard transform in f32 round-to-nearest (register-resident up to `group = 256`,
//! shared-memory staged above) and quantizes `q = rint(xR * (1/s_x))` in one pass with no
//! intermediate f32 rotation buffer in global memory.
//! The int8 product is `mma.m16n8k32` on a 128×256×64 tile, 512 threads, 49,152 or 61,440 bytes dynamic smem.
//! [`linear`] is the below-[`TENSOR_CORE_ROWS`] form.
use anyhow::{Result, ensure};
use half::bf16;

/// Row count where the device path switches to `mma.m16n8k16`.
pub const TENSOR_CORE_ROWS: usize = 17;

pub(crate) const H4: [[i32; 4]; 4] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]];

/// Entry of the regular Hadamard of `group`. `group` is a power of 4 and at least 4.
pub(crate) fn hadamard(group: usize, row: usize, col: usize) -> f32 {
    let mut sign = 1i32;
    let mut scale = 1.0f32;
    let mut n = group;
    let mut row = row;
    let mut col = col;
    while n > 1 {
        n /= 4;
        let rb = row / n;
        let cb = col / n;
        row %= n;
        col %= n;
        sign *= H4[rb][cb];
        scale *= 0.5;
    }
    (sign as f32) * scale
}

pub(crate) fn power_of_four(group: usize) -> bool {
    group >= 4 && group.is_power_of_two() && group.trailing_zeros().is_multiple_of(2)
}

/// `[rows, k]` f32 activation to per-row int8 codes and `s_x`.
fn rotate_quant(x: &[f32], k: usize, group: usize) -> Result<(Vec<i8>, Vec<f32>)> {
    ensure!(
        k > 0 && x.len().is_multiple_of(k),
        "convrot activation shape"
    );
    ensure!(
        power_of_four(group) && k.is_multiple_of(group),
        "convrot group {group} does not divide {k}"
    );
    ensure!(x.iter().all(|v| v.is_finite()), "convrot activation");
    let rows = x.len() / k;
    let mut codes = vec![0i8; rows * k];
    let mut scales = vec![0.0f32; rows];
    for row in 0..rows {
        let src = &x[row * k..(row + 1) * k];
        let mut xr = vec![bf16::ZERO; k];
        for start in (0..k).step_by(group) {
            for col in 0..group {
                let mut sum = 0.0f32;
                for i in 0..group {
                    let value = bf16::from_f32(src[start + i]).to_f32();
                    sum += value * hadamard(group, i, col);
                }
                xr[start + col] = bf16::from_f32(sum);
            }
        }
        let mut peak = 0.0f32;
        for value in &xr {
            peak = peak.max(value.to_f32().abs());
        }
        let scale = peak.max(1e-12) / 127.0;
        scales[row] = scale;
        for (i, value) in xr.iter().enumerate() {
            let quantized = (value.to_f32() / scale)
                .round_ties_even()
                .clamp(-127.0, 127.0);
            codes[row * k + i] = quantized as i8;
        }
    }
    Ok((codes, scales))
}

pub(crate) fn write_product_row(
    xq: &[i8],
    qweight: &[i8],
    k: usize,
    sx: f32,
    wscale: &[f32],
    dst: &mut [bf16],
) {
    for (col, dst) in dst.iter_mut().enumerate() {
        let weight = &qweight[col * k..(col + 1) * k];
        let mut acc = 0i32;
        for (a, b) in xq.iter().zip(weight) {
            acc += i32::from(*a) * i32::from(*b);
        }
        *dst = bf16::from_f32(acc as f32 * sx * wscale[col]);
    }
}

pub(crate) fn int8_product(
    codes: &[i8],
    scales: &[f32],
    k: usize,
    qweight: &[i8],
    n: usize,
    wscale: &[f32],
) -> Result<Vec<bf16>> {
    let rows = scales.len();
    ensure!(
        codes.len() == rows * k && qweight.len() == n * k && wscale.len() == n && n > 0,
        "convrot product shape"
    );
    ensure!(wscale.iter().all(|v| v.is_finite()), "convrot wscale");
    let mut y = vec![bf16::ZERO; rows * n];
    for row in 0..rows {
        write_product_row(
            &codes[row * k..(row + 1) * k],
            qweight,
            k,
            scales[row],
            wscale,
            &mut y[row * n..(row + 1) * n],
        );
    }
    Ok(y)
}

/// `x` is `[rows, k]` f32. `qweight` is `[n, k]` i8. `wscale` is `[n]` f32.
/// Rows at or above [`TENSOR_CORE_ROWS`] are the device kernel.
pub fn linear(
    x: &[f32],
    k: usize,
    group: usize,
    qweight: &[i8],
    n: usize,
    wscale: &[f32],
) -> Result<Vec<bf16>> {
    ensure!(
        k > 0 && x.len().is_multiple_of(k),
        "convrot activation shape"
    );
    ensure!(
        x.len() / k < TENSOR_CORE_ROWS,
        "convrot rows are the tensor-core path"
    );
    let (codes, scales) = rotate_quant(x, k, group)?;
    int8_product(&codes, &scales, k, qweight, n, wscale)
}

#[cfg(test)]
pub(crate) mod tests;
