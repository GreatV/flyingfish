//! Published E4M3 codes and the W8A16 effective-weight rounding contract.
//! Format: NVIDIA CUDA 13.0 Math API, __nv_fp8_e4m3 (bias 7; no infinity).
use half::bf16;
use safetensors::Dtype;

/// Row-major scales for a published `[N, K]` FP8 weight.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fp8BlockScale {
    block: [u32; 2],
    dtype: Dtype,
}

impl Fp8BlockScale {
    pub fn new(block: [u32; 2], dtype: Dtype) -> anyhow::Result<Self> {
        anyhow::ensure!(block.iter().all(|&v| v > 0), "zero FP8 scale block extent");
        anyhow::ensure!(
            matches!(dtype, Dtype::BF16 | Dtype::F32 | Dtype::F8_E8M0),
            "unsupported FP8 block scale dtype {dtype:?}"
        );
        Ok(Self { block, dtype })
    }

    pub fn block(self) -> [u32; 2] {
        self.block
    }

    pub fn dtype(self) -> Dtype {
        self.dtype
    }

    pub fn scale_shape(self, n: u32, k: u32) -> [usize; 2] {
        [
            n.div_ceil(self.block[0]) as usize,
            k.div_ceil(self.block[1]) as usize,
        ]
    }

    pub fn scale_bytes(self, n: u32, k: u32) -> anyhow::Result<usize> {
        use anyhow::Context;
        anyhow::ensure!(n > 0 && k > 0, "empty FP8 weight extent");
        self.scale_shape(n, k)
            .into_iter()
            .try_fold(self.dtype.bitsize() / 8, |bytes, extent| {
                bytes.checked_mul(extent)
            })
            .context("FP8 block scale byte extent overflow")
    }

    pub fn validate_scale(
        self,
        n: u32,
        k: u32,
        dtype: Dtype,
        shape: &[usize],
        bytes: usize,
    ) -> anyhow::Result<()> {
        let expected_bytes = self.scale_bytes(n, k)?;
        anyhow::ensure!(
            dtype == self.dtype && shape == self.scale_shape(n, k) && bytes == expected_bytes,
            "FP8 block scale mismatch: weight=[{n},{k}] block={:?} expected_dtype={:?} expected_shape={:?} expected_bytes={expected_bytes} got_dtype={dtype:?} got_shape={shape:?} got_bytes={bytes}",
            self.block,
            self.dtype,
            self.scale_shape(n, k),
        );
        Ok(())
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn validate_fp16_rows(
    name: &str,
    codes: &[u8],
    scales: &[u8],
    columns: usize,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        columns > 0
            && !codes.is_empty()
            && codes.len().is_multiple_of(columns)
            && scales.len().is_multiple_of(2)
            && scales.len() / 2 == codes.len() / columns,
        "{name} has inconsistent per-channel scales or FP8 row width"
    );
    for (row, (codes, scale)) in codes
        .chunks_exact(columns)
        .zip(scales.as_chunks::<2>().0)
        .enumerate()
    {
        let scale = bf16::from_le_bytes(*scale).to_f32();
        let largest = codes.iter().fold(0, |max, code| max.max(code & 0x7f));
        let peak = decode_e4m3(largest) * scale;
        anyhow::ensure!(
            peak.is_finite() && peak.abs() <= 65504.0,
            "{name} row {row} exceeds finite FP16 range (E4M3 magnitude {largest:#04x}, BF16 scale {scale})"
        );
    }
    Ok(())
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn validate_fp16_blocks(
    name: &str,
    codes: &[u8],
    scales: &[u8],
    shape: [usize; 2],
    block: [usize; 2],
) -> anyhow::Result<()> {
    let [rows, cols] = shape;
    let [bh, bw] = block;
    let nb = rows.div_ceil(bh);
    let kb = cols.div_ceil(bw);
    anyhow::ensure!(
        rows > 0
            && cols > 0
            && bh > 0
            && bw > 0
            && codes.len() == rows * cols
            && scales.len() == nb * kb * 2,
        "{name} has inconsistent block-FP8 codes or BF16 scales"
    );
    if let Some(pos) = codes.iter().position(|&c| (c & 0x7f) == 0x7f) {
        anyhow::bail!("{name} contains E4M3 NaN at flat index {pos}");
    }
    let scale_words = scales.as_chunks::<2>().0;
    for br in 0..nb {
        let r0 = br * bh;
        let r1 = (r0 + bh).min(rows);
        for bc in 0..kb {
            let scale_bf16 = bf16::from_le_bytes(scale_words[br * kb + bc]);
            let scale = scale_bf16.to_f32();
            anyhow::ensure!(
                scale.is_finite(),
                "{name} block [{br},{bc}] has non-finite BF16 scale {scale}"
            );
            if bf16::from_f32(448.0 * scale.abs()).to_f32() <= 65504.0 {
                continue;
            }
            let c0 = bc * bw;
            let c1 = (c0 + bw).min(cols);
            let mut largest = 0u8;
            for r in r0..r1 {
                for &code in &codes[r * cols + c0..r * cols + c1] {
                    largest = largest.max(code & 0x7f);
                }
            }
            let peak = effective_weight(largest, scale_bf16).to_f32();
            anyhow::ensure!(
                peak.is_finite() && peak.abs() <= 65504.0,
                "{name} block [{br},{bc}] exceeds finite FP16 range (E4M3 magnitude {largest:#04x}, BF16 scale {scale})"
            );
        }
    }
    Ok(())
}

pub fn decode_e4m3(code: u8) -> f32 {
    const E4M3_F32_BITS: [u32; 256] = {
        const SUBNORMAL: [u32; 8] = [
            0,
            118 << 23,
            119 << 23,
            (119 << 23) | (1 << 22),
            120 << 23,
            (120 << 23) | (1 << 21),
            (120 << 23) | (2 << 21),
            (120 << 23) | (3 << 21),
        ];
        let mut table = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let sign = ((i as u32) & 0x80) << 24;
            let magnitude = (i as u32) & 0x7f;
            table[i] = if magnitude == 0x7f {
                sign | 0x7fc0_0000
            } else {
                let exponent = magnitude >> 3;
                let mantissa = magnitude & 7;
                if exponent == 0 {
                    sign | SUBNORMAL[mantissa as usize]
                } else {
                    sign | ((exponent + 120) << 23) | (mantissa << 20)
                }
            };
            i += 1;
        }
        table
    };
    f32::from_bits(E4M3_F32_BITS[code as usize])
}

/// E4M3 code of a value in [-448, 448], round-to-nearest-even with SATFINITE clamping.
pub fn encode_e4m3(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) & 1) as u8;
    let magnitude = bits & 0x7FFF_FFFF;
    if magnitude > 0x7F80_0000 {
        return (sign << 7) | 0x7F;
    }
    if magnitude == 0 {
        return sign << 7;
    }
    let exponent = ((magnitude >> 23) & 0xFF) as i32 - 127;
    let mantissa = magnitude & 0x7F_FFFF;
    if exponent < -6 {
        // The E4M3 subnormal grid is m/512.
        let scaled = f64::from(value.abs()) * 512.0;
        let mut m = scaled.floor() as u64;
        let fraction = scaled - m as f64;
        if fraction > 0.5 || (fraction == 0.5 && (m & 1) == 1) {
            m += 1;
        }
        if m >= 8 {
            return (sign << 7) | 0x08;
        }
        return (sign << 7) | m as u8;
    }
    let mut e = exponent + 7;
    let mut m = mantissa >> 20;
    let rest = mantissa & 0xF_FFFF;
    if rest > 0x8_0000 || (rest == 0x8_0000 && (m & 1) == 1) {
        m += 1;
        if m == 8 {
            m = 0;
            e += 1;
        }
    }
    if e > 15 || (e == 15 && m == 7) {
        return (sign << 7) | 0x7E;
    }
    (sign << 7) | ((e as u8) << 3) | m as u8
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn decode_e2m1(code: u8) -> f32 {
    let magnitude = match code & 7 {
        0 => return 0.0f32,
        1 => 0.5f32,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        _ => 6.0,
    };
    f32::from_bits(magnitude.to_bits() | (u32::from(code & 8) << 28))
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn check_nvfp4_f16_range(
    stem: &str,
    packed: &[u8],
    scales: &[u8],
    global: f32,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        global.is_finite(),
        "nonfinite NVFP4 global scale {stem}.weight_scale_2"
    );
    anyhow::ensure!(
        scales.len().checked_mul(8) == Some(packed.len()),
        "invalid NVFP4 group extent for {stem}.weight"
    );
    // Every E4M3 scale byte also receives the native upload finiteness check.
    if global.abs() * 448.0 * 6.0 <= 65504.0 {
        return Ok(());
    }
    for (group, (&scale, bytes)) in scales.iter().zip(packed.as_chunks::<8>().0).enumerate() {
        anyhow::ensure!(
            scale & 0x7f != 0x7f,
            "nonfinite {stem}.weight_scale group {group}"
        );
        let factor = decode_e4m3(scale) * global;
        anyhow::ensure!(
            factor.is_finite(),
            "nonfinite {stem}.weight_scale × {stem}.weight_scale_2 at group {group}"
        );
        if factor.abs() * 6.0 <= 65504.0 {
            continue;
        }
        for &byte in bytes {
            for code in [byte & 15, byte >> 4] {
                let value = decode_e2m1(code) * factor;
                anyhow::ensure!(
                    half::f16::from_f32(value).is_finite(),
                    "NVFP4 weight outside FP16 range in {stem}.weight group {group}"
                );
            }
        }
    }
    Ok(())
}

pub fn effective_weight(code: u8, scale: bf16) -> bf16 {
    bf16::from_f32(decode_e4m3(code) * scale.to_f32())
}

#[cfg(test)]
pub(crate) fn nvfp4_effective_weight(code: u8, block_scale: u8, global_scale: f32) -> bf16 {
    bf16::from_f32(decode_e2m1(code) * (decode_e4m3(block_scale) * global_scale))
}

/// Scale layout of a published FP8 linear weight.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fp8ScaleLayout {
    Block(Fp8BlockScale),
    /// BF16 `[N, 1]`: one scale per output channel.
    PerChannel,
}

impl Fp8ScaleLayout {
    pub fn block_scale(self) -> Option<Fp8BlockScale> {
        match self {
            Self::Block(descriptor) => Some(descriptor),
            Self::PerChannel => None,
        }
    }

    pub fn scale_dtype(self) -> Dtype {
        self.block_scale()
            .map_or(Dtype::BF16, |block| block.dtype())
    }

    /// Stored scale extent for one `[n, k]` weight.
    pub fn scale_shape(self, n: u32, k: u32) -> [usize; 2] {
        match self {
            Self::Block(descriptor) => descriptor.scale_shape(n, k),
            Self::PerChannel => [n as usize, 1],
        }
    }

    /// Checkpoint tensor suffix of the scale beside `...weight`.
    pub fn scale_suffix(self) -> &'static str {
        match self {
            Self::Block(_) => "weight_scale_inv",
            Self::PerChannel => "weight_scale",
        }
    }
}

#[cfg(test)]
pub(crate) fn fake_quant_reference(x: &[bf16]) -> anyhow::Result<(bf16, Vec<u8>, Vec<bf16>)> {
    let values: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    fake_quant_reference_f32(&values)
}

#[cfg(test)]
pub(crate) fn fake_quant_reference_f32(x: &[f32]) -> anyhow::Result<(bf16, Vec<u8>, Vec<bf16>)> {
    anyhow::ensure!(
        !x.is_empty() && x.iter().all(|v| v.is_finite()),
        "invalid E4M3 reference row"
    );
    let amax = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let scale = bf16::from_f32(amax / 448.0);
    let scale = if scale == bf16::ZERO {
        bf16::EPSILON
    } else {
        scale
    };
    let codes = x
        .iter()
        .map(|&v| {
            let value = bf16::from_f32(v / scale.to_f32()).to_f32();
            let magnitude = value.abs().min(448.0);
            let mut low = 0u8;
            let mut high = 126u8;
            while low < high {
                let middle = low + (high - low) / 2;
                if decode_e4m3(middle) < magnitude {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            let upper = low;
            let lower = upper.saturating_sub(1);
            let dl = magnitude - decode_e4m3(lower);
            let du = decode_e4m3(upper) - magnitude;
            let code = if dl < du || (dl == du && lower & 1 == 0) {
                lower
            } else {
                upper
            };
            code | ((value.to_bits() >> 24) as u8 & 128)
        })
        .collect::<Vec<_>>();
    let fake = codes
        .iter()
        .map(|&code| effective_weight(code, scale))
        .collect();
    Ok((scale, codes, fake))
}

/// The parts the per-channel GEMV of one row sums the row's `k` columns in: four when the rows leave
/// fewer than 8 warps an SM, each with one tile of 512 codes and its activations, 1536 bytes, in
/// flight, and each part is whole tiles of 512 columns; one otherwise.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn gemv_splits(n: usize, k: usize, sms: usize) -> usize {
    if n < 8 * sms && k.is_multiple_of(2048) {
        4
    } else {
        1
    }
}

/// The per-channel GEMV's accumulators in their order of summing for one row of activations: the
/// `splits` parts of the columns, each a warp's sums as the kernel adds them, then
/// ((p0 + p1) + (p2 + p3)) of the parts.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn gemv_reference_f32(
    weight: &[bf16],
    x: &[bf16],
    k: usize,
    splits: usize,
) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(
        k > 0
            && (splits == 1 || splits == 4)
            && k.is_multiple_of(splits)
            && weight.len().is_multiple_of(k)
            && x.len() == k,
        "invalid GEMV reference extents"
    );
    let span = k / splits;
    let mut output = Vec::with_capacity(weight.len() / k);
    for row in weight.chunks_exact(k) {
        let mut parts = [0.0f32; 4];
        for (part, sum) in parts.iter_mut().enumerate().take(splits) {
            let first = part * span;
            let mut lanes = [0.0f32; 32];
            for (lane, value) in lanes.iter_mut().enumerate() {
                let mut sums = [0.0f32; 4];
                if span.is_multiple_of(512) {
                    for base in (first..first + span).step_by(512) {
                        for word in 0..4 {
                            let column = base + lane * 16 + word * 4;
                            for (byte, sum) in sums.iter_mut().enumerate() {
                                let input = x[column + byte].to_f32();
                                *sum = row[column + byte].to_f32().mul_add(input, *sum);
                            }
                        }
                    }
                } else {
                    for column in (first + lane..first + span).step_by(32) {
                        sums[0] = row[column].to_f32().mul_add(x[column].to_f32(), sums[0]);
                    }
                }
                *value = (sums[0] + sums[1]) + (sums[2] + sums[3]);
            }
            for shift in [16, 8, 4, 2, 1] {
                let prior = lanes;
                for lane in 0..32 - shift {
                    lanes[lane] += prior[lane + shift];
                }
            }
            *sum = lanes[0];
        }
        output.push(if splits == 1 {
            parts[0]
        } else {
            (parts[0] + parts[1]) + (parts[2] + parts[3])
        });
    }
    Ok(output)
}

#[cfg(all(test, feature = "cuda"))]
pub(crate) fn nvfp4_linear_reference(
    weight: &[bf16],
    x: &[bf16],
    k: usize,
) -> anyhow::Result<Vec<bf16>> {
    anyhow::ensure!(
        k > 0
            && k.is_multiple_of(16)
            && weight.len().is_multiple_of(k)
            && x.len().is_multiple_of(k),
        "invalid NVFP4 linear reference extents"
    );
    let mut output = Vec::with_capacity(x.len() / k * (weight.len() / k));
    for input in x.chunks_exact(k) {
        for row in weight.chunks_exact(k) {
            let mut lanes = [0.0f32; 32];
            for (lane, value) in lanes.iter_mut().enumerate() {
                let mut sums = [0.0f32; 4];
                if k.is_multiple_of(1024) {
                    for base in (0..k).step_by(1024) {
                        let col = base + lane * 32;
                        for word in 0..4 {
                            for (byte, sum) in sums.iter_mut().enumerate() {
                                let lo = col + 8 * word + 2 * byte;
                                let hi = lo + 1;
                                let acc = row[lo].to_f32().mul_add(input[lo].to_f32(), *sum);
                                *sum = row[hi].to_f32().mul_add(input[hi].to_f32(), acc);
                            }
                        }
                    }
                } else {
                    for pair in (lane..k / 2).step_by(32) {
                        let lo = 2 * pair;
                        let hi = lo + 1;
                        let acc = row[lo].to_f32().mul_add(input[lo].to_f32(), sums[0]);
                        sums[0] = row[hi].to_f32().mul_add(input[hi].to_f32(), acc);
                    }
                }
                *value = (sums[0] + sums[1]) + (sums[2] + sums[3]);
            }
            for shift in [16, 8, 4, 2, 1] {
                let prior = lanes;
                for lane in 0..32 - shift {
                    lanes[lane] += prior[lane + shift];
                }
            }
            output.push(bf16::from_f32(lanes[0]));
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests;
