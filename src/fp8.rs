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
fn decode_e2m1(code: u8) -> f32 {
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

impl crate::model_spec::LinearFormat {
    pub fn fp8_layout(self) -> Option<Fp8ScaleLayout> {
        match self {
            Self::Bf16 | Self::NvFp4 => None,
            Self::Fp8E4m3Block { block, scale_dtype } => Some(Fp8ScaleLayout::Block(
                Fp8BlockScale::new(block, scale_dtype).expect("invalid FP8 block layout"),
            )),
            Self::Fp8E4m3Channel => Some(Fp8ScaleLayout::PerChannel),
        }
    }
}

#[cfg(test)]
pub(crate) fn fake_quant_reference(x: &[bf16]) -> anyhow::Result<(bf16, Vec<u8>, Vec<bf16>)> {
    anyhow::ensure!(
        !x.is_empty() && x.iter().all(|v| v.is_finite()),
        "invalid E4M3 reference row"
    );
    let amax = x.iter().map(|v| v.to_f32().abs()).fold(0.0f32, f32::max);
    let scale = bf16::from_f32(amax / 448.0);
    let scale = if scale == bf16::ZERO {
        bf16::EPSILON
    } else {
        scale
    };
    let codes = x
        .iter()
        .map(|v| {
            let value = bf16::from_f32(v.to_f32() / scale.to_f32()).to_f32();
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

#[cfg(all(test, feature = "cuda"))]
pub(crate) fn linear_reference(weight: &[bf16], x: &[bf16], k: usize) -> anyhow::Result<Vec<bf16>> {
    Ok(linear_reference_f32(weight, x, k)?
        .into_iter()
        .map(bf16::from_f32)
        .collect())
}

/// The kernels' accumulators in their order of summing, before the stored half's rounding.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn linear_reference_f32(
    weight: &[bf16],
    x: &[bf16],
    k: usize,
) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(
        k > 0 && weight.len().is_multiple_of(k) && x.len().is_multiple_of(k),
        "invalid linear reference extents"
    );
    let mut output = Vec::with_capacity(x.len() / k * (weight.len() / k));
    for input in x.chunks_exact(k) {
        for row in weight.chunks_exact(k) {
            let mut lanes = [0.0f32; 32];
            for (lane, value) in lanes.iter_mut().enumerate() {
                let mut sums = [0.0f32; 4];
                if k.is_multiple_of(1024) {
                    for base in (0..k).step_by(1024) {
                        for word in 0..4 {
                            for byte in 0..4 {
                                let col = base + lane * 16 + word * 4 + byte;
                                sums[byte] =
                                    row[col].to_f32().mul_add(input[col].to_f32(), sums[byte]);
                                let col = col + 512;
                                let index = (byte + 2) & 3;
                                sums[index] =
                                    row[col].to_f32().mul_add(input[col].to_f32(), sums[index]);
                            }
                        }
                    }
                } else {
                    for col in (lane..k).step_by(32) {
                        sums[0] = row[col].to_f32().mul_add(input[col].to_f32(), sums[0]);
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
            output.push(lanes[0]);
        }
    }
    Ok(output)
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

/// The per-channel GEMV of one row in the stored half's rounding.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn gemv_reference(
    weight: &[bf16],
    x: &[bf16],
    k: usize,
    splits: usize,
) -> anyhow::Result<Vec<bf16>> {
    Ok(gemv_reference_f32(weight, x, k, splits)?
        .into_iter()
        .map(bf16::from_f32)
        .collect())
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
mod tests {
    use super::*;

    #[test]
    fn nvfp4_f16_range_checks_actual_codes_when_the_envelope_exceeds_fp16() {
        let name = "projection";
        let codes = [0x22; 8];
        check_nvfp4_f16_range(name, &codes, &[0x38], 65504.0).unwrap();
        for sign in [1.0, -1.0] {
            check_nvfp4_f16_range(name, &codes, &[0x38], sign * 65519.0).unwrap();
            let error = check_nvfp4_f16_range(name, &codes, &[0x38], sign * 65520.0).unwrap_err();
            assert!(error.to_string().contains("projection.weight group"));
        }
        check_nvfp4_f16_range(name, &[0; 8], &[0x7e], 1000.0).unwrap();
        for packed in [0x27, 0x72] {
            let mut bad = codes;
            bad[7] = packed;
            let error = check_nvfp4_f16_range(name, &bad, &[0x38], 11000.0).unwrap_err();
            assert!(error.to_string().contains("projection.weight group"));
        }
        for (scale, global) in [(0x38, f32::NAN), (0x38, f32::INFINITY), (0xff, 65504.0)] {
            let error = check_nvfp4_f16_range(name, &codes, &[scale], global).unwrap_err();
            let tensor = if global.is_finite() {
                "projection.weight_scale group"
            } else {
                "projection.weight_scale_2"
            };
            assert!(error.to_string().contains(tensor));
        }
    }
    use anyhow::Context;

    /// The 512-row projections split on the classes of 58 SMs or fewer never and on those of 108 SMs
    /// or more always; the 2048-row projection splits on none of them; a row whose columns are not
    /// whole tiles for each part never splits.
    #[test]
    fn per_channel_gemv_splits_the_underfilled_rows() {
        for sms in [40, 46, 58, 108, 128, 132, 188] {
            assert_eq!(gemv_splits(512, 2048, sms), if sms < 64 { 1 } else { 4 });
        }
        for sms in [40, 108, 132, 188] {
            assert_eq!(gemv_splits(2048, 4096, sms), 1);
            assert_eq!(gemv_splits(8192, 2048, sms), 1);
        }
        assert_eq!(gemv_splits(512, 512, 108), 1);
        assert_eq!(gemv_splits(512, 1024, 108), 1);
        assert_eq!(gemv_splits(512, 6144, 188), 4);
        assert_eq!(gemv_splits(1, 2048, 40), 4);
    }

    #[test]
    fn e4m3_to_fp16_is_exact_for_all_256_codes() {
        for code in 0u8..=255 {
            let f32_val = decode_e4m3(code);
            let f16_val = half::f16::from_f32(f32_val);
            if (code & 0x7f) == 0x7f {
                assert!(f16_val.is_nan(), "E4M3 NaN code 0x{code:02x}");
            } else {
                assert_eq!(
                    f16_val.to_f32().to_bits(),
                    f32_val.to_bits(),
                    "E4M3 code 0x{code:02x} not exact in FP16"
                );
            }
        }
    }

    #[test]
    fn fp16_expert_weight_range() {
        let name = "model.language_model.layers.2.mlp.experts.3.down_proj.weight";
        let scales = |b| [bf16::ONE.to_le_bytes(), bf16::from_f32(b).to_le_bytes()].concat();
        let codes = [0x38, 0x7e, 0x00, 0xf8];
        assert!(validate_fp16_rows(name, &codes, &scales(255.0), 2).is_ok());
        for (last, scale) in [(0xf8, 256.0), (0x7f, 0.0), (0xff, 1.0), (0, f32::INFINITY)] {
            let err = validate_fp16_rows(name, &[0x38, 0x7e, 0, last], &scales(scale), 2)
                .unwrap_err()
                .to_string();
            assert!(err.contains(name) && err.contains("row 1"), "{err}");
        }
    }

    #[test]
    fn nvfp4_e2m1_and_effective_weight_contract() {
        let magnitudes = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for code in 0u8..16 {
            let mag = magnitudes[(code & 7) as usize];
            let want = if mag == 0.0 || (code & 8) == 0 {
                mag.to_bits()
            } else {
                mag.to_bits() | 0x8000_0000
            };
            assert_eq!(decode_e2m1(code).to_bits(), want, "e2m1 {code}");
            assert_eq!(decode_e2m1(code | 0xf0).to_bits(), want, "e2m1 hi {code}");
            for s_code in 0u8..=255 {
                let block_scale = decode_e4m3(s_code);
                if block_scale.is_nan() {
                    continue;
                }
                for global_scale in [0.0f32, 1.0, 0.002_929_687_5, 0.013_183_594] {
                    let want_bf16 =
                        bf16::from_f32(decode_e2m1(code) * (block_scale * global_scale));
                    assert_eq!(
                        nvfp4_effective_weight(code, s_code, global_scale).to_bits(),
                        want_bf16.to_bits(),
                        "code={code} s_code={s_code} global_scale={global_scale}"
                    );
                }
            }
        }
    }

    #[test]
    fn block_scale_native_extents_and_controls() -> anyhow::Result<()> {
        for (block, dtype, n, k, shape, bytes) in [
            ([128, 128], Dtype::F32, 2048, 4096, [16, 32], 2048),
            ([32, 32], Dtype::F8_E8M0, 2304, 5120, [72, 160], 11520),
            ([128, 128], Dtype::F32, 257, 385, [3, 4], 48),
            ([32, 32], Dtype::F8_E8M0, 65, 97, [3, 4], 12),
        ] {
            let descriptor = Fp8BlockScale::new(block, dtype)?;
            descriptor.validate_scale(n, k, dtype, &shape, bytes)?;
            assert!(
                descriptor
                    .validate_scale(n, k, dtype, &shape, bytes - 1)
                    .is_err()
            );
            assert!(
                descriptor
                    .validate_scale(n, k, dtype, &[shape[1], shape[0]], bytes)
                    .is_err()
            );
            assert!(
                descriptor
                    .validate_scale(n, k, Dtype::BF16, &shape, bytes)
                    .is_err()
            );
            let wrong_block = Fp8BlockScale::new([block[0] * 2, block[1]], dtype)?;
            assert!(
                wrong_block
                    .validate_scale(n, k, dtype, &shape, bytes)
                    .is_err()
            );
        }
        let legacy = Fp8ScaleLayout::Block(Fp8BlockScale::new([128, 128], Dtype::BF16)?)
            .block_scale()
            .unwrap();
        legacy.validate_scale(257, 385, Dtype::BF16, &[3, 4], 24)?;
        assert!(Fp8BlockScale::new([0, 32], Dtype::F8_E8M0).is_err());
        assert!(Fp8BlockScale::new([32, 0], Dtype::F8_E8M0).is_err());
        assert!(Fp8BlockScale::new([32, 32], Dtype::F8_E4M3).is_err());
        assert!(legacy.scale_bytes(0, 128).is_err());
        assert!(
            Fp8BlockScale::new([1, 1], Dtype::F32)?
                .scale_bytes(u32::MAX, u32::MAX)
                .is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "CPU-only external fixture; set FF_MINICPM_REFERENCE_DIR"]
    fn token_quantization_matches_t13_bitwise() -> anyhow::Result<()> {
        let root = std::env::var_os("FF_MINICPM_REFERENCE_DIR")
            .context("FF_MINICPM_REFERENCE_DIR missing")?;
        let bytes =
            std::fs::read(std::path::Path::new(&root).join("fixtures/text_32_mixer.safetensors"))?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        for (source, prefix) in [
            ("layer_03_mixer_in_norm", "layer_03_attn_in"),
            ("layer_03_o_proj_in", "layer_03_o_proj_in"),
        ] {
            let input = tensors.tensor(source)?;
            let scales = tensors.tensor(&format!("{prefix}_scale"))?;
            let codes = tensors.tensor(&format!("{prefix}_fp8_q"))?;
            let fake = tensors.tensor(&format!("{prefix}_fake_quant"))?;
            anyhow::ensure!(
                input.dtype() == safetensors::Dtype::BF16 && input.shape().len() == 2,
                "invalid {source}"
            );
            let k = input.shape()[1];
            anyhow::ensure!(
                k > 0
                    && input.shape()[0] == 32
                    && scales.dtype() == safetensors::Dtype::BF16
                    && scales.shape() == [32, 1]
                    && codes.dtype() == safetensors::Dtype::F8_E4M3
                    && codes.shape() == input.shape()
                    && fake.dtype() == safetensors::Dtype::BF16
                    && fake.shape() == input.shape(),
                "invalid {prefix} reference extents"
            );
            for (row, values) in input.data().chunks_exact(k * 2).enumerate() {
                let x = values
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|v| bf16::from_le_bytes([v[0], v[1]]))
                    .collect::<Vec<_>>();
                let (s, c, f) = fake_quant_reference(&x)?;
                anyhow::ensure!(
                    s.to_le_bytes() == scales.data()[row * 2..row * 2 + 2],
                    "{prefix} scale row {row}"
                );
                anyhow::ensure!(
                    c == codes.data()[row * k..(row + 1) * k],
                    "{prefix} codes row {row}"
                );
                anyhow::ensure!(
                    f.iter()
                        .flat_map(|v| v.to_le_bytes())
                        .eq(fake.data()[row * k * 2..(row + 1) * k * 2].iter().copied()),
                    "{prefix} fake row {row}"
                );
            }
            eprintln!(
                "PASS T13_quantization_oracle source={source} stored_input={:?} byte_mismatches=0",
                input.shape()
            );
        }
        let small = bf16::from_f32(bf16::EPSILON.to_f32() * 0.5);
        let (scale, _, _) = fake_quant_reference(&[small, -small])?;
        let wrong = bf16::from_f32(small.to_f32().max(bf16::EPSILON.to_f32()) / 448.0);
        anyhow::ensure!(
            scale.to_bits() != wrong.to_bits(),
            "max(amax,eps) control undetected"
        );
        let (zero_scale, zero_codes, _) = fake_quant_reference(&[bf16::ZERO, bf16::NEG_ZERO])?;
        anyhow::ensure!(
            zero_scale == bf16::EPSILON && zero_codes == [0, 128],
            "zero-scale boundary mismatch"
        );
        Ok(())
    }

    /// Effective weights equal the published layer-0 expert-0 BF16 reference bitwise.
    #[ignore = "CPU-only external fixture; set FF_MINICPM_REFERENCE_DIR"]
    #[test]
    fn effective_weight_matches_real_expert_bitwise() -> anyhow::Result<()> {
        let dir = std::env::var_os("FF_MINICPM_REFERENCE_DIR")
            .context("FF_MINICPM_REFERENCE_DIR missing")?;
        let f = std::fs::read(std::path::Path::new(&dir).join("expert_l0e0_dequant.safetensors"))
            .context("read expert_l0e0_dequant.safetensors")?;
        let tensors = safetensors::SafeTensors::deserialize(&f)?;
        let pairs = [
            ("gate", "gate_proj.weight_fp8", "gate_proj.weight_scale"),
            ("up", "up_proj.weight_fp8", "up_proj.weight_scale"),
            ("down", "down_proj.weight_fp8", "down_proj.weight_scale"),
        ];
        for (want_name, code_name, scale_name) in pairs {
            let want = tensors.tensor(want_name)?;
            let codes = tensors.tensor(code_name)?;
            let scales = tensors.tensor(scale_name)?;
            anyhow::ensure!(
                want.dtype() == safetensors::Dtype::BF16,
                "{want_name}: expected BF16, got {:?}",
                want.dtype()
            );
            anyhow::ensure!(
                codes.dtype() == safetensors::Dtype::F8_E4M3,
                "{code_name}: expected F8_E4M3, got {:?}",
                codes.dtype()
            );
            anyhow::ensure!(
                scales.dtype() == safetensors::Dtype::BF16,
                "{scale_name}: expected BF16, got {:?}",
                scales.dtype()
            );
            let want_b = want.data();
            let code_b = codes.data();
            let scale_b = scales.data();
            anyhow::ensure!(
                code_b.len() * 2 == want_b.len(),
                "{want_name}: extents want {} code {}",
                want_b.len(),
                code_b.len()
            );
            // Per-output-channel scales: one BF16 scale per weight row.
            let k = code_b.len() / (scale_b.len() / 2);
            anyhow::ensure!(
                scale_b.len() / 2 * k == code_b.len(),
                "{want_name}: scale rows do not divide the codes"
            );
            let mut bad = None;
            for i in 0..code_b.len() {
                let row = i / k;
                let s = bf16::from_le_bytes([scale_b[row * 2], scale_b[row * 2 + 1]]);
                let got = effective_weight(code_b[i], s);
                let exp = bf16::from_le_bytes([want_b[i * 2], want_b[i * 2 + 1]]);
                if got.to_bits() != exp.to_bits() {
                    bad = Some((i, got, exp));
                    break;
                }
            }
            anyhow::ensure!(
                bad.is_none(),
                "{want_name}: effective_weight mismatch at {bad:?}"
            );
            eprintln!("{want_name}: {} weights bitwise-equal", code_b.len());
        }
        Ok(())
    }

    #[test]
    fn decode_e4m3_lut_is_bitwise_exact_for_all_256_codes() {
        for code in 0u8..=255 {
            let sign = u32::from(code & 0x80) << 24;
            let magnitude = code & 0x7f;
            let expected = if magnitude == 0x7f {
                f32::from_bits(sign | 0x7fc0_0000)
            } else {
                let exponent = magnitude >> 3;
                let mantissa = magnitude & 7;
                if exponent == 0 {
                    let value = f32::from(mantissa) * (1.0 / 512.0);
                    f32::from_bits(value.to_bits() | sign)
                } else {
                    f32::from_bits(
                        sign | ((u32::from(exponent) + 120) << 23) | (u32::from(mantissa) << 20),
                    )
                }
            };
            assert_eq!(
                decode_e4m3(code).to_bits(),
                expected.to_bits(),
                "decode_e4m3 LUT mismatch at code 0x{code:02x}"
            );
        }
    }

    #[test]
    fn encode_e4m3_clamps_overflow_range_and_preserves_nan() {
        // Finite values in (464, 496) clamp to +/-448.0 (0x7e/0xfe).
        assert_eq!(encode_e4m3(448.0), 0x7e);
        assert_eq!(encode_e4m3(464.0), 0x7e);
        assert_eq!(encode_e4m3(464.0f32.next_up()), 0x7e);
        assert_eq!(encode_e4m3(480.0), 0x7e);
        assert_eq!(encode_e4m3(-480.0), 0xfe);
        assert_eq!(encode_e4m3(495.99997), 0x7e);
        assert_eq!(encode_e4m3(496.0), 0x7e);
        assert_eq!(encode_e4m3(f32::INFINITY), 0x7e);
        assert_eq!(encode_e4m3(f32::NEG_INFINITY), 0xfe);
        // NaN inputs must encode to signed E4M3 NaN, never +448.0.
        assert_eq!(encode_e4m3(f32::NAN), 0x7f);
        assert_eq!(encode_e4m3(-f32::NAN), 0xff);
        assert_eq!(encode_e4m3(f32::from_bits(0x7f80_0001)), 0x7f);
        assert_eq!(encode_e4m3(f32::from_bits(0xff80_0001)), 0xff);
        // Exhaustive check over every f32 in [448.0, 512.0] and [-512.0, -448.0].
        let mut bits = 448.0f32.to_bits();
        let end = 512.0f32.to_bits();
        while bits <= end {
            assert_eq!(encode_e4m3(f32::from_bits(bits)), 0x7e);
            assert_eq!(encode_e4m3(f32::from_bits(bits | 0x8000_0000)), 0xfe);
            bits += 1;
        }
    }
}
