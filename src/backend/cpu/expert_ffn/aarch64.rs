use super::{Arm, Form, Fp8Pair, LANES, bf16};
use std::arch::aarch64::*;

#[inline]
fn assert_row_offsets(buf_len: usize, row_offsets: &[usize], width: usize) {
    for &offset in row_offsets {
        assert!(
            offset.checked_add(width).is_some_and(|end| end <= buf_len),
            "row offset {offset} + width {width} exceeds x_buf len {buf_len}"
        );
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn transpose4x4(rows: [float32x4_t; 4]) -> [float32x4_t; 4] {
    let t0 = vtrn1q_f32(rows[0], rows[1]);
    let t1 = vtrn2q_f32(rows[0], rows[1]);
    let t2 = vtrn1q_f32(rows[2], rows[3]);
    let t3 = vtrn2q_f32(rows[2], rows[3]);
    let u0 = vreinterpretq_u64_f32(t0);
    let u1 = vreinterpretq_u64_f32(t1);
    let u2 = vreinterpretq_u64_f32(t2);
    let u3 = vreinterpretq_u64_f32(t3);
    [
        vreinterpretq_f32_u64(vzip1q_u64(u0, u2)),
        vreinterpretq_f32_u64(vzip1q_u64(u1, u3)),
        vreinterpretq_f32_u64(vzip2q_u64(u0, u2)),
        vreinterpretq_f32_u64(vzip2q_u64(u1, u3)),
    ]
}

#[target_feature(enable = "neon")]
#[inline]
fn widen_u16x8(packed: uint16x8_t) -> (float32x4_t, float32x4_t) {
    let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(packed)));
    let hi = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(packed)));
    (lo, hi)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn widen8(values: *const bf16) -> (float32x4_t, float32x4_t) {
    let packed = unsafe { vld1q_u16(values.cast::<u16>()) };
    widen_u16x8(packed)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn widen16(values: *const bf16) -> [float32x4_t; 4] {
    let (w0, w1) = unsafe { widen8(values) };
    let (w2, w3) = unsafe { widen8(values.add(8)) };
    [w0, w1, w2, w3]
}

/// Transposes 4 lanes x 8 BF16 steps in `u16x8` before widening to `8` steps x `4` F32 lanes.
#[target_feature(enable = "neon")]
#[inline]
fn transpose_u16x4x8_to_f32(rows: [uint16x8_t; 4]) -> [float32x4_t; 8] {
    let t0 = vreinterpretq_u32_u16(vtrn1q_u16(rows[0], rows[1]));
    let t1 = vreinterpretq_u32_u16(vtrn2q_u16(rows[0], rows[1]));
    let t2 = vreinterpretq_u32_u16(vtrn1q_u16(rows[2], rows[3]));
    let t3 = vreinterpretq_u32_u16(vtrn2q_u16(rows[2], rows[3]));
    let q0 = vreinterpretq_u16_u32(vtrn1q_u32(t0, t2));
    let q1 = vreinterpretq_u16_u32(vtrn1q_u32(t1, t3));
    let q2 = vreinterpretq_u16_u32(vtrn2q_u32(t0, t2));
    let q3 = vreinterpretq_u16_u32(vtrn2q_u32(t1, t3));
    let (s0, s4) = widen_u16x8(q0);
    let (s1, s5) = widen_u16x8(q1);
    let (s2, s6) = widen_u16x8(q2);
    let (s3, s7) = widen_u16x8(q3);
    [s0, s1, s2, s3, s4, s5, s6, s7]
}

/// 16-byte in-register E4M3 decode to BF16 bit patterns (`2 x uint16x8_t`): bias 7, no infinity,
/// magnitude `0x7f` is NaN (`0x7fc0`), exponent 0 decodes to `mantissa / 512`.
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn decode16_bf16_bits(codes: *const u8) -> (uint16x8_t, uint16x8_t) {
    const SUBNORMAL_ADJ: [u8; 16] = [0xff, 17, 10, 7, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    let raw = unsafe { vld1q_u8(codes) };
    let mag8 = vandq_u8(raw, vdupq_n_u8(0x7f));
    let sign8 = vandq_u8(raw, vdupq_n_u8(0x80));
    let lut = unsafe { vld1q_u8(SUBNORMAL_ADJ.as_ptr()) };
    // Armv8 TBL zeros lanes with index >= 16, so `mag8` indexes `SUBNORMAL_ADJ` directly.
    let adj8 = vreinterpretq_s8_u8(vqtbl1q_u8(lut, mag8));

    let mag_lo = vmovl_u8(vget_low_u8(mag8));
    let mag_hi = vmovl_high_u8(mag8);
    let adj_lo = vreinterpretq_u16_s16(vmovl_s8(vget_low_s8(adj8)));
    let adj_hi = vreinterpretq_u16_s16(vmovl_high_s8(adj8));
    let sign_lo = vshlq_n_u16::<8>(vmovl_u8(vget_low_u8(sign8)));
    let sign_hi = vshlq_n_u16::<8>(vmovl_high_u8(sign8));

    let c_03c0 = vdupq_n_u16(0x03c0);
    let c_007f = vdupq_n_u16(0x007f);
    let c_3c30 = vdupq_n_u16(0x3c30);

    let abs_lo = vshlq_n_u16::<4>(vqsubq_u16(vaddq_u16(mag_lo, c_03c0), adj_lo));
    let abs_hi = vshlq_n_u16::<4>(vqsubq_u16(vaddq_u16(mag_hi, c_03c0), adj_hi));
    let nan_lo = vandq_u16(vceqq_u16(mag_lo, c_007f), c_3c30);
    let nan_hi = vandq_u16(vceqq_u16(mag_hi, c_007f), c_3c30);

    (
        vorrq_u16(sign_lo, veorq_u16(abs_lo, nan_lo)),
        vorrq_u16(sign_hi, veorq_u16(abs_hi, nan_hi)),
    )
}

#[cfg(test)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn decode16_neon(codes: *const u8) -> [float32x4_t; 4] {
    let (b_lo, b_hi) = unsafe { decode16_bf16_bits(codes) };
    let (w0, w1) = widen_u16x8(b_lo);
    let (w2, w3) = widen_u16x8(b_hi);
    [w0, w1, w2, w3]
}

/// Rounds F32 lanes to BF16 (RNE, preserving subnormals) and widens back; matches `bf16::from_f32`
/// for finite values.
#[target_feature(enable = "neon")]
#[inline]
fn round_bf16x4(values: float32x4_t) -> float32x4_t {
    let bits = vreinterpretq_u32_f32(values);
    let lsb = vandq_u32(vshrq_n_u32::<16>(bits), vdupq_n_u32(1));
    let bias = vaddq_u32(vdupq_n_u32(0x7fff), lsb);
    let rounded = vaddq_u32(bits, bias);
    vreinterpretq_f32_u32(vandq_u32(rounded, vdupq_n_u32(0xffff_0000)))
}

#[target_feature(enable = "neon")]
#[inline]
fn round_bf16_bits(values: float32x4_t, c_7fff: uint32x4_t, c_1: uint32x4_t) -> uint32x4_t {
    let bits = vreinterpretq_u32_f32(values);
    let lsb = vandq_u32(vshrq_n_u32::<16>(bits), c_1);
    vaddq_u32(bits, vaddq_u32(c_7fff, lsb))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn decode16_scaled(codes: *const u8, factor: float32x4_t) -> [float32x4_t; 4] {
    let (b_lo, b_hi) = unsafe { decode16_bf16_bits(codes) };
    let (w0, w1) = widen_u16x8(b_lo);
    let (w2, w3) = widen_u16x8(b_hi);
    [
        round_bf16x4(vmulq_f32(w0, factor)),
        round_bf16x4(vmulq_f32(w1, factor)),
        round_bf16x4(vmulq_f32(w2, factor)),
        round_bf16x4(vmulq_f32(w3, factor)),
    ]
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_x32_half<const PRE: bool, const HI: bool>(
    x: *const f32,
    k: usize,
) -> [float32x4_t; 8] {
    if PRE {
        let base = k + if HI { 4 } else { 0 };
        unsafe {
            [
                vld1q_f32(x.add(base)),
                vld1q_f32(x.add(base + 8)),
                vld1q_f32(x.add(base + 16)),
                vld1q_f32(x.add(base + 24)),
                vld1q_f32(x.add(base + 32)),
                vld1q_f32(x.add(base + 40)),
                vld1q_f32(x.add(base + 48)),
                vld1q_f32(x.add(base + 56)),
            ]
        }
    } else {
        let base = k + if HI { 32 } else { 0 };
        let tl = unsafe {
            [
                vld1q_f32(x.add(base)),
                vld1q_f32(x.add(base + 8)),
                vld1q_f32(x.add(base + 16)),
                vld1q_f32(x.add(base + 24)),
            ]
        };
        let tr = unsafe {
            [
                vld1q_f32(x.add(base + 4)),
                vld1q_f32(x.add(base + 12)),
                vld1q_f32(x.add(base + 20)),
                vld1q_f32(x.add(base + 28)),
            ]
        };
        let lo = transpose4x4(tl);
        let hi = transpose4x4(tr);
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_bf16_w32_half<const HI: bool>(weights: *const bf16, k: usize) -> [float32x4_t; 8] {
    let base = k + if HI { 32 } else { 0 };
    let rows = unsafe {
        [
            vld1q_u16(weights.add(base).cast::<u16>()),
            vld1q_u16(weights.add(base + 8).cast::<u16>()),
            vld1q_u16(weights.add(base + 16).cast::<u16>()),
            vld1q_u16(weights.add(base + 24).cast::<u16>()),
        ]
    };
    transpose_u16x4x8_to_f32(rows)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_e4m3_w32_half<const HI: bool>(
    codes: *const u8,
    k: usize,
    factor: float32x4_t,
) -> [float32x4_t; 8] {
    let base = k + if HI { 32 } else { 0 };
    let (b0, b1) = unsafe { decode16_bf16_bits(codes.add(base)) };
    let (b2, b3) = unsafe { decode16_bf16_bits(codes.add(base + 16)) };
    let raw = transpose_u16x4x8_to_f32([b0, b1, b2, b3]);
    [
        round_bf16x4(vmulq_f32(raw[0], factor)),
        round_bf16x4(vmulq_f32(raw[1], factor)),
        round_bf16x4(vmulq_f32(raw[2], factor)),
        round_bf16x4(vmulq_f32(raw[3], factor)),
        round_bf16x4(vmulq_f32(raw[4], factor)),
        round_bf16x4(vmulq_f32(raw[5], factor)),
        round_bf16x4(vmulq_f32(raw[6], factor)),
        round_bf16x4(vmulq_f32(raw[7], factor)),
    ]
}

#[target_feature(enable = "neon")]
#[inline]
fn lane8_chain_add(acc: float32x4_t, xs: &[float32x4_t; 8], ws: &[float32x4_t; 8]) -> float32x4_t {
    let mut chain = vdupq_n_f32(0.0);
    for step in 0..8 {
        chain = vfmaq_f32(chain, xs[step], ws[step]);
    }
    vaddq_f32(acc, chain)
}

/// Pre-transposes every full 64-element block of `src` into `[step 0..8][lane 0..8]` for
/// zero-transpose `Form::Lane8` matvecs; copies the `< 64` tail row-major.
#[target_feature(enable = "neon")]
pub(super) unsafe fn pretranspose_lane8_row(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "lane8 pretranspose length mismatch");
    let full64 = src.len() / 64 * 64;
    let mut k = 0;
    while k < full64 {
        let lo = unsafe { load_x32_half::<false, false>(src.as_ptr(), k) };
        let hi = unsafe { load_x32_half::<false, true>(src.as_ptr(), k) };
        for step in 0..8 {
            unsafe {
                vst1q_f32(dst.as_mut_ptr().add(k + step * 8), lo[step]);
                vst1q_f32(dst.as_mut_ptr().add(k + step * 8 + 4), hi[step]);
            }
        }
        k += 64;
    }
    if full64 < src.len() {
        dst[full64..].copy_from_slice(&src[full64..]);
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn widen_bf16_slice(src: &[bf16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "widen length mismatch");
    let mut k = 0;
    while k + 8 <= src.len() {
        let (lo, hi) = unsafe { widen8(src.as_ptr().add(k)) };
        unsafe {
            vst1q_f32(dst.as_mut_ptr().add(k), lo);
            vst1q_f32(dst.as_mut_ptr().add(k + 4), hi);
        }
        k += 8;
    }
    for (d, &s) in dst[k..].iter_mut().zip(&src[k..]) {
        *d = f32::from(s);
    }
}

#[target_feature(enable = "neon")]
fn lane8_bf16_tail(acc: [float32x4_t; 2], x: &[f32], weights: &[bf16], full64: usize) -> f32 {
    let mut lanes = [0.0f32; LANES];
    unsafe {
        vst1q_f32(lanes.as_mut_ptr(), acc[0]);
        vst1q_f32(lanes.as_mut_ptr().add(4), acc[1]);
    }
    let rem_vecs = (x.len() - full64) / 8;
    for (v, lane) in lanes.iter_mut().enumerate().take(rem_vecs) {
        let mut inner = 0.0f32;
        let base = full64 + v * 8;
        for step in 0..8 {
            inner = x[base + step].mul_add(f32::from(weights[base + step]), inner);
        }
        *lane += inner;
    }
    let tail_start = full64 + rem_vecs * 8;
    for k in tail_start..x.len() {
        lanes[k % 8] = x[k].mul_add(f32::from(weights[k]), lanes[k % 8]);
    }
    Form::Lane8.reduce(&mut lanes)
}

#[target_feature(enable = "neon")]
fn lane8_e4m3_tail(
    acc: [float32x4_t; 2],
    x: &[f32],
    codes: &[u8],
    scale: bf16,
    full64: usize,
) -> f32 {
    let mut lanes = [0.0f32; LANES];
    unsafe {
        vst1q_f32(lanes.as_mut_ptr(), acc[0]);
        vst1q_f32(lanes.as_mut_ptr().add(4), acc[1]);
    }
    let rem_vecs = (x.len() - full64) / 8;
    for (v, lane) in lanes.iter_mut().enumerate().take(rem_vecs) {
        let mut inner = 0.0f32;
        let base = full64 + v * 8;
        for step in 0..8 {
            let weight = f32::from(crate::numerics::fp8::effective_weight(
                codes[base + step],
                scale,
            ));
            inner = x[base + step].mul_add(weight, inner);
        }
        *lane += inner;
    }
    let tail_start = full64 + rem_vecs * 8;
    for k in tail_start..x.len() {
        let weight = f32::from(crate::numerics::fp8::effective_weight(codes[k], scale));
        lanes[k % 8] = x[k].mul_add(weight, lanes[k % 8]);
    }
    Form::Lane8.reduce(&mut lanes)
}

#[target_feature(enable = "neon")]
fn reduce_lane16(
    acc: [float32x4_t; 4],
    x: &[f32],
    weights: &[bf16],
    mut k: usize,
    form: Form,
) -> f32 {
    let mut lanes = [0.0f32; LANES];
    unsafe {
        vst1q_f32(lanes.as_mut_ptr(), acc[0]);
        vst1q_f32(lanes.as_mut_ptr().add(4), acc[1]);
        vst1q_f32(lanes.as_mut_ptr().add(8), acc[2]);
        vst1q_f32(lanes.as_mut_ptr().add(12), acc[3]);
    }
    while k < x.len() {
        let lane = k % LANES;
        lanes[lane] = x[k].mul_add(f32::from(weights[k]), lanes[lane]);
        k += 1;
    }
    form.reduce(&mut lanes)
}

#[target_feature(enable = "neon")]
fn reduce_lane16_e4m3(
    acc: [float32x4_t; 4],
    x: &[f32],
    codes: &[u8],
    scale: bf16,
    mut k: usize,
    form: Form,
) -> f32 {
    let mut lanes = [0.0f32; LANES];
    unsafe {
        vst1q_f32(lanes.as_mut_ptr(), acc[0]);
        vst1q_f32(lanes.as_mut_ptr().add(4), acc[1]);
        vst1q_f32(lanes.as_mut_ptr().add(8), acc[2]);
        vst1q_f32(lanes.as_mut_ptr().add(12), acc[3]);
    }
    while k < x.len() {
        let lane = k % LANES;
        let weight = f32::from(crate::numerics::fp8::effective_weight(codes[k], scale));
        lanes[lane] = x[k].mul_add(weight, lanes[lane]);
        k += 1;
    }
    form.reduce(&mut lanes)
}

#[target_feature(enable = "neon")]
unsafe fn dot_lane8(x: &[f32], weights: &[bf16]) -> f32 {
    assert_eq!(x.len(), weights.len(), "dot operand width mismatch");
    let full64 = x.len() / 64 * 64;
    let mut acc = [vdupq_n_f32(0.0); 2];
    let mut k = 0;
    while k < full64 {
        let x_lo = unsafe { load_x32_half::<false, false>(x.as_ptr(), k) };
        let w_lo = unsafe { load_bf16_w32_half::<false>(weights.as_ptr(), k) };
        acc[0] = lane8_chain_add(acc[0], &x_lo, &w_lo);
        let x_hi = unsafe { load_x32_half::<false, true>(x.as_ptr(), k) };
        let w_hi = unsafe { load_bf16_w32_half::<true>(weights.as_ptr(), k) };
        acc[1] = lane8_chain_add(acc[1], &x_hi, &w_hi);
        k += 64;
    }
    lane8_bf16_tail(acc, x, weights, full64)
}

#[target_feature(enable = "neon")]
unsafe fn dot_e4m3_lane8(x: &[f32], codes: &[u8], scale: bf16) -> f32 {
    assert_eq!(x.len(), codes.len(), "dot operand width mismatch");
    let factor = vdupq_n_f32(scale.to_f32());
    let full64 = x.len() / 64 * 64;
    let mut acc = [vdupq_n_f32(0.0); 2];
    let mut k = 0;
    while k < full64 {
        let x_lo = unsafe { load_x32_half::<false, false>(x.as_ptr(), k) };
        let w_lo = unsafe { load_e4m3_w32_half::<false>(codes.as_ptr(), k, factor) };
        acc[0] = lane8_chain_add(acc[0], &x_lo, &w_lo);
        let x_hi = unsafe { load_x32_half::<false, true>(x.as_ptr(), k) };
        let w_hi = unsafe { load_e4m3_w32_half::<true>(codes.as_ptr(), k, factor) };
        acc[1] = lane8_chain_add(acc[1], &x_hi, &w_hi);
        k += 64;
    }
    lane8_e4m3_tail(acc, x, codes, scale, full64)
}

#[target_feature(enable = "neon")]
unsafe fn gate_up_lane8_impl<const PRE: bool>(
    x_buf: &[f32],
    row_offsets: &[usize],
    gate: &[bf16],
    up: &[bf16],
    out: &mut [(f32, f32)],
) {
    let width = gate.len();
    assert_eq!(width, up.len(), "gate/up width mismatch");
    assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
    assert_row_offsets(x_buf.len(), row_offsets, width);
    let full64 = width / 64 * 64;
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let mut g_acc = [[vdupq_n_f32(0.0); 2]; 4];
        let mut u_acc = [[vdupq_n_f32(0.0); 2]; 4];
        let mut k = 0;
        while k < full64 {
            let wg_lo = unsafe { load_bf16_w32_half::<false>(gate.as_ptr(), k) };
            let wu_lo = unsafe { load_bf16_w32_half::<false>(up.as_ptr(), k) };
            for r in 0..chunk {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let x_lo = unsafe { load_x32_half::<PRE, false>(xp, k) };
                g_acc[r][0] = lane8_chain_add(g_acc[r][0], &x_lo, &wg_lo);
                u_acc[r][0] = lane8_chain_add(u_acc[r][0], &x_lo, &wu_lo);
            }
            let wg_hi = unsafe { load_bf16_w32_half::<true>(gate.as_ptr(), k) };
            let wu_hi = unsafe { load_bf16_w32_half::<true>(up.as_ptr(), k) };
            for r in 0..chunk {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let x_hi = unsafe { load_x32_half::<PRE, true>(xp, k) };
                g_acc[r][1] = lane8_chain_add(g_acc[r][1], &x_hi, &wg_hi);
                u_acc[r][1] = lane8_chain_add(u_acc[r][1], &x_hi, &wu_hi);
            }
            k += 64;
        }
        for r in 0..chunk {
            let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = (
                lane8_bf16_tail(g_acc[r], x, gate, full64),
                lane8_bf16_tail(u_acc[r], x, up, full64),
            );
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "neon")]
unsafe fn gate_up_e4m3_lane8_impl<const PRE: bool>(
    x_buf: &[f32],
    row_offsets: &[usize],
    pair: Fp8Pair<'_>,
    (gate_scale, up_scale): (bf16, bf16),
    out: &mut [(f32, f32)],
) {
    let width = pair.gate.len();
    assert_eq!(width, pair.up.len(), "gate/up width mismatch");
    assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
    assert_row_offsets(x_buf.len(), row_offsets, width);
    let g_factor = vdupq_n_f32(gate_scale.to_f32());
    let u_factor = vdupq_n_f32(up_scale.to_f32());
    let full64 = width / 64 * 64;
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let mut g_acc = [[vdupq_n_f32(0.0); 2]; 4];
        let mut u_acc = [[vdupq_n_f32(0.0); 2]; 4];
        let mut k = 0;
        while k < full64 {
            let wg_lo = unsafe { load_e4m3_w32_half::<false>(pair.gate.as_ptr(), k, g_factor) };
            let wu_lo = unsafe { load_e4m3_w32_half::<false>(pair.up.as_ptr(), k, u_factor) };
            for r in 0..chunk {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let x_lo = unsafe { load_x32_half::<PRE, false>(xp, k) };
                g_acc[r][0] = lane8_chain_add(g_acc[r][0], &x_lo, &wg_lo);
                u_acc[r][0] = lane8_chain_add(u_acc[r][0], &x_lo, &wu_lo);
            }
            let wg_hi = unsafe { load_e4m3_w32_half::<true>(pair.gate.as_ptr(), k, g_factor) };
            let wu_hi = unsafe { load_e4m3_w32_half::<true>(pair.up.as_ptr(), k, u_factor) };
            for r in 0..chunk {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let x_hi = unsafe { load_x32_half::<PRE, true>(xp, k) };
                g_acc[r][1] = lane8_chain_add(g_acc[r][1], &x_hi, &wg_hi);
                u_acc[r][1] = lane8_chain_add(u_acc[r][1], &x_hi, &wu_hi);
            }
            k += 64;
        }
        for r in 0..chunk {
            let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = (
                lane8_e4m3_tail(g_acc[r], x, pair.gate, gate_scale, full64),
                lane8_e4m3_tail(u_acc[r], x, pair.up, up_scale, full64),
            );
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "neon")]
unsafe fn down_rows_lane8_impl<const PRE: bool>(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[bf16],
    out: &mut [f32],
) {
    let width = down.len();
    assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
    assert_row_offsets(x_buf.len(), row_offsets, width);
    let full64 = width / 64 * 64;
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let mut acc = [[vdupq_n_f32(0.0); 2]; 4];
        let mut k = 0;
        while k < full64 {
            let w_lo = unsafe { load_bf16_w32_half::<false>(down.as_ptr(), k) };
            for (r, row_acc) in acc.iter_mut().enumerate().take(chunk) {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let x_lo = unsafe { load_x32_half::<PRE, false>(xp, k) };
                row_acc[0] = lane8_chain_add(row_acc[0], &x_lo, &w_lo);
            }
            let w_hi = unsafe { load_bf16_w32_half::<true>(down.as_ptr(), k) };
            for (r, row_acc) in acc.iter_mut().enumerate().take(chunk) {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let x_hi = unsafe { load_x32_half::<PRE, true>(xp, k) };
                row_acc[1] = lane8_chain_add(row_acc[1], &x_hi, &w_hi);
            }
            k += 64;
        }
        for (r, row_acc) in acc.iter().enumerate().take(chunk) {
            let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = lane8_bf16_tail(*row_acc, x, down, full64);
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "neon")]
unsafe fn down_rows_e4m3_lane8_impl<const PRE: bool>(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[u8],
    down_scale: bf16,
    out: &mut [f32],
) {
    let width = down.len();
    assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
    assert_row_offsets(x_buf.len(), row_offsets, width);
    let factor = vdupq_n_f32(down_scale.to_f32());
    let full64 = width / 64 * 64;
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let mut acc = [[vdupq_n_f32(0.0); 2]; 4];
        let mut k = 0;
        while k < full64 {
            let w_lo = unsafe { load_e4m3_w32_half::<false>(down.as_ptr(), k, factor) };
            for (r, row_acc) in acc.iter_mut().enumerate().take(chunk) {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let x_lo = unsafe { load_x32_half::<PRE, false>(xp, k) };
                row_acc[0] = lane8_chain_add(row_acc[0], &x_lo, &w_lo);
            }
            let w_hi = unsafe { load_e4m3_w32_half::<true>(down.as_ptr(), k, factor) };
            for (r, row_acc) in acc.iter_mut().enumerate().take(chunk) {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let x_hi = unsafe { load_x32_half::<PRE, true>(xp, k) };
                row_acc[1] = lane8_chain_add(row_acc[1], &x_hi, &w_hi);
            }
            k += 64;
        }
        for (r, row_acc) in acc.iter().enumerate().take(chunk) {
            let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = lane8_e4m3_tail(*row_acc, x, down, down_scale, full64);
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn gate_up_lane8_pre(
    x_buf: &[f32],
    row_offsets: &[usize],
    gate: &[bf16],
    up: &[bf16],
    out: &mut [(f32, f32)],
    _form: Form,
) {
    unsafe { gate_up_lane8_impl::<true>(x_buf, row_offsets, gate, up, out) };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn gate_up_e4m3_lane8_pre(
    x_buf: &[f32],
    row_offsets: &[usize],
    pair: Fp8Pair<'_>,
    scales: (bf16, bf16),
    out: &mut [(f32, f32)],
    _form: Form,
) {
    unsafe { gate_up_e4m3_lane8_impl::<true>(x_buf, row_offsets, pair, scales, out) };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn down_rows_lane8_pre(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[bf16],
    out: &mut [f32],
    _form: Form,
) {
    unsafe { down_rows_lane8_impl::<true>(x_buf, row_offsets, down, out) };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn down_rows_e4m3_lane8_pre(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[u8],
    down_scale: bf16,
    out: &mut [f32],
    _scratch_w: &mut [f32],
    _form: Form,
) {
    unsafe { down_rows_e4m3_lane8_impl::<true>(x_buf, row_offsets, down, down_scale, out) };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn dot(x: &[f32], weights: &[bf16], form: Form) -> f32 {
    if form == Form::Lane8 {
        return unsafe { dot_lane8(x, weights) };
    }
    assert_eq!(x.len(), weights.len(), "dot operand width mismatch");
    let mut acc = [vdupq_n_f32(0.0); 4];
    let mut k = 0;
    while k + LANES <= x.len() {
        let w = unsafe { widen16(weights.as_ptr().add(k)) };
        let xp = unsafe { x.as_ptr().add(k) };
        for (i, (slot, &wv)) in acc.iter_mut().zip(&w).enumerate() {
            let xv = unsafe { vld1q_f32(xp.add(i * 4)) };
            *slot = vfmaq_f32(*slot, xv, wv);
        }
        k += LANES;
    }
    reduce_lane16(acc, x, weights, k, form)
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_e4m3(x: &[f32], codes: &[u8], scale: bf16, form: Form) -> f32 {
    if form == Form::Lane8 {
        return unsafe { dot_e4m3_lane8(x, codes, scale) };
    }
    assert_eq!(x.len(), codes.len(), "dot operand width mismatch");
    let factor = vdupq_n_f32(scale.to_f32());
    let mut acc = [vdupq_n_f32(0.0); 4];
    let mut k = 0;
    while k + LANES <= x.len() {
        let w = unsafe { decode16_scaled(codes.as_ptr().add(k), factor) };
        let xp = unsafe { x.as_ptr().add(k) };
        for (i, (slot, &wv)) in acc.iter_mut().zip(&w).enumerate() {
            let xv = unsafe { vld1q_f32(xp.add(i * 4)) };
            *slot = vfmaq_f32(*slot, xv, wv);
        }
        k += LANES;
    }
    reduce_lane16_e4m3(acc, x, codes, scale, k, form)
}

#[target_feature(enable = "neon")]
unsafe fn down_rows_pair<const SECOND: bool>(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[bf16],
    out: &mut [(f32, f32)],
    form: Form,
) {
    let width = down.len();
    assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
    assert_row_offsets(x_buf.len(), row_offsets, width);
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        let mut k = 0;
        while k + LANES <= width {
            let w = unsafe { widen16(down.as_ptr().add(k)) };
            for (r, row_acc) in acc.iter_mut().enumerate().take(chunk) {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r] + k) };
                for (i, (slot, &wv)) in row_acc.iter_mut().zip(&w).enumerate() {
                    let xv = unsafe { vld1q_f32(xp.add(i * 4)) };
                    *slot = vfmaq_f32(*slot, xv, wv);
                }
            }
            k += LANES;
        }
        for (r, row_acc) in acc.iter().enumerate().take(chunk) {
            let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            let val = reduce_lane16(*row_acc, xr, down, k, form);
            if SECOND {
                out[cursor + r].1 = val;
            } else {
                out[cursor + r].0 = val;
            }
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn gate_up(
    x_buf: &[f32],
    row_offsets: &[usize],
    gate: &[bf16],
    up: &[bf16],
    out: &mut [(f32, f32)],
    form: Form,
) {
    if form == Form::Lane8 {
        unsafe { gate_up_lane8_impl::<false>(x_buf, row_offsets, gate, up, out) };
        return;
    }
    let width = gate.len();
    assert_eq!(width, up.len(), "gate/up width mismatch");
    assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
    assert_row_offsets(x_buf.len(), row_offsets, width);
    if row_offsets.len() <= 2 {
        let chunk = row_offsets.len();
        let mut g_acc = [[vdupq_n_f32(0.0); 4]; 2];
        let mut u_acc = [[vdupq_n_f32(0.0); 4]; 2];
        let mut k = 0;
        while k + LANES <= width {
            let wg = unsafe { widen16(gate.as_ptr().add(k)) };
            let wu = unsafe { widen16(up.as_ptr().add(k)) };
            for r in 0..chunk {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[r] + k) };
                for i in 0..4 {
                    let xv = unsafe { vld1q_f32(xp.add(i * 4)) };
                    g_acc[r][i] = vfmaq_f32(g_acc[r][i], xv, wg[i]);
                    u_acc[r][i] = vfmaq_f32(u_acc[r][i], xv, wu[i]);
                }
            }
            k += LANES;
        }
        for r in 0..chunk {
            let xr = &x_buf[row_offsets[r]..row_offsets[r] + width];
            out[r] = (
                reduce_lane16(g_acc[r], xr, gate, k, form),
                reduce_lane16(u_acc[r], xr, up, k, form),
            );
        }
        return;
    }
    unsafe {
        down_rows_pair::<false>(x_buf, row_offsets, gate, out, form);
        down_rows_pair::<true>(x_buf, row_offsets, up, out, form);
    }
}

#[target_feature(enable = "neon")]
unsafe fn down_rows_e4m3_pair<const SECOND: bool>(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[u8],
    down_scale: bf16,
    out: &mut [(f32, f32)],
    scratch_w: &mut [f32],
    form: Form,
) {
    let width = down.len();
    assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
    assert_row_offsets(x_buf.len(), row_offsets, width);
    assert!(
        scratch_w.len() >= width,
        "down_rows_e4m3 scratch_w smaller than width"
    );
    let factor = vdupq_n_f32(down_scale.to_f32());
    let save_decoded = row_offsets.len() > 4;
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let use_saved = save_decoded && cursor > 0;
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        let mut k = 0;
        while k + LANES <= width {
            let w = if use_saved {
                let sp = unsafe { scratch_w.as_ptr().add(k) };
                unsafe {
                    [
                        vld1q_f32(sp),
                        vld1q_f32(sp.add(4)),
                        vld1q_f32(sp.add(8)),
                        vld1q_f32(sp.add(12)),
                    ]
                }
            } else {
                let w = unsafe { decode16_scaled(down.as_ptr().add(k), factor) };
                if save_decoded {
                    let sp = unsafe { scratch_w.as_mut_ptr().add(k) };
                    for (i, &wv) in w.iter().enumerate() {
                        unsafe { vst1q_f32(sp.add(i * 4), wv) };
                    }
                }
                w
            };
            for (r, row_acc) in acc.iter_mut().enumerate().take(chunk) {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r] + k) };
                for (i, (slot, &wv)) in row_acc.iter_mut().zip(&w).enumerate() {
                    let xv = unsafe { vld1q_f32(xp.add(i * 4)) };
                    *slot = vfmaq_f32(*slot, xv, wv);
                }
            }
            k += LANES;
        }
        for (r, row_acc) in acc.iter().enumerate().take(chunk) {
            let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            let val = reduce_lane16_e4m3(*row_acc, xr, down, down_scale, k, form);
            if SECOND {
                out[cursor + r].1 = val;
            } else {
                out[cursor + r].0 = val;
            }
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn gate_up_e4m3(
    x_buf: &[f32],
    row_offsets: &[usize],
    pair: Fp8Pair<'_>,
    (gate_scale, up_scale): (bf16, bf16),
    out: &mut [(f32, f32)],
    form: Form,
) {
    if form == Form::Lane8 {
        unsafe {
            gate_up_e4m3_lane8_impl::<false>(x_buf, row_offsets, pair, (gate_scale, up_scale), out);
        }
        return;
    }
    let Fp8Pair {
        gate,
        up,
        scratch_w,
    } = pair;
    let width = gate.len();
    assert_eq!(width, up.len(), "gate/up width mismatch");
    assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
    assert_row_offsets(x_buf.len(), row_offsets, width);
    assert!(
        scratch_w.len() >= width,
        "gate_up_e4m3 scratch_w smaller than width"
    );
    if row_offsets.len() <= 2 {
        let g_factor = vdupq_n_f32(gate_scale.to_f32());
        let u_factor = vdupq_n_f32(up_scale.to_f32());
        let chunk = row_offsets.len();
        let mut g_acc = [[vdupq_n_f32(0.0); 4]; 2];
        let mut u_acc = [[vdupq_n_f32(0.0); 4]; 2];
        let mut k = 0;
        while k + LANES <= width {
            let wg = unsafe { decode16_scaled(gate.as_ptr().add(k), g_factor) };
            let wu = unsafe { decode16_scaled(up.as_ptr().add(k), u_factor) };
            for r in 0..chunk {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[r] + k) };
                for i in 0..4 {
                    let xv = unsafe { vld1q_f32(xp.add(i * 4)) };
                    g_acc[r][i] = vfmaq_f32(g_acc[r][i], xv, wg[i]);
                    u_acc[r][i] = vfmaq_f32(u_acc[r][i], xv, wu[i]);
                }
            }
            k += LANES;
        }
        for r in 0..chunk {
            let xr = &x_buf[row_offsets[r]..row_offsets[r] + width];
            out[r] = (
                reduce_lane16_e4m3(g_acc[r], xr, gate, gate_scale, k, form),
                reduce_lane16_e4m3(u_acc[r], xr, up, up_scale, k, form),
            );
        }
        return;
    }
    unsafe {
        down_rows_e4m3_pair::<false>(x_buf, row_offsets, gate, gate_scale, out, scratch_w, form);
        down_rows_e4m3_pair::<true>(x_buf, row_offsets, up, up_scale, out, scratch_w, form);
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn down_rows(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[bf16],
    out: &mut [f32],
    form: Form,
) {
    if form == Form::Lane8 {
        unsafe { down_rows_lane8_impl::<false>(x_buf, row_offsets, down, out) };
        return;
    }
    let width = down.len();
    assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
    assert_row_offsets(x_buf.len(), row_offsets, width);
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        let mut k = 0;
        while k + LANES <= width {
            let w = unsafe { widen16(down.as_ptr().add(k)) };
            for (r, row_acc) in acc.iter_mut().enumerate().take(chunk) {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r] + k) };
                for (i, (slot, &wv)) in row_acc.iter_mut().zip(&w).enumerate() {
                    let xv = unsafe { vld1q_f32(xp.add(i * 4)) };
                    *slot = vfmaq_f32(*slot, xv, wv);
                }
            }
            k += LANES;
        }
        for (r, row_acc) in acc.iter().enumerate().take(chunk) {
            let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = reduce_lane16(*row_acc, xr, down, k, form);
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn down_rows_e4m3(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[u8],
    down_scale: bf16,
    out: &mut [f32],
    scratch_w: &mut [f32],
    form: Form,
) {
    if form == Form::Lane8 {
        unsafe {
            down_rows_e4m3_lane8_impl::<false>(x_buf, row_offsets, down, down_scale, out);
        }
        return;
    }
    let width = down.len();
    assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
    assert_row_offsets(x_buf.len(), row_offsets, width);
    assert!(
        scratch_w.len() >= width,
        "down_rows_e4m3 scratch_w smaller than width"
    );
    let factor = vdupq_n_f32(down_scale.to_f32());
    let save_decoded = row_offsets.len() > 4;
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let use_saved = save_decoded && cursor > 0;
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        let mut k = 0;
        while k + LANES <= width {
            let w = if use_saved {
                let sp = unsafe { scratch_w.as_ptr().add(k) };
                unsafe {
                    [
                        vld1q_f32(sp),
                        vld1q_f32(sp.add(4)),
                        vld1q_f32(sp.add(8)),
                        vld1q_f32(sp.add(12)),
                    ]
                }
            } else {
                let w = unsafe { decode16_scaled(down.as_ptr().add(k), factor) };
                if save_decoded {
                    let sp = unsafe { scratch_w.as_mut_ptr().add(k) };
                    for (i, &wv) in w.iter().enumerate() {
                        unsafe { vst1q_f32(sp.add(i * 4), wv) };
                    }
                }
                w
            };
            for (r, row_acc) in acc.iter_mut().enumerate().take(chunk) {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r] + k) };
                for (i, (slot, &wv)) in row_acc.iter_mut().zip(&w).enumerate() {
                    let xv = unsafe { vld1q_f32(xp.add(i * 4)) };
                    *slot = vfmaq_f32(*slot, xv, wv);
                }
            }
            k += LANES;
        }
        for (r, row_acc) in acc.iter().enumerate().take(chunk) {
            let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = reduce_lane16_e4m3(*row_acc, xr, down, down_scale, k, form);
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn round_neon(values: &[f32], out: &mut [bf16], _form: Form) {
    assert_eq!(values.len(), out.len(), "round operand width mismatch");
    let c_7fff = vdupq_n_u32(0x7fff);
    let c_1 = vdupq_n_u32(1);
    let mut k = 0;
    while k + 16 <= values.len() {
        let vp = unsafe { values.as_ptr().add(k) };
        let (v0, v1, v2, v3) = unsafe {
            (
                vld1q_f32(vp),
                vld1q_f32(vp.add(4)),
                vld1q_f32(vp.add(8)),
                vld1q_f32(vp.add(12)),
            )
        };
        let ord01 = vandq_u32(vceqq_f32(v0, v0), vceqq_f32(v1, v1));
        let ord23 = vandq_u32(vceqq_f32(v2, v2), vceqq_f32(v3, v3));
        if vminvq_u32(vandq_u32(ord01, ord23)) != 0 {
            let lo = vshrn_high_n_u32::<16>(
                vshrn_n_u32::<16>(round_bf16_bits(v0, c_7fff, c_1)),
                round_bf16_bits(v1, c_7fff, c_1),
            );
            let hi = vshrn_high_n_u32::<16>(
                vshrn_n_u32::<16>(round_bf16_bits(v2, c_7fff, c_1)),
                round_bf16_bits(v3, c_7fff, c_1),
            );
            let dp = unsafe { out.as_mut_ptr().add(k).cast::<u16>() };
            unsafe {
                vst1q_u16(dp, lo);
                vst1q_u16(dp.add(8), hi);
            }
        } else {
            for (target, &value) in out[k..k + 16].iter_mut().zip(&values[k..k + 16]) {
                *target = bf16::from_f32(value);
            }
        }
        k += 16;
    }
    for (value, target) in values[k..].iter().zip(out[k..].iter_mut()) {
        *target = bf16::from_f32(*value);
    }
}

pub(super) const NEON: Arm = Arm {
    dot,
    dot_e4m3,
    gate_up,
    gate_up_e4m3,
    down_rows,
    down_rows_e4m3,
    gate_up_lane8_pre,
    gate_up_e4m3_lane8_pre,
    down_rows_lane8_pre,
    down_rows_e4m3_lane8_pre,
    round: round_neon,
};
