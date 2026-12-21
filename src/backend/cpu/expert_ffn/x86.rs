mod avx2;
mod avx512;

#[cfg(test)]
pub(super) use self::avx2::decode16_vpshufb;
use self::avx2::{
    decode16_scaled, dot, dot_e4m3, down_rows, down_rows_e4m3, gate_up, gate_up_e4m3, widen8,
};
use self::avx512::{
    dot_512, dot_e4m3_512, down_rows_512, down_rows_e4m3_512, gate_up_512, gate_up_e4m3_512,
    round_512,
};
use super::{Arm, Form, Fp8Pair, LANES, bf16};
use std::arch::x86_64::*;

/// Input row r contains GPU lane r's eight consecutive dot elements.
#[target_feature(enable = "avx2,fma")]
unsafe fn transpose8(rows: [__m256; 8]) -> [__m256; 8] {
    let mut pairs = [_mm256_setzero_ps(); 8];
    for j in 0..4 {
        pairs[2 * j] = _mm256_unpacklo_ps(rows[2 * j], rows[2 * j + 1]);
        pairs[2 * j + 1] = _mm256_unpackhi_ps(rows[2 * j], rows[2 * j + 1]);
    }
    let mut quads = [_mm256_setzero_ps(); 8];
    for j in 0..2 {
        let b = j * 4;
        quads[b] = _mm256_shuffle_ps::<0x44>(pairs[b], pairs[b + 2]);
        quads[b + 1] = _mm256_shuffle_ps::<0xee>(pairs[b], pairs[b + 2]);
        quads[b + 2] = _mm256_shuffle_ps::<0x44>(pairs[b + 1], pairs[b + 3]);
        quads[b + 3] = _mm256_shuffle_ps::<0xee>(pairs[b + 1], pairs[b + 3]);
    }
    let mut cols = [_mm256_setzero_ps(); 8];
    for j in 0..4 {
        cols[j] = _mm256_permute2f128_ps::<0x20>(quads[j], quads[j + 4]);
        cols[j + 4] = _mm256_permute2f128_ps::<0x31>(quads[j], quads[j + 4]);
    }
    cols
}

/// Pre-transposes every full 64-element block of `src` into `[step 0..8][lane 0..8]` for
/// zero-transpose `Form::Lane8` matvecs; copies the `< 64` tail row-major.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn pretranspose_lane8_row(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "lane8 pretranspose length mismatch");
    let full64 = src.len() / 64 * 64;
    let mut k = 0;
    while k < full64 {
        let mut xs = [_mm256_setzero_ps(); 8];
        for (j, slot) in xs.iter_mut().enumerate() {
            *slot = unsafe { _mm256_loadu_ps(src.as_ptr().add(k + j * 8)) };
        }
        let t = unsafe { transpose8(xs) };
        for (j, &row) in t.iter().enumerate() {
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(k + j * 8), row) };
        }
        k += 64;
    }
    if full64 < src.len() {
        dst[full64..].copy_from_slice(&src[full64..]);
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn widen_bf16_slice(src: &[bf16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "widen length mismatch");
    let mut k = 0;
    while k + 8 <= src.len() {
        unsafe {
            let v = widen8(src.as_ptr().add(k));
            _mm256_storeu_ps(dst.as_mut_ptr().add(k), v);
        }
        k += 8;
    }
    for (d, &s) in dst[k..].iter_mut().zip(&src[k..]) {
        *d = f32::from(s);
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn round_avx2(values: &[f32], out: &mut [bf16], _form: Form) {
    assert_eq!(values.len(), out.len(), "round operand width mismatch");
    let c_7fff = _mm256_set1_epi32(0x7fff);
    let c_1 = _mm256_set1_epi32(1);
    let mut k = 0;
    while k + 16 <= values.len() {
        unsafe {
            let v0 = _mm256_loadu_ps(values.as_ptr().add(k));
            let v1 = _mm256_loadu_ps(values.as_ptr().add(k + 8));
            let nan0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0));
            let nan1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1));
            if (nan0 | nan1) == 0 {
                let b0 = _mm256_castps_si256(v0);
                let l0 = _mm256_and_si256(_mm256_srli_epi32(b0, 16), c_1);
                let r0 = _mm256_srli_epi32(_mm256_add_epi32(b0, _mm256_add_epi32(c_7fff, l0)), 16);
                let b1 = _mm256_castps_si256(v1);
                let l1 = _mm256_and_si256(_mm256_srli_epi32(b1, 16), c_1);
                let r1 = _mm256_srli_epi32(_mm256_add_epi32(b1, _mm256_add_epi32(c_7fff, l1)), 16);
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(r0, r1));
                _mm256_storeu_si256(out.as_mut_ptr().add(k).cast(), packed);
            } else {
                for (target, &value) in out[k..k + 16].iter_mut().zip(&values[k..k + 16]) {
                    *target = bf16::from_f32(value);
                }
            }
        }
        k += 16;
    }
    for (value, target) in values[k..].iter().zip(out[k..].iter_mut()) {
        *target = bf16::from_f32(*value);
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load_x64<const PRE: bool>(x: *const f32, k: usize) -> [__m256; 8] {
    let mut xs = [_mm256_setzero_ps(); 8];
    for (j, slot) in xs.iter_mut().enumerate() {
        *slot = unsafe { _mm256_loadu_ps(x.add(k + j * 8)) };
    }
    if PRE { xs } else { unsafe { transpose8(xs) } }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load_bf16_w64(weights: *const bf16, k: usize) -> [__m256; 8] {
    let mut ws = [_mm256_setzero_ps(); 8];
    for (j, slot) in ws.iter_mut().enumerate() {
        *slot = unsafe { widen8(weights.add(k + j * 8)) };
    }
    unsafe { transpose8(ws) }
}

/// Decodes 64 consecutive E4M3 weights via 4x16-byte SIMD passes.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load_e4m3_w64(codes: *const u8, k: usize, factor: __m256) -> [__m256; 8] {
    let (w0, w1) = unsafe { decode16_scaled(codes.add(k), factor) };
    let (w2, w3) = unsafe { decode16_scaled(codes.add(k + 16), factor) };
    let (w4, w5) = unsafe { decode16_scaled(codes.add(k + 32), factor) };
    let (w6, w7) = unsafe { decode16_scaled(codes.add(k + 48), factor) };
    unsafe { transpose8([w0, w1, w2, w3, w4, w5, w6, w7]) }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn lane8_chain_add(acc: __m256, xs: &[__m256; 8], ws: &[__m256; 8]) -> __m256 {
    let mut chain = _mm256_setzero_ps();
    for j in 0..8 {
        chain = _mm256_fmadd_ps(xs[j], ws[j], chain);
    }
    _mm256_add_ps(acc, chain)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn lane8_bf16_tail(mut acc: __m256, x: &[f32], weights: &[bf16], full64: usize) -> f32 {
    let rem_vecs = (x.len() - full64) / 8;
    if rem_vecs > 0 {
        let mut xs = [_mm256_setzero_ps(); 8];
        let mut ws = [_mm256_setzero_ps(); 8];
        for j in 0..rem_vecs {
            xs[j] = unsafe { _mm256_loadu_ps(x.as_ptr().add(full64 + j * 8)) };
            ws[j] = unsafe { widen8(weights.as_ptr().add(full64 + j * 8)) };
        }
        let xs = unsafe { transpose8(xs) };
        let ws = unsafe { transpose8(ws) };
        acc = unsafe { lane8_chain_add(acc, &xs, &ws) };
    }
    let mut lanes = [0.0; LANES];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    for k in (x.len() / 8 * 8)..x.len() {
        lanes[k % 8] = x[k].mul_add(weights[k].to_f32(), lanes[k % 8]);
    }
    Form::Lane8.reduce(&mut lanes)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn lane8_e4m3_tail(
    mut acc: __m256,
    x: &[f32],
    codes: &[u8],
    scale: bf16,
    factor: __m256,
    full64: usize,
) -> f32 {
    let rem_vecs = (x.len() - full64) / 8;
    if rem_vecs > 0 {
        let mut xs = [_mm256_setzero_ps(); 8];
        let mut ws = [_mm256_setzero_ps(); 8];
        for (j, slot) in xs.iter_mut().enumerate().take(rem_vecs) {
            *slot = unsafe { _mm256_loadu_ps(x.as_ptr().add(full64 + j * 8)) };
        }
        let mut j = 0;
        while j + 2 <= rem_vecs {
            let (wl, wh) = unsafe { decode16_scaled(codes.as_ptr().add(full64 + j * 8), factor) };
            ws[j] = wl;
            ws[j + 1] = wh;
            j += 2;
        }
        if j < rem_vecs {
            let mut packed = [0u8; 16];
            packed[..8].copy_from_slice(&codes[full64 + j * 8..full64 + j * 8 + 8]);
            let (wl, _) = unsafe { decode16_scaled(packed.as_ptr(), factor) };
            ws[j] = wl;
        }
        let xs = unsafe { transpose8(xs) };
        let ws = unsafe { transpose8(ws) };
        acc = unsafe { lane8_chain_add(acc, &xs, &ws) };
    }
    let mut lanes = [0.0; LANES];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    for k in (x.len() / 8 * 8)..x.len() {
        let weight = crate::numerics::fp8::effective_weight(codes[k], scale).to_f32();
        lanes[k % 8] = x[k].mul_add(weight, lanes[k % 8]);
    }
    Form::Lane8.reduce(&mut lanes)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_lane8(x: &[f32], weights: &[bf16]) -> f32 {
    assert_eq!(x.len(), weights.len(), "dot operand width mismatch");
    let full64 = x.len() / 64 * 64;
    let mut acc = _mm256_setzero_ps();
    let mut k = 0;
    while k < full64 {
        let xs = unsafe { load_x64::<false>(x.as_ptr(), k) };
        let ws = unsafe { load_bf16_w64(weights.as_ptr(), k) };
        acc = unsafe { lane8_chain_add(acc, &xs, &ws) };
        k += 64;
    }
    unsafe { lane8_bf16_tail(acc, x, weights, full64) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_e4m3_lane8(x: &[f32], codes: &[u8], scale: bf16) -> f32 {
    assert_eq!(x.len(), codes.len(), "dot operand width mismatch");
    let factor = _mm256_set1_ps(scale.to_f32());
    let full64 = x.len() / 64 * 64;
    let mut acc = _mm256_setzero_ps();
    let mut k = 0;
    while k < full64 {
        let xs = unsafe { load_x64::<false>(x.as_ptr(), k) };
        let ws = unsafe { load_e4m3_w64(codes.as_ptr(), k, factor) };
        acc = unsafe { lane8_chain_add(acc, &xs, &ws) };
        k += 64;
    }
    unsafe { lane8_e4m3_tail(acc, x, codes, scale, factor, full64) }
}

#[inline]
fn assert_row_offsets(buf_len: usize, row_offsets: &[usize], width: usize) {
    for &offset in row_offsets {
        assert!(
            offset.checked_add(width).is_some_and(|end| end <= buf_len),
            "row offset {offset} + width {width} exceeds x_buf len {buf_len}"
        );
    }
}

/// Fused gate+up for `Form::Lane8` sharing transposed `x` across gate & up and transposed weights across rows.
#[target_feature(enable = "avx2,fma")]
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
        let mut g_acc = [_mm256_setzero_ps(); 4];
        let mut u_acc = [_mm256_setzero_ps(); 4];
        let mut k = 0;
        while k < full64 {
            let wg = unsafe { load_bf16_w64(gate.as_ptr(), k) };
            let wu = unsafe { load_bf16_w64(up.as_ptr(), k) };
            for r in 0..chunk {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let xs = unsafe { load_x64::<PRE>(xp, k) };
                g_acc[r] = unsafe { lane8_chain_add(g_acc[r], &xs, &wg) };
                u_acc[r] = unsafe { lane8_chain_add(u_acc[r], &xs, &wu) };
            }
            k += 64;
        }
        for r in 0..chunk {
            let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = unsafe {
                (
                    lane8_bf16_tail(g_acc[r], x, gate, full64),
                    lane8_bf16_tail(u_acc[r], x, up, full64),
                )
            };
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx2,fma")]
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
    let g_factor = _mm256_set1_ps(gate_scale.to_f32());
    let u_factor = _mm256_set1_ps(up_scale.to_f32());
    let full64 = width / 64 * 64;
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let mut g_acc = [_mm256_setzero_ps(); 4];
        let mut u_acc = [_mm256_setzero_ps(); 4];
        let mut k = 0;
        while k < full64 {
            let wg = unsafe { load_e4m3_w64(pair.gate.as_ptr(), k, g_factor) };
            let wu = unsafe { load_e4m3_w64(pair.up.as_ptr(), k, u_factor) };
            for r in 0..chunk {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let xs = unsafe { load_x64::<PRE>(xp, k) };
                g_acc[r] = unsafe { lane8_chain_add(g_acc[r], &xs, &wg) };
                u_acc[r] = unsafe { lane8_chain_add(u_acc[r], &xs, &wu) };
            }
            k += 64;
        }
        for r in 0..chunk {
            let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = unsafe {
                (
                    lane8_e4m3_tail(g_acc[r], x, pair.gate, gate_scale, g_factor, full64),
                    lane8_e4m3_tail(u_acc[r], x, pair.up, up_scale, u_factor, full64),
                )
            };
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx2,fma")]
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
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut k = 0;
        while k < full64 {
            let ws = unsafe { load_bf16_w64(down.as_ptr(), k) };
            for r in 0..chunk {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let xs = unsafe { load_x64::<PRE>(xp, k) };
                acc[r] = unsafe { lane8_chain_add(acc[r], &xs, &ws) };
            }
            k += 64;
        }
        for r in 0..chunk {
            let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = unsafe { lane8_bf16_tail(acc[r], x, down, full64) };
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx2,fma")]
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
    let factor = _mm256_set1_ps(down_scale.to_f32());
    let full64 = width / 64 * 64;
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut k = 0;
        while k < full64 {
            let ws = unsafe { load_e4m3_w64(down.as_ptr(), k, factor) };
            for r in 0..chunk {
                let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                let xs = unsafe { load_x64::<PRE>(xp, k) };
                acc[r] = unsafe { lane8_chain_add(acc[r], &xs, &ws) };
            }
            k += 64;
        }
        for r in 0..chunk {
            let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] =
                unsafe { lane8_e4m3_tail(acc[r], x, down, down_scale, factor, full64) };
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx2,fma")]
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

#[target_feature(enable = "avx2,fma")]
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

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn down_rows_lane8_pre(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[bf16],
    out: &mut [f32],
    _form: Form,
) {
    unsafe { down_rows_lane8_impl::<true>(x_buf, row_offsets, down, out) };
}

#[target_feature(enable = "avx2,fma")]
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

pub(super) const AVX2: Arm = Arm {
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
    round: round_avx2,
};

pub(super) const AVX512: Arm = Arm {
    dot: dot_512,
    dot_e4m3: dot_e4m3_512,
    gate_up: gate_up_512,
    gate_up_e4m3: gate_up_e4m3_512,
    down_rows: down_rows_512,
    down_rows_e4m3: down_rows_e4m3_512,
    gate_up_lane8_pre,
    gate_up_e4m3_lane8_pre,
    down_rows_lane8_pre,
    down_rows_e4m3_lane8_pre,
    round: round_512,
};
