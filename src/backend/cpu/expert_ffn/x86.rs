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

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot(x: &[f32], weights: &[bf16], form: Form) -> f32 {
    if form == Form::Lane8 {
        return unsafe { dot_lane8(x, weights) };
    }
    assert_eq!(x.len(), weights.len(), "dot operand width mismatch");
    let mut low = _mm256_setzero_ps();
    let mut high = _mm256_setzero_ps();
    let mut k = 0;
    while k + LANES <= x.len() {
        unsafe {
            let xl = _mm256_loadu_ps(x.as_ptr().add(k));
            let xh = _mm256_loadu_ps(x.as_ptr().add(k + 8));
            low = _mm256_fmadd_ps(xl, widen8(weights.as_ptr().add(k)), low);
            high = _mm256_fmadd_ps(xh, widen8(weights.as_ptr().add(k + 8)), high);
        }
        k += LANES;
    }
    unsafe { reduce_pair(low, high, x, weights, k, form) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn reduce_pair(
    low: __m256,
    high: __m256,
    x: &[f32],
    weights: &[bf16],
    mut k: usize,
    form: Form,
) -> f32 {
    let mut lanes = [0f32; LANES];
    unsafe {
        _mm256_storeu_ps(lanes.as_mut_ptr(), low);
        _mm256_storeu_ps(lanes.as_mut_ptr().add(8), high);
    }
    while k < x.len() {
        let lane = k % LANES;
        lanes[lane] = x[k].mul_add(f32::from(weights[k]), lanes[lane]);
        k += 1;
    }
    form.reduce(&mut lanes)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn reduce_pair_e4m3(
    low: __m256,
    high: __m256,
    x: &[f32],
    codes: &[u8],
    scale: bf16,
    mut k: usize,
    form: Form,
) -> f32 {
    let mut lanes = [0f32; LANES];
    unsafe {
        _mm256_storeu_ps(lanes.as_mut_ptr(), low);
        _mm256_storeu_ps(lanes.as_mut_ptr().add(8), high);
    }
    while k < x.len() {
        let lane = k % LANES;
        let weight = f32::from(crate::numerics::fp8::effective_weight(codes[k], scale));
        lanes[lane] = x[k].mul_add(weight, lanes[lane]);
        k += 1;
    }
    form.reduce(&mut lanes)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn widen8(values: *const bf16) -> __m256 {
    unsafe {
        let packed = _mm_loadu_si128(values as *const __m128i);
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16))
    }
}

/// 16-byte in-register E4M3 decode to BF16 bit patterns (`u16x16`): bias 7, no infinity,
/// magnitude 0x7f is NaN (`0x7fc0`), exponent 0 decodes to mantissa / 512.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decode16_bf16_bits(codes: *const u8) -> __m256i {
    unsafe {
        let raw = _mm_loadu_si128(codes as *const __m128i);
        let mag8 = _mm_and_si128(raw, _mm_set1_epi8(0x7f));
        let lut = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, -1, 17, 10, 7, 4, 3, 2, 1);
        let adj8 = _mm_shuffle_epi8(lut, _mm_add_epi8(mag8, _mm_set1_epi8(0x78)));
        let raw16 = _mm256_cvtepu8_epi16(raw);
        let adj16 = _mm256_cvtepi8_epi16(adj8);
        let sign16 = _mm256_and_si256(_mm256_slli_epi16(raw16, 8), _mm256_set1_epi16(-32768));
        let mag16 = _mm256_and_si256(raw16, _mm256_set1_epi16(0x007f));
        let base16 = _mm256_add_epi16(mag16, _mm256_set1_epi16(0x03c0));
        let abs16 = _mm256_slli_epi16(_mm256_subs_epu16(base16, adj16), 4);
        let nan_fix = _mm256_and_si256(
            _mm256_cmpeq_epi16(mag16, _mm256_set1_epi16(0x007f)),
            _mm256_set1_epi16(0x3c30),
        );
        _mm256_or_si256(sign16, _mm256_xor_si256(abs16, nan_fix))
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn decode16_vpshufb(codes: *const u8) -> (__m256, __m256) {
    unsafe {
        let bf16_16 = decode16_bf16_bits(codes);
        let low16 = _mm256_castsi256_si128(bf16_16);
        let high16 = _mm256_extracti128_si256::<1>(bf16_16);
        let dl = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(low16), 16));
        let dh = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(high16), 16));
        (dl, dh)
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn decode16_scaled(codes: *const u8, factor: __m256) -> (__m256, __m256) {
    unsafe {
        let (dl, dh) = decode16_vpshufb(codes);
        (
            round_bf16x8(_mm256_mul_ps(dl, factor)),
            round_bf16x8(_mm256_mul_ps(dh, factor)),
        )
    }
}

/// Rounds f32 lanes to BF16 (RNE) and widens back; matches `bf16::from_f32` for finite values.
#[target_feature(enable = "avx2,fma")]
unsafe fn round_bf16x8(values: __m256) -> __m256 {
    let bits = _mm256_castps_si256(values);
    let lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    let bias = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
    let rounded = _mm256_add_epi32(bits, bias);
    _mm256_castsi256_ps(_mm256_and_si256(rounded, _mm256_set1_epi32(-65536)))
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot_e4m3(x: &[f32], codes: &[u8], scale: bf16, form: Form) -> f32 {
    if form == Form::Lane8 {
        return unsafe { dot_e4m3_lane8(x, codes, scale) };
    }
    assert_eq!(x.len(), codes.len(), "dot operand width mismatch");
    let factor = _mm256_set1_ps(scale.to_f32());
    let mut low = _mm256_setzero_ps();
    let mut high = _mm256_setzero_ps();
    let mut k = 0;
    while k + LANES <= x.len() {
        unsafe {
            let xl = _mm256_loadu_ps(x.as_ptr().add(k));
            let xh = _mm256_loadu_ps(x.as_ptr().add(k + 8));
            let (wl, wh) = decode16_scaled(codes.as_ptr().add(k), factor);
            low = _mm256_fmadd_ps(xl, wl, low);
            high = _mm256_fmadd_ps(xh, wh, high);
        }
        k += LANES;
    }
    unsafe { reduce_pair_e4m3(low, high, x, codes, scale, k, form) }
}

#[target_feature(enable = "avx2,fma")]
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
    if row_offsets.len() == 1 {
        let x0 = &x_buf[row_offsets[0]..row_offsets[0] + width];
        let mut g0_l = _mm256_setzero_ps();
        let mut g0_h = _mm256_setzero_ps();
        let mut u0_l = _mm256_setzero_ps();
        let mut u0_h = _mm256_setzero_ps();
        let mut k = 0;
        while k + LANES <= width {
            unsafe {
                let x0l = _mm256_loadu_ps(x0.as_ptr().add(k));
                let x0h = _mm256_loadu_ps(x0.as_ptr().add(k + 8));
                g0_l = _mm256_fmadd_ps(x0l, widen8(gate.as_ptr().add(k)), g0_l);
                g0_h = _mm256_fmadd_ps(x0h, widen8(gate.as_ptr().add(k + 8)), g0_h);
                u0_l = _mm256_fmadd_ps(x0l, widen8(up.as_ptr().add(k)), u0_l);
                u0_h = _mm256_fmadd_ps(x0h, widen8(up.as_ptr().add(k + 8)), u0_h);
            }
            k += LANES;
        }
        out[0] = unsafe {
            (
                reduce_pair(g0_l, g0_h, x0, gate, k, form),
                reduce_pair(u0_l, u0_h, x0, up, k, form),
            )
        };
        return;
    }
    if row_offsets.len() == 2 {
        let x0 = &x_buf[row_offsets[0]..row_offsets[0] + width];
        let x1 = &x_buf[row_offsets[1]..row_offsets[1] + width];
        let mut g0_l = _mm256_setzero_ps();
        let mut g0_h = _mm256_setzero_ps();
        let mut u0_l = _mm256_setzero_ps();
        let mut u0_h = _mm256_setzero_ps();
        let mut g1_l = _mm256_setzero_ps();
        let mut g1_h = _mm256_setzero_ps();
        let mut u1_l = _mm256_setzero_ps();
        let mut u1_h = _mm256_setzero_ps();
        let mut k = 0;
        while k + LANES <= width {
            unsafe {
                let gl = widen8(gate.as_ptr().add(k));
                let gh = widen8(gate.as_ptr().add(k + 8));
                let ul = widen8(up.as_ptr().add(k));
                let uh = widen8(up.as_ptr().add(k + 8));
                let x0l = _mm256_loadu_ps(x0.as_ptr().add(k));
                let x0h = _mm256_loadu_ps(x0.as_ptr().add(k + 8));
                let x1l = _mm256_loadu_ps(x1.as_ptr().add(k));
                let x1h = _mm256_loadu_ps(x1.as_ptr().add(k + 8));
                g0_l = _mm256_fmadd_ps(x0l, gl, g0_l);
                g0_h = _mm256_fmadd_ps(x0h, gh, g0_h);
                u0_l = _mm256_fmadd_ps(x0l, ul, u0_l);
                u0_h = _mm256_fmadd_ps(x0h, uh, u0_h);
                g1_l = _mm256_fmadd_ps(x1l, gl, g1_l);
                g1_h = _mm256_fmadd_ps(x1h, gh, g1_h);
                u1_l = _mm256_fmadd_ps(x1l, ul, u1_l);
                u1_h = _mm256_fmadd_ps(x1h, uh, u1_h);
            }
            k += LANES;
        }
        out[0] = unsafe {
            (
                reduce_pair(g0_l, g0_h, x0, gate, k, form),
                reduce_pair(u0_l, u0_h, x0, up, k, form),
            )
        };
        out[1] = unsafe {
            (
                reduce_pair(g1_l, g1_h, x1, gate, k, form),
                reduce_pair(u1_l, u1_h, x1, up, k, form),
            )
        };
        return;
    }
    let mut cursor = 0;
    let mut gate_tmp = [0.0f32; 4];
    let mut up_tmp = [0.0f32; 4];
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        unsafe {
            down_rows(
                x_buf,
                &row_offsets[cursor..cursor + chunk],
                gate,
                &mut gate_tmp[..chunk],
                form,
            );
            down_rows(
                x_buf,
                &row_offsets[cursor..cursor + chunk],
                up,
                &mut up_tmp[..chunk],
                form,
            );
        }
        for r in 0..chunk {
            out[cursor + r] = (gate_tmp[r], up_tmp[r]);
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx2,fma")]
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
    let g_factor = _mm256_set1_ps(gate_scale.to_f32());
    let u_factor = _mm256_set1_ps(up_scale.to_f32());
    if row_offsets.len() == 1 {
        let x0 = &x_buf[row_offsets[0]..row_offsets[0] + width];
        let mut g0_l = _mm256_setzero_ps();
        let mut g0_h = _mm256_setzero_ps();
        let mut u0_l = _mm256_setzero_ps();
        let mut u0_h = _mm256_setzero_ps();
        let mut k = 0;
        while k + LANES <= width {
            unsafe {
                let x0l = _mm256_loadu_ps(x0.as_ptr().add(k));
                let x0h = _mm256_loadu_ps(x0.as_ptr().add(k + 8));
                let (gl, gh) = decode16_scaled(gate.as_ptr().add(k), g_factor);
                let (ul, uh) = decode16_scaled(up.as_ptr().add(k), u_factor);
                g0_l = _mm256_fmadd_ps(x0l, gl, g0_l);
                g0_h = _mm256_fmadd_ps(x0h, gh, g0_h);
                u0_l = _mm256_fmadd_ps(x0l, ul, u0_l);
                u0_h = _mm256_fmadd_ps(x0h, uh, u0_h);
            }
            k += LANES;
        }
        out[0] = unsafe {
            (
                reduce_pair_e4m3(g0_l, g0_h, x0, gate, gate_scale, k, form),
                reduce_pair_e4m3(u0_l, u0_h, x0, up, up_scale, k, form),
            )
        };
        return;
    }
    if row_offsets.len() == 2 {
        let x0 = &x_buf[row_offsets[0]..row_offsets[0] + width];
        let x1 = &x_buf[row_offsets[1]..row_offsets[1] + width];
        let mut g0_l = _mm256_setzero_ps();
        let mut g0_h = _mm256_setzero_ps();
        let mut u0_l = _mm256_setzero_ps();
        let mut u0_h = _mm256_setzero_ps();
        let mut g1_l = _mm256_setzero_ps();
        let mut g1_h = _mm256_setzero_ps();
        let mut u1_l = _mm256_setzero_ps();
        let mut u1_h = _mm256_setzero_ps();
        let mut k = 0;
        while k + LANES <= width {
            unsafe {
                let (gl, gh) = decode16_scaled(gate.as_ptr().add(k), g_factor);
                let (ul, uh) = decode16_scaled(up.as_ptr().add(k), u_factor);
                let x0l = _mm256_loadu_ps(x0.as_ptr().add(k));
                let x0h = _mm256_loadu_ps(x0.as_ptr().add(k + 8));
                let x1l = _mm256_loadu_ps(x1.as_ptr().add(k));
                let x1h = _mm256_loadu_ps(x1.as_ptr().add(k + 8));
                g0_l = _mm256_fmadd_ps(x0l, gl, g0_l);
                g0_h = _mm256_fmadd_ps(x0h, gh, g0_h);
                u0_l = _mm256_fmadd_ps(x0l, ul, u0_l);
                u0_h = _mm256_fmadd_ps(x0h, uh, u0_h);
                g1_l = _mm256_fmadd_ps(x1l, gl, g1_l);
                g1_h = _mm256_fmadd_ps(x1h, gh, g1_h);
                u1_l = _mm256_fmadd_ps(x1l, ul, u1_l);
                u1_h = _mm256_fmadd_ps(x1h, uh, u1_h);
            }
            k += LANES;
        }
        out[0] = unsafe {
            (
                reduce_pair_e4m3(g0_l, g0_h, x0, gate, gate_scale, k, form),
                reduce_pair_e4m3(u0_l, u0_h, x0, up, up_scale, k, form),
            )
        };
        out[1] = unsafe {
            (
                reduce_pair_e4m3(g1_l, g1_h, x1, gate, gate_scale, k, form),
                reduce_pair_e4m3(u1_l, u1_h, x1, up, up_scale, k, form),
            )
        };
        return;
    }
    // Decodes `gate` once for all rows, then `up` once for all rows.
    unsafe {
        down_rows_e4m3_pair::<false>(x_buf, row_offsets, gate, gate_scale, out, scratch_w, form);
        down_rows_e4m3_pair::<true>(x_buf, row_offsets, up, up_scale, out, scratch_w, form);
    }
}

#[target_feature(enable = "avx2,fma")]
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
    let factor = _mm256_set1_ps(down_scale.to_f32());
    let save_decoded = row_offsets.len() > 4;
    let mut cursor = 0;
    let mut write_slot = |idx: usize, val: f32| {
        if SECOND {
            out[idx].1 = val;
        } else {
            out[idx].0 = val;
        }
    };
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let use_saved = save_decoded && cursor > 0;
        let mut l = [_mm256_setzero_ps(); 4];
        let mut h = [_mm256_setzero_ps(); 4];
        let mut k = 0;
        while k + LANES <= width {
            unsafe {
                let (wl, wh) = if use_saved {
                    (
                        _mm256_loadu_ps(scratch_w.as_ptr().add(k)),
                        _mm256_loadu_ps(scratch_w.as_ptr().add(k + 8)),
                    )
                } else {
                    let (wl, wh) = decode16_scaled(down.as_ptr().add(k), factor);
                    if save_decoded {
                        _mm256_storeu_ps(scratch_w.as_mut_ptr().add(k), wl);
                        _mm256_storeu_ps(scratch_w.as_mut_ptr().add(k + 8), wh);
                    }
                    (wl, wh)
                };
                for r in 0..chunk {
                    let xp = x_buf.as_ptr().add(row_offsets[cursor + r] + k);
                    l[r] = _mm256_fmadd_ps(_mm256_loadu_ps(xp), wl, l[r]);
                    h[r] = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(8)), wh, h[r]);
                }
            }
            k += LANES;
        }
        for r in 0..chunk {
            let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            let val = unsafe { reduce_pair_e4m3(l[r], h[r], xr, down, down_scale, k, form) };
            write_slot(cursor + r, val);
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx2,fma")]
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
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        match chunk {
            1 => {
                let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                out[cursor] = unsafe { dot(x0, down, form) };
            }
            2 => {
                let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                let mut l0 = _mm256_setzero_ps();
                let mut h0 = _mm256_setzero_ps();
                let mut l1 = _mm256_setzero_ps();
                let mut h1 = _mm256_setzero_ps();
                let mut k = 0;
                while k + LANES <= width {
                    unsafe {
                        let wl = widen8(down.as_ptr().add(k));
                        let wh = widen8(down.as_ptr().add(k + 8));
                        l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                        h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                        l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                        h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                    }
                    k += LANES;
                }
                out[cursor] = unsafe { reduce_pair(l0, h0, x0, down, k, form) };
                out[cursor + 1] = unsafe { reduce_pair(l1, h1, x1, down, k, form) };
            }
            3 => {
                let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                let x2 = &x_buf[row_offsets[cursor + 2]..row_offsets[cursor + 2] + width];
                let mut l0 = _mm256_setzero_ps();
                let mut h0 = _mm256_setzero_ps();
                let mut l1 = _mm256_setzero_ps();
                let mut h1 = _mm256_setzero_ps();
                let mut l2 = _mm256_setzero_ps();
                let mut h2 = _mm256_setzero_ps();
                let mut k = 0;
                while k + LANES <= width {
                    unsafe {
                        let wl = widen8(down.as_ptr().add(k));
                        let wh = widen8(down.as_ptr().add(k + 8));
                        l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                        h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                        l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                        h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                        l2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k)), wl, l2);
                        h2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k + 8)), wh, h2);
                    }
                    k += LANES;
                }
                out[cursor] = unsafe { reduce_pair(l0, h0, x0, down, k, form) };
                out[cursor + 1] = unsafe { reduce_pair(l1, h1, x1, down, k, form) };
                out[cursor + 2] = unsafe { reduce_pair(l2, h2, x2, down, k, form) };
            }
            _ => {
                let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                let x2 = &x_buf[row_offsets[cursor + 2]..row_offsets[cursor + 2] + width];
                let x3 = &x_buf[row_offsets[cursor + 3]..row_offsets[cursor + 3] + width];
                let mut l0 = _mm256_setzero_ps();
                let mut h0 = _mm256_setzero_ps();
                let mut l1 = _mm256_setzero_ps();
                let mut h1 = _mm256_setzero_ps();
                let mut l2 = _mm256_setzero_ps();
                let mut h2 = _mm256_setzero_ps();
                let mut l3 = _mm256_setzero_ps();
                let mut h3 = _mm256_setzero_ps();
                let mut k = 0;
                while k + LANES <= width {
                    unsafe {
                        let wl = widen8(down.as_ptr().add(k));
                        let wh = widen8(down.as_ptr().add(k + 8));
                        l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                        h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                        l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                        h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                        l2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k)), wl, l2);
                        h2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k + 8)), wh, h2);
                        l3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.as_ptr().add(k)), wl, l3);
                        h3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.as_ptr().add(k + 8)), wh, h3);
                    }
                    k += LANES;
                }
                out[cursor] = unsafe { reduce_pair(l0, h0, x0, down, k, form) };
                out[cursor + 1] = unsafe { reduce_pair(l1, h1, x1, down, k, form) };
                out[cursor + 2] = unsafe { reduce_pair(l2, h2, x2, down, k, form) };
                out[cursor + 3] = unsafe { reduce_pair(l3, h3, x3, down, k, form) };
            }
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx2,fma")]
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
    assert!(
        scratch_w.len() >= width,
        "down_rows_e4m3 scratch_w smaller than width"
    );
    let factor = _mm256_set1_ps(down_scale.to_f32());
    let save_decoded = row_offsets.len() > 4;
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let use_saved = save_decoded && cursor > 0;
        match chunk {
            1 => {
                let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                let mut l0 = _mm256_setzero_ps();
                let mut h0 = _mm256_setzero_ps();
                let mut k = 0;
                while k + LANES <= width {
                    unsafe {
                        let (wl, wh) = if use_saved {
                            (
                                _mm256_loadu_ps(scratch_w.as_ptr().add(k)),
                                _mm256_loadu_ps(scratch_w.as_ptr().add(k + 8)),
                            )
                        } else {
                            decode16_scaled(down.as_ptr().add(k), factor)
                        };
                        l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                        h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                    }
                    k += LANES;
                }
                out[cursor] = unsafe { reduce_pair_e4m3(l0, h0, x0, down, down_scale, k, form) };
            }
            2 => {
                let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                let mut l0 = _mm256_setzero_ps();
                let mut h0 = _mm256_setzero_ps();
                let mut l1 = _mm256_setzero_ps();
                let mut h1 = _mm256_setzero_ps();
                let mut k = 0;
                while k + LANES <= width {
                    unsafe {
                        let (wl, wh) = if use_saved {
                            (
                                _mm256_loadu_ps(scratch_w.as_ptr().add(k)),
                                _mm256_loadu_ps(scratch_w.as_ptr().add(k + 8)),
                            )
                        } else {
                            decode16_scaled(down.as_ptr().add(k), factor)
                        };
                        l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                        h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                        l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                        h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                    }
                    k += LANES;
                }
                out[cursor] = unsafe { reduce_pair_e4m3(l0, h0, x0, down, down_scale, k, form) };
                out[cursor + 1] =
                    unsafe { reduce_pair_e4m3(l1, h1, x1, down, down_scale, k, form) };
            }
            3 => {
                let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                let x2 = &x_buf[row_offsets[cursor + 2]..row_offsets[cursor + 2] + width];
                let mut l0 = _mm256_setzero_ps();
                let mut h0 = _mm256_setzero_ps();
                let mut l1 = _mm256_setzero_ps();
                let mut h1 = _mm256_setzero_ps();
                let mut l2 = _mm256_setzero_ps();
                let mut h2 = _mm256_setzero_ps();
                let mut k = 0;
                while k + LANES <= width {
                    unsafe {
                        let (wl, wh) = if use_saved {
                            (
                                _mm256_loadu_ps(scratch_w.as_ptr().add(k)),
                                _mm256_loadu_ps(scratch_w.as_ptr().add(k + 8)),
                            )
                        } else {
                            decode16_scaled(down.as_ptr().add(k), factor)
                        };
                        l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                        h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                        l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                        h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                        l2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k)), wl, l2);
                        h2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k + 8)), wh, h2);
                    }
                    k += LANES;
                }
                out[cursor] = unsafe { reduce_pair_e4m3(l0, h0, x0, down, down_scale, k, form) };
                out[cursor + 1] =
                    unsafe { reduce_pair_e4m3(l1, h1, x1, down, down_scale, k, form) };
                out[cursor + 2] =
                    unsafe { reduce_pair_e4m3(l2, h2, x2, down, down_scale, k, form) };
            }
            _ => {
                let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                let x2 = &x_buf[row_offsets[cursor + 2]..row_offsets[cursor + 2] + width];
                let x3 = &x_buf[row_offsets[cursor + 3]..row_offsets[cursor + 3] + width];
                let mut l0 = _mm256_setzero_ps();
                let mut h0 = _mm256_setzero_ps();
                let mut l1 = _mm256_setzero_ps();
                let mut h1 = _mm256_setzero_ps();
                let mut l2 = _mm256_setzero_ps();
                let mut h2 = _mm256_setzero_ps();
                let mut l3 = _mm256_setzero_ps();
                let mut h3 = _mm256_setzero_ps();
                let mut k = 0;
                while k + LANES <= width {
                    unsafe {
                        let (wl, wh) = if use_saved {
                            (
                                _mm256_loadu_ps(scratch_w.as_ptr().add(k)),
                                _mm256_loadu_ps(scratch_w.as_ptr().add(k + 8)),
                            )
                        } else {
                            let (wl, wh) = decode16_scaled(down.as_ptr().add(k), factor);
                            if save_decoded {
                                _mm256_storeu_ps(scratch_w.as_mut_ptr().add(k), wl);
                                _mm256_storeu_ps(scratch_w.as_mut_ptr().add(k + 8), wh);
                            }
                            (wl, wh)
                        };
                        l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                        h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                        l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                        h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                        l2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k)), wl, l2);
                        h2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k + 8)), wh, h2);
                        l3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.as_ptr().add(k)), wl, l3);
                        h3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.as_ptr().add(k + 8)), wh, h3);
                    }
                    k += LANES;
                }
                out[cursor] = unsafe { reduce_pair_e4m3(l0, h0, x0, down, down_scale, k, form) };
                out[cursor + 1] =
                    unsafe { reduce_pair_e4m3(l1, h1, x1, down, down_scale, k, form) };
                out[cursor + 2] =
                    unsafe { reduce_pair_e4m3(l2, h2, x2, down, down_scale, k, form) };
                out[cursor + 3] =
                    unsafe { reduce_pair_e4m3(l3, h3, x3, down, down_scale, k, form) };
            }
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
#[inline]
unsafe fn reduce_512(acc: __m512, x: &[f32], weights: &[bf16], mut k: usize, form: Form) -> f32 {
    let mut lanes = [0f32; LANES];
    unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), acc) };
    while k < x.len() {
        let lane = k % LANES;
        lanes[lane] = x[k].mul_add(f32::from(weights[k]), lanes[lane]);
        k += 1;
    }
    form.reduce(&mut lanes)
}

#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
#[inline]
unsafe fn reduce_e4m3_512(
    acc: __m512,
    x: &[f32],
    codes: &[u8],
    scale: bf16,
    mut k: usize,
    form: Form,
) -> f32 {
    let mut lanes = [0f32; LANES];
    unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), acc) };
    while k < x.len() {
        let lane = k % LANES;
        let weight = f32::from(crate::numerics::fp8::effective_weight(codes[k], scale));
        lanes[lane] = x[k].mul_add(weight, lanes[lane]);
        k += 1;
    }
    form.reduce(&mut lanes)
}

#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
pub(super) unsafe fn dot_512(x: &[f32], weights: &[bf16], form: Form) -> f32 {
    if form == Form::Lane8 {
        return unsafe { dot_lane8(x, weights) };
    }
    assert_eq!(x.len(), weights.len(), "dot operand width mismatch");
    let mut acc = _mm512_setzero_ps();
    let mut k = 0;
    while k + LANES <= x.len() {
        unsafe {
            let xv = _mm512_loadu_ps(x.as_ptr().add(k));
            acc = _mm512_fmadd_ps(xv, widen16(weights.as_ptr().add(k)), acc);
        }
        k += LANES;
    }
    unsafe { reduce_512(acc, x, weights, k, form) }
}

#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
#[inline]
unsafe fn widen16(values: *const bf16) -> __m512 {
    unsafe {
        let packed = _mm256_loadu_si256(values as *const __m256i);
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(packed), 16))
    }
}

/// Decodes 16 E4M3 weights, multiplies by `factor`, and rounds to BF16 (RNE, preserving subnormals).
#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
#[inline]
unsafe fn decode16_scaled_512(codes: *const u8, factor: __m512) -> __m512 {
    unsafe {
        let bf16_16 = decode16_bf16_bits(codes);
        let w_f32 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf16_16), 16));
        let scaled = _mm512_mul_ps(w_f32, factor);
        let bits = _mm512_castps_si512(scaled);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
        let bias = _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb);
        let rounded = _mm512_add_epi32(bits, bias);
        _mm512_castsi512_ps(_mm512_and_si512(rounded, _mm512_set1_epi32(-65536)))
    }
}

#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
pub(super) unsafe fn dot_e4m3_512(x: &[f32], codes: &[u8], scale: bf16, form: Form) -> f32 {
    if form == Form::Lane8 {
        return unsafe { dot_e4m3_lane8(x, codes, scale) };
    }
    assert_eq!(x.len(), codes.len(), "dot operand width mismatch");
    let factor = _mm512_set1_ps(scale.to_f32());
    let mut acc = _mm512_setzero_ps();
    let mut k = 0;
    while k + LANES <= x.len() {
        unsafe {
            let xv = _mm512_loadu_ps(x.as_ptr().add(k));
            let weights = decode16_scaled_512(codes.as_ptr().add(k), factor);
            acc = _mm512_fmadd_ps(xv, weights, acc);
        }
        k += LANES;
    }
    unsafe { reduce_e4m3_512(acc, x, codes, scale, k, form) }
}

/// 512-bit 8-row tiled BF16 matvec for `Form::Lane16`.
#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
pub(super) unsafe fn down_rows_512(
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
        let chunk = (row_offsets.len() - cursor).min(8);
        let mut acc = [_mm512_setzero_ps(); 8];
        let mut k = 0;
        while k + LANES <= width {
            unsafe {
                let w = widen16(down.as_ptr().add(k));
                for r in 0..chunk {
                    let xv = _mm512_loadu_ps(x_buf.as_ptr().add(row_offsets[cursor + r] + k));
                    acc[r] = _mm512_fmadd_ps(xv, w, acc[r]);
                }
            }
            k += LANES;
        }
        for r in 0..chunk {
            let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = unsafe { reduce_512(acc[r], xr, down, k, form) };
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
pub(super) unsafe fn down_rows_e4m3_512(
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
        "down_rows_e4m3_512 scratch_w smaller than width"
    );
    let factor = _mm512_set1_ps(down_scale.to_f32());
    let save_decoded = row_offsets.len() > 8;
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(8);
        let use_saved = save_decoded && cursor > 0;
        let mut acc = [_mm512_setzero_ps(); 8];
        let mut k = 0;
        while k + LANES <= width {
            unsafe {
                let w = if use_saved {
                    _mm512_loadu_ps(scratch_w.as_ptr().add(k))
                } else {
                    let w = decode16_scaled_512(down.as_ptr().add(k), factor);
                    if save_decoded {
                        _mm512_storeu_ps(scratch_w.as_mut_ptr().add(k), w);
                    }
                    w
                };
                for r in 0..chunk {
                    let xv = _mm512_loadu_ps(x_buf.as_ptr().add(row_offsets[cursor + r] + k));
                    acc[r] = _mm512_fmadd_ps(xv, w, acc[r]);
                }
            }
            k += LANES;
        }
        for r in 0..chunk {
            let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = unsafe { reduce_e4m3_512(acc[r], xr, down, down_scale, k, form) };
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
unsafe fn down_rows_e4m3_512_pair<const SECOND: bool>(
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
        "down_rows_e4m3_512 scratch_w smaller than width"
    );
    let factor = _mm512_set1_ps(down_scale.to_f32());
    let save_decoded = row_offsets.len() > 8;
    let mut cursor = 0;
    let mut write_slot = |idx: usize, val: f32| {
        if SECOND {
            out[idx].1 = val;
        } else {
            out[idx].0 = val;
        }
    };
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(8);
        let use_saved = save_decoded && cursor > 0;
        let mut acc = [_mm512_setzero_ps(); 8];
        let mut k = 0;
        while k + LANES <= width {
            unsafe {
                let w = if use_saved {
                    _mm512_loadu_ps(scratch_w.as_ptr().add(k))
                } else {
                    let w = decode16_scaled_512(down.as_ptr().add(k), factor);
                    if save_decoded {
                        _mm512_storeu_ps(scratch_w.as_mut_ptr().add(k), w);
                    }
                    w
                };
                for r in 0..chunk {
                    let xv = _mm512_loadu_ps(x_buf.as_ptr().add(row_offsets[cursor + r] + k));
                    acc[r] = _mm512_fmadd_ps(xv, w, acc[r]);
                }
            }
            k += LANES;
        }
        for r in 0..chunk {
            let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            let val = unsafe { reduce_e4m3_512(acc[r], xr, down, down_scale, k, form) };
            write_slot(cursor + r, val);
        }
        cursor += chunk;
    }
}

/// 512-bit 4-row fused gate+up matvec for `Form::Lane16`.
#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
pub(super) unsafe fn gate_up_512(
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
    let mut cursor = 0;
    while cursor < row_offsets.len() {
        let chunk = (row_offsets.len() - cursor).min(4);
        let mut g_acc = [_mm512_setzero_ps(); 4];
        let mut u_acc = [_mm512_setzero_ps(); 4];
        let mut k = 0;
        while k + LANES <= width {
            unsafe {
                let g = widen16(gate.as_ptr().add(k));
                let u = widen16(up.as_ptr().add(k));
                for r in 0..chunk {
                    let xv = _mm512_loadu_ps(x_buf.as_ptr().add(row_offsets[cursor + r] + k));
                    g_acc[r] = _mm512_fmadd_ps(xv, g, g_acc[r]);
                    u_acc[r] = _mm512_fmadd_ps(xv, u, u_acc[r]);
                }
            }
            k += LANES;
        }
        for r in 0..chunk {
            let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
            out[cursor + r] = unsafe {
                (
                    reduce_512(g_acc[r], xr, gate, k, form),
                    reduce_512(u_acc[r], xr, up, k, form),
                )
            };
        }
        cursor += chunk;
    }
}

#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
pub(super) unsafe fn gate_up_e4m3_512(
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
    if row_offsets.len() <= 4 {
        let g_factor = _mm512_set1_ps(gate_scale.to_f32());
        let u_factor = _mm512_set1_ps(up_scale.to_f32());
        let chunk = row_offsets.len();
        let mut g_acc = [_mm512_setzero_ps(); 4];
        let mut u_acc = [_mm512_setzero_ps(); 4];
        let mut k = 0;
        while k + LANES <= width {
            unsafe {
                let g = decode16_scaled_512(gate.as_ptr().add(k), g_factor);
                let u = decode16_scaled_512(up.as_ptr().add(k), u_factor);
                for r in 0..chunk {
                    let xv = _mm512_loadu_ps(x_buf.as_ptr().add(row_offsets[r] + k));
                    g_acc[r] = _mm512_fmadd_ps(xv, g, g_acc[r]);
                    u_acc[r] = _mm512_fmadd_ps(xv, u, u_acc[r]);
                }
            }
            k += LANES;
        }
        for r in 0..chunk {
            let xr = &x_buf[row_offsets[r]..row_offsets[r] + width];
            out[r] = unsafe {
                (
                    reduce_e4m3_512(g_acc[r], xr, gate, gate_scale, k, form),
                    reduce_e4m3_512(u_acc[r], xr, up, up_scale, k, form),
                )
            };
        }
        return;
    }
    unsafe {
        down_rows_e4m3_512_pair::<false>(
            x_buf,
            row_offsets,
            gate,
            gate_scale,
            out,
            scratch_w,
            form,
        );
        down_rows_e4m3_512_pair::<true>(x_buf, row_offsets, up, up_scale, out, scratch_w, form);
    }
}

#[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
pub(super) unsafe fn round_512(values: &[f32], out: &mut [bf16], _form: Form) {
    assert_eq!(values.len(), out.len(), "round operand width mismatch");
    let c_7fff = _mm512_set1_epi32(0x7fff);
    let c_1 = _mm512_set1_epi32(1);
    let mut k = 0;
    while k + 16 <= values.len() {
        let v = unsafe { _mm512_loadu_ps(values.as_ptr().add(k)) };
        if _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v) == 0 {
            let bits = _mm512_castps_si512(v);
            let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), c_1);
            let rounded =
                _mm512_srli_epi32(_mm512_add_epi32(bits, _mm512_add_epi32(c_7fff, lsb)), 16);
            let packed = _mm512_cvtepi32_epi16(rounded);
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(k).cast(), packed) };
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
