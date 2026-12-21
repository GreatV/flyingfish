use super::{
    Form, Fp8Pair, LANES, assert_row_offsets, bf16, dot_e4m3_lane8, dot_lane8,
    down_rows_e4m3_lane8_impl, down_rows_lane8_impl, gate_up_e4m3_lane8_impl, gate_up_lane8_impl,
};
use std::arch::x86_64::*;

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
pub(super) unsafe fn widen8(values: *const bf16) -> __m256 {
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
pub(in crate::backend::cpu::expert_ffn) unsafe fn decode16_vpshufb(
    codes: *const u8,
) -> (__m256, __m256) {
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
pub(super) unsafe fn decode16_scaled(codes: *const u8, factor: __m256) -> (__m256, __m256) {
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
