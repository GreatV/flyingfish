use super::avx2::decode16_bf16_bits;
use super::{
    Form, Fp8Pair, LANES, assert_row_offsets, bf16, dot_e4m3_lane8, dot_lane8,
    down_rows_e4m3_lane8_impl, down_rows_lane8_impl, gate_up_e4m3_lane8_impl, gate_up_lane8_impl,
};
use std::arch::x86_64::*;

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
