use crate::backend::cuda::contracts::{Tensor, TensorMut, dense_layout};
#[cfg(feature = "cuda")]
use crate::fp8::{decode_e4m3, encode_e4m3};
#[cfg(feature = "cuda")]
use half::bf16;
use std::mem::size_of;

#[cfg(feature = "cuda")]
const E2M1: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub(crate) fn pattern(seed: usize, phase: f64) -> f64 {
    (seed as f64 * 0.6180339887498949 + phase).sin()
}

#[cfg(feature = "cuda")]
pub(crate) fn e8m0_value(code: u8) -> f64 {
    let exp = i64::from(code) - 127;
    f64::from_bits(((exp + 1023) as u64) << 52)
}

pub(crate) fn e8m0_value_nan(code: u8) -> f64 {
    if code == 0xff {
        return f64::NAN;
    }
    let exponent = i64::from(code) - 127;
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

pub(crate) fn log2_ceil(value: f32) -> i32 {
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    exponent + i32::from((bits & 0x7fffff) != 0)
}

pub(crate) fn fake<T: Copy, const R: usize>(shape: [u32; R], ptr: u64) -> Tensor<T, R> {
    let (stride, count) = dense_layout(shape).expect("dense layout");
    unsafe { Tensor::new(ptr, shape, stride, count * size_of::<T>() as u64).expect("fake tensor") }
}

pub(crate) fn fake_mut<T: Copy, const R: usize>(shape: [u32; R], ptr: u64) -> TensorMut<T, R> {
    let (stride, count) = dense_layout(shape).expect("dense layout");
    unsafe {
        TensorMut::new(ptr, shape, stride, count * size_of::<T>() as u64).expect("fake tensor")
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn act_quant_cpu(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let groups = x.len() / 32;
    let mut codes = vec![0u8; x.len()];
    let mut scales = vec![0u8; groups];
    for g in 0..groups {
        let slice = &x[g * 32..(g + 1) * 32];
        let amax = slice
            .iter()
            .fold(0.0f32, |a, &v| a.max(v.abs()))
            .max(1e-4f32);
        let exp = log2_ceil(amax * (1.0f32 / 448.0f32));
        let scale = f32::from_bits(((exp + 127) as u32) << 23);
        scales[g] = (exp + 127) as u8;
        for i in 0..32 {
            codes[g * 32 + i] = encode_e4m3((slice[i] / scale).clamp(-448.0, 448.0));
        }
    }
    (codes, scales)
}

#[cfg(feature = "cuda")]
pub(crate) fn nibble_at(row: usize, k: usize) -> u8 {
    let mut hash = (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (row as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 32;
    (hash % 16) as u8
}

#[cfg(feature = "cuda")]
pub(crate) fn packed_row(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * (cols / 2)];
    for r in 0..rows {
        for i in 0..cols / 2 {
            out[r * (cols / 2) + i] =
                nibble_at(r + seed, 2 * i) | (nibble_at(r + seed, 2 * i + 1) << 4);
        }
    }
    out
}

#[cfg(feature = "cuda")]
pub(crate) fn scale_rows(rows: usize, blocks: usize, seed: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * blocks];
    for r in 0..rows {
        for b in 0..blocks {
            out[r * blocks + b] = 124 + (((r + seed) * 3 + b * 5) % 4) as u8;
        }
    }
    out
}

#[cfg(feature = "cuda")]
pub(crate) struct ExpertHost {
    pub(crate) gate_codes: Vec<u8>,
    pub(crate) gate_scales: Vec<u8>,
    pub(crate) up_codes: Vec<u8>,
    pub(crate) up_scales: Vec<u8>,
    pub(crate) down_codes: Vec<u8>,
    pub(crate) down_scales: Vec<u8>,
}

#[cfg(feature = "cuda")]
impl ExpertHost {
    pub(crate) fn new(seed: usize, hidden: usize, inter: usize) -> Self {
        Self {
            gate_codes: packed_row(inter, hidden, seed),
            gate_scales: scale_rows(inter, hidden / 32, seed),
            up_codes: packed_row(inter, hidden, seed + 3),
            up_scales: scale_rows(inter, hidden / 32, seed + 3),
            down_codes: packed_row(hidden, inter, seed + 5),
            down_scales: scale_rows(hidden, inter / 32, seed + 5),
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn w4a8_oracle_row(
    x: &[bf16],
    ex: &ExpertHost,
    route_weight: f32,
    limit: f32,
    clamp: bool,
) -> Vec<f64> {
    let hidden = x.len();
    let h_blocks = hidden / 32;
    let inter = ex.gate_scales.len() / h_blocks;
    let xf: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let (ac, as_) = act_quant_cpu(&xf);
    let h_half = hidden / 2;
    let mut h_bf16 = vec![0.0f32; inter];
    for (row, h_slot) in h_bf16.iter_mut().enumerate().take(inter) {
        let (mut g_acc, mut u_acc) = (0.0f64, 0.0f64);
        for (b, &a_scale) in as_.iter().enumerate().take(h_blocks) {
            let (mut gs, mut us) = (0.0f64, 0.0f64);
            for k in 0..32 {
                let idx = b * 32 + k;
                let a = f64::from(decode_e4m3(ac[idx]));
                let gb = ex.gate_codes[row * h_half + idx / 2];
                let ub = ex.up_codes[row * h_half + idx / 2];
                let gn = if (idx & 1) == 0 { gb & 15 } else { gb >> 4 };
                let un = if (idx & 1) == 0 { ub & 15 } else { ub >> 4 };
                gs += E2M1[usize::from(gn)] * a;
                us += E2M1[usize::from(un)] * a;
            }
            let sa = e8m0_value(a_scale);
            g_acc += gs * sa * e8m0_value(ex.gate_scales[row * h_blocks + b]);
            u_acc += us * sa * e8m0_value(ex.up_scales[row * h_blocks + b]);
        }
        let g0 = f64::from(bf16::from_f32(g_acc as f32).to_f32());
        let u0 = f64::from(bf16::from_f32(u_acc as f32).to_f32());
        let (g, u) = if clamp {
            (
                g0.min(f64::from(limit)),
                u0.clamp(-f64::from(limit), f64::from(limit)),
            )
        } else {
            (g0, u0)
        };
        let silu = (g / (1.0 + (-g).exp())) as f32;
        *h_slot = bf16::from_f32((silu * u as f32) * route_weight).to_f32();
    }
    let (hc, hs) = act_quant_cpu(&h_bf16);
    let i_blocks = inter / 32;
    let i_half = inter / 2;
    let mut out = vec![0.0f64; hidden];
    for (d, out_slot) in out.iter_mut().enumerate().take(hidden) {
        let mut acc = 0.0f64;
        for (b, &h_scale) in hs.iter().enumerate().take(i_blocks) {
            let mut sum = 0.0f64;
            for k in 0..32 {
                let idx = b * 32 + k;
                let a = f64::from(decode_e4m3(hc[idx]));
                let db = ex.down_codes[d * i_half + idx / 2];
                let dn = if (idx & 1) == 0 { db & 15 } else { db >> 4 };
                sum += E2M1[usize::from(dn)] * a;
            }
            acc += sum * e8m0_value(h_scale) * e8m0_value(ex.down_scales[d * i_blocks + b]);
        }
        *out_slot = f64::from(bf16::from_f32(acc as f32).to_f32());
    }
    out
}
