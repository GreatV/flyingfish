use super::*;
use crate::backend::cuda::Device;
use crate::backend::cuda::moe::testing;
use crate::fp8::decode_e4m3;
use anyhow::ensure;
use half::bf16;
use std::mem::size_of;

const HEADS: usize = 64;
const HEAD_DIM: usize = 512;
const WINDOW: usize = 128;
const ROPE_TAIL: usize = 64;

/// BF16 ULP distance of two outputs; 1 is the accepted BF16 rounding step.
const OUTPUT_ULP_TOL: u32 = 1;
/// FP32-vs-FP64 output difference for |q| <= 1 and |k| <= 0.5: the 512-term
/// dot over 12 rounding levels gives 12*2^-24*256 = 1.8e-4, times the
/// 512^-0.5 score scale 8.1e-6, times three softmax-weight terms 1.2e-5,
/// plus the 128-term weighted sum 3.8e-6: 1.6e-5 < 3e-5.
const OUTPUT_ABS_TOL: f64 = 3e-5;

/// Golden-ratio stride: the phase sequence never repeats.
fn pattern(seed: usize, phase: f64) -> f64 {
    (seed as f64 * 0.6180339887498949 + phase).sin() * 0.75
}

/// E4M3 codes of the fixture, including the subnormal range.
const CODES: [u8; 23] = [
    0x00, 0x01, 0x07, 0x08, 0x0c, 0x38, 0x3c, 0x44, 0x7e, 0x7d, 0xfe, 0x80, 0x2e, 0x50, 0x68, 0x71,
    0x04, 0x10, 0x20, 0x30, 0x48, 0x58, 0x6c,
];

/// E8M0FN scale: the value is 2^(code - 127); 0xff is NaN.
fn e8m0_value(code: u8) -> f64 {
    if code == 0xff {
        return f64::NAN;
    }
    let exponent = i64::from(code) - 127;
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

/// One call of the op.
#[derive(Clone, Debug)]
struct Fixture {
    head_dim: usize,
    nblocks: usize,
    q: Vec<bf16>,
    codes: Vec<u8>,
    scales: Vec<u8>,
    slot_ids: Vec<i32>,
    sink: Vec<f32>,
    inv_rotary: Vec<f32>,
}

impl Fixture {
    /// Dequantized ring value of one code.
    fn value(&self, row: usize, dim: usize) -> f64 {
        let code = self.codes[row * self.head_dim + dim];
        let scale = self.scales[row * self.nblocks + dim / 32];
        f64::from(decode_e4m3(code)) * e8m0_value(scale)
    }
}

/// Fixture whose strides are coprime with the shape strides in play.
fn fixture(heads: usize, head_dim: usize, window: usize, slots: usize, seed: usize) -> Fixture {
    let nblocks = head_dim / 32;
    let q: Vec<bf16> = (0..heads * head_dim)
        .map(|i| bf16::from_f32(pattern(seed + i, 0.11) as f32))
        .collect();
    let codes: Vec<u8> = (0..window * head_dim)
        .map(|i| CODES[(i / head_dim * 29 + i % head_dim * 7 + seed) % CODES.len()])
        .collect();
    let scales: Vec<u8> = (0..window * nblocks)
        .map(|i| 115 + ((i / nblocks * 5 + i % nblocks * 7 + seed) % 3) as u8)
        .collect();
    // The ring of a decode step at position 300 holds 128 valid slots; the
    // visible order is oldest first (model definition, get_window_topk_idxs).
    let oldest = 300 % window + 1;
    let slot_ids: Vec<i32> = (0..slots).map(|i| ((oldest + i) % window) as i32).collect();
    let sink: Vec<f32> = (0..heads)
        .map(|h| (pattern(seed + h * 13, 2.7) * 2.0) as f32)
        .collect();
    let inv_rotary: Vec<f32> = (0..ROPE_TAIL)
        .map(|i| {
            let angle = -((i / 2) as f64) * 0.37 - 0.11;
            if i % 2 == 0 {
                angle.cos() as f32
            } else {
                angle.sin() as f32
            }
        })
        .collect();
    let fixture = Fixture {
        head_dim,
        nblocks,
        q,
        codes,
        scales,
        slot_ids,
        sink,
        inv_rotary,
    };
    // The frozen output tolerance assumes these magnitudes.
    for slot in 0..window {
        for dim in 0..head_dim {
            let value = fixture.value(slot, dim);
            assert!(
                value.abs() <= 0.5,
                "latent window attention fixture value {value} exceeds 0.5"
            );
        }
    }
    fixture
}

/// FP64 reference of the latent window attention.
struct Oracle {
    heads: usize,
    head_dim: usize,
    slots: usize,
    rope_tail: usize,
    scale: f64,
}

impl Oracle {
    fn new(heads: usize, head_dim: usize, slots: usize, rope_tail: usize) -> Self {
        Self {
            heads,
            head_dim,
            slots,
            rope_tail,
            scale: (head_dim as f64).powf(-0.5),
        }
    }

    // 2026-10-29: the oracle includes blocked BF16 P and pre-rotary BF16 stores; limits are unchanged.
    fn forward_f64(&self, fx: &Fixture, round_stores: bool) -> Vec<f64> {
        let mut out = vec![0.0f64; self.heads * self.head_dim];
        for head in 0..self.heads {
            let q: Vec<f64> = (0..self.head_dim)
                .map(|d| f64::from(fx.q[head * self.head_dim + d].to_f32()))
                .collect();
            let mut scores = Vec::with_capacity(self.slots);
            for s in 0..self.slots {
                let row = fx.slot_ids[s] as usize;
                let mut dot = 0.0f64;
                for (d, qv) in q.iter().enumerate() {
                    dot += qv * fx.value(row, d);
                }
                scores.push(dot * self.scale);
            }
            let mut maximum = f64::NEG_INFINITY;
            let mut denom = 0.0;
            let mut acc = vec![0.0f64; self.head_dim];
            for (block, values) in scores.chunks(64).enumerate() {
                let next = values.iter().copied().fold(maximum, f64::max);
                let rescale = (maximum - next).exp();
                denom *= rescale;
                for a in &mut acc {
                    *a *= rescale;
                }
                let mut block_sum = 0.0;
                for (offset, score) in values.iter().enumerate() {
                    let row = fx.slot_ids[block * 64 + offset] as usize;
                    let probability = (score - next).exp();
                    block_sum += probability;
                    let stored = if round_stores {
                        f64::from(bf16::from_f32(probability as f32).to_f32())
                    } else {
                        probability
                    };
                    for (d, a) in acc.iter_mut().enumerate() {
                        *a += stored * fx.value(row, d);
                    }
                }
                denom += block_sum;
                maximum = next;
            }
            denom += (f64::from(fx.sink[head]) - maximum).exp();
            for a in &mut acc {
                *a /= denom;
                if round_stores {
                    *a = f64::from(bf16::from_f32(*a as f32).to_f32());
                }
            }
            let tail = self.head_dim - self.rope_tail;
            for i in 0..self.rope_tail / 2 {
                let c = f64::from(fx.inv_rotary[2 * i]);
                let sn = f64::from(fx.inv_rotary[2 * i + 1]);
                let a = acc[tail + 2 * i];
                let b = acc[tail + 2 * i + 1];
                acc[tail + 2 * i] = a * c - b * sn;
                acc[tail + 2 * i + 1] = a * sn + b * c;
            }
            out[head * self.head_dim..(head + 1) * self.head_dim].copy_from_slice(&acc);
        }
        out
    }

    /// BF16 output of the op.
    fn forward(&self, fx: &Fixture) -> Vec<bf16> {
        self.forward_f64(fx, true)
            .iter()
            .map(|value| bf16::from_f32(*value as f32))
            .collect()
    }
}

/// Tensor view over host-side storage, for the validation test.
fn fake<T: Copy, const R: usize>(shape: [u32; R], ptr: u64) -> Tensor<T, R> {
    let (stride, count) = dense_layout(shape).expect("dense layout");
    unsafe { Tensor::new(ptr, shape, stride, count * size_of::<T>() as u64).expect("fake tensor") }
}

#[test]
fn lwa_codec_decodes_e4m3_times_e8m0() {
    // E4M3 value = 2^(e-7)*(1+m/8) for e > 0, m/512 for e == 0.
    let cases = [
        (0x00u8, 127u8, 0.0f64),
        (0x01, 127, 1.0 / 512.0),
        (0x07, 127, 7.0 / 512.0),
        (0x04, 127, 4.0 / 512.0),
        (0x08, 127, 1.0 / 64.0),
        (0x0c, 127, 1.5 / 64.0),
        (0x38, 127, 1.0),
        (0x3c, 127, 1.5),
        (0x44, 127, 3.0),
        (0x7e, 127, 448.0),
        (0x7d, 127, 416.0),
        (0xfe, 127, -448.0),
        (0x80, 127, 0.0),
        (0x30, 127, 0.5),
        (0x38, 117, 1.0 / 1024.0),
        (0x7e, 117, 448.0 / 1024.0),
        (0x01, 137, 1024.0 / 512.0),
        (0x38, 137, 1024.0),
    ];
    for (code, scale, want) in cases {
        let got = f64::from(decode_e4m3(code)) * e8m0_value(scale);
        assert_eq!(
            got, want,
            "latent window attention codec code {code:#04x} scale {scale} gave {got} != {want}"
        );
    }
    // The E8M0 scale is an exact power of two.
    assert_eq!(e8m0_value(127), 1.0);
    assert_eq!(e8m0_value(117), 2.0f64.powi(-10));
    assert_eq!(e8m0_value(137), 1024.0);
    assert!(e8m0_value(0xff).is_nan());
}

#[test]
fn lwa_validation_names_every_failed_extent() {
    let q = fake::<bf16, 2>([HEADS as u32, HEAD_DIM as u32], 0x1000);
    let codes = fake::<u8, 2>([WINDOW as u32, HEAD_DIM as u32], 0x2000);
    let scales = fake::<u8, 2>([WINDOW as u32, (HEAD_DIM / 32) as u32], 0x3000);
    let ids = fake::<i32, 1>([64], 0x4000);
    let sink = fake::<f32, 1>([HEADS as u32], 0x5000);
    let rotary = fake::<f32, 1>([ROPE_TAIL as u32], 0x6000);
    let out = fake::<bf16, 2>([HEADS as u32, HEAD_DIM as u32], 0x7000);
    let inputs = LwaInputs {
        q,
        k_codes: codes,
        k_scales: scales,
        slot_ids: ids,
        sink,
        inv_rotary: rotary,
    };
    validate(inputs, &out).expect("valid latent window attention extents");
    let check = |error: Result<LwaDims>, expected: &str| {
        let error = error
            .expect_err("latent window attention validation accepted a bad extent")
            .to_string();
        assert!(
            error.contains(expected),
            "latent window attention validation error {error:?} does not name {expected}"
        );
    };
    let mut bad = inputs;
    bad.k_codes = fake::<u8, 2>([WINDOW as u32, (HEAD_DIM / 32) as u32], 0x2000);
    check(validate(bad, &out), "k_codes shape");
    let mut bad = inputs;
    bad.k_scales = fake::<u8, 2>([WINDOW as u32, (HEAD_DIM / 64) as u32], 0x3000);
    check(validate(bad, &out), "k_scales shape");
    let mut bad = inputs;
    bad.slot_ids = fake::<i32, 1>([WINDOW as u32 + 1], 0x4000);
    check(validate(bad, &out), "slots");
    let mut bad = inputs;
    bad.sink = fake::<f32, 1>([HEADS as u32 + 1], 0x5000);
    check(validate(bad, &out), "sink len");
    let mut bad = inputs;
    bad.inv_rotary = fake::<f32, 1>([ROPE_TAIL as u32 + 1], 0x6000);
    check(validate(bad, &out), "rope_tail");
    let bad_out = fake::<bf16, 2>([HEADS as u32, HEAD_DIM as u32 + 32], 0x7000);
    check(validate(inputs, &bad_out), "out shape");
}

#[test]
fn lwa_ring_write_validation_names_every_failed_extent() {
    let kv = fake::<bf16, 2>([3, HEAD_DIM as u32], 0x1000);
    let codes = fake::<u8, 2>([WINDOW as u32, HEAD_DIM as u32], 0x2000);
    let scales = fake::<u8, 2>(
        [WINDOW as u32, (HEAD_DIM / 32) as u32],
        codes.ptr + codes.span_bytes,
    );
    let overlapping = fake::<u8, 2>(scales.shape, scales.ptr - 16);
    assert!(validate_ring_write(&kv, 131, &codes, &overlapping).is_err());
    validate_ring_write(&kv, 131, &codes, &scales).expect("valid latent ring write extents");
    let check = |error: Result<()>, expected: &str| {
        let error = error
            .expect_err("latent ring write validation accepted a bad extent")
            .to_string();
        assert!(
            error.contains(expected),
            "latent ring write validation error {error:?} does not name {expected}"
        );
    };
    check(
        validate_ring_write(
            &fake::<bf16, 2>([3, HEAD_DIM as u32 - 16], 0x1000),
            131,
            &codes,
            &scales,
        ),
        "must be a multiple of 32",
    );
    check(
        validate_ring_write(
            &kv,
            131,
            &fake::<u8, 2>([WINDOW as u32, (HEAD_DIM / 32) as u32], 0x2000),
            &scales,
        ),
        "codes shape",
    );
    check(
        validate_ring_write(
            &kv,
            131,
            &codes,
            &fake::<u8, 2>([WINDOW as u32, (HEAD_DIM / 64) as u32], 0x3000),
        ),
        "scales shape",
    );
    check(validate_ring_write(&kv, -1, &codes, &scales), "position");
    validate_ring_write(
        &fake::<bf16, 2>([WINDOW as u32, HEAD_DIM as u32], 0x100000),
        131,
        &codes,
        &scales,
    )
    .expect("a full-window latent ring write is valid");
    check(
        validate_ring_write(
            &fake::<bf16, 2>([WINDOW as u32 + 1, HEAD_DIM as u32], 0x100000),
            131,
            &codes,
            &scales,
        ),
        "exceed the 128-slot window",
    );
}

#[test]
fn lwa_group_project_validation_names_every_failed_extent() {
    const GROUPS: usize = 8;
    const RANK: usize = 1024;
    const WIDTH: usize = 4096;
    let act_codes = fake::<u8, 3>([3, GROUPS as u32, WIDTH as u32], 0x100000);
    let act_scales = fake::<u8, 3>([3, GROUPS as u32, (WIDTH / 32) as u32], 0x200000);
    let w_codes = fake::<u8, 2>([(GROUPS * RANK) as u32, WIDTH as u32], 0x300000);
    let w_scales = fake::<u8, 2>([(GROUPS * RANK / 32) as u32, (WIDTH / 32) as u32], 0x400000);
    let out = fake::<bf16, 2>([3, (GROUPS * RANK) as u32], 0x8000000);
    validate_group_project(&act_codes, &act_scales, &w_codes, &w_scales, &out)
        .expect("valid latent group project extents");
    let check = |error: Result<()>, expected: &str| {
        let error = error
            .expect_err("latent group project validation accepted a bad extent")
            .to_string();
        assert!(
            error.contains(expected),
            "latent group project validation error {error:?} does not name {expected}"
        );
    };
    check(
        validate_group_project(
            &act_codes,
            &act_scales,
            &fake::<u8, 2>([(GROUPS * RANK + 8) as u32, WIDTH as u32], 0x300000),
            &fake::<u8, 2>(
                [((GROUPS * RANK + 8) / 32) as u32, (WIDTH / 32) as u32],
                0x400000,
            ),
            &fake::<bf16, 2>([3, (GROUPS * RANK + 8) as u32], 0x8000000),
        ),
        "rank",
    );
    check(
        validate_group_project(
            &act_codes,
            &fake::<u8, 3>([3, GROUPS as u32, (WIDTH / 64) as u32], 0x200000),
            &w_codes,
            &w_scales,
            &out,
        ),
        "act scales shape",
    );
    check(
        validate_group_project(
            &act_codes,
            &act_scales,
            &fake::<u8, 2>([(GROUPS * RANK) as u32, WIDTH as u32 + 32], 0x300000),
            &w_scales,
            &out,
        ),
        "weight codes width",
    );
    check(
        validate_group_project(
            &act_codes,
            &act_scales,
            &w_codes,
            &fake::<u8, 2>(
                [(GROUPS * RANK / 32) as u32 + 1, (WIDTH / 32) as u32],
                0x400000,
            ),
            &out,
        ),
        "weight scales shape",
    );
    check(
        validate_group_project(
            &act_codes,
            &act_scales,
            &w_codes,
            &w_scales,
            &fake::<bf16, 2>([3, (GROUPS * RANK - 32) as u32], 0x8000000),
        ),
        "out shape",
    );
}

#[test]
fn lwa_sink_enters_the_softmax_denominator() {
    let fx = fixture(4, 64, 16, 8, 3);
    let oracle = Oracle::new(4, 64, 8, 16);
    let with_sink = oracle.forward(&fx);
    let mut zero_sink = fx.clone();
    zero_sink.sink = vec![0.0; fx.sink.len()];
    let without_sink = oracle.forward(&zero_sink);
    assert_ne!(
        with_sink, without_sink,
        "latent window attention sink control escaped"
    );
    // Before the BF16 stores, the sink scales each head by one denominator factor.
    let raw_with = oracle.forward_f64(&fx, false);
    let raw_without = oracle.forward_f64(&zero_sink, false);
    for head in 0..4 {
        let start = head * 64;
        let peak = (start..start + 64)
            .max_by(|a, b| raw_without[*a].abs().total_cmp(&raw_without[*b].abs()))
            .expect("non-empty head");
        let factor = raw_with[peak] / raw_without[peak];
        assert!(
            factor.is_finite() && factor != 0.0,
            "latent window attention sink factor {factor} is degenerate"
        );
        for d in start..start + 64 {
            let want = factor * raw_without[d];
            assert!(
                (raw_with[d] - want).abs() <= 1e-9 * raw_without[peak].abs().max(1e-6),
                "latent window attention sink is not a denominator factor at dim {d}: {} != {want}",
                raw_with[d]
            );
        }
    }
}

#[test]
fn lwa_wrong_slot_exclusion_changes_the_output() {
    let fx = fixture(4, 64, 16, 8, 5);
    let oracle = Oracle::new(4, 64, 8, 16);
    let straight = oracle.forward(&fx);
    let mut excluded = fx.clone();
    let last = excluded.slot_ids.len() - 1;
    excluded.slot_ids[last] = excluded.slot_ids[0];
    let wrong = oracle.forward(&excluded);
    assert_ne!(
        straight, wrong,
        "latent window attention slot exclusion control escaped"
    );
}

#[test]
fn lwa_wrong_scale_order_changes_the_output() {
    let fx = fixture(4, 64, 16, 8, 9);
    let oracle = Oracle::new(4, 64, 8, 16);
    let straight = oracle.forward(&fx);
    let mut shifted = fx.clone();
    for row in 0..16 {
        for block in 0..shifted.nblocks {
            let from = row * shifted.nblocks + (block + 1) % shifted.nblocks;
            let to = row * shifted.nblocks + block;
            shifted.scales[to] = fx.scales[from];
        }
    }
    let wrong = oracle.forward(&shifted);
    assert_ne!(
        straight, wrong,
        "latent window attention scale order control escaped"
    );
}

#[test]
fn lwa_inverse_rope_changes_only_the_output_tail() {
    let fx = fixture(4, 64, 16, 8, 13);
    let oracle = Oracle::new(4, 64, 8, 16);
    let rotated = oracle.forward(&fx);
    let mut identity = fx.clone();
    identity.inv_rotary = (0..ROPE_TAIL)
        .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
        .collect();
    let straight = oracle.forward(&identity);
    assert_ne!(
        rotated, straight,
        "latent window attention inverse rope control escaped"
    );
    let tail = 64 - ROPE_TAIL;
    for head in 0..4 {
        for d in 0..tail {
            let index = head * 64 + d;
            assert_eq!(
                rotated[index].to_bits(),
                straight[index].to_bits(),
                "latent window attention inverse rope changed dim {d} of head {head} outside the tail"
            );
        }
    }
}

#[test]
#[ignore = "requires an admitted GPU"]
fn causal_prefill_matches_chronological_decode() -> Result<()> {
    use crate::backend::cuda::contracts::{SeqRef, view};
    use crate::backend::gpu::CudaSlice;
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = LatentWindowAttention::new(&device.ctx)?;
    let (h, d, w, t) = (HEADS, HEAD_DIM, WINDOW, ROPE_TAIL);
    let fx = fixture(h, d, w, w, 419);
    let sink = s.clone_htod(&fx.sink)?;
    for (prefix, rows) in [(0, 3), (127, 16), (128, 3), (129, 7)] {
        let meta = s.clone_htod(&[
            prefix as i32,
            rows as i32,
            (prefix + rows) as i32,
            640,
            1,
            0,
            0,
            0,
        ])?;
        let seq = SeqRef {
            ptr: view(&meta, s, 0, [8], [1])?.ptr,
        };
        let q = s.clone_htod(
            &(0..rows * h * d)
                .map(|i| bf16::from_f64(pattern(i + 97, 0.4)))
                .collect::<Vec<_>>(),
        )?;
        let mut kv_data = (0..rows * d)
            .map(|i| bf16::from_f64(pattern(i + 741, 0.3)))
            .collect::<Vec<_>>();
        let mut kv = s.clone_htod(&kv_data)?;
        let rot = s.clone_htod(
            &(0..rows * t)
                .map(|i| {
                    let a = (i / 2 + 11) as f32 * 0.03;
                    if i % 2 == 0 { a.cos() } else { a.sin() }
                })
                .collect::<Vec<_>>(),
        )?;
        let mut ring = s.clone_htod(&fx.codes)?;
        let mut rs = s.clone_htod(&fx.scales)?;
        let chunk = testing::zeros::<u8>(s, rows * d)?;
        let scales = testing::zeros::<u8>(s, rows * d / 32)?;
        let slots = testing::zeros::<i32>(s, w)?;
        let out = testing::zeros::<bf16>(s, rows * h * d)?;
        let bank = |buf: &CudaSlice<u8>, n: usize, width: usize| -> Result<_> {
            Ok(TensorMut(view(
                buf,
                s,
                0,
                [n as u32, width as u32],
                [width as u64, 1],
            )?))
        };
        let sk = view(&sink, s, 0, [h as u32], [1])?;
        for r in 0..rows {
            let pos = Position::Sequence {
                meta: seq,
                row: r as u32,
            };
            ops.ring_write(
                s,
                view(&kv, s, r * d, [1, d as u32], [d as u64, 1])?,
                pos,
                &mut bank(&ring, w, d)?,
                &mut bank(&rs, w, d / 32)?,
            )?;
            let mut ids = TensorMut(view(&slots, s, 0, [w as u32], [1])?);
            ops.window_slots(s, &mut ids, pos)?;
            ops.run::<false>(
                s,
                LwaInputs {
                    q: view(&q, s, r * h * d, [h as u32, d as u32], [d as u64, 1])?,
                    k_codes: bank(&ring, w, d)?.0,
                    k_scales: bank(&rs, w, d / 32)?.0,
                    slot_ids: ids.0,
                    sink: sk,
                    inv_rotary: view(&rot, s, r * t, [t as u32], [1])?,
                },
                &mut TensorMut(view(
                    &out,
                    s,
                    r * h * d,
                    [h as u32, d as u32],
                    [d as u64, 1],
                )?),
                0,
                pos,
            )?;
        }
        let reference = s.clone_dtoh(&out)?;
        ensure!(
            reference.iter().all(|v| v.is_finite()),
            "nonfinite scalar reference"
        );
        let bits = |v: Vec<bf16>| v.into_iter().map(|word| word.to_bits()).collect::<Vec<_>>();
        let reference = bits(reference);
        let final_codes = s.clone_dtoh(&ring)?;
        let final_scales = s.clone_dtoh(&rs)?;
        let shape = [rows as u32, h as u32, d as u32];
        let stride = [(h * d) as u64, d as u64, 1];
        let call = || -> Result<CausalWindow> {
            Ok(CausalWindow {
                q: view(&q, s, 0, shape, stride)?,
                kv: view(&kv, s, 0, [rows as u32, d as u32], [d as u64, 1])?,
                rotary: view(&rot, s, 0, [rows as u32, t as u32], [t as u64, 1])?,
                sink: sk,
                ring: bank(&ring, w, d)?,
                ring_scales: bank(&rs, w, d / 32)?,
                chunk: bank(&chunk, rows, d)?,
                scales: bank(&scales, rows, d / 32)?,
                out: TensorMut(view(&out, s, 0, shape, stride)?),
                seq,
            })
        };
        let eager = call()?;
        let captured = call()?;
        s.memcpy_htod(&fx.codes, &mut ring)?;
        s.memcpy_htod(&fx.scales, &mut rs)?;
        {
            #[cfg(feature = "cuda")]
            let _range = crate::backend::cuda::profile::Range::new(true, c"window_prefill_three");
            ops.causal_window(s, eager)?;
        }
        ensure!(
            bits(s.clone_dtoh(&out)?) == reference
                && s.clone_dtoh(&ring)? == final_codes
                && s.clone_dtoh(&rs)? == final_scales,
            "causal eager output/ring differs at {prefix}"
        );
        let graph = testing::capture(s, || ops.causal_window(s, captured))?;
        for mutant in [false, true] {
            s.memcpy_htod(&fx.codes, &mut ring)?;
            s.memcpy_htod(&fx.scales, &mut rs)?;
            if mutant {
                kv_data[(rows - 1) * d..].fill(bf16::from_f32(4.0));
                s.memcpy_htod(&kv_data, &mut kv)?;
            }
            graph.launch()?;
            let got = bits(s.clone_dtoh(&out)?);
            let last = (rows - 1) * h * d;
            ensure!(
                got[..last] == reference[..last] && (got[last..] != reference[last..]) == mutant,
                "causal replay/future control differs at {prefix}"
            );
            if !mutant {
                ensure!(
                    s.clone_dtoh(&ring)? == final_codes && s.clone_dtoh(&rs)? == final_scales,
                    "replayed ring differs"
                );
            }
        }
    }
    println!(
        "CAUSAL_PREFILL_PASS prefixes=0,127,128,129 output_ring_word_diffs=0 future_control=4"
    );
    Ok(())
}

fn live_position_replay(device: &Device, latent: &LatentWindowAttention) -> Result<()> {
    let s = &device.stream;
    let rope = crate::backend::cuda::ops::Ops::new(&device.ctx)?;
    let mut input = testing::zeros::<bf16>(s, HEAD_DIM)?;
    let query = s.clone_htod(
        &(0..HEADS * HEAD_DIM)
            .map(|i| bf16::from_f64(pattern(i + 719, 0.61)))
            .collect::<Vec<_>>(),
    )?;
    let sink = s.clone_htod(
        &(0..HEADS)
            .map(|i| pattern(i + 337, 0.43) as f32)
            .collect::<Vec<_>>(),
    )?;
    let attention = (0..2)
        .map(|_| testing::zeros::<bf16>(s, HEADS * HEAD_DIM))
        .collect::<Result<Vec<_>>>()?;
    let mut metadata = s.clone_htod(&[127i32, 1, 128, 640, 1, 0, 0, 0])?;
    let frequency = s.clone_htod(
        &(0..ROPE_TAIL / 2)
            .map(|i| (i as f32 + 1.0).recip())
            .collect::<Vec<_>>(),
    )?;
    let buffers = (0..2)
        .map(|_| -> Result<_> {
            Ok((
                testing::zeros::<u8>(s, WINDOW * HEAD_DIM)?,
                testing::zeros::<u8>(s, WINDOW * (HEAD_DIM / 32))?,
                testing::zeros::<i32>(s, WINDOW)?,
                testing::zeros::<f32>(s, ROPE_TAIL)?,
                testing::zeros::<f32>(s, ROPE_TAIL)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let sequence = crate::backend::cuda::contracts::SeqRef {
        ptr: testing::view(&metadata, s, [8], [1])?.ptr,
    };
    device.finish_upload()?;
    let input_view = testing::view(&input, s, [1, HEAD_DIM as u32], [HEAD_DIM as u64, 1])?;
    let execute = |arm: usize, position: Position| -> Result<()> {
        let (codes, scales, slots, forward, inverse) = &buffers[arm];
        latent.ring_write(
            s,
            input_view,
            position,
            &mut testing::mut_view(
                codes,
                s,
                [WINDOW as u32, HEAD_DIM as u32],
                [HEAD_DIM as u64, 1],
            )?,
            &mut testing::mut_view(
                scales,
                s,
                [WINDOW as u32, (HEAD_DIM / 32) as u32],
                [(HEAD_DIM / 32) as u64, 1],
            )?,
        )?;
        latent.window_slots(
            s,
            &mut testing::mut_view(slots, s, [WINDOW as u32], [1])?,
            position,
        )?;
        rope.rope_pair_rows(
            s,
            testing::view(&frequency, s, [(ROPE_TAIL / 2) as u32], [1])?,
            position,
            1,
            &mut testing::mut_view(forward, s, [1, ROPE_TAIL as u32], [ROPE_TAIL as u64, 1])?,
            &mut testing::mut_view(inverse, s, [1, ROPE_TAIL as u32], [ROPE_TAIL as u64, 1])?,
        )?;
        latent.run::<false>(
            s,
            LwaInputs {
                q: testing::view(
                    &query,
                    s,
                    [HEADS as u32, HEAD_DIM as u32],
                    [HEAD_DIM as u64, 1],
                )?,
                k_codes: testing::view(
                    codes,
                    s,
                    [WINDOW as u32, HEAD_DIM as u32],
                    [HEAD_DIM as u64, 1],
                )?,
                k_scales: testing::view(
                    scales,
                    s,
                    [WINDOW as u32, (HEAD_DIM / 32) as u32],
                    [(HEAD_DIM / 32) as u64, 1],
                )?,
                slot_ids: testing::view(slots, s, [WINDOW as u32], [1])?,
                sink: testing::view(&sink, s, [HEADS as u32], [1])?,
                inv_rotary: testing::view(inverse, s, [ROPE_TAIL as u32], [1])?,
            },
            &mut testing::mut_view(
                &attention[arm],
                s,
                [HEADS as u32, HEAD_DIM as u32],
                [HEAD_DIM as u64, 1],
            )?,
            0,
            position,
        )
    };
    let graph = testing::capture(s, || {
        execute(
            1,
            Position::Sequence {
                meta: sequence,
                row: 0,
            },
        )
    })?;
    let attention_bits = |arm: usize| -> Result<Vec<u16>> {
        let values = s.clone_dtoh(&attention[arm])?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "Runner FAIL live-position attention non-finite"
        );
        Ok(values.iter().map(|v| v.to_bits()).collect())
    };
    for position in [0, 1, 63, 64, 126, 127, 128, 129, 511, 512, 598] {
        let values: Vec<_> = (0..HEAD_DIM)
            .map(|i| bf16::from_f64(pattern(i + 509 * position as usize, 0.37)))
            .collect();
        s.memcpy_htod(&values, &mut input)?;
        s.memcpy_htod(&[position, 1, position + 1, 640, 1, 0, 0, 0], &mut metadata)?;
        execute(0, Position::Fixed(position))?;
        graph.launch()?;
        let (a, b) = (&buffers[0], &buffers[1]);
        ensure!(
            s.clone_dtoh(&a.0)? == s.clone_dtoh(&b.0)?
                && s.clone_dtoh(&a.1)? == s.clone_dtoh(&b.1)?,
            "graph ring position {position}"
        );
        ensure!(
            s.clone_dtoh(&a.2)? == s.clone_dtoh(&b.2)?,
            "graph window indices position {position}"
        );
        for (a, b) in [(&a.3, &b.3), (&a.4, &b.4)] {
            ensure!(
                s.clone_dtoh(a)?
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(s.clone_dtoh(b)?.iter().map(|v| v.to_bits())),
                "graph rotary position {position}"
            );
        }
        ensure!(
            attention_bits(0)? == attention_bits(1)?,
            "graph attention position {position}"
        );
        println!(
            "LIVE_POSITION_GRAPH position={position} ring_bits=0 window_bits=0 rotary_bits=0 attention_bits=0"
        );
    }
    s.memcpy_htod(&[128, 1, 129, 640, 1, 0, 0, 0], &mut metadata)?;
    execute(0, Position::Fixed(128))?;
    graph.launch()?;
    ensure!(
        s.clone_dtoh(&buffers[0].0)? == s.clone_dtoh(&buffers[1].0)?
            && s.clone_dtoh(&buffers[0].3)? == s.clone_dtoh(&buffers[1].3)?
            && attention_bits(0)? == attention_bits(1)?,
        "first-wrap control baseline differs"
    );
    s.memcpy_htod(&[127, 1, 128, 640, 1, 0, 0, 0], &mut metadata)?;
    graph.launch()?;
    ensure!(
        s.clone_dtoh(&buffers[0].0)? != s.clone_dtoh(&buffers[1].0)?
            && s.clone_dtoh(&buffers[0].3)? != s.clone_dtoh(&buffers[1].3)?
            && attention_bits(0)? != attention_bits(1)?,
        "stale graph position discriminator escaped"
    );
    println!(
        "PASS LIVE_POSITION_GRAPH cases=11 stale_position_detected=true expected_position=128 stale_position=127"
    );
    Ok(())
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn latent_window_attention_matches_oracle() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = LatentWindowAttention::new(&device.ctx)?;
    live_position_replay(&device, &ops)?;
    let mut omitted_store_controls = 0;
    for &slots in &[1usize, 64, 128] {
        let fx = fixture(HEADS, HEAD_DIM, WINDOW, slots, 7);
        let oracle = Oracle::new(HEADS, HEAD_DIM, slots, ROPE_TAIL);
        let expected = oracle.forward(&fx);
        let omitted: Vec<_> = oracle
            .forward_f64(&fx, false)
            .into_iter()
            .map(|value| bf16::from_f32(value as f32))
            .collect();
        let qb = testing::upload_device(&device, fx.q.clone())?;
        let cb = testing::upload_device(&device, fx.codes.clone())?;
        let sb = testing::upload_device(&device, fx.scales.clone())?;
        let idb = testing::upload_device(&device, fx.slot_ids.clone())?;
        let skb = testing::upload_device(&device, fx.sink.clone())?;
        let rb = testing::upload_device(&device, fx.inv_rotary.clone())?;
        // Discriminating control: one visible slot replaced by the next ring
        // slot must change the output.
        let mut wrong_ids = fx.slot_ids.clone();
        let last = wrong_ids.len() - 1;
        wrong_ids[last] = (wrong_ids[last] + 1) % WINDOW as i32;
        let widb = testing::upload_device(&device, wrong_ids)?;
        device.finish_upload()?;
        let out = testing::zeros::<bf16>(s, HEADS * HEAD_DIM)?;
        let wrong_out = testing::zeros::<bf16>(s, HEADS * HEAD_DIM)?;
        let q = testing::view(
            &qb,
            s,
            [HEADS as u32, HEAD_DIM as u32],
            [HEAD_DIM as u64, 1],
        )?;
        let codes = testing::view(
            &cb,
            s,
            [WINDOW as u32, HEAD_DIM as u32],
            [HEAD_DIM as u64, 1],
        )?;
        let scales = testing::view(
            &sb,
            s,
            [WINDOW as u32, (HEAD_DIM / 32) as u32],
            [HEAD_DIM as u64 / 32, 1],
        )?;
        let ids = testing::view(&idb, s, [slots as u32], [1])?;
        let wrong_ids = testing::view(&widb, s, [slots as u32], [1])?;
        let sink = testing::view(&skb, s, [HEADS as u32], [1])?;
        let rotary = testing::view(&rb, s, [ROPE_TAIL as u32], [1])?;
        let mut out_view = testing::mut_view(
            &out,
            s,
            [HEADS as u32, HEAD_DIM as u32],
            [HEAD_DIM as u64, 1],
        )?;
        let mut wrong_view = testing::mut_view(
            &wrong_out,
            s,
            [HEADS as u32, HEAD_DIM as u32],
            [HEAD_DIM as u64, 1],
        )?;
        let inputs = LwaInputs {
            q,
            k_codes: codes,
            k_scales: scales,
            slot_ids: ids,
            sink,
            inv_rotary: rotary,
        };
        ops.run::<false>(
            s,
            inputs,
            &mut out_view,
            0,
            Position::Fixed(slots as i32 - 1),
        )?;
        let wrong_inputs = LwaInputs {
            slot_ids: wrong_ids,
            ..inputs
        };
        ops.run::<false>(
            s,
            wrong_inputs,
            &mut wrong_view,
            0,
            Position::Fixed(slots as i32 - 1),
        )?;
        s.synchronize()?;
        let host = s.clone_dtoh(&out)?;
        let wrong_host = s.clone_dtoh(&wrong_out)?;
        let mut metadata = testing::upload_device(
            &device,
            vec![slots as i32 - 1, 1, slots as i32, 256, 1, 0, 0, 0],
        )?;
        device.finish_upload()?;
        let sequence = crate::backend::cuda::contracts::SeqRef {
            ptr: testing::view(&metadata, s, [8], [1])?.ptr,
        };
        let graph = testing::capture(s, || {
            ops.run::<false>(
                s,
                inputs,
                &mut out_view,
                0,
                Position::Sequence {
                    meta: sequence,
                    row: 0,
                },
            )
        })?;
        for _ in 0..2 {
            graph.launch()?;
            ensure!(
                s.clone_dtoh(&out)? == host,
                "sequence graph attention bits differ slots={slots}"
            );
        }
        if slots > 1 {
            s.memcpy_htod(
                &[slots as i32 - 2, 1, slots as i32 - 1, 256, 1, 0, 0, 0],
                &mut metadata,
            )?;
            graph.launch()?;
            ensure!(
                s.clone_dtoh(&out)? != host,
                "stale sequence attention control escaped slots={slots}"
            );
        }
        for head in 0..HEADS {
            for d in 0..HEAD_DIM {
                let got = host[head * HEAD_DIM + d];
                let want = expected[head * HEAD_DIM + d];
                let (distance, abs, _) = crate::verify::bf16_ulp_max(
                    &format!("latent.window.h{head}.d{d}"),
                    &[got],
                    &[want],
                    None,
                )?;
                let distance = u32::from(distance);
                ensure!(
                    distance <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                    "latent window attention head {head} dim {d} bf16 ulp distance {distance} abs {abs}"
                );
            }
        }
        let mut omitted_store_mismatches = 0usize;
        for (index, (actual, mutant)) in host.iter().zip(&omitted).enumerate() {
            let (distance, abs, _) = crate::verify::bf16_ulp_max(
                &format!("latent.window.omitted[{index}]"),
                &[*actual],
                &[*mutant],
                None,
            )?;
            if u32::from(distance) > OUTPUT_ULP_TOL && abs > OUTPUT_ABS_TOL {
                omitted_store_mismatches += 1;
            }
        }
        omitted_store_controls += omitted_store_mismatches;
        let mut caught = 0usize;
        for head in 0..HEADS {
            for d in 0..HEAD_DIM {
                let got = host[head * HEAD_DIM + d];
                let wrong = wrong_host[head * HEAD_DIM + d];
                let (distance, abs, _) = crate::verify::bf16_ulp_max(
                    &format!("latent.window.wrong.h{head}.d{d}"),
                    &[got],
                    &[wrong],
                    None,
                )?;
                let distance = u32::from(distance);
                if distance > OUTPUT_ULP_TOL && abs > OUTPUT_ABS_TOL {
                    caught += 1;
                }
            }
        }
        ensure!(
            caught > 0,
            "latent window attention planted wrong slot exclusion was not caught (slots {slots})"
        );
        println!(
            "LATENT_WINDOW_ORACLE slots={slots} heads=64 width=512 ulp_limit=1 abs_limit=3e-5 wrong_slot_mismatches={caught} omitted_store_mismatches={omitted_store_mismatches}"
        );
    }
    ensure!(
        omitted_store_controls > 0,
        "latent window attention omitted BF16 stores control escaped"
    );
    println!(
        "PASS LATENT_WINDOW_ORACLE cases=3 fp64_reductions=true bf16_store_boundaries=true omitted_store_mismatches={omitted_store_controls}"
    );
    Ok(())
}
