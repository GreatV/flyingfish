//! GPU probe of `workspace` -> `prepare` -> `run` for the attention stage and the merger, with negative controls.
use super::*;
#[cfg(feature = "cuda")]
use crate::backend::cuda::closure::Closure;
use crate::backend::cuda::moe::testing::view;
#[cfg(feature = "cuda")]
use crate::backend::cuda::ops::Ops;
use crate::backend::cuda::{Device, bf16_chain_bound};
use crate::backend::gpu::DevicePtr;
#[cfg(feature = "cuda")]
use std::rc::Rc;

/// From `kernels/vision_rope.cu` / `kernels/vision_attn.cu` (private there).
const THETA: f32 = 1.0e4;
const SCALE: f32 = 0.11785113; // fp32 nearest to 72**-0.5, same bits as the kernel

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / 9007199254740992.0 * 2.0 - 1.0) as f32
    }
}

/// One (row, head) of 72 dims: pairs (i, i+36), 18 frequencies per axis,
/// row axis for i < 18 and col axis above, merge-grouped positions.
fn rope_row(x: &mut [f32], pos_row: f32, pos_col: f32) {
    let half = (D / 2) as usize;
    let nfreq = half / 2;
    let (a, b): (Vec<f32>, Vec<f32>) = (x[..half].to_vec(), x[half..].to_vec());
    for i in 0..half {
        let pos = if i < nfreq { pos_row } else { pos_col };
        let inv = 1.0 / THETA.powf((i % nfreq) as f32 / nfreq as f32);
        let (sin, cos) = (pos * inv).sin_cos();
        x[i] = bf16::from_f32(a[i] * cos - b[i] * sin).to_f32();
        x[i + half] = bf16::from_f32(b[i] * cos + a[i] * sin).to_f32();
    }
}

/// Patch p's (row, col) inside grid (h, w) under the merge-grouped order.
fn patch_pos(p: usize, _h: usize, w: usize) -> (f32, f32) {
    let nw = w / MERGE as usize;
    let m = MERGE as usize;
    let blk = p / (m * m);
    let inb = p % (m * m);
    (
        ((blk / nw) * m + inb / m) as f32,
        ((blk % nw) * m + inb % m) as f32,
    )
}

/// FP32 attention reference with bf16 casts after rotation, on P before PV and on the output; non-causal per image.
fn reference_attn(
    grids: &[PatchGrid],
    q_in: &[bf16],
    k_in: &[bf16],
    v_pad: &[bf16],
    kb: &[i32],
) -> Vec<f32> {
    let (hq, d) = (HQ as usize, D as usize);
    let rows: usize = grids.iter().map(|g| (g.h * g.w) as usize).sum();
    let krows: usize = *kb.last().unwrap() as usize;
    let mut out = vec![0f32; rows * hq * d];
    let mut cu = 0usize;
    for (b, g) in grids.iter().enumerate() {
        let n = (g.h * g.w) as usize;
        let kbase = kb[b] as usize;
        for h in 0..hq {
            for r in 0..n {
                let (pr, pc) = patch_pos(r, g.h as usize, g.w as usize);
                let mut q = vec![0f32; d];
                let qsrc = (h * rows + cu + r) * d;
                for j in 0..d {
                    q[j] = q_in[qsrc + j].to_f32();
                }
                rope_row(&mut q, pr, pc);
                let mut scores = vec![0f32; n];
                for (kk, score) in scores.iter_mut().enumerate() {
                    let (kr, kc) = patch_pos(kk, g.h as usize, g.w as usize);
                    let mut k = vec![0f32; d];
                    let ksrc = (h * rows + cu + kk) * d;
                    for j in 0..d {
                        k[j] = k_in[ksrc + j].to_f32();
                    }
                    rope_row(&mut k, kr, kc);
                    *score = q.iter().zip(&k).map(|(a, b)| a * b).sum::<f32>() * SCALE;
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let p: Vec<f32> = scores.iter().map(|v| (v - max).exp()).collect();
                let den: f32 = p.iter().sum();
                let mut num = vec![0f32; d];
                for kk in 0..n {
                    let pb = bf16::from_f32(p[kk]).to_f32();
                    for j in 0..d {
                        num[j] =
                            pb.mul_add(v_pad[(h * krows + kbase + kk) * d + j].to_f32(), num[j]);
                    }
                }
                let dst = (cu + r) * hq * d + h * d;
                for j in 0..d {
                    out[dst + j] = bf16::from_f32(num[j] / den).to_f32();
                }
            }
        }
        cu += n;
    }
    out
}

/// Abramowitz & Stegun 7.1.26, |err| <= 1.5e-7.
fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - ((((1.0614054 * t - 1.4531521) * t + 1.4214138) * t - 0.28449672) * t + 0.2548296)
            * t
            * (-x * x).exp();
    sign * y
}

struct MergerWeights<'a> {
    nw: &'a [bf16],
    nb: &'a [bf16],
    w1: &'a [bf16],
    b1: &'a [bf16],
    w2: &'a [bf16],
    b2: &'a [bf16],
}

/// FP32 merger reference; LayerNorm, each biased linear (bias before rounding) and exact GELU round once to bf16.
fn reference_merger(x: &[bf16], rows: usize, w: &MergerWeights<'_>, postshuffle: bool) -> Vec<f32> {
    let (hidden, fc1, fc2) = (HIDDEN as usize, MERGER_FC1 as usize, MERGER_FC2 as usize);
    let tokens = rows / (MERGE * MERGE) as usize;
    let mut ln = vec![0f32; rows * hidden];
    if postshuffle {
        // `use_postshuffle_norm = True`: statistics over the whole 2x2 block (4608).
        for t in 0..tokens {
            let xr: Vec<f32> = x[t * fc1..(t + 1) * fc1]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let mean = xr.iter().sum::<f32>() / fc1 as f32;
            let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / fc1 as f32;
            let inv = 1.0 / (var + LN_EPS).sqrt();
            assert!(w.nw.len() == hidden || w.nw.len() == fc1);
            assert_eq!(w.nb.len(), w.nw.len());
            for j in 0..fc1 {
                ln[t * fc1 + j] = bf16::from_f32(
                    (xr[j] - mean) * inv * w.nw[j % w.nw.len()].to_f32()
                        + w.nb[j % w.nb.len()].to_f32(),
                )
                .to_f32();
            }
        }
    } else {
        for r in 0..rows {
            let xr: Vec<f32> = x[r * hidden..(r + 1) * hidden]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let mean = xr.iter().sum::<f32>() / hidden as f32;
            let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hidden as f32;
            let inv = 1.0 / (var + LN_EPS).sqrt();
            for j in 0..hidden {
                ln[r * hidden + j] =
                    bf16::from_f32((xr[j] - mean) * inv * w.nw[j].to_f32() + w.nb[j].to_f32())
                        .to_f32();
            }
        }
    }
    let mut fc1_out = vec![0f32; tokens * fc1];
    for t in 0..tokens {
        for o in 0..fc1 {
            let mut acc = w.b1[o].to_f32();
            for i in 0..fc1 {
                acc += w.w1[o * fc1 + i].to_f32() * ln[t * fc1 + i];
            }
            fc1_out[t * fc1 + o] = bf16::from_f32(acc).to_f32();
        }
    }
    for v in fc1_out.iter_mut() {
        let x = *v;
        *v = bf16::from_f32(0.5 * x * (1.0 + erf(x / 2f32.sqrt()))).to_f32();
    }
    let mut out = vec![0f32; tokens * fc2];
    for t in 0..tokens {
        for o in 0..fc2 {
            let mut acc = w.b2[o].to_f32();
            for i in 0..fc1 {
                acc += w.w2[o * fc1 + i].to_f32() * fc1_out[t * fc1 + i];
            }
            out[t * fc2 + o] = bf16::from_f32(acc).to_f32();
        }
    }
    out
}

fn max_rel(cell: &str, got: &[f32], reference: &[f32]) -> Result<(f64, f64)> {
    let (err, _) = crate::verify::max_abs_rmse(cell, got, reference)?;
    let peak = reference
        .iter()
        .map(|v| f64::from(v.abs()))
        .fold(0.0, f64::max)
        .max(1e-12);
    Ok((err, err / peak))
}

fn encode_runtime_half(fp16: bool, values: &[bf16]) -> Result<Vec<bf16>> {
    if !fp16 {
        return Ok(values.to_vec());
    }
    values
        .iter()
        .map(|&v| {
            let x = v.to_f32();
            ensure!(
                x.is_finite() && x.abs() <= 65_504.0,
                "vision sm75 FP16 input out of range: {x}"
            );
            Ok(bf16::from_bits(half::f16::from_f32(x).to_bits()))
        })
        .collect()
}

fn decode_runtime_half(fp16: bool, values: &[bf16]) -> Vec<f32> {
    if !fp16 {
        return values.iter().map(|v| v.to_f32()).collect();
    }
    values
        .iter()
        .map(|v| half::f16::from_bits(v.to_bits()).to_f32())
        .collect()
}

#[test]
fn sm75_vision_fp16_encoding_roundtrip_and_overflow_bound() -> Result<()> {
    let samples = [
        bf16::from_f32(0.0),
        bf16::from_f32(-0.0),
        bf16::from_f32(1.25),
        bf16::from_f32(-65_280.0),
    ];
    let encoded = encode_runtime_half(true, &samples)?;
    let decoded = decode_runtime_half(true, &encoded);
    for (want, got) in samples.iter().zip(&decoded) {
        assert_eq!(want.to_f32().to_bits(), got.to_bits());
    }
    assert!(encode_runtime_half(true, &[bf16::from_f32(65_536.0)]).is_err());
    assert!(encode_runtime_half(true, &[bf16::NAN]).is_err());
    assert_eq!(encode_runtime_half(false, &samples)?, samples);
    // Axial RoPE tables remain raw BF16 while activations use FP16 stored half on sm_75.
    let cos_bf16 = bf16::from_f32(1.0);
    assert_eq!(cos_bf16.to_bits(), 0x3F80);
    assert_eq!(cos_bf16.to_f32(), 1.0);
    assert_ne!(half::f16::from_bits(cos_bf16.to_bits()).to_f32(), 1.0);
    // Rotation of finite FP16 inputs can exceed 65504 and must fail checked FP16 storage.
    let rotated = 60_000.0_f32 * 1.0_f32.cos() - (-60_000.0_f32) * 1.0_f32.sin();
    assert!(rotated.abs() > 65_504.0);
    assert!(encode_runtime_half(true, &[bf16::from_f32(rotated)]).is_err());
    Ok(())
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn vision_binder_probe() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let device = Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let (hq, d) = (HQ as usize, D as usize);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);

    // Attention stage: two images, grids 4x4 and 2x6, one tail tile.
    let grids = [PatchGrid { h: 4, w: 4 }, PatchGrid { h: 2, w: 6 }];
    let packing = PatchPacking::build(&grids)?;
    let kb: Vec<i32> = vec![0, 64, 128];
    let rows = 28usize;
    let krows = 128usize;
    assert_eq!(packing.cu_seqlens(), [0, 16, 28]);
    assert_eq!(packing.k_bases(), kb.as_slice());
    assert_eq!(packing.real_rows(), rows as u32);
    assert_eq!(packing.padded_rows(), krows as u32);
    let mut q_in = vec![bf16::ZERO; hq * rows * d];
    let mut k_in = vec![bf16::ZERO; hq * rows * d];
    for v in q_in.iter_mut().chain(k_in.iter_mut()) {
        *v = bf16::from_f32(rng.next());
    }
    let mut v_pad = vec![bf16::ZERO; hq * krows * d];
    for h in 0..hq {
        for (b, g) in grids.iter().enumerate() {
            let n = (g.h * g.w) as usize;
            for r in 0..n {
                for j in 0..d {
                    v_pad[(h * krows + kb[b] as usize + r) * d + j] =
                        bf16::from_f32(0.9 * rng.next());
                }
            }
        }
    }
    let dev_q = s.clone_htod(&encode_runtime_half(fp16, &q_in)?)?;
    let dev_k = s.clone_htod(&encode_runtime_half(fp16, &k_in)?)?;
    let dev_v = s.clone_htod(&encode_runtime_half(fp16, &v_pad)?)?;
    let dev_o = s.alloc_zeros::<bf16>(rows * hq * d)?;
    let bindings = VisionAttnBindings {
        q_in: view(
            &dev_q,
            s,
            [HQ, rows as u32, D],
            [rows as u64 * d as u64, d as u64, 1],
        )?,
        k_in: view(
            &dev_k,
            s,
            [HQ, rows as u32, D],
            [rows as u64 * d as u64, d as u64, 1],
        )?,
        v: view(
            &dev_v,
            s,
            [HQ, krows as u32, D],
            [krows as u64 * d as u64, d as u64, 1],
        )?,
        o: TensorMut(view(
            &dev_o,
            s,
            [rows as u32, HQ, D],
            [hq as u64 * d as u64, d as u64, 1],
        )?),
    };
    let plan = VisionAttnOps::prepare(&device, &VisionSpec::q38(), &packing, bindings)?;
    let req = VisionAttnOps::workspace(&VisionSpec::q38(), &packing)?;
    let scratch_buf = s.alloc_zeros::<u8>(req.bytes as usize)?;
    let (sp, _hold) = scratch_buf.device_ptr(s);
    VisionAttnOps::run(
        &plan,
        s,
        Scratch {
            ptr: sp,
            bytes: req.bytes,
        },
    )?;
    s.synchronize()?;
    let got = decode_runtime_half(fp16, &s.clone_dtoh(&dev_o)?);
    let reference = reference_attn(&grids, &q_in, &k_in, &v_pad, &kb);
    let (err, rel) = max_rel("vision.attn", &got, &reference)?;
    let keys = grids.iter().map(|g| (g.h * g.w) as usize).max().unwrap();
    // BF16 roundings: rotated Q, rotated K, P, O. FP32 reductions: QK over D, softmax sum and PV over the image keys.
    let bound = bf16_chain_bound(4, &[d, keys, keys]) as f32;
    eprintln!("Q38_VISION_ATTN_BINDER max|d|={err:.3e} rel={rel:.3e} bound={bound:.3e}");
    ensure!(
        rel <= f64::from(bound),
        "attention binder output differs from the fp32 reference: rel={rel:.3e} bound={bound:.3e}"
    );

    // Negative control: Q rows swapped between the two images must exceed the bound.
    let mut q_swapped = q_in.clone();
    for h in 0..hq {
        for r in 0..4 {
            let a = (h * rows + r) * d;
            let b = (h * rows + 16 + r) * d;
            for j in 0..d {
                q_swapped.swap(a + j, b + j);
            }
        }
    }
    let dev_q2 = s.clone_htod(&encode_runtime_half(fp16, &q_swapped)?)?;
    ensure!(
        dev_q2.len() == dev_q.len(),
        "internal control buffer mismatch"
    );
    let bindings2 = VisionAttnBindings {
        q_in: view(
            &dev_q2,
            s,
            [HQ, rows as u32, D],
            [rows as u64 * d as u64, d as u64, 1],
        )?,
        k_in: view(
            &dev_k,
            s,
            [HQ, rows as u32, D],
            [rows as u64 * d as u64, d as u64, 1],
        )?,
        v: view(
            &dev_v,
            s,
            [HQ, krows as u32, D],
            [krows as u64 * d as u64, d as u64, 1],
        )?,
        o: TensorMut(view(
            &dev_o,
            s,
            [rows as u32, HQ, D],
            [hq as u64 * d as u64, d as u64, 1],
        )?),
    };
    let plan2 = VisionAttnOps::prepare(&device, &VisionSpec::q38(), &packing, bindings2)?;
    VisionAttnOps::run(
        &plan2,
        s,
        Scratch {
            ptr: sp,
            bytes: req.bytes,
        },
    )?;
    s.synchronize()?;
    let got2 = decode_runtime_half(fp16, &s.clone_dtoh(&dev_o)?);
    let (_, ctl_rel) = max_rel("vision.attn.control", &got2, &reference)?;
    eprintln!(
        "Q38_VISION_ATTN_CONTROL rel={ctl_rel:.3e} bound={bound:.3e} rel/bound={:.3}",
        ctl_rel / f64::from(bound)
    );
    ensure!(
        ctl_rel > f64::from(bound),
        "negative control was not rejected: rel={ctl_rel:.3e} bound={bound:.3e}"
    );

    // Merger stage: 8 rows, two merged tokens.
    let (mrows, hidden, fc1, fc2) = (
        8usize,
        HIDDEN as usize,
        MERGER_FC1 as usize,
        MERGER_FC2 as usize,
    );
    let tokens = 2usize;
    // Distinct per-row scales separate per-patch from block-wise LayerNorm statistics.
    let x: Vec<bf16> = (0..mrows * hidden)
        .map(|i| bf16::from_f32((1.0 + 0.35 * (i / hidden) as f32) * rng.next()))
        .collect();
    let nw: Vec<bf16> = (0..hidden)
        .map(|_| bf16::from_f32(1.0 + 0.05 * rng.next()))
        .collect();
    let nb: Vec<bf16> = (0..hidden)
        .map(|_| bf16::from_f32(0.05 * rng.next()))
        .collect();
    let w1: Vec<bf16> = (0..fc1 * fc1)
        .map(|_| bf16::from_f32(0.02 * rng.next()))
        .collect();
    let b1: Vec<bf16> = (0..fc1)
        .map(|_| bf16::from_f32(0.05 * rng.next()))
        .collect();
    let w2: Vec<bf16> = (0..fc2 * fc1)
        .map(|_| bf16::from_f32(0.02 * rng.next()))
        .collect();
    let b2: Vec<bf16> = (0..fc2)
        .map(|_| bf16::from_f32(0.05 * rng.next()))
        .collect();
    let dev_x = s.clone_htod(&x)?;
    let dev_nw = s.clone_htod(&nw)?;
    let dev_nb = s.clone_htod(&nb)?;
    let dev_w1 = s.clone_htod(&w1)?;
    let dev_b1 = s.clone_htod(&b1)?;
    let dev_w2 = s.clone_htod(&w2)?;
    let dev_b2 = s.clone_htod(&b2)?;
    let dev_out = s.alloc_zeros::<bf16>(tokens * fc2)?;
    let mk = |rows_: usize, w: usize| [rows_ as u32, w as u32];
    let merger_bindings = VisionMergerBindings {
        x: view(&dev_x, s, mk(mrows, hidden), [hidden as u64, 1])?,
        norm_w: view(&dev_nw, s, [HIDDEN], [1])?,
        norm_b: view(&dev_nb, s, [HIDDEN], [1])?,
        fc1_w: view(&dev_w1, s, mk(fc1, fc1), [fc1 as u64, 1])?,
        fc1_b: view(&dev_b1, s, [MERGER_FC1], [1])?,
        fc2_w: view(&dev_w2, s, mk(fc2, fc1), [fc1 as u64, 1])?,
        fc2_b: view(&dev_b2, s, [MERGER_FC2], [1])?,
        out: TensorMut(view(&dev_out, s, mk(tokens, fc2), [fc2 as u64, 1])?),
    };
    let common = CommonOpsRef::new(&device.ctx)?;
    #[cfg(feature = "cuda")]
    let ops = Ops::new(&device.ctx)?;
    #[cfg(feature = "cuda")]
    let closure = Rc::new(Closure::new(false, "vision binder probe".into()));
    #[cfg(feature = "cuda")]
    let mut blas = Blas::new(&device, &ops, &std::env::temp_dir(), closure)?;
    #[cfg(feature = "rocm")]
    let mut blas = Blas::new(s.clone())?;
    let mplan = VisionMergerOps::prepare(&VisionSpec::q38(), merger_bindings, common, &mut blas)?;
    let mreq = VisionMergerOps::workspace(&VisionSpec::q38(), mrows as u32)?;
    let mscratch = s.alloc_zeros::<u8>(mreq.bytes as usize)?;
    let (mp, _mhold) = mscratch.device_ptr(s);
    VisionMergerOps::run(
        &mplan,
        s,
        &blas,
        Scratch {
            ptr: mp,
            bytes: mreq.bytes,
        },
    )?;
    s.synchronize()?;
    let mgot: Vec<f32> = s.clone_dtoh(&dev_out)?.iter().map(|v| v.to_f32()).collect();
    let mw = MergerWeights {
        nw: &nw,
        nb: &nb,
        w1: &w1,
        b1: &b1,
        w2: &w2,
        b2: &b2,
    };
    let mref = reference_merger(&x, mrows, &mw, false);
    let (merr, mrel) = max_rel("vision.merger", &mgot, &mref)?;
    // BF16 roundings: LayerNorm, fc1, GELU, fc2. FP32 reductions: LayerNorm mean and variance over HIDDEN, fc1 and fc2 over MERGER_FC1.
    let mbound = bf16_chain_bound(4, &[hidden, hidden, fc1, fc1]) as f32;
    eprintln!("Q38_VISION_MERGER_BINDER max|d|={merr:.3e} rel={mrel:.3e} bound={mbound:.3e}");
    ensure!(
        mrel <= f64::from(mbound),
        "merger binder output differs from the fp32 reference: rel={mrel:.3e} bound={mbound:.3e}"
    );

    // Negative control: block-wise (post-shuffle) LayerNorm statistics must exceed the bound.
    let mctl = reference_merger(&x, mrows, &mw, true);
    let (_, mctl_rel) = max_rel("vision.merger.control", &mgot, &mctl)?;
    eprintln!(
        "Q38_VISION_MERGER_CONTROL rel={mctl_rel:.3e} bound={mbound:.3e} rel/bound={:.3}",
        mctl_rel / f64::from(mbound)
    );
    ensure!(
        mctl_rel > f64::from(mbound),
        "post-shuffle-norm negative control was not rejected: rel={mctl_rel:.3e} bound={mbound:.3e}"
    );

    eprintln!("Q38_VISION_BINDER_PROBE PASS");
    Ok(())
}

/// F64 2x2 window attention from the stored 16-bit inputs, token-major `[rows, 16, 72]`; window `w`
/// attends to the 4 rows starting at `4 * w + shift` (mod rows).
fn window_reference(q: &[f32], k: &[f32], v: &[f32], rows: usize, shift: usize) -> Vec<f64> {
    let (hq, d) = (HQ as usize, D as usize);
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0f64; rows * hq * d];
    for h in 0..hq {
        for row in 0..rows {
            let base = row - row % 4 + shift;
            let keys: Vec<usize> = (0..4).map(|j| (base + j) % rows).collect();
            let s: Vec<f64> = keys
                .iter()
                .map(|&key| {
                    (0..d)
                        .map(|c| {
                            f64::from(q[(h * rows + row) * d + c])
                                * f64::from(k[(h * rows + key) * d + c])
                        })
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let sum: f64 = p.iter().sum();
            for c in 0..d {
                out[(row * hq + h) * d + c] = keys
                    .iter()
                    .zip(&p)
                    .map(|(&key, &w)| w * f64::from(v[(h * rows + key) * d + c]))
                    .sum::<f64>()
                    / sum;
            }
        }
    }
    out
}

/// Window attention against F64 on 280 windows (1,120 rows): the bar is twice the largest error of
/// rounding the F64 result to the stored 16-bit format; windows shifted by one row must exceed it.
#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn vision_window_attention_matches_f64_within_twice_the_rounding_floor() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let device = Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let (hq, d, rows) = (HQ as usize, D as usize, 1120usize);
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut planes = [(); 3].map(|_| vec![bf16::ZERO; hq * rows * d]);
    for (i, plane) in planes.iter_mut().enumerate() {
        for x in plane.iter_mut() {
            *x = bf16::from_f32((0.5 + 0.25 * i as f32) * rng.next());
        }
    }
    let [q, k, v] = &planes;
    let mut devs = Vec::with_capacity(planes.len());
    for p in &planes {
        devs.push(s.clone_htod(&encode_runtime_half(fp16, p)?)?);
    }
    let dev_o = s.alloc_zeros::<bf16>(rows * hq * d)?;
    let head_major = [rows as u64 * d as u64, d as u64, 1];
    let shape = [HQ, rows as u32, D];
    let bindings = VisionAttnBindings {
        q_in: view(&devs[0], s, shape, head_major)?,
        k_in: view(&devs[1], s, shape, head_major)?,
        v: view(&devs[2], s, shape, head_major)?,
        o: TensorMut(view(
            &dev_o,
            s,
            [rows as u32, HQ, D],
            [hq as u64 * d as u64, d as u64, 1],
        )?),
    };
    let spec = VisionSpec {
        rope: false,
        ..VisionSpec::q38()
    };
    let packing = PatchPacking::windows(rows / 4)?;
    let plan = VisionAttnOps::prepare(&device, &spec, &packing, bindings)?;
    let req = VisionAttnOps::workspace(&spec, &packing)?;
    let scratch_buf = s.alloc_zeros::<u8>(req.bytes as usize)?;
    let (sp, _hold) = scratch_buf.device_ptr(s);
    // The caller writes unrotated K into the attention plane.
    let k_plane = plan.padded_key_ptr(&Scratch {
        ptr: sp,
        bytes: req.bytes,
    });
    let (k_ptr, _k_hold) = devs[1].device_ptr(s);
    unsafe {
        super::super::copy::dtod_raw(k_plane, k_ptr, hq * rows * d * 2, s)?;
    }
    VisionAttnOps::run(
        &plan,
        s,
        Scratch {
            ptr: sp,
            bytes: req.bytes,
        },
    )?;
    s.synchronize()?;
    let got = decode_runtime_half(fp16, &s.clone_dtoh(&dev_o)?);
    let decode = |p: &[bf16]| decode_runtime_half(fp16, &encode_runtime_half(fp16, p).unwrap());
    let (qf, kf, vf) = (decode(q), decode(k), decode(v));
    let reference = window_reference(&qf, &kf, &vf, rows, 0);
    let shifted = window_reference(&qf, &kf, &vf, rows, 1);
    let round = |x: f64| -> f64 {
        if fp16 {
            half::f16::from_f64(x).to_f64()
        } else {
            bf16::from_f64(x).to_f64()
        }
    };
    let floor = reference
        .iter()
        .map(|&x| (round(x) - x).abs())
        .fold(0f64, f64::max);
    let max_err = |r: &[f64]| {
        got.iter()
            .zip(r)
            .map(|(&g, &x)| (f64::from(g) - x).abs())
            .fold(0f64, f64::max)
    };
    let (err, control) = (max_err(&reference), max_err(&shifted));
    let bar = 2.0 * floor;
    let pass = err <= bar && control > bar;
    println!(
        "VISION_WINDOW_ATTN fp16={fp16} rows={rows} err={err:.6e} floor={floor:.6e} bar={bar:.6e} shift_control={control:.6e} {}",
        if pass { "PASS" } else { "FAIL" }
    );
    ensure!(
        pass,
        "window attention err {err} vs bar {bar}, control {control}"
    );
    Ok(())
}
