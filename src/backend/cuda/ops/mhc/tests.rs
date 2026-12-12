use super::*;
use crate::backend::cuda::Device;
use crate::backend::cuda::testing;
use anyhow::ensure;
use half::bf16;

/// Golden-ratio stride: the phase sequence never repeats.
/// FP32-vs-FP64 accumulation over at most 2*mult terms of magnitude <= 2.
const OUTPUT_ABS_TOL: f64 = 1e-6;

use crate::test_support::mhc::pattern_075 as pattern;

use crate::test_support::mhc::sigmoid;

fn round_bf16(value: f64) -> f64 {
    f64::from(bf16::from_f32(value as f32).to_f32())
}

fn round_stored_f32(value: f64, fp16: bool) -> f32 {
    testing::widen_half(testing::physical_half(value as f32, fp16), fp16)
}

fn stored_ulp_abs(cell: &str, got: bf16, want: bf16, fp16: bool) -> Result<(u32, f64)> {
    fn key(word: bf16) -> u32 {
        let bits = u32::from(word.to_bits());
        if bits & 0x8000 != 0 {
            0x8000 - (bits & 0x7fff)
        } else {
            0x8000 + bits
        }
    }

    let got_f = f64::from(testing::widen_half(got, fp16));
    let want_f = f64::from(testing::widen_half(want, fp16));
    ensure!(
        got_f.is_finite() && want_f.is_finite(),
        "Runner FAIL {cell}: nonfinite half output"
    );
    Ok((key(got).abs_diff(key(want)), (got_f - want_f).abs()))
}

/// FP64 reference with the published rounding points.
use crate::test_support::mhc::MhcOracle as Oracle;

trait OracleUpdate {
    fn update(
        &self,
        sublayer: &[bf16],
        residual: &[bf16],
        post: &[f64],
        comb: &[f64],
        flags: (bool, bool, bool),
    ) -> Vec<bf16>;
}

impl OracleUpdate for Oracle {
    fn update(
        &self,
        sublayer: &[bf16],
        residual: &[bf16],
        post: &[f64],
        comb: &[f64],
        flags: (bool, bool, bool),
    ) -> Vec<bf16> {
        let (round_coeffs, transposed, fp16) = flags;
        let mut out = vec![bf16::ZERO; self.mult * self.hidden];
        if round_coeffs {
            for j in 0..self.mult {
                let p = round_stored_f32(post[j], fp16);
                for h in 0..self.hidden {
                    let sub = testing::widen_half(sublayer[h], fp16);
                    let prod = round_stored_f32(f64::from(p * sub), fp16);
                    let mut acc = 0.0f32;
                    for k in 0..self.mult {
                        let index = if transposed {
                            k * self.mult + j
                        } else {
                            j * self.mult + k
                        };
                        let c = round_stored_f32(comb[index], fp16);
                        acc = c.mul_add(
                            testing::widen_half(residual[k * self.hidden + h], fp16),
                            acc,
                        );
                    }
                    let mm = round_stored_f32(f64::from(acc), fp16);
                    out[j * self.hidden + h] = testing::physical_half(prod + mm, fp16);
                }
            }
            return out;
        }
        for (j, &p) in post.iter().enumerate() {
            for h in 0..self.hidden {
                let mut acc = p * f64::from(testing::widen_half(sublayer[h], fp16));
                for k in 0..self.mult {
                    let index = if transposed {
                        k * self.mult + j
                    } else {
                        j * self.mult + k
                    };
                    acc += comb[index]
                        * f64::from(testing::widen_half(residual[k * self.hidden + h], fp16));
                }
                out[j * self.hidden + h] = testing::physical_half(acc as f32, fp16);
            }
        }
        out
    }
}

struct Fixture {
    stream: Vec<bf16>,
    fn_w: Vec<f32>,
    base: Vec<f32>,
    scale: Vec<f32>,
    sublayer: Vec<bf16>,
    residual: Vec<bf16>,
}

/// Fixture whose strides are coprime with the shape strides in play.
fn fixture(mult: u32, hidden: u32, rows: u32, seed: usize) -> Fixture {
    fixture_for(mult, hidden, rows, seed, false)
}

fn fixture_for(mult: u32, hidden: u32, rows: u32, seed: usize, fp16: bool) -> Fixture {
    let mix = mix_rows(mult) as usize;
    let stream: Vec<bf16> = (0..(rows * mult * hidden) as usize)
        .map(|i| testing::physical_half(pattern(seed + i, 0.11) as f32, fp16))
        .collect();
    let fn_w: Vec<f32> = (0..(mix * mult as usize * hidden as usize))
        .map(|i| (pattern(seed * 31 + i, 1.7) * 0.1) as f32)
        .collect();
    let base: Vec<f32> = (0..mix)
        .map(|i| (pattern(seed * 17 + i, 2.3) * 0.5) as f32)
        .collect();
    let scale: Vec<f32> = vec![0.5, 0.75, 1.25];
    let sublayer: Vec<bf16> = (0..(rows * hidden) as usize)
        .map(|i| testing::physical_half(pattern(seed * 13 + i, 3.9) as f32, fp16))
        .collect();
    let residual: Vec<bf16> = (0..(rows * mult * hidden) as usize)
        .map(|i| testing::physical_half(pattern(seed * 7 + i, 5.1) as f32, fp16))
        .collect();
    Fixture {
        stream,
        fn_w,
        base,
        scale,
        sublayer,
        residual,
    }
}

#[test]
fn mhc_validation_rejects_every_failed_parameter() {
    let good = HcParams {
        mult: 4,
        hidden: 4096,
        iters: 20,
        eps: 1e-6,
        norm_eps: 1e-5,
    };
    validate_params(&good, 24, 16384, 24, 3).expect("valid mHC parameters");
    for (params, (fn_rows, fn_cols, base_len, scale_len)) in [
        (HcParams { mult: 1, ..good }, (24, 16384, 24, 3)),
        (HcParams { iters: 0, ..good }, (24, 16384, 24, 3)),
        (HcParams { eps: 0.0, ..good }, (24, 16384, 24, 3)),
        (
            HcParams {
                norm_eps: 0.0,
                ..good
            },
            (24, 16384, 24, 3),
        ),
        (good, (23, 16384, 24, 3)),
        (good, (24, 8192, 24, 3)),
        (good, (24, 16384, 23, 3)),
        (good, (24, 16384, 24, 2)),
    ] {
        assert!(validate_params(&params, fn_rows, fn_cols, base_len, scale_len).is_err());
    }
}

#[test]
#[ignore = "requires GPU window"]
fn mhc_two_stage_bit_identity() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = MhcOps::new(&device.ctx)?;
    let params = HcParams {
        mult: 4,
        hidden: 4096,
        iters: 20,
        eps: 1e-6,
        norm_eps: 1e-5,
    };
    for rows in [1, ops.sms] {
        let fx = fixture(4, 4096, rows, 19);
        let x = s.clone_htod(&fx.stream)?;
        let weights: Vec<_> = fx.fn_w.iter().map(|v| bf16::from_f32(*v)).collect();
        let fn_w = s.clone_htod(&weights)?;
        let mut wrong_weights = weights.clone();
        wrong_weights.rotate_left(1);
        let wrong = s.clone_htod(&wrong_weights)?;
        let base = s.clone_htod(&fx.base)?;
        let scale = s.clone_htod(&fx.scale)?;
        let pre = s.alloc_zeros::<f32>((rows * 4) as usize)?;
        let post = s.alloc_zeros::<f32>((rows * 4) as usize)?;
        let comb = s.alloc_zeros::<f32>((rows * 16) as usize)?;
        let partials = s.clone_htod(&vec![f32::NAN; (rows * 25) as usize])?;
        let x_view = testing::view(&x, s, [rows, 4, 4096], [16384, 4096, 1])?;
        let fn_view = testing::view(&fn_w, s, [24, 16384], [16384, 1])?;
        let wrong_view = testing::view(&wrong, s, [24, 16384], [16384, 1])?;
        let base_view = testing::view(&base, s, [24], [1])?;
        let scale_view = testing::view(&scale, s, [3], [1])?;
        let partial_view = testing::view(&partials, s, [rows, 25], [25, 1])?;
        let pre_view = testing::view(&pre, s, [rows, 4], [4, 1])?;
        let post_view = testing::view(&post, s, [rows, 4], [4, 1])?;
        let comb_view = testing::view(&comb, s, [rows, 4, 4], [16, 4, 1])?;
        let launch = |split: bool, wrong_index: bool| -> Result<()> {
            ops.mixes(
                s,
                x_view,
                &HcWeights {
                    fn_w: HcFnW::Bf16(if wrong_index { wrong_view } else { fn_view }),
                    base: base_view,
                    scale: scale_view,
                },
                &params,
                HcMixes {
                    partials: if split {
                        Some(TensorMut(partial_view))
                    } else {
                        None
                    },
                    pre: &mut TensorMut(pre_view),
                    post: &mut TensorMut(post_view),
                    comb: &mut TensorMut(comb_view),
                },
            )
        };
        let read = || -> Result<Vec<u32>> {
            let mut out = Vec::new();
            for buffer in [&pre, &post, &comb] {
                for v in s.clone_dtoh(buffer)? {
                    ensure!(v.is_finite(), "Runner FAIL nonfinite mHC output");
                    out.push(v.to_bits());
                }
            }
            Ok(out)
        };
        launch(false, false)?;
        let reference = read()?;
        launch(true, false)?;
        ensure!(
            reference == read()?,
            "DEFECT eager mHC two-stage bits rows={rows}"
        );
        let graph = testing::capture(s, || launch(true, false))?;
        graph.launch()?;
        ensure!(
            reference == read()?,
            "DEFECT graph mHC two-stage bits rows={rows}"
        );
        if rows < ops.sms {
            ensure!(
                s.clone_dtoh(&partials)?.iter().all(|v| v.is_finite()),
                "Runner FAIL split partials were not written"
            );
        } else {
            ensure!(
                s.clone_dtoh(&partials)?.iter().all(|v| v.is_nan()),
                "Runner FAIL saturated rows used split workspace"
            );
        }
        launch(true, true)?;
        ensure!(
            reference != read()?,
            "Runner FAIL mHC shifted-weight control escaped"
        );
        println!(
            "PASS MHC_TWO_STAGE rows={rows} input=[{rows},4,4096] fn=[24,16384] eager_bits=0 graph_bits=0 shifted_weight_control=caught split={}",
            rows < ops.sms
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn mhc_kernel_matches_oracle_both_modes() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let ops = MhcOps::new(&device.ctx)?;
    const MULT: u32 = 4;
    const ROWS: u32 = 3;
    const ITERS: u32 = 20;
    const EPS: f32 = 1e-6;
    const PRE_ABS_TOL: f32 = 1e-5;
    const POST_ABS_TOL: f32 = 1e-5;
    const COMB_ABS_TOL: f32 = 1e-4;
    const OUTPUT_ULP_TOL: u32 = 1;
    // One leg per bound configuration: the four DeepSeek-V4.1 legs (F32 fn
    // storage, plain comb application, norm_eps 1e-20 with Fp32 rounding)
    // and the GLM-5.3 leg (hidden 4096, norm_eps 1e-5, BF16 fn storage,
    // transposed comb application, PostCombBf16).
    struct Leg {
        hidden: u32,
        norm_eps: f32,
        rounding: HcRounding,
        fn_bf16: bool,
        transposed: bool,
    }
    let legs = [
        Leg {
            hidden: 4096,
            norm_eps: 1e-20,
            rounding: HcRounding::Fp32,
            fn_bf16: false,
            transposed: false,
        },
        Leg {
            hidden: 5120,
            norm_eps: 1e-5,
            rounding: HcRounding::PostCombBf16,
            fn_bf16: false,
            transposed: false,
        },
        Leg {
            hidden: 4096,
            norm_eps: 1e-5,
            rounding: HcRounding::PostCombBf16,
            fn_bf16: true,
            transposed: true,
        },
    ];
    for leg in &legs {
        let (hidden, rounding) = (leg.hidden, leg.rounding);
        let norm_eps = leg.norm_eps;
        let orientation = if leg.transposed {
            HcCombOrientation::Transposed
        } else {
            HcCombOrientation::Plain
        };
        let params = HcParams {
            mult: MULT,
            hidden,
            iters: ITERS,
            eps: EPS,
            norm_eps,
        };
        let oracle = Oracle {
            mult: MULT as usize,
            hidden: hidden as usize,
            iters: ITERS as usize,
            eps: f64::from(EPS),
            norm_eps: f64::from(norm_eps),
        };
        let fx = fixture_for(MULT, hidden, ROWS, 7, fp16);
        let fx_bf16 = fp16.then(|| fixture(MULT, hidden, ROWS, 7));
        // Stored 16-bit fn weights: rounded to FP16 below sm_80 and BF16 from sm_80 on.
        let fn_half_stored: Vec<bf16> = fx
            .fn_w
            .iter()
            .map(|v| testing::physical_half(*v, fp16))
            .collect();
        let fn_oracle: Vec<f32> = if leg.fn_bf16 {
            fn_half_stored
                .iter()
                .map(|v| testing::widen_half(*v, fp16))
                .collect()
        } else {
            fx.fn_w.clone()
        };
        let xb = testing::upload_device(&device, fx.stream.clone())?;
        let fnb_f32 = testing::upload_device(&device, fx.fn_w.clone())?;
        let fnb_bf16 = testing::upload_device(&device, fn_half_stored)?;
        let baseb = testing::upload_device(&device, fx.base.clone())?;
        let scaleb = testing::upload_device(&device, fx.scale.clone())?;
        let subb = testing::upload_device(&device, fx.sublayer.clone())?;
        let resb = testing::upload_device(&device, fx.residual.clone())?;
        device.finish_upload()?;
        let pre = testing::zeros::<f32>(s, (ROWS * MULT) as usize)?;
        let post = testing::zeros::<f32>(s, (ROWS * MULT) as usize)?;
        let comb = testing::zeros::<f32>(s, (ROWS * MULT * MULT) as usize)?;
        let collapsed = testing::zeros::<bf16>(s, (ROWS * hidden) as usize)?;
        let updated = testing::zeros::<bf16>(s, (ROWS * MULT * hidden) as usize)?;
        let other_mode = testing::zeros::<bf16>(s, (ROWS * MULT * hidden) as usize)?;
        let stream_stride = u64::from(MULT * hidden);
        let comb_stride = u64::from(MULT * MULT);
        let x = testing::view(
            &xb,
            s,
            [ROWS, MULT, hidden],
            [stream_stride, u64::from(hidden), 1],
        )?;
        let fn_w = if leg.fn_bf16 {
            HcFnW::Bf16(testing::view(
                &fnb_bf16,
                s,
                [mix_rows(MULT) as u32, MULT * hidden],
                [u64::from(MULT * hidden), 1],
            )?)
        } else {
            HcFnW::F32(testing::view(
                &fnb_f32,
                s,
                [mix_rows(MULT) as u32, MULT * hidden],
                [u64::from(MULT * hidden), 1],
            )?)
        };
        let base = testing::view(&baseb, s, [mix_rows(MULT) as u32], [1])?;
        let scale = testing::view(&scaleb, s, [3], [1])?;
        let residual = testing::view(
            &resb,
            s,
            [ROWS, MULT, hidden],
            [stream_stride, u64::from(hidden), 1],
        )?;
        let pre_view = testing::view(&pre, s, [ROWS, MULT], [u64::from(MULT), 1])?;
        let post_view = testing::view(&post, s, [ROWS, MULT], [u64::from(MULT), 1])?;
        let comb_view = testing::view(
            &comb,
            s,
            [ROWS, MULT, MULT],
            [comb_stride, u64::from(MULT), 1],
        )?;
        ops.mixes(
            s,
            x,
            &HcWeights { fn_w, base, scale },
            &params,
            HcMixes {
                partials: None,
                pre: &mut TensorMut(pre_view),
                post: &mut TensorMut(post_view),
                comb: &mut TensorMut(comb_view),
            },
        )?;
        ops.collapse(
            s,
            x,
            pre_view,
            &mut TensorMut(testing::view(
                &collapsed,
                s,
                [ROWS, hidden],
                [u64::from(hidden), 1],
            )?),
            false,
        )?;
        ops.update(
            s,
            testing::view(&subb, s, [ROWS, hidden], [u64::from(hidden), 1])?,
            residual,
            HcUpdate {
                post: post_view,
                comb: comb_view,
                rounding,
                orientation,
            },
            &mut TensorMut(testing::view(
                &updated,
                s,
                [ROWS, MULT, hidden],
                [stream_stride, u64::from(hidden), 1],
            )?),
        )?;
        let other_rounding = match rounding {
            HcRounding::Fp32 | HcRounding::Fp32ResidualSum => HcRounding::PostCombBf16,
            HcRounding::PostCombBf16 => HcRounding::Fp32,
        };
        ops.update(
            s,
            testing::view(&subb, s, [ROWS, hidden], [u64::from(hidden), 1])?,
            residual,
            HcUpdate {
                post: post_view,
                comb: comb_view,
                rounding: other_rounding,
                orientation,
            },
            &mut TensorMut(testing::view(
                &other_mode,
                s,
                [ROWS, MULT, hidden],
                [stream_stride, u64::from(hidden), 1],
            )?),
        )?;
        s.synchronize()?;
        let pre_host = s.clone_dtoh(&pre)?;
        let post_host = s.clone_dtoh(&post)?;
        let comb_host = s.clone_dtoh(&comb)?;
        let collapsed_host = s.clone_dtoh(&collapsed)?;
        let updated_host = s.clone_dtoh(&updated)?;
        let other_host = s.clone_dtoh(&other_mode)?;
        let mult = MULT as usize;
        let hidden = hidden as usize;
        for row in 0..ROWS as usize {
            let stream = &fx.stream[row * mult * hidden..(row + 1) * mult * hidden];
            let stream_f64: Vec<f64> = stream
                .iter()
                .map(|&v| f64::from(testing::widen_half(v, fp16)))
                .collect();
            let mixes = oracle.mixes_f64(&stream_f64, &fn_oracle, &fx.base, &fx.scale);
            for j in 0..mult {
                let got = pre_host[row * mult + j];
                ensure!(
                    (f64::from(got) - mixes.pre[j]).abs() <= f64::from(PRE_ABS_TOL),
                    "mHC pre row={row} j={j} {got:e} != {:e}",
                    mixes.pre[j]
                );
                let got = post_host[row * mult + j];
                ensure!(
                    (f64::from(got) - mixes.post[j]).abs() <= f64::from(POST_ABS_TOL),
                    "mHC post row={row} j={j} {got:e} != {:e}",
                    mixes.post[j]
                );
            }
            for k in 0..mult * mult {
                let got = comb_host[row * mult * mult + k];
                ensure!(
                    (f64::from(got) - mixes.comb[k]).abs() <= f64::from(COMB_ABS_TOL),
                    "mHC comb row={row} k={k} {got:e} != {:e}",
                    mixes.comb[k]
                );
            }
            let kernel_pre: Vec<f64> = pre_host[row * mult..row * mult + mult]
                .iter()
                .map(|v| f64::from(*v))
                .collect();
            let collapse: Vec<bf16> = oracle
                .collapse_f64(&stream_f64, &kernel_pre)
                .into_iter()
                .map(|v| testing::physical_half(v as f32, fp16))
                .collect();
            for (h, want) in collapse.iter().enumerate() {
                let got = collapsed_host[row * hidden + h];
                let (distance, abs) =
                    stored_ulp_abs(&format!("mhc.collapse.r{row}.h{h}"), got, *want, fp16)?;
                ensure!(
                    distance <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                    "mHC collapse row={row} h={h} stored ulp distance {distance} abs {abs}"
                );
            }
            if row == 0 {
                if let Some(fx_bf16) = &fx_bf16 {
                    let wrong_bf16 = oracle.collapse(
                        &fx_bf16.stream[row * mult * hidden..(row + 1) * mult * hidden],
                        &kernel_pre,
                    );
                    let mut format_caught = 0usize;
                    for (h, &want_bf16) in wrong_bf16.iter().enumerate() {
                        let got = collapsed_host[row * hidden + h];
                        let got_f = f64::from(got.to_f32());
                        if !got_f.is_finite()
                            || (got_f - f64::from(want_bf16.to_f32())).abs() > OUTPUT_ABS_TOL
                        {
                            format_caught += 1;
                        }
                    }
                    ensure!(
                        format_caught > 0,
                        "mHC sm75 FP16 collapse control escaped: BF16 oracle matched device output"
                    );
                }
                let mut planted = stream_f64.clone();
                let mut shifted = vec![0.0f64; hidden];
                shifted[..hidden - 1].copy_from_slice(&stream_f64[2 * hidden + 1..3 * hidden]);
                shifted[hidden - 1] = stream_f64[2 * hidden];
                planted[2 * hidden..3 * hidden].copy_from_slice(&shifted);
                let wrong: Vec<bf16> = oracle
                    .collapse_f64(&planted, &kernel_pre)
                    .into_iter()
                    .map(|v| testing::physical_half(v as f32, fp16))
                    .collect();
                let mut caught = 0usize;
                for h in 0..hidden {
                    let got = collapsed_host[row * hidden + h];
                    let (distance, abs) =
                        stored_ulp_abs(&format!("mhc.collapse.plant.h{h}"), got, wrong[h], fp16)?;
                    if distance > OUTPUT_ULP_TOL && abs > OUTPUT_ABS_TOL {
                        caught += 1;
                    }
                }
                ensure!(
                    caught > 0,
                    "mHC planted wrong-stream-index collapse mutant was not caught ({hidden} hidden, {rounding:?})"
                );
            }
            if row == 0 && leg.fn_bf16 {
                // Planted dtype mutant: a BF16-arithmetic fn dot (every
                // product and partial sum rounded to BF16) instead of
                // the exact FP32 register upcast.
                let n = mult * hidden;
                let x = &stream_f64;
                let sumsq: f64 = x.iter().map(|v| v * v).sum();
                let rsqrt = 1.0 / (sumsq / n as f64 + f64::from(norm_eps)).sqrt();
                let mut caught = 0usize;
                let mut teeth = 0usize;
                for c in 0..2 * mult {
                    let mut acc = 0.0f64;
                    for d in 0..n {
                        let w = f64::from(fn_oracle[c * n + d]);
                        acc = round_bf16(acc + round_bf16(w * x[d]));
                    }
                    let value = acc * rsqrt;
                    let (scale, exact, got) = if c < mult {
                        (
                            f64::from(fx.scale[0]),
                            mixes.pre[c],
                            pre_host[row * mult + c],
                        )
                    } else {
                        (
                            f64::from(fx.scale[1]),
                            mixes.post[c - mult],
                            post_host[row * mult + c - mult],
                        )
                    };
                    let mutant = if c < mult {
                        sigmoid(value * scale + f64::from(fx.base[c])) + f64::from(EPS)
                    } else {
                        2.0 * sigmoid(value * scale + f64::from(fx.base[c]))
                    };
                    if (mutant - exact).abs() > f64::from(PRE_ABS_TOL) {
                        teeth += 1;
                    }
                    if (f64::from(got) - mutant).abs() > f64::from(PRE_ABS_TOL) {
                        caught += 1;
                    }
                }
                ensure!(
                    teeth > 0,
                    "mHC dtype mutant is indistinguishable from the exact upcast on every mixer"
                );
                ensure!(
                    caught > 0,
                    "mHC dtype mutant was not caught: the kernel mixes agree with the BF16-arithmetic fn dot"
                );
            }
            let residual = &fx.residual[row * mult * hidden..(row + 1) * mult * hidden];
            let sublayer = &fx.sublayer[row * hidden..(row + 1) * hidden];
            let kernel_post: Vec<f64> = post_host[row * mult..row * mult + mult]
                .iter()
                .map(|v| f64::from(*v))
                .collect();
            let kernel_comb: Vec<f64> = comb_host[row * mult * mult..(row + 1) * mult * mult]
                .iter()
                .map(|v| f64::from(*v))
                .collect();
            let update = oracle.update(
                sublayer,
                residual,
                &kernel_post,
                &kernel_comb,
                (
                    matches!(rounding, HcRounding::PostCombBf16),
                    leg.transposed,
                    fp16,
                ),
            );
            for j in 0..mult {
                for h in 0..hidden {
                    let got = updated_host[(row * mult + j) * hidden + h];
                    let (distance, abs) = stored_ulp_abs(
                        &format!("mhc.update.r{row}.j{j}.h{h}"),
                        got,
                        update[j * hidden + h],
                        fp16,
                    )?;
                    ensure!(
                        distance <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                        "mHC update row={row} j={j} h={h} stored ulp distance {distance} abs {abs}"
                    );
                }
            }
            if leg.transposed {
                // Planted orientation mutant: plain comb application on
                // the GLM leg.
                let swapped = oracle.update(
                    sublayer,
                    residual,
                    &kernel_post,
                    &kernel_comb,
                    (matches!(rounding, HcRounding::PostCombBf16), false, fp16),
                );
                let mut caught = 0usize;
                for k in 0..mult * hidden {
                    let got = updated_host[row * mult * hidden + k];
                    let (distance, abs) =
                        stored_ulp_abs(&format!("mhc.orient.r{row}.k{k}"), got, swapped[k], fp16)?;
                    if distance > OUTPUT_ULP_TOL && abs > OUTPUT_ABS_TOL {
                        caught += 1;
                    }
                }
                ensure!(
                    caught > 0,
                    "mHC orientation mutant was not caught (row {row})"
                );
            }
        }
        ensure!(
            updated_host != other_host,
            "mHC rounding mode control escaped: both modes produced the same update"
        );
    }
    Ok(())
}

fn glm_runtime_policy(device: &Device) -> Result<()> {
    use crate::backend::cuda::ops::mhc::hc::HcRuntime;
    use crate::backend::cuda::ops::mhc::hc::HcSublayerWeights;
    use crate::backend::cuda::ops::mhc::hc::glm_binding;
    use crate::backend::gpu::DevicePtr;
    use crate::generate::model::HcPreSource;
    use crate::generate::model::HcSublayer;
    let config = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/glm53-flash-config.json"
    )))?;
    let spec = crate::model_spec::ModelSpec::glm5_next(&config, &serde_json::Value::Null)?;
    let binding = glm_binding(&spec)?;
    let p = binding.params;
    let (rows, mult, hidden) = (3usize, p.mult as usize, p.hidden as usize);
    ensure!(
        mult == 4 && hidden == 4096 && p.iters == 20,
        "GLM mHC production geometry"
    );
    ensure!(
        binding.policy.attention == HcPreSource::Own && binding.policy.ffn == HcPreSource::Own,
        "GLM mHC requires own pre-mixes"
    );
    let s = &device.stream;
    let oracle = Oracle {
        mult,
        hidden,
        iters: p.iters as usize,
        eps: f64::from(p.eps),
        norm_eps: f64::from(p.norm_eps),
    };
    let attn = fixture(p.mult, p.hidden, rows as u32, 7);
    let ffn = fixture(p.mult, p.hidden, rows as u32, 11);
    let upload = |fx: &Fixture| -> Result<HcSublayerWeights> {
        let fn_bytes: Vec<_> = fx
            .fn_w
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_ne_bytes())
            .collect();
        let base: Vec<_> = fx.base.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let scale: Vec<_> = fx.scale.iter().flat_map(|v| v.to_ne_bytes()).collect();
        Ok(HcSublayerWeights {
            fn_w: s.clone_htod(&fn_bytes)?,
            base: s.clone_htod(&base)?,
            scale: s.clone_htod(&scale)?,
        })
    };
    let mut controls = 0usize;
    for (graph, paired) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut runtime = HcRuntime::new(&device.ctx, s, binding, 1, rows)?;
        runtime.bind_layer(0, upload(&attn)?, upload(&ffn)?)?;
        let embedded = s.clone_htod(&attn.sublayer)?;
        runtime.begin_embedded(s, rows, &embedded)?;
        let broadcast = s.clone_dtoh(&runtime.stream)?;
        for row in 0..rows {
            for copy in 0..mult {
                ensure!(
                    broadcast[(row * mult + copy) * hidden..(row * mult + copy + 1) * hidden]
                        == attn.sublayer[row * hidden..(row + 1) * hidden],
                    "mHC embedded broadcast mismatch"
                );
            }
        }
        s.memcpy_htod(&attn.stream, &mut runtime.stream)?;
        let mut host_stream = attn.stream.clone();
        let mut branch = s.alloc_zeros(rows * hidden)?;
        let mut prior_pre = vec![0f32; rows * mult];
        let canonical = runtime.stream.device_ptr(s).0;
        if paired {
            runtime.begin_stream_pair()?;
        }
        for (stage, fx) in [(HcSublayer::Attention, &attn), (HcSublayer::Ffn, &ffn)] {
            let weights: Vec<_> = fx
                .fn_w
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect();
            let pre_run = || runtime.hc_pre(s, 0, stage, HcPreSource::Own, rows, &mut branch);
            if graph {
                testing::capture(s, pre_run)?.launch()?;
            } else {
                let mut run = pre_run;
                run()?;
            }
            let pre = s.clone_dtoh(&runtime.mix_pre)?;
            let post = s.clone_dtoh(&runtime.mix_post)?;
            let comb = s.clone_dtoh(&runtime.mix_comb)?;
            let collapsed = s.clone_dtoh(&branch)?;
            for row in 0..rows {
                let stream = &host_stream[row * mult * hidden..(row + 1) * mult * hidden];
                let mixes = oracle.mixes(stream, &weights, &fx.base, &fx.scale);
                for j in 0..mult {
                    ensure!(
                        (f64::from(pre[row * mult + j]) - mixes.pre[j]).abs() <= 1e-5,
                        "GLM runtime pre coefficient mismatch"
                    );
                    ensure!(
                        (f64::from(post[row * mult + j]) - mixes.post[j]).abs() <= 1e-5,
                        "GLM runtime post coefficient mismatch"
                    );
                }
                for j in 0..mult * mult {
                    ensure!(
                        (f64::from(comb[row * mult * mult + j]) - mixes.comb[j]).abs() <= 1e-4,
                        "GLM runtime comb coefficient mismatch"
                    );
                }
                let own: Vec<_> = pre[row * mult..(row + 1) * mult]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let expected = oracle.collapse(stream, &own);
                for (h, (&got, &want)) in collapsed[row * hidden..(row + 1) * hidden]
                    .iter()
                    .zip(&expected)
                    .enumerate()
                {
                    let (distance, abs, _) = crate::numerics::verify::bf16_ulp_max(
                        &format!("mhc.glm.collapse.r{row}.h{h}"),
                        &[got],
                        &[want],
                        None,
                    )?;
                    ensure!(
                        u32::from(distance) <= 1 || abs <= OUTPUT_ABS_TOL,
                        "GLM own-policy collapse mismatch row={row} h={h}"
                    );
                }
                if matches!(stage, HcSublayer::Ffn) {
                    let stale: Vec<_> = prior_pre[row * mult..(row + 1) * mult]
                        .iter()
                        .map(|&v| f64::from(v))
                        .collect();
                    let wrong = oracle.collapse(stream, &stale);
                    let mut policy_caught = 0usize;
                    for (h, (a, b)) in expected.iter().zip(&wrong).enumerate() {
                        let (distance, _, _) = crate::numerics::verify::bf16_ulp_max(
                            &format!("mhc.policy.r{row}.h{h}"),
                            &[*a],
                            &[*b],
                            None,
                        )?;
                        if u32::from(distance) > 1
                            && (a.to_f32() - b.to_f32()).abs() > OUTPUT_ABS_TOL as f32
                        {
                            policy_caught += 1;
                        }
                    }
                    controls += policy_caught;
                }
            }
            prior_pre = pre;
            s.memcpy_htod(&fx.sublayer, &mut branch)?;
            let post_run = || runtime.hc_post(s, 0, stage, rows, &branch);
            if graph {
                testing::capture(s, post_run)?.launch()?;
            } else {
                let mut run = post_run;
                run()?;
            }
            assert_eq!(
                runtime.stream.device_ptr(s).0 != canonical,
                paired && stage == HcSublayer::Attention
            );
            let updated = s.clone_dtoh(&runtime.stream)?;
            for row in 0..rows {
                let ps: Vec<_> = post[row * mult..(row + 1) * mult]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let cs: Vec<_> = comb[row * mult * mult..(row + 1) * mult * mult]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let expected = oracle.update(
                    &fx.sublayer[row * hidden..(row + 1) * hidden],
                    &host_stream[row * mult * hidden..(row + 1) * mult * hidden],
                    &ps,
                    &cs,
                    (true, true, false),
                );
                ensure!(
                    updated[row * mult * hidden..(row + 1) * mult * hidden] == expected,
                    "GLM runtime post rounding/orientation mismatch"
                );
            }
            host_stream = updated;
        }
        if paired {
            runtime.finish_stream_pair(s, true)?;
        }
        let final_run = || runtime.collapse_final(s, rows, &mut branch);
        if graph {
            testing::capture(s, final_run)?.launch()?;
        } else {
            let mut run = final_run;
            run()?;
        }
        let actual = s.clone_dtoh(&branch)?;
        for row in 0..rows {
            let stream = &host_stream[row * mult * hidden..(row + 1) * mult * hidden];
            let expected = oracle.collapse(stream, &vec![1.0 / mult as f64; mult]);
            ensure!(
                actual[row * hidden..(row + 1) * hidden] == expected,
                "GLM uniform head collapse mismatch"
            );
            let stale: Vec<_> = prior_pre[row * mult..(row + 1) * mult]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            controls += expected
                .iter()
                .zip(oracle.collapse(stream, &stale))
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        if paired {
            let before = s.clone_dtoh(&runtime.stream)?;
            let width = mult * hidden;
            #[cfg(feature = "cuda")]
            let checkpoint = {
                let mut saved = runtime.checkpoint(rows, s)?;
                runtime.save_checkpoint(&mut saved, s)?;
                saved
            };
            runtime.begin_stream_pair()?;
            runtime.hc_post(s, 0, HcSublayer::Attention, 1, &branch)?;
            let updated = s.clone_dtoh(&runtime.stream.slice(..width))?;
            runtime.finish_stream_pair(s, false)?;
            assert_eq!(runtime.stream.device_ptr(s).0, canonical);
            let restored = s.clone_dtoh(&runtime.stream)?;
            assert_eq!(&restored[..width], &updated);
            assert_eq!(&restored[width..], &before[width..]);
            #[cfg(feature = "cuda")]
            {
                runtime.select_checkpoint(&checkpoint, 0, s)?;
                assert_eq!(s.clone_dtoh(&runtime.stream)?, before);
            }
        }
        println!(
            "PASS GLM_MHC_RUNTIME rows={rows} mult={mult} hidden={hidden} graph={graph} paired={paired} own_own=true post_bits=0 uniform_head_bits=0"
        );
    }
    ensure!(controls > 0, "GLM stale-pre policy control escaped");
    println!("PASS GLM_MHC_POLICY_CONTROL differing_elements={controls}");
    Ok(())
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn mhc_post_comb_matches_definition_reference() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    device.finish_upload()?;
    glm_runtime_policy(&device)
}
