use super::*;

// 2026-11-29: Frozen Step 5 (H3-Image edit) 3.0x publisher floors (RTX 4090 sm89, allow_tf32=False):
// Stage 5.1 VAE enc F32 cuDNN vs ATen (with 1e-4 / 1e-3 F32 floor):
//   512x320: rel_l2=3.417052e-5, rel_max_abs=5.837673e-4; 1280x1024: 2.658437e-5, 6.104212e-4
// Stage 5.2 Vision BF16 vs F32:
//   512x320: merged 2.516831e-2 / 6.052450e-2, ds[0..2] 1.125098e-2 / 3.182853e-2 / 3.967723e-2
//   1280x1024: merged 6.947288e-2 / 2.550043e-1, ds[0..2] 1.337264e-2 / 2.648232e-2 / 4.525273e-2
// Stage 5.3 Isolated multimodal conditioner BF16 vs F32 (pre-registered [731] partition, seq=1300):
//   bulk ex-731 (5119 ch): rel_l2=4.403503e-2 / rel_max_abs=5.813167e-2 (deepstack_off=8.125e-1, 6.15x)
//   outlier 731 (1 ch): rel_l2=4.620941e-2 / rel_max_abs=6.147970e-2 (deepstack_off=1.020, 7.35x)
// Stage 5.4 Edit DiT + VAE decode (1024x512 target, 1280x1024 ref, 3092 packed rows):
//   step0 tgt vel: 6.614708e-2 / 1.030495e-1; 6-step tgt latent: 9.361433e-2 / 4.091964e-1
//   e2e canvas: 6.776192e-2 / rgb8_mean_abs=5.147104
const STEP5_OP_CONV2D_REL_L2_TOL: f64 = 1.0e-5;
const STEP5_OP_CONV2D_REL_MAX_ABS_TOL: f64 = 1.0e-5;
const STEP5_OP_GELU_BF16_REL_L2_TOL: f64 = 5.0e-3;
const STEP5_OP_CONTROL_MULT: f64 = 100.0;
const STEP5_CONTROL_MIN_MULT: f64 = 3.0;

const STEP5_VAE_ENC_REL_L2_TOL: f64 = 3.000000e-4;
const STEP5_VAE_ENC_REL_MAX_ABS_TOL: f64 = 3.000000e-3;
const STEP5_VISION_512_MERGED_REL_L2_TOL: f64 = 7.550492e-2;
const STEP5_VISION_512_MERGED_REL_MAX_ABS_TOL: f64 = 1.815735e-1;
const STEP5_VISION_512_DS_REL_L2_TOLS: [f64; 3] = [3.375295e-2, 9.548558e-2, 1.190317e-1];
const STEP5_VISION_1280_MERGED_REL_L2_TOL: f64 = 2.084186e-1;
const STEP5_VISION_1280_MERGED_REL_MAX_ABS_TOL: f64 = 7.650128e-1;
const STEP5_VISION_1280_DS_REL_L2_TOLS: [f64; 3] = [4.011791e-2, 7.944695e-2, 1.357582e-1];
const STEP5_COND_OUTLIER_CHANNEL: usize = 731;
const STEP5_COND_BULK_REL_L2_TOL: f64 = 1.321051e-1;
const STEP5_COND_BULK_REL_MAX_ABS_TOL: f64 = 1.743950e-1;
const STEP5_COND_OUTLIER_REL_L2_TOL: f64 = 1.386282e-1;
const STEP5_COND_OUTLIER_REL_MAX_ABS_TOL: f64 = 1.844391e-1;
const STEP5_DIT_STEP0_REL_L2_TOL: f64 = 1.984412e-1;
const STEP5_DIT_STEP0_REL_MAX_ABS_TOL: f64 = 3.091485e-1;
const STEP5_DIT_FINAL_REL_L2_TOL: f64 = 2.808430e-1;
const STEP5_DIT_FINAL_REL_MAX_ABS_TOL: f64 = 1.227589;
const STEP5_E2E_CANVAS_REL_L2_TOL: f64 = 2.032858e-1;
const STEP5_E2E_RGB8_MEAN_ABS_TOL: f64 = 15.441311;
const STEP5_TWO_MEDIA_MIN_RGB8_MEAN_ABS: f64 = 20.0;

#[derive(Clone, Debug, Serialize)]
struct Step5OpChecksReport {
    conv2d_s1: TensorMetrics,
    conv2d_s2_dilated: TensorMetrics,
    conv2d_flip_control: ControlReport,
    gelu_tanh: TensorMetrics,
    gelu_exact: TensorMetrics,
    gelu_neg_control: ControlReport,
    passed: bool,
}

#[derive(Clone, Debug, Serialize)]
struct Step5VaeEncCaseReport {
    tag: String,
    report: VaeEncodeReport,
    metrics: TensorMetrics,
    passed: bool,
}

#[derive(Clone, Debug, Serialize)]
struct Step5VisionCaseReport {
    tag: String,
    report: VisionReport,
    merged: TensorMetrics,
    deepstack: Vec<TensorMetrics>,
    passed: bool,
}

fn cpu_conv2d_f64(x: &[f32], w: &[f32], b: &[f32], spec: &Conv2dHloSpec) -> Result<Vec<f32>> {
    let [oh, ow] = spec.out_hw()?;
    let mut out = vec![0.0f32; spec.batch * spec.out_ch * oh * ow];
    for batch in 0..spec.batch {
        for (oc, &bias_f32) in b.iter().enumerate().take(spec.out_ch) {
            let bias = f64::from(bias_f32);
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut acc = bias;
                    for ic in 0..spec.in_ch {
                        for ky in 0..spec.kh {
                            let iy_raw = oy * spec.stride[0] + ky * spec.rhs_dilate[0];
                            if iy_raw < spec.pad_h[0] {
                                continue;
                            }
                            let iy = iy_raw - spec.pad_h[0];
                            if iy >= spec.in_h {
                                continue;
                            }
                            for kx in 0..spec.kw {
                                let ix_raw = ox * spec.stride[1] + kx * spec.rhs_dilate[1];
                                if ix_raw < spec.pad_w[0] {
                                    continue;
                                }
                                let ix = ix_raw - spec.pad_w[0];
                                if ix >= spec.in_w {
                                    continue;
                                }
                                let xi =
                                    ((batch * spec.in_ch + ic) * spec.in_h + iy) * spec.in_w + ix;
                                let wi = ((oc * spec.in_ch + ic) * spec.kh + ky) * spec.kw + kx;
                                acc += f64::from(x[xi]) * f64::from(w[wi]);
                            }
                        }
                    }
                    let oi = ((batch * spec.out_ch + oc) * oh + oy) * ow + ox;
                    out[oi] = acc as f32;
                }
            }
        }
    }
    Ok(out)
}

fn erf_f64_precise(x: f64) -> f64 {
    let ax = x.abs();
    if ax >= 6.0 {
        return x.signum();
    }
    // 25-term Maclaurin series for |x| < 3.5; continued fraction (erfc) for [3.5, 6.0).
    let y = if ax < 3.5 {
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for n in 1..=60 {
            term *= -x2 / (n as f64);
            sum += term / ((2 * n + 1) as f64);
        }
        (2.0 / std::f64::consts::PI.sqrt()) * sum
    } else {
        let mut cf = 0.0f64;
        for k in (1..=40).rev() {
            cf = (k as f64 * 0.5) / (ax + cf);
        }
        let erfc = (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * (ax + cf));
        1.0 - erfc
    };
    if x < 0.0 { -y } else { y }
}

fn run_step5_conv2d_case(
    dev: &TpuDevice,
    spec: &Conv2dHloSpec,
    with_flip_control: bool,
) -> Result<(TensorMetrics, Option<ControlReport>)> {
    let [oh, ow] = spec.out_hw()?;
    let x_len = spec.batch * spec.in_ch * spec.in_h * spec.in_w;
    let w_len = spec.out_ch * spec.in_ch * spec.kh * spec.kw;
    let x: Vec<f32> = (0..x_len)
        .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) / 32.0)
        .collect();
    let w: Vec<f32> = (0..w_len)
        .map(|i| (((i * 53 + 7) % 89) as f32 - 44.0) / 64.0)
        .collect();
    let b: Vec<f32> = (0..spec.out_ch)
        .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) / 40.0)
        .collect();
    let want = cpu_conv2d_f64(&x, &w, &b, spec)?;

    let exec = dev.compile_mlir(&emit_f32_conv2d(spec)?)?;
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_buf = dev.upload_f32(
        &x,
        &[
            spec.batch as i64,
            spec.in_ch as i64,
            spec.in_h as i64,
            spec.in_w as i64,
        ],
        sem,
    )?;
    let w_dims = [
        spec.out_ch as i64,
        spec.in_ch as i64,
        spec.kh as i64,
        spec.kw as i64,
    ];
    let w_buf = dev.upload_f32(&w, &w_dims, sem)?;
    let b_buf = dev.upload_f32(&b, &[spec.out_ch as i64], sem)?;
    let out_elems = spec.batch * spec.out_ch * oh * ow;
    let got = exec_f32(&exec, &[&x_buf, &w_buf, &b_buf], out_elems, "conv2d")?;
    let case_metrics = metrics(&got, &want)?;

    let flip_control = if with_flip_control {
        let mut w_flip = w;
        let k_elems = spec.kh * spec.kw;
        for oc in 0..spec.out_ch {
            for ic in 0..spec.in_ch {
                let base = (oc * spec.in_ch + ic) * k_elems;
                w_flip[base..base + k_elems].reverse();
            }
        }
        let wf_buf = dev.upload_f32(&w_flip, &w_dims, sem)?;
        let got_flip = exec_f32(
            &exec,
            &[&x_buf, &wf_buf, &b_buf],
            out_elems,
            "conv2d flip control",
        )?;
        let m_flip = metrics(&got_flip, &want)?;
        Some(record_control(
            "TPU_STEP5_CONTROL",
            "conv2d_flipped_kernel",
            &m_flip,
            STEP5_OP_CONV2D_REL_L2_TOL,
            STEP5_OP_CONTROL_MULT,
        ))
    } else {
        None
    };
    Ok((case_metrics, flip_control))
}

fn run_step5_op_checks(dev: &TpuDevice) -> Result<Step5OpChecksReport> {
    let s1 = Conv2dHloSpec {
        batch: 2,
        in_ch: 4,
        out_ch: 5,
        in_h: 7,
        in_w: 9,
        kh: 3,
        kw: 3,
        stride: [1, 1],
        pad_h: [1, 1],
        pad_w: [1, 1],
        lhs_dilate: [1, 1],
        rhs_dilate: [1, 1],
    };
    let (conv2d_s1, flip_opt) = run_step5_conv2d_case(dev, &s1, true)?;
    let conv2d_flip_control = flip_opt.context("missing conv2d flip control")?;

    let s2 = Conv2dHloSpec {
        batch: 2,
        in_ch: 3,
        out_ch: 4,
        in_h: 11,
        in_w: 13,
        kh: 3,
        kw: 3,
        stride: [2, 2],
        pad_h: [1, 1],
        pad_w: [1, 1],
        lhs_dilate: [1, 1],
        rhs_dilate: [2, 2],
    };
    let (conv2d_s2_dilated, _) = run_step5_conv2d_case(dev, &s2, false)?;

    // Standalone BF16 GELU_tanh and exact GELU over [-66.0, 15.375] (observed Step 5 merger range).
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let (gr, gd) = (17usize, 13usize);
    let n = gr * gd;
    let mut xs_bf16 = Vec::with_capacity(n);
    let mut neg_bf16 = Vec::with_capacity(n);
    let mut want_tanh = Vec::with_capacity(n);
    let mut want_exact = Vec::with_capacity(n);
    let sqrt_2_over_pi = (2.0f64 / std::f64::consts::PI).sqrt();
    for i in 0..n {
        let v = if i < 160 {
            -6.0 + 12.0 * (i as f64) / 159.0
        } else {
            -66.0 + 81.375 * ((i - 160) as f64) / ((n - 161) as f64)
        };
        let xb = bf16::from_f32(v as f32);
        let xf = xb.to_f64();
        xs_bf16.push(xb);
        neg_bf16.push(bf16::from_f32(-xb.to_f32()));
        let gt = 0.5 * xf * (1.0 + (sqrt_2_over_pi * (xf + 0.044715 * xf * xf * xf)).tanh());
        let ge = 0.5 * xf * (1.0 + erf_f64_precise(xf * std::f64::consts::FRAC_1_SQRT_2));
        want_tanh.push(bf16::from_f32(gt as f32));
        want_exact.push(bf16::from_f32(ge as f32));
    }
    let exec_tanh = dev.compile_mlir(&emit_bf16_gelu_tanh(gr, gd)?)?;
    let exec_exact = dev.compile_mlir(&emit_bf16_gelu_exact(gr, gd)?)?;
    let x_buf = dev.upload_bf16(&xs_bf16, &[gr as i64, gd as i64], sem)?;
    let neg_buf = dev.upload_bf16(&neg_bf16, &[gr as i64, gd as i64], sem)?;
    let got_tanh = exec_bf16(&exec_tanh, &[&x_buf], n, "gelu_tanh")?;
    let got_exact = exec_bf16(&exec_exact, &[&x_buf], n, "gelu_exact")?;
    let got_neg = exec_bf16(&exec_exact, &[&neg_buf], n, "gelu_exact neg")?;
    let gelu_tanh = metrics(&got_tanh, &want_tanh)?;
    let gelu_exact = metrics(&got_exact, &want_exact)?;
    let m_neg = metrics(&got_neg, &want_exact)?;
    let gelu_neg_control = record_control(
        "TPU_STEP5_CONTROL",
        "gelu_exact_negated_input",
        &m_neg,
        STEP5_OP_GELU_BF16_REL_L2_TOL,
        STEP5_OP_CONTROL_MULT,
    );

    let passed = conv2d_s1.within_rel(STEP5_OP_CONV2D_REL_L2_TOL, STEP5_OP_CONV2D_REL_MAX_ABS_TOL)
        && conv2d_s2_dilated
            .within_rel(STEP5_OP_CONV2D_REL_L2_TOL, STEP5_OP_CONV2D_REL_MAX_ABS_TOL)
        && conv2d_flip_control.failed_as_required
        && gelu_tanh.rel_l2 <= STEP5_OP_GELU_BF16_REL_L2_TOL
        && gelu_exact.rel_l2 <= STEP5_OP_GELU_BF16_REL_L2_TOL
        && gelu_neg_control.failed_as_required;
    println!(
        "TPU_STEP5A_OPS conv2d_s1={:.3e} conv2d_s2_dil={:.3e} flip_ctrl={:.3e} gelu_tanh={:.3e} gelu_exact={:.3e} neg_ctrl={:.3e} pass={passed}",
        conv2d_s1.rel_l2,
        conv2d_s2_dilated.rel_l2,
        conv2d_flip_control.rel_l2,
        gelu_tanh.rel_l2,
        gelu_exact.rel_l2,
        gelu_neg_control.rel_l2,
    );
    Ok(Step5OpChecksReport {
        conv2d_s1,
        conv2d_s2_dilated,
        conv2d_flip_control,
        gelu_tanh,
        gelu_exact,
        gelu_neg_control,
        passed,
    })
}

fn check_vision_case(
    tag: &str,
    out: &VisionOutput,
    report: VisionReport,
    want: (&[bf16], &[Vec<bf16>]),
    tols: ([f64; 2], [f64; 3]),
) -> Result<Step5VisionCaseReport> {
    let merged = metrics(&out.merged, want.0)?;
    let deepstack: Vec<TensorMetrics> = (0..3)
        .map(|k| metrics(&out.deepstack[k], &want.1[k]))
        .collect::<Result<Vec<_>>>()?;
    let ds_ok = deepstack.iter().zip(tols.1).all(|(m, tol)| m.rel_l2 <= tol);
    let passed = merged.within_rel(tols.0[0], tols.0[1]) && ds_ok;
    println!(
        "TPU_STEP5_STAGE52_VISION tag={tag} merged_rel_l2={:.6e} ds_rel_l2=[{:.4e},{:.4e},{:.4e}] load_ms={:.1} compile_ms={:.1} exec_ms={:.1} pass={passed}",
        merged.rel_l2,
        deepstack[0].rel_l2,
        deepstack[1].rel_l2,
        deepstack[2].rel_l2,
        report.load_ms,
        report.compile_ms,
        report.exec_ms,
    );
    Ok(Step5VisionCaseReport {
        tag: tag.into(),
        report,
        merged,
        deepstack,
        passed,
    })
}

#[derive(Clone, Debug, Serialize)]
struct Step5CondReport {
    mrope_exact_match: bool,
    iso_report: ConditionerReport,
    bulk_metrics: TensorMetrics,
    outlier_metrics: TensorMetrics,
    deepstack_off_bulk_control: ControlReport,
    deepstack_off_outlier_control: ControlReport,
    hbm_ok: bool,
    passed: bool,
}

#[derive(Clone, Debug, Serialize)]
struct Step5MutateRefControl {
    ref_moved_bits: usize,
    ref_rel_l2: f64,
    tgt_diff_rel_l2: f64,
    failed_as_required: bool,
}

#[derive(Clone, Debug, Serialize)]
struct Step5DitAndE2eReport {
    dit_iso_report: DitSampleReport,
    iso_ref_bit_diffs: usize,
    e2e_ref_bit_diffs: usize,
    step0_tgt_metrics: TensorMetrics,
    final_tgt_metrics: TensorMetrics,
    unpin_control: ControlReport,
    mutate_ref_control: Step5MutateRefControl,
    dit_hbm_ok: bool,
    e2e_latent_metrics: TensorMetrics,
    e2e_canvas_metrics: TensorMetrics,
    e2e_rgb8_metrics: Rgb8Metrics,
    two_media_rgb8_diff: Rgb8Metrics,
    two_media_not_byte_identical: bool,
    vae_hbm_ok: bool,
    passed: bool,
}

#[derive(Clone, Debug, Serialize)]
struct Step5bSummary {
    device: crate::backend::tpu::DeviceAttributes,
    ops: Step5OpChecksReport,
    vae_enc_512: Step5VaeEncCaseReport,
    vae_enc_1280: Step5VaeEncCaseReport,
    vae_enc_controls: Vec<ControlReport>,
    vae_enc_hbm_ok: bool,
    vision_512: Step5VisionCaseReport,
    vision_1280: Step5VisionCaseReport,
    vision_controls: Vec<ControlReport>,
    vision_hbm_ok: bool,
    conditioner: Step5CondReport,
    dit_and_e2e: Step5DitAndE2eReport,
    passed: bool,
}

struct Step5EditInputs {
    ref_lat_a: Vec<f32>,
    ref_lat_b: Vec<f32>,
    ref_mix_noise: Vec<f32>,
    ref_patch_rows_ref: Vec<f32>,
    tgt_init_rows: Vec<f32>,
    step0_vel_ref: Vec<f32>,
    final_tgt_rows_ref: Vec<f32>,
    final_tgt_lat_ref: Vec<f32>,
    canvas_ref: Vec<f32>,
    rgb8_ref: Vec<u8>,
    text_tags: Vec<u8>,
    cond_ref_bf16: Vec<bf16>,
    cond_e2e_a: Vec<bf16>,
    cond_e2e_b: Vec<bf16>,
}

fn mix_and_patchify_ref(
    spec: &ImageSpec,
    norm_lat: &[f32],
    mix_noise: &[f32],
    (lh, lw): (usize, usize),
) -> Vec<f32> {
    let t_aug = KEYFRAME_NOISE_AUG as f32;
    let mixed: Vec<f32> = norm_lat
        .iter()
        .zip(mix_noise)
        .map(|(&v, &n)| t_aug * v + (1.0 - t_aug) * n)
        .collect();
    patchify_latents(&mixed, (spec.in_channels, 1, lh, lw), spec.patch)
}

fn run_step5b_dit_and_e2e(
    dev: &TpuDevice,
    model: &Path,
    spec: &ImageSpec,
    inp: &Step5EditInputs,
    out_dir: Option<&Path>,
) -> Result<Step5DitAndE2eReport> {
    let layout = image_layout(spec, &inp.text_tags, &[(64, 80)], 32, 64)?;
    ensure!(
        layout.reference_rows == 1280 && layout.rows() == 3092,
        "unexpected edit layout: ref={} total={}",
        layout.reference_rows,
        layout.rows()
    );
    let patch_dim = spec.row_width();
    let ref_elems = layout.reference_rows * patch_dim;

    let dit_hbm_before = dev.memory_stats()?.bytes_in_use;
    let dit = TpuImageDit::load(dev, model, &layout)?;

    let mut iso_init = inp.ref_patch_rows_ref.clone();
    iso_init.extend_from_slice(&inp.tgt_init_rows);
    let (iso_sampled, dit_iso_report) = dit.sample(dev, &iso_init, &inp.cond_ref_bf16)?;
    let active_block_bytes = active_dit_block_bytes_from_ckpt(model, spec)?;
    check_live_plan(
        &dit_iso_report.live_topology,
        &dit_iso_report.live_plan,
        spec,
        active_block_bytes,
    )?;
    let iso_ref_bit_diffs = verify::bit_mismatches(
        "step5.iso_ref",
        &iso_sampled[..ref_elems],
        &iso_init[..ref_elems],
    )?;
    let step0_tgt_metrics = metrics(
        &dit_iso_report.step0_velocity[ref_elems..],
        &inp.step0_vel_ref[ref_elems..],
    )?;
    let final_tgt_metrics = metrics(&iso_sampled[ref_elems..], &inp.final_tgt_rows_ref)?;

    // Control 1: unpin reference timestep (0.999 -> step-0 target timestep) must fail > 3x step0 tol.
    let (_, unpin_rep) = dit.sample_with_controls(
        dev,
        &iso_init,
        &inp.cond_ref_bf16,
        &DitSampleOptions {
            unpin_reference_timestep: true,
            stop_after_step0: true,
            ..Default::default()
        },
    )?;
    let m_unpin = metrics(
        &unpin_rep.step0_velocity[ref_elems..],
        &inp.step0_vel_ref[ref_elems..],
    )?;
    let unpin_control = record_control(
        "TPU_STEP5_CONTROL",
        "dit_edit_unpin_ref_timestep",
        &m_unpin,
        STEP5_DIT_STEP0_REL_L2_TOL,
        STEP5_CONTROL_MIN_MULT,
    );

    // Control 2: mutate reference rows during Euler update must violate invariance and degrade target.
    let (mut_sampled, _) = dit.sample_with_controls(
        dev,
        &iso_init,
        &inp.cond_ref_bf16,
        &DitSampleOptions {
            mutate_reference_rows: true,
            ..Default::default()
        },
    )?;
    let ref_moved_bits = verify::bit_mismatches(
        "step5.mut_ref",
        &mut_sampled[..ref_elems],
        &iso_init[..ref_elems],
    )?;
    let m_mut_ref = metrics(&mut_sampled[..ref_elems], &iso_init[..ref_elems])?;
    let m_mut_tgt = metrics(&mut_sampled[ref_elems..], &iso_sampled[ref_elems..])?;
    let mutate_ref_control = Step5MutateRefControl {
        ref_moved_bits,
        ref_rel_l2: m_mut_ref.rel_l2,
        tgt_diff_rel_l2: m_mut_tgt.rel_l2,
        failed_as_required: ref_moved_bits == ref_elems
            && m_mut_ref.rel_l2 > 0.05
            && m_mut_tgt.rel_l2 > 0.05,
    };

    // Composed E2E ref_a and two-media ref_b on the same resident TpuImageDit.
    let ref_rows_a = mix_and_patchify_ref(spec, &inp.ref_lat_a, &inp.ref_mix_noise, (64, 80));
    let mut e2e_init_a = ref_rows_a.clone();
    e2e_init_a.extend_from_slice(&inp.tgt_init_rows);
    let (e2e_sampled_a, _) = dit.sample(dev, &e2e_init_a, &inp.cond_e2e_a)?;
    let e2e_ref_bit_diffs =
        verify::bit_mismatches("step5.e2e_ref", &e2e_sampled_a[..ref_elems], &ref_rows_a)?;

    let ref_rows_b = mix_and_patchify_ref(spec, &inp.ref_lat_b, &inp.ref_mix_noise, (64, 80));
    let mut e2e_init_b = ref_rows_b;
    e2e_init_b.extend_from_slice(&inp.tgt_init_rows);
    let (e2e_sampled_b, _) = dit.sample(dev, &e2e_init_b, &inp.cond_e2e_b)?;

    drop(dit);
    let (_, dit_hbm_ok) = check_hbm_release(dev, dit_hbm_before, HBM_RELEASE_SLACK_BYTES)?;

    let e2e_lat_a = unpatchify_latents(&e2e_sampled_a[ref_elems..], (24, 1, 32, 64), spec.patch);
    let e2e_lat_b = unpatchify_latents(&e2e_sampled_b[ref_elems..], (24, 1, 32, 64), spec.patch);
    let e2e_latent_metrics = metrics(&e2e_lat_a, &inp.final_tgt_lat_ref)?;

    let vae_hbm_before = dev.memory_stats()?.bytes_in_use;
    let vae = TpuImageVae::load(dev, model, [32, 64])?;
    let (canvas_a, _) = vae.decode(dev, &e2e_lat_a)?;
    let (canvas_b, _) = vae.decode(dev, &e2e_lat_b)?;
    drop(vae);
    let (_, vae_hbm_ok) = check_hbm_release(dev, vae_hbm_before, HBM_RELEASE_SLACK_BYTES)?;

    let rgb8_a = image_rgb8(&canvas_a, [512, 1024], [512, 1024])?;
    let rgb8_b = image_rgb8(&canvas_b, [512, 1024], [512, 1024])?;
    if let Some(dir) = out_dir {
        fs::create_dir_all(dir)?;
        write_rgb_png(&dir.join("tpu_edit_a_1024x512.png"), 1024, 512, &rgb8_a)?;
        write_rgb_png(&dir.join("tpu_edit_b_1024x512.png"), 1024, 512, &rgb8_b)?;
    }

    let e2e_canvas_metrics = metrics(&canvas_a, &inp.canvas_ref)?;
    let e2e_rgb8_metrics = compute_rgb8_metrics(&rgb8_a, &inp.rgb8_ref)?;
    let two_media_rgb8_diff = compute_rgb8_metrics(&rgb8_b, &rgb8_a)?;
    let two_media_not_byte_identical = rgb8_a != rgb8_b;

    let (_, expected_q_tile) = select_dit_attention_plan(
        layout.rows(),
        spec.heads,
        dit_iso_report.live_topology.usable_hbm_bytes(),
    )?;
    let passed = expected_q_tile > 0
        && dit_iso_report.q_tile == expected_q_tile
        && iso_ref_bit_diffs == 0
        && e2e_ref_bit_diffs == 0
        && step0_tgt_metrics
            .within_rel(STEP5_DIT_STEP0_REL_L2_TOL, STEP5_DIT_STEP0_REL_MAX_ABS_TOL)
        && final_tgt_metrics
            .within_rel(STEP5_DIT_FINAL_REL_L2_TOL, STEP5_DIT_FINAL_REL_MAX_ABS_TOL)
        && unpin_control.failed_as_required
        && mutate_ref_control.failed_as_required
        && dit_hbm_ok
        && e2e_latent_metrics
            .within_rel(STEP5_DIT_FINAL_REL_L2_TOL, STEP5_DIT_FINAL_REL_MAX_ABS_TOL)
        && e2e_canvas_metrics.rel_l2 <= STEP5_E2E_CANVAS_REL_L2_TOL
        && e2e_rgb8_metrics.mean_abs <= STEP5_E2E_RGB8_MEAN_ABS_TOL
        && two_media_not_byte_identical
        && two_media_rgb8_diff.mean_abs >= STEP5_TWO_MEDIA_MIN_RGB8_MEAN_ABS
        && vae_hbm_ok;

    println!(
        "TPU_STEP5B_DIT_E2E q_tile={} iso_ref_bits={iso_ref_bit_diffs} step0={:.4e} final={:.4e} unpin={:.4e}({:.2}x) mut_ref_bits={} mut_tgt={:.4e} e2e_canvas={:.4e} e2e_rgb8={:.2} ref_b_rgb8={:.2} pass={passed}",
        dit_iso_report.q_tile,
        step0_tgt_metrics.rel_l2,
        final_tgt_metrics.rel_l2,
        unpin_control.rel_l2,
        unpin_control.rel_l2 / STEP5_DIT_STEP0_REL_L2_TOL,
        mutate_ref_control.ref_moved_bits,
        mutate_ref_control.tgt_diff_rel_l2,
        e2e_canvas_metrics.rel_l2,
        e2e_rgb8_metrics.mean_abs,
        two_media_rgb8_diff.mean_abs,
    );
    Ok(Step5DitAndE2eReport {
        dit_iso_report,
        iso_ref_bit_diffs,
        e2e_ref_bit_diffs,
        step0_tgt_metrics,
        final_tgt_metrics,
        unpin_control,
        mutate_ref_control,
        dit_hbm_ok,
        e2e_latent_metrics,
        e2e_canvas_metrics,
        e2e_rgb8_metrics,
        two_media_rgb8_diff,
        two_media_not_byte_identical,
        vae_hbm_ok,
        passed,
    })
}

#[test]
#[ignore = "TPU Step 5; requires FF_H3_IMAGE_MODEL and FF_TPU_STEP5_FIXTURES"]
fn tpu_h3_image_edit_full_pipeline_gate() -> Result<()> {
    let model = test_support::env("FF_H3_IMAGE_MODEL")?;
    let fixtures = test_support::env("FF_TPU_STEP5_FIXTURES")?;
    let out_dir = gate_out_dir();
    let dev = TpuDevice::open_default(0)?;
    let spec = ImageSpec::read(&model)?;
    let text_dir = model.join("text_encoder");
    let text_spec = ModelSpec::read(&text_dir)?;
    let tokenizer = Tokenizer::load(&text_dir)?;
    let processor = Processor::load(&text_dir, Some(&tokenizer))?
        .context("text_encoder missing image processor")?;

    let ops = run_step5_op_checks(&dev)?;

    // Load ref_b_1280x1024.png for end-to-end two-media negative control.
    let ref_b_img = decode_image(&fs::read(fixtures.join("ref_b_1280x1024.png"))?, None)?;
    ensure!(
        ref_b_img.width == 1280 && ref_b_img.height == 1024,
        "ref_b_1280x1024.png size mismatch: {}x{}",
        ref_b_img.width,
        ref_b_img.height
    );
    let ref_b_rgb_f32: Vec<f32> = ref_b_img.pixels.iter().map(|&p| f32::from(p)).collect();
    let ref_b_packed = processor.prepare_rgb(&ref_b_img)?;
    ensure!(
        ref_b_packed.grids == [ImageGrid { t: 1, h: 64, w: 80 }],
        "ref_b vision grid mismatch"
    );

    // Stage 5.1: VAE encode 512x320 (with controls) + 1280x1024 (ref_a vs frozen + ref_b two-media).
    let vae_enc_hbm_before = dev.memory_stats()?.bytes_in_use;
    let mut vae_enc = TpuImageVaeEncoder::load(&dev, &model)?;

    let vae_512_mm = open_st_mmap(&fixtures.join("vae_enc_512x320_ref.safetensors"))?;
    let vae_512_st = SafeTensors::deserialize(&vae_512_mm)?;
    let rgb_512 = st_read_f32(&vae_512_st, "rgb_hwc_f32", &[320, 512, 3])?;
    let eps_512 = st_read_f32(&vae_512_st, "eps_f32", &[24, 20, 32])?;
    let want_512 = st_read_f32(&vae_512_st, "norm_latent_f32", &[24, 20, 32])?;
    let (got_512, shape_512, rep_512) = vae_enc.encode(&dev, [320, 512], &rgb_512, &eps_512)?;
    ensure!(shape_512 == [20, 32], "VAE enc 512x320 shape mismatch");
    let m_512 = metrics(&got_512, &want_512)?;
    let pass_512 = m_512.within_rel(STEP5_VAE_ENC_REL_L2_TOL, STEP5_VAE_ENC_REL_MAX_ABS_TOL);
    println!(
        "TPU_STEP5_STAGE51_VAE_ENC tag=512x320 tiles={} batch={} rel_l2={:.6e} rel_max_abs={:.6e} load_ms={:.1} compile_ms={:.1} exec_ms={:.1} pass={pass_512}",
        rep_512.tile_count,
        rep_512.tile_batch,
        m_512.rel_l2,
        m_512.rel_max_abs,
        rep_512.load_weights_ms,
        rep_512.compile_ms,
        rep_512.exec_ms,
    );
    let vae_enc_512 = Step5VaeEncCaseReport {
        tag: "512x320".into(),
        report: rep_512,
        metrics: m_512,
        passed: pass_512,
    };
    let mut vae_enc_controls = Vec::with_capacity(2);
    for (name, opts) in [
        (
            "vae_enc_zero_pad",
            VaeEncodeOptions {
                zero_pad_control: true,
                wrong_conv_in_dt0: false,
            },
        ),
        (
            "vae_enc_wrong_dt0",
            VaeEncodeOptions {
                zero_pad_control: false,
                wrong_conv_in_dt0: true,
            },
        ),
    ] {
        let (got_bad, _, _) =
            vae_enc.encode_with_controls(&dev, [320, 512], &rgb_512, &eps_512, &opts)?;
        let m = metrics(&got_bad, &want_512)?;
        vae_enc_controls.push(record_control(
            "TPU_STEP5_CONTROL",
            name,
            &m,
            STEP5_VAE_ENC_REL_L2_TOL,
            STEP5_CONTROL_MIN_MULT,
        ));
    }

    let vae_mm = open_st_mmap(&fixtures.join("vae_enc_1280x1024_ref.safetensors"))?;
    let vae_st = SafeTensors::deserialize(&vae_mm)?;
    let rgb_a = st_read_f32(&vae_st, "rgb_hwc_f32", &[1024, 1280, 3])?;
    let eps_a = st_read_f32(&vae_st, "eps_f32", &[24, 64, 80])?;
    let want_lat_a = st_read_f32(&vae_st, "norm_latent_f32", &[24, 64, 80])?;
    let (ref_lat_a, shape_a, vae_enc_rep) = vae_enc.encode(&dev, [1024, 1280], &rgb_a, &eps_a)?;
    ensure!(shape_a == [64, 80], "VAE enc ref_a shape mismatch");
    let (ref_lat_b, shape_b, _) = vae_enc.encode(&dev, [1024, 1280], &ref_b_rgb_f32, &eps_a)?;
    ensure!(shape_b == [64, 80], "VAE enc ref_b shape mismatch");
    drop(vae_enc);
    let (_, vae_enc_hbm_ok) = check_hbm_release(&dev, vae_enc_hbm_before, HBM_RELEASE_SLACK_BYTES)?;
    let vae_enc_metrics = metrics(&ref_lat_a, &want_lat_a)?;
    let vae_enc_1280_pass =
        vae_enc_metrics.within_rel(STEP5_VAE_ENC_REL_L2_TOL, STEP5_VAE_ENC_REL_MAX_ABS_TOL);
    let vae_enc_1280 = Step5VaeEncCaseReport {
        tag: "1280x1024".into(),
        report: vae_enc_rep,
        metrics: vae_enc_metrics,
        passed: vae_enc_1280_pass,
    };
    let vae_enc_pass = vae_enc_512.passed
        && vae_enc_1280.passed
        && vae_enc_controls.iter().all(|c| c.failed_as_required)
        && vae_enc_hbm_ok;

    // Stage 5.2: Vision tower 512x320 (untiled + deepstack shift control) + 1280x1024 (ref_a + ref_b).
    let vis_hbm_before = dev.memory_stats()?.bytes_in_use;
    let mut tower = TpuVisionTower::load(&dev, &model)?;

    let grid_512 = ImageGrid { t: 1, h: 20, w: 32 };
    let vis_512_mm = open_st_mmap(&fixtures.join("vision_512x320_ref.safetensors"))?;
    let vis_512_st = SafeTensors::deserialize(&vis_512_mm)?;
    let pv_512 = st_read_f32(&vis_512_st, "pixel_values_f32", &[640, 1536])?;
    let want_merged_512 = st_read_bf16(&vis_512_st, "merged_bf16", &[160, 5120])?;
    let want_ds_512: Vec<Vec<bf16>> = (0..3)
        .map(|k| st_read_bf16(&vis_512_st, &format!("deepstack_{k}_bf16"), &[160, 5120]))
        .collect::<Result<Vec<_>>>()?;
    let (vis_512_out, vis_512_rep) = tower.encode(&dev, &[grid_512], &pv_512)?;
    let vision_512 = check_vision_case(
        "512x320",
        &vis_512_out,
        vis_512_rep,
        (&want_merged_512, &want_ds_512),
        (
            [
                STEP5_VISION_512_MERGED_REL_L2_TOL,
                STEP5_VISION_512_MERGED_REL_MAX_ABS_TOL,
            ],
            STEP5_VISION_512_DS_REL_L2_TOLS,
        ),
    )?;
    let (bad_vis_out, _) = tower.encode_with_controls(
        &dev,
        &[grid_512],
        &pv_512,
        &VisionOptions {
            shift_deepstack_taps: true,
        },
    )?;
    let mut vision_controls = Vec::with_capacity(3);
    for (k, &tol) in STEP5_VISION_512_DS_REL_L2_TOLS.iter().enumerate() {
        let m = metrics(&bad_vis_out.deepstack[k], &want_ds_512[k])?;
        vision_controls.push(record_control(
            "TPU_STEP5_CONTROL",
            format!("vision_shift_deepstack_tap_{k}"),
            &m,
            tol,
            STEP5_CONTROL_MIN_MULT,
        ));
    }

    let vis_mm = open_st_mmap(&fixtures.join("vision_1280x1024_ref.safetensors"))?;
    let vis_st = SafeTensors::deserialize(&vis_mm)?;
    let pv_a = st_read_f32(&vis_st, "pixel_values_f32", &[5120, 1536])?;
    let want_merged = st_read_bf16(&vis_st, "merged_bf16", &[1280, 5120])?;
    let want_ds: Vec<Vec<bf16>> = (0..3)
        .map(|k| st_read_bf16(&vis_st, &format!("deepstack_{k}_bf16"), &[1280, 5120]))
        .collect::<Result<Vec<_>>>()?;
    let grid_1280 = ImageGrid { t: 1, h: 64, w: 80 };
    let (vis_a_out, vis_rep) = tower.encode(&dev, &[grid_1280], &pv_a)?;
    let (vis_b_out, _) = tower.encode(&dev, &[grid_1280], &ref_b_packed.pixel_values)?;
    drop(tower);
    let (_, vision_hbm_ok) = check_hbm_release(&dev, vis_hbm_before, HBM_RELEASE_SLACK_BYTES)?;
    let vision_1280 = check_vision_case(
        "1280x1024",
        &vis_a_out,
        vis_rep,
        (&want_merged, &want_ds),
        (
            [
                STEP5_VISION_1280_MERGED_REL_L2_TOL,
                STEP5_VISION_1280_MERGED_REL_MAX_ABS_TOL,
            ],
            STEP5_VISION_1280_DS_REL_L2_TOLS,
        ),
    )?;
    let vision_pass = vision_512.passed
        && vision_1280.passed
        && vision_controls.iter().all(|c| c.failed_as_required)
        && vision_hbm_ok;

    // Stage 5.3: Multimodal conditioner (pre-registered [731] bulk/outlier partition + disable_deepstack).
    let cond_mm = open_st_mmap(&fixtures.join("cond_edit_1280x1024_ref.safetensors"))?;
    let cond_st = SafeTensors::deserialize(&cond_mm)?;
    let seq_len = 1300usize;
    let token_ids = st_read_i32_as_u32(&cond_st, "token_ids_i32", &[seq_len])?;
    let mm_types = st_read_i32_as_u8(&cond_st, "mm_token_type_ids_i32", &[seq_len])?;
    let ref_pos_ids = st_read_i32(&cond_st, "position_ids_i32", &[3, seq_len])?;
    let text_tags = st_read_u8(&cond_st, "text_tags_u8", &[seq_len])?;
    let cond_ref_bf16 = st_read_bf16(&cond_st, "hidden_states_50_bf16", &[seq_len, 5120])?;

    let mm_in = MultimodalInput {
        input_ids: &token_ids,
        modality_ids: &mm_types,
        pixel_values: &pv_a,
        grids: &[grid_1280],
        audio: &[],
    };
    let pos_plan = mm_in.validate(&text_spec, seq_len)?;
    let axes = pos_plan.axes();
    let mrope_exact_match =
        (0..3).all(|ax| axes[ax] == &ref_pos_ids[ax * seq_len..(ax + 1) * seq_len]);

    let cond_hbm_before = dev.memory_stats()?.bytes_in_use;
    let mut cond = TpuConditioner::load(&dev, &model)?;
    let (cond_iso, cond_iso_rep) = cond.encode_multimodal(
        &dev,
        &MultimodalConditionerInput {
            token_ids: &token_ids,
            pos_plan: &pos_plan,
            merged_vision: &want_merged,
            deepstack: &want_ds,
        },
    )?;
    let (cond_nods, _) = cond.encode_multimodal_with_controls(
        &dev,
        &MultimodalConditionerInput {
            token_ids: &token_ids,
            pos_plan: &pos_plan,
            merged_vision: &want_merged,
            deepstack: &want_ds,
        },
        &ConditionerOptions {
            disable_causal_mask: false,
            disable_deepstack: true,
        },
    )?;
    let (cond_e2e_a, _) = cond.encode_multimodal(
        &dev,
        &MultimodalConditionerInput {
            token_ids: &token_ids,
            pos_plan: &pos_plan,
            merged_vision: &vis_a_out.merged,
            deepstack: &vis_a_out.deepstack,
        },
    )?;
    let (cond_e2e_b, _) = cond.encode_multimodal(
        &dev,
        &MultimodalConditionerInput {
            token_ids: &token_ids,
            pos_plan: &pos_plan,
            merged_vision: &vis_b_out.merged,
            deepstack: &vis_b_out.deepstack,
        },
    )?;
    drop(cond);
    let (_, cond_hbm_ok) = check_hbm_release(&dev, cond_hbm_before, HBM_RELEASE_SLACK_BYTES)?;

    let (bulk_metrics, outlier_metrics) = metrics_partitioned_bf16(
        &cond_iso,
        &cond_ref_bf16,
        seq_len,
        5120,
        &[STEP5_COND_OUTLIER_CHANNEL],
    )?;
    let (nods_bulk_m, nods_out_m) = metrics_partitioned_bf16(
        &cond_nods,
        &cond_ref_bf16,
        seq_len,
        5120,
        &[STEP5_COND_OUTLIER_CHANNEL],
    )?;
    let deepstack_off_bulk_control = record_control(
        "TPU_STEP5_CONTROL",
        "cond_disable_deepstack_bulk_ex731",
        &nods_bulk_m,
        STEP5_COND_BULK_REL_L2_TOL,
        STEP5_CONTROL_MIN_MULT,
    );
    let deepstack_off_outlier_control = record_control(
        "TPU_STEP5_CONTROL",
        "cond_disable_deepstack_outlier_731",
        &nods_out_m,
        STEP5_COND_OUTLIER_REL_L2_TOL,
        STEP5_CONTROL_MIN_MULT,
    );
    let cond_pass = mrope_exact_match
        && bulk_metrics.within_rel(STEP5_COND_BULK_REL_L2_TOL, STEP5_COND_BULK_REL_MAX_ABS_TOL)
        && outlier_metrics.within_rel(
            STEP5_COND_OUTLIER_REL_L2_TOL,
            STEP5_COND_OUTLIER_REL_MAX_ABS_TOL,
        )
        && deepstack_off_bulk_control.failed_as_required
        && deepstack_off_outlier_control.failed_as_required
        && cond_hbm_ok;
    println!(
        "TPU_STEP5B_STAGE53_COND mrope_exact={mrope_exact_match} bulk={:.4e} out731={:.4e} nods_bulk={:.4e}({:.2}x) nods_out731={:.4e}({:.2}x) hbm_ok={cond_hbm_ok} pass={cond_pass}",
        bulk_metrics.rel_l2,
        outlier_metrics.rel_l2,
        deepstack_off_bulk_control.rel_l2,
        deepstack_off_bulk_control.rel_l2 / STEP5_COND_BULK_REL_L2_TOL,
        deepstack_off_outlier_control.rel_l2,
        deepstack_off_outlier_control.rel_l2 / STEP5_COND_OUTLIER_REL_L2_TOL,
    );
    let conditioner = Step5CondReport {
        mrope_exact_match,
        iso_report: cond_iso_rep,
        bulk_metrics,
        outlier_metrics,
        deepstack_off_bulk_control,
        deepstack_off_outlier_control,
        hbm_ok: cond_hbm_ok,
        passed: cond_pass,
    };

    // Stage 5.4: Edit DiT + VAE decode + composed E2E + two-media ref_b.
    let dit_mm = open_st_mmap(&fixtures.join("dit_edit_1024x512_ref.safetensors"))?;
    let dit_st = SafeTensors::deserialize(&dit_mm)?;
    let canvas_ref = st_read_f32(&dit_st, "canvas_bf16_f32", &[512, 1024, 3])?;
    let rgb8_ref = image_rgb8(&canvas_ref, [512, 1024], [512, 1024])?;
    let edit_inp = Step5EditInputs {
        ref_lat_a,
        ref_lat_b,
        ref_mix_noise: st_read_f32(&dit_st, "ref_mix_noise_f32", &[24, 64, 80])?,
        ref_patch_rows_ref: st_read_f32(&dit_st, "ref_patch_rows_f32", &[1280, 96])?,
        tgt_init_rows: st_read_f32(&dit_st, "tgt_init_rows_f32", &[512, 96])?,
        step0_vel_ref: st_read_f32(&dit_st, "step0_vel_bf16_f32", &[1792, 96])?,
        final_tgt_rows_ref: st_read_f32(&dit_st, "final_tgt_rows_bf16_f32", &[512, 96])?,
        final_tgt_lat_ref: st_read_f32(&dit_st, "final_tgt_latent_bf16_f32", &[24, 32, 64])?,
        canvas_ref,
        rgb8_ref,
        text_tags,
        cond_ref_bf16,
        cond_e2e_a,
        cond_e2e_b,
    };
    let dit_and_e2e = run_step5b_dit_and_e2e(&dev, &model, &spec, &edit_inp, out_dir.as_deref())?;

    let overall_pass =
        ops.passed && vae_enc_pass && vision_pass && conditioner.passed && dit_and_e2e.passed;
    let summary = Step5bSummary {
        device: dev.attributes.clone(),
        ops,
        vae_enc_512,
        vae_enc_1280,
        vae_enc_controls,
        vae_enc_hbm_ok,
        vision_512,
        vision_1280,
        vision_controls,
        vision_hbm_ok,
        conditioner,
        dit_and_e2e,
        passed: overall_pass,
    };
    write_json_summary(out_dir.as_deref(), "tpu-step5b-summary.json", &summary)?;
    println!(
        "TPU_STEP5B_RESULT overall_pass={overall_pass} ops={} vae_enc={vae_enc_pass} vision={vision_pass} cond={} dit_e2e={}",
        summary.ops.passed, summary.conditioner.passed, summary.dit_and_e2e.passed,
    );
    ensure!(
        overall_pass,
        "TPU Step 5 H3-Image edit full pipeline gate failed"
    );
    Ok(())
}
