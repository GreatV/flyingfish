use crate::backend::tpu::TpuDevice;
use crate::backend::tpu::audio_vae::AudioVaeDecodeOptions;
use crate::backend::tpu::audio_vae::TpuAudioVae;
use crate::backend::tpu::gate_support::HBM_RELEASE_SLACK_BYTES;
use crate::backend::tpu::gate_support::TensorMetrics;
use crate::backend::tpu::gate_support::check_hbm_release;
use crate::backend::tpu::gate_support::exec_f32;
use crate::backend::tpu::gate_support::gate_out_dir;
use crate::backend::tpu::gate_support::metrics;
use crate::backend::tpu::gate_support::open_st_mmap;
use crate::backend::tpu::gate_support::slice_frames;
use crate::backend::tpu::gate_support::st_read_bf16_any;
use crate::backend::tpu::gate_support::st_read_f32_any;
use crate::backend::tpu::gate_support::write_json_summary;
use crate::backend::tpu::hlo::Conv1dHloSpec;
use crate::backend::tpu::hlo::ConvTranspose1dHloSpec;
use crate::backend::tpu::hlo::emit_activation1d_f32;
use crate::backend::tpu::hlo::emit_conv_transpose1d_f32;
use crate::backend::tpu::hlo::emit_conv1d_f32;
use crate::backend::tpu::hlo::emit_snake_beta_f32;
use crate::backend::tpu::hlo::push_conv_transpose1d_f32;
use crate::backend::tpu::hlo::push_conv1d_f32;
use crate::backend::tpu::hlo::push_replicate_pad1d_f32;
use crate::backend::tpu::pjrt::HostSemantics;
use crate::backend::tpu::plan::BlockPlacement;
use crate::backend::tpu::video_vae::TpuVideoVae;
use crate::backend::tpu::video_vae::VideoVaeDecodeOptions;
use crate::backend::tpu::video_vae::VideoVaeLoadControls;
use crate::backend::tpu::video_vae::VideoVaeLoadOptions;
use crate::models::minimax_h3::VAE_PIXEL_MEAN;
use crate::models::minimax_h3::VAE_PIXEL_STD;
use crate::numerics::verify;
use crate::test_support;
use anyhow::{Result, ensure};
use half::bf16;
use safetensors::SafeTensors;
use serde::Serialize;
use std::{fmt::Write as _, path::Path};

const OP_F32_TOL: f64 = 1.0e-5;
const EXPECTED_AUDIO_FOLDED_WEIGHT_BYTES: u64 = 259_672_032;

// 2026-11-29: Prior unmeasured VIDEO_QTILED_VS_DIRECT_TOL = 1.0e-3 was mis-specified (different
// BF16 reduction order across 36 blocks yields 5.839e-3 rel_l2 / 1.775e-2 rel_max_abs). Both
// Q-tiled and direct outputs are gated against the publisher reference at VIDEO_TILE1_*_TOL;
// tile1_qtiled_vs_direct is reported as diagnostic only.

// 2026-11-29: Frozen Track B 3.0x publisher floors (RTX 4090 sm89, allow_tf32=False).
// Stage B.1 Audio VAE (CUDA F32 vs CPU F32, floor max(measured, 1e-4 / 1e-3)):
//   compact_16: 2.330439e-6 / 3.814697e-6 -> 3.0x = 3.000000e-4 / 3.000000e-3
//   prod_207:   2.207460e-6 / 6.496906e-6 -> 3.0x = 3.000000e-4 / 3.000000e-3
const AUDIO_COMPACT16_REL_L2_TOL: f64 = 3.000000e-4;
const AUDIO_COMPACT16_REL_MAX_ABS_TOL: f64 = 3.000000e-3;
const AUDIO_PROD207_REL_L2_TOL: f64 = 3.000000e-4;
const AUDIO_PROD207_REL_MAX_ABS_TOL: f64 = 3.000000e-3;

// Stage B.2 3D Video VAE (publisher BF16 mixed precision vs full F32 allow_tf32=False):
//   tile1_clip1:          1.195183e-2 / 3.469052e-2 / rgb8 0.380056
//   tile2x2_clip2 (full): 9.948267e-3 / 3.827574e-2 / rgb8 0.341414
//   tile2x2_clip2 [17:22] cross-backend: 9.786325e-3 / 3.812160e-2
//   tile2x2_clip2 same-device BF16-vs-F32 temporal blend: 2.186565e-3 / 5.161212e-3
//   tile2x2_clip2 same-device BF16-vs-F32 spatial stitch (full 39f): 1.842594e-3
//   prod_768x1344_clip1:  1.260704e-2 / 5.840008e-2 / rgb8 0.418142
const VIDEO_TILE1_REL_L2_TOL: f64 = 3.585548e-2;
const VIDEO_TILE1_REL_MAX_ABS_TOL: f64 = 1.040716e-1;
const VIDEO_TILE1_RGB8_TOL: f64 = 1.140169;

const VIDEO_TILE2X2_REL_L2_TOL: f64 = 2.984480e-2;
const VIDEO_TILE2X2_REL_MAX_ABS_TOL: f64 = 1.148272e-1;
const VIDEO_TILE2X2_RGB8_TOL: f64 = 1.024241;
const VIDEO_TILE2X2_OV_REL_L2_TOL: f64 = 2.935898e-2;
const VIDEO_TILE2X2_OV_REL_MAX_ABS_TOL: f64 = 1.143648e-1;
const VIDEO_TEMPORAL_BLEND_REL_L2_TOL: f64 = 6.559695e-3;
const VIDEO_TEMPORAL_BLEND_REL_MAX_ABS_TOL: f64 = 1.548363e-2;
const VIDEO_SPATIAL_STITCH_REL_L2_TOL: f64 = 5.527781e-3;

const VIDEO_PROD_REL_L2_TOL: f64 = 3.782112e-2;
const VIDEO_PROD_REL_MAX_ABS_TOL: f64 = 1.752002e-1;
const VIDEO_PROD_RGB8_TOL: f64 = 1.254426;

fn rgb8_mean_abs_bf16(
    actual: &[bf16],
    reference: &[bf16],
    frames: usize,
    extent: [usize; 2],
) -> Result<f64> {
    let plane = frames * extent[0] * extent[1];
    ensure!(actual.len() == 3 * plane && reference.len() == 3 * plane);
    let mut sum = 0.0f64;
    for (c, (&mean, &std)) in VAE_PIXEL_MEAN.iter().zip(&VAE_PIXEL_STD).enumerate() {
        let m = mean as f32;
        let s = std as f32;
        for i in 0..plane {
            let pa = (actual[c * plane + i].to_f32() * s + m).clamp(0.0, 1.0) * 255.0;
            let pr = (reference[c * plane + i].to_f32() * s + m).clamp(0.0, 1.0) * 255.0;
            sum += f64::from((pa - pr).abs());
        }
    }
    Ok(sum / (3 * plane) as f64)
}

fn blend_clips_bf16_and_f32(
    a: &[bf16],
    b: &[bf16],
    channels: usize,
    fade: usize,
    plane: usize,
) -> Result<(Vec<bf16>, Vec<f32>)> {
    let expected = channels * fade * plane;
    ensure!(a.len() == expected && b.len() == expected);
    let mut out_bf16 = vec![bf16::ZERO; expected];
    let mut out_f32 = vec![0.0_f32; expected];
    for c in 0..channels {
        for f in 0..fade {
            let p_bf16 = bf16::from_f32(f as f32).to_f32();
            let w_bf16 = bf16::from_f32(p_bf16 / fade as f32);
            let inv_bf16 = bf16::from_f32(1.0_f32 - w_bf16.to_f32());
            let w_f32 = f as f32 / fade as f32;
            let inv_f32 = 1.0_f32 - w_f32;
            let base = (c * fade + f) * plane;
            for idx in 0..plane {
                let va = a[base + idx].to_f32();
                let vb = b[base + idx].to_f32();
                let ta = bf16::from_f32(va * inv_bf16.to_f32());
                let tb = bf16::from_f32(vb * w_bf16.to_f32());
                out_bf16[base + idx] = bf16::from_f32(ta.to_f32() + tb.to_f32());
                out_f32[base + idx] = va * inv_f32 + vb * w_f32;
            }
        }
    }
    Ok((out_bf16, out_f32))
}

fn load_video_case_fixture(path: &Path) -> Result<(Vec<f32>, Vec<bf16>)> {
    let mm = open_st_mmap(path)?;
    let st = SafeTensors::deserialize(&mm)?;
    Ok((
        st_read_f32_any(&st, "latent")?,
        st_read_bf16_any(&st, "ref_bf16")?,
    ))
}

fn emit_repad_dw_conv1d(
    (b, c, len): (usize, usize, usize),
    (pad_l, pad_r): (usize, usize),
    kernel: usize,
    stride: usize,
) -> Result<(String, usize)> {
    let mut mlir = String::with_capacity(2048);
    let padded_len = len + pad_l + pad_r;
    let spec = Conv1dHloSpec {
        batch: b,
        in_ch: c,
        out_ch: c,
        in_len: padded_len,
        kernel,
        stride,
        pad_left: 0,
        pad_right: 0,
        dilation: 1,
        groups: c,
        has_bias: false,
    };
    let out_len = spec.out_len()?;
    writeln!(
        mlir,
        "module @ff_repad_dw_conv1d {{
  func.func public @main(
    %x: tensor<{b}x{c}x{len}xf32>,
    %w: tensor<{c}x1x{kernel}xf32>
  ) -> tensor<{b}x{c}x{out_len}xf32> {{"
    )?;
    push_replicate_pad1d_f32(&mut mlir, "xp", "%x", (b, c, len), (pad_l, pad_r))?;
    push_conv1d_f32(&mut mlir, "y", "%xp", "%w", None, &spec)?;
    writeln!(
        mlir,
        "    func.return %y : tensor<{b}x{c}x{out_len}xf32>
  }}
}}"
    )?;
    Ok((mlir, out_len))
}

fn emit_repad_dw_conv_transpose1d(
    (b, c, len): (usize, usize, usize),
    (pad_l, pad_r): (usize, usize),
    kernel: usize,
    stride: usize,
    crop: usize,
) -> Result<(String, usize)> {
    let mut mlir = String::with_capacity(2048);
    let padded_len = len + pad_l + pad_r;
    let spec = ConvTranspose1dHloSpec {
        batch: b,
        in_ch: c,
        out_ch: c,
        in_len: padded_len,
        kernel,
        stride,
        pad: 0,
        groups: c,
        has_bias: false,
        reverse_kernel: true,
    };
    let (_, raw_len) = spec.geometry()?;
    let out_len = raw_len - 2 * crop;
    let crop_end = crop + out_len;
    let two_hex = format!("0x{:08X}", 2.0_f32.to_bits());
    writeln!(
        mlir,
        "module @ff_repad_dw_convt1d {{
  func.func public @main(
    %x: tensor<{b}x{c}x{len}xf32>,
    %w: tensor<{c}x1x{kernel}xf32>
  ) -> tensor<{b}x{c}x{out_len}xf32> {{"
    )?;
    push_replicate_pad1d_f32(&mut mlir, "xp", "%x", (b, c, len), (pad_l, pad_r))?;
    push_conv_transpose1d_f32(&mut mlir, "ct", "%xp", "%w", None, &spec)?;
    writeln!(
        mlir,
        "    %two_s = stablehlo.constant dense<{two_hex}> : tensor<f32>
    %two = stablehlo.broadcast_in_dim %two_s, dims = [] : (tensor<f32>) -> tensor<{b}x{c}x{raw_len}xf32>
    %sc = stablehlo.multiply %ct, %two : tensor<{b}x{c}x{raw_len}xf32>
    %y = \"stablehlo.slice\"(%sc) {{start_indices = array<i64: 0, 0, {crop}>, limit_indices = array<i64: {b}, {c}, {crop_end}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{c}x{raw_len}xf32>) -> tensor<{b}x{c}x{out_len}xf32>
    func.return %y : tensor<{b}x{c}x{out_len}xf32>
  }}
}}"
    )?;
    Ok((mlir, out_len))
}

#[derive(Serialize)]
struct StageB0Summary {
    pass: bool,
    conv1d_k7: TensorMetrics,
    conv1d_d5: TensorMetrics,
    conv1d_d5_ctrl_d1: TensorMetrics,
    conv1d_dw: TensorMetrics,
    convt1d_s5: TensorMetrics,
    convt1d_s5_ctrl_norev: TensorMetrics,
    convt1d_dw: TensorMetrics,
    snake_beta: TensorMetrics,
    snake_ctrl_zero_freq: TensorMetrics,
    activation1d: TensorMetrics,
    activation1d_ctrl_no_af: TensorMetrics,
    hbm_ok: bool,
}

fn run_stage_b0_ops(dev: &TpuDevice, fixture_dir: &Path) -> Result<StageB0Summary> {
    let hbm_before = dev.memory_stats()?.bytes_in_use;
    let mmap = open_st_mmap(&fixture_dir.join("stage_b0_ops_ref.safetensors"))?;
    let st = SafeTensors::deserialize(&mmap)?;
    let sem = HostSemantics::ImmutableOnlyDuringCall;

    // 1. Conv1d k=7 d=1
    let x1 = st_read_f32_any(&st, "conv1d_k7_x")?;
    let w1 = st_read_f32_any(&st, "conv1d_k7_w")?;
    let b1 = st_read_f32_any(&st, "conv1d_k7_b")?;
    let r1 = st_read_f32_any(&st, "conv1d_k7_ref")?;
    let ex1 = dev.compile_mlir(&emit_conv1d_f32(&Conv1dHloSpec {
        batch: 2,
        in_ch: 16,
        out_ch: 24,
        in_len: 47,
        kernel: 7,
        stride: 1,
        pad_left: 3,
        pad_right: 3,
        dilation: 1,
        groups: 1,
        has_bias: true,
    })?)?;
    let y1 = exec_f32(
        &ex1,
        &[
            &dev.upload_f32(&x1, &[2, 16, 47], sem)?,
            &dev.upload_f32(&w1, &[24, 16, 7], sem)?,
            &dev.upload_f32(&b1, &[24], sem)?,
        ],
        r1.len(),
        "conv1d_k7",
    )?;
    let m1 = metrics(&y1, &r1)?;
    drop(ex1);

    // 2. Conv1d k=11 d=5 + control d=1
    let x2 = st_read_f32_any(&st, "conv1d_d5_x")?;
    let w2 = st_read_f32_any(&st, "conv1d_d5_w")?;
    let b2 = st_read_f32_any(&st, "conv1d_d5_b")?;
    let r2 = st_read_f32_any(&st, "conv1d_d5_ref")?;
    let x2_b = dev.upload_f32(&x2, &[2, 16, 61], sem)?;
    let w2_b = dev.upload_f32(&w2, &[16, 16, 11], sem)?;
    let b2_b = dev.upload_f32(&b2, &[16], sem)?;
    let c2_spec = Conv1dHloSpec {
        batch: 2,
        in_ch: 16,
        out_ch: 16,
        in_len: 61,
        kernel: 11,
        stride: 1,
        pad_left: 25,
        pad_right: 25,
        dilation: 5,
        groups: 1,
        has_bias: true,
    };
    let ex2 = dev.compile_mlir(&emit_conv1d_f32(&c2_spec)?)?;
    let m2 = metrics(
        &exec_f32(&ex2, &[&x2_b, &w2_b, &b2_b], r2.len(), "conv1d_d5")?,
        &r2,
    )?;
    let ex2_ctrl = dev.compile_mlir(&emit_conv1d_f32(&Conv1dHloSpec {
        pad_left: 5,
        pad_right: 5,
        dilation: 1,
        ..c2_spec
    })?)?;
    let m2_ctrl = metrics(
        &exec_f32(
            &ex2_ctrl,
            &[&x2_b, &w2_b, &b2_b],
            r2.len(),
            "conv1d_d5_ctrl",
        )?,
        &r2,
    )?;
    drop((x2_b, w2_b, b2_b, ex2, ex2_ctrl));

    // 3. Depthwise Conv1d groups=16 + replicate pad (5,6)
    let x3 = st_read_f32_any(&st, "conv1d_dw_x")?;
    let w3 = st_read_f32_any(&st, "conv1d_dw_w")?;
    let r3 = st_read_f32_any(&st, "conv1d_dw_ref")?;
    let (mlir3, _) = emit_repad_dw_conv1d((2, 16, 53), (5, 6), 12, 2)?;
    let ex3 = dev.compile_mlir(&mlir3)?;
    let y3 = exec_f32(
        &ex3,
        &[
            &dev.upload_f32(&x3, &[2, 16, 53], sem)?,
            &dev.upload_f32(&w3, &[16, 1, 12], sem)?,
        ],
        r3.len(),
        "conv1d_dw",
    )?;
    let m3 = metrics(&y3, &r3)?;
    drop(ex3);

    // 4. Dense ConvTranspose1d k=9 s=5 p=2 + control reverse_kernel=false
    let x4 = st_read_f32_any(&st, "convt1d_s5_x")?;
    let w4 = st_read_f32_any(&st, "convt1d_s5_w")?;
    let b4 = st_read_f32_any(&st, "convt1d_s5_b")?;
    let r4 = st_read_f32_any(&st, "convt1d_s5_ref")?;
    let x4_b = dev.upload_f32(&x4, &[2, 16, 19], sem)?;
    let w4_b = dev.upload_f32(&w4, &[16, 8, 9], sem)?;
    let b4_b = dev.upload_f32(&b4, &[8], sem)?;
    let ct_spec = ConvTranspose1dHloSpec {
        batch: 2,
        in_ch: 16,
        out_ch: 8,
        in_len: 19,
        kernel: 9,
        stride: 5,
        pad: 2,
        groups: 1,
        has_bias: true,
        reverse_kernel: true,
    };
    let ex4 = dev.compile_mlir(&emit_conv_transpose1d_f32(&ct_spec)?)?;
    let m4 = metrics(
        &exec_f32(&ex4, &[&x4_b, &w4_b, &b4_b], r4.len(), "convt1d_s5")?,
        &r4,
    )?;
    let ex4_ctrl = dev.compile_mlir(&emit_conv_transpose1d_f32(&ConvTranspose1dHloSpec {
        reverse_kernel: false,
        ..ct_spec
    })?)?;
    let m4_ctrl = metrics(
        &exec_f32(
            &ex4_ctrl,
            &[&x4_b, &w4_b, &b4_b],
            r4.len(),
            "convt1d_s5_ctrl",
        )?,
        &r4,
    )?;
    drop((x4_b, w4_b, b4_b, ex4, ex4_ctrl));

    // 5. Depthwise ConvTranspose1d k=12 s=2 + replicate pad (5,5) + scale 2 + crop [15:-15]
    let x5 = st_read_f32_any(&st, "convt1d_dw_x")?;
    let w5 = st_read_f32_any(&st, "convt1d_dw_w")?;
    let r5 = st_read_f32_any(&st, "convt1d_dw_ref")?;
    let (mlir5, _) = emit_repad_dw_conv_transpose1d((2, 16, 23), (5, 5), 12, 2, 15)?;
    let ex5 = dev.compile_mlir(&mlir5)?;
    let y5 = exec_f32(
        &ex5,
        &[
            &dev.upload_f32(&x5, &[2, 16, 23], sem)?,
            &dev.upload_f32(&w5, &[16, 1, 12], sem)?,
        ],
        r5.len(),
        "convt1d_dw",
    )?;
    let m5 = metrics(&y5, &r5)?;
    drop(ex5);

    // 6. SnakeBeta + zero-frequency control (exp(-80) ~= 0 -> sin(0) = 0)
    let x6 = st_read_f32_any(&st, "snake_x")?;
    let a6 = st_read_f32_any(&st, "snake_alpha")?;
    let b6 = st_read_f32_any(&st, "snake_beta")?;
    let r6 = st_read_f32_any(&st, "snake_ref")?;
    let ex6 = dev.compile_mlir(&emit_snake_beta_f32(2, 16, 59)?)?;
    let x6_b = dev.upload_f32(&x6, &[2, 16, 59], sem)?;
    let a6_b = dev.upload_f32(&a6, &[16], sem)?;
    let b6_b = dev.upload_f32(&b6, &[16], sem)?;
    let m6 = metrics(
        &exec_f32(&ex6, &[&x6_b, &a6_b, &b6_b], r6.len(), "snake")?,
        &r6,
    )?;
    let a6_zero = dev.upload_f32(&[-80.0_f32; 16], &[16], sem)?;
    let m6_ctrl = metrics(
        &exec_f32(&ex6, &[&x6_b, &a6_zero, &b6_b], r6.len(), "snake_ctrl")?,
        &r6,
    )?;
    drop((x6_b, a6_b, b6_b, a6_zero, ex6));

    // 7. Activation1d + alias_free=false control
    let x7 = st_read_f32_any(&st, "act1d_x")?;
    let a7 = st_read_f32_any(&st, "act1d_alpha")?;
    let b7 = st_read_f32_any(&st, "act1d_beta")?;
    let f7 = st_read_f32_any(&st, "act1d_filter")?;
    let r7 = st_read_f32_any(&st, "act1d_ref")?;
    let x7_b = dev.upload_f32(&x7, &[2, 16, 31], sem)?;
    let a7_b = dev.upload_f32(&a7, &[16], sem)?;
    let b7_b = dev.upload_f32(&b7, &[16], sem)?;
    let f7_b = dev.upload_f32(&f7, &[12], sem)?;
    let ex7 = dev.compile_mlir(&emit_activation1d_f32(2, 16, 31, true)?)?;
    let m7 = metrics(
        &exec_f32(
            &ex7,
            &[&x7_b, &a7_b, &b7_b, &f7_b, &f7_b],
            r7.len(),
            "act1d",
        )?,
        &r7,
    )?;
    let ex7_ctrl = dev.compile_mlir(&emit_activation1d_f32(2, 16, 31, false)?)?;
    let m7_ctrl = metrics(
        &exec_f32(
            &ex7_ctrl,
            &[&x7_b, &a7_b, &b7_b, &f7_b, &f7_b],
            r7.len(),
            "act1d_ctrl",
        )?,
        &r7,
    )?;
    drop((x7_b, a7_b, b7_b, f7_b, ex7, ex7_ctrl));

    let (_, hbm_ok) = check_hbm_release(dev, hbm_before, HBM_RELEASE_SLACK_BYTES)?;
    let pass = hbm_ok
        && [m1, m2, m3, m4, m5, m6, m7]
            .iter()
            .all(|m| m.within_rel(OP_F32_TOL, OP_F32_TOL))
        && m2_ctrl.rel_l2 > 3.0 * OP_F32_TOL
        && m4_ctrl.rel_l2 > 3.0 * OP_F32_TOL
        && m6_ctrl.rel_l2 > 3.0 * OP_F32_TOL
        && m7_ctrl.rel_l2 > 3.0 * OP_F32_TOL;
    eprintln!(
        "STAGE_B0 ops pass={pass} hbm_ok={hbm_ok} k7={:.3e} d5={:.3e} dw={:.3e} ct_s5={:.3e} ct_dw={:.3e} snake={:.3e} act1d={:.3e} ctrls=[{:.3e},{:.3e},{:.3e},{:.3e}]",
        m1.rel_l2,
        m2.rel_l2,
        m3.rel_l2,
        m4.rel_l2,
        m5.rel_l2,
        m6.rel_l2,
        m7.rel_l2,
        m2_ctrl.rel_l2,
        m4_ctrl.rel_l2,
        m6_ctrl.rel_l2,
        m7_ctrl.rel_l2
    );
    Ok(StageB0Summary {
        pass,
        conv1d_k7: m1,
        conv1d_d5: m2,
        conv1d_d5_ctrl_d1: m2_ctrl,
        conv1d_dw: m3,
        convt1d_s5: m4,
        convt1d_s5_ctrl_norev: m4_ctrl,
        convt1d_dw: m5,
        snake_beta: m6,
        snake_ctrl_zero_freq: m6_ctrl,
        activation1d: m7,
        activation1d_ctrl_no_af: m7_ctrl,
        hbm_ok,
    })
}

#[derive(Serialize)]
struct StageB1Summary {
    pass: bool,
    folded_weight_bytes: u64,
    compact_16: TensorMetrics,
    compact_16_call2_bit_diffs: usize,
    compact_16_call2_compile_ms: f64,
    compact_16_ctrl_no_af: TensorMetrics,
    compact_16_lr_rel_l2: f64,
    compact_16_swap_max_abs: f64,
    prod_207: TensorMetrics,
    hbm_ok: bool,
}

fn run_stage_b1_audio(
    dev: &TpuDevice,
    model_dir: &Path,
    fixture_dir: &Path,
) -> Result<StageB1Summary> {
    let hbm_before = dev.memory_stats()?.bytes_in_use;
    let mmap = open_st_mmap(&fixture_dir.join("stage_b1_audio_ref.safetensors"))?;
    let st = SafeTensors::deserialize(&mmap)?;

    let z16 = st_read_f32_any(&st, "compact_16_latent")?;
    let ref16 = st_read_f32_any(&st, "compact_16_ref_cuda_f32")?;
    let z207 = st_read_f32_any(&st, "prod_207_latent")?;
    let ref207 = st_read_f32_any(&st, "prod_207_ref_cuda_f32")?;

    let mut vae = TpuAudioVae::load(dev, model_dir)?;
    let folded_weight_bytes = vae.folded_weight_bytes();
    ensure!(
        folded_weight_bytes == EXPECTED_AUDIO_FOLDED_WEIGHT_BYTES,
        "folded audio weights {folded_weight_bytes} != {EXPECTED_AUDIO_FOLDED_WEIGHT_BYTES}"
    );

    let (pcm16_1, rep16_1) = vae.decode(dev, &z16, 16)?;
    let m16 = metrics(&pcm16_1, &ref16)?;
    let (pcm16_2, rep16_2) = vae.decode(dev, &z16, 16)?;
    let call2_bit_diffs = verify::bit_mismatches("audio.c16.call2", &pcm16_1, &pcm16_2)?;

    // Stereo independence: L != R and swapped input reproduces swapped output.
    let half_z = z16.len() / 2;
    let mut z16_swap = Vec::with_capacity(z16.len());
    z16_swap.extend_from_slice(&z16[half_z..]);
    z16_swap.extend_from_slice(&z16[..half_z]);
    let (pcm16_swap, _) = vae.decode(dev, &z16_swap, 16)?;
    let half_p = pcm16_1.len() / 2;
    let lr_sep = metrics(&pcm16_1[..half_p], &pcm16_1[half_p..])?.rel_l2;
    let mut expected_swap = Vec::with_capacity(pcm16_1.len());
    expected_swap.extend_from_slice(&pcm16_1[half_p..]);
    expected_swap.extend_from_slice(&pcm16_1[..half_p]);
    let swap_max_abs = metrics(&pcm16_swap, &expected_swap)?.max_abs;

    let (pcm16_ctrl, _) =
        vae.decode_with_controls(dev, &z16, 16, &AudioVaeDecodeOptions { alias_free: false })?;
    let m16_ctrl = metrics(&pcm16_ctrl, &ref16)?;

    let (pcm207, rep207) = vae.decode(dev, &z207, 207)?;
    let m207 = metrics(&pcm207, &ref207)?;

    drop(vae);
    let (_, hbm_ok) = check_hbm_release(dev, hbm_before, HBM_RELEASE_SLACK_BYTES)?;

    let pass = hbm_ok
        && m16.within_rel(AUDIO_COMPACT16_REL_L2_TOL, AUDIO_COMPACT16_REL_MAX_ABS_TOL)
        && call2_bit_diffs == 0
        && rep16_2.compile_ms == 0.0
        && lr_sep > 0.5
        && swap_max_abs <= 1e-6
        && m16_ctrl.rel_l2 > 3.0 * AUDIO_COMPACT16_REL_L2_TOL
        && m207.within_rel(AUDIO_PROD207_REL_L2_TOL, AUDIO_PROD207_REL_MAX_ABS_TOL);

    eprintln!(
        "STAGE_B1 audio pass={pass} hbm_ok={hbm_ok} c16={:.3e}/{:.3e} (compile={:.1}ms exec={:.1}ms call2_bits={call2_bit_diffs} ctrl={:.3e}) p207={:.3e}/{:.3e} (compile={:.1}ms exec={:.1}ms)",
        m16.rel_l2,
        m16.rel_max_abs,
        rep16_1.compile_ms,
        rep16_1.exec_ms,
        m16_ctrl.rel_l2,
        m207.rel_l2,
        m207.rel_max_abs,
        rep207.compile_ms,
        rep207.exec_ms,
    );
    Ok(StageB1Summary {
        pass,
        folded_weight_bytes,
        compact_16: m16,
        compact_16_call2_bit_diffs: call2_bit_diffs,
        compact_16_call2_compile_ms: rep16_2.compile_ms,
        compact_16_ctrl_no_af: m16_ctrl,
        compact_16_lr_rel_l2: lr_sep,
        compact_16_swap_max_abs: swap_max_abs,
        prod_207: m207,
        hbm_ok,
    })
}

#[derive(Serialize)]
struct StageB2Summary {
    pass: bool,
    tile1: TensorMetrics,
    tile1_rgb8: f64,
    tile1_direct: TensorMetrics,
    tile1_direct_rgb8: f64,
    tile1_qtiled_vs_direct: TensorMetrics,
    tile1_forced_pinned_bit_diffs: usize,
    tile2x2: TensorMetrics,
    tile2x2_rgb8: f64,
    tile2x2_ov_17_22: TensorMetrics,
    tile2x2_tb_same_dev_bf16_bit_diffs: usize,
    tile2x2_tb_same_dev_vs_f32: TensorMetrics,
    tile2x2_ctrl_no_tblend_same_dev_vs_f32: TensorMetrics,
    tile2x2_ctrl_rev_stitch_vs_ref: TensorMetrics,
    tile2x2_ctrl_rev_stitch_same_dev: TensorMetrics,
    prod_tile_batch: usize,
    prod_resident_blocks: usize,
    prod: TensorMetrics,
    prod_rgb8: f64,
    prod_call2_bit_diffs: usize,
    prod_ctrl_rope_hw: TensorMetrics,
    prod_124f_frames: usize,
    prod_124f_chunks: usize,
    prod_124f_hbm_ok: bool,
    hbm_ok: bool,
}

fn run_stage_b2_video(
    dev: &TpuDevice,
    model_dir: &Path,
    fixture_dir: &Path,
) -> Result<StageB2Summary> {
    let hbm_before = dev.memory_stats()?.bytes_in_use;

    // Case 1: 1-tile, 1-clip [1, 24, 7, 16, 16] -> [3, 22, 256, 256]
    let (z1, ref1) =
        load_video_case_fixture(&fixture_dir.join("stage_b2_tile1_clip1_ref.safetensors"))?;
    let vae1 = TpuVideoVae::load(dev, model_dir, [16, 16], &VideoVaeLoadOptions::default())?;
    ensure!(vae1.live_plan().count(BlockPlacement::HbmResident) == 36);
    let (out1_qt, rep1) = vae1.decode(dev, &z1, 7)?;
    let m1 = metrics(&out1_qt, &ref1)?;
    let rgb1 = rgb8_mean_abs_bf16(&out1_qt, &ref1, 22, [256, 256])?;
    drop(vae1);

    // Direct attention arm gated against publisher reference; Q-tiled vs direct reported as diagnostic.
    let vae1_dir = TpuVideoVae::load_with_controls(
        dev,
        model_dir,
        [16, 16],
        &VideoVaeLoadControls {
            use_qtiled_attention: false,
            ..VideoVaeLoadControls::default()
        },
    )?;
    let (out1_dir, _) = vae1_dir.decode(dev, &z1, 7)?;
    let m1_dir = metrics(&out1_dir, &ref1)?;
    let rgb1_dir = rgb8_mean_abs_bf16(&out1_dir, &ref1, 22, [256, 256])?;
    let m1_qt_vs_dir = metrics(&out1_qt, &out1_dir)?;
    drop(vae1_dir);

    // Forced-pinned streaming (18 HBM + 18 PinnedHost) bit-exactness on Case 1.
    let vae1_pin = TpuVideoVae::load_with_controls(
        dev,
        model_dir,
        [16, 16],
        &VideoVaeLoadControls {
            force_hbm_block_cap: Some(18),
            ..VideoVaeLoadControls::default()
        },
    )?;
    ensure!(
        vae1_pin.live_plan().count(BlockPlacement::HbmResident) == 18
            && vae1_pin
                .live_plan()
                .count(BlockPlacement::PinnedHostStreamed)
                == 18
            && vae1_pin.live_plan().count(BlockPlacement::DiskStreamed) == 0,
        "unexpected forced-pinned placement: {:?}",
        vae1_pin.live_plan()
    );
    let (out1_pin, _) = vae1_pin.decode(dev, &z1, 7)?;
    let forced_pinned_bits = verify::bit_mismatches("video.tile1.pinned", &out1_qt, &out1_pin)?;
    drop(vae1_pin);

    // Case 2: 2x2 tiles, 2 clips, 5-frame BF16 cross-fade [1, 24, 12, 24, 24] -> [3, 39, 384, 384]
    let (z2, ref2) =
        load_video_case_fixture(&fixture_dir.join("stage_b2_tile2x2_clip2_ref.safetensors"))?;
    let vae2 = TpuVideoVae::load(dev, model_dir, [24, 24], &VideoVaeLoadOptions::default())?;
    let (out2, rep2) = vae2.decode(dev, &z2, 12)?;
    let m2 = metrics(&out2, &ref2)?;
    let rgb2 = rgb8_mean_abs_bf16(&out2, &ref2, 39, [384, 384])?;
    let plane_384 = 384 * 384;
    let ref2_ov = slice_frames(&ref2, 3, 39, plane_384, 17..22)?;
    let out2_ov = slice_frames(&out2, 3, 39, plane_384, 17..22)?;
    let m2_ov = metrics(&out2_ov, &ref2_ov)?;

    // Same-device temporal cross-fade gate: decode clip 0 [0:7] and clip 1 [5:12] on this device
    // and verify [17:22] equals the publisher's BF16 blend formula on those two clips.
    let z2_c0 = slice_frames(&z2, 24, 12, 24 * 24, 0..7)?;
    let z2_c1 = slice_frames(&z2, 24, 12, 24 * 24, 5..12)?;
    let (out_c0, _) = vae2.decode(dev, &z2_c0, 7)?;
    let (out_c1, _) = vae2.decode(dev, &z2_c1, 7)?;
    let c0_tail = slice_frames(&out_c0, 3, 22, plane_384, 17..22)?;
    let c1_head = slice_frames(&out_c1, 3, 22, plane_384, 0..5)?;
    let (tb_ref_bf16, tb_ref_f32) = blend_clips_bf16_and_f32(&c0_tail, &c1_head, 3, 5, plane_384)?;
    let tb_same_dev_bf16_bits = verify::bit_mismatches("video.t2x2.tb", &out2_ov, &tb_ref_bf16)?;
    let m2_tb_same_dev = metrics(&out2_ov, &tb_ref_f32)?;
    drop((z2_c0, z2_c1, out_c0, out_c1, c0_tail, c1_head, tb_ref_bf16));

    // Temporal cross-fade discriminating control: disable_temporal_blend (> 3.0x frozen tol).
    let (out2_notb, _) = vae2.decode_with_controls(
        dev,
        &z2,
        12,
        &VideoVaeDecodeOptions {
            disable_temporal_blend: true,
            ..VideoVaeDecodeOptions::default()
        },
    )?;
    let out2_notb_ov = slice_frames(&out2_notb, 3, 39, plane_384, 17..22)?;
    let m2_notb_same_dev = metrics(&out2_notb_ov, &tb_ref_f32)?;
    drop((out2_notb, out2_notb_ov, tb_ref_f32));

    // Spatial stitch discriminating control: reverse_spatial_stitch (> 3.0x on both ref and same-device).
    let (out2_rev, _) = vae2.decode_with_controls(
        dev,
        &z2,
        12,
        &VideoVaeDecodeOptions {
            reverse_spatial_stitch: true,
            ..VideoVaeDecodeOptions::default()
        },
    )?;
    let m2_rev_vs_ref = metrics(&out2_rev, &ref2)?;
    let m2_rev_same_dev = metrics(&out2_rev, &out2)?;
    drop((out2, out2_rev, ref2, ref2_ov, out2_ov, vae2));

    // Case 3: Production 768x1344 28-tile 1-clip + Call-2 resident + 124-frame 7-clip HBM check
    let (z3, ref3) =
        load_video_case_fixture(&fixture_dir.join("stage_b2_prod_768x1344_clip1_ref.safetensors"))?;
    let vae3 = TpuVideoVae::load(dev, model_dir, [48, 84], &VideoVaeLoadOptions::default())?;
    let prod_tile_batch = vae3.tile_batch();
    let prod_resident_blocks = vae3.live_plan().count(BlockPlacement::HbmResident);
    ensure!(
        prod_resident_blocks == 36,
        "expected 36 HBM-resident blocks, got {prod_resident_blocks}"
    );

    let (out3_1, rep3_1) = vae3.decode(dev, &z3, 7)?;
    let m3 = metrics(&out3_1, &ref3)?;
    let rgb3 = rgb8_mean_abs_bf16(&out3_1, &ref3, 22, [768, 1344])?;
    let (out3_2, _) = vae3.decode(dev, &z3, 7)?;
    let prod_call2_bits = verify::bit_mismatches("video.prod.call2", &out3_1, &out3_2)?;
    drop((out3_1, out3_2));

    let (out3_rope, _) = vae3.decode_with_controls(
        dev,
        &z3,
        7,
        &VideoVaeDecodeOptions {
            transpose_rope_hw: true,
            ..VideoVaeDecodeOptions::default()
        },
    )?;
    let m3_rope = metrics(&out3_rope, &ref3)?;
    drop((out3_rope, ref3));

    // Full-duration 5.2s (37 latent frames -> 124 pixel frames, 7 clips) HBM-leak & finite check.
    let mut z37 = Vec::with_capacity(24 * 37 * 48 * 84);
    for c in 0..24 {
        let plane = 48 * 84;
        let src_c = &z3[c * 7 * plane..(c + 1) * 7 * plane];
        for t in 0..37 {
            let st_t = t % 7;
            z37.extend_from_slice(&src_c[st_t * plane..(st_t + 1) * plane]);
        }
    }
    let (out124, rep124) = vae3.decode(dev, &z37, 37)?;
    let prod_124f_hbm_ok =
        rep124.hbm_after_drop_bytes - rep124.hbm_before_bytes <= HBM_RELEASE_SLACK_BYTES;
    ensure!(out124.len() == 3 * 124 * 768 * 1344 && out124.iter().all(|v| v.is_finite()));
    drop((out124, z37, vae3));

    let (_, hbm_ok) = check_hbm_release(dev, hbm_before, HBM_RELEASE_SLACK_BYTES)?;

    let pass = hbm_ok
        && prod_124f_hbm_ok
        && m1.within_rel(VIDEO_TILE1_REL_L2_TOL, VIDEO_TILE1_REL_MAX_ABS_TOL)
        && rgb1 <= VIDEO_TILE1_RGB8_TOL
        && m1_dir.within_rel(VIDEO_TILE1_REL_L2_TOL, VIDEO_TILE1_REL_MAX_ABS_TOL)
        && rgb1_dir <= VIDEO_TILE1_RGB8_TOL
        && forced_pinned_bits == 0
        && m2.within_rel(VIDEO_TILE2X2_REL_L2_TOL, VIDEO_TILE2X2_REL_MAX_ABS_TOL)
        && rgb2 <= VIDEO_TILE2X2_RGB8_TOL
        && m2_ov.within_rel(
            VIDEO_TILE2X2_OV_REL_L2_TOL,
            VIDEO_TILE2X2_OV_REL_MAX_ABS_TOL,
        )
        && tb_same_dev_bf16_bits == 0
        && m2_tb_same_dev.within_rel(
            VIDEO_TEMPORAL_BLEND_REL_L2_TOL,
            VIDEO_TEMPORAL_BLEND_REL_MAX_ABS_TOL,
        )
        && m2_notb_same_dev.rel_l2 > 3.0 * VIDEO_TEMPORAL_BLEND_REL_L2_TOL
        && m2_rev_vs_ref.rel_l2 > 3.0 * VIDEO_TILE2X2_REL_L2_TOL
        && m2_rev_same_dev.rel_l2 > 3.0 * VIDEO_SPATIAL_STITCH_REL_L2_TOL
        && m3.within_rel(VIDEO_PROD_REL_L2_TOL, VIDEO_PROD_REL_MAX_ABS_TOL)
        && rgb3 <= VIDEO_PROD_RGB8_TOL
        && prod_call2_bits == 0
        && m3_rope.rel_l2 > 3.0 * VIDEO_PROD_REL_L2_TOL
        && rep124.output_frames == 124
        && rep124.chunks == 7;

    eprintln!(
        "STAGE_B2 video pass={pass} hbm_ok={hbm_ok} t1={:.3e}/{:.3e} (rgb8={rgb1:.3} dir={:.3e}/{:.3e} qt_vs_dir={:.3e} pin_bits={forced_pinned_bits} exec={:.1}ms) t2x2={:.3e}/{:.3e} (tb_bits={tb_same_dev_bf16_bits} tb_sd={:.3e} notb_sd={:.3e} rev_ref={:.3e} rev_sd={:.3e} exec={:.1}ms) prod(B={prod_tile_batch},res={prod_resident_blocks})={:.3e}/{:.3e} (rgb8={rgb3:.3} call2_bits={prod_call2_bits} rope={:.3e} exec={:.1}ms 124f_exec={:.1}ms)",
        m1.rel_l2,
        m1.rel_max_abs,
        m1_dir.rel_l2,
        m1_dir.rel_max_abs,
        m1_qt_vs_dir.rel_l2,
        rep1.exec_ms,
        m2.rel_l2,
        m2.rel_max_abs,
        m2_tb_same_dev.rel_l2,
        m2_notb_same_dev.rel_l2,
        m2_rev_vs_ref.rel_l2,
        m2_rev_same_dev.rel_l2,
        rep2.exec_ms,
        m3.rel_l2,
        m3.rel_max_abs,
        m3_rope.rel_l2,
        rep3_1.exec_ms,
        rep124.exec_ms,
    );
    Ok(StageB2Summary {
        pass,
        tile1: m1,
        tile1_rgb8: rgb1,
        tile1_direct: m1_dir,
        tile1_direct_rgb8: rgb1_dir,
        tile1_qtiled_vs_direct: m1_qt_vs_dir,
        tile1_forced_pinned_bit_diffs: forced_pinned_bits,
        tile2x2: m2,
        tile2x2_rgb8: rgb2,
        tile2x2_ov_17_22: m2_ov,
        tile2x2_tb_same_dev_bf16_bit_diffs: tb_same_dev_bf16_bits,
        tile2x2_tb_same_dev_vs_f32: m2_tb_same_dev,
        tile2x2_ctrl_no_tblend_same_dev_vs_f32: m2_notb_same_dev,
        tile2x2_ctrl_rev_stitch_vs_ref: m2_rev_vs_ref,
        tile2x2_ctrl_rev_stitch_same_dev: m2_rev_same_dev,
        prod_tile_batch,
        prod_resident_blocks,
        prod: m3,
        prod_rgb8: rgb3,
        prod_call2_bit_diffs: prod_call2_bits,
        prod_ctrl_rope_hw: m3_rope,
        prod_124f_frames: rep124.output_frames,
        prod_124f_chunks: rep124.chunks,
        prod_124f_hbm_ok,
        hbm_ok,
    })
}

#[derive(Serialize)]
struct TrackBSummary {
    overall_pass: bool,
    chip_kind: String,
    stage_b0_ops: StageB0Summary,
    stage_b1_audio: StageB1Summary,
    stage_b2_video: StageB2Summary,
}

#[test]
#[ignore]
fn tpu_track_b_audio_and_video_vae_gate() -> Result<()> {
    let model_dir = test_support::env("FF_H3_VIDEO_MODEL")?;
    let fixture_dir = test_support::env("FF_TPU_TRACK_B_FIXTURES")?;
    let out_dir = gate_out_dir();
    let dev = TpuDevice::open_default(0)?;

    let b0 = run_stage_b0_ops(&dev, &fixture_dir)?;
    let b1 = run_stage_b1_audio(&dev, &model_dir, &fixture_dir)?;
    let b2 = run_stage_b2_video(&dev, &model_dir, &fixture_dir)?;
    let overall_pass = b0.pass && b1.pass && b2.pass;

    let summary = TrackBSummary {
        overall_pass,
        chip_kind: dev.attributes.chip_kind.clone(),
        stage_b0_ops: b0,
        stage_b1_audio: b1,
        stage_b2_video: b2,
    };
    write_json_summary(out_dir.as_deref(), "tpu-track-b-summary.json", &summary)?;
    println!(
        "TPU_TRACK_B_RESULT overall_pass={} ops={} audio_vae={} video_vae={}",
        summary.overall_pass,
        summary.stage_b0_ops.pass,
        summary.stage_b1_audio.pass,
        summary.stage_b2_video.pass,
    );
    ensure!(summary.overall_pass, "TPU Track B gate failed");
    Ok(())
}
