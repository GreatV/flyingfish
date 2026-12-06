use super::*;
use anyhow::Result;

fn assert_all_convs_f32_highest(mlir: &str, expected: usize) {
    let mut count = 0usize;
    for line in mlir.lines() {
        if !line.contains("stablehlo.convolution(") {
            continue;
        }
        assert!(
            line.contains(
                "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
            ),
            "F32 conv1d missing HIGHEST precision: {line}"
        );
        count += 1;
    }
    assert_eq!(count, expected, "F32 conv1d count mismatch");
}

#[test]
fn emits_1d_conv_transpose_sine_and_bigvgan_hlo() -> Result<()> {
    let c_d5 = emit_conv1d_f32(&Conv1dHloSpec {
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
    })?;
    assert_all_convs_f32_highest(&c_d5, 1);
    assert!(c_d5.contains("rhs_dilate = [5]"));
    assert!(c_d5.contains("pad = [[25, 25]]"));
    assert!(c_d5.contains("-> tensor<2x16x61xf32>"));

    let c_dw = emit_conv1d_f32(&Conv1dHloSpec {
        batch: 2,
        in_ch: 16,
        out_ch: 16,
        in_len: 64,
        kernel: 12,
        stride: 2,
        pad_left: 0,
        pad_right: 0,
        dilation: 1,
        groups: 16,
        has_bias: false,
    })?;
    assert_all_convs_f32_highest(&c_dw, 1);
    assert!(c_dw.contains("feature_group_count = 16 : i64"));
    assert!(c_dw.contains("tensor<16x1x12xf32>"));

    let ct_s5 = emit_conv_transpose1d_f32(&ConvTranspose1dHloSpec {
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
    })?;
    assert_all_convs_f32_highest(&ct_s5, 1);
    assert!(ct_s5.contains("\"stablehlo.reverse\""));
    assert!(ct_s5.contains("lhs_dilate = [5]"));
    assert!(ct_s5.contains("pad = [[6, 6]]"));
    assert!(ct_s5.contains("-> tensor<2x8x95xf32>"));

    let ct_norev = emit_conv_transpose1d_f32(&ConvTranspose1dHloSpec {
        batch: 2,
        in_ch: 16,
        out_ch: 8,
        in_len: 19,
        kernel: 9,
        stride: 5,
        pad: 2,
        groups: 1,
        has_bias: true,
        reverse_kernel: false,
    })?;
    assert!(!ct_norev.contains("\"stablehlo.reverse\""));

    let sin_mlir = emit_sine_f32(2, 16, 59)?;
    assert!(sin_mlir.contains("stablehlo.sine %x : tensor<2x16x59xf32>"));

    let act = emit_activation1d_f32(2, 16, 31, true)?;
    assert_all_convs_f32_highest(&act, 0);
    assert!(act.contains("stablehlo.sine"));
    assert!(act.contains("strides = array<i64: 1, 1, 2>"));
    let act_off = emit_activation1d_f32(2, 16, 31, false)?;
    assert_all_convs_f32_highest(&act_off, 0);
    assert!(act_off.contains("stablehlo.sine"));
    assert!(!act_off.contains("strides = array<i64: 1, 1, 2>"));

    let pre = emit_h3_audio_vae_pre(2, 32, 2048, 1024, 16)?;
    assert_all_convs_f32_highest(&pre, 2);
    assert!(pre.contains("-> tensor<2x1024x16xf32>"));

    let lvl = emit_h3_audio_vae_level(&AudioVaeLevelHloSpec {
        batch: 2,
        in_ch: 1024,
        out_ch: 512,
        in_len: 16,
        up_kernel: 9,
        up_stride: 5,
        resblock_kernels: [3, 7, 11],
        resblock_dilations: [1, 3, 5],
        alias_free: true,
    })?;
    // 1 upsample + 3 resblocks * 6 convs = 19 convs (Activation1d resampling lowered to 12-tap VPU FIR).
    assert_all_convs_f32_highest(&lvl, 19);
    assert!(lvl.contains("-> tensor<2x512x80xf32>"));

    let lvl_no_af = emit_h3_audio_vae_level(&AudioVaeLevelHloSpec {
        batch: 2,
        in_ch: 1024,
        out_ch: 512,
        in_len: 16,
        up_kernel: 9,
        up_stride: 5,
        resblock_kernels: [3, 7, 11],
        resblock_dilations: [1, 3, 5],
        alias_free: false,
    })?;
    assert_all_convs_f32_highest(&lvl_no_af, 19);

    let post = emit_h3_audio_vae_post(2, 8, 12800)?;
    // 1 conv_post (Activation1d resampling lowered to 12-tap VPU FIR).
    assert_all_convs_f32_highest(&post, 1);
    assert!(post.contains("stablehlo.maximum"));
    assert!(post.contains("stablehlo.minimum"));
    assert!(post.contains("-> tensor<2x12800xf32>"));
    Ok(())
}

#[test]
fn emits_qtiled_3d_video_vae_block_and_slices_padded_q_rows() -> Result<()> {
    // Production 3D Video VAE tile: 7*16*16 + 4 + 1 = 1797 tokens, 32 heads x 64, rot 48.
    let spec = VaeBlockHloSpec {
        batch: 7,
        tokens: 1797,
        dim: 2048,
        heads: 32,
        head_dim: 64,
        ffn: 8192,
        rotary_dim: 48,
        norm_eps: 1e-5,
    };
    let mlir = emit_h3_vae_block_qtiled(&spec, 1, 256)?;
    assert!(mlir.contains("tensor<7x1x256x1797xf32>"));
    assert!(!mlir.contains("tensor<7x32x1797x1797xf32>"));
    assert!(mlir.contains("limit_indices = array<i64: 7, 1, 1797, 64>"));
    assert!(mlir.contains("-> tensor<7x1797x2048xf32>"));
    // Reject invalid head_chunk or q_tile >= tokens.
    assert!(emit_h3_vae_block_qtiled(&spec, 3, 256).is_err());
    assert!(emit_h3_vae_block_qtiled(&spec, 1, 1797).is_err());
    assert!(emit_h3_vae_block_qtiled(&spec, 1, 0).is_err());
    Ok(())
}

#[test]
fn push_rms_norm_bf16_matches_exact_2d_and_3d_stablehlo() -> Result<()> {
    let mut ir2 = String::new();
    push_rms_norm_bf16(&mut ir2, ("n1", "%x", "%w"), &[17], 64, 1e-5)?;
    let inv64 = f32_hex(1.0f32 / 64.0);
    let eps5 = f32_hex(1e-5);
    assert!(ir2.contains("(tensor<17x64xbf16>) -> tensor<17x64xf32>"));
    assert!(ir2.contains(
        "{dimensions = array<i64: 1>} : (tensor<17x64xf32>, tensor<f32>) -> tensor<17xf32>"
    ));
    assert!(ir2.contains(&format!("dense<{inv64}>")));
    assert!(ir2.contains(&format!("dense<{eps5}>")));
    assert!(ir2.contains("%n1_rstd_b = stablehlo.broadcast_in_dim %n1_rstd, dims = [0] : (tensor<17xf32>) -> tensor<17x64xf32>"));
    assert!(ir2.contains("%n1_wb = stablehlo.broadcast_in_dim %n1_wf32, dims = [1] : (tensor<64xf32>) -> tensor<17x64xf32>"));
    assert!(ir2.contains(
        "%n1 = stablehlo.convert %n1_scaled : (tensor<17x64xf32>) -> tensor<17x64xbf16>"
    ));

    let mut ir3 = String::new();
    push_rms_norm_bf16(&mut ir3, ("qn", "%q_3d", "%qw"), &[17, 42], 128, 1e-6)?;
    assert!(ir3.contains("(tensor<17x42x128xbf16>) -> tensor<17x42x128xf32>"));
    assert!(ir3.contains(
        "{dimensions = array<i64: 2>} : (tensor<17x42x128xf32>, tensor<f32>) -> tensor<17x42xf32>"
    ));
    assert!(ir3.contains("%qn_rstd_b = stablehlo.broadcast_in_dim %qn_rstd, dims = [0, 1] : (tensor<17x42xf32>) -> tensor<17x42x128xf32>"));
    assert!(ir3.contains("%qn_wb = stablehlo.broadcast_in_dim %qn_wf32, dims = [2] : (tensor<128xf32>) -> tensor<17x42x128xf32>"));
    assert!(ir3.contains(
        "%qn = stablehlo.convert %qn_scaled : (tensor<17x42x128xf32>) -> tensor<17x42x128xbf16>"
    ));

    let mut bad = String::new();
    assert!(push_rms_norm_bf16(&mut bad, ("b", "%x", "%w"), &[], 64, 1e-5).is_err());
    assert!(push_rms_norm_bf16(&mut bad, ("b", "%x", "%w"), &[0], 64, 1e-5).is_err());
    assert!(push_rms_norm_bf16(&mut bad, ("b", "%x", "%w"), &[8], 0, 1e-5).is_err());
    assert!(push_rms_norm_bf16(&mut bad, ("b", "%x", "%w"), &[8], 64, 0.0).is_err());
    assert!(push_rms_norm_bf16(&mut bad, ("b", "%x", "%w"), &[8], 64, f32::NAN).is_err());
    Ok(())
}
