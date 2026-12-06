use super::*;
use anyhow::{Result, ensure};

fn assert_dot_precisions(mlir: &str, expected_f32_highest: usize, expected_bf16_default: usize) {
    let mut f32_highest = 0usize;
    let mut bf16_default = 0usize;
    for line in mlir.lines() {
        if !line.contains("stablehlo.dot_general") {
            continue;
        }
        if line.contains("xf32>, tensor<") {
            assert!(
                line.contains("precision = [HIGHEST, HIGHEST]"),
                "F32 dot_general missing HIGHEST precision: {line}"
            );
            f32_highest += 1;
        } else if line.contains("xbf16>, tensor<") {
            assert!(
                line.contains("precision = [DEFAULT, DEFAULT]")
                    && line.contains("-> tensor<")
                    && line.trim_end().ends_with("xf32>"),
                "BF16 dot_general must use DEFAULT precision with f32 result: {line}"
            );
            bf16_default += 1;
        } else {
            panic!("unexpected dot_general operand dtype: {line}");
        }
    }
    assert_eq!(f32_highest, expected_f32_highest, "F32 HIGHEST dot count");
    assert_eq!(
        bf16_default, expected_bf16_default,
        "BF16 DEFAULT dot count"
    );
}

#[test]
fn emits_h3_image_ops_and_dit_block_stablehlo() -> Result<()> {
    let mm = emit_bf16_matmul(4103, 5376, 7168)?;
    assert!(mm.contains("tensor<4103x5376xbf16>"));
    assert!(mm.contains("tensor<7168x5376xbf16>"));
    assert!(mm.contains("contracting_dims = [1] x [1]"));
    assert_dot_precisions(&mm, 0, 1);

    let adaln = emit_bf16_adaln_proj(6, 2688, 64512)?;
    assert!(adaln.contains("tensor<6x2688xbf16>"));
    assert!(adaln.contains("tensor<64512x2688xbf16>"));
    assert!(adaln.contains("-> tensor<6x64512xbf16>"));
    assert_dot_precisions(&adaln, 0, 1);

    let scale = 1.0f32 / 128.0f32.sqrt();
    let attn = emit_bf16_attention(1031, 56, 128, scale)?;
    assert!(attn.contains("tensor<56x1031x1031xf32>"));
    assert!(attn.contains("dense<0x3DB504F3>"));
    assert_dot_precisions(&attn, 0, 2);

    let block_spec = DitBlockHloSpec {
        rows: 4103,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        rotary_dim: 96,
        head_chunk: 2,
        q_tile: 0,
        k_tile: 0,
        ffn_chunk: 0,
        repeat_ffn_input: false,
        lora_rank: 0,
        mask_last_key_tile: false,
        adaln_pairs: 12,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    };
    let block = emit_h3_dit_block(&block_spec)?;
    assert!(block.contains("%x: tensor<4103x5376xbf16>"));
    assert!(block.contains("%adaln: tensor<12x6x5376xbf16>"));
    assert!(block.contains("%row_pairs: tensor<4103xi32>"));
    assert!(block.contains("%rotary: tensor<4103x96xbf16>"));
    assert!(block.contains("tensor<28x2x4103x128xbf16>"));
    assert!(block.contains("tensor<2x4103x4103xf32>"));
    assert!(block.contains("stablehlo.logistic"));
    assert!(block.contains("stablehlo.rsqrt"));
    assert!(block.contains("\"stablehlo.gather\""));
    assert!(block.contains("\"stablehlo.while\""));
    assert_dot_precisions(&block, 0, 8);

    let proj_in = emit_h3_dit_proj_in_pack(7, 512, 96, 5376)?;
    assert_dot_precisions(&proj_in, 1, 0);
    assert!(proj_in.contains("tensor<519x5376xbf16>"));

    let ctx = emit_h3_dit_context_embedder(7, 5120, 5376)?;
    assert_dot_precisions(&ctx, 0, 1);

    let refiner_direct = emit_h3_dit_refiner_block(&DitRefinerBlockHloSpec {
        rows: 7,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        head_chunk: 56,
        lora_rank: 0,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&refiner_direct, 0, 8);
    assert!(!refiner_direct.contains("stablehlo.while"));
    assert!(!refiner_direct.contains("stablehlo.dynamic_slice"));
    assert!(refiner_direct.contains("tensor<56x7x7xf32>"));

    let refiner_chunked = emit_h3_dit_refiner_block(&DitRefinerBlockHloSpec {
        rows: 256,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        head_chunk: 8,
        lora_rank: 0,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&refiner_chunked, 0, 8);
    assert!(refiner_chunked.contains("\"stablehlo.while\""));
    assert!(refiner_chunked.contains("\"stablehlo.dynamic_slice\""));

    let norm_out = emit_h3_dit_norm_out(&DitNormOutSpec {
        rows: 519,
        text_rows: 7,
        hidden: 5376,
        timesteps: 6,
        final_norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&norm_out, 0, 0);
    assert!(norm_out.contains("-> tensor<512x5376xbf16>"));

    let pdd = emit_h3_dit_pdd_proj_out(512, 5376, 96)?;
    assert_dot_precisions(&pdd, 1, 0);
    assert!(pdd.contains("-> tensor<512x96xf32>"));

    let vae_pre = emit_h3_image_vae_pre(&VaePreHloSpec {
        batch: 15,
        patches: 256,
        latent_channels: 24,
        dim: 1024,
        registers: 4,
    })?;
    assert_dot_precisions(&vae_pre, 0, 2);
    assert!(vae_pre.contains("-> tensor<15x261x1024xf32>"));

    let vae_blk = emit_h3_image_vae_block(&VaeBlockHloSpec {
        batch: 15,
        tokens: 261,
        dim: 1024,
        heads: 16,
        head_dim: 64,
        ffn: 4096,
        rotary_dim: 32,
        norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&vae_blk, 0, 8);

    let vae_post = emit_h3_image_vae_post(&VaePostHloSpec {
        batch: 15,
        tokens: 261,
        num_patches: 256,
        dim: 1024,
        patch_width: 768,
        norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&vae_post, 0, 1);

    let qwen_direct = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
        rows: 7,
        hidden: 5120,
        heads: 64,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 25600,
        head_chunk: 64,
        rms_norm_eps: 1e-6,
        causal: true,
    })?;
    assert_dot_precisions(&qwen_direct, 0, 9);
    assert!(!qwen_direct.contains("stablehlo.while"));
    assert!(!qwen_direct.contains("stablehlo.dynamic_slice"));
    assert!(qwen_direct.contains("\"stablehlo.iota\""));
    assert!(qwen_direct.contains("\"stablehlo.select\""));

    let qwen_uncausal = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
        rows: 7,
        hidden: 5120,
        heads: 64,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 25600,
        head_chunk: 64,
        rms_norm_eps: 1e-6,
        causal: false,
    })?;
    assert_dot_precisions(&qwen_uncausal, 0, 9);
    assert!(!qwen_uncausal.contains("\"stablehlo.select\""));

    let qwen_chunked = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
        rows: 256,
        hidden: 5120,
        heads: 64,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 25600,
        head_chunk: 8,
        rms_norm_eps: 1e-6,
        causal: true,
    })?;
    assert_dot_precisions(&qwen_chunked, 0, 9);
    assert!(qwen_chunked.contains("\"stablehlo.while\""));
    assert!(qwen_chunked.contains("\"stablehlo.iota\""));
    assert!(qwen_chunked.contains("\"stablehlo.select\""));

    let mut bad = block_spec;
    bad.head_chunk = 3;
    assert!(emit_h3_dit_block(&bad).is_err());
    assert!(emit_bf16_matmul(0, 5376, 7168).is_err());
    assert!(emit_bf16_attention(1031, 56, 128, f32::NAN).is_err());
    Ok(())
}

fn verify_padded_q_rows_sliced_before_downstream(
    mlir: &str,
    rows: usize,
    r_pad: usize,
    head_chunk: usize,
    head_dim: usize,
) -> Result<()> {
    let slice_pat = format!(
        "%wacc_chunk = \"stablehlo.slice\"(%q_while#1) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {head_chunk}, {rows}, {head_dim}>, strides = array<i64: 1, 1, 1>}} : (tensor<{head_chunk}x{r_pad}x{head_dim}xbf16>) -> tensor<{head_chunk}x{rows}x{head_dim}xbf16>"
    );
    let slice_pos = mlir.find(&slice_pat).ok_or_else(|| {
        anyhow::anyhow!("missing padded-Q truncation slice before downstream ops")
    })?;
    let update_pos = mlir
        .find("%wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %wpv_4d")
        .ok_or_else(|| anyhow::anyhow!("missing outer attention accumulator update"))?;
    ensure!(
        slice_pos < update_pos,
        "padded-Q slice must occur before outer accumulator update"
    );
    let downstream_pos = mlir
        .find("%attn_t = stablehlo.transpose %attn_while#1")
        .ok_or_else(|| anyhow::anyhow!("missing %attn_t downstream entry"))?;
    ensure!(
        update_pos < downstream_pos,
        "outer accumulator update must precede %attn_t"
    );
    let downstream = &mlir[downstream_pos..];
    let pad_dim_tok = format!("tensor<{r_pad}x");
    let pad_mid_tok = format!("x{r_pad}x");
    ensure!(
        !downstream.contains(&pad_dim_tok) && !downstream.contains(&pad_mid_tok),
        "downstream op reads padded row dimension {r_pad}"
    );
    Ok(())
}

#[test]
fn dit_qtiled_attention_slices_padded_q_rows_before_downstream_ops() -> Result<()> {
    // Production 2048x1024 shape: rows=4102, q_tile=256 -> r_pad=4352 (250 padded rows).
    let spec_4102 = DitBlockHloSpec {
        rows: 4102,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        rotary_dim: 96,
        head_chunk: 2,
        q_tile: 256,
        k_tile: 0,
        ffn_chunk: 0,
        repeat_ffn_input: false,
        lora_rank: 0,
        mask_last_key_tile: false,
        adaln_pairs: 12,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    };
    let mlir_4102 = emit_h3_dit_block(&spec_4102)?;
    assert_dot_precisions(&mlir_4102, 0, 8);
    assert!(mlir_4102.contains("tensor<2x256x4102xf32>"));
    assert!(!mlir_4102.contains("tensor<2x4102x4102xf32>"));
    assert!(!mlir_4102.contains("\"stablehlo.select\""));
    verify_padded_q_rows_sliced_before_downstream(&mlir_4102, 4102, 4352, 2, 128)?;

    // Planted mutant 1: downstream op reads padded row count 4352 instead of 4102.
    let mutant_downstream = mlir_4102.replacen(
            "%attn_flat = stablehlo.reshape %attn_t : (tensor<4102x28x2x128xbf16>) -> tensor<4102x7168xbf16>",
            "%attn_flat = stablehlo.reshape %attn_t : (tensor<4102x28x2x128xbf16>) -> tensor<4352x7168xbf16>",
            1,
        );
    assert_ne!(mutant_downstream, mlir_4102);
    assert!(
        verify_padded_q_rows_sliced_before_downstream(&mutant_downstream, 4102, 4352, 2, 128)
            .is_err()
    );

    // Planted mutant 2: slice leaves padded rows intact (limit 4352 instead of 4102).
    let mutant_untruncated = mlir_4102.replacen(
        "limit_indices = array<i64: 2, 4102, 128>",
        "limit_indices = array<i64: 2, 4352, 128>",
        1,
    );
    assert_ne!(mutant_untruncated, mlir_4102);
    assert!(
        verify_padded_q_rows_sliced_before_downstream(&mutant_untruncated, 4102, 4352, 2, 128)
            .is_err()
    );

    // Step-3 1024x512 shape forced to q_tile=256 (rows=519 -> r_pad=768, 249 padded rows) + last-key mask control.
    let spec_519_mask = DitBlockHloSpec {
        rows: 519,
        head_chunk: 4,
        q_tile: 256,
        mask_last_key_tile: true,
        ..spec_4102
    };
    let mlir_519_mask = emit_h3_dit_block(&spec_519_mask)?;
    assert_dot_precisions(&mlir_519_mask, 0, 8);
    assert!(mlir_519_mask.contains("tensor<4x256x519xf32>"));
    assert!(mlir_519_mask.contains("dense<263> : tensor<i32>"));
    assert!(mlir_519_mask.contains("\"stablehlo.select\""));
    verify_padded_q_rows_sliced_before_downstream(&mlir_519_mask, 519, 768, 4, 128)?;

    // Exact-multiple rows=512, q_tile=256 requires no padding concat or slice.
    let spec_512 = DitBlockHloSpec {
        rows: 512,
        head_chunk: 4,
        q_tile: 256,
        mask_last_key_tile: false,
        ..spec_4102
    };
    let mlir_512 = emit_h3_dit_block(&spec_512)?;
    assert_dot_precisions(&mlir_512, 0, 8);
    assert!(!mlir_512.contains("%q_pad_zeros"));
    assert!(!mlir_512.contains("%wacc_chunk"));

    // Reject invalid q_tile >= rows and mask_last_key_tile without q_tile.
    assert!(
        emit_h3_dit_block(&DitBlockHloSpec {
            rows: 256,
            q_tile: 256,
            ..spec_512
        })
        .is_err()
    );
    assert!(
        emit_h3_dit_block(&DitBlockHloSpec {
            q_tile: 0,
            mask_last_key_tile: true,
            ..spec_4102
        })
        .is_err()
    );
    Ok(())
}

fn assert_f32_conv_highest(mlir: &str, expected_convs: usize) {
    let mut count = 0usize;
    for line in mlir.lines() {
        if !line.contains("stablehlo.convolution(") {
            continue;
        }
        assert!(
            line.contains(
                "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
            ),
            "F32 conv2d missing HIGHEST precision: {line}"
        );
        count += 1;
    }
    assert_eq!(count, expected_convs, "F32 conv2d count");
}

#[test]
fn emits_step5_conv2d_vision_and_vae_encoder_stablehlo() -> Result<()> {
    let add = emit_bf16_add_2d(1300, 5120)?;
    assert!(add.contains("stablehlo.add %x, %delta : tensor<1300x5120xbf16>"));

    let lin_add = emit_bf16_biased_linear_add(640, 1536, 1152)?;
    assert_dot_precisions(&lin_add, 0, 1);
    assert!(lin_add.contains("stablehlo.add %proj, %add : tensor<640x1152xbf16>"));

    let gt = emit_bf16_gelu_tanh(640, 4304)?;
    assert!(gt.contains("stablehlo.tanh"));
    let ge = emit_bf16_gelu_exact(160, 4608)?;
    assert!(ge.contains("stablehlo.abs"));
    assert!(ge.contains("stablehlo.sign"));
    assert!(ge.contains("stablehlo.exponential"));

    let conv = emit_f32_conv2d(&Conv2dHloSpec {
        batch: 4,
        in_ch: 3,
        out_ch: 128,
        in_h: 256,
        in_w: 256,
        kh: 3,
        kw: 3,
        stride: [1, 1],
        pad_h: [1, 1],
        pad_w: [1, 1],
        lhs_dilate: [1, 1],
        rhs_dilate: [1, 1],
    })?;
    assert_f32_conv_highest(&conv, 1);
    assert!(conv.contains("-> tensor<4x128x256x256xf32>"));

    let cin_ref = emit_h3_vae_enc_conv_in(4, (3, 128), (256, 256))?;
    assert_f32_conv_highest(&cin_ref, 1);
    assert!(cin_ref.contains("tensor<4x3x258x258xf32>"));
    assert!(cin_ref.contains("pad = [[0, 0], [0, 0]]"));
    let cin_z = emit_h3_vae_enc_conv_in_with_pad(4, (3, 128), (256, 256), true)?;
    assert_f32_conv_highest(&cin_z, 1);
    assert!(cin_z.contains("pad = [[1, 1], [1, 1]]"));

    let res_sc = emit_h3_vae_enc_resnet(&VaeEncResnetHloSpec {
        batch: 4,
        in_ch: 128,
        out_ch: 256,
        h: 128,
        w: 128,
        groups: 32,
        eps: 1e-6,
        zero_pad: false,
    })?;
    assert_f32_conv_highest(&res_sc, 3);
    assert!(res_sc.contains("stablehlo.logistic"));
    assert!(res_sc.contains("dimensions = array<i64: 2, 3, 4>"));

    let res_id = emit_h3_vae_enc_resnet(&VaeEncResnetHloSpec {
        batch: 4,
        in_ch: 256,
        out_ch: 256,
        h: 64,
        w: 64,
        groups: 32,
        eps: 1e-6,
        zero_pad: true,
    })?;
    assert_f32_conv_highest(&res_id, 2);

    let ds = emit_h3_vae_enc_downsample(4, 128, (256, 256))?;
    assert_f32_conv_highest(&ds, 1);
    assert!(ds.contains("tensor<4x128x257x257xf32>"));
    assert!(ds.contains("-> tensor<4x128x128x128xf32>"));
    let ds_z = emit_h3_vae_enc_downsample_with_pad(4, 128, (256, 256), true)?;
    assert!(ds_z.contains("pad = [[0, 1], [0, 1]]"));

    let oh = emit_h3_vae_enc_out_head(4, (1024, 48), (16, 16), (32, 1e-6))?;
    assert_f32_conv_highest(&oh, 2);
    assert!(oh.contains("-> tensor<4x48x16x16xf32>"));

    // Vision block untiled (512x320 -> 640 patches) and Q-tiled (1280x1024 -> 5120 patches).
    let vblk_small = emit_qwen3_vl_vision_block(&Qwen3VlVisionBlockHloSpec {
        rows: 640,
        hidden: 1152,
        heads: 16,
        head_dim: 72,
        intermediate: 4304,
        head_chunk: 4,
        q_tile: 0,
        ln_eps: 1e-6,
    })?;
    assert_dot_precisions(&vblk_small, 0, 6);
    assert!(vblk_small.contains("stablehlo.tanh"));
    assert!(vblk_small.contains("tensor<4x640x640xf32>"));

    let vblk_full = emit_qwen3_vl_vision_block(&Qwen3VlVisionBlockHloSpec {
        rows: 5120,
        hidden: 1152,
        heads: 16,
        head_dim: 72,
        intermediate: 4304,
        head_chunk: 2,
        q_tile: 256,
        ln_eps: 1e-6,
    })?;
    assert_dot_precisions(&vblk_full, 0, 6);
    assert!(vblk_full.contains("tensor<2x256x5120xf32>"));
    assert!(!vblk_full.contains("tensor<2x5120x5120xf32>"));

    // Main merger (pre-shuffle LN on 1152) vs deepstack merger (post-shuffle LN on 4608).
    let main_m = emit_qwen3_vl_vision_merger(&Qwen3VlVisionMergerHloSpec {
        patch_rows: 5120,
        hidden: 1152,
        merge: 2,
        out_hidden: 5120,
        ln_eps: 1e-6,
        postshuffle_norm: false,
    })?;
    assert_dot_precisions(&main_m, 0, 2);
    assert!(main_m.contains("%norm_w: tensor<1152xbf16>"));
    assert!(main_m.contains("stablehlo.abs"));
    assert!(main_m.contains("-> tensor<1280x5120xbf16>"));

    let ds_m = emit_qwen3_vl_vision_merger(&Qwen3VlVisionMergerHloSpec {
        patch_rows: 5120,
        hidden: 1152,
        merge: 2,
        out_hidden: 5120,
        ln_eps: 1e-6,
        postshuffle_norm: true,
    })?;
    assert_dot_precisions(&ds_m, 0, 2);
    assert!(ds_m.contains("%norm_w: tensor<4608xbf16>"));
    assert!(ds_m.contains("-> tensor<1280x5120xbf16>"));

    Ok(())
}

#[test]
fn emits_video_dit_qk_flash_chunked_ffn_lora_and_dual_heads() -> Result<()> {
    let scale = 1.0f32 / 128.0f32.sqrt();
    let flash = emit_bf16_flash_attention(&FlashAttentionHloSpec {
        rows: 2500,
        heads: 8,
        head_dim: 128,
        head_chunk: 2,
        q_tile: 256,
        k_tile: 1024,
        scale,
        mask_last_key_tile: false,
    })?;
    assert_dot_precisions(&flash, 0, 2);
    assert!(flash.contains("tensor<2x256x1024xf32>"));
    assert!(flash.contains("dense<2500> : tensor<i32>"));
    assert!(flash.contains("%k_while:7"));
    assert!(flash.contains("limit_indices = array<i64: 2, 2500, 128>"));

    let flash_masked = emit_bf16_flash_attention(&FlashAttentionHloSpec {
        rows: 2500,
        heads: 8,
        head_dim: 128,
        head_chunk: 2,
        q_tile: 256,
        k_tile: 1024,
        scale,
        mask_last_key_tile: true,
    })?;
    assert!(flash_masked.contains("dense<2048> : tensor<i32>"));

    // Production 5.2 s R=40045 block: q_tile=256, k_tile=1024, ffn_chunk=8192, lora_rank=128.
    let vid_spec = DitBlockHloSpec {
        rows: 40045,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        rotary_dim: 96,
        head_chunk: 2,
        q_tile: 256,
        k_tile: 1024,
        ffn_chunk: 8192,
        repeat_ffn_input: false,
        lora_rank: 128,
        mask_last_key_tile: false,
        adaln_pairs: 25,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    };
    let vid_blk = emit_h3_dit_block(&vid_spec)?;
    // 8 base dots + 6 * 2 LoRA dots = 20 BF16 DEFAULT dots, 0 F32 HIGHEST.
    assert_dot_precisions(&vid_blk, 0, 20);
    assert!(vid_blk.contains("%lora_scale: tensor<1xf32>"));
    assert!(vid_blk.contains("tensor<2x256x1024xf32>"));
    assert!(!vid_blk.contains("tensor<2x256x40045xf32>"));
    assert!(vid_blk.contains("%ff_while:10"));
    assert!(vid_blk.contains("tensor<8192x28672xbf16>"));
    assert!(!vid_blk.contains("tensor<40045x28672xbf16>"));
    assert!(vid_blk.contains("limit_indices = array<i64: 40045, 5376>"));
    verify_padded_q_rows_sliced_before_downstream(&vid_blk, 40045, 40192, 2, 128)?;

    // Refiner block with online rank-128 LoRA.
    let ref_lora = emit_h3_dit_refiner_block(&DitRefinerBlockHloSpec {
        rows: 1327,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        head_chunk: 4,
        lora_rank: 128,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&ref_lora, 0, 20);
    assert!(ref_lora.contains("%lora_scale: tensor<1xf32>"));

    // 3-stream pack: I2VA (cond > 0) and T2VA (cond == 0).
    let pack_i2va = emit_h3_video_proj_in_pack(&VideoProjInHloSpec {
        text_rows: 1327,
        condition_video_rows: 1008,
        audio_rows: 414,
        gen_video_rows: 37296,
        video_patch_dim: 96,
        audio_dim: 32,
        hidden: 5376,
    })?;
    assert_dot_precisions(&pack_i2va, 2, 0);
    assert!(pack_i2va.contains("%v_cond"));
    assert!(pack_i2va.contains("-> tensor<40045x5376xbf16>"));

    let pack_t2va = emit_h3_video_proj_in_pack(&VideoProjInHloSpec {
        text_rows: 137,
        condition_video_rows: 0,
        audio_rows: 42,
        gen_video_rows: 192,
        video_patch_dim: 96,
        audio_dim: 32,
        hidden: 5376,
    })?;
    assert_dot_precisions(&pack_t2va, 2, 0);
    assert!(!pack_t2va.contains("%v_cond"));
    assert!(pack_t2va.contains("-> tensor<371x5376xbf16>"));

    // Dual norm_out + F32 HIGHEST heads (both direct and row-chunked).
    let heads_chunked = emit_h3_video_norm_out_heads(&VideoNormOutHeadsHloSpec {
        rows: 40045,
        audio_start: 2335,
        audio_rows: 414,
        gen_video_start: 2749,
        gen_video_rows: 37296,
        hidden: 5376,
        video_patch_dim: 96,
        audio_dim: 32,
        timesteps: 16,
        row_chunk: 8192,
        final_norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&heads_chunked, 2, 0);
    assert!(heads_chunked.contains("%v_while:9"));
    assert!(heads_chunked.contains("limit_indices = array<i64: 37296, 96>"));
    assert!(heads_chunked.contains("(tensor<37296x96xf32>, tensor<414x32xf32>)"));

    let heads_direct = emit_h3_video_norm_out_heads(&VideoNormOutHeadsHloSpec {
        rows: 435,
        audio_start: 201,
        audio_rows: 42,
        gen_video_start: 243,
        gen_video_rows: 192,
        hidden: 5376,
        video_patch_dim: 96,
        audio_dim: 32,
        timesteps: 3,
        row_chunk: 0,
        final_norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&heads_direct, 2, 0);
    assert!(!heads_direct.contains("%v_while"));

    let lora_br = emit_bf16_lora_branch(2500, 5376, 128, 7168)?;
    assert_dot_precisions(&lora_br, 0, 2);
    assert!(lora_br.contains("%lora_scale: tensor<1xf32>"));
    assert!(lora_br.contains("-> tensor<2500x7168xbf16>"));

    let vid_rep = emit_h3_dit_block(&DitBlockHloSpec {
        repeat_ffn_input: true,
        ..vid_spec
    })?;
    assert!(vid_rep.contains("\"stablehlo.dynamic_slice\"(%fh, %fc0, %fc0)"));
    assert!(
        emit_h3_dit_block(&DitBlockHloSpec {
            ffn_chunk: 0,
            repeat_ffn_input: true,
            ..vid_spec
        })
        .is_err()
    );

    // Invalid k_tile without q_tile and invalid ffn_chunk >= rows must error.
    assert!(
        emit_h3_dit_block(&DitBlockHloSpec {
            q_tile: 0,
            k_tile: 1024,
            ..vid_spec
        })
        .is_err()
    );
    assert!(
        emit_h3_dit_block(&DitBlockHloSpec {
            ffn_chunk: 40045,
            ..vid_spec
        })
        .is_err()
    );
    Ok(())
}

#[test]
fn rank2_hlo_fusions_eliminate_gqa_replication_extra_gathers_and_one_iter_whiles() -> Result<()> {
    // 1. Native grouped GQA across chunks==1, hc%group==0, and group%hc==0: zero k_rep/v_rep.
    for &(rows, hc) in &[(7usize, 64usize), (256, 8), (256, 4)] {
        let qwen = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
            rows,
            hidden: 5120,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 25600,
            head_chunk: hc,
            rms_norm_eps: 1e-6,
            causal: true,
        })?;
        assert_dot_precisions(&qwen, 0, 9);
        assert!(
            !qwen.contains("%k_rep") && !qwen.contains("%v_rep"),
            "native GQA must not expand K/V for rows={rows} hc={hc}"
        );
    }

    // 2. Single-gather AdaLN (1 gather vs 6) + scalar stablehlo.if LoRA (0 [R,N] i1 selects).
    let dit_lora = emit_h3_dit_block(&DitBlockHloSpec {
        rows: 519,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        rotary_dim: 96,
        head_chunk: 56,
        q_tile: 0,
        k_tile: 0,
        ffn_chunk: 0,
        repeat_ffn_input: false,
        lora_rank: 128,
        mask_last_key_tile: false,
        adaln_pairs: 2,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&dit_lora, 0, 20);
    assert_eq!(dit_lora.matches("\"stablehlo.gather\"").count(), 1);
    assert_eq!(dit_lora.matches("\"stablehlo.if\"").count(), 6);
    assert!(!dit_lora.contains("\"stablehlo.select\""));
    // chunks==1 omits outer while and dynamic_slice/dynamic_update_slice.
    assert!(!dit_lora.contains("\"stablehlo.while\""));
    assert!(!dit_lora.contains("\"stablehlo.dynamic_slice\""));

    // 3. Contiguous segment-broadcast AdaLN: zero gathers, zero %row_pairs input.
    let dit_seg = emit_h3_dit_block_segmented(
        &DitBlockHloSpec {
            rows: 519,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            rotary_dim: 96,
            head_chunk: 56,
            q_tile: 256,
            k_tile: 256,
            ffn_chunk: 0,
            repeat_ffn_input: false,
            lora_rank: 0,
            mask_last_key_tile: false,
            adaln_pairs: 2,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        },
        &[7, 512],
    )?;
    assert_eq!(dit_seg.matches("\"stablehlo.gather\"").count(), 0);
    assert!(!dit_seg.contains("%row_pairs"));
    // chunks==1 with Q+K tiling has only %q_while and %k_while (no outer %attn_while).
    assert!(!dit_seg.contains("%attn_while"));
    assert!(dit_seg.contains("%q_while:5"));
    assert!(dit_seg.contains("%k_while:7"));
    assert!(
        emit_h3_dit_block_segmented(
            &DitBlockHloSpec {
                rows: 519,
                hidden: 5376,
                heads: 56,
                head_dim: 128,
                ffn: 14336,
                rotary_dim: 96,
                head_chunk: 56,
                q_tile: 0,
                k_tile: 0,
                ffn_chunk: 0,
                repeat_ffn_input: false,
                lora_rank: 0,
                mask_last_key_tile: false,
                adaln_pairs: 2,
                norm_eps: 1e-5,
                qk_norm_eps: 1e-5,
            },
            &[7, 500],
        )
        .is_err()
    );

    // 4. Pre-sliced norm_out (RMSNorm & 1 gather on img=512 rows, not total=519) + fused pdd_proj_out.
    let norm_spec = DitNormOutSpec {
        rows: 519,
        text_rows: 7,
        hidden: 5376,
        timesteps: 6,
        final_norm_eps: 1e-5,
    };
    let norm_out = emit_h3_dit_norm_out(&norm_spec)?;
    assert_eq!(norm_out.matches("\"stablehlo.gather\"").count(), 1);
    assert!(norm_out.contains("%n_f32 = stablehlo.convert %x_img : (tensor<512x5376xbf16>)"));
    assert!(!norm_out.contains("tensor<519x5376xf32>"));

    let fused_out = emit_h3_dit_norm_out_pdd_proj_out(&norm_spec, 96)?;
    assert_dot_precisions(&fused_out, 1, 0);
    assert_eq!(fused_out.matches("\"stablehlo.gather\"").count(), 1);
    assert!(fused_out.contains("-> tensor<512x96xf32>"));

    // 5. Image VAE converts PV to BF16 before transposing; Q-tiled VAE with groups==1 omits outer while.
    let img_vae = emit_h3_image_vae_block(&VaeBlockHloSpec {
        batch: 4,
        tokens: 261,
        dim: 1024,
        heads: 16,
        head_dim: 64,
        ffn: 4096,
        rotary_dim: 32,
        norm_eps: 1e-5,
    })?;
    assert!(img_vae.contains("%pv_t = stablehlo.transpose %pv_bf16, dims = [0, 2, 1, 3]"));
    let vae_g1 = emit_h3_vae_block_qtiled(
        &VaeBlockHloSpec {
            batch: 2,
            tokens: 512,
            dim: 512,
            heads: 8,
            head_dim: 64,
            ffn: 2048,
            rotary_dim: 32,
            norm_eps: 1e-5,
        },
        8,
        128,
    )?;
    assert!(!vae_g1.contains("%attn_while"));
    assert!(vae_g1.contains("%q_while:2"));
    Ok(())
}

#[test]
fn activation1d_polyphase_fir_matches_conv_transpose_and_conv1d_reference() {
    let len = 17usize;
    let x: Vec<f32> = (0..len)
        .map(|i| ((i * 7 + 3) as f32 * 0.13).sin())
        .collect();
    let up_f: [f32; 12] = std::array::from_fn(|k| ((k * 5 + 1) as f32 * 0.19).cos() * 0.25);
    let dn_f: [f32; 12] = std::array::from_fn(|k| ((k * 3 + 2) as f32 * 0.17).sin() * 0.25);

    // Replicate pad (5, 5).
    let mut upad = vec![x[0]; 5];
    upad.extend_from_slice(&x);
    upad.extend(std::iter::repeat_n(*x.last().unwrap(), 5));

    // Reference: 2 * ConvTranspose1d(stride=2, kernel=12, pad=0, reverse=true) cropped [15..15+2*len].
    let raw_len = (upad.len() - 1) * 2 + 12;
    let mut conv_t = vec![0.0f32; raw_len];
    for (j, &u) in upad.iter().enumerate() {
        for (k, &fk) in up_f.iter().enumerate() {
            conv_t[2 * j + k] += u * fk;
        }
    }
    let ref_up: Vec<f32> = conv_t[15..15 + 2 * len].iter().map(|&v| v * 2.0).collect();

    // Polyphase 6-tap VPU FIR (exact indices emitted by push_activation1d_f32).
    let mut fir_up = vec![0.0f32; 2 * len];
    for (t, out_pair) in fir_up.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let mut even = 0.0f32;
        let mut odd = 0.0f32;
        for m in 0..6usize {
            even += upad[t + 2 + m] * (2.0 * up_f[11 - 2 * m]);
            odd += upad[t + 3 + m] * (2.0 * up_f[10 - 2 * m]);
        }
        out_pair[0] = even;
        out_pair[1] = odd;
    }
    let max_up_err = ref_up
        .iter()
        .zip(&fir_up)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_up_err <= 1e-6, "upsample FIR mismatch: {max_up_err}");

    // Downsample: replicate pad (5, 6), Conv1d(stride=2, k=12) vs 12-tap strided-2 VPU FIR.
    let mut dpad = vec![fir_up[0]; 5];
    dpad.extend_from_slice(&fir_up);
    dpad.extend(std::iter::repeat_n(*fir_up.last().unwrap(), 6));
    let mut ref_dn = vec![0.0f32; len];
    let mut fir_dn = vec![0.0f32; len];
    for (t, (ref_slot, fir_slot)) in ref_dn.iter_mut().zip(&mut fir_dn).enumerate() {
        let mut s = 0.0f32;
        for (k, &fk) in dn_f.iter().enumerate() {
            s += dpad[2 * t + k] * fk;
        }
        *ref_slot = s;
        *fir_slot = dn_f
            .iter()
            .enumerate()
            .fold(0.0f32, |acc, (k, &fk)| acc + dpad[k + 2 * t] * fk);
    }
    assert_eq!(ref_dn, fir_dn);
}
