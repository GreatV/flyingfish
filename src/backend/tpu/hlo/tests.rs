use super::*;
use crate::test_support::tpu::{assert_dot_precisions, assert_f32_conv_highest};
use anyhow::{Result, ensure};

fn assert_lora_rounding(hlo: &str, names: &[&str]) {
    let check = |op: String, dtype: &str| {
        assert!(
            hlo.lines()
                .any(|line| line.contains(&op) && line.ends_with(dtype)),
            "missing {op} with result {dtype}"
        );
    };
    for name in names {
        check(
            format!("%{name}_lb = stablehlo.convert %{name}_lb_f32 :"),
            "xbf16>",
        );
        check(
            format!("%{name}_lb_wide = stablehlo.convert %{name}_lb :"),
            "xf32>",
        );
        check(
            format!("%{name}_scaled = stablehlo.multiply %{name}_lb_wide, %{name}_ls :"),
            "xf32>",
        );
        check(
            format!("%{name}_ld = stablehlo.convert %{name}_scaled :"),
            "xbf16>",
        );
        if *name == "lora" {
            check("func.return %lora_ld :".into(), "xbf16>");
            continue;
        }
        check(
            format!("%{name}_base = stablehlo.convert %{name}_base_f32 :"),
            "xbf16>",
        );
        check(format!("stablehlo.return %{name}_base :"), "xbf16>");
        check(
            format!("%{name}_add = stablehlo.add %{name}_base, %{name}_ld :"),
            "xbf16>",
        );
        check(format!("stablehlo.return %{name}_add :"), "xbf16>");
    }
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
    assert!(!block.contains("%lora_scale"));

    // Single-gather AdaLN (1 gather vs 6), scalar stablehlo.if LoRA, and chunks==1 loop elision.
    let dit_lora = emit_h3_dit_block(&DitBlockHloSpec {
        rows: 519,
        head_chunk: 56,
        lora_rank: 128,
        adaln_pairs: 2,
        ..block_spec
    })?;
    assert_dot_precisions(&dit_lora, 0, 20);
    assert_lora_rounding(&dit_lora, &["q_2d", "k_2d", "v_2d", "aout", "up", "ff_out"]);
    assert_eq!(dit_lora.matches("\"stablehlo.gather\"").count(), 1);
    assert_eq!(dit_lora.matches("\"stablehlo.if\"").count(), 6);
    assert!(!dit_lora.contains("\"stablehlo.select\""));
    assert!(!dit_lora.contains("\"stablehlo.while\""));
    assert!(!dit_lora.contains("\"stablehlo.dynamic_slice\""));

    // Contiguous segment-broadcast AdaLN: zero gathers, zero %row_pairs input, no outer %attn_while.
    let seg_spec = DitBlockHloSpec {
        rows: 519,
        head_chunk: 56,
        q_tile: 256,
        k_tile: 256,
        adaln_pairs: 2,
        ..block_spec
    };
    let dit_seg = emit_h3_dit_block_segmented(&seg_spec, &[7, 512])?;
    assert_eq!(dit_seg.matches("\"stablehlo.gather\"").count(), 0);
    assert!(!dit_seg.contains("%row_pairs"));
    assert!(!dit_seg.contains("%attn_while"));
    assert!(dit_seg.contains("%q_while:5"));
    assert!(dit_seg.contains("%k_while:7"));
    assert!(
        emit_h3_dit_block_segmented(
            &DitBlockHloSpec {
                q_tile: 0,
                k_tile: 0,
                ..seg_spec
            },
            &[7, 500],
        )
        .is_err()
    );

    let proj_in = emit_h3_dit_proj_in_pack(7, 512, 96, 5376)?;
    assert_dot_precisions(&proj_in, 1, 0);
    assert!(proj_in.contains("tensor<519x5376xbf16>"));

    let ctx = emit_h3_dit_context_embedder(7, 5120, 5376)?;
    assert_dot_precisions(&ctx, 0, 1);

    let refiner_spec = DitRefinerBlockHloSpec {
        rows: 7,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        head_chunk: 56,
        lora_rank: 0,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    };
    let refiner_direct = emit_h3_dit_refiner_block(&refiner_spec)?;
    assert_dot_precisions(&refiner_direct, 0, 8);
    assert!(!refiner_direct.contains("stablehlo.while"));
    assert!(!refiner_direct.contains("stablehlo.dynamic_slice"));
    assert!(refiner_direct.contains("tensor<56x7x7xf32>"));

    let refiner_chunked = emit_h3_dit_refiner_block(&DitRefinerBlockHloSpec {
        rows: 256,
        head_chunk: 8,
        ..refiner_spec
    })?;
    assert_dot_precisions(&refiner_chunked, 0, 8);
    assert!(refiner_chunked.contains("\"stablehlo.while\""));
    assert!(refiner_chunked.contains("\"stablehlo.dynamic_slice\""));

    let norm_spec = DitNormOutSpec {
        rows: 519,
        text_rows: 7,
        hidden: 5376,
        timesteps: 6,
        final_norm_eps: 1e-5,
    };
    let norm_out = emit_h3_dit_norm_out(&norm_spec)?;
    assert_dot_precisions(&norm_out, 0, 0);
    assert!(norm_out.contains("-> tensor<512x5376xbf16>"));
    assert_eq!(norm_out.matches("\"stablehlo.gather\"").count(), 1);
    assert!(norm_out.contains("%n_f32 = stablehlo.convert %x_img : (tensor<512x5376xbf16>)"));
    assert!(!norm_out.contains("tensor<519x5376xf32>"));

    let pdd = emit_h3_dit_pdd_proj_out(512, 5376, 96)?;
    assert_dot_precisions(&pdd, 1, 0);
    assert!(pdd.contains("-> tensor<512x96xf32>"));

    let fused_out = emit_h3_dit_norm_out_pdd_proj_out(&norm_spec, 96)?;
    assert_dot_precisions(&fused_out, 1, 0);
    assert_eq!(fused_out.matches("\"stablehlo.gather\"").count(), 1);
    assert!(fused_out.contains("-> tensor<512x96xf32>"));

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
    assert!(vae_blk.contains("%pv_t = stablehlo.transpose %pv_bf16, dims = [0, 2, 1, 3]"));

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

    let vae_post = emit_h3_image_vae_post(&VaePostHloSpec {
        batch: 15,
        tokens: 261,
        num_patches: 256,
        dim: 1024,
        patch_width: 768,
        norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&vae_post, 0, 1);

    let qwen_base = Qwen3VlLayerHloSpec {
        rows: 7,
        hidden: 5120,
        heads: 64,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 25600,
        head_chunk: 64,
        rms_norm_eps: 1e-6,
        causal: true,
    };
    let qwen_direct = emit_qwen3_vl_text_layer(&qwen_base)?;
    assert_dot_precisions(&qwen_direct, 0, 9);
    assert!(!qwen_direct.contains("stablehlo.while"));
    assert!(!qwen_direct.contains("stablehlo.dynamic_slice"));
    assert!(qwen_direct.contains("\"stablehlo.iota\""));
    assert!(qwen_direct.contains("\"stablehlo.select\""));
    assert!(!qwen_direct.contains("%k_rep") && !qwen_direct.contains("%v_rep"));

    let qwen_uncausal = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
        causal: false,
        ..qwen_base
    })?;
    assert_dot_precisions(&qwen_uncausal, 0, 9);
    assert!(!qwen_uncausal.contains("\"stablehlo.select\""));

    for hc in [8usize, 4] {
        let qwen_chunked = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
            rows: 256,
            head_chunk: hc,
            ..qwen_base
        })?;
        assert_dot_precisions(&qwen_chunked, 0, 9);
        assert!(qwen_chunked.contains("\"stablehlo.while\""));
        assert!(qwen_chunked.contains("\"stablehlo.iota\""));
        assert!(qwen_chunked.contains("\"stablehlo.select\""));
        assert!(!qwen_chunked.contains("%k_rep") && !qwen_chunked.contains("%v_rep"));
    }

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

#[test]
fn emits_conv2d_vision_and_vae_encoder_stablehlo() -> Result<()> {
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
    let vblk_base = Qwen3VlVisionBlockHloSpec {
        rows: 640,
        hidden: 1152,
        heads: 16,
        head_dim: 72,
        intermediate: 4304,
        head_chunk: 4,
        q_tile: 0,
        ln_eps: 1e-6,
    };
    let vblk_small = emit_qwen3_vl_vision_block(&vblk_base)?;
    assert_dot_precisions(&vblk_small, 0, 6);
    assert!(vblk_small.contains("stablehlo.tanh"));
    assert!(vblk_small.contains("tensor<4x640x640xf32>"));

    let vblk_full = emit_qwen3_vl_vision_block(&Qwen3VlVisionBlockHloSpec {
        rows: 5120,
        head_chunk: 2,
        q_tile: 256,
        ..vblk_base
    })?;
    assert_dot_precisions(&vblk_full, 0, 6);
    assert!(vblk_full.contains("tensor<2x256x5120xf32>"));
    assert!(!vblk_full.contains("tensor<2x5120x5120xf32>"));

    // Main merger (pre-shuffle LN on 1152) vs deepstack merger (post-shuffle LN on 4608).
    let merger_base = Qwen3VlVisionMergerHloSpec {
        patch_rows: 5120,
        hidden: 1152,
        merge: 2,
        out_hidden: 5120,
        ln_eps: 1e-6,
        postshuffle_norm: false,
    };
    let main_m = emit_qwen3_vl_vision_merger(&merger_base)?;
    assert_dot_precisions(&main_m, 0, 2);
    assert!(main_m.contains("%norm_w: tensor<1152xbf16>"));
    assert!(main_m.contains("stablehlo.abs"));
    assert!(main_m.contains("-> tensor<1280x5120xbf16>"));

    let ds_m = emit_qwen3_vl_vision_merger(&Qwen3VlVisionMergerHloSpec {
        postshuffle_norm: true,
        ..merger_base
    })?;
    assert_dot_precisions(&ds_m, 0, 2);
    assert!(ds_m.contains("%norm_w: tensor<4608xbf16>"));
    assert!(ds_m.contains("-> tensor<1280x5120xbf16>"));
    Ok(())
}

#[test]
fn emits_video_dit_qk_flash_chunked_ffn_lora_and_dual_heads() -> Result<()> {
    let scale = 1.0f32 / 128.0f32.sqrt();
    let flash_base = FlashAttentionHloSpec {
        rows: 2500,
        heads: 8,
        head_dim: 128,
        head_chunk: 2,
        q_tile: 256,
        k_tile: 1024,
        scale,
        mask_last_key_tile: false,
    };
    let flash = emit_bf16_flash_attention(&flash_base)?;
    assert_dot_precisions(&flash, 0, 2);
    assert!(flash.contains("tensor<2x256x1024xf32>"));
    assert!(flash.contains("dense<2500> : tensor<i32>"));
    assert!(flash.contains("%k_while:7"));
    assert!(flash.contains("limit_indices = array<i64: 2, 2500, 128>"));

    let flash_masked = emit_bf16_flash_attention(&FlashAttentionHloSpec {
        mask_last_key_tile: true,
        ..flash_base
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
    assert_lora_rounding(&vid_blk, &["q_2d", "k_2d", "v_2d", "aout", "fup", "fout"]);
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
    assert_lora_rounding(&ref_lora, &["q_2d", "k_2d", "v_2d", "aout", "up", "ff_out"]);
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
    let heads_base = VideoNormOutHeadsHloSpec {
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
    };
    let heads_chunked = emit_h3_video_norm_out_heads(&heads_base)?;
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
        timesteps: 3,
        row_chunk: 0,
        ..heads_base
    })?;
    assert_dot_precisions(&heads_direct, 2, 0);
    assert!(!heads_direct.contains("%v_while"));

    let lora_br = emit_bf16_lora_branch(2500, 5376, 128, 7168)?;
    assert_dot_precisions(&lora_br, 0, 2);
    assert_lora_rounding(&lora_br, &["lora"]);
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

    // Qwen3-VL causal Q+K-tiled native GQA with fused QKV & gate+up (6 BF16 dots vs 9).
    let qwen_tiled_base = Qwen3VlTiledLayerHloSpec {
        rows: 2044,
        hidden: 5120,
        heads: 64,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 25600,
        kv_head_chunk: 2,
        q_tile: 256,
        k_tile: 256,
        rms_norm_eps: 1e-6,
        causal: true,
    };
    let qwen_causal = emit_qwen3_vl_text_layer_tiled(&qwen_tiled_base)?;
    assert_dot_precisions(&qwen_causal, 0, 6);
    assert!(qwen_causal.contains("%wqkv: tensor<10240x5120xbf16>"));
    assert!(qwen_causal.contains("%wgate_up: tensor<51200x5120xbf16>"));
    assert!(qwen_causal.contains("tensor<2x8x256x256xf32>"));
    assert!(qwen_causal.contains("%ik_causal_lim = stablehlo.divide"));
    assert!(!qwen_causal.contains("%k_rep") && !qwen_causal.contains("%v_rep"));
    assert!(qwen_causal.contains("limit_indices = array<i64: 2, 8, 2044, 128>"));

    // kv_head_chunk == kv_heads omits outer head loop; non-causal omits %ik_causal_lim.
    let qwen_single = emit_qwen3_vl_text_layer_tiled(&Qwen3VlTiledLayerHloSpec {
        rows: 512,
        kv_head_chunk: 8,
        causal: false,
        ..qwen_tiled_base
    })?;
    assert!(!qwen_single.contains("%attn_while"));
    assert!(!qwen_single.contains("%ik_causal_lim"));

    // DiT token refiner Q+K-tiled with fused QKV and online LoRA (16 BF16 dots vs 20).
    let ref_tiled = emit_h3_dit_refiner_block_tiled(&DitRefinerTiledHloSpec {
        rows: 2044,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        head_chunk: 2,
        q_tile: 256,
        k_tile: 512,
        lora_rank: 128,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    })?;
    assert_dot_precisions(&ref_tiled, 0, 16);
    assert_lora_rounding(&ref_tiled, &["qkv", "aout", "up", "ff_out"]);
    assert!(ref_tiled.contains("%wqkv: tensor<21504x5376xbf16>"));
    assert!(ref_tiled.contains("%wqkv_a: tensor<384x5376xbf16>"));
    assert!(ref_tiled.contains("tensor<2x1x256x512xf32>"));

    // Fused-QKV H3 Video DiT block targeting v6e (q_tile=1024, k_tile=2048, hc=1).
    let dit_v6 = emit_h3_dit_block_fused_qkv(&DitBlockHloSpec {
        head_chunk: 1,
        q_tile: 1024,
        k_tile: 2048,
        ..vid_spec
    })?;
    assert_dot_precisions(&dit_v6, 0, 16);
    assert_lora_rounding(&dit_v6, &["qkv", "aout", "fup", "fout"]);
    assert_eq!(dit_v6.matches("\"stablehlo.gather\"").count(), 1);
    assert!(dit_v6.contains("%wqkv: tensor<21504x5376xbf16>"));
    assert!(dit_v6.contains("%wqkv_a: tensor<384x5376xbf16>"));
    assert!(dit_v6.contains("tensor<1x1x1024x2048xf32>"));
    assert!(dit_v6.contains("limit_indices = array<i64: 1, 1, 40045, 128>"));

    // Invalid tiled/fused-QKV specs error explicitly.
    assert!(
        emit_qwen3_vl_text_layer_tiled(&Qwen3VlTiledLayerHloSpec {
            rows: 256,
            kv_head_chunk: 3,
            q_tile: 128,
            k_tile: 128,
            ..qwen_tiled_base
        })
        .is_err()
    );
    assert!(
        emit_h3_dit_block_fused_qkv(&DitBlockHloSpec {
            head_chunk: 1,
            q_tile: 1024,
            k_tile: 0,
            lora_rank: 0,
            ..vid_spec
        })
        .is_err()
    );
    Ok(())
}

mod audio_vae_ops;
