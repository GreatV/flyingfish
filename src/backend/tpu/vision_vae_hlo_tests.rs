use super::*;

fn minimax_h3_enc_spec(zero_pad: bool) -> VaeEncFullTileHloSpec {
    VaeEncFullTileHloSpec {
        batch: 8,
        in_ch: 3,
        block_out_channels: vec![128, 256, 256, 512, 512, 1024],
        layers_per_block: 2,
        spatial_downsample_factors: vec![2, 2, 2, 2, 1, 1],
        latent_channels: 24,
        tile_h: 256,
        tile_w: 256,
        groups: 32,
        eps: 1e-6,
        zero_pad,
    }
}

#[test]
fn vae_enc_full_tile_fuses_minimax_h3_config_into_single_highest_module() -> Result<()> {
    let reflect = emit_h3_vae_enc_full_tile(&minimax_h3_enc_spec(false))?;
    let zero = emit_h3_vae_enc_full_tile(&minimax_h3_enc_spec(true))?;

    // 1 (%x) + 2 (conv_in) + 12*8 (resnets) + 3*2 (shortcuts) + 4*2 (downsamples) + 6 (out_head) = 119.
    assert_eq!(
        vae_enc_full_tile_arg_count(&minimax_h3_enc_spec(false))?,
        119
    );
    assert!(reflect.contains("-> tensor<8x48x16x16xf32>"));
    // 1 (conv_in) + 24 (resnet 3x3) + 3 (shortcut 1x1) + 4 (downsample) + 2 (conv_out + quant_conv) = 34 convs.
    let conv_lines: Vec<&str> = reflect
        .lines()
        .filter(|l| l.contains("stablehlo.convolution("))
        .collect();
    assert_eq!(conv_lines.len(), 34);
    for line in conv_lines {
        assert!(
            line.contains(
                "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
            ),
            "missing HIGHEST precision on conv: {line}"
        );
    }
    // Discriminating reflect-pad vs zero-pad control.
    assert!(reflect.contains("_top = \"stablehlo.slice\""));
    assert!(!zero.contains("_top = \"stablehlo.slice\""));
    assert_eq!(bucket_vae_enc_tile_batch(1, 8)?, 1);
    assert_eq!(bucket_vae_enc_tile_batch(3, 8)?, 4);
    assert_eq!(bucket_vae_enc_tile_batch(7, 8)?, 8);
    assert_eq!(bucket_vae_enc_tile_batch(16, 8)?, 8);
    Ok(())
}

#[test]
fn vision_block_bucketed_emits_qk_masked_softmax_and_matches_unpadded_oracle() -> Result<()> {
    assert_eq!(bucket_vision_rows(400, 4)?, 512);
    assert_eq!(bucket_vision_rows(1296, 4)?, 2048);
    assert_eq!(bucket_vision_rows(3600, 4)?, 4096);
    assert_eq!(bucket_vision_rows(5120, 4)?, 5120);
    assert_eq!(bucket_vision_rows(5124, 4)?, 6144);

    let mlir = emit_qwen3_vl_vision_block_bucketed(&Qwen3VlVisionBlockBucketedHloSpec {
        bucket_rows: 4096,
        hidden: 1152,
        heads: 16,
        head_dim: 72,
        intermediate: 4304,
        head_chunk: 4,
        q_tile: 256,
        k_tile: 1024,
        ln_eps: 1e-6,
    })?;
    assert!(mlir.contains("%valid_key_mask: tensor<4096xi1>"));
    assert!(mlir.contains("%k_while:4 = \"stablehlo.while\""));
    assert!(mlir.contains("stablehlo.select %mask_b, %scores_raw, %neg_inf_t"));
    assert!(mlir.contains("stablehlo.select %all_masked, %zero_2d, %m_new"));
    // Single-chunk variant skips outer head-chunk loop.
    let single_chunk = emit_qwen3_vl_vision_block_bucketed(&Qwen3VlVisionBlockBucketedHloSpec {
        bucket_rows: 512,
        hidden: 1152,
        heads: 16,
        head_dim: 72,
        intermediate: 4304,
        head_chunk: 16,
        q_tile: 256,
        k_tile: 256,
        ln_eps: 1e-6,
    })?;
    assert!(!single_chunk.contains("%attn_while"));
    assert!(single_chunk.contains("%k_while:4"));

    // Numeric oracle: Q+K online softmax with masked padded K/V (including an all-masked tail K-tile).
    let valid_rows = 11usize;
    let bucket_rows = 24usize;
    let k_tile = 8usize;
    let hd = 6usize;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut q = vec![0.0f32; bucket_rows * hd];
    let mut k = vec![0.0f32; bucket_rows * hd];
    let mut v = vec![0.0f32; bucket_rows * hd];
    for r in 0..valid_rows {
        for d in 0..hd {
            q[r * hd + d] = ((r * 7 + d * 3 + 1) as f32 * 0.17).sin();
            k[r * hd + d] = ((r * 5 + d * 11 + 2) as f32 * 0.13).cos();
            v[r * hd + d] = ((r * 13 + d * 2 + 5) as f32 * 0.11).sin();
        }
    }
    // Poison padded K/V rows with adversarial finite magnitudes (must produce 0.0 delta on valid Q rows).
    for r in valid_rows..bucket_rows {
        for d in 0..hd {
            k[r * hd + d] = 1.0e4;
            v[r * hd + d] = -5.0e3;
        }
    }
    // Unpadded exact reference over 0..valid_rows.
    let mut ref_out = vec![0.0f32; valid_rows * hd];
    for qr in 0..valid_rows {
        let mut scores = vec![0.0f32; valid_rows];
        let mut mx = f32::NEG_INFINITY;
        for (kr, slot) in scores.iter_mut().enumerate() {
            let dot: f32 = (0..hd).map(|d| q[qr * hd + d] * k[kr * hd + d]).sum();
            let s = dot * scale;
            *slot = s;
            mx = mx.max(s);
        }
        let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for (d, out_slot) in ref_out[qr * hd..(qr + 1) * hd].iter_mut().enumerate() {
            *out_slot = (0..valid_rows)
                .map(|kr| (exps[kr] / sum) * v[kr * hd + d])
                .sum();
        }
    }
    // Online-softmax K-tiled oracle matching emitted StableHLO (k_tiles = 3, tile 2 is 100% masked).
    let mut max_err = 0.0f32;
    for qr in 0..valid_rows {
        let mut mw = f32::NEG_INFINITY;
        let mut lw = 0.0f32;
        let mut ow = vec![0.0f32; hd];
        for kt in 0..(bucket_rows / k_tile) {
            let mut scores = [f32::NEG_INFINITY; 8];
            let mut tmax = f32::NEG_INFINITY;
            for (i, slot) in scores.iter_mut().enumerate().take(k_tile) {
                let kr = kt * k_tile + i;
                if kr < valid_rows {
                    let dot: f32 = (0..hd).map(|d| q[qr * hd + d] * k[kr * hd + d]).sum();
                    *slot = dot * scale;
                    tmax = tmax.max(*slot);
                }
            }
            let m_new = mw.max(tmax);
            let m_safe = if m_new == f32::NEG_INFINITY {
                0.0
            } else {
                m_new
            };
            let alpha = (mw - m_safe).exp();
            let mut psum = 0.0f32;
            let mut pv = vec![0.0f32; hd];
            for (i, &score) in scores.iter().enumerate().take(k_tile) {
                let p = (score - m_safe).exp();
                psum += p;
                let kr = kt * k_tile + i;
                for (d, pv_slot) in pv.iter_mut().enumerate() {
                    *pv_slot += p * v[kr * hd + d];
                }
            }
            lw = lw * alpha + psum;
            for (ow_slot, &pv_val) in ow.iter_mut().zip(&pv) {
                *ow_slot = *ow_slot * alpha + pv_val;
            }
            mw = m_new;
        }
        let l_safe = if lw == 0.0 { 1.0 } else { lw };
        for (d, &ow_val) in ow.iter().enumerate() {
            let got = ow_val / l_safe;
            assert!(got.is_finite());
            max_err = max_err.max((got - ref_out[qr * hd + d]).abs());
        }
    }
    assert!(max_err <= 1e-6, "masked Q+K online softmax err {max_err}");

    // Discriminating control: unmasking padded rows corrupts output dramatically.
    let mut unmasked_err = 0.0f32;
    for (d, &ref_val) in ref_out.iter().enumerate().take(hd) {
        let mut scores = vec![0.0f32; bucket_rows];
        let mut mx = f32::NEG_INFINITY;
        for (kr, slot) in scores.iter_mut().enumerate() {
            let dot: f32 = (0..hd).map(|j| q[j] * k[kr * hd + j]).sum();
            *slot = dot * scale;
            mx = mx.max(*slot);
        }
        let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let got: f32 = (0..bucket_rows)
            .map(|kr| (exps[kr] / sum) * v[kr * hd + d])
            .sum();
        unmasked_err = unmasked_err.max((got - ref_val).abs());
    }
    assert!(
        unmasked_err > 100.0,
        "control failed to detect poisoned padded K/V"
    );
    Ok(())
}

#[test]
fn audio_vae_fused_eliminates_degenerate_fir_convs_and_plans_exact_overlap_chunks() -> Result<()> {
    let spec = AudioVaeFusedHloSpec {
        batch: 2,
        latent_channels: 32,
        latent_dim: 2048,
        decoder_dim: 1024,
        decoder_rates: vec![5, 5, 2, 2, 2, 2, 2],
        decoder_kernel_sizes: vec![9, 9, 4, 4, 4, 4, 4],
        resblock_kernels: [3, 7, 11],
        resblock_dilations: [1, 3, 5],
        latent_frames: 200,
        alias_free: true,
    };
    let mlir = emit_h3_audio_vae_fused(&spec)?;
    assert!(mlir.contains("-> tensor<2x160000xf32>"));
    // 2 (pre) + 7 * (1 up + 3 * 6 resblock convs) + 1 (post) = 136 real F32 convs, 0 degenerate 1x1x12 FIR convs.
    let conv_lines: Vec<&str> = mlir
        .lines()
        .filter(|l| l.contains("stablehlo.convolution("))
        .collect();
    assert_eq!(conv_lines.len(), 136);
    assert!(
        !mlir.contains("tensor<1x1x12xf32>"),
        "degenerate 1x1x12 MXU FIR conv leaked into fused BigVGAN"
    );
    for line in conv_lines {
        assert!(
            line.contains(
                "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
            ),
            "missing HIGHEST precision on audio conv: {line}"
        );
    }

    // Exact receptive field and overlap-chunk coverage over arbitrary long clip (575 frames = 14.375 s).
    let rf = audio_vae_receptive_field_latent(
        &spec.decoder_rates,
        spec.resblock_kernels,
        spec.resblock_dilations,
    )?;
    assert_eq!(rf, 32, "unexpected BigVGAN RF: {rf}");
    let chunks = plan_audio_vae_overlap_chunks(575, 256, 48, 800)?;
    assert_eq!(chunks.len(), 3);
    let mut covered = 0usize;
    for ch in &chunks {
        assert_eq!(ch.in_len, 256);
        assert_eq!(ch.pad_right, 0);
        assert_eq!(ch.out_pcm_offset, covered * 800);
        assert_eq!(ch.out_pcm_len, ch.keep_len_latent * 800);
        if ch.in_start > 0 {
            assert!(ch.keep_start_latent >= rf);
        }
        covered += ch.keep_len_latent;
    }
    assert_eq!(covered, 575);
    Ok(())
}

#[test]
fn vae_block_qtiled_fused_qkv_uses_single_qkv_dot_and_axis0_group_slice() -> Result<()> {
    let spec = VaeBlockHloSpec {
        batch: 8,
        tokens: 1796,
        dim: 2048,
        heads: 32,
        head_dim: 64,
        ffn: 8192,
        rotary_dim: 48,
        norm_eps: 1e-5,
    };
    let mlir = emit_h3_vae_block_qtiled_fused_qkv(&spec, 4, 256)?;
    assert!(mlir.contains("%wqkv: tensor<6144x2048xbf16>"));
    assert!(!mlir.contains("%wq:"));
    assert!(
        mlir.contains("stablehlo.dynamic_slice\"(%qt_pad, %gi, %c0, %c0, %c0, %c0)"),
        "expected contiguous axis-0 group dynamic_slice"
    );
    assert!(
        mlir.contains("stablehlo.dynamic_update_slice\"(%wacc, %g_out, %gi, %c0, %c0, %c0, %c0)"),
        "expected contiguous axis-0 group dynamic_update_slice"
    );
    let single_grp = emit_h3_vae_block_qtiled_fused_qkv(&spec, 32, 256)?;
    assert!(!single_grp.contains("%attn_while"));
    assert!(single_grp.contains("%q_while:2"));
    Ok(())
}
