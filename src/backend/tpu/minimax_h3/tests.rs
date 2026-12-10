use super::*;
use crate::backend::tpu::gate_support::{stitch_naive_bf16, test_topology};

fn test_vae_spec() -> ImageVaeSpec {
    ImageVaeSpec {
        in_channels: 3,
        out_channels: 3,
        latent_channels: 24,
        block_out_channels: vec![128, 256, 256, 512, 512, 1024],
        layers_per_block: 2,
        spatial_factors: vec![2, 2, 2, 2, 1, 1],
        temporal_factors: vec![1, 2, 2, 1, 1, 1],
        spatial_ratio: 16,
        temporal_ratio: 4,
        dim: 1024,
        layers: 24,
        heads: 16,
        head_dim: 64,
        registers: 4,
        ffn: 4096,
        rope_theta: 100.0,
        rope_dims: 32,
        norm_eps: 1e-5,
        groups: 32,
        encoder_eps: 1e-6,
        latents_mean: vec![0.0; 24],
        latents_std: vec![1.0; 24],
    }
}

fn test_image_spec() -> ImageSpec {
    ImageSpec {
        heads: 56,
        head_dim: 128,
        hidden: 5376,
        layers: 50,
        refiner_layers: 2,
        ffn: 14336,
        in_channels: 24,
        patch: [1, 2, 2],
        text_dim: 5120,
        freq_dim: 256,
        time_hidden: 5376,
        time_dim: 2688,
        rope_freq_dim: 16,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
        final_norm_eps: 1e-5,
        pdd_heads: 6,
    }
}

#[test]
fn vae_rotary_table_matches_2d_grid_and_transpose_perturbs_off_diagonal() -> Result<()> {
    let spec = test_vae_spec();
    let normal = vae_2d_rotary_table(&spec, 16, 16)?;
    let swapped = vae_2d_rotary_table_with_transpose(&spec, 16, 16, true)?;
    let tokens = 16 * 16 + 5;
    assert_eq!(normal.len(), tokens * 32);
    assert_eq!(swapped.len(), tokens * 32);
    // Suffix register + cls tokens sit at (0, 0): cos=1, sin=0.
    for t in 256..tokens {
        let row = &normal[t * 32..(t + 1) * 32];
        assert!(row[..16].iter().all(|&v| v == bf16::ONE));
        assert!(row[16..].iter().all(|&v| v == bf16::ZERO));
    }
    // Diagonal token (0, 0) has h == w so swap leaves it unchanged; off-diagonal (0, 1) differs.
    assert_eq!(&normal[0..32], &swapped[0..32]);
    assert_ne!(&normal[32..64], &swapped[32..64]);
    Ok(())
}

#[test]
fn splice_vision_rows_and_edit_adaln_unpin_invariants() -> Result<()> {
    let mut embeds = vec![bf16::from_f32(1.0); 5 * 4];
    let vis = vec![bf16::from_f32(9.0); 2 * 4];
    let splices = [crate::media::vision_input::SpliceRange {
        chunk_rows: 1..3,
        feature_rows: 0..2,
    }];
    splice_vision_rows(&mut embeds, &vis, &splices, 4)?;
    assert!(embeds[0..4].iter().all(|&v| v == bf16::from_f32(1.0)));
    assert!(embeds[4..12].iter().all(|&v| v == bf16::from_f32(9.0)));
    assert!(embeds[12..20].iter().all(|&v| v == bf16::from_f32(1.0)));
    assert!(splice_vision_rows(&mut embeds, &vis[..4], &splices, 4).is_err());

    // Inverted SpliceRange, empty merged_vision, and non-finite vision entries error.
    let (c_hi, c_lo) = (std::hint::black_box(3usize), 1usize);
    let (f_hi, f_lo) = (std::hint::black_box(2usize), 0usize);
    let inverted = [crate::media::vision_input::SpliceRange {
        chunk_rows: c_hi..c_lo,
        feature_rows: f_hi..f_lo,
    }];
    assert!(splice_vision_rows(&mut embeds, &vis, &inverted, 4).is_err());
    assert!(splice_vision_rows(&mut embeds, &[], &splices, 4).is_err());
    let mut nan_vis = vis;
    nan_vis[3] = bf16::NAN;
    assert!(splice_vision_rows(&mut embeds, &nan_vis, &splices, 4).is_err());

    // Conditioner input validation: prompt_rows mismatch, deepstack overflow, and text-only deepstack.
    let plan_5 = PositionPlan::text(5, 5)?;
    let plan_3 = PositionPlan::text(3, 3)?;
    let mut text_embeds = [bf16::ONE; 3 * 4];
    let mut prep = |pos_plan: &PositionPlan, deepstack: &[Vec<bf16>]| {
        prepare_conditioner_inputs(
            &MultimodalConditionerInput {
                token_ids: &[1, 2, 3],
                pos_plan,
                merged_vision: &[],
                deepstack,
            },
            &mut text_embeds,
            4,
        )
    };
    assert!(prep(&plan_5, &[]).is_err());
    let too_many_ds = vec![vec![bf16::ONE; 4]; TEXT_ENCODER_LAYER + 1];
    assert!(prep(&plan_3, &too_many_ds).is_err());
    let orphan_ds = [vec![bf16::ONE; 4]];
    assert!(prep(&plan_3, &orphan_ds).is_err());
    assert!(prep(&plan_3, &[])?.is_empty());

    // Edit layout with 1 reference (4x4 latent -> 4 ref rows) and target (4x4 latent -> 4 tgt rows).
    let spec = test_image_spec();
    let text_tags = vec![1u8, 0, 0, 1];
    let layout = image_layout(&spec, &text_tags, &[(4, 4)], 4, 4)?;
    assert_eq!(layout.reference_rows, 4);
    assert_eq!(layout.text_indices.len(), 4);
    assert_eq!(layout.image_indices.len(), 8);
    let schedule = ImageSchedule::published()?;
    let row_plan = image_row_plan(&layout, &schedule)?;
    let adaln = AdalnPlan::from_tags(&layout.token_tags, &row_plan)?;
    // 6 schedule timesteps + KEYFRAME_NOISE_AUG (0.999) = 7 distinct timesteps.
    assert_eq!(adaln.timesteps.len(), 7);
    // Step 0: ref rows [4..8] differ from target rows [8..12] in both timestep and pair index.
    assert_ne!(adaln.row_timesteps[0][4], adaln.row_timesteps[0][8]);
    assert_ne!(adaln.row_pairs[0][4], adaln.row_pairs[0][8]);
    Ok(())
}

#[test]
fn conditioner_plan_uses_measured_peak_and_rejects_hbm_overflow() -> Result<()> {
    let layer_bytes = 975_200_000u64;
    let gib = 1024 * 1024 * 1024u64;
    let mib = 1024 * 1024u64;
    let persistent = conditioner_persistent_hbm_bytes(1024, 5120, 128, 3)?;
    assert_eq!(persistent, 5 * 1024 * 5120 * 2 + 1024 * 128 * 2);

    // Tight HBM where old hand constants (32 MiB + 128 MiB) fit, while measured peak overflows.
    let tight_topo = test_topology("TPU test", 2 * gib, 32 * gib);
    let host_placements =
        derive_conditioner_host_placements(&tight_topo, layer_bytes, TEXT_ENCODER_LAYER)?;
    assert_eq!(host_placements.len(), TEXT_ENCODER_LAYER);
    assert!(
        host_placements
            .iter()
            .all(|&p| p != BlockPlacement::HbmResident)
    );
    assert!(
        derive_conditioner_exec_plan(
            &tight_topo,
            layer_bytes,
            TEXT_ENCODER_LAYER,
            persistent,
            layer_bytes + 700 * mib,
        )
        .is_err()
    );

    // Usable HBM fitting 1 block + measured workspace but not 2 drops prefetch_depth from 2 to 1.
    let single_buf_topo = TpuTopology {
        hbm_limit_bytes: 3 * gib,
        ..tight_topo
    };
    let single_plan = derive_conditioner_exec_plan(
        &single_buf_topo,
        layer_bytes,
        TEXT_ENCODER_LAYER,
        persistent,
        layer_bytes + 700 * mib,
    )?;
    assert_eq!(single_plan.prefetch_depth, 1);
    assert_eq!(single_plan.count(BlockPlacement::HbmResident), 0);

    // v6e1 32 GiB HBM gets double-buffered host-streamed execution with 0 HBM-resident layers.
    let v6e1_topo = test_topology("TPU v6 lite", 32 * gib, 160 * gib);
    let v6e1_plan = derive_conditioner_exec_plan(
        &v6e1_topo,
        layer_bytes,
        TEXT_ENCODER_LAYER,
        persistent,
        layer_bytes + 700 * mib,
    )?;
    assert_eq!(v6e1_plan.prefetch_depth, 2);
    assert_eq!(v6e1_plan.count(BlockPlacement::HbmResident), 0);

    // Exact head-chunk divisibility across direct (<=128), medium (<=512), and long (>512) row regimes.
    assert_eq!(
        (
            qwen_head_chunk(128, 64),
            qwen_head_chunk(256, 64),
            qwen_head_chunk(1024, 64),
        ),
        (64, 8, 4)
    );
    assert_eq!(
        (
            refiner_head_chunk(128, 56),
            refiner_head_chunk(256, 56),
            refiner_head_chunk(1024, 56),
        ),
        (56, 8, 2)
    );
    assert_eq!(
        (
            qwen_head_chunk(256, 15),
            qwen_head_chunk(1024, 15),
            refiner_head_chunk(256, 15),
            refiner_head_chunk(1024, 15),
        ),
        (5, 3, 5, 1)
    );
    Ok(())
}

#[test]
fn select_image_vae_tile_batch_scales_with_hbm_and_rejects_overflow() -> Result<()> {
    let spec = test_vae_spec();
    let patch_w = spec.single_frame().patch_width();
    let patches = 16 * 16;
    let tokens = patches + spec.registers + 1;
    let gib = 1024 * 1024 * 1024u64;
    let total_weights = image_vae_total_weight_bytes(&spec, tokens, patch_w);

    // 1024x1024 (25 tiles) fits in a single pass on v5e1 (15 GiB) without a 16-tile cap.
    assert_eq!(
        select_image_vae_tile_batch(&spec, 25, tokens, patches, patch_w, 15 * gib)?,
        25
    );

    // Tight 1 GiB HBM accounts for depth-1 live activations and scales down to 6 tiles (3 passes).
    let ws8 = image_vae_block_workspace_bytes(&spec, 8, tokens);
    let live8 = image_vae_live_act_hbm_bytes(&spec, 8, tokens, patches, patch_w);
    assert!(total_weights + ws8 <= gib);
    assert!(total_weights + ws8 + live8 > gib);
    let tight_b = select_image_vae_tile_batch(&spec, 16, tokens, patches, patch_w, gib)?;
    assert_eq!(tight_b, 6);
    assert!(
        total_weights
            + image_vae_block_workspace_bytes(&spec, tight_b, tokens)
            + image_vae_live_act_hbm_bytes(&spec, tight_b, tokens, patches, patch_w)
            <= gib
    );

    // Usable HBM below 1-tile weights + workspace + live activations errors explicitly.
    let min_ws = image_vae_block_workspace_bytes(&spec, 1, tokens);
    let min_live = image_vae_live_act_hbm_bytes(&spec, 1, tokens, patches, patch_w);
    let min_need = total_weights + min_ws + min_live;
    assert_eq!(
        select_image_vae_tile_batch(&spec, 16, tokens, patches, patch_w, min_need)?,
        1
    );
    assert!(
        select_image_vae_tile_batch(&spec, 16, tokens, patches, patch_w, min_need - 1).is_err()
    );
    assert!(select_image_vae_tile_batch(&spec, 0, tokens, patches, patch_w, 15 * gib).is_err());
    Ok(())
}

#[test]
fn stitch_tiles_bf16_validates_geometry_and_matches_naive_bit_exact() -> Result<()> {
    // 3x4 multi-tile coprime layout with varying overlaps across 3 channels.
    let coprime_tiles = VaeTiles {
        height: 11,
        width: 13,
        rows: (vec![0, 7, 15], vec![4, 3]),
        cols: (vec![0, 9, 17, 24], vec![4, 5, 6]),
    };
    let raw: Vec<bf16> = (0..12 * 3 * 11 * 13)
        .map(|i| bf16::from_f32(((i * 37 + 19) % 251) as f32 / 64.0 - 2.0))
        .collect();
    let got = stitch_tiles_bf16(&raw, &coprime_tiles, 3, [26, 37])?;
    let want = stitch_naive_bf16(&raw, &coprime_tiles, 3, [26, 37], false)?;
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "coprime stitch diverged from naive reference"
    );

    // Triple-overlap layout where overlap exceeds per-tile owned span (v_ov > r_len).
    let heavy_tiles = VaeTiles {
        height: 5,
        width: 5,
        rows: (vec![0, 2, 4], vec![3, 3]),
        cols: (vec![0, 2, 4], vec![3, 3]),
    };
    let heavy_raw: Vec<bf16> = (0..9 * 2 * 5 * 5)
        .map(|i| bf16::from_f32(((i * 29 + 7) % 199) as f32 / 32.0 - 3.0))
        .collect();
    let heavy_got = stitch_tiles_bf16(&heavy_raw, &heavy_tiles, 2, [9, 9])?;
    let heavy_want = stitch_naive_bf16(&heavy_raw, &heavy_tiles, 2, [9, 9], false)?;
    assert!(
        heavy_got
            .iter()
            .zip(&heavy_want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );

    // Zero-overlap abutting tiles.
    let abut_tiles = VaeTiles {
        height: 4,
        width: 5,
        rows: (vec![0, 4], vec![0]),
        cols: (vec![0, 5], vec![0]),
    };
    let abut_raw: Vec<bf16> = (0..4 * 3 * 4 * 5)
        .map(|i| bf16::from_f32(((i * 17 + 3) % 127) as f32 / 16.0))
        .collect();
    let abut_got = stitch_tiles_bf16(&abut_raw, &abut_tiles, 3, [8, 10])?;
    let abut_want = stitch_naive_bf16(&abut_raw, &abut_tiles, 3, [8, 10], false)?;
    assert!(
        abut_got
            .iter()
            .zip(&abut_want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );

    // Unpatchify sanity check: 2x2 latent patches of 2x2 pixels, 2 channels.
    let mut patches = Vec::new();
    for ly in 0..2 {
        for lx in 0..2 {
            for c in 0..2 {
                for py in 0..2 {
                    for px in 0..2 {
                        let y = ly * 2 + py;
                        let x = lx * 2 + px;
                        patches.push(bf16::from_f32((c * 100 + y * 10 + x) as f32));
                    }
                }
            }
        }
    }
    let mut planar = vec![bf16::ZERO; 2 * 16];
    unpatchify_vae_tile_bf16(&patches, &mut planar, (2, 2, 2, 2));
    for c in 0..2 {
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(
                    planar[c * 16 + y * 4 + x],
                    bf16::from_f32((c * 100 + y * 10 + x) as f32)
                );
            }
        }
    }

    // Malformed geometry, OOB, cross-channel gap, and overflow cases error.
    let buf_2x2 = [bf16::ONE; 4 * 2 * 16];
    let check_bad = |h: usize,
                     w: usize,
                     rows: (Vec<usize>, Vec<usize>),
                     cols: (Vec<usize>, Vec<usize>),
                     ch: usize,
                     extent: [usize; 2]| {
        let tiles = VaeTiles {
            height: h,
            width: w,
            rows,
            cols,
        };
        assert!(stitch_tiles_bf16(&buf_2x2, &tiles, ch, extent).is_err());
    };
    check_bad(
        4,
        4,
        (vec![1, 3], vec![2]),
        (vec![0, 2], vec![2]),
        2,
        [6, 6],
    );
    check_bad(
        4,
        4,
        (vec![0, 2], vec![5]),
        (vec![0, 2], vec![2]),
        2,
        [6, 6],
    );
    check_bad(
        4,
        4,
        (vec![0, 5], vec![0]),
        (vec![0, 2], vec![2]),
        2,
        [9, 6],
    );
    check_bad(
        4,
        4,
        (vec![0, 2], vec![2]),
        (vec![0, 2], vec![2]),
        2,
        [7, 6],
    );
    check_bad(4, 4, (vec![0, 2], vec![]), (vec![0, 2], vec![2]), 2, [6, 6]);
    check_bad(4, 4, (vec![], vec![]), (vec![0], vec![]), 2, [4, 4]);
    check_bad(4, 4, (vec![0], vec![]), (vec![0], vec![]), 0, [4, 4]);
    check_bad(
        usize::MAX,
        2,
        (vec![0], vec![]),
        (vec![0], vec![]),
        2,
        [4, 2],
    );
    Ok(())
}

#[test]
fn qwen_layer_bytes_widens_u32_and_checks_u64_and_disk_layers_counts_pageable() -> Result<()> {
    fn make_spec(
        hidden: u32,
        q_width: u32,
        kv_heads: u32,
        head_dim: u32,
        intermediate: u32,
    ) -> ModelSpec {
        ModelSpec {
            abi_version: 1,
            architecture: Architecture::Qwen3Vl,
            hidden,
            intermediate,
            vocab: 1024,
            q_heads: 64,
            kv_heads,
            head_dim,
            q_width,
            max_position: 4096,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rotary_dim: head_dim,
            linear_format: crate::model_spec::LinearFormat::Bf16,
            expert_format: None,
            eos: vec![0],
            layers: Vec::new(),
            moe: None,
            gdn: None,
            glm5_next: None,
            deepseek_v41: None,
            logit_softcap: None,
            per_layer_input: None,
            canvas_length: None,
            diffusion: None,
            mtp_layers: 0,
            vision: None,
            audio: None,
        }
    }

    // Production Qwen3-VL-32B layer bytes.
    let prod = make_spec(5120, 8192, 8, 128, 25600);
    assert_eq!(qwen_layer_bytes(&prod)?, 975_196_672);

    // kv_heads * head_dim exceeds u32::MAX (10^10 > 2^32 - 1) and fits in u64.
    let wide_u32 = make_spec(2, 0, 100_000, 100_000, 0);
    assert_eq!(qwen_layer_bytes(&wide_u32)?, 80_000_400_008);

    // True u64 overflow returns an error.
    let overflow_u64 = make_spec(u32::MAX, 0, u32::MAX, u32::MAX, 0);
    assert!(qwen_layer_bytes(&overflow_u64).is_err());

    // When has_pinned_host == false, both PageableHostStreamed and DiskStreamed count in disk_layers.
    let gib = 1024 * 1024 * 1024u64;
    let layer_bytes = qwen_layer_bytes(&prod)?;
    let no_pinned_tight = TpuTopology {
        has_pinned_host: false,
        ..test_topology("TPU test", 32 * gib, 16 * gib)
    };
    let mixed =
        derive_conditioner_host_placements(&no_pinned_tight, layer_bytes, TEXT_ENCODER_LAYER)?;
    assert!(mixed.contains(&BlockPlacement::PageableHostStreamed));
    assert!(mixed.contains(&BlockPlacement::DiskStreamed));
    assert_eq!(conditioner_layer_counts(&mixed), (0, TEXT_ENCODER_LAYER));
    Ok(())
}

#[test]
fn image_dit_plan_accounts_for_refined_text_and_refiner_staging_slot() -> Result<()> {
    let spec = test_image_spec();
    let gib = 1024 * 1024 * 1024u64;
    let mib = 1024 * 1024u64;
    let active_block = active_dit_block_bytes(&spec);
    let non_weight = 512 * mib;
    let compiled_peak = active_block + non_weight;
    let (text_rows, total_rows, adaln_pairs) = (1024usize, 4096usize, 14usize);
    let refined_text_bytes = (text_rows * spec.hidden * 2) as u64;
    let base_ws = (spec.layers * adaln_pairs * 6 * spec.hidden * 2) as u64
        + DIT_ACTIVE_BLOCK_BYTES_HEADROOM
        + (total_rows * spec.hidden * 4) as u64
        + refined_text_bytes
        + non_weight;

    // Streamed v5e1 plan includes refined_text_bytes without double-charging refiner staging.
    let v5e1 = test_topology("TPU v5 lite", 16 * gib, 64 * gib);
    let streamed = derive_image_dit_plan(
        &v5e1,
        &spec,
        (text_rows, total_rows, adaln_pairs),
        active_block,
        compiled_peak,
    )?;
    assert_eq!(streamed.prefetch_depth, 2);
    assert_eq!(streamed.exec_workspace_bytes, base_ws);

    // Tight all-resident boundary (50 blocks fit without refiner slot, fail with 770.7 MB slot) spills.
    let target_usable = base_ws + 50 * active_block + 128 * mib;
    let tight_all_res = TpuTopology {
        hbm_baseline_used_bytes: 60 * gib - target_usable,
        ..test_topology("TPU large", 64 * gib, 64 * gib)
    };
    let spilled = derive_image_dit_plan(
        &tight_all_res,
        &spec,
        (text_rows, total_rows, adaln_pairs),
        active_block,
        compiled_peak,
    )?;
    assert!(spilled.prefetch_depth >= 1);
    assert!(spilled.count(BlockPlacement::HbmResident) < 50);
    assert_eq!(spilled.exec_workspace_bytes, base_ws);
    assert!(spilled.hbm_peak_accounted_bytes() <= spilled.usable_hbm_bytes);

    // Ample 64 GiB HBM keeps all 50 blocks resident with prefetch_depth==0 and accounts for refiner slot.
    let ample = TpuTopology {
        hbm_baseline_used_bytes: 0,
        ..tight_all_res
    };
    let all_res = derive_image_dit_plan(
        &ample,
        &spec,
        (text_rows, total_rows, adaln_pairs),
        active_block,
        compiled_peak,
    )?;
    assert_eq!(all_res.prefetch_depth, 0);
    assert_eq!(all_res.count(BlockPlacement::HbmResident), 50);
    assert_eq!(all_res.exec_workspace_bytes, base_ws + active_block);
    assert!(all_res.hbm_peak_accounted_bytes() <= all_res.usable_hbm_bytes);
    Ok(())
}
