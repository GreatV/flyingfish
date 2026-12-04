use super::*;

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
fn unpatchify_and_stitch_match_vertical_then_horizontal_raw_blend() -> Result<()> {
    // 2x2 grid of 4x4 tiles with 2-px overlap -> 6x6 canvas, 1 channel.
    let tiles = VaeTiles {
        height: 4,
        width: 4,
        rows: (vec![0, 2], vec![2]),
        cols: (vec![0, 2], vec![2]),
    };
    let vals = [1.0f32, 3.0, 5.0, 9.0];
    let mut raw = Vec::new();
    for &v in &vals {
        raw.extend(std::iter::repeat_n(bf16::from_f32(v), 16));
    }
    let stitched = stitch_tiles_bf16(&raw, &tiles, 1, [6, 6])?;
    // Corner (y=2, x=2): tile(1,1)=9 blended vertically at y=0 (w=0) with tile(0,1)=3 -> 3,
    // then blended horizontally at x=0 (w=0) with raw tile(1,0)=5 -> 5.
    assert_eq!(stitched[2 * 6 + 2], bf16::from_f32(5.0));
    // (y=3, x=3): tile(1,1)=9 blended vertically at y=1 (w=0.5) with tile(0,1)=3 -> 6,
    // then blended horizontally at x=1 (w=0.5) with raw tile(1,0)=5 -> 5.5.
    assert_eq!(stitched[3 * 6 + 3], bf16::from_f32(5.5));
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
    Ok(())
}

#[test]
fn splice_vision_rows_and_edit_adaln_unpin_invariants() -> Result<()> {
    let mut embeds = vec![bf16::from_f32(1.0); 5 * 4];
    let vis = vec![bf16::from_f32(9.0); 2 * 4];
    let splices = vec![crate::vision_input::SpliceRange {
        chunk_rows: 1..3,
        feature_rows: 0..2,
    }];
    splice_vision_rows(&mut embeds, &vis, &splices, 4)?;
    assert!(embeds[0..4].iter().all(|&v| v == bf16::from_f32(1.0)));
    assert!(embeds[4..12].iter().all(|&v| v == bf16::from_f32(9.0)));
    assert!(embeds[12..20].iter().all(|&v| v == bf16::from_f32(1.0)));
    // Mismatched feature length must error.
    assert!(splice_vision_rows(&mut embeds, &vis[..4], &splices, 4).is_err());

    // Edit layout with 1 reference (4x4 latent -> 4 ref rows) and target (4x4 latent -> 4 tgt rows).
    let spec = ImageSpec {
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
    };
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
    let tight_topo = TpuTopology {
        chip_kind: "TPU test".into(),
        hbm_limit_bytes: 2 * gib,
        hbm_baseline_used_bytes: 0,
        host_available_bytes: 32 * gib,
        has_pinned_host: true,
        h2d_bytes_per_s: None,
    };
    let host_placements =
        derive_conditioner_host_placements(&tight_topo, layer_bytes, TEXT_ENCODER_LAYER)?;
    assert_eq!(host_placements.len(), TEXT_ENCODER_LAYER);
    assert!(
        host_placements
            .iter()
            .all(|&p| p != BlockPlacement::HbmResident)
    );
    let err = derive_conditioner_exec_plan(
        &tight_topo,
        layer_bytes,
        TEXT_ENCODER_LAYER,
        persistent,
        layer_bytes + 700 * mib,
    )
    .expect_err("measured peak exceeding usable HBM must error");
    assert!(
        err.to_string().contains("exceeds usable HBM"),
        "unexpected error: {err:#}"
    );

    // Usable HBM fitting 1 block + measured workspace but not 2 drops prefetch_depth from 2 to 1.
    let single_buf_topo = TpuTopology {
        hbm_limit_bytes: 3 * gib,
        ..tight_topo.clone()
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
    let v6e1_topo = TpuTopology {
        chip_kind: "TPU v6 lite".into(),
        hbm_limit_bytes: 32 * gib,
        hbm_baseline_used_bytes: 0,
        host_available_bytes: 160 * gib,
        has_pinned_host: true,
        h2d_bytes_per_s: None,
    };
    let v6e1_plan = derive_conditioner_exec_plan(
        &v6e1_topo,
        layer_bytes,
        TEXT_ENCODER_LAYER,
        persistent,
        layer_bytes + 700 * mib,
    )?;
    assert_eq!(v6e1_plan.prefetch_depth, 2);
    assert_eq!(v6e1_plan.count(BlockPlacement::HbmResident), 0);
    assert_eq!(
        v6e1_plan.blocks,
        derive_conditioner_host_placements(&v6e1_topo, layer_bytes, TEXT_ENCODER_LAYER)?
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

    // 1024x1024 (25 tiles) fits in a single pass on v5e1 (15 GiB) and v6e1 (30 GiB) without a 16-tile cap.
    assert_eq!(
        select_image_vae_tile_batch(&spec, 25, tokens, patches, patch_w, 15 * gib)?,
        25
    );
    assert_eq!(
        select_image_vae_tile_batch(&spec, 25, tokens, patches, patch_w, 30 * gib)?,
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
    let err = select_image_vae_tile_batch(&spec, 16, tokens, patches, patch_w, min_need - 1)
        .expect_err("HBM below 1-tile footprint including live activations must error");
    assert!(
        err.to_string().contains("exceed usable HBM"),
        "unexpected error: {err:#}"
    );
    assert!(select_image_vae_tile_batch(&spec, 0, tokens, patches, patch_w, 15 * gib).is_err());
    Ok(())
}

#[test]
fn stitch_tiles_bf16_validates_geometry_and_matches_naive_bit_exact() -> Result<()> {
    fn stitch_naive(
        tiles_data: &[bf16],
        tiles: &VaeTiles,
        channels: usize,
        [canvas_h, canvas_w]: [usize; 2],
    ) -> Vec<bf16> {
        let rows = tiles.rows.0.len();
        let cols = tiles.cols.0.len();
        let tile_h = tiles.height;
        let tile_w = tiles.width;
        let tile_plane = tile_h * tile_w;
        let tile_size = channels * tile_plane;
        let canvas_plane = canvas_h * canvas_w;
        let mut canvas = vec![bf16::ZERO; channels * canvas_plane];
        let blend = |a: bf16, b: bf16, pos: usize, ext: usize| -> bf16 {
            let p = bf16::from_f32(pos as f32).to_f32();
            let w = bf16::from_f32(p / ext as f32);
            let inv = bf16::from_f32(1.0f32 - w.to_f32());
            let ta = bf16::from_f32(a.to_f32() * inv.to_f32());
            let tb = bf16::from_f32(b.to_f32() * w.to_f32());
            bf16::from_f32(ta.to_f32() + tb.to_f32())
        };
        for y_out in 0..canvas_h {
            let mut r = 0usize;
            while r + 1 < rows && tiles.rows.0[r + 1] <= y_out {
                r += 1;
            }
            let y = y_out - tiles.rows.0[r];
            for x_out in 0..canvas_w {
                let mut c_tile = 0usize;
                while c_tile + 1 < cols && tiles.cols.0[c_tile + 1] <= x_out {
                    c_tile += 1;
                }
                let x = x_out - tiles.cols.0[c_tile];
                let cur_tile = (r * cols + c_tile) * tile_size;
                for ch in 0..channels {
                    let base = ch * tile_plane;
                    let mut v = tiles_data[cur_tile + base + y * tile_w + x];
                    if r > 0 && y < tiles.rows.1[r - 1] {
                        let above_y = y + tile_h - tiles.rows.1[r - 1];
                        let above_tile = ((r - 1) * cols + c_tile) * tile_size;
                        let a = tiles_data[above_tile + base + above_y * tile_w + x];
                        v = blend(a, v, y, tiles.rows.1[r - 1]);
                    }
                    if c_tile > 0 && x < tiles.cols.1[c_tile - 1] {
                        let left_x = x + tile_w - tiles.cols.1[c_tile - 1];
                        let left_tile = (r * cols + c_tile - 1) * tile_size;
                        let a = tiles_data[left_tile + base + y * tile_w + left_x];
                        v = blend(a, v, x, tiles.cols.1[c_tile - 1]);
                    }
                    canvas[ch * canvas_plane + y_out * canvas_w + x_out] = v;
                }
            }
        }
        canvas
    }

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
    let want = stitch_naive(&raw, &coprime_tiles, 3, [26, 37]);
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
    let heavy_want = stitch_naive(&heavy_raw, &heavy_tiles, 2, [9, 9]);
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
    let abut_want = stitch_naive(&abut_raw, &abut_tiles, 3, [8, 10]);
    assert!(
        abut_got
            .iter()
            .zip(&abut_want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );

    // Malformed geometry, OOB, cross-channel gap, and overflow cases error.
    let buf_2x2 = [bf16::ONE; 4 * 2 * 16];
    let bad_cases = [
        // Non-zero first start.
        (
            VaeTiles {
                height: 4,
                width: 4,
                rows: (vec![1, 3], vec![2]),
                cols: (vec![0, 2], vec![2]),
            },
            2,
            [6, 6],
        ),
        // Overlap >= tile height.
        (
            VaeTiles {
                height: 4,
                width: 4,
                rows: (vec![0, 2], vec![5]),
                cols: (vec![0, 2], vec![2]),
            },
            2,
            [6, 6],
        ),
        // Gap between tiles where y >= tile_h.
        (
            VaeTiles {
                height: 4,
                width: 4,
                rows: (vec![0, 5], vec![0]),
                cols: (vec![0, 2], vec![2]),
            },
            2,
            [9, 6],
        ),
        // Last tile does not cover canvas_h.
        (
            VaeTiles {
                height: 4,
                width: 4,
                rows: (vec![0, 2], vec![2]),
                cols: (vec![0, 2], vec![2]),
            },
            2,
            [7, 6],
        ),
        // Overlap count mismatch.
        (
            VaeTiles {
                height: 4,
                width: 4,
                rows: (vec![0, 2], Vec::new()),
                cols: (vec![0, 2], vec![2]),
            },
            2,
            [6, 6],
        ),
        // Empty starts.
        (
            VaeTiles {
                height: 4,
                width: 4,
                rows: (Vec::new(), Vec::new()),
                cols: (vec![0], Vec::new()),
            },
            2,
            [4, 4],
        ),
        // Zero channels.
        (
            VaeTiles {
                height: 4,
                width: 4,
                rows: (vec![0], Vec::new()),
                cols: (vec![0], Vec::new()),
            },
            0,
            [4, 4],
        ),
        // Tile element multiplication overflow.
        (
            VaeTiles {
                height: usize::MAX,
                width: 2,
                rows: (vec![0], Vec::new()),
                cols: (vec![0], Vec::new()),
            },
            2,
            [4, 2],
        ),
    ];
    for (tiles, ch, extent) in &bad_cases {
        assert!(
            stitch_tiles_bf16(&buf_2x2, tiles, *ch, *extent).is_err(),
            "malformed VaeTiles {tiles:?} ch={ch} extent={extent:?} must error"
        );
    }
    Ok(())
}

#[test]
fn splice_vision_rows_and_conditioner_inputs_reject_malformed_and_non_finite() -> Result<()> {
    let mut embeds = [bf16::from_f32(1.0); 5 * 4];
    let vis = [bf16::from_f32(2.0); 2 * 4];
    let valid_splices = [crate::vision_input::SpliceRange {
        chunk_rows: 1..3,
        feature_rows: 0..2,
    }];

    // Inverted SpliceRange with both ranges having len() == 0 errors.
    let (c_hi, c_lo) = (std::hint::black_box(3usize), 1usize);
    let (f_hi, f_lo) = (std::hint::black_box(2usize), 0usize);
    let inverted_both = [crate::vision_input::SpliceRange {
        chunk_rows: c_hi..c_lo,
        feature_rows: f_hi..f_lo,
    }];
    assert!(splice_vision_rows(&mut embeds, &vis, &inverted_both, 4).is_err());

    let inverted_feat = [crate::vision_input::SpliceRange {
        chunk_rows: 1..3,
        feature_rows: f_hi..f_lo,
    }];
    assert!(splice_vision_rows(&mut embeds, &vis, &inverted_feat, 4).is_err());

    // Non-empty splices with empty merged_vision error.
    assert!(splice_vision_rows(&mut embeds, &[], &valid_splices, 4).is_err());

    // Non-finite values (NaN and Inf) in merged_vision error.
    let mut nan_vis = vis;
    nan_vis[3] = bf16::NAN;
    assert!(splice_vision_rows(&mut embeds, &nan_vis, &valid_splices, 4).is_err());
    let mut inf_vis = vis;
    inf_vis[0] = bf16::INFINITY;
    assert!(splice_vision_rows(&mut embeds, &inf_vis, &valid_splices, 4).is_err());

    // Conditioner input validation: prompt_rows mismatch, deepstack overflow, and text-only deepstack.
    let plan_5 = PositionPlan::text(5, 5)?;
    let mut text_embeds = [bf16::ONE; 3 * 4];
    assert!(
        prepare_conditioner_inputs(
            &MultimodalConditionerInput {
                token_ids: &[1, 2, 3],
                pos_plan: &plan_5,
                merged_vision: &[],
                deepstack: &[],
            },
            &mut text_embeds,
            4,
        )
        .is_err()
    );
    let plan_3 = PositionPlan::text(3, 3)?;
    let too_many_ds = vec![vec![bf16::ONE; 4]; TEXT_ENCODER_LAYER + 1];
    assert!(
        prepare_conditioner_inputs(
            &MultimodalConditionerInput {
                token_ids: &[1, 2, 3],
                pos_plan: &plan_3,
                merged_vision: &[],
                deepstack: &too_many_ds,
            },
            &mut text_embeds,
            4,
        )
        .is_err()
    );
    let orphan_ds = [vec![bf16::ONE; 4]];
    assert!(
        prepare_conditioner_inputs(
            &MultimodalConditionerInput {
                token_ids: &[1, 2, 3],
                pos_plan: &plan_3,
                merged_vision: &[],
                deepstack: &orphan_ds,
            },
            &mut text_embeds,
            4,
        )
        .is_err()
    );
    let splices = prepare_conditioner_inputs(
        &MultimodalConditionerInput {
            token_ids: &[1, 2, 3],
            pos_plan: &plan_3,
            merged_vision: &[],
            deepstack: &[],
        },
        &mut text_embeds,
        4,
    )?;
    assert!(splices.is_empty());
    Ok(())
}

#[test]
fn head_chunk_helpers_enforce_exact_divisibility() {
    for heads in [1usize, 3, 6, 7, 12, 13, 15, 32, 42, 56, 64] {
        for rows in [1usize, 128, 129, 256, 512, 513, 2048] {
            let q_hc = qwen_head_chunk(rows, heads);
            assert!(
                q_hc > 0 && heads.is_multiple_of(q_hc),
                "qwen_head_chunk({rows}, {heads}) = {q_hc} does not divide {heads}"
            );
            let r_hc = refiner_head_chunk(rows, heads);
            assert!(
                r_hc > 0 && heads.is_multiple_of(r_hc),
                "refiner_head_chunk({rows}, {heads}) = {r_hc} does not divide {heads}"
            );
        }
    }
    assert_eq!(qwen_head_chunk(256, 6), 6);
    assert_eq!(qwen_head_chunk(1024, 6), 3);
    assert_eq!(qwen_head_chunk(256, 12), 6);
    assert_eq!(qwen_head_chunk(1024, 12), 4);
    assert_eq!(qwen_head_chunk(256, 15), 5);
    assert_eq!(qwen_head_chunk(1024, 15), 3);
    assert_eq!(qwen_head_chunk(256, 64), 8);
    assert_eq!(qwen_head_chunk(1024, 64), 4);
    assert_eq!(refiner_head_chunk(256, 6), 6);
    assert_eq!(refiner_head_chunk(1024, 6), 2);
    assert_eq!(refiner_head_chunk(256, 12), 6);
    assert_eq!(refiner_head_chunk(1024, 12), 2);
    assert_eq!(refiner_head_chunk(256, 15), 5);
    assert_eq!(refiner_head_chunk(1024, 15), 1);
    assert_eq!(refiner_head_chunk(256, 56), 8);
    assert_eq!(refiner_head_chunk(1024, 56), 2);
    assert_eq!(refiner_head_chunk(256, 42), 7);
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

    // When has_pinned_host == false, PageableHostStreamed layers stream from mmap and count in disk_layers.
    let gib = 1024 * 1024 * 1024u64;
    let layer_bytes = qwen_layer_bytes(&prod)?;
    let no_pinned_ample = TpuTopology {
        chip_kind: "TPU test".into(),
        hbm_limit_bytes: 32 * gib,
        hbm_baseline_used_bytes: 0,
        host_available_bytes: 160 * gib,
        has_pinned_host: false,
        h2d_bytes_per_s: None,
    };
    let placements =
        derive_conditioner_host_placements(&no_pinned_ample, layer_bytes, TEXT_ENCODER_LAYER)?;
    assert!(
        placements
            .iter()
            .all(|&p| p == BlockPlacement::PageableHostStreamed)
    );
    let (pinned, disk) = conditioner_layer_counts(&placements);
    assert_eq!(pinned, 0);
    assert_eq!(disk, TEXT_ENCODER_LAYER);

    let no_pinned_tight = TpuTopology {
        host_available_bytes: 16 * gib,
        ..no_pinned_ample
    };
    let mixed =
        derive_conditioner_host_placements(&no_pinned_tight, layer_bytes, TEXT_ENCODER_LAYER)?;
    let (mixed_pinned, mixed_disk) = conditioner_layer_counts(&mixed);
    assert_eq!(mixed_pinned, 0);
    assert_eq!(mixed_disk, TEXT_ENCODER_LAYER);
    Ok(())
}

#[test]
fn image_dit_plan_accounts_for_refined_text_and_refiner_staging_slot() -> Result<()> {
    let spec = ImageSpec {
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
    };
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
    let v5e1 = TpuTopology {
        chip_kind: "TPU v5 lite".into(),
        hbm_limit_bytes: 16 * gib,
        hbm_baseline_used_bytes: 0,
        host_available_bytes: 64 * gib,
        has_pinned_host: true,
        h2d_bytes_per_s: None,
    };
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
        chip_kind: "TPU large".into(),
        hbm_limit_bytes: 64 * gib,
        hbm_baseline_used_bytes: 60 * gib - target_usable,
        host_available_bytes: 64 * gib,
        has_pinned_host: true,
        h2d_bytes_per_s: None,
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
