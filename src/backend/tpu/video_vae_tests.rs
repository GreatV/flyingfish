use super::*;

fn test_video_vae_spec() -> VaeSpec {
    VaeSpec {
        in_channels: 3,
        out_channels: 3,
        latent_channels: 24,
        block_out_channels: vec![128, 256, 512, 512],
        layers_per_block: 2,
        spatial_factors: vec![2, 2, 2, 2],
        temporal_factors: vec![1, 2, 2, 1],
        spatial_ratio: 16,
        temporal_ratio: 4,
        dim: 2048,
        layers: 36,
        heads: 32,
        head_dim: 64,
        registers: 4,
        ffn: 8192,
        rope_theta: 100.0,
        rope_dims: 48,
        norm_eps: 1e-5,
        clip_length: 17,
        token_drop: 3,
        groups: 32,
        encoder_eps: 1e-6,
        latents_mean: vec![0.0; 24],
        latents_std: vec![1.0; 24],
    }
}

fn naive_linear_blend_bf16(a: bf16, b: bf16, position: usize, extent: usize) -> bf16 {
    let p = bf16::from_f32(position as f32).to_f32();
    let w = bf16::from_f32(p / extent as f32);
    let inv = bf16::from_f32(1.0_f32 - w.to_f32());
    let ta = bf16::from_f32(a.to_f32() * inv.to_f32());
    let tb = bf16::from_f32(b.to_f32() * w.to_f32());
    bf16::from_f32(ta.to_f32() + tb.to_f32())
}

fn naive_stitch_tiles_reversed_bf16(
    tiles_data: &[bf16],
    tiles: &VaeTiles,
    channels: usize,
    canvas_extent: [usize; 2],
) -> Result<Vec<bf16>> {
    let [canvas_h, canvas_w] = canvas_extent;
    let rows = tiles.rows.0.len();
    let cols = tiles.cols.0.len();
    let tile_h = tiles.height;
    let tile_w = tiles.width;
    let tile_plane = tile_h * tile_w;
    let tile_size = channels * tile_plane;
    ensure!(tiles_data.len() == rows * cols * tile_size);
    let canvas_plane = canvas_h * canvas_w;
    let mut canvas = vec![bf16::ZERO; channels * canvas_plane];
    let row_starts = &tiles.rows.0;
    let row_overlaps = &tiles.rows.1;
    let col_starts = &tiles.cols.0;
    let col_overlaps = &tiles.cols.1;

    for y_out in 0..canvas_h {
        let mut r = 0usize;
        while r + 1 < rows && row_starts[r + 1] <= y_out {
            r += 1;
        }
        let y = y_out - row_starts[r];
        for x_out in 0..canvas_w {
            let mut c_tile = 0usize;
            while c_tile + 1 < cols && col_starts[c_tile + 1] <= x_out {
                c_tile += 1;
            }
            let x = x_out - col_starts[c_tile];
            let cur_tile = (r * cols + c_tile) * tile_size;
            for ch in 0..channels {
                let base = ch * tile_plane;
                let mut v = tiles_data[cur_tile + base + y * tile_w + x];
                if r > 0 && y < row_overlaps[r - 1] {
                    let above_y = y + tile_h - row_overlaps[r - 1];
                    let above_tile = ((r - 1) * cols + c_tile) * tile_size;
                    let a = tiles_data[above_tile + base + above_y * tile_w + x];
                    v = naive_linear_blend_bf16(v, a, y, row_overlaps[r - 1]);
                }
                if c_tile > 0 && x < col_overlaps[c_tile - 1] {
                    let left_x = x + tile_w - col_overlaps[c_tile - 1];
                    let left_tile = (r * cols + c_tile - 1) * tile_size;
                    let a = tiles_data[left_tile + base + y * tile_w + left_x];
                    v = naive_linear_blend_bf16(v, a, x, col_overlaps[c_tile - 1]);
                }
                canvas[ch * canvas_plane + y_out * canvas_w + x_out] = v;
            }
        }
    }
    Ok(canvas)
}

#[derive(Clone, Copy)]
struct NaiveTemporalGeom {
    channels: usize,
    clip_frames: usize,
    pre: usize,
    lead: usize,
    kept: usize,
    tail: usize,
    fade: usize,
    out_frames: usize,
    has_token_drop: bool,
}

fn naive_multi_clip_stitch(
    clips: &[Vec<bf16>],
    tiles: &VaeTiles,
    canvas_extent: [usize; 2],
    g: NaiveTemporalGeom,
    reverse_spatial: bool,
    enable_temporal: bool,
) -> Result<Vec<bf16>> {
    let [canvas_h, canvas_w] = canvas_extent;
    let canvas_plane = canvas_h * canvas_w;
    let planes_per_clip = g.channels * g.clip_frames;
    let chunks = clips.len();
    let total_before_trim = chunks * g.kept + if g.has_token_drop { g.tail } else { 0 };
    let mut out_full = vec![bf16::ZERO; g.channels * total_before_trim * canvas_plane];
    let mut prev_tail = vec![bf16::ZERO; g.channels * g.tail * canvas_plane];

    for (clip_idx, raw_tiles) in clips.iter().enumerate() {
        let clip_canvas = if reverse_spatial {
            naive_stitch_tiles_reversed_bf16(raw_tiles, tiles, planes_per_clip, canvas_extent)?
        } else {
            stitch_tiles_bf16(raw_tiles, tiles, planes_per_clip, canvas_extent)?
        };
        let dst_first = clip_idx * g.kept;
        let do_blend = clip_idx > 0 && g.fade > 0 && enable_temporal;
        for c in 0..g.channels {
            if do_blend {
                for f in 0..g.fade {
                    let a_base = (c * g.tail + f) * canvas_plane;
                    let b_base = (c * g.clip_frames + g.pre + f) * canvas_plane;
                    let o_base = (c * total_before_trim + dst_first + f) * canvas_plane;
                    for p in 0..canvas_plane {
                        out_full[o_base + p] = naive_linear_blend_bf16(
                            prev_tail[a_base + p],
                            clip_canvas[b_base + p],
                            f,
                            g.fade,
                        );
                    }
                }
                let span = (g.kept - g.fade) * canvas_plane;
                let src = (c * g.clip_frames + g.pre + g.fade) * canvas_plane;
                let dst = (c * total_before_trim + dst_first + g.fade) * canvas_plane;
                out_full[dst..dst + span].copy_from_slice(&clip_canvas[src..src + span]);
            } else {
                let span = g.kept * canvas_plane;
                let src = (c * g.clip_frames + g.pre) * canvas_plane;
                let dst = (c * total_before_trim + dst_first) * canvas_plane;
                out_full[dst..dst + span].copy_from_slice(&clip_canvas[src..src + span]);
            }
            if g.has_token_drop {
                let span = g.tail * canvas_plane;
                let src = (c * g.clip_frames + g.lead + g.pre) * canvas_plane;
                let dst = c * g.tail * canvas_plane;
                prev_tail[dst..dst + span].copy_from_slice(&clip_canvas[src..src + span]);
            }
        }
    }
    if g.has_token_drop {
        let span = g.tail * canvas_plane;
        for c in 0..g.channels {
            let src = c * g.tail * canvas_plane;
            let dst = (c * total_before_trim + chunks * g.kept) * canvas_plane;
            out_full[dst..dst + span].copy_from_slice(&prev_tail[src..src + span]);
        }
    }
    if g.out_frames == total_before_trim {
        Ok(out_full)
    } else {
        let mut trimmed = vec![bf16::ZERO; g.channels * g.out_frames * canvas_plane];
        let span = g.out_frames * canvas_plane;
        for c in 0..g.channels {
            let src = c * total_before_trim * canvas_plane;
            let dst = c * g.out_frames * canvas_plane;
            trimmed[dst..dst + span].copy_from_slice(&out_full[src..src + span]);
        }
        Ok(trimmed)
    }
}

#[test]
fn video_vae_runtime_bytes_placement_and_3d_unpatchify_temporal_blend() -> Result<()> {
    let spec = test_video_vae_spec();
    let blk = video_vae_block_runtime_bytes(&spec);
    assert_eq!(blk, 134_303_744);
    let fixed = video_vae_fixed_runtime_bytes(&spec, 1797);
    assert_eq!(fixed, 12_897_936);
    let pre_w = video_vae_pre_weight_bytes(&spec)?;
    let post_w = video_vae_post_weight_bytes(&spec, spec.patch_width())?;
    assert_eq!(pre_w + post_w + 1797 * spec.rope_dims as u64 * 2, fixed);
    // 36 blocks + fixed heads (excluding rotary 172,512 B) = 4,847,660,208 B.
    assert_eq!(blk * 36 + fixed - 1797 * 48 * 2, 4_847_660_208);

    // v5e1 (16.91 GB HBM) and v6e1 (33.55 GB HBM) both place all 36 blocks HBM-resident.
    let v5e_b = select_tile_batch(&spec, 28, 15 * GIB, blk * 36 + fixed, 1797, true);
    assert_eq!(v5e_b, 7);
    let v6e_b = select_tile_batch(&spec, 28, 30 * GIB, blk * 36 + fixed, 1797, true);
    assert_eq!(v6e_b, 14);
    // Continuous HBM/VMEM scaling with no 20 GiB cliff: 18 GiB picks 10 (3 iters), 10 GiB drops below 7,
    // and 64 GiB with smaller 512-token tiles batches all 28 tiles (exceeding the old hardcoded cap of 14).
    assert_eq!(
        select_tile_batch(&spec, 28, 18 * GIB, blk * 36 + fixed, 1797, true),
        10
    );
    assert_eq!(
        select_tile_batch(&spec, 28, 10 * GIB, blk * 36 + fixed, 1797, true),
        5
    );
    assert_eq!(
        select_tile_batch(&spec, 28, 64 * GIB, blk * 36 + fixed, 512, true),
        28
    );
    assert_eq!(select_qtiled_params(7, 1797, 32), (1, 256));
    assert_eq!(select_qtiled_params(14, 1797, 32), (1, 128));

    // 3D RoPE transpose_hw swaps (h, w) while leaving (t) and suffix tokens intact.
    let r0 = vae_3d_rotary_table(&spec, (2, 2, 3))?;
    let r1 = vae_3d_rotary_table_with_transpose(&spec, (2, 2, 3), true)?;
    assert_eq!(r0.len(), (2 * 2 * 3 + 5) * 48);
    assert_ne!(r0, r1);
    // Suffix tokens have cos = 1, sin = 0.
    let suffix_start = 12 * 48;
    assert!(
        r0[suffix_start..suffix_start + 24]
            .iter()
            .all(|&v| v == bf16::ONE)
    );
    assert!(
        r0[suffix_start + 24..suffix_start + 48]
            .iter()
            .all(|&v| v == bf16::ZERO)
    );

    // 3D unpatchify exact index mapping on (lf=2, lh=2, lw=2), (C=2, tr=2, sr=2).
    let mut patches = Vec::new();
    for lt in 0..2 {
        for ly in 0..2 {
            for lx in 0..2 {
                for c in 0..2 {
                    for pt in 0..2 {
                        for py in 0..2 {
                            for px in 0..2 {
                                let f = lt * 2 + pt;
                                let y = ly * 2 + py;
                                let x = lx * 2 + px;
                                patches
                                    .push(bf16::from_f32((c * 1000 + f * 100 + y * 10 + x) as f32));
                            }
                        }
                    }
                }
            }
        }
    }
    let mut planar = vec![bf16::ZERO; 2 * 4 * 4 * 4];
    unpatchify_video_tile_bf16(&patches, &mut planar, (2, 2, 2), (2, 2, 2));
    for c in 0..2 {
        for f in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    let got = planar[((c * 4 + f) * 4 + y) * 4 + x];
                    assert_eq!(
                        got,
                        bf16::from_f32((c * 1000 + f * 100 + y * 10 + x) as f32)
                    );
                }
            }
        }
    }

    // Temporal BF16 cross-fade over 5 frames matches exact (1 - f/5)*a + (f/5)*b.
    let tile1 = VaeTiles::whole(1, 1);
    let plan1 = SpatialStitchPlan::new(&tile1, [1, 1])?;
    let mut prev_tail = vec![bf16::from_f32(10.0); 5];
    let mut clip = vec![bf16::ZERO; 13];
    clip[3..8].fill(bf16::from_f32(20.0));
    let mut out = vec![bf16::ZERO; 10];
    let ctx1 = ClipStitchContext {
        plan: &plan1,
        channels: 1,
        clip_frames: 13,
        tile_plane: 1,
        pre: 3,
        lead: 8,
        kept: 5,
        tail: 5,
        fade: 5,
        out_frames: 10,
        has_token_drop: false,
    };
    fuse_clip_stitch_and_blend(
        &ctx1,
        ClipStitchStep {
            clip_idx: 1,
            chunks: 2,
            do_temporal_blend: true,
        },
        &clip,
        &mut prev_tail,
        &mut out,
    )?;
    assert_eq!(out[5], bf16::from_f32(10.0));
    assert_eq!(
        out[6],
        naive_linear_blend_bf16(bf16::from_f32(10.0), bf16::from_f32(20.0), 1, 5)
    );
    assert_eq!(
        out[9],
        naive_linear_blend_bf16(bf16::from_f32(10.0), bf16::from_f32(20.0), 4, 5)
    );

    // Reversed spatial stitch swaps overlap weights against stitch_tiles_bf16.
    let tiles = VaeTiles {
        height: 4,
        width: 4,
        rows: (vec![0, 2], vec![2]),
        cols: (vec![0, 2], vec![2]),
    };
    let mut raw = Vec::new();
    for &v in &[1.0_f32, 3.0, 5.0, 9.0] {
        raw.extend(std::iter::repeat_n(bf16::from_f32(v), 16));
    }
    let norm_ref = stitch_tiles_bf16(&raw, &tiles, 1, [6, 6])?;
    let norm_plan = SpatialStitchPlan::new(&tiles, [6, 6])?;
    let rev_plan = SpatialStitchPlan::new_reversed(&tiles, [6, 6])?;
    let mut norm_s = vec![bf16::ZERO; 36];
    let mut rev_s = vec![bf16::ZERO; 36];
    norm_plan.stitch_plane(
        TilePlaneSource {
            raw_tiles: &raw,
            tile_stride: 16,
            plane_off: 0,
        },
        &mut norm_s,
        None,
    );
    rev_plan.stitch_plane(
        TilePlaneSource {
            raw_tiles: &raw,
            tile_stride: 16,
            plane_off: 0,
        },
        &mut rev_s,
        None,
    );
    assert_eq!(norm_s, norm_ref);
    assert_eq!(norm_s[2 * 6 + 2], bf16::from_f32(5.0));
    // Reversed at (y=2, x=2): y=0 takes b=9, x=0 takes b=9 -> 9 (differs from 5).
    assert_eq!(rev_s[2 * 6 + 2], bf16::from_f32(9.0));
    assert_ne!(norm_s, rev_s);

    // hbm_limit_for_usable produces exact target_usable for forced 18-block cap on v5e1.
    let exec_ws = 172_677_264u64;
    let target_u = exec_ws + 2 * blk + 18 * blk;
    let lim = hbm_limit_for_usable(target_u, 0, 16_909_336_064);
    let cap_topo = TpuTopology {
        chip_kind: "TPU v5 lite".into(),
        hbm_limit_bytes: lim,
        hbm_baseline_used_bytes: 0,
        host_available_bytes: 42 * GIB,
        has_pinned_host: true,
        h2d_bytes_per_s: None,
    };
    assert_eq!(cap_topo.usable_hbm_bytes(), target_u);
    let fp = ModelFootprint {
        persistent_hbm_bytes: exec_ws,
        compiled_block_peak_bytes: blk,
        compiled_block_weight_arg_bytes: blk,
        block_weight_bytes: vec![blk; 36],
    };
    let cap_plan = TpuPlacementPlan::derive(&cap_topo, &fp)?;
    assert_eq!(cap_plan.count(BlockPlacement::HbmResident), 18);
    assert_eq!(cap_plan.count(BlockPlacement::PinnedHostStreamed), 18);
    Ok(())
}

#[test]
fn video_rgb8_rejects_overflow_and_parallel_matches_serial_bit_exact() -> Result<()> {
    let wrapped_len = 3usize.wrapping_mul(2usize.wrapping_mul(usize::MAX / 6 + 1));
    let dummy = vec![bf16::ZERO; wrapped_len.min(16)];
    let err = video_rgb8(&dummy, 2, [usize::MAX / 6 + 1, 1])
        .expect_err("3 * plane overflow must error instead of wrapping")
        .to_string();
    assert!(err.contains("overflow"), "unexpected error: {err}");
    assert!(video_rgb8(&[], usize::MAX / 2 + 1, [2, 1]).is_err());
    assert_eq!(video_rgb8(&[], 0, [4, 4])?, Vec::<u8>::new());

    // Coprime extent exceeding VIDEO_RGB8_PARALLEL_MIN_PLANE (262,144).
    let frames = 5usize;
    let extent = [229usize, 233usize];
    let plane = frames * extent[0] * extent[1];
    assert!(plane >= VIDEO_RGB8_PARALLEL_MIN_PLANE);
    let mut canvas = Vec::with_capacity(3 * plane);
    for c in 0..3 {
        for i in 0..plane {
            let raw = (((i * 37 + c * 97) % 1009) as f32 / 1008.0) * 6.0 - 3.0;
            canvas.push(bf16::from_f32(raw));
        }
    }
    let par = video_rgb8(&canvas, frames, extent)?;
    let par4 = video_rgb8_with_workers(&canvas, frames, extent, 4)?;
    let ser = video_rgb8_with_workers(&canvas, frames, extent, 1)?;
    assert_eq!(par, ser);
    assert_eq!(par4, ser);

    // Discriminating control: planted NaN in tail chunk and +Inf in head chunk both error.
    let mut bad_nan = canvas.clone();
    bad_nan[3 * plane - 1] = bf16::NAN;
    assert!(video_rgb8(&bad_nan, frames, extent).is_err());
    assert!(video_rgb8_with_workers(&bad_nan, frames, extent, 4).is_err());

    let mut bad_inf = canvas;
    bad_inf[plane / 3] = bf16::INFINITY;
    assert!(video_rgb8(&bad_inf, frames, extent).is_err());
    assert!(video_rgb8_with_workers(&bad_inf, frames, extent, 4).is_err());
    Ok(())
}

#[test]
fn select_tile_batch_and_qtiled_params_enforce_vmem_direct_budget_and_heads() -> Result<()> {
    let spec = test_video_vae_spec();
    let blk = video_vae_block_runtime_bytes(&spec);
    let fixed = video_vae_fixed_runtime_bytes(&spec, 1797);

    // B=28 at 1797 tokens requires halving q_tile down to 64 to fit MAX_VMEM_SCORE_TILE_BYTES.
    let (hc28, qt28) = select_qtiled_params(28, 1797, spec.heads);
    assert_eq!((hc28, qt28), (1, 64));
    assert!(28 * hc28 * 1797 * 4 * qt28 <= MAX_VMEM_SCORE_TILE_BYTES);
    assert_eq!(
        select_tile_batch(&spec, 28, 64 * GIB, blk * 36 + fixed, 1797, true),
        28
    );

    // tokens <= 256 compiles direct attention (192 MiB at B=16), not Q-tiled (28 MiB).
    let ws_direct_16 = estimated_block_workspace_bytes(&spec, 16, 256, false);
    let ws_qtiled_16 = estimated_block_workspace_bytes(&spec, 16, 256, true);
    assert!(ws_direct_16 > ws_qtiled_16 + 160 * MIB);
    let usable_between = (ws_qtiled_16 + 50 * MIB) * 12;
    let selected_b = select_tile_batch(&spec, 16, usable_between, 0, 256, true);
    assert_eq!(selected_b, 8);
    assert!(estimated_block_workspace_bytes(&spec, selected_b, 256, false) <= usable_between / 12);

    // Direct attention workspace scales with spec.heads and saturates on overflow.
    let spec64 = VaeSpec {
        heads: 64,
        ..spec.clone()
    };
    let ws32 = estimated_block_workspace_bytes(&spec, 4, 256, false);
    let ws64 = estimated_block_workspace_bytes(&spec64, 4, 256, false);
    assert_eq!(ws64 - ws32, 4 * 32 * 256 * 256 * 6);
    assert_eq!(
        estimated_block_workspace_bytes(&spec, usize::MAX, 256, false),
        u64::MAX
    );

    // build_video_vae_footprint folds pre_exec and post_exec non-weight peaks into ModelFootprint.
    let pre_w = video_vae_pre_weight_bytes(&spec)?;
    let post_w = video_vae_post_weight_bytes(&spec, spec.patch_width())?;
    let fp_post = build_video_vae_footprint(
        spec.layers,
        fixed,
        300 * MIB,
        &VideoVaeExecutablePeaks {
            pre_peak_bytes: pre_w + 50 * MIB,
            pre_weight_bytes: pre_w,
            block_peak_bytes: blk + 100 * MIB,
            block_weight_bytes: blk,
            post_peak_bytes: post_w + 500 * MIB,
            post_weight_bytes: post_w,
        },
    )?;
    assert_eq!(
        fp_post.compiled_block_peak_bytes - fp_post.compiled_block_weight_arg_bytes,
        500 * MIB
    );
    let fp_pre = build_video_vae_footprint(
        spec.layers,
        fixed,
        300 * MIB,
        &VideoVaeExecutablePeaks {
            pre_peak_bytes: pre_w + 600 * MIB,
            pre_weight_bytes: pre_w,
            block_peak_bytes: blk + 100 * MIB,
            block_weight_bytes: blk,
            post_peak_bytes: post_w + 200 * MIB,
            post_weight_bytes: post_w,
        },
    )?;
    assert_eq!(
        fp_pre.compiled_block_peak_bytes - fp_pre.compiled_block_weight_arg_bytes,
        600 * MIB
    );
    Ok(())
}

#[test]
fn validate_patches_bf16_rejects_non_finite_in_discarded_pre_pad_frame() -> Result<()> {
    let (lf, lh, lw) = (2usize, 1usize, 1usize);
    let (channels, tr, sr) = (3usize, 4usize, 2usize);
    let pre = 3usize;
    let lead = 4usize;
    let patches = lf * lh * lw;
    let patch_w = channels * tr * sr * sr;
    let total = patches * patch_w;
    let valid: Vec<bf16> = (0..total)
        .map(|i| bf16::from_f32(((i * 13) % 71) as f32 * 0.125 - 4.0))
        .collect();
    validate_patches_bf16(&valid, total)?;

    // Index 0 belongs to lt=0, c=0, pt=0 (frame 0 < pre=3, discarded by filtered unpatchify/stitch).
    for bad_val in [bf16::NAN, bf16::INFINITY, bf16::NEG_INFINITY] {
        let mut corrupted = valid.clone();
        corrupted[0] = bad_val;
        // Control: skipping pre-download validation would leave filtered unpatchify output 100% finite.
        let mut planar = vec![bf16::ZERO; channels * (lf * tr) * (lh * sr) * (lw * sr)];
        unpatchify_video_batch_filtered(
            &corrupted,
            &mut planar,
            1,
            (lf, lh, lw),
            (channels, tr, sr),
            (pre, lead, true),
        );
        assert!(planar.iter().all(|v| v.is_finite()));
        // Pre-discard validator rejects the non-finite pre-pad frame immediately.
        let err = validate_patches_bf16(&corrupted, total)
            .expect_err("non-finite pre-pad patch value must be rejected")
            .to_string();
        assert!(err.contains("non-finite"), "unexpected error: {err}");
    }

    // Parallel F32->BF16 narrowing matches scalar cast bit-for-bit and rejects NaN/Inf/BF16 overflow.
    let elems = PARALLEL_NARROW_MIN_ELEMS + 137;
    let mut raw_f32 = Vec::with_capacity(elems * 4);
    let mut expected = Vec::with_capacity(elems);
    for i in 0..elems {
        let v = ((i * 29) % 1021) as f32 * 0.0625 - 32.0;
        raw_f32.extend_from_slice(&v.to_le_bytes());
        expected.push(bf16::from_f32(v));
    }
    let narrowed = narrow_f32_bytes_to_bf16(&raw_f32, elems, "test_weight")?;
    assert!(
        narrowed
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    for bad_f32 in [f32::NAN, f32::INFINITY, f32::MAX] {
        let mut bad_bytes = raw_f32.clone();
        let off = (elems - 1) * 4;
        bad_bytes[off..off + 4].copy_from_slice(&bad_f32.to_le_bytes());
        assert!(narrow_f32_bytes_to_bf16(&bad_bytes, elems, "bad_weight").is_err());
    }
    Ok(())
}

#[test]
fn fused_spatial_stitch_and_temporal_blend_matches_naive_reference_bit_exact() -> Result<()> {
    // Coprime 3x4 tile grid (19x23 tiles, unequal overlaps) -> 44x68 canvas, 3 channels.
    let tiles = VaeTiles {
        height: 19,
        width: 23,
        rows: (vec![0, 12, 25], vec![7, 6]),
        cols: (vec![0, 16, 30, 45], vec![7, 9, 8]),
    };
    let canvas_extent = [44usize, 68usize];
    let tile_plane = tiles.height * tiles.width;
    let canvas_plane = canvas_extent[0] * canvas_extent[1];
    let g = NaiveTemporalGeom {
        channels: 3,
        clip_frames: 19,
        pre: 3,
        lead: 11,
        kept: 8,
        tail: 5,
        fade: 5,
        out_frames: 29,
        has_token_drop: true,
    };
    let tile_count = tiles.count();
    let tile_elems = g.channels * g.clip_frames * tile_plane;

    let mut clips = Vec::with_capacity(3);
    for clip_idx in 0..3 {
        let mut raw = vec![bf16::ZERO; tile_count * tile_elems];
        for t in 0..tile_count {
            for c in 0..g.channels {
                for f in 0..g.clip_frames {
                    let base =
                        (t * g.channels * g.clip_frames + c * g.clip_frames + f) * tile_plane;
                    let discarded = f < g.pre || (g.lead..g.lead + g.pre).contains(&f);
                    for (p, slot) in raw[base..base + tile_plane].iter_mut().enumerate() {
                        let val = if discarded {
                            999.0_f32
                        } else {
                            let seed = (clip_idx * 131 + t * 53 + c * 29 + f * 17 + p * 7) % 509;
                            seed as f32 * 0.03125 - 7.5
                        };
                        *slot = bf16::from_f32(val);
                    }
                }
            }
        }
        clips.push(raw);
    }

    let run_fused = |clip_slice: &[Vec<bf16>],
                     plan: &SpatialStitchPlan,
                     out_frames: usize,
                     enable_temporal: bool|
     -> Result<Vec<bf16>> {
        let chunks = clip_slice.len();
        let mut out = vec![bf16::ZERO; g.channels * out_frames * canvas_plane];
        let mut prev_tail = if g.has_token_drop && chunks > 1 {
            vec![bf16::ZERO; g.channels * g.tail * canvas_plane]
        } else {
            Vec::new()
        };
        let ctx = ClipStitchContext {
            plan,
            channels: g.channels,
            clip_frames: g.clip_frames,
            tile_plane,
            pre: g.pre,
            lead: g.lead,
            kept: g.kept,
            tail: g.tail,
            fade: g.fade,
            out_frames,
            has_token_drop: g.has_token_drop,
        };
        for (clip_idx, raw) in clip_slice.iter().enumerate() {
            fuse_clip_stitch_and_blend(
                &ctx,
                ClipStitchStep {
                    clip_idx,
                    chunks,
                    do_temporal_blend: clip_idx > 0 && g.fade > 0 && enable_temporal,
                },
                raw,
                &mut prev_tail,
                &mut out,
            )?;
        }
        Ok(out)
    };

    let norm_plan = SpatialStitchPlan::new(&tiles, canvas_extent)?;
    let rev_plan = SpatialStitchPlan::new_reversed(&tiles, canvas_extent)?;

    // 1. 3-clip untrimmed (29 frames) normal spatial + temporal blend.
    let ref_29 = naive_multi_clip_stitch(&clips, &tiles, canvas_extent, g, false, true)?;
    let got_29 = run_fused(&clips, &norm_plan, 29, true)?;
    assert!(
        got_29
            .iter()
            .zip(&ref_29)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "3-clip untrimmed fused stitch differed from naive reference"
    );
    // Discarded sentinel (999.0) must never leak into output.
    assert!(got_29.iter().all(|v| v.to_f32().abs() < 100.0));

    // 2. 3-clip trimmed (27 frames, cutting 2 frames off final tail).
    let g_trim = NaiveTemporalGeom {
        out_frames: 27,
        ..g
    };
    let ref_27 = naive_multi_clip_stitch(&clips, &tiles, canvas_extent, g_trim, false, true)?;
    let got_27 = run_fused(&clips, &norm_plan, 27, true)?;
    assert!(
        got_27
            .iter()
            .zip(&ref_27)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "3-clip trimmed fused stitch differed from naive reference"
    );

    // 3. Single-clip (13 frames, empty prev_tail path).
    let g_one = NaiveTemporalGeom {
        out_frames: 13,
        ..g
    };
    let ref_one = naive_multi_clip_stitch(&clips[..1], &tiles, canvas_extent, g_one, false, true)?;
    let got_one = run_fused(&clips[..1], &norm_plan, 13, true)?;
    assert!(
        got_one
            .iter()
            .zip(&ref_one)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "1-clip fused stitch differed from naive reference"
    );

    // 4. Reversed spatial stitch matches naive reversed bit-exact and differs from normal.
    let ref_rev = naive_multi_clip_stitch(&clips, &tiles, canvas_extent, g, true, true)?;
    let got_rev = run_fused(&clips, &rev_plan, 29, true)?;
    assert!(
        got_rev
            .iter()
            .zip(&ref_rev)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "reversed fused stitch differed from naive reversed reference"
    );
    assert_ne!(got_rev, got_29);

    // 5. Disabled temporal cross-fade matches naive non-blended bit-exact and differs from blended.
    let ref_notb = naive_multi_clip_stitch(&clips, &tiles, canvas_extent, g, false, false)?;
    let got_notb = run_fused(&clips, &norm_plan, 29, false)?;
    assert!(
        got_notb
            .iter()
            .zip(&ref_notb)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "disabled-temporal fused stitch differed from naive reference"
    );
    assert_ne!(got_notb, got_29);

    // 6. 3-clip trimmed inside clip 2 temporal cross-fade (19 frames, clip 2 starts at 16).
    let g_mid = NaiveTemporalGeom {
        out_frames: 19,
        ..g
    };
    let ref_19 = naive_multi_clip_stitch(&clips, &tiles, canvas_extent, g_mid, false, true)?;
    let got_19 = run_fused(&clips, &norm_plan, 19, true)?;
    assert!(
        got_19
            .iter()
            .zip(&ref_19)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "mid-fade trimmed fused stitch differed from naive reference"
    );

    // 7. Malformed spatial tile geometry (mismatched step, ov == tile_len, trailing OOB tile) rejected.
    let bad_step = VaeTiles {
        height: 4,
        width: 4,
        rows: (vec![0, 2], vec![3]),
        cols: (vec![0], vec![]),
    };
    assert!(SpatialStitchPlan::new(&bad_step, [6, 4]).is_err());
    let bad_ov = VaeTiles {
        height: 4,
        width: 4,
        rows: (vec![0, 0], vec![4]),
        cols: (vec![0], vec![]),
    };
    assert!(SpatialStitchPlan::new(&bad_ov, [4, 4]).is_err());
    let trailing_oob = VaeTiles {
        height: 4,
        width: 4,
        rows: (vec![0], vec![]),
        cols: (vec![0, 4], vec![0]),
    };
    assert!(SpatialStitchPlan::new(&trailing_oob, [4, 4]).is_err());
    Ok(())
}
