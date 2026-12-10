use super::*;

fn test_vision_config() -> VisionConfig {
    VisionConfig {
        depth: 27,
        hidden: 1152,
        heads: 16,
        intermediate: 4304,
        channels: 3,
        patch: 16,
        temporal_patch: 2,
        merge: 2,
        output: 5120,
        position_side: 48,
        image_token: 151655,
        video_token: 151656,
        start_token: 151652,
        end_token: 151653,
        minicpm: None,
        axial: None,
        deepstack: vec![8, 16, 24],
        mrope_section: Some([24, 20, 20]),
        unified: None,
    }
}

#[test]
fn vision_2d_rotary_table_matches_naive_bit_exact_and_rejects_bad_theta_or_overflow() -> Result<()>
{
    let cfg = test_vision_config();
    // Coprime merge-block grid (7x11 merge blocks = 14x22 patches = 308 rows).
    let grid = ImageGrid { t: 1, h: 14, w: 22 };
    let vis_pos = VisionPositions::new(&cfg, Architecture::Qwen3Vl, &[grid], 14 * 22)?;
    let head_dim = 72usize;
    let fast = vision_2d_rotary_table_f32(&vis_pos, head_dim, VISION_ROPE_THETA)?;

    // Merge block (0, 0) visits (0,0), (0,1), (1,0), (1,1).
    assert!(fast[..36].iter().all(|&v| (v - 1.0).abs() < 1e-6));
    assert!(fast[36..72].iter().all(|&v| v.abs() < 1e-6));
    let row1 = &fast[72..144];
    assert!((row1[0] - 1.0).abs() < 1e-6);
    assert!((row1[18] - 1.0f32.cos()).abs() < 1e-6);
    assert!(row1[36].abs() < 1e-6);
    assert!((row1[54] - 1.0f32.sin()).abs() < 1e-6);

    let spatial_dim = head_dim / 2;
    let freqs = spatial_dim / 2;
    let inv_freq: Vec<f32> = (0..freqs)
        .map(|k| 1.0f32 / VISION_ROPE_THETA.powf((2 * k) as f32 / spatial_dim as f32))
        .collect();
    let naive_rope = |coords: &[[i32; 2]]| -> Vec<f32> {
        let mut out = Vec::with_capacity(coords.len() * head_dim);
        for &[y, x] in coords {
            let (yf, xf) = (y as f32, x as f32);
            out.extend(inv_freq.iter().map(|&f| (yf * f).cos()));
            out.extend(inv_freq.iter().map(|&f| (xf * f).cos()));
            out.extend(inv_freq.iter().map(|&f| (yf * f).sin()));
            out.extend(inv_freq.iter().map(|&f| (xf * f).sin()));
        }
        out
    };
    let naive = naive_rope(&vis_pos.coordinates);
    assert_eq!(fast.len(), naive.len());
    assert!(
        fast.iter()
            .zip(&naive)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "1D cached RoPE table diverged from naive 2D loop"
    );

    // Sparse single coordinate exercises the direct non-cached path bit-for-bit.
    let sparse = VisionPositions {
        coordinates: vec![[17, 29]],
        bilinear_indices: std::array::from_fn(|_| vec![0]),
        bilinear_weights: std::array::from_fn(|_| vec![0.25]),
    };
    let sparse_out = vision_2d_rotary_table_f32(&sparse, head_dim, VISION_ROPE_THETA)?;
    let sparse_naive = naive_rope(&sparse.coordinates);
    assert!(
        sparse_out
            .iter()
            .zip(&sparse_naive)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );

    for bad_theta in [0.0f32, f32::NAN] {
        assert!(vision_2d_rotary_table_f32(&vis_pos, head_dim, bad_theta).is_err());
    }

    // Checked multiplication and byte-size overflow rejection without allocating.
    assert!(vision_2d_rotary_table_f32(&vis_pos, usize::MAX & !3, VISION_ROPE_THETA).is_err());
    let byte_overflow_dim = (isize::MAX as usize / size_of::<f32>() + 4) & !3;
    assert!(vision_2d_rotary_table_f32(&sparse, byte_overflow_dim, VISION_ROPE_THETA).is_err());

    // Negative coordinate must error.
    let mut neg_pos = vis_pos;
    neg_pos.coordinates[0] = [-1, 0];
    assert!(vision_2d_rotary_table_f32(&neg_pos, head_dim, VISION_ROPE_THETA).is_err());
    Ok(())
}

#[test]
fn bilinear_pos_embed_matches_naive_bit_exact_and_rejects_bad_indices_or_weights() -> Result<()> {
    let cfg = test_vision_config();
    let grid = ImageGrid { t: 1, h: 10, w: 14 };
    let rows = 10 * 14;
    let hidden = 13usize;
    let vis_pos = VisionPositions::new(&cfg, Architecture::Qwen3Vl, &[grid], rows)?;
    let table_rows = 48 * 48;

    // Bilinear interpolation of a constant 1.0 table preserves partition of unity at every patch.
    let ones = vec![bf16::ONE; table_rows * 4];
    let interp = bilinear_pos_embed_bf16(&ones, &vis_pos, 4)?;
    assert_eq!(interp.len(), rows * 4);
    assert!(interp.iter().all(|v| (v.to_f32() - 1.0).abs() < 1e-2));

    let pos_table: Vec<bf16> = (0..table_rows * hidden)
        .map(|i| bf16::from_f32(((i * 37 + 11) % 251) as f32 * 0.0625 - 7.5))
        .collect();

    let fast = bilinear_pos_embed_bf16(&pos_table, &vis_pos, hidden)?;
    let mut naive = Vec::with_capacity(rows * hidden);
    for row in 0..rows {
        let i0 = vis_pos.bilinear_indices[0][row] as usize * hidden;
        let i1 = vis_pos.bilinear_indices[1][row] as usize * hidden;
        let i2 = vis_pos.bilinear_indices[2][row] as usize * hidden;
        let i3 = vis_pos.bilinear_indices[3][row] as usize * hidden;
        let w0 = vis_pos.bilinear_weights[0][row];
        let w1 = vis_pos.bilinear_weights[1][row];
        let w2 = vis_pos.bilinear_weights[2][row];
        let w3 = vis_pos.bilinear_weights[3][row];
        for c in 0..hidden {
            let v = pos_table[i0 + c].to_f32() * w0
                + pos_table[i1 + c].to_f32() * w1
                + pos_table[i2 + c].to_f32() * w2
                + pos_table[i3 + c].to_f32() * w3;
            naive.push(bf16::from_f32(v));
        }
    }
    assert_eq!(fast.len(), naive.len());
    assert!(
        fast.iter()
            .zip(&naive)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "bilinear_pos_embed_bf16 diverged from naive loop"
    );

    let mut neg_idx = vis_pos.clone();
    neg_idx.bilinear_indices[2][5] = -1;
    assert!(bilinear_pos_embed_bf16(&pos_table, &neg_idx, hidden).is_err());

    let mut oob_idx = vis_pos.clone();
    oob_idx.bilinear_indices[3][7] = 48 * 48;
    assert!(bilinear_pos_embed_bf16(&pos_table, &oob_idx, hidden).is_err());

    let mut bad_w_pos = vis_pos.clone();
    bad_w_pos.bilinear_weights[1][3] = f32::NAN;
    assert!(bilinear_pos_embed_bf16(&pos_table, &bad_w_pos, hidden).is_err());

    let mut overflow_pos = vis_pos.clone();
    overflow_pos.bilinear_weights[0][0] = 1.0e38;
    let big_table = vec![bf16::from_f32(10.0); table_rows * hidden];
    assert!(bilinear_pos_embed_bf16(&big_table, &overflow_pos, hidden).is_err());
    let mut nan_table = pos_table.clone();
    nan_table[0] = bf16::NAN;
    assert!(bilinear_pos_embed_bf16(&nan_table, &vis_pos, hidden).is_err());

    assert!(bilinear_pos_embed_bf16(&pos_table[..pos_table.len() - 1], &vis_pos, hidden).is_err());
    assert!(bilinear_pos_embed_bf16(&pos_table, &vis_pos, 0).is_err());
    let mut short_idx = vis_pos;
    short_idx.bilinear_indices[0].pop();
    assert!(bilinear_pos_embed_bf16(&pos_table, &short_idx, hidden).is_err());
    Ok(())
}

#[test]
fn pixels_f32_to_bf16_rejects_overflow_and_non_finite_values() -> Result<()> {
    let valid = [0.0f32, -1.25, 1.0, 3.38e38, -3.38e38];
    let out = pixels_f32_to_bf16(&valid)?;
    assert_eq!(out.len(), valid.len());
    for (&v, &b) in valid.iter().zip(&out) {
        assert_eq!(b.to_bits(), bf16::from_f32(v).to_bits());
    }

    for bad in [3.4e38f32, -3.4e38, f32::NAN] {
        assert!(pixels_f32_to_bf16(&[0.5, bad, -0.5]).is_err());
    }
    Ok(())
}

#[test]
fn visual_tensor_key_validator_rejects_unexpected_and_missing_keys() -> Result<()> {
    let cfg = test_vision_config();
    let patch_dim = cfg.patch_elements(Architecture::Qwen3Vl)?;
    let specs = visual_weight_specs(&cfg, patch_dim)?;
    assert_eq!(specs.len(), 350);

    let mut keys: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
    keys.push(POS_EMBED_WEIGHT.to_string());
    // Co-resident non-visual shard keys are allowed.
    keys.push("model.language_model.layers.0.self_attn.q_proj.weight".to_string());
    validate_visual_tensor_keys(&specs, keys.iter().map(String::as_str))?;

    let mut with_unexpected = keys.clone();
    with_unexpected.push("model.visual.unexpected.weight".to_string());
    assert!(
        validate_visual_tensor_keys(&specs, with_unexpected.iter().map(String::as_str)).is_err()
    );

    let mut with_missing = keys;
    with_missing.retain(|k| k != "model.visual.merger.norm.weight");
    assert!(validate_visual_tensor_keys(&specs, with_missing.iter().map(String::as_str)).is_err());
    Ok(())
}
