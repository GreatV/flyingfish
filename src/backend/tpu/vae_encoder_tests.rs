use super::*;

#[test]
fn encode_shape_stitch_and_posterior_reject_overflow_and_corrupt_inputs() -> Result<()> {
    assert_eq!(
        validate_encode_shape(16, 3, 24, [270, 286], 270 * 286 * 3, 24 * 16 * 17)?,
        ([256, 272], [16, 17], [16, 16])
    );
    assert!(validate_encode_shape(16, 3, 24, [usize::MAX, 32], 0, 0).is_err());
    assert!(validate_encode_shape(16, 3, 24, [1usize << 35, 1usize << 34], 0, 0).is_err());
    assert!(validate_encode_shape(16, 4, 24, [32, 32], 32 * 32 * 4, 24 * 2 * 2).is_err());
    assert!(validate_encode_shape(16, 3, 24, [31, 32], 31 * 32 * 3, 24 * 2).is_err());

    let single = VaeTiles {
        height: 4,
        width: 4,
        rows: (vec![0], vec![]),
        cols: (vec![0], vec![]),
    };
    assert!(stitch_tiles_f32(&[1.0; 16], &single, 1, [2, 6]).is_err());
    assert!(
        stitch_tiles_f32(
            &[],
            &VaeTiles {
                height: 1usize << 32,
                width: 1usize << 32,
                rows: (vec![0], vec![]),
                cols: (vec![0], vec![]),
            },
            1,
            [1, 1],
        )
        .is_err()
    );
    for bad in [
        VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![0, 2], vec![]),
            cols: (vec![0], vec![]),
        },
        VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![0, 2], vec![5]),
            cols: (vec![0], vec![]),
        },
        VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![1], vec![]),
            cols: (vec![0], vec![]),
        },
        VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![], vec![]),
            cols: (vec![0], vec![]),
        },
    ] {
        assert!(stitch_tiles_f32(&[0.0; 32], &bad, 1, [4, 4]).is_err());
    }

    assert!(
        sample_crop_normalize_posterior(
            &[],
            &[],
            [1usize << 32, 1usize << 32],
            [1, 1],
            (&[0.0], &[1.0])
        )
        .is_err()
    );
    assert!(
        sample_crop_normalize_posterior(
            &[0.5, f32::NEG_INFINITY],
            &[1.0],
            [1, 1],
            [1, 1],
            (&[0.0], &[1.0])
        )
        .is_err()
    );
    assert!(
        sample_crop_normalize_posterior(
            &[0.5, f32::INFINITY],
            &[0.0],
            [1, 1],
            [1, 1],
            (&[0.0], &[1.0])
        )
        .is_err()
    );
    let mut border_nan = vec![0.0f32; 18];
    border_nan[8] = f32::NAN;
    assert!(
        sample_crop_normalize_posterior(&border_nan, &[0.0; 9], [3, 3], [2, 2], (&[0.0], &[1.0]))
            .is_err()
    );
    assert!(
        sample_crop_normalize_posterior(&[0.0, 0.0], &[0.0], [1, 1], [1, 1], (&[0.0], &[-0.5]))
            .is_err()
    );
    Ok(())
}

#[test]
fn conv3d_temporal_slice_streams_from_bytes_and_zeros_unused_slots() -> Result<()> {
    let mut vals = Vec::new();
    for idx in 0..(2 * 3 * 3 * 2 * 2) {
        vals.push(idx as f32 + 1.0);
    }
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let got = extract_conv3d_temporal_slice_f32(&bytes, (2, 3, 3, 2, 2), 2, "w")?;
    let mut want = Vec::new();
    for pair in 0..6 {
        let base = (pair * 3 + 2) * 4;
        want.extend_from_slice(&vals[base..base + 4]);
    }
    assert_eq!(got, want);

    let kt1_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(
        extract_conv3d_temporal_slice_f32(&kt1_bytes, (2, 2, 1, 1, 1), 0, "s")?,
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert!(extract_conv3d_temporal_slice_f32(&bytes, (2, 3, 3, 2, 2), 3, "w").is_err());
    assert!(extract_conv3d_temporal_slice_f32(&bytes[..4], (2, 3, 3, 2, 2), 2, "w").is_err());
    let mut bad_bytes = bytes;
    bad_bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(extract_conv3d_temporal_slice_f32(&bad_bytes, (2, 3, 3, 2, 2), 2, "w").is_err());

    let mut batch = vec![7.0f32; 3 * 4];
    zero_unused_tile_slots(&mut batch, 1, 4);
    assert_eq!(&batch[..4], &[7.0; 4]);
    assert_eq!(&batch[4..], &[0.0; 8]);
    Ok(())
}

#[test]
fn f32_tile_stitch_and_fp16_posterior_roundtrip_match_reference() -> Result<()> {
    let tiles = VaeTiles {
        height: 4,
        width: 4,
        rows: (vec![0, 2], vec![2]),
        cols: (vec![0, 2], vec![2]),
    };
    let mut raw = Vec::new();
    for &v in &[1.0f32, 3.0, 5.0, 9.0] {
        raw.extend(std::iter::repeat_n(v, 16));
    }
    let stitched = stitch_tiles_f32(&raw, &tiles, 1, [6, 6])?;
    assert!((stitched[2 * 6 + 2] - 5.0).abs() < 1e-6);
    assert!((stitched[3 * 6 + 3] - 5.5).abs() < 1e-6);

    // Non-advancing overlap == tile_side must be rejected.
    let dup_origin = VaeTiles {
        height: 4,
        width: 4,
        rows: (vec![0, 0], vec![4]),
        cols: (vec![0], vec![]),
    };
    assert!(stitch_tiles_f32(&raw[..32], &dup_origin, 1, [4, 4]).is_err());

    // Posterior with FP16 round-trip and odd-dimension crop (3x3 -> 2x2).
    let mut moments = vec![0.0f32; 2 * 9];
    moments[0] = 1.0001; // rounds to f16(1.0) = 1.0
    moments[9] = 0.0; // logvar=0 -> std=1
    let eps = vec![0.0f32; 9];
    let out = sample_crop_normalize_posterior(&moments, &eps, [3, 3], [2, 2], (&[0.25], &[0.5]))?;
    assert_eq!(out.len(), 4);
    assert_eq!(out[0], (f16::from_f32(1.0001).to_f32() - 0.25) / 0.5);
    Ok(())
}
