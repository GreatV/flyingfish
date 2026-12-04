use super::*;

fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().copied().flat_map(f32::to_le_bytes).collect()
}

fn sample_audio_vae_spec() -> AudioVaeSpec {
    AudioVaeSpec {
        encoder_dim: 64,
        encoder_rates: vec![2, 4, 4, 5, 5],
        latent_dim: 2048,
        latent_channels: 32,
        heads: 8,
        decoder_dim: 1024,
        decoder_rates: vec![5, 5, 2, 2, 2, 2, 2],
        decoder_kernels: vec![9, 9, 4, 4, 4, 4, 4],
        resblock_kernels: vec![3, 7, 11],
        resblock_dilations: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
        sampling_rate: 32000,
        latents_mean: vec![0.0; 32],
        latents_std: vec![1.0; 32],
    }
}

#[test]
fn fold_weight_norm_scales_dim0_rows_and_rejects_zero_norm() -> Result<()> {
    let g = [6.0_f32, 10.0];
    let v = [3.0_f32, 4.0, 0.0, 0.0, 0.0, 5.0];
    let folded = fold_weight_norm_f32("test", &g, &v, 2, 3)?;
    assert!((folded[0] - 3.6).abs() < 1e-6);
    assert!((folded[1] - 4.8).abs() < 1e-6);
    assert_eq!(folded[2], 0.0);
    assert_eq!(folded[3], 0.0);
    assert_eq!(folded[4], 0.0);
    assert!((folded[5] - 10.0).abs() < 1e-6);

    // Zero-norm row must fail rather than producing NaN/Inf.
    assert!(fold_weight_norm_f32("zero", &[1.0], &[0.0, 0.0], 1, 2).is_err());
    Ok(())
}

#[test]
fn fold_weight_norm_rejects_wraparound_zero_rows_and_non_finite_inputs() {
    let mut scratch = Vec::new();
    let g1_bytes = f32_le_bytes(&[1.0]);
    let g2_bytes = f32_le_bytes(&[1.0, 1.0]);
    let v2_bytes = f32_le_bytes(&[3.0, 4.0]);

    // Release-mode `rows * rest` wraparound and byte-len overflow must error.
    assert!(fold_weight_norm_f32("wrap_rows", &[], &[], usize::MAX / 2 + 1, 2).is_err());
    assert!(fold_weight_norm_f32("wrap_rest", &[1.0, 1.0], &[], 2, usize::MAX / 2 + 1).is_err());
    assert!(
        fold_weight_norm_f32_bytes_into(
            "wrap_rows_b",
            &[],
            &[],
            usize::MAX / 2 + 1,
            2,
            &mut scratch,
        )
        .is_err()
    );
    assert!(
        fold_weight_norm_f32_bytes_into(
            "wrap_rest_b",
            &g2_bytes,
            &[],
            2,
            usize::MAX / 2 + 1,
            &mut scratch,
        )
        .is_err()
    );
    assert!(
        fold_weight_norm_f32_bytes_into(
            "wrap_vbytes",
            &g1_bytes,
            &[],
            1,
            usize::MAX / 4 + 1,
            &mut scratch,
        )
        .is_err()
    );

    // Zero rows or zero rest must error rather than returning an empty tensor.
    assert!(fold_weight_norm_f32("zero_rows", &[], &[], 0, 2).is_err());
    assert!(fold_weight_norm_f32("zero_rest", &[1.0], &[], 1, 0).is_err());
    assert!(fold_weight_norm_f32_bytes_into("zero_rows_b", &[], &[], 0, 2, &mut scratch).is_err());
    assert!(
        fold_weight_norm_f32_bytes_into("zero_rest_b", &g1_bytes, &[], 1, 0, &mut scratch).is_err()
    );

    // Non-finite g and non-finite v must error on both full-buffer and byte paths.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(fold_weight_norm_f32("bad_g", &[bad], &[3.0, 4.0], 1, 2).is_err());
        assert!(fold_weight_norm_f32("bad_v", &[1.0], &[3.0, bad], 1, 2).is_err());
        let bad_g_bytes = f32_le_bytes(&[bad]);
        let bad_v_bytes = f32_le_bytes(&[3.0, bad]);
        assert!(
            fold_weight_norm_f32_bytes_into(
                "bad_g_b",
                &bad_g_bytes,
                &v2_bytes,
                1,
                2,
                &mut scratch,
            )
            .is_err()
        );
        assert!(
            fold_weight_norm_f32_bytes_into(
                "bad_v_b",
                &g1_bytes,
                &bad_v_bytes,
                1,
                2,
                &mut scratch,
            )
            .is_err()
        );
    }

    // Shape-product overflows in lookup/read helpers must error cleanly.
    let overflow_shape = [usize::MAX / 2 + 1, 2];
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "ov.weight".to_owned(),
        PublishedTensor {
            dtype: "F32".to_owned(),
            shape: overflow_shape.to_vec(),
            data: &[],
        },
    );
    assert!(read_f32_tensor_into(&tensors, "ov.weight", &overflow_shape, &mut scratch).is_err());
    assert!(
        read_folded_weight_norm_into(&tensors, "ov", [1, usize::MAX / 2 + 1, 2], &mut scratch)
            .is_err()
    );
}

#[test]
fn rowwise_mmap_fold_is_bit_exact_reuses_scratch_and_rejects_non_f32() -> Result<()> {
    let mut scratch = Vec::new();
    let mut cap_after_first = 0usize;

    for (idx, shape) in [[13usize, 3, 17], [7, 5, 11], [5, 7, 3]]
        .into_iter()
        .enumerate()
    {
        let [rows, d1, d2] = shape;
        let rest = d1 * d2;
        let g: Vec<f32> = (0..rows)
            .map(|r| ((r * 37 + idx * 13 + 11) % 53) as f32 * 0.125 - 3.21875)
            .collect();
        let v: Vec<f32> = (0..rows * rest)
            .map(|k| ((k * 73 + idx * 29 + 19) % 251) as f32 * 0.0625 - 7.8125)
            .collect();
        let g_bytes = f32_le_bytes(&g);
        let v_bytes = f32_le_bytes(&v);
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "conv.weight_g".to_owned(),
            PublishedTensor {
                dtype: "F32".to_owned(),
                shape: vec![rows, 1, 1],
                data: &g_bytes,
            },
        );
        tensors.insert(
            "conv.weight_v".to_owned(),
            PublishedTensor {
                dtype: "F32".to_owned(),
                shape: shape.to_vec(),
                data: &v_bytes,
            },
        );

        let reference = fold_weight_norm_f32("conv", &g, &v, rows, rest)?;
        read_folded_weight_norm_into(&tensors, "conv", shape, &mut scratch)?;
        assert_eq!(scratch.len(), reference.len());
        for (elem, (&actual, &expected)) in scratch.iter().zip(&reference).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "shape {shape:?} elem {elem} differed"
            );
        }
        if idx == 0 {
            cap_after_first = scratch.capacity();
        } else {
            assert_eq!(scratch.capacity(), cap_after_first);
        }

        // Negative control: perturbing one element must produce a bit difference.
        let mut perturbed_v = v;
        perturbed_v[rest / 2] += 0.5;
        let perturbed_bytes = f32_le_bytes(&perturbed_v);
        let mut perturbed_out = Vec::new();
        fold_weight_norm_f32_bytes_into(
            "conv",
            &g_bytes,
            &perturbed_bytes,
            rows,
            rest,
            &mut perturbed_out,
        )?;
        assert!(
            perturbed_out
                .iter()
                .zip(&reference)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        );
    }

    // Published F32-only dtype guard must reject non-F32 tensors.
    let dummy = [0u8; 8];
    for dtype in ["BF16", "F16"] {
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "bad.weight_g".to_owned(),
            PublishedTensor {
                dtype: dtype.to_owned(),
                shape: vec![2, 1, 1],
                data: &dummy[..4],
            },
        );
        tensors.insert(
            "bad.weight_v".to_owned(),
            PublishedTensor {
                dtype: dtype.to_owned(),
                shape: vec![2, 1, 2],
                data: &dummy,
            },
        );
        assert!(read_f32_tensor_into(&tensors, "bad.weight_v", &[2, 1, 2], &mut scratch).is_err());
        assert!(read_folded_weight_norm_into(&tensors, "bad", [2, 1, 2], &mut scratch).is_err());
    }
    Ok(())
}

#[test]
fn decode_byte_plan_and_spec_validation_reject_overflow_and_bad_geometry() -> Result<()> {
    let spec = sample_audio_vae_spec();
    assert_eq!(validate_audio_vae_spec(&spec)?, ([3, 7, 11], [1, 3, 5]));

    let plan = plan_decode_stage_bytes(&spec, 207)?;
    assert_eq!(plan.expected_in, 2 * 32 * 207);
    assert_eq!(plan.pre_out_bytes, 2 * 1024 * 207 * 4);
    assert_eq!(plan.level_out_bytes.len(), 7);
    assert_eq!(plan.samples_per_channel, 207 * 800);
    assert_eq!(plan.expected_pcm, 2 * 207 * 800);
    assert_eq!(plan.pcm_bytes, 2 * 207 * 800 * 4);

    // Byte-product overflow checks across input, pre, upsampled level, and PCM extents.
    assert!(plan_decode_stage_bytes(&spec, 0).is_err());
    assert!(plan_decode_stage_bytes(&spec, usize::MAX / 32).is_err());
    assert!(plan_decode_stage_bytes(&spec, usize::MAX / 4096).is_err());
    assert!(plan_decode_stage_bytes(&spec, usize::MAX / 16_384).is_err());
    assert!(checked_elem_count(&[STEREO_BATCH, usize::MAX / 2 + 1], "pcm").is_err());
    assert!(checked_f32_bytes(&[STEREO_BATCH, usize::MAX / 8 + 1], "pcm").is_err());

    // Zero or empty decoder_rates must be rejected eagerly.
    let mut zero_rate = spec.clone();
    zero_rate.decoder_rates[1] = 0;
    assert!(validate_audio_vae_spec(&zero_rate).is_err());
    assert!(plan_decode_stage_bytes(&zero_rate, 16).is_err());

    let mut empty_rates = spec.clone();
    empty_rates.decoder_rates.clear();
    empty_rates.decoder_kernels.clear();
    assert!(validate_audio_vae_spec(&empty_rates).is_err());
    assert!(plan_decode_stage_bytes(&empty_rates, 16).is_err());

    // Mismatched, zero, or wrong-length resblock_dilations must be rejected at load.
    let mut mismatch_dil = spec.clone();
    mismatch_dil.resblock_dilations[1] = vec![1, 3, 7];
    assert!(validate_audio_vae_spec(&mismatch_dil).is_err());

    let mut zero_dil = spec.clone();
    zero_dil.resblock_dilations = vec![vec![1, 0, 5]; 3];
    assert!(validate_audio_vae_spec(&zero_dil).is_err());

    let mut short_dil = spec.clone();
    short_dil.resblock_dilations = vec![vec![1, 3]; 3];
    assert!(validate_audio_vae_spec(&short_dil).is_err());

    let mut bad_dec_k = spec.clone();
    bad_dec_k.decoder_kernels[0] = bad_dec_k.decoder_rates[0];
    assert!(validate_audio_vae_spec(&bad_dec_k).is_err());

    let mut bad_kernels = spec;
    bad_kernels.resblock_kernels = vec![3, 7];
    assert!(validate_audio_vae_spec(&bad_kernels).is_err());
    Ok(())
}
