use super::*;
use crate::minimax_h3::{
    AUDIO_TAG, KEYFRAME_NOISE_AUG, KeyframeAnchor, TEXT_TAG, VIDEO_TAG, patchify_latents_into,
};

#[test]
fn euler_update_matches_schedule_and_wrong_sign_diverges() -> Result<()> {
    let grid = Schedule::new(9, 6.0)?;
    let x0 = vec![0.5f32, -1.25, 0.75, 2.0];
    let v = vec![0.25f32, 0.5, -0.75, 1.0];
    let mut x_ok = x0.clone();
    euler_update_slice(&mut x_ok, &v, &grid, 0)?;
    let mut x_bad = x0.clone();
    euler_update_slice_with_sign(&mut x_bad, &v, &grid, 0, true)?;
    let r = grid.sigmas[1] / grid.sigmas[0];
    let step = 1.0f32 - grid.timesteps[0];
    for i in 0..4 {
        let expected = r * x0[i] + (1.0 - r) * (x0[i] + step * v[i]);
        assert!((x_ok[i] - expected).abs() < 1e-6);
        assert!((x_ok[i] - x_bad[i]).abs() > 1e-3);
    }
    Ok(())
}

#[test]
fn decoder_handoff_roundtrips_patches_and_denormalizes_video_and_stereo_audio() -> Result<()> {
    let spec = H3Spec {
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        layers: 50,
        refiner_layers: 2,
        ffn: 14336,
        in_channels: 2,
        audio_in_channels: 3,
        patch: [1, 2, 2],
        text_dim: 5120,
        freq_dim: 256,
        time_hidden: 5376,
        time_dim: 2688,
        rope_freq_dim: 16,
        rope_theta: 10000.0,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
        final_norm_eps: 1e-5,
        hyperflow_gate: None,
        dropped_blocks: None,
        lowrank_ranks: None,
        int8_convrot: None,
    };
    let geom = Geometry {
        height: 64,
        width: 64,
        frames: 5,
        latent_frames: 2,
        latent_height: 4,
        latent_width: 4,
        audio_latents: 5,
    };
    let layout = PackedLayout::build(&spec, &geom, &[TEXT_TAG; 3], &[KeyframeAnchor::First])?;
    assert_eq!(layout.condition_video_rows, 4);
    assert_eq!(layout.audio_indices.len(), 10);
    let vae = VaeSpec {
        in_channels: 3,
        out_channels: 3,
        latent_channels: 2,
        block_out_channels: vec![64],
        layers_per_block: 1,
        spatial_factors: vec![2],
        temporal_factors: vec![2],
        spatial_ratio: 16,
        temporal_ratio: 4,
        dim: 64,
        layers: 1,
        heads: 1,
        head_dim: 64,
        registers: 0,
        ffn: 64,
        rope_theta: 100.0,
        rope_dims: 16,
        norm_eps: 1e-5,
        clip_length: 17,
        token_drop: 0,
        groups: 8,
        encoder_eps: 1e-6,
        latents_mean: vec![1.5, -2.0],
        latents_std: vec![0.5, 2.0],
    };
    let audio_spec = AudioVaeSpec {
        encoder_dim: 64,
        encoder_rates: vec![2, 5],
        latent_dim: 6,
        latent_channels: 3,
        heads: 2,
        decoder_dim: 64,
        decoder_rates: vec![5, 2],
        decoder_kernels: vec![9, 4],
        resblock_kernels: vec![3],
        resblock_dilations: vec![vec![1, 3]],
        sampling_rate: 32000,
        latents_mean: vec![0.25, -0.5, 1.0],
        latents_std: vec![2.0, 0.5, 4.0],
    };
    let raw_gen: Vec<f32> = (0..2 * 2 * 4 * 4).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let mut packed_v = vec![99.0f32; layout.condition_video_rows * spec.video_row_width()];
    patchify_latents_into(&raw_gen, (2, 2, 4, 4), spec.patch, &mut packed_v);
    let packed_a: Vec<f32> = (0..10 * 3).map(|i| (i as f32) * 0.05).collect();

    let (v_out, a_out) = decoder_handoff(
        (&spec, &vae, &audio_spec),
        (&geom, &layout),
        (&packed_v, &packed_a),
    )?;
    let plane = 2 * 4 * 4;
    for c in 0..2 {
        for j in 0..plane {
            let expected = raw_gen[c * plane + j] * vae.latents_std[c] + vae.latents_mean[c];
            assert!((v_out[c * plane + j] - expected).abs() < 1e-6);
        }
    }
    for ch in 0..2 {
        for t in 0..5 {
            for c in 0..3 {
                let expected = packed_a[(ch * 5 + t) * 3 + c] * audio_spec.latents_std[c]
                    + audio_spec.latents_mean[c];
                assert!((a_out[(ch * 3 + c) * 5 + t] - expected).abs() < 1e-6);
            }
        }
    }
    // Discriminating control: unpinning keyframe timestep changes RowTimesteps for conditioning rows.
    let pinned = build_video_row_timesteps(&layout, 0.0, 0.0, false);
    let unpinned = build_video_row_timesteps(&layout, 0.0, 0.0, true);
    assert!(
        pinned
            .timesteps
            .iter()
            .any(|&t| (t - KEYFRAME_NOISE_AUG as f32).abs() < 1e-6)
    );
    assert!(
        !unpinned
            .timesteps
            .iter()
            .any(|&t| (t - KEYFRAME_NOISE_AUG as f32).abs() < 1e-6)
    );
    assert!(layout.token_tags.contains(&VIDEO_TAG) && layout.token_tags.contains(&AUDIO_TAG));
    Ok(())
}

#[test]
fn collapsed_shifted_schedule_returns_error_instead_of_panicking() -> Result<()> {
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let geom = Geometry::resolve(&spec, 768, 1344, 124)?;
    let tags = vec![TEXT_TAG; 16];
    let layout = PackedLayout::build(&spec, &geom, &tags, &[KeyframeAnchor::First])?;

    let (v_grid, a_grid, plan) = build_video_schedule_plan(&layout, 8, (6.0, 3.0), false)?;
    assert_eq!(v_grid.timesteps.len(), 8);
    assert_eq!(a_grid.timesteps.len(), 8);
    assert_eq!(plan.len(), 8);

    let err = build_video_schedule_plan(&layout, 8, (1.0e7, 3.0), false)
        .expect_err("collapsed shifted video schedule must error rather than panic")
        .to_string();
    assert!(err.contains("collapsed below 8 evaluations"), "{err}");
    Ok(())
}
