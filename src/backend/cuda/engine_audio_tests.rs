use super::*;
use crate::backend::setup::DeviceArchitecture;

fn gemma4_audio_config() -> AudioEncoderConfig {
    AudioEncoderConfig {
        hidden: 1024,
        layers: 12,
        heads: 8,
        output: 1536,
        chunk: 12,
        context_left: 13,
        context_right: 0,
        conv_kernel: 5,
        subsample_channels: [128, 32],
        rms_eps: 1e-6,
        logit_cap: 50.0,
        invalid_logit: -1e9,
        gradient_clip: 1e10,
        residual_weight: 0.5,
        token: 0,
        start_token: 0,
        end_token: 0,
    }
}

#[test]
fn sm75_encoder_arch_guard_rejects_fp16_stored_half_and_accepts_bf16_targets() -> Result<()> {
    assert!(ensure_supported_encoder_arch(&DeviceArchitecture::Cuda(75)).is_err());
    assert!(ensure_supported_encoder_arch(&DeviceArchitecture::Cuda(70)).is_err());
    for arch in [
        DeviceArchitecture::Cuda(80),
        DeviceArchitecture::Cuda(86),
        DeviceArchitecture::Cuda(89),
        DeviceArchitecture::Cuda(90),
        DeviceArchitecture::Cuda(120),
        DeviceArchitecture::Hip("gfx1100".to_owned()),
    ] {
        ensure_supported_encoder_arch(&arch)?;
    }
    Ok(())
}

#[test]
fn validate_encoder_config_accepts_gemma4_and_rejects_every_mutant() -> Result<()> {
    let base = gemma4_audio_config();
    assert_eq!(validate_encoder_config(&base, 4096)?, (13, 1024));
    let mut custom_c1 = base.clone();
    custom_c1.subsample_channels = [128, 16];
    assert_eq!(validate_encoder_config(&custom_c1, 4096)?, (13, 512));

    let mutants: [fn(&mut AudioEncoderConfig); 16] = [
        |c| c.heads = 0,
        |c| c.heads = 16,
        |c| c.heads = 65_536,
        |c| c.chunk = 0,
        |c| c.context_left = 1,
        |c| {
            c.chunk = 20;
            c.context_left = 14;
        },
        |c| c.context_right = 1,
        |c| c.subsample_channels = [0, 32],
        |c| c.subsample_channels = [128, 0],
        |c| c.conv_kernel = 0,
        |c| c.output = 0,
        |c| c.rms_eps = 0.0,
        |c| c.logit_cap = -1.0,
        |c| c.invalid_logit = f32::NAN,
        |c| c.gradient_clip = f32::MAX,
        |c| c.residual_weight = f32::NAN,
    ];
    for mutate in mutants {
        let mut m = base.clone();
        mutate(&mut m);
        assert!(validate_encoder_config(&m, 4096).is_err());
    }
    assert!(validate_encoder_config(&base, 0).is_err());
    Ok(())
}

#[test]
fn workspace_layout_proves_16b_alignment_phase_disjointness_and_vram_savings() -> Result<()> {
    let cfg = gemma4_audio_config();
    let disjoint = |a: (usize, usize), b: (usize, usize)| a.1 <= b.0 || b.1 <= a.0;
    for model_hidden in [1537u32, 2048, 4096, 5376] {
        for frames in [1usize, 2, 3, 4, 5, 100, 3000] {
            let lay = WorkspaceLayout::compute(&cfg, model_hidden, frames)?;
            for off in [
                lay.patch,
                lay.sub,
                lay.hidden,
                lay.norm,
                lay.delta,
                lay.expanded,
                lay.qkv[0],
                lay.qkv[1],
                lay.qkv[2],
                lay.core,
                lay.clipped,
                lay.projected,
                lay.features,
            ] {
                assert_eq!(off % 8, 0, "offset {off} not 16-byte aligned");
            }
            let t1 = frames.div_ceil(2);
            let rows = t1.div_ceil(2);
            let h = cfg.hidden as usize;
            let patch_rng = (
                lay.patch,
                lay.patch + (t1 * 64 * 9).max(rows * 32 * 128 * 9),
            );
            let sub0_rng = (lay.sub, lay.sub + t1 * 64 * 128);
            let sub1_rng = (lay.sub, lay.sub + rows * 32 * 32);
            let hidden_rng = (lay.hidden, lay.hidden + rows * h);
            let norm_rng = (lay.norm, lay.norm + rows * h);
            let delta_rng = (lay.delta, lay.delta + rows * h);
            let exp_rng = (lay.expanded, lay.expanded + rows * 4 * h);
            let q_rng = (lay.qkv[0], lay.qkv[0] + rows * h);
            let k_rng = (lay.qkv[1], lay.qkv[1] + rows * h);
            let v_rng = (lay.qkv[2], lay.qkv[2] + rows * h);
            let core_rng = (lay.core, lay.core + rows * h);
            let clip_rng = (lay.clipped, lay.clipped + rows * 4 * h);
            let proj_rng = (lay.projected, lay.projected + rows * cfg.output as usize);
            let feat_rng = (lay.features, lay.features + rows * model_hidden as usize);
            for rng in [
                patch_rng, sub0_rng, sub1_rng, hidden_rng, norm_rng, delta_rng, exp_rng, q_rng,
                k_rng, v_rng, core_rng, clip_rng, proj_rng, feat_rng,
            ] {
                assert!(rng.1 <= lay.total_elems);
            }
            assert!(disjoint(patch_rng, sub0_rng));
            assert!(disjoint(patch_rng, sub1_rng));
            assert!(disjoint(sub1_rng, hidden_rng));
            assert!(disjoint(hidden_rng, norm_rng));
            assert!(disjoint(hidden_rng, delta_rng));
            assert!(disjoint(norm_rng, exp_rng));
            assert!(disjoint(exp_rng, clip_rng));
            assert!(disjoint(q_rng, k_rng));
            assert!(disjoint(k_rng, v_rng));
            assert!(disjoint(v_rng, core_rng));
            assert!(disjoint(hidden_rng, proj_rng));
            assert!(disjoint(proj_rng, feat_rng));
        }
    }
    let max_lay = WorkspaceLayout::compute(&cfg, 4096, 3000)?;
    assert_eq!(max_lay.total_bytes()?, 79_872_000);
    Ok(())
}

#[test]
fn prepare_clip_host_packs_masks_indices_and_rejects_mutants() -> Result<()> {
    let mut mask = vec![false; 9];
    mask[0] = true;
    mask[8] = true;
    let features = vec![0.25f32; 9 * 128];
    let clip = AudioClip {
        features: &features,
        mask: &mask,
    };
    let slot = AudioSlot {
        tokens: 0..2,
        features: 1..3,
    };
    let mut bufs = ClipHostBuffers::default();
    let meta = prepare_clip_host(&clip, &slot, 4, &mut bufs)?;
    assert_eq!(meta.frames, 9);
    assert_eq!(meta.rows, 3);
    assert_eq!(meta.valid, 2);
    assert_eq!(meta.mask_lens, [9, 5, 3]);
    assert_eq!(&bufs.meta_indices[..8], &[0, 3, 3, 3, 0, 0, 0, 0]);
    assert_eq!(&bufs.meta_indices[8..], &[0, 2]);

    // Short feature slice rejected.
    let short = AudioClip {
        features: &features[..9 * 128 - 1],
        mask: &mask,
    };
    assert!(prepare_clip_host(&short, &slot, 4, &mut bufs).is_err());

    // Non-finite and BF16-overflowing features rejected.
    let mut nan_feat = features.clone();
    nan_feat[7] = f32::NAN;
    assert!(
        prepare_clip_host(
            &AudioClip {
                features: &nan_feat,
                mask: &mask
            },
            &slot,
            4,
            &mut bufs
        )
        .is_err()
    );
    let mut ovf_feat = features.clone();
    ovf_feat[7] = f32::MAX;
    assert!(
        prepare_clip_host(
            &AudioClip {
                features: &ovf_feat,
                mask: &mask
            },
            &slot,
            4,
            &mut bufs
        )
        .is_err()
    );

    // Zero valid rows (mask = [false, true] => step_by(4) is [false]) rejected.
    let zero_valid = AudioClip {
        features: &features[..2 * 128],
        mask: &[false, true],
    };
    let zero_slot = AudioSlot {
        tokens: 0..0,
        features: 0..0,
    };
    assert!(prepare_clip_host(&zero_valid, &zero_slot, 4, &mut bufs).is_err());

    // Slot length / out-of-range feature_rows rejected.
    assert!(prepare_clip_host(&clip, &slot, 2, &mut bufs).is_err());
    let bad_slot = AudioSlot {
        tokens: 0..1,
        features: 0..1,
    };
    assert!(prepare_clip_host(&clip, &bad_slot, 4, &mut bufs).is_err());

    // Mask > 3000 rejected.
    let long_mask = vec![true; 3001];
    assert!(
        prepare_clip_host(
            &AudioClip {
                features: &[],
                mask: &long_mask
            },
            &slot,
            4,
            &mut bufs
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn relative_positions_precomputed_matches_naive_formula_bit_for_bit() -> Result<()> {
    for (rows, width) in [(13u32, 1024u32), (1, 4), (5, 6)] {
        let fast = relative_positions(rows, width)?;
        let increment = -(10000_f64.ln() / f64::from(width / 2 - 1)) as f32;
        let naive: Vec<bf16> = (0..rows)
            .flat_map(|row| {
                (0..width).map(move |d| {
                    let index = bf16::from_f32((d % (width / 2)) as f32).to_f32();
                    let exponent = bf16::from_f32(index * increment).to_f32();
                    let inverse = bf16::from_f32(exponent.exp()).to_f32();
                    let position = bf16::from_f32((rows - 1 - row) as f32).to_f32();
                    let phase = bf16::from_f32(position * inverse).to_f32();
                    bf16::from_f32(if d < width / 2 {
                        phase.sin()
                    } else {
                        phase.cos()
                    })
                })
            })
            .collect();
        assert_eq!(fast.len(), naive.len());
        for (a, b) in fast.iter().zip(&naive) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    assert!(relative_positions(0, 1024).is_err());
    assert!(relative_positions(13, 2).is_err());
    assert!(relative_positions(13, 5).is_err());
    Ok(())
}
