use super::*;
use crate::prefix_state::PrefixLastInputKind;

#[test]
fn validate_mtp_enable_rejects_unsupported_arch_and_glm_depth_gt1() -> Result<()> {
    for depth in 1..=4 {
        validate_mtp_enable(Architecture::Qwen35Text, depth)?;
    }
    validate_mtp_enable(Architecture::Glm5Next, 1)?;
    for depth in 2..=4 {
        assert!(validate_mtp_enable(Architecture::Glm5Next, depth).is_err());
    }
    assert!(validate_mtp_enable(Architecture::Gemma4, 1).is_err());
    assert!(validate_mtp_enable(Architecture::EmbeddingGemma2, 1).is_err());
    assert!(validate_mtp_enable(Architecture::Flint, 1).is_err());
    Ok(())
}

#[test]
fn glm_mtp_draft_step_config_and_checkpoint_skip() -> Result<()> {
    assert!(glm_mtp_draft_step_config(0, None, 0).is_err());
    let prefill_cfg = glm_mtp_draft_step_config(16, Some(PrefixLastInputKind::PrefillChunk), 16)?;
    assert_eq!(prefill_cfg.draft_pos, 15);
    assert_eq!(prefill_cfg.committed_row, 15);
    assert!(prefill_cfg.retain_committed_on_reject);
    assert!(!glm_reject_needs_mtp_restore(
        prefill_cfg.retain_committed_on_reject
    ));
    assert!(glm_reject_needs_mtp_restore(false));

    let decode_cfg = glm_mtp_draft_step_config(17, Some(PrefixLastInputKind::DecodeToken), 1)?;
    assert_eq!(decode_cfg.draft_pos, 16);
    assert_eq!(decode_cfg.committed_row, 0);
    Ok(())
}

#[test]
fn glm_final_rms_mode_is_standard_double_round() {
    assert!(matches!(glm_final_rms_mode(), RmsMode::Standard));
    // inv = 0x3f80_7f00 rounds down to bf16 1.0 (0x3f80), so double-round * 1.5 = 0x3fc0 while single-round = 0x3fc1.
    let x = 1.0f32;
    let inv = f32::from_bits(0x3f80_7f00);
    let w = bf16::from_bits(0x3fc0).to_f32();
    let single = bf16::from_f32((x * inv) * w);
    let double = bf16::from_f32(bf16::from_f32(x * inv).to_f32() * w);
    assert_eq!(single.to_bits(), 0x3fc1);
    assert_eq!(double.to_bits(), 0x3fc0);
    assert_ne!(single.to_bits(), double.to_bits());
}

#[test]
fn saved_prefix_meta_rollback_truncates_committed_ids_and_restores_pending() {
    let mut position = 7usize;
    let mut committed = vec![10, 20, 30, 40, 50, 60, 70];
    let mut pending = Some(99);
    let mut resident = 1usize;
    let mut kind = Some(PrefixLastInputKind::DecodeToken);
    restore_saved_prefix_meta(
        &mut position,
        &mut committed,
        &mut pending,
        &mut resident,
        &mut kind,
        SavedPrefixMeta {
            position: 3,
            pending_token: Some(40),
            resident_ids_len: 3,
            last_input_kind: Some(PrefixLastInputKind::PrefillChunk),
        },
    );
    assert_eq!(position, 3);
    assert_eq!(committed, vec![10, 20, 30]);
    assert_eq!(pending, Some(40));
    assert_eq!(resident, 3);
    assert_eq!(kind, Some(PrefixLastInputKind::PrefillChunk));
}

#[test]
fn recurrent_tap_finite_check_skips_alias_on_post_mtp_norm() {
    assert!(!recurrent_tap_needs_extra_finite(
        MtpRecurrentTap::PostMtpNorm
    ));
    assert!(recurrent_tap_needs_extra_finite(
        MtpRecurrentTap::PreMtpNorm
    ));
}
