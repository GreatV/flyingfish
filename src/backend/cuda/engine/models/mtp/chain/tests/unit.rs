use super::super::*;
use crate::generate::prefix_state::PrefixLastInputKind;

#[test]
fn glm_mtp_draft_step_config_and_checkpoint_skip() -> Result<()> {
    assert!(glm_mtp_draft_step_config(0, None, 0).is_err());
    for (start_pos, kind, resident, committed_row) in [
        (3, PrefixLastInputKind::PrefillChunk, 3, 2),
        (16, PrefixLastInputKind::PrefillChunk, 16, 15),
        (4, PrefixLastInputKind::DecodeToken, 1, 0),
        (17, PrefixLastInputKind::DecodeToken, 1, 0),
    ] {
        let config = glm_mtp_draft_step_config(start_pos, Some(kind), resident)?;
        ensure!(
            config.draft_pos == start_pos - 1
                && config.committed_row == committed_row
                && config.hidden_tap == MtpHiddenTap::PostFinalNorm
                && config.retain_committed_on_reject,
            "DEFECT MTP step config mismatch at start_pos={start_pos}: {config:?}"
        );
        ensure!(
            !glm_reject_needs_mtp_restore(config.retain_committed_on_reject),
            "DEFECT a retained committed row needs an MTP restore at start_pos={start_pos}"
        );
        println!(
            "GLM_MTP_DRAFT_STEP_CONFIG start_pos={start_pos} kind={kind:?} draft_pos={} committed_row={committed_row} hidden_tap=PostFinalNorm retain_committed_on_reject=true",
            config.draft_pos
        );
    }
    assert!(glm_reject_needs_mtp_restore(false));
    Ok(())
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
