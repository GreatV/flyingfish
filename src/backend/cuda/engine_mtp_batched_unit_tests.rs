use super::*;
use crate::model_spec::Architecture;
use crate::mtp::transaction::Round;
use crate::prefix_state::{PrefixLastInputKind, PrefixLogitsCache};

#[test]
fn validate_batch_setup_rejects_poisoned_non_qwen_and_unbound() -> Result<()> {
    validate_batch_setup(Architecture::Qwen35Text, false, 0, Some((true, false)))?;
    assert!(validate_batch_setup(Architecture::Glm5Next, false, 0, Some((true, false))).is_err());
    assert!(validate_batch_setup(Architecture::Gemma4, false, 0, Some((true, false))).is_err());
    assert!(validate_batch_setup(Architecture::Qwen35Text, true, 0, Some((true, false))).is_err());
    assert!(validate_batch_setup(Architecture::Qwen35Text, false, 1, Some((true, false))).is_err());
    assert!(
        validate_batch_setup(Architecture::Qwen35Text, false, 0, Some((false, false))).is_err()
    );
    assert!(validate_batch_setup(Architecture::Qwen35Text, false, 0, Some((true, true))).is_err());
    assert!(validate_batch_setup(Architecture::Qwen35Text, false, 0, None).is_err());
    Ok(())
}

#[test]
fn commit_batch_prefix_meta_updates_k_ge_1_and_skips_k0() {
    let mut committed = vec![10, 20, 30];
    let mut pending = Some(40);
    let mut resident = 3;
    let mut kind = Some(PrefixLastInputKind::PrefillChunk);
    let mut meta = BatchPrefixMeta {
        committed_prefix_ids: &mut committed,
        pending_token: &mut pending,
        resident_ids_len: &mut resident,
        last_input_kind: &mut kind,
    };
    let batched = BatchRound {
        round: Round {
            tokens: vec![50, 60, 70],
            proposals: vec![50, 60, 80, 90],
            matched: 2,
            accepted: 2,
            consumed: 3,
        },
        kept_verify_state: false,
        verify_predictions: vec![50, 60, 70, 0, 0],
    };
    commit_batch_prefix_meta(&mut meta, 3, 40, 70, &batched);
    assert_eq!(committed, vec![10, 20, 30, 40, 50, 60]);
    assert_eq!(pending, Some(70));
    assert_eq!(resident, 3);
    assert_eq!(kind, Some(PrefixLastInputKind::DecodeToken));

    // k == 0 path (verify_predictions empty): e.decode() already pushed token 70.
    committed.push(70);
    pending = Some(71);
    resident = 1;
    let mut meta_k0 = BatchPrefixMeta {
        committed_prefix_ids: &mut committed,
        pending_token: &mut pending,
        resident_ids_len: &mut resident,
        last_input_kind: &mut kind,
    };
    let k0 = BatchRound {
        round: Round {
            tokens: vec![71],
            proposals: vec![],
            matched: 0,
            accepted: 0,
            consumed: 1,
        },
        kept_verify_state: false,
        verify_predictions: vec![],
    };
    commit_batch_prefix_meta(&mut meta_k0, 6, 70, 71, &k0);
    assert_eq!(committed, vec![10, 20, 30, 40, 50, 60, 70]);
    assert_eq!(pending, Some(71));
}

#[test]
fn capture_epilogue_and_hotloop_predicates_match_contract() {
    let mut cache = PrefixLogitsCache::default();
    let saved = cache;
    cache.mark_valid();
    assert!(cache.read().is_ok());
    cache = saved;
    assert!(cache.read().is_err());
    assert!(!capture_epilogue_needs_restore(false));
    assert!(capture_epilogue_needs_restore(true));
    assert!(draft_needs_hidden_finite_check(0));
    assert!(!draft_needs_hidden_finite_check(1));
    assert!(!draft_needs_hidden_finite_check(3));
    assert!(!repair_needs_mtp_sequence_sync(1));
    assert!(repair_needs_mtp_sequence_sync(2));
    assert!(repair_needs_mtp_sequence_sync(5));
}
