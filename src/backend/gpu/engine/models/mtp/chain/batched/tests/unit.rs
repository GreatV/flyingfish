use super::super::*;
use crate::generate::mtp::transaction::Round;
use crate::generate::prefix_state::PrefixLastInputKind;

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
