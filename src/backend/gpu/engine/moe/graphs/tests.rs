use super::*;
use crate::model_spec::{FfnKind, LayerPlan, Mixer};

fn layer(ffn: FfnKind) -> LayerPlan {
    LayerPlan {
        mixer: Mixer::FullAttention,
        state_index: 0,
        rope: true,
        sliding_window: None,
        ffn,
        geometry: None,
    }
}

#[test]
fn decode_capture_logit_catches_sm75_fp16_inf_and_nan() {
    for bits in [0x7C00u16, 0xFC00, 0x7E00, 0x7C01, 0xFE00] {
        let raw = bf16::from_bits(bits);
        assert!(raw.to_f32().is_finite());
        assert!(!decode_capture_logit(raw, true).is_finite());
    }
    assert_eq!(
        decode_capture_logit(bf16::from_bits(half::f16::from_f32(1.5).to_bits()), true),
        1.5
    );
    assert_eq!(decode_capture_logit(bf16::from_f32(1.5), false), 1.5);
}

#[test]
fn verify_row_range_and_slot_layer_for_ffn_reject_invalid_inputs() -> Result<()> {
    assert!(verify_row_range(0).is_none());
    assert!(verify_row_range(1).is_none());
    assert_eq!(verify_row_range(2), Some(2..=2));
    assert_eq!(verify_row_range(5), Some(2..=5));

    let hybrid = [
        layer(FfnKind::Dense),
        layer(FfnKind::Moe),
        layer(FfnKind::Moe),
    ];
    assert!(slot_layer_for_ffn(&hybrid, 0).is_err());
    assert_eq!(slot_layer_for_ffn(&hybrid, 1)?, 0);
    assert_eq!(slot_layer_for_ffn(&hybrid, 2)?, 1);
    assert!(slot_layer_for_ffn(&hybrid, 3).is_err());

    let split = [
        layer(FfnKind::Dense),
        layer(FfnKind::Moe),
        layer(FfnKind::Dense),
        layer(FfnKind::Moe),
    ];
    assert!(slot_layer_for_ffn(&split, 2).is_err());
    assert!(slot_layer_for_ffn(&split, 3).is_err());

    let contiguous = [
        layer(FfnKind::Dense),
        layer(FfnKind::Moe),
        layer(FfnKind::Moe),
        layer(FfnKind::Moe),
    ];
    assert_eq!(peer_tail_start(&contiguous, 1, false)?, Some(2));
    assert_eq!(peer_tail_start(&contiguous, 1, true)?, None);
    assert!(peer_tail_start(&split, 1, false).is_err());
    let layer0_moe = [layer(FfnKind::Moe), layer(FfnKind::Moe)];
    assert!(peer_tail_start(&layer0_moe, 0, false).is_err());
    Ok(())
}

#[test]
fn resident_stats_rollback_and_host_state_restore_match_contract() {
    assert_eq!(resident_moe_stats_delta(5, 4, 8), (5, 160, 5));
    assert!(!capture_needs_rollback(false, false));
    assert!(!capture_needs_rollback(false, true));
    assert!(capture_needs_rollback(true, true));
    assert!(!capture_needs_rollback(true, false));

    let mut prefix = true;
    let mut active_rows = 5usize;
    restore_capture_host_state(&mut prefix, false, Some(&mut active_rows), Some(0));
    assert!(!prefix);
    assert_eq!(active_rows, 0);
}
