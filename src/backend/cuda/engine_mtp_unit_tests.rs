use super::*;

#[test]
fn mtp_attention_key_matches_prefill_bucket_and_decode_exact() -> Result<()> {
    assert_eq!(mtp_attention_key(ExecutionPhase::Prefill, 20, 64)?, 32);
    assert_eq!(mtp_attention_key(ExecutionPhase::Prefill, 16, 64)?, 16);
    assert_eq!(mtp_attention_key(ExecutionPhase::Prefill, 64, 64)?, 64);
    assert_eq!(mtp_attention_key(ExecutionPhase::Decode, 1, 64)?, 1);
    assert!(mtp_attention_key(ExecutionPhase::Prefill, 0, 64).is_err());
    assert!(mtp_attention_key(ExecutionPhase::Prefill, 65, 64).is_err());
    Ok(())
}

#[test]
fn run_contract_rejects_invalid_output_device_and_overlap_mutants() -> Result<()> {
    let embed_len = VOCAB * HIDDEN;
    validate_run_contract(
        1,
        ExecutionPhase::Decode,
        OutputMode::Queued,
        1,
        true,
        embed_len,
    )?;
    validate_run_contract(
        4,
        ExecutionPhase::Prefill,
        OutputMode::Repair,
        1,
        true,
        embed_len,
    )?;
    assert!(
        validate_run_contract(
            2,
            ExecutionPhase::Prefill,
            OutputMode::PredictDevice,
            4,
            false,
            embed_len
        )
        .is_err()
    );
    assert!(
        validate_run_contract(
            2,
            ExecutionPhase::Prefill,
            OutputMode::Queued,
            4,
            true,
            embed_len
        )
        .is_err()
    );
    assert!(
        validate_run_contract(
            1,
            ExecutionPhase::Decode,
            OutputMode::PredictDevice,
            1,
            true,
            embed_len
        )
        .is_err()
    );
    assert!(
        validate_run_contract(
            1,
            ExecutionPhase::Decode,
            OutputMode::Predict,
            1,
            true,
            embed_len
        )
        .is_err()
    );
    assert!(
        validate_run_contract(
            usize::from(u16::MAX) + 1,
            ExecutionPhase::Prefill,
            OutputMode::StateOnly,
            1,
            false,
            embed_len
        )
        .is_err()
    );
    assert!(
        validate_run_contract(
            1,
            ExecutionPhase::Decode,
            OutputMode::Queued,
            1,
            true,
            embed_len - 1
        )
        .is_err()
    );

    check_stage_input_spans(0x1000, 0x1000, 0x2000, 0x3000, 0x4000, 4)?;
    check_stage_input_spans(0x1000, 0x1100, 0x2000, 0x3000, 0x4000, 4)?;
    assert!(check_stage_input_spans(0x1000, 0x1004, 0x2000, 0x3000, 0x4000, 4).is_err());
    assert!(check_stage_input_spans(0x1000, 0x1100, 0x1104, 0x3000, 0x4000, 4).is_err());
    assert!(check_stage_input_spans(0x1000, 0x1100, 0x3008, 0x3000, 0x4000, 4).is_err());
    assert!(check_stage_input_spans(0x1000, 0x1100, 0x4010, 0x3000, 0x4000, 4).is_err());
    Ok(())
}

#[test]
fn direct_repair_hidden_only_bypasses_copy_for_repair_mode() -> Result<()> {
    let src = unsafe {
        Tensor::<bf16, 2>::new(
            0x10000,
            [4, HIDDEN as u32],
            [HIDDEN as u64, 1],
            (4 * HIDDEN * 2) as u64,
        )?
    };
    assert!(direct_repair_hidden(OutputMode::Repair, Some(src)).is_some());
    assert!(direct_repair_hidden(OutputMode::Queued, Some(src)).is_none());
    assert!(direct_repair_hidden(OutputMode::StateOnly, Some(src)).is_none());
    assert!(direct_repair_hidden(OutputMode::Repair, None).is_none());
    Ok(())
}
