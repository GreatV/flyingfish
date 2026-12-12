use super::*;
#[test]
fn verify_rows_fit_the_selected_depth_and_chunk() -> Result<()> {
    for depth in 1..MAX_VERIFY_ROWS {
        let options = MtpOptions {
            depth,
            hidden_tap: MtpHiddenTap::PostFinalNorm,
            recurrent_tap: MtpRecurrentTap::PostMtpNorm,
            graph: false,
        };
        assert_eq!(options.verify_rows(None)?, depth + 1);
        assert_eq!(options.verify_rows(Some(depth + 1))?, depth + 1);
        assert!(options.verify_rows(Some(depth)).is_err());
        assert_eq!(options.verify_rows(Some(4)).is_ok(), depth <= 3);
    }
    Ok(())
}

fn spec() -> ModelSpec {
    ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../tests/data/q38-config.json")).unwrap(),
        &serde_json::Value::Null,
    )
    .unwrap()
}

fn glm_spec() -> ModelSpec {
    ModelSpec::glm5_next(
        &serde_json::from_str(include_str!("../../../tests/data/glm53-flash-config.json")).unwrap(),
        &serde_json::json!({"eos_token_id": [154820, 154827, 154829]}),
    )
    .unwrap()
}

#[test]
fn glm_prefill_budget_holds_one_row_inside_the_spare_bytes() -> Result<()> {
    let row = GLM_PREFILL_ROW_BYTES;
    assert_eq!(row, 60_422);
    let base = glm_attachment_bytes(&glm_spec(), 4_096, 2)?;
    assert!(glm_prefill_budget(2_048, 4_096, row - 1, base, row).is_err());
    for (spare, expect) in [(row, 1), (100 * row - 1, 99), (usize::MAX, 2_048)] {
        let (rows, needed) = glm_prefill_budget(2_048, 4_096, spare, base, row)?;
        assert_eq!(rows, expect, "spare {spare}");
        assert_eq!(needed, base + expect * row, "spare {spare}");
    }
    assert_eq!(
        glm_prefill_budget(256, 4_096, usize::MAX, base, row)?.0,
        256
    );
    assert_eq!(glm_prefill_budget(256, 128, usize::MAX, base, row)?.0, 128);
    assert_eq!(glm_prefill_budget(0, 4_096, usize::MAX, base, row)?.0, 1);
    Ok(())
}

/// The formula against the bytes the attachment counted at its attach: GLM-5.3-Flash at capacity 640 and
/// two verify rows counted 871,579,598 B on a 128 GB device with one memory pool, with its four hidden
/// buffers at the 5,120 values of `HIDDEN`. At the 4,096 of the model they take 8,192 B less. The 784 B of
/// the decision slots and four prefill rows are included.
#[test]
fn glm_attachment_bytes_equal_the_bytes_the_attach_allocates() -> Result<()> {
    let counted = 871_579_598usize;
    let wider_hidden_buffers = 4 * (HIDDEN - 4_096) * 2;
    let decision_slots = 784;
    let prefill_rows = 4;
    assert_eq!(
        glm_attachment_bytes(&glm_spec(), 640, 2)?
            + decision_slots
            + prefill_rows * GLM_PREFILL_ROW_BYTES,
        counted - wider_hidden_buffers
    );
    Ok(())
}

#[test]
fn mtp_component_uses_full_attention() {
    let component = component_spec(&spec()).unwrap();
    assert_eq!(component.layers.len(), 1);
    let layer = &component.layers[0];
    assert_eq!(layer.mixer, crate::model_spec::Mixer::FullAttention);
    assert_eq!(layer.state_index, 0);
    assert!(layer.rope);
    assert_eq!(layer.sliding_window, None);
    assert_eq!(layer.ffn, crate::model_spec::FfnKind::Dense);
    assert!(component.gdn.is_some());

    let glm_component = component_spec(&glm_spec()).unwrap();
    assert!(glm_component.gdn.is_none());
}

#[test]
fn glm_mtp_rejection_commits_prefix_one_without_target_replay() -> Result<()> {
    let reject = glm_mtp_commit_plan(33, 9001, 42, 77, false);
    assert_eq!(reject.accepted, 0);
    assert_eq!(reject.consumed, 1);
    assert_eq!(reject.next_position, 34);
    assert_eq!(reject.dsa_committed_keys, 34);
    assert_eq!(reject.select_prefix_rows, Some(1));
    assert_eq!(reject.replay_target_passes, 0);
    assert!(!reject.commit_mtp_row0);
    assert!(!reject.carry_verify_row1_hidden);
    assert_eq!(reject.next_pending_token, 42);

    let accept = glm_mtp_commit_plan(33, 42, 42, 77, false);
    assert_eq!(accept.accepted, 1);
    assert_eq!(accept.consumed, 2);
    assert_eq!(accept.next_position, 35);
    assert_eq!(accept.dsa_committed_keys, 35);
    assert_eq!(accept.select_prefix_rows, None);
    assert_eq!(accept.replay_target_passes, 0);
    assert!(accept.commit_mtp_row0);
    assert!(accept.carry_verify_row1_hidden);
    assert_eq!(accept.next_pending_token, 77);

    let short = glm_mtp_dense_indices(2050).unwrap();
    assert_eq!(short, (0..2051).collect::<Vec<i32>>());
    assert!(glm_mtp_dense_indices(2051).is_none());

    let accepted_eos = glm_mtp_commit_plan(33, 42, 42, 77, true);
    assert_eq!(accepted_eos, reject);

    let dsa = crate::plan::op_contract::DsaSpec::glm53();
    let incomplete = glm_mtp_dsa_truncation(dsa, 64, 2, 2, 1)?;
    assert_eq!(incomplete.restore_slots, vec![3]);
    assert_eq!(incomplete.incomplete_pool, Some(0));
    assert!(incomplete.restore_pools.is_empty());
    assert_eq!(incomplete.meta.prefix, 2);
    assert_eq!(incomplete.meta.valid_rows, 1);
    assert_eq!(incomplete.meta.key_count, 3);

    let completed = glm_mtp_dsa_truncation(dsa, 64, 3, 2, 1)?;
    assert_eq!(completed.restore_slots, vec![4]);
    assert_eq!(completed.incomplete_pool, None);
    assert_eq!(completed.restore_pools, vec![1]);
    assert_eq!(completed.meta.prefix, 3);
    assert_eq!(completed.meta.valid_rows, 1);
    assert_eq!(completed.meta.key_count, 4);

    let glm = glm_spec();
    assert_eq!(snapshot_bytes_for_rows(&glm, 2)?, 152_633_344);
    assert!(glm_attachment_bytes(&glm, 64, 2)? > 152_633_344);
    Ok(())
}

fn plan() -> MtpPlan {
    MtpPlan {
        hidden_tap: MtpHiddenTap::PreFinalNorm,
        recurrent_tap: MtpRecurrentTap::PostMtpNorm,
        max_rows: 116,
        capacity: 128,
        phase: ExecutionPhase::Prefill,
    }
}
#[test]
fn memory_and_capacity_are_checked() {
    let p = plan();
    let m = p.memory(&spec()).unwrap();
    assert_eq!(m.weights, 5_562_793_344);
    assert_eq!(m.kv, 128 * 4096);
    assert!(m.total > m.weights + m.arena + m.kv);
    assert!(p.check_rows(127, 1).is_ok());
    assert!(p.check_rows(128, 1).is_err());
    assert!(p.check_rows(usize::MAX, 1).is_err());
    for (max_rows, capacity, phase) in [
        (0, 128, ExecutionPhase::Prefill),
        (129, 128, ExecutionPhase::Prefill),
        (2, 128, ExecutionPhase::Decode),
        (1, usize::MAX, ExecutionPhase::Prefill),
    ] {
        assert!(
            MtpPlan {
                max_rows,
                capacity,
                phase,
                ..p
            }
            .memory(&spec())
            .is_err()
        );
    }
    use crate::format::checkpoint::LoadPolicy as L;
    use crate::format::checkpoint::TensorScope as S;
    assert!(L::MtpProbe.selects_tensor(S::Text, "lm_head.weight"));
    assert!(!L::MtpProbe.selects_tensor(S::Text, "model.language_model.norm.weight"));
    assert!(!L::MtpProbe.selects_tensor(
        S::Text,
        "model.language_model.layers.0.input_layernorm.weight"
    ));
    assert!(L::MtpProbe.selects(S::Mtp));
    assert!(!L::MtpProbe.selects(S::Vision));
    assert!(!L::TextOnly.selects(S::Mtp));
    assert!(L::TextWithMtp.selects(S::Text));
}

#[test]
fn canonical_repair_scratch_covers_bound_rows() -> Result<()> {
    for capacity in [64, 18432] {
        for rows in [1, 4, 53, 2048] {
            if rows > capacity {
                continue;
            }
            let bytes = scratch_bytes(capacity, rows)?;
            assert!(bytes.is_multiple_of(256));
            for repair_rows in 1..=rows.min(4) {
                let required = AttentionWorkspace::new(
                    &crate::plan::op_contract::FullAttentionSpec::q38(),
                    repair_rows as u32,
                    capacity as u32,
                    256.min((capacity / 32 * 32) as u32),
                )?
                .bytes as usize;
                assert!(
                    bytes >= required,
                    "capacity={capacity} bound_rows={rows} repair_rows={repair_rows}: allocated={bytes} required={required}"
                );
            }
        }
    }
    assert_eq!(scratch_bytes(64, 1)?, 27_136);
    assert_eq!(scratch_bytes(64, 3)?, 80_896);
    Ok(())
}

#[test]
fn snapshot_and_attachment_bytes_share_the_workspace_budget() -> Result<()> {
    let s = spec();
    assert_eq!(snapshot_bytes(&s)?, 627572736);
    let prod = AttachmentBudget::new(&s, 131072)?;
    assert_eq!(
        prod.fixed_bytes + 5 * prod.row_bytes + prod.workspace(5)?,
        attachment_bytes(&s, 131072, 5, true)?
    );
    let p = MtpPlan {
        max_rows: 16,
        capacity: 128,
        ..plan()
    };
    assert_eq!(
        p.memory(&s)?.total - p.memory_with_head_rows(&s, 1)?.total,
        15 * VOCAB * 2
    );
    let b = AttachmentBudget::new(&s, 128)?;
    for rows in [1, 128] {
        assert_eq!(
            b.fixed_bytes + rows * b.row_bytes + b.workspace(rows)?,
            attachment_bytes(&s, 128, rows, true)?
        );
    }
    let total = 8usize << 30;
    let request = crate::generate::prefill::WorkspaceRequest {
        capacity: 128,
        requested: None,
        total,
        alignment: 8,
        free_after_resident: total / 16
            + b.fixed_bytes
            + 20 * (64 + b.row_bytes)
            + b.workspace(20)?
            + 1024,
        row_bytes: 64,
        fixed_transient_bytes: 0,
    };
    let plain = crate::generate::prefill::WorkspaceBudget::new(request, |_| Ok(1024), Ok)?;
    let combined = crate::generate::prefill::WorkspaceBudget::new(
        crate::generate::prefill::WorkspaceRequest {
            row_bytes: request.row_bytes + b.row_bytes,
            fixed_transient_bytes: b.fixed_bytes,
            ..request
        },
        |rows| Ok(1024 + b.workspace(rows)?),
        Ok,
    )?;
    assert!(combined.plan.chunk < plain.plan.chunk);
    assert_eq!(combined.plan.chunk, 16);
    assert_eq!(combined.plan.reserve_bytes, total / 16);
    assert!(
        combined.planned_transient_bytes + combined.plan.reserve_bytes
            <= request.free_after_resident
    );
    assert!(
        crate::generate::prefill::WorkspaceBudget::new(
            crate::generate::prefill::WorkspaceRequest {
                requested: Some(32),
                row_bytes: request.row_bytes + b.row_bytes,
                fixed_transient_bytes: b.fixed_bytes,
                ..request
            },
            |rows| Ok(1024 + b.workspace(rows)?),
            Ok,
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn glm_attachment_uses_model_hidden_div_ceil_and_checked_bounds() -> Result<()> {
    let mut glm = glm_spec();
    // Verify head_buf scales with spec.hidden (4*h*2), not Q38 HIDDEN (5120).
    let mut zero_moe = glm.clone();
    let mut zm = zero_moe.moe.unwrap();
    zm.experts = 0;
    zm.experts_per_tok = 0;
    zm.expert_intermediate = 0;
    zero_moe.moe = Some(zm);
    zero_moe.hidden = 4096;
    let at_4096 = glm_attachment_bytes(&zero_moe, 64, 2)?;
    zero_moe.hidden = 4224;
    let at_4224 = glm_attachment_bytes(&zero_moe, 64, 2)?;
    assert_eq!(
        at_4224 - at_4096,
        4 * (4224 * 4224 - 4096 * 4096) + 37483 * 128 + 4
    );

    // Changing expert_intermediate from 128 to 129 must bump block count via div_ceil(128).
    let mut moe_128 = glm.moe.unwrap();
    moe_128.expert_intermediate = 128;
    glm.moe = Some(moe_128);
    let at_128 = glm_attachment_bytes(&glm, 64, 2)?;
    let mut moe_129 = moe_128;
    moe_129.expert_intermediate = 129;
    glm.moe = Some(moe_129);
    let at_129 = glm_attachment_bytes(&glm, 64, 2)?;
    let expected_linear_delta = (3 + moe_128.experts_per_tok as usize * 3) * glm.hidden as usize
        + 1
        + moe_128.experts_per_tok as usize * 7
        + 6;
    assert!(at_129 - at_128 > expected_linear_delta);

    // Overflowing prefix + active_rows or invalid DsaSpec (pool == 0) must return Err.
    let mut bad_dsa = crate::plan::op_contract::DsaSpec::glm53();
    bad_dsa.pool = 0;
    assert!(glm_mtp_dsa_truncation(bad_dsa, 64, 2, 2, 1).is_err());
    assert!(
        glm_mtp_dsa_truncation(
            crate::plan::op_contract::DsaSpec::glm53(),
            64,
            usize::MAX,
            2,
            1
        )
        .is_err()
    );

    // Capacities above u32::MAX must not silently truncate in key_chunk or scratch_bytes.
    let huge_cap = (u32::MAX as usize) + 1;
    let wide = MtpPlan {
        capacity: huge_cap,
        ..plan()
    };
    assert_eq!(wide.key_chunk(), 256);
    assert!(scratch_bytes(huge_cap, 1).is_err());

    // Shifted absolute position and resident request bounds.
    let mut s = spec();
    s.max_position = 128;
    let p = MtpPlan {
        max_rows: 16,
        capacity: 128,
        ..plan()
    };
    p.validate(&s)?;
    p.check_absolute_rows(125, 2, 128)?;
    assert!(p.check_absolute_rows(126, 2, 128).is_err());
    assert!(p.check_absolute_rows(usize::MAX, 1, 128).is_err());
    assert!(MtpPlan { capacity: 129, ..p }.validate(&s).is_err());
    assert!(check_request(31, 1, 32).is_ok());
    assert!(check_request(32, 1, 32).is_err());
    assert!(check_request(usize::MAX, 1, usize::MAX).is_err());
    Ok(())
}
