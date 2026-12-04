use super::*;

fn request(capacity: usize, requested: Option<usize>, free: usize) -> WorkspaceRequest {
    WorkspaceRequest {
        capacity,
        requested,
        free_after_resident: free,
        total: 160_000,
        alignment: 32,
        row_bytes: 4,
        fixed_transient_bytes: 512,
    }
}

/// The default chunk is the memory-admitted row limit rounded DOWN to the
/// alignment and then bounded by `select`; an explicit request is honoured up to
/// the row limit WITHOUT `select`.
#[test]
fn default_chunk_is_bounded_by_select_and_requests_are_not() -> Result<()> {
    let cap = |admitted: usize| Ok(admitted.min(2048));
    let wide = WorkspaceBudget::new(request(262_144, None, 160_000), |r| Ok(8 * r), cap)?;
    assert_eq!(wide.plan.chunk, 2048, "the default is clamped");
    assert!(wide.plan.chunk <= wide.plan.row_limit);
    let exact = WorkspaceBudget::new(request(262_144, None, 160_000), |r| Ok(8 * r), Ok)?;
    assert!(
        exact.plan.chunk > 2048,
        "select may pass the admitted chunk through"
    );
    let explicit = WorkspaceBudget::new(request(262_144, Some(8192), 160_000), |r| Ok(8 * r), cap)?;
    assert_eq!(
        explicit.plan.chunk, 8192,
        "an explicit chunk is never clamped"
    );
    let over = WorkspaceBudget::new(request(262_144, Some(1 << 20), 160_000), |r| Ok(8 * r), cap);
    assert!(over.is_err(), "an explicit chunk still faces the row limit");
    Ok(())
}

#[test]
fn default_chunk_is_the_admitted_limit_rounded_down() -> Result<()> {
    for capacity in [
        1, 17, 31, 32, 511, 512, 513, 1021, 1024, 2047, 2048, 2049, 4096, 8192,
    ] {
        for free in [11_000, 14_000, 25_000, 160_000] {
            let budget = WorkspaceBudget::new(request(capacity, None, free), |r| Ok(8 * r), Ok)?;
            let chunk = budget.plan.chunk;
            assert!(chunk > 0 && chunk <= budget.plan.row_limit);
            assert!(chunk == budget.plan.row_limit || chunk.is_multiple_of(32));
            assert_eq!(budget.plan.requested_chunk, None);
            assert_eq!(budget.operator_workspace_bytes, 8 * chunk);
            assert_eq!(budget.planned_transient_bytes, 4 * chunk + 512 + 8 * chunk);
        }
    }
    Ok(())
}

#[test]
fn every_budget_field_is_carried_and_requests_are_bounded() -> Result<()> {
    let budget = WorkspaceBudget::new(request(8192, Some(2048), 160_000), |r| Ok(8 * r), Ok)?;
    assert_eq!(budget.plan.chunk, 2048);
    assert_eq!(budget.plan.requested_chunk, Some(2048));
    assert_eq!(budget.plan.free_bytes, 160_000);
    assert_eq!(budget.plan.reserve_bytes, 160_000 / 16);
    assert_eq!(budget.plan.row_bytes, 4);
    assert_eq!(budget.plan.alignment, 32);
    assert_eq!(budget.accounting, "free_after_resident");
    assert!(
        WorkspaceBudget::new(request(8192, Some(1 << 20), 160_000), |r| Ok(8 * r), Ok).is_err()
    );
    assert!(WorkspaceBudget::new(request(8192, Some(0), 160_000), |r| Ok(8 * r), Ok).is_err());
    assert!(WorkspaceBudget::new(request(0, None, 160_000), |r| Ok(8 * r), Ok).is_err());
    assert!(WorkspaceBudget::new(request(8192, None, 1), |r| Ok(8 * r), Ok).is_err());
    Ok(())
}

#[test]
fn expert_span_destinations_and_wave_floor_precede_cache_capacity() -> Result<()> {
    use crate::experts::{
        catalogue::ExpertGeometry,
        plan::{PlanInputs, ServiceCell, ServiceTable},
    };
    let model = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let geometry = ExpertGeometry::from_model(&model)?;
    let layout = crate::experts::catalogue::ExpertLayout::new(
        model.expert_format.context("MoE expert_format missing")?,
        &geometry,
    )?;
    let slot_bytes = layout.slot_bytes();
    let row_bytes = crate::work_layout::RowWorkSpec::new(&model)?.row_bytes()?;
    let request = ExpertWorkspaceRequest {
        mixer: WorkspaceRequest {
            capacity: 65_536,
            requested: Some(37),
            free_after_resident: 24 << 30,
            total: 24 << 30,
            alignment: 32,
            row_bytes,
            fixed_transient_bytes: 8192,
        },
        span_rows: 65_536,
        wave_rows: 71,
        wave_workspace_bytes: 71 * 937,
        device_headroom_bytes: 4096,
        host_fixed_bytes: 16384,
        prefill_staging_slots: 2,
        disk_ring_slots: 3,
    };
    let candidates = [97, 65_536]
        .map(|span_rows| {
            ExpertWorkspaceBudget::new(
                ExpertWorkspaceRequest {
                    span_rows,
                    ..request
                },
                geometry,
                slot_bytes,
                |r| Ok(r * 257),
                Ok,
            )
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let budget = &candidates[1];
    let reserves = &budget.candidate.reserves;
    assert_eq!(budget.mixer.plan.chunk, 37);
    assert_eq!(budget.workspace_rows, 71);
    assert_eq!(budget.mixer.operator_workspace_bytes, 71 * 937);
    assert_eq!(reserves.residual_row_bytes, 4096);
    assert_eq!(reserves.normalized_row_bytes, 4096);
    assert_eq!(reserves.contribution_row_bytes, 32768);
    assert_eq!(reserves.done_row_bytes, 32);
    assert_eq!(reserves.route_row_bytes, 80);
    assert_eq!(budget.borrowed_slots, 428);
    let fixed = 8192 + 71 * row_bytes + 71 * 937 + 4096 + 33088;
    assert_eq!(reserves.device_fixed_bytes, fixed as u64);
    assert_eq!(reserves.span_bytes(request.span_rows)?, 65_536 * 41072);
    for rows in [1, 97, request.span_rows] {
        let layout = ExpertSpanLayout::new(reserves, geometry, slot_bytes, rows)?;
        layout.validate_wave(1, 1)?;
        assert!(layout.validate_wave(1, 0).is_err());
        if rows >= 12 {
            assert!(layout.validate_wave(12, 8).is_err());
        }
        assert_eq!(layout.bytes, rows as usize * 41072);
        let regions = [
            &layout.residual,
            &layout.normalized,
            &layout.contributions,
            &layout.done,
            &layout.ids,
            &layout.weights,
            &layout.active,
        ];
        assert!(regions.iter().all(|r| r.start % 16 == 0));
        assert!(regions.windows(2).all(|r| r[0].end <= r[1].start));
        assert_eq!(
            layout.contributions.len(),
            layout.rows as usize * 8 * 2048 * 2
        );
        assert_eq!(layout.active.end, layout.bytes);
    }
    assert_eq!(
        reserves.persistent_bytes(slot_bytes)?,
        fixed as u64 + 2 * 6_291_456
    );
    assert_eq!(reserves.host_bytes(slot_bytes)?, 16384 + 3 * 6_291_456);
    let service = ServiceTable::new(
        "fixture",
        vec![
            ServiceCell {
                workers: 1,
                rows: 1,
                experts: 1,
                seconds: 1.0 / 65536.0,
            },
            ServiceCell {
                workers: 1,
                rows: 1,
                experts: 8,
                seconds: 0.001,
            },
        ],
    )?;
    let inputs = PlanInputs {
        geometry,
        layout: layout.clone(),
        device_free_bytes: request.mixer.free_after_resident as u64,
        host_available_bytes: 48 << 30,
        h2d_bytes_per_second: (16u64 << 30) as f64,
        d2h_bytes_per_second: (16u64 << 30) as f64,
        copy_engines: 2,
        disk_readers: 1,
        host_registration_bytes: 0,
        service: &service,
        reserves,
        span_rows: request.span_rows,
        wave_rows: request.wave_rows,
    };
    let (index, capacity, admission) = ExpertWorkspaceBudget::select(&inputs, 65_536, &candidates)?;
    assert_eq!(index, 1);
    assert_eq!(admission.budget_bytes_per_token, 10 << 20);
    assert_eq!(capacity.spare_blocks, 1);
    assert_eq!(capacity.span_rows, 65_536);
    assert_eq!(capacity.wave_rows, 71);
    let slots: u64 = capacity.slots_per_layer.iter().map(|&n| u64::from(n)).sum();
    let remaining = inputs.device_free_bytes - reserves.persistent_bytes(slot_bytes)?;
    assert_eq!(slots, remaining / slot_bytes);
    assert!(slots - u64::from(budget.borrowed_slots) >= u64::from(geometry.layers));
    let short = &candidates[0];
    assert_eq!(short.borrowed_slots, 1);
    assert_eq!(
        short.candidate.reserves.device_fixed_bytes,
        reserves.device_fixed_bytes
    );
    let short_capacity = crate::experts::plan::capacity(
        &PlanInputs {
            span_rows: 97,
            reserves: &short.candidate.reserves,
            ..inputs.clone()
        },
        1,
    )?;
    assert_eq!(short_capacity.slots_per_layer, capacity.slots_per_layer);
    for changed in [
        PlanInputs {
            copy_engines: 1,
            ..inputs.clone()
        },
        PlanInputs {
            d2h_bytes_per_second: (8u64 << 30) as f64,
            ..inputs.clone()
        },
    ] {
        let (_, capacity, admission) =
            ExpertWorkspaceBudget::select(&changed, 65_536, &candidates)?;
        assert_eq!(admission.budget_bytes_per_token, 5 << 20);
        assert!(capacity.host_blocks > 0);
        assert_eq!(capacity.spare_blocks, 1);
    }
    assert!(
        ExpertWorkspaceBudget::select(
            &PlanInputs {
                d2h_bytes_per_second: f64::NAN,
                ..inputs
            },
            65_536,
            &candidates,
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn expert_workspace_exact_boundary_preserves_minimum_slots_and_headroom() -> Result<()> {
    use crate::experts::catalogue::ExpertGeometry;
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 8,
        hidden: 16,
        intermediate: 8,
        top_k: 2,
    };
    let mut request = ExpertWorkspaceRequest {
        mixer: WorkspaceRequest {
            capacity: 16,
            requested: Some(3),
            free_after_resident: 1 << 20,
            total: 1 << 20,
            alignment: 1,
            row_bytes: 128,
            fixed_transient_bytes: 1024,
        },
        span_rows: 16,
        wave_rows: 5,
        wave_workspace_bytes: 2048,
        device_headroom_bytes: 4096,
        host_fixed_bytes: 512,
        prefill_staging_slots: 2,
        disk_ring_slots: 1,
    };
    let slot_bytes = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &geometry,
    )?
    .slot_bytes();
    let budget = ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok)?;
    let exact = budget.candidate.reserves.persistent_bytes(slot_bytes)?
        + (u64::from(budget.borrowed_slots) + u64::from(geometry.layers)) * slot_bytes;
    request.mixer.free_after_resident = usize::try_from(exact)?;
    let admitted = ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok)?;
    assert_eq!(admitted.workspace_rows, 5);
    assert_eq!(admitted.mixer.operator_workspace_bytes, 2048);
    assert_eq!(
        admitted.candidate.reserves.persistent_bytes(slot_bytes)?
            + (u64::from(admitted.borrowed_slots) + u64::from(geometry.layers)) * slot_bytes,
        exact
    );
    request.mixer.free_after_resident -= 1;
    assert!(ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok).is_err());
    request.mixer.free_after_resident = 1 << 20;
    request.wave_rows = 17;
    assert!(ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok).is_err());
    request.wave_rows = 5;
    request.mixer.requested = Some(17);
    assert!(ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok).is_err());
    request.mixer.requested = Some(3);
    request.mixer.free_after_resident = request.mixer.total + 1;
    assert!(ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok).is_err());
    request.mixer.free_after_resident = request.mixer.total;
    let oversized = ExpertGeometry {
        hidden: u32::MAX,
        experts: u32::MAX,
        top_k: u32::MAX,
        ..geometry
    };
    assert!(
        ExpertWorkspaceBudget::new(request, oversized, slot_bytes, |r| Ok(r * 13), Ok).is_err()
    );

    let peer_geom = crate::experts::catalogue::ExpertGeometry {
        first_layer: 0,
        layers: 4,
        experts: 8,
        hidden: 128,
        intermediate: 64,
        top_k: 2,
    };
    let peer_layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &peer_geom,
    )?;
    let peer_slot = peer_layout.slot_bytes();
    let mut peer_req = request;
    peer_req.mixer.requested = None;
    peer_req.mixer.free_after_resident = usize::try_from(peer_slot * 32 + (1 << 20))?;
    peer_req.mixer.total = peer_req.mixer.free_after_resident;
    let peer_cand = ExpertWorkspaceBudget::new(peer_req, peer_geom, peer_slot, |r| Ok(r * 13), Ok)?;
    let table = crate::experts::plan::ServiceTable::new(
        "test",
        vec![
            crate::experts::plan::ServiceCell {
                workers: 1,
                rows: 1,
                experts: 1,
                seconds: 0.001,
            },
            crate::experts::plan::ServiceCell {
                workers: 1,
                rows: 1,
                experts: 2,
                seconds: 0.002,
            },
            crate::experts::plan::ServiceCell {
                workers: 1,
                rows: 16,
                experts: 1,
                seconds: 0.016,
            },
            crate::experts::plan::ServiceCell {
                workers: 1,
                rows: 16,
                experts: 2,
                seconds: 0.032,
            },
        ],
    )?;
    let plan_inputs = crate::experts::plan::PlanInputs {
        geometry: peer_geom,
        layout: peer_layout,
        device_free_bytes: peer_cand.candidate.reserves.persistent_bytes(peer_slot)?
            + u64::from(peer_cand.borrowed_slots) * peer_slot
            + 12 * peer_slot,
        host_available_bytes: peer_cand.candidate.reserves.host_bytes(peer_slot)? + 64 * peer_slot,
        h2d_bytes_per_second: (peer_slot as f64) * 1000.0,
        d2h_bytes_per_second: (peer_slot as f64) * 1000.0,
        copy_engines: 2,
        disk_readers: 1,
        host_registration_bytes: 64 * peer_slot,
        service: &table,
        reserves: &peer_cand.candidate.reserves,
        span_rows: peer_cand.candidate.span_rows,
        wave_rows: peer_cand.candidate.wave_rows,
    };
    let (_, single_cap, single_adm) =
        ExpertWorkspaceBudget::select(&plan_inputs, 16, std::slice::from_ref(&peer_cand))?;
    let xfer = [(8_192u64, 1e10, 1e10), (65_536u64, 1e10, 1e10)];
    let (_, split_cap, split_adm) = ExpertWorkspaceBudget::select_with_peer(
        &plan_inputs,
        Some(crate::experts::plan::PeerInputs {
            device_free_bytes: 16 * peer_slot,
            device_reserved_bytes: 0,
            decode_transfer: xfer[0],
            prefill_transfers: &xfer,
        }),
        16,
        std::slice::from_ref(&peer_cand),
    )?;
    assert_eq!(single_cap.gpu0_layers, 4);
    assert_eq!(split_cap.gpu0_layers, 2);
    assert_eq!(
        split_adm.budget_bytes_per_token * 2,
        single_adm.budget_bytes_per_token
    );
    Ok(())
}

#[test]
fn device_and_host_reserves_match_capacity_rules() {
    let gib = 1usize << 30;
    assert_eq!(device_reserve(24 * gib), 3 * gib / 2);
    assert_eq!(device_reserve(16 * gib), gib);
    assert_eq!(device_reserve(160_000), 10_000);
    // Below 1 GiB available, host_reserve exceeds available so checked_sub errors.
    assert!(512usize.checked_sub(host_reserve(512)).is_none());
    assert!((gib - 1).checked_sub(host_reserve(gib - 1)).is_none());
    assert_eq!(host_reserve(gib), gib);
    assert_eq!(host_reserve(4 * gib), gib);
    assert_eq!(host_reserve(8 * gib), 2 * gib);
    assert_eq!(host_reserve(12 * gib), 3 * gib);
    assert_eq!(host_reserve(16 * gib), 4 * gib);
    assert_eq!(host_reserve(62 * gib), 4 * gib);
    assert_eq!(pinned_host_overhead(0), 0);
    assert_eq!(pinned_host_overhead(1), 32);
    assert_eq!(pinned_host_overhead(4096), 32);
    assert_eq!(pinned_host_overhead(4097), 64);
    assert_eq!(pinned_host_overhead(40 * gib), 320 << 20);
    // Any payload fitting within `spendable - pinned_host_overhead(spendable)` stays within `spendable`.
    let spendable = 42_351_974_400usize;
    let limit = spendable - pinned_host_overhead(spendable);
    assert!(limit + pinned_host_overhead(limit) <= spendable);
}
