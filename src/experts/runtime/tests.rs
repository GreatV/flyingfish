use super::*;
use crate::experts::catalogue::tests::bf16_manifest;
use crate::experts::plan::{PlanInputs, Reserves, ServiceCell, ServiceTable, capacity};

use crate::test_support::expert_geometry_8 as geometry;

fn three_layers() -> ExpertGeometry {
    ExpertGeometry {
        first_layer: 0,
        layers: 3,
        experts: 8,
        hidden: 8,
        intermediate: 4,
        top_k: 2,
    }
}

fn service() -> ServiceTable {
    ServiceTable::new(
        "test",
        vec![
            ServiceCell {
                workers: 1,
                rows: 1,
                experts: 1,
                seconds: 0.001,
            },
            ServiceCell {
                workers: 1,
                rows: 1,
                experts: 2,
                seconds: 0.002,
            },
        ],
    )
    .unwrap()
}

fn reserves() -> Reserves {
    Reserves {
        device_fixed_bytes: 1_000,
        host_fixed_bytes: 100,
        residual_row_bytes: 16,
        normalized_row_bytes: 16,
        contribution_row_bytes: 32,
        done_row_bytes: 8,
        route_row_bytes: 40,
        prefill_staging_slots: 0,
        disk_ring_slots: 1,
    }
}

fn frequency() -> Vec<Vec<f64>> {
    vec![vec![1.0; 8]; 2]
}

fn pattern(bytes: usize) -> Vec<u8> {
    (0..bytes)
        .map(|i| ((i * 37 + i / 251) % 256) as u8)
        .collect()
}

pub(crate) use crate::test_support::TempDir;

pub(in crate::experts) fn temp_dir(tag: &str) -> Result<TempDir> {
    Ok(TempDir::new(&format!("flyingfish-experts-{tag}"))?)
}

pub(crate) fn staged(geometry: ExpertGeometry) -> Result<(TempDir, ExpertCatalogue)> {
    let dir = temp_dir("ranges")?;
    let manifest = bf16_manifest(geometry, "shard-0.safetensors", "shard-0.safetensors", 0);
    let mut bytes = 0usize;
    for entry in manifest.entries.values() {
        bytes = bytes.max(entry.data_offsets[1] as usize);
    }
    std::fs::write(dir.path().join("shard-0.safetensors"), pattern(bytes))?;
    let catalogue =
        ExpertCatalogue::from_manifest(&manifest, geometry, crate::model_spec::ExpertFormat::Bf16)?;
    Ok((dir, catalogue))
}

fn bf16_layout(geometry: &ExpertGeometry) -> Result<crate::experts::catalogue::ExpertLayout> {
    crate::experts::catalogue::ExpertLayout::new(crate::model_spec::ExpertFormat::Bf16, geometry)
}

fn slots(geometry: ExpertGeometry) -> Result<u32> {
    geometry
        .layers
        .checked_mul(2)
        .context("slot count overflow")
}

fn plan_inputs<'a>(
    geometry: ExpertGeometry,
    device_slots: u64,
    host_slots: u64,
    service: &'a ServiceTable,
    reserves: &'a Reserves,
) -> Result<PlanInputs<'a>> {
    let layout = bf16_layout(&geometry)?;
    let slot = layout.slot_bytes();
    let device_bytes = device_slots
        .checked_mul(slot)
        .context("device extent overflow")?;
    Ok(PlanInputs {
        geometry,
        layout,
        device_free_bytes: reserves.persistent_bytes(slot)? + device_bytes,
        host_available_bytes: reserves.host_bytes(slot)? + host_slots * slot,
        h2d_bytes_per_second: 1e9,
        d2h_bytes_per_second: 1e9,
        copy_engines: 2,
        disk_readers: 1,
        host_registration_bytes: u64::MAX,
        service,
        reserves,
        span_rows: 4,
        wave_rows: 2,
    })
}

fn load_residency(
    geometry: ExpertGeometry,
    capacity: Capacity,
    admission: Admission,
    initial: &[Vec<u32>],
) -> Result<(Residency, LoadReport, Option<Arc<HostBlocks>>, TempDir)> {
    let slot = capacity.slot_bytes();
    let total_blocks = capacity.host_blocks + capacity.spare_blocks;
    let host = if total_blocks > 0 {
        Some(HostBlocks::new(total_blocks, usize::try_from(slot / 2)?)?)
    } else {
        None
    };
    let (dir, catalogue) = staged(geometry)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let (residency, report) = Residency::load(LoadInputs {
        geometry,
        capacity,
        admission,
        max_rows: 8,
        initial,
        host: host.as_ref(),
        catalogue: &catalogue,
        reader: &reader,
    })?;
    Ok((residency, report, host, dir))
}

fn build_full(
    geometry: ExpertGeometry,
    host_blocks: u32,
    cap: u32,
) -> Result<(Residency, LoadReport, Arc<HostBlocks>, TempDir)> {
    let reserves = reserves();
    let service = service();
    let inputs = plan_inputs(
        geometry,
        u64::from(slots(geometry)?),
        u64::from(host_blocks + cap),
        &service,
        &reserves,
    )?;
    let slot = inputs.layout.slot_bytes();
    let capacity = capacity(&inputs, cap)?;
    assert_eq!(capacity.host_blocks, host_blocks);
    let admission = Admission {
        budget_bytes_per_token: slot * u64::from(cap),
    };
    let frequency = frequency_for(geometry.layers as usize);
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    let (residency, report, host, dir) = load_residency(geometry, capacity, admission, &initial)?;
    Ok((residency, report, host.context("host arena missing")?, dir))
}

fn build(host_blocks: u32, cap: u32) -> Result<Residency> {
    let (mut residency, _, _, _) = build_full(geometry(), host_blocks, cap)?;
    residency.begin_request(&frequency())?;
    Ok(residency)
}

fn route(row: u32, choice: u32, expert: u32) -> Route {
    Route {
        row,
        choice,
        expert,
        weight: 1.0,
    }
}

#[test]
fn layers_without_resident_slots_lease_their_routes_and_keep_their_tiers() -> Result<()> {
    let geometry = three_layers();
    let layout = bf16_layout(&geometry)?;
    let slot = layout.slot_bytes();
    let (capacity, admission) =
        crate::experts::plan::staging_capacity(geometry, layout, 1, 4 * slot, 40 * slot, 2)?;
    assert_eq!(capacity.slots_per_layer, vec![2, 0, 0]);
    assert_eq!(capacity.prefill_staging_slots, 2);
    let frequency = frequency_for(3);
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    assert_eq!(initial[1], Vec::<u32>::new());
    let (mut residency, _, _, _) = load_residency(geometry, capacity, admission, &initial)?;
    residency.begin_request(&frequency)?;
    residency.begin_token()?;
    let routes = [route(1, 3, 5), route(0, 0, 3)];
    let tiers: Vec<_> = [3u32, 5]
        .iter()
        .map(|&expert| residency.ledger().tier(1, expert))
        .collect::<Result<_>>()?;
    assert!(tiers.iter().all(|&tier| tier != Tier::Gpu));
    residency.dispatch(1, &routes)?;
    assert!(residency.lease(0, &[3], 2).is_err());
    assert!(residency.lease(1, &[3, 99], 4).is_err());
    assert_eq!(residency.generation(1, 3)?, 0);
    let leased = residency.lease(1, &[5, 3, 5], 2)?;
    assert_eq!(leased.iter().map(|l| l.expert).collect::<Vec<_>>(), [3, 5]);
    assert!(residency.generation(1, 3)? > 0);
    assert!(leased[0].generation < leased[1].generation);
    for (lease, &tier) in leased.iter().zip(&tiers) {
        assert_eq!(lease.source_block.is_some(), tier == Tier::Host);
        assert_eq!(residency.ledger().tier(1, lease.expert)?, tier);
        assert_eq!(residency.generation(1, lease.expert)?, lease.generation);
    }
    residency.dispatch(2, &[route(0, 0, 1), route(0, 1, 2), route(1, 2, 4)])?;
    assert!(residency.lease(2, &[1, 2, 4], 2).is_err());
    residency.capacity.prefill_staging_slots = 0;
    residency.capacity.device_expert_bytes -= 2 * slot;
    assert!(residency.lease(1, &[3, 5], 0).is_err());
    assert!(residency.lease(1, &[3, 5], 1).is_err());
    let borrowed = residency.lease(1, &[5, 3, 5], 2)?;
    assert_eq!(
        borrowed.iter().map(|v| v.expert).collect::<Vec<_>>(),
        [3, 5]
    );
    assert_eq!(residency.capacity.prefill_staging_slots, 0);
    for (lease, &tier) in borrowed.iter().zip(&tiers) {
        assert_eq!(lease.source_block.is_some(), tier == Tier::Host);
        assert_eq!(residency.ledger().tier(1, lease.expert)?, tier);
    }
    assert!(residency.finish_token()?.is_empty());

    // Pool-only plan with full host backing loads every layer on host with zero spares.
    let (pool_cap, pool_admit) = crate::experts::plan::staging_capacity(
        geometry,
        bf16_layout(&geometry)?,
        1,
        2 * slot,
        40 * slot,
        2,
    )?;
    assert_eq!(pool_cap.slots_per_layer, vec![0, 0, 0]);
    assert_eq!(
        (
            pool_cap.prefill_staging_slots,
            pool_cap.host_blocks,
            pool_cap.spare_blocks,
        ),
        (2, 24, 0)
    );
    let pool_initial = initial_residency(&frequency, &pool_cap.slots_per_layer, &geometry)?;
    let (pool_residency, _, _, _) = load_residency(geometry, pool_cap, pool_admit, &pool_initial)?;
    assert_eq!(pool_residency.ledger().tier(0, 0)?, Tier::Host);
    Ok(())
}

#[test]
fn synchronous_host_swap_recycles_source_after_copy() -> Result<()> {
    let mut state = build(4, 1)?;
    // Resident resolve is empty even under non-sequential choices.
    state.begin_token()?;
    state.dispatch(0, &[route(1, 3, 1), route(0, 0, 0)])?;
    assert!(state.resolve(0, &[0, 1])?.is_empty());
    state.finish_token()?;

    // finish_token drains stamped released blocks and clears evicted victim generations.
    state.begin_token()?;
    set_scores(&mut state, 1, [0.0, 1.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    state.dispatch(0, &[route(0, 0, 2)])?;
    let resolved = state.resolve(0, &[2])?;
    assert_eq!(resolved.len(), 1);
    assert_eq!(state.generation(0, resolved[0].victim)?, 0);
    assert_eq!(state.free_host_blocks(), 0);
    state.record_copy(&[resolved[0].slot], 11)?;
    state.dispatch(1, &[route(0, 0, 0), route(0, 1, 2)])?;
    let published = state.finish_token()?.to_vec();
    assert_eq!(published.len(), 1);
    assert_eq!((published[0].layer, published[0].expert), (1, 2));
    assert_eq!(state.generation(1, published[0].victim)?, 0);
    assert!(state.ledger().check().is_ok());
    state.record_copy(&[published[0].slot], 12)?;

    for iteration in 0..8u64 {
        let expert = (0..8)
            .find(|&id| state.ledger().tier(0, id).is_ok_and(|t| t == Tier::Host))
            .context("host expert missing")?;
        state.begin_token()?;
        state.dispatch(0, &[route(0, 0, expert)])?;
        let moves = state.resolve(0, &[expert])?;
        assert_eq!(moves.len(), 1);
        assert_eq!(state.released.len(), 1);
        assert!(state.validate_released().is_err());
        state.record_copy(&[moves[0].slot], 13 + iteration)?;
        state.finish_token()?;
    }

    // Atomic rollback on free-block shortage and on victim shortage.
    let hosts: Vec<u32> = (0..8)
        .filter(|&id| state.ledger().tier(0, id).is_ok_and(|t| t == Tier::Host))
        .collect();
    state.begin_token()?;
    state.dispatch(0, &[route(0, 0, hosts[0]), route(0, 1, hosts[1])])?;
    assert!(state.resolve(0, &[hosts[0], hosts[1]]).is_err());
    assert_eq!(state.ledger().tier(0, hosts[0])?, Tier::Host);
    assert_eq!(state.ledger().tier(0, hosts[1])?, Tier::Host);
    assert_eq!(state.free_host_blocks(), 1);
    assert!(state.released.is_empty());
    assert!(state.validate_released().is_ok());
    let _ = state.finish_token()?;

    let mut victim_short = build(6, 2)?;
    victim_short.begin_token()?;
    victim_short.dispatch(0, &[route(0, 0, 0), route(0, 1, 2)])?;
    assert!(victim_short.resolve(0, &[2, 3]).is_err());
    assert_eq!(victim_short.ledger().tier(0, 2)?, Tier::Host);
    assert_eq!(victim_short.free_host_blocks(), 2);
    assert!(victim_short.released.is_empty());
    let _ = victim_short.finish_token()?;
    Ok(())
}

fn set_scores(residency: &mut Residency, layer: usize, scores: [f64; 8]) {
    residency.scores[layer] = scores.to_vec();
}

fn host_swap(
    residency: &mut Residency,
    layer: usize,
    active: u32,
    candidate: u32,
    victim: u32,
    event: u64,
) -> Result<Published> {
    let mut scores = [0.0; 8];
    scores[active as usize] = 5.0;
    scores[candidate as usize] = 30.0;
    scores[victim as usize] = 1.0;
    set_scores(residency, layer, scores);
    residency.begin_token()?;
    residency.dispatch(layer as u32, &[route(0, 0, active), route(0, 1, candidate)])?;
    let published = residency.finish_token()?.to_vec();
    let entry = published[0];
    assert!(entry.from_host);
    assert_eq!((entry.expert, entry.victim), (candidate, victim));
    residency.record_copy(&[entry.slot], event)?;
    Ok(entry)
}

#[test]
fn load_fills_the_host_tier_interleaved_from_the_native_ranges() -> Result<()> {
    let (residency, report, host, _dir) = build_full(geometry(), 3, 2)?;
    let slot = bf16_layout(&geometry())?.slot_bytes();
    assert_eq!(report.host_bytes, 3 * slot);
    assert!(report.seconds.is_finite() && report.seconds >= 0.0);
    for layer in 0..2u32 {
        for expert in 0..2u32 {
            assert_eq!(residency.ledger().tier(layer, expert)?, Tier::Gpu);
        }
    }
    let bytes = pattern(3_072);
    for (layer, expert, block) in [(0u32, 2u32, 0u32), (1, 2, 1), (0, 3, 2)] {
        assert_eq!(residency.ledger().tier(layer, expert)?, Tier::Host);
        assert_eq!(residency.host_block(layer, expert)?, block);
        let lease = host.lease(&[block])?;
        let values = lease.read(block)?;
        let base = layer as usize * 1_536;
        let gate = base + expert as usize * 128;
        let down = base + 1_024 + expert as usize * 64;
        for (index, value) in values.iter().enumerate() {
            let byte = if index < 64 {
                gate + index * 2
            } else {
                down + (index - 64) * 2
            };
            assert_eq!(
                value.to_bits(),
                u16::from_le_bytes([bytes[byte], bytes[byte + 1]]),
                "layer {layer} expert {expert} element {index}"
            );
        }
        drop(lease);
    }
    assert_eq!(residency.ledger().tier(1, 3)?, Tier::Disk);
    assert_eq!(residency.free_host_blocks(), 2, "the cap reserve is free");
    assert!(residency.ledger().check().is_ok());
    Ok(())
}

#[test]
fn request_boundary_swaps_only_the_gpu_set() -> Result<()> {
    let mut residency = build(3, 2)?;
    residency.end_request()?;
    assert!(residency.begin_request(&frequency())?.is_empty());
    residency.end_request()?;
    let mut hot = frequency();
    hot[0][2] = 5.0;
    let moves = residency.begin_request(&hot)?.to_vec();
    assert_eq!(moves.len(), 1);
    let movement = moves[0];
    assert_eq!((movement.layer, movement.expert), (0, 2));
    assert_eq!(movement.victim, Some(1));
    assert_eq!(movement.source, MoveSource::Host(0));
    assert_eq!(movement.dest_block, Some(3));
    assert_eq!(movement.dest_wait, None);
    assert_eq!(movement.chain_slot, None);
    assert_eq!(residency.ledger().tier(0, 2)?, Tier::Gpu);
    assert_eq!(residency.ledger().tier(0, 1)?, Tier::Host);
    assert_eq!(residency.host_block(0, 1)?, 3);
    assert_eq!(residency.host_block(0, 2)?, NO_BLOCK);
    residency.record_copy(&[movement.slot], 50)?;
    residency.begin_token()?;
    assert_eq!(residency.free_host_blocks(), 2);
    residency.finish_token()?.to_vec();
    residency.end_request()?;
    let moves = residency.begin_request(&frequency())?.to_vec();
    assert_eq!(moves.len(), 1);
    let movement = moves[0];
    assert_eq!((movement.layer, movement.expert), (0, 1));
    assert_eq!(movement.victim, Some(2));
    assert_eq!(movement.source, MoveSource::Host(3));
    assert_eq!(
        movement.dest_block,
        Some(4),
        "the oldest free block is reused"
    );
    assert_eq!(movement.dest_wait, None);
    assert_eq!(residency.ledger().tier(0, 1)?, Tier::Gpu);
    assert_eq!(residency.host_block(0, 2)?, 4);
    assert_eq!(
        residency.free_blocks.front().map(|block| block.wait),
        Some(Some(50))
    );
    assert!(residency.generation(0, 1)? > residency.generation(0, 0)?);
    Ok(())
}

#[test]
fn request_boundary_chains_host_swaps_through_vacated_blocks() -> Result<()> {
    let (mut residency, _, _, _) = build_full(three_layers(), 4, 1)?;
    let mut hot = vec![vec![1.0; 8]; 3];
    for layer in &mut hot {
        layer[2] = 5.0;
        layer[3] = 4.0;
    }
    residency.begin_request(&frequency_for(3))?;
    residency.end_request()?;
    let moves = residency.begin_request(&hot)?.to_vec();
    assert_eq!(moves.len(), 6);
    assert_eq!(
        residency.free_host_blocks(),
        0,
        "one block serves the whole chain"
    );
    let mut chained = 0;
    for movement in &moves {
        if let MoveSource::Host(_) = movement.source {
            chained += 1;
        }
    }
    assert_eq!(chained, 4);
    assert_eq!(moves[0].dest_block, Some(4));
    assert_eq!(moves[0].chain_slot, None);
    assert_eq!(moves[1].dest_block, Some(0));
    assert_eq!(moves[1].chain_slot, Some(moves[0].slot));
    assert_eq!(moves[2].dest_block, Some(3));
    assert_eq!(moves[2].chain_slot, Some(moves[1].slot));
    assert_eq!(moves[4].dest_block, Some(1));
    assert_eq!(moves[4].chain_slot, Some(moves[2].slot));
    for movement in &moves {
        residency.record_copy(&[movement.slot], 60 + u64::from(movement.slot))?;
    }
    residency.begin_token()?;
    assert_eq!(residency.free_host_blocks(), 1);
    assert!(residency.ledger().check().is_ok());
    Ok(())
}

fn frequency_for(layers: usize) -> Vec<Vec<f64>> {
    vec![vec![1.0; 8]; layers]
}

#[test]
fn mixed_admissions_keep_the_pool_at_the_cap_reserve() -> Result<()> {
    let mut residency = build(6, 2)?;
    let reserve = 2;
    let _ = host_swap(&mut residency, 0, 0, 2, 1, 100)?;
    residency.begin_token()?;
    assert_eq!(residency.free_host_blocks(), reserve);
    residency.finish_token()?.to_vec();
    residency.begin_token()?;
    set_scores(
        &mut residency,
        0,
        [1.0, 0.0, 2.0, 20.0, 0.0, 0.0, 30.0, 0.0],
    );
    residency.dispatch(0, &[route(0, 0, 6), route(0, 1, 3)])?;
    let published = residency.finish_token()?.to_vec();
    assert_eq!(published.len(), 2, "mixed token");
    assert_eq!((published[0].expert, published[0].from_host), (6, false));
    assert!(
        published[0].dest_block.is_none(),
        "the reserve blocks the disk write-back"
    );
    assert_eq!((published[1].expert, published[1].from_host), (3, true));
    assert!(published[1].dest_block.is_some());
    for (i, admitted) in published.iter().enumerate() {
        residency.record_copy(&[admitted.slot], 101 + i as u64)?;
    }
    residency.begin_token()?;
    assert_eq!(residency.free_host_blocks(), reserve);
    residency.finish_token()?.to_vec();
    assert!(residency.ledger().check().is_ok());
    Ok(())
}

#[test]
fn dispatch_partitions_every_choice_exactly_once() -> Result<()> {
    let mut residency = build(3, 2)?;
    let blocks = [residency.host_block(0, 2)?, residency.host_block(0, 3)?];
    residency.begin_token()?;
    let routes = vec![
        route(0, 0, 3),
        route(0, 1, 1),
        route(1, 2, 6),
        route(1, 3, 7),
        route(2, 4, 3),
        route(2, 5, 2),
    ];
    {
        let (dispatch, physical) = residency.dispatch_with_host_blocks(0, &routes)?;
        assert_eq!(dispatch.active, vec![0, 1, 0, 0, 0, 0]);
        assert_eq!(dispatch.generation, vec![0, 2, 0, 0, 0, 0]);
        assert_eq!(dispatch.miss_rows, vec![0, 1, 2]);
        assert_eq!(dispatch.host_experts, vec![2, 3]);
        assert_eq!(
            dispatch
                .host_experts
                .iter()
                .map(|&id| physical[id as usize])
                .collect::<Vec<_>>(),
            blocks
        );
        assert_eq!(
            dispatch
                .host
                .iter()
                .map(|hit| (hit.row, hit.choice, hit.expert))
                .collect::<Vec<_>>(),
            [(0, 0, 1), (2, 4, 1), (2, 5, 0)]
        );
        assert_eq!(dispatch.disk.len(), 2);
        assert_eq!(
            (
                dispatch.disk[0].row,
                dispatch.disk[0].choice,
                dispatch.disk[0].expert,
            ),
            (1, 2, 6)
        );
        assert_eq!(
            (
                dispatch.disk[1].row,
                dispatch.disk[1].choice,
                dispatch.disk[1].expert,
            ),
            (1, 3, 7)
        );
    }
    assert!(residency.dispatch(0, &[route(0, 0, 0)]).is_err());
    let published = residency.finish_token()?.to_vec();
    for entry in &published {
        residency.record_copy(&[entry.slot], 80)?;
    }
    residency.begin_token()?;
    assert!(residency.dispatch(0, &[route(0, 2, 0)]).is_err());
    assert!(residency.dispatch(0, &[route(8, 16, 0)]).is_err());
    assert!(residency.dispatch(0, &[route(0, 0, 9)]).is_err());
    let mut rejected = routes;
    rejected.push(route(0, 0, 2));
    assert!(residency.dispatch(0, &rejected).is_err());
    Ok(())
}

#[test]
fn finish_token_admits_under_the_cap_and_bumps_generations() -> Result<()> {
    let mut residency = build(3, 2)?;
    residency.begin_token()?;
    set_scores(&mut residency, 0, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]);
    set_scores(&mut residency, 1, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0, 0.0]);
    residency.dispatch(0, &[route(0, 0, 0), route(0, 1, 7)])?;
    residency.dispatch(1, &[route(0, 0, 1), route(0, 1, 6)])?;
    let published = residency.finish_token()?.to_vec();
    assert_eq!(published.len(), 2, "hard cap is 2 experts per token");
    assert_eq!(published[0].layer, 0);
    assert_eq!(published[1].layer, 1);
    for entry in &published {
        assert_eq!(
            residency.generation(entry.layer, entry.expert)?,
            entry.generation
        );
        assert_eq!(
            residency.ledger().tier(entry.layer, entry.expert)?,
            Tier::Gpu
        );
        assert_eq!(
            residency.ledger().slot(entry.layer, entry.expert)?,
            entry.slot
        );
        assert!(!entry.from_host);
        assert!(entry.source_block.is_none());
        assert!(
            entry.dest_block.is_none(),
            "the cap reserve blocks the write-back"
        );
    }
    residency.begin_token()?;
    let expert = published[0].expert;
    let hit = {
        let dispatch = residency.dispatch(0, &[route(0, 0, expert)])?;
        (dispatch.active.clone(), dispatch.generation.clone())
    };
    assert_eq!(hit, (vec![1], vec![published[0].generation]));
    Ok(())
}

#[test]
fn per_layer_candidates_take_disjoint_victims_under_the_cap() -> Result<()> {
    let mut residency = build(3, 2)?;
    residency.begin_token()?;
    residency.dispatch(0, &[route(0, 0, 2), route(0, 1, 3)])?;
    let published = residency.finish_token()?.to_vec();
    assert_eq!(published.len(), 2);
    assert_eq!(published[0].expert, 2);
    assert_eq!(published[0].victim, 0);
    assert_eq!(published[1].expert, 3);
    assert_eq!(published[1].victim, 1);
    assert!(published[0].from_host && published[1].from_host);
    assert_eq!(residency.host_block(0, 0)?, 3);
    assert_eq!(residency.host_block(0, 1)?, 4);
    assert_eq!(residency.free_host_blocks(), 0);
    assert!(residency.ledger().check().is_ok());

    let mut capped = build(3, 1)?;
    capped.begin_token()?;
    capped.dispatch(0, &[route(0, 0, 2), route(0, 1, 3)])?;
    let published = capped.finish_token()?.to_vec();
    assert_eq!(published.len(), 1);
    assert_eq!((published[0].expert, published[0].victim), (2, 0));
    assert_eq!(capped.ledger().tier(0, 3)?, Tier::Host);
    Ok(())
}

#[test]
fn theta_and_delta_reject_a_candidate() -> Result<()> {
    let mut residency = build(3, 2)?;
    residency.begin_token()?;
    set_scores(&mut residency, 0, [0.0; 8]);
    residency.dispatch(0, &[route(0, 0, 2)])?;
    assert!(
        residency
            .finish_token()?
            .iter()
            .all(|entry| entry.layer != 0),
        "candidate 1.0 is below theta against a zero victim"
    );
    residency.begin_token()?;
    set_scores(&mut residency, 0, [5.0, 6.05, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    residency.dispatch(0, &[route(0, 0, 0), route(0, 1, 2)])?;
    let published = residency.finish_token()?.to_vec();
    assert!(
        published.iter().all(|entry| entry.layer != 0),
        "candidate 5.9 is below the non-active victim 5.93"
    );
    Ok(())
}

#[test]
fn a_host_candidate_swaps_through_the_pool() -> Result<()> {
    let mut residency = build(3, 2)?;
    let source = residency.host_block(0, 2)?;
    let spare = *residency.free_blocks.iter().next().expect("free block");
    residency.begin_token()?;
    set_scores(&mut residency, 0, [5.0, 7.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    residency.dispatch(0, &[route(0, 0, 0), route(0, 1, 2)])?;
    let published = residency.finish_token()?.to_vec();
    let entry = published
        .iter()
        .find(|entry| entry.layer == 0)
        .expect("layer 0 host admission");
    assert!(entry.from_host);
    assert_eq!((entry.expert, entry.victim), (2, 1));
    assert_eq!(entry.source_block, Some(source));
    assert_eq!(entry.dest_block, Some(spare.id));
    assert_eq!(entry.dest_wait, spare.wait);
    assert_eq!(residency.ledger().tier(0, 0)?, Tier::Gpu);
    assert_eq!(residency.ledger().tier(0, 1)?, Tier::Host);
    assert_eq!(residency.host_block(0, 1)?, spare.id);
    assert_eq!(residency.host_block(0, 2)?, NO_BLOCK);
    assert_eq!(residency.free_host_blocks(), 1);
    residency.record_copy(&[entry.slot], 70)?;
    // A subsequent copy on the same slot must not overwrite the released block's original wait event.
    residency.record_copy(&[entry.slot], 71)?;
    residency.begin_token()?;
    assert_eq!(residency.free_host_blocks(), 2);
    let free = residency
        .free_blocks
        .iter()
        .find(|free| free.id == source)
        .context("admitted source block did not return to the free pool")?;
    assert_eq!(free.wait, Some(70));
    assert!(residency.ledger().check().is_ok());
    Ok(())
}

#[test]
fn request_validation_leaves_the_pool_unchanged() -> Result<()> {
    let mut residency = build(3, 2)?;
    assert!(residency.borrow(2).is_err());
    assert!(residency.refill().is_err());
    assert_eq!(residency.free_host_blocks(), 2);
    residency.begin_token()?;
    assert!(residency.end_request().is_err());
    residency.finish_token()?.to_vec();
    residency.end_request()?;
    residency.begin_request(&frequency())?;
    let entry = host_swap(&mut residency, 0, 0, 2, 1, 91)?;
    residency.end_request()?;
    let borrow = residency.borrow(2)?;
    assert_eq!(borrow.positions.len(), 2);
    assert!(borrow.positions.contains(&entry.slot));
    let free_before = residency.free_host_blocks();
    assert!(residency.begin_request(&frequency()).is_err());
    assert_eq!(
        residency.free_host_blocks(),
        free_before,
        "a failed boundary drained the pool"
    );
    residency.reclaim(entry.slot)?;
    assert_eq!(residency.refill()?.len(), 2);
    let moves = residency.begin_request(&frequency())?.to_vec();
    assert_eq!(moves.len(), 2, "the evicted rank-1 experts are installed");
    assert_eq!(residency.free_host_blocks(), 2);
    Ok(())
}

fn cohort_fixture_geometry() -> ExpertGeometry {
    ExpertGeometry {
        layers: 40,
        experts: 48,
        top_k: 8,
        ..geometry()
    }
}

#[test]
fn disk_backed_cohort_reserves_every_writable_host_slot() -> Result<()> {
    let geometry = cohort_fixture_geometry();
    let (dir, catalogue) = staged(geometry)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 2)?;
    let size = catalogue.slot_bytes();
    for (device, ram, resident, backing, writable, width) in [
        (40, 80, 0, 34, 40, 40),
        (41, 80, 40, 73, 1, 1),
        (40, 7, 0, 0, 1, 1),
        (40, 1926, 0, 1920, 0, 40),
    ] {
        let (plan, admission) = crate::experts::plan::cohort_capacity(
            geometry,
            catalogue.layout().clone(),
            5,
            device * size,
            ram * size,
            2,
            48,
        )?;
        assert_eq!(
            (
                plan.slots_total(),
                plan.host_blocks,
                plan.spare_blocks,
                plan.prefill_staging_slots
            ),
            (resident, backing, writable, width)
        );
        assert_eq!(admission.hard_cap(size)?, writable);
        assert_eq!(
            u64::from(resident + backing) * size + plan.disk_bytes,
            1920 * size
        );
        assert!(u64::from(6 + backing + writable) <= ram);
        let arena = HostBlocks::new(backing + writable, usize::try_from(size / 2)?)?;
        let initial: Vec<Vec<u32>> = plan
            .slots_per_layer
            .iter()
            .map(|&n| (0..n).collect())
            .collect();
        let (policy, loaded) = Residency::load(LoadInputs {
            geometry,
            capacity: plan,
            admission,
            max_rows: 5,
            initial: &initial,
            host: Some(&arena),
            catalogue: &catalogue,
            reader: &reader,
        })?;
        assert_eq!(loaded.host_bytes, u64::from(backing) * size);
        if writable > 0 {
            let id = backing + width - 1;
            let mut last = arena.claim(id)?;
            let slot = reader.read_expert(0, 47, &catalogue, size)?;
            reader.values(slot)?.copy_logical(last.slice()?)?;
            assert!(arena.claim(id).is_err());
            assert_eq!(policy.ledger().tier(0, 47)?, Tier::Disk);
        } else {
            assert_eq!(policy.ledger().tier(0, 47)?, Tier::Host);
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn zero_resident_cohort_uploads_the_last_disk_slot_gpu() -> Result<()> {
    use crate::backend::gpu::Device;
    use crate::backend::gpu::copy;
    use crate::backend::gpu::weights::CohortStorage;
    let geometry = cohort_fixture_geometry();
    let (dir, catalogue) = staged(geometry)?;
    let size = catalogue.slot_bytes();
    let (plan, admission) = crate::experts::plan::cohort_capacity(
        geometry,
        catalogue.layout().clone(),
        5,
        40 * size,
        80 * size,
        2,
        48,
    )?;
    let device = Device::new(0)?;
    let mut store = CohortStorage::load(&device, dir.path(), catalogue, &plan, admission)?;
    let wave: Vec<u32> = (0..40).collect();
    let mut admitted_count = 0usize;
    let step = store.resolve_step_overlapped(&device.stream, 0, &wave, |experts, ready| {
        if let Some(ready) = ready {
            admitted_count = experts.len();
            device.stream.wait(ready)?;
        }
        Ok(())
    })?;
    assert_eq!(admitted_count, 0);
    assert_eq!(step.bypassed.len(), 40);
    let stage_bytes = store.stage_bypass(&device.stream, 0, &step.bypassed)?;
    device.stream.wait(store.upload_ready())?;
    assert_eq!(
        [
            step.bytes[0] + stage_bytes[0],
            step.bytes[1] + stage_bytes[1],
        ],
        [size, 39 * size]
    );
    let archive = std::fs::read(dir.path().join("shard-0.safetensors"))?;
    let mut observed = vec![0u8; size as usize];
    for (slot, transfer) in step.bypassed.iter().enumerate() {
        let (address, _) = store.staged(slot as u32)?;
        unsafe { copy::dtoh_async(&mut observed, address, &device.stream)? };
        device.stream.synchronize()?;
        let e = transfer.expert as usize;
        assert_eq!(&observed[..128], &archive[e * 128..(e + 1) * 128]);
        assert_eq!(
            &observed[128..],
            &archive[48 * 128 + e * 64..48 * 128 + (e + 1) * 64]
        );
    }
    println!("PASS zero_resident_cohort host=1 disk=39 final_slot=39 byte_mismatches=0");
    Ok(())
}

#[test]
fn zero_cap_all_resident_loads_without_a_host_tier() -> Result<()> {
    let geometry = geometry();
    let reserves = reserves();
    let service = service();
    let routed = u64::from(geometry.layers)
        .checked_mul(u64::from(geometry.experts))
        .context("routed count overflow")?;
    let inputs = plan_inputs(geometry, routed, 0, &service, &reserves)?;
    let capacity = capacity(&inputs, 0)?;
    assert_eq!(capacity.slots_per_layer, vec![8, 8]);
    assert_eq!(capacity.host_blocks, 0);
    assert_eq!(capacity.spare_blocks, 0, "no host tier, no reserve");
    let admission = Admission {
        budget_bytes_per_token: 0,
    };
    let frequency = frequency();
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    let (mut residency, _, _, _) = load_residency(geometry, capacity, admission, &initial)?;
    for layer in 0..2u32 {
        for expert in 0..8u32 {
            assert_eq!(residency.ledger().tier(layer, expert)?, Tier::Gpu);
        }
    }
    assert_eq!(residency.free_host_blocks(), 0);
    assert!(residency.begin_request(&frequency)?.is_empty());
    Ok(())
}

#[test]
fn host_surplus_above_full_coverage_absorbs_borrow_victims() -> Result<()> {
    let geometry = geometry();
    let reserves = reserves();
    let service = service();
    let cap = 1u32;
    let spare = cap;
    let host_blocks = 14u32;
    let inputs = plan_inputs(
        geometry,
        u64::from(slots(geometry)?),
        u64::from(host_blocks + spare),
        &service,
        &reserves,
    )?;
    let slot = inputs.layout.slot_bytes();
    let capacity = capacity(&inputs, cap)?;
    assert_eq!(
        capacity.host_blocks, host_blocks,
        "the planner sizes the non-GPU experts plus the borrow headroom"
    );
    let admission = Admission {
        budget_bytes_per_token: slot * u64::from(cap),
    };
    let frequency = frequency();
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    let (mut residency, report, _, _) = load_residency(geometry, capacity, admission, &initial)?;
    assert_eq!(
        report.host_bytes,
        12 * slot,
        "only the non-GPU experts are loaded"
    );
    assert_eq!(residency.free_host_blocks(), host_blocks - 12 + spare);
    residency.begin_request(&frequency)?;
    let admitted = host_swap(&mut residency, 0, 0, 2, 1, 90)?;
    let source = admitted.source_block.context("host source missing")?;
    residency.end_request()?;
    let free_before = residency.free_host_blocks();
    assert_eq!(free_before, host_blocks - 12 + spare - 1);
    assert_eq!(residency.released.len(), 1);
    assert_eq!(residency.released[0].block, source);
    assert_eq!(residency.released[0].event, Some(90));
    assert!(residency.borrow(u32::MAX).is_err());
    assert_eq!(residency.free_host_blocks(), free_before);
    assert_eq!(residency.released.len(), 1);
    assert_eq!(residency.ledger().disk_bytes()?, 0);
    let borrow = residency.borrow(2)?;
    assert_eq!((borrow.to_host, borrow.to_disk), (2, 0));
    assert!(borrow.host_waits.iter().all(Option::is_none));
    assert_eq!(
        residency.free_blocks.back().map(|block| block.wait),
        Some(Some(90))
    );
    assert!(residency.released.is_empty());
    assert_eq!(borrow.d2h_bytes, 2 * slot);
    assert_eq!(borrow.disk_bytes, 0);
    assert_eq!(residency.free_host_blocks(), spare);
    assert_eq!(residency.ledger().unique_bytes()?, 16 * slot);
    assert_eq!(residency.ledger().disk_bytes()?, 0);
    let returned = residency.refill()?;
    assert_eq!(returned.len(), 2);
    Ok(())
}

#[test]
fn reserve_floor_covers_zero_cap_host_swaps() -> Result<()> {
    let geometry = geometry();
    let reserves = reserves();
    let service = service();
    let inputs = plan_inputs(geometry, 4, 3, &service, &reserves)?;
    let capacity = capacity(&inputs, 0)?;
    assert_eq!(capacity.spare_blocks, 1, "the reserve floor");
    assert_eq!(capacity.host_blocks, 2);
    let admission = Admission {
        budget_bytes_per_token: 0,
    };
    let initial = initial_residency(&frequency(), &capacity.slots_per_layer, &geometry)?;
    let (mut residency, _, _, _) = load_residency(geometry, capacity, admission, &initial)?;
    assert_eq!(residency.free_host_blocks(), 1);
    residency.begin_request(&frequency())?;
    residency.end_request()?;
    let mut hot = frequency();
    hot[0][2] = 5.0;
    let moves = residency.begin_request(&hot)?.to_vec();
    assert_eq!(moves.len(), 1);
    assert_eq!(moves[0].expert, 2);
    assert_eq!(moves[0].dest_block, Some(2));
    assert_eq!(residency.free_host_blocks(), 0);
    Ok(())
}

#[test]
fn slot_events_are_bounded_and_reclaim_both_events() -> Result<()> {
    let mut residency = build(3, 2)?;
    let slot0 = residency.ledger().slot(0, 0)?;
    let slot1 = residency.ledger().slot(0, 1)?;
    residency.record_copy(&[slot0, slot1], 7)?;
    for event in 8..40u64 {
        residency.record_readers(&[slot0, slot1], event)?;
    }
    assert_eq!(residency.reclaim(slot0)?, [Some(7), Some(39)]);
    assert_eq!(residency.first_read(slot0)?, None);
    assert!(residency.record_readers(&[slot0], 41).is_err());
    assert_eq!(
        residency.reclaim(slot1)?,
        [Some(7), Some(39)],
        "a rejected batch leaves its valid slots unchanged"
    );
    residency.record_copy(&[slot0, slot1], 11)?;
    residency.record_readers(&[slot0, slot1], 12)?;
    assert_eq!(residency.reclaim(slot1)?, [Some(11), Some(12)]);
    Ok(())
}

#[test]
fn borrow_returns_positions_and_respects_the_cap_reserve() -> Result<()> {
    let mut residency = build(3, 2)?;
    residency.end_request()?;
    assert_eq!(residency.free_host_blocks(), 2);
    let borrow = residency.borrow(2)?;
    assert_eq!(borrow.positions, vec![3, 2]);
    assert_eq!(borrow.experts, vec![(1, 1), (0, 1)]);
    assert_eq!((borrow.to_host, borrow.to_disk), (0, 2));
    assert!(borrow.host_waits.iter().all(Option::is_none));
    assert_eq!(residency.free_host_blocks(), 2);
    assert_eq!(residency.refill()?, vec![2, 3]);
    assert!(residency.ledger().check().is_ok());
    let (mut backed, _, host, _directory) = build_full(geometry(), 16, 2)?;
    let blocks = backed.host_block.clone();
    let bytes = backed.ledger().unique_bytes()?;
    let frequency = frequency();
    assert!(backed.begin_request(&frequency)?.is_empty());
    for token in 0..2 {
        backed.begin_token()?;
        for layer in 0..2 {
            set_scores(&mut backed, layer, [0.0; 8]);
            backed.dispatch(layer as u32, &[route(0, 0, 6 + token % 2)])?;
            backed.scores[layer][(6 + token % 2) as usize] = 30.0;
        }
        let moves = backed.finish_token()?.to_vec();
        assert!(moves.iter().all(|m| m.dest_block.is_none()));
        for movement in &moves {
            backed.record_copy(&[movement.slot], u64::from(token) + 1)?;
        }
        assert_eq!(backed.host_block, blocks);
        assert_eq!(backed.ledger().unique_bytes()?, bytes);
        assert_eq!(backed.ledger().disk_bytes()?, 0);
        assert_eq!(backed.free_host_blocks(), 0);
    }
    backed.end_request()?;
    let borrow = backed.borrow(2)?;
    assert_eq!((borrow.to_host, borrow.to_disk), (2, 0));
    assert_eq!(borrow.d2h_bytes, 0);
    assert!(borrow.write_back.iter().all(|&copy| !copy));
    assert_eq!(backed.host_block, blocks);
    backed.refill()?;
    let moves = backed.begin_request(&frequency)?.to_vec();
    assert!(moves.iter().all(|m| m.dest_block.is_none()));
    assert_eq!(backed.host_block, blocks);
    assert_eq!(backed.ledger().unique_bytes()?, bytes);
    let lease = host.lease(&(0..16).collect::<Vec<_>>())?;
    assert!(host.claim(0).is_err());
    assert_eq!(lease.read(0)?.len(), host.block_elements());

    let peer_geom = geometry();
    let peer_layout = bf16_layout(&peer_geom)?;
    let peer_slot = peer_layout.slot_bytes();
    let peer_cap = Capacity {
        layout: peer_layout,
        span_rows: 4,
        wave_rows: 2,
        device_expert_bytes: 3 * peer_slot,
        peer_expert_bytes: 8 * peer_slot,
        gpu0_layers: 1,
        host_expert_bytes: 8 * peer_slot,
        slots_per_layer: vec![3, 8],
        host_blocks: 8,
        spare_blocks: 0,
        disk_bytes: 0,
        worker_count: 2,
        disk_workers: 0,
        prefill_staging_slots: 1,
        pinned: true,
    };
    let peer_initial = vec![vec![0, 1, 2], (0..8).collect()];
    let (mut peer_backed, _, _, _) = load_residency(
        peer_geom,
        peer_cap,
        Admission {
            budget_bytes_per_token: peer_slot * 2,
        },
        &peer_initial,
    )?;
    assert!(peer_backed.ledger().has_full_host_backing());
    assert!(peer_backed.host_block[0].iter().all(|&b| b != NO_BLOCK));
    assert!(peer_backed.host_block[1].iter().all(|&b| b == NO_BLOCK));
    assert_eq!(peer_backed.ledger().disk_bytes()?, 0);
    let peer_blocks = peer_backed.host_block.clone();
    assert!(peer_backed.begin_request(&frequency)?.is_empty());
    peer_backed.begin_token()?;
    set_scores(&mut peer_backed, 0, [0.0; 8]);
    set_scores(&mut peer_backed, 1, [0.0; 8]);
    peer_backed.dispatch(0, &[route(0, 0, 7)])?;
    peer_backed.dispatch(1, &[route(0, 0, 7)])?;
    peer_backed.scores[0][7] = 30.0;
    let peer_moves = peer_backed.finish_token()?.to_vec();
    assert_eq!(peer_moves.len(), 1);
    assert!(peer_moves.iter().all(|m| m.dest_block.is_none()));
    for movement in &peer_moves {
        peer_backed.record_copy(&[movement.slot], 1)?;
    }
    assert_eq!(peer_backed.host_block, peer_blocks);
    peer_backed.end_request()?;
    let peer_borrow = peer_backed.borrow(2)?;
    assert_eq!(peer_borrow.positions, vec![10, 9]);
    assert_eq!(peer_borrow.d2h_bytes, 0);
    assert!(peer_borrow.write_back.iter().all(|&copy| !copy));
    peer_backed.refill()?;
    Ok(())
}

fn replay_capacity(slots_per_layer: Vec<u32>, host_blocks: u32) -> Result<Capacity> {
    let geometry = geometry();
    let layout = bf16_layout(&geometry)?;
    let slot = layout.slot_bytes();
    ensure!(
        slot.is_multiple_of(64),
        "replay slot {slot} is not a multiple of 64"
    );
    Ok(Capacity {
        layout,
        span_rows: 1,
        wave_rows: 1,
        device_expert_bytes: 0,
        peer_expert_bytes: 0,
        host_expert_bytes: u64::from(host_blocks) * slot,
        gpu0_layers: 0,
        slots_per_layer,
        host_blocks,
        spare_blocks: 0,
        disk_bytes: 0,
        worker_count: 1,
        disk_workers: 1,
        prefill_staging_slots: 0,
        pinned: false,
    })
}

#[test]
fn admit_replay_stops_at_the_first_miss_that_loses() -> Result<()> {
    let geometry = geometry();
    let capacity = replay_capacity(vec![0, 0], 4)?;
    let slot = capacity.slot_bytes();
    let prefill = vec![
        vec![(0, 4), (0, 5), (1, 0), (1, 1)],
        vec![(0, 4), (0, 2), (1, 0), (1, 1)],
        vec![(0, 5), (0, 2), (1, 0), (1, 1)],
    ];
    let decode = vec![
        vec![(0, 4), (0, 5), (1, 0), (1, 1)],
        vec![(0, 2), (0, 6), (1, 0), (1, 1)],
    ];
    let replay = replay_admit_on_miss(&geometry, &capacity, &prefill, &decode)?;
    assert_eq!(replay.gpu_hits, 0);
    assert_eq!(replay.host_hits, 4);
    assert_eq!(replay.file_hits, 4);
    assert_eq!(replay.admissions, 3);
    assert_eq!(replay.max_layer_admits, 2);
    assert_eq!(replay.copy_bytes, 3 * slot);
    assert_eq!(replay.file_bytes, 4 * slot);
    assert_eq!(replay.file_per_token, 2 * slot);
    assert_eq!(replay.id_host, 4);
    assert_eq!(replay.held_host, 6);
    assert_eq!(replay.converged_step, Some(2));
    assert_eq!(replay.layer_host_min, 0);
    assert_eq!(replay.layer_host_max, 4);
    let stopped = replay_admit_on_miss(
        &geometry,
        &capacity,
        &[],
        &[vec![(0, 6), (0, 7), (1, 0), (1, 1)]],
    )?;
    assert_eq!(stopped.admissions, 0);
    assert_eq!(stopped.file_hits, 2);
    assert_eq!(stopped.host_hits, 2);

    // Replay admits only in streamed layers (slots_per_layer[layer] == 0), matching plan_streamed_admits.
    let banked = replay_capacity(vec![2, 0], 2)?;
    let banked_replay = replay_admit_on_miss(
        &geometry,
        &banked,
        &[
            vec![(0, 3), (0, 0), (1, 4), (1, 1)],
            vec![(0, 3), (0, 0), (1, 4), (1, 1)],
        ],
        &[vec![(0, 0), (0, 3), (1, 0), (1, 4)]],
    )?;
    assert_eq!(
        (
            banked_replay.gpu_hits,
            banked_replay.file_hits,
            banked_replay.host_hits,
            banked_replay.admissions,
            banked_replay.max_layer_admits,
        ),
        (1, 2, 1, 1, 1)
    );
    // A miss solely in partially resident layer 0 triggers zero admissions.
    let resident_miss_only = replay_admit_on_miss(
        &geometry,
        &banked,
        &[
            vec![(0, 3), (0, 0), (1, 0), (1, 1)],
            vec![(0, 3), (0, 0), (1, 0), (1, 1)],
        ],
        &[vec![(0, 0), (0, 3), (1, 0), (1, 0)]],
    )?;
    assert_eq!(
        (
            resident_miss_only.gpu_hits,
            resident_miss_only.file_hits,
            resident_miss_only.host_hits,
            resident_miss_only.admissions,
            resident_miss_only.max_layer_admits,
        ),
        (1, 1, 2, 0, 0)
    );

    // Replay guards gpu0_layers bounds and supports backed and surplus plans.
    let probe = [vec![(0, 0), (0, 1), (1, 0), (1, 1)]];
    let mut bad_cap = replay_capacity(vec![2, 0], 2)?;
    bad_cap.gpu0_layers = 9;
    assert!(replay_admit_on_miss(&geometry, &bad_cap, &[], &probe).is_err());

    let mut backed_cap = replay_capacity(vec![2, 2], 16)?;
    backed_cap.gpu0_layers = 2;
    let backed_replay = replay_admit_on_miss(&geometry, &backed_cap, &[], &probe)?;
    assert_eq!((backed_replay.gpu_hits, backed_replay.file_hits), (4, 0));

    let mut surplus_cap = replay_capacity(vec![2, 2], 14)?;
    surplus_cap.gpu0_layers = 2;
    assert_eq!(
        replay_admit_on_miss(&geometry, &surplus_cap, &[], &probe)?.gpu_hits,
        4
    );
    Ok(())
}

#[test]
fn streamed_admission_keeps_a_reserved_source() -> Result<()> {
    let (mut residency, _dir) = open_streamed()?;
    assert_eq!(residency.capacity.slots_per_layer, vec![2, 0, 0]);
    assert_eq!(residency.capacity.host_blocks, 4);
    let host_count = |r: &Residency| {
        (0..8u32)
            .filter(|&expert| r.ledger().tier(1, expert).is_ok_and(|t| t == Tier::Host))
            .count()
    };
    residency.begin_token()?;
    let disk = (0..8u32)
        .find(|&expert| {
            residency
                .ledger()
                .tier(1, expert)
                .is_ok_and(|tier| tier == Tier::Disk)
        })
        .context("layer 1 has no disk expert")?;
    residency.dispatch(1, &[route(0, 0, disk)])?;
    assert!(residency.plan_streamed_admits(1, &[])?.is_empty());
    residency.freeze_prefill_rank()?;
    residency.freeze_prefill_rank()?;
    assert!(residency.plan_streamed_admits(0, &[]).is_err());
    let mut reserved = Vec::new();
    for expert in 0..8u32 {
        if residency.ledger().tier(1, expert)? == Tier::Host {
            reserved.push(residency.host_block(1, expert)?);
        }
    }
    ensure!(reserved.len() == 1, "layer 1 host blocks {reserved:?}");
    let victim = (0..8u32)
        .find(|&expert| residency.host_block(1, expert).ok() == Some(reserved[0]))
        .context("reserved block has no host expert")?;
    assert!(residency.plan_streamed_admits(1, &reserved)?.is_empty());
    residency.set_host_admit(false);
    assert!(residency.plan_streamed_admits(1, &[])?.is_empty());
    residency.set_host_admit(true);
    let planned = residency.plan_streamed_admits(1, &[])?;
    assert_eq!(planned.len(), 1);
    assert_eq!(planned[0].expert, disk);
    assert_eq!(planned[0].victim, victim);
    assert_eq!(planned[0].block, reserved[0]);
    let host_before = host_count(&residency);
    residency.commit_host_admit(planned[0])?;
    assert_eq!(residency.admit_copies(), 1);
    assert_eq!(residency.ledger().tier(1, disk)?, Tier::Host);
    assert_eq!(residency.ledger().tier(1, victim)?, Tier::Disk);
    assert_eq!(residency.host_block(1, disk)?, reserved[0]);
    assert_eq!(residency.host_block(1, victim)?, NO_BLOCK);
    assert_eq!(host_before, host_count(&residency));
    // Promoted expert, closed token, and undispatched token produce empty plans.
    assert!(residency.plan_streamed_admits(1, &[])?.is_empty());
    assert!(residency.finish_token()?.is_empty());
    assert!(residency.plan_streamed_admits(1, &[])?.is_empty());
    residency.begin_token()?;
    assert!(residency.plan_streamed_admits(1, &[])?.is_empty());
    residency.finish_token()?;
    let mut resident_admit = planned[0];
    resident_admit.layer = 0;
    assert!(residency.commit_host_admit(resident_admit).is_err());
    residency.accumulate_prefill();
    assert!(residency.commit_host_admit(planned[0]).is_err());
    residency.end_request()?;
    assert_eq!(residency.admit_copies(), 0);
    assert!(residency.plan_streamed_admits(1, &[])?.is_empty());
    Ok(())
}

fn open_streamed() -> Result<(Residency, TempDir)> {
    let geometry = three_layers();
    let layout = bf16_layout(&geometry)?;
    let slot = layout.slot_bytes();
    let (capacity, admission) =
        crate::experts::plan::staging_capacity(geometry, layout, 1, 4 * slot, 12 * slot, 2)?;
    let frequency = frequency_for(3);
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    let (mut residency, _, _, dir) = load_residency(geometry, capacity, admission, &initial)?;
    residency.begin_request(&frequency)?;
    Ok((residency, dir))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cold_resident_read_precedes_pin_reuse_gpu() -> Result<()> {
    use crate::backend::gpu::Device;
    use crate::backend::gpu::copy;
    use crate::backend::gpu::weights::CohortStorage;
    use crate::backend::gpu::weights::ExpertStorage;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    };
    type Hold = (mpsc::Receiver<()>, Arc<AtomicBool>);
    unsafe extern "C" fn hold(ptr: *mut std::ffi::c_void) {
        let hold = unsafe { Box::from_raw(ptr.cast::<Hold>()) };
        if hold
            .0
            .recv_timeout(std::time::Duration::from_secs(30))
            .is_err()
        {
            hold.1.store(true, Ordering::Release);
        }
    }
    let geometry = geometry();
    let (dir, catalogue) = staged(geometry)?;
    let disk = DiskReader::open(&catalogue, dir.path(), 2)?;
    let size = catalogue.slot_bytes();
    let (capacity, _) = crate::experts::plan::cohort_capacity(
        geometry,
        catalogue.layout().clone(),
        2,
        8 * size,
        11 * size,
        2,
        2,
    )?;
    let device = Device::new(0)?;
    let storage = ExpertStorage::new(&device.stream, &device.upload, None, geometry, &capacity)?;
    let path = dir.path().join("shard-0.safetensors");
    let archive = std::fs::read(&path)?;
    let initial: Vec<Vec<u32>> = capacity
        .slots_per_layer
        .iter()
        .map(|&n| (0..n).collect())
        .collect();
    for fail in [false, true] {
        let expired = Arc::new(AtomicBool::new(false));
        let (release, wait) = mpsc::channel();
        let mut hold_data = Some((wait, expired.clone()));
        let mut marker = None;
        let result =
            CohortStorage::upload_residents(&device, &storage, &initial, size, |layer, expert| {
                if (layer, expert) == (0, 0) {
                    let data = Box::into_raw(Box::new(
                        hold_data.take().context("duplicate initial read")?,
                    ));
                    if let Err(error) = unsafe {
                        crate::backend::gpu::launch_host_func(&device.upload, hold, data.cast())
                    } {
                        drop(unsafe { Box::from_raw(data) });
                        return Err(error);
                    }
                }
                if (layer, expert) == (0, 1) && fail {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(&path)?
                        .set_len(0)?;
                }
                let slot = disk.read_expert(layer, expert, &catalogue, size);
                if (layer, expert) == (0, 1) {
                    marker = Some(device.upload.record_event(None)?);
                    release.send(())?;
                }
                disk.values(slot?)
            });
        assert!(
            !expired.load(Ordering::Acquire),
            "pin retired before the second disk read"
        );
        assert!(marker.context("second disk read missing")?.is_complete());
        if fail {
            let error = result.expect_err("truncated expert admitted");
            assert!(format!("{error:#}").contains("expert 1"), "{error:#}");
        } else {
            result?;
        }
        let mut bytes = vec![0u8; size as usize];
        for (layer, experts) in initial.iter().enumerate() {
            for &expert in experts {
                if fail && (layer, expert) != (0, 0) {
                    continue;
                }
                unsafe {
                    copy::dtoh_async(
                        &mut bytes,
                        storage.slot(layer as u32, expert)?.0,
                        &device.stream,
                    )?
                };
                device.stream.synchronize()?;
                let start = 1536 * layer;
                let e = expert as usize;
                assert_eq!(
                    &bytes[..128],
                    &archive[start + 128 * e..start + 128 * (e + 1)]
                );
                assert_eq!(
                    &bytes[128..],
                    &archive[start + 1024 + 64 * e..start + 1024 + 64 * (e + 1)]
                );
            }
        }
    }
    println!(
        "PASS cold_resident_overlap read_before_pin_retire=true generations=6 last_exact=true failed_prefix_retired=true"
    );
    Ok(())
}

#[test]
fn appended_prefill_refreezes_the_rank_of_both_segments() -> Result<()> {
    let (mut split, _split_dir) = open_streamed()?;
    let (mut whole, _whole_dir) = open_streamed()?;
    let disk = (0..8u32)
        .find(|&expert| {
            split
                .ledger()
                .tier(1, expert)
                .is_ok_and(|tier| tier == Tier::Disk)
        })
        .context("layer 1 has no disk expert")?;
    ensure!(
        whole.ledger().tier(1, disk)? == Tier::Disk,
        "paired residency moved expert {disk}"
    );
    let other = (0..8u32)
        .find(|&expert| expert != disk)
        .context("layer 1 has one expert")?;
    split.begin_token()?;
    split.dispatch(1, &[route(0, 0, disk)])?;
    split.finish_token()?;
    split.freeze_prefill_rank()?;
    split.accumulate_prefill();
    split.begin_token()?;
    assert!(split.plan_streamed_admits(1, &[])?.is_empty());
    split.dispatch(1, &[route(0, 0, other)])?;
    assert!(split.plan_streamed_admits(1, &[])?.is_empty());
    split.finish_token()?;
    split.freeze_prefill_rank()?;
    whole.begin_token()?;
    whole.dispatch(1, &[route(0, 0, disk)])?;
    whole.finish_token()?;
    whole.begin_token()?;
    whole.dispatch(1, &[route(0, 0, other)])?;
    whole.finish_token()?;
    whole.freeze_prefill_rank()?;
    assert_eq!(split.prefill_rank, whole.prefill_rank);
    ensure!(
        split.prefill_counts[1][disk as usize] == 1 && split.prefill_counts[1][other as usize] == 1,
        "appended prefill counts {:?}",
        split.prefill_counts[1]
    );
    split.begin_token()?;
    split.dispatch(1, &[route(0, 0, disk)])?;
    let split_plan = split.plan_streamed_admits(1, &[])?;
    whole.begin_token()?;
    whole.dispatch(1, &[route(0, 0, disk)])?;
    let whole_plan = whole.plan_streamed_admits(1, &[])?;
    assert_eq!(split_plan, whole_plan);
    Ok(())
}

#[test]
fn frozen_admit_table_selects_device_arch_and_rejects_perturbed_rows() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture::Cuda;

    let sm89 = AdmitReplay {
        gpu_hits: 0,
        host_hits: 10757,
        file_hits: 10747,
        file_experts: 10747,
        admissions: 2258,
        copy_bytes: 56_838_303_744,
        file_bytes: 270_523_140_096,
        file_per_token: 4_226_924_064,
        held_host: 10425,
        held_file: 11079,
        id_host: 2914,
        id_file: 18590,
        layer_host_min: 119,
        layer_host_max: 329,
        converged_step: None,
        ramp_host: [1237, 1622, 1401, 1582, 1537, 1196, 969, 1213],
        ramp_file: [1451, 1066, 1287, 1106, 1151, 1492, 1719, 1475],
        ramp_admit: [1205, 364, 264, 109, 131, 105, 46, 34],
        max_layer_admits: 0,
    };
    let sm121 = AdmitReplay {
        gpu_hits: 0,
        host_hits: 10764,
        file_hits: 10740,
        file_experts: 10740,
        admissions: 2273,
        copy_bytes: 57_215_883_264,
        file_bytes: 270_346_936_320,
        file_per_token: 4_224_170_880,
        held_host: 10437,
        held_file: 11067,
        id_host: 2908,
        id_file: 18596,
        layer_host_min: 119,
        layer_host_max: 324,
        converged_step: None,
        ramp_host: [1238, 1618, 1406, 1595, 1511, 1193, 979, 1224],
        ramp_file: [1450, 1070, 1282, 1093, 1177, 1495, 1709, 1464],
        ramp_admit: [1207, 371, 255, 110, 136, 114, 43, 37],
        max_layer_admits: 0,
    };

    assert_frozen_admit(&Cuda(89), "r2", &sm89)?;
    assert_frozen_admit(&Cuda(121), "r2", &sm121)?;
    assert!(assert_frozen_admit(&Cuda(89), "r2", &sm121).is_err());
    assert!(assert_frozen_admit(&Cuda(121), "r2", &sm89).is_err());
    assert!(assert_frozen_admit(&Cuda(80), "r2", &sm89).is_err());

    let mut bad_sm121 = sm121.clone();
    bad_sm121.admissions += 1;
    assert!(assert_frozen_admit(&Cuda(121), "r2", &bad_sm121).is_err());

    let geometry = geometry();
    let capacity = replay_capacity(vec![0, 0], 4)?;
    let mut grouped = Vec::new();
    for _ in 0..4 {
        grouped.push(vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
    }
    for _ in 0..8 {
        grouped.push(vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
    }
    let baseline = replay_admit_on_miss(&geometry, &capacity, &grouped[..4], &grouped[4..])?;
    let perturbed = perturb_router_row(&grouped, 4, geometry.experts)?;
    let shifted = replay_admit_on_miss(&geometry, &capacity, &perturbed[..4], &perturbed[4..])?;
    assert_ne!(baseline, shifted);
    assert!(shifted.file_hits > baseline.file_hits);
    Ok(())
}

fn cohort_test_residency(
    layers: u32,
    experts: u32,
    slots_per_layer: Vec<u32>,
    host_blocks: u32,
    spare_blocks: u32,
) -> Result<(Residency, TempDir)> {
    let geometry = ExpertGeometry {
        layers,
        experts,
        top_k: 4,
        ..geometry()
    };
    let layout = bf16_layout(&geometry)?;
    let slot = layout.slot_bytes();
    let slots_total: u64 = slots_per_layer.iter().map(|&s| u64::from(s)).sum();
    let non_gpu = u64::from(layers) * u64::from(experts) - slots_total;
    let capacity = Capacity {
        layout,
        span_rows: 4,
        wave_rows: 4,
        device_expert_bytes: slots_total * slot,
        peer_expert_bytes: 0,
        host_expert_bytes: u64::from(host_blocks + spare_blocks) * slot,
        gpu0_layers: layers,
        slots_per_layer: slots_per_layer.clone(),
        host_blocks,
        spare_blocks,
        disk_bytes: non_gpu.saturating_sub(u64::from(host_blocks)) * slot,
        worker_count: 0,
        disk_workers: 0,
        prefill_staging_slots: spare_blocks,
        pinned: false,
    };
    let admission = Admission {
        budget_bytes_per_token: u64::from(spare_blocks) * slot,
    };
    let initial: Vec<Vec<u32>> = slots_per_layer.iter().map(|&s| (0..s).collect()).collect();
    let (residency, _, _, dir) = load_residency(geometry, capacity, admission, &initial)?;
    Ok((residency, dir))
}

#[test]
fn cohort_resolve_handles_overflow_bypass_while_strict_resolve_rejects_it() -> Result<()> {
    let (mut cohort, _d1) = cohort_test_residency(4, 12, vec![4, 4, 4, 0], 20, 4)?;
    cohort.enable_inclusive_host();
    // Layer 0 has S=4 (initial GPU {0,1,2,3}); route U=7 > S (H=2 hits {0,1}, M=5 misses {4..8}).
    let routed = [0, 1, 4, 5, 6, 7, 8];
    let step = cohort.resolve_cohort(0, &routed)?;
    assert_eq!(step.gpu_hits, 2);
    assert_eq!(step.admitted.len(), 2);
    assert_eq!(step.bypassed.len(), 3);
    // Active GPU hits {0,1} stay resident; unrouted {2,3} were evicted.
    assert_eq!(cohort.ledger().tier(0, 0)?, Tier::Gpu);
    assert_eq!(cohort.ledger().tier(0, 1)?, Tier::Gpu);
    assert_ne!(cohort.ledger().tier(0, 2)?, Tier::Gpu);
    assert_ne!(cohort.ledger().tier(0, 3)?, Tier::Gpu);
    assert!(cohort.ledger().check().is_ok());

    // Zero-slot layer (S=0): zero admissions, all misses bypassed cleanly, Disk misses refill Host-LRU.
    let zero_step = cohort.resolve_cohort(3, &[0, 1, 2, 10, 11])?;
    assert_eq!(zero_step.gpu_hits, 0);
    assert!(zero_step.admitted.is_empty());
    assert_eq!(zero_step.bypassed.len(), 5);
    assert!(cohort.ledger().check().is_ok());

    // Negative control: strict Residency::resolve on the exact same U=7 > S=4 overflow must error.
    let (mut strict, _d2) = cohort_test_residency(4, 12, vec![4, 4, 4, 0], 20, 4)?;
    strict.begin_request(&vec![vec![1.0; 12]; 4])?;
    strict.begin_token()?;
    let routes: Vec<Route> = routed
        .iter()
        .enumerate()
        .map(|(i, &e)| Route {
            row: (i / 4) as u32,
            choice: i as u32,
            expert: e,
            weight: 1.0,
        })
        .collect();
    strict.dispatch(0, &routes)?;
    let err = strict
        .resolve(0, &routed)
        .expect_err("strict resolve must reject U > S overflow");
    assert!(
        format!("{err:#}").contains("no unrouted GPU victim"),
        "unexpected error: {err:#}"
    );
    Ok(())
}

#[test]
fn cohort_inclusive_host_lru_preserves_copies_reserves_step_blocks_and_falls_back_to_scratch()
-> Result<()> {
    // 2 layers x 8 experts = 16; GPU=2/layer (4 total), Host=6 (10 total), Disk=6.
    let (mut cohort, _d1) = cohort_test_residency(2, 8, vec![2, 2], 6, 2)?;
    cohort.enable_inclusive_host();
    // Expert (0, 2) starts in Host; promote it into GPU and verify its read-only host copy stays intact.
    assert_eq!(cohort.ledger().tier(0, 2)?, Tier::Host);
    let block_2 = cohort.host_block(0, 2)?;
    assert_ne!(block_2, NO_BLOCK);
    let s1 = cohort.resolve_cohort(0, &[0, 2])?;
    assert_eq!(s1.admitted.len(), 1);
    assert_eq!(s1.admitted[0].source, CohortSource::Host(block_2));
    assert_eq!(cohort.ledger().tier(0, 2)?, Tier::Gpu);
    assert!(cohort.ledger().in_host(0, 2)?);
    assert_eq!(cohort.host_block(0, 2)?, block_2);
    // Evict (0, 2) from GPU by routing {0, 3} (where 3 is Host) -> (0, 2) returns to Tier::Host with 0 D2H.
    let _ = cohort.resolve_cohort(0, &[0, 3])?;
    assert_eq!(cohort.ledger().tier(0, 2)?, Tier::Host);
    assert_eq!(cohort.host_block(0, 2)?, block_2);

    // Same-step Host-hit block reservation: Disk miss (0, 7) must not evict Host hit (0, 4)'s block.
    assert_eq!(cohort.ledger().tier(0, 4)?, Tier::Host);
    assert_eq!(cohort.ledger().tier(0, 7)?, Tier::Disk);
    let block_4 = cohort.host_block(0, 4)?;
    let s3 = cohort.resolve_cohort(0, &[4, 7])?;
    assert_eq!(s3.host_fills.len(), 1);
    assert_ne!(s3.host_fills[0].block, block_4);
    assert_eq!(cohort.host_block(0, 4)?, block_4);
    assert_eq!(cohort.host_block(0, 7)?, s3.host_fills[0].block);
    assert!(cohort.ledger().check().is_ok());

    // Tiny-RAM edge case (host_blocks=0, spare_blocks=2): Disk misses fall back to DiskScratch.
    let (mut zero_host, _d2) = cohort_test_residency(2, 8, vec![2, 2], 0, 2)?;
    zero_host.enable_inclusive_host();
    let zs = zero_host.resolve_cohort(0, &[2, 3, 4])?;
    assert!(zs.host_fills.is_empty());
    assert_eq!(zs.admitted.len(), 2);
    assert_eq!(zs.bypassed.len(), 1);
    assert!(
        zs.admitted
            .iter()
            .chain(&zs.bypassed)
            .all(|t| t.source == CohortSource::DiskScratch)
    );
    assert!(zero_host.ledger().check().is_ok());
    Ok(())
}

#[test]
fn dynamic_cohort_resident_slot_differs_from_expert_rank_bug_control() -> Result<()> {
    let (mut cohort, _dir) = cohort_test_residency(2, 12, vec![4, 4], 12, 4)?;
    cohort.enable_inclusive_host();
    let layout = SlotLayout::new(cohort.geometry, &cohort.capacity)?;
    // Promote expert 7 (>= slots_per_layer[0] = 4) into layer 0.
    let step1 = cohort.resolve_cohort(0, &[1, 2, 3, 7])?;
    assert_eq!(step1.admitted.len(), 1);
    assert_eq!(step1.admitted[0].expert, 7);
    assert_eq!(step1.admitted[0].victim, Some(0));
    let pos_7 = cohort.ledger().slot(0, 7)?;
    // Main's latent CohortStorage::resident bug passed `expert` as `rank`, which errors for expert >= S.
    assert!(layout.resident_slot(0, 7).is_err());
    assert_eq!(
        layout.resident_position(pos_7)?,
        layout.resident_slot(0, 0)?,
        "expert 7 occupies evicted expert 0's physical slot"
    );
    // Re-admit expert 0 (< S) by evicting expert 1 -> expert 0 now occupies rank 1's slot, NOT rank 0!
    let step2 = cohort.resolve_cohort(0, &[0, 2, 3, 7])?;
    assert_eq!(step2.admitted.len(), 1);
    assert_eq!(step2.admitted[0].expert, 0);
    assert_eq!(step2.admitted[0].victim, Some(1));
    let pos_0 = cohort.ledger().slot(0, 0)?;
    let wrong_main_range = layout.resident_slot(0, 0)?;
    let fixed_range = layout.resident_position(pos_0)?;
    assert_ne!(
        fixed_range, wrong_main_range,
        "in-range promoted expert 0 moved off rank 0; main's resident_slot(0, 0) silently aliases expert 7"
    );
    assert_eq!(fixed_range, layout.resident_slot(0, 1)?);
    Ok(())
}

#[test]
fn cohort_recency_replay_beats_static_across_coprime_blocks() -> Result<()> {
    let (mut cohort, _dir) = cohort_test_residency(4, 32, vec![8, 8, 8, 8], 64, 8)?;
    cohort.enable_inclusive_host();
    let mut dyn_hits = 0u64;
    let mut static_hits = 0u64;
    let mut dyn_disk = 0u64;
    let mut static_disk = 0u64;
    let static_tiers: Vec<Vec<Tier>> = (0..4)
        .map(|l| {
            (0..32)
                .map(|e| cohort.ledger().tier(l, e).unwrap())
                .collect()
        })
        .collect();
    // 4 blocks x 12 steps with coprime stride-7 block shift and stride-3 step perturbation.
    for block in 0..4u32 {
        let base = (block * 7 + 11) % 32;
        for step in 0..12u32 {
            for layer in 0..4u32 {
                let mut routed: Vec<u32> = (0..6)
                    .map(|k| (base + layer * 3 + k * 5) % 32)
                    .chain(std::iter::once((base + step * 3 + layer) % 32))
                    .collect();
                routed.sort_unstable();
                routed.dedup();
                for &e in &routed {
                    match static_tiers[layer as usize][e as usize] {
                        Tier::Gpu => static_hits += 1,
                        Tier::Disk => static_disk += 1,
                        Tier::Host => {}
                    }
                }
                let res = cohort.resolve_cohort(layer, &routed)?;
                dyn_hits += u64::from(res.gpu_hits);
                dyn_disk += res.host_fills.len() as u64;
                assert!(cohort.ledger().check().is_ok());
            }
        }
    }
    assert!(
        dyn_hits > static_hits * 2,
        "dynamic hits {dyn_hits} did not substantially beat static {static_hits}"
    );
    assert!(
        dyn_disk < static_disk,
        "dynamic Host-LRU disk fills {dyn_disk} did not beat static disk {static_disk}"
    );
    Ok(())
}
