use super::*;
use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
use crate::experts::plan::{PlanInputs, Reserves, ServiceCell, ServiceTable, capacity};
use std::path::{Path, PathBuf};

fn geometry() -> ExpertGeometry {
    ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 8,
        hidden: 8,
        intermediate: 4,
        top_k: 2,
    }
}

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

fn entry(role: &str, shape: Vec<usize>, start: u64, len: u64) -> TensorEntry {
    TensorEntry {
        dtype: safetensors::Dtype::BF16,
        shape,
        shard: "shard-0.safetensors".into(),
        bytes: len as usize,
        load: true,
        data_start: 0,
        data_offsets: [start, start + len],
        scope: TensorScope::Text,
        layer: None,
        role: role.into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    }
}

fn manifest(geometry: ExpertGeometry) -> TensorManifest {
    let experts = u64::from(geometry.experts);
    let gate_up = experts * u64::from(geometry.intermediate) * u64::from(geometry.hidden) * 2 * 2;
    let down = experts * u64::from(geometry.hidden) * u64::from(geometry.intermediate) * 2;
    let mut entries = std::collections::BTreeMap::new();
    for layer in 0..geometry.layers {
        let base = u64::from(layer) * (gate_up + down);
        entries.insert(
            format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj"),
            entry(
                "mlp.experts.gate_up_proj",
                vec![
                    geometry.experts as usize,
                    2 * geometry.intermediate as usize,
                    geometry.hidden as usize,
                ],
                base,
                gate_up,
            ),
        );
        entries.insert(
            format!("model.language_model.layers.{layer}.mlp.experts.down_proj"),
            entry(
                "mlp.experts.down_proj",
                vec![
                    geometry.experts as usize,
                    geometry.hidden as usize,
                    geometry.intermediate as usize,
                ],
                base + gate_up,
                down,
            ),
        );
    }
    TensorManifest {
        entries,
        resident_bytes: 0,
    }
}

fn pattern(bytes: usize) -> Vec<u8> {
    (0..bytes)
        .map(|i| ((i * 37 + i / 251) % 256) as u8)
        .collect()
}

pub(crate) struct TempDir(PathBuf);

impl TempDir {
    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> Result<TempDir> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "flyingfish-runtime-{}-{}-{}",
        std::process::id(),
        tag,
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir)?;
    Ok(TempDir(dir))
}

pub(crate) fn staged(geometry: ExpertGeometry) -> Result<(TempDir, ExpertCatalogue)> {
    let dir = temp_dir("ranges")?;
    let manifest = manifest(geometry);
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

fn build_full(
    geometry: ExpertGeometry,
    host_blocks: u32,
    cap: u32,
) -> Result<(Residency, LoadReport, Arc<HostBlocks>, TempDir)> {
    let reserves = reserves();
    let service = service();
    let layout = bf16_layout(&geometry)?;
    let slot = layout.slot_bytes();
    let inputs = PlanInputs {
        geometry,
        layout,
        device_free_bytes: reserves.persistent_bytes(slot)? + u64::from(slots(geometry)?) * slot,
        host_available_bytes: reserves.host_bytes(slot)? + u64::from(host_blocks + cap) * slot,
        h2d_bytes_per_second: 1e9,
        d2h_bytes_per_second: 1e9,
        copy_engines: 2,
        disk_readers: 1,
        host_registration_bytes: u64::MAX,
        service: &service,
        reserves: &reserves,
        span_rows: 4,
        wave_rows: 2,
    };
    let capacity = capacity(&inputs, cap)?;
    assert_eq!(capacity.host_blocks, host_blocks);
    let admission = Admission {
        budget_bytes_per_token: slot * u64::from(cap),
    };
    let host = HostBlocks::new(
        host_blocks + capacity.spare_blocks,
        usize::try_from(slot / 2)?,
    )?;
    let (dir, catalogue) = staged(geometry)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let frequency = vec![vec![1.0; 8]; geometry.layers as usize];
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    let (residency, report) = Residency::load(LoadInputs {
        geometry,
        capacity,
        admission,
        max_rows: 8,
        initial: &initial,
        host: Some(&host),
        catalogue: &catalogue,
        reader: &reader,
    })?;
    Ok((residency, report, host, dir))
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
    let host = HostBlocks::new(
        capacity.host_blocks + capacity.spare_blocks,
        usize::try_from(slot / 2)?,
    )?;
    let (dir, catalogue) = staged(geometry)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let frequency = vec![vec![1.0; 8]; 3];
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    assert_eq!(initial[1], Vec::<u32>::new());
    let (mut residency, _) = Residency::load(LoadInputs {
        geometry,
        capacity,
        admission,
        max_rows: 8,
        initial: &initial,
        host: Some(&host),
        catalogue: &catalogue,
        reader: &reader,
    })?;
    residency.begin_request(&frequency)?;
    residency.begin_token()?;
    let routes = [route(0, 0, 3), route(0, 1, 5)];
    let tiers: Vec<_> = [3u32, 5]
        .iter()
        .map(|&expert| residency.ledger().tier(1, expert))
        .collect::<Result<_>>()?;
    assert!(tiers.iter().all(|&tier| tier != Tier::Gpu));
    residency.dispatch(1, &routes)?;
    assert!(residency.lease(0, &[3], 2).is_err());
    let leased = residency.lease(1, &[5, 3, 5], 2)?;
    assert_eq!(leased.iter().map(|l| l.expert).collect::<Vec<_>>(), [3, 5]);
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
    Ok(())
}

#[test]
fn fully_host_backed_pool_only_plan_loads_residency() -> Result<()> {
    let geometry = three_layers();
    let layout = bf16_layout(&geometry)?;
    let slot = layout.slot_bytes();
    let (capacity, admission) =
        crate::experts::plan::staging_capacity(geometry, layout, 1, 2 * slot, 40 * slot, 2)?;
    assert_eq!(capacity.slots_per_layer, vec![0, 0, 0]);
    assert_eq!(capacity.prefill_staging_slots, 2);
    assert_eq!(capacity.host_blocks, 24);
    assert_eq!(capacity.spare_blocks, 0);
    let host = HostBlocks::new(
        capacity.host_blocks + capacity.spare_blocks,
        usize::try_from(slot / 2)?,
    )?;
    let (dir, catalogue) = staged(geometry)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let frequency = vec![vec![1.0; 8]; 3];
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    let (residency, _) = Residency::load(LoadInputs {
        geometry,
        capacity,
        admission,
        max_rows: 8,
        initial: &initial,
        host: Some(&host),
        catalogue: &catalogue,
        reader: &reader,
    })?;
    assert_eq!(residency.ledger().tier(0, 0)?, Tier::Host);
    Ok(())
}
#[test]
fn synchronous_host_swap_recycles_source_after_copy() -> Result<()> {
    let mut state = build(4, 1)?;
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
        state.record_copy(&[moves[0].slot], iteration + 1)?;
        state.finish_token()?;
    }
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
fn compact_host_weights_follow_sorted_unique_dispatch() -> Result<()> {
    let mut residency = build(6, 2)?;
    let host = (0..8)
        .filter(|&i| matches!(residency.ledger().tier(0, i), Ok(Tier::Host)))
        .collect::<Vec<_>>();
    assert!(host.len() >= 2);
    let a = host[0];
    let b = host[1];
    let blocks = [residency.host_block(0, a)?, residency.host_block(0, b)?];
    residency.begin_token()?;
    let (dispatch, physical) = residency.dispatch_with_host_blocks(
        0,
        &[
            route(0, 0, b),
            route(0, 1, 0),
            route(1, 2, b),
            route(1, 3, a),
        ],
    )?;
    assert_eq!(dispatch.host_experts, [a, b]);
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
            .map(|hit| hit.expert)
            .collect::<Vec<_>>(),
        [1, 1, 0]
    );
    Ok(())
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
    let mut event = 100u64;
    let _ = host_swap(&mut residency, 0, 0, 2, 1, event)?;
    event += 1;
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
    for admitted in &published {
        residency.record_copy(&[admitted.slot], event)?;
        event += 1;
    }
    residency.begin_token()?;
    assert_eq!(residency.free_host_blocks(), reserve);
    residency.finish_token()?.to_vec();
    let _ = host_swap(&mut residency, 0, 3, 4, 6, event)?;
    event += 1;
    residency.begin_token()?;
    assert_eq!(residency.free_host_blocks(), reserve);
    residency.finish_token()?.to_vec();
    residency.begin_token()?;
    set_scores(
        &mut residency,
        0,
        [0.0, 0.0, 0.5, 1.0, 2.0, 0.0, 20.0, 30.0],
    );
    residency.dispatch(0, &[route(0, 0, 7), route(0, 1, 6)])?;
    let published = residency.finish_token()?.to_vec();
    assert_eq!(published.len(), 2, "second mixed token");
    assert_eq!((published[0].expert, published[0].from_host), (7, false));
    assert!(published[0].dest_block.is_none());
    assert_eq!((published[1].expert, published[1].from_host), (6, true));
    assert!(published[1].dest_block.is_some());
    for admitted in &published {
        residency.record_copy(&[admitted.slot], event)?;
        event += 1;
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
    residency.begin_token()?;
    let routes = vec![
        route(0, 0, 2),
        route(0, 1, 1),
        route(1, 2, 6),
        route(1, 3, 7),
    ];
    {
        let dispatch = residency.dispatch(0, &routes)?;
        assert_eq!(dispatch.active, vec![0, 1, 0, 0]);
        assert_eq!(dispatch.generation, vec![0, 2, 0, 0]);
        assert_eq!(dispatch.miss_rows, vec![0, 1]);
        assert_eq!(dispatch.host_experts, vec![2]);
        assert_eq!(dispatch.host.len(), 1);
        assert_eq!(dispatch.host[0].row, 0);
        assert_eq!(dispatch.host[0].choice, 0);
        assert_eq!(dispatch.host[0].expert, 0);
        assert_eq!(dispatch.disk.len(), 2);
        assert_eq!(dispatch.disk[0].choice, 2);
        assert_eq!(dispatch.disk[0].expert, 6);
        assert_eq!(dispatch.disk[0].row, 1);
        assert_eq!(dispatch.disk[1].choice, 3);
        assert_eq!(dispatch.disk[1].expert, 7);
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
    Ok(())
}

#[test]
fn the_cap_binds_the_global_selection() -> Result<()> {
    let mut residency = build(3, 1)?;
    residency.begin_token()?;
    residency.dispatch(0, &[route(0, 0, 2), route(0, 1, 3)])?;
    let published = residency.finish_token()?.to_vec();
    assert_eq!(published.len(), 1);
    assert_eq!(published[0].expert, 2);
    assert_eq!(published[0].victim, 0);
    assert_eq!(residency.ledger().tier(0, 3)?, Tier::Host);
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
fn an_active_resident_is_never_the_victim() -> Result<()> {
    let mut residency = build(3, 2)?;
    residency.begin_token()?;
    set_scores(&mut residency, 0, [5.0, 7.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    residency.dispatch(0, &[route(0, 0, 0), route(0, 1, 2)])?;
    let published = residency.finish_token()?.to_vec();
    let entry = published
        .iter()
        .find(|entry| entry.layer == 0)
        .expect("layer 0 admission");
    assert_eq!(entry.expert, 2);
    assert_eq!(entry.victim, 1);
    assert!(entry.from_host);
    assert_eq!(residency.ledger().tier(0, 0)?, Tier::Gpu);
    assert_eq!(residency.ledger().tier(0, 1)?, Tier::Host);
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
    assert_eq!(residency.ledger().tier(0, 1)?, Tier::Host);
    assert_eq!(residency.host_block(0, 1)?, spare.id);
    assert_eq!(residency.host_block(0, 2)?, NO_BLOCK);
    assert_eq!(residency.free_host_blocks(), 1);
    residency.record_copy(&[entry.slot], 70)?;
    residency.begin_token()?;
    assert_eq!(residency.free_host_blocks(), 2);
    assert!(residency.ledger().check().is_ok());
    Ok(())
}

#[test]
fn released_host_block_wait_keeps_its_source_copy_event() -> Result<()> {
    let mut residency = build(3, 2)?;
    let entry = host_swap(&mut residency, 0, 0, 2, 1, 90)?;
    let source = entry
        .source_block
        .context("host admission source missing")?;
    residency.record_copy(&[entry.slot], 91)?;
    residency.begin_token()?;
    let free = residency
        .free_blocks
        .iter()
        .find(|free| free.id == source)
        .context("admitted source block did not return to the free pool")?;
    assert_eq!(free.wait, Some(90));
    Ok(())
}

#[test]
fn drain_uses_the_event_captured_at_record_copy() -> Result<()> {
    let mut residency = build(3, 2)?;
    residency.end_request()?;
    residency.begin_request(&frequency())?;
    let entry = host_swap(&mut residency, 0, 0, 2, 1, 90)?;
    residency.end_request()?;
    let borrow = residency.borrow(2)?;
    assert!(borrow.positions.contains(&entry.slot));
    residency.reclaim(entry.slot)?;
    assert_eq!(residency.refill()?.len(), 2);
    let moves = residency.begin_request(&frequency())?.to_vec();
    assert_eq!(moves.len(), 2, "the evicted rank-1 experts are installed");
    assert_eq!(residency.free_host_blocks(), 2);
    Ok(())
}

#[test]
fn borrow_and_refill_run_only_between_requests() -> Result<()> {
    let mut residency = build(3, 2)?;
    let error = residency.borrow(2).unwrap_err().to_string();
    assert!(error.contains("between requests"), "{error}");
    let error = residency.refill().unwrap_err().to_string();
    assert!(error.contains("between requests"), "{error}");
    assert_eq!(residency.free_host_blocks(), 2);
    residency.begin_token()?;
    assert!(residency.end_request().is_err());
    residency.finish_token()?.to_vec();
    residency.end_request()?;
    residency.borrow(2)?;
    residency.refill()?;
    Ok(())
}

#[test]
fn request_validation_leaves_the_pool_unchanged() -> Result<()> {
    let mut residency = build(3, 2)?;
    residency.end_request()?;
    residency.begin_request(&frequency())?;
    let _ = host_swap(&mut residency, 0, 0, 2, 1, 91)?;
    residency.end_request()?;
    let borrow = residency.borrow(2)?;
    assert_eq!(borrow.positions.len(), 2);
    let free_before = residency.free_host_blocks();
    let error = residency
        .begin_request(&frequency())
        .unwrap_err()
        .to_string();
    assert!(error.contains("install slots"), "{error}");
    assert_eq!(
        residency.free_host_blocks(),
        free_before,
        "a failed boundary drained the pool"
    );
    residency.refill()?;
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
        (39, 80, 0, 35, 39, 39),
        (40, 80, 0, 34, 40, 40),
        (41, 80, 40, 73, 1, 1),
        (40, 47, 0, 1, 40, 40),
        (40, 46, 0, 1, 39, 39),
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
    use crate::backend::cuda::{Device, copy, weights::CohortStorage};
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
    assert_eq!(store.stage(&device.stream, 0, &wave)?, [size, 39 * size]);
    let archive = std::fs::read(dir.path().join("shard-0.safetensors"))?;
    let mut observed = vec![0u8; size as usize];
    for expert in wave {
        let (address, _) = store.staged(expert)?;
        unsafe { copy::dtoh_async(&mut observed, address, &device.stream)? };
        device.stream.synchronize()?;
        let e = expert as usize;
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
    let slot = bf16_layout(&geometry)?.slot_bytes();
    let routed = u64::from(geometry.layers)
        .checked_mul(u64::from(geometry.experts))
        .context("routed count overflow")?;
    let inputs = PlanInputs {
        geometry,
        layout: bf16_layout(&geometry)?,
        device_free_bytes: reserves.persistent_bytes(slot)?
            + routed.checked_mul(slot).context("device extent overflow")?,
        host_available_bytes: reserves.host_bytes(slot)?,
        h2d_bytes_per_second: 1e9,
        d2h_bytes_per_second: 1e9,
        copy_engines: 2,
        disk_readers: 1,
        host_registration_bytes: u64::MAX,
        service: &service,
        reserves: &reserves,
        span_rows: 4,
        wave_rows: 2,
    };
    let capacity = capacity(&inputs, 0)?;
    assert_eq!(capacity.slots_per_layer, vec![8, 8]);
    assert_eq!(capacity.host_blocks, 0);
    assert_eq!(capacity.spare_blocks, 0, "no host tier, no reserve");
    let admission = Admission {
        budget_bytes_per_token: 0,
    };
    let (dir, catalogue) = staged(geometry)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let frequency = vec![vec![1.0; 8]; 2];
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    let (mut residency, _report) = Residency::load(LoadInputs {
        geometry,
        capacity,
        admission,
        max_rows: 8,
        initial: &initial,
        host: None,
        catalogue: &catalogue,
        reader: &reader,
    })?;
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
    let layout = bf16_layout(&geometry)?;
    let slot = layout.slot_bytes();
    let cap = 1u32;
    let spare = cap;
    let host_blocks = 14u32;
    let inputs = PlanInputs {
        geometry,
        layout,
        device_free_bytes: reserves.persistent_bytes(slot)? + u64::from(slots(geometry)?) * slot,
        host_available_bytes: reserves.host_bytes(slot)? + u64::from(host_blocks + spare) * slot,
        h2d_bytes_per_second: 1e9,
        d2h_bytes_per_second: 1e9,
        copy_engines: 2,
        disk_readers: 1,
        host_registration_bytes: u64::MAX,
        service: &service,
        reserves: &reserves,
        span_rows: 4,
        wave_rows: 2,
    };
    let capacity = capacity(&inputs, cap)?;
    assert_eq!(
        capacity.host_blocks, host_blocks,
        "the planner sizes the non-GPU experts plus the borrow headroom"
    );
    let admission = Admission {
        budget_bytes_per_token: slot * u64::from(cap),
    };
    let host = HostBlocks::new(host_blocks + spare, usize::try_from(slot / 2)?)?;
    let (dir, catalogue) = staged(geometry)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let frequency = frequency();
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    let (mut residency, report) = Residency::load(LoadInputs {
        geometry,
        capacity,
        admission,
        max_rows: 8,
        initial: &initial,
        host: Some(&host),
        catalogue: &catalogue,
        reader: &reader,
    })?;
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
    let slot = bf16_layout(&geometry)?.slot_bytes();
    let inputs = PlanInputs {
        geometry,
        layout: bf16_layout(&geometry)?,
        device_free_bytes: reserves.persistent_bytes(slot)? + 4 * slot,
        host_available_bytes: reserves.host_bytes(slot)? + 3 * slot,
        h2d_bytes_per_second: 1e9,
        d2h_bytes_per_second: 1e9,
        copy_engines: 2,
        disk_readers: 1,
        host_registration_bytes: u64::MAX,
        service: &service,
        reserves: &reserves,
        span_rows: 4,
        wave_rows: 2,
    };
    let capacity = capacity(&inputs, 0)?;
    assert_eq!(capacity.spare_blocks, 1, "the reserve floor");
    assert_eq!(capacity.host_blocks, 2);
    let admission = Admission {
        budget_bytes_per_token: 0,
    };
    let host = HostBlocks::new(3, usize::try_from(slot / 2)?)?;
    let (dir, catalogue) = staged(geometry)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let initial = initial_residency(&frequency(), &capacity.slots_per_layer, &geometry)?;
    let (mut residency, _report) = Residency::load(LoadInputs {
        geometry,
        capacity,
        admission,
        max_rows: 8,
        initial: &initial,
        host: Some(&host),
        catalogue: &catalogue,
        reader: &reader,
    })?;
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
    for event in 8..1_008u64 {
        residency.record_readers(&[slot0, slot1], event)?;
    }
    assert_eq!(residency.reclaim(slot0)?, [Some(7), Some(1_007)]);
    assert_eq!(residency.first_read(slot0)?, None);
    let error = residency
        .record_readers(&[slot0], 1_009)
        .unwrap_err()
        .to_string();
    assert!(error.contains("has no recorded copy to read"), "{error}");
    assert_eq!(
        residency.reclaim(slot1)?,
        [Some(7), Some(1_007)],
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
    for token in 0..4 {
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
    let peer_host = HostBlocks::new(8, usize::try_from(peer_slot / 2)?)?;
    let (peer_dir, peer_catalogue) = staged(peer_geom)?;
    let peer_reader = DiskReader::open(&peer_catalogue, peer_dir.path(), 1)?;
    let peer_initial = vec![vec![0, 1, 2], (0..8).collect()];
    let (mut peer_backed, _) = Residency::load(LoadInputs {
        geometry: peer_geom,
        capacity: peer_cap,
        admission: Admission {
            budget_bytes_per_token: peer_slot * 2,
        },
        max_rows: 8,
        initial: &peer_initial,
        host: Some(&peer_host),
        catalogue: &peer_catalogue,
        reader: &peer_reader,
    })?;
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

    println!(
        "PASS residency_complete_backing requests=2 tokens=4 borrow=2 d2h_bytes=0 spare_blocks=0 unique_union=true read_lease=true peer_swappable=true"
    );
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
    Ok(())
}

#[test]
fn admit_replay_does_not_evict_a_gpu_bank() -> Result<()> {
    let geometry = geometry();
    let capacity = replay_capacity(vec![2, 0], 2)?;
    let prefill = vec![
        vec![(0, 3), (0, 0), (1, 0), (1, 1)],
        vec![(0, 3), (0, 0), (1, 0), (1, 1)],
    ];
    let decode = vec![vec![(0, 0), (0, 3), (1, 0), (1, 0)]];
    let replay = replay_admit_on_miss(&geometry, &capacity, &prefill, &decode)?;
    assert_eq!(replay.gpu_hits, 1);
    assert_eq!(replay.file_hits, 1);
    assert_eq!(replay.host_hits, 2);
    assert_eq!(replay.admissions, 1);
    assert_eq!(replay.max_layer_admits, 1);
    Ok(())
}

#[test]
fn streamed_admission_keeps_a_reserved_source() -> Result<()> {
    let geometry = three_layers();
    let layout = bf16_layout(&geometry)?;
    let slot = layout.slot_bytes();
    let (capacity, admission) =
        crate::experts::plan::staging_capacity(geometry, layout, 1, 4 * slot, 12 * slot, 2)?;
    assert_eq!(capacity.slots_per_layer, vec![2, 0, 0]);
    assert_eq!(capacity.host_blocks, 4);
    let host = HostBlocks::new(
        capacity.host_blocks + capacity.spare_blocks,
        usize::try_from(slot / 2)?,
    )?;
    let (dir, catalogue) = staged(geometry)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let frequency = vec![vec![1.0; 8]; 3];
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    let (mut residency, _) = Residency::load(LoadInputs {
        geometry,
        capacity,
        admission,
        max_rows: 8,
        initial: &initial,
        host: Some(&host),
        catalogue: &catalogue,
        reader: &reader,
    })?;
    residency.begin_request(&frequency)?;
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
    assert!(residency.plan_streamed_admits(1, &reserved)?.is_empty());
    let rejected = residency
        .plan_streamed_admits_ignoring_reserve(1, &reserved)
        .unwrap_err()
        .to_string();
    let victim = (0..8u32)
        .find(|&expert| residency.host_block(1, expert).ok() == Some(reserved[0]))
        .context("reserved block has no host expert")?;
    ensure!(
        rejected.contains("reserved host source")
            && rejected.contains(&format!("layer 1 expert {victim} block {}", reserved[0])),
        "reserved-source error was {rejected}"
    );
    residency.set_host_admit(false);
    assert!(residency.plan_streamed_admits(1, &[])?.is_empty());
    residency.set_host_admit(true);
    let planned = residency.plan_streamed_admits(1, &[])?;
    assert_eq!(planned.len(), 1);
    assert_eq!(planned[0].expert, disk);
    assert_eq!(planned[0].victim, victim);
    assert_eq!(planned[0].block, reserved[0]);
    let host_before = (0..8u32)
        .filter(|&expert| {
            residency
                .ledger()
                .tier(1, expert)
                .is_ok_and(|tier| tier == Tier::Host)
        })
        .count();
    residency.commit_host_admit(planned[0])?;
    assert_eq!(residency.admit_copies(), 1);
    assert_eq!(residency.ledger().tier(1, disk)?, Tier::Host);
    assert_eq!(residency.ledger().tier(1, victim)?, Tier::Disk);
    assert_eq!(residency.host_block(1, disk)?, reserved[0]);
    assert_eq!(residency.host_block(1, victim)?, NO_BLOCK);
    let host_after = (0..8u32)
        .filter(|&expert| {
            residency
                .ledger()
                .tier(1, expert)
                .is_ok_and(|tier| tier == Tier::Host)
        })
        .count();
    assert_eq!(host_before, host_after);
    assert!(residency.finish_token()?.is_empty());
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
    let host = HostBlocks::new(
        capacity.host_blocks + capacity.spare_blocks,
        usize::try_from(slot / 2)?,
    )?;
    let (dir, catalogue) = staged(geometry)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let frequency = vec![vec![1.0; 8]; 3];
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
    let (mut residency, _) = Residency::load(LoadInputs {
        geometry,
        capacity,
        admission,
        max_rows: 8,
        initial: &initial,
        host: Some(&host),
        catalogue: &catalogue,
        reader: &reader,
    })?;
    residency.begin_request(&frequency)?;
    Ok((residency, dir))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cold_resident_read_precedes_pin_reuse_gpu() -> Result<()> {
    use crate::backend::cuda::{
        Device, copy,
        weights::{CohortStorage, ExpertStorage},
    };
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
                        crate::backend::cuda::launch_host_func(&device.upload, hold, data.cast())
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
fn resolve_failure_is_atomic_and_does_not_brick_runtime() -> Result<()> {
    let mut state = build(4, 1)?;
    state.begin_token()?;
    state.dispatch(0, &[route(0, 0, 2), route(0, 1, 3)])?;
    assert!(state.resolve(0, &[2, 3]).is_err());
    assert_eq!(state.ledger().tier(0, 2)?, Tier::Host);
    assert_eq!(state.ledger().tier(0, 3)?, Tier::Host);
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

#[test]
fn finish_token_drains_stamped_released_blocks_and_clears_victim_generation() -> Result<()> {
    let mut state = build(4, 1)?;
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
    Ok(())
}

#[test]
fn plan_streamed_admits_rejects_stale_tokens_and_promoted_experts() -> Result<()> {
    let (mut state, _dir) = open_streamed()?;
    let disk = (0..8u32)
        .find(|&expert| {
            state
                .ledger()
                .tier(1, expert)
                .is_ok_and(|tier| tier == Tier::Disk)
        })
        .context("layer 1 has no disk expert")?;
    state.begin_token()?;
    state.dispatch(1, &[route(0, 0, disk)])?;
    state.finish_token()?;
    state.freeze_prefill_rank()?;
    assert!(state.plan_streamed_admits(1, &[])?.is_empty());

    state.begin_token()?;
    assert!(state.plan_streamed_admits(1, &[])?.is_empty());
    state.dispatch(1, &[route(0, 0, disk)])?;
    let first = state.plan_streamed_admits(1, &[])?;
    assert_eq!(first.len(), 1);
    state.commit_host_admit(first[0])?;
    assert!(state.plan_streamed_admits(1, &[])?.is_empty());

    state.accumulate_prefill();
    assert!(state.commit_host_admit(first[0]).is_err());
    let mut resident_admit = first[0];
    resident_admit.layer = 0;
    assert!(state.commit_host_admit(resident_admit).is_err());
    Ok(())
}

#[test]
fn replay_and_load_guard_gpu0_layers_and_support_backed_or_surplus_plans() -> Result<()> {
    let geom = geometry();
    let mut bad_cap = replay_capacity(vec![2, 0], 2)?;
    bad_cap.gpu0_layers = 9;
    let decode = vec![vec![(0, 0), (0, 1), (1, 0), (1, 1)]];
    assert!(replay_admit_on_miss(&geom, &bad_cap, &[], &decode).is_err());

    let mut backed_cap = replay_capacity(vec![2, 2], 16)?;
    backed_cap.gpu0_layers = 2;
    let backed_replay = replay_admit_on_miss(&geom, &backed_cap, &[], &decode)?;
    assert_eq!(backed_replay.gpu_hits, 4);
    assert_eq!(backed_replay.file_hits, 0);

    let mut surplus_cap = replay_capacity(vec![2, 2], 14)?;
    surplus_cap.gpu0_layers = 2;
    let surplus_replay = replay_admit_on_miss(&geom, &surplus_cap, &[], &decode)?;
    assert_eq!(surplus_replay.gpu_hits, 4);
    Ok(())
}

#[test]
fn lease_is_atomic_on_error_and_dispatch_handles_non_sequential_choices() -> Result<()> {
    let (mut streamed, _dir) = open_streamed()?;
    streamed.begin_token()?;
    streamed.dispatch(1, &[route(1, 3, 5), route(0, 0, 3)])?;
    assert!(streamed.lease(1, &[3, 99], 4).is_err());
    assert_eq!(streamed.generation(1, 3)?, 0);
    let leased = streamed.lease(1, &[3, 5], 2)?;
    assert_eq!(leased.iter().map(|l| l.expert).collect::<Vec<_>>(), [3, 5]);
    assert!(streamed.generation(1, 3)? > 0);
    streamed.finish_token()?;

    let mut res = build(4, 1)?;
    res.begin_token()?;
    res.dispatch(0, &[route(1, 3, 1), route(0, 0, 0)])?;
    assert!(res.resolve(0, &[0, 1])?.is_empty());
    res.finish_token()?;
    Ok(())
}
