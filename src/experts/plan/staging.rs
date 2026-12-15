use super::*;

/// Maximum live rows whose distinct routes fit the least-populated layer.
pub fn staging_rows(
    geometry: ExpertGeometry,
    max_rows: u32,
    slot_bytes: u64,
    device_bytes: u64,
) -> Result<u32> {
    ensure!(
        max_rows > 0
            && geometry.layers > 0
            && geometry.experts > 0
            && geometry.top_k > 0
            && slot_bytes > 0,
        "zero native staging row extent"
    );
    let per_layer =
        (device_bytes / slot_bytes / u64::from(geometry.layers)).min(u64::from(geometry.experts));
    if per_layer == u64::from(geometry.experts) {
        return Ok(max_rows);
    }
    let rows = u64::from(max_rows).min(per_layer / u64::from(geometry.top_k));
    ensure!(
        rows > 0,
        "native GPU capacity cannot hold one complete routed row per layer"
    );
    Ok(rows as u32)
}

/// Native storage capacity with GPU-only arithmetic and one layer of live swaps.
pub fn staging_capacity(
    geometry: ExpertGeometry,
    layout: crate::experts::catalogue::ExpertLayout,
    rows: u32,
    device_bytes: u64,
    host_bytes: u64,
    copy_engines: u32,
) -> Result<(Capacity, Admission)> {
    staging_capacity_ring(
        geometry,
        layout,
        rows,
        device_bytes,
        host_bytes,
        copy_engines,
        (copy_engines.min(2), 0),
    )
}

/// `disk_ring` is `(depth, registered slot bytes)`. Depth at `min(copy_engines, 2)` adds no ring bytes.
pub fn staging_capacity_ring(
    geometry: ExpertGeometry,
    layout: crate::experts::catalogue::ExpertLayout,
    rows: u32,
    device_bytes: u64,
    host_bytes: u64,
    copy_engines: u32,
    disk_ring: (u32, u64),
) -> Result<(Capacity, Admission)> {
    native_staging_capacity(
        geometry,
        layout,
        rows,
        device_bytes,
        host_bytes,
        (copy_engines, disk_ring.0, disk_ring.1),
        (false, 0, false),
    )
}

/// Host bytes of the copy stages and of the disk ring of native staging: three slots a copy engine
/// and the ring slots past `min(copy_engines, 2)`, each `ring_slot_bytes`.
pub fn native_copy_stage_bytes(slot_bytes: u64, copy: (u32, u32, u64)) -> Result<u64> {
    let (copy_engines, disk_depth, ring_slot_bytes) = copy;
    let copies = u64::from(copy_engines.min(2));
    let depth = u64::from(disk_depth);
    ensure!(depth >= 1, "disk ring depth is zero");
    let extra = depth.saturating_sub(copies);
    ensure!(
        extra == 0 || ring_slot_bytes > 0,
        "disk ring slot bytes are zero at depth {disk_depth}"
    );
    let added = extra
        .checked_mul(ring_slot_bytes)
        .context("disk ring reserve overflow")?;
    (3 * copies)
        .checked_mul(slot_bytes)
        .context("native copy stage bytes overflow")?
        .checked_add(added)
        .context("native copy stage bytes overflow")
}

/// The least the native staging takes for `rows` live rows: one wave of `live` device slots, and
/// on the host the copy stages, `live` swap blocks and one host block. `live` is `rows x top_k`
/// routes, at most the experts of a layer. Returns the device bytes and the host bytes.
pub fn native_staging_floor(
    geometry: ExpertGeometry,
    slot_bytes: u64,
    rows: u32,
    copy: (u32, u32, u64),
) -> Result<(u64, u64)> {
    ensure!(
        rows > 0 && geometry.layers > 0 && geometry.experts > 0 && geometry.top_k > 0,
        "zero native staging extent"
    );
    ensure!(slot_bytes > 0, "zero native slot bytes");
    let live = u64::from(
        rows.checked_mul(geometry.top_k)
            .context("native live route count overflow")?
            .min(geometry.experts),
    );
    let host = native_copy_stage_bytes(slot_bytes, copy)?
        .checked_add(
            (live + 1)
                .checked_mul(slot_bytes)
                .context("native host floor overflow")?,
        )
        .context("native staging floor overflow")?;
    Ok((live * slot_bytes, host))
}

/// Device bytes and host bytes for [`staging_capacity_ring`] on one memory pool of host and
/// device. `pool_budget` is what the engine's budget of the pool holds after its earlier charges,
/// the reading of `Device::pool_memory`, when the engine keeps one; without it `device_room`, what
/// the device side takes beyond its reserve, bounds the staging. Device slots take it first: on
/// one pool a host block costs what a device slot costs and is copied at every visit, so the host
/// tier keeps the copy stages,
/// the `live` swap blocks and one host block, and the copy stages alone when every expert is
/// resident. The two results sum to the budget the staging got.
pub fn one_pool_staging_bytes(
    geometry: ExpertGeometry,
    slot_bytes: u64,
    rows: u32,
    pool_budget: Option<u64>,
    device_room: u64,
    copy: (u32, u32, u64),
) -> Result<(u64, u64)> {
    ensure!(
        geometry.layers > 0 && geometry.experts > 0,
        "zero native staging extent"
    );
    ensure!(slot_bytes > 0, "zero native slot bytes");
    let staging = pool_budget.unwrap_or(device_room);
    let (device_floor, host_floor) = native_staging_floor(geometry, slot_bytes, rows, copy)?;
    let stages = native_copy_stage_bytes(slot_bytes, copy)?;
    let resident = u64::from(geometry.layers)
        .checked_mul(u64::from(geometry.experts))
        .and_then(|experts| experts.checked_mul(slot_bytes))
        .and_then(|bytes| bytes.checked_add(stages))
        .context("native resident extent overflow")?;
    if staging >= resident {
        return Ok((staging - stages, stages));
    }
    let floor = device_floor
        .checked_add(host_floor)
        .context("native staging floor overflow")?;
    ensure!(
        staging >= floor,
        "native staging budget {staging} B cannot hold one wave and its copy stages: needs {floor} B"
    );
    Ok((staging - host_floor, host_floor))
}

pub fn joint_staging_capacity(
    geometry: [ExpertGeometry; 2],
    layout: crate::experts::catalogue::ExpertLayout,
    rows: [u32; 2],
    device_bytes: u64,
    host_bytes: u64,
    copy_engines: u32,
    disk_rings: [(u32, u64); 2],
) -> Result<[(Capacity, Admission); 2]> {
    ensure!(
        geometry[0].hidden == geometry[1].hidden
            && geometry[0].intermediate == geometry[1].intermediate,
        "joint expert tensor geometry differs"
    );
    let slot = layout.slot_bytes();
    ensure!(slot > 0, "zero joint expert slot bytes");
    let mut live = [0; 2];
    for i in 0..2 {
        ensure!(
            rows[i] > 0
                && geometry[i].layers > 0
                && geometry[i].experts > 0
                && geometry[i].top_k > 0,
            "empty joint geometry"
        );
        live[i] = rows[i]
            .checked_mul(geometry[i].top_k)
            .context("joint live union overflow")?
            .min(geometry[i].experts);
    }
    ensure!(live[0] >= live[1], "draft live union exceeds target pool");
    let copies = u64::from(copy_engines.min(2));
    let mut minimum = [0u64; 2];
    let mut host_io = [0u64; 2];
    for i in 0..2 {
        let (depth, ring) = disk_rings[i];
        ensure!(depth > 0, "joint disk ring depth is zero");
        let added = u64::from(depth).saturating_sub(copies);
        ensure!(added == 0 || ring > 0, "joint disk ring slot is zero");
        let ring_bytes = added
            .checked_mul(ring)
            .context("joint disk ring reserve overflow")?;
        host_io[i] = (3 * copies)
            .checked_mul(slot)
            .and_then(|bytes| bytes.checked_add(ring_bytes))
            .context("joint native host io overflow")?;
        minimum[i] = (u64::from(live[i]) + 1)
            .checked_mul(slot)
            .and_then(|bytes| bytes.checked_add(host_io[i]))
            .context("joint native host minimum overflow")?;
    }
    let remaining = host_bytes
        .checked_sub(minimum[0])
        .and_then(|n| n.checked_sub(minimum[1]))
        .context("joint native host budget cannot hold bounded copy and swap stages")?;
    let experts = geometry.map(|g| u64::from(g.layers) * u64::from(g.experts));
    let total_experts = u128::from(experts[0]) + u128::from(experts[1]);
    let mut extra_draft = ((u128::from(remaining) * u128::from(experts[1])) / total_experts) as u64;
    let draft_max_host = experts[1]
        .checked_mul(slot)
        .and_then(|b| b.checked_add(host_io[1]))
        .unwrap_or(u64::MAX)
        .max(minimum[1]);
    let available = device_bytes / slot;
    let target_non_gpu = if available >= experts[0].saturating_add(u64::from(live[1]))
        && staged_waves(geometry[0], live[0], available)? == geometry[0].layers
    {
        0
    } else {
        let min_banks = (available / u64::from(live[0])).saturating_sub(1);
        let conservative_target_slots =
            min_banks.saturating_mul(u64::from(live[0])).min(experts[0]);
        experts[0] - conservative_target_slots
    };
    let target_max_host = if target_non_gpu == 0 {
        minimum[0]
    } else {
        target_non_gpu
            .checked_add(u64::from(live[0]))
            .and_then(|b| b.checked_mul(slot))
            .and_then(|b| b.checked_add(host_io[0]))
            .unwrap_or(u64::MAX)
            .max(minimum[0])
    };
    let draft_cap = draft_max_host.saturating_sub(minimum[1]);
    let target_cap = target_max_host.saturating_sub(minimum[0]);
    if extra_draft > draft_cap {
        extra_draft = draft_cap;
    } else if remaining - extra_draft > target_cap {
        extra_draft = (remaining - target_cap).min(draft_cap);
    }
    let draft_host = minimum[1]
        .checked_add(extra_draft)
        .context("joint draft host budget overflow")?;
    let target_plan = native_staging_capacity(
        geometry[0],
        layout.clone(),
        rows[0],
        device_bytes,
        host_bytes - draft_host,
        (copy_engines, disk_rings[0].0, disk_rings[0].1),
        (false, live[1], false),
    )?;
    ensure!(
        target_plan.0.prefill_staging_slots >= live[1],
        "joint target plan has no reusable draft pool"
    );
    let (mut draft_plan, admission) = native_staging_capacity(
        geometry[1],
        layout,
        rows[1],
        u64::from(live[1])
            .checked_mul(slot)
            .context("joint draft device pool overflow")?,
        draft_host,
        (copy_engines, disk_rings[1].0, disk_rings[1].1),
        (false, 0, true),
    )?;
    ensure!(
        draft_plan.slots_total() == 0 && draft_plan.prefill_staging_slots == live[1],
        "joint draft plan allocated a resident bank"
    );
    draft_plan.device_expert_bytes = 0;
    draft_plan.prefill_staging_slots = 0;
    Ok([target_plan, (draft_plan, admission)])
}

/// Cohort disk reader ring depth derived from `std::thread::available_parallelism()`,
/// clamped to `[2, 8]` when the disk tier is active and `2` otherwise.
pub fn cohort_disk_ring_slots(has_disk: bool) -> u32 {
    if !has_disk {
        return 2;
    }
    let cpus = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(2);
    u32::try_from(cpus.clamp(2, 8)).unwrap_or(8)
}

/// Expert cohorts retain the whole block's FP32 routes and bounded native slots.
pub fn cohort_capacity(
    geometry: ExpertGeometry,
    layout: crate::experts::catalogue::ExpertLayout,
    rows: u32,
    device_bytes: u64,
    host_bytes: u64,
    copy_engines: u32,
    staging_slots_max: u32,
) -> Result<(Capacity, Admission)> {
    cohort_capacity_with_ring(
        geometry,
        layout,
        rows,
        (device_bytes, host_bytes),
        staging_slots_max,
        (copy_engines, copy_engines.min(2), 0),
    )
}

fn cohort_capacity_with_ring(
    geometry: ExpertGeometry,
    layout: crate::experts::catalogue::ExpertLayout,
    rows: u32,
    budgets: (u64, u64),
    staging_slots_max: u32,
    copy: (u32, u32, u64),
) -> Result<(Capacity, Admission)> {
    let (device_bytes, host_bytes) = budgets;
    let slot = layout.slot_bytes();
    ensure!(
        slot > 0 && geometry.layers > 0 && geometry.experts > 0,
        "empty cohort geometry"
    );
    let available = device_bytes / slot;
    let complete = u64::from(geometry.layers) * u64::from(geometry.experts);
    // Below one slot per layer the plan keeps zero resident experts and
    // staging only; an empty device errors.
    let staging = if available >= complete {
        0
    } else {
        let share = if available / (u64::from(geometry.layers) + 1) > 0 {
            available / (u64::from(geometry.layers) + 1)
        } else {
            available
        };
        share
            .min(u64::from(rows) * u64::from(geometry.top_k))
            .min(u64::from(geometry.experts))
            .min(u64::from(staging_slots_max))
    };
    ensure!(
        available >= complete || staging > 0,
        "cohort staging cannot fit"
    );
    let (mut capacity, admission) = native_staging_capacity(
        geometry,
        layout,
        rows,
        device_bytes - staging * slot,
        host_bytes,
        copy,
        (true, 0, false),
    )?;
    capacity.prefill_staging_slots = u32::try_from(staging)?;
    capacity.device_expert_bytes = device_bytes;
    let total_device_bytes = u64::from(capacity.slots_total())
        .checked_add(u64::from(capacity.prefill_staging_slots))
        .and_then(|n| n.checked_mul(slot))
        .context("cohort device bytes overflow")?;
    ensure!(
        total_device_bytes <= device_bytes,
        "cohort resident and staging slots exceed VRAM"
    );
    let admission = if capacity.slots_total() == 0 && capacity.disk_bytes > 0 {
        // Disk slots use the absolute index within a wave, including preceding host hits.
        let writable = capacity
            .prefill_staging_slots
            .min(capacity.host_blocks.saturating_sub(1).max(1));
        let bytes = u64::from(writable)
            .checked_mul(slot)
            .context("cohort write reserve overflow")?;
        capacity.host_blocks = capacity
            .host_blocks
            .checked_sub(writable)
            .context("cohort wave exceeds host blocks")?;
        capacity.spare_blocks = writable;
        capacity.prefill_staging_slots = writable;
        capacity.disk_bytes = capacity
            .disk_bytes
            .checked_add(bytes)
            .context("cohort disk extent overflow")?;
        Admission {
            budget_bytes_per_token: bytes,
        }
    } else {
        admission
    };
    Ok((capacity, admission))
}

fn native_staging_capacity(
    geometry: ExpertGeometry,
    layout: crate::experts::catalogue::ExpertLayout,
    rows: u32,
    device_bytes: u64,
    host_bytes: u64,
    copy: (u32, u32, u64),
    strategy: (bool, u32, bool),
) -> Result<(Capacity, Admission)> {
    let (copy_engines, disk_depth, ring_slot_bytes) = copy;
    let (cohorts, minimum_pool, pool_only) = strategy;
    ensure!(
        rows > 0 && geometry.layers > 0 && geometry.experts > 0 && geometry.top_k > 0,
        "zero native staging extent"
    );
    ensure!(copy_engines > 0, "native staging has no copy engine");
    let mut live = rows
        .checked_mul(geometry.top_k)
        .context("native live route count overflow")?
        .min(geometry.experts);
    let slot = layout.slot_bytes();
    ensure!(slot > 0, "zero native slot bytes");
    let total = u64::from(geometry.layers) * u64::from(geometry.experts);
    let mut slots = (device_bytes / slot).min(total);
    let mut slots_per_layer = equal_slots(slots, geometry.layers)?;
    let mut pool = 0u32;
    if pool_only {
        ensure!(
            device_bytes / slot >= u64::from(live),
            "native staging holds {} slots; one wave needs {live}",
            device_bytes / slot
        );
        slots = 0;
        slots_per_layer = vec![0; geometry.layers as usize];
        pool = live;
    } else if !cohorts {
        let waves = staged_waves(geometry, live, device_bytes / slot)?;
        if waves < geometry.layers {
            let resident = waves - 1;
            slots = u64::from(resident) * u64::from(live);
            slots_per_layer = (0..geometry.layers)
                .map(|layer| if layer < resident { live } else { 0 })
                .collect();
            pool = live;
        }
    }
    if minimum_pool > pool {
        ensure!(
            !cohorts && minimum_pool <= live,
            "joint pool exceeds live target bound"
        );
        pool = minimum_pool;
        let available = device_bytes / slot;
        slots = available
            .checked_sub(u64::from(pool))
            .context("joint native pool exceeds device budget")?
            .min(total);
        slots_per_layer = equal_slots(slots, geometry.layers)?;
        if slots_per_layer.iter().any(|&count| count < live) {
            pool = live;
            let banks = (available / u64::from(live)).min(u64::from(geometry.layers));
            ensure!(banks > 0, "joint native pool cannot fit a live union");
            slots = (banks - 1) * u64::from(live);
            slots_per_layer = (0..geometry.layers)
                .map(|layer| {
                    if u64::from(layer) < banks - 1 {
                        live
                    } else {
                        0
                    }
                })
                .collect();
        }
    }
    if cohorts {
        let fewest = *slots_per_layer
            .iter()
            .min()
            .context("empty cohort layers")?;
        if fewest == 0 {
            // Below one slot per layer the plan runs zero resident experts;
            // leftover device slots stay unused.
            slots = 0;
            slots_per_layer = equal_slots(0, geometry.layers)?;
            live = 0;
        } else {
            live = live.min(fewest);
        }
        ensure!(
            live > 0 || slots == 0,
            "native cohort capacity cannot hold one expert per layer"
        );
    }
    ensure!(
        slots_per_layer
            .iter()
            .all(|&n| n >= live || (pool > 0 && n == 0)),
        "native GPU slots cannot hold {live} distinct routes per layer"
    );

    let copies = copy_engines.min(2);
    let host_io = native_copy_stage_bytes(slot, (copy_engines, disk_depth, ring_slot_bytes))?;
    let host_expert_bytes = host_bytes
        .checked_sub(host_io)
        .with_context(|| {
            format!(
                "native host budget cannot hold copy stages: host_bytes={host_bytes} slot={slot} copies={copies} required={host_io}"
            )
        })?;
    let non_gpu = total - slots;
    let (host_blocks, spare_blocks) = if non_gpu == 0 {
        (0, 0)
    } else {
        let blocks = host_expert_bytes / slot;
        if slots == 0 && blocks >= total {
            (u32::try_from(total)?, 0)
        } else {
            ensure!(
                blocks > u64::from(live),
                "native host budget cannot hold {live} live swaps and a host expert"
            );
            (
                u32::try_from((blocks - u64::from(live)).min(non_gpu))?,
                live,
            )
        }
    };
    let disk_bytes = (non_gpu - u64::from(host_blocks))
        .checked_mul(slot)
        .context("native disk extent overflow")?;
    let admission = Admission {
        budget_bytes_per_token: u64::from(spare_blocks) * slot,
    };
    Ok((
        Capacity {
            layout,
            span_rows: rows,
            wave_rows: rows,
            device_expert_bytes: device_bytes,
            peer_expert_bytes: 0,
            host_expert_bytes,
            gpu0_layers: geometry.layers,
            slots_per_layer,
            host_blocks,
            spare_blocks,
            disk_bytes,
            worker_count: 0,
            disk_workers: 0,
            prefill_staging_slots: pool,
            pinned: false,
        },
        admission,
    ))
}

/// Layer waves of `live` slots staged at once: every layer when the budget holds them, else the
/// budget's whole waves, of which one is the pool shared by the layers without resident slots.
pub(super) fn staged_waves(geometry: ExpertGeometry, live: u32, budget_slots: u64) -> Result<u32> {
    ensure!(live > 0, "zero live routes per layer");
    let fit = budget_slots / u64::from(live);
    #[cfg(test)]
    let fit = forced_waves(fit);
    ensure!(
        fit >= 1,
        "native staging holds {budget_slots} slots; one wave needs {live}"
    );
    u32::try_from(fit.min(u64::from(geometry.layers))).context("staged wave count")
}

#[cfg(test)]
std::thread_local! {
    pub static FORCED_WAVES: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    static PINNED_HOST_BLOCKS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub fn pin_host_blocks(blocks: Option<u32>) {
    PINNED_HOST_BLOCKS.with(|pin| pin.set(blocks));
}

#[cfg(test)]
pub fn pinned_host_blocks() -> Option<u32> {
    PINNED_HOST_BLOCKS.with(|pin| pin.get())
}

#[cfg(test)]
fn forced_waves(fit: u64) -> u64 {
    FORCED_WAVES.with(|forced| forced.get().unwrap_or(fit))
}

/// Setup topology and exact workspace reservations for one layer-major block.
#[derive(Clone, Copy, Debug)]
pub struct BlockResources {
    /// Device bytes the tiers, the work and the dense weights may take, counted from this call.
    pub device_free_bytes: u64,
    /// Device bytes already placed among the work and the dense weights this planner counts; they
    /// are credited against those counts, at most up to them.
    pub device_placed_bytes: u64,
    pub host_available_bytes: u64,
    pub device_work_bytes: u64,
    pub host_work_bytes: u64,
    pub compute_units: u32,
    pub copy_engines: u32,
    pub rows: u32,
    pub staging_slots_max: u32,
}

#[derive(Debug)]
pub struct BlockResidency {
    pub dense: crate::generate::prefill::DensePlacement,
    pub experts: Capacity,
    pub admission: Admission,
    pub global_dense_bytes: u64,
    pub device_fixed_bytes: u64,
    pub host_fixed_bytes: u64,
    pub minimum_cohort: u32,
}

impl BlockResidency {
    pub fn new(
        spec: &crate::model_spec::ModelSpec,
        manifest: &crate::format::checkpoint::TensorManifest,
        resources: BlockResources,
    ) -> Result<Self> {
        use crate::experts::catalogue::ExpertLayout;
        let geometry = ExpertGeometry::from_model(spec)?;
        let layout = ExpertLayout::new(
            spec.expert_format.context("block expert format missing")?,
            &geometry,
        )?;
        let mut layers = vec![0usize; geometry.layers as usize];
        let (mut global_dense_bytes, mut experts) = (0u64, 0u64);
        for entry in manifest.entries.values().filter(|entry| entry.load) {
            if entry.is_routed_expert() {
                experts = experts
                    .checked_add(entry.bytes as u64)
                    .context("block expert bytes overflow")?;
            } else if let Some(layer) = entry.layer {
                let index = layer
                    .checked_sub(geometry.first_layer)
                    .context("block dense layer before expert layers")?
                    as usize;
                let total = layers
                    .get_mut(index)
                    .context("block dense layer outside geometry")?;
                *total = total
                    .checked_add(entry.bytes)
                    .context("block dense layer bytes overflow")?;
            } else {
                global_dense_bytes = global_dense_bytes
                    .checked_add(entry.bytes as u64)
                    .context("block global dense bytes overflow")?;
            }
        }
        let slot = layout.slot_bytes();
        let expected_expert_bytes = u64::from(geometry.layers)
            .checked_mul(u64::from(geometry.experts))
            .and_then(|n| n.checked_mul(slot))
            .context("block expected expert bytes overflow")?;
        ensure!(
            experts == expected_expert_bytes,
            "block manifest expert bytes differ from native geometry: {experts} vs {expected_expert_bytes} (layers {}, experts {}, slot {slot}, routed entries {})",
            geometry.layers,
            geometry.experts,
            manifest
                .entries
                .values()
                .filter(|entry| entry.load && entry.is_routed_expert())
                .count()
        );
        ensure!(
            resources.compute_units > 0 && resources.copy_engines > 0 && resources.rows > 0,
            "block setup topology/rows missing"
        );
        let blocks_per_expert = geometry
            .intermediate
            .checked_mul(2)
            .context("block expert output overflow")?
            .div_ceil(16);
        let minimum_cohort = resources
            .compute_units
            .div_ceil(blocks_per_expert)
            .max(1)
            .min(geometry.experts);
        let device_fixed_bytes = resources
            .device_work_bytes
            .checked_add(global_dense_bytes)
            .context("block device fixed overflow")?;
        let placed_work = resources.device_placed_bytes.min(device_fixed_bytes);
        let device = resources
            .device_free_bytes
            .checked_add(placed_work)
            .and_then(|n| n.checked_sub(device_fixed_bytes))
            .context("block global tensors and work exceed VRAM")?;
        let host = resources
            .host_available_bytes
            .checked_sub(resources.host_work_bytes)
            .context("block host work exceeds available RAM")?;
        let min_staging = if minimum_cohort >= geometry.experts {
            0
        } else {
            u64::from(minimum_cohort)
                .min(u64::from(resources.rows).saturating_mul(u64::from(geometry.top_k)))
                .min(u64::from(resources.staging_slots_max))
        };
        let minimum_slots = u64::from(minimum_cohort)
            .checked_mul(u64::from(geometry.layers))
            .and_then(|n| n.checked_add(min_staging))
            .and_then(|n| n.checked_mul(slot))
            .context("block minimum expert slots overflow")?;
        let dense_budget = device
            .checked_sub(minimum_slots)
            .context("block minimum expert cohort exceeds VRAM")?;
        let max_cohort = (device / slot / u64::from(geometry.layers))
            .min(u64::from(resources.rows) * u64::from(geometry.top_k))
            .min(u64::from(geometry.experts));
        let host_io = (3 * u64::from(resources.copy_engines.min(2)))
            .checked_mul(slot)
            .context("block host io overflow")?;
        let host_stage = (max_cohort + 1)
            .checked_mul(slot)
            .and_then(|n| n.checked_add(host_io))
            .context("block host staging overflow")?;
        let host_dense_budget = host
            .checked_sub(host_stage)
            .context("block host staging exceeds available RAM")?;
        // Dense bytes already on the device are part of the dense placement's device budget.
        let placed_dense = resources.device_placed_bytes.saturating_sub(placed_work);
        let dense = crate::generate::prefill::DensePlacement::new(
            &layers,
            None,
            usize::try_from(
                dense_budget
                    .checked_add(placed_dense)
                    .context("block dense device budget overflow")?,
            )?,
            usize::try_from(host_dense_budget)?,
        )?;
        let dense_device = (dense.slot_bytes as u64)
            .checked_mul(2)
            .and_then(|n| n.checked_add(dense.resident_bytes as u64))
            .context("block dense device bytes overflow")?;
        let placed_dense = placed_dense.min(dense_device);
        let device_experts = device
            .checked_add(placed_dense)
            .and_then(|n| n.checked_sub(dense_device))
            .context("block dense placement exceeds VRAM")?;
        let host_experts = host
            .checked_sub(dense.host_bytes as u64)
            .context("block dense placement exceeds RAM")?;
        let base_depth = resources.copy_engines.min(2);
        let (mut experts, mut admission) = cohort_capacity_with_ring(
            geometry,
            layout.clone(),
            resources.rows,
            (device_experts, host_experts),
            resources.staging_slots_max,
            (resources.copy_engines, base_depth, 0),
        )?;
        let ring_slot = crate::experts::disk::ring_slot_bytes(&layout, 4096)?;
        let target_depth = cohort_disk_ring_slots(experts.disk_bytes > 0).max(base_depth);
        let mut chosen_depth = base_depth;
        if target_depth > base_depth {
            for depth in (base_depth + 1..=target_depth).rev() {
                if let Ok((planned, planned_admission)) = cohort_capacity_with_ring(
                    geometry,
                    layout.clone(),
                    resources.rows,
                    (device_experts, host_experts),
                    resources.staging_slots_max,
                    (resources.copy_engines, depth, ring_slot),
                ) {
                    experts = planned;
                    admission = planned_admission;
                    chosen_depth = depth;
                    break;
                }
            }
        }
        experts.disk_workers = chosen_depth;
        ensure!(
            experts.slots_per_layer.iter().all(|&n| n >= minimum_cohort)
                || experts.slots_per_layer.iter().all(|&n| n == 0),
            "block cohort below derived launch coverage"
        );
        let host_io =
            native_copy_stage_bytes(slot, (resources.copy_engines, chosen_depth, ring_slot))?;
        let host_fixed_bytes = resources
            .host_work_bytes
            .checked_add(host_io)
            .context("block host fixed bytes overflow")?;
        Ok(Self {
            dense,
            experts,
            admission,
            global_dense_bytes,
            device_fixed_bytes,
            host_fixed_bytes,
            minimum_cohort,
        })
    }
}

/// One-pool staging budget after the 1/16 reserve and non-staged workspace bytes.
pub fn one_pool_staging_budget(
    free: usize,
    total: usize,
    planned_transient_bytes: usize,
    staging_reserved_bytes: usize,
) -> Result<u64> {
    let workspace_only = planned_transient_bytes
        .checked_sub(staging_reserved_bytes)
        .context("native GLM workspace transient underflow")?;
    u64::try_from(
        free.checked_sub(total / 16)
            .and_then(|bytes| bytes.checked_sub(workspace_only))
            .context("native GLM pool budget underflow")?,
    )
    .context("native GLM pool budget exceeds 64 bits")
}
