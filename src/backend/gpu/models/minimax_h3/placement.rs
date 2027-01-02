use super::{
    budget_fill::{
        DenseTier, FillCast, H3Budget, OwnedRead, ResidentRingRequest, ResidentRingSpec,
        fill_in_flight, pinned_host_reserve, plan_resident_ring, run_resident_ring,
        used_dense_slots, weight_fill_cast,
    },
    launch::pointer,
    platform::{finish_fp16_store_at, prepare_fp16_store_at},
    storage::{
        BlockLinear, BlockWeights, BoundFfn, LINEAR_ROLES, MatrixLayout, Source, factor_shape,
        low_rank_overread, matrix, matrix_layout,
    },
};
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaModule;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::Device;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::weights::dequantizes;
use crate::backend::gpu::weights::device_slot_bytes;
use crate::format::checkpoint::TensorManifest;
use crate::generate::prefill::{DensePlacement, DenseStage};
use crate::models::minimax_h3::H3Spec;
use crate::models::minimax_h3::LinearStorage;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::Dtype;
use std::{collections::BTreeMap, sync::Arc};

/// Transformer-block placement: `Derived` from the sensed VRAM and host budgets; the gates also force `Streamed` (no
/// block resident: two device slots, host tier from the sensed host budget, rest disk) and `StreamedDisk` (every block
/// from disk).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    Derived,
    #[cfg(test)]
    Streamed,
    #[cfg(test)]
    StreamedDisk,
}

#[cfg(test)]
impl Placement {
    /// `FF_H3_PLACEMENT` = `derived`, `streamed` or `streamed-disk`.
    pub(crate) fn from_env() -> Result<Self> {
        match std::env::var("FF_H3_PLACEMENT").as_deref() {
            Ok("derived") => Ok(Self::Derived),
            Ok("streamed") => Ok(Self::Streamed),
            Ok("streamed-disk") => Ok(Self::StreamedDisk),
            other => anyhow::bail!(
                "FF_H3_PLACEMENT must be derived, streamed or streamed-disk: {other:?}"
            ),
        }
    }
}

pub(super) fn place_projection(
    s: &Arc<CudaStream>,
    kernel: &CudaFunction,
    source: &CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    dst: &CudaSlice<bf16>,
    [rows, prefix, first, second]: [usize; 4],
    store: (bool, &Arc<CudaModule>),
) -> Result<()> {
    let width = bias.len();
    ensure!(
        width > 0 && prefix <= rows && rows > 0 && rows <= source.len() / width,
        "projection source extent"
    );
    let capacity = dst.len() / width;
    ensure!(
        first.checked_add(prefix).is_some_and(|end| end <= second)
            && second
                .checked_add(rows - prefix)
                .is_some_and(|end| end <= capacity),
        "projection destination spans"
    );
    prepare_fp16_store_at(store.0, s, store.1, "vision_ops")?;
    unsafe {
        s.launch_builder(kernel)
            .arg(&pointer(source, s))
            .arg(&pointer(bias, s))
            .arg(&pointer(dst, s))
            .arg(&u32::try_from(width)?)
            .arg(&u32::try_from(rows)?)
            .arg(&u32::try_from(prefix)?)
            .arg(&u32::try_from(first)?)
            .arg(&u32::try_from(second)?)
            .launch(flat(rows * width.div_ceil(2)))?;
    }
    finish_fp16_store_at(store.0, s, store.1, "input projection")
}

/// manifest's dense linears.
/// Device and source bytes of every block, plus its staging and transfer workspace.
pub(in crate::backend::gpu::models) struct DenseSizing {
    pub(super) layers: Vec<usize>,
    pub(super) source_layers: Vec<usize>,
    pub(super) fill_largest: Vec<usize>,
    pub(super) fill_workers: usize,
    pub(super) largest: usize,
    pub(super) staging: usize,
    pub(super) native: bool,
    pub(super) transient: usize,
}

/// Sizing of a manifest's dense linears: a dequantized entry's device slot holds its BF16 tile, a pass-through
/// entry's holds its stored bytes, and a stored type with no device path is an error.
pub(super) fn dense_sizing(
    dir: &std::path::Path,
    manifest: &TensorManifest,
    layers: usize,
    fp16: bool,
) -> Result<DenseSizing> {
    let mut device_layers = vec![0usize; layers];
    let mut source_layers = vec![0usize; layers];
    let mut fill_largest = vec![0usize; layers];
    let mut dequant_layer = vec![false; layers];
    let mut shards = std::collections::BTreeSet::new();
    let mut tensors = 0usize;
    let mut largest = 0usize;
    for (name, entry) in &manifest.entries {
        if let Some(layer) = entry.layer
            && entry.load
            && entry.shape.len() == 2
        {
            let device_bytes = device_slot_bytes(name, entry)?;
            let index = layer as usize;
            device_layers[index] += device_bytes;
            source_layers[index] += entry.bytes;
            fill_largest[index] = fill_largest[index].max(entry.bytes);
            shards.insert(entry.shard.as_str());
            tensors += 1;
            largest = largest.max(device_bytes);
            if dequantizes(entry.quant, fp16) {
                dequant_layer[index] = true;
            }
        }
    }
    let align = usize::try_from(crate::experts::disk::directory_alignment(dir)?)?;
    for bytes in &mut fill_largest {
        if *bytes > 0 {
            *bytes = super::budget_fill::fill_window_bytes(*bytes, align)?;
        }
    }
    let fill_workers = if tensors > 0 {
        fill_in_flight(shards.len(), tensors)
    } else {
        0
    };
    let staging = dequant_layer
        .iter()
        .zip(&source_layers)
        .filter_map(|(dequant, source)| dequant.then_some(*source))
        .max()
        .unwrap_or(0);
    let transient = manifest
        .entries
        .iter()
        .filter(|(_, entry)| entry.load && dequantizes(entry.quant, fp16))
        .map(|(_, entry)| entry.bytes)
        .max()
        .unwrap_or(0);
    Ok(DenseSizing {
        native: staging == 0 && !fp16,
        layers: device_layers,
        source_layers,
        fill_largest,
        fill_workers,
        largest,
        staging,
        transient,
    })
}

/// Bytes the dense placer read at setup: device free and total, the owned reserve, the largest matrix,
/// and remaining host bytes before pinned-page metadata overhead.
#[derive(Clone, Copy)]
pub(super) struct PlacementFacts {
    pub(super) free_bytes: usize,
    pub(super) total_bytes: usize,
    pub(super) owned_bytes: usize,
    pub(super) largest_bytes: usize,
    pub(super) host_available_bytes: Option<usize>,
    pub(super) device_budget: usize,
    pub(super) host_budget: usize,
}

/// Host bytes a dense placement charges: its host tier, the staging of the readers its disk
/// layers spawn, and the pinned-page metadata of both. No charge without a slot. `slot_bytes` is
/// what one supply slot of a reader holds: the device block, or the published bytes of the largest
/// disk layer where a wider source is narrowed on the way to the device.
pub(super) fn dense_host_charge(
    plan: &crate::generate::prefill::DensePlacement,
    (largest, supply_workers, slot_bytes): (usize, usize, usize),
) -> Result<usize> {
    if plan.slot_bytes == 0 {
        return Ok(0);
    }
    let disk_layers = plan
        .slots
        .iter()
        .zip(&plan.host)
        .filter(|(slot, host)| slot.is_some() && !**host)
        .count();
    let spawned = supply_workers.min(disk_layers);
    let staging = pinned_host_reserve(spawned, slot_bytes, largest)?;
    let pinned = plan
        .host_bytes
        .checked_add(
            spawned
                .checked_mul(slot_bytes)
                .context("dense pinned ring overflow")?,
        )
        .context("dense pinned host byte sum overflow")?;
    plan.host_bytes
        .checked_add(staging)
        .and_then(|n| n.checked_add(crate::generate::prefill::pinned_host_overhead(pinned)))
        .context("dense placement host byte sum overflow")
}

/// The device budget of a placement on one pool: no host tier, and the host charge of its disk
/// supply is held back from `device_budget`. `probe` is the plan without that hold-back and
/// `place` the plan for a device budget and no host tier. The charge grows with every layer the
/// hold-back streams, at most once a supply worker.
fn pooled_device_budget(
    (largest, supply_workers): (usize, usize),
    device_budget: usize,
    probe: &crate::generate::prefill::DensePlacement,
    place: impl Fn(usize) -> Result<crate::generate::prefill::DensePlacement>,
) -> Result<usize> {
    let mut held = dense_host_charge(probe, (largest, supply_workers, probe.slot_bytes))?;
    loop {
        let plan = place(
            device_budget
                .checked_sub(held)
                .context("dense pinned staging exceeds the device budget of one pool")?,
        )?;
        let next = dense_host_charge(&plan, (largest, supply_workers, plan.slot_bytes))?;
        if next <= held {
            return Ok(device_budget - held);
        }
        held = next;
    }
}

fn dense_host_budget(placement: Placement, free: usize, visits: usize) -> Result<usize> {
    match placement {
        Placement::Derived => DensePlacement::host_budget_for_visits(free, visits),
        #[cfg(test)]
        Placement::Streamed => Ok(free),
        #[cfg(test)]
        Placement::StreamedDisk => Ok(0),
    }
}

/// Device budget and host budget for `layers`, then the `DensePlacement` those budgets produce.
/// Reserves are already deducted from `budget`. Visit count 1 spends no host budget.
/// `supply_workers` is the calibrated disk supply worker count; staging is charged for the
/// workers the placement spawns, at most one per streamed layer. On one pool a derived placement
/// holds no host tier and its staging is taken out of the device budget.
pub(super) fn plan_dense_layers(
    (layers, source_layers, largest, owned, media): (&[usize], &[usize], usize, usize, usize),
    placement: Placement,
    budget: &H3Budget,
    slot_count: usize,
    supply_workers: usize,
    visits: usize,
) -> Result<(crate::generate::prefill::DensePlacement, PlacementFacts)> {
    use crate::generate::prefill::DensePlacement;
    DensePlacement::host_budget_for_visits(0, visits)?;
    let pending = owned
        .checked_add(media)
        .context("dense placement owned and media overflow")?;
    let mut device_budget = budget.device_available_after("dense_layers", pending)?;
    if placement != Placement::Derived {
        let slots = 2 * layers.iter().copied().max().context("no streamed layers")?;
        ensure!(
            slots <= device_budget,
            "two block slots exceed the device budget"
        );
        device_budget = slots;
    }
    let unpinned = |device_bytes| {
        DensePlacement::with_allocations(
            layers,
            layers,
            Some(source_layers),
            device_bytes,
            0,
            0,
            slot_count,
        )
    };
    let probe = unpinned(device_budget)?;
    let (host_budget, host_available) = if probe.slot_bytes > 0 {
        let spawned = supply_workers.min(probe.slots.iter().flatten().count());
        let reserved = pinned_host_reserve(spawned, probe.slot_bytes, largest)?;
        let spendable = budget.spendable_pinned_host();
        ensure!(
            spendable >= reserved,
            "dense pinned staging exceeds remaining host RAM: need={reserved} spendable={spendable} remaining={}",
            budget.host_remaining
        );
        let host_bytes = if budget.unified_pool {
            if placement == Placement::Derived {
                device_budget = pooled_device_budget(
                    (largest, supply_workers),
                    device_budget,
                    &probe,
                    unpinned,
                )?;
            }
            0
        } else {
            dense_host_budget(placement, spendable - reserved, visits)?
        };
        (host_bytes, Some(budget.host_remaining))
    } else {
        (0, None)
    };
    let plan = DensePlacement::with_allocations(
        layers,
        layers,
        Some(source_layers),
        device_budget,
        host_budget,
        0,
        slot_count,
    )?;
    ensure!(
        placement == Placement::Derived || plan.resident_bytes == 0,
        "{placement:?} placement kept a resident block"
    );
    Ok((
        plan,
        PlacementFacts {
            free_bytes: budget.device_remaining + budget.device_reserve,
            total_bytes: budget.device_total,
            owned_bytes: owned,
            largest_bytes: largest,
            host_available_bytes: host_available,
            device_budget,
            host_budget,
        },
    ))
}

/// Deducts a single-stage dense placement's device, owned, host-tier, and supply-staging bytes from `budget`.
fn charge_dense_placement(
    component: &'static str,
    budget: &mut H3Budget,
    plan: &crate::generate::prefill::DensePlacement,
    (owned, largest, supply_workers): (usize, usize, usize),
) -> Result<()> {
    let used_slots = used_dense_slots(plan);
    let device_bytes = owned
        .checked_add(plan.resident_bytes)
        .and_then(|n| n.checked_add(used_slots.checked_mul(plan.slot_bytes)?))
        .context("dense placement device byte sum overflow")?;
    budget.charge_device_exact(component, device_bytes)?;
    budget.charge_host(
        component,
        dense_host_charge(plan, (largest, supply_workers, plan.slot_bytes))?,
    )?;
    Ok(())
}

/// Dense streaming of `layers` (per-layer device matrix bytes, `largest` device matrix) beside `owned` resident bytes:
/// placement derived from `budget`, or forced streamed / disk-only. `source_layers` sizes the
/// host/disk tier; it equals `layers` for a native BF16 manifest and is the stored source size for a quantized one.
/// Host-tier copies are filled from `base` in `roles` order before the first `begin`. `workers` is the reader count
/// of `base`'s directory's disk supply. `in_place` reads the stage's native disk layers in place
/// on a unified pool; such a stage rebinds its weight views on every visit.
pub(super) fn place_layers(
    component: &'static str,
    (d, budget): (&Device, &mut H3Budget),
    base: &mut Source<'_>,
    (layers, source_layers, largest, owned, media): (&[usize], &[usize], usize, usize, usize),
    (placement, visits, (workers, eligible), in_place): (Placement, usize, (usize, bool), bool),
    name: impl Fn(usize) -> String,
    roles: &[&str],
) -> Result<Option<DenseTier>> {
    let pending = owned
        .checked_add(media)
        .context("dense placement owned and media overflow")?;
    let mut device_budget = budget.device_available_after(component, pending)?;
    if placement != Placement::Derived {
        let slots = 2 * layers.iter().copied().max().context("no streamed layers")?;
        ensure!(
            slots <= device_budget,
            "two block slots exceed the device budget"
        );
        device_budget = slots;
    }
    let extent = layers
        .iter()
        .try_fold(0usize, |sum, &bytes| sum.checked_add(bytes))
        .context("dense weight extent overflow")?;
    let supply_workers = if extent > device_budget { workers } else { 0 };
    let (plan, facts) = plan_dense_layers(
        (layers, source_layers, largest, owned, media),
        placement,
        budget,
        2,
        supply_workers,
        visits,
    )?;
    charge_dense_placement(component, budget, &plan, (owned, largest, supply_workers))?;
    let upload_slot = eligible
        && visits == 1
        && plan.slots.iter().flatten().count() > supply_workers
        && budget.reserve_upload_slot(&base.reader.dir, plan.slot_bytes)?;
    let used_slots = used_dense_slots(&plan);
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_dense_placement": &plan, "mode": format!("{placement:?}"), "streaming_slots": used_slots, "free_bytes": facts.free_bytes, "total_bytes": facts.total_bytes, "owned_block_bytes": facts.owned_bytes, "largest_bytes": facts.largest_bytes, "device_budget": facts.device_budget, "host_budget": facts.host_budget, "host_available_bytes": facts.host_available_bytes})
        );
    }
    bind_layers(
        StageLayers {
            component,
            source_layers,
            roles,
            visits: Some(visits),
            workers: supply_workers,
            upload_slot,
            in_place,
            deferred_host: false,
        },
        (d, budget),
        base,
        plan,
        None,
        name,
    )
}

/// The layers of one stage as `bind_layers` binds them.
pub(super) struct StageLayers<'a> {
    pub(super) component: &'static str,
    pub(super) source_layers: &'a [usize],
    pub(super) roles: &'a [&'a str],
    /// The count of visits the stage makes of its layers, when the stage declares it.
    pub(super) visits: Option<usize>,
    /// Readers the stage's disk supply spawns: the calibrated count, or the count its placement
    /// was priced at.
    pub(super) workers: usize,
    pub(super) upload_slot: bool,
    /// The stage rebinds its weight views on every visit, so its native disk layers are read in
    /// place on a unified pool.
    pub(super) in_place: bool,
    /// Host layers allocate anonymously and register after their fill finishes.
    pub(super) deferred_host: bool,
}

pub(super) fn bind_layers(
    stage: StageLayers<'_>,
    (d, budget): (&Device, &H3Budget),
    base: &mut Source<'_>,
    plan: crate::generate::prefill::DensePlacement,
    shared: Option<&mut crate::backend::gpu::weights::SharedSlots>,
    name: impl Fn(usize) -> String,
) -> Result<Option<DenseTier>> {
    let StageLayers {
        component,
        source_layers,
        roles,
        visits,
        workers,
        upload_slot,
        in_place,
        deferred_host,
    } = stage;
    let tier = if plan.slot_bytes > 0 {
        let dir = base.reader.dir.clone();
        let host_tier = plan.host.clone();
        let fp16 = d.info.arch.fp16_stored_half();
        let mut dense = if in_place {
            crate::backend::gpu::weights::DenseStreaming::new_in_place_ordered(
                &dir,
                base.manifest,
                plan,
                d,
                (None, shared, deferred_host),
                visits,
                (workers, upload_slot),
            )?
        } else {
            crate::backend::gpu::weights::DenseStreaming::new(
                &dir,
                base.manifest,
                plan,
                d,
                None,
                visits,
                workers,
            )?
        };
        if in_place && crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_dense_in_place": {
                    "component": component,
                    "layers": dense.in_place_layers().len(),
                    "workers": workers, "upload_slot": upload_slot,
                }})
            );
        }
        let mut requests = Vec::new();
        let mut largest = 0usize;
        for layer in (0..source_layers.len()).filter(|&layer| host_tier[layer]) {
            let name = name(layer);
            let (layout, _) = matrix_layout(base.manifest, &name, roles)?;
            let host = dense
                .host_layer(layer)?
                .with_context(|| format!("{name}: host tier without a pinned copy"))?;
            ensure!(
                host.len() >= source_layers[layer],
                "{name}: pinned copy size"
            );
            let mut source_offset = 0usize;
            for (role, (offset, _)) in &layout {
                let tensor = format!("{name}.{role}");
                let entry = &base.manifest.entries[&tensor];

                let at = if entry.quant.is_some() {
                    source_offset
                } else {
                    2 * offset
                };
                let cast = weight_fill_cast(fp16, entry);
                let request = OwnedRead::new(
                    &tensor,
                    entry,
                    unsafe { host.as_mut_ptr().add(at) },
                    entry.bytes,
                    cast,
                );
                requests.push(request.checked());
                largest = largest.max(entry.bytes);
                source_offset += entry.bytes;
            }
        }
        let slot_count = used_dense_slots(&dense.plan);
        let slot_bytes = dense.plan.slot_bytes;
        Some(DenseTier::schedule(
            component,
            dense,
            &dir,
            requests,
            (slot_count, slot_bytes, largest),
            budget,
        )?)
    } else {
        None
    };
    Ok(tier)
}

type StoredOffsets = Vec<Vec<(String, usize)>>;

pub(super) struct VectorArenaLayout {
    pub(super) offsets: BTreeMap<String, (usize, usize, Dtype)>,
    pub(super) bytes: usize,
}

impl VectorArenaLayout {
    pub(super) fn new(manifest: &TensorManifest, spec: &H3Spec) -> Result<Self> {
        let dropped = spec
            .dropped_blocks
            .as_deref()
            .context("HyperFlow dropped blocks")?;
        let mut offsets = BTreeMap::new();
        let mut bytes = 0usize;
        let mut add = |name: String, len: usize, dtype: Dtype| -> Result<()> {
            ensure!(len > 0, "{name}: empty vector arena tensor");
            let offset = bytes;
            bytes = bytes
                .checked_add(stored_allocation_bytes(len, 256)?)
                .context("vector arena extent overflow")?;
            ensure!(
                offsets.insert(name.clone(), (offset, len, dtype)).is_none(),
                "duplicate vector arena tensor {name}"
            );
            Ok(())
        };
        for layer in 0..spec.layers {
            for (role, width) in [
                ("norm1", spec.hidden),
                ("norm2", spec.hidden),
                ("attn.norm_q", spec.head_dim),
                ("attn.norm_k", spec.head_dim),
            ] {
                add(
                    format!("transformer_blocks.{layer}.{role}.weight"),
                    width.checked_mul(2).context("norm extent overflow")?,
                    Dtype::BF16,
                )?;
            }
            if dropped.contains(&layer) {
                add(
                    format!("transformer_blocks.{layer}.identity"),
                    2,
                    Dtype::BF16,
                )?;
            }
        }
        for (name, entry) in &manifest.entries {
            if entry.load && entry.layer.is_some() && name.ends_with(".wscale") {
                ensure!(
                    entry.dtype == Dtype::F32 && entry.shape.len() == 1,
                    "{name}: vector arena scale layout"
                );
                add(name.clone(), entry.bytes, Dtype::F32)?;
            }
        }
        Ok(Self { offsets, bytes })
    }
}

pub(super) fn stored_allocation_granularity(d: &Device) -> Result<usize> {
    let granularity = super::platform::allocation_granularity(d)?;
    ensure!(granularity > 0, "zero stored allocation granularity");
    Ok(granularity)
}

pub(super) fn stored_allocation_bytes(bytes: usize, granularity: usize) -> Result<usize> {
    ensure!(granularity > 0, "zero stored allocation granularity");
    bytes
        .div_ceil(granularity)
        .checked_mul(granularity)
        .context("stored allocation extent overflow")
}

pub(super) fn stored_allocation_costs(
    manifest: &TensorManifest,
    spec: &H3Spec,
    granularity: usize,
    owned: usize,
) -> Result<(Vec<usize>, usize)> {
    let mut layers = vec![0usize; spec.layers];
    let arena = VectorArenaLayout::new(manifest, spec)?;
    let logical_metadata = arena
        .offsets
        .iter()
        .filter(|(name, _)| !name.ends_with(".identity"))
        .try_fold(0usize, |sum, (_, (_, bytes, _))| {
            sum.checked_add(*bytes).context("stored metadata extent")
        })?;
    for (name, entry) in &manifest.entries {
        let Some(layer) = entry.layer else { continue };
        if !entry.load {
            continue;
        }
        let layer = layer as usize;
        ensure!(layer < spec.layers, "{name}: stored allocation layer");
        if entry.shape.len() == 2 {
            layers[layer] = layers[layer]
                .checked_add(stored_allocation_bytes(entry.bytes, granularity)?)
                .context("stored layer allocation extent")?;
        }
    }
    let arena_bytes = stored_allocation_bytes(arena.bytes, granularity)?;
    let owned = owned
        .checked_sub(logical_metadata)
        .and_then(|n| n.checked_add(arena_bytes))
        .context("stored owned allocation extent")?;
    Ok((layers, owned))
}

#[cfg(test)]
pub(super) fn trace_placement_pool(d: &Device, phase: &str) -> Result<()> {
    #[cfg(feature = "cuda")]
    let (reserved, used, event_tracking) = {
        use cudarc::driver::sys::{self, CUmemPool_attribute};
        let mut pool = std::ptr::null_mut();
        let (mut reserved, mut used) = (0u64, 0u64);
        unsafe {
            sys::cuDeviceGetDefaultMemPool(&mut pool, d.ctx.cu_device()).result()?;
            sys::cuMemPoolGetAttribute(
                pool,
                CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                (&mut reserved as *mut u64).cast(),
            )
            .result()?;
            sys::cuMemPoolGetAttribute(
                pool,
                CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&mut used as *mut u64).cast(),
            )
            .result()?;
        }
        (reserved, used, d.ctx.is_event_tracking())
    };
    #[cfg(feature = "rocm")]
    let (reserved, used, event_tracking) = {
        let (reserved, used) = d.ctx.default_mem_pool_usage()?;
        (reserved, used, false)
    };
    eprintln!(
        "{}",
        serde_json::json!({"h3_placement_pool": {
            "phase": phase, "reserved_bytes": reserved, "used_bytes": used,
            "free_bytes": d.ctx.mem_get_info()?.0,
            "event_tracking": event_tracking, "synchronized": false
        }})
    );
    Ok(())
}

/// Charged device bytes of one layer. A `.down.weight` charges `stored_low_rank_pitch(rank) * K * 2`, then the allocation granule.
fn stored_layer_charge(
    manifest: &TensorManifest,
    layer: usize,
    granularity: usize,
) -> Result<usize> {
    let layer_id = u32::try_from(layer).context("stored layer id")?;
    let mut sum = 0usize;
    for (name, entry) in &manifest.entries {
        if entry.layer != Some(layer_id) || !entry.load || entry.shape.len() != 2 {
            continue;
        }
        let bytes = if name.ends_with(".down.weight") {
            ensure!(
                entry.dtype == Dtype::BF16 && entry.shape.len() == 2,
                "{name} low-rank down layout"
            );
            let (rank, k) = (entry.shape[0], entry.shape[1]);
            let stored = rank
                .checked_mul(k)
                .and_then(|n| n.checked_mul(2))
                .with_context(|| format!("{name} low-rank down bytes"))?;
            ensure!(
                entry.bytes == stored && rank > 0,
                "{name} low-rank down bytes"
            );
            low_rank_overread(name, rank, k)?.1
        } else {
            entry.bytes
        };
        sum = sum
            .checked_add(stored_allocation_bytes(bytes, granularity)?)
            .with_context(|| format!("{name} stored layer charge"))?;
    }
    Ok(sum)
}

/// `(over-read of the last short down, largest past-end over-read)` in packed order, in bytes.
fn low_rank_layer_tail(
    packed: &[(String, usize)],
    manifest: &TensorManifest,
    packed_bytes: usize,
) -> Result<(usize, usize)> {
    let mut last_short = 0usize;
    let mut max_past_end = 0usize;
    for item in packed {
        let name = &item.0;
        let offset = item.1;
        if !name.ends_with(".down.weight") {
            continue;
        }
        let entry = manifest
            .entries
            .get(name)
            .with_context(|| format!("manifest lacks {name}"))?;
        ensure!(
            entry.dtype == Dtype::BF16 && entry.shape.len() == 2,
            "{name} low-rank down layout"
        );
        let (rank, k) = (entry.shape[0], entry.shape[1]);
        let stored = rank
            .checked_mul(k)
            .and_then(|n| n.checked_mul(2))
            .with_context(|| format!("{name} low-rank down bytes"))?;
        ensure!(
            entry.bytes == stored && rank > 0,
            "{name} low-rank down bytes"
        );
        let (pitch, pitched) = low_rank_overread(name, rank, k)?;
        if pitch == rank {
            continue;
        }
        let overread = pitched
            .checked_sub(stored)
            .with_context(|| format!("{name} low-rank over-read"))?;
        last_short = overread;
        let after = packed_bytes
            .checked_sub(offset)
            .and_then(|n| n.checked_sub(stored))
            .with_context(|| format!("{name} low-rank tail"))?;
        max_past_end = max_past_end.max(overread.saturating_sub(after));
    }
    Ok((last_short, max_past_end))
}

/// `(plan, device budget, host budget, host staging)` for one charged stored table.
/// Reserves are already deducted from `host_remaining`. `supply_workers` is the calibrated disk
/// supply worker count; staging is charged for the workers the placement spawns, at most one per
/// streamed layer. On one pool a derived placement holds no host tier and its staging is taken
/// out of the device cap.
fn stored_compact(
    (placement, visits): (Placement, usize),
    charged_device: &[usize],
    charged_slots: &[usize],
    kept_source: &[usize],
    (device_cap, host_remaining, unified_pool): (usize, usize, bool),
    (largest, supply_workers): (usize, usize),
    granularity: usize,
) -> Result<(
    crate::generate::prefill::DensePlacement,
    usize,
    usize,
    usize,
)> {
    use crate::generate::prefill::DensePlacement;
    ensure!(
        charged_device.len() == charged_slots.len() && charged_device.len() == kept_source.len(),
        "stored placement extent"
    );
    DensePlacement::host_budget_for_visits(0, visits)?;
    let mut device_budget = device_cap;
    if placement != Placement::Derived {
        let slots = 2 * charged_slots
            .iter()
            .copied()
            .max()
            .context("no stored transformer block")?;
        ensure!(
            slots <= device_budget,
            "two block slots exceed the device budget"
        );
        device_budget = slots
            .checked_add(
                charged_device
                    .len()
                    .checked_mul(granularity)
                    .context("stored streaming setup extent")?,
            )
            .context("stored streaming setup extent")?;
        ensure!(
            device_budget <= device_cap,
            "stored streaming setup exceeds the device budget"
        );
    }
    let probe = DensePlacement::with_allocations(
        charged_device,
        charged_slots,
        Some(kept_source),
        device_budget,
        0,
        granularity,
        2,
    )?;
    let host_budget = if probe.slot_bytes > 0 {
        let spawned = supply_workers.min(probe.slots.iter().flatten().count());
        let reserved = pinned_host_reserve(spawned, probe.slot_bytes, largest)?;
        if unified_pool {
            if placement == Placement::Derived {
                let place = |device_bytes| {
                    DensePlacement::with_allocations(
                        charged_device,
                        charged_slots,
                        Some(kept_source),
                        device_bytes,
                        0,
                        granularity,
                        2,
                    )
                };
                device_budget =
                    pooled_device_budget((largest, supply_workers), device_budget, &probe, place)?;
            }
            0
        } else {
            let spendable = host_remaining.saturating_sub(
                crate::generate::prefill::pinned_host_overhead(host_remaining),
            );
            let budget = spendable
                .checked_sub(reserved)
                .context("stored pinned staging exceeds remaining host RAM")?;
            match placement {
                Placement::Derived => DensePlacement::host_budget_for_visits(budget, visits)?,
                #[cfg(test)]
                Placement::Streamed => budget,
                #[cfg(test)]
                Placement::StreamedDisk => 0,
            }
        }
    } else {
        0
    };
    let compact = DensePlacement::with_allocations(
        charged_device,
        charged_slots,
        Some(kept_source),
        device_budget,
        host_budget,
        granularity,
        2,
    )?;
    let staging = if compact.slot_bytes > 0 {
        let disk_layers = compact
            .slots
            .iter()
            .zip(&compact.host)
            .filter(|(slot, host)| slot.is_some() && !**host)
            .count();
        pinned_host_reserve(supply_workers.min(disk_layers), compact.slot_bytes, largest)?
    } else {
        0
    };
    Ok((compact, device_budget, host_budget, staging))
}

pub(super) struct StoredLayerTable {
    order: Vec<Vec<String>>,
    packed: StoredOffsets,
    cursor: Vec<usize>,
    kept_index: Vec<usize>,
    kept_device: Vec<usize>,
    layer_tails: Vec<usize>,
    charged_slots: Vec<usize>,
    pub(super) full_charged_device: Vec<usize>,
    pub(super) full_charged_slots: Vec<usize>,
}

pub(super) fn stored_layer_table(
    manifest: &TensorManifest,
    spec: &H3Spec,
    sizing: &DenseSizing,
    granularity: usize,
) -> Result<StoredLayerTable> {
    let dropped = spec
        .dropped_blocks
        .as_deref()
        .context("HyperFlow dropped blocks")?;
    let mut order = vec![Vec::new(); spec.layers];
    let mut packed = vec![Vec::new(); spec.layers];
    let mut cursor = vec![0usize; spec.layers];
    for (name, entry) in &manifest.entries {
        let Some(layer) = entry.layer else {
            continue;
        };
        if !entry.load || entry.shape.len() != 2 {
            continue;
        }
        let layer = layer as usize;
        ensure!(
            layer < spec.layers,
            "stored linear {name} is outside {} layers",
            spec.layers
        );
        let bytes = device_slot_bytes(name, entry)?;
        ensure!(bytes == entry.bytes, "{name} is not pass-through");
        ensure!(cursor[layer].is_multiple_of(16), "stored factor alignment");
        match entry.dtype {
            Dtype::BF16 | Dtype::I8 => {}
            other => bail!("{name}: stored dtype {other:?}"),
        }
        packed[layer].push((name.clone(), cursor[layer]));
        order[layer].push(name.clone());
        cursor[layer] = cursor[layer]
            .checked_add(entry.bytes)
            .with_context(|| format!("{name} stored offset"))?;
    }
    for (layer, &bytes) in cursor.iter().enumerate() {
        ensure!(
            bytes == sizing.layers[layer] && bytes == sizing.source_layers[layer],
            "block {layer} stored bytes"
        );
    }
    let mut kept_device = Vec::new();
    let mut kept_index = Vec::new();
    for layer in 0..spec.layers {
        let (device, source) = (sizing.layers[layer], sizing.source_layers[layer]);
        if dropped.contains(&layer) {
            ensure!(
                device == 0 && source == 0,
                "dropped block {layer} stores a linear"
            );
            continue;
        }
        ensure!(device > 0, "block {layer} has no stored linear");
        ensure!(
            device == source,
            "block {layer} device bytes differ from the stored bytes"
        );
        kept_device.push(device);
        kept_index.push(layer);
    }
    ensure!(!kept_device.is_empty(), "no stored transformer block");
    let mut layer_tails = vec![0usize; spec.layers];
    for &layer in &kept_index {
        let (last, past) = low_rank_layer_tail(&packed[layer], manifest, cursor[layer])?;
        layer_tails[layer] = last.max(past);
    }
    let mut full_charged_device = vec![0usize; spec.layers];
    let mut full_charged_slots = vec![0usize; spec.layers];
    let mut charged_slots = Vec::with_capacity(kept_index.len());
    for &layer in &kept_index {
        let dev = stored_layer_charge(manifest, layer, granularity)?;
        let slot = stored_allocation_bytes(
            cursor[layer]
                .checked_add(layer_tails[layer])
                .context("stored layer tail")?,
            granularity,
        )?;
        full_charged_device[layer] = dev;
        full_charged_slots[layer] = slot;
        charged_slots.push(slot);
    }
    Ok(StoredLayerTable {
        order,
        packed,
        cursor,
        kept_index,
        kept_device,
        layer_tails,
        charged_slots,
        full_charged_device,
        full_charged_slots,
    })
}

/// HyperFlow transformer blocks. Dropped layers stay out of `DensePlacement` and come back as empty slots.
/// `selected` comes from the mandatory video chooser (one-shot or resident) over the kept blocks.
pub(super) fn place_stored_layers(
    (d, budget): (&Device, &H3Budget),
    base: &mut Source<'_>,
    spec: &H3Spec,
    sizing: &DenseSizing,
    table: StoredLayerTable,
    (visits, workers, selected): (usize, usize, crate::generate::prefill::DensePlacement),
) -> Result<(Option<DenseTier>, StoredOffsets)> {
    use crate::generate::prefill::DensePlacement;
    let StoredLayerTable {
        order,
        packed,
        cursor,
        kept_index,
        kept_device,
        layer_tails,
        charged_slots,
        ..
    } = table;
    #[cfg(test)]
    trace_placement_pool(d, "before_placement")?;
    ensure!(
        selected.slots.len() == kept_index.len()
            && selected.host.len() == kept_index.len()
            && selected
                .slots
                .iter()
                .zip(&charged_slots)
                .all(|(slot, &bytes)| slot.is_none() || bytes <= selected.slot_bytes),
        "HyperFlow plan cannot hold padded stored slots"
    );
    let mut slots = vec![None; spec.layers];
    let mut host_flags = vec![false; spec.layers];
    for (index, &layer) in kept_index.iter().enumerate() {
        slots[layer] = selected.slots[index];
        host_flags[layer] = selected.host[index];
    }
    let mut slot_bytes = 0usize;
    for (&layer, slot) in kept_index.iter().zip(&selected.slots) {
        if slot.is_some() {
            let bytes = cursor[layer]
                .checked_add(layer_tails[layer])
                .context("stored slot tail")?;
            slot_bytes = slot_bytes.max(bytes);
        }
    }
    let resident_bytes = kept_device
        .iter()
        .zip(&selected.slots)
        .filter_map(|(&bytes, slot)| slot.is_none().then_some(bytes))
        .sum();
    let plan = DensePlacement {
        slots,
        host: host_flags,
        slot_bytes,
        resident_bytes,
        host_bytes: selected.host_bytes,
        disk_bytes: selected.disk_bytes,
    };
    let mut tier = None;
    if plan.slot_bytes > 0 {
        let dir = base.reader.dir.clone();
        let fp16 = d.info.arch.fp16_stored_half();
        let mut dense = crate::backend::gpu::weights::DenseStreaming::new_in_place_ordered(
            &dir,
            base.manifest,
            plan,
            d,
            (Some(&order), None, false),
            Some(visits),
            (workers, false),
        )?;
        let mut requests = Vec::new();
        let mut largest = 0usize;
        for (layer, names) in order.iter().enumerate() {
            if !dense.plan.host[layer] {
                continue;
            }
            let host = dense.host_layer(layer)?.with_context(|| {
                format!("transformer_blocks.{layer}: host tier without a pinned copy")
            })?;
            ensure!(
                host.len() == sizing.source_layers[layer],
                "transformer_blocks.{layer}: pinned copy size"
            );
            let mut offset = 0usize;
            for name in names {
                let entry = base
                    .manifest
                    .entries
                    .get(name)
                    .with_context(|| format!("manifest lacks {name}"))?;
                ensure!(offset.is_multiple_of(16), "stored factor alignment");
                ensure!(
                    matches!(entry.dtype, Dtype::BF16 | Dtype::I8),
                    "{name}: stored dtype {:?}",
                    entry.dtype
                );
                let end = offset
                    .checked_add(entry.bytes)
                    .with_context(|| format!("{name} stored host offset"))?;
                let cast = weight_fill_cast(fp16, entry);
                let request = OwnedRead::new(
                    name,
                    entry,
                    unsafe { host.as_mut_ptr().add(offset) },
                    entry.bytes,
                    cast,
                );
                requests.push(if entry.dtype == Dtype::BF16 {
                    request.checked()
                } else {
                    request
                });
                largest = largest.max(entry.bytes);
                offset = end;
            }
            ensure!(
                offset == host.len(),
                "transformer_blocks.{layer}: pinned copy size"
            );
        }
        let slot_count = used_dense_slots(&dense.plan);
        let slot_bytes = dense.plan.slot_bytes;
        tier = Some(DenseTier::schedule(
            "dit",
            dense,
            &dir,
            requests,
            (slot_count, slot_bytes, largest),
            budget,
        )?);
    }
    Ok((tier, packed))
}

pub(super) fn require_resident_norms(
    s: &Arc<CudaStream>,
    blocks: &[BlockWeights],
    norm_out: &CudaSlice<bf16>,
    hidden: usize,
) -> Result<()> {
    ensure!(
        norm_out.len() == hidden && pointer(norm_out, s) != 0,
        "norm_out.norm.weight is not device-resident"
    );
    for (layer, block) in blocks.iter().enumerate() {
        for (name, weight) in [("norm1", &block.norm1), ("norm2", &block.norm2)] {
            let owner = weight
                ._owned
                .as_ref()
                .map(|v| (pointer(v, s), v.len() * std::mem::size_of::<bf16>()))
                .or_else(|| weight._arena.as_ref().map(|v| (pointer(v, s), v.len())));
            let bytes = hidden * std::mem::size_of::<bf16>();
            ensure!(
                weight.tensor.span_bytes == bytes as u64
                    && owner.is_some_and(|(base, len)| {
                        weight
                            .tensor
                            .ptr
                            .checked_sub(base)
                            .and_then(|offset| offset.checked_add(bytes as u64))
                            .is_some_and(|end| end <= len as u64)
                    }),
                "transformer_blocks.{layer}.{name}.weight is not device-resident"
            );
        }
    }
    Ok(())
}

pub(in crate::backend::gpu::models) struct ColdVideo {
    pub disk: f64,
    pub pcie: f64,
    pub compute: f64,
    pub pin_seconds_per_byte: f64,
    pub decoder: usize,
    pub decoder_read: f64,
}

impl ColdVideo {
    fn choose(
        &self,
        stage: DenseStage<'_>,
        slots: &[usize],
        (device, host, pooled): (usize, usize, bool),
        (page, workers): (usize, usize),
    ) -> Result<DensePlacement> {
        let mut cap = device;
        let mut best = None;
        let mut least = f64::INFINITY;
        let all_streamed =
            stage.device.len() * page + 2 * slots.iter().max().context("empty video DiT")?;
        loop {
            let mut plan = DensePlacement::with_allocations(
                stage.device,
                slots,
                Some(stage.source),
                cap,
                0,
                page,
                2,
            )?;
            let mut layers = plan.slots.iter().flatten().count();
            let held =
                plan.resident_bytes + used_dense_slots(&plan) * plan.slot_bytes + layers * page;
            let resident = stage.source.iter().sum::<usize>() - plan.disk_bytes;
            let mut order: Vec<_> = (0..slots.len())
                .filter(|&i| plan.slots[i].is_some())
                .collect();
            order.sort_by_key(|&i| std::cmp::Reverse(stage.device[i]));
            let mut order = order.into_iter();
            loop {
                let charge =
                    dense_host_charge(&plan, (stage.load_scratch, workers, plan.slot_bytes))?;
                if charge <= host && (!pooled || charge <= device - held) {
                    let pinned = plan.host_bytes + workers.min(layers) * plan.slot_bytes;
                    let load = ((resident + plan.host_bytes) as f64 / self.disk)
                        .max(resident as f64 / self.pcie);
                    let wait =
                        stage.price(&plan, (self.pcie, self.disk), stage.compute_floor, workers);
                    let hoist = layers == 0 && super::vae::hoist_fits(host - charge, self.decoder)?;
                    let overlap = if hoist {
                        stage.compute_floor * stage.visits as f64 * slots.len() as f64
                    } else {
                        0.0
                    };
                    let decoder = (self.decoder_read - overlap).max(0.0);
                    let seconds = load + wait + pinned as f64 * self.pin_seconds_per_byte + decoder;
                    if seconds < least {
                        least = seconds;
                        best = Some(plan.clone());
                    }
                }
                let Some(i) = order.next() else { break };
                if pooled || stage.visits == 1 {
                    break;
                }
                plan.host[i] = true;
                plan.host_bytes += stage.source[i];
                plan.disk_bytes -= stage.source[i];
                layers -= 1;
                if plan.host_bytes > host {
                    break;
                }
            }
            if held <= all_streamed {
                break;
            }
            cap = held - 1;
        }
        best.context("video DiT has no placement within device and host budgets")
    }
}

pub(in crate::backend::gpu::models) struct VideoPlacementArgs<'a> {
    pub(super) disk: f64,
    pub(in crate::backend::gpu::models) sizing: &'a DenseSizing,
    pub(in crate::backend::gpu::models) charged_device: &'a [usize],
    pub(in crate::backend::gpu::models) charged_slots: &'a [usize],
    pub(in crate::backend::gpu::models) owned: usize,
    pub(in crate::backend::gpu::models) workers: usize,
    pub(in crate::backend::gpu::models) rows: usize,
}

pub(super) type VideoPlacementChooser<'a> = dyn FnMut(
        &mut H3Budget,
        &VideoPlacementArgs<'_>,
        &mut dyn FnMut(&mut H3Budget, usize) -> Result<BoundFfn>,
    ) -> Result<(crate::generate::prefill::DensePlacement, usize, BoundFfn)>
    + 'a;

/// One-shot video DiT placement: binds FFN before placing blocks on the remaining `H3Budget`,
/// deducts placed device and host bytes, and prints one unconditional `h3_video_plan` line.
pub(in crate::backend::gpu::models) fn choose_single_video_dit(
    budget: &mut H3Budget,
    args: &VideoPlacementArgs<'_>,
    bind_ffn: &mut dyn FnMut(&mut H3Budget, usize) -> Result<BoundFfn>,
    (hyperflow, placement, visits, sample_transient): (bool, Placement, usize, usize),
    cold: Option<ColdVideo>,
) -> Result<(crate::generate::prefill::DensePlacement, usize, BoundFfn)> {
    let page = budget.device_granularity;
    let owned_charged = stored_allocation_bytes(args.owned, page)?;
    let sample_charged = if sample_transient == 0 {
        0
    } else {
        stored_allocation_bytes(sample_transient, page)?
    };
    let min_blocks = if hyperflow {
        let kept_device: Vec<_> = args
            .charged_device
            .iter()
            .copied()
            .filter(|&b| b > 0)
            .collect();
        let kept_slots: Vec<_> = args
            .charged_slots
            .iter()
            .copied()
            .filter(|&b| b > 0)
            .collect();
        let all_resident = kept_device
            .iter()
            .try_fold(0usize, |sum, &b| sum.checked_add(b))
            .context("one-shot HyperFlow resident extent overflow")?;
        let min_streamed = 2usize
            .checked_mul(kept_slots.iter().copied().max().unwrap_or(0))
            .and_then(|n| n.checked_add(kept_device.len().checked_mul(page)?))
            .context("one-shot HyperFlow slot floor overflow")?;
        all_resident.min(min_streamed)
    } else {
        let all_resident = args
            .sizing
            .layers
            .iter()
            .try_fold(0usize, |sum, &b| sum.checked_add(b))
            .context("one-shot dense resident extent overflow")?;
        let min_streamed = 2usize
            .checked_mul(args.sizing.layers.iter().copied().max().unwrap_or(0))
            .context("one-shot dense slot floor overflow")?;
        all_resident.min(min_streamed)
    };
    let ffn_pending = owned_charged
        .checked_add(sample_charged)
        .and_then(|n| n.checked_add(min_blocks))
        .context("one-shot video FFN pending overflow")?;
    let ffn = bind_ffn(budget, ffn_pending)?;
    let (kept_device, kept_slots, kept_source) = args
        .charged_device
        .iter()
        .copied()
        .zip(args.charged_slots.iter().copied())
        .zip(args.sizing.source_layers.iter().copied())
        .filter(|&((_, _), source)| source > 0)
        .fold(
            (Vec::new(), Vec::new(), Vec::new()),
            |(mut d, mut sl, mut src), ((dev, slot), source)| {
                d.push(dev);
                sl.push(slot);
                src.push(source);
                (d, sl, src)
            },
        );
    let raw_cap = budget.device_available_after("dit_placement", owned_charged + sample_charged)?;
    let mapping = if hyperflow { page } else { 0 };
    let cap = if hyperflow {
        raw_cap - raw_cap % page
    } else {
        raw_cap
    };
    let limits = (cap, budget.host_remaining, budget.unified_pool);
    let (plan, device_budget, host_budget) = if let Some(cost) = cold {
        let stage = DenseStage {
            device: &kept_device,
            source: &kept_source,
            visits,
            load_scratch: args.sizing.largest,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: cost.compute,
            read_cost: &[],
            in_place: budget.unified_pool && args.sizing.native,
        };
        let plan = cost.choose(stage, &kept_slots, limits, (mapping, args.workers))?;
        (plan, cap, budget.host_tier_budget())
    } else {
        let (plan, device, host, _) = stored_compact(
            (placement, visits),
            &kept_device,
            &kept_slots,
            &kept_source,
            limits,
            (args.sizing.largest, args.workers),
            mapping,
        )?;
        (plan, device, host)
    };
    let streamed = plan.slots.iter().flatten().count();
    charge_dense_placement(
        "dit",
        budget,
        &plan,
        (
            owned_charged + streamed * mapping,
            args.sizing.largest,
            args.workers,
        ),
    )?;
    let used_slots = used_dense_slots(&plan);
    eprintln!(
        "{}",
        serde_json::json!({"h3_video_plan": {
            "mode": "one_shot",
            "hyperflow": hyperflow,
            "placement_mode": format!("{placement:?}"),
            "budget": &budget,
            "ffn": ffn.json(),
            "device_budget": device_budget,
            "host_budget": host_budget,
            "device_allocation_granularity": page,
            "owned_block_bytes": owned_charged,
            "dit_rows": args.rows,
            "dit_visits": visits,
            "dit_workers": args.workers,
            "streaming_slots": used_slots,
            "dit": &plan,
        }})
    );
    Ok((plan, args.workers, ffn))
}

pub(super) fn resident_block_names(
    layers: usize,
    plan: Option<&crate::generate::prefill::DensePlacement>,
    name: impl Fn(usize) -> String,
) -> Vec<(usize, String)> {
    (0..layers)
        .filter(|&layer| plan.is_none_or(|plan| plan.slots[layer].is_none()))
        .map(|layer| (layer, name(layer)))
        .collect()
}

pub(super) fn dense_ring_requests(
    base: &Source<'_>,
    block: &str,
    layout: &MatrixLayout,
    at: u64,
    requests: &mut Vec<ResidentRingRequest>,
) -> Result<()> {
    for (role, &(offset, shape)) in layout {
        let name = format!("{block}.{role}");
        let entry = &base.manifest.entries[&name];
        let expected = 2 * shape[0] as usize * shape[1] as usize;
        ensure!(
            entry.dtype == Dtype::BF16 && entry.bytes == expected,
            "{name}: {:?} {} B does not fill {expected} B",
            entry.dtype,
            entry.bytes
        );
        let destination = at
            .checked_add(u64::try_from(2 * offset)?)
            .context("resident block address overflow")?;
        requests.push(ResidentRingRequest {
            name,
            entry: entry.clone(),
            destination,
            dest_len: entry.bytes,
            cast: weight_fill_cast(base.fp16_weights, entry),
        });
    }
    Ok(())
}

pub(super) fn preload_resident_dense_storage(
    (d, budget): (&Device, &H3Budget),
    base: &Source<'_>,
    blocks: &[(usize, String)],
    roles: &[&str],
    component: &'static str,
) -> Result<BTreeMap<usize, (MatrixLayout, CudaSlice<bf16>)>> {
    if blocks.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut eligible = Vec::new();
    let mut specs = Vec::new();
    let mut shards = std::collections::BTreeSet::new();
    for (index, block) in blocks {
        let (layout, elements) = matrix_layout(base.manifest, block, roles)?;
        let mut unquantized = true;
        for role in layout.keys() {
            let name = format!("{block}.{role}");
            let entry = base
                .manifest
                .entries
                .get(&name)
                .with_context(|| format!("manifest lacks {name}"))?;
            if entry.quant.is_some() {
                unquantized = false;
                break;
            }
        }
        if !unquantized {
            continue;
        }
        for role in layout.keys() {
            let name = format!("{block}.{role}");
            let entry = &base.manifest.entries[&name];
            shards.insert(entry.shard.as_str());
            specs.push(ResidentRingSpec {
                src_bytes: entry.bytes,
                cast: weight_fill_cast(base.fp16_weights, entry),
            });
        }
        eligible.push((*index, block.clone(), layout, elements));
    }
    if specs.is_empty() {
        return Ok(BTreeMap::new());
    }
    let plan = plan_resident_ring(component, &base.reader.dir, &specs, shards.len(), budget)?;
    if !plan.ring {
        return Ok(BTreeMap::new());
    }
    let s = &d.stream;
    let mut out = BTreeMap::new();
    let mut requests = Vec::with_capacity(specs.len());
    for (index, block, layout, elements) in eligible {
        let storage = unsafe { s.alloc::<bf16>(elements)? };
        let at = pointer(&storage, s);
        dense_ring_requests(base, &block, &layout, at, &mut requests)?;
        out.insert(index, (layout, storage));
    }
    run_resident_ring(d, &base.reader.dir, &requests, &plan)?;
    Ok(out)
}

pub(super) fn preload_stored_resident_linears(
    (d, budget): (&Device, &H3Budget),
    spec: &H3Spec,
    base: &mut Source<'_>,
    resident_layers: &[usize],
) -> Result<BTreeMap<usize, [BlockLinear; 6]>> {
    if resident_layers.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut specs = Vec::new();
    let mut shards = std::collections::BTreeSet::new();
    for &layer in resident_layers {
        let block = format!("transformer_blocks.{layer}");
        for role in LINEAR_ROLES {
            let suffix = role.strip_suffix(".weight").context("linear role")?;
            let name = format!("{block}.{suffix}");
            match spec.linear_storage(&name)? {
                LinearStorage::Dense => {
                    let wname = format!("{name}.weight");
                    let _ = factor_shape(base, &wname, Dtype::BF16)?;
                    let entry = &base.manifest.entries[&wname];
                    shards.insert(entry.shard.as_str());
                    specs.push(ResidentRingSpec {
                        src_bytes: entry.bytes,
                        cast: weight_fill_cast(base.fp16_weights, entry),
                    });
                }
                LinearStorage::Int8 { .. } => {
                    let qname = format!("{name}.qweight");
                    let _ = factor_shape(base, &qname, Dtype::I8)?;
                    let entry = &base.manifest.entries[&qname];
                    shards.insert(entry.shard.as_str());
                    specs.push(ResidentRingSpec {
                        src_bytes: entry.bytes,
                        cast: FillCast::Raw,
                    });
                }
                LinearStorage::LowRank { .. } => {
                    for part in ["down.weight", "up.weight"] {
                        let pname = format!("{name}.{part}");
                        let _ = factor_shape(base, &pname, Dtype::BF16)?;
                        let entry = &base.manifest.entries[&pname];
                        shards.insert(entry.shard.as_str());
                        specs.push(ResidentRingSpec {
                            src_bytes: entry.bytes,
                            cast: weight_fill_cast(base.fp16_weights, entry),
                        });
                    }
                }
            }
        }
    }
    let plan = plan_resident_ring(
        "dit-resident",
        &base.reader.dir,
        &specs,
        shards.len(),
        budget,
    )?;
    if !plan.ring {
        return Ok(BTreeMap::new());
    }
    let s = &d.stream;
    let optin = crate::backend::gpu::optin_shared_bytes(s.context())?;
    let mut requests = Vec::with_capacity(specs.len());
    let mut preloaded = BTreeMap::new();
    for &layer in resident_layers {
        let block = format!("transformer_blocks.{layer}");
        let mut linears = Vec::with_capacity(LINEAR_ROLES.len());
        for role in LINEAR_ROLES {
            let suffix = role.strip_suffix(".weight").context("linear role")?;
            let name = format!("{block}.{suffix}");
            let linear = match spec.linear_storage(&name)? {
                LinearStorage::Dense => {
                    let wname = format!("{name}.weight");
                    let (rows, cols) = factor_shape(base, &wname, Dtype::BF16)?;
                    let entry = base.manifest.entries[&wname].clone();
                    ensure!(
                        entry.bytes == 2 * rows * cols,
                        "{wname}: {} B does not match [{rows}, {cols}]",
                        entry.bytes
                    );
                    let owned = unsafe { s.alloc::<bf16>(rows * cols)? };
                    let weight = matrix(&owned, s, rows, cols)?;
                    requests.push(ResidentRingRequest {
                        name: wname,
                        destination: pointer(&owned, s),
                        dest_len: entry.bytes,
                        cast: weight_fill_cast(base.fp16_weights, &entry),
                        entry,
                    });
                    BlockLinear::Dense {
                        weight,
                        owned: Some(owned),
                    }
                }
                LinearStorage::Int8 { group } => {
                    let qname = format!("{name}.qweight");
                    let (rows, cols) = factor_shape(base, &qname, Dtype::I8)?;
                    let group_usize = usize::try_from(group)?;
                    ensure!(
                        group_usize > 0 && cols.is_multiple_of(group_usize),
                        "{name} convrot group {group}"
                    );
                    crate::backend::gpu::ops::convrot::ensure_group(group, optin)
                        .with_context(|| format!("{name} convrot group"))?;
                    let entry = base.manifest.entries[&qname].clone();
                    ensure!(
                        entry.bytes == rows * cols,
                        "{qname}: {} B does not match [{rows}, {cols}]",
                        entry.bytes
                    );
                    let wscale = base.vector::<f32>(s, &format!("{name}.wscale"), rows)?;
                    let owned = unsafe { s.alloc::<i8>(rows * cols)? };
                    let qweight = view(
                        &owned,
                        s,
                        0,
                        [u32::try_from(rows)?, u32::try_from(cols)?],
                        [u64::try_from(cols)?, 1],
                    )?;
                    requests.push(ResidentRingRequest {
                        name: qname,
                        destination: pointer(&owned, s),
                        dest_len: entry.bytes,
                        cast: FillCast::Raw,
                        entry,
                    });
                    BlockLinear::Int8 {
                        qweight,
                        wscale,
                        group,
                        owned: Some(owned),
                    }
                }
                LinearStorage::LowRank { rank } => {
                    let down_name = format!("{name}.down.weight");
                    let up_name = format!("{name}.up.weight");
                    let (down_rows, down_cols) = factor_shape(base, &down_name, Dtype::BF16)?;
                    let (up_rows, up_cols) = factor_shape(base, &up_name, Dtype::BF16)?;
                    ensure!(
                        down_rows == rank && up_cols == rank && rank > 0,
                        "{name} low-rank {rank}"
                    );
                    let (pitch, bytes) = low_rank_overread(&down_name, rank, down_cols)?;
                    let elements = pitch
                        .checked_mul(down_cols)
                        .with_context(|| format!("{down_name} low-rank down allocation"))?;
                    let down_entry = base.manifest.entries[&down_name].clone();
                    let stored = rank
                        .checked_mul(down_cols)
                        .with_context(|| format!("{down_name} low-rank down allocation"))?;
                    ensure!(
                        down_entry.bytes == 2 * stored,
                        "{down_name}: {} B does not match [{rank}, {down_cols}]",
                        down_entry.bytes
                    );
                    let down_owned = s.alloc_zeros::<bf16>(elements)?;
                    let base_ptr = pointer(&down_owned, s);
                    let span = u64::try_from(
                        down_owned
                            .len()
                            .checked_mul(2)
                            .context("resident factor bytes")?,
                    )?;
                    let end = base_ptr
                        .checked_add(span)
                        .context("resident factor bytes")?;
                    ensure!(
                        base_ptr
                            .checked_add(u64::try_from(bytes)?)
                            .is_some_and(|stop| stop <= end),
                        "{down_name}: low-rank over-read exceeds the allocation"
                    );
                    let down = matrix(&down_owned, s, pitch, down_cols)?;
                    requests.push(ResidentRingRequest {
                        name: down_name,
                        destination: base_ptr,
                        dest_len: down_entry.bytes,
                        cast: weight_fill_cast(base.fp16_weights, &down_entry),
                        entry: down_entry,
                    });
                    let up_entry = base.manifest.entries[&up_name].clone();
                    ensure!(
                        up_entry.bytes == 2 * up_rows * up_cols,
                        "{up_name}: {} B does not match [{up_rows}, {up_cols}]",
                        up_entry.bytes
                    );
                    let up_owned = unsafe { s.alloc::<bf16>(up_rows * up_cols)? };
                    let up = matrix(&up_owned, s, up_rows, up_cols)?;
                    requests.push(ResidentRingRequest {
                        name: up_name,
                        destination: pointer(&up_owned, s),
                        dest_len: up_entry.bytes,
                        cast: weight_fill_cast(base.fp16_weights, &up_entry),
                        entry: up_entry,
                    });
                    BlockLinear::LowRank {
                        down,
                        up,
                        owned: vec![down_owned, up_owned],
                    }
                }
            };
            linears.push(linear);
        }
        let linears: [BlockLinear; 6] = linears
            .try_into()
            .map_err(|_| anyhow::anyhow!("block linear count"))?;
        preloaded.insert(layer, linears);
    }
    run_resident_ring(d, &base.reader.dir, &requests, &plan)?;
    Ok(preloaded)
}

pub(in crate::backend::gpu::models) struct ImagePlacementArgs<'a> {
    pub(in crate::backend::gpu::models) sizing: &'a DenseSizing,
    pub(in crate::backend::gpu::models) disk: f64,
    pub(in crate::backend::gpu::models) owned: usize,
    pub(in crate::backend::gpu::models) workers: usize,
    pub(in crate::backend::gpu::models) rows: usize,
}

pub(super) type ImagePlacementChooser<'a> = dyn FnMut(
        &mut H3Budget,
        &ImagePlacementArgs<'_>,
        &mut dyn FnMut(&mut H3Budget, usize) -> Result<BoundFfn>,
    ) -> Result<(
        crate::generate::prefill::DensePlacement,
        usize,
        BoundFfn,
        PlacementFacts,
    )> + 'a;

/// One-shot image DiT placement: binds FFN before placing blocks on the remaining `H3Budget`,
/// deducts placed device and host bytes, and prints one unconditional `h3_image_plan` line.
pub(super) fn choose_single_image_dit(
    budget: &mut H3Budget,
    args: &ImagePlacementArgs<'_>,
    bind_ffn: &mut dyn FnMut(&mut H3Budget, usize) -> Result<BoundFfn>,
    (placement, visits, sample_transient): (Placement, usize, usize),
    upload_and_compute: impl FnOnce() -> Result<(f64, f64)>,
) -> Result<(
    crate::generate::prefill::DensePlacement,
    usize,
    BoundFfn,
    PlacementFacts,
)> {
    let page = budget.device_granularity;
    let sample_charged = if sample_transient == 0 {
        0
    } else {
        stored_allocation_bytes(sample_transient, page)?
    };
    let all_resident = args
        .sizing
        .layers
        .iter()
        .try_fold(0usize, |sum, &b| sum.checked_add(b))
        .context("one-shot image resident extent overflow")?;
    let min_streamed = 2usize
        .checked_mul(args.sizing.layers.iter().copied().max().unwrap_or(0))
        .context("one-shot image slot floor overflow")?;
    let (l, s) = (&args.sizing.layers[..], &args.sizing.source_layers[..]);
    let unified = budget.unified_pool;
    let mapping_for = |p: &DensePlacement| {
        if p.slot_bytes == 0 || unified {
            return 0;
        }
        let pm = crate::generate::prefill::pinned_mapping_bytes;
        let (mut disk, mut host) = (0, 0);
        for ((sl, &h), &b) in p.slots.iter().zip(&p.host).zip(s) {
            if h {
                host += pm(1, b, 1, false);
            } else if sl.is_some() {
                disk += 1;
            }
        }
        (host + pm(args.workers.min(disk), p.slot_bytes, 1, false)).next_multiple_of(page)
    };
    let mapping_min = if unified || all_resident <= min_streamed {
        0
    } else {
        let probe = DensePlacement::with_allocations(l, l, Some(s), min_streamed, 0, 0, 2)?;
        let n = args.workers.min(probe.slots.iter().flatten().count());
        let res = pinned_host_reserve(n, probe.slot_bytes, args.sizing.largest)?;
        let free = budget.spendable_pinned_host().saturating_sub(res);
        let host = dense_host_budget(placement, free, visits)?;
        mapping_for(&DensePlacement::with_allocations(
            l,
            l,
            Some(s),
            min_streamed,
            host,
            0,
            2,
        )?)
    };
    let ffn_pending = args
        .owned
        .checked_add(sample_charged)
        .and_then(|n| n.checked_add(all_resident.min(min_streamed.checked_add(mapping_min)?)))
        .context("one-shot image FFN pending overflow")?;
    let ffn = bind_ffn(budget, ffn_pending)?;
    let mut mapping = 0usize;
    let (mut plan, facts) = loop {
        let pending = sample_charged
            .checked_add(mapping)
            .context("one-shot image mapping overflow")?;
        let layers = (l, s, args.sizing.largest, args.owned, pending);
        let (p, f) = plan_dense_layers(layers, placement, budget, 2, args.workers, visits)?;
        let next = mapping_for(&p);
        if next <= mapping {
            break (p, f);
        }
        mapping = next;
    };
    if placement == Placement::Derived && plan.host_bytes > 0 && plan.disk_bytes > 0 {
        let (pcie, compute_floor) = upload_and_compute()?;
        let stage = crate::generate::prefill::DenseStage {
            device: &args.sizing.layers,
            source: &args.sizing.source_layers,
            visits,
            load_scratch: args.sizing.largest,
            device_staging: 0,
            fill_largest: &args.sizing.fill_largest,
            fill_workers: args.sizing.fill_workers,
            resident_preload_bytes: 0,
            compute_floor,
            read_cost: &[],
            in_place: false,
        };
        if let (_, Some(spread)) = stage.price_pins(&plan, (pcie, args.disk), args.workers) {
            plan = spread;
        }
    }
    charge_dense_placement(
        "dit",
        budget,
        &plan,
        (args.owned + mapping, args.sizing.largest, args.workers),
    )?;
    let used_slots = used_dense_slots(&plan);
    eprintln!(
        "{}",
        serde_json::json!({"h3_image_plan": {
            "mode": "one_shot",
            "placement_mode": format!("{placement:?}"),
            "budget": &budget,
            "ffn": ffn.json(),
            "packed_rows": args.rows,
            "device_budget": facts.device_budget,
            "host_budget": facts.host_budget,
            "device_allocation_granularity": page,
            "owned_block_bytes": args.owned,
            "dit_visits": visits,
            "dit_workers": args.workers,
            "streaming_slots": used_slots,
            "dit": &plan,
        }})
    );
    Ok((plan, args.workers, ffn, facts))
}

#[test]
fn cold_video_prices_first_wait_and_pinned_supply() -> Result<()> {
    let block = 770703360;
    let sizes = [block; 50];
    let stage = DenseStage {
        device: &sizes,
        source: &sizes,
        visits: 8,
        load_scratch: 308281344,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.446,
        read_cost: &[],
        in_place: false,
    };
    let mut cost = ColdVideo {
        disk: 4.5e9,
        pcie: 19.8e9,
        compute: stage.compute_floor,
        pin_seconds_per_byte: 1e-10,
        decoder: 4855000000,
        decoder_read: 2.2,
    };
    let choose = |c: &ColdVideo, device, host, pooled| {
        c.choose(stage, &sizes, (device, host, pooled), (0, 2))
    };
    let full = |c: &ColdVideo| choose(c, 18 * block, 39 << 30, false);
    let fast = full(&cost)?;
    assert_eq!(fast.slots[0], None);
    assert_eq!((fast.resident_bytes, fast.disk_bytes), (block, 49 * block));
    let exact = dense_host_charge(&fast, (stage.load_scratch, 2, block))?;
    assert!(choose(&cost, 2 * block, exact, false).is_ok());
    assert!(choose(&cost, 2 * block, exact - 1, false).is_err());
    assert!(choose(&cost, 2 * block - 1, exact, false).is_err());

    let page = 2 << 20;
    let mapped = |cap| cost.choose(stage, &sizes, (cap, 39 << 30, false), (page, 2));
    let stored = mapped(8 << 30)?;
    assert_eq!((stored.resident_bytes, stored.host_bytes), (block, 0));
    let held = |p: &DensePlacement| p.resident_bytes + used_dense_slots(p) * p.slot_bytes;
    assert!(held(&stored) + 49 * page <= 8 << 30);
    let minimum = 2 * block + sizes.len() * page;
    assert!(mapped(minimum).is_ok());
    assert!(mapped(minimum - 1).is_err());

    cost.pcie = 1e12;
    assert_eq!(full(&cost)?.resident_bytes, block);
    cost.pcie = 19.8e9;
    cost.disk = 0.5e9;
    let slow = full(&cost)?;
    assert_eq!(slow.resident_bytes, 16 * block);
    assert_eq!(slow.host_bytes, 31 * block);
    let small = choose(
        &cost,
        (16usize << 30) - (10 << 30),
        (30usize << 30) - (6 << 30),
        false,
    )?;
    assert!(small.disk_bytes > 0 && small.host_bytes > 0);
    assert!(held(&small) <= 6 << 30);
    let pool = choose(&cost, 6 << 30, 6 << 30, true)?;
    assert_eq!(pool.host_bytes, 0);
    assert!(held(&pool) + dense_host_charge(&pool, (stage.load_scratch, 2, block))? <= 6 << 30);

    cost.decoder_read = 20.0;
    let hoist = full(&cost)?;
    assert_eq!(hoist.disk_bytes, 0);
    assert_eq!(hoist.host_bytes, 34 * block);
    cost.decoder_read = 2.2;
    cost.pin_seconds_per_byte = 1e-8;
    assert_eq!(full(&cost)?.host_bytes, 5 * block);
    Ok(())
}

#[test]
fn cold_image_charges_pinned_mapping() -> Result<()> {
    use super::storage::{FfnPlan, FfnStorage};
    use crate::generate::prefill::{device_reserve, pinned_mapping_bytes};
    let (block, owned, page) = (770_703_360usize, 1_100_800usize, 2usize << 20);
    let sizing = DenseSizing {
        native: true,
        layers: vec![block; 50],
        source_layers: vec![block; 50],
        fill_largest: vec![],
        fill_workers: 0,
        largest: 308_281_344,
        staging: 0,
        transient: 0,
    };
    let ffn = BoundFfn {
        rows: 4103,
        plan: FfnPlan {
            chunk: 4103,
            storage: FfnStorage::HalfAlias,
            allocation: 0,
            workspace: 0,
            tensor_cost: 0.0,
            launches: 3,
        },
        workspace_budget: 0,
    };
    let args = ImagePlacementArgs {
        sizing: &sizing,
        disk: 3.46e9,
        owned,
        workers: 2,
        rows: 4103,
    };
    let mapping = pinned_mapping_bytes(25, block, page, false);
    assert_eq!(mapping, 39_845_888);
    let run = |b: &mut H3Budget| {
        choose_single_image_dit(
            b,
            &args,
            &mut |_, _| Ok(ffn),
            (Placement::Derived, 6, 0),
            || Ok((26.83e9, 0.04754)),
        )
    };
    // Exact R25 boundary charges 39,845,888 B; -1 B drops 1 resident layer.
    let (total, need_r25) = (25_304_104_960usize, owned + 27 * block + mapping);
    for (delta, r, h, rem) in [(0, 25, 25, 0), (1, 24, 26, block - 1)] {
        let mut b = H3Budget::from_measured(
            need_r25 - delta + device_reserve(total),
            total,
            page,
            48usize << 30,
        )?;
        let (p, _, _, _) = run(&mut b)?;
        assert_eq!((p.resident_bytes, p.host_bytes), (r * block, h * block));
        assert_eq!(b.device_remaining, rem);
    }
    // Unified pool charges zero mapping bytes even with disk streaming active.
    let uni_rem = 18 * block;
    let mut uni =
        H3Budget::from_pool(uni_rem + device_reserve(64usize << 30), 64usize << 30, page)?;
    let (p, _, _, _) = run(&mut uni)?;
    let uni_host = dense_host_charge(&p, (sizing.largest, 2, block))?;
    assert!(p.disk_bytes > 0);
    assert_eq!(
        uni.device_remaining,
        uni_rem - owned - p.resident_bytes - 2 * block - uni_host
    );

    // Tight budget with real FfnPlan::price_image: big FFN misses by mapping_min -> picks small FFN;
    // +1 B exact with host-capped mapping_min (24 host + 2 disk = 26 regs, not 50) keeps big FFN.
    let (big_ws, small_ws) = (64usize << 20, 16usize << 20);
    let choices = [
        FfnPlan {
            chunk: 4103,
            storage: FfnStorage::FullAlias,
            allocation: 0,
            workspace: big_ws,
            tensor_cost: 1.0,
            launches: 1,
        },
        FfnPlan {
            chunk: 2052,
            storage: FfnStorage::FullAlias,
            allocation: 0,
            workspace: small_ws,
            tensor_cost: 2.0,
            launches: 2,
        },
    ];
    let host_a4000 = 25_597_560_832usize;
    let map_min = pinned_mapping_bytes(26, block, page, false);
    assert_eq!(map_min, mapping);
    for (delta, exp_chunk) in [(1usize, 2052usize), (0, 4103)] {
        let dev = owned + 2 * block + big_ws + map_min - delta;
        let mut b = H3Budget::from_measured(dev + device_reserve(total), total, page, host_a4000)?;
        let (p, _, chosen, _) = choose_single_image_dit(
            &mut b,
            &args,
            &mut |budget, later| {
                let plan = FfnPlan::price_image(choices.to_vec(), budget, later, (1024, 0, 0))?;
                Ok(BoundFfn {
                    rows: 4103,
                    plan,
                    workspace_budget: plan.workspace,
                })
            },
            (Placement::Derived, 6, 0),
            || Ok((26.83e9, 0.04754)),
        )?;
        assert_eq!(chosen.plan.chunk, exp_chunk);
        assert_eq!((p.resident_bytes, p.host_bytes), (0, 24 * block));
    }
    Ok(())
}
