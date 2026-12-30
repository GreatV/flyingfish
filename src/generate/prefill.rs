#[cfg(any(feature = "cuda", feature = "rocm"))]
mod stage;
mod workspace;

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use self::stage::{
    DenseStage, PricedDense, READER_COUNTS, ReaderPrice, StageRates, pooled_supply_reserve,
    price_reader_order, stage_floors, supply_mapping_bytes, supply_reserve,
    try_price_reader_counts,
};
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use self::stage::{price_dense_stages, try_price_dense_stages};
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) use self::workspace::ExpertSpanLayout;
pub use self::workspace::{
    ExpertWorkspaceBudget, ExpertWorkspaceRequest, WorkspaceBudget, WorkspaceRequest,
};
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
use serde::Serialize;

/// The rows a prefill chunk of a dense model runs on the codes of its quantized projections:
/// NVFP4's bound, a per-channel FP8 model's fused bound and a block FP8 model's bound of the
/// block-scaled kernels.
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn prompt_direct_max_rows(
    format: &crate::model_spec::LinearFormat,
    #[cfg(feature = "cuda")] fp8_direct_rows: std::ops::RangeInclusive<usize>,
    #[cfg(feature = "cuda")] fp8_channel_direct_rows: impl FnOnce() -> Result<usize>,
    #[cfg(feature = "cuda")] nvfp4_direct_max_rows: impl FnOnce() -> Result<usize>,
) -> Result<usize> {
    #[cfg(feature = "cuda")]
    {
        if *format == crate::model_spec::LinearFormat::NvFp4 {
            nvfp4_direct_max_rows()
        } else if *format == crate::model_spec::LinearFormat::Fp8E4m3Channel {
            fp8_channel_direct_rows()
        } else {
            Ok(*fp8_direct_rows.end())
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = format;
        Ok(crate::generate::mtp::MAX_VERIFY_ROWS)
    }
}

/// The row count passed to quantized linear projections and FP8 activation fake-quant:
/// unbucketed `rows` when the format serves `rows` directly on its codes, otherwise `linear_rows`.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn quant_linear_rows(
    format: &crate::model_spec::LinearFormat,
    rows: usize,
    linear_rows: usize,
    direct_quant_rows: std::ops::RangeInclusive<usize>,
    fp8_channel_direct_rows: impl FnOnce() -> Result<usize>,
) -> Result<usize> {
    let direct = match format {
        crate::model_spec::LinearFormat::NvFp4 => direct_quant_rows.contains(&rows),
        crate::model_spec::LinearFormat::Fp8E4m3Channel => {
            (1..=fp8_channel_direct_rows()?).contains(&rows)
        }
        _ => false,
    };
    Ok(if direct { rows } else { linear_rows })
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn dense_prompt_bytes(
    spec: &crate::model_spec::ModelSpec,
    capacity: usize,
    chunk: usize,
    kv: crate::generate::kv::KvFormat,
    direct_max_rows: usize,
) -> Result<usize> {
    ensure!(
        capacity > 0 && chunk > 0 && chunk <= capacity,
        "invalid dense prefill extent"
    );
    if spec.moe.is_some()
        || !matches!(
            spec.linear_format,
            crate::model_spec::LinearFormat::Fp8E4m3Block { .. }
                | crate::model_spec::LinearFormat::Fp8E4m3Channel
                | crate::model_spec::LinearFormat::NvFp4
        )
        || kv != crate::generate::kv::KvFormat::Bf16
        || chunk <= direct_max_rows
        || capacity == chunk
    {
        return Ok(0);
    }
    capacity
        .checked_mul(spec.hidden as usize)
        .and_then(|n| n.checked_mul(2 * std::mem::size_of::<u16>()))
        .context("dense prefill prompt buffer extent overflow")
}

/// Dense prefill workspace and its prompt-buffer bytes. Without an explicit chunk: the
/// default chunk when it needs no prompt buffers; else the default chunk beside the
/// `prompt` bytes when that chunk still needs them; else at most `direct_max_rows`
/// rows without them. An explicit chunk is admitted beside its prompt bytes or rejected.
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn dense_workspace_budget(
    request: WorkspaceRequest,
    direct_max_rows: usize,
    workspace: impl Fn(usize) -> Result<usize>,
    select: impl Fn(usize) -> Result<usize>,
    prompt: impl Fn(usize) -> Result<usize>,
) -> Result<(WorkspaceBudget, usize)> {
    let initial = WorkspaceBudget::new(request, &workspace, &select)?;
    let bytes = prompt(initial.plan.chunk)?;
    if bytes == 0 {
        return Ok((initial, 0));
    }
    let beside = WorkspaceRequest {
        fixed_transient_bytes: request
            .fixed_transient_bytes
            .checked_add(bytes)
            .context("dense prefill fixed bytes overflow")?,
        ..request
    };
    if request.requested.is_some() {
        let budget = WorkspaceBudget::new(beside, &workspace, &select)
            .with_context(|| format!("dense prefill prompt buffers of {bytes} bytes"))?;
        return Ok((budget, bytes));
    }
    // `beside` differs from `request` only in its fixed bytes: an error means no row fits beside them.
    if let Ok(budget) = WorkspaceBudget::new(beside, &workspace, &select)
        && prompt(budget.plan.chunk)? == bytes
    {
        return Ok((budget, bytes));
    }
    let direct = WorkspaceBudget::new(
        WorkspaceRequest {
            capacity: request.capacity.min(direct_max_rows),
            ..request
        },
        &workspace,
        &select,
    )?;
    ensure!(
        prompt(direct.plan.chunk)? == 0,
        "dense prefill direct chunk {} still needs prompt buffers",
        direct.plan.chunk
    );
    Ok((direct, 0))
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn chunk_end(start: usize, expected: usize, rows: usize, total: usize) -> Result<usize> {
    ensure!(
        start == expected && rows > 0,
        "prefill chunks are out of order"
    );
    let end = start
        .checked_add(rows)
        .context("prefill chunk extent overflow")?;
    ensure!(end <= total, "prefill chunk exceeds the request");
    Ok(end)
}
/// Schedule visits of one component times the workload's request count. A one-shot request count is 1.
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) fn placement_visits(per_request: usize, requests: usize) -> Result<usize> {
    ensure!(
        per_request > 0 && requests > 0,
        "dense placement visit count"
    );
    per_request
        .checked_mul(requests)
        .context("dense placement visit count overflow")
}

/// Device memory reserve (`total / 16`) held back for driver, pools, and fragmentation.
pub fn device_reserve(total: usize) -> usize {
    total / 16
}

/// What sizes the KV cache when no capacity is given.
#[derive(Clone, Copy, Debug)]
pub enum KvDemand {
    /// The request's rows: prompt plus generated tokens.
    Request(usize),
    /// Device bytes the weight placement left unused, and the fewest rows a session needs.
    Remainder { bytes: usize, minimum: usize },
}

/// KV rows of `row_bytes` each: a request's rows rounded up to `tile`, or the rows the remainder
/// holds floored to `tile`; at most `max_position`.
pub fn kv_capacity(
    demand: KvDemand,
    row_bytes: usize,
    tile: usize,
    max_position: usize,
) -> Result<usize> {
    ensure!(
        row_bytes > 0 && tile > 0 && max_position > 0,
        "invalid KV geometry: row_bytes={row_bytes} tile={tile} max_position={max_position}"
    );
    match demand {
        KvDemand::Request(need) => {
            ensure!(
                (1..=max_position).contains(&need),
                "request needs {need} KV rows outside 1..={max_position}"
            );
            Ok(need
                .div_ceil(tile)
                .checked_mul(tile)
                .context("KV capacity overflow")?
                .min(max_position))
        }
        KvDemand::Remainder { bytes, minimum } => {
            let rows = (bytes / row_bytes).min(max_position) / tile * tile;
            ensure!(
                rows >= minimum,
                "{bytes} device bytes left by the weight placement hold {rows} KV rows of {row_bytes} bytes, below the {minimum} a session needs"
            );
            Ok(rows)
        }
    }
}

/// Host RAM reserve (`(available / 4).clamp(1 GiB, 4 GiB)`). Equals 4 GiB at 16 GiB+ available;
/// scales on smaller hosts and exceeds `available` below 1 GiB so `checked_sub` errors.
pub fn host_reserve(available: usize) -> usize {
    (available / 4).clamp(1usize << 30, 4usize << 30)
}

/// Pinned-page kernel and driver metadata charge: measured 25-26 B per 4 KiB page, bounded at 32 B (`div_ceil(128)` of page-rounded bytes).
pub fn pinned_host_overhead(bytes: usize) -> usize {
    bytes.div_ceil(4096).saturating_mul(32)
}

/// Each 4 KiB-aligned registration can start at entry 511 of a 512-entry leaf table.
pub fn pinned_mapping_bytes(count: usize, bytes: usize, page: usize, unified: bool) -> usize {
    if unified || bytes == 0 {
        return 0;
    }
    let leaf = (bytes.div_ceil(4096) + 511).div_ceil(512) * 4096;
    let tables = count.saturating_mul(leaf);
    tables.div_ceil(page).saturating_mul(page)
}

#[derive(Clone, Debug, Serialize)]
pub struct DensePlacement {
    pub slots: Vec<Option<usize>>,
    pub host: Vec<bool>,
    pub slot_bytes: usize,
    pub resident_bytes: usize,
    pub host_bytes: usize,
    pub disk_bytes: usize,
}

impl DensePlacement {
    pub fn device_budget(
        free: usize,
        total: usize,
        fixed: usize,
        transient: usize,
        media: usize,
    ) -> Result<usize> {
        free.checked_sub(device_reserve(total))
            .and_then(|n| n.checked_sub(fixed))
            .and_then(|n| n.checked_sub(transient))
            .and_then(|n| n.checked_sub(media))
            .context("dense fixed weights, media and workspace exceed VRAM")
    }

    /// `host_layers` sizes the host/disk tier per layer; `None` makes it the device size, the native BF16 form.
    /// A quantized manifest passes the stored source bytes here and the BF16 tile size in `layers`.
    pub fn new(
        layers: &[usize],
        host_layers: Option<&[usize]>,
        device_bytes: usize,
        host_bytes: usize,
    ) -> Result<Self> {
        Self::with_allocations(layers, layers, host_layers, device_bytes, host_bytes, 0, 2)
    }

    /// Host bytes spent for `visits`. One visit spends none.
    #[cfg(any(test, feature = "cuda", feature = "rocm"))]
    pub(crate) fn host_budget_for_visits(host_bytes: usize, visits: usize) -> Result<usize> {
        ensure!(visits > 0, "dense placement visit count");
        Ok(if visits == 1 { 0 } else { host_bytes })
    }

    pub(crate) fn with_allocations(
        layers: &[usize],
        slot_layers: &[usize],
        host_layers: Option<&[usize]>,
        device_bytes: usize,
        host_bytes: usize,
        streamed_overhead: usize,
        slot_count: usize,
    ) -> Result<Self> {
        ensure!(slot_count == 2, "dense streaming slot count {slot_count}");
        ensure!(
            !layers.is_empty() && layers.iter().all(|&n| n > 0 && n >= streamed_overhead),
            "empty dense layer extent"
        );
        ensure!(
            slot_layers.len() == layers.len() && slot_layers.iter().all(|&n| n > 0),
            "dense slot layer extent differs from resident layers"
        );
        let host_layers = host_layers.unwrap_or(layers);
        ensure!(
            host_layers.len() == layers.len() && host_layers.iter().all(|&n| n > 0),
            "dense host layer extent differs from the device layers"
        );
        let total = layers.iter().try_fold(0usize, |sum, &n| {
            sum.checked_add(n).context("dense weight extent overflow")
        })?;
        let mut plan = Self {
            slots: vec![None; layers.len()],
            host: vec![false; layers.len()],
            slot_bytes: 0,
            resident_bytes: total,
            host_bytes: 0,
            disk_bytes: 0,
        };
        if total <= device_bytes {
            return Ok(plan);
        }
        let (slot, resident, kept) = select_slot(
            layers,
            slot_layers,
            device_bytes,
            streamed_overhead,
            slot_count,
        )?
        .with_context(|| format!("dense fixed tensors and {slot_count} layer slots exceed VRAM"))?;
        let key: Vec<_> = (0..layers.len())
            .map(|i| (layers[i], slot_layers[i], host_layers[i]))
            .collect();
        let streamed: Vec<usize> = (0..layers.len()).filter(|&i| !resident[i]).collect();
        let spread = spread_streamed(&key, &streamed);
        let resident: Vec<bool> = (0..layers.len()).map(|i| !spread.contains(&i)).collect();
        plan.slot_bytes = slot;
        plan.resident_bytes = kept;
        let mut order: Vec<_> = (0..layers.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(layers[i]));
        let mut index = 0;
        for (i, &resident) in resident.iter().enumerate() {
            if !resident {
                plan.slots[i] = Some(index % slot_count);
                index += 1;
            }
        }
        let mut remaining = host_bytes;
        let mut streamed_device = 0usize;
        let mut streamed_source = 0usize;
        for &i in &order {
            if plan.slots[i].is_some() {
                streamed_device += layers[i];
                streamed_source += host_layers[i];
                if host_layers[i] <= remaining {
                    plan.host[i] = true;
                    remaining -= host_layers[i];
                    plan.host_bytes += host_layers[i];
                } else {
                    plan.disk_bytes += host_layers[i];
                }
            }
        }
        ensure!(
            plan.resident_bytes + streamed_device == total,
            "dense device byte conservation"
        );
        ensure!(
            plan.host_bytes + plan.disk_bytes == streamed_source,
            "dense tier byte conservation"
        );
        Ok(plan)
    }
}

fn select_slot(
    layers: &[usize],
    slot_layers: &[usize],
    device_bytes: usize,
    streamed_overhead: usize,
    slot_count: usize,
) -> Result<Option<(usize, Vec<bool>, usize)>> {
    let mut sizes = slot_layers.to_vec();
    sizes.sort_unstable();
    sizes.dedup();
    let mut order: Vec<_> = (0..layers.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(layers[i]));
    let mut best = None;
    for slot in sizes {
        let slots = slot
            .checked_mul(slot_count)
            .context("dense slots overflow")?;
        let setup = layers
            .len()
            .checked_mul(streamed_overhead)
            .and_then(|n| n.checked_add(slots))
            .context("dense streaming setup overflow")?;
        let Some(mut remaining) = device_bytes.checked_sub(setup) else {
            continue;
        };
        let mut resident = vec![false; layers.len()];
        let mut required = 0usize;
        for &i in &order {
            if slot_layers[i] > slot {
                required += layers[i] - streamed_overhead;
                resident[i] = true;
            }
        }
        let Some(available) = remaining.checked_sub(required) else {
            continue;
        };
        remaining = available;
        for &i in &order {
            if !resident[i] && layers[i] - streamed_overhead <= remaining {
                resident[i] = true;
                remaining -= layers[i] - streamed_overhead;
            }
        }
        let kept = layers
            .iter()
            .zip(&resident)
            .filter_map(|(&bytes, &kept)| kept.then_some(bytes))
            .sum::<usize>();
        if best
            .as_ref()
            .is_none_or(|(_, _, previous)| kept > *previous)
        {
            best = Some((slot, resident, kept));
        }
    }
    Ok(best)
}

#[derive(Debug, Serialize)]
pub struct Plan {
    pub chunk: usize,
    pub requested_chunk: Option<usize>,
    pub free_bytes: usize,
    pub reserve_bytes: usize,
    pub row_bytes: usize,
    pub row_limit: usize,
    pub alignment: usize,
}

impl Plan {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn classic_row_bytes(c: &Config, draft_row_bytes: usize) -> usize {
        (4 * c.hidden_size + c.qkv_dim() + 3 * c.intermediate_size) * 2
            + 4
            + c.num_attention_heads * 4
            + draft_row_bytes
    }

    pub fn new(request: WorkspaceRequest) -> Result<Self> {
        Self::budget(
            request.capacity,
            request.requested,
            request.free_after_resident,
            request.total,
            request.alignment,
            request.row_bytes,
            request.fixed_transient_bytes,
        )
    }

    fn budget(
        capacity: usize,
        requested: Option<usize>,
        free: usize,
        total: usize,
        alignment: usize,
        row_bytes: usize,
        fixed_transient_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            alignment > 0 && row_bytes > 0,
            "invalid prefill alignment or row size"
        );
        ensure!(free <= total, "free VRAM exceeds total VRAM");
        let reserve_bytes = device_reserve(total);
        let available = free
            .checked_sub(reserve_bytes)
            .and_then(|n| n.checked_sub(fixed_transient_bytes))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "prefill fixed reservations exceed VRAM: fixed={fixed_transient_bytes} reserve={reserve_bytes} available={free}"
                )
            })?;
        let row_limit = capacity.min(available / row_bytes);
        ensure!(
            row_limit > 0,
            "prefill workspace cannot fit one row: required={row_bytes} available={available} fixed_bytes={fixed_transient_bytes}"
        );
        let chunk = if let Some(chunk) = requested {
            ensure!(
                chunk > 0 && chunk <= row_limit,
                "requested prefill chunk {chunk} exceeds row budget {row_limit}: required={} available={available}",
                chunk
                    .checked_mul(row_bytes)
                    .context("prefill byte count overflow")?
            );
            chunk
        } else if row_limit < alignment {
            row_limit
        } else {
            let tiles = row_limit / alignment;
            alignment * (1usize << (usize::BITS - 1 - tiles.leading_zeros()))
        };
        Ok(Self {
            chunk,
            requested_chunk: requested,
            free_bytes: free,
            reserve_bytes,
            row_bytes,
            row_limit,
            alignment,
        })
    }
}

/// The layers of `streamed` re-chosen so each key's count is spread evenly over that key's layers:
/// the `j`-th of `m` streamed layers of a key held by `g` layers (ascending) is the
/// `(g - 1 - (m - 1 - j) g / m)`-th of them, so the last of that key is streamed and the first
/// streamed one follows `ceil(g / m) - 1` resident ones, at least one when `m < g`.
fn spread_streamed<K: Copy + Ord>(key: &[K], streamed: &[usize]) -> Vec<usize> {
    let mut keys: Vec<K> = streamed.iter().map(|&index| key[index]).collect();
    keys.sort_unstable();
    keys.dedup();
    let mut out = Vec::with_capacity(streamed.len());
    for size in keys {
        let group: Vec<usize> = (0..key.len()).filter(|&i| key[i] == size).collect();
        let g = group.len();
        let m = streamed.iter().filter(|&&i| key[i] == size).count();
        out.extend((0..m).map(|j| group[g - 1 - (m - 1 - j) * g / m]));
    }
    out
}

#[cfg(test)]
mod tests;
