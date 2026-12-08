#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::config::Config;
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
        Ok(crate::mtp::MAX_VERIFY_ROWS)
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
    kv: crate::kv::KvFormat,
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
        || kv != crate::kv::KvFormat::Bf16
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

#[cfg(any(feature = "cuda", test))]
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

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[derive(Clone, Copy)]
pub(crate) struct DenseStage<'a> {
    pub device: &'a [usize],
    pub source: &'a [usize],
    pub visits: usize,
    pub load_scratch: usize,
    pub device_staging: usize,
    pub fill_largest: &'a [usize],
    pub fill_workers: usize,
    pub resident_preload_bytes: usize,
    /// Lower bound on the compute of one layer in seconds. The fill of a streamed layer hides
    /// behind the compute of the layers before it; 0 hides nothing.
    pub compute_floor: f64,
}

/// Reader counts a disk supply takes, ascending: the calibration measures every count and a
/// placement prices every count of the first stage.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) const READER_COUNTS: [usize; 4] = [1, 2, 4, 8];
/// Of the reader counts priced within this fraction of the least price, the fewest readers win.
#[cfg(any(feature = "cuda", feature = "rocm"))]
const READER_MARGIN: f64 = 0.05;

/// Host bytes a disk supply holds while `disk_layers` of a plan stay on disk: one slot of
/// `slot_bytes` and one `scratch` buffer per worker, `workers` at most and never more than
/// the disk layers, which is the slot count the supply spawns.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn supply_reserve(
    (slot_bytes, scratch, disk_layers, workers): (usize, usize, usize, usize),
) -> Result<usize> {
    slot_bytes
        .checked_add(scratch)
        .and_then(|per_worker| workers.min(disk_layers).checked_mul(per_worker))
        .context("dense supply reserve overflow")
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

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl DenseStage<'_> {
    pub(crate) fn minimum_device_bytes(self, page: usize) -> Result<usize> {
        self.choices(usize::MAX, page)?
            .into_iter()
            .map(|(bytes, _)| bytes)
            .min()
            .context("resident stage has no legal device tier")
    }

    /// The least pool bytes a one-pool placement of the stage holds beyond its device tier: over
    /// the stage's candidates the least of its device bytes, its supply reserve at `readers` and
    /// the pinned-page metadata of its ring, less the tier. The optional decoder preload ring is
    /// omitted because `try_price_dense_stages` accepts placements with `keeps_preload_ring = false`.
    fn pooled_tier(self, (readers, page): (usize, usize)) -> Result<usize> {
        let tier = self.minimum_device_bytes(page)?;
        self.choices(usize::MAX, page)?
            .into_iter()
            .map(|(device, plan)| {
                let disk_layers = plan.slots.iter().flatten().count();
                let ring_slot = plan.slot_bytes.max(self.device_staging);
                let reserve = supply_reserve((ring_slot, self.load_scratch, disk_layers, readers))?;
                let ring = readers
                    .min(disk_layers)
                    .checked_mul(ring_slot)
                    .context("resident supply ring overflow")?;
                Ok((device + reserve + pinned_host_overhead(ring)).saturating_sub(tier))
            })
            .try_fold(usize::MAX, |least, held| held.map(|held| least.min(held)))
    }

    fn choices(self, limit: usize, page: usize) -> Result<Vec<(usize, DensePlacement)>> {
        ensure!(
            !self.device.is_empty()
                && self.source.len() == self.device.len()
                && self.visits > 0
                && self.compute_floor.is_finite()
                && self.compute_floor >= 0.0
                && self.device.iter().chain(self.source).all(|&n| n > 0),
            "invalid resident stage extent"
        );
        let mut order: Vec<_> = (0..self.device.len()).collect();
        order.sort_by_key(|&index| std::cmp::Reverse(self.device[index]));
        let mut out = Vec::new();
        let mut resident_bytes = 0usize;
        let mut resident_device = 0usize;
        let charge = |bytes: usize| {
            bytes
                .div_ceil(page)
                .checked_mul(page)
                .context("resident stage device allocation overflow")
        };
        for first in 0..=order.len() {
            let streamed = spread_streamed(self.device, &order[first..]);
            let slot_bytes = streamed
                .iter()
                .map(|&index| self.device[index])
                .max()
                .unwrap_or(0);
            let slots = charge(slot_bytes)?
                .checked_add(if streamed.is_empty() { 0 } else { page })
                .and_then(|n| n.checked_mul(2))
                .context("resident upload and mapping slots overflow")?;
            let staging = if streamed.is_empty() {
                0
            } else {
                charge(self.device_staging)?
            };
            let device = slots
                .checked_add(staging)
                .and_then(|bytes| bytes.checked_add(resident_device))
                .context("resident stage device extent overflow")?;
            if device <= limit {
                let mut slots = vec![None; order.len()];
                let mut slot = 0;
                let mut disk_bytes = 0usize;
                for (index, bytes) in self.source.iter().enumerate() {
                    if streamed.contains(&index) {
                        slots[index] = Some(slot % 2);
                        slot += 1;
                        disk_bytes = disk_bytes
                            .checked_add(*bytes)
                            .context("resident disk extent overflow")?;
                    }
                }
                out.push((
                    device,
                    DensePlacement {
                        host: vec![false; slots.len()],
                        slots,
                        slot_bytes,
                        resident_bytes,
                        host_bytes: 0,
                        disk_bytes,
                    },
                ));
            }
            if let Some(&index) = order.get(first) {
                resident_bytes = resident_bytes
                    .checked_add(self.device[index])
                    .context("resident stage weight extent overflow")?;
                resident_device = resident_device
                    .checked_add(charge(self.device[index])?)
                    .context("resident stage device allocation overflow")?;
            }
        }
        Ok(out)
    }

    /// Seconds over the visits that the stream waits on weights: the end of the last layer's
    /// compute less the compute itself, every layer computing for `compute`. An upload waits for
    /// its read, for the upload before it and for the compute that frees its device slot.
    fn price(self, plan: &DensePlacement, (pcie, disk): (f64, f64), compute: f64) -> f64 {
        let mut read_at = 0.0f64;
        let mut upload_at = 0.0f64;
        let mut compute_at = 0.0f64;
        let mut compute_sum = 0.0f64;
        let mut reusable = [0.0f64; 2];
        let mut idle_at = [0.0f64; 2];
        let mut next = 0;
        for (layer, slot) in plan.slots.iter().enumerate() {
            let Some(slot) = *slot else {
                compute_at += compute;
                compute_sum += compute;
                continue;
            };
            let bytes = self.source[layer] as f64;
            if !plan.host[layer] {
                read_at = read_at.max(reusable[next]) + bytes / disk;
            }
            upload_at = upload_at.max(read_at).max(idle_at[slot]) + bytes / pcie;
            if !plan.host[layer] {
                reusable[next] = upload_at;
                next ^= 1;
            }
            compute_at = compute_at.max(upload_at) + compute;
            idle_at[slot] = compute_at;
            compute_sum += compute;
        }
        (compute_at - compute_sum).max(0.0) * self.visits as f64
    }

    fn pin(self, plan: &mut DensePlacement, layer: usize) {
        let bytes = self.source[layer];
        plan.host[layer] = true;
        plan.host_bytes += bytes;
        plan.disk_bytes -= bytes;
    }

    /// `workers` is the reader count of the stage's own supply: its reserve is charged for it.
    fn host_options(
        self,
        plan: &DensePlacement,
        rates: (f64, f64),
        workers: usize,
    ) -> Result<HostOptions> {
        ensure!(
            self.fill_largest.is_empty() || self.fill_largest.len() == self.source.len(),
            "dense stage fill tensor count differs from layer count"
        );
        let disk_layers = plan.slots.iter().flatten().count();
        let ring_slot = plan.slot_bytes.max(self.device_staging);
        let reserve = |pinned: usize| {
            supply_reserve((ring_slot, self.load_scratch, disk_layers - pinned, workers))
        };
        let full = reserve(0)?;
        let mut plan = plan.clone();
        let mut choices = vec![HostChoice {
            held: full,
            reserve: full,
            fill_bounce: 0,
            layers: 0,
            seconds: self.price(&plan, rates, self.compute_floor),
        }];
        let mut layers = 0;
        let mut max_fill_tensor = 0usize;
        for layer in 0..plan.slots.len() {
            if plan.slots[layer].is_some() {
                self.pin(&mut plan, layer);
                layers += 1;
                max_fill_tensor =
                    max_fill_tensor.max(self.fill_largest.get(layer).copied().unwrap_or(0));
                let fill_bounce = self
                    .fill_workers
                    .checked_mul(max_fill_tensor)
                    .context("resident fill bounce overflow")?;
                let reserve = reserve(layers)?;
                choices.push(HostChoice {
                    held: plan
                        .host_bytes
                        .checked_add(reserve)
                        .context("resident host tier extent overflow")?,
                    reserve,
                    fill_bounce,
                    layers,
                    seconds: self.price(&plan, rates, self.compute_floor),
                });
            }
        }
        // A choice that another matches on seconds, held bytes, fill bounce and pinned layers,
        // with one of them lower, leaves the set; the pinned layers are the device mapping pages
        // it needs.
        let dominated = |index: usize| {
            let choice = &choices[index];
            choices.iter().enumerate().any(|(other, rival)| {
                other != index
                    && rival.seconds <= choice.seconds
                    && rival.held <= choice.held
                    && rival.fill_bounce <= choice.fill_bounce
                    && rival.layers <= choice.layers
                    && (rival.seconds < choice.seconds
                        || rival.held < choice.held
                        || rival.fill_bounce < choice.fill_bounce
                        || rival.layers < choice.layers)
            })
        };
        let keep: Vec<_> = (0..choices.len()).map(|index| !dominated(index)).collect();
        let choices: Vec<_> = choices
            .into_iter()
            .zip(keep)
            .filter_map(|(choice, keep)| keep.then_some(choice))
            .collect();
        Ok(HostOptions {
            tail: choices.partition_point(|choice| choice.reserve == full),
            least: choices.iter().map(|choice| choice.held).min().unwrap_or(0),
            choices,
        })
    }

    fn pin_layers(self, plan: &DensePlacement, count: usize) -> DensePlacement {
        let mut plan = plan.clone();
        let mut remaining = count;
        for layer in 0..plan.slots.len() {
            if remaining > 0 && plan.slots[layer].is_some() {
                self.pin(&mut plan, layer);
                remaining -= 1;
            }
        }
        plan
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
struct HostChoice {
    /// Host bytes the choice holds: its pinned tiers and its supply.
    held: usize,
    reserve: usize,
    fill_bounce: usize,
    layers: usize,
    seconds: f64,
}

/// The host choices of one stage beside one base placement, in recorded order: seconds fall
/// with every later choice, and no choice is matched by another on seconds, held bytes and
/// pinned layers with one of them lower. The leading run holds every ring worker's reserve;
/// the tail holds fewer once pinning leaves the stage fewer disk layers than ring workers.
#[cfg(any(feature = "cuda", feature = "rocm"))]
struct HostOptions {
    choices: Vec<HostChoice>,
    tail: usize,
    least: usize,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl HostOptions {
    /// The choices holding at most `room` host bytes, from the most pinned to the least: a tie
    /// in seconds goes to the choice that pins the most and holds the least among those that fit.
    fn fitting(&self, room: usize) -> impl Iterator<Item = &HostChoice> + '_ {
        self.choices
            .iter()
            .rev()
            .filter(move |choice| choice.held <= room)
    }

    /// The last choice holding at most `room` host bytes with at most `mappings` host mappings.
    fn last_fitting(&self, room: usize, mappings: usize) -> Option<&HostChoice> {
        let fits = |choice: &HostChoice| choice.held <= room && choice.layers <= mappings;
        let lead = self.choices[..self.tail].partition_point(|choice| fits(choice));
        let mut last = lead.checked_sub(1);
        for index in self.tail..self.choices.len() {
            if fits(&self.choices[index]) {
                last = Some(index);
            }
        }
        last.map(|index| &self.choices[index])
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) struct PricedDense {
    pub plans: [DensePlacement; 3],
    pub device_bytes: [usize; 3],
    /// Weight seconds of the placed plans per stage: with no compute to hide behind, and as priced.
    pub fill_seconds: [f64; 3],
    pub exposed_seconds: [f64; 3],
    pub decoder_resident_seconds: Option<f64>,
    pub decoder_streamed_seconds: Option<f64>,
    pub keeps_preload_ring: bool,
    /// Readers each stage's supply spawns.
    pub stage_workers: [usize; 3],
    /// The transfer rates the placement was priced at.
    pub rates: StageRates,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl PricedDense {
    /// The placement's price: the three stages' weight seconds a request with the decoder's
    /// dispatch, at the better decoder tier.
    pub(crate) fn seconds(&self) -> f64 {
        self.decoder_resident_seconds
            .into_iter()
            .chain(self.decoder_streamed_seconds)
            .min_by(f64::total_cmp)
            .expect("a recorded placement priced a decoder tier")
    }
}

/// The price at one reader count of the first stage: its read rate, and the placement's price
/// at that count and whether that placement keeps the decoder's preload ring, `None` where no
/// placement fits.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct ReaderPrice {
    pub workers: usize,
    pub rate: f64,
    pub seconds: Option<f64>,
    pub ring: Option<bool>,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[derive(Default)]
struct BestDense {
    best: Option<(f64, [DensePlacement; 3], [usize; 3])>,
    decoder_resident_seconds: Option<f64>,
    decoder_streamed_seconds: Option<f64>,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl BestDense {
    fn record(
        &mut self,
        stages: [DenseStage<'_>; 3],
        base: [&DensePlacement; 3],
        device_base: [usize; 3],
        chosen: [&HostChoice; 3],
        (decoder_dispatch, device_page): (f64, usize),
    ) {
        let seconds = chosen[0].seconds + chosen[1].seconds + chosen[2].seconds + decoder_dispatch;
        let alternative = if base[2].slot_bytes == 0 {
            &mut self.decoder_resident_seconds
        } else {
            &mut self.decoder_streamed_seconds
        };
        if alternative.is_none_or(|other| seconds < other) {
            *alternative = Some(seconds);
        }
        if self
            .best
            .as_ref()
            .is_none_or(|(previous, _, _)| seconds < *previous)
        {
            self.best = Some((
                seconds,
                [
                    stages[0].pin_layers(base[0], chosen[0].layers),
                    stages[1].pin_layers(base[1], chosen[1].layers),
                    stages[2].pin_layers(base[2], chosen[2].layers),
                ],
                [
                    device_base[0] + chosen[0].layers * device_page,
                    device_base[1] + chosen[1].layers * device_page,
                    device_base[2] + chosen[2].layers * device_page,
                ],
            ));
        }
    }

    fn finish(
        self,
        stages: [DenseStage<'_>; 3],
        rates: StageRates,
        (keeps_preload_ring, stage_workers): (bool, [usize; 3]),
    ) -> Option<PricedDense> {
        let rate = |stage: usize| (rates.pcie, rates.disk[stage]);
        self.best.map(|(_, plans, device_bytes)| PricedDense {
            fill_seconds: std::array::from_fn(|stage| {
                stages[stage].price(&plans[stage], rate(stage), 0.0)
            }),
            exposed_seconds: std::array::from_fn(|stage| {
                stages[stage].price(&plans[stage], rate(stage), stages[stage].compute_floor)
            }),
            plans,
            device_bytes,
            decoder_resident_seconds: self.decoder_resident_seconds,
            decoder_streamed_seconds: self.decoder_streamed_seconds,
            keeps_preload_ring,
            stage_workers,
            rates,
        })
    }
}

/// Transfer rates of the priced stages: the pinned upload rate, each stage's own aggregate read
/// rate over the files it reads, and the first stage's at every count of [`READER_COUNTS`].
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[derive(Clone, Copy)]
pub(crate) struct StageRates {
    pub pcie: f64,
    pub disk: [f64; 3],
    pub readers: [f64; 4],
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl From<(f64, f64)> for StageRates {
    /// One read rate for every stage, at every reader count.
    fn from((pcie, disk): (f64, f64)) -> Self {
        Self {
            pcie,
            disk: [disk; 3],
            readers: [disk; 4],
        }
    }
}

/// The priced placement with every stage's supply at `ring_workers` readers, a placement that
/// fits or an error.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn price_dense_stages(
    stages: [DenseStage<'_>; 3],
    (device_limit, host_limit, device_page): (usize, usize, usize),
    rates: impl Into<StageRates>,
    ring_workers: usize,
) -> Result<PricedDense> {
    try_price_dense_stages(
        stages,
        (device_limit, host_limit, device_page),
        rates.into(),
        0.0,
        [ring_workers; 3],
        false,
    )?
    .with_context(|| {
        format!(
            "resident slots and weights cannot fit device={device_limit} host={host_limit} bytes"
        )
    })
}

/// The priced placement whose supplies spawn `stage_workers` readers, one count a stage:
/// `None` where no placement fits. On one pool of host and device (`one_pool`) no stage pins a
/// layer: each supply's reserve, the pinned-page metadata of its ring and the decoder's preload
/// ring are held out of `device_limit`.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn try_price_dense_stages(
    stages: [DenseStage<'_>; 3],
    (device_limit, host_limit, device_page): (usize, usize, usize),
    rates: impl Into<StageRates>,
    decoder_stream_layer_seconds: f64,
    stage_workers: [usize; 3],
    one_pool: bool,
) -> Result<Option<PricedDense>> {
    let rates = rates.into();
    let rate = |stage: usize| (rates.pcie, rates.disk[stage]);
    ensure!(
        [rates.pcie, rates.disk[0], rates.disk[1], rates.disk[2]]
            .into_iter()
            .all(|n| n.is_finite() && n > 0.0),
        "invalid resident placement transfer rates"
    );
    ensure!(
        stage_workers.into_iter().all(|workers| workers > 0),
        "dense supply worker counts {stage_workers:?}"
    );
    ensure!(device_page > 0, "invalid resident device page size");
    let choices = [
        stages[0].choices(device_limit, device_page)?,
        stages[1].choices(device_limit, device_page)?,
        stages[2].choices(device_limit, device_page)?,
    ];
    let decoder_dispatch: Vec<_> = choices[2]
        .iter()
        .map(|(_, plan)| {
            decoder_stream_layer_seconds
                * (stages[2].visits * plan.slots.iter().flatten().count()) as f64
        })
        .collect();
    let options = [
        choices[0]
            .iter()
            .map(|(_, plan)| stages[0].host_options(plan, rate(0), stage_workers[0]))
            .collect::<Result<Vec<_>>>()?,
        choices[1]
            .iter()
            .map(|(_, plan)| stages[1].host_options(plan, rate(1), stage_workers[1]))
            .collect::<Result<Vec<_>>>()?,
        choices[2]
            .iter()
            .map(|(_, plan)| stages[2].host_options(plan, rate(2), stage_workers[2]))
            .collect::<Result<Vec<_>>>()?,
    ];
    let mut with_ring = BestDense::default();
    let mut fallback = BestDense::default();
    if one_pool {
        for (i, (d0, c0)) in choices[0].iter().enumerate() {
            for (j, (d1, c1)) in choices[1].iter().enumerate() {
                for (k, (d2, c2)) in choices[2].iter().enumerate() {
                    // A stage's first choice pins no layer and holds its whole supply reserve
                    // and the pinned-page metadata of its ring.
                    let held = [&options[0][i], &options[1][j], &options[2][k]]
                        .map(|stage| stage.choices[0].held);
                    let pinned = [(c0, 0), (c1, 1), (c2, 2)].into_iter().try_fold(
                        0usize,
                        |pinned, (plan, stage)| {
                            let ring_slot = plan.slot_bytes.max(stages[stage].device_staging);
                            let readers =
                                stage_workers[stage].min(plan.slots.iter().flatten().count());
                            pinned
                                .checked_add(
                                    ring_slot
                                        .checked_mul(readers)
                                        .context("resident supply ring overflow")?,
                                )
                                .context("resident pinned ring overflow")
                        },
                    )?;
                    let supply = held
                        .into_iter()
                        .try_fold(pinned_host_overhead(pinned), usize::checked_add)
                        .context("resident pooled supply extent overflow")?;
                    let Some(host_room) = host_limit.checked_sub(supply) else {
                        continue;
                    };
                    let Some(room) = device_limit
                        .checked_sub(*d0)
                        .and_then(|n| n.checked_sub(*d1))
                        .and_then(|n| n.checked_sub(*d2))
                        .and_then(|n| n.checked_sub(supply))
                    else {
                        continue;
                    };
                    let preload_bytes = if c2.resident_bytes > 0 {
                        stages[2].resident_preload_bytes
                    } else {
                        0
                    };
                    let chosen = [
                        &options[0][i].choices[0],
                        &options[1][j].choices[0],
                        &options[2][k].choices[0],
                    ];
                    if room.min(host_room) >= preload_bytes {
                        with_ring.record(
                            stages,
                            [c0, c1, c2],
                            [*d0, *d1, *d2],
                            chosen,
                            (decoder_dispatch[k], device_page),
                        );
                    } else if with_ring.best.is_none() {
                        fallback.record(
                            stages,
                            [c0, c1, c2],
                            [*d0, *d1, *d2],
                            chosen,
                            (decoder_dispatch[k], device_page),
                        );
                    }
                }
            }
        }
        return Ok(if with_ring.best.is_some() {
            with_ring.finish(stages, rates, (true, stage_workers))
        } else {
            fallback.finish(stages, rates, (false, stage_workers))
        });
    }
    for (i, (d0, c0)) in choices[0].iter().enumerate() {
        for (j, (d1, c1)) in choices[1].iter().enumerate() {
            for (k, (d2, c2)) in choices[2].iter().enumerate() {
                let Some(mapping_capacity) = d0
                    .checked_add(*d1)
                    .and_then(|n| n.checked_add(*d2))
                    .and_then(|n| device_limit.checked_sub(n))
                    .map(|room| room / device_page)
                else {
                    continue;
                };
                let (firsts, seconds, decoder) = (&options[0][i], &options[1][j], &options[2][k]);
                let Some(room) = host_limit
                    .checked_sub(seconds.least)
                    .and_then(|n| n.checked_sub(decoder.least))
                else {
                    continue;
                };
                let preload_bytes = if c2.resident_bytes > 0 {
                    stages[2].resident_preload_bytes
                } else {
                    0
                };
                for first in firsts.fitting(room) {
                    let Some(mappings) = mapping_capacity.checked_sub(first.layers) else {
                        continue;
                    };
                    let room = host_limit - first.held - decoder.least;
                    for second in seconds.fitting(room) {
                        let Some(mappings) = mappings.checked_sub(second.layers) else {
                            continue;
                        };
                        let room = host_limit - first.held - second.held;
                        let coexisting = first
                            .fill_bounce
                            .checked_add(second.fill_bounce)
                            .and_then(|n| n.checked_add(preload_bytes))
                            .context("resident preload coexisting host bytes overflow")?;
                        if let Some(ring_room) = room.checked_sub(coexisting)
                            && let Some(last) = decoder.last_fitting(ring_room, mappings)
                        {
                            with_ring.record(
                                stages,
                                [c0, c1, c2],
                                [*d0, *d1, *d2],
                                [first, second, last],
                                (decoder_dispatch[k], device_page),
                            );
                        }
                        if with_ring.best.is_none()
                            && let Some(last) = decoder.last_fitting(room, mappings)
                        {
                            fallback.record(
                                stages,
                                [c0, c1, c2],
                                [*d0, *d1, *d2],
                                [first, second, last],
                                (decoder_dispatch[k], device_page),
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(if with_ring.best.is_some() {
        with_ring.finish(stages, rates, (true, stage_workers))
    } else {
        fallback.finish(stages, rates, (false, stage_workers))
    })
}

/// The least priced placement over the first stage's reader counts, the second and the third
/// stage at `other_workers`: `rates.readers` holds the first stage's read rate at every count of
/// [`READER_COUNTS`]. Of two counts whose placements differ in keeping the decoder's preload
/// ring the one that keeps it comes first; then the least price wins, and a count priced within
/// [`READER_MARGIN`] of the least takes fewer readers. Returns with the placement the price at
/// every count, `None` where none fits.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn try_price_reader_counts(
    stages: [DenseStage<'_>; 3],
    (device_limit, host_limit, device_page): (usize, usize, usize),
    rates: StageRates,
    decoder_stream_layer_seconds: f64,
    other_workers: [usize; 2],
    one_pool: bool,
) -> Result<Option<(PricedDense, [ReaderPrice; 4])>> {
    ensure!(
        rates
            .readers
            .iter()
            .all(|rate| rate.is_finite() && *rate > 0.0),
        "invalid first stage reader rates {:?}",
        rates.readers
    );
    let mut solved: [Option<PricedDense>; 4] = [const { None }; 4];
    for (index, solved) in solved.iter_mut().enumerate() {
        let count = READER_COUNTS[index];
        *solved = try_price_dense_stages(
            stages,
            (device_limit, host_limit, device_page),
            StageRates {
                pcie: rates.pcie,
                disk: [rates.readers[index], rates.disk[1], rates.disk[2]],
                readers: rates.readers,
            },
            decoder_stream_layer_seconds,
            [count, other_workers[0], other_workers[1]],
            one_pool,
        )?;
    }
    let ring = solved
        .iter()
        .flatten()
        .any(|priced| priced.keeps_preload_ring);
    let keeps = |priced: &&PricedDense| priced.keeps_preload_ring == ring;
    let Some(least) = solved
        .iter()
        .flatten()
        .filter(keeps)
        .map(PricedDense::seconds)
        .min_by(f64::total_cmp)
    else {
        return Ok(None);
    };
    let within = least * (1.0 + READER_MARGIN);
    let prices = std::array::from_fn(|index| ReaderPrice {
        workers: READER_COUNTS[index],
        rate: rates.readers[index],
        seconds: solved[index].as_ref().map(PricedDense::seconds),
        ring: solved[index]
            .as_ref()
            .map(|priced| priced.keeps_preload_ring),
    });
    let (priced, _) = solved
        .into_iter()
        .zip(prices)
        .filter_map(|(solved, price)| solved.map(|priced| (priced, price)))
        .find(|(_, price)| {
            price.ring == Some(ring) && price.seconds.is_some_and(|seconds| seconds <= within)
        })
        .expect("the least priced placement keeps the ring flag and lies within its own margin");
    Ok(Some((priced, prices)))
}

/// The device mapping pages of the supplies' host slots: a supply spawns one pinned host slot a
/// reader, never more than its stage's layers, and a pinned buffer takes a device mapping page.
/// The first stage is taken at its greatest count of [`READER_COUNTS`]. A resident session holds
/// these bytes above the floors its workspaces are chosen within and out of the device limit its
/// placement is priced in.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn supply_mapping_bytes(
    stages: [DenseStage<'_>; 3],
    other_workers: [usize; 2],
    device_page: usize,
) -> Result<usize> {
    let counts = [
        READER_COUNTS[READER_COUNTS.len() - 1],
        other_workers[0],
        other_workers[1],
    ];
    stages
        .iter()
        .zip(counts)
        .try_fold(0usize, |slots, (stage, count)| {
            slots
                .checked_add(count.min(stage.source.len()))
                .context("resident supply slot count overflow")
        })?
        .checked_mul(device_page)
        .context("resident supply mapping bytes overflow")
}

/// The pooled tiers of a resident session's stages on one pool: the first stage at its least
/// reader count of [`READER_COUNTS`], the other two at `other_workers`. A resident session
/// includes them in the floors its workspaces are chosen within.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn pooled_supply_reserve(
    stages: [DenseStage<'_>; 3],
    (other_workers, device_page): ([usize; 2], usize),
) -> Result<usize> {
    let counts = [READER_COUNTS[0], other_workers[0], other_workers[1]];
    stages
        .iter()
        .zip(counts)
        .try_fold(0usize, |bytes, (stage, readers)| {
            bytes
                .checked_add(stage.pooled_tier((readers, device_page))?)
                .context("resident pooled supply reserve overflow")
        })
}

/// The device bytes a resident session holds before its workspaces are chosen: `base`, the
/// stages' tier floors and the supplies' mapping pages.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn stage_floors(
    stages: [DenseStage<'_>; 3],
    (base, supply_mapping, device_page): (usize, usize, usize),
) -> Result<usize> {
    stages
        .iter()
        .try_fold(base, |bytes, stage| {
            bytes
                .checked_add(stage.minimum_device_bytes(device_page)?)
                .context("resident tier floor overflow")
        })?
        .checked_add(supply_mapping)
        .context("resident supply mapping floor overflow")
}

#[cfg(test)]
#[path = "prefill_tests.rs"]
mod tests;

/// Shared budget input for models with persistent mixer state and per-operator scratch.
/// `free_after_resident` is sampled after weights, KV/state and layer arena allocation;
/// they are recorded in the ledger but are not subtracted a second time.
#[derive(Debug, Serialize)]
pub struct WorkspaceBudget {
    pub plan: Plan,
    pub operator_workspace_bytes: usize,
    pub planned_transient_bytes: usize,
    pub accounting: &'static str,
}
#[derive(Clone, Copy, Debug)]
pub struct WorkspaceRequest {
    pub capacity: usize,
    pub requested: Option<usize>,
    pub free_after_resident: usize,
    pub total: usize,
    pub alignment: usize,
    pub row_bytes: usize,
    pub fixed_transient_bytes: usize,
}
impl WorkspaceBudget {
    /// `workspace(rows)` must be monotone and include every simultaneously live
    /// operator temporary, with alignment. Sequential operators contribute their max.
    /// `select` bounds the DEFAULT chunk only; an explicit `requested` chunk is
    /// admitted as given, up to the same row limit.
    pub fn new(
        request: WorkspaceRequest,
        workspace: impl Fn(usize) -> Result<usize>,
        select: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Self> {
        Self::with_reserve(request, request.total / 16, 1, workspace, select)
    }

    fn with_reserve(
        request: WorkspaceRequest,
        reserve: usize,
        minimum_rows: usize,
        workspace: impl Fn(usize) -> Result<usize>,
        select: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Self> {
        let WorkspaceRequest {
            capacity,
            requested,
            free_after_resident,
            total,
            alignment,
            row_bytes,
            fixed_transient_bytes,
        } = request;
        ensure!(
            capacity > 0 && alignment > 0 && row_bytes > 0 && free_after_resident <= total,
            "invalid workspace budget"
        );
        ensure!(
            minimum_rows > 0 && minimum_rows <= capacity,
            "workspace row floor {minimum_rows} outside capacity {capacity}"
        );
        let available = free_after_resident.checked_sub(reserve).with_context(|| {
            format!("VRAM reserve {reserve} exceeds free memory {free_after_resident}")
        })?;
        let bytes = |rows: usize| -> Result<usize> {
            let operator_bytes = workspace(rows)?;
            rows.max(minimum_rows)
                .checked_mul(row_bytes)
                .and_then(|v| v.checked_add(fixed_transient_bytes))
                .and_then(|v| v.checked_add(operator_bytes))
                .context("workspace byte count overflow")
        };
        let one_row = bytes(1)?;
        ensure!(
            one_row <= available,
            "workspace cannot fit one row: required={one_row} available={available} row_bytes={row_bytes} fixed_bytes={fixed_transient_bytes}"
        );
        let (mut low, mut high) = (1usize, capacity);
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            if bytes(mid)? <= available {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        let row_limit = low;
        let chunk = if let Some(n) = requested {
            ensure!(
                n > 0 && n <= row_limit,
                "requested chunk {n} exceeds exact workspace budget: capacity={capacity} row_limit={row_limit} available_bytes={available} row_bytes={row_bytes} fixed_transient_bytes={fixed_transient_bytes}"
            );
            n
        } else {
            let admitted = if row_limit < alignment {
                row_limit
            } else {
                let tiles = row_limit / alignment;
                alignment * (1usize << (usize::BITS - 1 - tiles.leading_zeros()))
            };
            let selected = select(admitted)?;
            ensure!(
                selected > 0
                    && selected <= admitted
                    && (selected == admitted || selected.is_multiple_of(alignment)),
                "default chunk selection must preserve admission and alignment"
            );
            selected
        };
        let scratch = workspace(chunk)?;
        Ok(Self {
            plan: Plan {
                chunk,
                requested_chunk: requested,
                free_bytes: free_after_resident,
                reserve_bytes: reserve,
                row_bytes,
                row_limit,
                alignment,
            },
            operator_workspace_bytes: scratch,
            planned_transient_bytes: bytes(chunk)?,
            accounting: "free_after_resident",
        })
    }
}

/// Candidate row domains and measured resources before expert-slot allocation.
#[derive(Clone, Copy, Debug)]
pub struct ExpertWorkspaceRequest {
    pub mixer: WorkspaceRequest,
    pub span_rows: u32,
    pub wave_rows: u32,
    pub wave_workspace_bytes: usize,
    pub device_headroom_bytes: usize,
    /// CPU/disk scratch, pinned staging, runtime state and measured host headroom.
    pub host_fixed_bytes: u64,
    pub prefill_staging_slots: u32,
    pub disk_ring_slots: u32,
}

#[derive(Debug)]
pub struct ExpertWorkspaceBudget {
    pub mixer: WorkspaceBudget,
    pub workspace_rows: usize,
    /// Whole tail slots borrowed at the candidate's span bound.
    pub borrowed_slots: u32,
    pub candidate: crate::experts::plan::SpanCandidate,
}

#[derive(Debug)]
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) struct ExpertSpanLayout {
    pub rows: u32,
    pub residual: std::ops::Range<usize>,
    pub normalized: std::ops::Range<usize>,
    pub contributions: std::ops::Range<usize>,
    pub done: std::ops::Range<usize>,
    pub ids: std::ops::Range<usize>,
    pub weights: std::ops::Range<usize>,
    pub active: std::ops::Range<usize>,
    pub bytes: usize,
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
impl ExpertSpanLayout {
    pub fn validate_wave(&self, wave_rows: u32, workspace_rows: usize) -> Result<()> {
        ensure!(
            wave_rows > 0 && wave_rows <= self.rows && wave_rows as usize <= workspace_rows,
            "expert wave_rows={wave_rows} exceed span_rows={} or workspace_rows={workspace_rows}",
            self.rows
        );
        Ok(())
    }

    pub fn new(
        reserves: &crate::experts::plan::Reserves,
        geometry: crate::experts::catalogue::ExpertGeometry,
        slot_bytes: u64,
        rows: u32,
    ) -> Result<Self> {
        ensure!(rows > 0, "zero expert span rows={rows}");
        let hidden = u64::from(geometry.hidden) * 2;
        let choices = u64::from(geometry.top_k);
        ensure!(
            hidden > 0
                && choices > 0
                && reserves.residual_row_bytes == hidden
                && reserves.normalized_row_bytes == hidden
                && reserves.contribution_row_bytes == hidden * choices
                && reserves.done_row_bytes == choices * 4
                && reserves.route_row_bytes == choices * (4 + 2 + 4),
            "expert span reserves disagree with geometry={geometry:?} rows={rows}"
        );
        let mut bytes = 0usize;
        let mut region = |row_bytes: u64| -> Result<std::ops::Range<usize>> {
            let first = bytes
                .checked_add(15)
                .context("expert span alignment overflow")?
                & !15;
            let count = usize::try_from(
                row_bytes
                    .checked_mul(u64::from(rows))
                    .context("expert span region overflow")?,
            )?;
            bytes = first
                .checked_add(count)
                .context("expert span extent overflow")?;
            Ok(first..bytes)
        };
        let residual = region(reserves.residual_row_bytes)?;
        let normalized = region(reserves.normalized_row_bytes)?;
        let contributions = region(reserves.contribution_row_bytes)?;
        let done = region(reserves.done_row_bytes)?;
        let ids = region(choices * 4)?;
        let weights = region(choices * 2)?;
        drop(region);
        if weights.len() % 16 != 0 {
            bytes = bytes
                .checked_add(15)
                .context("expert span weight padding overflow")?
                & !15;
        }
        let mut region = |row_bytes: u64| -> Result<std::ops::Range<usize>> {
            let first = bytes
                .checked_add(15)
                .context("expert span alignment overflow")?
                & !15;
            let count = usize::try_from(
                row_bytes
                    .checked_mul(u64::from(rows))
                    .context("expert span region overflow")?,
            )?;
            bytes = first
                .checked_add(count)
                .context("expert span extent overflow")?;
            Ok(first..bytes)
        };
        let active = region(choices * 4)?;
        let raw = reserves.span_bytes(rows)?;
        let slot = slot_bytes;
        ensure!(
            slot.is_multiple_of(16) && bytes as u64 <= raw.div_ceil(slot) * slot,
            "aligned expert span bytes={bytes} exceed borrowed bytes={} raw={raw}",
            raw.div_ceil(slot) * slot
        );
        Ok(Self {
            rows,
            residual,
            normalized,
            contributions,
            done,
            ids,
            weights,
            active,
            bytes,
        })
    }
}

impl ExpertWorkspaceBudget {
    pub fn new(
        request: ExpertWorkspaceRequest,
        geometry: crate::experts::catalogue::ExpertGeometry,
        slot_bytes: u64,
        mixer_workspace: impl Fn(usize) -> Result<usize>,
        select: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Self> {
        use crate::experts::plan::{Reserves, SpanCandidate, span_borrow_slots};
        let ExpertWorkspaceRequest {
            mut mixer,
            span_rows,
            wave_rows,
            wave_workspace_bytes,
            device_headroom_bytes,
            host_fixed_bytes,
            prefill_staging_slots,
            disk_ring_slots,
        } = request;
        ensure!(
            mixer.free_after_resident <= mixer.total,
            "expert free-after-resident bytes {} exceed total bytes {}",
            mixer.free_after_resident,
            mixer.total
        );
        ensure!(
            geometry.layers > 0
                && geometry.experts > 0
                && geometry.hidden > 0
                && geometry.intermediate > 0
                && geometry.top_k > 0
                && geometry.top_k <= geometry.experts,
            "invalid expert workspace geometry: {geometry:?}"
        );
        ensure!(
            span_rows > 0 && span_rows as usize <= mixer.capacity,
            "expert span rows {span_rows} outside capacity {}",
            mixer.capacity
        );
        ensure!(
            wave_rows > 0 && wave_rows <= span_rows,
            "expert wave rows {wave_rows} outside span {span_rows}"
        );
        let hidden_bytes = u64::from(geometry.hidden) * 2;
        let choices = u64::from(geometry.top_k);
        let mut reserves = Reserves {
            device_fixed_bytes: 0,
            host_fixed_bytes,
            residual_row_bytes: hidden_bytes,
            normalized_row_bytes: hidden_bytes,
            contribution_row_bytes: hidden_bytes
                .checked_mul(choices)
                .context("expert contribution row overflow")?,
            done_row_bytes: choices * size_of::<u32>() as u64,
            // ids i32, weights BF16 and final-active u32.
            route_row_bytes: choices
                * (size_of::<i32>() + size_of::<half::bf16>() + size_of::<u32>()) as u64,
            prefill_staging_slots,
            disk_ring_slots,
        };
        let staging_bytes = reserves.persistent_bytes(slot_bytes)?;
        let span_bytes = reserves.span_bytes(span_rows)?;
        let borrowed_slots = span_borrow_slots(&reserves, slot_bytes, span_rows, span_rows)?;
        let routed_slots = u64::from(geometry.layers) * u64::from(geometry.experts);
        ensure!(
            u64::from(borrowed_slots) + u64::from(geometry.layers) <= routed_slots,
            "span bytes {span_bytes} borrow {borrowed_slots} slots, leaving fewer than one per layer: routed_slots={routed_slots} layers={}",
            geometry.layers
        );
        let borrowed_bytes = u64::from(borrowed_slots)
            .checked_mul(slot_bytes)
            .context("borrowed expert slot extent overflow")?;
        // Decode retains one contribution/done row and two route snapshots.
        let decode_mailbox_bytes = choices
            .checked_mul(
                2 * (size_of::<i32>()
                    + size_of::<half::bf16>()
                    + size_of::<u32>()
                    + size_of::<u64>()) as u64,
            )
            .and_then(|n| n.checked_add(reserves.contribution_row_bytes))
            .and_then(|n| n.checked_add(reserves.done_row_bytes))
            .context("decode mailbox extent overflow")?;
        let minimum_experts = u64::from(geometry.layers)
            .checked_mul(slot_bytes)
            .context("minimum expert capacity overflow")?;
        let withheld = usize::try_from(
            borrowed_bytes
                .checked_add(staging_bytes)
                .and_then(|n| n.checked_add(minimum_experts))
                .and_then(|n| n.checked_add(decode_mailbox_bytes))
                .context("expert workspace reservation overflow")?,
        )?;
        mixer.free_after_resident = mixer.free_after_resident.checked_sub(withheld).with_context(|| {
            format!(
                "borrowed span slots {borrowed_bytes} plus staging {staging_bytes}, minimum slots {minimum_experts} and decode mailboxes {decode_mailbox_bytes} exceed free bytes {}",
                mixer.free_after_resident
            )
        })?;
        mixer.capacity = span_rows as usize;
        let mixer = WorkspaceBudget::with_reserve(
            mixer,
            device_headroom_bytes,
            wave_rows as usize,
            |rows| Ok(mixer_workspace(rows)?.max(wave_workspace_bytes)),
            select,
        )
        .with_context(|| {
            format!(
                "expert mixer/wave admission failed: span_rows={span_rows} wave_rows={wave_rows} borrowed_slots={borrowed_slots} minimum_expert_bytes={minimum_experts} headroom_bytes={device_headroom_bytes}"
            )
        })?;
        let workspace_rows = mixer.plan.chunk.max(wave_rows as usize);
        reserves.device_fixed_bytes = u64::try_from(
            mixer
                .planned_transient_bytes
                .checked_add(device_headroom_bytes)
                .context("expert fixed reserve overflow")?,
        )?
        .checked_add(decode_mailbox_bytes)
        .context("expert fixed decode reserve overflow")?;
        Ok(Self {
            mixer,
            workspace_rows,
            borrowed_slots,
            candidate: SpanCandidate {
                span_rows,
                wave_rows,
                reserves,
            },
        })
    }

    pub fn select(
        inputs: &crate::experts::plan::PlanInputs<'_>,
        prefill_rows: u32,
        candidates: &[Self],
    ) -> Result<(
        usize,
        crate::experts::plan::Capacity,
        crate::experts::plan::Admission,
    )> {
        Self::select_with_peer(inputs, None, prefill_rows, candidates)
    }

    pub fn select_with_peer(
        inputs: &crate::experts::plan::PlanInputs<'_>,
        peer: Option<crate::experts::plan::PeerInputs<'_>>,
        prefill_rows: u32,
        candidates: &[Self],
    ) -> Result<(
        usize,
        crate::experts::plan::Capacity,
        crate::experts::plan::Admission,
    )> {
        use crate::experts::plan::{Admission, admission_budget, select_span_with_peer};
        let budget_bytes_per_token = admission_budget(
            &inputs.geometry,
            inputs.service,
            inputs.h2d_bytes_per_second,
            inputs.d2h_bytes_per_second,
            inputs.copy_engines,
        )?;
        let mut admission = Admission {
            budget_bytes_per_token,
        };
        let span_candidates = candidates
            .iter()
            .map(|budget| budget.candidate.clone())
            .collect::<Vec<_>>();
        let (index, mut capacity) = select_span_with_peer(
            inputs,
            admission.hard_cap(inputs.layout.slot_bytes())?,
            prefill_rows,
            &span_candidates,
            peer,
        )?;
        if capacity.gpu0_layers < inputs.geometry.layers {
            admission.budget_bytes_per_token = admission_budget(
                &crate::experts::catalogue::ExpertGeometry {
                    layers: capacity.gpu0_layers,
                    ..inputs.geometry
                },
                inputs.service,
                inputs.h2d_bytes_per_second,
                inputs.d2h_bytes_per_second,
                inputs.copy_engines,
            )?;
            let (_, updated) = select_span_with_peer(
                inputs,
                admission.hard_cap(inputs.layout.slot_bytes())?,
                prefill_rows,
                &span_candidates[index..=index],
                peer,
            )?;
            capacity = updated;
        }
        Ok((index, capacity, admission))
    }
}

#[cfg(test)]
#[path = "prefill_admission_tests.rs"]
mod admission_tests;
