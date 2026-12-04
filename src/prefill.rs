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

/// Payload bytes per second of a sysfs `max_link_speed` (`"16.0 GT/s"`) at `width` lanes.
/// At 8.0 GT/s and above the encoding is 128/130; below it is 8/10.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn pcie_payload_bytes_per_second(max_link_speed: &str, width: usize) -> Result<f64> {
    let head = max_link_speed
        .split_whitespace()
        .next()
        .context("empty PCIe link speed")?;
    let gt_per_second: f64 = head.parse().context("PCIe link speed")?;
    ensure!(
        gt_per_second.is_finite() && gt_per_second > 0.0 && width > 0,
        "invalid PCIe link"
    );
    let encoding = if gt_per_second >= 8.0 {
        128.0 / 130.0
    } else {
        8.0 / 10.0
    };
    let payload = gt_per_second * 1.0e9 * (width as f64) / 8.0 * encoding;
    ensure!(payload.is_finite() && payload > 0.0, "PCIe payload rate");
    Ok(payload)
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
    )?
    .with_context(|| {
        format!(
            "resident slots and weights cannot fit device={device_limit} host={host_limit} bytes"
        )
    })
}

/// The priced placement whose supplies spawn `stage_workers` readers, one count a stage:
/// `None` where no placement fits.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn try_price_dense_stages(
    stages: [DenseStage<'_>; 3],
    (device_limit, host_limit, device_page): (usize, usize, usize),
    rates: impl Into<StageRates>,
    decoder_stream_layer_seconds: f64,
    stage_workers: [usize; 3],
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
mod tests {
    #[test]
    fn kv_capacity_takes_only_what_the_weight_placement_leaves() -> anyhow::Result<()> {
        use super::{DensePlacement, KvDemand, kv_capacity};
        // MiniCPM-V KV row: 10 full-attention layers x 2 KV heads x 256 x 4 B.
        let (row, tile, max_position) = (20_480, 256, 262_144);
        assert_eq!(
            kv_capacity(KvDemand::Request(4097), row, tile, max_position)?,
            4352
        );
        assert_eq!(
            kv_capacity(KvDemand::Request(262_144), row, tile, max_position)?,
            262_144
        );
        assert!(kv_capacity(KvDemand::Request(262_145), row, tile, max_position).is_err());
        let resident = |plan: &DensePlacement| plan.slots.iter().filter(|s| s.is_none()).count();
        // 64 layers of 380,000,000 B on 17 GB: 42 resident beside two slots, 280,000,000 B left.
        let budget = 17_000_000_000usize;
        let weights = DensePlacement::new(&[380_000_000; 64], None, budget, 0)?;
        assert_eq!(resident(&weights), 42);
        let left = budget - weights.resident_bytes - 2 * weights.slot_bytes;
        assert_eq!(left, 280_000_000);
        let minimum = tile;
        let remainder = |bytes| KvDemand::Remainder { bytes, minimum };
        let rows = kv_capacity(remainder(left), row, tile, max_position)?;
        assert_eq!(rows, 13_568);
        let beside = DensePlacement::new(&[380_000_000; 64], None, budget - rows * row, 0)?;
        assert_eq!(resident(&beside), 42);
        // Planted mutant: KV sized before the weights takes max_position rows and moves 14 layers.
        let first = kv_capacity(remainder(budget), row, tile, max_position)?;
        let moved = DensePlacement::new(&[380_000_000; 64], None, budget - first * row, 0)?;
        assert_eq!((first, resident(&moved)), (262_144, 28));
        assert!(kv_capacity(remainder(1_000_000), row, tile, max_position).is_err());
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn resident_stage_rates_select_different_decoder_tiers() -> anyhow::Result<()> {
        use super::{DenseStage, price_dense_stages};
        let conditioner = [1200; 4];
        let dit = [800; 5];
        let decoder = [500; 4];
        let stages = [
            DenseStage {
                device: &conditioner,
                source: &conditioner,
                visits: 1,
                load_scratch: 1000,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
            DenseStage {
                device: &dit,
                source: &dit,
                visits: 6,
                load_scratch: 600,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
            DenseStage {
                device: &decoder,
                source: &decoder,
                visits: 1,
                load_scratch: 400,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
        ];
        let slow_pcie = price_dense_stages(stages, (6032, 9000, 1), (1.0, 100.0), 2)?;
        assert!(slow_pcie.plans[2].slot_bytes > 0);
        assert!(slow_pcie.decoder_streamed_seconds < slow_pcie.decoder_resident_seconds);
        let slow_disk = price_dense_stages(stages, (6032, 9000, 1), (100.0, 1.0), 2)?;
        assert_eq!(slow_disk.plans[2].slot_bytes, 0);
        assert!(slow_disk.decoder_resident_seconds < slow_disk.decoder_streamed_seconds);
        assert!(price_dense_stages(stages, (1, 9000, 1), (1.0, 1.0), 2).is_err());
        let layer_bytes = [8; 4];
        let streamed = DenseStage {
            device: &layer_bytes,
            source: &layer_bytes,
            visits: 1,
            load_scratch: 0,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        };
        let full = price_dense_stages([streamed; 3], (72, 150, 4), (100.0, 1.0), 2)?;
        assert_eq!(full.device_bytes, [24; 3]);
        assert!(full.plans.iter().all(|plan| plan.host_bytes == 0));
        let mapped = price_dense_stages([streamed; 3], (76, 150, 4), (100.0, 1.0), 2)?;
        assert_eq!(mapped.device_bytes.iter().sum::<usize>(), 76);
        assert_eq!(
            mapped
                .plans
                .iter()
                .map(|plan| plan.host_bytes)
                .sum::<usize>(),
            8
        );
        let small = DenseStage {
            device: &[8],
            source: &[8],
            ..streamed
        };
        let casting = DenseStage {
            device: &[80; 6],
            source: &[160; 6],
            device_staging: 160,
            ..streamed
        };
        let stages = [small, small, casting];
        assert!(price_dense_stages(stages, (344, 319, 4), (100.0, 1.0), 2).is_err());
        let converted = price_dense_stages(stages, (344, 320, 4), (100.0, 1.0), 2)?;
        assert_eq!(converted.device_bytes, [8, 8, 328]);
        assert_eq!(converted.plans[2].slot_bytes, 80);
        assert_eq!(converted.plans[2].disk_bytes, 960);
        // A pin that leaves the modelled time unchanged and holds less host memory stays a
        // choice: the all-host plan fits at 3000 host bytes and nowhere below.
        let three = DenseStage {
            device: &[1000; 3],
            source: &[1000; 3],
            visits: 1,
            load_scratch: 100,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        };
        let stages = [three, small, small];
        let equal = price_dense_stages(stages, (2021, 3000, 1), (1.0, 100.0), 4)?;
        assert_eq!(equal.plans[0].host_bytes, 3000);
        assert_eq!(equal.plans[0].disk_bytes, 0);
        assert!(
            price_dense_stages(stages, (2021, 2999, 1), (1.0, 100.0), 4).is_err(),
            "a host limit below the all-host plan placed a stage"
        );
        // A tie goes to the plan that pins the most: beside two one-byte resident stages the
        // disk-only plan holds 3300 host bytes and fits as well.
        let tiny = DenseStage {
            device: &[1],
            source: &[1],
            visits: 1,
            load_scratch: 0,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        };
        let stages = [three, tiny, tiny];
        let tied = price_dense_stages(stages, (2021, 3300, 1), (1.0, 100.0), 4)?;
        assert_eq!(
            (tied.plans[0].host_bytes, tied.plans[0].disk_bytes),
            (3000, 0)
        );
        // Each pinned layer needs a device mapping page. At device limit 2004 the two slots
        // (2002 bytes) and the two resident bytes leave none, so the disk-only plan is the one
        // that fits, in 3300 host bytes exactly; one byte less places no stage.
        let unmapped = price_dense_stages(stages, (2004, 3300, 1), (1.0, 100.0), 4)?;
        assert_eq!(
            (unmapped.plans[0].host_bytes, unmapped.plans[0].disk_bytes),
            (0, 3000)
        );
        assert!(
            price_dense_stages(stages, (2004, 3299, 1), (1.0, 100.0), 4).is_err(),
            "a host limit below the disk-only plan placed a stage without a mapping page"
        );
        Ok(())
    }

    /// The A100 t2i DiT stage (50 layers of 770,703,360 B, 6 visits, 12,320,461,881 B/s link, 15.6 ms a
    /// layer) at the limit of 40 resident layers and 2 slots: the 10 streamed layers are every 5th
    /// (4, 9, ..., 49), which waits 0.000928 s over the visits; the same 10 at the tail (the old
    /// suffix order) waits 2.2538 s, as the profiled steps did.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn resident_stage_interleaves_equal_streamed_layers() -> anyhow::Result<()> {
        use super::{DensePlacement, DenseStage};
        let layers = [770_703_360usize; 50];
        let stage = DenseStage {
            device: &layers,
            source: &layers,
            visits: 6,
            load_scratch: 0,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0156,
        };
        let page = 2_097_152;
        let charged = 770_703_360usize.div_ceil(page) * page;
        let limit = 40 * charged + 2 * (charged + page);
        let (_, mut plan) = stage
            .choices(limit, page)?
            .into_iter()
            .find(|(_, plan)| plan.resident_bytes == 40 * 770_703_360)
            .expect("a 40-resident placement");
        let streamed: Vec<usize> = (0..50).filter(|&i| plan.slots[i].is_some()).collect();
        assert_eq!(streamed, (0..10).map(|j| 5 * j + 4).collect::<Vec<_>>());
        for &i in &streamed {
            plan.host[i] = true;
        }
        let rates = (12_320_461_881.227_264, 1.0);
        let spread = stage.price(&plan, rates, 0.0156);
        let mut tail = DensePlacement {
            slots: vec![None; 50],
            host: vec![false; 50],
            ..plan.clone()
        };
        for (k, i) in (40..50).enumerate() {
            tail.slots[i] = Some(k % 2);
            tail.host[i] = true;
        }
        let suffix = stage.price(&tail, rates, 0.0156);
        assert!(
            (spread - 9.284_742_551_689_54e-4).abs() < 1e-9,
            "spread waits {spread}"
        );
        assert!(
            (suffix - 2.253_827_794_041_356).abs() < 1e-9,
            "tail waits {suffix}"
        );
        Ok(())
    }

    /// 31 of 50 equal host layers streamed (more than half) with 0.1 s of compute a layer, above the
    /// 0.0626 s upload: the spread keeps layer 0 resident and every upload hides behind compute;
    /// the rule that streams layer 0 waits one upload a visit.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn spread_keeps_layer_zero_resident_when_most_layers_stream() -> anyhow::Result<()> {
        use super::{DensePlacement, DenseStage, spread_streamed};
        let bytes = 770_703_360usize;
        let layers = [bytes; 50];
        let stage = DenseStage {
            device: &layers,
            source: &layers,
            visits: 6,
            load_scratch: 0,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.1,
        };
        let placed = |streamed: &[usize]| {
            let mut plan = DensePlacement::new(&layers, None, 52 * bytes, 0)?;
            plan.slots = vec![None; 50];
            plan.host = vec![false; 50];
            for (k, &i) in streamed.iter().enumerate() {
                plan.slots[i] = Some(k % 2);
                plan.host[i] = true;
            }
            anyhow::Ok(plan)
        };
        let spread = spread_streamed(&layers, &(19..50).collect::<Vec<_>>());
        assert_eq!((spread[0], spread[30]), (1, 49));
        let layer_zero: Vec<usize> = (0..31).map(|j| (j + 1) * 50 / 31 - 1).collect();
        assert_eq!(layer_zero[0], 0);
        let rates = (12_320_461_881.227_264, 1.0);
        let kept = stage.price(&placed(&spread)?, rates, 0.1);
        let streamed_zero = stage.price(&placed(&layer_zero)?, rates, 0.1);
        let upload = bytes as f64 / rates.0;
        assert!(kept < 1e-9, "spread waits {kept}");
        assert!(
            (streamed_zero - 6.0 * upload).abs() < 1e-9,
            "layer 0 streamed waits {streamed_zero}"
        );
        Ok(())
    }

    /// The same A100 t2i layers through the one-shot placement (`with_allocations`, room for 40
    /// resident layers and 2 slots, host room for the 10 streamed): the streamed layers are every 5th
    /// (4, 9, ..., 49), all on the host, with the stage's spread wait of 0.000928 s; device, host and
    /// slot bytes are those of the tail placement.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn one_shot_placement_interleaves_equal_streamed_layers() -> anyhow::Result<()> {
        use super::{DensePlacement, DenseStage};
        let layers = [770_703_360usize; 50];
        let plan = DensePlacement::with_allocations(
            &layers,
            &layers,
            None,
            42 * 770_703_360,
            10 * 770_703_360,
            0,
            2,
        )?;
        let streamed: Vec<usize> = (0..50).filter(|&i| plan.slots[i].is_some()).collect();
        assert_eq!(streamed, (0..10).map(|j| 5 * j + 4).collect::<Vec<_>>());
        assert!(streamed.iter().all(|&i| plan.host[i]));
        assert_eq!(
            (
                plan.resident_bytes,
                plan.host_bytes,
                plan.slot_bytes,
                plan.disk_bytes
            ),
            (40 * 770_703_360, 10 * 770_703_360, 770_703_360, 0)
        );
        let stage = DenseStage {
            device: &layers,
            source: &layers,
            visits: 6,
            load_scratch: 0,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0156,
        };
        let wait = stage.price(&plan, (12_320_461_881.227_264, 1.0), 0.0156);
        assert!(
            (wait - 9.284_742_551_689_54e-4).abs() < 1e-9,
            "one-shot waits {wait}"
        );
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn a_stage_is_priced_by_its_own_read_rate() -> anyhow::Result<()> {
        use super::{DenseStage, StageRates, price_dense_stages};
        // Three streamed stages of three 1000 B layers, device room for their two slots each
        // (6006 B) and host bytes for their supplies alone (3 x 1000 B), so every layer is read.
        let stage = DenseStage {
            device: &[1000; 3],
            source: &[1000; 3],
            visits: 1,
            load_scratch: 0,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        };
        let stages = [stage; 3];
        let fills = |rates: StageRates| {
            let priced = price_dense_stages(stages, (6100, 3000, 1), rates, 1)?;
            assert!(
                priced
                    .plans
                    .iter()
                    .all(|plan| plan.disk_bytes == 3000 && plan.host_bytes == 0),
                "every layer stays on disk"
            );
            Ok::<_, anyhow::Error>(priced.fill_seconds)
        };
        // 3000 B at 1000 B/s is 3 s in every stage.
        let uniform = fills((1e12, 1000.0).into())?;
        assert!(
            uniform.iter().all(|&s| (s - 3.0).abs() < 1e-6),
            "{uniform:?}"
        );
        let own = fills(StageRates {
            pcie: 1e12,
            disk: [1000.0, 500.0, 2000.0],
            readers: [1000.0; 4],
        })?;
        let want = [3.0, 6.0, 1.5];
        assert!(
            own.iter().zip(want).all(|(&s, w)| (s - w).abs() < 1e-6),
            "{own:?}"
        );
        assert!(
            price_dense_stages(
                stages,
                (6100, 3000, 1),
                StageRates {
                    pcie: 1.0,
                    disk: [1.0, 0.0, 1.0],
                    readers: [1.0; 4],
                },
                1,
            )
            .is_err(),
            "a stage without a positive read rate was priced"
        );
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn every_stage_holds_the_reserve_of_its_own_reader_count() -> anyhow::Result<()> {
        use super::{DenseStage, try_price_dense_stages};
        // Three streamed stages of three 1000 B layers beside a 100 B load scratch: a reader
        // holds 1100 B, at most three a stage. The device holds their slots alone, so no layer
        // is pinned; 7700 host bytes hold one reader of one stage and three of the other two.
        let stage = DenseStage {
            device: &[1000; 3],
            source: &[1000; 3],
            visits: 1,
            load_scratch: 100,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        };
        let stages = [stage; 3];
        let price = |stage_workers: [usize; 3]| {
            try_price_dense_stages(stages, (6006, 7700, 1), (1e12, 1.0), 0.0, stage_workers)
        };
        for counts in [[1, 4, 4], [4, 1, 4], [4, 4, 1]] {
            let priced = price(counts)?.expect("one reader in one stage holds 7700 B");
            assert_eq!(priced.stage_workers, counts);
            assert!(
                priced
                    .plans
                    .iter()
                    .all(|plan| plan.host_bytes == 0 && plan.disk_bytes == 3000),
                "{counts:?}: {:?}",
                priced.plans
            );
        }
        for counts in [[4; 3], [2, 4, 4], [4, 2, 4], [4, 4, 2]] {
            assert!(
                price(counts)?.is_none(),
                "{counts:?}: two readers in one stage hold more than 7700 B"
            );
        }
        assert!(
            price([0, 4, 4]).is_err(),
            "a stage without readers was priced"
        );
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn the_least_priced_reader_count_wins_and_one_within_the_margin_takes_fewer_readers()
    -> anyhow::Result<()> {
        use super::{DenseStage, READER_COUNTS, StageRates, try_price_reader_counts};
        // A streamed stage of three 1000 B layers before two resident one-byte stages: its
        // layers are read one after another, 3 s at 1000 B a second, and a reader holds 1000 B.
        let first = DenseStage {
            device: &[1000; 3],
            source: &[1000; 3],
            visits: 1,
            load_scratch: 0,
            device_staging: 0,
            fill_largest: &[],
            fill_workers: 0,
            resident_preload_bytes: 0,
            compute_floor: 0.0,
        };
        let resident = DenseStage {
            device: &[1],
            source: &[1],
            ..first
        };
        let stages = [first, resident, resident];
        let price = |host: usize, readers: [f64; 4]| {
            try_price_reader_counts(
                stages,
                (2004, host, 1),
                StageRates {
                    pcie: 1e12,
                    disk: [0.0, 1e9, 1e9],
                    readers,
                },
                0.0,
                [4, 4],
            )
        };
        let seconds = |prices: &[super::ReaderPrice; 4]| {
            prices
                .iter()
                .map(|price| price.seconds.map(|seconds| (seconds * 1e6).round() / 1e6))
                .collect::<Vec<_>>()
        };
        assert_eq!(READER_COUNTS, [1, 2, 4, 8]);
        // Equal rates: every count prices the same and the fewest readers win.
        let (priced, prices) = price(3000, [1000.0; 4])?.expect("three readers fit 3000 B");
        assert_eq!(priced.stage_workers, [1, 4, 4]);
        assert_eq!(prices.map(|price| price.workers), [1, 2, 4, 8]);
        assert_eq!(seconds(&prices), [Some(3.0); 4]);
        // One reader at half the rate prices twice the least, outside the margin.
        let (priced, prices) =
            price(3000, [500.0, 1000.0, 1000.0, 1000.0])?.expect("three readers fit 3000 B");
        assert_eq!(priced.stage_workers, [2, 4, 4]);
        assert_eq!(
            seconds(&prices),
            [Some(6.0), Some(3.0), Some(3.0), Some(3.0)]
        );
        // One reader 4 percent above the least lies inside the 5 percent margin.
        let (priced, prices) =
            price(3000, [960.0, 1000.0, 1000.0, 1000.0])?.expect("three readers fit 3000 B");
        assert_eq!(priced.stage_workers, [1, 4, 4]);
        assert_eq!(
            seconds(&prices),
            [Some(3.125), Some(3.0), Some(3.0), Some(3.0)]
        );
        // One reader 6.4 percent above the least lies outside it.
        let (priced, prices) =
            price(3000, [940.0, 1000.0, 1000.0, 1000.0])?.expect("three readers fit 3000 B");
        assert_eq!(priced.stage_workers, [2, 4, 4]);
        assert_eq!(
            seconds(&prices),
            [Some(3.191489), Some(3.0), Some(3.0), Some(3.0)]
        );
        // Host bytes for one reader alone: one count fits. None at all: no placement.
        let (priced, prices) = price(1000, [1000.0; 4])?.expect("one reader fits 1000 B");
        assert_eq!(priced.stage_workers, [1, 4, 4]);
        assert_eq!(seconds(&prices), [Some(3.0), None, None, None]);
        assert!(price(999, [1000.0; 4])?.is_none());
        // The decoder's preload ring, 1500 B beside a resident 1000 B decoder layer, with the
        // first stage of four layers and 3000 host bytes. At one reader the stage holds 1000 B
        // and the ring fits beside its four layers read at 500 B a second (8 s). At two readers
        // the ring has no room beside the 2000 B reserve: the plan pins one layer, 3000 B, and
        // takes 3 s. At four and at eight readers nothing fits. The count that keeps the ring
        // comes before the cheaper one.
        let first = DenseStage {
            device: &[1000; 4],
            source: &[1000; 4],
            ..first
        };
        let stages = [
            first,
            resident,
            DenseStage {
                device: &[1000],
                source: &[1000],
                resident_preload_bytes: 1500,
                ..first
            },
        ];
        let (priced, prices) = try_price_reader_counts(
            stages,
            (3005, 3000, 1),
            StageRates {
                pcie: 1e12,
                disk: [0.0, 1e9, 1e9],
                readers: [500.0, 1000.0, 1000.0, 1000.0],
            },
            0.0,
            [4, 4],
        )?
        .expect("one reader keeps the ring");
        assert_eq!(priced.stage_workers, [1, 4, 4]);
        assert!(priced.keeps_preload_ring);
        assert_eq!(seconds(&prices), [Some(8.0), Some(3.0), None, None]);
        // The second and the third stage run at their own counts.
        let (priced, _) = try_price_reader_counts(
            stages,
            (3005, 3000, 1),
            StageRates {
                pcie: 1e12,
                disk: [0.0, 1e9, 1e9],
                readers: [500.0, 1000.0, 1000.0, 1000.0],
            },
            0.0,
            [2, 1],
        )?
        .expect("a placement fits at two and one reader");
        assert_eq!(priced.stage_workers[1..], [2, 1]);
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn the_supplies_mapping_pages_fit_the_recorded_edit_plan_at_every_decoder_count()
    -> anyhow::Result<()> {
        use super::{
            DenseStage, PricedDense, StageRates, supply_mapping_bytes, try_price_reader_counts,
        };
        use anyhow::Context;
        // The recorded inputs of a resident image edit session (MiniMax-H3-Image, a 2048 x 2048
        // canvas, one reference image): its stages, its limits and its transfer rates.
        let conditioner = [975_175_680; 50];
        let transformer = [770_703_360; 50];
        let transformer_fill = [308_281_344; 50];
        let decoder = [33_593_344; 24];
        let decoder_source = [67_174_400; 24];
        let stages = [
            DenseStage {
                device: &conditioner,
                source: &conditioner,
                visits: 1,
                load_scratch: 262_144_000,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            },
            DenseStage {
                device: &transformer,
                source: &transformer,
                visits: 6,
                load_scratch: 308_281_344,
                device_staging: 0,
                fill_largest: &transformer_fill,
                fill_workers: 8,
                resident_preload_bytes: 0,
                compute_floor: 0.008_713_199_590_558_766,
            },
            DenseStage {
                device: &decoder,
                source: &decoder_source,
                visits: 1,
                load_scratch: 33_554_432,
                device_staging: 67_174_400,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 37_773_312,
                compute_floor: 0.0,
            },
        ];
        let limits = (16_129_794_048, 41_925_820_416, 2_097_152);
        let rates = StageRates {
            pcie: 19_351_555_477.157_642,
            disk: [
                66_681_648.032_045_95,
                5_413_668_311.989_934,
                8_776_737_263.641_38,
            ],
            readers: [
                66_681_648.032_045_95,
                70_250_892.582_437_65,
                72_921_646.428_750_2,
                73_183_509.188_580_13,
            ],
        };
        // The device bytes a plan takes: what it charges, which holds a mapping page a pinned
        // layer, and a mapping page a host slot of each supply, one a reader over the disk
        // layers the plan leaves the supply.
        let need = |priced: &PricedDense| {
            priced
                .device_bytes
                .iter()
                .zip(&priced.plans)
                .zip(priced.stage_workers)
                .map(|((&bytes, plan), workers)| {
                    bytes + workers.min(plan.slots.iter().flatten().count()) * limits.2
                })
                .sum::<usize>()
        };
        for decoder_readers in [1, 2, 4, 8] {
            let held = supply_mapping_bytes(stages, [8, decoder_readers], limits.2)?;
            assert_eq!(
                held,
                (16 + decoder_readers.min(decoder.len())) * limits.2,
                "the supplies' mapping pages are not held at {decoder_readers} decoder readers"
            );
            let (priced, _) = try_price_reader_counts(
                stages,
                (limits.0 - held, limits.1, limits.2),
                rates,
                0.0,
                [8, decoder_readers],
            )?
            .with_context(|| format!("no placement at {decoder_readers} decoder readers"))?;
            assert!(
                need(&priced) <= limits.0,
                "{decoder_readers} decoder readers: the plan takes {} of {}",
                need(&priced),
                limits.0
            );
        }
        // Without the held pages the plan at two decoder readers is the one the recorded session
        // failed to open: its charged bytes leave 2,695,168 B of the limit and the mapping pages
        // of its supplies take nine pages more.
        let (priced, _) = try_price_reader_counts(stages, limits, rates, 0.0, [8, 2])?
            .context("the recorded placement fits without the held pages")?;
        assert_eq!(
            priced.device_bytes,
            [13_723_762_688, 1_547_698_176, 855_638_016]
        );
        assert_eq!(need(&priced), 16_145_973_248);
        Ok(())
    }

    /// The floors a resident session chooses its workspaces within carry the supplies' mapping
    /// pages over its base and the stages' tier floors.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn the_stage_floors_hold_the_supplies_mapping_pages() -> anyhow::Result<()> {
        use super::{DenseStage, stage_floors};
        let tensors = [1200; 4];
        fn stage<'a>(device: &'a [usize], source: &'a [usize]) -> DenseStage<'a> {
            DenseStage {
                device,
                source,
                visits: 1,
                load_scratch: 300,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            }
        }
        let stages = [
            stage(&tensors, &tensors),
            stage(&tensors, &tensors),
            stage(&tensors, &tensors),
        ];
        let page = 4096;
        let tier_floors = stages
            .iter()
            .map(|stage| stage.minimum_device_bytes(page))
            .collect::<anyhow::Result<Vec<_>>>()?
            .into_iter()
            .sum::<usize>();
        let bare = stage_floors(stages, (70, 0, page))?;
        assert_eq!(bare, 70 + tier_floors, "the floors without mapping pages");
        assert_eq!(
            stage_floors(stages, (70, 18 * page, page))?,
            bare + 18 * page,
            "the floors drop the supplies' mapping pages"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn ring_worker_reserve_prices_the_spawned_slots_at_production_shapes() -> anyhow::Result<()> {
        use super::{DensePlacement, DenseStage, PricedDense, price_dense_stages};
        use anyhow::ensure;
        // Cold text-to-image shapes: conditioner and DiT dense stages of 50 layers averaging
        // 505,054,494 B, decoder 393 tensors averaging 4,110,337 B with 1,615,562,080 B F32
        // staging, largest dense tensor 262,144,000 B, device budget 23,183,563,776 B; pinned
        // H2D 19.9 GB/s, disk 2.0 GB/s.
        let conditioner = vec![505_054_494; 50];
        let dit = vec![505_054_494; 50];
        let decoder = vec![4_110_337; 393];
        let stages = |dit_visits: usize, dit_floor: f64| {
            [
                DenseStage {
                    device: &conditioner,
                    source: &conditioner,
                    visits: 1,
                    load_scratch: 262_144_000,
                    device_staging: 0,
                    fill_largest: &[],
                    fill_workers: 0,
                    resident_preload_bytes: 0,
                    compute_floor: 0.0,
                },
                DenseStage {
                    device: &dit,
                    source: &dit,
                    visits: dit_visits,
                    load_scratch: 262_144_000,
                    device_staging: 0,
                    fill_largest: &[],
                    fill_workers: 0,
                    resident_preload_bytes: 0,
                    compute_floor: dit_floor,
                },
                DenseStage {
                    device: &decoder,
                    source: &decoder,
                    visits: 1,
                    load_scratch: 16_777_216,
                    device_staging: 1_615_562_080,
                    fill_largest: &[],
                    fill_workers: 0,
                    resident_preload_bytes: 0,
                    compute_floor: 0.0,
                },
            ]
        };
        let (device_limit, page) = (23_183_563_776usize, 2_097_152usize);
        let rates = (19.9e9, 2.0e9);
        let disk_layers = |plan: &DensePlacement| {
            plan.slots
                .iter()
                .zip(&plan.host)
                .filter(|(slot, host)| slot.is_some() && !**host)
                .count()
        };
        let host_layers = |plan: &DensePlacement| {
            plan.slots
                .iter()
                .zip(&plan.host)
                .filter(|(slot, host)| slot.is_some() && **host)
                .count()
        };
        // Host bytes the supplies of a plan hold: min(workers, the stage's disk layers) slots,
        // each with one largest-tensor bounce buffer.
        let charge = |priced: &PricedDense, workers: usize| {
            priced
                .plans
                .iter()
                .zip(stages(40, 0.0))
                .map(|(plan, stage)| {
                    if plan.slot_bytes == 0 {
                        0
                    } else {
                        workers.min(disk_layers(plan))
                            * (plan.slot_bytes.max(stage.device_staging) + stage.load_scratch)
                    }
                })
                .sum::<usize>()
        };
        let host_bytes = |priced: &PricedDense| {
            priced
                .plans
                .iter()
                .map(|plan| plan.host_bytes)
                .sum::<usize>()
        };
        let shape = |priced: &PricedDense| {
            priced
                .plans
                .iter()
                .map(|plan| (host_layers(plan), disk_layers(plan)))
                .collect::<Vec<_>>()
        };
        let place = |host: usize, workers: usize| {
            price_dense_stages(stages(40, 0.0), (device_limit, host, page), rates, workers)
        };
        // A pin that leaves the modelled time unchanged and holds less host memory stays a
        // choice. At 31,313,378,628 B of host budget every streamed layer is on the host tier,
        // the conditioner's 50 and the DiT's 12 beside 38 resident DiT layers, and no supply
        // spawns; one byte less leaves disk layers in the conditioner.
        let whole = place(31_313_378_628, 8)?;
        ensure!(
            shape(&whole) == [(50, 0), (12, 0), (0, 0)]
                && host_bytes(&whole) == 31_313_378_628
                && charge(&whole, 8) == 0
                && whole.plans[2].slot_bytes == 0,
            "the all-host plan at its own size: {:?} host={} charge={}",
            shape(&whole),
            host_bytes(&whole),
            charge(&whole, 8)
        );
        let below = place(31_313_378_627, 2)?;
        ensure!(
            disk_layers(&below.plans[0]) > 0 && host_bytes(&below) < 31_313_378_628,
            "one byte below the all-host plan keeps every streamed layer on the host tier: {:?}",
            shape(&below)
        );
        // 28 GiB of host budget leave the conditioner 6, 9 and 15 disk layers at 2, 4 and 8
        // workers; the DiT keeps 12 host layers and the decoder stays resident.
        for (workers, disk, host, reserve) in [
            (2usize, 6usize, 28_283_051_664usize, 1_534_396_988usize),
            (4, 9, 26_767_888_182, 3_068_793_976),
            (8, 15, 23_737_561_218, 6_137_587_952),
        ] {
            let priced = place(28usize << 30, workers)?;
            ensure!(
                shape(&priced) == [(50 - disk, disk), (12, 0), (0, 0)]
                    && charge(&priced, workers) == reserve
                    && host_bytes(&priced) == host,
                "workers {workers}: {:?} charge={} host={}",
                shape(&priced),
                charge(&priced, workers),
                host_bytes(&priced)
            );
            // The charge is what the plan's supply holds: a host budget of that charge and
            // the plan's own host tiers places the same tiers.
            let exact = place(reserve + host, workers)?;
            ensure!(
                shape(&exact) == shape(&priced) && host_bytes(&exact) == host,
                "workers {workers}: the plan's charge does not place its host tiers: {:?} host={}",
                shape(&exact),
                host_bytes(&exact)
            );
            // One scratch per streamed stage is below that charge and places fewer host tiers.
            let one_scratch = workers.min(disk) * 505_054_494 + 262_144_000;
            ensure!(
                one_scratch < reserve,
                "workers {workers}: one scratch per stage is not below the charge: {one_scratch} vs {reserve}"
            );
            let single = place(one_scratch + host, workers)?;
            ensure!(
                host_bytes(&single) < host,
                "workers {workers}: one scratch per stage places the full host tier: {} vs {host}",
                host_bytes(&single)
            );
        }
        // A DiT floor above every fill of its streamed layers, 300 ms against 25 ms of upload and
        // 278 ms from disk at these rates, leaves the DiT layer 0 resident, so its first streamed
        // fill follows compute and it keeps no host layer, and no conditioner layer on disk: the
        // device and the host tier go to the exposed stage.
        for workers in [2usize, 8] {
            let floored = price_dense_stages(
                stages(40, 0.3),
                (device_limit, 28usize << 30, page),
                rates,
                workers,
            )?;
            let tiers = shape(&floored);
            ensure!(
                tiers[0].1 == 0
                    && tiers[1].0 == 0
                    && tiers[1].1 > 0
                    && floored.plans[1].slots[0].is_none(),
                "workers {workers}: the DiT floor did not move the tiers to the conditioner: {tiers:?}"
            );
            ensure!(
                floored.exposed_seconds[0] + floored.exposed_seconds[1] < 1.4,
                "workers {workers}: exposed {:?} against fill {:?}",
                floored.exposed_seconds,
                floored.fill_seconds
            );
        }
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn compute_floor_prices_the_fill_the_compute_leaves_exposed() -> anyhow::Result<()> {
        use super::{DenseStage, price_dense_stages};
        use anyhow::ensure;
        // Layers of 800 bytes upload in 8 s at 100 B/s and read in 800 s at 1 B/s.
        let exposed = |layers: &[usize], visits: usize, host: usize, compute: f64| {
            let stage = DenseStage {
                device: layers,
                source: layers,
                visits,
                load_scratch: 0,
                device_staging: 0,
                fill_largest: &[],
                fill_workers: 0,
                resident_preload_bytes: 0,
                compute_floor: 0.0,
            };
            let (_, plan) = stage.choices(usize::MAX, 1)?.remove(0);
            Ok::<_, anyhow::Error>(stage.price(
                &stage.pin_layers(&plan, host),
                (100.0, 1.0),
                compute,
            ))
        };
        // Four host layers at six visits: twenty-four uploads, or one upload a visit under a floor
        // of 20 s.
        let four = [800usize; 4];
        ensure!(
            exposed(&four, 6, 4, 0.0)? == 192.0 && exposed(&four, 6, 4, 20.0)? == 48.0,
            "host layers: {} {}",
            exposed(&four, 6, 4, 0.0)?,
            exposed(&four, 6, 4, 20.0)?
        );
        // Two disk layers over two slots at five visits: the reads serialize at 800 s each and
        // the uploads overlap, or a visit costs its first read and upload under a floor of 1000 s.
        let two = [800usize; 2];
        ensure!(
            exposed(&two, 5, 0, 0.0)? == 8040.0 && exposed(&two, 5, 0, 1000.0)? == 4040.0,
            "disk layers: {} {}",
            exposed(&two, 5, 0, 0.0)?,
            exposed(&two, 5, 0, 1000.0)?
        );
        // Two stages of four 1000-byte layers at 1 B/s over PCIe and 0.5 B/s from disk, one
        // visited once and one six times, beside a decoder of one layer that fits only resident,
        // under a host budget of 7000 bytes: the tiers of one stage beside the other's two
        // supply slots of 1000 bytes.
        let (once, six) = ([1000usize; 4], [1000usize; 4]);
        let (decoder_device, decoder_source) = ([5000usize; 1], [1usize; 1]);
        let stages = |floor: f64| {
            [
                DenseStage {
                    device: &once,
                    source: &once,
                    visits: 1,
                    load_scratch: 0,
                    device_staging: 0,
                    fill_largest: &[],
                    fill_workers: 0,
                    resident_preload_bytes: 0,
                    compute_floor: 0.0,
                },
                DenseStage {
                    device: &six,
                    source: &six,
                    visits: 6,
                    load_scratch: 0,
                    device_staging: 0,
                    fill_largest: &[],
                    fill_workers: 0,
                    resident_preload_bytes: 0,
                    compute_floor: floor,
                },
                DenseStage {
                    device: &decoder_device,
                    source: &decoder_source,
                    visits: 1,
                    load_scratch: 0,
                    device_staging: 0,
                    fill_largest: &[],
                    fill_workers: 0,
                    resident_preload_bytes: 0,
                    compute_floor: 0.0,
                },
            ]
        };
        let price = |floor: f64| price_dense_stages(stages(floor), (9212, 7000, 1), (1.0, 0.5), 2);
        let tiers = |floor: f64| -> anyhow::Result<Vec<_>> {
            Ok(price(floor)?
                .plans
                .iter()
                .map(|plan| (plan.host_bytes, plan.disk_bytes))
                .collect())
        };
        // No floor: the six visits take three host layers, all the budget leaves beside one for
        // the stage visited once; their fourth layer costs the same from disk, its read under
        // the uploads before it.
        ensure!(
            tiers(0.0)? == [(1000, 3000), (3000, 1000), (0, 0)],
            "{:?}",
            tiers(0.0)?
        );
        // A floor above the six-visit stage's read and upload: its fill costs one upload a visit
        // from either tier, so the host tier goes to the stage visited once and it keeps its
        // first layer alone.
        let floored = price(4000.0)?;
        ensure!(
            tiers(4000.0)? == [(3000, 1000), (1000, 3000), (0, 0)]
                && floored.plans[1].host == [true, false, false, false],
            "{:?}",
            floored.plans
        );
        ensure!(
            floored.fill_seconds == [4000.0, 42_000.0, 0.0]
                && floored.exposed_seconds == [4000.0, 6000.0, 0.0],
            "fill {:?} exposed {:?}",
            floored.fill_seconds,
            floored.exposed_seconds
        );
        ensure!(
            price_dense_stages(stages(f64::NAN), (9212, 7000, 1), (1.0, 0.5), 2).is_err()
                && price_dense_stages(stages(-1.0), (9212, 7000, 1), (1.0, 0.5), 2).is_err(),
            "a floor that is not a nonnegative finite number placed a stage"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn stage_with_fewer_disk_layers_than_workers_pays_the_spawned_slots() -> anyhow::Result<()> {
        use super::{DenseStage, price_dense_stages};
        use anyhow::ensure;
        // Layers of 1000 device bytes stream through two slots at four ring workers; a worker
        // holds one slot and one 100-byte bounce buffer, 1100 bytes. The device limit leaves
        // one mapping page per host tier.
        let price = |layers: usize, source: usize, host: usize| {
            let device = vec![1000; layers];
            let host_layers = vec![source; layers];
            let tiny = [1usize; 1];
            let stages = [
                DenseStage {
                    device: &device,
                    source: &host_layers,
                    visits: 1,
                    load_scratch: 100,
                    device_staging: 0,
                    fill_largest: &[],
                    fill_workers: 0,
                    resident_preload_bytes: 0,
                    compute_floor: 0.0,
                },
                DenseStage {
                    device: &tiny,
                    source: &tiny,
                    visits: 1,
                    load_scratch: 1,
                    device_staging: 0,
                    fill_largest: &[],
                    fill_workers: 0,
                    resident_preload_bytes: 0,
                    compute_floor: 0.0,
                },
                DenseStage {
                    device: &tiny,
                    source: &tiny,
                    visits: 1,
                    load_scratch: 1,
                    device_staging: 0,
                    fill_largest: &[],
                    fill_workers: 0,
                    resident_preload_bytes: 0,
                    compute_floor: 0.0,
                },
            ];
            price_dense_stages(stages, (2004 + layers, host, 1), (100.0, 1.0), 4)
                .map(|priced| (priced.plans[0].host_bytes, priced.plans[0].disk_bytes))
        };
        // Three disk layers at four workers: three slots, then two beside one host tier.
        ensure!(
            price(3, 2000, 3300)? == (0, 6000),
            "three disk layers do not pay exactly three slots: {:?}",
            price(3, 2000, 3300)
        );
        ensure!(
            price(3, 2000, 3299).is_err(),
            "three slots fit one byte short"
        );
        ensure!(
            price(3, 2000, 4200)? == (2000, 4000),
            "one host tier does not leave exactly two slots: {:?}",
            price(3, 2000, 4200)
        );
        ensure!(
            price(3, 2000, 4199)? == (0, 6000),
            "two slots beside a host tier fit one byte short: {:?}",
            price(3, 2000, 4199)
        );
        // A tier smaller than a worker's slot: pinning the last layers frees more than it holds.
        ensure!(
            price(3, 1000, 3050)? == (3000, 0),
            "the last host tiers are not reached behind a full reserve: {:?}",
            price(3, 1000, 3050)
        );
        ensure!(
            price(3, 1000, 2999).is_err(),
            "the last host tier fits one byte short"
        );
        // Five disk layers: every worker pays its slot.
        ensure!(
            price(5, 2000, 4400)? == (0, 10000),
            "four workers beside five disk layers do not pay four slots: {:?}",
            price(5, 2000, 4400)
        );
        ensure!(
            price(5, 2000, 4399).is_err(),
            "four slots fit one byte short"
        );
        Ok(())
    }

    use super::{
        Plan, WorkspaceBudget, WorkspaceRequest, chunk_end, dense_prompt_bytes,
        dense_workspace_budget, pcie_payload_bytes_per_second, prompt_direct_max_rows,
        quant_linear_rows,
    };

    #[test]
    fn two_streaming_slots_reject_a_third() -> anyhow::Result<()> {
        use super::DensePlacement;
        let rate = pcie_payload_bytes_per_second("16.0 GT/s", 16)?;
        assert_eq!(rate, 16.0e9 * 16.0 / 8.0 * (128.0 / 130.0));
        assert!((rate - 31_507_692_307.692).abs() < 1e-3);
        assert_eq!(
            pcie_payload_bytes_per_second("8.0 GT/s", 16)?,
            8.0e9 * 16.0 / 8.0 * (128.0 / 130.0)
        );
        assert_eq!(
            pcie_payload_bytes_per_second("5.0 GT/s", 16)?,
            8_000_000_000.0
        );
        assert!(pcie_payload_bytes_per_second("fast", 16).is_err());
        let two = DensePlacement::with_allocations(&[100; 10], &[100; 10], None, 800, 0, 0, 2)?;
        assert_eq!(two.resident_bytes, 600);
        assert_eq!(two.resident_bytes + 2 * two.slot_bytes, 800);
        assert!(
            DensePlacement::with_allocations(&[100; 10], &[100; 10], None, 800, 0, 0, 3).is_err()
        );
        Ok(())
    }

    #[test]
    fn dense_media_reservation_preserves_device_capacity() -> anyhow::Result<()> {
        use super::DensePlacement;
        let total = 16usize << 30;
        let fixed = 2usize << 30;
        let transient = 1usize << 30;
        let media_weights = 512usize << 20;
        let media_workspace = 256usize << 20;
        let request_buffers = 128usize << 20;
        let media = media_weights + media_workspace + request_buffers;
        let layers = [256usize << 20; 48];
        let budget = DensePlacement::device_budget(total, total, fixed, transient, media)?;
        let plan = DensePlacement::new(&layers, None, budget, 4 << 30)?;
        assert!(plan.slot_bytes > 0);
        assert!(
            plan.resident_bytes + 2 * plan.slot_bytes + fixed + transient + media
                <= total - total / 16
        );
        let old_budget = DensePlacement::device_budget(total, total, fixed, transient, 0)?;
        let old = DensePlacement::new(&layers, None, old_budget, 4 << 30)?;
        assert_eq!(old.slot_bytes, 0);
        assert!(old.resident_bytes + fixed + transient + media > total - total / 16);
        assert!(DensePlacement::device_budget(total, total, fixed, transient, total).is_err());
        eprintln!(
            "PASS dense_media_capacity total={total} media_weights={media_weights} media_workspace={media_workspace} request_buffers={request_buffers} resident={} slots={} old_omitted_media_control=detected",
            plan.resident_bytes,
            2 * plan.slot_bytes
        );
        Ok(())
    }

    #[test]
    fn dense_tiers_preserve_capacity_and_slot_bounds() -> anyhow::Result<()> {
        use super::DensePlacement;
        for (layers, device, host) in [
            (vec![448_266_240; 48], 19 << 30, 4 << 30),
            (
                (0..60)
                    .map(|i| {
                        if i % 6 == 5 {
                            1_067_974_656
                        } else {
                            957_874_176
                        }
                    })
                    .collect(),
                18 << 30,
                32 << 30,
            ),
            (vec![13, 29, 17, 29, 13], 78, 17),
        ] {
            let plan = DensePlacement::new(&layers, None, device, host)?;
            assert!(plan.resident_bytes + 2 * plan.slot_bytes <= device);
            assert!(plan.host_bytes <= host);
            assert_eq!(
                plan.resident_bytes + plan.host_bytes + plan.disk_bytes,
                layers.iter().sum::<usize>()
            );
            let mut sequence = 0;
            for (i, slot) in plan.slots.iter().enumerate() {
                if let Some(slot) = slot {
                    assert_eq!(*slot, sequence % 2);
                    assert!(layers[i] <= plan.slot_bytes);
                    sequence += 1;
                } else {
                    assert!(!plan.host[i]);
                }
            }
            assert!(sequence > 0);
        }
        let resident = DensePlacement::new(&[13, 29, 17], None, 59, 0)?;
        assert_eq!(resident.slot_bytes, 0);
        assert!(DensePlacement::new(&[13, 29, 17], None, 25, 100).is_err());
        assert!(DensePlacement::new(&[usize::MAX, 1], None, usize::MAX, 0).is_err());
        assert!(DensePlacement::new(&[0], None, 1, 0).is_err());
        Ok(())
    }

    #[test]
    fn dense_host_tiers_preserve_streamed_source_and_device_bytes() -> anyhow::Result<()> {
        use super::DensePlacement;
        let layers = [10usize, 8, 6, 4];
        let host_layers = [10usize, 9, 7, 5];
        let device = 24usize;
        let host = 12usize;
        let plan = DensePlacement::new(&layers, Some(&host_layers), device, host)?;
        let total = layers.iter().sum::<usize>();
        let mut streamed_device = 0usize;
        let mut streamed_source = 0usize;
        for (i, slot) in plan.slots.iter().enumerate() {
            if slot.is_some() {
                streamed_device += layers[i];
                streamed_source += host_layers[i];
            }
        }
        assert!(plan.resident_bytes + 2 * plan.slot_bytes <= device);
        assert!(plan.resident_bytes > 0);
        assert_eq!(plan.resident_bytes + streamed_device, total);
        assert_eq!(plan.host_bytes + plan.disk_bytes, streamed_source);
        assert!(plan.host_bytes <= host);
        assert!(plan.disk_bytes > 0);
        for (i, &on_host) in plan.host.iter().enumerate() {
            if plan.slots[i].is_some() && !on_host {
                assert!(host_layers[i] > host - plan.host_bytes);
            }
        }
        assert!(plan.host[0]);
        assert!(!plan.host[1]);
        assert!(!plan.host[2]);
        assert_eq!(plan.host_bytes, 10);
        assert_eq!(plan.disk_bytes, 16);
        assert!(DensePlacement::new(&layers, Some(&host_layers[..3]), device, host).is_err());
        assert!(DensePlacement::new(&layers, Some(&[10, 9, 0, 5]), device, host).is_err());
        Ok(())
    }

    #[test]
    fn dense_visit_count_keeps_a_reused_layer_on_the_host_tier() -> anyhow::Result<()> {
        use super::{DensePlacement, placement_visits};
        let layers = vec![100usize; 50];
        let device = 200usize;
        let host = 25 * 100;
        let today = DensePlacement::new(&layers, None, device, host)?;
        assert_eq!(today.host.iter().filter(|on| **on).count(), 25);
        let streamed = today
            .slots
            .iter()
            .zip(&layers)
            .filter_map(|(slot, bytes)| slot.is_some().then_some(*bytes))
            .sum::<usize>();
        let once_budget = DensePlacement::host_budget_for_visits(host, placement_visits(1, 1)?)?;
        let once = DensePlacement::new(&layers, None, device, once_budget)?;
        assert_eq!(once_budget, 0);
        assert_eq!(once.host_bytes, 0);
        assert!(once.host.iter().all(|on| !on));
        assert_eq!(once.disk_bytes, streamed);
        assert_eq!(once.slots, today.slots);
        let multi_budget = DensePlacement::host_budget_for_visits(host, placement_visits(6, 1)?)?;
        let multi = DensePlacement::new(&layers, None, device, multi_budget)?;
        assert_eq!(multi.host, today.host);
        assert_eq!(multi.host_bytes, today.host_bytes);
        assert_eq!(multi.disk_bytes, today.disk_bytes);
        let resident_budget =
            DensePlacement::host_budget_for_visits(host, placement_visits(1, 4)?)?;
        let resident = DensePlacement::new(&layers, None, device, resident_budget)?;
        assert_eq!(resident.host, today.host);
        assert!(resident.host_bytes > 0);
        eprintln!(
            "PASS dense_visit_count once={} multi={} resident={}",
            once.host_bytes, multi.host_bytes, resident.host_bytes
        );
        Ok(())
    }

    #[test]
    fn dense_prefill_chunk_order_rejects_a_swapped_predecessor() -> anyhow::Result<()> {
        let mut expected = 0;
        for (start, rows) in [(0, 8192), (8192, 8128)] {
            expected = chunk_end(start, expected, rows, 16320)?;
        }
        assert_eq!(expected, 16320);
        assert!(chunk_end(8192, 0, 8128, 16320).is_err());
        assert!(chunk_end(0, 0, 16321, 16320).is_err());
        assert!(chunk_end(usize::MAX, usize::MAX, 1, usize::MAX).is_err());
        println!(
            "PASS dense_prefill_chunk_order_control rows=16320 swapped_start=8192 expected_start=0 rejected=true"
        );
        Ok(())
    }

    #[test]
    fn dense_workspace_budget_fits_prompt_buffers_or_direct_rows() -> anyhow::Result<()> {
        use crate::{
            kv::KvFormat,
            model_spec::{LinearFormat, ModelSpec},
        };
        let root = serde_json::from_str(include_str!("../tests/data/q38-config.json"))?;
        let mut model = ModelSpec::qwen(&root, &serde_json::json!({}))?;
        model.linear_format = LinearFormat::fp8_block([128, 128], safetensors::Dtype::BF16)?;
        let direct = 384;
        let row_bytes = (1 << 20) + 4096;
        let total = 48usize << 30;
        let workspace = |rows: usize| Ok(4096 * rows);
        let select = |admitted: usize| Ok(admitted);
        let solve = |model: &ModelSpec, capacity: usize, requested: Option<usize>, rows: usize| {
            let request = WorkspaceRequest {
                capacity,
                requested,
                free_after_resident: total / 16 + rows * (row_bytes + 4096),
                total,
                alignment: 32,
                row_bytes,
                fixed_transient_bytes: 0,
            };
            let prompt = |chunk| dense_prompt_bytes(model, capacity, chunk, KvFormat::Bf16, direct);
            dense_workspace_budget(request, direct, workspace, select, prompt)
        };
        // Workspace-bound: 8192 rows admitted alone, 4096 beside the [2, 16384, 5120] BF16 prompt buffers.
        let prompt = 16384 * 5120 * 4;
        let (budget, bytes) = solve(&model, 16384, None, 8192)?;
        assert_eq!((budget.plan.chunk, bytes), (4096, prompt));
        assert_eq!(
            budget.planned_transient_bytes,
            4096 * row_bytes + prompt + 4096 * 4096
        );
        let (budget, bytes) = solve(&model, 16384, Some(4096), 8192)?;
        assert_eq!((budget.plan.chunk, bytes), (4096, prompt));
        assert!(solve(&model, 16384, Some(8192), 8192).is_err());
        // The chunk beside the prompt buffers falls to the direct rows: direct rows without them.
        let (budget, bytes) = solve(&model, 16384, None, 600)?;
        assert_eq!((budget.plan.chunk, bytes), (256, 0));
        assert_eq!(budget.planned_transient_bytes, 256 * row_bytes + 256 * 4096);
        // No row fits beside [2, 65536, 5120]: direct rows without them.
        let (budget, bytes) = solve(&model, 65536, None, 1000)?;
        assert_eq!((budget.plan.chunk, bytes), (256, 0));
        assert!(solve(&model, 65536, Some(512), 1000).is_err());
        // One chunk holds the capacity: no prompt buffers, the plain budget.
        let (budget, bytes) = solve(&model, 1024, None, 8192)?;
        assert_eq!((budget.plan.chunk, bytes), (1024, 0));
        assert_eq!(
            budget.planned_transient_bytes,
            1024 * row_bytes + 1024 * 4096
        );
        model.linear_format = LinearFormat::Bf16;
        let (budget, bytes) = solve(&model, 16384, None, 8192)?;
        assert_eq!((budget.plan.chunk, bytes), (8192, 0));
        Ok(())
    }

    #[test]
    fn dense_prompt_buffers_preserve_exact_capacity_bounds() -> anyhow::Result<()> {
        use crate::{
            gdn_plan::GdnPolicy,
            kv::KvFormat,
            model_spec::{LinearFormat, ModelSpec},
            op_contract::GdnSpec,
        };
        let root = serde_json::from_str(include_str!("../tests/data/q38-config.json"))?;
        let mut model = ModelSpec::qwen(&root, &serde_json::json!({}))?;
        model.linear_format = LinearFormat::fp8_block([128, 128], safetensors::Dtype::BF16)?;
        assert_eq!(model.hidden, 5120);
        let gdn = GdnSpec::from_model(&model)?;
        let row_bytes = crate::work_layout::RowWorkSpec::new(&model)?.row_bytes()?;
        let direct_fp8 = prompt_direct_max_rows(
            &model.linear_format,
            #[cfg(feature = "cuda")]
            crate::backend::cuda::blas::Blas::fp8_direct_rows(0),
            #[cfg(feature = "cuda")]
            || anyhow::bail!("FP8 block format must not query the per-channel bound"),
            #[cfg(feature = "cuda")]
            || anyhow::bail!("FP8 format must not query NVFP4 direct bound"),
        )?;
        for chunk in 1..=crate::mtp::MAX_VERIFY_ROWS {
            assert_eq!(
                dense_prompt_bytes(&model, 1024, chunk, KvFormat::Bf16, direct_fp8)?,
                0
            );
        }
        for chunk in [8, 6, crate::linear_plan::MAX_SKINNY_ROWS] {
            assert_eq!(
                dense_prompt_bytes(&model, 1024, chunk, KvFormat::Bf16, direct_fp8)?,
                20_971_520
            );
        }
        model.linear_format = LinearFormat::Fp8E4m3Channel;
        for chunk in [8, 6, crate::linear_plan::MAX_SKINNY_ROWS] {
            assert_eq!(
                dense_prompt_bytes(&model, 1024, chunk, KvFormat::Bf16, direct_fp8)?,
                20_971_520,
                "per-channel FP8 takes the prompt plan"
            );
        }
        assert_eq!(
            dense_prompt_bytes(&model, 1024, 5, KvFormat::Bf16, direct_fp8)?,
            0
        );
        model.linear_format = LinearFormat::fp8_block([128, 128], safetensors::Dtype::BF16)?;
        for (capacity, expected) in [(1024, 20_971_520), (4096, 83_886_080), (16384, 335_544_320)] {
            let chunk = capacity / 2;
            let bytes = dense_prompt_bytes(&model, capacity, chunk, KvFormat::Bf16, direct_fp8)?;
            assert_eq!(bytes, expected);
            assert_eq!(
                dense_prompt_bytes(&model, capacity, capacity, KvFormat::Bf16, direct_fp8)?,
                0
            );
            assert_eq!(
                dense_prompt_bytes(&model, capacity, chunk, KvFormat::Affine8, direct_fp8)?,
                0
            );
            let workspace = |rows| {
                Ok(usize::try_from(
                    GdnPolicy::P2.workspace(&gdn, rows as u32)?.bytes,
                )?)
            };
            let fixed = bytes + 4096;
            let total = 48usize << 30;
            let live = fixed + row_bytes * chunk + workspace(chunk)?;
            let request = WorkspaceRequest {
                capacity,
                requested: Some(chunk),
                free_after_resident: total / 16 + live,
                total,
                alignment: 32,
                row_bytes,
                fixed_transient_bytes: fixed,
            };
            let budget = WorkspaceBudget::new(request, workspace, Ok)?;
            assert_eq!(budget.plan.chunk, chunk);
            assert_eq!(budget.plan.row_limit, chunk);
            assert_eq!(budget.planned_transient_bytes, live);
            assert!(
                WorkspaceBudget::new(
                    WorkspaceRequest {
                        free_after_resident: request.free_after_resident - 1,
                        ..request
                    },
                    workspace,
                    Ok
                )
                .is_err()
            );
            println!(
                "PASS dense_prompt_capacity capacity={capacity} chunk={chunk} layout=[2,{capacity},5120] prompt_bytes={bytes} planned_transient_bytes={live} boundary_minus_one_rejected=true"
            );
        }
        assert!(dense_prompt_bytes(&model, usize::MAX, 32, KvFormat::Bf16, direct_fp8).is_err());
        assert!(dense_prompt_bytes(&model, 32, 33, KvFormat::Bf16, direct_fp8).is_err());
        model.linear_format = LinearFormat::Bf16;
        assert_eq!(
            dense_prompt_bytes(&model, 16384, 8192, KvFormat::Bf16, direct_fp8)?,
            0
        );
        model.linear_format = LinearFormat::NvFp4;
        #[cfg(feature = "cuda")]
        {
            let fp8_invariant = prompt_direct_max_rows(
                &LinearFormat::fp8_block([128, 128], safetensors::Dtype::BF16)?,
                crate::backend::cuda::blas::Blas::fp8_direct_rows(
                    crate::linear_plan::MAX_SKINNY_ROWS,
                ),
                || anyhow::bail!("FP8 block format must not query the per-channel bound"),
                || anyhow::bail!("FP8 format must not query NVFP4 direct bound"),
            )?;
            assert_eq!(fp8_invariant, crate::linear_plan::MAX_SKINNY_ROWS);
            let fp8_channel = prompt_direct_max_rows(
                &LinearFormat::Fp8E4m3Channel,
                crate::backend::cuda::blas::Blas::fp8_direct_rows(0),
                || Ok(128),
                || anyhow::bail!("FP8 format must not query NVFP4 direct bound"),
            )?;
            assert_eq!(fp8_channel, 128);
            let nvfp4_sm89 = prompt_direct_max_rows(
                &model.linear_format,
                crate::backend::cuda::blas::Blas::fp8_direct_rows(0),
                || anyhow::bail!("NVFP4 format must not query the per-channel bound"),
                || Ok(384),
            )?;
            assert_eq!(nvfp4_sm89, 384);
        }
        assert_eq!(
            dense_prompt_bytes(&model, 16384, 384, KvFormat::Bf16, 384)?,
            0
        );
        assert_eq!(
            dense_prompt_bytes(&model, 16384, 512, KvFormat::Bf16, 384)?,
            335_544_320
        );
        assert_eq!(
            dense_prompt_bytes(&model, 16384, 8192, KvFormat::Bf16, 384)?,
            335_544_320
        );
        assert_eq!(
            dense_prompt_bytes(&model, 16384, 128, KvFormat::Bf16, 147)?,
            0
        );
        assert_eq!(
            dense_prompt_bytes(&model, 16384, 256, KvFormat::Bf16, 147)?,
            335_544_320
        );
        let root = serde_json::from_str(include_str!("../tests/data/minicpm-config.json"))?;
        let mut moe =
            ModelSpec::minicpm(&root, &serde_json::json!({"eos_token_id":[248044,248046]}))?;
        moe.linear_format = LinearFormat::Fp8E4m3Channel;
        for capacity in [1024, 4096, 16384] {
            assert_eq!(
                dense_prompt_bytes(&moe, capacity, capacity / 2, KvFormat::Bf16, direct_fp8)?,
                0
            );
        }
        // Per-channel FP8 keeps rows unbucketed up to channel_direct_rows, including non-power-of-two
        // bounds (150 on A100, 152 on T4) where bucketing to 256 would outrun direct_rows.
        for direct in [128usize, 150, 152] {
            for rows in [1usize, 16, 17, 65, 127, 128, 129, direct] {
                if rows > direct {
                    continue;
                }
                let bucketed = rows.next_power_of_two().min(256);
                assert_eq!(
                    quant_linear_rows(
                        &LinearFormat::Fp8E4m3Channel,
                        rows,
                        bucketed,
                        1..=5,
                        || Ok(direct),
                    )?,
                    rows,
                    "per-channel rows={rows} direct={direct} must stay unbucketed"
                );
            }
            let above = direct + 1;
            let bucketed = above.next_power_of_two().min(256);
            assert_eq!(
                quant_linear_rows(
                    &LinearFormat::Fp8E4m3Channel,
                    above,
                    bucketed,
                    1..=5,
                    || Ok(direct),
                )?,
                bucketed,
                "per-channel rows={above} above direct={direct} takes bucketed rows"
            );
        }
        assert_eq!(
            quant_linear_rows(&LinearFormat::NvFp4, 140, 256, 1..=147, || anyhow::bail!(
                "NVFP4 must not query per-channel direct bound"
            ),)?,
            140
        );
        assert_eq!(
            quant_linear_rows(&LinearFormat::Bf16, 140, 256, 1..=147, || anyhow::bail!(
                "BF16 must not query per-channel direct bound"
            ),)?,
            256
        );
        Ok(())
    }

    #[test]
    fn budget_bounds_and_override() {
        let plan = Plan::budget(33024, None, 160000, 160000, 64, 4, 0).unwrap();
        assert_eq!(plan.chunk, 32768);
        assert!(plan.chunk * plan.row_bytes + plan.reserve_bytes <= plan.free_bytes);
        assert!(Plan::budget(33024, Some(33025), 160000, 160000, 64, 4, 0).is_err());
        assert_eq!(
            Plan::budget(33024, Some(33024), 160000, 160000, 64, 4, 0)
                .unwrap()
                .chunk,
            33024
        );
        let exact = Plan::budget(16, Some(16), 72, 128, 1, 4, 0).unwrap();
        assert_eq!(exact.row_limit, 16);
        assert!(Plan::budget(16, Some(16), 71, 128, 1, 4, 0).is_err());
    }

    #[test]
    fn memory_limit_and_small_sequence() {
        assert_eq!(
            Plan::budget(32768, None, 20000, 160000, 64, 4, 0)
                .unwrap()
                .chunk,
            2048
        );
        assert_eq!(
            Plan::budget(17, None, 160000, 160000, 64, 4, 0)
                .unwrap()
                .chunk,
            17
        );
        assert!(Plan::budget(32768, None, 10000, 160000, 64, 4, 0).is_err());
    }
    #[test]
    fn classic_fixed_budget_shrinks_automatic_chunk() -> anyhow::Result<()> {
        let capacity = 131072usize;
        let total = 48usize << 30;
        let hidden = 7168usize;
        let qkv = hidden + 2 * 1024;
        let intermediate = 22016usize;
        let row_bytes = (4 * hidden + qkv + 3 * intermediate) * 2 + 4 + 56 * 4;
        let embedding = 166912 * hidden * 2;
        let fixed_weights = 2 * embedding + 2 * hidden + 52 * 2 * 2 * hidden;
        let kv = capacity * 52 * 1024 * 4;
        let fixed = fixed_weights + kv;
        let old = Plan::budget(capacity, None, total, total, 128, row_bytes, 0)?;
        assert_eq!(old.chunk, capacity);
        assert!(old.chunk * row_bytes + fixed > total - total / 16);
        let plan = Plan::new(WorkspaceRequest {
            capacity,
            requested: None,
            free_after_resident: total,
            total,
            alignment: 128,
            row_bytes,
            fixed_transient_bytes: fixed,
        })?;
        assert_eq!(plan.chunk, 65536);
        assert!(plan.chunk * row_bytes + fixed <= total - total / 16);
        assert!(
            Plan::budget(
                capacity,
                Some(capacity),
                total,
                total,
                128,
                row_bytes,
                fixed
            )
            .is_err()
        );
        let below_minimum = total - total / 16 - row_bytes + 1;
        let error =
            Plan::budget(capacity, None, total, total, 128, row_bytes, below_minimum).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("prefill workspace cannot fit one row")
        );
        println!(
            "PASS classic_fixed_budget capacity={capacity} total_gib=48 old_chunk={} chunk={} row_bytes={row_bytes} fixed_weights={fixed_weights} kv_bytes={kv} minimum_error_named=true",
            old.chunk, plan.chunk
        );
        Ok(())
    }
}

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
mod admission_tests {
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
        let explicit =
            WorkspaceBudget::new(request(262_144, Some(8192), 160_000), |r| Ok(8 * r), cap)?;
        assert_eq!(
            explicit.plan.chunk, 8192,
            "an explicit chunk is never clamped"
        );
        let over =
            WorkspaceBudget::new(request(262_144, Some(1 << 20), 160_000), |r| Ok(8 * r), cap);
        assert!(over.is_err(), "an explicit chunk still faces the row limit");
        Ok(())
    }

    #[test]
    fn default_chunk_is_the_admitted_limit_rounded_down() -> Result<()> {
        for capacity in [
            1, 17, 31, 32, 511, 512, 513, 1021, 1024, 2047, 2048, 2049, 4096, 8192,
        ] {
            for free in [11_000, 14_000, 25_000, 160_000] {
                let budget =
                    WorkspaceBudget::new(request(capacity, None, free), |r| Ok(8 * r), Ok)?;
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
        let (index, capacity, admission) =
            ExpertWorkspaceBudget::select(&inputs, 65_536, &candidates)?;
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
        let admitted =
            ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok)?;
        assert_eq!(admitted.workspace_rows, 5);
        assert_eq!(admitted.mixer.operator_workspace_bytes, 2048);
        assert_eq!(
            admitted.candidate.reserves.persistent_bytes(slot_bytes)?
                + (u64::from(admitted.borrowed_slots) + u64::from(geometry.layers)) * slot_bytes,
            exact
        );
        request.mixer.free_after_resident -= 1;
        assert!(
            ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok).is_err()
        );
        request.mixer.free_after_resident = 1 << 20;
        request.wave_rows = 17;
        assert!(
            ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok).is_err()
        );
        request.wave_rows = 5;
        request.mixer.requested = Some(17);
        assert!(
            ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok).is_err()
        );
        request.mixer.requested = Some(3);
        request.mixer.free_after_resident = request.mixer.total + 1;
        assert!(
            ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |r| Ok(r * 13), Ok).is_err()
        );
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
        let peer_cand =
            ExpertWorkspaceBudget::new(peer_req, peer_geom, peer_slot, |r| Ok(r * 13), Ok)?;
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
            host_available_bytes: peer_cand.candidate.reserves.host_bytes(peer_slot)?
                + 64 * peer_slot,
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
}
