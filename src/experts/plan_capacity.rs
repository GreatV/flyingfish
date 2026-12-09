use super::*;

/// Measured peer capacity, captured 4 KiB decode bounce rate, and eager 8/68 MiB prefill rates.
#[derive(Clone, Copy, Debug)]
pub struct PeerInputs<'a> {
    pub device_free_bytes: u64,
    pub device_reserved_bytes: u64,
    pub decode_transfer: (u64, f64, f64),
    pub prefill_transfers: &'a [(u64, f64, f64)],
}

/// Setup capacity derived for one admission cap.
#[derive(Clone, Debug)]
pub struct Capacity {
    pub layout: crate::experts::catalogue::ExpertLayout,
    pub span_rows: u32,
    pub wave_rows: u32,
    pub device_expert_bytes: u64,
    pub peer_expert_bytes: u64,
    pub host_expert_bytes: u64,
    pub gpu0_layers: u32,
    pub slots_per_layer: Vec<u32>,
    /// Usable host blocks after reserving the per-token spare blocks.
    pub host_blocks: u32,
    /// Reserve host blocks for swap write-backs: the admission cap, at least one when the host
    /// tier is non-empty.
    pub spare_blocks: u32,
    pub disk_bytes: u64,
    pub worker_count: u32,
    pub disk_workers: u32,
    pub prefill_staging_slots: u32,
    /// Allocated host arena bytes fit the measured page-lock registration.
    pub pinned: bool,
}

impl Capacity {
    pub fn slots_total(&self) -> u32 {
        self.slots_per_layer
            .iter()
            .copied()
            .fold(0u32, u32::saturating_add)
    }

    pub fn gpu0_slots(&self) -> u32 {
        let split = (self.gpu0_layers as usize).min(self.slots_per_layer.len());
        self.slots_per_layer[..split]
            .iter()
            .copied()
            .fold(0u32, u32::saturating_add)
    }

    pub fn peer_slots(&self) -> u32 {
        let split = (self.gpu0_layers as usize).min(self.slots_per_layer.len());
        self.slots_per_layer[split..]
            .iter()
            .copied()
            .fold(0u32, u32::saturating_add)
    }

    pub fn slot_bytes(&self) -> u64 {
        self.layout.slot_bytes()
    }

    pub fn host_backed(&self, geometry: &ExpertGeometry) -> bool {
        let split = (self.gpu0_layers as usize).min(self.slots_per_layer.len());
        u64::from(self.host_blocks) == u64::from(geometry.layers) * u64::from(geometry.experts)
            || (self.gpu0_layers <= geometry.layers
                && self.slots_per_layer.len() == geometry.layers as usize
                && self.slots_per_layer[split..]
                    .iter()
                    .all(|&s| s == geometry.experts)
                && u64::from(self.host_blocks)
                    == u64::from(self.gpu0_layers) * u64::from(geometry.experts))
    }
}

/// One span/wave candidate with the caller's exact reserves.
#[derive(Clone, Debug)]
pub struct SpanCandidate {
    pub span_rows: u32,
    pub wave_rows: u32,
    pub reserves: Reserves,
}

/// Tail slots borrowed by a prefill of `prefill_rows` at `span_rows`.
pub fn span_borrow_slots(
    reserves: &Reserves,
    slot_bytes: u64,
    prefill_rows: u32,
    span_rows: u32,
) -> Result<u32> {
    ensure!(slot_bytes > 0, "zero expert slot bytes");
    ensure!(span_rows > 0, "zero span rows");
    let rows = prefill_rows.min(span_rows);
    ensure!(rows > 0, "zero prefill rows");
    let bytes = reserves.span_bytes(rows)?;
    u32::try_from(bytes.div_ceil(slot_bytes)).context("span borrow exceeds u32 slots")
}

/// Largest span whose borrowed tail slots leave one slot per layer; ties keep fewer borrowed slots.
pub fn select_span(
    inputs: &PlanInputs<'_>,
    admission_cap: u32,
    prefill_rows: u32,
    candidates: &[SpanCandidate],
) -> Result<(usize, Capacity)> {
    select_span_with_peer(inputs, admission_cap, prefill_rows, candidates, None)
}

pub fn select_span_with_peer(
    inputs: &PlanInputs<'_>,
    admission_cap: u32,
    prefill_rows: u32,
    candidates: &[SpanCandidate],
    peer: Option<PeerInputs<'_>>,
) -> Result<(usize, Capacity)> {
    ensure!(!candidates.is_empty(), "empty span candidate list");
    let worker_count = inputs.service.pool_worker_count()?;
    let mut best: Option<(usize, u32, u32, Capacity)> = None;
    let mut failures: Vec<String> = Vec::with_capacity(candidates.len());
    for (index, candidate) in candidates.iter().enumerate() {
        let candidate_inputs = PlanInputs {
            span_rows: candidate.span_rows,
            wave_rows: candidate.wave_rows,
            reserves: &candidate.reserves,
            ..inputs.clone()
        };
        let capacity = match capacity_with_peer_workers(
            &candidate_inputs,
            admission_cap,
            peer,
            worker_count,
        ) {
            Ok(capacity) => capacity,
            Err(error) => {
                failures.push(format!("candidate {index}: {error}"));
                continue;
            }
        };
        let borrow = span_borrow_slots(
            &candidate.reserves,
            inputs.layout.slot_bytes(),
            prefill_rows,
            candidate.span_rows,
        )?;
        if borrow > capacity.gpu0_slots().saturating_sub(capacity.gpu0_layers) {
            failures.push(format!(
                "candidate {index}: borrow {borrow} leaves fewer than {} slots",
                capacity.gpu0_layers
            ));
            continue;
        }
        let better = best.as_ref().is_none_or(|(_, span, seen, _)| {
            candidate.span_rows > *span || (candidate.span_rows == *span && borrow < *seen)
        });
        if better {
            best = Some((index, candidate.span_rows, borrow, capacity));
        }
    }
    match best {
        Some((index, _, _, capacity)) => Ok((index, capacity)),
        None => anyhow::bail!(
            "no feasible span candidate; {}",
            failures.first().map(String::as_str).unwrap_or("empty")
        ),
    }
}

/// Per-request initial residency, ranked by the request's prefill frequency.
pub fn initial_residency(
    frequency: &[Vec<f64>],
    slots_per_layer: &[u32],
    geometry: &ExpertGeometry,
) -> Result<Vec<Vec<u32>>> {
    validate_frequency(frequency, geometry)?;
    ensure!(
        slots_per_layer.len() == geometry.layers as usize,
        "slot plan has {} layers, expected {}",
        slots_per_layer.len(),
        geometry.layers
    );
    let mut initial = Vec::with_capacity(geometry.layers as usize);
    for (layer, slots) in slots_per_layer.iter().enumerate() {
        ensure!(
            *slots <= geometry.experts,
            "layer {layer} requests {slots} slots for {} experts",
            geometry.experts
        );
        let k = *slots as usize;
        if k == 0 {
            initial.push(Vec::new());
            continue;
        }
        let row = &frequency[layer];
        let cmp = |&a: &u32, &b: &u32| {
            row[b as usize]
                .total_cmp(&row[a as usize])
                .then_with(|| a.cmp(&b))
        };
        let mut ranked: Vec<u32> = (0..geometry.experts).collect();
        if k < ranked.len() {
            ranked.select_nth_unstable_by(k - 1, cmp);
            ranked.truncate(k);
        }
        ranked.sort_unstable_by(cmp);
        initial.push(ranked);
    }
    Ok(initial)
}

fn validate_frequency(frequency: &[Vec<f64>], geometry: &ExpertGeometry) -> Result<()> {
    ensure!(
        frequency.len() == geometry.layers as usize,
        "frequency has {} layers, expected {}",
        frequency.len(),
        geometry.layers
    );
    for (layer, row) in frequency.iter().enumerate() {
        ensure!(
            row.len() == geometry.experts as usize,
            "layer {layer} frequency has {} experts, expected {}",
            row.len(),
            geometry.experts
        );
        ensure!(
            row.iter().all(|f| f.is_finite() && *f >= 0.0),
            "layer {layer} frequency has a non-finite or negative entry"
        );
    }
    Ok(())
}

/// Equal split of `total_slots` over layers; the remainder goes to the lowest layer ids.
pub fn equal_slots(total_slots: u64, layers: u32) -> Result<Vec<u32>> {
    ensure!(layers > 0, "zero layers");
    let base = total_slots / u64::from(layers);
    let remainder = total_slots % u64::from(layers);
    ensure!(
        total_slots.div_ceil(u64::from(layers)) <= u64::from(u32::MAX),
        "slot split exceeds u32 per layer"
    );
    Ok((0..layers)
        .map(|layer| base as u32 + u32::from(u64::from(layer) < remainder))
        .collect())
}

fn validate_peer_transfers(transfers: &[(u64, f64, f64)]) -> Result<()> {
    ensure!(!transfers.is_empty(), "empty peer transfer calibration");
    for (index, &(b, r01, r10)) in transfers.iter().enumerate() {
        ensure!(
            b > 0
                && r01.is_finite()
                && r01 > 0.0
                && r10.is_finite()
                && r10 > 0.0
                && (index == 0 || b > transfers[index - 1].0),
            "invalid peer transfer calibration cell ({b}, {r01}, {r10})"
        );
    }
    Ok(())
}

fn peer_rate(transfers: &[(u64, f64, f64)], bytes: u64) -> Result<(f64, f64)> {
    validate_peer_transfers(transfers)?;
    if bytes <= transfers[0].0 {
        return Ok((transfers[0].1, transfers[0].2));
    }
    let last = transfers.len() - 1;
    if bytes >= transfers[last].0 {
        return Ok((transfers[last].1, transfers[last].2));
    }
    for window in transfers.windows(2) {
        let (b0, r01_0, r10_0) = window[0];
        let (b1, r01_1, r10_1) = window[1];
        if bytes >= b0 && bytes <= b1 {
            let t = (bytes - b0) as f64 / (b1 - b0) as f64;
            return Ok((r01_0 + (r01_1 - r01_0) * t, r10_0 + (r10_1 - r10_0) * t));
        }
    }
    anyhow::bail!("no bracketing peer transfer cell for bytes={bytes}")
}

fn peer_hop_seconds(
    transfers: &[(u64, f64, f64)],
    bytes_0_to_1: u64,
    bytes_1_to_0: u64,
) -> Result<f64> {
    let (r01, _) = peer_rate(transfers, bytes_0_to_1)?;
    let (_, r10) = peer_rate(transfers, bytes_1_to_0)?;
    Ok(bytes_0_to_1 as f64 / r01 + bytes_1_to_0 as f64 / r10)
}

/// Round-trip peer bounce time interpolated linearly in transfer duration across calibrated byte knots.
pub fn peer_bounce_seconds(
    transfers: &[(u64, f64, f64)],
    bytes_0_to_1: u64,
    bytes_1_to_0: u64,
) -> Result<f64> {
    validate_peer_transfers(transfers)?;
    let one_way = |bytes: u64, forward: bool| -> Result<f64> {
        let rate_of = |cell: (u64, f64, f64)| if forward { cell.1 } else { cell.2 };
        if bytes <= transfers[0].0 {
            return Ok(bytes as f64 / rate_of(transfers[0]));
        }
        let last = transfers.len() - 1;
        if bytes >= transfers[last].0 {
            return Ok(bytes as f64 / rate_of(transfers[last]));
        }
        for window in transfers.windows(2) {
            let c0 = window[0];
            let c1 = window[1];
            if bytes >= c0.0 && bytes <= c1.0 {
                let s0 = c0.0 as f64 / rate_of(c0);
                let s1 = c1.0 as f64 / rate_of(c1);
                let t = (bytes - c0.0) as f64 / (c1.0 - c0.0) as f64;
                return Ok(s0 + (s1 - s0) * t);
            }
        }
        anyhow::bail!("no bracketing peer transfer cell for bytes={bytes}")
    };
    Ok(one_way(bytes_0_to_1, true)? + one_way(bytes_1_to_0, false)?)
}

/// Setup capacity from the reserves-first subtraction for one admission cap.
pub fn capacity(inputs: &PlanInputs<'_>, admission_cap: u32) -> Result<Capacity> {
    capacity_with_peer(inputs, admission_cap, None)
}

pub fn capacity_with_peer(
    inputs: &PlanInputs<'_>,
    admission_cap: u32,
    peer: Option<PeerInputs<'_>>,
) -> Result<Capacity> {
    let worker_count = inputs.service.pool_worker_count()?;
    capacity_with_peer_workers(inputs, admission_cap, peer, worker_count)
}

fn capacity_with_peer_workers(
    inputs: &PlanInputs<'_>,
    admission_cap: u32,
    peer: Option<PeerInputs<'_>>,
    worker_count: u32,
) -> Result<Capacity> {
    let geometry = inputs.geometry;
    ensure!(
        geometry.layers > 0 && geometry.experts > 0,
        "empty expert geometry"
    );
    ensure!(inputs.span_rows > 0, "zero span rows");
    ensure!(
        inputs.wave_rows > 0 && inputs.wave_rows <= inputs.span_rows,
        "wave rows {} outside the span {}",
        inputs.wave_rows,
        inputs.span_rows
    );
    ensure!(
        inputs.h2d_bytes_per_second.is_finite() && inputs.h2d_bytes_per_second > 0.0,
        "invalid H2D rate {}",
        inputs.h2d_bytes_per_second
    );
    ensure!(
        inputs.d2h_bytes_per_second.is_finite() && inputs.d2h_bytes_per_second > 0.0,
        "invalid D2H rate {}",
        inputs.d2h_bytes_per_second
    );
    ensure!(
        inputs.copy_engines > 0 && inputs.copy_engines <= 16,
        "invalid copy engine count {}",
        inputs.copy_engines
    );
    let slot_bytes = inputs.layout.slot_bytes();
    ensure!(slot_bytes > 0, "zero expert slot bytes");
    let device_reserved = inputs.reserves.persistent_bytes(slot_bytes)?;
    let host_reserved = inputs.reserves.host_bytes(slot_bytes)?;
    ensure!(
        inputs.device_free_bytes >= device_reserved,
        "persistent reserves {device_reserved} B exceed device free bytes {}",
        inputs.device_free_bytes
    );
    ensure!(
        inputs.host_available_bytes >= host_reserved,
        "host reserves {host_reserved} B exceed host available bytes {}",
        inputs.host_available_bytes
    );
    let device_expert_bytes = inputs.device_free_bytes - device_reserved;
    let host_expert_bytes = inputs.host_available_bytes - host_reserved;
    let routed_slots = u64::from(geometry.layers)
        .checked_mul(u64::from(geometry.experts))
        .context("routed expert count overflow")?;
    let gpu0_max_slots = (device_expert_bytes / slot_bytes).min(routed_slots);
    ensure!(
        gpu0_max_slots >= u64::from(geometry.layers),
        "device expert bytes {device_expert_bytes} hold {gpu0_max_slots} slots, below one per layer ({})",
        geometry.layers
    );
    let headroom = span_borrow_slots(
        inputs.reserves,
        slot_bytes,
        inputs.span_rows,
        inputs.span_rows,
    )?;
    let mut gpu0_layers = geometry.layers;
    let mut peer_expert_bytes = 0u64;
    let mut total_slots = gpu0_max_slots;
    let mut slots_per_layer = equal_slots(total_slots, geometry.layers)?;
    if gpu0_max_slots < routed_slots
        && let Some(peer) = peer
    {
        let peer_free_expert_bytes = peer
            .device_free_bytes
            .saturating_sub(peer.device_reserved_bytes);
        let peer_max_slots = peer_free_expert_bytes / slot_bytes;
        let max_peer_layers = (peer_max_slots / u64::from(geometry.experts))
            .min(u64::from(geometry.layers.saturating_sub(1))) as u32;
        let needed_peer_layers =
            (routed_slots - gpu0_max_slots).div_ceil(u64::from(geometry.experts)) as u32;
        let min_gpu0_layers = if headroom == 0 {
            1u32
        } else if geometry.experts <= 1 {
            geometry.layers.saturating_add(1)
        } else {
            u32::try_from(u64::from(headroom).div_ceil(u64::from(geometry.experts - 1)))
                .unwrap_or(u32::MAX)
                .max(1)
        };
        let max_headroom_peer_layers = geometry.layers.saturating_sub(min_gpu0_layers);
        let peer_layers = needed_peer_layers
            .min(max_peer_layers)
            .min(max_headroom_peer_layers);
        let candidate_gpu0_layers = geometry.layers - peer_layers;
        let gpu0_slots =
            gpu0_max_slots.min(u64::from(candidate_gpu0_layers) * u64::from(geometry.experts));
        let peer_slots = u64::from(peer_layers) * u64::from(geometry.experts);
        if peer_layers > 0 && gpu0_slots >= u64::from(candidate_gpu0_layers) + u64::from(headroom) {
            let row_0_to_1 = u64::from(geometry.hidden) * 2 + u64::from(geometry.top_k) * 6;
            let row_1_to_0 = u64::from(geometry.hidden) * 2;
            let decode_hop_seconds = f64::from(peer_layers)
                * peer_hop_seconds(
                    std::slice::from_ref(&peer.decode_transfer),
                    row_0_to_1,
                    row_1_to_0,
                )?;
            let removed_misses = (gpu0_slots + peer_slots).saturating_sub(gpu0_max_slots);
            let decode_miss_seconds = (removed_misses as f64 / f64::from(geometry.experts))
                * inputs
                    .service
                    .seconds(1, 1, inputs.service.worker_count()?)?;
            let prefill_0_to_1 = u64::from(inputs.span_rows)
                .checked_mul(row_0_to_1)
                .context("peer prefill forward bytes overflow")?;
            let prefill_1_to_0 = u64::from(inputs.span_rows)
                .checked_mul(row_1_to_0)
                .context("peer prefill return bytes overflow")?;
            let prefill_hop_seconds = f64::from(peer_layers)
                * peer_hop_seconds(peer.prefill_transfers, prefill_0_to_1, prefill_1_to_0)?;
            let prefill_stream_bytes = removed_misses
                .checked_mul(slot_bytes)
                .context("peer prefill stream bytes overflow")?;
            let prefill_stream_seconds = prefill_stream_bytes as f64 / inputs.h2d_bytes_per_second;
            if decode_hop_seconds < decode_miss_seconds
                && prefill_hop_seconds < prefill_stream_seconds
            {
                gpu0_layers = candidate_gpu0_layers;
                peer_expert_bytes = peer_free_expert_bytes;
                total_slots = gpu0_slots + peer_slots;
                slots_per_layer = equal_slots(gpu0_slots, gpu0_layers)?;
                slots_per_layer.resize(geometry.layers as usize, geometry.experts);
            }
        }
    }
    u32::try_from(total_slots).context("total GPU slots exceed u32")?;
    let host_block_slots = host_expert_bytes / slot_bytes;
    let non_gpu = routed_slots - total_slots;
    ensure!(
        non_gpu == 0 || host_block_slots >= u64::from(admission_cap),
        "host blocks {host_block_slots} cannot hold {admission_cap} reserve blocks"
    );
    let swappable_slots = u64::from(gpu0_layers)
        .checked_mul(u64::from(geometry.experts))
        .context("swappable expert slot count overflow")?;
    let host_target = non_gpu
        .checked_add(u64::from(headroom))
        .context("host headroom overflow")?
        .min(swappable_slots);
    let (host_blocks, reserve) = if non_gpu == 0 {
        (host_block_slots.min(host_target), 0)
    } else {
        let mut reserve = admission_cap;
        let mut host_blocks = (host_block_slots - u64::from(reserve)).min(host_target);
        if host_blocks > 0 && reserve == 0 {
            if host_block_slots > 1 {
                reserve = 1;
                host_blocks = (host_block_slots - 1).min(host_target);
            } else {
                host_blocks = 0;
            }
        }
        let partial_bytes = host_blocks
            .checked_add(u64::from(reserve))
            .and_then(|blocks| blocks.checked_mul(slot_bytes))
            .context("partial host arena bytes overflow")?;
        let backed_bytes = swappable_slots
            .checked_mul(slot_bytes)
            .context("complete host arena bytes overflow")?;
        if swappable_slots <= host_block_slots
            && (partial_bytes > inputs.host_registration_bytes
                || backed_bytes <= inputs.host_registration_bytes)
        {
            host_blocks = swappable_slots;
            reserve = 0;
        }
        (host_blocks, reserve)
    };
    let host_blocks = u32::try_from(host_blocks).context("host block count exceeds u32")?;
    let hosted = u64::from(host_blocks).min(non_gpu);
    let unique_slots = total_slots
        .checked_add(hosted)
        .context("unique expert count overflow")?;
    ensure!(
        unique_slots <= routed_slots,
        "unique expert slots {unique_slots} exceed the routed total {routed_slots}"
    );
    let disk_bytes = (routed_slots - unique_slots)
        .checked_mul(slot_bytes)
        .context("disk tier bytes overflow")?;
    let arena_bytes = u64::from(host_blocks)
        .checked_add(u64::from(reserve))
        .and_then(|blocks| blocks.checked_mul(slot_bytes))
        .context("host arena bytes overflow")?;
    let pinned = arena_bytes > 0 && arena_bytes <= inputs.host_registration_bytes;
    let disk_workers = if u64::from(host_blocks) < host_target {
        ensure!(inputs.disk_readers > 0, "no measured disk readers");
        inputs.disk_readers
    } else {
        0
    };
    Ok(Capacity {
        layout: inputs.layout.clone(),
        span_rows: inputs.span_rows,
        wave_rows: inputs.wave_rows,
        device_expert_bytes,
        peer_expert_bytes,
        host_expert_bytes,
        gpu0_layers,
        slots_per_layer,
        host_blocks,
        spare_blocks: reserve,
        disk_bytes,
        worker_count,
        disk_workers,
        prefill_staging_slots: inputs.reserves.prefill_staging_slots,
        pinned,
    })
}

/// Admission budget parameters derived from one budget in bytes per token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Admission {
    pub budget_bytes_per_token: u64,
}

impl Admission {
    /// Experts per token under the hard step cap; the token bucket is withdrawn.
    pub fn hard_cap(&self, slot_bytes: u64) -> Result<u32> {
        ensure!(slot_bytes > 0, "zero expert slot bytes");
        u32::try_from(self.budget_bytes_per_token / slot_bytes)
            .context("admission cap exceeds u32 experts")
    }
}

/// F seed: 12 copies of the request's normalized prefill frequency.
pub fn seed_scores(frequency: &[Vec<f64>], geometry: &ExpertGeometry) -> Result<Vec<Vec<f64>>> {
    validate_frequency(frequency, geometry)?;
    let scale = F_SEED_SCALE * f64::from(geometry.top_k);
    let mut scores = Vec::with_capacity(frequency.len());
    for (layer, row) in frequency.iter().enumerate() {
        let total: f64 = row.iter().sum();
        ensure!(
            total.is_finite() && total > 0.0,
            "layer {layer} prefill frequency is all zero or overflowed"
        );
        scores.push(row.iter().map(|value| (value / total) * scale).collect());
    }
    Ok(scores)
}

/// Closed-form admission budget: the per-token copy time may not exceed the CPU time of one
/// missed expert in every layer, priced by the measured copy rates and async engine count.
pub fn admission_budget(
    geometry: &ExpertGeometry,
    service: &ServiceTable,
    h2d_bytes_per_second: f64,
    d2h_bytes_per_second: f64,
    copy_engines: u32,
) -> Result<u64> {
    const U64_BOUND: f64 = 18_446_744_073_709_551_616.0;
    ensure!(
        h2d_bytes_per_second.is_finite() && h2d_bytes_per_second > 0.0,
        "invalid H2D rate {h2d_bytes_per_second}"
    );
    ensure!(
        d2h_bytes_per_second.is_finite() && d2h_bytes_per_second > 0.0,
        "invalid D2H rate {d2h_bytes_per_second}"
    );
    ensure!(
        copy_engines > 0 && copy_engines <= 16,
        "invalid copy engine count {copy_engines}"
    );
    let workers = service.worker_count()?;
    let cpu_seconds = service.seconds(1, 1, workers)? * f64::from(geometry.layers);
    let bytes_per_second = if copy_engines >= 2 {
        h2d_bytes_per_second.min(d2h_bytes_per_second)
    } else {
        1.0 / (1.0 / h2d_bytes_per_second + 1.0 / d2h_bytes_per_second)
    };
    let bytes = cpu_seconds * bytes_per_second;
    ensure!(
        bytes.is_finite() && (0.0..U64_BOUND).contains(&bytes),
        "admission budget {bytes} outside the byte range"
    );
    Ok(bytes.floor() as u64)
}

/// Host-bounce packet layout for peer-GPU routed-expert decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerSendLayout {
    pub ids_off: usize,
    pub ids_bytes: usize,
    pub weights_off: usize,
    pub weights_bytes: usize,
    pub send_bytes: usize,
    pub recv_bytes: usize,
}

impl PeerSendLayout {
    pub fn for_rows(rows: usize, hidden: usize, top_k: usize) -> Result<Self> {
        ensure!(
            rows > 0 && hidden > 0 && top_k > 0,
            "zero peer send dimension rows={rows} hidden={hidden} top_k={top_k}"
        );
        let x_bytes = rows
            .checked_mul(hidden)
            .and_then(|v| v.checked_mul(size_of::<half::bf16>()))
            .context("peer send x byte overflow")?;
        ensure!(
            x_bytes.is_multiple_of(16),
            "peer send x bytes={x_bytes} is not 16-byte aligned"
        );
        let ids_off = x_bytes;
        let ids_bytes = rows
            .checked_mul(top_k)
            .and_then(|v| v.checked_mul(size_of::<i32>()))
            .context("peer send ids byte overflow")?;
        let weights_off = ids_off
            .checked_add(ids_bytes)
            .and_then(|v| v.checked_next_multiple_of(16))
            .context("peer send weights offset overflow")?;
        let weights_bytes = rows
            .checked_mul(top_k)
            .and_then(|v| v.checked_mul(size_of::<half::bf16>()))
            .context("peer send weights byte overflow")?;
        let send_bytes = weights_off
            .checked_add(weights_bytes)
            .context("peer send total byte overflow")?;
        Ok(Self {
            ids_off,
            ids_bytes,
            weights_off,
            weights_bytes,
            send_bytes,
            recv_bytes: x_bytes,
        })
    }

    pub fn tail_bf16_elems(max_rows: usize, hidden: usize, top_k: usize) -> Result<usize> {
        let layout = Self::for_rows(max_rows, hidden, top_k)?;
        Ok((layout.send_bytes - layout.ids_off).div_ceil(size_of::<half::bf16>()))
    }
}

/// Per-machine E2M1 tier calibration record, in the runtime-dir record convention the
/// expert service tables use: a schema tag, the format and slot extent, the machine key,
/// the geometry and the measured per-layer per-expert hit fractions.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TierCalibration {
    pub schema: u32,
    pub expert_format: String,
    pub slot_bytes: u64,
    pub key: DeviceKey,
    pub host: HostKey,
    pub geometry: ExpertGeometry,
    /// Per layer, per expert hit fraction in [0, 1]; row length = geometry.experts.
    /// This is the all-history per-expert frequency, which carries no admission signal
    /// on a trace that uses every expert; use `hits_by_window`.
    pub hits: Vec<Vec<f64>>,
    /// Residency-window hit fractions: `hits_by_window[w][layer][expert]` for a window of
    /// the previous `w` positions. The admission path is given the window explicitly.
    pub hits_by_window: std::collections::BTreeMap<u32, Vec<Vec<f64>>>,
}

/// The device half of the record key, matching the service-table key.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DeviceKey {
    pub device_uuid: String,
    pub driver_version: String,
    pub binary_version: String,
}

/// The host half of the record key, matching the service-table host block.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HostKey {
    pub cpu: String,
    pub isa: String,
    pub affinity: String,
    pub threads: u32,
    pub llc_bytes: u64,
}

impl TierCalibration {
    /// Reads the persisted record; a missing or malformed file is a named error.
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("tier calibration {} unreadable", path.display()))?;
        serde_json::from_slice(&bytes)
            .with_context(|| format!("tier calibration {} malformed", path.display()))
    }

    /// Writes the record.
    pub fn store(&self, path: &std::path::Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = serde_json::to_vec(self).context("tier calibration encode failed")?;
        std::fs::write(path, bytes)
            .with_context(|| format!("tier calibration {} unwritable", path.display()))
    }
}

/// Where the tier admission budget came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionSource {
    /// The persisted per-machine hit fractions.
    Calibration,
    /// The capacity-only derivation the tiers already have.
    CapacityOnly,
}

/// Admission budget and its source; the source is reported, never silently defaulted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierAdmission {
    pub budget_bytes_per_token: u64,
    pub source: AdmissionSource,
}

/// Chunk size for aligned O_DIRECT reads, derived from the persisted device geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct DiskGeometry {
    /// Logical block size of the tier device, bytes.
    pub block_bytes: u64,
    /// Measured sustained sequential read rate, bytes/second.
    pub read_bytes_per_second: f64,
    /// Persisted bench_disk measurement: (chunk bytes, measured bytes/second), ascending.
    pub measured: Vec<(u64, f64)>,
    /// Fraction of the measured peak a chunk must reach.
    pub efficient_fraction: f64,
}

impl DiskGeometry {
    /// The smallest measured chunk that reaches `efficient_fraction` of the measured peak,
    /// rounded up to the device block. Errors by name when the measurement is absent.
    pub fn chunk_bytes(&self) -> Result<u64> {
        ensure!(
            self.block_bytes > 0 && self.block_bytes.is_multiple_of(512),
            "disk geometry block size {} is not a 512-byte multiple",
            self.block_bytes
        );
        ensure!(
            self.read_bytes_per_second.is_finite() && self.read_bytes_per_second > 0.0,
            "disk geometry read rate {} is not positive",
            self.read_bytes_per_second
        );
        ensure!(
            !self.measured.is_empty(),
            "disk geometry has no persisted bench_disk measurement"
        );
        ensure!(
            self.efficient_fraction.is_finite()
                && self.efficient_fraction > 0.0
                && self.efficient_fraction <= 1.0,
            "disk geometry efficient fraction {} outside (0, 1]",
            self.efficient_fraction
        );
        let mut peak = 0.0f64;
        for (index, &(chunk, rate)) in self.measured.iter().enumerate() {
            ensure!(
                chunk > 0 && chunk.is_multiple_of(self.block_bytes),
                "measured chunk {chunk} is not a block multiple"
            );
            ensure!(
                index == 0 || chunk > self.measured[index - 1].0,
                "measured chunks are not strictly ascending at {chunk}"
            );
            ensure!(
                rate.is_finite() && rate > 0.0,
                "measured chunk {chunk} rate {rate} is not finite positive"
            );
            if rate > peak {
                peak = rate;
            }
        }
        let target = peak * self.efficient_fraction;
        let chosen = self
            .measured
            .iter()
            .find(|&&(_, rate)| rate >= target)
            .map(|&(chunk, _)| chunk);
        let chunk = chosen.context("no measured chunk reaches the efficient fraction")?;
        Ok(chunk)
    }
}

/// Admission from the persisted hit fractions: the per-token budget is the hit-weighted
/// expert bytes the tier must serve, rounded up to whole experts.
pub fn admission_from_calibration(
    geometry: &ExpertGeometry,
    slot_bytes: u64,
    calibration: &TierCalibration,
    window: u32,
) -> Result<TierAdmission> {
    const U64_BOUND: f64 = 18_446_744_073_709_551_616.0;
    ensure!(slot_bytes > 0, "zero expert slot bytes");
    let hits = calibration
        .hits_by_window
        .get(&window)
        .context("tier calibration has no hit fractions for this residency window")?;
    ensure!(
        hits.len() == geometry.layers as usize,
        "tier calibration has {} layers, expected {}",
        hits.len(),
        geometry.layers
    );
    let mut experts = 0f64;
    for (layer, row) in hits.iter().enumerate() {
        ensure!(
            row.len() == geometry.experts as usize,
            "tier calibration layer {layer} has {} experts, expected {}",
            row.len(),
            geometry.experts
        );
        for (expert, hit) in row.iter().enumerate() {
            ensure!(
                hit.is_finite() && (0.0..=1.0).contains(hit),
                "tier calibration layer {layer} expert {expert} hit {hit} outside [0, 1]"
            );
            experts += *hit;
        }
    }
    let rounded = experts.ceil();
    ensure!(
        rounded.is_finite() && (0.0..U64_BOUND).contains(&rounded),
        "tier calibration admission overflow"
    );
    let budget_bytes_per_token = (rounded as u64)
        .checked_mul(slot_bytes)
        .context("tier calibration admission budget overflow")?;
    Ok(TierAdmission {
        budget_bytes_per_token,
        source: AdmissionSource::Calibration,
    })
}

/// Capacity-only admission: the hard expert cap the tier can hold.
pub fn admission_capacity_only(
    geometry: &ExpertGeometry,
    slot_bytes: u64,
    slots_per_layer: &[u32],
) -> Result<TierAdmission> {
    ensure!(slot_bytes > 0, "zero expert slot bytes");
    ensure!(
        slots_per_layer.len() == geometry.layers as usize,
        "slot plan has {} layers, expected {}",
        slots_per_layer.len(),
        geometry.layers
    );
    let mut budget = 0u64;
    for (layer, &slots) in slots_per_layer.iter().enumerate() {
        ensure!(
            slots <= geometry.experts,
            "slot plan layer {layer} holds {slots} experts, expected at most {}",
            geometry.experts
        );
        let layer_bytes = slot_bytes
            .checked_mul(u64::from(slots))
            .context("capacity-only admission budget overflow")?;
        budget = budget
            .checked_add(layer_bytes)
            .context("capacity-only admission budget overflow")?;
    }
    Ok(TierAdmission {
        budget_bytes_per_token: budget,
        source: AdmissionSource::CapacityOnly,
    })
}

/// The named error when neither the calibration nor a capacity plan is available.
pub fn admission_missing(geometry: &ExpertGeometry) -> anyhow::Error {
    anyhow::anyhow!(
        "E2M1 tier admission is unbound: no per-machine tier calibration and no capacity plan for {} layers x {} experts",
        geometry.layers,
        geometry.experts
    )
}
