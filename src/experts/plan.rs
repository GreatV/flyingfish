//! Setup-derived expert residency capacity and per-request placement policy.
//! Per-layer slots are equal, with the remainder assigned to low layer ids.
use crate::experts::arena::SlotLayout;
use crate::experts::catalogue::ExpertGeometry;
use anyhow::{Context, Result, ensure};

/// Per-token admission-score decay.
pub const F_DECAY: f64 = 0.98;
/// Minimum decayed frequency for admission.
pub const THETA_MIN: f64 = 1.05;
/// Copies of the request's normalized prefill frequency in the initial score.
pub const F_SEED_SCALE: f64 = 12.0;

/// One measured CPU expert-service cell.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ServiceCell {
    pub workers: u32,
    pub rows: u32,
    pub experts: u32,
    pub seconds: f64,
}

/// Measured CPU miss service table.
#[derive(Clone, Debug, PartialEq)]
pub struct ServiceTable {
    isa: String,
    /// Sorted by `(workers, experts, rows)`.
    cells: Vec<ServiceCell>,
    /// Sorted by `(workers, rows, experts)`.
    by_wr: Vec<ServiceCell>,
    workers: Vec<u32>,
    /// `(worker, start..end)` index into `expert_knots`.
    worker_knot_spans: Vec<(u32, usize, usize)>,
    expert_knots: Vec<u32>,
    min_rows: u32,
    max_rows: u32,
    max_experts: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParticipantTable {
    max_rows: u32,
    measured_rows: u32,
    max_groups: u32,
    measured_groups: u32,
    default_participants: u32,
    /// Row-major `measured_rows * measured_groups` grid (empty when uniform).
    grid: Vec<u32>,
}

impl ServiceTable {
    pub fn new(isa: impl Into<String>, mut cells: Vec<ServiceCell>) -> Result<Self> {
        ensure!(!cells.is_empty(), "empty expert service table");
        let mut min_rows = u32::MAX;
        let mut max_rows = 0u32;
        let mut max_experts = 0u32;
        for cell in &cells {
            ensure!(
                cell.workers > 0 && cell.rows > 0 && cell.experts > 0,
                "service cell has a zero extent: {cell:?}"
            );
            ensure!(
                cell.seconds.is_finite() && cell.seconds > 0.0,
                "service cell has an invalid time: {cell:?}"
            );
            min_rows = min_rows.min(cell.rows);
            max_rows = max_rows.max(cell.rows);
            max_experts = max_experts.max(cell.experts);
        }
        cells.sort_unstable_by_key(|c| (c.workers, c.experts, c.rows));
        for pair in cells.windows(2) {
            ensure!(
                (pair[0].workers, pair[0].experts, pair[0].rows)
                    != (pair[1].workers, pair[1].experts, pair[1].rows),
                "duplicate service cell {:?}",
                pair[1]
            );
        }
        let mut by_wr = cells.clone();
        by_wr.sort_unstable_by_key(|c| (c.workers, c.rows, c.experts));
        let mut workers = Vec::new();
        let mut worker_knot_spans = Vec::new();
        let mut expert_knots = Vec::new();
        let mut idx = 0usize;
        while idx < cells.len() {
            let w = cells[idx].workers;
            workers.push(w);
            let k_start = expert_knots.len();
            let mut last_e = 0u32;
            while idx < cells.len() && cells[idx].workers == w {
                let e = cells[idx].experts;
                if e != last_e {
                    expert_knots.push(e);
                    last_e = e;
                }
                idx += 1;
            }
            worker_knot_spans.push((w, k_start, expert_knots.len()));
        }
        Ok(Self {
            isa: isa.into(),
            cells,
            by_wr,
            workers,
            worker_knot_spans,
            expert_knots,
            min_rows,
            max_rows,
            max_experts,
        })
    }

    pub fn isa(&self) -> &str {
        &self.isa
    }

    /// Worker count with the smallest mean all-miss decode time; ties keep fewer workers.
    pub fn worker_count(&self) -> Result<u32> {
        let mut best: Option<(f64, u32)> = None;
        let mut idx = 0usize;
        while idx < self.by_wr.len() {
            let w = self.by_wr[idx].workers;
            let mut total = 0.0;
            let mut count = 0u32;
            while idx < self.by_wr.len() && self.by_wr[idx].workers == w {
                if self.by_wr[idx].rows == 1 {
                    total += self.by_wr[idx].seconds;
                    count += 1;
                }
                idx += 1;
            }
            if count > 0 {
                let mean = total / f64::from(count);
                if best.is_none_or(|(time, chosen)| mean < time || (mean == time && w < chosen)) {
                    best = Some((mean, w));
                }
            }
        }
        best.map(|(_, workers)| workers)
            .context("service table has no rows=1 cells")
    }

    fn best_worker_for(&self, rows: u32, groups: u32) -> Result<u32> {
        let mut best: Option<(f64, u32)> = None;
        for &worker in &self.workers {
            let seconds = self.estimate_seconds(f64::from(rows), f64::from(groups), worker)?;
            if best
                .is_none_or(|(time, chosen)| seconds < time || (seconds == time && worker < chosen))
            {
                best = Some((seconds, worker));
            }
        }
        best.map(|(_, workers)| workers)
            .context("service table has no workers")
    }

    pub fn pool_worker_count(&self) -> Result<u32> {
        const MAX_PARTICIPANT_CELLS: usize = 16_777_216;
        let total_cells = usize::try_from(self.max_rows)?
            .checked_mul(usize::try_from(self.max_experts)?)
            .context("service table extent overflow")?;
        ensure!(
            total_cells <= MAX_PARTICIPANT_CELLS,
            "service table cells {total_cells} exceeds limit {MAX_PARTICIPANT_CELLS}"
        );
        let mut max_workers = 0u32;
        for rows in 1..=self.max_rows {
            for groups in 1..=self.max_experts {
                max_workers = max_workers.max(self.best_worker_for(rows, groups)?);
            }
        }
        Ok(max_workers.max(self.workers[0]))
    }

    pub fn participant_table(&self, max_rows: u32, max_groups: u32) -> Result<ParticipantTable> {
        const MAX_PARTICIPANT_CELLS: usize = 16_777_216;
        ensure!(max_rows > 0, "zero participant rows");
        ensure!(max_groups > 0, "zero participant groups");
        let measured_rows = max_rows.min(self.max_rows);
        let measured_groups = max_groups.min(self.max_experts);
        let total_cells = usize::try_from(measured_rows)?
            .checked_mul(usize::try_from(measured_groups)?)
            .context("participant table extent overflow")?;
        ensure!(
            total_cells <= MAX_PARTICIPANT_CELLS,
            "participant table cells {total_cells} exceeds limit {MAX_PARTICIPANT_CELLS}"
        );
        let mut grid = Vec::with_capacity(total_cells);
        let mut default_participants = self.workers[0];
        for rows in 1..=measured_rows {
            for groups in 1..=measured_groups {
                let participants = self.best_worker_for(rows, groups)?;
                if rows == 1 && groups == 1 {
                    default_participants = participants;
                }
                grid.push(participants);
            }
        }
        Ok(ParticipantTable {
            max_rows,
            measured_rows,
            max_groups,
            measured_groups,
            default_participants,
            grid,
        })
    }

    /// Largest measured row count.
    pub fn max_rows(&self) -> u32 {
        self.max_rows
    }

    /// Exact cell or linear interpolation along the rows axis; rows outside the measured extent error.
    pub fn rows_time(&self, rows: u32, experts: u32, workers: u32) -> Result<f64> {
        ensure!(rows > 0, "zero service rows");
        let start = self
            .cells
            .partition_point(|cell| (cell.workers, cell.experts) < (workers, experts));
        let end = start
            + self.cells[start..]
                .partition_point(|cell| cell.workers == workers && cell.experts == experts);
        let slice = &self.cells[start..end];
        match slice.binary_search_by_key(&rows, |cell| cell.rows) {
            Ok(pos) => Ok(slice[pos].seconds),
            Err(pos) if pos > 0 && pos < slice.len() => {
                let (lo, lo_s) = (slice[pos - 1].rows, slice[pos - 1].seconds);
                let (hi, hi_s) = (slice[pos].rows, slice[pos].seconds);
                Ok(lo_s + (hi_s - lo_s) * f64::from(rows - lo) / f64::from(hi - lo))
            }
            Err(_) => anyhow::bail!(
                "rows={rows} outside the measured rows extent {}..={} for experts={experts} workers={workers} (isa {})",
                self.min_rows,
                self.max_rows,
                self.isa
            ),
        }
    }

    /// Measured or linearly interpolated service time over the experts axis.
    pub fn seconds(&self, rows: u32, experts: u32, workers: u32) -> Result<f64> {
        ensure!(
            rows > 0 && experts > 0 && workers > 0,
            "zero service extent"
        );
        let start = self
            .by_wr
            .partition_point(|cell| (cell.workers, cell.rows) < (workers, rows));
        let end = start
            + self.by_wr[start..]
                .partition_point(|cell| cell.workers == workers && cell.rows == rows);
        let slice = &self.by_wr[start..end];
        match slice.binary_search_by_key(&experts, |cell| cell.experts) {
            Ok(pos) => Ok(slice[pos].seconds),
            Err(pos) if pos > 0 && pos < slice.len() => {
                let (lo, lo_s) = (slice[pos - 1].experts, slice[pos - 1].seconds);
                let (hi, hi_s) = (slice[pos].experts, slice[pos].seconds);
                Ok(lo_s + (hi_s - lo_s) * f64::from(experts - lo) / f64::from(hi - lo))
            }
            Err(_) => anyhow::bail!(
                "service table has no bracketing cell for rows={rows} experts={experts} workers={workers} (isa {})",
                self.isa
            ),
        }
    }

    /// Continuous bilinear interpolation over calibrated `(rows, experts)` knots, linear above the top `experts` knot.
    pub fn estimate_seconds(&self, rows: f64, experts: f64, workers: u32) -> Result<f64> {
        ensure!(
            rows.is_finite()
                && rows >= 1.0
                && rows <= f64::from(self.max_rows)
                && experts.is_finite()
                && experts >= 0.0
                && workers > 0,
            "invalid continuous service extent rows={rows} experts={experts} workers={workers}"
        );
        if experts == 0.0 {
            return Ok(0.0);
        }
        let span_pos = self
            .worker_knot_spans
            .binary_search_by_key(&workers, |&(w, _, _)| w)
            .map_err(|_| {
                anyhow::anyhow!(
                    "service table has no cells for workers={workers} (isa {})",
                    self.isa
                )
            })?;
        let (_, k_start, k_end) = self.worker_knot_spans[span_pos];
        let knots = &self.expert_knots[k_start..k_end];
        let at_experts = |expert_knot: u32| -> Result<f64> {
            let lo = rows.floor() as u32;
            let hi = rows.ceil() as u32;
            if lo == hi {
                self.rows_time(lo, expert_knot, workers)
            } else {
                let lo_s = self.rows_time(lo, expert_knot, workers)?;
                let hi_s = self.rows_time(hi, expert_knot, workers)?;
                Ok(lo_s + (hi_s - lo_s) * (rows - f64::from(lo)))
            }
        };
        let first = knots[0];
        if experts <= f64::from(first) {
            return Ok(at_experts(first)? * (experts / f64::from(first)));
        }
        let last = knots[knots.len() - 1];
        if experts >= f64::from(last) {
            return Ok(at_experts(last)? * (experts / f64::from(last)));
        }
        let pos = knots.partition_point(|&k| f64::from(k) < experts);
        let (lo, hi) = (knots[pos - 1], knots[pos]);
        let lo_s = at_experts(lo)?;
        let hi_s = at_experts(hi)?;
        Ok(lo_s + (hi_s - lo_s) * (experts - f64::from(lo)) / f64::from(hi - lo))
    }
}

impl ParticipantTable {
    pub fn worker_count(&self) -> u32 {
        self.grid
            .iter()
            .copied()
            .fold(self.default_participants, u32::max)
    }

    pub fn uniform(max_rows: u32, max_groups: u32, participants: u32) -> Result<Self> {
        ensure!(
            max_rows > 0 && max_groups > 0 && participants > 0,
            "zero participant table extent rows={max_rows} groups={max_groups} workers={participants}"
        );
        Ok(Self {
            max_rows,
            measured_rows: max_rows,
            max_groups,
            measured_groups: max_groups,
            default_participants: participants,
            grid: Vec::new(),
        })
    }

    pub fn participant(&self, rows: usize, groups: usize) -> Result<u32> {
        let rows = u32::try_from(rows).context("participant rows exceed u32")?;
        let groups = u32::try_from(groups).context("participant groups exceed u32")?;
        let groups = groups.max(1);
        ensure!(
            rows > 0 && rows <= self.max_rows && groups <= self.max_groups,
            "participant extent rows={rows} groups={groups} outside rows 1..={} groups 1..={}",
            self.max_rows,
            self.max_groups
        );
        if self.grid.is_empty() {
            return Ok(self.default_participants);
        }
        let r = rows.min(self.measured_rows) - 1;
        let g = groups.min(self.measured_groups) - 1;
        Ok(self.grid[r as usize * self.measured_groups as usize + g as usize])
    }
}

/// Setup reserves subtracted before any expert slot or host block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reserves {
    pub device_fixed_bytes: u64,
    pub host_fixed_bytes: u64,
    pub residual_row_bytes: u64,
    pub normalized_row_bytes: u64,
    pub contribution_row_bytes: u64,
    pub done_row_bytes: u64,
    pub route_row_bytes: u64,
    pub prefill_staging_slots: u32,
    pub disk_ring_slots: u32,
}

impl Reserves {
    /// Device bytes reserved outside the expert slots: fixed profile plus staging slots.
    pub fn persistent_bytes(&self, slot_bytes: u64) -> Result<u64> {
        let staging = u64::from(self.prefill_staging_slots)
            .checked_mul(slot_bytes)
            .context("prefill staging overflow")?;
        self.device_fixed_bytes
            .checked_add(staging)
            .context("device reserve overflow")
    }

    /// Whole-span buffer bytes for `span_rows`; time-shared with the expert slot arena.
    pub fn span_bytes(&self, span_rows: u32) -> Result<u64> {
        let per_row = self
            .residual_row_bytes
            .checked_add(self.normalized_row_bytes)
            .and_then(|n| n.checked_add(self.contribution_row_bytes))
            .and_then(|n| n.checked_add(self.done_row_bytes))
            .and_then(|n| n.checked_add(self.route_row_bytes))
            .context("span reserve overflow")?;
        u64::from(span_rows)
            .checked_mul(per_row)
            .context("span buffer overflow")
    }

    pub fn host_bytes(&self, slot_bytes: u64) -> Result<u64> {
        let ring = u64::from(self.disk_ring_slots)
            .checked_mul(slot_bytes)
            .context("disk ring overflow")?;
        self.host_fixed_bytes
            .checked_add(ring)
            .context("host reserve overflow")
    }
}

/// Planner inputs; every quantity is measured or derived by setup.
#[derive(Clone, Debug)]
pub struct PlanInputs<'a> {
    pub geometry: ExpertGeometry,
    pub layout: crate::experts::catalogue::ExpertLayout,
    pub device_free_bytes: u64,
    pub host_available_bytes: u64,
    pub h2d_bytes_per_second: f64,
    pub d2h_bytes_per_second: f64,
    /// Device async copy engines available to expert transfers.
    pub copy_engines: u32,
    pub disk_readers: u32,
    /// Successfully registered host span measured at setup; 0 when unsupported.
    pub host_registration_bytes: u64,
    pub service: &'a ServiceTable,
    pub reserves: &'a Reserves,
    pub span_rows: u32,
    pub wave_rows: u32,
}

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
        (copy_engines, copy_engines.min(2), 0),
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

    let copies = u64::from(copy_engines.min(2));
    // Added bytes are the ring slots past min(copy_engines, 2), each `ring_slot_bytes`.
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
    let host_io = (3 * copies)
        .checked_mul(slot)
        .context("native copy stage bytes overflow")?
        .checked_add(added)
        .context("native copy stage bytes overflow")?;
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
fn staged_waves(geometry: ExpertGeometry, live: u32, budget_slots: u64) -> Result<u32> {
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
    pub device_free_bytes: u64,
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
    pub dense: crate::prefill::DensePlacement,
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
        manifest: &crate::checkpoint::TensorManifest,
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
        let device = resources
            .device_free_bytes
            .checked_sub(device_fixed_bytes)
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
        let dense = crate::prefill::DensePlacement::new(
            &layers,
            None,
            usize::try_from(dense_budget)?,
            usize::try_from(host_dense_budget)?,
        )?;
        let dense_device = (dense.slot_bytes as u64)
            .checked_mul(2)
            .and_then(|n| n.checked_add(dense.resident_bytes as u64))
            .context("block dense device bytes overflow")?;
        let (experts, admission) = cohort_capacity(
            geometry,
            layout,
            resources.rows,
            device
                .checked_sub(dense_device)
                .context("block dense placement exceeds VRAM")?,
            host.checked_sub(dense.host_bytes as u64)
                .context("block dense placement exceeds RAM")?,
            resources.copy_engines,
            resources.staging_slots_max,
        )?;
        ensure!(
            experts.slots_per_layer.iter().all(|&n| n >= minimum_cohort)
                || experts.slots_per_layer.iter().all(|&n| n == 0),
            "block cohort below derived launch coverage"
        );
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

/// Evicted tail slots of a prefill borrow.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Borrow {
    /// Borrowed physical positions, descending.
    pub positions: Vec<u32>,
    pub experts: Vec<(u32, u32)>,
    pub to_host: u32,
    pub to_disk: u32,
    pub d2h_bytes: u64,
    pub disk_bytes: u64,
    /// One flag per victim; true when its host backing must be written.
    pub write_back: Vec<bool>,
    /// Device events each host victim's D2H waits on; filled by the residency.
    pub host_waits: Vec<Option<u64>>,
}

/// Tier of one expert in the provenance ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Gpu,
    Host,
    Disk,
}

/// Sentinel of a slot position not holding a GPU-resident expert.
const EMPTY_SLOT: u32 = u32::MAX;

/// Exact tier membership and byte accounting; the capacity/provenance control. Slot positions are
/// the compact `SlotLayout` ids: rank-major, layer-minor, staging excluded.
pub struct TierLedger {
    layout: SlotLayout,
    host_blocks: u32,
    host_used: u32,
    host_backing: bool,
    gpu: Vec<Vec<bool>>,
    host: Vec<Vec<bool>>,
    /// Physical slot id -> resident expert, or `EMPTY_SLOT`.
    slots: Vec<u32>,
    /// Physical slot id -> layer.
    layer_of: Vec<u32>,
    /// Flattened `layer * experts + expert` -> physical slot id, or `EMPTY_SLOT`.
    slot_of: Vec<u32>,
    /// Physical slot positions grouped by layer in rank order.
    layer_positions: Vec<u32>,
    /// Prefix offsets into `layer_positions`, length `layers + 1`.
    layer_offsets: Vec<usize>,
    /// Positions lent to the span buffers; unavailable to admission until the refill.
    borrowed: Vec<bool>,
}

impl TierLedger {
    /// Starts with every slot free and the host tier empty.
    pub fn empty(layout: SlotLayout, host_blocks: u32) -> Result<Self> {
        let geometry = layout.geometry();
        let (layer_of, layer_positions, layer_offsets, count) = Self::positions(&layout)?;
        let routed = u64::from(geometry.layers) * u64::from(geometry.experts);
        let peer_complete = (layout.gpu0_layers()..geometry.layers)
            .all(|layer| layout.slot_count(layer).ok() == Some(geometry.experts));
        let swappable = u64::from(layout.gpu0_layers()) * u64::from(geometry.experts);
        let total_experts = (geometry.layers as usize)
            .checked_mul(geometry.experts as usize)
            .context("ledger expert index overflow")?;
        let ledger = Self {
            host_backing: u64::from(host_blocks) == routed
                || (peer_complete && u64::from(host_blocks) == swappable),
            host_used: 0,
            gpu: vec![vec![false; geometry.experts as usize]; geometry.layers as usize],
            host: vec![vec![false; geometry.experts as usize]; geometry.layers as usize],
            slots: vec![EMPTY_SLOT; count],
            layer_of,
            slot_of: vec![EMPTY_SLOT; total_experts],
            layer_positions,
            layer_offsets,
            borrowed: vec![false; count],
            layout,
            host_blocks,
        };
        ledger.check()?;
        Ok(ledger)
    }

    /// Starts from a request's initial GPU set, one expert per rank; the host tier starts empty.
    pub fn new(layout: SlotLayout, host_blocks: u32, initial: &[Vec<u32>]) -> Result<Self> {
        let geometry = layout.geometry();
        ensure!(
            initial.len() == geometry.layers as usize,
            "ledger layer count mismatch"
        );
        let experts = geometry.experts as usize;
        let mut ledger = Self::empty(layout, host_blocks)?;
        for (layer, set) in initial.iter().enumerate() {
            let count = ledger.slot_count(layer as u32)?;
            ensure!(
                set.len() == count as usize,
                "layer {layer} initial set has {} experts for {count} slots",
                set.len()
            );
            let offset = ledger.layer_offsets[layer];
            for (rank, &expert) in set.iter().enumerate() {
                ensure!(
                    expert < geometry.experts,
                    "initial expert {expert} outside {}",
                    geometry.experts
                );
                ensure!(
                    !ledger.gpu[layer][expert as usize],
                    "duplicate initial expert {expert}"
                );
                let pos_u32 = ledger.layer_positions[offset + rank];
                let position = pos_u32 as usize;
                ledger.gpu[layer][expert as usize] = true;
                ledger.slots[position] = expert;
                ledger.slot_of[layer * experts + expert as usize] = pos_u32;
            }
        }
        ledger.check()?;
        Ok(ledger)
    }

    fn positions(layout: &SlotLayout) -> Result<SlotPositions> {
        let geometry = layout.geometry();
        let bytes = layout.slot_bytes();
        let mut count = 0usize;
        for layer in 0..geometry.layers {
            count = count
                .checked_add(layout.slot_count(layer)? as usize)
                .context("slot position count overflow")?;
        }
        let mut layer_of = vec![u32::MAX; count];
        let mut layer_positions = Vec::with_capacity(count);
        let mut layer_offsets = Vec::with_capacity(geometry.layers as usize + 1);
        layer_offsets.push(0);
        for layer in 0..geometry.layers {
            for rank in 0..layout.slot_count(layer)? {
                let start = layout.resident_slot(layer, rank)?.start;
                ensure!(
                    start % bytes == 0,
                    "resident slot start {start} is not slot-aligned"
                );
                let position = start / bytes;
                ensure!(
                    position < count && layer_of[position] == u32::MAX,
                    "slot layout resolves two ranks to position {position}"
                );
                let pos_u32 = u32::try_from(position).context("slot position exceeds u32")?;
                layer_of[position] = layer;
                layer_positions.push(pos_u32);
            }
            layer_offsets.push(layer_positions.len());
        }
        Ok((layer_of, layer_positions, layer_offsets, count))
    }

    fn slot_count(&self, layer: u32) -> Result<u32> {
        self.layout.slot_count(layer)
    }

    pub fn tier(&self, layer: u32, expert: u32) -> Result<Tier> {
        self.check_index(layer, expert)?;
        let (layer, expert) = (layer as usize, expert as usize);
        Ok(if self.gpu[layer][expert] {
            Tier::Gpu
        } else if self.host[layer][expert] {
            Tier::Host
        } else {
            Tier::Disk
        })
    }

    pub fn has_full_host_backing(&self) -> bool {
        self.host_backing
    }

    fn check_index(&self, layer: u32, expert: u32) -> Result<()> {
        let geometry = self.layout.geometry();
        ensure!(
            layer < geometry.layers,
            "expert layer {layer} outside {}",
            geometry.layers
        );
        ensure!(
            expert < geometry.experts,
            "expert {expert} outside {}",
            geometry.experts
        );
        Ok(())
    }

    fn free_host_blocks(&self) -> u32 {
        self.host_blocks.saturating_sub(self.host_used)
    }

    /// Admits a host expert into a GPU slot; complete backing retains both host copies.
    pub fn admit_host(&mut self, layer: u32, expert: u32, victim: u32) -> Result<()> {
        self.check_index(layer, expert)?;
        self.check_index(layer, victim)?;
        let (l, e, v) = (layer as usize, expert as usize, victim as usize);
        ensure!(
            !self.gpu[l][e],
            "expert {expert} of layer {layer} is already GPU resident"
        );
        ensure!(
            self.host[l][e],
            "expert {expert} of layer {layer} is not host resident"
        );
        ensure!(
            self.gpu[l][v],
            "victim {victim} of layer {layer} is not GPU resident"
        );
        ensure!(expert != victim, "candidate {expert} equals its victim");
        let release_e = !self.host_backing;
        let add_v = !self.host[l][v];
        ensure!(
            !(add_v && !release_e) || self.free_host_blocks() > 0,
            "no free host block for the victim"
        );
        let position = self.slot_position(layer, victim)?;
        ensure!(
            !self.borrowed[position],
            "victim slot {position} is borrow-claimed"
        );
        if release_e {
            self.host[l][e] = false;
            self.host_used -= 1;
        }
        if add_v {
            self.host[l][v] = true;
            self.host_used += 1;
        }
        self.gpu[l][e] = true;
        self.gpu[l][v] = false;
        self.slots[position] = expert;
        let stride = self.layout.geometry().experts as usize;
        self.slot_of[l * stride + v] = EMPTY_SLOT;
        self.slot_of[l * stride + e] = position as u32;
        debug_assert!(self.check().is_ok());
        Ok(())
    }

    /// Admits a disk expert; the victim goes to a spare host block or to the disk tier.
    pub fn admit_disk(
        &mut self,
        layer: u32,
        expert: u32,
        victim: u32,
        host_block_free: bool,
    ) -> Result<()> {
        self.check_index(layer, expert)?;
        self.check_index(layer, victim)?;
        let (l, e, v) = (layer as usize, expert as usize, victim as usize);
        ensure!(
            self.tier(layer, expert)? == Tier::Disk,
            "expert {expert} is not disk resident"
        );
        ensure!(
            self.gpu[l][v],
            "victim {victim} of layer {layer} is not GPU resident"
        );
        ensure!(expert != victim, "candidate {expert} equals its victim");
        let add_v = host_block_free && !self.host[l][v];
        ensure!(
            !add_v || self.free_host_blocks() > 0,
            "no free host block for the victim"
        );
        let position = self.slot_position(layer, victim)?;
        ensure!(
            !self.borrowed[position],
            "victim slot {position} is borrow-claimed"
        );
        self.gpu[l][e] = true;
        self.gpu[l][v] = false;
        if add_v {
            self.host[l][v] = true;
            self.host_used += 1;
        }
        self.slots[position] = expert;
        let stride = self.layout.geometry().experts as usize;
        self.slot_of[l * stride + v] = EMPTY_SLOT;
        self.slot_of[l * stride + e] = position as u32;
        debug_assert!(self.check().is_ok());
        Ok(())
    }

    /// Drops a GPU-only expert to the disk tier without a host copy.
    #[cfg(test)]
    pub fn evict_gpu(&mut self, layer: u32, expert: u32) -> Result<()> {
        self.check_index(layer, expert)?;
        let (l, e) = (layer as usize, expert as usize);
        ensure!(
            self.gpu[l][e],
            "expert {expert} of layer {layer} is not GPU resident"
        );
        let position = self.slot_position(layer, expert)?;
        self.gpu[l][e] = false;
        self.slots[position] = EMPTY_SLOT;
        let stride = self.layout.geometry().experts as usize;
        self.slot_of[l * stride + e] = EMPTY_SLOT;
        debug_assert!(self.check().is_ok());
        Ok(())
    }

    /// Places a non-GPU expert into the first empty, non-borrowed slot of its layer.
    pub fn install(&mut self, layer: u32, expert: u32) -> Result<u32> {
        self.check_index(layer, expert)?;
        let (l, e) = (layer as usize, expert as usize);
        ensure!(
            !self.gpu[l][e],
            "expert {expert} of layer {layer} is already GPU resident"
        );
        let pos_u32 = self
            .empty_slot(layer)?
            .with_context(|| format!("layer {layer} has no empty slot for expert {expert}"))?;
        let position = pos_u32 as usize;
        if self.host[l][e] && !self.host_backing {
            self.host[l][e] = false;
            self.host_used -= 1;
        }
        self.gpu[l][e] = true;
        self.slots[position] = expert;
        let stride = self.layout.geometry().experts as usize;
        self.slot_of[l * stride + e] = pos_u32;
        debug_assert!(self.check().is_ok());
        Ok(pos_u32)
    }

    /// Physical position of the first empty, non-borrowed slot of a layer.
    pub fn empty_slot(&self, layer: u32) -> Result<Option<u32>> {
        self.slot_count(layer)?;
        let l = layer as usize;
        for &pos in &self.layer_positions[self.layer_offsets[l]..self.layer_offsets[l + 1]] {
            let position = pos as usize;
            if self.slots[position] == EMPTY_SLOT && !self.borrowed[position] {
                return Ok(Some(pos));
            }
        }
        Ok(None)
    }

    /// Slot position of a GPU-resident expert.
    pub fn slot(&self, layer: u32, expert: u32) -> Result<u32> {
        u32::try_from(self.slot_position(layer, expert)?).context("slot position exceeds u32")
    }

    fn slot_position(&self, layer: u32, expert: u32) -> Result<usize> {
        self.check_index(layer, expert)?;
        let stride = self.layout.geometry().experts as usize;
        let pos = self.slot_of[layer as usize * stride + expert as usize];
        ensure!(
            pos != EMPTY_SLOT,
            "expert {expert} of layer {layer} has no slot"
        );
        Ok(pos as usize)
    }

    /// Marks a non-GPU expert host-resident within the host block capacity.
    pub fn place_host(&mut self, layer: u32, expert: u32) -> Result<()> {
        self.check_index(layer, expert)?;
        let (l, e) = (layer as usize, expert as usize);
        ensure!(
            !self.gpu[l][e] || self.host_backing,
            "expert {expert} of layer {layer} is GPU resident"
        );
        ensure!(
            !self.host[l][e],
            "expert {expert} of layer {layer} is already host resident"
        );
        ensure!(
            self.free_host_blocks() > 0,
            "host tier holds {} experts for {} blocks",
            self.host_used,
            self.host_blocks
        );
        self.host[l][e] = true;
        self.host_used += 1;
        debug_assert!(self.check().is_ok());
        Ok(())
    }

    /// Moves one host block from a host resident to a disk expert. The host block count is unchanged.
    pub fn replace_host(&mut self, layer: u32, expert: u32, victim: u32) -> Result<()> {
        self.check_index(layer, expert)?;
        self.check_index(layer, victim)?;
        ensure!(expert != victim, "candidate {expert} equals its victim");
        let (l, e, v) = (layer as usize, expert as usize, victim as usize);
        ensure!(
            !self.gpu[l][e] && !self.gpu[l][v],
            "expert {expert} or victim {victim} of layer {layer} is GPU resident"
        );
        ensure!(
            self.tier(layer, expert)? == Tier::Disk,
            "expert {expert} of layer {layer} is not disk resident"
        );
        ensure!(
            self.tier(layer, victim)? == Tier::Host,
            "victim {victim} of layer {layer} is not host resident"
        );
        self.host[l][v] = false;
        self.host[l][e] = true;
        debug_assert!(self.check().is_ok());
        Ok(())
    }

    /// Physical positions of the layer's empty, non-borrowed slots.
    pub fn empty_slots(&self, layer: u32) -> Result<u32> {
        self.slot_count(layer)?;
        let l = layer as usize;
        let mut empty = 0u32;
        for &pos in &self.layer_positions[self.layer_offsets[l]..self.layer_offsets[l + 1]] {
            let position = pos as usize;
            if self.slots[position] == EMPTY_SLOT && !self.borrowed[position] {
                empty += 1;
            }
        }
        Ok(empty)
    }

    /// Borrows the last `slots` existing physical positions of the resident prefix
    /// (SlotLayout `borrowed_tail`, staging excluded, every layer's first slot retained).
    /// At most `to_host_limit` new host copies are written; existing backing is retained.
    /// Empty positions are only marked borrowed. The position list and host capacity are
    /// validated before mutating. Reached only through `Residency::borrow`.
    pub(crate) fn borrow_tail(&mut self, slots: u32, to_host_limit: u32) -> Result<Borrow> {
        ensure!(slots > 0, "zero borrowed slots");
        let range = self.layout.borrowed_tail(slots)?;
        let bytes = self.layout.slot_bytes();
        let slot_bytes = bytes as u64;
        ensure!(
            range.start % bytes == 0 && range.end % bytes == 0,
            "borrowed tail {range:?} is not slot-aligned"
        );
        let first = range.start / bytes;
        let end = range.end / bytes;
        ensure!(
            end <= self.slots.len(),
            "borrowed tail {range:?} exceeds {} positions",
            self.slots.len()
        );
        let mut needed_copies = 0u32;
        for position in (first..end).rev() {
            ensure!(
                !self.borrowed[position],
                "slot position {position} is already borrowed"
            );
            let expert = self.slots[position];
            if expert != EMPTY_SLOT {
                let l = self.layer_of[position] as usize;
                let e = expert as usize;
                ensure!(self.gpu[l][e], "slot owner {expert} is not GPU resident");
                if !self.host[l][e] && needed_copies < to_host_limit {
                    needed_copies += 1;
                }
            }
        }
        ensure!(
            needed_copies <= self.free_host_blocks(),
            "host tier holds {} experts for {} blocks (borrow needs {needed_copies})",
            self.host_used,
            self.host_blocks
        );
        let stride = self.layout.geometry().experts as usize;
        let mut positions: Vec<u32> = Vec::with_capacity(slots as usize);
        let mut victims: Vec<(u32, u32)> = Vec::with_capacity(slots as usize);
        let mut new_copies = 0u32;
        let mut to_host = 0u32;
        let mut to_disk = 0u32;
        let mut write_back = Vec::with_capacity(slots as usize);
        for position in (first..end).rev() {
            self.borrowed[position] = true;
            positions.push(u32::try_from(position).context("slot position exceeds u32")?);
            let expert = self.slots[position];
            if expert == EMPTY_SLOT {
                continue;
            }
            let layer = self.layer_of[position];
            let (l, e) = (layer as usize, expert as usize);
            self.gpu[l][e] = false;
            let backed = self.host[l][e];
            let copy = !backed && new_copies < to_host_limit;
            if copy {
                self.host[l][e] = true;
                self.host_used += 1;
                new_copies += 1;
                to_host += 1;
            } else if backed {
                to_host += 1;
            } else {
                to_disk += 1;
            }
            self.slots[position] = EMPTY_SLOT;
            self.slot_of[l * stride + e] = EMPTY_SLOT;
            victims.push((layer, expert));
            write_back.push(copy);
        }
        self.check()?;
        Ok(Borrow {
            d2h_bytes: u64::from(new_copies) * slot_bytes,
            disk_bytes: u64::from(to_disk) * slot_bytes,
            positions,
            experts: victims,
            to_host,
            to_disk,
            write_back,
            host_waits: Vec::new(),
        })
    }

    /// Returns every borrowed position to admission; the decode target repopulates them.
    /// Reached only through `Residency::refill`.
    pub(crate) fn refill_tail(&mut self) -> Result<Vec<u32>> {
        let mut returned = Vec::new();
        for (position, borrowed) in self.borrowed.iter_mut().enumerate() {
            if *borrowed {
                *borrowed = false;
                returned.push(u32::try_from(position).context("slot position exceeds u32")?);
            }
        }
        self.check()?;
        Ok(returned)
    }

    pub fn unique_bytes(&self) -> Result<u64> {
        let slots = self
            .gpu
            .iter()
            .zip(&self.host)
            .flat_map(|(gpu, host)| gpu.iter().zip(host))
            .filter(|(gpu, host)| **gpu || **host)
            .count();
        u64::try_from(slots)?
            .checked_mul(self.layout.slot_bytes() as u64)
            .context("unique bytes overflow")
    }

    pub fn disk_bytes(&self) -> Result<u64> {
        let geometry = self.layout.geometry();
        let routed = u64::from(geometry.layers)
            .checked_mul(u64::from(geometry.experts))
            .context("routed expert count overflow")?;
        let slot = self.layout.slot_bytes() as u64;
        let used = self.unique_bytes()? / slot;
        routed
            .checked_sub(used)
            .and_then(|n| n.checked_mul(slot))
            .context("disk bytes overflow")
    }

    pub fn check(&self) -> Result<()> {
        let geometry = self.layout.geometry();
        let experts = geometry.experts as usize;
        ensure!(
            self.layer_of.len() == self.slots.len() && self.borrowed.len() == self.slots.len(),
            "ledger position arrays disagree"
        );
        ensure!(
            !self.layer_of.contains(&u32::MAX),
            "slot layout leaves a position unmapped"
        );
        ensure!(
            self.slot_of.len() == geometry.layers as usize * experts,
            "ledger slot_of table size mismatch"
        );
        let mut host_used = 0u32;
        for layer in 0..geometry.layers {
            let l = layer as usize;
            let positions = &self.layer_positions[self.layer_offsets[l]..self.layer_offsets[l + 1]];
            let count = positions.len();
            let mut slotted_count = 0usize;
            for (rank, &pos_u32) in positions.iter().enumerate() {
                let position = pos_u32 as usize;
                ensure!(
                    self.layer_of[position] == layer,
                    "slot {position} does not belong to layer {layer}"
                );
                if self.borrowed[position] {
                    ensure!(
                        self.slots[position] == EMPTY_SLOT,
                        "borrowed position {position} still holds an expert"
                    );
                }
                let expert = self.slots[position];
                if expert != EMPTY_SLOT {
                    ensure!(
                        (expert as usize) < experts,
                        "slot rank {rank} of layer {layer} holds expert {expert} outside the layer"
                    );
                    ensure!(
                        self.gpu[l][expert as usize],
                        "slot rank {rank} of layer {layer} holds non-resident expert {expert}"
                    );
                    ensure!(
                        self.slot_of[l * experts + expert as usize] == pos_u32,
                        "layer {layer} holds one expert in two slots"
                    );
                    slotted_count += 1;
                }
            }
            let mut gpu_count = 0usize;
            for expert in 0..experts {
                let in_gpu = self.gpu[l][expert];
                let in_host = self.host[l][expert];
                ensure!(
                    self.host_backing || !(in_gpu && in_host),
                    "expert {expert} of layer {layer} is both GPU and host resident"
                );
                let pos = self.slot_of[l * experts + expert];
                if in_gpu {
                    gpu_count += 1;
                    ensure!(
                        pos != EMPTY_SLOT
                            && (pos as usize) < self.slots.len()
                            && self.layer_of[pos as usize] == layer
                            && self.slots[pos as usize] == expert as u32,
                        "GPU expert {expert} of layer {layer} has no slot"
                    );
                } else {
                    ensure!(
                        pos == EMPTY_SLOT,
                        "non-GPU expert {expert} of layer {layer} retains slot {pos}"
                    );
                }
                if in_host {
                    host_used += 1;
                }
            }
            ensure!(
                gpu_count <= count,
                "layer {layer} holds {gpu_count} GPU experts for {count} slots"
            );
            ensure!(
                slotted_count == gpu_count,
                "layer {layer} holds one expert in two slots"
            );
        }
        ensure!(
            host_used == self.host_used,
            "host tier counter drift: {host_used} vs {}",
            self.host_used
        );
        ensure!(
            host_used <= self.host_blocks,
            "host tier holds {host_used} experts for {} blocks",
            self.host_blocks
        );
        Ok(())
    }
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

type SlotPositions = (Vec<u32>, Vec<u32>, Vec<usize>, usize);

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

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;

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

#[cfg(test)]
#[path = "plan_tier_tests.rs"]
mod tier_tests;
