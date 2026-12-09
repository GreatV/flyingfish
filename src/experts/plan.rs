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

#[path = "plan_capacity.rs"]
mod capacity;
#[path = "plan_ledger.rs"]
mod ledger;
#[path = "plan_staging.rs"]
mod staging;

pub use capacity::{
    Admission, AdmissionSource, Capacity, DeviceKey, DiskGeometry, HostKey, PeerInputs,
    PeerSendLayout, SpanCandidate, TierAdmission, TierCalibration, admission_budget,
    admission_capacity_only, admission_from_calibration, admission_missing, capacity,
    capacity_with_peer, equal_slots, initial_residency, peer_bounce_seconds, seed_scores,
    select_span, select_span_with_peer, span_borrow_slots,
};
pub use ledger::{Borrow, Tier, TierLedger};
#[cfg(test)]
use staging::staged_waves;
pub use staging::{
    BlockResidency, BlockResources, cohort_capacity, joint_staging_capacity, staging_capacity,
    staging_capacity_ring, staging_rows,
};
#[cfg(test)]
pub use staging::{FORCED_WAVES, pin_host_blocks, pinned_host_blocks};

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "plan_tier_tests.rs"]
mod tier_tests;
