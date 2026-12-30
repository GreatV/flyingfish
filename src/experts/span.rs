//! Prefill span service: cohort classes and the wave plan for one layer's whole-span routing.
use crate::experts::arena::SlotEvents;
use crate::experts::catalogue::ExpertGeometry;
use crate::experts::plan::ServiceTable;
use anyhow::{Context, Result, ensure};
use std::collections::VecDeque;

/// Measured service rates and the setup-bound CPU row constraint.
pub struct SpanRates<'a> {
    pub service: &'a ServiceTable,
    pub h2d_bytes_per_second: f64,
    pub cpu_row_limit: u32,
}

/// Service class of one routed expert in a span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanClass {
    Resident,
    Streamed,
    Cpu,
}

/// Per-layer span execution plan; `update` rewrites an instance in place without allocating.
/// `staged` is one flat expert list whose `staging_slots`-expert chunks are the cohorts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanPlan {
    span_rows: u32,
    wave_rows: u32,
    waves: u32,
    streamed_bytes: u64,
    geometry: ExpertGeometry,
    slot_bytes: u64,
    staging_slots: u32,
    resident_group_size: u32,
    workers: u32,
    resident: Vec<u32>,
    staged: Vec<u32>,
    cpu: Vec<u32>,
    expert_cohort: Vec<u16>,
    cohort_offsets: Vec<usize>,
    cohort_cursor: Vec<usize>,
    assignment_rows: Vec<u32>,
    wave_offsets: Vec<usize>,
    packed_waves: Vec<(u32, u32, u32)>,
}

/// Whole-slot subranges of a continuous expert batch with a bounded contribution buffer.
#[cfg(feature = "cuda")]
pub(crate) fn contribution_ranges(
    offset: &[usize],
    batch: std::ops::Range<usize>,
    rows: usize,
) -> Result<Vec<std::ops::Range<usize>>> {
    ensure!(batch.end < offset.len(), "expert batch outside offsets");
    let mut ranges = Vec::new();
    let mut start = batch.start;
    for slot in batch.clone() {
        let n = offset[slot + 1]
            .checked_sub(offset[slot])
            .context("expert offsets decrease")?;
        ensure!(n <= rows, "expert {slot} exceeds {rows} contribution rows");
        if offset[slot + 1] - offset[start] > rows {
            ranges.push(start..slot);
            start = slot;
        }
    }
    if offset[batch.end] != offset[start] {
        ranges.push(start..batch.end);
    }
    Ok(ranges)
}

impl SpanPlan {
    /// Setup-time allocation for one geometry's experts and `staging_slots`-expert cohorts;
    /// `workers` is the service table's selected worker count.
    pub fn new(
        geometry: &ExpertGeometry,
        slot_bytes: u64,
        staging_slots: u32,
        workers: u32,
    ) -> Result<Self> {
        ensure!(slot_bytes > 0, "zero expert slot bytes");
        ensure!(staging_slots > 0, "zero prefill staging slots");
        ensure!(workers > 0, "zero service workers");
        ensure!(geometry.experts > 0, "zero span experts");
        ensure!(geometry.top_k > 0, "zero span top_k");
        let experts = geometry.experts as usize;
        let max_cohorts = experts.div_ceil(staging_slots as usize) + 1;
        Ok(Self {
            span_rows: 0,
            wave_rows: 0,
            waves: 0,
            streamed_bytes: 0,
            geometry: *geometry,
            slot_bytes,
            staging_slots,
            resident_group_size: geometry.experts,
            workers,
            resident: Vec::with_capacity(experts),
            staged: Vec::with_capacity(experts),
            cpu: Vec::with_capacity(experts),
            expert_cohort: vec![u16::MAX; experts],
            cohort_offsets: Vec::with_capacity(max_cohorts + 1),
            cohort_cursor: Vec::with_capacity(max_cohorts),
            assignment_rows: Vec::new(),
            wave_offsets: Vec::with_capacity(max_cohorts + 1),
            packed_waves: Vec::new(),
        })
    }

    pub fn with_resident_group_size(mut self, experts: u32) -> Result<Self> {
        ensure!(
            experts >= self.staging_slots.min(self.geometry.experts)
                && experts > 0
                && experts <= self.geometry.experts,
            "resident group size {experts} outside staging/geometry bounds"
        );
        self.resident_group_size = experts;
        Ok(self)
    }

    /// Rewrites the reusable cohorts from routed row counts and current residency.
    pub fn update(
        &mut self,
        counts: &[u32],
        resident: &[bool],
        span_rows: u32,
        wave_rows: u32,
        rates: &SpanRates<'_>,
    ) -> Result<()> {
        const STACK_CLASS_CAP: usize = 512;
        const ROW_CACHE_CAP: usize = 64;
        let geometry = &self.geometry;
        ensure!(
            counts.len() == geometry.experts as usize,
            "expert counts hold {} experts, expected {}",
            counts.len(),
            geometry.experts
        );
        ensure!(
            resident.len() == geometry.experts as usize,
            "residency holds {} experts, expected {}",
            resident.len(),
            geometry.experts
        );
        ensure!(span_rows > 0, "zero span rows");
        ensure!(
            wave_rows > 0 && wave_rows <= span_rows,
            "wave rows {wave_rows} outside the span {span_rows}"
        );
        ensure!(
            rates.h2d_bytes_per_second.is_finite() && rates.h2d_bytes_per_second > 0.0,
            "invalid H2D rate {}",
            rates.h2d_bytes_per_second
        );
        let slot_bytes = self.slot_bytes;
        let copy_seconds = slot_bytes as f64 / rates.h2d_bytes_per_second;
        let workers = self.workers;
        let max_rows = rates.service.max_rows();
        let mut at_max: Option<f64> = None;
        let mut row_streamed = [None::<bool>; ROW_CACHE_CAP];
        let mut stack_classes = [SpanClass::Cpu; STACK_CLASS_CAP];
        let use_stack = counts.len() <= STACK_CLASS_CAP;
        let mut streamed = 0usize;
        for (expert, &rows) in counts.iter().enumerate() {
            if rows == 0 {
                continue;
            }
            let class = if resident[expert] {
                SpanClass::Resident
            } else if rows > rates.cpu_row_limit {
                SpanClass::Streamed
            } else if rows > max_rows {
                let max_time = match at_max {
                    Some(time) => time,
                    None => {
                        let time = rates.service.rows_time(max_rows, 1, workers)?;
                        at_max = Some(time);
                        time
                    }
                };
                ensure!(
                    copy_seconds < max_time,
                    "expert {expert} rows={rows} exceed the measured rows extent ..={max_rows} and the CPU route wins at {max_rows}"
                );
                SpanClass::Streamed
            } else {
                let is_streamed = if (rows as usize) < ROW_CACHE_CAP {
                    if let Some(cached) = row_streamed[rows as usize] {
                        cached
                    } else {
                        let flag = copy_seconds < rates.service.rows_time(rows, 1, workers)?;
                        row_streamed[rows as usize] = Some(flag);
                        flag
                    }
                } else {
                    copy_seconds < rates.service.rows_time(rows, 1, workers)?
                };
                if is_streamed {
                    SpanClass::Streamed
                } else {
                    SpanClass::Cpu
                }
            };
            if use_stack {
                stack_classes[expert] = class;
            }
            if class == SpanClass::Streamed {
                streamed += 1;
            }
        }
        let streamed_bytes = u64::try_from(streamed)?
            .checked_mul(slot_bytes)
            .context("streamed span bytes overflow")?;
        self.resident.clear();
        self.staged.clear();
        self.cpu.clear();
        for (expert, &rows) in counts.iter().enumerate() {
            if rows == 0 {
                continue;
            }
            let class = if use_stack {
                stack_classes[expert]
            } else if resident[expert] {
                SpanClass::Resident
            } else if rows > rates.cpu_row_limit || rows > max_rows {
                SpanClass::Streamed
            } else if let Some(flag) = row_streamed.get(rows as usize).copied().flatten() {
                if flag {
                    SpanClass::Streamed
                } else {
                    SpanClass::Cpu
                }
            } else if copy_seconds < rates.service.rows_time(rows, 1, workers)? {
                SpanClass::Streamed
            } else {
                SpanClass::Cpu
            };
            match class {
                SpanClass::Resident => self.resident.push(expert as u32),
                SpanClass::Streamed => self.staged.push(expert as u32),
                SpanClass::Cpu => self.cpu.push(expert as u32),
            }
        }
        self.span_rows = span_rows;
        self.wave_rows = wave_rows;
        self.waves = span_rows.div_ceil(wave_rows);
        self.streamed_bytes = streamed_bytes;
        self.wave_offsets.clear();
        self.packed_waves.clear();
        Ok(())
    }

    /// Buckets whole-span assignments by cohort in one pass and cuts each cohort into
    /// contiguous `(base, rows, active)` waves with `0 < active <= wave_rows * top_k`.
    pub fn pack_waves(&mut self, counts: &[u32], ids: &[i32]) -> Result<()> {
        let experts = self.geometry.experts as usize;
        let top_k = self.geometry.top_k as usize;
        let choices = (self.span_rows as usize)
            .checked_mul(top_k)
            .context("span choice count overflow")?;
        ensure!(
            self.span_rows > 0 && self.wave_rows > 0,
            "span plan is not initialized"
        );
        ensure!(
            counts.len() == experts,
            "expert counts hold {} experts, expected {experts}",
            counts.len()
        );
        ensure!(
            ids.len() == choices,
            "routed ids hold {} choices, expected {choices}",
            ids.len()
        );
        let resident_cohorts = self.resident_cohort_count();
        let num_cohorts = resident_cohorts + self.cohort_count() as usize;
        ensure!(
            num_cohorts <= experts.div_ceil(self.staging_slots as usize) + 1,
            "resident/staged cohorts exceed the setup allocation"
        );
        ensure!(
            num_cohorts < usize::from(u16::MAX),
            "cohort count {num_cohorts} exceeds u16 sentinel limit"
        );
        let weight_row_bytes = top_k * 2;
        let row_alignment: u32 = match weight_row_bytes % 16 {
            0 => 1,
            8 => 2,
            4 | 12 => 4,
            2 | 6 | 10 | 14 => 8,
            _ => 16,
        };
        ensure!(
            self.wave_rows >= row_alignment || self.wave_rows == self.span_rows,
            "wave rows {} below row alignment {row_alignment} for span {}",
            self.wave_rows,
            self.span_rows
        );
        let max_active = (self.wave_rows as usize)
            .checked_mul(top_k)
            .context("wave active capacity overflow")?;
        u32::try_from(max_active).context("wave active capacity exceeds u32")?;
        let active_rows = if self.wave_rows < row_alignment {
            self.wave_rows as usize
        } else {
            self.wave_rows as usize - row_alignment as usize + 1
        };
        let active_limit = active_rows
            .checked_mul(top_k)
            .context("wave active capacity overflow")?;
        self.packed_waves.clear();
        self.wave_offsets.clear();
        self.expert_cohort.fill(u16::MAX);
        for (cohort, chunk) in self
            .resident
            .chunks(self.resident_group_size as usize)
            .enumerate()
        {
            let tag = cohort as u16;
            for &expert in chunk {
                self.expert_cohort[expert as usize] = tag;
            }
        }
        for (cohort, chunk) in self.staged.chunks(self.staging_slots as usize).enumerate() {
            let tag = (cohort + resident_cohorts) as u16;
            for &expert in chunk {
                self.expert_cohort[expert as usize] = tag;
            }
        }
        self.cohort_offsets.clear();
        self.cohort_offsets.push(0);
        let mut total = 0usize;
        if self.resident.is_empty() {
            self.cohort_offsets.push(0);
        } else {
            for chunk in self.resident.chunks(self.resident_group_size as usize) {
                let cohort_total = chunk
                    .iter()
                    .try_fold(0usize, |acc, &expert| {
                        acc.checked_add(counts[expert as usize] as usize)
                    })
                    .context("cohort assignment offset overflow")?;
                total = total
                    .checked_add(cohort_total)
                    .context("cohort assignment offset overflow")?;
                self.cohort_offsets.push(total);
            }
        }
        for chunk in self.staged.chunks(self.staging_slots as usize) {
            let cohort_total = chunk
                .iter()
                .try_fold(0usize, |acc, &expert| {
                    acc.checked_add(counts[expert as usize] as usize)
                })
                .context("cohort assignment offset overflow")?;
            total = total
                .checked_add(cohort_total)
                .context("cohort assignment offset overflow")?;
            self.cohort_offsets.push(total);
        }
        self.cohort_cursor.clear();
        self.cohort_cursor
            .extend_from_slice(&self.cohort_offsets[..num_cohorts]);
        if self.assignment_rows.len() < total {
            self.assignment_rows.resize(total, 0);
        }
        for (row, row_ids) in ids.chunks_exact(top_k).enumerate() {
            let row_u32 = row as u32;
            for &expert in row_ids {
                let index = usize::try_from(expert)
                    .ok()
                    .filter(|&index| index < experts)
                    .with_context(|| format!("routed expert {expert} outside 0..{experts}"))?;
                let cohort = self.expert_cohort[index];
                if cohort != u16::MAX {
                    let c = cohort as usize;
                    let pos = self.cohort_cursor[c];
                    ensure!(
                        pos < self.cohort_offsets[c + 1],
                        "cohort {c} assignment count exceeds span count"
                    );
                    self.assignment_rows[pos] = row_u32;
                    self.cohort_cursor[c] = pos + 1;
                }
            }
        }
        for c in 0..num_cohorts {
            ensure!(
                self.cohort_cursor[c] == self.cohort_offsets[c + 1],
                "cohort {c} bucketed {} of {} assignments",
                self.cohort_cursor[c] - self.cohort_offsets[c],
                self.cohort_offsets[c + 1] - self.cohort_offsets[c]
            );
        }
        let align_mask = !(row_alignment - 1);
        self.packed_waves.clear();
        self.wave_offsets.clear();
        self.wave_offsets.push(0);
        for c in 0..num_cohorts {
            let rows = &self.assignment_rows[self.cohort_offsets[c]..self.cohort_offsets[c + 1]];
            let mut idx = 0usize;
            while idx < rows.len() {
                let raw_base = rows[idx];
                let base = raw_base & align_mask;
                let mut end = (idx + active_limit).min(rows.len());
                if end < rows.len() {
                    let split_row = rows[end];
                    while end > idx && rows[end - 1] == split_row {
                        end -= 1;
                    }
                }
                if end == idx {
                    self.wave_offsets.clear();
                    self.packed_waves.clear();
                    anyhow::bail!("wave packing made no progress at cohort {c} row {base}");
                }
                let wave_end = if row_alignment == 1 {
                    rows[end - 1] + 1
                } else {
                    let aligned_end = (u64::from(rows[end - 1]) + 1)
                        .div_ceil(u64::from(row_alignment))
                        * u64::from(row_alignment);
                    let wave_end = aligned_end.min(u64::from(self.span_rows)) as u32;
                    while end < rows.len() && rows[end] < wave_end {
                        end += 1;
                    }
                    wave_end
                };
                if end - idx > max_active {
                    self.wave_offsets.clear();
                    self.packed_waves.clear();
                    anyhow::bail!(
                        "packed wave at cohort {c} row {base} active {} exceeds capacity {max_active}",
                        end - idx
                    );
                }
                let wave_rows = wave_end - base;
                let active = (end - idx) as u32;
                self.packed_waves.push((base, wave_rows, active));
                idx = end;
            }
            self.wave_offsets.push(self.packed_waves.len());
        }
        Ok(())
    }

    pub fn cohort_waves(&self, cohort: usize) -> Result<&[(u32, u32, u32)]> {
        ensure!(
            cohort
                .checked_add(1)
                .is_some_and(|next| next < self.wave_offsets.len()),
            "cohort {cohort} outside packed wave count {}",
            self.wave_offsets.len().saturating_sub(1)
        );
        Ok(&self.packed_waves[self.wave_offsets[cohort]..self.wave_offsets[cohort + 1]])
    }

    pub fn span_rows(&self) -> u32 {
        self.span_rows
    }

    pub fn wave_rows(&self) -> u32 {
        self.wave_rows
    }

    pub fn waves(&self) -> u32 {
        self.waves
    }

    pub fn streamed_bytes(&self) -> u64 {
        self.streamed_bytes
    }

    pub fn resident(&self) -> &[u32] {
        &self.resident
    }

    pub fn resident_cohorts(&self) -> impl Iterator<Item = &[u32]> {
        self.resident.chunks(self.resident_group_size as usize)
    }

    pub fn resident_cohort_count(&self) -> usize {
        self.resident
            .len()
            .div_ceil(self.resident_group_size as usize)
            .max(1)
    }

    /// Flat staged expert list in routing order; `cohorts()` chunks it by staging slot count.
    pub fn staged(&self) -> &[u32] {
        &self.staged
    }

    pub fn cohorts(&self) -> impl Iterator<Item = &[u32]> {
        self.staged.chunks(self.staging_slots as usize)
    }

    pub fn cohort_count(&self) -> u32 {
        u32::try_from(self.staged.len().div_ceil(self.staging_slots as usize))
            .expect("cohort count fits u32")
    }

    pub fn cpu(&self) -> &[u32] {
        &self.cpu
    }
}

/// Prefill staging leases: one cohort copy per round, pinned through every row wave.
/// The event bookkeeping, the slot list and the released wait list are allocated once.
pub struct StagingLeases {
    slots: u32,
    waves: u32,
    events: SlotEvents,
    ids: Vec<u32>,
    recorded: Vec<u32>,
    loaded: u32,
    waits: Vec<u64>,
}

impl StagingLeases {
    pub fn new(slots: u32) -> Result<Self> {
        ensure!(slots > 0, "zero prefill staging slots");
        Ok(Self {
            slots,
            waves: 0,
            events: SlotEvents::new(slots as usize),
            ids: Vec::with_capacity(slots as usize),
            recorded: vec![0; slots as usize],
            loaded: 0,
            waits: Vec::with_capacity(slots as usize),
        })
    }

    /// Sets the row-wave count of the next cohort; legal only with no cohort loaded.
    pub fn reset(&mut self, waves: u32) -> Result<()> {
        ensure!(waves > 0, "zero span row waves");
        ensure!(
            self.loaded == 0,
            "staging cohort {} is still loaded",
            self.loaded
        );
        self.waves = waves;
        Ok(())
    }

    /// Records the cohort copy into staging slots `0..cohort.len()` under one event.
    pub fn load(&mut self, cohort: &[u32], event: u64) -> Result<()> {
        ensure!(
            self.loaded == 0,
            "staging cohort {} is still loaded",
            self.loaded
        );
        ensure!(self.waves > 0, "staging waves are not set");
        ensure!(!cohort.is_empty(), "empty staging cohort");
        ensure!(
            cohort.len() <= self.slots as usize,
            "cohort {} exceeds {} staging slots",
            cohort.len(),
            self.slots
        );
        self.ids.clear();
        self.ids.extend(0..cohort.len() as u32);
        self.events.record_copy(&self.ids, event)?;
        self.recorded[..cohort.len()].fill(0);
        self.loaded = cohort.len() as u32;
        Ok(())
    }

    /// Records one wave's reader event on one staging slot.
    pub fn record_wave(&mut self, slot: u32, event: u64) -> Result<()> {
        ensure!(
            slot < self.loaded,
            "staging slot {slot} outside the loaded cohort {}",
            self.loaded
        );
        ensure!(
            self.recorded[slot as usize] < self.waves,
            "staging slot {slot} already recorded all {} waves",
            self.waves
        );
        self.events.record_readers(&[slot], event)?;
        self.recorded[slot as usize] += 1;
        Ok(())
    }

    /// Releases a cohort that recorded every row wave and returns the retained reader-event slice
    /// that the next copy stream waits on.
    pub fn release(&mut self) -> Result<&[u64]> {
        ensure!(self.loaded > 0, "no staging cohort to release");
        for slot in 0..self.loaded {
            ensure!(
                self.recorded[slot as usize] == self.waves,
                "staging slot {slot} recorded {} of {} waves",
                self.recorded[slot as usize],
                self.waves
            );
        }
        self.waits.clear();
        for slot in 0..self.loaded {
            if let [_, Some(reader)] = self.events.reclaim(slot)? {
                self.waits.push(reader);
            }
        }
        self.loaded = 0;
        Ok(&self.waits)
    }
}

/// One prefetch entry: layer, expert and whether a demand read asked for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrefetchEntry {
    layer: u32,
    expert: u32,
    demand: bool,
}

/// A retired prefetch; a loaded entry's ring slot is returned for the caller to release after its
/// copy event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retired {
    Queued,
    Loaded(u32),
}

/// Outcome of a prefetch request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Requested {
    Queued,
    Present,
    Deferred,
}

/// Bounded layer-ahead disk prefetch over the ring; demand entries take priority in FIFO order.
pub struct Prefetch {
    depth: u32,
    demand_queued: VecDeque<PrefetchEntry>,
    prefetch_queued: VecDeque<PrefetchEntry>,
    deferred: VecDeque<PrefetchEntry>,
    in_flight: Option<PrefetchEntry>,
    loaded: Vec<(PrefetchEntry, u32)>,
    taken: Vec<(PrefetchEntry, u32)>,
}

impl Prefetch {
    pub fn new(depth: u32, ring_slots: u32) -> Result<Self> {
        ensure!(depth > 0, "zero prefetch depth");
        ensure!(
            depth <= ring_slots,
            "prefetch depth {depth} exceeds {ring_slots} ring slots"
        );
        Ok(Self {
            depth,
            demand_queued: VecDeque::with_capacity(depth as usize),
            prefetch_queued: VecDeque::with_capacity(depth as usize),
            deferred: VecDeque::with_capacity(depth as usize),
            in_flight: None,
            loaded: Vec::with_capacity(depth as usize),
            taken: Vec::with_capacity(depth as usize),
        })
    }

    /// Queued, in-flight, loaded and taken entries: every entry holds or waits for a ring slot.
    /// Deferred demands hold no entry until they are admitted.
    pub fn entries(&self) -> u32 {
        let in_flight = usize::from(self.in_flight.is_some());
        u32::try_from(
            self.demand_queued.len()
                + self.prefetch_queued.len()
                + in_flight
                + self.loaded.len()
                + self.taken.len(),
        )
        .expect("prefetch entry count fits u32")
    }

    fn contains(&self, layer: u32, expert: u32) -> bool {
        self.demand_queued
            .iter()
            .chain(self.prefetch_queued.iter())
            .chain(self.deferred.iter())
            .chain(self.in_flight.iter())
            .chain(self.loaded.iter().map(|(entry, _)| entry))
            .chain(self.taken.iter().map(|(entry, _)| entry))
            .any(|entry| entry.layer == layer && entry.expert == expert)
    }

    /// Admits deferred demands in FIFO order whenever an entry frees.
    fn admit_deferred(&mut self) {
        while self.entries() < self.depth {
            let Some(entry) = self.deferred.pop_front() else {
                break;
            };
            if !self.contains(entry.layer, entry.expert) {
                self.demand_queued.push_back(entry);
            }
        }
    }

    /// Queues one disk read. A demand that cannot be queued is deferred and admitted first when an
    /// entry frees; a prefetch of a host-tier expert is rejected. The second value is an evicted
    /// loaded entry's ring slot for `discard`.
    pub fn request(
        &mut self,
        layer: u32,
        expert: u32,
        demand: bool,
        host: bool,
    ) -> Result<(Requested, Option<u32>)> {
        ensure!(
            !(host && !demand),
            "host-tier expert {expert} of layer {layer} is not a disk prefetch"
        );
        self.push(layer, expert, demand)
    }

    fn push(&mut self, layer: u32, expert: u32, demand: bool) -> Result<(Requested, Option<u32>)> {
        if self
            .demand_queued
            .iter()
            .chain(self.deferred.iter())
            .any(|entry| entry.layer == layer && entry.expert == expert)
        {
            return Ok((Requested::Present, None));
        }
        if let Some(index) = self
            .prefetch_queued
            .iter()
            .position(|entry| entry.layer == layer && entry.expert == expert)
        {
            if demand && let Some(mut entry) = self.prefetch_queued.remove(index) {
                entry.demand = true;
                self.demand_queued.push_back(entry);
            }
            return Ok((Requested::Present, None));
        }
        if let Some(entry) = &mut self.in_flight
            && entry.layer == layer
            && entry.expert == expert
        {
            entry.demand |= demand;
            return Ok((Requested::Present, None));
        }
        if let Some((entry, _)) = self
            .loaded
            .iter_mut()
            .chain(self.taken.iter_mut())
            .find(|(entry, _)| entry.layer == layer && entry.expert == expert)
        {
            entry.demand |= demand;
            return Ok((Requested::Present, None));
        }
        let mut evicted_slot = None;
        if self.entries() >= self.depth {
            ensure!(demand, "prefetch queue full at depth {}", self.depth);
            if self.prefetch_queued.pop_back().is_none() {
                if let Some(index) = self.loaded.iter().position(|(entry, _)| !entry.demand) {
                    evicted_slot = Some(self.loaded.remove(index).1);
                } else {
                    ensure!(
                        self.deferred.len() < self.depth as usize,
                        "pending demand list full at depth {}",
                        self.depth
                    );
                    self.deferred.push_back(PrefetchEntry {
                        layer,
                        expert,
                        demand,
                    });
                    return Ok((Requested::Deferred, None));
                }
            }
        }
        let entry = PrefetchEntry {
            layer,
            expert,
            demand,
        };
        if demand {
            self.demand_queued.push_back(entry);
        } else {
            self.prefetch_queued.push_back(entry);
        }
        Ok((Requested::Queued, evicted_slot))
    }

    /// Starts the oldest request (demands before prefetches) when a ring slot is free; it stays
    /// in flight until `complete` and is never evicted.
    pub fn begin_read(&mut self) -> Option<(u32, u32)> {
        self.admit_deferred();
        if self.in_flight.is_some() {
            return None;
        }
        let in_use = self.loaded.len() + self.taken.len();
        if in_use >= self.depth as usize {
            return None;
        }
        let entry = self
            .demand_queued
            .pop_front()
            .or_else(|| self.prefetch_queued.pop_front())?;
        self.in_flight = Some(entry);
        Some((entry.layer, entry.expert))
    }

    /// Records the ring slot of the read in flight.
    pub fn complete(&mut self, layer: u32, expert: u32, slot: u32) -> Result<()> {
        let entry = self.in_flight.context("no prefetch read in flight")?;
        ensure!(
            (entry.layer, entry.expert) == (layer, expert),
            "completed request ({layer}, {expert}) is not the read in flight"
        );
        let slot_in_use = self.loaded.iter().any(|&(_, s)| s == slot)
            || self.taken.iter().any(|&(_, s)| s == slot);
        ensure!(!slot_in_use, "prefetch ring slot {slot} is already in use");
        self.in_flight = None;
        self.loaded.push((entry, slot));
        Ok(())
    }

    /// Retires a non-demand queued or loaded request; a loaded entry's ring slot is returned so
    /// the caller can release it after its copy event. Cancelling a demand names it.
    pub fn cancel(&mut self, layer: u32, expert: u32) -> Result<Retired> {
        if self
            .demand_queued
            .iter()
            .chain(self.deferred.iter())
            .any(|entry| entry.layer == layer && entry.expert == expert)
        {
            anyhow::bail!("demand {expert} of layer {layer} cannot be cancelled");
        }
        if let Some(index) = self
            .prefetch_queued
            .iter()
            .position(|entry| entry.layer == layer && entry.expert == expert)
        {
            self.prefetch_queued.remove(index);
            self.admit_deferred();
            return Ok(Retired::Queued);
        }
        let index = self
            .loaded
            .iter()
            .position(|(entry, _)| entry.layer == layer && entry.expert == expert)
            .with_context(|| format!("no queued or loaded prefetch for ({layer}, {expert})"))?;
        ensure!(
            !self.loaded[index].0.demand,
            "demand {expert} of layer {layer} cannot be cancelled"
        );
        let retired = Retired::Loaded(self.loaded.remove(index).1);
        self.admit_deferred();
        Ok(retired)
    }

    /// Takes a loaded request's ring slot; the slot keeps counting toward the depth until
    /// `release`.
    pub fn take(&mut self, layer: u32, expert: u32) -> Option<u32> {
        let index = self
            .loaded
            .iter()
            .position(|(entry, _)| entry.layer == layer && entry.expert == expert)?;
        let (entry, slot) = self.loaded.remove(index);
        self.taken.push((entry, slot));
        Some(slot)
    }

    /// Frees a taken ring slot after the consumer released it and admits deferred demands.
    pub fn release(&mut self, slot: u32) -> bool {
        let released = self
            .taken
            .iter()
            .position(|(_, taken)| *taken == slot)
            .map(|index| self.taken.remove(index))
            .is_some();
        if released {
            self.admit_deferred();
        }
        released
    }
}

#[cfg(test)]
mod tests;
