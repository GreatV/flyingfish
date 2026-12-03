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

    #[cfg(test)]
    pub(crate) fn taken_slot(&self, layer: u32, expert: u32) -> Option<u32> {
        self.taken.iter().find_map(|(entry, slot)| {
            (entry.layer == layer && entry.expert == expert).then_some(*slot)
        })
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
mod tests {
    use super::*;
    use crate::experts::plan::{ServiceCell, ServiceTable};

    fn geometry() -> ExpertGeometry {
        ExpertGeometry {
            first_layer: 0,
            layers: 1,
            experts: 8,
            hidden: 8,
            intermediate: 4,
            top_k: 2,
        }
    }

    fn table() -> ServiceTable {
        let mut cells = Vec::new();
        for workers in [1u32, 2] {
            for rows in [1u32, 2, 4, 8] {
                for experts in [1u32, 2] {
                    cells.push(ServiceCell {
                        workers,
                        rows,
                        experts,
                        seconds: f64::from(rows) * 0.01 * f64::from(experts) / f64::from(workers),
                    });
                }
            }
        }
        ServiceTable::new("test", cells).unwrap()
    }

    #[test]
    fn classes_follow_the_measured_copy_and_cpu_times() {
        let geometry = geometry();
        let counts = [4u32, 1, 1, 0, 2, 1, 0, 0];
        let resident = [true, false, false, false, false, false, false, false];
        let mut rates = SpanRates {
            cpu_row_limit: u32::MAX,
            service: &table(),
            h2d_bytes_per_second: 1e9,
        };
        // 192 B at 1 GB/s is 0.192 us, below every measured CPU cell here.
        let mut plan = planner(&geometry, 2, &rates).unwrap();
        plan.update(&counts, &resident, 4, 2, &rates).unwrap();
        assert_eq!(plan.resident(), &[0]);
        assert_eq!(plan.staged(), &[1, 2, 4, 5]);
        assert_eq!(
            plan.cohorts().collect::<Vec<_>>(),
            vec![&[1, 2][..], &[4, 5][..]]
        );
        assert_eq!(plan.cohort_count(), 2);
        assert!(plan.cpu().is_empty());
        assert_eq!(plan.streamed_bytes(), 4 * 192);
        assert_eq!(plan.waves(), 2);
        // 192 B at 100 B/s is 1.92 s, above every measured CPU cell here.
        rates.h2d_bytes_per_second = 100.0;
        let mut plan = planner(&geometry, 2, &rates).unwrap();
        plan.update(&counts, &resident, 4, 2, &rates).unwrap();
        assert!(plan.staged().is_empty());
        assert_eq!(plan.cohort_count(), 0);
        assert_eq!(plan.cpu(), &[1, 2, 4, 5]);
        assert_eq!(plan.streamed_bytes(), 0);
    }

    #[test]
    fn expert_rows_interpolate_between_measured_cells() {
        let table = table();
        assert_eq!(table.rows_time(2, 1, 1).unwrap(), 0.02);
        assert_eq!(table.rows_time(3, 1, 1).unwrap(), 0.03);
        assert_eq!(table.rows_time(6, 1, 1).unwrap(), 0.06);
        let error = table.rows_time(16, 1, 1).unwrap_err().to_string();
        assert!(
            error.contains("outside the measured rows extent"),
            "{error}"
        );
        assert!(table.rows_time(0, 1, 1).is_err());
        assert!(table.rows_time(10, 3, 1).is_err());
    }

    #[test]
    fn rows_above_the_measured_window_need_the_gpu_class_to_win_at_the_maximum() {
        let geometry = geometry();
        let counts = [0u32, 16, 0, 0, 0, 0, 0, 0];
        let resident = [false; 8];
        let fast = SpanRates {
            cpu_row_limit: u32::MAX,
            service: &table(),
            h2d_bytes_per_second: 1e9,
        };
        let mut plan = planner(&geometry, 2, &fast).unwrap();
        plan.update(&counts, &resident, 16, 2, &fast).unwrap();
        assert_eq!(plan.staged(), &[1]);
        assert_eq!(plan.cohorts().collect::<Vec<_>>(), vec![&[1][..]]);
        assert!(plan.cpu().is_empty());
        let slow = SpanRates {
            cpu_row_limit: u32::MAX,
            service: &table(),
            h2d_bytes_per_second: 100.0,
        };
        let error = plan
            .update(&counts, &resident, 16, 2, &slow)
            .unwrap_err()
            .to_string();
        assert!(error.contains("exceed the measured rows extent"), "{error}");
    }

    #[test]
    fn plans_validate_their_extents() {
        let geometry = geometry();
        let counts = [0u32; 8];
        let resident = [false; 8];
        let rates = SpanRates {
            cpu_row_limit: u32::MAX,
            service: &table(),
            h2d_bytes_per_second: 1e9,
        };
        let mut plan = planner(&geometry, 2, &rates).unwrap();
        assert!(plan.update(&counts[..7], &resident, 4, 2, &rates).is_err());
        assert!(plan.update(&counts, &resident[..7], 4, 2, &rates).is_err());
        assert!(plan.update(&counts, &resident, 4, 8, &rates).is_err());
        plan.update(&counts, &resident, 4, 2, &rates).unwrap();
        assert!(plan.resident().is_empty() && plan.staged().is_empty() && plan.cpu().is_empty());
        assert_eq!(plan.waves(), 2);
    }

    #[test]
    fn staging_leases_pin_a_cohort_through_every_wave() -> Result<()> {
        let mut leases = StagingLeases::new(3)?;
        leases.reset(2)?;
        let error = leases.record_wave(0, 10).unwrap_err().to_string();
        assert!(error.contains("outside the loaded cohort"), "{error}");
        leases.load(&[7, 8, 9], 1)?;
        let error = leases.load(&[4], 2).unwrap_err().to_string();
        assert!(error.contains("is still loaded"), "{error}");
        for slot in 0..3u32 {
            leases.record_wave(slot, 10 + u64::from(slot))?;
        }
        let error = leases.release().unwrap_err().to_string();
        assert!(error.contains("recorded 1 of 2 waves"), "{error}");
        for slot in 0..3u32 {
            leases.record_wave(slot, 20 + u64::from(slot))?;
        }
        let waits = leases.release()?;
        assert_eq!(waits, &[20, 21, 22], "the last reader event per slot wins");
        leases.load(&[1, 2], 30)?;
        let error = leases.record_wave(2, 31).unwrap_err().to_string();
        assert!(error.contains("outside the loaded cohort 2"), "{error}");
        Ok(())
    }

    #[test]
    fn staging_leases_validate_cohorts_events_and_waves() {
        assert!(StagingLeases::new(0).is_err());
        let mut leases = StagingLeases::new(2).unwrap();
        assert!(leases.reset(0).is_err());
        assert!(leases.load(&[1], 1).is_err(), "waves are not set");
        leases.reset(1).unwrap();
        assert!(leases.load(&[1, 2, 3], 1).is_err());
        assert!(leases.load(&[], 1).is_err());
        leases.load(&[1], 4).unwrap();
        leases.record_wave(0, 6).unwrap();
        assert!(leases.record_wave(1, 7).is_err());
        let waits = leases.release().unwrap();
        assert_eq!(waits, &[6]);
        assert!(leases.release().is_err());
    }

    #[test]
    fn prefetch_defers_a_demand_and_admits_it_first() -> Result<()> {
        assert!(Prefetch::new(0, 2).is_err());
        assert!(Prefetch::new(3, 2).is_err());
        let mut prefetch = Prefetch::new(1, 2)?;
        assert_eq!(prefetch.request(0, 1, true, false)?.0, Requested::Queued);
        assert_eq!(
            prefetch.request(0, 2, true, false)?,
            (Requested::Deferred, None),
            "a demand that cannot be queued is held"
        );
        assert_eq!(prefetch.request(0, 1, true, false)?.0, Requested::Present);
        assert_eq!(prefetch.entries(), 1);
        assert_eq!(prefetch.begin_read(), Some((0, 1)));
        prefetch.complete(0, 1, 5)?;
        assert_eq!(prefetch.take(0, 1), Some(5));
        assert!(prefetch.release(5));
        assert_eq!(
            prefetch.begin_read(),
            Some((0, 2)),
            "the deferred demand is issued once D1 completes"
        );
        prefetch.complete(0, 2, 5)?;
        let error = prefetch.request(0, 3, false, true).unwrap_err().to_string();
        assert!(error.contains("not a disk prefetch"), "{error}");
        Ok(())
    }

    #[test]
    fn prefetch_read_waits_for_a_free_ring_slot() -> Result<()> {
        let mut prefetch = Prefetch::new(2, 2)?;
        prefetch.request(0, 0, false, false)?;
        prefetch.request(0, 1, false, false)?;
        assert_eq!(prefetch.begin_read(), Some((0, 0)));
        prefetch.complete(0, 0, 5)?;
        assert_eq!(prefetch.begin_read(), Some((0, 1)));
        prefetch.complete(0, 1, 7)?;
        assert_eq!(prefetch.take(0, 0), Some(5));
        assert_eq!(prefetch.take(0, 1), Some(7));
        assert_eq!(
            prefetch.request(0, 2, true, false)?,
            (Requested::Deferred, None),
            "the demand waits while both ring slots are taken"
        );
        assert_eq!(prefetch.begin_read(), None, "no ring slot is free");
        assert!(prefetch.release(5));
        assert_eq!(prefetch.begin_read(), Some((0, 2)));
        prefetch.complete(0, 2, 5)?;
        Ok(())
    }

    #[test]
    fn prefetch_cancel_retires_only_non_demand_entries() -> Result<()> {
        let mut prefetch = Prefetch::new(1, 2)?;
        prefetch.request(0, 0, false, false)?;
        assert_eq!(prefetch.begin_read(), Some((0, 0)));
        prefetch.complete(0, 0, 5)?;
        assert_eq!(prefetch.entries(), 1);
        assert_eq!(prefetch.cancel(0, 0)?, Retired::Loaded(5));
        assert_eq!(prefetch.entries(), 0);
        assert!(prefetch.cancel(0, 0).is_err());
        prefetch.request(0, 1, false, false)?;
        assert_eq!(prefetch.cancel(0, 1)?, Retired::Queued);
        assert_eq!(prefetch.entries(), 0);
        prefetch.request(0, 2, true, false)?;
        let error = prefetch.cancel(0, 2).unwrap_err().to_string();
        assert!(
            error.contains("demand 2 of layer 0 cannot be cancelled"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn prefetch_taken_slots_count_toward_the_depth() -> Result<()> {
        let mut prefetch = Prefetch::new(1, 2)?;
        prefetch.request(0, 0, false, false)?;
        assert_eq!(prefetch.begin_read(), Some((0, 0)));
        prefetch.complete(0, 0, 5)?;
        assert_eq!(prefetch.take(0, 0), Some(5));
        assert_eq!(prefetch.take(0, 0), None);
        assert_eq!(prefetch.taken_slot(0, 0), Some(5));
        assert_eq!(prefetch.taken_slot(0, 1), None);
        assert_eq!(prefetch.entries(), 1);
        let error = prefetch
            .request(0, 1, false, false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("prefetch queue full at depth 1"), "{error}");
        assert!(prefetch.release(5));
        assert!(!prefetch.release(5));
        assert_eq!(prefetch.taken_slot(0, 0), None);
        assert_eq!(
            prefetch.request(0, 0, true, false)?,
            (Requested::Queued, None)
        );
        assert_eq!(prefetch.begin_read(), Some((0, 0)));
        prefetch.complete(0, 0, 7)?;
        assert_eq!(prefetch.take(0, 0), Some(7));
        assert_eq!(prefetch.taken_slot(0, 0), Some(7));
        assert!(prefetch.release(7));
        prefetch.request(0, 1, false, false)?;
        assert_eq!(prefetch.entries(), 1);
        Ok(())
    }

    fn planner(
        geometry: &ExpertGeometry,
        staging_slots: u32,
        rates: &SpanRates<'_>,
    ) -> Result<SpanPlan> {
        let slot_bytes = crate::experts::catalogue::ExpertLayout::new(
            crate::model_spec::ExpertFormat::Bf16,
            geometry,
        )?
        .slot_bytes();
        SpanPlan::new(
            geometry,
            slot_bytes,
            staging_slots,
            rates.service.worker_count()?,
        )
    }

    #[test]
    fn failed_update_leaves_the_previous_plan_intact() -> Result<()> {
        let geometry = geometry();
        let fast = SpanRates {
            cpu_row_limit: u32::MAX,
            service: &table(),
            h2d_bytes_per_second: 1e9,
        };
        let slow = SpanRates {
            cpu_row_limit: u32::MAX,
            service: &table(),
            h2d_bytes_per_second: 100.0,
        };
        let counts = [4u32, 1, 1, 0, 2, 1, 0, 0];
        let resident = [true, false, false, false, false, false, false, false];
        let mut plan = planner(&geometry, 2, &fast)?;
        plan.update(&counts, &resident, 4, 2, &fast)?;
        let snapshot = plan.clone();
        let mut wide = counts;
        wide[1] = 16;
        let error = plan
            .update(&wide, &resident, 4, 2, &slow)
            .unwrap_err()
            .to_string();
        assert!(error.contains("exceed the measured rows extent"), "{error}");
        assert_eq!(
            plan, snapshot,
            "a failed update must leave the previous plan intact"
        );
        Ok(())
    }

    #[test]
    fn span_plan_update_reuses_its_buffers() -> Result<()> {
        let geometry = geometry();
        let rates = SpanRates {
            cpu_row_limit: u32::MAX,
            service: &table(),
            h2d_bytes_per_second: 1e9,
        };
        let counts_a = [4u32, 1, 1, 0, 2, 1, 0, 0];
        let resident_a = [true, false, false, false, false, false, false, false];
        let counts_b = [0u32, 1, 0, 0, 0, 0, 0, 0];
        let resident_b = [false; 8];
        let mut plan = planner(&geometry, 2, &rates)?;
        plan.update(&counts_a, &resident_a, 4, 2, &rates)?;
        let (resident, staged, cpu) = (
            plan.resident().as_ptr(),
            plan.staged().as_ptr(),
            plan.cpu().as_ptr(),
        );
        assert_eq!(plan.resident(), &[0]);
        assert_eq!(plan.staged(), &[1, 2, 4, 5]);
        plan.update(&counts_b, &resident_b, 4, 2, &rates)?;
        assert_eq!(plan.staged(), &[1]);
        plan.update(&counts_a, &resident_a, 4, 2, &rates)?;
        assert_eq!(plan.resident().as_ptr(), resident);
        assert_eq!(plan.staged().as_ptr(), staged);
        assert_eq!(plan.cpu().as_ptr(), cpu);
        Ok(())
    }

    #[test]
    fn staging_leases_release_reuses_its_wait_slice() -> Result<()> {
        let mut leases = StagingLeases::new(2)?;
        leases.reset(1)?;
        leases.load(&[1, 2], 1)?;
        leases.record_wave(0, 2)?;
        leases.record_wave(1, 3)?;
        let first = leases.release()?.as_ptr();
        leases.reset(1)?;
        leases.load(&[3, 4], 4)?;
        leases.record_wave(0, 5)?;
        leases.record_wave(1, 6)?;
        let waits = leases.release()?;
        assert_eq!(waits, &[5, 6]);
        assert_eq!(waits.as_ptr(), first);
        Ok(())
    }

    #[test]
    fn resident_groups_preserve_packed_assignments() -> Result<()> {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 1,
            experts: 256,
            hidden: 2048,
            intermediate: 512,
            top_k: 8,
        };
        let service = ServiceTable::new(
            "resident_groups",
            [1, 16, 256, 1024]
                .into_iter()
                .map(|rows| ServiceCell {
                    workers: 1,
                    rows,
                    experts: 1,
                    seconds: f64::from(rows) * 1e-9,
                })
                .collect(),
        )?;
        let rates = SpanRates {
            service: &service,
            h2d_bytes_per_second: 1e9,
            cpu_row_limit: 16,
        };
        let mut counts = vec![0u32; 256];
        let ids: Vec<i32> = (0..769 * 8)
            .map(|choice| {
                let row = choice / 8;
                let expert = if choice % 8 == 7 && row < 48 {
                    if row < 15 {
                        200
                    } else if row < 31 {
                        201
                    } else {
                        202
                    }
                } else {
                    (row * 17 + choice % 8 * 29) % 192
                };
                counts[expert] += 1;
                expert as i32
            })
            .collect();
        assert_eq!(&counts[200..203], &[15, 16, 17]);
        for resident_count in [0usize, 31, 32, 33, 65, 192, 256] {
            let resident: Vec<bool> = (0..256).map(|e| e < resident_count).collect();
            let mut plan = planner(&geometry, 2, &rates)?.with_resident_group_size(32)?;
            let allocation = plan.cohort_offsets.as_ptr();
            plan.update(&counts, &resident, 769, 256, &rates)?;
            plan.pack_waves(&counts, &ids)?;
            assert_eq!(plan.cohort_offsets.as_ptr(), allocation);
            assert_eq!(
                plan.resident_cohort_count(),
                plan.resident().len().div_ceil(32).max(1)
            );
            let mut covered = vec![0u8; ids.len()];
            for (cohort, experts) in plan.resident_cohorts().enumerate().chain(
                plan.cohorts()
                    .enumerate()
                    .map(|(c, experts)| (c + plan.resident_cohort_count(), experts)),
            ) {
                for &(base, rows, active) in plan.cohort_waves(cohort)? {
                    assert!(active > 0 && active <= 256 * 8);
                    let mut actual = 0;
                    for choice in base as usize * 8..(base + rows) as usize * 8 {
                        if experts.contains(&(ids[choice] as u32)) {
                            covered[choice] += 1;
                            actual += 1;
                        }
                    }
                    assert_eq!(active, actual);
                }
            }
            for (choice, &expert) in ids.iter().enumerate() {
                assert_eq!(
                    covered[choice],
                    u8::from(!plan.cpu().contains(&(expert as u32)))
                );
            }
        }
        Ok(())
    }

    #[test]
    fn packed_waves_cover_cohort_assignments_within_active_capacity() -> Result<()> {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 1,
            experts: 256,
            hidden: 2048,
            intermediate: 512,
            top_k: 8,
        };
        let mut cells = Vec::new();
        for workers in [1u32, 2] {
            for rows in [1u32, 16, 256, 1024] {
                for experts in [1u32, 2] {
                    cells.push(ServiceCell {
                        workers,
                        rows,
                        experts,
                        seconds: f64::from(rows) * 0.01 * f64::from(experts) / f64::from(workers),
                    });
                }
            }
        }
        let service = ServiceTable::new("test_minicpm", cells)?;
        let rates = SpanRates {
            cpu_row_limit: 16,
            service: &service,
            h2d_bytes_per_second: 1e10,
        };
        let span_rows = 1024u32;
        let wave_rows = 256u32;
        let top_k = geometry.top_k as usize;
        let mut ids = Vec::with_capacity(span_rows as usize * top_k);
        let mut counts = vec![0u32; geometry.experts as usize];
        for r in 0..span_rows as usize {
            for c in 0..top_k {
                let expert = if c < 3 {
                    // 3 choices per row in 0..16 (resident): 3072 total assignments (> 2048).
                    ((r * 3 + c) % 16) as u32
                } else if c < 7 {
                    // 4 choices per row in 16..32 (staged, > 16 rows each).
                    16 + ((r * 5 + c * 3) % 16) as u32
                } else if r < 64 {
                    // 1 choice per row in 32..40 on first 64 rows (8 rows each <= 16 -> CPU).
                    32 + (r % 8) as u32
                } else {
                    16 + ((r * 7 + 13) % 16) as u32
                };
                ids.push(expert as i32);
                counts[expert as usize] += 1;
            }
        }
        let mut resident = vec![false; geometry.experts as usize];
        for flag in &mut resident[..16] {
            *flag = true;
        }
        let mut plan = planner(&geometry, 2, &rates)?;
        plan.update(&counts, &resident, span_rows, wave_rows, &rates)?;
        plan.pack_waves(&counts, &ids)?;

        // Resident cohort (3072 assignments, 3 per row) splits on a row boundary into 2046 + 1026.
        let res_waves = plan.cohort_waves(0)?;
        assert_eq!(res_waves, &[(0, 682, 2046), (682, 342, 1026)]);

        let total_cohorts = 1 + plan.cohort_count() as usize;
        for cohort in 0..total_cohorts {
            let experts: Vec<u32> = if cohort == 0 {
                plan.resident().to_vec()
            } else {
                plan.cohorts().nth(cohort - 1).unwrap().to_vec()
            };
            let waves = plan.cohort_waves(cohort)?;
            assert!(!waves.is_empty(), "non-empty cohort {cohort} has no waves");
            let mut prev_end = 0u32;
            for (w_idx, &(base, rows, active)) in waves.iter().enumerate() {
                assert!(rows > 0, "cohort {cohort} wave {w_idx} has zero rows");
                assert!(
                    active > 0 && active <= wave_rows * geometry.top_k,
                    "cohort {cohort} wave {w_idx} active={active} outside 1..=2048"
                );
                if w_idx > 0 {
                    assert!(
                        base >= prev_end,
                        "cohort {cohort} wave {w_idx} overlaps previous wave"
                    );
                }
                prev_end = base + rows;
                assert!(prev_end <= span_rows);
            }
            for r in 0..span_rows {
                let row_ids = &ids[r as usize * top_k..(r as usize + 1) * top_k];
                let row_active = row_ids
                    .iter()
                    .filter(|&&e| experts.contains(&(e as u32)))
                    .count();
                let covering: Vec<_> = waves
                    .iter()
                    .enumerate()
                    .filter(|(_, (base, rows, _))| r >= *base && r < *base + *rows)
                    .collect();
                if row_active > 0 {
                    assert_eq!(
                        covering.len(),
                        1,
                        "cohort {cohort} row {r} with {row_active} assignments covered {} times",
                        covering.len()
                    );
                } else {
                    assert!(covering.len() <= 1);
                }
            }
            for &(base, rows, active) in waves {
                let start = base as usize * top_k;
                let end = (base + rows) as usize * top_k;
                let actual = ids[start..end]
                    .iter()
                    .filter(|&&e| experts.contains(&(e as u32)))
                    .count() as u32;
                assert_eq!(actual, active, "cohort {cohort} wave ({base}, {rows})");
            }
        }

        let flint_geometry = ExpertGeometry {
            first_layer: 2,
            layers: 47,
            experts: 7,
            hidden: 2048,
            intermediate: 512,
            top_k: 6,
        };
        let mut flint_ids = Vec::with_capacity(8 * 6);
        let mut flint_counts = vec![0u32; flint_geometry.experts as usize];
        for row in 0..8u32 {
            for _ in 0..flint_geometry.top_k {
                let expert = u32::from(row > 0);
                flint_ids.push(expert as i32);
                flint_counts[expert as usize] += 1;
            }
        }
        let mut flint_resident = vec![false; flint_geometry.experts as usize];
        flint_resident[1] = true;
        let mut flint_plan = planner(&flint_geometry, 2, &rates)?;
        flint_plan.update(&flint_counts, &flint_resident, 8, 4, &rates)?;
        flint_plan.pack_waves(&flint_counts, &flint_ids)?;
        let flint_waves = flint_plan.cohort_waves(0)?;
        assert_eq!(flint_waves, &[(0, 4, 18), (4, 4, 24)]);
        assert!(
            flint_waves
                .iter()
                .all(|&(base, _, _)| (base * flint_geometry.top_k * 2).is_multiple_of(16)),
            "top-k-6 wave bases must keep BF16 choice rows 16-byte aligned"
        );

        let flint_decode_ids = vec![0i32; flint_geometry.top_k as usize];
        flint_counts[0] = flint_geometry.top_k;
        flint_counts[1] = 0;
        flint_resident[0] = true;
        flint_resident[1] = false;
        flint_plan.update(&flint_counts, &flint_resident, 1, 1, &rates)?;
        flint_plan.pack_waves(&flint_counts, &flint_decode_ids)?;
        assert_eq!(flint_plan.cohort_waves(0)?, &[(0, 1, 6)]);

        for (top_k, span_rows, wave_rows, expected) in [
            (6u32, 1u32, 1u32, vec![(0u32, 1u32, 6u32)]),
            (6, 2, 2, vec![(0, 2, 12)]),
            (6, 3, 3, vec![(0, 3, 18)]),
            (6, 5, 4, vec![(0, 4, 24), (4, 1, 6)]),
            (8, 2, 2, vec![(0, 2, 16)]),
        ] {
            let geometry = ExpertGeometry {
                first_layer: 0,
                layers: 1,
                experts: 8,
                hidden: 8,
                intermediate: 4,
                top_k,
            };
            let counts = [span_rows * top_k, 0, 0, 0, 0, 0, 0, 0];
            let resident = [true, false, false, false, false, false, false, false];
            let ids = vec![0i32; span_rows as usize * top_k as usize];
            let mut plan = planner(&geometry, 2, &rates)?;
            plan.update(&counts, &resident, span_rows, wave_rows, &rates)?;
            plan.pack_waves(&counts, &ids)?;
            assert_eq!(plan.cohort_waves(0)?, &expected[..]);
            assert!(
                expected
                    .iter()
                    .all(|&(base, _, _)| (base * top_k * 2).is_multiple_of(16)),
                "top-k-{top_k} wave bases must keep choice rows aligned"
            );
        }

        let span_16k = 16_320u32;
        let mut ids_16k = Vec::with_capacity(span_16k as usize * top_k);
        let mut counts_16k = vec![0u32; geometry.experts as usize];
        for r in 0..span_16k as usize {
            for c in 0..top_k {
                let expert = ((r * 13 + c * 31) % geometry.experts as usize) as u32;
                ids_16k.push(expert as i32);
                counts_16k[expert as usize] += 1;
            }
        }
        let mut resident_16k = vec![false; geometry.experts as usize];
        for flag in &mut resident_16k[..118] {
            *flag = true;
        }
        plan.update(&counts_16k, &resident_16k, span_16k, wave_rows, &rates)?;
        let t0 = std::time::Instant::now();
        for _ in 0..40 {
            plan.pack_waves(&counts_16k, &ids_16k)?;
        }
        let elapsed = t0.elapsed();
        assert!(!plan.cohort_waves(0)?.is_empty());
        eprintln!(
            "pack_waves_16k span_rows={span_16k} layers=40 total_us={} per_layer_us={:.2}",
            elapsed.as_micros(),
            elapsed.as_secs_f64() * 1e6 / 40.0
        );
        Ok(())
    }

    #[test]
    fn failed_update_with_earlier_class_change_preserves_plan() -> Result<()> {
        let geometry = geometry();
        let fast = SpanRates {
            cpu_row_limit: u32::MAX,
            service: &table(),
            h2d_bytes_per_second: 1e9,
        };
        let slow = SpanRates {
            cpu_row_limit: u32::MAX,
            service: &table(),
            h2d_bytes_per_second: 100.0,
        };
        let counts = [4u32, 1, 1, 0, 2, 1, 0, 0];
        let resident = [true, false, false, false, false, false, false, false];
        let mut plan = planner(&geometry, 2, &fast)?;
        plan.update(&counts, &resident, 4, 2, &fast)?;
        let snapshot = plan.clone();
        let mut wide = counts;
        wide[1] = 16;
        let flipped_resident = [false; 8];
        assert!(plan.update(&wide, &flipped_resident, 4, 2, &slow).is_err());
        assert_eq!(plan, snapshot);
        Ok(())
    }

    #[test]
    fn pack_waves_rejects_wave_rows_below_row_alignment_for_multi_wave_span() -> Result<()> {
        let mut zero_top_k = geometry();
        zero_top_k.top_k = 0;
        assert!(SpanPlan::new(&zero_top_k, 192, 2, 1).is_err());

        let flint = ExpertGeometry {
            first_layer: 0,
            layers: 1,
            experts: 8,
            hidden: 8,
            intermediate: 4,
            top_k: 6,
        };
        let rates = SpanRates {
            cpu_row_limit: u32::MAX,
            service: &table(),
            h2d_bytes_per_second: 1e9,
        };
        let counts = [48u32, 0, 0, 0, 0, 0, 0, 0];
        let resident = [true, false, false, false, false, false, false, false];
        let ids = vec![0i32; 8 * 6];
        let mut plan = planner(&flint, 2, &rates)?;
        plan.update(&counts, &resident, 8, 2, &rates)?;
        let error = plan.pack_waves(&counts, &ids).unwrap_err().to_string();
        assert!(error.contains("below row alignment"), "{error}");
        Ok(())
    }

    #[test]
    fn staging_leases_rejects_excess_record_wave() -> Result<()> {
        let mut leases = StagingLeases::new(2)?;
        leases.reset(1)?;
        leases.load(&[0], 1)?;
        leases.record_wave(0, 10)?;
        assert!(leases.record_wave(0, 11).is_err());
        assert_eq!(leases.release()?, &[10]);
        Ok(())
    }

    #[test]
    fn prefetch_preserves_demand_fifo_promotes_present_and_rejects_duplicate_slot() -> Result<()> {
        let mut fifo = Prefetch::new(3, 3)?;
        assert_eq!(fifo.request(0, 1, true, false)?.0, Requested::Queued);
        assert_eq!(fifo.request(0, 2, true, false)?.0, Requested::Queued);
        assert_eq!(fifo.begin_read(), Some((0, 1)));
        fifo.complete(0, 1, 10)?;
        assert_eq!(fifo.begin_read(), Some((0, 2)));
        assert!(fifo.complete(0, 2, 10).is_err());
        fifo.complete(0, 2, 11)?;

        let mut promo = Prefetch::new(2, 2)?;
        assert_eq!(promo.request(0, 10, false, false)?.0, Requested::Queued);
        assert_eq!(promo.request(0, 11, false, false)?.0, Requested::Queued);
        assert_eq!(promo.request(0, 11, true, false)?.0, Requested::Present);
        assert!(promo.cancel(0, 11).is_err());
        assert_eq!(promo.begin_read(), Some((0, 11)));
        promo.complete(0, 11, 20)?;
        assert_eq!(promo.begin_read(), Some((0, 10)));
        promo.complete(0, 10, 21)?;
        assert_eq!(promo.request(0, 10, true, false)?.0, Requested::Present);
        assert!(promo.cancel(0, 10).is_err());
        assert_eq!(
            promo.request(0, 12, true, false)?,
            (Requested::Deferred, None)
        );
        Ok(())
    }
}
