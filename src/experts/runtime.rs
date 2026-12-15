//! Decode residency runtime: host-tier load, request-boundary moves, dispatch, admission and
//! device-side slot events.
use crate::backend::cpu::expert_ffn::Assignment;
use crate::experts::arena::{HostBlocks, SlotEvents, SlotLayout};
use crate::experts::catalogue::{ExpertCatalogue, ExpertGeometry};
use crate::experts::disk::DiskReader;
use crate::experts::plan::{
    Admission, Borrow, COHORT_F_DECAY, Capacity, F_DECAY, THETA_MIN, Tier, TierLedger,
    initial_residency, seed_scores,
};
use anyhow::{Context, Result, ensure};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

/// Block id of a host expert without a host block.
pub(crate) const NO_BLOCK: u32 = u32::MAX;

/// Setup sources of the host-tier load.
pub struct LoadInputs<'a> {
    pub geometry: ExpertGeometry,
    pub capacity: Capacity,
    pub admission: Admission,
    pub max_rows: u32,
    /// Initial GPU set from the planner's static prefill residency.
    pub initial: &'a [Vec<u32>],
    /// Host block arena; required exactly when the plan allocates host blocks.
    pub host: Option<&'a Arc<HostBlocks>>,
    pub catalogue: &'a ExpertCatalogue,
    pub reader: &'a DiskReader,
}

/// Host-tier load cost at setup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoadReport {
    pub host_bytes: u64,
    pub seconds: f64,
}

/// One routed (row, choice, expert, weight) entry of a layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    pub row: u32,
    pub choice: u32,
    pub expert: u32,
    pub weight: f32,
}

/// Per-layer dispatch: resident hits with their generation snapshots, host and disk misses.
/// Buffers are allocated once in `Residency::load` and refilled in place.
#[derive(Clone, Debug, PartialEq)]
pub struct Dispatch {
    /// 1 for a GPU-resident hit, 0 for a miss; index = route order.
    pub active: Vec<u32>,
    /// Published generation per route; meaningful only for hits.
    pub generation: Vec<u64>,
    /// Host misses; `row` indexes `miss_rows`, `expert` indexes `host_experts`.
    pub host: Vec<Assignment>,
    /// Distinct host experts in compacted order.
    pub host_experts: Vec<u32>,
    /// Disk misses; `row` indexes `miss_rows`, `expert` is the logical expert id.
    pub disk: Vec<Route>,
    /// Distinct rows with any miss, ascending.
    pub miss_rows: Vec<u32>,
}

/// Where a prompt-boundary move reads its candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveSource {
    Host(u32),
    Disk,
}

/// One expert installation of a request boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptMove {
    pub layer: u32,
    pub expert: u32,
    /// Resident expert whose slot the candidate takes; `None` installs into an empty slot.
    pub victim: Option<u32>,
    pub source: MoveSource,
    /// D2H destination of the victim, written before the candidate copy; `None` drops it to disk.
    pub dest_block: Option<u32>,
    /// Event the D2H into `dest_block` waits on; `None` for a chained destination.
    pub dest_wait: Option<u64>,
    /// Slot of the preceding host swap whose H2D event a chained destination waits on.
    pub chain_slot: Option<u32>,
    /// Physical slot the candidate takes (SlotLayout id).
    pub slot: u32,
    pub generation: u64,
}

/// One admission published for the next token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Published {
    pub layer: u32,
    pub expert: u32,
    pub victim: u32,
    pub from_host: bool,
    /// Candidate's host block, the H2D source; `None` for a disk candidate.
    pub source_block: Option<u32>,
    /// D2H destination of the victim, written before the candidate copy; `None` drops it to disk.
    pub dest_block: Option<u32>,
    /// Event the D2H into `dest_block` waits on.
    pub dest_wait: Option<u64>,
    /// Physical slot the candidate takes (SlotLayout id).
    pub slot: u32,
    pub generation: u64,
}

/// One routed expert of a layer without resident slots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leased {
    pub expert: u32,
    /// Host block the pool copy reads; `None` reads the expert from disk.
    pub source_block: Option<u32>,
    pub generation: u64,
}

/// Backing host buffer of one cohort miss during a layer-step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CohortSource {
    /// Existing read-only host block read under a host lease.
    Host(u32),
    /// Disk miss staged into an LRU-reassigned host block (written before H2D, then retained).
    DiskToHost(u32),
    /// Disk miss staged into a transient scratch block (`host_blocks` all reserved); no host refill.
    DiskScratch,
}

/// One disk miss assigned to refill an LRU host block in inclusive mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CohortHostFill {
    pub layer: u32,
    pub expert: u32,
    pub victim_layer: u32,
    pub victim_expert: u32,
    pub block: u32,
}

/// One cohort miss scheduled for GPU upload: admitted into a resident slot or bypassed to staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CohortTransfer {
    pub expert: u32,
    /// Target physical resident slot position when admitted; `None` when bypassed to staging waves.
    pub slot: Option<u32>,
    /// Evicted unrouted GPU resident when admitted; `None` when bypassed.
    pub victim: Option<u32>,
    pub source: CohortSource,
}

/// Bounded cohort plan for one layer-step before device/disk I/O commits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CohortStep {
    /// Count of routed unique experts already on GPU before admission.
    pub gpu_hits: u32,
    /// Disk misses to read into reassigned host blocks before H2D.
    pub host_fills: Vec<CohortHostFill>,
    /// Misses promoted into unrouted GPU slots (0 D2H); `len <= slots_per_layer - gpu_hits`.
    pub admitted: Vec<CohortTransfer>,
    /// Overflow or zero-slot misses streamed through staging waves without evicting active GPU slots.
    pub bypassed: Vec<CohortTransfer>,
}

/// A vacated host block and the copy event captured for its reuse.
#[derive(Clone, Copy, Debug)]
struct ReleasedBlock {
    block: u32,
    slot: u32,
    event: Option<u64>,
}

/// Free host block and the event its next D2H destination waits on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreeBlock {
    id: u32,
    wait: Option<u64>,
}

/// Destination kind of a planned move before block ids are popped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dest {
    Pool,
    Chain,
    Disk,
    None,
}

#[derive(Clone, Copy, Debug)]
struct PlannedMove {
    layer: u32,
    expert: u32,
    victim: Option<u32>,
    tier: Tier,
    source_block: u32,
    dest: Dest,
}

/// Decode residency state: one request boundary, decode tokens, admission per token.
pub struct Residency {
    geometry: ExpertGeometry,
    capacity: Capacity,
    pub admission: Admission,
    max_rows: u32,
    max_routes: usize,
    ledger: TierLedger,
    events: SlotEvents,
    host_block: Vec<Vec<u32>>,
    reserve: u32,
    free_blocks: VecDeque<FreeBlock>,
    /// Vacated candidate blocks; `record_copy` captures the event that gates their reuse.
    released: Vec<ReleasedBlock>,
    generation: Vec<Vec<u64>>,
    next_generation: u64,
    scores: Vec<Vec<f64>>,
    last_used: Vec<Vec<u64>>,
    step_tick: u64,
    lru_prev: Vec<u32>,
    lru_next: Vec<u32>,
    lru_owner: Vec<(u32, u32)>,
    lru_head: u32,
    lru_tail: u32,
    host_reserved_epoch: Vec<u32>,
    host_reserved_tick: u32,
    routed_epoch: Vec<u32>,
    token_epoch: u32,
    seen_choice: Vec<u32>,
    choice_epoch: u32,
    row_hit_epoch: Vec<u32>,
    row_compact: Vec<u32>,
    row_epoch: u32,
    target_mask: Vec<u32>,
    target_epoch: u32,
    missed: Vec<Vec<u32>>,
    dispatches: Vec<Dispatch>,
    out: Vec<u32>,
    incoming: Vec<u32>,
    victims: Vec<u32>,
    candidates: Vec<u32>,
    pending: Vec<(f64, u32, u32, u32)>,
    block_needs: Vec<bool>,
    plan: Vec<PlannedMove>,
    published: Vec<Published>,
    moves: Vec<PromptMove>,
    dispatched: Vec<bool>,
    /// Selection counts for the open request. Copied into `prefill_rank` at each prefill end.
    prefill_counts: Vec<Vec<u32>>,
    prefill_rank: Option<Vec<Vec<u32>>>,
    /// An appended prefill is accumulating rows. Decode admissions stay off until the next freeze.
    prefill_open: bool,
    #[cfg(test)]
    host_admit: bool,
    #[cfg(test)]
    admit_copies: u64,
    token_open: bool,
    request_open: bool,
}

/// One decode file miss copied into an existing host block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedAdmit {
    pub layer: u32,
    pub expert: u32,
    pub victim: u32,
    pub block: u32,
}

/// Decode trajectory of one frozen prefill rank over a fixed GPU bank and the load-time host set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmitReplay {
    pub gpu_hits: u64,
    pub host_hits: u64,
    pub file_hits: u64,
    pub file_experts: u64,
    pub admissions: u64,
    pub copy_bytes: u64,
    pub file_bytes: u64,
    pub file_per_token: u64,
    pub held_host: u64,
    pub held_file: u64,
    pub id_host: u64,
    pub id_file: u64,
    pub layer_host_min: u32,
    pub layer_host_max: u32,
    pub converged_step: Option<u32>,
    pub ramp_host: [u64; 8],
    pub ramp_file: [u64; 8],
    pub ramp_admit: [u64; 8],
    /// Most admissions one layer records inside one decode step.
    pub max_layer_admits: u32,
}

fn next_epoch(epoch: &mut u32, marks: &mut [u32]) -> u32 {
    if *epoch == u32::MAX {
        marks.fill(0);
        *epoch = 1;
    } else {
        *epoch += 1;
    }
    *epoch
}

fn fresh_dispatch(max_routes: usize, experts: usize, max_rows: usize) -> Dispatch {
    Dispatch {
        active: Vec::with_capacity(max_routes),
        generation: Vec::with_capacity(max_routes),
        host: Vec::with_capacity(max_routes),
        host_experts: Vec::with_capacity(experts),
        disk: Vec::with_capacity(max_routes),
        miss_rows: Vec::with_capacity(max_rows),
    }
}

fn host_fill_order(
    initial: &[Vec<u32>],
    geometry: &ExpertGeometry,
    backed_layers: u32,
    peer_complete: bool,
    host_blocks: u32,
) -> Vec<(u32, u32)> {
    let routed = u64::from(geometry.layers) * u64::from(geometry.experts);
    let swappable = u64::from(backed_layers) * u64::from(geometry.experts);
    let full_routed = u64::from(host_blocks) == routed;
    let full_swappable = peer_complete && u64::from(host_blocks) == swappable;
    let mut per_layer: Vec<Vec<u32>> = Vec::with_capacity(geometry.layers as usize);
    for (layer, set) in initial.iter().enumerate() {
        let inclusive = full_routed || (full_swappable && (layer as u32) < backed_layers);
        per_layer.push(
            (0..geometry.experts)
                .filter(|expert| inclusive || !set.contains(expert))
                .collect(),
        );
    }
    let mut order = Vec::with_capacity(host_blocks as usize);
    let mut rank = 0usize;
    'ranks: loop {
        let mut placed = false;
        for (layer, experts) in per_layer.iter().enumerate() {
            let Some(&expert) = experts.get(rank) else {
                continue;
            };
            if order.len() == host_blocks as usize {
                break 'ranks;
            }
            order.push((layer as u32, expert));
            placed = true;
        }
        if !placed {
            break;
        }
        rank += 1;
    }
    order
}

impl Residency {
    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(crate) fn freeze_probe_admissions(&mut self) -> Result<()> {
        ensure!(!self.token_open, "placement probe has an open token");
        self.admission.budget_bytes_per_token = 0;
        Ok(())
    }

    /// Setup: installs the initial GPU set, fills every host data block from the native ranges
    /// through the disk reader, and reports the host-tier load cost. The request boundary only
    /// changes the GPU set.
    pub fn load(inputs: LoadInputs<'_>) -> Result<(Self, LoadReport)> {
        let LoadInputs {
            geometry,
            capacity,
            admission,
            max_rows,
            initial,
            host,
            catalogue,
            reader,
        } = inputs;
        let started = Instant::now();
        ensure!(max_rows > 0, "zero dispatch row bound");
        ensure!(
            catalogue.geometry() == geometry && catalogue.layout() == &capacity.layout,
            "expert catalogue geometry/layout differs from residency plan"
        );
        ensure!(
            capacity.slots_per_layer.len() == geometry.layers as usize,
            "slot plan layer count mismatch"
        );
        ensure!(
            initial.len() == geometry.layers as usize,
            "initial set layer count mismatch"
        );
        ensure!(
            capacity.gpu0_layers <= geometry.layers,
            "gpu0_layers {} exceeds {}",
            capacity.gpu0_layers,
            geometry.layers
        );
        let mut positions = 0u32;
        for &count in &capacity.slots_per_layer {
            positions = positions
                .checked_add(count)
                .context("slot position count overflow")?;
        }
        let slot_bytes = capacity.slot_bytes();
        let cap = admission.hard_cap(slot_bytes)?;
        let routed = u64::from(geometry.layers) * u64::from(geometry.experts);
        let peer_complete = capacity.slots_per_layer[capacity.gpu0_layers as usize..]
            .iter()
            .all(|&slots| slots == geometry.experts);
        let swappable = u64::from(capacity.gpu0_layers) * u64::from(geometry.experts);
        let reserve = if u64::from(positions) == routed
            || u64::from(capacity.host_blocks) == routed
            || (peer_complete && u64::from(capacity.host_blocks) == swappable)
        {
            0
        } else if capacity.host_blocks > 0 {
            cap.max(1)
        } else {
            cap
        };
        ensure!(
            capacity.spare_blocks == reserve,
            "plan reserves {} blocks for a reserve of {reserve}",
            capacity.spare_blocks
        );
        let host_blocks = capacity
            .host_blocks
            .checked_add(capacity.spare_blocks)
            .context("host block count overflow")?;
        ensure!(
            (host_blocks > 0) == host.is_some(),
            "host arena presence differs from the plan's {host_blocks} blocks"
        );
        if let Some(arena) = host {
            ensure!(
                arena.blocks() == host_blocks,
                "host arena holds {} blocks, plan allocates {host_blocks}",
                arena.blocks()
            );
            ensure!(
                arena.block_elements() == usize::try_from(slot_bytes / 2)?,
                "host block holds {} elements, a slot holds {}",
                arena.block_elements(),
                slot_bytes / 2
            );
        }
        let layout = SlotLayout::new(geometry, &capacity)?;
        let mut ledger = TierLedger::new(layout, capacity.host_blocks, initial)?;
        let experts = geometry.experts as usize;
        let layers = geometry.layers as usize;
        let mut generation = vec![vec![0u64; experts]; layers];
        let mut next_generation = 0u64;
        for (layer, set) in initial.iter().enumerate() {
            for &expert in set {
                next_generation += 1;
                generation[layer][expert as usize] = next_generation;
            }
        }
        let mut host_block = vec![vec![NO_BLOCK; experts]; layers];
        let order = host_fill_order(
            initial,
            &geometry,
            capacity.gpu0_layers,
            peer_complete,
            capacity.host_blocks,
        );
        if !order.is_empty() {
            let arena = host.context("host arena missing for the host fill")?;
            let mut by_layer = vec![Vec::new(); layers];
            for (index, &(layer, expert)) in order.iter().enumerate() {
                let block = u32::try_from(index).context("host block id exceeds u32")?;
                host_block[layer as usize][expert as usize] = block;
                ledger.place_host(layer, expert)?;
                by_layer[layer as usize].push(expert);
            }
            for (layer, experts) in by_layer.iter().enumerate() {
                reader.fill_host_layer(layer as u32, experts, catalogue, |expert, lease| {
                    let block = host_block[layer][expert as usize];
                    let mut claim = arena.claim(block)?;
                    lease.copy_logical(claim.slice()?)
                })?;
            }
        }
        let host_bytes = u64::try_from(order.len())?
            .checked_mul(slot_bytes)
            .context("host load bytes overflow")?;
        let free_blocks: VecDeque<FreeBlock> = (order.len() as u32..host_blocks)
            .map(|id| FreeBlock { id, wait: None })
            .collect();
        let lru_len = order.len();
        let mut lru_prev = vec![NO_BLOCK; lru_len];
        let mut lru_next = vec![NO_BLOCK; lru_len];
        for i in 0..lru_len {
            if i > 0 {
                lru_prev[i] = (i - 1) as u32;
            }
            if i + 1 < lru_len {
                lru_next[i] = (i + 1) as u32;
            }
        }
        let lru_head = if lru_len > 0 { 0 } else { NO_BLOCK };
        let lru_tail = if lru_len > 0 {
            (lru_len - 1) as u32
        } else {
            NO_BLOCK
        };
        let max_routes = usize::try_from(max_rows)?
            .checked_mul(geometry.top_k as usize)
            .context("dispatch route bound overflow")?;
        let routed_len = layers
            .checked_mul(experts)
            .context("routed epoch table overflow")?;
        let select_capacity = (positions as usize).max(cap as usize);
        let dispatches = (0..layers)
            .map(|_| fresh_dispatch(max_routes, experts, max_rows as usize))
            .collect();
        let residency = Self {
            geometry,
            capacity,
            admission,
            max_rows,
            max_routes,
            ledger,
            events: SlotEvents::new(positions as usize),
            host_block,
            reserve,
            free_blocks,
            released: Vec::with_capacity(host_blocks as usize),
            generation,
            next_generation,
            scores: vec![vec![0.0; experts]; layers],
            last_used: vec![vec![0u64; experts]; layers],
            step_tick: 0,
            lru_prev,
            lru_next,
            lru_owner: order,
            lru_head,
            lru_tail,
            host_reserved_epoch: vec![0u32; lru_len],
            host_reserved_tick: 0,
            routed_epoch: vec![0u32; routed_len],
            token_epoch: 0,
            seen_choice: vec![0u32; max_routes],
            choice_epoch: 0,
            row_hit_epoch: vec![0u32; max_rows as usize],
            row_compact: vec![0u32; max_rows as usize],
            row_epoch: 0,
            target_mask: vec![0u32; experts],
            target_epoch: 0,
            missed: vec![Vec::with_capacity(experts); layers],
            dispatches,
            out: Vec::with_capacity(experts),
            incoming: Vec::with_capacity(experts),
            victims: Vec::with_capacity(experts),
            candidates: Vec::with_capacity(experts),
            pending: Vec::with_capacity(select_capacity),
            block_needs: Vec::with_capacity(select_capacity),
            plan: Vec::with_capacity(positions as usize),
            published: Vec::with_capacity(select_capacity),
            moves: Vec::with_capacity(positions as usize),
            dispatched: vec![false; layers],
            prefill_counts: vec![vec![0u32; experts]; layers],
            prefill_rank: None,
            prefill_open: false,
            #[cfg(test)]
            host_admit: true,
            #[cfg(test)]
            admit_copies: 0,
            token_open: false,
            request_open: false,
        };
        let report = LoadReport {
            host_bytes,
            seconds: started.elapsed().as_secs_f64(),
        };
        Ok((residency, report))
    }

    /// Starts a request: installs the initial GPU set from the prefill frequency and emits the
    /// prompt-boundary moves. Host swaps chain through their vacated blocks; every block need is
    /// validated before the plan is applied.
    pub fn begin_request(&mut self, frequency: &[Vec<f64>]) -> Result<&[PromptMove]> {
        ensure!(!self.token_open, "request boundary inside an open token");
        ensure!(
            !self.request_open,
            "request boundary inside an open request"
        );
        self.validate_released()?;
        let initial = initial_residency(frequency, &self.capacity.slots_per_layer, &self.geometry)?;
        let scores = seed_scores(frequency, &self.geometry)?;
        self.plan.clear();
        let mut pool = u32::try_from(self.free_blocks.len() + self.released.len())
            .context("free host blocks exceed u32")?;
        let mut first_host = true;
        let backed = self.ledger.has_full_host_backing();
        for layer in 0..self.geometry.layers {
            let l = layer as usize;
            let target = &initial[l];
            let t_epoch = next_epoch(&mut self.target_epoch, &mut self.target_mask);
            for &expert in target {
                self.target_mask[expert as usize] = t_epoch;
            }
            self.out.clear();
            for expert in 0..self.geometry.experts {
                if self.target_mask[expert as usize] != t_epoch
                    && self.ledger.tier(layer, expert)? == Tier::Gpu
                {
                    self.out.push(expert);
                }
            }
            self.incoming.clear();
            for &expert in target {
                if self.ledger.tier(layer, expert)? != Tier::Gpu {
                    self.incoming.push(expert);
                }
            }
            self.incoming.sort_unstable();
            let mut paired = 0usize;
            for index in 0..self.incoming.len() {
                let expert = self.incoming[index];
                let tier = self.ledger.tier(layer, expert)?;
                let victim = self.out.get(paired).copied();
                let source_block = match tier {
                    Tier::Host => {
                        let block = self.host_block[l][expert as usize];
                        ensure!(
                            block != NO_BLOCK,
                            "host expert {expert} of layer {layer} has no block"
                        );
                        block
                    }
                    Tier::Disk => NO_BLOCK,
                    Tier::Gpu => unreachable!("incoming experts are not GPU resident"),
                };
                let dest = match (victim, tier) {
                    (Some(_), Tier::Gpu) => unreachable!("incoming experts are not GPU resident"),
                    (Some(_), Tier::Host) => {
                        if backed {
                            Dest::None
                        } else if first_host {
                            ensure!(pool >= 1, "request needs a free host block, none");
                            pool -= 1;
                            first_host = false;
                            Dest::Pool
                        } else {
                            Dest::Chain
                        }
                    }
                    (Some(_), Tier::Disk) => {
                        if pool > self.reserve {
                            pool -= 1;
                            Dest::Pool
                        } else {
                            Dest::Disk
                        }
                    }
                    (None, _) => Dest::None,
                };
                if victim.is_some() {
                    paired += 1;
                }
                self.plan.push(PlannedMove {
                    layer,
                    expert,
                    victim,
                    tier,
                    source_block,
                    dest,
                });
            }
            ensure!(
                paired == self.out.len(),
                "layer {layer} leaves {} evicted experts without a replacement",
                self.out.len() - paired
            );
            let installs = (self.incoming.len() - paired) as u32;
            let empty = self.ledger.empty_slots(layer)?;
            ensure!(
                installs <= empty,
                "layer {layer} needs {installs} install slots for {empty} empty slots"
            );
        }
        self.drain_released()?;
        self.moves.clear();
        let mut chain: Option<(u32, u32)> = None;
        for index in 0..self.plan.len() {
            let planned = self.plan[index];
            let layer = planned.layer;
            let l = layer as usize;
            let expert = planned.expert;
            let mut chain_slot = None;
            let (dest_block, dest_wait, slot) = match planned.victim {
                Some(victim) => {
                    let slot = self.ledger.slot(layer, victim)?;
                    let (dest_block, dest_wait) = match planned.dest {
                        Dest::Pool => {
                            let free = self.pool_block()?;
                            (Some(free.id), free.wait)
                        }
                        Dest::Chain => {
                            let (block, previous_slot) =
                                chain.context("chained swap without a predecessor")?;
                            chain_slot = Some(previous_slot);
                            (Some(block), None)
                        }
                        Dest::Disk | Dest::None => (None, None),
                    };
                    match planned.tier {
                        Tier::Host => {
                            self.ledger.admit_host(layer, expert, victim)?;
                            if !backed {
                                self.host_block[l][expert as usize] = NO_BLOCK;
                                self.host_block[l][victim as usize] =
                                    dest_block.context("host swap without a destination block")?;
                                chain = Some((planned.source_block, slot));
                            }
                        }
                        Tier::Disk => {
                            self.ledger
                                .admit_disk(layer, expert, victim, dest_block.is_some())?;
                            if let Some(block) = dest_block {
                                self.host_block[l][victim as usize] = block;
                            }
                        }
                        Tier::Gpu => unreachable!("incoming experts are not GPU resident"),
                    }
                    self.generation[l][victim as usize] = 0;
                    (dest_block, dest_wait, slot)
                }
                None => {
                    let slot = self.ledger.install(layer, expert)?;
                    if planned.tier == Tier::Host && !backed {
                        self.host_block[l][expert as usize] = NO_BLOCK;
                        self.released.push(ReleasedBlock {
                            block: planned.source_block,
                            slot,
                            event: None,
                        });
                    }
                    (None, None, slot)
                }
            };
            self.next_generation += 1;
            self.generation[l][expert as usize] = self.next_generation;
            let source = match planned.tier {
                Tier::Host => MoveSource::Host(planned.source_block),
                Tier::Disk => MoveSource::Disk,
                Tier::Gpu => unreachable!("incoming experts are not GPU resident"),
            };
            self.moves.push(PromptMove {
                layer,
                expert,
                victim: planned.victim,
                source,
                dest_block,
                dest_wait,
                chain_slot,
                slot,
                generation: self.next_generation,
            });
        }
        if let Some((block, slot)) = chain {
            self.released.push(ReleasedBlock {
                block,
                slot,
                event: None,
            });
        }
        self.scores = scores;
        self.ledger.check()?;
        self.request_open = true;
        Ok(&self.moves)
    }

    pub fn begin_token(&mut self) -> Result<()> {
        ensure!(self.request_open, "token outside a request");
        ensure!(!self.token_open, "token already open");
        self.validate_released()?;
        let free_after = self.free_host_blocks()
            + u32::try_from(self.released.len()).context("released block count exceeds u32")?;
        ensure!(
            free_after >= self.reserve,
            "free host blocks {free_after} below the {}-block reserve",
            self.reserve
        );
        self.drain_released()?;
        self.token_open = true;
        next_epoch(&mut self.token_epoch, &mut self.routed_epoch);
        for missed in &mut self.missed {
            if !missed.is_empty() {
                missed.clear();
            }
        }
        self.dispatched.fill(false);
        self.pending.clear();
        Ok(())
    }

    /// Splits one layer's routed list and records its admission candidates.
    pub fn dispatch(&mut self, layer: u32, routes: &[Route]) -> Result<&Dispatch> {
        ensure!(self.token_open, "dispatch outside a token");
        ensure!(
            layer < self.geometry.layers,
            "expert layer {layer} outside {}",
            self.geometry.layers
        );
        let (l, experts, top_k) = (layer as usize, self.geometry.experts, self.geometry.top_k);
        ensure!(
            !self.dispatched[l],
            "layer {layer} dispatched twice in one token"
        );
        ensure!(
            routes.len() <= self.max_routes,
            "{} routes exceed the {} row bound",
            routes.len(),
            self.max_routes
        );
        let mut sequential = true;
        let mut c_epoch = 0u32;
        for (index, route) in routes.iter().enumerate() {
            ensure!(
                route.expert < experts,
                "route expert {} outside {experts}",
                route.expert
            );
            ensure!(
                route.row < self.max_rows,
                "route row {} outside the {} row bound",
                route.row,
                self.max_rows
            );
            ensure!(
                route.choice / top_k == route.row,
                "route choice {} does not belong to row {} under top-k {top_k}",
                route.choice,
                route.row
            );
            if sequential {
                if usize::try_from(route.choice) != Ok(index) {
                    sequential = false;
                    c_epoch = next_epoch(&mut self.choice_epoch, &mut self.seen_choice);
                    self.seen_choice[..index].fill(c_epoch);
                    let choice_idx = route.choice as usize;
                    ensure!(
                        self.seen_choice[choice_idx] != c_epoch,
                        "duplicate (row, choice) {} in layer {layer}",
                        route.choice
                    );
                    self.seen_choice[choice_idx] = c_epoch;
                }
            } else {
                let choice_idx = route.choice as usize;
                ensure!(
                    self.seen_choice[choice_idx] != c_epoch,
                    "duplicate (row, choice) {} in layer {layer}",
                    route.choice
                );
                self.seen_choice[choice_idx] = c_epoch;
            }
        }
        let count_prefill = self.prefill_rank.is_none() || self.prefill_open;
        if count_prefill {
            let add_bound = u32::try_from(routes.len()).context("route count exceeds u32")?;
            let mut near_overflow = false;
            for route in routes {
                if self.prefill_counts[l][route.expert as usize]
                    .checked_add(add_bound)
                    .is_none()
                {
                    near_overflow = true;
                    break;
                }
            }
            if near_overflow {
                let mut per_expert = vec![0u32; experts as usize];
                for route in routes {
                    let e = route.expert as usize;
                    per_expert[e] = per_expert[e]
                        .checked_add(1)
                        .context("prefill route count overflow")?;
                    self.prefill_counts[l][e]
                        .checked_add(per_expert[e])
                        .context("prefill route count overflow")?;
                }
            }
        }
        let has_slots = self.capacity.slots_per_layer[l] > 0;
        if has_slots {
            for score in self.scores[l].iter_mut() {
                *score *= F_DECAY;
            }
        }
        let routed_base = l * experts as usize;
        let t_epoch = self.token_epoch;
        let r_epoch = next_epoch(&mut self.row_epoch, &mut self.row_hit_epoch);
        let dispatch = &mut self.dispatches[l];
        dispatch.active.clear();
        dispatch.generation.clear();
        dispatch.host.clear();
        dispatch.host_experts.clear();
        dispatch.disk.clear();
        dispatch.miss_rows.clear();
        for route in routes {
            let e = route.expert as usize;
            if self.routed_epoch[routed_base + e] != t_epoch {
                self.routed_epoch[routed_base + e] = t_epoch;
                if has_slots {
                    self.scores[l][e] += 1.0;
                }
            }
            if count_prefill {
                self.prefill_counts[l][e] += 1;
            }
            let tier = self.ledger.tier(layer, route.expert)?;
            match tier {
                Tier::Gpu => {
                    dispatch.active.push(1);
                    dispatch.generation.push(self.generation[l][e]);
                }
                Tier::Host | Tier::Disk => {
                    dispatch.active.push(0);
                    dispatch.generation.push(0);
                    let row_idx = route.row as usize;
                    if self.row_hit_epoch[row_idx] != r_epoch {
                        self.row_hit_epoch[row_idx] = r_epoch;
                        dispatch.miss_rows.push(route.row);
                    }
                    if tier == Tier::Host {
                        dispatch.host_experts.push(route.expert);
                    }
                }
            }
        }
        if !dispatch.miss_rows.is_empty() {
            dispatch.miss_rows.sort_unstable();
            for (compact, &row) in dispatch.miss_rows.iter().enumerate() {
                self.row_compact[row as usize] =
                    u32::try_from(compact).context("miss row index exceeds u32")?;
            }
            dispatch.host_experts.sort_unstable();
            dispatch.host_experts.dedup();
            for (index, route) in routes.iter().enumerate() {
                if dispatch.active[index] == 1 {
                    continue;
                }
                let row = self.row_compact[route.row as usize];
                if let Ok(host_idx) = dispatch.host_experts.binary_search(&route.expert) {
                    let expert =
                        u32::try_from(host_idx).context("host expert index exceeds u32")?;
                    dispatch.host.push(Assignment {
                        row,
                        choice: route.choice,
                        expert,
                        weight: route.weight,
                    });
                } else {
                    dispatch.disk.push(Route { row, ..*route });
                }
            }
            if has_slots {
                self.missed[l].extend_from_slice(&dispatch.host_experts);
                self.missed[l].extend(dispatch.disk.iter().map(|miss| miss.expert));
                self.missed[l].sort_unstable();
                self.missed[l].dedup();
            }
        }
        self.dispatched[l] = true;
        Ok(dispatch)
    }

    /// Resolves every non-GPU expert selected by the current dispatch before
    /// the layer's device launch. Victims are chosen only from experts not
    /// routed by this token.
    pub fn resolve(&mut self, layer: u32, experts: &[u32]) -> Result<Vec<Published>> {
        ensure!(self.token_open, "resolve outside a token");
        ensure!(
            layer < self.geometry.layers,
            "expert layer {layer} outside {}",
            self.geometry.layers
        );
        let l = layer as usize;
        ensure!(self.dispatched[l], "layer {layer} resolved before dispatch");
        self.candidates.clear();
        for &expert in experts {
            ensure!(
                expert < self.geometry.experts,
                "resolve expert {expert} of layer {layer} outside {}",
                self.geometry.experts
            );
            if self.ledger.tier(layer, expert)? != Tier::Gpu {
                self.candidates.push(expert);
            }
        }
        if self.candidates.is_empty() {
            return Ok(Vec::new());
        }
        self.candidates.sort_unstable();
        self.candidates.dedup();
        let miss_count = self.candidates.len();
        self.validate_released()?;
        ensure!(
            self.ledger.empty_slot(layer)?.is_none(),
            "layer {layer} has an empty slot; synchronous tier resolution requires a victim"
        );
        let routed_base = l * self.geometry.experts as usize;
        let t_epoch = self.token_epoch;
        self.victims.clear();
        for expert in 0..self.geometry.experts {
            if self.routed_epoch[routed_base + expert as usize] != t_epoch
                && self.ledger.tier(layer, expert)? == Tier::Gpu
            {
                self.victims.push(expert);
            }
        }
        ensure!(
            self.victims.len() >= miss_count,
            "no unrouted GPU victim for a synchronous expert miss"
        );
        let backed = self.ledger.has_full_host_backing();
        let mut sim_pool = u32::try_from(self.free_blocks.len() + self.released.len())
            .context("free host blocks exceed u32")?;
        for &expert in &self.candidates {
            match self.ledger.tier(layer, expert)? {
                Tier::Host => {
                    ensure!(
                        self.host_block[l][expert as usize] != NO_BLOCK,
                        "host expert {expert} of layer {layer} has no block"
                    );
                    if !backed {
                        ensure!(sim_pool >= 1, "synchronous host swap needs a free block");
                        sim_pool -= 1;
                    }
                }
                Tier::Disk => {
                    if !backed && sim_pool > self.reserve {
                        sim_pool -= 1;
                    }
                }
                Tier::Gpu => unreachable!("resolved candidate is not GPU resident"),
            }
        }
        let scores = &self.scores[l];
        let cmp_victim = |&a: &u32, &b: &u32| {
            scores[a as usize]
                .total_cmp(&scores[b as usize])
                .then(a.cmp(&b))
        };
        if miss_count < self.victims.len() {
            self.victims.select_nth_unstable_by(miss_count, cmp_victim);
        }
        self.victims[..miss_count].sort_unstable_by(cmp_victim);
        self.drain_released()?;
        let mut pool =
            u32::try_from(self.free_blocks.len()).context("free host blocks exceed u32")?;
        let mut out = Vec::with_capacity(miss_count);
        for index in 0..miss_count {
            let expert = self.candidates[index];
            let victim = self.victims[index];
            let tier = self.ledger.tier(layer, expert)?;
            let source_block = match tier {
                Tier::Host => Some(self.host_block[l][expert as usize]),
                Tier::Disk => None,
                Tier::Gpu => unreachable!("resolved expert is not GPU resident"),
            };
            let slot = self.ledger.slot(layer, victim)?;
            let (dest_block, dest_wait) = match tier {
                Tier::Host if backed => (None, None),
                Tier::Host => {
                    pool -= 1;
                    let free = self.pool_block()?;
                    (Some(free.id), free.wait)
                }
                Tier::Disk => {
                    if !backed && pool > self.reserve {
                        pool -= 1;
                        let free = self.pool_block()?;
                        (Some(free.id), free.wait)
                    } else {
                        (None, None)
                    }
                }
                Tier::Gpu => unreachable!("resolved expert is not GPU resident"),
            };
            match tier {
                Tier::Host => {
                    self.ledger.admit_host(layer, expert, victim)?;
                    if !backed {
                        self.host_block[l][expert as usize] = NO_BLOCK;
                        self.host_block[l][victim as usize] =
                            dest_block.context("host swap has no destination block")?;
                        self.released.push(ReleasedBlock {
                            block: source_block.context("host swap source missing")?,
                            slot,
                            event: None,
                        });
                    }
                }
                Tier::Disk => {
                    self.ledger
                        .admit_disk(layer, expert, victim, dest_block.is_some())?;
                    if let Some(block) = dest_block {
                        self.host_block[l][victim as usize] = block;
                    }
                }
                Tier::Gpu => unreachable!("resolved expert is not GPU resident"),
            }
            self.generation[l][victim as usize] = 0;
            self.next_generation += 1;
            self.generation[l][expert as usize] = self.next_generation;
            self.routed_epoch[routed_base + expert as usize] = t_epoch;
            out.push(Published {
                layer,
                expert,
                victim,
                from_host: source_block.is_some(),
                source_block,
                dest_block,
                dest_wait,
                slot,
                generation: self.next_generation,
            });
        }
        self.missed[l].retain(|expert| self.candidates.binary_search(expert).is_err());
        debug_assert!(self.ledger.check().is_ok());
        Ok(out)
    }

    /// Sources of the experts one layer without resident slots routes this token; each is read
    /// into a pool slot for the layer step and keeps its host or disk tier.
    pub fn lease(&mut self, layer: u32, experts: &[u32], pool_slots: usize) -> Result<Vec<Leased>> {
        ensure!(self.token_open, "lease outside a token");
        let l = layer as usize;
        ensure!(
            self.capacity.slots_per_layer.get(l) == Some(&0),
            "layer {layer} has resident slots; it resolves instead of leasing"
        );
        ensure!(self.dispatched[l], "layer {layer} leased before dispatch");
        let sorted_unique = experts.windows(2).all(|w| w[0] < w[1]);
        let count = if sorted_unique {
            experts.len()
        } else {
            self.candidates.clear();
            self.candidates.extend_from_slice(experts);
            self.candidates.sort_unstable();
            self.candidates.dedup();
            self.candidates.len()
        };
        ensure!(
            count <= pool_slots,
            "layer {layer} routes {count} experts; the pool holds {pool_slots}"
        );
        let selected: &[u32] = if sorted_unique {
            experts
        } else {
            &self.candidates
        };
        for &expert in selected {
            ensure!(
                expert < self.geometry.experts,
                "lease expert {expert} of layer {layer} outside {}",
                self.geometry.experts
            );
            match self.ledger.tier(layer, expert)? {
                Tier::Host => {
                    ensure!(
                        self.host_block[l][expert as usize] != NO_BLOCK,
                        "host expert {expert} of layer {layer} has no block"
                    );
                }
                Tier::Disk => {}
                Tier::Gpu => anyhow::bail!("expert {expert} of layer {layer} is GPU resident"),
            }
        }
        let mut leased = Vec::with_capacity(count);
        for &expert in selected {
            let source_block = match self.ledger.tier(layer, expert)? {
                Tier::Host => Some(self.host_block[l][expert as usize]),
                Tier::Disk => None,
                Tier::Gpu => unreachable!("validated non-GPU expert"),
            };
            self.next_generation += 1;
            self.generation[l][expert as usize] = self.next_generation;
            leased.push(Leased {
                expert,
                source_block,
                generation: self.next_generation,
            });
        }
        self.missed[l].clear();
        Ok(leased)
    }

    /// Publishes at most the hard per-token cap after validating block requirements.
    pub fn finish_token(&mut self) -> Result<&[Published]> {
        ensure!(self.token_open, "no token open");
        self.validate_released()?;
        let cap = self.admission.hard_cap(self.capacity.slot_bytes())?;
        if cap == 0 {
            self.drain_released()?;
            self.published.clear();
            self.token_open = false;
            debug_assert!(self.ledger.check().is_ok());
            return Ok(&self.published);
        }
        self.pending.clear();
        let cap_usize = cap as usize;
        let num_experts = self.geometry.experts as usize;
        let t_epoch = self.token_epoch;
        for layer in 0..self.geometry.layers {
            let l = layer as usize;
            if self.capacity.slots_per_layer[l] == 0 || self.missed[l].is_empty() {
                continue;
            }
            let routed_base = l * num_experts;
            self.victims.clear();
            for expert in 0..self.geometry.experts {
                if self.routed_epoch[routed_base + expert as usize] != t_epoch
                    && self.ledger.tier(layer, expert)? == Tier::Gpu
                {
                    self.victims.push(expert);
                }
            }
            if self.victims.is_empty() {
                continue;
            }
            self.candidates.clear();
            self.candidates.extend_from_slice(&self.missed[l]);
            let limit = self.victims.len().min(self.candidates.len()).min(cap_usize);
            let scores = &self.scores[l];
            let cmp_victim = |&a: &u32, &b: &u32| {
                scores[a as usize]
                    .total_cmp(&scores[b as usize])
                    .then(a.cmp(&b))
            };
            let cmp_cand = |&a: &u32, &b: &u32| {
                scores[b as usize]
                    .total_cmp(&scores[a as usize])
                    .then(a.cmp(&b))
            };
            if limit < self.victims.len() {
                self.victims.select_nth_unstable_by(limit, cmp_victim);
            }
            self.victims[..limit].sort_unstable_by(cmp_victim);
            if limit < self.candidates.len() {
                self.candidates.select_nth_unstable_by(limit, cmp_cand);
            }
            self.candidates[..limit].sort_unstable_by(cmp_cand);
            for rank in 0..limit {
                let candidate = self.candidates[rank];
                let victim = self.victims[rank];
                let candidate_score = scores[candidate as usize];
                let delta = candidate_score - scores[victim as usize];
                if candidate_score < THETA_MIN || delta <= 0.0 {
                    break;
                }
                self.pending.push((delta, layer, candidate, victim));
            }
        }
        let cmp_global = |a: &(f64, u32, u32, u32), b: &(f64, u32, u32, u32)| {
            b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
        };
        if self.pending.len() > cap_usize {
            self.pending.select_nth_unstable_by(cap_usize, cmp_global);
            self.pending.truncate(cap_usize);
        }
        self.pending
            .sort_unstable_by(|a, b| a.1.cmp(&b.1).then(b.0.total_cmp(&a.0)).then(a.2.cmp(&b.2)));
        let backed = self.ledger.has_full_host_backing();
        let mut pool = u32::try_from(self.free_blocks.len() + self.released.len())
            .context("free host blocks exceed u32")?;
        self.block_needs.clear();
        for index in 0..self.pending.len() {
            let (_, layer, candidate, _) = self.pending[index];
            if backed {
                self.block_needs.push(false);
            } else if self.ledger.tier(layer, candidate)? == Tier::Host {
                ensure!(
                    self.host_block[layer as usize][candidate as usize] != NO_BLOCK,
                    "host expert {candidate} of layer {layer} has no block"
                );
                ensure!(pool >= 1, "host write-back needs a free block, none");
                pool -= 1;
                self.block_needs.push(true);
            } else if pool > self.reserve {
                pool -= 1;
                self.block_needs.push(true);
            } else {
                self.block_needs.push(false);
            }
        }
        self.drain_released()?;
        self.published.clear();
        for index in 0..self.pending.len() {
            let (_, layer, candidate, victim) = self.pending[index];
            let l = layer as usize;
            let slot = self.ledger.slot(layer, victim)?;
            let from_host = self.ledger.tier(layer, candidate)? == Tier::Host;
            let (source_block, dest_block, dest_wait) = if from_host {
                let block = self.host_block[l][candidate as usize];
                if backed {
                    self.ledger.admit_host(layer, candidate, victim)?;
                    (Some(block), None, None)
                } else {
                    let free = self.pool_block()?;
                    self.ledger.admit_host(layer, candidate, victim)?;
                    self.host_block[l][candidate as usize] = NO_BLOCK;
                    self.host_block[l][victim as usize] = free.id;
                    self.released.push(ReleasedBlock {
                        block,
                        slot,
                        event: None,
                    });
                    (Some(block), Some(free.id), free.wait)
                }
            } else {
                let dest = if self.block_needs[index] {
                    Some(self.pool_block()?)
                } else {
                    None
                };
                let dest_block = dest.map(|free| free.id);
                let dest_wait = dest.and_then(|free| free.wait);
                self.ledger
                    .admit_disk(layer, candidate, victim, dest_block.is_some())?;
                if let Some(block) = dest_block {
                    self.host_block[l][victim as usize] = block;
                }
                (None, dest_block, dest_wait)
            };
            self.generation[l][victim as usize] = 0;
            self.next_generation += 1;
            self.generation[l][candidate as usize] = self.next_generation;
            self.published.push(Published {
                layer,
                expert: candidate,
                victim,
                from_host,
                source_block,
                dest_block,
                dest_wait,
                slot,
                generation: self.next_generation,
            });
        }
        self.token_open = false;
        debug_assert!(self.ledger.check().is_ok());
        Ok(&self.published)
    }

    /// Records one copy event covering every listed slot and captures it for any released block
    /// waiting on that slot.
    pub fn record_copy(&mut self, slots: &[u32], event: u64) -> Result<()> {
        self.events.record_copy(slots, event)?;
        for released in &mut self.released {
            if released.event.is_none() && slots.contains(&released.slot) {
                released.event = Some(event);
            }
        }
        Ok(())
    }

    /// Records one reader event covering every listed slot.
    pub fn record_readers(&mut self, slots: &[u32], event: u64) -> Result<()> {
        self.events.record_readers(slots, event)
    }

    /// Copy event the reader stream waits on for the first read of a slot.
    pub fn first_read(&self, slot: u32) -> Result<Option<u64>> {
        self.events.copy_event(slot)
    }

    /// `[last copy event, last reader event]` of a slot; the copy stream waits on the reader
    /// event before overwriting. Clears the slot's lifetime.
    pub fn reclaim(&mut self, slot: u32) -> Result<[Option<u64>; 2]> {
        self.events.reclaim(slot)
    }

    /// Borrows the resident tail for a prefill span; victims take a free block above the cap
    /// reserve or drop to disk.
    pub fn borrow(&mut self, slots: u32) -> Result<Borrow> {
        ensure!(
            !self.token_open && !self.request_open,
            "borrow runs only between requests"
        );
        self.validate_released()?;
        let available = u32::try_from(self.free_blocks.len() + self.released.len())
            .context("free host blocks exceed u32")?
            .saturating_sub(self.reserve);
        let mut borrow = self.ledger.borrow_tail(slots, available)?;
        self.drain_released()?;
        let write_backs = borrow.write_back.iter().filter(|&&copy| copy).count();
        ensure!(
            write_backs <= self.free_blocks.len(),
            "borrow assigned {write_backs} host copies for {} free blocks",
            self.free_blocks.len()
        );
        borrow.host_waits.resize(borrow.experts.len(), None);
        for (index, &(layer, expert)) in borrow.experts.iter().enumerate() {
            self.generation[layer as usize][expert as usize] = 0;
            if borrow.write_back[index] {
                let free = self.pool_block()?;
                self.host_block[layer as usize][expert as usize] = free.id;
                borrow.host_waits[index] = free.wait;
            }
        }
        Ok(borrow)
    }

    /// Returns every borrowed position to admission.
    pub fn refill(&mut self) -> Result<Vec<u32>> {
        ensure!(
            !self.token_open && !self.request_open,
            "refill runs only between requests"
        );
        self.ledger.refill_tail()
    }

    /// Closes a request; borrowing and refilling run before the next boundary opens one.
    pub fn end_request(&mut self) -> Result<()> {
        ensure!(!self.token_open, "request ends inside an open token");
        ensure!(self.request_open, "no open request");
        self.request_open = false;
        for row in &mut self.prefill_counts {
            row.fill(0);
        }
        self.prefill_rank = None;
        self.prefill_open = false;
        #[cfg(test)]
        {
            self.admit_copies = 0;
        }
        Ok(())
    }

    /// The following dispatches are prefill rows of the open request.
    pub fn accumulate_prefill(&mut self) {
        self.prefill_open = true;
    }

    /// Replaces the rank with the prefill counts accumulated for the open request.
    pub fn freeze_prefill_rank(&mut self) -> Result<()> {
        if let Some(rank) = &mut self.prefill_rank {
            for (dst, src) in rank.iter_mut().zip(&self.prefill_counts) {
                dst.copy_from_slice(src);
            }
        } else {
            self.prefill_rank = Some(self.prefill_counts.clone());
        }
        self.prefill_open = false;
        Ok(())
    }

    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(crate) fn budget(&self) -> &Capacity {
        &self.capacity
    }

    /// Streamed-layer file misses that strictly beat the lowest unreserved host resident.
    pub fn plan_streamed_admits(&self, layer: u32, reserved: &[u32]) -> Result<Vec<PlannedAdmit>> {
        #[cfg(test)]
        if !self.host_admit {
            return Ok(Vec::new());
        }
        if self.prefill_open {
            return Ok(Vec::new());
        }
        let Some(rank) = self.prefill_rank.as_ref() else {
            return Ok(Vec::new());
        };
        ensure!(
            layer < self.geometry.layers,
            "expert layer {layer} outside {}",
            self.geometry.layers
        );
        let l = layer as usize;
        ensure!(
            self.capacity.slots_per_layer[l] == 0,
            "resident layer {layer} does not take a host admission"
        );
        if !self.token_open || !self.dispatched[l] || self.dispatches[l].disk.is_empty() {
            return Ok(Vec::new());
        }
        let experts = self.geometry.experts as usize;
        let counts = &rank[l];
        let mut misses: Vec<usize> = Vec::with_capacity(self.dispatches[l].disk.len());
        for route in &self.dispatches[l].disk {
            if self.ledger.tier(layer, route.expert)? == Tier::Disk {
                misses.push(route.expert as usize);
            }
        }
        if misses.is_empty() {
            return Ok(Vec::new());
        }
        if misses.len() > 1 {
            misses.sort_unstable();
            misses.dedup();
            misses.sort_unstable_by(|&left, &right| {
                counts[right].cmp(&counts[left]).then(left.cmp(&right))
            });
        }
        let need = misses.len();
        let blocks = &self.host_block[l];
        let mut worst: Vec<usize> = Vec::with_capacity(need);
        for expert in 0..experts {
            if self.ledger.tier(layer, expert as u32)? != Tier::Host {
                continue;
            }
            if reserved.contains(&blocks[expert]) {
                continue;
            }
            let pos = worst
                .binary_search_by(|&cur| counts[cur].cmp(&counts[expert]).then(expert.cmp(&cur)))
                .unwrap_or_else(|idx| idx);
            if pos < need {
                if worst.len() == need {
                    worst.pop();
                }
                worst.insert(pos, expert);
            }
        }
        let mut planned = Vec::with_capacity(worst.len());
        for (miss, victim) in misses.into_iter().zip(worst) {
            if !prefill_rank_beats(counts, miss, victim) {
                break;
            }
            let block = blocks[victim];
            ensure!(
                block != NO_BLOCK,
                "host expert {victim} of layer {layer} has no block"
            );
            planned.push(PlannedAdmit {
                layer,
                expert: miss as u32,
                victim: victim as u32,
                block,
            });
        }
        Ok(planned)
    }

    /// Records one planned admission on the ledger after its host block has been filled.
    pub fn commit_host_admit(&mut self, admit: PlannedAdmit) -> Result<()> {
        ensure!(
            self.prefill_rank.is_some(),
            "host admission before the prefill rank is frozen"
        );
        ensure!(
            !self.prefill_open,
            "host admission while prefill is accumulating"
        );
        ensure!(
            admit.layer < self.geometry.layers
                && admit.expert < self.geometry.experts
                && admit.victim < self.geometry.experts,
            "host admission outside the geometry"
        );
        let l = admit.layer as usize;
        ensure!(
            self.capacity.slots_per_layer[l] == 0,
            "resident layer {} does not take a host admission",
            admit.layer
        );
        let block = self.host_block[l][admit.victim as usize];
        ensure!(
            block == admit.block && block != NO_BLOCK,
            "host admission block {} differs from victim block {block}",
            admit.block
        );
        ensure!(
            self.host_block[l][admit.expert as usize] == NO_BLOCK,
            "host admission target expert {} of layer {} already holds a host block",
            admit.expert,
            admit.layer
        );
        self.ledger
            .replace_host(admit.layer, admit.expert, admit.victim)?;
        self.host_block[l][admit.victim as usize] = NO_BLOCK;
        self.host_block[l][admit.expert as usize] = block;
        #[cfg(test)]
        {
            self.admit_copies = self
                .admit_copies
                .checked_add(1)
                .context("host admission count overflow")?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn set_host_admit(&mut self, enabled: bool) {
        self.host_admit = enabled;
    }

    #[cfg(test)]
    pub fn admit_copies(&self) -> u64 {
        self.admit_copies
    }

    fn validate_released(&self) -> Result<()> {
        for released in &self.released {
            ensure!(
                released.event.is_some(),
                "released block {} has no copy event on slot {}",
                released.block,
                released.slot
            );
        }
        Ok(())
    }

    fn drain_released(&mut self) -> Result<()> {
        self.validate_released()?;
        for released in &self.released {
            self.free_blocks.push_back(FreeBlock {
                id: released.block,
                wait: released.event,
            });
        }
        self.released.clear();
        Ok(())
    }

    fn pool_block(&mut self) -> Result<FreeBlock> {
        self.free_blocks
            .pop_front()
            .context("free host block missing from the pool")
    }

    pub fn ledger(&self) -> &TierLedger {
        &self.ledger
    }

    /// Published generation of an expert; 0 means not resident through this runtime.
    pub fn generation(&self, layer: u32, expert: u32) -> Result<u64> {
        ensure!(
            layer < self.geometry.layers && expert < self.geometry.experts,
            "expert {expert} of layer {layer} outside the geometry"
        );
        Ok(self.generation[layer as usize][expert as usize])
    }

    pub fn host_block(&self, layer: u32, expert: u32) -> Result<u32> {
        ensure!(
            layer < self.geometry.layers && expert < self.geometry.experts,
            "expert {expert} of layer {layer} outside the geometry"
        );
        Ok(self.host_block[layer as usize][expert as usize])
    }

    #[cfg(any(test, feature = "cuda", feature = "rocm"))]
    pub(crate) fn dispatch_with_host_blocks(
        &mut self,
        layer: u32,
        routes: &[Route],
    ) -> Result<(&Dispatch, &[u32])> {
        self.dispatch(layer, routes)?;
        let index = layer as usize;
        Ok((&self.dispatches[index], &self.host_block[index]))
    }

    pub fn free_host_blocks(&self) -> u32 {
        u32::try_from(self.free_blocks.len()).expect("free host block count fits u32")
    }

    /// Enables inclusive read-only host backing (0-D2H GPU eviction and Host-LRU disk refills).
    pub fn enable_inclusive_host(&mut self) {
        self.ledger.enable_inclusive_host();
    }

    fn lru_move_to_tail(&mut self, block: u32) {
        if block == self.lru_tail || block == NO_BLOCK {
            return;
        }
        let idx = block as usize;
        let prev = self.lru_prev[idx];
        let next = self.lru_next[idx];
        if prev != NO_BLOCK {
            self.lru_next[prev as usize] = next;
        } else {
            self.lru_head = next;
        }
        if next != NO_BLOCK {
            self.lru_prev[next as usize] = prev;
        }
        let old_tail = self.lru_tail;
        self.lru_prev[idx] = old_tail;
        self.lru_next[idx] = NO_BLOCK;
        if old_tail != NO_BLOCK {
            self.lru_next[old_tail as usize] = block;
        } else {
            self.lru_head = block;
        }
        self.lru_tail = block;
    }

    /// Plans one bounded cohort layer-step without mutating tier membership.
    /// Admits at most `slots_per_layer - gpu_hits` highest-recency misses into unrouted GPU slots
    /// (0 D2H); overflow or zero-slot misses return in `bypassed` for staging-wave execution.
    pub fn plan_cohort(&mut self, layer: u32, unique: &[u32], decay: f64) -> Result<CohortStep> {
        ensure!(
            self.ledger.has_inclusive_host(),
            "cohort resolve requires inclusive host mode"
        );
        ensure!(
            layer < self.geometry.layers,
            "expert layer {layer} outside {}",
            self.geometry.layers
        );
        ensure!(
            decay.is_finite() && (0.0..=1.0).contains(&decay),
            "invalid cohort decay {decay}"
        );
        ensure!(
            unique.windows(2).all(|w| w[0] < w[1]),
            "cohort experts must be strictly ascending"
        );
        for &expert in unique {
            ensure!(
                expert < self.geometry.experts,
                "cohort expert {expert} of layer {layer} outside {}",
                self.geometry.experts
            );
        }
        ensure!(
            self.ledger.empty_slot(layer)?.is_none(),
            "layer {layer} has an empty slot"
        );
        self.step_tick = self
            .step_tick
            .checked_add(1)
            .context("cohort step tick overflow")?;
        let tick = self.step_tick;
        let l = layer as usize;
        let has_slots = self.capacity.slots_per_layer[l] > 0;
        if has_slots {
            for score in &mut self.scores[l] {
                *score *= decay;
            }
        }
        let t_epoch = next_epoch(&mut self.target_epoch, &mut self.target_mask);
        let res_epoch = next_epoch(&mut self.host_reserved_tick, &mut self.host_reserved_epoch);
        let mut gpu_hits = 0u32;
        self.candidates.clear();
        for &expert in unique {
            let e = expert as usize;
            self.target_mask[e] = t_epoch;
            if has_slots {
                self.scores[l][e] += 1.0;
                self.last_used[l][e] = tick;
            }
            let block = self.host_block[l][e];
            if block != NO_BLOCK {
                self.lru_move_to_tail(block);
            }
            match self.ledger.tier(layer, expert)? {
                Tier::Gpu => gpu_hits += 1,
                Tier::Host => {
                    ensure!(
                        block != NO_BLOCK,
                        "host expert {expert} of layer {layer} has no block"
                    );
                    self.host_reserved_epoch[block as usize] = res_epoch;
                    self.candidates.push(expert);
                }
                Tier::Disk => self.candidates.push(expert),
            }
        }
        if self.candidates.is_empty() {
            return Ok(CohortStep {
                gpu_hits,
                host_fills: Vec::new(),
                admitted: Vec::new(),
                bypassed: Vec::new(),
            });
        }
        self.select_cohort_transfers(layer, t_epoch, res_epoch, gpu_hits)
    }

    fn select_cohort_transfers(
        &mut self,
        layer: u32,
        t_epoch: u32,
        res_epoch: u32,
        gpu_hits: u32,
    ) -> Result<CohortStep> {
        let l = layer as usize;
        let has_slots = self.capacity.slots_per_layer[l] > 0;
        self.victims.clear();
        if has_slots {
            for expert in 0..self.geometry.experts {
                if self.target_mask[expert as usize] != t_epoch
                    && self.ledger.tier(layer, expert)? == Tier::Gpu
                {
                    self.victims.push(expert);
                }
            }
            let scores = &self.scores[l];
            let used = &self.last_used[l];
            self.victims.sort_unstable_by(|&a, &b| {
                scores[a as usize]
                    .total_cmp(&scores[b as usize])
                    .then(used[a as usize].cmp(&used[b as usize]))
                    .then(a.cmp(&b))
            });
            self.candidates.sort_unstable_by(|&a, &b| {
                scores[b as usize]
                    .total_cmp(&scores[a as usize])
                    .then(used[b as usize].cmp(&used[a as usize]))
                    .then(a.cmp(&b))
            });
        }
        let mut lru_cursor = self.lru_head;
        let mut host_fills = Vec::new();
        let mut admitted = Vec::with_capacity(self.victims.len().min(self.candidates.len()));
        let mut bypassed = Vec::new();
        let mut scratch_admits = 0u32;
        let scratch_cap = self.capacity.spare_blocks;
        for index in 0..self.candidates.len() {
            let expert = self.candidates[index];
            let source = match self.ledger.tier(layer, expert)? {
                Tier::Host => CohortSource::Host(self.host_block[l][expert as usize]),
                Tier::Disk => {
                    while lru_cursor != NO_BLOCK
                        && self.host_reserved_epoch[lru_cursor as usize] == res_epoch
                    {
                        lru_cursor = self.lru_next[lru_cursor as usize];
                    }
                    if lru_cursor != NO_BLOCK {
                        let block = lru_cursor;
                        lru_cursor = self.lru_next[block as usize];
                        self.host_reserved_epoch[block as usize] = res_epoch;
                        let (victim_layer, victim_expert) = self.lru_owner[block as usize];
                        host_fills.push(CohortHostFill {
                            layer,
                            expert,
                            victim_layer,
                            victim_expert,
                            block,
                        });
                        CohortSource::DiskToHost(block)
                    } else {
                        CohortSource::DiskScratch
                    }
                }
                Tier::Gpu => unreachable!("cohort candidate is not GPU resident"),
            };
            let scratch_ok = source != CohortSource::DiskScratch || scratch_admits < scratch_cap;
            if admitted.len() < self.victims.len() && scratch_ok {
                let victim = self.victims[admitted.len()];
                let slot = self.ledger.slot(layer, victim)?;
                if source == CohortSource::DiskScratch {
                    scratch_admits += 1;
                }
                admitted.push(CohortTransfer {
                    expert,
                    slot: Some(slot),
                    victim: Some(victim),
                    source,
                });
            } else {
                bypassed.push(CohortTransfer {
                    expert,
                    slot: None,
                    victim: None,
                    source,
                });
            }
        }
        Ok(CohortStep {
            gpu_hits,
            host_fills,
            admitted,
            bypassed,
        })
    }

    /// Commits one completed disk read into its reassigned inclusive host block.
    pub fn commit_cohort_host_fill(&mut self, fill: CohortHostFill) -> Result<()> {
        let block = fill.block as usize;
        ensure!(
            block < self.lru_owner.len(),
            "cohort host fill block {} outside {}",
            fill.block,
            self.lru_owner.len()
        );
        ensure!(
            self.lru_owner[block] == (fill.victim_layer, fill.victim_expert),
            "cohort host block {} owner {:?} differs from victim ({},{})",
            fill.block,
            self.lru_owner[block],
            fill.victim_layer,
            fill.victim_expert
        );
        self.ledger.replace_host_inclusive(
            fill.layer,
            fill.expert,
            fill.victim_layer,
            fill.victim_expert,
        )?;
        self.host_block[fill.victim_layer as usize][fill.victim_expert as usize] = NO_BLOCK;
        self.host_block[fill.layer as usize][fill.expert as usize] = fill.block;
        self.lru_owner[block] = (fill.layer, fill.expert);
        self.lru_move_to_tail(fill.block);
        Ok(())
    }

    /// Commits GPU slot promotions after their H2D uploads are scheduled.
    pub fn commit_cohort_gpu_admits(
        &mut self,
        layer: u32,
        admitted: &[CohortTransfer],
    ) -> Result<()> {
        let l = layer as usize;
        for transfer in admitted {
            let victim = transfer
                .victim
                .context("cohort admitted transfer missing victim")?;
            let expected_slot = transfer
                .slot
                .context("cohort admitted transfer missing slot")?;
            let slot = self
                .ledger
                .admit_inclusive_gpu(layer, transfer.expert, victim)?;
            ensure!(
                slot == expected_slot,
                "cohort admitted slot {slot} differs from planned {expected_slot}"
            );
            self.generation[l][victim as usize] = 0;
            self.next_generation += 1;
            self.generation[l][transfer.expert as usize] = self.next_generation;
        }
        Ok(())
    }

    /// Plans and commits one bounded cohort layer-step using `COHORT_F_DECAY`.
    pub fn resolve_cohort(&mut self, layer: u32, unique: &[u32]) -> Result<CohortStep> {
        let step = self.plan_cohort(layer, unique, COHORT_F_DECAY)?;
        for &fill in &step.host_fills {
            self.commit_cohort_host_fill(fill)?;
        }
        self.commit_cohort_gpu_admits(layer, &step.admitted)?;
        Ok(step)
    }
}

fn prefill_rank_beats(counts: &[u32], miss: usize, victim: usize) -> bool {
    let (left, right) = (counts[miss], counts[victim]);
    left > right || (left == right && miss < victim)
}

/// Replays decode admissions from recorded route ids. GPU banks stay the id-ordered initial set.
/// The host set starts at `host_fill_order` and changes only by this admission rule.
pub fn replay_admit_on_miss(
    geometry: &ExpertGeometry,
    capacity: &Capacity,
    prefill: &[Vec<(u32, u32)>],
    decode: &[Vec<(u32, u32)>],
) -> Result<AdmitReplay> {
    let layers = geometry.layers as usize;
    let experts = geometry.experts as usize;
    let top_k = geometry.top_k as usize;
    ensure!(
        layers > 0
            && experts > 0
            && top_k > 0
            && capacity.slots_per_layer.len() == layers
            && capacity.gpu0_layers <= geometry.layers
            && !decode.is_empty()
            && decode.len() <= 64
            && capacity.slot_bytes().is_multiple_of(64),
        "admit replay shape layers={layers} experts={experts} steps={}",
        decode.len()
    );
    let width = layers
        .checked_mul(top_k)
        .context("admit replay route width overflow")?;
    let frequency = vec![vec![1.0f64; experts]; layers];
    let initial = initial_residency(&frequency, &capacity.slots_per_layer, geometry)?;
    let mut gpu = vec![vec![false; experts]; layers];
    for (layer, set) in initial.iter().enumerate() {
        for &expert in set {
            gpu[layer][expert as usize] = true;
        }
    }
    let peer_complete = capacity.slots_per_layer[capacity.gpu0_layers as usize..]
        .iter()
        .all(|&slots| slots == geometry.experts);
    let routed = u64::from(geometry.layers) * u64::from(geometry.experts);
    let swappable = u64::from(capacity.gpu0_layers) * u64::from(geometry.experts);
    let full_backed = u64::from(capacity.host_blocks) == routed
        || (peer_complete && u64::from(capacity.host_blocks) == swappable);
    let non_gpu: usize = (0..layers).map(|l| experts - initial[l].len()).sum();
    let order = host_fill_order(
        &initial,
        geometry,
        capacity.gpu0_layers,
        peer_complete,
        capacity.host_blocks,
    );
    let expected_order = if full_backed {
        capacity.host_blocks as usize
    } else {
        (capacity.host_blocks as usize).min(non_gpu)
    };
    ensure!(
        order.len() == expected_order,
        "host fill {} differs from expected {expected_order}",
        order.len()
    );
    let mut host = vec![vec![false; experts]; layers];
    for &(layer, expert) in &order {
        if gpu[layer as usize][expert as usize] {
            ensure!(
                full_backed,
                "host fill pair ({layer},{expert}) is GPU resident"
            );
            continue;
        }
        host[layer as usize][expert as usize] = true;
    }
    let mut counts = vec![vec![0u32; experts]; layers];
    for token in prefill {
        ensure!(token.len() == width, "prefill token width {}", token.len());
        for (index, &(layer, expert)) in token.iter().enumerate() {
            let layer_i = layer as usize;
            let expert_i = expert as usize;
            ensure!(
                layer_i == index / top_k && expert_i < experts,
                "prefill route ({layer},{expert}) outside the token order"
            );
            counts[layer_i][expert_i] = counts[layer_i][expert_i]
                .checked_add(1)
                .context("prefill route count overflow")?;
        }
    }
    let mut freq = host.clone();
    for layer in 0..layers {
        let kept = host[layer].iter().filter(|&&on| on).count();
        let mut ranked: Vec<usize> = (0..experts).filter(|&expert| !gpu[layer][expert]).collect();
        let row = &counts[layer];
        ranked.sort_by(|&left, &right| row[right].cmp(&row[left]).then(left.cmp(&right)));
        freq[layer].fill(false);
        for expert in ranked.into_iter().take(kept) {
            freq[layer][expert] = true;
        }
    }
    let mut held_host = 0u64;
    let mut id_host_hits = 0u64;
    let mut gpu_hits = 0u64;
    for token in decode {
        ensure!(token.len() == width, "decode token width {}", token.len());
        for (index, &(layer, expert)) in token.iter().enumerate() {
            let layer_i = layer as usize;
            let expert_i = expert as usize;
            ensure!(
                layer_i == index / top_k && expert_i < experts,
                "decode route ({layer},{expert}) outside the token order"
            );
            if gpu[layer_i][expert_i] {
                gpu_hits += 1;
            } else if freq[layer_i][expert_i] {
                held_host += 1;
            }
            if !gpu[layer_i][expert_i] && host[layer_i][expert_i] {
                id_host_hits += 1;
            }
        }
    }
    let selections = decode.len() as u64 * width as u64;
    let mut host_hits = 0u64;
    let mut file_hits = 0u64;
    let mut file_experts = 0u64;
    let mut admissions = 0u64;
    let mut layer_hits = vec![0u32; layers];
    let mut ramp_host = [0u64; 8];
    let mut ramp_file = [0u64; 8];
    let mut ramp_admit = [0u64; 8];
    let mut max_layer_admits = 0u32;
    let mut converged = None;
    for (step, token) in decode.iter().enumerate() {
        let bucket = step / 8;
        let mut misses = vec![Vec::new(); layers];
        for &(layer, expert) in token {
            let layer_i = layer as usize;
            let expert_i = expert as usize;
            if gpu[layer_i][expert_i] {
                continue;
            }
            if host[layer_i][expert_i] {
                host_hits += 1;
                layer_hits[layer_i] += 1;
                ramp_host[bucket] += 1;
            } else {
                file_hits += 1;
                ramp_file[bucket] += 1;
                if !misses[layer_i].contains(&expert_i) {
                    misses[layer_i].push(expert_i);
                }
            }
        }
        for layer in 0..layers {
            file_experts += misses[layer].len() as u64;
            if capacity.slots_per_layer[layer] != 0 {
                continue;
            }
            let row = &counts[layer];
            misses[layer]
                .sort_by(|&left, &right| row[right].cmp(&row[left]).then(left.cmp(&right)));
            let mut layer_admits = 0u32;
            for miss in misses[layer].iter().copied() {
                let victim = (0..experts)
                    .filter(|&expert| host[layer][expert])
                    .min_by(|&left, &right| row[left].cmp(&row[right]).then(right.cmp(&left)));
                let Some(victim) = victim else {
                    break;
                };
                if !prefill_rank_beats(row, miss, victim) {
                    break;
                }
                host[layer][victim] = false;
                host[layer][miss] = true;
                admissions += 1;
                ramp_admit[bucket] += 1;
                layer_admits += 1;
            }
            max_layer_admits = max_layer_admits.max(layer_admits);
        }
        if converged.is_none()
            && (0..layers)
                .all(|layer| capacity.slots_per_layer[layer] != 0 || host[layer] == freq[layer])
        {
            converged = Some(u32::try_from(step + 1).context("converged step exceeds u32")?);
        }
    }
    for (layer, row) in host.iter().enumerate() {
        let kept = row.iter().filter(|&&on| on).count();
        let initial_kept = order
            .iter()
            .filter(|&&(host_layer, host_expert)| {
                host_layer as usize == layer && !gpu[layer][host_expert as usize]
            })
            .count();
        ensure!(
            kept == initial_kept,
            "admit replay width drift layer={layer} kept={kept} initial={initial_kept}"
        );
    }
    ensure!(
        gpu_hits + host_hits + file_hits == selections
            && ramp_host.iter().sum::<u64>() == host_hits
            && ramp_file.iter().sum::<u64>() == file_hits
            && ramp_admit.iter().sum::<u64>() == admissions
            && admissions <= file_experts
            && file_experts <= file_hits
            && max_layer_admits <= geometry.top_k,
        "admit replay partition gpu={gpu_hits} host={host_hits} file={file_hits} experts={file_experts} admissions={admissions}"
    );
    let slot_bytes = capacity.slot_bytes();
    let steps = u64::try_from(decode.len())?;
    Ok(AdmitReplay {
        gpu_hits,
        host_hits,
        file_hits,
        file_experts,
        admissions,
        copy_bytes: admissions
            .checked_mul(slot_bytes)
            .context("admit copy bytes")?,
        file_bytes: file_hits
            .checked_mul(slot_bytes)
            .context("admit file bytes")?,
        file_per_token: file_hits
            .checked_mul(slot_bytes)
            .context("admit file rate")?
            / steps,
        held_host,
        held_file: selections - gpu_hits - held_host,
        id_host: id_host_hits,
        id_file: selections - gpu_hits - id_host_hits,
        layer_host_min: layer_hits.iter().copied().min().unwrap_or(0),
        layer_host_max: layer_hits.iter().copied().max().unwrap_or(0),
        converged_step: converged,
        ramp_host,
        ramp_file,
        ramp_admit,
        max_layer_admits,
    })
}

#[cfg(test)]
pub(crate) fn assert_frozen_admit(
    arch: &crate::backend::setup::DeviceArchitecture,
    prompt: &str,
    replay: &AdmitReplay,
) -> Result<()> {
    use crate::backend::setup::DeviceArchitecture::Cuda;
    let frozen = match (arch, prompt) {
        (Cuda(89), "r2") => FrozenAdmit {
            gpu: 0,
            host: 10757,
            file: 10747,
            file_experts: 10747,
            admissions: 2258,
            copy_bytes: 56_838_303_744,
            file_bytes: 270_523_140_096,
            file_per_token: 4_226_924_064,
            held_host: 10425,
            held_file: 11079,
            id_host: 2914,
            id_file: 18590,
            layer_host_min: 119,
            layer_host_max: 329,
            ramp_host: [1237, 1622, 1401, 1582, 1537, 1196, 969, 1213],
            ramp_file: [1451, 1066, 1287, 1106, 1151, 1492, 1719, 1475],
            ramp_admit: [1205, 364, 264, 109, 131, 105, 46, 34],
        },
        // 2026-12-12: sm_121 chunk-4 device record frozen from base main 07d29df68
        // (2535/2688 router margins < 0.5 BF16 ULP, 2662/2688 < 1 BF16 ULP).
        (Cuda(121), "r2") => FrozenAdmit {
            gpu: 0,
            host: 10764,
            file: 10740,
            file_experts: 10740,
            admissions: 2273,
            copy_bytes: 57_215_883_264,
            file_bytes: 270_346_936_320,
            file_per_token: 4_224_170_880,
            held_host: 10437,
            held_file: 11067,
            id_host: 2908,
            id_file: 18596,
            layer_host_min: 119,
            layer_host_max: 324,
            ramp_host: [1238, 1618, 1406, 1595, 1511, 1193, 979, 1224],
            ramp_file: [1450, 1070, 1282, 1093, 1177, 1495, 1709, 1464],
            ramp_admit: [1207, 371, 255, 110, 136, 114, 43, 37],
        },
        _ => anyhow::bail!("no frozen admit replay table for {arch:?} prompt {prompt}"),
    };
    ensure!(
        replay.gpu_hits == frozen.gpu
            && replay.host_hits == frozen.host
            && replay.file_hits == frozen.file
            && replay.file_experts == frozen.file_experts
            && replay.admissions == frozen.admissions
            && replay.copy_bytes == frozen.copy_bytes
            && replay.file_bytes == frozen.file_bytes
            && replay.file_per_token == frozen.file_per_token
            && replay.held_host == frozen.held_host
            && replay.held_file == frozen.held_file
            && replay.id_host == frozen.id_host
            && replay.id_file == frozen.id_file
            && replay.layer_host_min == frozen.layer_host_min
            && replay.layer_host_max == frozen.layer_host_max
            && replay.converged_step.is_none()
            && replay.ramp_host == frozen.ramp_host
            && replay.ramp_file == frozen.ramp_file
            && replay.ramp_admit == frozen.ramp_admit,
        "admit replay {arch:?} {prompt} gpu={} host={} file={} experts={} admissions={} copy_bytes={} file_bytes={} file_per_token={} held_host={} held_file={} id_host={} id_file={} layer_host={}..{} converged={:?} ramp_host={:?} ramp_file={:?} ramp_admit={:?}",
        replay.gpu_hits,
        replay.host_hits,
        replay.file_hits,
        replay.file_experts,
        replay.admissions,
        replay.copy_bytes,
        replay.file_bytes,
        replay.file_per_token,
        replay.held_host,
        replay.held_file,
        replay.id_host,
        replay.id_file,
        replay.layer_host_min,
        replay.layer_host_max,
        replay.converged_step,
        replay.ramp_host,
        replay.ramp_file,
        replay.ramp_admit
    );
    Ok(())
}

#[cfg(test)]
pub(crate) fn perturb_router_row(
    grouped: &[Vec<(u32, u32)>],
    step: usize,
    experts: u32,
) -> Result<Vec<Vec<(u32, u32)>>> {
    ensure!(
        step < grouped.len() && experts > 1,
        "router perturbation step {step} out of range for len {} experts {experts}",
        grouped.len()
    );
    let mut out = grouped.to_vec();
    for (_, expert) in &mut out[step] {
        *expert = (*expert + 1) % experts;
    }
    Ok(out)
}

#[cfg(test)]
struct FrozenAdmit {
    gpu: u64,
    host: u64,
    file: u64,
    file_experts: u64,
    admissions: u64,
    copy_bytes: u64,
    file_bytes: u64,
    file_per_token: u64,
    held_host: u64,
    held_file: u64,
    id_host: u64,
    id_file: u64,
    layer_host_min: u32,
    layer_host_max: u32,
    ramp_host: [u64; 8],
    ramp_file: [u64; 8],
    ramp_admit: [u64; 8],
}

#[cfg(test)]
pub(crate) mod tests;
