//! Decode residency runtime: host-tier load, request-boundary moves, dispatch, admission and
//! device-side slot events.
use crate::cpu::expert_ffn::Assignment;
use crate::experts::arena::{HostBlocks, SlotEvents, SlotLayout};
use crate::experts::catalogue::{ExpertCatalogue, ExpertGeometry};
use crate::experts::disk::DiskReader;
use crate::experts::plan::{
    Admission, Borrow, Capacity, F_DECAY, THETA_MIN, Tier, TierLedger, initial_residency,
    seed_scores,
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
        self.plan_streamed_admits_inner(layer, reserved, false)
    }

    #[cfg(test)]
    fn plan_streamed_admits_ignoring_reserve(
        &self,
        layer: u32,
        reserved: &[u32],
    ) -> Result<Vec<PlannedAdmit>> {
        self.plan_streamed_admits_inner(layer, reserved, true)
    }

    fn plan_streamed_admits_inner(
        &self,
        layer: u32,
        reserved: &[u32],
        ignore_reserve: bool,
    ) -> Result<Vec<PlannedAdmit>> {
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
            if !ignore_reserve && reserved.contains(&blocks[expert]) {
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
            if ignore_reserve && reserved.contains(&blocks[victim]) {
                anyhow::bail!(
                    "reserved host source: layer {layer} expert {victim} block {}",
                    blocks[victim]
                );
            }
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
        if converged.is_none() && host == freq {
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

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn assert_frozen_admit(prompt: &str, replay: &AdmitReplay) -> Result<()> {
    let frozen = match prompt {
        "r2" => FrozenAdmit {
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
        "domain2" => FrozenAdmit {
            gpu: 494,
            host: 11159,
            file: 3707,
            file_experts: 3707,
            admissions: 2271,
            copy_bytes: 42_696_253_440,
            file_bytes: 69_693_972_480,
            file_per_token: 1_088_968_320,
            held_host: 11273,
            held_file: 3593,
            id_host: 2294,
            id_file: 12572,
            layer_host_min: 185,
            layer_host_max: 331,
            ramp_host: [1006, 1377, 1379, 1504, 1417, 1502, 1464, 1510],
            ramp_file: [859, 481, 476, 363, 450, 354, 389, 335],
            ramp_admit: [812, 389, 334, 213, 179, 129, 134, 81],
        },
        "f6" => FrozenAdmit {
            gpu: 698,
            host: 10293,
            file: 4369,
            file_experts: 4369,
            admissions: 2430,
            copy_bytes: 45_685_555_200,
            file_bytes: 82_139_996_160,
            file_per_token: 1_283_437_440,
            held_host: 10814,
            held_file: 3848,
            id_host: 2125,
            id_file: 12537,
            layer_host_min: 187,
            layer_host_max: 313,
            ramp_host: [935, 1332, 1449, 1425, 1299, 1182, 1313, 1358],
            ramp_file: [905, 509, 400, 427, 499, 656, 521, 452],
            ramp_admit: [877, 422, 277, 243, 253, 170, 107, 81],
        },
        _ => anyhow::bail!("admit replay prompt {prompt}"),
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
        "admit replay {prompt} gpu={} host={} file={} experts={} admissions={} copy_bytes={} file_bytes={} file_per_token={} held_host={} held_file={} id_host={} id_file={} layer_host={}..{} converged={:?} ramp_host={:?} ramp_file={:?} ramp_admit={:?}",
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

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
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
pub(crate) mod tests {
    use super::*;
    use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
    use crate::experts::plan::{PlanInputs, Reserves, ServiceCell, ServiceTable, capacity};
    use std::path::{Path, PathBuf};

    fn geometry() -> ExpertGeometry {
        ExpertGeometry {
            first_layer: 0,
            layers: 2,
            experts: 8,
            hidden: 8,
            intermediate: 4,
            top_k: 2,
        }
    }

    fn three_layers() -> ExpertGeometry {
        ExpertGeometry {
            first_layer: 0,
            layers: 3,
            experts: 8,
            hidden: 8,
            intermediate: 4,
            top_k: 2,
        }
    }

    fn service() -> ServiceTable {
        ServiceTable::new(
            "test",
            vec![
                ServiceCell {
                    workers: 1,
                    rows: 1,
                    experts: 1,
                    seconds: 0.001,
                },
                ServiceCell {
                    workers: 1,
                    rows: 1,
                    experts: 2,
                    seconds: 0.002,
                },
            ],
        )
        .unwrap()
    }

    fn reserves() -> Reserves {
        Reserves {
            device_fixed_bytes: 1_000,
            host_fixed_bytes: 100,
            residual_row_bytes: 16,
            normalized_row_bytes: 16,
            contribution_row_bytes: 32,
            done_row_bytes: 8,
            route_row_bytes: 40,
            prefill_staging_slots: 0,
            disk_ring_slots: 1,
        }
    }

    fn frequency() -> Vec<Vec<f64>> {
        vec![vec![1.0; 8]; 2]
    }

    fn entry(role: &str, shape: Vec<usize>, start: u64, len: u64) -> TensorEntry {
        TensorEntry {
            dtype: safetensors::Dtype::BF16,
            shape,
            shard: "shard-0.safetensors".into(),
            bytes: len as usize,
            load: true,
            data_start: 0,
            data_offsets: [start, start + len],
            scope: TensorScope::Text,
            layer: None,
            role: role.into(),
            scale_name: None,
            quant: None,
            swap_halves: false,
        }
    }

    fn manifest(geometry: ExpertGeometry) -> TensorManifest {
        let experts = u64::from(geometry.experts);
        let gate_up =
            experts * u64::from(geometry.intermediate) * u64::from(geometry.hidden) * 2 * 2;
        let down = experts * u64::from(geometry.hidden) * u64::from(geometry.intermediate) * 2;
        let mut entries = std::collections::BTreeMap::new();
        for layer in 0..geometry.layers {
            let base = u64::from(layer) * (gate_up + down);
            entries.insert(
                format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj"),
                entry(
                    "mlp.experts.gate_up_proj",
                    vec![
                        geometry.experts as usize,
                        2 * geometry.intermediate as usize,
                        geometry.hidden as usize,
                    ],
                    base,
                    gate_up,
                ),
            );
            entries.insert(
                format!("model.language_model.layers.{layer}.mlp.experts.down_proj"),
                entry(
                    "mlp.experts.down_proj",
                    vec![
                        geometry.experts as usize,
                        geometry.hidden as usize,
                        geometry.intermediate as usize,
                    ],
                    base + gate_up,
                    down,
                ),
            );
        }
        TensorManifest {
            entries,
            resident_bytes: 0,
        }
    }

    fn pattern(bytes: usize) -> Vec<u8> {
        (0..bytes)
            .map(|i| ((i * 37 + i / 251) % 256) as u8)
            .collect()
    }

    pub(crate) struct TempDir(PathBuf);

    impl TempDir {
        pub(crate) fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_dir(tag: &str) -> Result<TempDir> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "flyingfish-runtime-{}-{}-{}",
            std::process::id(),
            tag,
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(TempDir(dir))
    }

    pub(crate) fn staged(geometry: ExpertGeometry) -> Result<(TempDir, ExpertCatalogue)> {
        let dir = temp_dir("ranges")?;
        let manifest = manifest(geometry);
        let mut bytes = 0usize;
        for entry in manifest.entries.values() {
            bytes = bytes.max(entry.data_offsets[1] as usize);
        }
        std::fs::write(dir.path().join("shard-0.safetensors"), pattern(bytes))?;
        let catalogue = ExpertCatalogue::from_manifest(
            &manifest,
            geometry,
            crate::model_spec::ExpertFormat::Bf16,
        )?;
        Ok((dir, catalogue))
    }

    fn bf16_layout(geometry: &ExpertGeometry) -> Result<crate::experts::catalogue::ExpertLayout> {
        crate::experts::catalogue::ExpertLayout::new(
            crate::model_spec::ExpertFormat::Bf16,
            geometry,
        )
    }

    fn slots(geometry: ExpertGeometry) -> Result<u32> {
        geometry
            .layers
            .checked_mul(2)
            .context("slot count overflow")
    }

    fn build_full(
        geometry: ExpertGeometry,
        host_blocks: u32,
        cap: u32,
    ) -> Result<(Residency, LoadReport, Arc<HostBlocks>, TempDir)> {
        let reserves = reserves();
        let service = service();
        let layout = bf16_layout(&geometry)?;
        let slot = layout.slot_bytes();
        let inputs = PlanInputs {
            geometry,
            layout,
            device_free_bytes: reserves.persistent_bytes(slot)?
                + u64::from(slots(geometry)?) * slot,
            host_available_bytes: reserves.host_bytes(slot)? + u64::from(host_blocks + cap) * slot,
            h2d_bytes_per_second: 1e9,
            d2h_bytes_per_second: 1e9,
            copy_engines: 2,
            disk_readers: 1,
            host_registration_bytes: u64::MAX,
            service: &service,
            reserves: &reserves,
            span_rows: 4,
            wave_rows: 2,
        };
        let capacity = capacity(&inputs, cap)?;
        assert_eq!(capacity.host_blocks, host_blocks);
        let admission = Admission {
            budget_bytes_per_token: slot * u64::from(cap),
        };
        let host = HostBlocks::new(
            host_blocks + capacity.spare_blocks,
            usize::try_from(slot / 2)?,
        )?;
        let (dir, catalogue) = staged(geometry)?;
        let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
        let frequency = vec![vec![1.0; 8]; geometry.layers as usize];
        let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
        let (residency, report) = Residency::load(LoadInputs {
            geometry,
            capacity,
            admission,
            max_rows: 8,
            initial: &initial,
            host: Some(&host),
            catalogue: &catalogue,
            reader: &reader,
        })?;
        Ok((residency, report, host, dir))
    }

    fn build(host_blocks: u32, cap: u32) -> Result<Residency> {
        let (mut residency, _, _, _) = build_full(geometry(), host_blocks, cap)?;
        residency.begin_request(&frequency())?;
        Ok(residency)
    }

    fn route(row: u32, choice: u32, expert: u32) -> Route {
        Route {
            row,
            choice,
            expert,
            weight: 1.0,
        }
    }

    #[test]
    fn layers_without_resident_slots_lease_their_routes_and_keep_their_tiers() -> Result<()> {
        let geometry = three_layers();
        let layout = bf16_layout(&geometry)?;
        let slot = layout.slot_bytes();
        let (capacity, admission) =
            crate::experts::plan::staging_capacity(geometry, layout, 1, 4 * slot, 40 * slot, 2)?;
        assert_eq!(capacity.slots_per_layer, vec![2, 0, 0]);
        assert_eq!(capacity.prefill_staging_slots, 2);
        let host = HostBlocks::new(
            capacity.host_blocks + capacity.spare_blocks,
            usize::try_from(slot / 2)?,
        )?;
        let (dir, catalogue) = staged(geometry)?;
        let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
        let frequency = vec![vec![1.0; 8]; 3];
        let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
        assert_eq!(initial[1], Vec::<u32>::new());
        let (mut residency, _) = Residency::load(LoadInputs {
            geometry,
            capacity,
            admission,
            max_rows: 8,
            initial: &initial,
            host: Some(&host),
            catalogue: &catalogue,
            reader: &reader,
        })?;
        residency.begin_request(&frequency)?;
        residency.begin_token()?;
        let routes = [route(0, 0, 3), route(0, 1, 5)];
        let tiers: Vec<_> = [3u32, 5]
            .iter()
            .map(|&expert| residency.ledger().tier(1, expert))
            .collect::<Result<_>>()?;
        assert!(tiers.iter().all(|&tier| tier != Tier::Gpu));
        residency.dispatch(1, &routes)?;
        assert!(residency.lease(0, &[3], 2).is_err());
        let leased = residency.lease(1, &[5, 3, 5], 2)?;
        assert_eq!(leased.iter().map(|l| l.expert).collect::<Vec<_>>(), [3, 5]);
        assert!(leased[0].generation < leased[1].generation);
        for (lease, &tier) in leased.iter().zip(&tiers) {
            assert_eq!(lease.source_block.is_some(), tier == Tier::Host);
            assert_eq!(residency.ledger().tier(1, lease.expert)?, tier);
            assert_eq!(residency.generation(1, lease.expert)?, lease.generation);
        }
        residency.dispatch(2, &[route(0, 0, 1), route(0, 1, 2), route(1, 2, 4)])?;
        assert!(residency.lease(2, &[1, 2, 4], 2).is_err());
        residency.capacity.prefill_staging_slots = 0;
        residency.capacity.device_expert_bytes -= 2 * slot;
        assert!(residency.lease(1, &[3, 5], 0).is_err());
        assert!(residency.lease(1, &[3, 5], 1).is_err());
        let borrowed = residency.lease(1, &[5, 3, 5], 2)?;
        assert_eq!(
            borrowed.iter().map(|v| v.expert).collect::<Vec<_>>(),
            [3, 5]
        );
        assert_eq!(residency.capacity.prefill_staging_slots, 0);
        for (lease, &tier) in borrowed.iter().zip(&tiers) {
            assert_eq!(lease.source_block.is_some(), tier == Tier::Host);
            assert_eq!(residency.ledger().tier(1, lease.expert)?, tier);
        }
        assert!(residency.finish_token()?.is_empty());
        Ok(())
    }

    #[test]
    fn fully_host_backed_pool_only_plan_loads_residency() -> Result<()> {
        let geometry = three_layers();
        let layout = bf16_layout(&geometry)?;
        let slot = layout.slot_bytes();
        let (capacity, admission) =
            crate::experts::plan::staging_capacity(geometry, layout, 1, 2 * slot, 40 * slot, 2)?;
        assert_eq!(capacity.slots_per_layer, vec![0, 0, 0]);
        assert_eq!(capacity.prefill_staging_slots, 2);
        assert_eq!(capacity.host_blocks, 24);
        assert_eq!(capacity.spare_blocks, 0);
        let host = HostBlocks::new(
            capacity.host_blocks + capacity.spare_blocks,
            usize::try_from(slot / 2)?,
        )?;
        let (dir, catalogue) = staged(geometry)?;
        let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
        let frequency = vec![vec![1.0; 8]; 3];
        let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
        let (residency, _) = Residency::load(LoadInputs {
            geometry,
            capacity,
            admission,
            max_rows: 8,
            initial: &initial,
            host: Some(&host),
            catalogue: &catalogue,
            reader: &reader,
        })?;
        assert_eq!(residency.ledger().tier(0, 0)?, Tier::Host);
        Ok(())
    }
    #[test]
    fn synchronous_host_swap_recycles_source_after_copy() -> Result<()> {
        let mut state = build(4, 1)?;
        for iteration in 0..8u64 {
            let expert = (0..8)
                .find(|&id| state.ledger().tier(0, id).is_ok_and(|t| t == Tier::Host))
                .context("host expert missing")?;
            state.begin_token()?;
            state.dispatch(0, &[route(0, 0, expert)])?;
            let moves = state.resolve(0, &[expert])?;
            assert_eq!(moves.len(), 1);
            assert_eq!(state.released.len(), 1);
            assert!(state.validate_released().is_err());
            state.record_copy(&[moves[0].slot], iteration + 1)?;
            state.finish_token()?;
        }
        Ok(())
    }

    fn set_scores(residency: &mut Residency, layer: usize, scores: [f64; 8]) {
        residency.scores[layer] = scores.to_vec();
    }

    fn host_swap(
        residency: &mut Residency,
        layer: usize,
        active: u32,
        candidate: u32,
        victim: u32,
        event: u64,
    ) -> Result<Published> {
        let mut scores = [0.0; 8];
        scores[active as usize] = 5.0;
        scores[candidate as usize] = 30.0;
        scores[victim as usize] = 1.0;
        set_scores(residency, layer, scores);
        residency.begin_token()?;
        residency.dispatch(layer as u32, &[route(0, 0, active), route(0, 1, candidate)])?;
        let published = residency.finish_token()?.to_vec();
        let entry = published[0];
        assert!(entry.from_host);
        assert_eq!((entry.expert, entry.victim), (candidate, victim));
        residency.record_copy(&[entry.slot], event)?;
        Ok(entry)
    }

    #[test]
    fn compact_host_weights_follow_sorted_unique_dispatch() -> Result<()> {
        let mut residency = build(6, 2)?;
        let host = (0..8)
            .filter(|&i| matches!(residency.ledger().tier(0, i), Ok(Tier::Host)))
            .collect::<Vec<_>>();
        assert!(host.len() >= 2);
        let a = host[0];
        let b = host[1];
        let blocks = [residency.host_block(0, a)?, residency.host_block(0, b)?];
        residency.begin_token()?;
        let (dispatch, physical) = residency.dispatch_with_host_blocks(
            0,
            &[
                route(0, 0, b),
                route(0, 1, 0),
                route(1, 2, b),
                route(1, 3, a),
            ],
        )?;
        assert_eq!(dispatch.host_experts, [a, b]);
        assert_eq!(
            dispatch
                .host_experts
                .iter()
                .map(|&id| physical[id as usize])
                .collect::<Vec<_>>(),
            blocks
        );
        assert_eq!(
            dispatch
                .host
                .iter()
                .map(|hit| hit.expert)
                .collect::<Vec<_>>(),
            [1, 1, 0]
        );
        Ok(())
    }

    #[test]
    fn load_fills_the_host_tier_interleaved_from_the_native_ranges() -> Result<()> {
        let (residency, report, host, _dir) = build_full(geometry(), 3, 2)?;
        let slot = bf16_layout(&geometry())?.slot_bytes();
        assert_eq!(report.host_bytes, 3 * slot);
        assert!(report.seconds.is_finite() && report.seconds >= 0.0);
        for layer in 0..2u32 {
            for expert in 0..2u32 {
                assert_eq!(residency.ledger().tier(layer, expert)?, Tier::Gpu);
            }
        }
        let bytes = pattern(3_072);
        for (layer, expert, block) in [(0u32, 2u32, 0u32), (1, 2, 1), (0, 3, 2)] {
            assert_eq!(residency.ledger().tier(layer, expert)?, Tier::Host);
            assert_eq!(residency.host_block(layer, expert)?, block);
            let lease = host.lease(&[block])?;
            let values = lease.read(block)?;
            let base = layer as usize * 1_536;
            let gate = base + expert as usize * 128;
            let down = base + 1_024 + expert as usize * 64;
            for (index, value) in values.iter().enumerate() {
                let byte = if index < 64 {
                    gate + index * 2
                } else {
                    down + (index - 64) * 2
                };
                assert_eq!(
                    value.to_bits(),
                    u16::from_le_bytes([bytes[byte], bytes[byte + 1]]),
                    "layer {layer} expert {expert} element {index}"
                );
            }
            drop(lease);
        }
        assert_eq!(residency.ledger().tier(1, 3)?, Tier::Disk);
        assert_eq!(residency.free_host_blocks(), 2, "the cap reserve is free");
        assert!(residency.ledger().check().is_ok());
        Ok(())
    }

    #[test]
    fn request_boundary_swaps_only_the_gpu_set() -> Result<()> {
        let mut residency = build(3, 2)?;
        residency.end_request()?;
        assert!(residency.begin_request(&frequency())?.is_empty());
        residency.end_request()?;
        let mut hot = frequency();
        hot[0][2] = 5.0;
        let moves = residency.begin_request(&hot)?.to_vec();
        assert_eq!(moves.len(), 1);
        let movement = moves[0];
        assert_eq!((movement.layer, movement.expert), (0, 2));
        assert_eq!(movement.victim, Some(1));
        assert_eq!(movement.source, MoveSource::Host(0));
        assert_eq!(movement.dest_block, Some(3));
        assert_eq!(movement.dest_wait, None);
        assert_eq!(movement.chain_slot, None);
        assert_eq!(residency.ledger().tier(0, 2)?, Tier::Gpu);
        assert_eq!(residency.ledger().tier(0, 1)?, Tier::Host);
        assert_eq!(residency.host_block(0, 1)?, 3);
        assert_eq!(residency.host_block(0, 2)?, NO_BLOCK);
        residency.record_copy(&[movement.slot], 50)?;
        residency.begin_token()?;
        assert_eq!(residency.free_host_blocks(), 2);
        residency.finish_token()?.to_vec();
        residency.end_request()?;
        let moves = residency.begin_request(&frequency())?.to_vec();
        assert_eq!(moves.len(), 1);
        let movement = moves[0];
        assert_eq!((movement.layer, movement.expert), (0, 1));
        assert_eq!(movement.victim, Some(2));
        assert_eq!(movement.source, MoveSource::Host(3));
        assert_eq!(
            movement.dest_block,
            Some(4),
            "the oldest free block is reused"
        );
        assert_eq!(movement.dest_wait, None);
        assert_eq!(residency.ledger().tier(0, 1)?, Tier::Gpu);
        assert_eq!(residency.host_block(0, 2)?, 4);
        assert_eq!(
            residency.free_blocks.front().map(|block| block.wait),
            Some(Some(50))
        );
        assert!(residency.generation(0, 1)? > residency.generation(0, 0)?);
        Ok(())
    }

    #[test]
    fn request_boundary_chains_host_swaps_through_vacated_blocks() -> Result<()> {
        let (mut residency, _, _, _) = build_full(three_layers(), 4, 1)?;
        let mut hot = vec![vec![1.0; 8]; 3];
        for layer in &mut hot {
            layer[2] = 5.0;
            layer[3] = 4.0;
        }
        residency.begin_request(&frequency_for(3))?;
        residency.end_request()?;
        let moves = residency.begin_request(&hot)?.to_vec();
        assert_eq!(moves.len(), 6);
        assert_eq!(
            residency.free_host_blocks(),
            0,
            "one block serves the whole chain"
        );
        let mut chained = 0;
        for movement in &moves {
            if let MoveSource::Host(_) = movement.source {
                chained += 1;
            }
        }
        assert_eq!(chained, 4);
        assert_eq!(moves[0].dest_block, Some(4));
        assert_eq!(moves[0].chain_slot, None);
        assert_eq!(moves[1].dest_block, Some(0));
        assert_eq!(moves[1].chain_slot, Some(moves[0].slot));
        assert_eq!(moves[2].dest_block, Some(3));
        assert_eq!(moves[2].chain_slot, Some(moves[1].slot));
        assert_eq!(moves[4].dest_block, Some(1));
        assert_eq!(moves[4].chain_slot, Some(moves[2].slot));
        for movement in &moves {
            residency.record_copy(&[movement.slot], 60 + u64::from(movement.slot))?;
        }
        residency.begin_token()?;
        assert_eq!(residency.free_host_blocks(), 1);
        assert!(residency.ledger().check().is_ok());
        Ok(())
    }

    fn frequency_for(layers: usize) -> Vec<Vec<f64>> {
        vec![vec![1.0; 8]; layers]
    }

    #[test]
    fn mixed_admissions_keep_the_pool_at_the_cap_reserve() -> Result<()> {
        let mut residency = build(6, 2)?;
        let reserve = 2;
        let mut event = 100u64;
        let _ = host_swap(&mut residency, 0, 0, 2, 1, event)?;
        event += 1;
        residency.begin_token()?;
        assert_eq!(residency.free_host_blocks(), reserve);
        residency.finish_token()?.to_vec();
        residency.begin_token()?;
        set_scores(
            &mut residency,
            0,
            [1.0, 0.0, 2.0, 20.0, 0.0, 0.0, 30.0, 0.0],
        );
        residency.dispatch(0, &[route(0, 0, 6), route(0, 1, 3)])?;
        let published = residency.finish_token()?.to_vec();
        assert_eq!(published.len(), 2, "mixed token");
        assert_eq!((published[0].expert, published[0].from_host), (6, false));
        assert!(
            published[0].dest_block.is_none(),
            "the reserve blocks the disk write-back"
        );
        assert_eq!((published[1].expert, published[1].from_host), (3, true));
        assert!(published[1].dest_block.is_some());
        for admitted in &published {
            residency.record_copy(&[admitted.slot], event)?;
            event += 1;
        }
        residency.begin_token()?;
        assert_eq!(residency.free_host_blocks(), reserve);
        residency.finish_token()?.to_vec();
        let _ = host_swap(&mut residency, 0, 3, 4, 6, event)?;
        event += 1;
        residency.begin_token()?;
        assert_eq!(residency.free_host_blocks(), reserve);
        residency.finish_token()?.to_vec();
        residency.begin_token()?;
        set_scores(
            &mut residency,
            0,
            [0.0, 0.0, 0.5, 1.0, 2.0, 0.0, 20.0, 30.0],
        );
        residency.dispatch(0, &[route(0, 0, 7), route(0, 1, 6)])?;
        let published = residency.finish_token()?.to_vec();
        assert_eq!(published.len(), 2, "second mixed token");
        assert_eq!((published[0].expert, published[0].from_host), (7, false));
        assert!(published[0].dest_block.is_none());
        assert_eq!((published[1].expert, published[1].from_host), (6, true));
        assert!(published[1].dest_block.is_some());
        for admitted in &published {
            residency.record_copy(&[admitted.slot], event)?;
            event += 1;
        }
        residency.begin_token()?;
        assert_eq!(residency.free_host_blocks(), reserve);
        residency.finish_token()?.to_vec();
        assert!(residency.ledger().check().is_ok());
        Ok(())
    }

    #[test]
    fn dispatch_partitions_every_choice_exactly_once() -> Result<()> {
        let mut residency = build(3, 2)?;
        residency.begin_token()?;
        let routes = vec![
            route(0, 0, 2),
            route(0, 1, 1),
            route(1, 2, 6),
            route(1, 3, 7),
        ];
        {
            let dispatch = residency.dispatch(0, &routes)?;
            assert_eq!(dispatch.active, vec![0, 1, 0, 0]);
            assert_eq!(dispatch.generation, vec![0, 2, 0, 0]);
            assert_eq!(dispatch.miss_rows, vec![0, 1]);
            assert_eq!(dispatch.host_experts, vec![2]);
            assert_eq!(dispatch.host.len(), 1);
            assert_eq!(dispatch.host[0].row, 0);
            assert_eq!(dispatch.host[0].choice, 0);
            assert_eq!(dispatch.host[0].expert, 0);
            assert_eq!(dispatch.disk.len(), 2);
            assert_eq!(dispatch.disk[0].choice, 2);
            assert_eq!(dispatch.disk[0].expert, 6);
            assert_eq!(dispatch.disk[0].row, 1);
            assert_eq!(dispatch.disk[1].choice, 3);
            assert_eq!(dispatch.disk[1].expert, 7);
        }
        assert!(residency.dispatch(0, &[route(0, 0, 0)]).is_err());
        let published = residency.finish_token()?.to_vec();
        for entry in &published {
            residency.record_copy(&[entry.slot], 80)?;
        }
        residency.begin_token()?;
        assert!(residency.dispatch(0, &[route(0, 2, 0)]).is_err());
        assert!(residency.dispatch(0, &[route(8, 16, 0)]).is_err());
        assert!(residency.dispatch(0, &[route(0, 0, 9)]).is_err());
        let mut rejected = routes;
        rejected.push(route(0, 0, 2));
        assert!(residency.dispatch(0, &rejected).is_err());
        Ok(())
    }

    #[test]
    fn finish_token_admits_under_the_cap_and_bumps_generations() -> Result<()> {
        let mut residency = build(3, 2)?;
        residency.begin_token()?;
        set_scores(&mut residency, 0, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]);
        set_scores(&mut residency, 1, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0, 0.0]);
        residency.dispatch(0, &[route(0, 0, 0), route(0, 1, 7)])?;
        residency.dispatch(1, &[route(0, 0, 1), route(0, 1, 6)])?;
        let published = residency.finish_token()?.to_vec();
        assert_eq!(published.len(), 2, "hard cap is 2 experts per token");
        assert_eq!(published[0].layer, 0);
        assert_eq!(published[1].layer, 1);
        for entry in &published {
            assert_eq!(
                residency.generation(entry.layer, entry.expert)?,
                entry.generation
            );
            assert_eq!(
                residency.ledger().tier(entry.layer, entry.expert)?,
                Tier::Gpu
            );
            assert_eq!(
                residency.ledger().slot(entry.layer, entry.expert)?,
                entry.slot
            );
            assert!(!entry.from_host);
            assert!(entry.source_block.is_none());
            assert!(
                entry.dest_block.is_none(),
                "the cap reserve blocks the write-back"
            );
        }
        residency.begin_token()?;
        let expert = published[0].expert;
        let hit = {
            let dispatch = residency.dispatch(0, &[route(0, 0, expert)])?;
            (dispatch.active.clone(), dispatch.generation.clone())
        };
        assert_eq!(hit, (vec![1], vec![published[0].generation]));
        Ok(())
    }

    #[test]
    fn per_layer_candidates_take_disjoint_victims_under_the_cap() -> Result<()> {
        let mut residency = build(3, 2)?;
        residency.begin_token()?;
        residency.dispatch(0, &[route(0, 0, 2), route(0, 1, 3)])?;
        let published = residency.finish_token()?.to_vec();
        assert_eq!(published.len(), 2);
        assert_eq!(published[0].expert, 2);
        assert_eq!(published[0].victim, 0);
        assert_eq!(published[1].expert, 3);
        assert_eq!(published[1].victim, 1);
        assert!(published[0].from_host && published[1].from_host);
        assert_eq!(residency.host_block(0, 0)?, 3);
        assert_eq!(residency.host_block(0, 1)?, 4);
        assert_eq!(residency.free_host_blocks(), 0);
        assert!(residency.ledger().check().is_ok());
        Ok(())
    }

    #[test]
    fn the_cap_binds_the_global_selection() -> Result<()> {
        let mut residency = build(3, 1)?;
        residency.begin_token()?;
        residency.dispatch(0, &[route(0, 0, 2), route(0, 1, 3)])?;
        let published = residency.finish_token()?.to_vec();
        assert_eq!(published.len(), 1);
        assert_eq!(published[0].expert, 2);
        assert_eq!(published[0].victim, 0);
        assert_eq!(residency.ledger().tier(0, 3)?, Tier::Host);
        Ok(())
    }

    #[test]
    fn theta_and_delta_reject_a_candidate() -> Result<()> {
        let mut residency = build(3, 2)?;
        residency.begin_token()?;
        set_scores(&mut residency, 0, [0.0; 8]);
        residency.dispatch(0, &[route(0, 0, 2)])?;
        assert!(
            residency
                .finish_token()?
                .iter()
                .all(|entry| entry.layer != 0),
            "candidate 1.0 is below theta against a zero victim"
        );
        residency.begin_token()?;
        set_scores(&mut residency, 0, [5.0, 6.05, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        residency.dispatch(0, &[route(0, 0, 0), route(0, 1, 2)])?;
        let published = residency.finish_token()?.to_vec();
        assert!(
            published.iter().all(|entry| entry.layer != 0),
            "candidate 5.9 is below the non-active victim 5.93"
        );
        Ok(())
    }

    #[test]
    fn an_active_resident_is_never_the_victim() -> Result<()> {
        let mut residency = build(3, 2)?;
        residency.begin_token()?;
        set_scores(&mut residency, 0, [5.0, 7.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        residency.dispatch(0, &[route(0, 0, 0), route(0, 1, 2)])?;
        let published = residency.finish_token()?.to_vec();
        let entry = published
            .iter()
            .find(|entry| entry.layer == 0)
            .expect("layer 0 admission");
        assert_eq!(entry.expert, 2);
        assert_eq!(entry.victim, 1);
        assert!(entry.from_host);
        assert_eq!(residency.ledger().tier(0, 0)?, Tier::Gpu);
        assert_eq!(residency.ledger().tier(0, 1)?, Tier::Host);
        Ok(())
    }

    #[test]
    fn a_host_candidate_swaps_through_the_pool() -> Result<()> {
        let mut residency = build(3, 2)?;
        let source = residency.host_block(0, 2)?;
        let spare = *residency.free_blocks.iter().next().expect("free block");
        residency.begin_token()?;
        set_scores(&mut residency, 0, [5.0, 7.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        residency.dispatch(0, &[route(0, 0, 0), route(0, 1, 2)])?;
        let published = residency.finish_token()?.to_vec();
        let entry = published
            .iter()
            .find(|entry| entry.layer == 0)
            .expect("layer 0 host admission");
        assert!(entry.from_host);
        assert_eq!((entry.expert, entry.victim), (2, 1));
        assert_eq!(entry.source_block, Some(source));
        assert_eq!(entry.dest_block, Some(spare.id));
        assert_eq!(entry.dest_wait, spare.wait);
        assert_eq!(residency.ledger().tier(0, 1)?, Tier::Host);
        assert_eq!(residency.host_block(0, 1)?, spare.id);
        assert_eq!(residency.host_block(0, 2)?, NO_BLOCK);
        assert_eq!(residency.free_host_blocks(), 1);
        residency.record_copy(&[entry.slot], 70)?;
        residency.begin_token()?;
        assert_eq!(residency.free_host_blocks(), 2);
        assert!(residency.ledger().check().is_ok());
        Ok(())
    }

    #[test]
    fn released_host_block_wait_keeps_its_source_copy_event() -> Result<()> {
        let mut residency = build(3, 2)?;
        let entry = host_swap(&mut residency, 0, 0, 2, 1, 90)?;
        let source = entry
            .source_block
            .context("host admission source missing")?;
        residency.record_copy(&[entry.slot], 91)?;
        residency.begin_token()?;
        let free = residency
            .free_blocks
            .iter()
            .find(|free| free.id == source)
            .context("admitted source block did not return to the free pool")?;
        assert_eq!(free.wait, Some(90));
        Ok(())
    }

    #[test]
    fn drain_uses_the_event_captured_at_record_copy() -> Result<()> {
        let mut residency = build(3, 2)?;
        residency.end_request()?;
        residency.begin_request(&frequency())?;
        let entry = host_swap(&mut residency, 0, 0, 2, 1, 90)?;
        residency.end_request()?;
        let borrow = residency.borrow(2)?;
        assert!(borrow.positions.contains(&entry.slot));
        residency.reclaim(entry.slot)?;
        assert_eq!(residency.refill()?.len(), 2);
        let moves = residency.begin_request(&frequency())?.to_vec();
        assert_eq!(moves.len(), 2, "the evicted rank-1 experts are installed");
        assert_eq!(residency.free_host_blocks(), 2);
        Ok(())
    }

    #[test]
    fn borrow_and_refill_run_only_between_requests() -> Result<()> {
        let mut residency = build(3, 2)?;
        let error = residency.borrow(2).unwrap_err().to_string();
        assert!(error.contains("between requests"), "{error}");
        let error = residency.refill().unwrap_err().to_string();
        assert!(error.contains("between requests"), "{error}");
        assert_eq!(residency.free_host_blocks(), 2);
        residency.begin_token()?;
        assert!(residency.end_request().is_err());
        residency.finish_token()?.to_vec();
        residency.end_request()?;
        residency.borrow(2)?;
        residency.refill()?;
        Ok(())
    }

    #[test]
    fn request_validation_leaves_the_pool_unchanged() -> Result<()> {
        let mut residency = build(3, 2)?;
        residency.end_request()?;
        residency.begin_request(&frequency())?;
        let _ = host_swap(&mut residency, 0, 0, 2, 1, 91)?;
        residency.end_request()?;
        let borrow = residency.borrow(2)?;
        assert_eq!(borrow.positions.len(), 2);
        let free_before = residency.free_host_blocks();
        let error = residency
            .begin_request(&frequency())
            .unwrap_err()
            .to_string();
        assert!(error.contains("install slots"), "{error}");
        assert_eq!(
            residency.free_host_blocks(),
            free_before,
            "a failed boundary drained the pool"
        );
        residency.refill()?;
        Ok(())
    }

    fn cohort_fixture_geometry() -> ExpertGeometry {
        ExpertGeometry {
            layers: 40,
            experts: 48,
            top_k: 8,
            ..geometry()
        }
    }

    #[test]
    fn disk_backed_cohort_reserves_every_writable_host_slot() -> Result<()> {
        let geometry = cohort_fixture_geometry();
        let (dir, catalogue) = staged(geometry)?;
        let reader = DiskReader::open(&catalogue, dir.path(), 2)?;
        let size = catalogue.slot_bytes();
        for (device, ram, resident, backing, writable, width) in [
            (39, 80, 0, 35, 39, 39),
            (40, 80, 0, 34, 40, 40),
            (41, 80, 40, 73, 1, 1),
            (40, 47, 0, 1, 40, 40),
            (40, 46, 0, 1, 39, 39),
            (40, 7, 0, 0, 1, 1),
            (40, 1926, 0, 1920, 0, 40),
        ] {
            let (plan, admission) = crate::experts::plan::cohort_capacity(
                geometry,
                catalogue.layout().clone(),
                5,
                device * size,
                ram * size,
                2,
                48,
            )?;
            assert_eq!(
                (
                    plan.slots_total(),
                    plan.host_blocks,
                    plan.spare_blocks,
                    plan.prefill_staging_slots
                ),
                (resident, backing, writable, width)
            );
            assert_eq!(admission.hard_cap(size)?, writable);
            assert_eq!(
                u64::from(resident + backing) * size + plan.disk_bytes,
                1920 * size
            );
            assert!(u64::from(6 + backing + writable) <= ram);
            let arena = HostBlocks::new(backing + writable, usize::try_from(size / 2)?)?;
            let initial: Vec<Vec<u32>> = plan
                .slots_per_layer
                .iter()
                .map(|&n| (0..n).collect())
                .collect();
            let (policy, loaded) = Residency::load(LoadInputs {
                geometry,
                capacity: plan,
                admission,
                max_rows: 5,
                initial: &initial,
                host: Some(&arena),
                catalogue: &catalogue,
                reader: &reader,
            })?;
            assert_eq!(loaded.host_bytes, u64::from(backing) * size);
            if writable > 0 {
                let id = backing + width - 1;
                let mut last = arena.claim(id)?;
                let slot = reader.read_expert(0, 47, &catalogue, size)?;
                reader.values(slot)?.copy_logical(last.slice()?)?;
                assert!(arena.claim(id).is_err());
                assert_eq!(policy.ledger().tier(0, 47)?, Tier::Disk);
            } else {
                assert_eq!(policy.ledger().tier(0, 47)?, Tier::Host);
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn zero_resident_cohort_uploads_the_last_disk_slot_gpu() -> Result<()> {
        use crate::backend::cuda::{Device, copy, weights::CohortStorage};
        let geometry = cohort_fixture_geometry();
        let (dir, catalogue) = staged(geometry)?;
        let size = catalogue.slot_bytes();
        let (plan, admission) = crate::experts::plan::cohort_capacity(
            geometry,
            catalogue.layout().clone(),
            5,
            40 * size,
            80 * size,
            2,
            48,
        )?;
        let device = Device::new(0)?;
        let mut store = CohortStorage::load(&device, dir.path(), catalogue, &plan, admission)?;
        let wave: Vec<u32> = (0..40).collect();
        assert_eq!(store.stage(&device.stream, 0, &wave)?, [size, 39 * size]);
        let archive = std::fs::read(dir.path().join("shard-0.safetensors"))?;
        let mut observed = vec![0u8; size as usize];
        for expert in wave {
            let (address, _) = store.staged(expert)?;
            unsafe { copy::dtoh_async(&mut observed, address, &device.stream)? };
            device.stream.synchronize()?;
            let e = expert as usize;
            assert_eq!(&observed[..128], &archive[e * 128..(e + 1) * 128]);
            assert_eq!(
                &observed[128..],
                &archive[48 * 128 + e * 64..48 * 128 + (e + 1) * 64]
            );
        }
        println!("PASS zero_resident_cohort host=1 disk=39 final_slot=39 byte_mismatches=0");
        Ok(())
    }

    #[test]
    fn zero_cap_all_resident_loads_without_a_host_tier() -> Result<()> {
        let geometry = geometry();
        let reserves = reserves();
        let service = service();
        let slot = bf16_layout(&geometry)?.slot_bytes();
        let routed = u64::from(geometry.layers)
            .checked_mul(u64::from(geometry.experts))
            .context("routed count overflow")?;
        let inputs = PlanInputs {
            geometry,
            layout: bf16_layout(&geometry)?,
            device_free_bytes: reserves.persistent_bytes(slot)?
                + routed.checked_mul(slot).context("device extent overflow")?,
            host_available_bytes: reserves.host_bytes(slot)?,
            h2d_bytes_per_second: 1e9,
            d2h_bytes_per_second: 1e9,
            copy_engines: 2,
            disk_readers: 1,
            host_registration_bytes: u64::MAX,
            service: &service,
            reserves: &reserves,
            span_rows: 4,
            wave_rows: 2,
        };
        let capacity = capacity(&inputs, 0)?;
        assert_eq!(capacity.slots_per_layer, vec![8, 8]);
        assert_eq!(capacity.host_blocks, 0);
        assert_eq!(capacity.spare_blocks, 0, "no host tier, no reserve");
        let admission = Admission {
            budget_bytes_per_token: 0,
        };
        let (dir, catalogue) = staged(geometry)?;
        let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
        let frequency = vec![vec![1.0; 8]; 2];
        let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
        let (mut residency, _report) = Residency::load(LoadInputs {
            geometry,
            capacity,
            admission,
            max_rows: 8,
            initial: &initial,
            host: None,
            catalogue: &catalogue,
            reader: &reader,
        })?;
        for layer in 0..2u32 {
            for expert in 0..8u32 {
                assert_eq!(residency.ledger().tier(layer, expert)?, Tier::Gpu);
            }
        }
        assert_eq!(residency.free_host_blocks(), 0);
        assert!(residency.begin_request(&frequency)?.is_empty());
        Ok(())
    }

    #[test]
    fn host_surplus_above_full_coverage_absorbs_borrow_victims() -> Result<()> {
        let geometry = geometry();
        let reserves = reserves();
        let service = service();
        let layout = bf16_layout(&geometry)?;
        let slot = layout.slot_bytes();
        let cap = 1u32;
        let spare = cap;
        let host_blocks = 14u32;
        let inputs = PlanInputs {
            geometry,
            layout,
            device_free_bytes: reserves.persistent_bytes(slot)?
                + u64::from(slots(geometry)?) * slot,
            host_available_bytes: reserves.host_bytes(slot)?
                + u64::from(host_blocks + spare) * slot,
            h2d_bytes_per_second: 1e9,
            d2h_bytes_per_second: 1e9,
            copy_engines: 2,
            disk_readers: 1,
            host_registration_bytes: u64::MAX,
            service: &service,
            reserves: &reserves,
            span_rows: 4,
            wave_rows: 2,
        };
        let capacity = capacity(&inputs, cap)?;
        assert_eq!(
            capacity.host_blocks, host_blocks,
            "the planner sizes the non-GPU experts plus the borrow headroom"
        );
        let admission = Admission {
            budget_bytes_per_token: slot * u64::from(cap),
        };
        let host = HostBlocks::new(host_blocks + spare, usize::try_from(slot / 2)?)?;
        let (dir, catalogue) = staged(geometry)?;
        let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
        let frequency = frequency();
        let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
        let (mut residency, report) = Residency::load(LoadInputs {
            geometry,
            capacity,
            admission,
            max_rows: 8,
            initial: &initial,
            host: Some(&host),
            catalogue: &catalogue,
            reader: &reader,
        })?;
        assert_eq!(
            report.host_bytes,
            12 * slot,
            "only the non-GPU experts are loaded"
        );
        assert_eq!(residency.free_host_blocks(), host_blocks - 12 + spare);
        residency.begin_request(&frequency)?;
        let admitted = host_swap(&mut residency, 0, 0, 2, 1, 90)?;
        let source = admitted.source_block.context("host source missing")?;
        residency.end_request()?;
        let free_before = residency.free_host_blocks();
        assert_eq!(free_before, host_blocks - 12 + spare - 1);
        assert_eq!(residency.released.len(), 1);
        assert_eq!(residency.released[0].block, source);
        assert_eq!(residency.released[0].event, Some(90));
        assert!(residency.borrow(u32::MAX).is_err());
        assert_eq!(residency.free_host_blocks(), free_before);
        assert_eq!(residency.released.len(), 1);
        assert_eq!(residency.ledger().disk_bytes()?, 0);
        let borrow = residency.borrow(2)?;
        assert_eq!((borrow.to_host, borrow.to_disk), (2, 0));
        assert!(borrow.host_waits.iter().all(Option::is_none));
        assert_eq!(
            residency.free_blocks.back().map(|block| block.wait),
            Some(Some(90))
        );
        assert!(residency.released.is_empty());
        assert_eq!(borrow.d2h_bytes, 2 * slot);
        assert_eq!(borrow.disk_bytes, 0);
        assert_eq!(residency.free_host_blocks(), spare);
        assert_eq!(residency.ledger().unique_bytes()?, 16 * slot);
        assert_eq!(residency.ledger().disk_bytes()?, 0);
        let returned = residency.refill()?;
        assert_eq!(returned.len(), 2);
        Ok(())
    }

    #[test]
    fn reserve_floor_covers_zero_cap_host_swaps() -> Result<()> {
        let geometry = geometry();
        let reserves = reserves();
        let service = service();
        let slot = bf16_layout(&geometry)?.slot_bytes();
        let inputs = PlanInputs {
            geometry,
            layout: bf16_layout(&geometry)?,
            device_free_bytes: reserves.persistent_bytes(slot)? + 4 * slot,
            host_available_bytes: reserves.host_bytes(slot)? + 3 * slot,
            h2d_bytes_per_second: 1e9,
            d2h_bytes_per_second: 1e9,
            copy_engines: 2,
            disk_readers: 1,
            host_registration_bytes: u64::MAX,
            service: &service,
            reserves: &reserves,
            span_rows: 4,
            wave_rows: 2,
        };
        let capacity = capacity(&inputs, 0)?;
        assert_eq!(capacity.spare_blocks, 1, "the reserve floor");
        assert_eq!(capacity.host_blocks, 2);
        let admission = Admission {
            budget_bytes_per_token: 0,
        };
        let host = HostBlocks::new(3, usize::try_from(slot / 2)?)?;
        let (dir, catalogue) = staged(geometry)?;
        let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
        let initial = initial_residency(&frequency(), &capacity.slots_per_layer, &geometry)?;
        let (mut residency, _report) = Residency::load(LoadInputs {
            geometry,
            capacity,
            admission,
            max_rows: 8,
            initial: &initial,
            host: Some(&host),
            catalogue: &catalogue,
            reader: &reader,
        })?;
        assert_eq!(residency.free_host_blocks(), 1);
        residency.begin_request(&frequency())?;
        residency.end_request()?;
        let mut hot = frequency();
        hot[0][2] = 5.0;
        let moves = residency.begin_request(&hot)?.to_vec();
        assert_eq!(moves.len(), 1);
        assert_eq!(moves[0].expert, 2);
        assert_eq!(moves[0].dest_block, Some(2));
        assert_eq!(residency.free_host_blocks(), 0);
        Ok(())
    }

    #[test]
    fn slot_events_are_bounded_and_reclaim_both_events() -> Result<()> {
        let mut residency = build(3, 2)?;
        let slot0 = residency.ledger().slot(0, 0)?;
        let slot1 = residency.ledger().slot(0, 1)?;
        residency.record_copy(&[slot0, slot1], 7)?;
        for event in 8..1_008u64 {
            residency.record_readers(&[slot0, slot1], event)?;
        }
        assert_eq!(residency.reclaim(slot0)?, [Some(7), Some(1_007)]);
        assert_eq!(residency.first_read(slot0)?, None);
        let error = residency
            .record_readers(&[slot0], 1_009)
            .unwrap_err()
            .to_string();
        assert!(error.contains("has no recorded copy to read"), "{error}");
        assert_eq!(
            residency.reclaim(slot1)?,
            [Some(7), Some(1_007)],
            "a rejected batch leaves its valid slots unchanged"
        );
        residency.record_copy(&[slot0, slot1], 11)?;
        residency.record_readers(&[slot0, slot1], 12)?;
        assert_eq!(residency.reclaim(slot1)?, [Some(11), Some(12)]);
        Ok(())
    }

    #[test]
    fn borrow_returns_positions_and_respects_the_cap_reserve() -> Result<()> {
        let mut residency = build(3, 2)?;
        residency.end_request()?;
        assert_eq!(residency.free_host_blocks(), 2);
        let borrow = residency.borrow(2)?;
        assert_eq!(borrow.positions, vec![3, 2]);
        assert_eq!(borrow.experts, vec![(1, 1), (0, 1)]);
        assert_eq!((borrow.to_host, borrow.to_disk), (0, 2));
        assert!(borrow.host_waits.iter().all(Option::is_none));
        assert_eq!(residency.free_host_blocks(), 2);
        assert_eq!(residency.refill()?, vec![2, 3]);
        assert!(residency.ledger().check().is_ok());
        let (mut backed, _, host, _directory) = build_full(geometry(), 16, 2)?;
        let blocks = backed.host_block.clone();
        let bytes = backed.ledger().unique_bytes()?;
        let frequency = frequency();
        assert!(backed.begin_request(&frequency)?.is_empty());
        for token in 0..4 {
            backed.begin_token()?;
            for layer in 0..2 {
                set_scores(&mut backed, layer, [0.0; 8]);
                backed.dispatch(layer as u32, &[route(0, 0, 6 + token % 2)])?;
                backed.scores[layer][(6 + token % 2) as usize] = 30.0;
            }
            let moves = backed.finish_token()?.to_vec();
            assert!(moves.iter().all(|m| m.dest_block.is_none()));
            for movement in &moves {
                backed.record_copy(&[movement.slot], u64::from(token) + 1)?;
            }
            assert_eq!(backed.host_block, blocks);
            assert_eq!(backed.ledger().unique_bytes()?, bytes);
            assert_eq!(backed.ledger().disk_bytes()?, 0);
            assert_eq!(backed.free_host_blocks(), 0);
        }
        backed.end_request()?;
        let borrow = backed.borrow(2)?;
        assert_eq!((borrow.to_host, borrow.to_disk), (2, 0));
        assert_eq!(borrow.d2h_bytes, 0);
        assert!(borrow.write_back.iter().all(|&copy| !copy));
        assert_eq!(backed.host_block, blocks);
        backed.refill()?;
        let moves = backed.begin_request(&frequency)?.to_vec();
        assert!(moves.iter().all(|m| m.dest_block.is_none()));
        assert_eq!(backed.host_block, blocks);
        assert_eq!(backed.ledger().unique_bytes()?, bytes);
        let lease = host.lease(&(0..16).collect::<Vec<_>>())?;
        assert!(host.claim(0).is_err());
        assert_eq!(lease.read(0)?.len(), host.block_elements());

        let peer_geom = geometry();
        let peer_layout = bf16_layout(&peer_geom)?;
        let peer_slot = peer_layout.slot_bytes();
        let peer_cap = Capacity {
            layout: peer_layout,
            span_rows: 4,
            wave_rows: 2,
            device_expert_bytes: 3 * peer_slot,
            peer_expert_bytes: 8 * peer_slot,
            gpu0_layers: 1,
            host_expert_bytes: 8 * peer_slot,
            slots_per_layer: vec![3, 8],
            host_blocks: 8,
            spare_blocks: 0,
            disk_bytes: 0,
            worker_count: 2,
            disk_workers: 0,
            prefill_staging_slots: 1,
            pinned: true,
        };
        let peer_host = HostBlocks::new(8, usize::try_from(peer_slot / 2)?)?;
        let (peer_dir, peer_catalogue) = staged(peer_geom)?;
        let peer_reader = DiskReader::open(&peer_catalogue, peer_dir.path(), 1)?;
        let peer_initial = vec![vec![0, 1, 2], (0..8).collect()];
        let (mut peer_backed, _) = Residency::load(LoadInputs {
            geometry: peer_geom,
            capacity: peer_cap,
            admission: Admission {
                budget_bytes_per_token: peer_slot * 2,
            },
            max_rows: 8,
            initial: &peer_initial,
            host: Some(&peer_host),
            catalogue: &peer_catalogue,
            reader: &peer_reader,
        })?;
        assert!(peer_backed.ledger().has_full_host_backing());
        assert!(peer_backed.host_block[0].iter().all(|&b| b != NO_BLOCK));
        assert!(peer_backed.host_block[1].iter().all(|&b| b == NO_BLOCK));
        assert_eq!(peer_backed.ledger().disk_bytes()?, 0);
        let peer_blocks = peer_backed.host_block.clone();
        assert!(peer_backed.begin_request(&frequency)?.is_empty());
        peer_backed.begin_token()?;
        set_scores(&mut peer_backed, 0, [0.0; 8]);
        set_scores(&mut peer_backed, 1, [0.0; 8]);
        peer_backed.dispatch(0, &[route(0, 0, 7)])?;
        peer_backed.dispatch(1, &[route(0, 0, 7)])?;
        peer_backed.scores[0][7] = 30.0;
        let peer_moves = peer_backed.finish_token()?.to_vec();
        assert_eq!(peer_moves.len(), 1);
        assert!(peer_moves.iter().all(|m| m.dest_block.is_none()));
        for movement in &peer_moves {
            peer_backed.record_copy(&[movement.slot], 1)?;
        }
        assert_eq!(peer_backed.host_block, peer_blocks);
        peer_backed.end_request()?;
        let peer_borrow = peer_backed.borrow(2)?;
        assert_eq!(peer_borrow.positions, vec![10, 9]);
        assert_eq!(peer_borrow.d2h_bytes, 0);
        assert!(peer_borrow.write_back.iter().all(|&copy| !copy));
        peer_backed.refill()?;

        println!(
            "PASS residency_complete_backing requests=2 tokens=4 borrow=2 d2h_bytes=0 spare_blocks=0 unique_union=true read_lease=true peer_swappable=true"
        );
        Ok(())
    }

    fn replay_capacity(slots_per_layer: Vec<u32>, host_blocks: u32) -> Result<Capacity> {
        let geometry = geometry();
        let layout = bf16_layout(&geometry)?;
        let slot = layout.slot_bytes();
        ensure!(
            slot.is_multiple_of(64),
            "replay slot {slot} is not a multiple of 64"
        );
        Ok(Capacity {
            layout,
            span_rows: 1,
            wave_rows: 1,
            device_expert_bytes: 0,
            peer_expert_bytes: 0,
            host_expert_bytes: u64::from(host_blocks) * slot,
            gpu0_layers: 0,
            slots_per_layer,
            host_blocks,
            spare_blocks: 0,
            disk_bytes: 0,
            worker_count: 1,
            disk_workers: 1,
            prefill_staging_slots: 0,
            pinned: false,
        })
    }

    #[test]
    fn admit_replay_stops_at_the_first_miss_that_loses() -> Result<()> {
        let geometry = geometry();
        let capacity = replay_capacity(vec![0, 0], 4)?;
        let slot = capacity.slot_bytes();
        let prefill = vec![
            vec![(0, 4), (0, 5), (1, 0), (1, 1)],
            vec![(0, 4), (0, 2), (1, 0), (1, 1)],
            vec![(0, 5), (0, 2), (1, 0), (1, 1)],
        ];
        let decode = vec![
            vec![(0, 4), (0, 5), (1, 0), (1, 1)],
            vec![(0, 2), (0, 6), (1, 0), (1, 1)],
        ];
        let replay = replay_admit_on_miss(&geometry, &capacity, &prefill, &decode)?;
        assert_eq!(replay.gpu_hits, 0);
        assert_eq!(replay.host_hits, 4);
        assert_eq!(replay.file_hits, 4);
        assert_eq!(replay.admissions, 3);
        assert_eq!(replay.max_layer_admits, 2);
        assert_eq!(replay.copy_bytes, 3 * slot);
        assert_eq!(replay.file_bytes, 4 * slot);
        assert_eq!(replay.file_per_token, 2 * slot);
        assert_eq!(replay.id_host, 4);
        assert_eq!(replay.held_host, 6);
        assert_eq!(replay.converged_step, Some(2));
        assert_eq!(replay.layer_host_min, 0);
        assert_eq!(replay.layer_host_max, 4);
        let stopped = replay_admit_on_miss(
            &geometry,
            &capacity,
            &[],
            &[vec![(0, 6), (0, 7), (1, 0), (1, 1)]],
        )?;
        assert_eq!(stopped.admissions, 0);
        assert_eq!(stopped.file_hits, 2);
        assert_eq!(stopped.host_hits, 2);
        Ok(())
    }

    #[test]
    fn admit_replay_does_not_evict_a_gpu_bank() -> Result<()> {
        let geometry = geometry();
        let capacity = replay_capacity(vec![2, 0], 2)?;
        let prefill = vec![
            vec![(0, 3), (0, 0), (1, 0), (1, 1)],
            vec![(0, 3), (0, 0), (1, 0), (1, 1)],
        ];
        let decode = vec![vec![(0, 0), (0, 3), (1, 0), (1, 0)]];
        let replay = replay_admit_on_miss(&geometry, &capacity, &prefill, &decode)?;
        assert_eq!(replay.gpu_hits, 1);
        assert_eq!(replay.file_hits, 1);
        assert_eq!(replay.host_hits, 2);
        assert_eq!(replay.admissions, 1);
        assert_eq!(replay.max_layer_admits, 1);
        Ok(())
    }

    #[test]
    fn streamed_admission_keeps_a_reserved_source() -> Result<()> {
        let geometry = three_layers();
        let layout = bf16_layout(&geometry)?;
        let slot = layout.slot_bytes();
        let (capacity, admission) =
            crate::experts::plan::staging_capacity(geometry, layout, 1, 4 * slot, 12 * slot, 2)?;
        assert_eq!(capacity.slots_per_layer, vec![2, 0, 0]);
        assert_eq!(capacity.host_blocks, 4);
        let host = HostBlocks::new(
            capacity.host_blocks + capacity.spare_blocks,
            usize::try_from(slot / 2)?,
        )?;
        let (dir, catalogue) = staged(geometry)?;
        let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
        let frequency = vec![vec![1.0; 8]; 3];
        let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
        let (mut residency, _) = Residency::load(LoadInputs {
            geometry,
            capacity,
            admission,
            max_rows: 8,
            initial: &initial,
            host: Some(&host),
            catalogue: &catalogue,
            reader: &reader,
        })?;
        residency.begin_request(&frequency)?;
        residency.begin_token()?;
        let disk = (0..8u32)
            .find(|&expert| {
                residency
                    .ledger()
                    .tier(1, expert)
                    .is_ok_and(|tier| tier == Tier::Disk)
            })
            .context("layer 1 has no disk expert")?;
        residency.dispatch(1, &[route(0, 0, disk)])?;
        assert!(residency.plan_streamed_admits(1, &[])?.is_empty());
        residency.freeze_prefill_rank()?;
        residency.freeze_prefill_rank()?;
        assert!(residency.plan_streamed_admits(0, &[]).is_err());
        let mut reserved = Vec::new();
        for expert in 0..8u32 {
            if residency.ledger().tier(1, expert)? == Tier::Host {
                reserved.push(residency.host_block(1, expert)?);
            }
        }
        ensure!(reserved.len() == 1, "layer 1 host blocks {reserved:?}");
        assert!(residency.plan_streamed_admits(1, &reserved)?.is_empty());
        let rejected = residency
            .plan_streamed_admits_ignoring_reserve(1, &reserved)
            .unwrap_err()
            .to_string();
        let victim = (0..8u32)
            .find(|&expert| residency.host_block(1, expert).ok() == Some(reserved[0]))
            .context("reserved block has no host expert")?;
        ensure!(
            rejected.contains("reserved host source")
                && rejected.contains(&format!("layer 1 expert {victim} block {}", reserved[0])),
            "reserved-source error was {rejected}"
        );
        residency.set_host_admit(false);
        assert!(residency.plan_streamed_admits(1, &[])?.is_empty());
        residency.set_host_admit(true);
        let planned = residency.plan_streamed_admits(1, &[])?;
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].expert, disk);
        assert_eq!(planned[0].victim, victim);
        assert_eq!(planned[0].block, reserved[0]);
        let host_before = (0..8u32)
            .filter(|&expert| {
                residency
                    .ledger()
                    .tier(1, expert)
                    .is_ok_and(|tier| tier == Tier::Host)
            })
            .count();
        residency.commit_host_admit(planned[0])?;
        assert_eq!(residency.admit_copies(), 1);
        assert_eq!(residency.ledger().tier(1, disk)?, Tier::Host);
        assert_eq!(residency.ledger().tier(1, victim)?, Tier::Disk);
        assert_eq!(residency.host_block(1, disk)?, reserved[0]);
        assert_eq!(residency.host_block(1, victim)?, NO_BLOCK);
        let host_after = (0..8u32)
            .filter(|&expert| {
                residency
                    .ledger()
                    .tier(1, expert)
                    .is_ok_and(|tier| tier == Tier::Host)
            })
            .count();
        assert_eq!(host_before, host_after);
        assert!(residency.finish_token()?.is_empty());
        residency.end_request()?;
        assert_eq!(residency.admit_copies(), 0);
        assert!(residency.plan_streamed_admits(1, &[])?.is_empty());
        Ok(())
    }

    fn open_streamed() -> Result<(Residency, TempDir)> {
        let geometry = three_layers();
        let layout = bf16_layout(&geometry)?;
        let slot = layout.slot_bytes();
        let (capacity, admission) =
            crate::experts::plan::staging_capacity(geometry, layout, 1, 4 * slot, 12 * slot, 2)?;
        let host = HostBlocks::new(
            capacity.host_blocks + capacity.spare_blocks,
            usize::try_from(slot / 2)?,
        )?;
        let (dir, catalogue) = staged(geometry)?;
        let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
        let frequency = vec![vec![1.0; 8]; 3];
        let initial = initial_residency(&frequency, &capacity.slots_per_layer, &geometry)?;
        let (mut residency, _) = Residency::load(LoadInputs {
            geometry,
            capacity,
            admission,
            max_rows: 8,
            initial: &initial,
            host: Some(&host),
            catalogue: &catalogue,
            reader: &reader,
        })?;
        residency.begin_request(&frequency)?;
        Ok((residency, dir))
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn cold_resident_read_precedes_pin_reuse_gpu() -> Result<()> {
        use crate::backend::cuda::{
            Device, copy,
            weights::{CohortStorage, ExpertStorage},
        };
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        };
        type Hold = (mpsc::Receiver<()>, Arc<AtomicBool>);
        unsafe extern "C" fn hold(ptr: *mut std::ffi::c_void) {
            let hold = unsafe { Box::from_raw(ptr.cast::<Hold>()) };
            if hold
                .0
                .recv_timeout(std::time::Duration::from_secs(30))
                .is_err()
            {
                hold.1.store(true, Ordering::Release);
            }
        }
        let geometry = geometry();
        let (dir, catalogue) = staged(geometry)?;
        let disk = DiskReader::open(&catalogue, dir.path(), 2)?;
        let size = catalogue.slot_bytes();
        let (capacity, _) = crate::experts::plan::cohort_capacity(
            geometry,
            catalogue.layout().clone(),
            2,
            8 * size,
            11 * size,
            2,
            2,
        )?;
        let device = Device::new(0)?;
        let storage =
            ExpertStorage::new(&device.stream, &device.upload, None, geometry, &capacity)?;
        let path = dir.path().join("shard-0.safetensors");
        let archive = std::fs::read(&path)?;
        let initial: Vec<Vec<u32>> = capacity
            .slots_per_layer
            .iter()
            .map(|&n| (0..n).collect())
            .collect();
        for fail in [false, true] {
            let expired = Arc::new(AtomicBool::new(false));
            let (release, wait) = mpsc::channel();
            let mut hold_data = Some((wait, expired.clone()));
            let mut marker = None;
            let result = CohortStorage::upload_residents(
                &device,
                &storage,
                &initial,
                size,
                |layer, expert| {
                    if (layer, expert) == (0, 0) {
                        let data = Box::into_raw(Box::new(
                            hold_data.take().context("duplicate initial read")?,
                        ));
                        if let Err(error) = unsafe {
                            crate::backend::cuda::launch_host_func(
                                &device.upload,
                                hold,
                                data.cast(),
                            )
                        } {
                            drop(unsafe { Box::from_raw(data) });
                            return Err(error);
                        }
                    }
                    if (layer, expert) == (0, 1) && fail {
                        std::fs::OpenOptions::new()
                            .write(true)
                            .open(&path)?
                            .set_len(0)?;
                    }
                    let slot = disk.read_expert(layer, expert, &catalogue, size);
                    if (layer, expert) == (0, 1) {
                        marker = Some(device.upload.record_event(None)?);
                        release.send(())?;
                    }
                    disk.values(slot?)
                },
            );
            assert!(
                !expired.load(Ordering::Acquire),
                "pin retired before the second disk read"
            );
            assert!(marker.context("second disk read missing")?.is_complete());
            if fail {
                let error = result.expect_err("truncated expert admitted");
                assert!(format!("{error:#}").contains("expert 1"), "{error:#}");
            } else {
                result?;
            }
            let mut bytes = vec![0u8; size as usize];
            for (layer, experts) in initial.iter().enumerate() {
                for &expert in experts {
                    if fail && (layer, expert) != (0, 0) {
                        continue;
                    }
                    unsafe {
                        copy::dtoh_async(
                            &mut bytes,
                            storage.slot(layer as u32, expert)?.0,
                            &device.stream,
                        )?
                    };
                    device.stream.synchronize()?;
                    let start = 1536 * layer;
                    let e = expert as usize;
                    assert_eq!(
                        &bytes[..128],
                        &archive[start + 128 * e..start + 128 * (e + 1)]
                    );
                    assert_eq!(
                        &bytes[128..],
                        &archive[start + 1024 + 64 * e..start + 1024 + 64 * (e + 1)]
                    );
                }
            }
        }
        println!(
            "PASS cold_resident_overlap read_before_pin_retire=true generations=6 last_exact=true failed_prefix_retired=true"
        );
        Ok(())
    }

    #[test]
    fn appended_prefill_refreezes_the_rank_of_both_segments() -> Result<()> {
        let (mut split, _split_dir) = open_streamed()?;
        let (mut whole, _whole_dir) = open_streamed()?;
        let disk = (0..8u32)
            .find(|&expert| {
                split
                    .ledger()
                    .tier(1, expert)
                    .is_ok_and(|tier| tier == Tier::Disk)
            })
            .context("layer 1 has no disk expert")?;
        ensure!(
            whole.ledger().tier(1, disk)? == Tier::Disk,
            "paired residency moved expert {disk}"
        );
        let other = (0..8u32)
            .find(|&expert| expert != disk)
            .context("layer 1 has one expert")?;
        split.begin_token()?;
        split.dispatch(1, &[route(0, 0, disk)])?;
        split.finish_token()?;
        split.freeze_prefill_rank()?;
        split.accumulate_prefill();
        split.begin_token()?;
        assert!(split.plan_streamed_admits(1, &[])?.is_empty());
        split.dispatch(1, &[route(0, 0, other)])?;
        assert!(split.plan_streamed_admits(1, &[])?.is_empty());
        split.finish_token()?;
        split.freeze_prefill_rank()?;
        whole.begin_token()?;
        whole.dispatch(1, &[route(0, 0, disk)])?;
        whole.finish_token()?;
        whole.begin_token()?;
        whole.dispatch(1, &[route(0, 0, other)])?;
        whole.finish_token()?;
        whole.freeze_prefill_rank()?;
        assert_eq!(split.prefill_rank, whole.prefill_rank);
        ensure!(
            split.prefill_counts[1][disk as usize] == 1
                && split.prefill_counts[1][other as usize] == 1,
            "appended prefill counts {:?}",
            split.prefill_counts[1]
        );
        split.begin_token()?;
        split.dispatch(1, &[route(0, 0, disk)])?;
        let split_plan = split.plan_streamed_admits(1, &[])?;
        whole.begin_token()?;
        whole.dispatch(1, &[route(0, 0, disk)])?;
        let whole_plan = whole.plan_streamed_admits(1, &[])?;
        assert_eq!(split_plan, whole_plan);
        Ok(())
    }

    #[test]
    fn resolve_failure_is_atomic_and_does_not_brick_runtime() -> Result<()> {
        let mut state = build(4, 1)?;
        state.begin_token()?;
        state.dispatch(0, &[route(0, 0, 2), route(0, 1, 3)])?;
        assert!(state.resolve(0, &[2, 3]).is_err());
        assert_eq!(state.ledger().tier(0, 2)?, Tier::Host);
        assert_eq!(state.ledger().tier(0, 3)?, Tier::Host);
        assert_eq!(state.free_host_blocks(), 1);
        assert!(state.released.is_empty());
        assert!(state.validate_released().is_ok());
        let _ = state.finish_token()?;

        let mut victim_short = build(6, 2)?;
        victim_short.begin_token()?;
        victim_short.dispatch(0, &[route(0, 0, 0), route(0, 1, 2)])?;
        assert!(victim_short.resolve(0, &[2, 3]).is_err());
        assert_eq!(victim_short.ledger().tier(0, 2)?, Tier::Host);
        assert_eq!(victim_short.free_host_blocks(), 2);
        assert!(victim_short.released.is_empty());
        let _ = victim_short.finish_token()?;
        Ok(())
    }

    #[test]
    fn finish_token_drains_stamped_released_blocks_and_clears_victim_generation() -> Result<()> {
        let mut state = build(4, 1)?;
        state.begin_token()?;
        set_scores(&mut state, 1, [0.0, 1.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        state.dispatch(0, &[route(0, 0, 2)])?;
        let resolved = state.resolve(0, &[2])?;
        assert_eq!(resolved.len(), 1);
        assert_eq!(state.generation(0, resolved[0].victim)?, 0);
        assert_eq!(state.free_host_blocks(), 0);
        state.record_copy(&[resolved[0].slot], 11)?;
        state.dispatch(1, &[route(0, 0, 0), route(0, 1, 2)])?;
        let published = state.finish_token()?.to_vec();
        assert_eq!(published.len(), 1);
        assert_eq!((published[0].layer, published[0].expert), (1, 2));
        assert_eq!(state.generation(1, published[0].victim)?, 0);
        assert!(state.ledger().check().is_ok());
        Ok(())
    }

    #[test]
    fn plan_streamed_admits_rejects_stale_tokens_and_promoted_experts() -> Result<()> {
        let (mut state, _dir) = open_streamed()?;
        let disk = (0..8u32)
            .find(|&expert| {
                state
                    .ledger()
                    .tier(1, expert)
                    .is_ok_and(|tier| tier == Tier::Disk)
            })
            .context("layer 1 has no disk expert")?;
        state.begin_token()?;
        state.dispatch(1, &[route(0, 0, disk)])?;
        state.finish_token()?;
        state.freeze_prefill_rank()?;
        assert!(state.plan_streamed_admits(1, &[])?.is_empty());

        state.begin_token()?;
        assert!(state.plan_streamed_admits(1, &[])?.is_empty());
        state.dispatch(1, &[route(0, 0, disk)])?;
        let first = state.plan_streamed_admits(1, &[])?;
        assert_eq!(first.len(), 1);
        state.commit_host_admit(first[0])?;
        assert!(state.plan_streamed_admits(1, &[])?.is_empty());

        state.accumulate_prefill();
        assert!(state.commit_host_admit(first[0]).is_err());
        let mut resident_admit = first[0];
        resident_admit.layer = 0;
        assert!(state.commit_host_admit(resident_admit).is_err());
        Ok(())
    }

    #[test]
    fn replay_and_load_guard_gpu0_layers_and_support_backed_or_surplus_plans() -> Result<()> {
        let geom = geometry();
        let mut bad_cap = replay_capacity(vec![2, 0], 2)?;
        bad_cap.gpu0_layers = 9;
        let decode = vec![vec![(0, 0), (0, 1), (1, 0), (1, 1)]];
        assert!(replay_admit_on_miss(&geom, &bad_cap, &[], &decode).is_err());

        let mut backed_cap = replay_capacity(vec![2, 2], 16)?;
        backed_cap.gpu0_layers = 2;
        let backed_replay = replay_admit_on_miss(&geom, &backed_cap, &[], &decode)?;
        assert_eq!(backed_replay.gpu_hits, 4);
        assert_eq!(backed_replay.file_hits, 0);

        let mut surplus_cap = replay_capacity(vec![2, 2], 14)?;
        surplus_cap.gpu0_layers = 2;
        let surplus_replay = replay_admit_on_miss(&geom, &surplus_cap, &[], &decode)?;
        assert_eq!(surplus_replay.gpu_hits, 4);
        Ok(())
    }

    #[test]
    fn lease_is_atomic_on_error_and_dispatch_handles_non_sequential_choices() -> Result<()> {
        let (mut streamed, _dir) = open_streamed()?;
        streamed.begin_token()?;
        streamed.dispatch(1, &[route(1, 3, 5), route(0, 0, 3)])?;
        assert!(streamed.lease(1, &[3, 99], 4).is_err());
        assert_eq!(streamed.generation(1, 3)?, 0);
        let leased = streamed.lease(1, &[3, 5], 2)?;
        assert_eq!(leased.iter().map(|l| l.expert).collect::<Vec<_>>(), [3, 5]);
        assert!(streamed.generation(1, 3)? > 0);
        streamed.finish_token()?;

        let mut res = build(4, 1)?;
        res.begin_token()?;
        res.dispatch(0, &[route(1, 3, 1), route(0, 0, 0)])?;
        assert!(res.resolve(0, &[0, 1])?.is_empty());
        res.finish_token()?;
        Ok(())
    }
}
