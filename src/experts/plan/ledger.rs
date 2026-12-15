use super::*;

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
    inclusive_host: bool,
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
        let host_backing = u64::from(host_blocks) == routed
            || (peer_complete && u64::from(host_blocks) == swappable);
        let ledger = Self {
            host_backing,
            inclusive_host: host_backing,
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

    pub fn enable_inclusive_host(&mut self) {
        self.inclusive_host = true;
    }

    pub fn has_inclusive_host(&self) -> bool {
        self.inclusive_host
    }

    /// Returns whether the expert currently retains a read-only host copy, even if also on GPU.
    pub fn in_host(&self, layer: u32, expert: u32) -> Result<bool> {
        self.check_index(layer, expert)?;
        Ok(self.host[layer as usize][expert as usize])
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

    /// Promotes a non-GPU expert into `victim`'s GPU slot without modifying host membership (0 D2H).
    pub fn admit_inclusive_gpu(&mut self, layer: u32, expert: u32, victim: u32) -> Result<u32> {
        ensure!(
            self.inclusive_host,
            "inclusive GPU admission requires inclusive host mode"
        );
        self.check_index(layer, expert)?;
        self.check_index(layer, victim)?;
        let (l, e, v) = (layer as usize, expert as usize, victim as usize);
        ensure!(
            !self.gpu[l][e],
            "expert {expert} of layer {layer} is already GPU resident"
        );
        ensure!(
            self.gpu[l][v],
            "victim {victim} of layer {layer} is not GPU resident"
        );
        ensure!(expert != victim, "candidate {expert} equals its victim");
        let position = self.slot_position(layer, victim)?;
        ensure!(
            !self.borrowed[position],
            "victim slot {position} is borrow-claimed"
        );
        self.gpu[l][v] = false;
        self.gpu[l][e] = true;
        self.slots[position] = expert;
        let stride = self.layout.geometry().experts as usize;
        self.slot_of[l * stride + v] = EMPTY_SLOT;
        self.slot_of[l * stride + e] = position as u32;
        debug_assert!(self.check().is_ok());
        u32::try_from(position).context("slot position exceeds u32")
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
            !self.gpu[l][e] || self.inclusive_host,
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

    /// Reassigns one read-only host block across layers without modifying GPU residency.
    pub fn replace_host_inclusive(
        &mut self,
        layer: u32,
        expert: u32,
        victim_layer: u32,
        victim_expert: u32,
    ) -> Result<()> {
        ensure!(
            self.inclusive_host,
            "inclusive host replacement requires inclusive host mode"
        );
        self.check_index(layer, expert)?;
        self.check_index(victim_layer, victim_expert)?;
        ensure!(
            (layer, expert) != (victim_layer, victim_expert),
            "host replacement candidate equals victim"
        );
        let (l, e) = (layer as usize, expert as usize);
        let (vl, ve) = (victim_layer as usize, victim_expert as usize);
        ensure!(
            !self.host[l][e],
            "expert {expert} of layer {layer} is already host resident"
        );
        ensure!(
            self.host[vl][ve],
            "victim {victim_expert} of layer {victim_layer} is not host resident"
        );
        self.host[vl][ve] = false;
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
                    self.inclusive_host || !(in_gpu && in_host),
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

type SlotPositions = (Vec<u32>, Vec<u32>, Vec<usize>, usize);
