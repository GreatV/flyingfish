//! Native device-slot layout, slot event lifetimes and host expert blocks with read leases
//! and writer claims.
use crate::experts::{catalogue::ExpertGeometry, plan::Capacity};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// Lease word value of an exclusive writer claim; any other value is a reader count.
const WRITER: u32 = u32::MAX;

/// Fixed-size host expert blocks. A block is written only under an exclusive writer claim, after
/// the caller has ordered the write behind that block's device copy event. The allocation is owned
/// as a raw pointer; references are formed per block only.
pub struct HostBlocks {
    base: *mut bf16,
    elements: usize,
    block_elements: usize,
    words: Box<[AtomicU32]>,
    claim: Mutex<()>,
}

// SAFETY: reads go through a lease on the block and writes through a writer claim on the block;
// the base pointer is allocated once for the arena lifetime.
unsafe impl Send for HostBlocks {}
unsafe impl Sync for HostBlocks {}

impl Drop for HostBlocks {
    fn drop(&mut self) {
        // SAFETY: the allocation came from `alloc_zeroed` with `Layout::array::<bf16>(elements)`
        // in `new` and is freed exactly once.
        drop(unsafe {
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.base, self.elements))
        });
    }
}

/// Read lease storage avoiding heap allocation for contiguous ranges and small decode sets.
enum LeaseBlocks {
    Contiguous(Range<u32>),
    Inline { len: u8, data: [u32; 8] },
    Spill(Vec<u32>),
}

impl LeaseBlocks {
    fn from_blocks(blocks: &[u32]) -> Self {
        if blocks.is_empty() {
            return Self::Contiguous(0..0);
        }
        let first = blocks[0];
        let contiguous = u32::try_from(blocks.len())
            .ok()
            .and_then(|n| first.checked_add(n))
            .is_some()
            && blocks
                .iter()
                .enumerate()
                .all(|(i, &b)| b == first + i as u32);
        if contiguous {
            return Self::Contiguous(first..first + blocks.len() as u32);
        }
        if blocks.len() <= 8 {
            let mut data = [0u32; 8];
            let n = blocks.len();
            data[..n].copy_from_slice(blocks);
            data[..n].sort_unstable();
            let mut unique = 1usize;
            for i in 1..n {
                if data[i] != data[unique - 1] {
                    data[unique] = data[i];
                    unique += 1;
                }
            }
            return Self::Inline {
                len: unique as u8,
                data,
            };
        }
        let mut unique = blocks.to_vec();
        unique.sort_unstable();
        unique.dedup();
        Self::Spill(unique)
    }

    fn contains(&self, block: u32) -> bool {
        match self {
            Self::Contiguous(range) => range.contains(&block),
            Self::Inline { len, data } => data[..*len as usize].binary_search(&block).is_ok(),
            Self::Spill(blocks) => blocks.binary_search(&block).is_ok(),
        }
    }
}

/// Read lease over a set of host blocks; releasing it lets the owner claim those blocks.
pub struct BlockLease {
    arena: Arc<HostBlocks>,
    blocks: LeaseBlocks,
}

impl Drop for BlockLease {
    fn drop(&mut self) {
        match &self.blocks {
            LeaseBlocks::Contiguous(range) => {
                for block in range.start..range.end {
                    self.arena.words[block as usize].fetch_sub(1, Ordering::AcqRel);
                }
            }
            LeaseBlocks::Inline { len, data } => {
                for &block in &data[..*len as usize] {
                    self.arena.words[block as usize].fetch_sub(1, Ordering::AcqRel);
                }
            }
            LeaseBlocks::Spill(blocks) => {
                for &block in blocks {
                    self.arena.words[block as usize].fetch_sub(1, Ordering::AcqRel);
                }
            }
        }
    }
}

impl BlockLease {
    pub fn block_elements(&self) -> usize {
        self.arena.block_elements
    }

    /// Whole leased block; the slice is tied to this guard.
    pub fn read(&self, block: u32) -> Result<&[bf16]> {
        ensure!(
            self.blocks.contains(block),
            "host block {block} is not leased"
        );
        self.arena.block_slice(block)
    }
}

/// Exclusive writer claim over one host block; exposes only that block.
pub struct WriteClaim {
    arena: Arc<HostBlocks>,
    block: u32,
}

impl Drop for WriteClaim {
    fn drop(&mut self) {
        self.arena.words[self.block as usize].store(0, Ordering::Release);
    }
}

impl WriteClaim {
    /// Host slice of the claimed block.
    pub fn slice(&mut self) -> Result<&mut [bf16]> {
        let range = self.arena.block_range(self.block)?;
        // SAFETY: this guard holds the block's exclusive writer claim and the reference covers
        // only the claimed block.
        Ok(
            unsafe {
                std::slice::from_raw_parts_mut(self.arena.base.add(range.start), range.len())
            },
        )
    }

    /// Host address of the claimed block for a D2H copy.
    pub fn pointer(&self) -> Result<u64> {
        let range = self.arena.block_range(self.block)?;
        Ok(unsafe { self.arena.base.add(range.start) } as u64)
    }
}

impl HostBlocks {
    pub fn new(blocks: u32, block_elements: usize) -> Result<Arc<Self>> {
        const _: () = assert!(bf16::ZERO.to_bits() == 0);
        ensure!(blocks > 0, "empty host block arena");
        ensure!(block_elements > 0, "zero host block size");
        let block_count = usize::try_from(blocks)?;
        let elements = block_count
            .checked_mul(block_elements)
            .context("host arena extent overflow")?;
        let bytes = elements
            .checked_mul(std::mem::size_of::<bf16>())
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .context("host arena byte extent overflow")?;
        let layout =
            std::alloc::Layout::array::<bf16>(elements).context("host arena layout overflow")?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(block_count)
            .context("allocate host expert arena claim words")?;
        words.resize_with(block_count, || AtomicU32::new(0));
        // SAFETY: `elements > 0` guarantees `layout.size() > 0`; `bf16::ZERO` is all-zero bits,
        // and `Drop` frees the slice with `Box::from_raw` using the same `Layout::array::<bf16>`.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        ensure!(
            !raw.is_null(),
            "allocate host expert arena: blocks={blocks} bytes={bytes}"
        );
        let base = raw.cast::<bf16>();
        Ok(Arc::new(Self {
            base,
            elements,
            block_elements,
            words: words.into_boxed_slice(),
            claim: Mutex::new(()),
        }))
    }

    pub fn blocks(&self) -> u32 {
        u32::try_from(self.words.len()).expect("block count fits u32")
    }

    pub fn block_elements(&self) -> usize {
        self.block_elements
    }

    pub fn elements(&self) -> usize {
        self.elements
    }

    /// Base host address and byte length for the setup-time page-lock registration.
    pub fn host_span(&self) -> (u64, usize) {
        (
            self.base as u64,
            self.elements * std::mem::size_of::<bf16>(),
        )
    }

    pub fn block_range(&self, block: u32) -> Result<Range<usize>> {
        ensure!(
            (block as usize) < self.words.len(),
            "host block {block} outside {}",
            self.words.len()
        );
        let start = block as usize * self.block_elements;
        Ok(start..start + self.block_elements)
    }

    /// Leases every listed block until the guard is dropped; duplicates are counted once.
    pub fn lease(self: &Arc<Self>, blocks: &[u32]) -> Result<BlockLease> {
        for &block in blocks {
            self.block_range(block)?;
        }
        let lease_blocks = LeaseBlocks::from_blocks(blocks);
        let _guard = self
            .claim
            .lock()
            .map_err(|error| anyhow::anyhow!("host block claim mutex poisoned: {error}"))?;
        let acquire = |block: u32| -> Result<(), u32> {
            self.words[block as usize]
                .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                    current.checked_add(1).filter(|&count| count < WRITER)
                })
                .map(|_| ())
        };
        let fail = |block: u32, current: u32| -> anyhow::Error {
            if current == WRITER {
                anyhow::anyhow!("host block {block} is writer-claimed")
            } else {
                anyhow::anyhow!("host block {block} reader count overflow: count={current}")
            }
        };
        match &lease_blocks {
            LeaseBlocks::Contiguous(range) => {
                for block in range.start..range.end {
                    if let Err(current) = acquire(block) {
                        for held in range.start..block {
                            self.words[held as usize].fetch_sub(1, Ordering::AcqRel);
                        }
                        return Err(fail(block, current));
                    }
                }
            }
            LeaseBlocks::Inline { len, data } => {
                let slice = &data[..*len as usize];
                for (index, &block) in slice.iter().enumerate() {
                    if let Err(current) = acquire(block) {
                        for &held in &slice[..index] {
                            self.words[held as usize].fetch_sub(1, Ordering::AcqRel);
                        }
                        return Err(fail(block, current));
                    }
                }
            }
            LeaseBlocks::Spill(unique) => {
                for (index, &block) in unique.iter().enumerate() {
                    if let Err(current) = acquire(block) {
                        for &held in &unique[..index] {
                            self.words[held as usize].fetch_sub(1, Ordering::AcqRel);
                        }
                        return Err(fail(block, current));
                    }
                }
            }
        }
        Ok(BlockLease {
            arena: self.clone(),
            blocks: lease_blocks,
        })
    }

    /// Claims one block exclusively; fails while it is leased or claimed.
    pub fn claim(self: &Arc<Self>, block: u32) -> Result<WriteClaim> {
        self.block_range(block)?;
        let _guard = self
            .claim
            .lock()
            .map_err(|error| anyhow::anyhow!("host block claim mutex poisoned: {error}"))?;
        self.words[block as usize]
            .compare_exchange(0, WRITER, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|current| {
                anyhow::anyhow!("host block {block} is busy (word {current}, writer {WRITER})")
            })?;
        Ok(WriteClaim {
            arena: self.clone(),
            block,
        })
    }

    #[cfg(test)]
    pub fn lease_count(&self, block: u32) -> Result<u32> {
        self.block_range(block)?;
        Ok(self.words[block as usize].load(Ordering::Acquire))
    }

    fn block_slice(&self, block: u32) -> Result<&[bf16]> {
        let range = self.block_range(block)?;
        // SAFETY: the caller holds a lease on this block; the reference covers only this block.
        Ok(unsafe { std::slice::from_raw_parts(self.base.add(range.start), range.len()) })
    }
}

/// Native expert slots in rank-major, layer-minor order, followed by persistent staging.
pub struct SlotLayout {
    geometry: ExpertGeometry,
    gpu0_layers: u32,
    slot_bytes: usize,
    /// Flat physical slot indices grouped by layer in rank order.
    slot_positions: Vec<u32>,
    /// Prefix offsets into `slot_positions`, length `layers + 1`.
    layer_offsets: Vec<u32>,
    peer_resident_bytes: usize,
    resident_bytes: usize,
    staging_slots: u32,
    host_blocks: u32,
}

fn validate_six_slice_slot(
    label: &str,
    slices: [(&str, &Range<u64>, u64); 6],
    slot_bytes: u64,
) -> Result<()> {
    let mut cursor = 0u64;
    for (name, range, align) in slices {
        ensure!(
            range.start == cursor
                && range.start < range.end
                && range.end <= slot_bytes
                && range.start.is_multiple_of(align),
            "{label} native {name} layout/alignment: range={range:?} expected_start={cursor} align={align}"
        );
        cursor = range.end;
    }
    ensure!(
        cursor == slot_bytes,
        "{label} native slot ends at {cursor}, expected {slot_bytes}"
    );
    Ok(())
}

impl SlotLayout {
    pub fn new(geometry: ExpertGeometry, capacity: &Capacity) -> Result<Self> {
        ensure!(
            geometry.layers > 0
                && geometry.experts > 0
                && geometry.hidden > 0
                && geometry.intermediate > 0
                && geometry.top_k > 0
                && geometry.top_k <= geometry.experts,
            "invalid slot geometry {geometry:?}"
        );
        let slot_bytes_u64 = capacity.slot_bytes();
        let slot_bytes = usize::try_from(slot_bytes_u64)?;
        ensure!(
            slot_bytes > 0 && slot_bytes.is_multiple_of(16),
            "native slot alignment: slot_bytes={slot_bytes}"
        );
        match &capacity.layout {
            crate::experts::catalogue::ExpertLayout::Bf16Fused { gate_up_bytes, .. } => {
                ensure!(
                    *gate_up_bytes > 0
                        && *gate_up_bytes < slot_bytes_u64
                        && gate_up_bytes.is_multiple_of(16),
                    "BF16 native gate-up alignment: bytes={gate_up_bytes}"
                );
            }
            crate::experts::catalogue::ExpertLayout::Bf16Separate { matrix_bytes, .. } => {
                ensure!(
                    *matrix_bytes > 0
                        && matrix_bytes.is_multiple_of(16)
                        && matrix_bytes.checked_mul(3) == Some(slot_bytes_u64),
                    "BF16 native matrix alignment: bytes={matrix_bytes}"
                );
            }
            crate::experts::catalogue::ExpertLayout::Fp8W8a16(layout) => {
                validate_six_slice_slot(
                    "FP8",
                    [
                        ("gate", &layout.gate, 16),
                        ("up", &layout.up, 16),
                        ("down", &layout.down, 16),
                        ("gate_scale", &layout.gate_scale, 2),
                        ("up_scale", &layout.up_scale, 2),
                        ("down_scale", &layout.down_scale, 2),
                    ],
                    slot_bytes_u64,
                )?;
            }
            crate::experts::catalogue::ExpertLayout::Fp8W8a16Block(layout, bs) => {
                let scale_align = (bs.dtype().bitsize() / 8) as u64;
                validate_six_slice_slot(
                    "FP8",
                    [
                        ("gate", &layout.gate, 16),
                        ("up", &layout.up, 16),
                        ("down", &layout.down, 16),
                        ("gate_scale", &layout.gate_scale, scale_align),
                        ("up_scale", &layout.up_scale, scale_align),
                        ("down_scale", &layout.down_scale, scale_align),
                    ],
                    slot_bytes_u64,
                )?;
            }
            crate::experts::catalogue::ExpertLayout::Fp4E2m1Block(layout, bs) => {
                let scale_align = (bs.dtype().bitsize() / 8) as u64;
                validate_six_slice_slot(
                    "E2M1",
                    [
                        ("gate", &layout.gate, 16),
                        ("up", &layout.up, 16),
                        ("down", &layout.down, 16),
                        ("gate_scale", &layout.gate_scale, scale_align),
                        ("up_scale", &layout.up_scale, scale_align),
                        ("down_scale", &layout.down_scale, scale_align),
                    ],
                    slot_bytes_u64,
                )?;
            }
        }
        ensure!(
            capacity.slots_per_layer.len() == geometry.layers as usize,
            "slot layout layer count {} differs from {}",
            capacity.slots_per_layer.len(),
            geometry.layers
        );
        ensure!(
            capacity.gpu0_layers > 0 && capacity.gpu0_layers <= geometry.layers,
            "slot layout gpu0_layers={} outside 1..={}",
            capacity.gpu0_layers,
            geometry.layers
        );
        let gpu0_count = capacity.slots_per_layer[..capacity.gpu0_layers as usize]
            .iter()
            .try_fold(0u64, |n, &count| {
                n.checked_add(u64::from(count))
                    .context("resident slot count overflow")
            })?;
        let peer_count = capacity.slots_per_layer[capacity.gpu0_layers as usize..]
            .iter()
            .try_fold(0u64, |n, &count| {
                n.checked_add(u64::from(count))
                    .context("peer resident slot count overflow")
            })?;
        let gpu0_extent = gpu0_count
            .checked_mul(slot_bytes as u64)
            .filter(|&n| n <= isize::MAX as u64)
            .context("resident expert arena overflow")?;
        let peer_extent = peer_count
            .checked_mul(slot_bytes as u64)
            .filter(|&n| n <= isize::MAX as u64)
            .context("peer resident expert arena overflow")?;
        ensure!(
            gpu0_extent <= capacity.device_expert_bytes,
            "resident expert arena bytes={gpu0_extent} exceed budget={}",
            capacity.device_expert_bytes
        );
        ensure!(
            peer_extent <= capacity.peer_expert_bytes,
            "peer resident expert arena bytes={peer_extent} exceed budget={}",
            capacity.peer_expert_bytes
        );
        let total_slots = gpu0_count
            .checked_add(peer_count)
            .and_then(|n| u32::try_from(n).ok())
            .context("resident slot count exceeds u32")?;
        let mut layer_offsets = Vec::new();
        layer_offsets.try_reserve_exact(geometry.layers as usize + 1)?;
        layer_offsets.push(0u32);
        let mut running = 0u32;
        for (layer, &count) in capacity.slots_per_layer.iter().enumerate() {
            // Zero-slot layers form a suffix; an empty layout owns no pool.
            ensure!(
                (count > 0
                    || ((capacity.prefill_staging_slots > 0
                        || (gpu0_count == 0 && peer_count == 0))
                        && capacity.slots_per_layer[layer..].iter().all(|&n| n == 0)))
                    && count <= geometry.experts,
                "slot layout layer={layer} slots={count} experts={}",
                geometry.experts
            );
            running = running
                .checked_add(count)
                .context("resident slot offset overflow")?;
            layer_offsets.push(running);
        }
        let mut slot_positions = Vec::new();
        slot_positions.try_reserve_exact(total_slots as usize)?;
        slot_positions.resize(total_slots as usize, 0);
        let mut resident_bytes = 0usize;
        let mut physical_slot = 0u32;
        let gpu0_layers = capacity.gpu0_layers as usize;
        for rank in 0..capacity.slots_per_layer[gpu0_layers..]
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
        {
            for (offset, &count) in capacity.slots_per_layer[gpu0_layers..].iter().enumerate() {
                if rank < count {
                    let end = resident_bytes
                        .checked_add(slot_bytes)
                        .context("peer resident expert arena overflow")?;
                    let base = layer_offsets[gpu0_layers + offset] as usize;
                    slot_positions[base + rank as usize] = physical_slot;
                    physical_slot += 1;
                    resident_bytes = end;
                }
            }
        }
        let peer_resident_bytes = resident_bytes;
        for rank in 0..capacity.slots_per_layer[..gpu0_layers]
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
        {
            for (layer, &count) in capacity.slots_per_layer[..gpu0_layers].iter().enumerate() {
                if rank < count {
                    let end = resident_bytes
                        .checked_add(slot_bytes)
                        .context("resident expert arena overflow")?;
                    let base = layer_offsets[layer] as usize;
                    slot_positions[base + rank as usize] = physical_slot;
                    physical_slot += 1;
                    resident_bytes = end;
                }
            }
        }
        let host_blocks = capacity
            .host_blocks
            .checked_add(capacity.spare_blocks)
            .context("host data plus spare block count overflow")?;
        let host_bytes = u64::from(host_blocks)
            .checked_mul(slot_bytes as u64)
            .context("host expert arena overflow")?;
        ensure!(
            host_bytes <= capacity.host_expert_bytes,
            "host expert arena bytes={host_bytes} exceed budget={}",
            capacity.host_expert_bytes
        );
        let layout = Self {
            geometry,
            gpu0_layers: capacity.gpu0_layers,
            slot_bytes,
            slot_positions,
            layer_offsets,
            peer_resident_bytes,
            resident_bytes,
            staging_slots: capacity.prefill_staging_slots,
            host_blocks,
        };
        layout.allocation_bytes()?;
        Ok(layout)
    }

    pub fn allocation_bytes(&self) -> Result<usize> {
        let gpu0_resident_bytes = self.gpu0_resident_bytes();
        self.slot_bytes
            .checked_mul(self.staging_slots as usize)
            .and_then(|n| n.checked_add(gpu0_resident_bytes))
            .filter(|&n| n <= isize::MAX as usize)
            .context("device expert plus staging arena extent overflow")
    }

    pub fn gpu0_resident_bytes(&self) -> usize {
        self.resident_bytes - self.peer_resident_bytes
    }

    pub fn peer_resident_bytes(&self) -> usize {
        self.peer_resident_bytes
    }

    pub fn gpu0_layers(&self) -> u32 {
        self.gpu0_layers
    }

    pub fn geometry(&self) -> ExpertGeometry {
        self.geometry
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn host_blocks(&self) -> u32 {
        self.host_blocks
    }

    pub fn resident_slot(&self, layer: u32, rank: u32) -> Result<Range<usize>> {
        let l = layer as usize;
        let count = l
            .checked_add(1)
            .and_then(|next| self.layer_offsets.get(next))
            .map(|&end| end - self.layer_offsets[l])
            .with_context(|| format!("native slot outside layout: layer={layer} rank={rank}"))?;
        ensure!(
            rank < count,
            "native slot outside layout: layer={layer} rank={rank}"
        );
        let pos = self.slot_positions[self.layer_offsets[l] as usize + rank as usize] as usize;
        let start = pos * self.slot_bytes;
        Ok(start..start + self.slot_bytes)
    }

    /// Existing ranks of one layer.
    pub fn slot_count(&self, layer: u32) -> Result<u32> {
        let l = layer as usize;
        l.checked_add(1)
            .and_then(|next| self.layer_offsets.get(next))
            .map(|&end| end - self.layer_offsets[l])
            .with_context(|| {
                format!(
                    "slot layout layer {layer} outside {}",
                    self.layer_offsets.len().saturating_sub(1)
                )
            })
    }

    pub fn staging_slot(&self, slot: u32) -> Result<Range<usize>> {
        ensure!(
            slot < self.staging_slots,
            "staging slot={slot} outside count={}",
            self.staging_slots
        );
        let bytes = self.slot_bytes;
        let offset = (slot as usize)
            .checked_mul(bytes)
            .context("staging slot byte offset overflow")?;
        let start = self
            .resident_bytes
            .checked_add(offset)
            .context("staging slot byte start overflow")?;
        let end = start
            .checked_add(bytes)
            .context("staging slot byte end overflow")?;
        Ok(start..end)
    }

    /// Borrowed storage excludes persistent staging and retains the first slot of every layer.
    pub fn borrowed_tail(&self, slots: u32) -> Result<Range<usize>> {
        let bytes = self.slot_bytes;
        let count = (self.resident_bytes - self.peer_resident_bytes) / bytes;
        let borrowable = count.saturating_sub(self.gpu0_layers as usize);
        ensure!(
            slots as usize <= borrowable,
            "borrowed slots={slots} exceed resident count={count} minus layers={}",
            self.gpu0_layers
        );
        let span = (slots as usize)
            .checked_mul(bytes)
            .context("borrowed tail byte extent overflow")?;
        let start = self
            .resident_bytes
            .checked_sub(span)
            .context("borrowed tail start underflow")?;
        Ok(start..self.resident_bytes)
    }
}

/// Copy and reader events of one slot; the streams wait on them, placement never does.
pub struct SlotEvents {
    slots: Vec<SlotLifetime>,
}

#[derive(Clone, Copy, Default)]
struct SlotLifetime {
    copy: Option<u64>,
    reader: Option<u64>,
}

impl SlotEvents {
    pub fn new(slots: usize) -> Self {
        Self {
            slots: vec![SlotLifetime::default(); slots],
        }
    }

    fn index(&self, slot: u32) -> Result<usize> {
        let index = usize::try_from(slot).context("slot id exceeds usize")?;
        ensure!(
            index < self.slots.len(),
            "slot {slot} outside {} positions",
            self.slots.len()
        );
        Ok(index)
    }

    /// Records one copy event covering every listed slot; it starts their lifetimes.
    pub fn record_copy(&mut self, slots: &[u32], event: u64) -> Result<()> {
        for &slot in slots {
            self.index(slot)?;
        }
        for &slot in slots {
            let lifetime = &mut self.slots[slot as usize];
            lifetime.copy = Some(event);
            lifetime.reader = None;
        }
        Ok(())
    }

    /// Records one reader event covering every listed slot; the last event on the reader stream
    /// wins.
    pub fn record_readers(&mut self, slots: &[u32], event: u64) -> Result<()> {
        for &slot in slots {
            let index = self.index(slot)?;
            ensure!(
                self.slots[index].copy.is_some(),
                "slot {slot} has no recorded copy to read"
            );
        }
        for &slot in slots {
            self.slots[slot as usize].reader = Some(event);
        }
        Ok(())
    }

    /// Copy event the reader stream waits on for the first read of a slot.
    pub fn copy_event(&self, slot: u32) -> Result<Option<u64>> {
        Ok(self.slots[self.index(slot)?].copy)
    }

    /// Returns `[last copy event, last reader event]` and clears the slot's lifetime.
    pub fn reclaim(&mut self, slot: u32) -> Result<[Option<u64>; 2]> {
        let index = self.index(slot)?;
        let lifetime = &mut self.slots[index];
        let events = [lifetime.copy, lifetime.reader];
        *lifetime = SlotLifetime::default();
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn e2m1_capacity(geometry: ExpertGeometry, slots_per_layer: Vec<u32>) -> Result<Capacity> {
        let layout = crate::experts::catalogue::ExpertLayout::new(
            crate::model_spec::ExpertFormat::Fp4E2m1Block {
                block: [1, 32],
                scale_dtype: safetensors::Dtype::F8_E8M0,
            },
            &geometry,
        )?;
        let bytes = layout.slot_bytes();
        Ok(Capacity {
            layout,
            span_rows: 8,
            wave_rows: 2,
            device_expert_bytes: slots_per_layer.iter().map(|&n| u64::from(n)).sum::<u64>() * bytes,
            peer_expert_bytes: 0,
            gpu0_layers: geometry.layers,
            host_expert_bytes: 3 * bytes,
            slots_per_layer,
            host_blocks: 2,
            spare_blocks: 1,
            disk_bytes: 0,
            worker_count: 1,
            disk_workers: 0,
            prefill_staging_slots: 2,
            pinned: false,
        })
    }

    fn slot_capacity(geometry: ExpertGeometry, slots_per_layer: Vec<u32>) -> Result<Capacity> {
        let layout = crate::experts::catalogue::ExpertLayout::new(
            crate::model_spec::ExpertFormat::Bf16,
            &geometry,
        )?;
        let bytes = layout.slot_bytes();
        Ok(Capacity {
            layout,
            span_rows: 8,
            wave_rows: 2,
            device_expert_bytes: slots_per_layer.iter().map(|&n| u64::from(n)).sum::<u64>() * bytes,
            peer_expert_bytes: 0,
            gpu0_layers: geometry.layers,
            host_expert_bytes: 3 * bytes,
            slots_per_layer,
            host_blocks: 2,
            spare_blocks: 1,
            disk_bytes: 0,
            worker_count: 1,
            disk_workers: 0,
            prefill_staging_slots: 2,
            pinned: false,
        })
    }

    #[test]
    fn slot_layout_places_peer_layers_before_gpu0_tail() -> Result<()> {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 4,
            experts: 4,
            hidden: 8,
            intermediate: 4,
            top_k: 2,
        };
        let mut capacity = slot_capacity(geometry, vec![4, 4, 4, 4])?;
        let bytes = capacity.slot_bytes() as usize;
        capacity.gpu0_layers = 2;
        capacity.device_expert_bytes = 8 * bytes as u64;
        capacity.peer_expert_bytes = 8 * bytes as u64;
        let layout = SlotLayout::new(geometry, &capacity)?;
        assert_eq!(layout.peer_resident_bytes(), 8 * bytes);
        assert_eq!(layout.gpu0_resident_bytes(), 8 * bytes);
        assert_eq!(layout.resident_slot(2, 0)?, 0..bytes);
        assert_eq!(layout.resident_slot(3, 3)?, 7 * bytes..8 * bytes);
        assert_eq!(layout.resident_slot(0, 0)?, 8 * bytes..9 * bytes);
        assert_eq!(layout.resident_slot(1, 3)?, 15 * bytes..16 * bytes);
        assert_eq!(layout.borrowed_tail(2)?, 14 * bytes..16 * bytes);
        assert!(layout.borrowed_tail(9).is_err());
        Ok(())
    }

    #[test]
    fn slot_layout_matches_ledger_tail_with_uneven_layers() -> Result<()> {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 3,
            experts: 8,
            hidden: 8,
            intermediate: 4,
            top_k: 2,
        };
        let capacity = slot_capacity(geometry, vec![3, 2, 2])?;
        let layout = SlotLayout::new(geometry, &capacity)?;
        let bytes = layout.slot_bytes();
        let order = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 2)];
        for (physical, &(layer, rank)) in order.iter().enumerate() {
            assert_eq!(
                layout.resident_slot(layer, rank)?,
                physical * bytes..(physical + 1) * bytes
            );
        }
        assert!(layout.resident_slot(1, 2).is_err());
        assert_eq!(layout.staging_slot(0)?, 7 * bytes..8 * bytes);
        assert_eq!(layout.staging_slot(1)?, 8 * bytes..9 * bytes);
        assert!(layout.staging_slot(2).is_err());
        assert_eq!(layout.allocation_bytes()?, 9 * bytes);
        assert_eq!(layout.borrowed_tail(0)?, 7 * bytes..7 * bytes);
        assert_eq!(layout.borrowed_tail(2)?, 5 * bytes..7 * bytes);
        assert_eq!(layout.borrowed_tail(4)?, 3 * bytes..7 * bytes);
        assert!(layout.borrowed_tail(5).is_err());
        let initial = vec![vec![4, 1, 7], vec![2, 6], vec![5, 0]];
        let mut ledger = crate::experts::plan::TierLedger::new(layout, 0, &initial)?;
        let borrowed = ledger.borrow_tail(2, 0)?;
        assert_eq!(borrowed.experts, vec![(0, 7), (2, 0)]);
        assert_eq!(borrowed.disk_bytes, 2 * bytes as u64);
        ledger.check()?;
        Ok(())
    }

    #[test]
    fn e2m1_slot_layout_validates_the_published_ranges() -> Result<()> {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 40,
            experts: 384,
            hidden: 5120,
            intermediate: 2304,
            top_k: 6,
        };
        let capacity = e2m1_capacity(geometry, crate::experts::plan::equal_slots(384, 40)?)?;
        assert_eq!(capacity.slot_bytes(), 18_800_640);
        let layout = SlotLayout::new(geometry, &capacity)?;
        assert_eq!(layout.slot_bytes(), 18_800_640);
        Ok(())
    }

    #[test]
    fn native_slot_layout_prices_spares_and_rejects_out_of_bounds_extents() -> Result<()> {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 40,
            experts: 256,
            hidden: 2048,
            intermediate: 512,
            top_k: 8,
        };
        let mut capacity = slot_capacity(geometry, crate::experts::plan::equal_slots(2701, 40)?)?;
        let bytes = capacity.slot_bytes() as usize;
        assert_eq!(bytes, 6_291_456);
        assert_eq!(capacity.layout.down_offset(), 4_194_304);
        assert_eq!(bytes as u64 - 4_194_304, 2_097_152);
        let layout = SlotLayout::new(geometry, &capacity)?;
        assert_eq!(layout.resident_slot(20, 67)?, 2700 * bytes..2701 * bytes);
        assert!(layout.resident_slot(21, 67).is_err());
        assert_eq!(layout.borrowed_tail(429)?, 2272 * bytes..2701 * bytes);
        assert_eq!(layout.staging_slot(0)?.start, 2701 * bytes);
        assert_eq!(layout.allocation_bytes()?, 2703 * bytes);
        capacity.device_expert_bytes -= 1;
        assert!(SlotLayout::new(geometry, &capacity).is_err());
        capacity.device_expert_bytes += 1;
        capacity.host_expert_bytes -= 1;
        assert!(SlotLayout::new(geometry, &capacity).is_err());
        capacity.host_expert_bytes += 1;
        capacity.spare_blocks = u32::MAX;
        assert!(SlotLayout::new(geometry, &capacity).is_err());
        let mut suffix = slot_capacity(geometry, [vec![2u32; 3], vec![0u32; 37]].concat())?;
        assert!(SlotLayout::new(geometry, &suffix).is_ok());
        let gap = slot_capacity(
            geometry,
            [vec![2u32; 3], vec![0u32; 1], vec![2u32; 36]].concat(),
        )?;
        assert!(SlotLayout::new(geometry, &gap).is_err());
        suffix.prefill_staging_slots = 0;
        assert!(SlotLayout::new(geometry, &suffix).is_err());
        assert!(HostBlocks::new(2, usize::MAX / 2).is_err());
        Ok(())
    }

    #[test]
    fn slot_events_keep_one_copy_and_one_reader_event() -> Result<()> {
        let mut events = SlotEvents::new(3);
        events.record_copy(&[0, 1, 2], 7)?;
        for slot in 0..3u32 {
            assert_eq!(events.copy_event(slot)?, Some(7));
        }
        for event in 8..1_008u64 {
            events.record_readers(&[0, 1, 2], event)?;
        }
        assert_eq!(events.reclaim(1)?, [Some(7), Some(1_007)]);
        assert_eq!(events.copy_event(1)?, None);
        assert_eq!(
            std::mem::size_of::<SlotLifetime>(),
            2 * std::mem::size_of::<Option<u64>>()
        );
        events.record_copy(&[0], 11)?;
        let error = events.record_readers(&[0, 9], 12).unwrap_err().to_string();
        assert!(error.contains("slot 9 outside"), "{error}");
        assert_eq!(
            events.reclaim(0)?,
            [Some(11), None],
            "a rejected batch leaves its valid slots unchanged"
        );
        let error = events.record_readers(&[1], 13).unwrap_err().to_string();
        assert!(error.contains("has no recorded copy to read"), "{error}");
        assert_eq!(events.reclaim(2)?, [Some(7), Some(1_007)]);
        Ok(())
    }

    #[test]
    fn a_claim_fails_while_the_block_is_leased() -> Result<()> {
        let arena = HostBlocks::new(2, 4)?;
        let lease = arena.lease(&[0])?;
        let Err(error) = arena.claim(0) else {
            panic!("claim succeeded while leased");
        };
        let error = error.to_string();
        assert!(error.contains("host block 0 is busy"), "{error}");
        assert_eq!(arena.lease_count(0)?, 1);
        drop(lease);
        let mut claim = arena.claim(0)?;
        let values: Vec<bf16> = (0..4).map(|i| bf16::from_f32(i as f32)).collect();
        claim.slice()?.copy_from_slice(&values);
        drop(claim);
        let lease = arena.lease(&[0])?;
        assert_eq!(lease.read(0)?, values.as_slice());
        Ok(())
    }

    #[test]
    fn concurrent_lease_release_preserves_the_reader_count() -> Result<()> {
        let arena = HostBlocks::new(1, 4)?;
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| -> Result<()> {
            let arena = &arena;
            let barrier = &barrier;
            let releasing = scope.spawn(move || -> Result<()> {
                for delay in 0..100_000 {
                    let lease = arena.lease(&[0])?;
                    barrier.wait();
                    for _ in 0..delay % 64 {
                        std::hint::spin_loop();
                    }
                    drop(lease);
                    barrier.wait();
                }
                Ok(())
            });
            for _ in 0..100_000 {
                barrier.wait();
                let lease = arena.lease(&[0])?;
                drop(lease);
                barrier.wait();
            }
            releasing
                .join()
                .map_err(|_| anyhow::anyhow!("lease-release thread panicked"))??;
            Ok(())
        })?;
        assert_eq!(arena.lease_count(0)?, 0);
        let claim = arena.claim(0)?;
        drop(claim);
        Ok(())
    }

    #[test]
    fn a_lease_fails_while_the_block_is_claimed() -> Result<()> {
        let arena = HostBlocks::new(2, 4)?;
        let claim = arena.claim(1)?;
        let Err(error) = arena.lease(&[0, 1]) else {
            panic!("lease succeeded while claimed");
        };
        let error = error.to_string();
        assert!(error.contains("block 1 is writer-claimed"), "{error}");
        assert_eq!(arena.lease_count(0)?, 0);
        drop(claim);
        let lease = arena.lease(&[0, 1])?;
        assert_eq!(lease.read(1)?.len(), 4);
        assert!(lease.read(0).is_ok());
        Ok(())
    }

    #[test]
    fn invalid_indices_leave_every_count_unchanged() -> Result<()> {
        let arena = HostBlocks::new(2, 4)?;
        assert!(arena.lease(&[0, 5]).is_err());
        assert_eq!(arena.lease_count(0)?, 0);
        assert_eq!(arena.lease_count(1)?, 0);
        assert!(arena.claim(9).is_err());
        let lease = arena.lease(&[1, 0, 1])?;
        assert_eq!(arena.lease_count(0)?, 1);
        assert_eq!(arena.lease_count(1)?, 1);
        assert!(lease.read(0).is_ok());
        assert!(lease.read(1).is_ok());
        drop(lease);
        assert_eq!(arena.lease_count(0)?, 0);
        assert_eq!(arena.lease_count(1)?, 0);
        Ok(())
    }

    #[test]
    fn a_claim_exposes_only_its_block() -> Result<()> {
        let arena = HostBlocks::new(2, 4)?;
        let mut claim = arena.claim(0)?;
        assert_eq!(claim.slice()?.len(), 4);
        assert!(claim.pointer()? > 0);
        let second = arena.claim(1)?;
        assert!(arena.claim(0).is_err());
        drop(second);
        drop(claim);
        let other = arena.claim(1)?;
        drop(other);
        Ok(())
    }

    #[test]
    fn borrowed_tail_rejects_underflow_when_resident_slots_below_gpu0_layers() -> Result<()> {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 6,
            experts: 8,
            hidden: 8,
            intermediate: 4,
            top_k: 2,
        };
        let pool_only = slot_capacity(geometry, vec![0; 6])?;
        let pool_layout = SlotLayout::new(geometry, &pool_only)?;
        assert_eq!(pool_layout.borrowed_tail(0)?, 0..0);
        assert!(pool_layout.borrowed_tail(1).is_err());

        let partial = slot_capacity(geometry, vec![2, 2, 0, 0, 0, 0])?;
        let partial_layout = SlotLayout::new(geometry, &partial)?;
        let end = partial_layout.gpu0_resident_bytes();
        assert_eq!(partial_layout.borrowed_tail(0)?, end..end);
        assert!(partial_layout.borrowed_tail(1).is_err());
        Ok(())
    }

    #[test]
    fn slot_layout_rejects_internal_bounds_exceeding_slot_bytes() -> Result<()> {
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 2,
            experts: 4,
            hidden: 8,
            intermediate: 4,
            top_k: 2,
        };
        let mut fused = slot_capacity(geometry, vec![2, 2])?;
        fused.layout = crate::experts::catalogue::ExpertLayout::Bf16Fused {
            slot_bytes: 192,
            gate_up_bytes: 192,
        };
        assert!(SlotLayout::new(geometry, &fused).is_err());

        let mut sep = slot_capacity(geometry, vec![2, 2])?;
        sep.layout = crate::experts::catalogue::ExpertLayout::Bf16Separate {
            slot_bytes: 192,
            matrix_bytes: 96,
        };
        assert!(SlotLayout::new(geometry, &sep).is_err());

        let mut fp8 = slot_capacity(geometry, vec![2, 2])?;
        fp8.layout =
            crate::experts::catalogue::ExpertLayout::Fp8W8a16(crate::experts::catalogue::Fp8Slot {
                gate: 0..256,
                up: 0..16,
                down: 16..32,
                gate_scale: 32..48,
                up_scale: 48..64,
                down_scale: 64..80,
            });
        assert!(SlotLayout::new(geometry, &fp8).is_err());

        // Overlapping sub-ranges within slot_bytes must be rejected.
        fp8.layout =
            crate::experts::catalogue::ExpertLayout::Fp8W8a16(crate::experts::catalogue::Fp8Slot {
                gate: 0..32,
                up: 16..48,
                down: 48..64,
                gate_scale: 64..80,
                up_scale: 80..96,
                down_scale: 96..112,
            });
        assert!(SlotLayout::new(geometry, &fp8).is_err());

        // Valid small FP8 geometry (up_scale aligned to 2 B, slot_bytes aligned to 16 B) succeeds.
        let small_geom = ExpertGeometry {
            hidden: 8,
            intermediate: 4,
            ..geometry
        };
        let mut small_fp8 = slot_capacity(small_geom, vec![2, 2])?;
        small_fp8.layout = crate::experts::catalogue::ExpertLayout::new(
            crate::model_spec::ExpertFormat::Fp8W8a16,
            &small_geom,
        )?;
        assert!(SlotLayout::new(small_geom, &small_fp8).is_ok());
        Ok(())
    }

    #[test]
    fn host_blocks_lease_handles_contiguous_inline_and_spill_paths() -> Result<()> {
        let arena = HostBlocks::new(16, 4)?;
        let empty = arena.lease(&[])?;
        assert!(empty.read(0).is_err());
        drop(empty);

        let contig = arena.lease(&[2, 3, 4, 5, 6, 7, 8, 9, 10, 11])?;
        for b in 2..12u32 {
            assert_eq!(arena.lease_count(b)?, 1);
            assert_eq!(contig.read(b)?, &[bf16::ZERO; 4]);
        }
        assert!(contig.read(1).is_err());
        assert!(contig.read(12).is_err());
        drop(contig);

        let inline = arena.lease(&[7, 2, 7, 0, 2])?;
        assert_eq!(arena.lease_count(0)?, 1);
        assert_eq!(arena.lease_count(2)?, 1);
        assert_eq!(arena.lease_count(7)?, 1);
        assert!(inline.read(7).is_ok());
        assert!(inline.read(3).is_err());
        drop(inline);

        let claim = arena.claim(14)?;
        assert!(arena.lease(&[15, 1, 13, 3, 11, 5, 9, 7, 14, 1]).is_err());
        for b in [15, 1, 13, 3, 11, 5, 9, 7] {
            assert_eq!(arena.lease_count(b)?, 0);
        }
        drop(claim);

        let spill = arena.lease(&[15, 1, 13, 3, 11, 5, 9, 7, 14, 1])?;
        for b in [1, 3, 5, 7, 9, 11, 13, 14, 15] {
            assert_eq!(arena.lease_count(b)?, 1);
            assert!(spill.read(b).is_ok());
        }
        assert!(spill.read(2).is_err());
        drop(spill);
        for b in 0..16u32 {
            assert_eq!(arena.lease_count(b)?, 0);
        }
        Ok(())
    }
}
