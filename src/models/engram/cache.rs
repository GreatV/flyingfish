use super::ENGRAM_NATIVE_ROW_BYTES;
use anyhow::{Result, ensure};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Hash, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct CacheKey {
    pub(super) layer: usize,
    pub(super) row: u64,
}

#[derive(Default)]
struct FastCacheHasher(u64);

impl std::hash::Hasher for FastCacheHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

type FastBuildHasher = std::hash::BuildHasherDefault<FastCacheHasher>;

pub(super) const LFU_NONE: u32 = u32::MAX;
pub(super) const LFU_MAX_CAPACITY: usize = (LFU_NONE as usize) - 2;

struct LfuSlot {
    key: CacheKey,
    bucket: u32,
    prev: u32,
    next: u32,
}

struct FreqBucket {
    freq: u64,
    head: u32,
    tail: u32,
    prev: u32,
    next: u32,
}

pub struct NativeLfu {
    capacity: usize,
    entries: HashMap<CacheKey, u32, FastBuildHasher>,
    slab: Vec<u8>,
    slots: Vec<LfuSlot>,
    buckets: Vec<FreqBucket>,
    free_buckets: Vec<u32>,
    min_bucket: u32,
}

impl NativeLfu {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::with_hasher(FastBuildHasher::default()),
            slab: Vec::new(),
            slots: Vec::new(),
            buckets: Vec::new(),
            free_buckets: Vec::new(),
            min_bucket: LFU_NONE,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn native_bytes(&self) -> usize {
        self.entries.len() * ENGRAM_NATIVE_ROW_BYTES
    }

    fn alloc_bucket(&mut self, freq: u64, prev: u32, next: u32) -> Result<u32> {
        let bucket = FreqBucket {
            freq,
            head: LFU_NONE,
            tail: LFU_NONE,
            prev,
            next,
        };
        let idx = if let Some(reused) = self.free_buckets.pop() {
            self.buckets[reused as usize] = bucket;
            reused
        } else {
            ensure!(
                self.buckets.len() < LFU_NONE as usize,
                "engram LFU bucket count reached u32 sentinel"
            );
            let idx = self.buckets.len() as u32;
            self.buckets.push(bucket);
            idx
        };
        if prev != LFU_NONE {
            self.buckets[prev as usize].next = idx;
        } else {
            self.min_bucket = idx;
        }
        if next != LFU_NONE {
            self.buckets[next as usize].prev = idx;
        }
        Ok(idx)
    }

    fn free_bucket(&mut self, idx: u32) {
        let prev = self.buckets[idx as usize].prev;
        let next = self.buckets[idx as usize].next;
        if prev != LFU_NONE {
            self.buckets[prev as usize].next = next;
        } else {
            self.min_bucket = next;
        }
        if next != LFU_NONE {
            self.buckets[next as usize].prev = prev;
        }
        self.free_buckets.push(idx);
    }

    fn push_tail(&mut self, bucket: u32, slot: u32) {
        let tail = self.buckets[bucket as usize].tail;
        let s = &mut self.slots[slot as usize];
        s.bucket = bucket;
        s.prev = tail;
        s.next = LFU_NONE;
        if tail != LFU_NONE {
            self.slots[tail as usize].next = slot;
        } else {
            self.buckets[bucket as usize].head = slot;
        }
        self.buckets[bucket as usize].tail = slot;
    }

    fn unlink_slot(&mut self, slot: u32) -> u32 {
        let (bucket, prev, next) = {
            let s = &self.slots[slot as usize];
            (s.bucket, s.prev, s.next)
        };
        if prev != LFU_NONE {
            self.slots[prev as usize].next = next;
        } else {
            self.buckets[bucket as usize].head = next;
        }
        if next != LFU_NONE {
            self.slots[next as usize].prev = prev;
        } else {
            self.buckets[bucket as usize].tail = prev;
        }
        let s = &mut self.slots[slot as usize];
        s.prev = LFU_NONE;
        s.next = LFU_NONE;
        bucket
    }

    fn touch_slot(&mut self, slot: u32) -> Result<()> {
        let old_b = self.unlink_slot(slot);
        let old_freq = self.buckets[old_b as usize].freq;
        let new_freq = old_freq.saturating_add(1);
        if new_freq == old_freq {
            self.push_tail(old_b, slot);
            return Ok(());
        }
        let next_b = self.buckets[old_b as usize].next;
        let target_b = if next_b != LFU_NONE && self.buckets[next_b as usize].freq == new_freq {
            next_b
        } else {
            self.alloc_bucket(new_freq, old_b, next_b)?
        };
        self.push_tail(target_b, slot);
        if self.buckets[old_b as usize].head == LFU_NONE {
            self.free_bucket(old_b);
        }
        Ok(())
    }

    fn evict_one(&mut self) -> u32 {
        let b = self.min_bucket;
        debug_assert_ne!(b, LFU_NONE);
        let victim = self.buckets[b as usize].head;
        debug_assert_ne!(victim, LFU_NONE);
        self.unlink_slot(victim);
        if self.buckets[b as usize].head == LFU_NONE {
            self.free_bucket(b);
        }
        let key = self.slots[victim as usize].key;
        self.entries.remove(&key);
        victim
    }

    pub(super) fn get(&mut self, key: CacheKey) -> Result<Option<&[u8]>> {
        let Some(&slot) = self.entries.get(&key) else {
            return Ok(None);
        };
        self.touch_slot(slot)?;
        let start = slot as usize * ENGRAM_NATIVE_ROW_BYTES;
        Ok(Some(&self.slab[start..start + ENGRAM_NATIVE_ROW_BYTES]))
    }

    pub(super) fn insert_slice(&mut self, key: CacheKey, native: &[u8]) -> Result<()> {
        ensure!(
            native.len() == ENGRAM_NATIVE_ROW_BYTES,
            "engram native row holds {} bytes",
            native.len()
        );
        if let Some(&slot) = self.entries.get(&key) {
            self.touch_slot(slot)?;
            return Ok(());
        }
        if self.capacity == 0 {
            return Ok(());
        }
        ensure!(
            self.capacity <= LFU_MAX_CAPACITY,
            "engram LFU capacity {} exceeds u32 sentinel bound {LFU_MAX_CAPACITY}",
            self.capacity
        );
        let slot = if self.entries.len() >= self.capacity {
            self.evict_one()
        } else {
            ensure!(
                self.slots.len() < LFU_MAX_CAPACITY,
                "engram LFU slot count reached u32 sentinel bound"
            );
            let slot = self.slots.len() as u32;
            self.slots.push(LfuSlot {
                key,
                bucket: LFU_NONE,
                prev: LFU_NONE,
                next: LFU_NONE,
            });
            self.slab
                .resize(self.slab.len() + ENGRAM_NATIVE_ROW_BYTES, 0);
            slot
        };
        self.slots[slot as usize].key = key;
        let start = slot as usize * ENGRAM_NATIVE_ROW_BYTES;
        self.slab[start..start + ENGRAM_NATIVE_ROW_BYTES].copy_from_slice(native);
        let target_b =
            if self.min_bucket != LFU_NONE && self.buckets[self.min_bucket as usize].freq == 1 {
                self.min_bucket
            } else {
                self.alloc_bucket(1, LFU_NONE, self.min_bucket)?
            };
        self.push_tail(target_b, slot);
        self.entries.insert(key, slot);
        Ok(())
    }
}
