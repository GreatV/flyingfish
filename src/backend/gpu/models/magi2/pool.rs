//! MAGI-2 expert shard readers, slot assignment table, and GPU/host expert pool.
use super::*;

impl ExpertFiles {
    pub(super) fn open(dir: &Path, manifest: &TensorManifest, prefix: &str) -> Result<Self> {
        let mut readers = Vec::with_capacity(2);
        let (mut starts, mut bytes) = ([0u64; 2], [0u64; 2]);
        for (i, name) in ["W_gate_up", "W_down"].iter().enumerate() {
            let key = format!("{prefix}.mlp.moe_mlp.{name}");
            let entry = manifest
                .entries
                .get(&key)
                .with_context(|| format!("{key} missing from the manifest"))?;
            let slots = *entry.shape.first().context("expert tensor rank 0")?;
            ensure!(
                slots > 0 && entry.bytes.is_multiple_of(slots),
                "{key}: {} bytes over {slots} slots",
                entry.bytes
            );
            readers.push(SpanReader::open(&dir.join(&entry.shard), true)?);
            starts[i] = entry.data_start + entry.data_offsets[0];
            bytes[i] = (entry.bytes / slots) as u64;
        }
        Ok(Self {
            readers,
            starts,
            bytes,
        })
    }
}

impl Entries {
    /// `capacity` entries of which the first `fixed` (less than `capacity`) are fixed homes.
    pub(super) fn new(capacity: usize, fixed: usize) -> Result<Self> {
        ensure!(
            fixed < capacity,
            "{fixed} fixed expert entries leave no rotating entry of {capacity}"
        );
        Ok(Self {
            tags: vec![None; capacity],
            held: HashMap::new(),
            fixed,
            homes: 0,
            cursor: fixed,
        })
    }

    /// Entries outside the fixed homes; a pass assigns at most this many misses.
    pub(super) fn rotating(&self) -> usize {
        self.tags.len() - self.fixed
    }

    /// Entry of each of `slots` (ascending, at most the capacity) of `layer`, and the
    /// `(slot, entry)` pairs whose bytes must be read.
    pub(super) fn assign(&mut self, layer: usize, slots: &[usize]) -> Result<Assignment> {
        self.assign_avoiding(layer, slots, &[])
    }

    /// `assign` that also leaves the entries in `avoid` untouched.
    pub(super) fn assign_avoiding(
        &mut self,
        layer: usize,
        slots: &[usize],
        avoid: &[usize],
    ) -> Result<Assignment> {
        let capacity = self.tags.len();
        ensure!(
            slots.len() + avoid.len() <= capacity && slots.windows(2).all(|w| w[0] < w[1]),
            "{} expert slots beside {} kept entries are not ascending within {capacity}",
            slots.len(),
            avoid.len()
        );
        let mut pinned = vec![false; capacity];
        for &e in avoid {
            ensure!(e < capacity, "kept entry {e} outside {capacity}");
            pinned[e] = true;
        }
        let mut entry = vec![usize::MAX; slots.len()];
        for (i, &slot) in slots.iter().enumerate() {
            if let Some(&e) = self.held.get(&(layer, slot)) {
                entry[i] = e;
                pinned[e] = true;
            }
        }
        let mut misses = Vec::new();
        for (i, &slot) in slots.iter().enumerate() {
            if entry[i] != usize::MAX {
                continue;
            }
            let e = if self.homes < self.fixed {
                self.homes += 1;
                self.homes - 1
            } else {
                let mut probes = 0;
                while pinned[self.cursor] {
                    self.cursor = if self.cursor + 1 == capacity {
                        self.fixed
                    } else {
                        self.cursor + 1
                    };
                    probes += 1;
                    ensure!(
                        probes <= self.rotating(),
                        "no rotating expert entry is free in this pass"
                    );
                }
                let e = self.cursor;
                self.cursor = if e + 1 == capacity { self.fixed } else { e + 1 };
                e
            };
            pinned[e] = true;
            if let Some(old) = self.tags[e].take() {
                self.held.remove(&old);
            }
            self.tags[e] = Some((layer, slot));
            self.held.insert((layer, slot), e);
            entry[i] = e;
            misses.push((slot, e));
        }
        Ok((entry, misses))
    }

    /// Forgets every holding, the fixed homes included.
    pub(super) fn clear(&mut self) {
        self.tags.fill(None);
        self.held.clear();
        self.homes = 0;
        self.cursor = self.fixed;
    }
}

/// `[first, end)` ranges of `union` (ascending slots) in order: each holds at most `pass_slots`
/// slots and at most `budget` assignments (`offset[slot + 1] - offset[slot]` per slot). A slot of
/// more than `budget` assignments is an error.
pub(super) fn assignment_passes(
    union: &[usize],
    offset: &[usize],
    pass_slots: usize,
    budget: usize,
) -> Result<Vec<(usize, usize)>> {
    ensure!(pass_slots > 0, "expert passes of no slot");
    let (mut passes, mut first, mut assigned) = (Vec::new(), 0usize, 0usize);
    for (i, &slot) in union.iter().enumerate() {
        let n = offset[slot + 1] - offset[slot];
        ensure!(
            n <= budget,
            "expert slot {slot} holds {n} assignments beyond a pass budget of {budget}"
        );
        if i > first && (i - first == pass_slots || assigned + n > budget) {
            passes.push((first, i));
            (first, assigned) = (i, 0);
        }
        assigned += n;
    }
    if first < union.len() {
        passes.push((first, union.len()));
    }
    Ok(passes)
}

/// `[c0, c1)` passes of at most `MLP_ROWS` rows over `rows`.
pub(super) fn passes(rows: usize) -> Vec<(usize, usize)> {
    (0..rows)
        .step_by(MLP_ROWS)
        .map(|c0| (c0, (c0 + MLP_ROWS).min(rows)))
        .collect()
}

/// `(first row, end row, set)` of each of `ranges` within the pass `[c0, c1)`.
pub(super) fn chunk_parts(
    ranges: &[(usize, usize, usize)],
    (c0, c1): (usize, usize),
) -> Vec<(usize, usize, usize)> {
    ranges
        .iter()
        .map(|&(start, len, set)| (start.max(c0), (start + len).min(c1), set))
        .filter(|&(a, b, _)| a < b)
        .collect()
}

/// `(first host slot, first entry, length)` of each maximal run of `pairs` whose host slots and
/// entries both step by one.
pub(super) fn contiguous_runs(pairs: &[(usize, usize)]) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for &(h, e) in pairs {
        match runs.last_mut() {
            Some((h0, e0, n)) if h == *h0 + *n && e == *e0 + *n => *n += 1,
            _ => runs.push((h, e, 1)),
        }
    }
    runs
}

/// Byte offset of host slot `h` of tensor `t` (`W_gate_up`, `W_down`) in a host cache of
/// `capacity` slots laid out as one plane per tensor, `[t][slot][bytes[t]]`.
pub(super) fn plane_at(bytes: &[usize; 2], capacity: usize, t: usize, h: usize) -> usize {
    capacity * bytes[..t].iter().sum::<usize>() + h * bytes[t]
}

/// Slots in both ascending lists.
pub(super) fn overlap(previous: &[usize], current: &[usize]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < previous.len() && j < current.len() {
        match previous[i].cmp(&current[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                n += 1;
                i += 1;
                j += 1;
            }
        }
    }
    n
}

impl ExpertPool {
    /// `capacity` device entries and `host_capacity` pinned host slots on the device of `layer`.
    pub fn new(layer: &Layer, capacity: usize, host_capacity: usize) -> Result<Self> {
        let files = layer
            .experts
            .as_ref()
            .context("an expert pool is sized from a MoE layer")?;
        let slots = layer.moe.heads * layer.moe.experts * layer.moe.layers.len();
        ensure!(
            (1..=slots).contains(&capacity) && (1..=slots).contains(&host_capacity),
            "expert pool capacity {capacity}, host {host_capacity} outside 1..={slots}"
        );
        let bytes = files.bytes.map(|b| b as usize);
        let s = &layer.rt.device.stream;
        let slot_bytes: usize = bytes.iter().sum();
        let per_layer = layer.moe.heads * layer.moe.experts;
        let fixed = |entries: usize| entries - per_layer.min(entries.div_ceil(2));
        Ok(Self {
            half: layer.rt.half,
            entries: [
                s.alloc_zeros(capacity * bytes[0])?,
                s.alloc_zeros(capacity * bytes[1])?,
            ],
            bytes,
            capacity,
            tags: Entries::new(capacity, fixed(capacity))?,
            host: pinned_zeros(&layer.rt.device.ctx, host_capacity * slot_bytes)?,
            host_tags: Entries::new(host_capacity, fixed(host_capacity))?,
            copy: layer.rt.device.ctx.new_stream()?,
            prefetched: None,
            copied: None,
            scratch: None,
            moe_layers: layer.moe.layers.clone(),
            unions: HashMap::new(),
            counters: std::collections::BTreeMap::new(),
            loaded: 0,
        })
    }

    /// The largest pool that leaves free on the device of `layer` twice the counted `Work` bytes
    /// for `rows` tokens plus the step's state, Flash LSE, cuBLAS workspace and pool-entry page
    /// rounding, at most every slot of every MoE layer; the host cache takes half the host memory
    /// available to this process.
    pub fn fit(layer: &Layer, rows: usize) -> Result<Self> {
        let (free, _) = layer.rt.device.ctx.mem_get_info()?;
        let page = 2 << 20;
        let round = |bytes: usize| bytes.div_ceil(page) * page;
        let shape = WorkShape {
            hidden: layer.hidden,
            streams: layer.streams,
            heads: layer.heads,
            kv_heads: layer.kv_heads,
            head_dim: layer.head_dim,
            dense_ffn: layer.ffn,
            ffn: layer.ffn,
            moe_mid: layer.moe_mid,
            route_heads: layer.moe.heads,
            top_k: layer.moe.top_k,
            experts: layer.moe.experts,
        };
        let work_bytes = Work::shared_bytes(rows, shape, page);
        let wide = layer.streams * layer.hidden;
        let state_bytes = 2 * round(rows * wide * 2) + round(rows * layer.rotary * 4);
        let flash_bytes = round(rows * layer.heads * 4);
        let blas_bytes = round(layer.rt.blas.workspace_bytes());
        let keep = 2 * work_bytes + state_bytes + flash_bytes + blas_bytes + 2 * page;
        Self::beside(layer, free, keep)
    }

    /// The largest pool within `free` device bytes that leaves `keep` of them, and the host cache
    /// in half of `setup::host_memory`, each at most every slot of every MoE layer.
    pub(super) fn beside(layer: &Layer, free: usize, keep: usize) -> Result<Self> {
        let files = layer
            .experts
            .as_ref()
            .context("an expert pool is sized from a MoE layer")?;
        let slot_bytes: usize = files.bytes.iter().map(|&b| b as usize).sum();
        let capacity = free.saturating_sub(keep) / slot_bytes;
        let host =
            usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)? / 2 / slot_bytes;
        let slots = layer.moe.heads * layer.moe.experts * layer.moe.layers.len();
        ensure!(
            capacity > 0 && host > 0,
            "{free} free device bytes beside {keep} and the host budget hold no expert slot of {slot_bytes}"
        );
        Self::new(layer, capacity.min(slots), host.min(slots))
    }

    /// Entries this pool holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Expert slots read from the shards since the pool was created.
    pub fn loaded(&self) -> u64 {
        self.loaded
    }

    /// Supply counts per MoE layer.
    pub fn counters(&self) -> &std::collections::BTreeMap<usize, LayerCounters> {
        &self.counters
    }

    /// Records `union` (ascending) as `layer`'s routed slots of this step.
    pub(super) fn begin_layer(&mut self, layer: usize, union: &[usize]) {
        let previous = self
            .unions
            .insert(layer, union.to_vec())
            .unwrap_or_default();
        let c = self.counters.entry(layer).or_default();
        c.steps += 1;
        c.union += union.len() as u64;
        c.overlap += overlap(&previous, union) as u64;
    }

    /// Slots one pass holds: at most the rotating entries of either tier.
    pub(super) fn pass_slots(&self) -> usize {
        self.tags.rotating().min(self.host_tags.rotating())
    }

    /// Assigns the device entries of `slots` (ascending, at most `pass_slots`) of `layer` and reads
    /// the device misses the host cache lacks from the shards, after the copies of the last commit
    /// and of the last prefetch complete. A failed read forgets every holding.
    pub(super) fn prepare(
        &mut self,
        files: &ExpertFiles,
        layer: usize,
        slots: &[usize],
    ) -> Result<Prepared> {
        ensure!(
            files.bytes.map(|b| b as usize) == self.bytes,
            "expert slot bytes {:?} differ from the pool's {:?}",
            files.bytes,
            self.bytes
        );
        ensure!(
            slots.len() <= self.pass_slots(),
            "{} expert slots exceed a pass of {}",
            slots.len(),
            self.pass_slots()
        );
        let read = (|| -> Result<Prepared> {
            let (entries, misses) = self.tags.assign(layer, slots)?;
            let wanted: Vec<usize> = misses.iter().map(|&(slot, _)| slot).collect();
            let (host, reads) = self.host_tags.assign(layer, &wanted)?;
            for event in [&self.copied, &self.prefetched].into_iter().flatten() {
                event.synchronize()?;
            }
            self.read(files, &reads)?;
            let c = self.counters.entry(layer).or_default();
            c.disk_reads += reads.len() as u64;
            c.host_hits += (wanted.len() - reads.len()) as u64;
            self.loaded += reads.len() as u64;
            let copies = host
                .iter()
                .zip(&misses)
                .map(|(&h, &(_, e))| (h, e))
                .collect();
            Ok(Prepared {
                layer,
                entries,
                copies,
            })
        })();
        if read.is_err() {
            self.tags.clear();
            self.host_tags.clear();
        }
        read.with_context(|| format!("MAGI-2 layer {layer} expert read"))
    }

    /// Copies a prepared pass's device misses on `s` after the last prefetch and returns the device
    /// entry of each slot.
    pub(super) fn commit(&mut self, s: &Arc<CudaStream>, prepared: Prepared) -> Result<Vec<usize>> {
        if let Some(event) = self.prefetched.take() {
            s.wait(&event)?;
        }
        self.copy_runs(s, &prepared.copies)?;
        self.copied = Some(s.record_event(None)?);
        let c = self.counters.entry(prepared.layer).or_default();
        c.device_hits += (prepared.entries.len() - prepared.copies.len()) as u64;
        Ok(prepared.entries)
    }

    /// `(host slot, device entry)` pairs to the device on `s`, one copy per tensor for each run of
    /// consecutive host slots onto consecutive entries.
    fn copy_runs(&mut self, s: &Arc<CudaStream>, pairs: &[(usize, usize)]) -> Result<()> {
        let capacity = self.host_tags.tags.len();
        let bytes = self.bytes;
        let host = self.host.as_slice()?;
        for (h, e, n) in contiguous_runs(pairs) {
            for (t, entries) in self.entries.iter_mut().enumerate() {
                let width = bytes[t];
                let at = plane_at(&bytes, capacity, t, h);
                let dst = ptr_mut(entries, s) + (e * width) as u64;
                // SAFETY: the host slots are not reassigned before the stream that copies them is
                // synchronized or waited on, and the entry span lies inside the pool allocation.
                unsafe { htod_async(dst, &host[at..at + n * width], s)? };
            }
        }
        Ok(())
    }

    /// Reads `(slot, host slot)` pairs from the shards into the host cache (FP16 below sm80).
    fn read(&mut self, files: &ExpertFiles, pairs: &[(usize, usize)]) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        let capacity = self.host_tags.tags.len();
        let bytes = self.bytes;
        let host = self.host.as_mut_slice()?;
        for (t, reader) in files.readers.iter().enumerate() {
            let width = files.bytes[t];
            let requests: Vec<(u64, u64)> = pairs
                .iter()
                .map(|&(slot, _)| (files.starts[t] + slot as u64 * width, width))
                .collect();
            let alignment = reader.alignment as usize;
            let need = READ_SPAN_BYTES as usize + width as usize + 2 * alignment;
            if !self
                .scratch
                .as_ref()
                .is_some_and(|b| b.len() >= need && b.alignment() == alignment)
            {
                self.scratch = Some(AlignedBytes::new(need, alignment)?);
            }
            let scratch = self.scratch.as_mut().context("expert read scratch")?;
            reader.read_spans(&requests, READ_SPAN_BYTES, scratch, |i, read| {
                let at = plane_at(&bytes, capacity, t, pairs[i].1);
                host[at..at + read.len()].copy_from_slice(read);
                Ok(())
            })?;
        }
        if self.half {
            for (&(slot, h), t) in pairs.iter().flat_map(|p| (0..2).map(move |t| (p, t))) {
                let at = plane_at(&bytes, capacity, t, h);
                for pair in host[at..at + bytes[t]].as_chunks_mut::<2>().0 {
                    let v = bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32();
                    let f = half::f16::from_f32(v);
                    ensure!(
                        f.is_finite(),
                        "MAGI-2 expert slot {slot} holds {v}, outside FP16"
                    );
                    pair.copy_from_slice(&f.to_bits().to_le_bytes());
                }
            }
        }
        Ok(())
    }

    /// Copies, on the copy stream after `s`'s queued work, the host-cached slots of the next MoE
    /// layer's previous union into device entries outside `keep` (the current layer's entries);
    /// the next `commit` waits on the copies.
    pub(super) fn prefetch(
        &mut self,
        s: &Arc<CudaStream>,
        layer: usize,
        keep: &[usize],
    ) -> Result<()> {
        let Some(&next) = self.moe_layers.iter().find(|&&l| l > layer) else {
            return Ok(());
        };
        let Some(previous) = self.unions.get(&next) else {
            return Ok(());
        };
        let room = self.tags.rotating().saturating_sub(keep.len());
        let wanted: Vec<usize> = previous
            .iter()
            .copied()
            .filter(|&slot| {
                !self.tags.held.contains_key(&(next, slot))
                    && self.host_tags.held.contains_key(&(next, slot))
            })
            .take(room)
            .collect();
        if wanted.is_empty() {
            return Ok(());
        }
        let (_, misses) = self.tags.assign_avoiding(next, &wanted, keep)?;
        let copy = self.copy.clone();
        copy.wait(&s.record_event(None)?)?;
        let pairs = misses
            .iter()
            .map(|&(slot, e)| {
                let h = self.host_tags.held.get(&(next, slot));
                Ok((*h.context("prefetched slot left the host cache")?, e))
            })
            .collect::<Result<Vec<_>>>()?;
        self.copy_runs(&copy, &pairs)?;
        self.prefetched = Some(copy.record_event(None)?);
        self.counters.entry(next).or_default().prefetched += misses.len() as u64;
        Ok(())
    }
}
