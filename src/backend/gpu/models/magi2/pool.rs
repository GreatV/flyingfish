//! Ordered two-plane expert supply.
use super::*;
use crate::generate::prefill::pinned_mapping_bytes;

impl ExpertFiles {
    pub(super) fn open(dir: &Path, manifest: &TensorManifest, prefix: &str) -> Result<Self> {
        let plane = |name: &str| {
            let key = format!("{prefix}.mlp.moe_mlp.{name}");
            manifest
                .entries
                .get(&key)
                .cloned()
                .with_context(|| format!("{key} missing"))
        };
        Ok(Self {
            dir: dir.to_owned(),
            planes: [plane("W_gate_up")?, plane("W_down")?],
        })
    }
}

impl ExpertPool {
    fn build(
        rt: &Rc<Runtime>,
        m: &Magi2Moe,
        files: &[(usize, ExpertFiles)],
        plan: SupplyPlan,
    ) -> Result<Self> {
        let SupplyPlan {
            staging,
            width,
            device,
            host,
            depth,
            ring,
        } = plan;
        let dir = &files.first().context("no expert layers")?.1.dir;
        let (indices, planes): (Vec<_>, Vec<_>) =
            files.iter().map(|(i, f)| (*i, f.planes.each_ref())).unzip();
        let geometry = ExpertGeometry {
            layers: u32::try_from(planes.len())?,
            first_layer: 0,
            experts: u32::try_from(m.heads * m.experts)?,
            hidden: EXPERT_WIDTH as u32,
            intermediate: u32::try_from(m.expert_ffn)?,
            top_k: 1,
        };
        ensure!(
            width > 0 && m.experts.is_multiple_of(width),
            "batch crosses a routing head"
        );
        let catalogue = Arc::new(ExpertCatalogue::fused_batches(
            geometry,
            u32::try_from(width)?,
            &planes,
        )?);
        let gate_bytes = usize::try_from(catalogue.layout().down_offset())?;
        let bytes = usize::try_from(catalogue.slot_bytes())?;
        let count = planes.len() * catalogue.geometry().experts as usize;
        ensure!(
            device + host <= count
                && staging >= 2
                && ring > staging
                && ring >= depth
                && (staging == 2 || (device == 0 && staging <= m.heads * m.experts / width)),
            "invalid expert placement"
        );
        let reader = Reader::scan(
            &rt.device,
            dir,
            &catalogue,
            ring,
            depth,
            READ_SPAN_BYTES,
            rt.half,
        )?;
        let copy = rt.device.ctx.new_stream()?;
        let slots = if device == count {
            device
        } else {
            device + staging
        };
        let entries = (0..slots)
            .map(|_| unsafe { allocate(&copy, bytes) }.context("MAGI-2 expert staging"))
            .collect::<Result<Vec<_>>>()?;
        let schedule = |i: usize, n: usize, k: usize| (i + 1) * k / n != i * k / n;
        let (mut d, mut h) = (0, 0);
        let batches: Vec<_> = (0..count)
            .map(|i| {
                if schedule(i, count, device) {
                    d += 1;
                    Batch::Device(d - 1)
                } else if schedule(i - d, count - device, host) {
                    h += 1;
                    Batch::Host(h - 1)
                } else {
                    Batch::Disk
                }
            })
            .collect();
        let mut pool = Self {
            reader,
            buffers: Vec::new(),
            rt: rt.clone(),
            admitted: [0; 3],
            workspace: (0, 0),
            blocks: Blocks::whole(usize::MAX),
            layers: Rc::default(),
            indices,
            copy,
            entries,
            host: Vec::new(),
            batches,
            order: Vec::new(),
            pending: VecDeque::new(),
            issued: 0,
            width,
            gate_bytes,
            events: Events::new(&rt.device.ctx, ring + staging + 3)?,
            consumed: (0..staging).map(|_| None).collect(),
            ready: VecDeque::with_capacity(staging),
            loaded: 0,
            turn: 0,
            failed: false,
        };
        for i in 0..count {
            if matches!(pool.batches[i], Batch::Disk) {
                pool.order.push(i);
                continue;
            }
            pool.enqueue(i)?;
            if pool.pending.len() >= ring - staging {
                pool.load_resident(&rt.device, bytes)?;
            }
        }
        while !pool.pending.is_empty() {
            pool.load_resident(&rt.device, bytes)?;
        }
        pool.copy.synchronize()?;
        pool.reader.reclaim_completed()?;
        Ok(pool)
    }

    fn enqueue(&mut self, index: usize) -> Result<()> {
        let slot = self.reader.enqueue_batch(self.issued, index)?;
        self.pending.push_back((index, slot));
        self.issued += 1;
        Ok(())
    }

    fn load_resident(&mut self, device: &Device, bytes: usize) -> Result<()> {
        let (id, ring) = self
            .pending
            .pop_front()
            .context("missing permanent batch")?;
        match self.batches[id] {
            Batch::Device(dst) => {
                self.reader.upload_batch(
                    ring,
                    &mut self.entries[dst],
                    &self.copy,
                    &mut self.events,
                )?;
            }
            Batch::Host(slot) => {
                ensure!(slot == self.host.len(), "out of order host load");
                self.reader.disk.await_read(ring)?;
                let mut host = pinned_zeros(&device.ctx, bytes / 2)?;
                self.reader
                    .disk
                    .values(ring)?
                    .copy_logical(host.as_mut_slice()?)?;
                self.host.push(host);
            }
            Batch::Disk => anyhow::bail!("disk batch in resident schedule"),
        }
        self.loaded += self.width as u64;
        Ok(())
    }

    /// The fixed scan has no dependency on the current route histogram.
    fn pump(&mut self) -> Result<()> {
        let limit = self.reader.disk.ring_slots() as usize - self.consumed.len();
        while self.pending.len() < limit && self.issued < self.order.len() {
            self.enqueue(self.order[self.issued])?;
        }
        Ok(())
    }

    pub(super) fn start(&mut self) -> Result<()> {
        ensure!(
            !self.failed && self.ready.is_empty() && self.pending.is_empty(),
            "previous expert scan incomplete"
        );
        self.failed = true;
        self.issued = 0;
        self.pump()?;
        self.stage(0)
    }

    fn stage(&mut self, id: usize) -> Result<()> {
        let Some(&batch) = self.batches.get(id) else {
            return Ok(());
        };
        if matches!(batch, Batch::Device(_)) {
            return Ok(());
        }
        let turn = self.turn;
        self.turn = (turn + 1) % self.consumed.len();
        if let Some(last) = self.consumed[turn].take() {
            self.copy.wait(&last.event)?;
        }
        let dst = self.entries.len() - self.consumed.len() + turn;
        let entry = &mut self.entries[dst];
        let ticket = match batch {
            Batch::Host(i) => {
                let host = self.host[i].as_slice()?;
                // SAFETY: the cache stays immutable until the copy stream drains.
                unsafe {
                    htod_async(ptr_mut(entry, &self.copy), host, &self.copy)?;
                }
                self.events.record(&self.copy)?
            }
            Batch::Disk => {
                let (next, ring) = self.pending.pop_front().context("expert queue empty")?;
                ensure!(next == id, "expected expert batch {id}, got {next}");
                let result = self
                    .reader
                    .upload_batch(ring, entry, &self.copy, &mut self.events)?;
                self.loaded += self.width as u64;
                self.pump()?;
                result
            }
            Batch::Device(_) => unreachable!(),
        };
        self.ready.push_back((id, dst, ticket));
        Ok(())
    }

    pub(super) fn prefetch(&mut self) -> Result<()> {
        if self.consumed.len() > 2 {
            let first = self.ready.front().context("missing layer start")?.0;
            for id in first + 1..first + self.consumed.len() {
                self.stage(id)?;
            }
        }
        Ok(())
    }

    fn current_slot(&self) -> usize {
        let n = self.consumed.len();
        (self.turn + n - 1 - self.ready.len()) % n
    }

    pub(super) fn acquire(
        &mut self,
        s: &Arc<CudaStream>,
        layer: usize,
        start: usize,
    ) -> Result<(usize, [u64; 2])> {
        let i = self
            .indices
            .binary_search(&layer)
            .ok()
            .context("layer outside expert scan")?;
        let n = self.batches.len() / self.indices.len();
        ensure!(
            start.is_multiple_of(self.width) && start / self.width < n,
            "invalid expert slot {start}"
        );
        let id = i * n + start / self.width;
        let entry = match *self.batches.get(id).context("expert batch outside plan")? {
            Batch::Device(slot) => slot,
            _ => {
                let (expected, slot, done) =
                    self.ready.pop_front().context("missing expert upload")?;
                ensure!(
                    expected == id
                        && slot == self.entries.len() - self.consumed.len() + self.current_slot(),
                    "wrong expert upload {expected}, expected {id}"
                );
                s.wait(&done.event)?;
                slot
            }
        };
        let gate = ptr(&self.entries[entry], s);
        Ok((id, [gate, gate + self.gate_bytes as u64]))
    }

    pub(super) fn release(&mut self, s: &Arc<CudaStream>, id: usize) -> Result<()> {
        if !matches!(self.batches[id], Batch::Device(_)) {
            let slot = self.current_slot();
            self.consumed[slot] = Some(self.events.record(s)?);
        }
        Ok(())
    }

    pub(super) fn advance(&mut self, id: usize) -> Result<()> {
        let n = self.consumed.len();
        if n == 2 {
            return self.stage(id + 1);
        }
        let per_layer = self.batches.len() / self.indices.len();
        if id % per_layer + n <= per_layer {
            self.stage(id + n)?;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<()> {
        ensure!(
            self.pending.is_empty() && self.issued == self.order.len() && self.ready.is_empty(),
            "unconsumed expert batches"
        );
        self.failed = false;
        Ok(())
    }

    pub fn loaded(&self) -> u64 {
        self.loaded
    }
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

fn host_charge(bytes: usize) -> usize {
    bytes + crate::generate::prefill::pinned_host_overhead(bytes)
}

impl SupplyBudget {
    pub(super) fn detect(
        device: &Device,
        dir: &Path,
        expert_ffn: usize,
    ) -> Result<(Self, (usize, usize))> {
        use crate::generate::prefill::{device_reserve, host_reserve};
        model::finish_stage(device)?;
        let (free, total) = device.ctx.mem_get_info()?;
        let host = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
        Ok((
            Self {
                device_reserve: device_reserve(total),
                segment: crate::backend::gpu::ops::sparse::pool_segment(device)?,
                page: device.allocation_granularity()?,
                host_reserve: host_reserve(host),
                alignment: usize::try_from(crate::experts::disk::directory_alignment(dir)?)?,
                unified: device.unified_pool()?,
                expert_sub: expert_sub_cap(&device.info, expert_ffn),
            },
            (free, host),
        ))
    }

    pub(super) fn buffer(&self, spec: &Magi2Spec, i: usize) -> usize {
        // Per table: aligned destination and file prefix. Unit scales cover the final read tail.
        layer_bytes(spec, i, |bytes| bytes + 2 * self.alignment)
    }

    pub(super) fn largest(&self, spec: &Magi2Spec) -> usize {
        (0..spec.layers)
            .map(|i| self.buffer(spec, i))
            .max()
            .unwrap_or(0)
    }

    pub(super) fn pinned_layer(&self, bytes: usize) -> usize {
        (bytes + 12).next_multiple_of(self.alignment)
    }

    pub(super) fn pin(
        &self,
        n: usize,
        bytes: usize,
        space: usize,
        ram: &mut usize,
        leaves: &mut usize,
    ) -> usize {
        let leaf = pinned_mapping_bytes(1, bytes, 1, self.unified);
        let mut take = n.min(*ram / host_charge(bytes));
        if let Some(limit) =
            ((space / self.page * self.page).saturating_sub(*leaves)).checked_div(leaf)
        {
            take = take.min(limit);
        }
        *leaves += take * leaf;
        *ram -= take * host_charge(bytes);
        take
    }

    // (GPU staging slots, ring slots). Per-layer upload spill caps staging; overlap must exceed extra disk time.
    // dma and disk are bytes/s. expert_time is seconds per layer.
    pub(super) fn rolling(
        &self,
        spec: &Magi2Spec,
        tables: &[usize],
        (space, ram): (usize, usize),
        (batch, per_layer, workers, target): (usize, usize, usize, usize),
        (disk, dma, expert_time): (f64, f64, f64),
    ) -> (usize, usize) {
        let m = &spec.moe;
        let ring_len = batch + 2 * self.alignment;
        let stride = batch.next_multiple_of(self.page);
        let buffer = m
            .layers
            .iter()
            .map(|&i| self.buffer(spec, i))
            .max()
            .unwrap_or(0);
        let layers = tables.iter().sum::<usize>();
        let spill = per_layer as f64 - dma * expert_time / batch as f64;
        for d in (3..=per_layer.min(spill.ceil() as usize)).rev() {
            let overlap = (d - 1) as f64 * batch as f64 / dma;
            if overlap * disk * m.layers.len() as f64 <= layers as f64 {
                break;
            }
            let Some(space) = space.checked_sub((d * stride).next_multiple_of(self.segment)) else {
                continue;
            };
            let (mut ram, mut leaves) = (ram, 0);
            let mut pin = |n, b| self.pin(n, b, space, &mut ram, &mut leaves);
            if pin(2, buffer) < 2
                || tables.iter().enumerate().any(|(i, &bytes)| {
                    !m.layers.contains(&i) && pin(1, self.pinned_layer(bytes)) == 0
                })
            {
                continue;
            }
            let r = pin((target - 2 + d).max(per_layer), ring_len);
            if r >= per_layer && r >= workers + d {
                return (d, r);
            }
        }
        (2, target)
    }

    pub(super) fn staging(&self, spec: &Magi2Spec, batch: usize) -> usize {
        (2 * batch.next_multiple_of(self.page)).next_multiple_of(self.segment)
            + pinned_mapping_bytes(3, batch + 2 * self.alignment, self.page, self.unified)
            + pinned_mapping_bytes(2, self.largest(spec), self.page, self.unified)
    }

    // Two time vectors, RoPE, time embedding and three Euler buffers beyond the live inputs.
    pub(super) fn forward_host_bytes(spec: &Magi2Spec, rows: [usize; 3]) -> usize {
        let time = crate::models::magi2::SamplerConfig::OFFICIAL.time_channels;
        let extra = 3 * (rows[0] * spec.video_in + rows[1] * spec.audio_in);
        4 * (rows.iter().sum::<usize>() * (2 + spec.rotary_dim() + time) + extra)
    }

    /// All layers streamed, two device batches and three registered ring slots.
    pub(super) fn minimum(
        &self,
        spec: &Magi2Spec,
        rows: [usize; 3],
        width: usize,
    ) -> Result<(usize, usize)> {
        ensure!(
            !spec.moe.layers.is_empty() && spec.moe_mid() / spec.moe.heads == EXPERT_WIDTH,
            "unsupported MAGI-2 expert geometry"
        );
        let batch = batch_bytes(spec, width)?;
        let keep = forward_reservation_bytes(
            spec,
            self.page,
            rows,
            streamed_pair_bytes(spec, &vec![true; spec.layers]),
            width,
            self.expert_sub,
        )?;
        let gpu = keep + self.staging(spec, batch);
        let host = 3 * host_charge(batch + 2 * self.alignment)
            + 2 * host_charge(self.largest(spec))
            + Self::forward_host_bytes(spec, rows)
            + if self.unified { gpu } else { 0 };
        Ok((gpu + self.device_reserve, host + self.host_reserve))
    }

    /// Largest admitted width and device ceiling beside the three ring slots.
    pub(super) fn select(
        &self,
        spec: &Magi2Spec,
        rows: [usize; 3],
        (free, host): (usize, usize),
    ) -> Result<(usize, usize)> {
        let mut width = expert_width(spec.moe.experts, 64)?;
        loop {
            let (need, host_need) = self.minimum(spec, rows, width)?;
            if free >= need && host >= host_need {
                let mut spare = free - need;
                if self.unified {
                    spare = spare.min(host - host_need);
                }
                return Ok((width, need - self.device_reserve + spare));
            }
            ensure!(
                width > 1,
                "MAGI-2 forward needs {need} device and {host_need} host bytes, available {free}/{host}"
            );
            width = expert_width(spec.moe.experts, width / 2)?;
        }
    }
}

fn batch_bytes(spec: &Magi2Spec, width: usize) -> Result<usize> {
    (6 * EXPERT_WIDTH * width)
        .checked_mul(spec.moe.expert_ffn)
        .context("MAGI-2 expert batch size overflow")
}

fn expert_width(experts: usize, limit: usize) -> Result<usize> {
    (1..=64.min(experts).min(limit))
        .rev()
        .find(|&n| experts.is_multiple_of(n))
        .context("no expert batch fits beside the forward workspace")
}

impl Model {
    pub(super) fn supply(&self, plan: SupplyPlan) -> Result<ExpertPool> {
        let m = &self.spec.moe;
        let files = (0..self.spec.layers)
            .filter(|i| m.layers.contains(i))
            .map(|i| {
                let prefix = format!("block.layers.{i}");
                ExpertFiles::open(&self.dir, &self.manifest, &prefix).map(|files| (i, files))
            })
            .collect::<Result<Vec<_>>>()?;
        ExpertPool::build(&self.rt, m, &files, plan)
    }

    pub(super) fn load(&self, i: usize, placement: Placement) -> Result<Layer> {
        Layer::load(
            self.rt.clone(),
            (&self.spec, &self.checkpoint, &self.manifest),
            &self.dir,
            (i, placement),
        )
    }

    /// One L0 attention plus the dense prefix priced at the full L0 duration.
    pub(super) fn pause(&self, counts: [usize; 3], blocks: Blocks, width: usize) -> Result<f64> {
        let s = &self.rt.device.stream;
        let spec = &self.spec;
        let rows: usize = counts.iter().sum();
        let dim = spec.rotary_dim();
        let mut identity = vec![0f32; rows * dim];
        for row in identity.chunks_exact_mut(dim) {
            row[dim / 2..].fill(1.);
        }
        let shape = WorkShape::of(spec, self.expert_sub);
        let mut arena = Arena::new(
            s,
            shape,
            rows,
            forward_bytes(
                spec,
                self.rt.device.allocation_granularity()?,
                counts,
                0,
                width,
                blocks,
                self.expert_sub,
            ),
        )?;
        let mut state = arena.take::<bf16>(s, rows * spec.streams * spec.hidden)?;
        let table = arena.copy(s, &identity)?;
        #[cfg(test)]
        tests::check_probe_table(s, &table, dim)?;
        let mut work = Work::new(s, rows, spec.hidden, spec.streams, blocks, arena)?;
        let layer = self.load(0, Placement::Device)?;
        let w = layer.resident().context("probe weights missing")?;
        let mut ranges = Vec::new();
        let mut start = 0;
        for (m, len) in counts.into_iter().enumerate() {
            if len > 0 {
                ranges.push(in_sets((start, len, m), layer.sets));
            }
            start += len;
        }
        let dense = spec.moe.layers[0] as f64;
        self.rt.prepare_faults(s)?;
        s.synchronize()?;
        let now = std::time::Instant::now();
        layer.attention_half(
            s,
            &mut state,
            &table,
            (&ranges, &[(0, rows)]),
            (w, &mut work),
        )?;
        s.synchronize()?;
        let attention = now.elapsed().as_secs_f64();
        if let Mlp::Dense { gate_up, down } = &w.mlp {
            layer.mlp_half(s, &mut state, &ranges, (gate_up, down), (w, &mut work))?;
            s.synchronize()?;
        }
        let elapsed = attention + dense * now.elapsed().as_secs_f64();
        self.rt.finish_faults(s, "MAGI-2 supply probe")?;
        Ok(elapsed)
    }

    /// One measured pause per device, binary, model, precision and execution shape.
    fn supply_pause(&self, rows: [usize; 3], blocks: Blocks, width: usize) -> Result<f64> {
        use crate::backend::gpu::calibrate::{closure::write_cache, key};
        let spec = &self.spec;
        let id = key(&self.rt.device.ctx)?;
        let signature = format!(
            "{spec:?} {:?} {rows:?} {} {} {width} {}",
            self.rt.half,
            blocks.query,
            blocks.cache_norm,
            id.tag()
        );
        let slug = crate::generate::prefix_state::sha256(signature.as_bytes());
        let runtime = self.rt.blas.runtime().context("missing MAGI-2 runtime")?;
        let path = runtime.join(format!("magi2-pause-{slug}.json"));
        match std::fs::read(&path) {
            Ok(bytes) => {
                let (stored, seconds): (String, f64) = serde_json::from_slice(&bytes)
                    .with_context(|| format!("parse {}", path.display()))?;
                ensure!(
                    stored == slug && seconds.is_finite() && seconds > 0.,
                    "invalid supply pause {}",
                    path.display()
                );
                return Ok(seconds);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
        }
        let seconds = self.pause(rows, blocks, width)?;
        ensure!(
            seconds.is_finite() && seconds > 0.,
            "invalid MAGI-2 pause {seconds}"
        );
        write_cache(&path, &(slug, seconds))?;
        Ok(seconds)
    }

    /// Placement and peak memory are fixed for the admitted modality row counts.
    pub fn expert_pool(&self, rows: [usize; 3]) -> Result<ExpertPool> {
        let spec = &self.spec;
        let m = &spec.moe;
        let (budget, available) =
            SupplyBudget::detect(&self.rt.device, &self.dir, spec.moe.expert_ffn)?;
        let (page, segment, unified) = (budget.page, budget.segment, budget.unified);
        let mut streamed = vec![true; spec.layers];
        let stream = streamed_pair_bytes(spec, &streamed);
        let plan = |free| -> Result<_> {
            let (width, gpu) = budget.select(spec, rows, (free, available.1))?;
            let batch = batch_bytes(spec, width)?;
            let space = Some(gpu - budget.staging(spec, batch));
            let (keep, blocks) =
                forward_plan(spec, page, rows, stream, width, space, budget.expert_sub)?;
            Ok((width, gpu, batch, keep, blocks))
        };
        let (width, gpu, batch, _, blocks) = plan(available.0)?;
        let total = m.heads * m.experts * m.layers.len();
        let layers = (0..spec.layers)
            .map(|i| streamed_layer_bytes(spec, i, page))
            .sum::<usize>();
        let all_gpu = (layers + total / width * batch.next_multiple_of(page))
            .next_multiple_of(segment)
            + forward_bytes(spec, page, rows, 0, width, blocks, budget.expert_sub)
            + pinned_mapping_bytes(3, batch + 2 * budget.alignment, page, unified);
        let (workers, rate) = if all_gpu <= gpu {
            (1, 0.)
        } else {
            let calibration = crate::backend::gpu::weights::disk_read::dense_supply_workers(
                &self.dir,
                &self.manifest,
                self.rt.blas.runtime(),
            )?;
            (calibration.workers, calibration.rate)
        };
        let pause = if all_gpu <= gpu {
            0.
        } else {
            self.supply_pause(rows, blocks, width)
                .context("MAGI-2 supply probe")?
        };
        let scan = batch * (m.heads * m.experts / width);
        let dma = if !unified && rate * pause >= scan as f64 {
            Some(crate::backend::gpu::calibrate::pinned_h2d_rate(
                &self.rt.device,
                self.rt.blas.runtime(),
            )?)
        } else {
            None
        };
        model::trim(&self.rt.device)?;
        let free = self.rt.device.ctx.mem_get_info()?.0;
        let (width, mut gpu, batch, keep, blocks) = plan(free)?;
        let stride = batch.next_multiple_of(page);
        let count = total / width;
        let reserve = |mask: &[bool]| {
            let stream = streamed_pair_bytes(spec, mask);
            forward_bytes(spec, page, rows, stream, width, blocks, budget.expert_sub)
        };
        let slots = (2 * stride).next_multiple_of(segment);
        let mut ram =
            available.1 - budget.host_reserve - SupplyBudget::forward_host_bytes(spec, rows);
        let peak = self.rt.device.info.peak_tensor_ops_per_second(false)?;
        let expert_time =
            (6 * EXPERT_WIDTH * m.expert_ffn * m.heads * m.top_k * rows.iter().sum::<usize>())
                as f64
                / peak;
        let ahead = (batch * (m.heads * m.experts / width)) as f64 - rate * expert_time;
        let target = ((ahead.min(rate * pause).max(0.) / batch as f64).ceil() as usize + 3)
            .max(workers + 2)
            .min(count.max(3));
        let ring_len = batch + 2 * budget.alignment;
        let max = budget.largest(spec);
        let map = pinned_mapping_bytes(2, max, page, unified);
        let per_layer = count / m.layers.len();
        let tables: Vec<_> = (0..spec.layers)
            .map(|i| layer_weight_bytes(&self.manifest, i))
            .collect();
        let (staging, target) = match dma {
            Some(bandwidth) => budget.rolling(
                spec,
                &tables,
                (gpu - keep, ram),
                (batch, per_layer, workers, target),
                (rate, bandwidth, expert_time),
            ),
            None => (2, target),
        };
        let mut leaves = 0;
        let mut pin =
            |n, bytes, space, ram: &mut usize| budget.pin(n, bytes, space, ram, &mut leaves);
        let reserved = if unified { keep + slots } else { 0 };
        ram -= reserved + 2 * host_charge(max);
        let ring = pin(
            target.min(workers + 2),
            ring_len,
            gpu - keep - slots - map,
            &mut ram,
        );
        if unified {
            ram += reserved;
            gpu = gpu.min(ram);
            ram -= gpu;
        }
        ram += 2 * host_charge(max);
        let ring_map = pinned_mapping_bytes(ring, ring_len, page, unified) + map;
        let mut layer = 0;
        let mut placement = vec![Placement::Disk; spec.layers];
        let mut order: Vec<_> = (0..spec.layers).collect();
        order.sort_by_key(|i| m.layers.contains(i));
        let mut resident: usize = self
            .manifest
            .entries
            .iter()
            .filter(|(name, _)| !name.starts_with("block.layers."))
            .map(|(_, e)| e.bytes)
            .sum();
        for &i in order.iter().take_while(|_| staging == 2) {
            let bytes = streamed_layer_bytes(spec, i, page);
            streamed[i] = false;
            let pool = (layer + bytes + 2 * stride).next_multiple_of(segment);
            if pool + reserve(&streamed) + ring_map <= gpu {
                layer += bytes;
                placement[i] = Placement::Device;
                resident += tables[i];
            } else {
                streamed[i] = true;
            }
        }
        let keep = reserve(&streamed);
        let slots = if staging == 2 {
            (((gpu - keep - ring_map) / segment * segment - layer) / stride).min(count)
        } else {
            staging
        };
        let device = if staging == 2 && slots == count {
            count
        } else {
            slots - staging
        };
        let pooled = (layer + slots * stride).next_multiple_of(segment);
        let space = gpu - keep - pooled;
        order.retain(|&i| placement[i] == Placement::Disk);
        order.sort_by_key(|&i| std::cmp::Reverse(budget.buffer(spec, i)));
        let pinned = if staging > 2 {
            order.sort_by_key(|i| m.layers.contains(i));
            spec.layers - m.layers.len()
        } else {
            let size = |n| order.get(n).map_or(0, |&i| budget.buffer(spec, i));
            usize::from(size(0) > 2 * size(1))
        };
        let buffer = order.get(pinned).map_or(0, |&i| budget.buffer(spec, i));
        for &i in &order[..pinned] {
            let bytes = tables[i];
            ensure!(
                pin(1, budget.pinned_layer(bytes), space, &mut ram) == 1,
                "no space for largest layer"
            );
            placement[i] = Placement::Pinned;
            resident += bytes;
        }
        if buffer > 0 {
            ensure!(
                pin(2, buffer, space, &mut ram) == 2,
                "no space for layer buffers"
            );
        }
        let ring = ring + pin(target - ring, ring_len, space, &mut ram);
        for i in order {
            let p = &mut placement[i];
            if *p == Placement::Disk {
                let bytes = tables[i];
                if pin(1, budget.pinned_layer(bytes), space, &mut ram) == 1 {
                    resident += bytes;
                    *p = Placement::Pinned;
                }
            }
        }
        ensure!(staging == 2 || ring == target, "incomplete rolling ring");
        let depth = workers.min(ring - staging);
        let host = pin(count - device, batch, space, &mut ram);
        let disk = placement.iter().filter(|p| **p == Placement::Disk).count();
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"expert_supply":{"staging":staging,"dma":dma,"width":width,"ring":ring,"workers":depth,
                "ring_bytes":ring*host_charge(ring_len),"device_batches":device,"host_batches":host,
                "start_free":available.0,"layer_bytes":layer,"slot_bytes":slots*stride,
                "calibration_bytes":available.0.saturating_sub(free),"mapping_bytes":leaves.next_multiple_of(page),
                "pool_padding":pooled-layer-slots*stride,
                "rate":rate,"pause":pause,"forward_bytes":keep,"device_reserve":budget.device_reserve, "query_rows":blocks.query, "cache_norm":blocks.cache_norm,
                "resident_bytes":resident+(device+host)*batch,"disk_layers":disk, "layer_buffers":if disk>0 {2*buffer} else {0},
                "disk_batches":count-device-host}})
            );
        }
        let mut pool = self.supply(SupplyPlan {
            staging,
            width,
            device,
            host,
            ring,
            depth,
        })?;
        if disk > 0 {
            for _ in 0..2 {
                pool.buffers
                    .push(pinned_zeros(&self.rt.device.ctx, buffer)?);
            }
        }
        pool.admitted = rows;
        pool.blocks = blocks;
        pool.workspace = (keep, streamed_pair_bytes(spec, &streamed));
        let mut pending = Vec::new();
        let half = self.rt.half;
        for (i, &place) in placement.iter().enumerate() {
            if place == Placement::Pinned {
                let (checkpoint, manifest) = (self.checkpoint.clone(), self.manifest.clone());
                let read = pool.reader.disk.enqueue_setup(pending.len(), move || {
                    Layer::fill(&checkpoint, &manifest, i, half, budget.alignment)
                })?;
                pending.push((i, read));
            }
        }
        let mut layers = Vec::with_capacity(spec.layers);
        for (i, place) in placement.into_iter().enumerate() {
            if place != Placement::Pinned {
                layers.push(
                    self.load(i, place)
                        .with_context(|| format!("MAGI-2 layer {i} setup"))?,
                );
            }
        }
        for (i, read) in pending {
            let data = read.recv().context("resident layer reader stopped")??;
            let home = Layer::register(&self.rt, data)?;
            layers.push(Layer::assemble(
                self.rt.clone(),
                &self.spec,
                &self.manifest,
                &self.dir,
                i,
                home,
            )?);
        }
        layers.sort_unstable_by_key(|l| l.index);
        pool.layers = Rc::new(layers);
        Ok(pool)
    }
}

impl ExpertPool {
    /// Expert batches for a standalone layer.
    pub fn fit(layer: &Layer, rows: usize) -> Result<Self> {
        let (free, total) = layer.rt.device.free_bytes()?;
        let page = layer.rt.device.allocation_granularity()?;
        let width = expert_width(layer.moe.experts, 64)?;
        let keep = layer.workspace(rows, width)?;
        let available = free.saturating_sub(crate::generate::prefill::device_reserve(total) + keep);
        let slots =
            available / (width * 6 * EXPERT_WIDTH * layer.moe.expert_ffn).next_multiple_of(page);
        let count = layer.moe.heads * layer.moe.experts / width;
        ensure!(
            slots >= count.min(2),
            "insufficient device bytes for expert layer"
        );
        let device = if slots >= count { count } else { slots - 2 };
        Self::build(
            &layer.rt,
            &layer.moe,
            &[(
                layer.index,
                layer.experts.clone().context("not an expert layer")?,
            )],
            SupplyPlan {
                staging: 2,
                width,
                device,
                host: 0,
                depth: 1,
                ring: 3,
            },
        )
    }
}

impl Layer {
    pub(super) fn shape(&self) -> WorkShape {
        WorkShape {
            hidden: self.hidden,
            streams: self.streams,
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            dense_ffn: self.ffn,
            ffn: self.ffn,
            moe_mid: self.moe_mid,
            route_heads: self.moe.heads,
            top_k: self.moe.top_k,
            experts: self.moe.experts,
            expert_ffn: self.moe.expert_ffn,
            expert_sub: self.expert_sub,
        }
    }
    pub(super) fn workspace(&self, rows: usize, width: usize) -> Result<usize> {
        Ok(
            (layer_work_bytes(rows, self.shape(), width, ALIGN, Blocks::whole(rows))
                + align(rows * self.streams * self.hidden * 2)
                + align(rows * self.rotary * 4)
                + align(rows * self.heads * 4))
            .next_multiple_of(self.rt.device.allocation_granularity()?),
        )
    }
}
