//! Engine-owned persistent mixer state; operators receive non-owning layer views.
use super::contracts::SeqRef;
use super::contracts::Tensor;
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, PushKernelArg,
};
use crate::{
    model_spec::{Mixer, ModelSpec},
    op_contract::{GdnSpec, SequenceMeta},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

pub struct Kv {
    pub k: CudaSlice<bf16>,
    pub v: CudaSlice<bf16>,
    pub compact: Option<CompactKv>,
}
impl Kv {
    pub fn bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * 2 + self.compact.as_ref().map_or(0, CompactKv::bytes)
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CacheView {
    pub k_code: u64,
    pub v_code: u64,
    pub k_stats: u64,
    pub v_stats: u64,
    pub k_ring: u64,
    pub v_ring: u64,
    pub cursor: u64,
    pub capacity: i32,
    pub ring: i32,
}
unsafe impl DeviceRepr for CacheView {}
impl CacheView {
    pub fn validate(self, capacity: u32, rows: u32) -> Result<()> {
        ensure!(
            self.capacity == capacity as i32
                && self.ring == self.capacity.min(crate::kv::RING_TOKENS as i32)
                && self.ring > 0,
            "compact KV binding geometry"
        );
        ensure!(
            (1..=crate::mtp::MAX_VERIFY_ROWS as u32).contains(&rows),
            "compact KV binding row extent"
        );
        for ptr in [self.k_code, self.v_code, self.k_ring, self.v_ring] {
            ensure!(
                ptr != 0 && ptr.is_multiple_of(16),
                "compact KV code/ring alignment"
            );
        }
        for ptr in [self.k_stats, self.v_stats, self.cursor] {
            ensure!(
                ptr != 0 && ptr.is_multiple_of(4),
                "compact KV statistic/cursor alignment"
            );
        }
        Ok(())
    }
}

#[derive(Clone)]
struct CompactKernels {
    pack: CudaFunction,
    tail: CudaFunction,
    update: CudaFunction,
    dequant: CudaFunction,
}

pub struct CompactKv {
    pub k_code: CudaSlice<u8>,
    pub v_code: CudaSlice<u8>,
    pub k_stats: CudaSlice<f32>,
    pub v_stats: CudaSlice<f32>,
    pub cursor: CudaSlice<i32>,
    pub layout: crate::kv::KvLayout,
    kernels: CompactKernels,
}

impl CompactKv {
    fn new(
        layout: crate::kv::KvLayout,
        stream: &Arc<CudaStream>,
        shared: &mut Option<CompactKernels>,
    ) -> Result<Self> {
        let kernels = match shared {
            Some(kernels) => kernels,
            empty @ None => {
                let module = super::cubin::module(stream.context(), "tcmqa_d256")?;
                let pack = module.load_function("kv_cache_pack")?;
                #[cfg(feature = "cuda")]
                {
                    use cudarc::driver::sys::CUfunction_attribute as F;
                    let local = pack.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
                    let active =
                        pack.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
                    ensure!(
                        local == 0 && active >= 2,
                        "Affine8 K sealing requires zero local memory and two resident blocks: local={local} active={active}"
                    );
                }
                empty.insert(CompactKernels {
                    pack,
                    tail: module.load_function("kv_cache_tail")?,
                    update: module.load_function("kv_cache_cursor")?,
                    dequant: module.load_function("kv_cache_dequant")?,
                })
            }
        };
        Ok(Self {
            k_code: stream.alloc_zeros(layout.codes)?,
            v_code: stream.alloc_zeros(layout.codes)?,
            k_stats: stream.alloc_zeros(layout.k_stats)?,
            v_stats: stream.alloc_zeros(layout.v_stats)?,
            cursor: stream.alloc_zeros(4)?,
            layout,
            kernels: kernels.clone(),
        })
    }
    pub fn view(&self, k: &CudaSlice<bf16>, v: &CudaSlice<bf16>, s: &Arc<CudaStream>) -> CacheView {
        CacheView {
            k_code: self.k_code.device_ptr(s).0,
            v_code: self.v_code.device_ptr(s).0,
            k_stats: self.k_stats.device_ptr(s).0,
            v_stats: self.v_stats.device_ptr(s).0,
            k_ring: k.device_ptr(s).0,
            v_ring: v.device_ptr(s).0,
            cursor: self.cursor.device_ptr(s).0,
            capacity: self.layout.capacity as i32,
            ring: self.layout.ring as i32,
        }
    }
    pub fn bytes(&self) -> usize {
        self.k_code.len()
            + self.v_code.len()
            + (self.k_stats.len() + self.v_stats.len() + self.cursor.len()) * 4
    }
    pub fn cursor_mode(
        &self,
        view: CacheView,
        meta: SeqRef,
        mode: i32,
        s: &Arc<CudaStream>,
    ) -> Result<()> {
        view.validate(self.layout.capacity as u32, 1)?;
        meta.validate()?;
        ensure!(
            (0..=3).contains(&mode),
            "compact KV cursor mode outside 0..3"
        );
        unsafe {
            s.launch_builder(&self.kernels.update)
                .arg(&view)
                .arg(&meta.ptr)
                .arg(&mode)
                .launch(super::ops::grid(1, 1))
                .context("compact KV cursor launch")?;
        }
        Ok(())
    }
    pub fn finish(
        &self,
        view: CacheView,
        meta: SeqRef,
        full: Option<(&CudaSlice<bf16>, &CudaSlice<bf16>, usize)>,
        force: bool,
        s: &Arc<CudaStream>,
    ) -> Result<()> {
        view.validate(self.layout.capacity as u32, 1)?;
        meta.validate()?;
        if let Some((k, v, rows)) = full {
            let elements = 4 * self.layout.capacity * 256;
            ensure!(
                k.len() == elements && v.len() == elements,
                "compact KV pack full K/V extent"
            );
            ensure!(
                rows > 0 && rows <= self.layout.capacity,
                "compact KV pack row extent"
            );
        }
        let (k, v, rows) = full.map_or((0, 0, 4), |(k, v, n)| {
            (k.device_ptr(s).0, v.device_ptr(s).0, n)
        });
        let force = i32::from(force);
        unsafe {
            s.launch_builder(&self.kernels.pack)
                .arg(&view)
                .arg(&k)
                .arg(&v)
                .arg(&meta.ptr)
                .arg(&force)
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (rows.div_ceil(crate::kv::GROUP_TOKENS) as u32 + 1, 4, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .context("compact KV pack launch")?;
        }
        if full.is_some() {
            unsafe {
                s.launch_builder(&self.kernels.tail)
                    .arg(&view)
                    .arg(&k)
                    .arg(&v)
                    .arg(&meta.ptr)
                    .launch(super::ops::flat(4 * rows.min(self.layout.ring) * 256))
                    .context("compact KV live-tail launch")?;
            }
        }
        self.cursor_mode(
            view,
            meta,
            if full.is_some() {
                3
            } else if force != 0 {
                2
            } else {
                0
            },
            s,
        )
    }
    pub fn dequant_prefix(
        &self,
        view: CacheView,
        meta: SeqRef,
        k: &CudaSlice<bf16>,
        v: &CudaSlice<bf16>,
        prefix: usize,
        s: &Arc<CudaStream>,
    ) -> Result<()> {
        view.validate(self.layout.capacity as u32, 1)?;
        meta.validate()?;
        ensure!(
            prefix <= self.layout.capacity,
            "compact KV dequant prefix exceeds capacity"
        );
        ensure!(
            k.len() == 4 * self.layout.capacity * 256 && v.len() == k.len(),
            "compact KV dequant full K/V extent"
        );
        if prefix > 0 {
            unsafe {
                s.launch_builder(&self.kernels.dequant)
                    .arg(&view)
                    .arg(&k.device_ptr(s).0)
                    .arg(&v.device_ptr(s).0)
                    .arg(&meta.ptr)
                    .launch(super::ops::flat(4 * prefix * 256))
                    .context("compact KV prefix dequant launch")?;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
struct PrefixTransfer<'a> {
    stream: &'a Arc<CudaStream>,
    ring: &'a mut crate::backend::gpu::PinnedHostSlice<u8>,
    restore: Option<&'a [u8]>,
    bytes: Vec<u8>,
    offset: usize,
}
#[cfg(feature = "cuda")]
impl PrefixTransfer<'_> {
    fn segment<T: DeviceRepr>(
        &mut self,
        tensor: &mut CudaSlice<T>,
        start: usize,
        elements: usize,
    ) -> Result<()> {
        let bytes = elements
            .checked_mul(std::mem::size_of::<T>())
            .context("prefix segment overflow")?;
        ensure!(
            start
                .checked_add(elements)
                .is_some_and(|end| end <= tensor.len()),
            "prefix segment outside tensor"
        );
        let end = self
            .offset
            .checked_add(bytes)
            .context("prefix payload offset overflow")?;
        if let Some(data) = self.restore {
            let data = data
                .get(self.offset..end)
                .context("compact prefix payload extent")?;
            super::engine::htod_pinned_chunks(self.stream, tensor, start, data, self.ring)?;
        } else {
            super::engine::dtoh_pinned_chunks(
                self.stream,
                tensor,
                start,
                bytes,
                self.ring,
                &mut self.bytes,
            )?;
        }
        self.offset = end;
        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl Kv {
    pub(super) fn compact_prefix_block(
        &mut self,
        span: std::ops::Range<usize>,
        prefix: usize,
        stream: &Arc<CudaStream>,
        ring: &mut crate::backend::gpu::PinnedHostSlice<u8>,
        restore: Option<&[u8]>,
    ) -> Result<Vec<u8>> {
        let c = self
            .compact
            .as_mut()
            .context("compact prefix format missing")?;
        let (start, valid) = (span.start, span.len());
        ensure!(
            prefix <= c.layout.capacity,
            "compact prefix exceeds KV capacity"
        );
        let sealed = crate::kv::sealed_until(prefix);
        let encoded = span.end.min(sealed).saturating_sub(start);
        let expected = crate::kv::KvFormat::Affine8.block_bytes(start, valid, prefix, 4, 256)?;
        if let Some(data) = restore {
            ensure!(data.len() == expected, "compact prefix payload byte count");
        }
        let mut transfer = PrefixTransfer {
            stream,
            ring,
            restore,
            bytes: Vec::with_capacity(if restore.is_some() { 0 } else { expected }),
            offset: 0,
        };
        for tensor in [&mut c.k_code, &mut c.v_code] {
            for h in 0..4 {
                transfer.segment(tensor, (h * c.layout.capacity + start) * 256, encoded * 256)?;
            }
        }
        let (kpitch, kstart, kn, vpitch, vstart, vn) = (
            c.layout.capacity.div_ceil(crate::kv::GROUP_TOKENS) * 256 * 2,
            start / crate::kv::GROUP_TOKENS * 256 * 2,
            encoded / crate::kv::GROUP_TOKENS * 256 * 2,
            c.layout.capacity * 2,
            start * 2,
            encoded * 2,
        );
        for h in 0..4 {
            transfer.segment(&mut c.k_stats, h * kpitch + kstart, kn)?;
        }
        for h in 0..4 {
            transfer.segment(&mut c.v_stats, h * vpitch + vstart, vn)?;
        }
        let sink = crate::kv::SINK_TOKENS;
        let mut live = [start.min(sink)..span.end.min(sink), 0..0, 0..0];
        let recent = start.max(sink).max(sealed);
        if recent < span.end {
            let slot = crate::kv::ring_slot(recent, c.layout.ring)?;
            let count = span.end - recent;
            let first = count.min(c.layout.ring - slot);
            live[1] = slot..slot + first;
            live[2] = sink..sink + (count - first);
        }
        for tensor in [&mut self.k, &mut self.v] {
            for h in 0..4 {
                for slots in live.iter().filter(|s| !s.is_empty()) {
                    transfer.segment(
                        tensor,
                        (h * c.layout.ring + slots.start) * 256,
                        slots.len() * 256,
                    )?;
                }
            }
        }
        ensure!(
            transfer.offset == expected,
            "compact prefix typed coverage mismatch"
        );
        Ok(transfer.bytes)
    }
}

pub struct GdnState {
    pub s: CudaSlice<f32>,
    pub history: CudaSlice<f32>,
}

/// Per-layer latent K ring of the sliding-window mixer: `[window, head_dim]`
/// E4M3 codes and `[window, head_dim/32]` E8M0 scales, written at slot
/// `position % window`.
pub struct LatentRing {
    pub codes: CudaSlice<u8>,
    pub scales: CudaSlice<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LatentOwners {
    pub kv: usize,
    pub index: usize,
    pub ratio: usize,
}

pub(crate) fn latent_owners(spec: &ModelSpec) -> Result<Vec<Option<LatentOwners>>> {
    let ds = spec
        .deepseek_v41
        .as_ref()
        .context("latent owner geometry missing")?;
    let mut result = Vec::with_capacity(spec.layers.len());
    for layer in 0..spec.layers.len() {
        let ratio = usize::from(ds.compress_ratios[layer]);
        if ratio == 0 {
            result.push(None);
            continue;
        }
        ensure!(
            matches!(ratio, 1 | 2),
            "latent compression ratio {ratio} at layer {layer}"
        );
        let preceding = |owners: &[u32]| -> Result<usize> {
            ensure!(
                owners.windows(2).all(|w| w[0] < w[1]),
                "latent owners are not strictly ordered"
            );
            let owner = owners
                .iter()
                .copied()
                .take_while(|&id| id as usize <= layer)
                .last()
                .context("compressed layer has no preceding owner")?
                as usize;
            ensure!(
                usize::from(ds.compress_ratios[owner]) == ratio,
                "layer {layer} and latent owner {owner} have different compression ratios"
            );
            Ok(owner)
        };
        let kv = preceding(&ds.kv_source_layer_ids)?;
        let index = preceding(&ds.index_source_layer_ids)?;
        ensure!(
            index >= kv,
            "layer {layer} index owner precedes its KV owner"
        );
        result.push(Some(LatentOwners { kv, index, ratio }));
    }
    Ok(result)
}

pub(crate) struct LatentCompressedKv {
    pub owner: usize,
    pub ratio: usize,
    pub codes: CudaSlice<u8>,
    pub scales: CudaSlice<u8>,
    pub index_codes: CudaSlice<u8>,
    pub index_scales: CudaSlice<u8>,
    pub count: CudaSlice<u32>,
    /// `[owner, generation, next input position, committed rows]`.
    pub ticket: CudaSlice<u32>,
    pub cursor: CudaSlice<u32>,
    pub tail_values: CudaSlice<f32>,
    pub tail_scores: CudaSlice<f32>,
    pub prefixes: Option<[CudaSlice<f32>; 2]>,
}

pub(crate) struct LatentSelection {
    pub owner: usize,
    pub positions: CudaSlice<i32>,
    /// `[owner, KV owner, generation, prefix, end]`.
    pub ticket: CudaSlice<u32>,
}

pub(crate) struct LatentCompressedState {
    pub owners: Vec<Option<LatentOwners>>,
    pub kv: Vec<LatentCompressedKv>,
    pub index: Vec<LatentSelection>,
    pub candidates: CudaSlice<i32>,
    pub candidate_ticket: CudaSlice<u32>,
    pub generation: CudaSlice<u32>,
    generation_value: u32,
    pub rows: usize,
}

impl LatentCompressedState {
    fn journal(&self, rows: usize, s: &Arc<CudaStream>) -> Result<Self> {
        ensure!(rows > 0 && rows <= self.rows, "latent journal rows");
        let kv = self
            .kv
            .iter()
            .map(|v| {
                let entries = rows.div_ceil(v.ratio);
                Ok(LatentCompressedKv {
                    owner: v.owner,
                    ratio: v.ratio,
                    codes: s.alloc_zeros(entries * 256)?,
                    scales: s.alloc_zeros(entries * 32)?,
                    index_codes: s.alloc_zeros(entries * 64)?,
                    index_scales: s.alloc_zeros(entries * 4)?,
                    count: s.alloc_zeros(1)?,
                    ticket: s.alloc_zeros(4)?,
                    cursor: s.alloc_zeros(1)?,
                    tail_values: s.alloc_zeros(v.tail_values.len())?,
                    tail_scores: s.alloc_zeros(v.tail_scores.len())?,
                    prefixes: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let index = self
            .index
            .iter()
            .map(|v| {
                Ok(LatentSelection {
                    owner: v.owner,
                    positions: s.alloc_zeros(rows * v.positions.len() / self.rows)?,
                    ticket: s.alloc_zeros(5)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            owners: self.owners.clone(),
            kv,
            index,
            candidates: s.alloc_zeros(rows * self.candidates.len() / self.rows)?,
            candidate_ticket: s.alloc_zeros(5)?,
            generation: s.alloc_zeros(1)?,
            generation_value: self.generation_value,
            rows,
        })
    }

    fn save_journal(
        &self,
        saved: &mut Self,
        prefix: usize,
        rows: usize,
        s: &Arc<CudaStream>,
    ) -> Result<()> {
        ensure!(
            self.owners == saved.owners && rows <= saved.rows,
            "latent journal geometry"
        );
        for (live, saved) in self.kv.iter().zip(&mut saved.kv) {
            let first = prefix / live.ratio;
            let count = (prefix + rows) / live.ratio - first;
            for (source, target, width) in [
                (&live.codes, &mut saved.codes, 256),
                (&live.scales, &mut saved.scales, 32),
                (&live.index_codes, &mut saved.index_codes, 64),
                (&live.index_scales, &mut saved.index_scales, 4),
            ] {
                if count > 0 {
                    s.memcpy_dtod(
                        &source.slice(first * width..(first + count) * width),
                        &mut target.slice_mut(..count * width),
                    )?;
                }
            }
            for (source, target) in [
                (&live.count, &mut saved.count),
                (&live.ticket, &mut saved.ticket),
                (&live.cursor, &mut saved.cursor),
            ] {
                s.memcpy_dtod(source, target)?;
            }
            s.memcpy_dtod(&live.tail_values, &mut saved.tail_values)?;
            s.memcpy_dtod(&live.tail_scores, &mut saved.tail_scores)?;
        }
        for (live, saved) in self.index.iter().zip(&mut saved.index) {
            s.memcpy_dtod(
                &live.positions.slice(..saved.positions.len()),
                &mut saved.positions,
            )?;
            s.memcpy_dtod(&live.ticket, &mut saved.ticket)?;
        }
        s.memcpy_dtod(
            &self.candidates.slice(..saved.candidates.len()),
            &mut saved.candidates,
        )?;
        s.memcpy_dtod(&self.candidate_ticket, &mut saved.candidate_ticket)?;
        s.memcpy_dtod(&self.generation, &mut saved.generation)?;
        saved.generation_value = self.generation_value;
        Ok(())
    }

    fn select_journal(
        &mut self,
        saved: &Self,
        range: (usize, usize, usize),
        s: &Arc<CudaStream>,
    ) -> Result<()> {
        let (prefix, rows, accepted) = range;
        ensure!(
            self.owners == saved.owners
                && accepted <= rows
                && rows <= saved.rows
                && self.generation_value == saved.generation_value,
            "stale latent prefix journal"
        );
        for (live, saved) in self.kv.iter_mut().zip(&saved.kv) {
            let first = prefix / live.ratio;
            let kept = (prefix + accepted) / live.ratio;
            let end = (prefix + rows) / live.ratio;
            for (source, target, width) in [
                (&saved.codes, &mut live.codes, 256),
                (&saved.scales, &mut live.scales, 32),
                (&saved.index_codes, &mut live.index_codes, 64),
                (&saved.index_scales, &mut live.index_scales, 4),
            ] {
                if end > kept {
                    s.memcpy_dtod(
                        &source.slice((kept - first) * width..(end - first) * width),
                        &mut target.slice_mut(kept * width..end * width),
                    )?;
                }
            }
            if accepted == 0 {
                for (source, target) in [
                    (&saved.count, &mut live.count),
                    (&saved.ticket, &mut live.ticket),
                    (&saved.cursor, &mut live.cursor),
                ] {
                    s.memcpy_dtod(source, target)?;
                }
                s.memcpy_dtod(&saved.tail_values, &mut live.tail_values)?;
                s.memcpy_dtod(&saved.tail_scores, &mut live.tail_scores)?;
            } else {
                if live.ratio == 2 {
                    let images = live
                        .prefixes
                        .as_ref()
                        .context("latent prefix tails are not bound")?;
                    for (images, target) in [
                        (&images[0], &mut live.tail_values),
                        (&images[1], &mut live.tail_scores),
                    ] {
                        let n = target.len();
                        s.memcpy_dtod(&images.slice((accepted - 1) * n..accepted * n), target)?;
                    }
                }
                s.memcpy_htod(&[u32::try_from(kept)?], &mut live.count)?;
                s.memcpy_htod(&[u32::try_from(prefix + accepted)?], &mut live.cursor)?;
                s.memcpy_htod(
                    &[
                        u32::try_from(live.owner)?,
                        self.generation_value,
                        u32::try_from(prefix + accepted)?,
                        u32::try_from(kept)?,
                    ],
                    &mut live.ticket,
                )?;
            }
        }
        for (live, saved_index) in self.index.iter_mut().zip(&saved.index) {
            let width = saved_index.positions.len() / saved.rows;
            super::copy::select_prefix_row(
                s,
                &mut live.positions,
                &saved_index.positions,
                width,
                accepted,
            )?;
            if accepted == 0 {
                s.memcpy_dtod(&saved_index.ticket, &mut live.ticket)?;
            } else {
                s.memcpy_htod(
                    &[(prefix + accepted - 1) as u32, (prefix + accepted) as u32],
                    &mut live.ticket.slice_mut(3..5),
                )?;
            }
        }
        let width = saved.candidates.len() / saved.rows;
        super::copy::select_prefix_row(
            s,
            &mut self.candidates,
            &saved.candidates,
            width,
            accepted,
        )?;
        if accepted == 0 {
            s.memcpy_dtod(&saved.candidate_ticket, &mut self.candidate_ticket)?;
        } else {
            s.memcpy_htod(
                &[(prefix + accepted - 1) as u32, (prefix + accepted) as u32],
                &mut self.candidate_ticket.slice_mut(3..5),
            )?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn enable_prefixes(&mut self, rows: usize, s: &Arc<CudaStream>) -> Result<()> {
        ensure!(
            (1..=4).contains(&rows) && rows <= self.rows,
            "latent prefix row capacity"
        );
        for kv in &mut self.kv {
            ensure!(kv.prefixes.is_none(), "latent prefix storage already bound");
            if kv.ratio == 2 {
                kv.prefixes = Some([
                    s.alloc_zeros(rows * 2 * 512)?,
                    s.alloc_zeros(rows * 2 * 512)?,
                ]);
            }
        }
        Ok(())
    }

    pub(crate) fn new(
        spec: &ModelSpec,
        capacity: usize,
        rows: usize,
        s: &Arc<CudaStream>,
    ) -> Result<Self> {
        ensure!(
            (1..=16).contains(&rows),
            "latent compressed workspace requires 1..=16 rows"
        );
        let owners = latent_owners(spec)?;
        let ds = spec
            .deepseek_v41
            .as_ref()
            .context("latent geometry missing")?;
        ensure!(
            spec.head_dim == 512 && ds.index_head_dim == 128 && ds.index_heads == 32,
            "latent compressed geometry requires D512 and index32x128"
        );
        let index_topk = ds.selection.index_topk as usize;
        let candidate_blocks = ds.selection.candidate_topk_blocks as usize;
        let mut kv = Vec::new();
        let mut index = Vec::new();
        for (layer, mapping) in owners.iter().enumerate() {
            let Some(mapping) = mapping else { continue };
            if mapping.kv == layer {
                let entries = capacity.div_ceil(mapping.ratio);
                kv.push(LatentCompressedKv {
                    owner: layer,
                    ratio: mapping.ratio,
                    codes: s.alloc_zeros(entries * 256)?,
                    scales: s.alloc_zeros(entries * 32)?,
                    index_codes: s.alloc_zeros(entries * 64)?,
                    index_scales: s.alloc_zeros(entries * 4)?,
                    count: s.alloc_zeros(1)?,
                    ticket: s.alloc_zeros(4)?,
                    cursor: s.alloc_zeros(1)?,
                    tail_values: s.alloc_zeros(2 * 512)?,
                    tail_scores: s.clone_htod(&vec![f32::NEG_INFINITY; 2 * 512])?,
                    prefixes: None,
                });
            }
            if mapping.index == layer {
                index.push(LatentSelection {
                    owner: layer,
                    positions: s.clone_htod(&vec![-1; rows * index_topk])?,
                    ticket: s.alloc_zeros(5)?,
                });
            }
        }
        Ok(Self {
            owners,
            kv,
            index,
            candidates: s.clone_htod(&vec![-1; rows * candidate_blocks])?,
            candidate_ticket: s.alloc_zeros(5)?,
            generation: s.clone_htod(&[1u32])?,
            generation_value: 1,
            rows,
        })
    }

    pub(crate) fn reset(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        self.generation_value = self
            .generation_value
            .checked_add(1)
            .context("latent request generation exhausted")?;
        s.memcpy_htod(&[self.generation_value], &mut self.generation)?;
        for state in &mut self.kv {
            s.memset_zeros(&mut state.count)?;
            s.memset_zeros(&mut state.ticket)?;
            s.memset_zeros(&mut state.cursor)?;
            s.memset_zeros(&mut state.tail_values)?;
            s.memcpy_htod(
                &vec![f32::NEG_INFINITY; state.tail_scores.len()],
                &mut state.tail_scores,
            )?;
        }
        for state in &mut self.index {
            s.memset_zeros(&mut state.ticket)?;
            s.memcpy_htod(&vec![-1; state.positions.len()], &mut state.positions)?;
        }
        s.memset_zeros(&mut self.candidate_ticket)?;
        s.memcpy_htod(&vec![-1; self.candidates.len()], &mut self.candidates)?;
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.kv
            .iter()
            .map(|v| {
                v.codes.len()
                    + v.scales.len()
                    + v.index_codes.len()
                    + v.index_scales.len()
                    + 4 * (v.count.len()
                        + v.ticket.len()
                        + v.cursor.len()
                        + v.tail_values.len()
                        + v.tail_scores.len())
                    + v.prefixes
                        .as_ref()
                        .map_or(0, |p| 4 * (p[0].len() + p[1].len()))
            })
            .sum::<usize>()
            + 4 * (self
                .index
                .iter()
                .map(|v| v.positions.len() + v.ticket.len())
                .sum::<usize>()
                + self.candidates.len()
                + self.candidate_ticket.len()
                + self.generation.len())
    }
}

/// Ring extents `[window, head_dim]` codes and `[window, head_dim/32]` scales.
pub(crate) fn latent_ring_extents(spec: &ModelSpec) -> Result<(usize, usize)> {
    let window = spec
        .layers
        .first()
        .and_then(|layer| layer.sliding_window)
        .context("model has no latent ring window")?;
    ensure!(window > 0, "latent ring window {window} is zero");
    ensure!(
        (spec.head_dim as usize).is_multiple_of(32),
        "latent ring head_dim {} must be a multiple of 32 for the ring scales",
        spec.head_dim
    );
    Ok((
        window as usize * spec.head_dim as usize,
        window as usize * (spec.head_dim as usize / 32),
    ))
}

pub struct StateStore {
    pub kv: Vec<Kv>,
    pub gdn: Vec<GdnState>,
    pub(crate) latent: Vec<LatentRing>,

    pub(crate) compressed: Option<LatentCompressedState>,
    pub(crate) dsa: Vec<super::dsa::DsaState>,
    pub sequence: Option<CudaSlice<i32>>,
    capacity: u32,
    kv_rings: Vec<usize>,
}
impl StateStore {
    #[cfg(feature = "cuda")]
    pub(crate) fn empty(capacity: usize) -> Result<Self> {
        ensure!(capacity > 0, "empty state requires a positive capacity");
        Ok(Self {
            kv: Vec::new(),
            gdn: Vec::new(),
            latent: Vec::new(),
            compressed: None,
            dsa: Vec::new(),
            sequence: None,
            capacity: u32::try_from(capacity)?,
            kv_rings: Vec::new(),
        })
    }

    pub fn new(spec: &ModelSpec, capacity: usize, stream: &Arc<CudaStream>) -> Result<Self> {
        Self::new_with_format(spec, capacity, crate::kv::KvFormat::Bf16, stream)
    }
    pub fn new_with_format(
        spec: &ModelSpec,
        capacity: usize,
        format: crate::kv::KvFormat,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        #[cfg(feature = "rocm")]
        ensure!(
            format == crate::kv::KvFormat::Bf16,
            "HIP StateStore supports BF16 attention KV only; compact KV is unsupported"
        );
        ensure!(
            capacity > 0 && capacity <= spec.max_position as usize && capacity <= i32::MAX as usize,
            "invalid state capacity"
        );
        ensure!(
            format == crate::kv::KvFormat::Bf16 || (spec.kv_heads == 4 && spec.head_dim == 256),
            "compact cache requires four256-wide KV heads"
        );
        ensure!(
            spec.architecture != crate::model_spec::Architecture::EmbeddingGemma2
                || format == crate::kv::KvFormat::Bf16,
            "EmbeddingGemma-2 uses BF16 attention scratch"
        );
        let embedding = spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2;
        let mut kv = Vec::new();
        let mut kv_rings = Vec::new();
        let mut compact_kernels = None;
        let mut gdn = Vec::new();
        let mut latent = Vec::new();
        let mut dsa = Vec::new();
        for layer in &spec.layers {
            if spec.architecture == crate::model_spec::Architecture::DeepseekV41 {
                let (codes, scales) = latent_ring_extents(spec)?;
                latent.push(LatentRing {
                    codes: stream.alloc_zeros(codes)?,
                    scales: stream.alloc_zeros(scales)?,
                });
                continue;
            }
            if spec.architecture == crate::model_spec::Architecture::Glm5Next
                && layer.mixer == Mixer::FullAttention
            {
                ensure!(
                    layer.state_index as usize == dsa.len(),
                    "invalid GLM DSA state mapping"
                );
                dsa.push(super::dsa::DsaState::new(
                    crate::op_contract::DsaSpec::glm53(),
                    u32::try_from(capacity)?,
                    stream,
                )?);
                continue;
            }
            match layer.mixer {
                Mixer::FullAttention => {
                    let geometry = layer.geometry.as_ref();
                    if geometry.is_some_and(|g| g.kv_reader) {
                        let publisher = layer.state_index as usize;
                        ensure!(publisher < kv.len(), "invalid shared KV publisher");
                        let ring = kv_rings[publisher];
                        kv.push(Kv {
                            k: stream.alloc_zeros::<bf16>(0)?,
                            v: stream.alloc_zeros::<bf16>(0)?,
                            compact: None,
                        });
                        kv_rings.push(ring);
                        continue;
                    }
                    ensure!(
                        layer.state_index as usize == kv.len(),
                        "invalid full-state mapping"
                    );
                    ensure!(
                        format == crate::kv::KvFormat::Bf16 || layer.sliding_window.is_none(),
                        "compact KV does not support sliding layer state"
                    );
                    // DiffusionGemma sliding rings hold window-1 prefix keys
                    // plus the canvas block, so canvas writes never clobber
                    // keys the canvas still reads.
                    let layer_capacity = match layer.sliding_window {
                        None => capacity,
                        Some(window) => {
                            if spec.architecture == crate::model_spec::Architecture::DiffusionGemma
                            {
                                let canvas = spec.canvas_length.unwrap_or_default() as usize;
                                ensure!(
                                    canvas > 0,
                                    "DiffusionGemma sliding ring requires the canvas length"
                                );
                                window as usize + canvas - 1
                            } else {
                                window as usize
                            }
                        }
                    };
                    let head_dim = geometry.map_or(spec.head_dim, |g| g.head_dim);
                    let heads = geometry.and_then(|g| g.kv_heads).unwrap_or(spec.kv_heads);
                    let layout =
                        format.layout(layer_capacity, heads as usize, head_dim as usize)?;
                    kv.push(Kv {
                        k: stream.alloc_zeros::<bf16>(if embedding {
                            0
                        } else {
                            layout.ring_elements
                        })?,
                        v: stream.alloc_zeros::<bf16>(if embedding {
                            0
                        } else {
                            layout.ring_elements
                        })?,
                        compact: if format == crate::kv::KvFormat::Bf16 {
                            None
                        } else {
                            Some(CompactKv::new(layout, stream, &mut compact_kernels)?)
                        },
                    });
                    kv_rings.push(layout.ring);
                }
                Mixer::Gdn => {
                    ensure!(
                        layer.state_index as usize == gdn.len(),
                        "invalid GDN state mapping"
                    );
                    let g = GdnSpec::from_model(spec)?;
                    gdn.push(GdnState {
                        s: stream.alloc_zeros::<f32>(usize::try_from(g.state_bytes()? / 4)?)?,
                        history: stream
                            .alloc_zeros::<f32>(usize::try_from(g.history_bytes()? / 4)?)?,
                    });
                }
            }
        }
        let sequence = if spec.gdn.is_some()
            || spec.architecture == crate::model_spec::Architecture::Flint
            || spec.architecture == crate::model_spec::Architecture::DeepseekV41
            || spec.architecture == crate::model_spec::Architecture::Gemma4
            || spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
        {
            Some(stream.clone_htod(&[0i32, 1, 1, capacity as i32, 1, 0, 0, 0])?)
        } else {
            None
        };
        Ok(Self {
            kv,
            gdn,
            latent,

            compressed: None,
            dsa,
            sequence,
            capacity: capacity as u32,
            kv_rings,
        })
    }
    pub(crate) fn dsa_state_mut(
        &mut self,
        state_index: usize,
    ) -> Result<&mut super::dsa::DsaState> {
        self.dsa
            .get_mut(state_index)
            .with_context(|| format!("DSA state index {state_index} is outside the layer plan"))
    }

    pub fn kv_ring(&self, state_index: usize) -> Result<usize> {
        self.kv_rings
            .get(state_index)
            .copied()
            .context("KV ring state index is outside the layer plan")
    }
    /// Latent ring of one DeepSeek-V4.1 layer.
    pub(crate) fn latent_ring(&self, layer: usize) -> Result<&LatentRing> {
        self.latent
            .get(layer)
            .with_context(|| format!("latent ring of layer {layer} is outside the layer plan"))
    }
    /// Mutable latent ring of one layer; the gates' planted ring controls.
    #[cfg(test)]
    pub(crate) fn latent_ring_mut(&mut self, layer: usize) -> Result<&mut LatentRing> {
        self.latent
            .get_mut(layer)
            .with_context(|| format!("latent ring of layer {layer} is outside the layer plan"))
    }
    pub fn seq_ref(&self, stream: &Arc<CudaStream>) -> Result<SeqRef> {
        let meta = self
            .sequence
            .as_ref()
            .context("model has no Q38 sequence metadata")?;
        let (ptr, _read) = meta.device_ptr(stream);
        Ok(SeqRef { ptr })
    }
    pub fn set_sequence(
        &mut self,
        stream: &Arc<CudaStream>,
        prefix: u32,
        rows: u32,
        max_rows: u32,
    ) -> Result<()> {
        let meta = SequenceMeta {
            prefix: i32::try_from(prefix)?,
            valid_rows: i32::try_from(rows)?,
            key_count: i32::try_from(
                prefix
                    .checked_add(rows)
                    .context("sequence count overflow")?,
            )?,
            capacity: self.capacity as i32,
            causal: 1,
            reserved: [0; 3],
        };
        meta.validate(self.capacity, max_rows)?;
        stream.memcpy_htod(
            &[
                meta.prefix,
                meta.valid_rows,
                meta.key_count,
                meta.capacity,
                meta.causal,
                0,
                0,
                0,
            ],
            self.sequence
                .as_mut()
                .context("missing sequence metadata")?,
        )?;
        for state in &mut self.dsa {
            state.set_meta(
                stream,
                crate::op_contract::DsaMeta {
                    prefix: meta.prefix,
                    valid_rows: meta.valid_rows,
                    key_count: meta.key_count,
                    capacity: self.capacity as i32,
                    first_key: 0,
                    reserved: [0; 3],
                },
            )?;
        }
        Ok(())
    }
    pub fn advance_sequence(
        &mut self,
        stream: &Arc<CudaStream>,
        advance: &CudaFunction,
        position: Option<&mut CudaSlice<i32>>,
        length: Option<&mut CudaSlice<i32>>,
    ) -> Result<()> {
        let meta = self.seq_ref(stream)?;
        let pos_guard = position.map(|s| s.device_ptr_mut(stream));
        let len_guard = length.map(|s| s.device_ptr_mut(stream));
        let pos_ptr = pos_guard.as_ref().map_or(0u64, |(ptr, _)| *ptr);
        let len_ptr = len_guard.as_ref().map_or(0u64, |(ptr, _)| *ptr);
        unsafe {
            stream
                .launch_builder(advance)
                .arg(&meta.ptr)
                .arg(&pos_ptr)
                .arg(&len_ptr)
                .launch(super::ops::grid(1, 1))?;
        }
        let sequence = self
            .sequence
            .as_ref()
            .context("missing sequence metadata")?;
        for state in &mut self.dsa {
            // Prefix, valid rows, key count and capacity share the same layout.
            stream.memcpy_dtod(&sequence.slice(..4), &mut state.meta.slice_mut(..4))?;
        }
        Ok(())
    }
    pub fn reset(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        if let Some(state) = &mut self.compressed {
            state.reset(stream)?;
        }
        for kv in &mut self.kv {
            if let Some(c) = &mut kv.compact {
                stream.memset_zeros(&mut c.cursor)?;
            }
        }
        for state in &mut self.gdn {
            stream.memset_zeros(&mut state.s)?;
            stream.memset_zeros(&mut state.history)?;
        }
        for ring in &mut self.latent {
            stream.memset_zeros(&mut ring.codes)?;
            stream.memset_zeros(&mut ring.scales)?;
        }
        for state in &mut self.dsa {
            state.reset(stream)?;
        }
        if self.sequence.is_some() {
            self.set_sequence(stream, 0, 1, 1)?;
        }
        // Invalid KV remains inaccessible through sequence bounds; no KV zeroing is required.
        Ok(())
    }
    pub fn clear_dsa(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        for state in &mut self.dsa {
            state.clear(stream)?;
        }
        Ok(())
    }
    pub fn bytes(&self) -> usize {
        self.kv.iter().map(Kv::bytes).sum::<usize>()
            + self
                .gdn
                .iter()
                .map(|v| (v.s.len() + v.history.len()) * 4)
                .sum::<usize>()
            + self
                .latent
                .iter()
                .map(|v| v.codes.len() + v.scales.len())
                .sum::<usize>()
            + self.dsa.iter().map(|state| state.bytes()).sum::<usize>()
            + self.sequence.as_ref().map_or(0, |m| m.len() * 4)
            + {
                {
                    self.compressed
                        .as_ref()
                        .map_or(0, LatentCompressedState::bytes)
                }
            }
    }
    pub fn compact_commit(&self, stream: &Arc<CudaStream>, force: bool) -> Result<()> {
        if self.kv.first().is_none_or(|kv| kv.compact.is_none()) {
            return Ok(());
        }
        let meta = self.seq_ref(stream)?;
        for kv in &self.kv {
            if let Some(c) = &kv.compact {
                c.finish(c.view(&kv.k, &kv.v, stream), meta, None, force, stream)?;
            }
        }
        Ok(())
    }
    pub fn compact_defer(&self, stream: &Arc<CudaStream>) -> Result<()> {
        for kv in &self.kv {
            if let Some(c) = &kv.compact {
                c.cursor_mode(
                    c.view(&kv.k, &kv.v, stream),
                    self.seq_ref(stream)?,
                    1,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

pub struct GdnVerifyInput {
    pub qkv: CudaSlice<bf16>,
    pub ab: CudaSlice<bf16>,
}
impl GdnVerifyInput {
    pub fn new(spec: &GdnSpec, slots: usize, stream: &Arc<CudaStream>) -> Result<Self> {
        let conv_dim = usize::try_from(spec.conv_dim()?)?;
        let ab_width = usize::try_from(spec.ab_width()?)?;
        let qkv_elems = slots
            .checked_mul(conv_dim)
            .context("GDN verify input qkv extent overflow")?;
        let ab_elems = slots
            .checked_mul(ab_width)
            .context("GDN verify input ab extent overflow")?;
        Ok(Self {
            qkv: stream.alloc_zeros(qkv_elems)?,
            ab: stream.alloc_zeros(ab_elems)?,
        })
    }
    pub fn bytes(&self) -> usize {
        (self.qkv.len() + self.ab.len()) * std::mem::size_of::<bf16>()
    }
}

struct DsaWindow {
    words: [std::ops::Range<usize>; 3],
    ids: [std::ops::Range<usize>; 3],
}

impl DsaWindow {
    fn new(prefix: usize, rows: usize, capacity: usize) -> Result<Self> {
        let end = prefix.checked_add(rows).context("DSA window overflow")?;
        ensure!(rows > 0 && end <= capacity, "DSA window outside capacity");
        let spec = crate::op_contract::DsaSpec::glm53();
        let tokens = prefix..end;
        let pool = spec.pool as usize;
        let pools = prefix / pool..end.div_ceil(pool);
        let scale = |span: &std::ops::Range<usize>, width: u32| -> Result<_> {
            let width = width as usize;
            let first = span
                .start
                .checked_mul(width)
                .context("DSA offset overflow")?;
            let end = span.end.checked_mul(width).context("DSA extent overflow")?;
            Ok(first..end)
        };
        Ok(Self {
            words: [
                scale(&tokens, spec.latent_dim)?,
                scale(&tokens, spec.packed_width())?,
                scale(&pools, spec.index_dim)?,
            ],
            ids: [tokens, pools, 0..8],
        })
    }

    fn copy<T: DeviceRepr>(
        stream: &Arc<CudaStream>,
        spans: &[std::ops::Range<usize>; 3],
        buffers: [(&CudaSlice<T>, &mut CudaSlice<T>); 3],
    ) -> Result<()> {
        for (span, (source, target)) in spans.iter().zip(buffers) {
            ensure!(
                span.end <= source.len() && span.end <= target.len(),
                "DSA checkpoint subview outside allocation"
            );
            stream.memcpy_dtod(
                &source.slice(span.clone()),
                &mut target.slice_mut(span.clone()),
            )?;
        }
        Ok(())
    }
}

impl DsaCheckpointState {
    fn save_window(
        &mut self,
        state: &super::dsa::DsaState,
        prefix: usize,
        rows: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        let window = DsaWindow::new(prefix, rows, state.token_ids.len())?;
        DsaWindow::copy(
            stream,
            &window.words,
            [
                (&state.latent, &mut self.latent),
                (&state.packed, &mut self.packed),
                (&state.pool_keys, &mut self.pool_keys),
            ],
        )?;
        DsaWindow::copy(
            stream,
            &window.ids,
            [
                (&state.token_ids, &mut self.token_ids),
                (&state.pool_ids, &mut self.pool_ids),
                (&state.meta, &mut self.meta),
            ],
        )
    }

    fn restore_window(
        &self,
        state: &mut super::dsa::DsaState,
        prefix: usize,
        rows: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        let window = DsaWindow::new(prefix, rows, state.token_ids.len())?;
        DsaWindow::copy(
            stream,
            &window.words,
            [
                (&self.latent, &mut state.latent),
                (&self.packed, &mut state.packed),
                (&self.pool_keys, &mut state.pool_keys),
            ],
        )?;
        DsaWindow::copy(
            stream,
            &window.ids,
            [
                (&self.token_ids, &mut state.token_ids),
                (&self.pool_ids, &mut state.pool_ids),
                (&self.meta, &mut state.meta),
            ],
        )
    }
}

/// Preallocated snapshot for capture/warmup. Only the KV slots that can be written
/// are copied; every recurrent state/history element is copied.
pub struct DsaCheckpointState {
    pub latent: CudaSlice<bf16>,
    pub packed: CudaSlice<bf16>,
    pub pool_keys: CudaSlice<bf16>,
    pub token_ids: CudaSlice<i32>,
    pub pool_ids: CudaSlice<i32>,
    pub meta: CudaSlice<i32>,
}

pub struct StateCheckpoint {
    kv: Vec<Kv>,
    gdn: Vec<GdnState>,
    dsa: Vec<DsaCheckpointState>,
    latent: Vec<LatentRing>,
    compressed: Option<LatentCompressedState>,
    sequence: Option<CudaSlice<i32>>,
    token: CudaSlice<u32>,
    prefix: usize,
    rows: usize,
    active_rows: usize,
    kv_dims: Vec<(usize, usize)>,
    capacity: usize,
    kv_rings: Vec<usize>,
    valid: bool,
}
impl StateCheckpoint {
    pub fn new(
        store: &StateStore,
        spec: &ModelSpec,
        rows: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        ensure!(
            rows > 0 && rows <= store.capacity as usize,
            "invalid checkpoint window"
        );
        let mut kv = Vec::new();
        let mut kv_dims = Vec::new();
        let mut gdn = Vec::new();
        for layer in &spec.layers {
            if store.kv.is_empty() {
                continue;
            }
            if layer.mixer != Mixer::FullAttention {
                continue;
            }
            let dim = layer.geometry.map_or(spec.head_dim, |g| g.head_dim) as usize;
            let heads = layer
                .geometry
                .and_then(|g| g.kv_heads)
                .unwrap_or(spec.kv_heads) as usize;
            let slots = if layer.geometry.is_some_and(|g| g.kv_reader) {
                0
            } else {
                heads
                    .checked_mul(rows)
                    .and_then(|n| n.checked_mul(dim))
                    .context("checkpoint KV size overflow")?
            };
            kv.push(Kv {
                compact: None,
                k: stream.alloc_zeros(slots)?,
                v: stream.alloc_zeros(slots)?,
            });
            kv_dims.push((heads, dim));
        }
        for state in &store.gdn {
            gdn.push(GdnState {
                s: stream.alloc_zeros(state.s.len())?,
                history: stream.alloc_zeros(state.history.len())?,
            });
        }
        let mut dsa = Vec::new();
        for state in &store.dsa {
            dsa.push(DsaCheckpointState {
                latent: stream.alloc_zeros(state.latent.len())?,
                packed: stream.alloc_zeros(state.packed.len())?,
                pool_keys: stream.alloc_zeros(state.pool_keys.len())?,
                token_ids: stream.alloc_zeros(state.token_ids.len())?,
                pool_ids: stream.alloc_zeros(state.pool_ids.len())?,
                meta: stream.alloc_zeros(state.meta.len())?,
            });
        }
        Ok(Self {
            kv,
            gdn,
            dsa,
            latent: store
                .latent
                .iter()
                .map(|ring| {
                    ensure!(
                        ring.codes.len().is_multiple_of(512)
                            && ring.scales.len() * 32 == ring.codes.len(),
                        "latent journal ring geometry"
                    );
                    Ok(LatentRing {
                        codes: stream.alloc_zeros(rows * 512)?,
                        scales: stream.alloc_zeros(rows * 16)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            compressed: store
                .compressed
                .as_ref()
                .map(|c| c.journal(rows, stream))
                .transpose()?,
            sequence: store
                .sequence
                .as_ref()
                .map(|_| stream.alloc_zeros(8))
                .transpose()?,
            token: stream.alloc_zeros(1)?,
            prefix: 0,
            rows,
            active_rows: 0,
            kv_dims,
            capacity: store.capacity as usize,
            kv_rings: store.kv_rings.clone(),
            valid: false,
        })
    }
    fn save_latent(
        &mut self,
        store: &StateStore,
        prefix: usize,
        rows: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        for (source, saved) in store.latent.iter().zip(&mut self.latent) {
            let capacity = source.codes.len() / 512;
            for (source, target, width) in [
                (&source.codes, &mut saved.codes, 512),
                (&source.scales, &mut saved.scales, 16),
            ] {
                super::copy::RingCopy {
                    stream,
                    source,
                    target,
                    source_capacity: capacity,
                    target_capacity: self.rows,
                    heads: 1,
                    head_dim: width,
                }
                .run(prefix % capacity, 0, rows, true, false)?;
            }
        }
        if let (Some(live), Some(saved)) = (&store.compressed, &mut self.compressed) {
            live.save_journal(saved, prefix, rows, stream)?;
        }
        Ok(())
    }

    fn select_latent(
        &self,
        store: &mut StateStore,
        accepted: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        if accepted < self.active_rows {
            for (saved, target) in self.latent.iter().zip(&mut store.latent) {
                let capacity = target.codes.len() / 512;
                for (source, target, width) in [
                    (&saved.codes, &mut target.codes, 512),
                    (&saved.scales, &mut target.scales, 16),
                ] {
                    super::copy::RingCopy {
                        stream,
                        source,
                        target,
                        source_capacity: self.rows,
                        target_capacity: capacity,
                        heads: 1,
                        head_dim: width,
                    }
                    .run(
                        accepted,
                        (self.prefix + accepted) % capacity,
                        self.active_rows - accepted,
                        false,
                        true,
                    )?;
                }
            }
        }
        if let (Some(live), Some(saved)) = (&mut store.compressed, &self.compressed) {
            live.select_journal(saved, (self.prefix, self.active_rows, accepted), stream)?;
        }
        Ok(())
    }

    fn check(&self, store: &StateStore) -> Result<()> {
        ensure!(
            self.kv.len() == store.kv.len()
                && self.gdn.len() == store.gdn.len()
                && self.dsa.len() == store.dsa.len()
                && self.latent.len() == store.latent.len()
                && self.compressed.is_some() == store.compressed.is_some()
                && self.sequence.is_some() == store.sequence.is_some()
                && self.capacity == store.capacity as usize
                && self.kv_rings == store.kv_rings,
            "checkpoint/state geometry mismatch"
        );
        for (a, b) in self.gdn.iter().zip(&store.gdn) {
            ensure!(
                a.s.len() == b.s.len() && a.history.len() == b.history.len(),
                "checkpoint GDN extent mismatch"
            );
        }
        for (a, b) in self.dsa.iter().zip(&store.dsa) {
            ensure!(
                a.latent.len() == b.latent.len()
                    && a.packed.len() == b.packed.len()
                    && a.pool_keys.len() == b.pool_keys.len()
                    && a.token_ids.len() == b.token_ids.len()
                    && a.pool_ids.len() == b.pool_ids.len()
                    && a.meta.len() == b.meta.len(),
                "checkpoint DSA extent mismatch"
            );
        }
        for ((kv, saved), cap, (heads, dim)) in store
            .kv
            .iter()
            .zip(&self.kv)
            .zip(&self.kv_rings)
            .zip(&self.kv_dims)
            .map(|(((kv, saved), cap), dim)| ((kv, saved), cap, dim))
        {
            if kv.k.is_empty() && kv.v.is_empty() {
                ensure!(
                    saved.k.is_empty() && saved.v.is_empty(),
                    "shared reader checkpoint extent"
                );
                continue;
            }
            let n = kv
                .compact
                .as_ref()
                .map_or_else(
                    || heads.checked_mul(*cap).and_then(|n| n.checked_mul(*dim)),
                    |c| Some(c.layout.ring_elements),
                )
                .context("checkpoint KV extent overflow")?;
            ensure!(
                kv.k.len() == n
                    && kv.v.len() == n
                    && saved.k.len() == heads * self.rows * *dim
                    && saved.v.len() == saved.k.len(),
                "checkpoint KV extent mismatch ring={cap}"
            );
        }
        Ok(())
    }
    pub fn save(
        &mut self,
        store: &StateStore,
        token: &CudaSlice<u32>,
        prefix: usize,
        stream: &Arc<CudaStream>,
        validation: Option<(&CudaFunction, Tensor<u32, 1>)>,
    ) -> Result<()> {
        self.save_rows(store, token, prefix, self.rows, stream, validation)
    }
    pub fn save_rows(
        &mut self,
        store: &StateStore,
        token: &CudaSlice<u32>,
        prefix: usize,
        rows: usize,
        stream: &Arc<CudaStream>,
        validation: Option<(&CudaFunction, Tensor<u32, 1>)>,
    ) -> Result<()> {
        self.valid = false;
        self.check(store)?;
        ensure!(
            rows > 0 && rows <= self.rows && token.len() == 1 && prefix < self.capacity,
            "checkpoint writes exceed capacity"
        );
        let active_rows = rows.min(self.capacity - prefix);
        if let Some(seq) = &store.sequence {
            ensure!(seq.len() == 8, "checkpoint sequence extent mismatch");
            if let Some((check, flag)) = validation {
                flag.validate()?;
                ensure!(flag.stride == [1], "checkpoint status extent mismatch");
                let flag_ptr = flag.element_ptr(flag.shape[0] as usize - 1)?;
                unsafe {
                    stream
                        .launch_builder(check)
                        .arg(seq)
                        .arg(&(prefix as i32))
                        .arg(&(self.capacity as i32))
                        .arg(&(rows as i32))
                        .arg(&flag_ptr)
                        .launch(super::ops::grid(1, 1))
                        .context("checkpoint sequence-check launch")?;
                }
            } else {
                let host = stream.clone_dtoh(seq)?;
                ensure!(
                    host.len() == 8 && host[0] >= 0 && host[0] as usize == prefix,
                    "checkpoint prefix differs from device state"
                );
                SequenceMeta {
                    prefix: host[0],
                    valid_rows: host[1],
                    key_count: host[2],
                    capacity: host[3],
                    causal: host[4],
                    reserved: [host[5], host[6], host[7]],
                }
                .validate(store.capacity, rows as u32)?;
            }
        }
        self.save_latent(store, prefix, active_rows, stream)?;
        for (src, dst) in store.gdn.iter().zip(&mut self.gdn) {
            stream.memcpy_dtod(&src.s, &mut dst.s)?;
            stream.memcpy_dtod(&src.history, &mut dst.history)?;
        }
        for (src, dst) in store.dsa.iter().zip(&mut self.dsa) {
            dst.save_window(src, prefix, active_rows, stream)?;
        }
        for (((src, dst), cap), (heads, dim)) in store
            .kv
            .iter()
            .zip(&mut self.kv)
            .zip(&self.kv_rings)
            .zip(&self.kv_dims)
        {
            if src.k.is_empty() && src.v.is_empty() {
                continue;
            }
            for (a, b) in [(&src.k, &mut dst.k), (&src.v, &mut dst.v)] {
                if src.compact.is_none() && *cap == self.capacity {
                    super::copy::columns(
                        stream,
                        a,
                        b,
                        super::copy::Rect {
                            rows: *heads,
                            width: active_rows * (*dim),
                            src_pitch: self.capacity * (*dim),
                            src_col: prefix * (*dim),
                            dst_pitch: self.rows * (*dim),
                            dst_col: 0,
                        },
                    )?;
                    continue;
                }
                for row in 0..active_rows {
                    let pos = if src.compact.is_some() {
                        crate::kv::ring_slot(prefix + row, *cap)?
                    } else {
                        (prefix + row) % cap
                    };
                    super::copy::columns(
                        stream,
                        a,
                        b,
                        super::copy::Rect {
                            rows: *heads,
                            width: (*dim),
                            src_pitch: cap * (*dim),
                            src_col: pos * (*dim),
                            dst_pitch: self.rows * (*dim),
                            dst_col: row * (*dim),
                        },
                    )?;
                }
            }
            if let Some(c) = &src.compact {
                c.cursor_mode(
                    c.view(&src.k, &src.v, stream),
                    store.seq_ref(stream)?,
                    1,
                    stream,
                )?;
            }
        }
        if let (Some(seq), Some(saved)) = (&store.sequence, &mut self.sequence) {
            stream.memcpy_dtod(seq, saved)?;
        }
        stream.memcpy_dtod(token, &mut self.token)?;
        self.prefix = prefix;
        self.active_rows = active_rows;
        self.valid = true;
        Ok(())
    }
    pub fn restore(
        &self,
        store: &mut StateStore,
        token: &mut CudaSlice<u32>,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        ensure!(self.valid, "checkpoint has no valid snapshot");
        self.check(store)?;
        self.select_latent(store, 0, stream)?;
        ensure!(token.len() == 1, "checkpoint token extent mismatch");
        for (src, dst) in self.gdn.iter().zip(&mut store.gdn) {
            stream.memcpy_dtod(&src.s, &mut dst.s)?;
            stream.memcpy_dtod(&src.history, &mut dst.history)?;
        }
        for (src, dst) in self.dsa.iter().zip(&mut store.dsa) {
            src.restore_window(dst, self.prefix, self.active_rows, stream)?;
        }
        self.restore_kv_rows(store, 0, self.active_rows, stream)?;
        if let (Some(saved), Some(seq)) = (&self.sequence, &mut store.sequence) {
            stream.memcpy_dtod(saved, seq)?;
        }
        for kv in &store.kv {
            if let Some(c) = &kv.compact {
                c.cursor_mode(
                    c.view(&kv.k, &kv.v, stream),
                    store.seq_ref(stream)?,
                    2,
                    stream,
                )?;
            }
        }
        stream.memcpy_dtod(&self.token, token)?;
        Ok(())
    }
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn select_prefix(
        &self,
        store: &mut StateStore,
        prefixes: &[GdnState],
        accepted: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        ensure!(self.valid, "checkpoint has no valid snapshot");
        self.check(store)?;
        ensure!(
            accepted <= self.active_rows && prefixes.len() == store.gdn.len(),
            "checkpoint accepted={accepted} rows={} prefix_layers={} state_layers={}",
            self.active_rows,
            prefixes.len(),
            store.gdn.len()
        );
        for (layer, (prefix, state)) in prefixes.iter().zip(&store.gdn).enumerate() {
            let states = state.s.len().checked_mul(self.rows - 1);
            let history = state.history.len().checked_mul(self.rows - 1);
            ensure!(
                states == Some(prefix.s.len()) && history == Some(prefix.history.len()),
                "GDN prefix layer={layer} images={} S={} history={} live_S={} live_history={}",
                self.rows - 1,
                prefix.s.len(),
                prefix.history.len(),
                state.s.len(),
                state.history.len()
            );
        }
        if accepted < self.active_rows {
            for ((saved, prefix), state) in self.gdn.iter().zip(prefixes).zip(&mut store.gdn) {
                for (original, images, live) in [
                    (&saved.s, &prefix.s, &mut state.s),
                    (&saved.history, &prefix.history, &mut state.history),
                ] {
                    if accepted == 0 {
                        stream.memcpy_dtod(original, live)?;
                    } else {
                        let count = live.len();
                        stream.memcpy_dtod(
                            &images.slice((accepted - 1) * count..accepted * count),
                            live,
                        )?;
                    }
                }
            }
            for (saved, state) in self.dsa.iter().zip(&mut store.dsa) {
                if accepted == 0 {
                    saved.restore_window(state, self.prefix, self.active_rows, stream)?;
                } else {
                    let spec = state.spec();
                    let trunc = crate::mtp::glm_mtp_dsa_truncation(
                        spec,
                        self.capacity,
                        self.prefix,
                        self.active_rows,
                        accepted,
                    )?;
                    let latent_dim = spec.latent_dim as usize;
                    let packed_width = spec.packed_width() as usize;
                    let index_dim = spec.index_dim as usize;
                    for &slot in &trunc.restore_slots {
                        stream.memcpy_dtod(
                            &saved
                                .latent
                                .slice(slot * latent_dim..(slot + 1) * latent_dim),
                            &mut state
                                .latent
                                .slice_mut(slot * latent_dim..(slot + 1) * latent_dim),
                        )?;
                        stream.memcpy_dtod(
                            &saved
                                .packed
                                .slice(slot * packed_width..(slot + 1) * packed_width),
                            &mut state
                                .packed
                                .slice_mut(slot * packed_width..(slot + 1) * packed_width),
                        )?;
                        stream.memcpy_dtod(
                            &saved.token_ids.slice(slot..slot + 1),
                            &mut state.token_ids.slice_mut(slot..slot + 1),
                        )?;
                    }
                    if let Some(out) = trunc.incomplete_pool {
                        stream
                            .memcpy_htod(&[-1i32], &mut state.pool_ids.slice_mut(out..out + 1))?;
                        stream.memset_zeros(
                            &mut state
                                .pool_keys
                                .slice_mut(out * index_dim..(out + 1) * index_dim),
                        )?;
                    }
                    for &out in &trunc.restore_pools {
                        stream.memcpy_dtod(
                            &saved.pool_ids.slice(out..out + 1),
                            &mut state.pool_ids.slice_mut(out..out + 1),
                        )?;
                        stream.memcpy_dtod(
                            &saved
                                .pool_keys
                                .slice(out * index_dim..(out + 1) * index_dim),
                            &mut state
                                .pool_keys
                                .slice_mut(out * index_dim..(out + 1) * index_dim),
                        )?;
                    }
                    state.set_meta(stream, trunc.meta)?;
                }
            }
        }
        self.select_latent(store, accepted, stream)?;
        self.restore_kv_rows(store, accepted, self.active_rows, stream)
    }
    pub(crate) fn restore_for_replay(
        &self,
        store: &mut StateStore,
        committed: usize,
        verified_rows: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        ensure!(self.valid, "checkpoint has no valid snapshot");
        self.check(store)?;
        ensure!(
            verified_rows > 0 && verified_rows <= self.active_rows && committed <= verified_rows,
            "checkpoint committed={committed} verified_rows={verified_rows} exceeds active_rows={}",
            self.active_rows
        );
        self.select_latent(store, committed, stream)?;
        if committed < verified_rows {
            for (saved, state) in self.gdn.iter().zip(&mut store.gdn) {
                stream.memcpy_dtod(&saved.s, &mut state.s)?;
                stream.memcpy_dtod(&saved.history, &mut state.history)?;
            }
            for (saved, state) in self.dsa.iter().zip(&mut store.dsa) {
                saved.restore_window(state, self.prefix, self.active_rows, stream)?;
            }
        }
        self.restore_kv_rows(store, committed, verified_rows, stream)
    }
    fn restore_kv_rows(
        &self,
        store: &mut StateStore,
        first: usize,
        end: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        ensure!(
            first <= end && end <= self.active_rows,
            "accepted KV rows={first}..{end} exceeds checkpoint rows={}",
            self.active_rows
        );
        if first == end {
            return Ok(());
        }
        for (((src, dst), cap), (heads, dim)) in self
            .kv
            .iter()
            .zip(&mut store.kv)
            .zip(&self.kv_rings)
            .zip(&self.kv_dims)
        {
            if src.k.is_empty() && src.v.is_empty() {
                continue;
            }
            let compact = dst.compact.is_some();
            for (a, b) in [(&src.k, &mut dst.k), (&src.v, &mut dst.v)] {
                if !compact && *cap == self.capacity {
                    super::copy::columns(
                        stream,
                        a,
                        b,
                        super::copy::Rect {
                            rows: *heads,
                            width: (end - first) * (*dim),
                            src_pitch: self.rows * (*dim),
                            src_col: first * (*dim),
                            dst_pitch: self.capacity * (*dim),
                            dst_col: (self.prefix + first) * (*dim),
                        },
                    )?;
                    continue;
                }
                for row in first..end {
                    let pos = if compact {
                        crate::kv::ring_slot(self.prefix + row, *cap)?
                    } else {
                        (self.prefix + row) % cap
                    };
                    super::copy::columns(
                        stream,
                        a,
                        b,
                        super::copy::Rect {
                            rows: *heads,
                            width: (*dim),
                            src_pitch: self.rows * (*dim),
                            src_col: row * (*dim),
                            dst_pitch: cap * (*dim),
                            dst_col: pos * (*dim),
                        },
                    )?;
                }
            }
        }
        Ok(())
    }
    pub fn bytes(&self) -> usize {
        self.kv
            .iter()
            .map(|v| (v.k.len() + v.v.len()) * 2)
            .sum::<usize>()
            + self
                .gdn
                .iter()
                .map(|v| (v.s.len() + v.history.len()) * 4)
                .sum::<usize>()
            + self
                .dsa
                .iter()
                .map(|d| {
                    (d.latent.len() + d.packed.len() + d.pool_keys.len()) * 2
                        + (d.token_ids.len() + d.pool_ids.len() + d.meta.len()) * 4
                })
                .sum::<usize>()
            + self
                .latent
                .iter()
                .map(|v| v.codes.len() + v.scales.len())
                .sum::<usize>()
            + self
                .compressed
                .as_ref()
                .map_or(0, LatentCompressedState::bytes)
            + 4
            + self.sequence.as_ref().map_or(0, |s| s.len() * 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsa_verify_window_copies_only_touched_rows_and_pools() -> Result<()> {
        for (prefix, expected) in [(2, 3376), (3, 3636), (16382, 3376)] {
            let w = DsaWindow::new(prefix, 2, 16384)?;
            let bytes = w.words.iter().map(|r| r.len() * 2).sum::<usize>()
                + w.ids.iter().map(|r| r.len() * 4).sum::<usize>();
            assert_eq!(bytes, expected);
            assert_eq!(w.ids[0], prefix..prefix + 2);
            assert_eq!(w.ids[1], prefix / 4..(prefix + 2).div_ceil(4));
            assert_eq!(w.ids[2], 0..8);
        }
        assert!(DsaWindow::new(16383, 2, 16384).is_err());
        assert!(DsaWindow::new(usize::MAX, 1, 16384).is_err());
        Ok(())
    }

    fn deepseek_spec() -> crate::model_spec::ModelSpec {
        let root: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/data/deepseek41-flash-config.json"
        ))
        .unwrap();
        crate::model_spec::ModelSpec::deepseek_v41(&root, &serde_json::Value::Null).unwrap()
    }

    #[test]
    fn compressed_ownership_keeps_kv_and_selection_sources_separate() -> Result<()> {
        let spec = deepseek_spec();
        let owners = latent_owners(&spec)?;
        assert_eq!(&owners[..2], &[None, None]);
        for (layer, mapping) in owners.iter().enumerate().take(40).skip(2) {
            let kv = [2, 8, 14, 20].into_iter().rfind(|&v| v <= layer).unwrap();
            let index = [2, 8, 14, 20, 24, 28, 32, 36]
                .into_iter()
                .rfind(|&v| v <= layer)
                .unwrap();
            assert_eq!(
                *mapping,
                Some(LatentOwners {
                    kv,
                    index,
                    ratio: if layer < 20 { 2 } else { 1 }
                })
            );
        }
        let mut wrong = spec.clone();
        wrong
            .deepseek_v41
            .as_mut()
            .unwrap()
            .kv_source_layer_ids
            .retain(|&v| v != 20);
        assert!(latent_owners(&wrong).is_err());
        let mut wrong = spec;
        wrong
            .deepseek_v41
            .as_mut()
            .unwrap()
            .index_source_layer_ids
            .swap(0, 1);
        assert!(latent_owners(&wrong).is_err());
        Ok(())
    }

    /// Per-layer ring extents [window, head_dim] codes and [window, head_dim/32]
    /// scales (window 128, head_dim 512) and the 40-layer state total.
    #[test]
    fn latent_ring_extents_match_the_window_geometry() {
        let spec = deepseek_spec();
        assert_eq!(
            latent_ring_extents(&spec).unwrap(),
            (128 * 512, 128 * (512 / 32))
        );
        let per_layer = 128 * 512 + 128 * 16;
        assert_eq!(per_layer, 67_584);
        assert_eq!(spec.layers.len(), 40);
        assert_eq!(spec.layers.len() * per_layer, 2_703_360);
        let mut bad = spec.clone();
        bad.head_dim = 513;
        let error = latent_ring_extents(&bad).unwrap_err().to_string();
        assert!(error.contains("multiple of 32"), "{error}");
        let mut bad = spec;
        bad.layers[0].sliding_window = None;
        let error = latent_ring_extents(&bad).unwrap_err().to_string();
        assert!(error.contains("window"), "{error}");
    }
}
