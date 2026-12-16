use super::placement::{stored_allocation_bytes, stored_allocation_granularity};
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::CudaViewMut;
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtrMut;
use crate::backend::gpu::weights::disk_read::block_drive_count;
use crate::backend::gpu::weights::disk_read::claim_order;
use crate::backend::gpu::weights::quant_source_finite;
use crate::experts::disk::AlignedBytes;
use crate::experts::disk::SpanReader;
use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::TensorEntry;
use crate::format::gguf::GgmlType;
use crate::models::minimax_h3::H3Spec;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::Dtype;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

pub(super) fn upload_runtime_half(
    stream: &Arc<CudaStream>,
    fp16: bool,
    name: &str,
    table: &[bf16],
) -> Result<CudaSlice<bf16>> {
    let mut converted = Vec::new();
    let bits = if fp16 {
        converted.extend_from_slice(table);
        crate::format::tensors::bf16_table_to_runtime_half(name, &mut converted)?;
        converted.as_slice()
    } else {
        table
    };
    stream
        .clone_htod(bits)
        .with_context(|| format!("upload {name}"))
}

fn equal_int8_bf16_rate(arch: &crate::backend::setup::DeviceArchitecture) -> bool {
    matches!(
        arch,
        crate::backend::setup::DeviceArchitecture::Hip(name) if name.starts_with("gfx11")
    )
}

pub(super) fn bf16_preferred_for_device(
    arch: &crate::backend::setup::DeviceArchitecture,
    spec: &H3Spec,
    geometry: &crate::models::minimax_h3::Geometry,
    free_bytes: u64,
    weight_bytes: u64,
) -> Result<bool> {
    if !equal_int8_bf16_rate(arch) {
        return Ok(false);
    }
    let activation_bytes = crate::models::minimax_h3::unchunked_activation_bytes(spec, geometry)?;
    let sum = weight_bytes
        .checked_add(activation_bytes)
        .context("placement byte sum")?;
    Ok(sum <= free_bytes)
}

/// Session or request budget with reserves deducted once at open.
/// Unified host allocations also use device capacity.
#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct H3Budget {
    pub(crate) device_total: usize,
    pub(crate) device_initial_free: usize,
    pub(crate) device_reserve: usize,
    pub(crate) device_remaining: usize,
    pub(crate) device_granularity: usize,
    pub(crate) host_initial_available: usize,
    pub(crate) host_reserve: usize,
    pub(crate) host_remaining: usize,
    #[serde(skip_serializing)]
    pub(crate) unified_pool: bool,
    #[serde(skip_serializing)]
    pub(crate) pooled_host_charged: usize,
}

impl H3Budget {
    pub(crate) fn sample(d: &Device) -> Result<Self> {
        d.ctx.synchronize()?;
        let (device_free, device_total, _) = d.pool_memory()?;
        let device_granularity = stored_allocation_granularity(d)?;
        if d.unified_pool()? {
            return Self::from_pool(device_free, device_total, device_granularity);
        }
        let host_available = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
        Self::from_measured(
            device_free,
            device_total,
            device_granularity,
            host_available,
        )
    }

    pub(crate) fn from_measured(
        device_free: usize,
        device_total: usize,
        device_granularity: usize,
        host_available: usize,
    ) -> Result<Self> {
        ensure!(
            device_free <= device_total && device_granularity > 0,
            "invalid H3 memory sample: free={device_free} total={device_total} granule={device_granularity}"
        );
        let device_reserve = crate::generate::prefill::device_reserve(device_total);
        let device_remaining = device_free.checked_sub(device_reserve).with_context(|| {
            format!(
                "initial free VRAM {device_free} is below device reserve {device_reserve} (total {device_total})"
            )
        })?;
        let host_reserve = crate::generate::prefill::host_reserve(host_available);
        let host_remaining = host_available.checked_sub(host_reserve).with_context(|| {
            format!(
                "initial available host RAM {host_available} is below host reserve {host_reserve}"
            )
        })?;
        Ok(Self {
            device_total,
            device_initial_free: device_free,
            device_reserve,
            device_remaining,
            device_granularity,
            host_initial_available: host_available,
            host_reserve,
            host_remaining,
            unified_pool: false,
            pooled_host_charged: 0,
        })
    }

    /// One pool of host and device: `pool_free` available bytes of `total`, and one reserve held
    /// back from the device and the host alike.
    pub(crate) fn from_pool(
        pool_free: usize,
        total: usize,
        device_granularity: usize,
    ) -> Result<Self> {
        ensure!(
            pool_free <= total && device_granularity > 0,
            "invalid H3 pool sample: free={pool_free} total={total} granule={device_granularity}"
        );
        let device_reserve = crate::generate::prefill::device_reserve(total);
        let remaining = pool_free.checked_sub(device_reserve).with_context(|| {
            format!(
                "pool free {pool_free} is below device reserve {device_reserve} (total {total})"
            )
        })?;
        Ok(Self {
            device_total: total,
            device_initial_free: pool_free,
            device_reserve,
            device_remaining: remaining,
            device_granularity,
            host_initial_available: pool_free,
            host_reserve: device_reserve,
            host_remaining: remaining,
            unified_pool: true,
            pooled_host_charged: 0,
        })
    }

    pub(super) fn host_available_after_bind(&self, pool_free: usize) -> Result<usize> {
        if self.unified_pool {
            Ok(pool_free)
        } else {
            Ok(usize::try_from(crate::backend::setup::host_memory(
                Path::new("/"),
            )?)?)
        }
    }

    pub(crate) fn device_limit(&self) -> usize {
        self.device_initial_free - self.device_reserve
    }

    pub(crate) fn host_limit(&self) -> usize {
        self.host_initial_available - self.host_reserve
    }

    /// Remaining host bytes available for pinned allocations after reserving kernel/driver metadata.
    pub(crate) fn spendable_pinned_host(&self) -> usize {
        self.host_remaining
            .saturating_sub(crate::generate::prefill::pinned_host_overhead(
                self.host_remaining,
            ))
    }

    /// Bytes a pinned host tier may hold: none on one pool, where a pinned copy costs the bytes
    /// of a resident layer and is copied again at every visit.
    pub(crate) fn host_tier_budget(&self) -> usize {
        if self.unified_pool {
            0
        } else {
            self.spendable_pinned_host()
        }
    }

    pub(crate) fn charge_device(&mut self, stage: &str, bytes: usize) -> Result<usize> {
        if bytes == 0 {
            return Ok(0);
        }
        let charged = stored_allocation_bytes(bytes, self.device_granularity)?;
        self.charge_device_exact(stage, charged)?;
        Ok(charged)
    }

    pub(crate) fn charge_device_exact(&mut self, stage: &str, bytes: usize) -> Result<()> {
        self.device_remaining = self.device_available_after(stage, bytes)?;
        if self.unified_pool {
            self.host_remaining = self.host_remaining.min(self.device_remaining);
        }
        Ok(())
    }

    pub(crate) fn release_device(&mut self, charged: usize) -> Result<()> {
        let next = self
            .device_remaining
            .checked_add(charged)
            .context("device budget release overflow")?;
        ensure!(
            next <= self.device_limit() - self.pooled_host_charged,
            "device budget release {charged} exceeds initial spendable {}",
            self.device_limit()
        );
        self.device_remaining = next;
        if self.unified_pool {
            self.host_remaining = next.min(self.host_limit() - self.pooled_host_charged);
        }
        Ok(())
    }

    pub(crate) fn device_available_after(&self, stage: &str, pending: usize) -> Result<usize> {
        self.device_remaining.checked_sub(pending).with_context(|| {
            format!(
                "admission phase={stage} pool={} required={pending} available={} deficit={} bytes",
                if self.unified_pool {
                    "unified"
                } else {
                    "device"
                },
                self.device_remaining,
                pending - self.device_remaining
            )
        })
    }

    pub(crate) fn require_device(&self, stage: &str, needed: usize) -> Result<()> {
        self.device_available_after(stage, needed).map(|_| ())
    }

    /// Pending request bytes are reserved but not yet live.
    pub(super) fn charge_setup_growth(
        &mut self,
        pending: usize,
        available: impl FnOnce() -> Result<u64>,
    ) -> Result<usize> {
        if self.unified_pool {
            return Ok(0);
        }
        let charged = (self.host_limit() - self.host_remaining)
            .checked_sub(pending)
            .context("pending request exceeds host charges")?;
        let growth = self
            .host_initial_available
            .saturating_sub(usize::try_from(available()?)?);
        let debit = growth.saturating_sub(charged);
        self.charge_host("image_setup", debit)?;
        Ok(debit)
    }

    pub(crate) fn charge_host(&mut self, stage: &str, bytes: usize) -> Result<()> {
        self.host_remaining = self.host_remaining.checked_sub(bytes).with_context(|| {
            format!(
                "admission phase={stage} pool=host required={bytes} available={} deficit={} bytes",
                self.host_remaining,
                bytes - self.host_remaining
            )
        })?;
        if self.unified_pool {
            self.device_remaining -= bytes;
            self.pooled_host_charged += bytes;
        }
        Ok(())
    }

    pub(crate) fn release_host(&mut self, bytes: usize) -> Result<()> {
        let next = self
            .host_remaining
            .checked_add(bytes)
            .context("host budget release overflow")?;
        ensure!(
            next <= self.host_limit(),
            "host budget release {bytes} exceeds initial spendable {}",
            self.host_limit()
        );
        if self.unified_pool {
            self.pooled_host_charged = self
                .pooled_host_charged
                .checked_sub(bytes)
                .context("unified host release exceeds live host allocations")?;
            self.device_remaining += bytes;
        }
        self.host_remaining = next;
        Ok(())
    }
}

/// Selects `fl2va_bf16` over `fl2va_int8_convrot` when detected hardware has equal BF16/INT8 tensor-core rate
/// and the BF16 checkpoint plus activations fit in device memory.
pub(crate) fn prefer_hyperflow_bf16(
    ordinal: usize,
    spec: &H3Spec,
    component: &Path,
    geometry: &crate::models::minimax_h3::Geometry,
) -> Result<bool> {
    let device = Device::new(ordinal)?;
    if !equal_int8_bf16_rate(&device.info.arch) {
        return Ok(false);
    }
    let manifest = MappedCheckpoint::open_component(component, "diffusion_pytorch_model")?
        .minimax_h3_manifest(spec)?;
    let budget = H3Budget::sample(&device)?;
    bf16_preferred_for_device(
        &device.info.arch,
        spec,
        geometry,
        u64::try_from(budget.device_remaining)?,
        u64::try_from(manifest.resident_bytes)?,
    )
}

/// Direct-IO read granularity.
const READ_CHUNK_BYTES: u64 = 32 << 20;

/// Published element types a tensor upload accepts.
pub(super) trait Element: crate::backend::gpu::DeviceRepr {
    const DTYPE: Dtype;
    fn finite(bytes: &[u8]) -> bool;
}

impl Element for bf16 {
    const DTYPE: Dtype = Dtype::BF16;
    fn finite(bytes: &[u8]) -> bool {
        width2_finite(bytes, 0x7f80)
    }
}

impl Element for f32 {
    const DTYPE: Dtype = Dtype::F32;
    fn finite(bytes: &[u8]) -> bool {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|v| f32::from_le_bytes(*v).is_finite())
    }
}

impl Element for i8 {
    const DTYPE: Dtype = Dtype::I8;
    /// Every int8 code is finite.
    fn finite(_bytes: &[u8]) -> bool {
        true
    }
}

/// O_DIRECT reads of single manifest tensors through one aligned pageable staging buffer.
pub(super) struct EntryReader {
    pub(super) dir: PathBuf,
    readers: BTreeMap<String, SpanReader>,
    staging: Option<AlignedBytes>,
}

/// One batched direct-read destination: tensor identity plus a disjoint writable
/// window of the pinned arena at the tensor's packed offset, exactly its
/// `entry.bytes`; only the owning worker thread dereferences it.
pub(super) struct DirectRead<'a> {
    pub(super) name: &'a str,
    pub(super) entry: &'a TensorEntry,
    pub(super) dest: *mut u8,
    pub(super) dest_len: usize,
    pub(super) cast: FillCast,
}

fn align_min() -> usize {
    4096
}

/// The batch base pointer, Send by the disjoint-index discipline of `read_many_direct`.
struct DirectBatch(*mut u8);

impl Copy for DirectBatch {}

impl Clone for DirectBatch {
    fn clone(&self) -> Self {
        *self
    }
}

unsafe impl Send for DirectBatch {}

unsafe impl Sync for DirectBatch {}

/// One owned direct-read destination: a tensor identity plus a disjoint writable window of a
/// pinned arena. `Raw` fills `entry.bytes`; `F32ToBf16` fills half of it with the narrowed
/// values. Ownership lets the batch cross into a fill thread.
#[derive(Clone)]
pub(crate) struct OwnedRead {
    pub(super) name: String,
    pub(super) entry: TensorEntry,
    pub(super) dest: *mut u8,
    pub(super) dest_len: usize,
    pub(super) cast: FillCast,
}

/// Destination form of one fill read: the stored bytes, their BF16 narrowing, or BF16
/// weight bits rewritten as FP16. F32, I8, and U8 stay [`FillCast::Raw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FillCast {
    Raw,
    F32ToBf16,
    F32ToFp16,
    Bf16ToFp16,
}

pub(super) fn weight_fill_cast(fp16: bool, entry: &TensorEntry) -> FillCast {
    if fp16 && matches!(entry.quant, None | Some(GgmlType::Bf16)) && entry.dtype == Dtype::BF16 {
        FillCast::Bf16ToFp16
    } else {
        FillCast::Raw
    }
}

/// Element stored in the filled window. FP16 casts use exponent `0x7C00`; BF16 uses `0x7F80`.
pub(super) fn fill_element_dtype(cast: FillCast, published: Dtype) -> Dtype {
    match cast {
        FillCast::Bf16ToFp16 | FillCast::F32ToFp16 => Dtype::F16,
        FillCast::F32ToBf16 => Dtype::BF16,
        FillCast::Raw => published,
    }
}

fn width2_finite(bytes: &[u8], exponent: u16) -> bool {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .all(|v| u16::from_le_bytes(*v) & exponent != exponent)
}

pub(super) fn runtime_half_finite(bytes: &[u8], dtype: Dtype) -> bool {
    let exponent = match dtype {
        Dtype::F16 => 0x7c00,
        Dtype::BF16 => 0x7f80,
        _ => return false,
    };
    width2_finite(bytes, exponent)
}

/// The resident ring's raw windows keep the loader's finite check: unquantized F32, BF16, and
/// F16 kept in raw form are scanned before publication; every I8 code is finite.
pub(in crate::backend::gpu::models) fn resident_raw_finite(
    name: &str,
    entry: &TensorEntry,
    cast: FillCast,
    window: &[u8],
) -> Result<()> {
    if cast == FillCast::Raw && entry.quant.is_none() {
        match entry.dtype {
            Dtype::F32 => ensure!(<f32 as Element>::finite(window), "{name}: nonfinite value"),
            Dtype::BF16 => ensure!(<bf16 as Element>::finite(window), "{name}: nonfinite value"),
            Dtype::F16 => ensure!(
                runtime_half_finite(window, Dtype::F16),
                "{name}: nonfinite value"
            ),
            Dtype::I8 => {}
            other => bail!("{name}: unsupported raw resident dtype {other:?}"),
        }
    }
    Ok(())
}

const MIN_RING_CHUNK_BYTES: usize = 4 << 20;

#[derive(Clone, Copy, Debug)]
pub(in crate::backend::gpu::models) struct ResidentRingSpec {
    pub(in crate::backend::gpu::models) src_bytes: usize,
    pub(in crate::backend::gpu::models) cast: FillCast,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::backend::gpu::models) struct ResidentRingPlan {
    pub(in crate::backend::gpu::models) ring: bool,
    pub(in crate::backend::gpu::models) drives: usize,
    pub(in crate::backend::gpu::models) shards: usize,
    pub(in crate::backend::gpu::models) tensors: usize,
    pub(in crate::backend::gpu::models) chunks: usize,
    pub(in crate::backend::gpu::models) in_flight: usize,
    pub(in crate::backend::gpu::models) chunk_bytes: usize,
    pub(in crate::backend::gpu::models) slot_bytes: usize,
    pub(in crate::backend::gpu::models) ring_bytes: usize,
    pub(in crate::backend::gpu::models) bounce_bound_bytes: usize,
    pub(in crate::backend::gpu::models) host_available_bytes: usize,
    pub(in crate::backend::gpu::models) host_reserve_bytes: usize,
}

pub(super) fn dest_bytes_for_src_chunk(cast: FillCast, src_len: usize) -> Result<usize> {
    match cast {
        FillCast::Raw | FillCast::Bf16ToFp16 => Ok(src_len),
        FillCast::F32ToBf16 | FillCast::F32ToFp16 => {
            ensure!(
                src_len.is_multiple_of(4),
                "narrowing chunk length {src_len} is not a multiple of 4"
            );
            Ok(src_len / 2)
        }
    }
}

fn ring_chunk_candidates(max_src: usize) -> Vec<usize> {
    let cap = (READ_CHUNK_BYTES as usize).min(max_src);
    let cap = if cap >= 4 {
        cap - (cap % 4)
    } else {
        cap.max(1)
    };
    let floor = MIN_RING_CHUNK_BYTES.min(cap);
    let floor = if floor >= 4 {
        floor - (floor % 4)
    } else {
        floor.max(1)
    };
    let mut out = Vec::new();
    let mut current = cap;
    loop {
        if out.last().copied() != Some(current) {
            out.push(current);
        }
        if current <= floor {
            break;
        }
        let next = (current / 2).max(floor);
        current = if next >= 4 { next - (next % 4) } else { next };
    }
    out
}

fn ring_geometry(
    specs: &[ResidentRingSpec],
    chunk_bytes: usize,
    alignment: usize,
) -> Result<(usize, usize, usize)> {
    let mut chunks = 0usize;
    let mut slot_bytes = 0usize;
    let mut max_src_chunk = 0usize;
    for spec in specs {
        let step = chunk_bytes.min(spec.src_bytes.max(1));
        chunks = chunks
            .checked_add(spec.src_bytes.div_ceil(step))
            .context("resident ring chunk count overflow")?;
        let chunk_src = spec.src_bytes.min(chunk_bytes);
        max_src_chunk = max_src_chunk.max(chunk_src);
        let chunk_dst = dest_bytes_for_src_chunk(spec.cast, chunk_src)?;
        slot_bytes = slot_bytes.max(chunk_dst);
    }
    let bounce_per_worker = max_src_chunk
        .checked_add(alignment - 1)
        .map(|v| v & !(alignment - 1))
        .and_then(|v| v.checked_add(alignment))
        .context("resident ring bounce bound overflow")?;
    Ok((chunks, slot_bytes, bounce_per_worker))
}

pub(super) fn derive_resident_ring(
    specs: &[ResidentRingSpec],
    (drives, shards): (usize, usize),
    (host_available_bytes, host_reserve_bytes): (usize, usize),
    alignment: usize,
) -> Result<ResidentRingPlan> {
    ensure!(
        drives > 0 && alignment > 0 && alignment.is_power_of_two(),
        "invalid resident ring drives={drives} alignment={alignment}"
    );
    let serial = ResidentRingPlan {
        ring: false,
        drives,
        shards,
        tensors: specs.len(),
        chunks: specs.len(),
        in_flight: 1,
        chunk_bytes: 0,
        slot_bytes: 0,
        ring_bytes: 0,
        bounce_bound_bytes: 0,
        host_available_bytes,
        host_reserve_bytes,
    };
    let max_src = specs.iter().map(|s| s.src_bytes).max().unwrap_or(0);
    if specs.is_empty() || max_src == 0 {
        return Ok(serial);
    }
    let headroom = host_available_bytes.saturating_sub(host_reserve_bytes);
    let preferred_budget = headroom / 4;
    let target_workers = (2 * drives).clamp(4, 8);
    let candidates = ring_chunk_candidates(max_src);
    let fits =
        |workers: usize, chunk_bytes: usize, budget: usize| -> Result<Option<ResidentRingPlan>> {
            let (chunks, slot_bytes, bounce_per_worker) =
                ring_geometry(specs, chunk_bytes, alignment)?;
            let in_flight = workers.min(chunks);
            if in_flight < 2 {
                return Ok(None);
            }
            let ring_bytes = in_flight
                .checked_mul(slot_bytes)
                .context("resident ring bytes overflow")?;
            let bounce_bound_bytes = in_flight
                .checked_mul(bounce_per_worker)
                .context("resident ring bounce overflow")?;
            let total = ring_bytes
                .checked_add(bounce_bound_bytes)
                .context("resident ring total host bytes overflow")?;
            if total <= budget {
                Ok(Some(ResidentRingPlan {
                    ring: true,
                    drives,
                    shards,
                    tensors: specs.len(),
                    chunks,
                    in_flight,
                    chunk_bytes,
                    slot_bytes,
                    ring_bytes,
                    bounce_bound_bytes,
                    host_available_bytes,
                    host_reserve_bytes,
                }))
            } else {
                Ok(None)
            }
        };
    for &chunk_bytes in &candidates {
        if let Some(plan) = fits(target_workers, chunk_bytes, preferred_budget)? {
            return Ok(plan);
        }
    }
    for &chunk_bytes in &candidates {
        if let Some(plan) = fits(target_workers, chunk_bytes, headroom)? {
            return Ok(plan);
        }
    }
    let floor = *candidates.last().context("ring chunk candidates empty")?;
    for workers in (2..target_workers).rev() {
        if let Some(plan) = fits(workers, floor, headroom)? {
            return Ok(plan);
        }
    }
    Ok(serial)
}

/// Host ring and bounce bytes required for `derive_resident_ring` to admit the full-worker ring
/// at its floor chunk size. Returns `0` when the batch is empty or has fewer than 2 chunks.
pub(super) fn resident_ring_floor_bytes_for(
    specs: &[ResidentRingSpec],
    drives: usize,
    alignment: usize,
) -> Result<usize> {
    ensure!(
        drives > 0 && alignment > 0 && alignment.is_power_of_two(),
        "invalid resident ring drives={drives} alignment={alignment}"
    );
    let max_src = specs.iter().map(|s| s.src_bytes).max().unwrap_or(0);
    if specs.is_empty() || max_src == 0 {
        return Ok(0);
    }
    let candidates = ring_chunk_candidates(max_src);
    let floor = *candidates.last().context("ring chunk candidates empty")?;
    let (chunks, slot_bytes, bounce_per_worker) = ring_geometry(specs, floor, alignment)?;
    let in_flight = (2 * drives).clamp(4, 8).min(chunks);
    if in_flight < 2 {
        return Ok(0);
    }
    slot_bytes
        .checked_add(bounce_per_worker)
        .and_then(|per_worker| in_flight.checked_mul(per_worker))
        .context("resident ring floor host bytes overflow")
}

pub(in crate::backend::gpu::models) fn resident_ring_floor_bytes(
    dir: &Path,
    specs: &[ResidentRingSpec],
) -> Result<usize> {
    let (drives, _) = block_drive_count(dir)?;
    resident_ring_floor_bytes_for(specs, drives, align_min())
}

#[derive(Clone)]
pub(in crate::backend::gpu::models) struct ResidentRingRequest {
    pub(in crate::backend::gpu::models) name: String,
    pub(in crate::backend::gpu::models) entry: TensorEntry,
    pub(in crate::backend::gpu::models) destination: u64,
    pub(in crate::backend::gpu::models) dest_len: usize,
    pub(in crate::backend::gpu::models) cast: FillCast,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ResidentChunk {
    pub(super) request: usize,
    pub(super) src_offset: usize,
    pub(super) src_len: usize,
    pub(super) dst_ptr: u64,
    pub(super) dst_len: usize,
}

pub(super) fn build_resident_chunks(
    requests: &[ResidentRingRequest],
    chunk_bytes: usize,
) -> Result<Vec<ResidentChunk>> {
    ensure!(chunk_bytes > 0, "resident ring chunk_bytes is zero");
    let mut chunks = Vec::new();
    for (index, req) in requests.iter().enumerate() {
        let expected_dst = dest_bytes_for_src_chunk(req.cast, req.entry.bytes)?;
        ensure!(
            req.dest_len == expected_dst,
            "{}: resident ring dest_len {} differs from expected {expected_dst}",
            req.name,
            req.dest_len
        );
        let step = chunk_bytes.min(req.entry.bytes.max(1));
        if matches!(req.cast, FillCast::F32ToBf16 | FillCast::F32ToFp16) {
            ensure!(
                step.is_multiple_of(4),
                "{}: narrowing step {step} is not a multiple of 4",
                req.name
            );
        } else if req.cast == FillCast::Bf16ToFp16
            || matches!(req.entry.dtype, Dtype::BF16 | Dtype::F16)
        {
            ensure!(
                step.is_multiple_of(2),
                "{}: half-width step {step} is not a multiple of 2",
                req.name
            );
        } else if req.entry.dtype == Dtype::F32 {
            ensure!(
                step.is_multiple_of(4),
                "{}: F32 step {step} is not a multiple of 4",
                req.name
            );
        }
        let mut src_offset = 0usize;
        while src_offset < req.entry.bytes {
            let src_len = step.min(req.entry.bytes - src_offset);
            let dst_offset = dest_bytes_for_src_chunk(req.cast, src_offset)?;
            let dst_len = dest_bytes_for_src_chunk(req.cast, src_len)?;
            let dst_ptr = req
                .destination
                .checked_add(u64::try_from(dst_offset)?)
                .with_context(|| format!("{}: resident ring destination overflow", req.name))?;
            chunks.push(ResidentChunk {
                request: index,
                src_offset,
                src_len,
                dst_ptr,
                dst_len,
            });
            src_offset += src_len;
        }
    }
    Ok(chunks)
}

pub(in crate::backend::gpu::models) fn plan_resident_ring(
    component: &'static str,
    dir: &Path,
    specs: &[ResidentRingSpec],
    shards: usize,
    budget: &H3Budget,
) -> Result<ResidentRingPlan> {
    let (drives, drives_source) = block_drive_count(dir)?;
    let live_bounce = LIVE_FILL_BOUNCE_BYTES.load(std::sync::atomic::Ordering::SeqCst);
    let headroom = budget.host_remaining.saturating_sub(live_bounce);
    let available = headroom.saturating_add(budget.host_reserve);
    let plan = derive_resident_ring(
        specs,
        (drives, shards),
        (available, budget.host_reserve),
        align_min(),
    )?;
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_fill_schedule": {
                "component": component,
                "decision": if plan.ring { "ring" } else { "serial" },
                "drives": plan.drives,
                "drives_source": drives_source,
                "requests": plan.tensors,
                "chunks": plan.chunks,
                "shards": plan.shards,
                "in_flight": plan.in_flight,
                "chunk_bytes": plan.chunk_bytes,
                "ring_bytes": plan.ring_bytes,
                "slot_bytes": plan.slot_bytes,
                "bounce_bound_bytes": plan.bounce_bound_bytes,
                "live_fill_bounce_bytes": live_bounce,
                "host_available_bytes": plan.host_available_bytes,
                "host_reserve_bytes": plan.host_reserve_bytes}})
        );
    }
    Ok(plan)
}

pub(super) fn execute_resident_ring(
    d: &Device,
    dir: &Path,
    requests: &[ResidentRingRequest],
    chunks: &[ResidentChunk],
    plan: &ResidentRingPlan,
) -> Result<()> {
    ensure!(
        plan.ring && plan.in_flight >= 2,
        "resident ring not admitted"
    );
    ensure!(!chunks.is_empty(), "resident ring chunk list is empty");
    let ready = d
        .stream
        .record_event(Some(crate::backend::gpu::EVENT_DISABLE_TIMING))?;
    d.upload.wait(&ready)?;
    let in_flight = plan.in_flight;
    let slot_bytes = plan.slot_bytes;
    let mut pin = unsafe { d.ctx.alloc_pinned_with_flags::<u8>(plan.ring_bytes, 0)? };
    struct RingBase(*mut u8);
    unsafe impl Send for RingBase {}
    unsafe impl Sync for RingBase {}
    let producer_base = RingBase(pin.as_mut_ptr()?);
    let consumer_base = pin.as_mut_ptr()?;
    let events = (0..in_flight)
        .map(|_| {
            d.ctx
                .new_event(Some(crate::backend::gpu::EVENT_DISABLE_TIMING))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let free = Arc::new((
        std::sync::Mutex::new((0..in_flight).collect::<Vec<_>>()),
        std::sync::Condvar::new(),
    ));
    let abort = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (done_tx, done_rx) = std::sync::mpsc::channel::<Result<(usize, usize)>>();
    let producer_dir = dir.to_path_buf();
    let producer_requests = requests.to_vec();
    let producer_chunks = chunks.to_vec();
    let producer_free = Arc::clone(&free);
    let producer_abort = Arc::clone(&abort);
    let producer = std::thread::Builder::new()
        .name("resident-ring".to_owned())
        .spawn(move || -> Result<()> {
            let base = &producer_base;
            let mut reader = EntryReader::new(&producer_dir);
            let readers = reader.open_shards(
                producer_requests
                    .iter()
                    .map(|request| request.entry.shard.as_str()),
            )?;
            let order = claim_order(&producer_chunks, |chunk| {
                producer_requests[chunk.request].entry.shard.as_str()
            });
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|scope| -> Result<()> {
                let handles: Vec<_> = (0..in_flight)
                    .map(|_| {
                        let readers = &readers;
                        let requests = &producer_requests;
                        let chunks = &producer_chunks;
                        let order = &order;
                        let next = &next;
                        let free = &producer_free;
                        let abort = &producer_abort;
                        let done = &done_tx;
                        scope.spawn(move || -> Result<()> {
                            let mut bounce = AlignedBytes::new(align_min(), align_min())?;
                            loop {
                                let claimed =
                                    next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                                let Some(&chunk_index) = order.get(claimed) else {
                                    return Ok(());
                                };
                                if abort.load(std::sync::atomic::Ordering::SeqCst) {
                                    return Ok(());
                                }
                                let slot = {
                                    let mut guard = free.0.lock().map_err(|_| {
                                        anyhow::anyhow!("resident-ring lock poisoned")
                                    })?;
                                    loop {
                                        if let Some(slot) = guard.pop() {
                                            break slot;
                                        }
                                        if abort.load(std::sync::atomic::Ordering::SeqCst) {
                                            return Ok(());
                                        }
                                        guard = free
                                            .1
                                            .wait_timeout(
                                                guard,
                                                std::time::Duration::from_millis(100),
                                            )
                                            .map_err(|_| {
                                                anyhow::anyhow!("resident-ring lock poisoned")
                                            })?
                                            .0;
                                    }
                                };
                                let chunk = chunks[chunk_index];
                                let request = &requests[chunk.request];
                                let window = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        base.0.add(slot * slot_bytes),
                                        chunk.dst_len,
                                    )
                                };
                                let result = EntryReader::read_bounced_range(
                                    readers,
                                    &request.name,
                                    &request.entry,
                                    (chunk.src_offset, chunk.src_len),
                                    request.cast,
                                    window,
                                    &mut bounce,
                                )
                                .and_then(|()| {
                                    resident_raw_finite(
                                        &request.name,
                                        &request.entry,
                                        request.cast,
                                        window,
                                    )
                                });
                                if let Err(error) = result {
                                    abort.store(true, std::sync::atomic::Ordering::SeqCst);
                                    let _ = done.send(Err(error));
                                    return Ok(());
                                }
                                if done.send(Ok((chunk_index, slot))).is_err() {
                                    abort.store(true, std::sync::atomic::Ordering::SeqCst);
                                    return Ok(());
                                }
                            }
                        })
                    })
                    .collect();
                for handle in handles {
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("resident-ring worker panicked"))??;
                }
                Ok(())
            })
        })?;
    let mut received = 0usize;
    let mut inflight: Vec<usize> = Vec::new();
    let error = loop {
        let mut still = Vec::new();
        let mut polled: Result<()> = Ok(());
        for &slot in &inflight {
            match events[slot].try_is_complete() {
                Ok(true) => {
                    free.0
                        .lock()
                        .map_err(|_| anyhow::anyhow!("resident-ring lock poisoned"))?
                        .push(slot);
                    free.1.notify_all();
                }
                Ok(false) => still.push(slot),
                Err(error) => {
                    polled = Err::<(), _>(error).context("resident-ring slot event query");
                    still.push(slot);
                }
            }
        }
        inflight = still;
        if let Err(error) = polled {
            break Err(error);
        }
        match done_rx.recv_timeout(std::time::Duration::from_millis(50)) {
            Ok(Ok((chunk_index, slot))) => {
                let chunk = chunks[chunk_index];
                let window = unsafe {
                    std::slice::from_raw_parts(consumer_base.add(slot * slot_bytes), chunk.dst_len)
                };
                let recorded: Result<()> = (|| {
                    unsafe {
                        crate::backend::gpu::copy::htod_async(chunk.dst_ptr, window, &d.upload)?;
                    }
                    events[slot].record(&d.upload)?;
                    Ok(())
                })();
                if let Err(error) = recorded {
                    break Err(error.context("resident-ring slot upload"));
                }
                inflight.push(slot);
                received += 1;
                if received == chunks.len() {
                    break Ok(());
                }
            }
            Ok(Err(error)) => break Err(error),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                break Err(anyhow::anyhow!("resident-ring producer ended early"));
            }
        }
    };
    abort.store(true, std::sync::atomic::Ordering::SeqCst);
    free.1.notify_all();
    let joined = producer
        .join()
        .map_err(|_| anyhow::anyhow!("resident-ring producer panicked"));
    d.upload.synchronize()?;
    drop(pin);
    joined??;
    error?;
    Ok(())
}

pub(in crate::backend::gpu::models) fn run_resident_ring(
    d: &Device,
    dir: &Path,
    requests: &[ResidentRingRequest],
    plan: &ResidentRingPlan,
) -> Result<()> {
    let chunks = build_resident_chunks(requests, plan.chunk_bytes)?;
    execute_resident_ring(d, dir, requests, &chunks, plan)
}

impl OwnedRead {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn entry(&self) -> &TensorEntry {
        &self.entry
    }

    pub(crate) fn cast(&self) -> FillCast {
        self.cast
    }

    /// One tensor into its `dest_len` window at `dest`.
    pub(crate) fn new(
        name: &str,
        entry: &TensorEntry,
        dest: *mut u8,
        dest_len: usize,
        cast: FillCast,
    ) -> Self {
        Self {
            name: name.to_owned(),
            entry: entry.clone(),
            dest,
            dest_len,
            cast,
        }
    }
}

// SAFETY: every destination window is disjoint; only the fill batch touches it before the join.
unsafe impl Send for OwnedRead {}

unsafe impl Sync for OwnedRead {}

/// Workers a fill batch runs across: twice the shard count, clamped to `[4, 8]`, bounded by the
/// tensor count.
pub(crate) fn fill_in_flight(shards: usize, tensors: usize) -> usize {
    (2 * shards).clamp(4, 8).min(tensors.max(1))
}

/// Runs one fill batch through a fresh reader on the calling thread, across the derived
/// fill worker count.
pub(super) fn run_fill_batch(dir: &Path, requests: &[OwnedRead]) -> Result<()> {
    let mut reader = EntryReader::new(dir);
    let mut batch: Vec<DirectRead<'_>> = requests
        .iter()
        .map(|request| DirectRead {
            name: &request.name,
            entry: &request.entry,
            dest: request.dest,
            dest_len: request.dest_len,
            cast: request.cast,
        })
        .collect();
    let shards = requests
        .iter()
        .map(|request| request.entry.shard.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let workers = fill_in_flight(shards, requests.len());
    reader.read_many_direct(&mut batch, workers)
}

/// A fill batch running on its own thread; a failed read surfaces at [`FillThread::join`] with
/// the reader's error text.
pub(super) struct FillThread {
    handle: Option<std::thread::JoinHandle<Result<()>>>,
}

impl FillThread {
    pub(super) fn spawn(dir: &Path, requests: Vec<OwnedRead>) -> Result<Self> {
        let dir = dir.to_path_buf();
        let handle = std::thread::Builder::new()
            .name("h3-fill".to_owned())
            .spawn(move || run_fill_batch(&dir, &requests))?;
        Ok(Self {
            handle: Some(handle),
        })
    }

    pub(super) fn join(&mut self) -> Result<()> {
        let handle = self.handle.take().context("fill thread joined twice")?;
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("h3-fill worker panicked"))?
    }
}

impl Drop for FillThread {
    /// An abandoned fill still completes its reads; its result surfaces only through `join`.
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle
                .join()
                .map_err(|_| anyhow::anyhow!("h3-fill worker panicked"));
        }
    }
}

/// Bounce buffers reserved by live background fills; the upper bound is one largest-tensor
/// buffer per worker.
pub(super) static LIVE_FILL_BOUNCE_BYTES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Current bounce bytes reserved by live background fills.
pub(in crate::backend::gpu::models) fn live_fill_bounce_bytes() -> usize {
    LIVE_FILL_BOUNCE_BYTES.load(std::sync::atomic::Ordering::SeqCst)
}

/// Bounce bytes a fill holds reserved in [`LIVE_FILL_BOUNCE_BYTES`] until its thread is joined
/// or dropped.
pub(super) struct FillBounce(usize);

impl FillBounce {
    /// Reserves `bytes`.
    pub(super) fn reserve(bytes: usize) -> Self {
        LIVE_FILL_BOUNCE_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::SeqCst);
        Self(bytes)
    }
}

impl Drop for FillBounce {
    fn drop(&mut self) {
        LIVE_FILL_BOUNCE_BYTES.fetch_sub(self.0, std::sync::atomic::Ordering::SeqCst);
    }
}

/// The shards a fill of `requests` reads, the readers it runs at once and the bounce bytes it
/// reserves: the readers times the largest destination.
pub(super) fn fill_bounce_bound(requests: &[OwnedRead]) -> Result<(usize, usize, usize)> {
    let shards = requests
        .iter()
        .map(|request| request.entry.shard.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let in_flight = fill_in_flight(shards, requests.len());
    let largest = requests
        .iter()
        .map(|request| request.dest_len)
        .max()
        .unwrap_or(0);
    let bounce = in_flight
        .checked_mul(largest)
        .context("fill bounce bound overflow")?;
    Ok((shards, in_flight, bounce))
}

/// Host staging bytes reserved per spawned disk supply worker: one slot and one largest-tensor
/// bounce buffer per worker. The base OS host reserve is deducted once at `H3Budget` construction.
pub(super) fn pinned_host_reserve(
    supply_workers: usize,
    slot_bytes: usize,
    largest: usize,
) -> Result<usize> {
    slot_bytes
        .checked_add(largest)
        .and_then(|per_worker| supply_workers.checked_mul(per_worker))
        .context("pinned host reserve overflow")
}

pub(super) enum FillSchedule {
    Background(PendingFill),
    Serial(Vec<OwnedRead>),
}

/// Derives whether a fill of `requests` runs beside live fills within `host_remaining`
/// (spendable host bytes above the base OS reserve), keeping `reserve` extra headroom, and
/// schedules it: a background fill holds its bounce bound reserved until it joins or drops.
/// Serial keeps the inline order; nothing is retried.
pub(super) fn schedule_fill(
    component: &str,
    dir: &Path,
    requests: Vec<OwnedRead>,
    host_remaining: usize,
    reserve: usize,
) -> Result<FillSchedule> {
    let (shards, in_flight, bound) = fill_bounce_bound(&requests)?;
    let bounce = FillBounce::reserve(bound);
    let live = LIVE_FILL_BOUNCE_BYTES.load(std::sync::atomic::Ordering::SeqCst) - bounce.0;
    let background = !requests.is_empty()
        && host_remaining
            .checked_sub(live)
            .and_then(|bytes| bytes.checked_sub(bounce.0))
            .is_some_and(|bytes| bytes >= reserve);
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_fill_schedule": {
                "component": component, "decision": if background { "background" } else { "serial" },
                "requests": requests.len(), "shards": shards, "in_flight": in_flight,
                "bounce_bound_bytes": bounce.0, "live_fill_bounce_bytes": live,
                "host_remaining_bytes": host_remaining, "host_reserve_bytes": reserve}})
        );
    }
    if !background {
        return Ok(FillSchedule::Serial(requests));
    }
    Ok(FillSchedule::Background(PendingFill::spawn(
        dir, requests, bounce,
    )?))
}

/// One post-join finite check: `bytes` at arena offset `at` of `layer`.
impl FillCheck {
    /// The finite check for a filled window: unquantized `dtype` values, `bytes` at `at`.
    pub(crate) fn finite(
        layer: usize,
        tensor: &str,
        dtype: Dtype,
        at: usize,
        bytes: usize,
    ) -> Self {
        Self {
            layer,
            tensor: tensor.to_owned(),
            dtype,
            quant: None,
            at,
            bytes,
        }
    }
}

pub(crate) struct FillCheck {
    pub(crate) layer: usize,
    pub(super) tensor: String,
    pub(super) dtype: Dtype,
    pub(super) quant: Option<GgmlType>,
    pub(super) at: usize,
    pub(super) bytes: usize,
}

/// Validates filled host-tier windows: unquantized BF16 and F32 tensors are finite.
fn check_filled_tier(
    dense: &mut crate::backend::gpu::weights::DenseStreaming,
    checks: &[FillCheck],
) -> Result<()> {
    for check in checks {
        if matches!(check.quant, Some(GgmlType::F16 | GgmlType::Q4_0)) {
            continue;
        }
        ensure!(
            matches!(check.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32),
            "{}: {:?} is not a finite-checkable dtype",
            check.tensor,
            check.dtype
        );
        let host = dense
            .host_layer(check.layer)?
            .with_context(|| format!("{}: host tier vanished", check.tensor))?;
        let filled = &host[check.at..check.at + check.bytes];
        let finite = match check.dtype {
            Dtype::F32 => <f32 as Element>::finite(filled),
            Dtype::F16 | Dtype::BF16 => runtime_half_finite(filled, check.dtype),
            _ => false,
        };
        ensure!(finite, "{}: nonfinite value", check.tensor);
    }
    Ok(())
}

/// A background fill plus the validation that runs once it joins. A failed read or check
/// stores its error text and replays it on every later [`PendingFill::finish`].
pub(crate) struct PendingFill {
    pub(super) thread: Option<FillThread>,
    bounce: Option<FillBounce>,
    checks: Vec<FillCheck>,
    failure: Option<String>,
}

impl PendingFill {
    /// A background fill of `requests` holding the bounce reservation `bounce` until it joins
    /// or drops. A spawn that fails releases the reservation.
    pub(super) fn spawn(dir: &Path, requests: Vec<OwnedRead>, bounce: FillBounce) -> Result<Self> {
        Ok(Self {
            thread: Some(FillThread::spawn(dir, requests)?),
            bounce: Some(bounce),
            checks: Vec::new(),
            failure: None,
        })
    }

    /// Joins the fill thread and releases its bounce reservation; a failed read stores the
    /// reader's error text and replays it on every later call.
    pub(super) fn join_fill(&mut self) -> Result<()> {
        if let Some(text) = &self.failure {
            bail!("{text}");
        }
        if let Some(thread) = self.thread.as_mut() {
            let joined = thread.join();
            self.bounce = None;
            self.thread = None;
            if let Err(error) = joined {
                let text = format!("{error:#}");
                self.failure = Some(text.clone());
                bail!("{text}");
            }
        }
        Ok(())
    }

    /// Joins the fill and validates the filled windows; a failed read or check propagates
    /// the reader's error text and stays failed.
    fn finish(&mut self, dense: &mut crate::backend::gpu::weights::DenseStreaming) -> Result<()> {
        self.join_fill()?;
        if let Err(error) = check_filled_tier(dense, &self.checks) {
            self.failure = Some(format!("{error:#}"));
            return Err(error);
        }
        self.checks.clear();
        Ok(())
    }
}

/// Device slots the placement uses: the largest slot index plus one.
pub(super) fn used_dense_slots(plan: &crate::generate::prefill::DensePlacement) -> usize {
    plan.slots
        .iter()
        .flatten()
        .copied()
        .max()
        .map_or(0, |index| index + 1)
}

/// The dense streaming tier and its background fill. `Drop` joins a pending fill before the
/// field drops free the pinned arena the fill writes into; `ready` hands out the tier only
/// after a pending fill joined and validated.
pub(crate) struct DenseTier {
    pub(super) fill: Option<PendingFill>,
    pub(super) dense: crate::backend::gpu::weights::DenseStreaming,
}

impl DenseTier {
    /// Fills `dense`'s host tier: in the background when the derived host budget holds,
    /// otherwise inline. Inline fills validate before returning; background fills defer
    /// their checks to the join before the tier's first consumer.
    pub(crate) fn schedule(
        component: &'static str,
        mut dense: crate::backend::gpu::weights::DenseStreaming,
        dir: &Path,
        requests: Vec<OwnedRead>,
        checks: Vec<FillCheck>,
        (slot_count, slot_bytes, _largest): (usize, usize, usize),
        budget: &H3Budget,
    ) -> Result<Self> {
        let workers = dense.supply_workers();
        if workers > 0 && crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_dense_supply": {
                    "component": component, "workers": workers, "slots": slot_count, "slot_bytes": slot_bytes}})
            );
        }
        // Base OS host reserve, pinned host tiers, and supply staging are already charged on `budget`.
        let fill = match schedule_fill(component, dir, requests, budget.host_remaining, 0)? {
            FillSchedule::Background(mut fill) => {
                fill.checks = checks;
                Some(fill)
            }
            FillSchedule::Serial(requests) => {
                run_fill_batch(dir, &requests)?;
                check_filled_tier(&mut dense, &checks)?;
                None
            }
        };
        Ok(Self { fill, dense })
    }

    /// The streaming tier, joining and validating a pending fill first. A failed fill
    /// replays its error on every call.
    pub(super) fn ready(&mut self) -> Result<&mut crate::backend::gpu::weights::DenseStreaming> {
        if self.fill.is_some() {
            let mut pending = self.fill.take().expect("fill presence checked");
            if let Err(error) = pending.finish(&mut self.dense) {
                self.fill = Some(pending);
                return Err(error);
            }
        }
        Ok(&mut self.dense)
    }
}

impl Drop for DenseTier {
    fn drop(&mut self) {
        // Joins a running fill before `dense` drops and frees the arena it writes into.
        self.fill.take();
    }
}

impl EntryReader {
    pub(super) fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_owned(),
            readers: BTreeMap::new(),
            staging: None,
        }
    }

    /// Copies a finite BF16 or F32 tensor into a buffer of its element type; the pageable source is consumed when the
    /// copy call returns.
    pub(super) fn upload<T: Element>(
        &mut self,
        stream: &Arc<CudaStream>,
        name: &str,
        entry: &TensorEntry,
        destination: &mut CudaViewMut<'_, T>,
        fp16_weights: bool,
    ) -> Result<()> {
        ensure!(
            entry.dtype == T::DTYPE && entry.bytes == std::mem::size_of::<T>() * destination.len(),
            "{name}: {:?} {} B does not fill a {}-element {:?} buffer",
            entry.dtype,
            entry.bytes,
            destination.len(),
            T::DTYPE
        );
        let convert = fp16_weights && entry.dtype == Dtype::BF16;
        let bytes = self.read(name, entry)?;
        ensure!(T::finite(bytes), "{name}: nonfinite value");
        let mut converted = Vec::new();
        let payload = if convert {
            converted.extend_from_slice(bytes);
            crate::format::tensors::bf16_weight_to_fp16(name, &mut converted, true)?;
            converted.as_slice()
        } else {
            bytes
        };
        let (pointer, _record) = destination.device_ptr_mut(stream);
        unsafe {
            crate::backend::gpu::copy::htod_async(pointer, payload, stream)?;
        }
        Ok(())
    }

    /// The tensor's source bytes in a device buffer, for a quantized GGUF entry.
    pub(super) fn read_device(
        &mut self,
        stream: &Arc<CudaStream>,
        name: &str,
        entry: &TensorEntry,
        fp16: bool,
    ) -> Result<CudaSlice<u8>> {
        let bytes = self.read(name, entry)?;
        quant_source_finite(name, entry, bytes, fp16)?;
        // SAFETY: the full allocation receives the validated source bytes on this stream.
        let mut buffer = unsafe { stream.alloc::<u8>(bytes.len())? };
        {
            let (pointer, _record) = buffer.device_ptr_mut(stream);
            unsafe {
                crate::backend::gpu::copy::htod_async(pointer, bytes, stream)?;
            }
        }
        Ok(buffer)
    }

    /// Copies a finite BF16 or F32 tensor into host memory of exactly its size.
    pub(super) fn read_into(
        &mut self,
        name: &str,
        entry: &TensorEntry,
        destination: &mut [u8],
        fp16_weights: bool,
    ) -> Result<()> {
        ensure!(
            matches!(entry.dtype, Dtype::BF16 | Dtype::F32) && entry.bytes == destination.len(),
            "{name}: {:?} {} B does not fill {} B",
            entry.dtype,
            entry.bytes,
            destination.len()
        );
        let bytes = self.read(name, entry)?;
        let finite = if entry.dtype == Dtype::F32 {
            <f32 as Element>::finite(bytes)
        } else {
            <bf16 as Element>::finite(bytes)
        };
        ensure!(finite, "{name}: nonfinite value");
        destination.copy_from_slice(bytes);
        if fp16_weights && entry.dtype == Dtype::BF16 {
            crate::format::tensors::bf16_weight_to_fp16(name, destination, true)?;
        }
        Ok(())
    }

    /// The tensor's bytes, read with O_DIRECT into the reusable aligned staging buffer.
    pub(super) fn read(&mut self, name: &str, entry: &TensorEntry) -> Result<&[u8]> {
        self.read_range(name, entry, 0, entry.bytes)
    }

    /// Fills the pinned windows with one aligned direct read each. Readers are opened
    /// first on this thread; workers then claim single tensors round-robin across the
    /// shard queues, so every destination is written by exactly one worker.
    /// Opens one O_DIRECT reader per shard named by `shards`, reusing open ones.
    pub(super) fn open_shards<'i>(
        &mut self,
        shards: impl Iterator<Item = &'i str>,
    ) -> Result<&BTreeMap<String, SpanReader>> {
        for shard in shards {
            if !self.readers.contains_key(shard) {
                let reader = SpanReader::open(&self.dir.join(shard), true)?;
                self.readers.insert(shard.to_owned(), reader);
            }
        }
        Ok(&self.readers)
    }

    pub(super) fn read_many_direct(
        &mut self,
        requests: &mut [DirectRead<'_>],
        workers: usize,
    ) -> Result<()> {
        let mut spans: Vec<(*mut u8, usize)> = requests
            .iter()
            .map(|request| (request.dest, request.dest_len))
            .collect();
        spans.sort_unstable();
        for window in spans.windows(2) {
            ensure!(
                window[0].0.wrapping_add(window[0].1) <= window[1].0,
                "direct batch destination windows overlap"
            );
        }
        let readers =
            self.open_shards(requests.iter().map(|request| request.entry.shard.as_str()))?;
        let order = claim_order(requests, |request| request.entry.shard.as_str());
        ensure!(workers > 0, "direct batch worker count is zero");
        let in_flight = workers.min(order.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let batch = DirectBatch(requests.as_mut_ptr().cast::<u8>());
        let batch = &batch;
        std::thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = (0..in_flight)
                .map(|_| {
                    scope.spawn(|| -> Result<()> {
                        let mut bounce = AlignedBytes::new(align_min(), align_min())?;
                        loop {
                            let claimed = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            let Some(&index) = order.get(claimed) else {
                                return Ok(());
                            };
                            // SAFETY: each index is claimed by exactly one worker;
                            // the window is within the arena.
                            let request = unsafe { &mut *(batch.0 as *mut DirectRead).add(index) };
                            let destination = unsafe {
                                std::slice::from_raw_parts_mut(request.dest, request.dest_len)
                            };
                            Self::read_bounced(
                                readers,
                                request.name,
                                request.entry,
                                request.cast,
                                destination,
                                &mut bounce,
                            )?;
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("direct batch worker panicked"))??;
            }
            Ok(())
        })
    }

    /// One tensor through an aligned worker bounce into its packed destination.
    pub(in crate::backend::gpu::models) fn read_bounced(
        readers: &BTreeMap<String, SpanReader>,
        name: &str,
        entry: &TensorEntry,
        cast: FillCast,
        destination: &mut [u8],
        bounce: &mut AlignedBytes,
    ) -> Result<()> {
        Self::read_bounced_range(
            readers,
            name,
            entry,
            (0, entry.bytes),
            cast,
            destination,
            bounce,
        )
    }

    /// Byte range `(src_offset, src_len)` of `entry` through an aligned worker bounce.
    pub(in crate::backend::gpu::models) fn read_bounced_range(
        readers: &BTreeMap<String, SpanReader>,
        name: &str,
        entry: &TensorEntry,
        (src_offset, src_len): (usize, usize),
        cast: FillCast,
        destination: &mut [u8],
        bounce: &mut AlignedBytes,
    ) -> Result<()> {
        let start = entry.file_offset(name, src_offset, src_len)?;
        let reader = readers
            .get(&entry.shard)
            .with_context(|| format!("{name}: shard {} not open", entry.shard))?;
        let filled = match cast {
            FillCast::Raw => {
                if entry.quant.is_none() {
                    match entry.dtype {
                        Dtype::F32 => ensure!(
                            src_offset.is_multiple_of(4) && src_len.is_multiple_of(4),
                            "{name}: unaligned F32 range {src_offset}+{src_len}"
                        ),
                        Dtype::BF16 | Dtype::F16 => ensure!(
                            src_offset.is_multiple_of(2) && src_len.is_multiple_of(2),
                            "{name}: unaligned half range {src_offset}+{src_len}"
                        ),
                        _ => {}
                    }
                }
                src_len
            }
            FillCast::Bf16ToFp16 => {
                ensure!(
                    entry.dtype == Dtype::BF16
                        && matches!(entry.quant, None | Some(GgmlType::Bf16))
                        && src_offset.is_multiple_of(2)
                        && src_len.is_multiple_of(2),
                    "{name}: BF16 to FP16 fill source"
                );
                src_len
            }
            FillCast::F32ToBf16 | FillCast::F32ToFp16 => {
                let kind = if cast == FillCast::F32ToFp16 {
                    "FP16"
                } else {
                    "BF16"
                };
                ensure!(
                    entry.dtype == Dtype::F32
                        && entry.quant.is_none()
                        && src_offset.is_multiple_of(4)
                        && src_len.is_multiple_of(4),
                    "{name}: F32 to {kind} fill source"
                );
                src_len / 2
            }
        };
        ensure!(
            destination.len() >= filled,
            "{name}: dense slot holds {} of {}",
            destination.len(),
            filled
        );
        let source = reader.read_window(start, src_len, bounce)?;
        match cast {
            FillCast::Raw => destination[..src_len].copy_from_slice(source),
            FillCast::Bf16ToFp16 => {
                let output = &mut destination[..src_len];
                output.copy_from_slice(source);
                crate::format::tensors::bf16_weight_to_fp16(name, output, true)?;
            }
            FillCast::F32ToBf16 | FillCast::F32ToFp16 => {
                crate::format::tensors::narrow_f32_weight_bytes(
                    name,
                    source,
                    &mut destination[..filled],
                    cast == FillCast::F32ToFp16,
                )?;
            }
        }
        Ok(())
    }

    /// Bytes `start..start + bytes` of the tensor, read with O_DIRECT into the reusable aligned staging buffer.
    pub(super) fn read_range(
        &mut self,
        name: &str,
        entry: &TensorEntry,
        start: usize,
        bytes: usize,
    ) -> Result<&[u8]> {
        let offset = entry.file_offset(name, start, bytes)?;
        if !self.readers.contains_key(&entry.shard) {
            let reader = SpanReader::open(&self.dir.join(&entry.shard), true)?;
            self.readers.insert(entry.shard.clone(), reader);
        }
        let reader = &self.readers[&entry.shard];
        let span = reader
            .plan(&[(offset, bytes as u64)], READ_CHUNK_BYTES)?
            .pop()
            .with_context(|| format!("{name}: no read span"))?;
        let alignment = reader.alignment as usize;
        let needed = usize::try_from(span.end - span.begin)?.next_multiple_of(alignment);
        if self.staging.as_ref().is_none_or(|s| s.len() < needed) {
            self.staging = Some(AlignedBytes::new(needed, alignment)?);
        }
        let staging = self.staging.as_mut().context("staging buffer")?;
        let begin = usize::try_from(offset - span.begin)?;
        Ok(&reader.read_span(&span, READ_CHUNK_BYTES, staging)?[begin..begin + bytes])
    }
}
