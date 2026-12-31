use super::DequantCopy;
use super::QuantKernels;
use super::dequantizes;
use super::device_slot_bytes;
use super::quant_source_finite;
#[cfg(any(feature = "cuda", feature = "rocm", test))]
use super::stage_dense_bf16;
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
use super::{Loader, UPLOAD_CHUNK_BYTES, published_chunk_finite};
use crate::backend::gpu::CudaContext;
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::PinnedHostSlice;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::ops::common::{Fp16Fault, fp16_fault, run_fp16_fault};
use crate::format::checkpoint::TensorEntry;
use crate::format::checkpoint::TensorManifest;
use crate::format::gguf::GgmlType;
use anyhow::{Context, Result, bail, ensure};
use safetensors::Dtype;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

/// Rewrites stored BF16 entries to the disk tier’s physical FP16 format.
fn rewrite_fp16_weights(layer: &DenseLayer, bytes: &mut [u8], report: bool) -> Result<()> {
    for entry in layer.entries.iter().filter(|entry| entry.stores_bf16()) {
        let end = entry
            .source_offset
            .checked_add(entry.entry.bytes)
            .context("FP16 weight span")?;
        ensure!(end <= bytes.len(), "{}: FP16 weight span", entry.name);
        crate::format::tensors::bf16_weight_to_fp16(
            &entry.name,
            &mut bytes[entry.source_offset..end],
            report,
        )?;
    }
    Ok(())
}

/// Supply slot byte size: includes `plan_slot_bytes` tail padding when read in place.
fn in_place_supply_slot_bytes(max_source: usize, plan_slot_bytes: usize, in_place: bool) -> usize {
    if in_place {
        max_source.max(plan_slot_bytes)
    } else {
        max_source
    }
}

#[cfg(test)]
#[test]
fn in_place_supply_slot_includes_plan_slot_bytes_tail_padding() {
    // Non-multiple-of-8 low rank (e.g. rank=13, k=64): pitch=16, overread tail = (16-13)*64*2 = 384 B.
    let source_bytes = 13 * 64 * 2;
    let pitch = crate::models::minimax_h3::stored_low_rank_pitch(13);
    assert_eq!(pitch, 16);
    let view_end = pitch * 64 * 2;
    assert!(view_end > source_bytes);
    let plan_slot_bytes = view_end;
    let allocated = in_place_supply_slot_bytes(source_bytes, plan_slot_bytes, true);
    assert!(allocated >= view_end);
    assert_eq!(
        in_place_supply_slot_bytes(source_bytes, plan_slot_bytes, false),
        source_bytes
    );
}

/// Finiteness of a streamed layer's quantized source, over every entry's stored bytes.
fn check_layer_source(layer: &DenseLayer, source: &[u8], fp16: bool) -> Result<()> {
    for entry in &layer.entries {
        let end = entry
            .source_offset
            .checked_add(entry.entry.bytes)
            .context("GGUF source offset overflow")?;
        let bytes = source
            .get(entry.source_offset..end)
            .with_context(|| format!("{}: source exceeds streamed layer", entry.name))?;
        quant_source_finite(&entry.name, &entry.entry, bytes, fp16)?;
        if (entry.entry.quant == Some(GgmlType::Bf16)
            || (entry.entry.quant.is_none() && entry.entry.dtype == safetensors::Dtype::BF16))
            && !fp16
        {
            ensure!(
                bytes.len().is_multiple_of(2)
                    && crate::format::tensors::runtime_half_finite(bytes, Dtype::BF16),
                "{}: nonfinite BF16 source",
                entry.name
            );
        }
        if entry.entry.quant.is_none() && entry.entry.dtype == safetensors::Dtype::F32 {
            ensure!(
                bytes.len().is_multiple_of(4)
                    && bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|v| f32::from_le_bytes(*v).is_finite()),
                "{}: nonfinite F32 source",
                entry.name
            );
        }
    }
    Ok(())
}

struct DenseEntry {
    name: String,
    device_offset: usize,
    source_offset: usize,
    entry: TensorEntry,
    narrow_f32: bool,
}

impl DenseEntry {
    fn stores_bf16(&self) -> bool {
        !self.narrow_f32
            && self.entry.dtype == Dtype::BF16
            && matches!(self.entry.quant, None | Some(GgmlType::Bf16))
    }
}

pub(super) enum DenseHost {
    Pinned(PinnedHostSlice<u8>),
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    Registered(Option<memmap2::MmapMut>, Arc<CudaContext>),
    /// A mapping a fill writes before [`DenseStreaming::register_pending`] registers it.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    Mapped(Option<memmap2::MmapMut>),
}

impl DenseHost {
    fn as_slice(&self) -> Result<&[u8]> {
        match self {
            Self::Pinned(bytes) => bytes.as_slice().context("access pinned host layer"),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Registered(bytes, _) => bytes.as_deref().context("missing registered layer"),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Mapped(..) => bail!("dense host layer is not registered"),
        }
    }

    fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        match self {
            Self::Pinned(bytes) => bytes
                .as_mut_slice()
                .context("access mutable pinned host layer"),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Registered(bytes, _) => bytes.as_deref_mut().context("missing registered layer"),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Mapped(bytes) => bytes.as_deref_mut().context("missing registered layer"),
        }
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn touch_plan(
        d: &Device,
        unified: bool,
        total: usize,
        smallest: usize,
    ) -> Result<Option<(usize, usize)>> {
        let large = total >= 1 << 30 && smallest >= 64 << 20;
        #[cfg(test)]
        let large = large || super::DENSE_REGISTRATION.get().is_some();
        if !large || unified || !crate::backend::gpu::calibrate::host_registration_supported(d)? {
            return Ok(None);
        }
        let workers = std::thread::available_parallelism()?.get().min(8);
        // SAFETY: sysconf takes no pointer arguments.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        ensure!(page > 0, "invalid dense host page size {page}");
        d.ctx.bind_to_thread()?;
        Ok((workers > 1).then_some((page as usize, workers)))
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn register(
        context: &Arc<CudaContext>,
        bytes: usize,
        page: usize,
        workers: usize,
    ) -> Result<Self> {
        let mut map = memmap2::MmapMut::map_anon(bytes)?;
        let stripe = (bytes / page).div_ceil(workers) * page;
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(workers);
            for chunk in map.chunks_mut(stripe) {
                handles.push(std::thread::Builder::new().spawn_scoped(scope, move || {
                    for byte in chunk.iter_mut().step_by(page) {
                        // SAFETY: this worker owns the stripe through the join.
                        unsafe { std::ptr::write_volatile(byte, 0) };
                    }
                })?);
            }
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("dense host page worker panicked"))?;
            }
            Ok(())
        })?;
        Self::register_touched(context, map)
    }

    /// Registers pages a touch or a fill already wrote.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn register_touched(context: &Arc<CudaContext>, mut map: memmap2::MmapMut) -> Result<Self> {
        let bytes = map.len();
        #[cfg(test)]
        let bytes = if super::DENSE_REGISTRATION
            .get()
            .is_some_and(|(limit, registered, _)| limit == registered)
        {
            0
        } else {
            bytes
        };
        // SAFETY: the mapping stays live through the unregister in Drop.
        unsafe {
            cudarc::driver::sys::cuMemHostRegister_v2(map.as_mut_ptr().cast(), bytes, 0)
                .result()
                .context("register dense host layer")?;
        }
        #[cfg(test)]
        if let Some((limit, registered, released)) = super::DENSE_REGISTRATION.get() {
            super::DENSE_REGISTRATION.set(Some((limit, registered + 1, released)));
        }
        Ok(Self::Registered(Some(map), context.clone()))
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
impl Drop for DenseHost {
    fn drop(&mut self) {
        if let Self::Registered(bytes, context) = self
            && let Some(map) = bytes
        {
            let completion = context.bind_to_thread().and_then(|()| {
                // SAFETY: the tier drained its stream or construction ended before the first upload.
                unsafe { cudarc::driver::sys::cuMemHostUnregister(map.as_mut_ptr().cast()) }
                    .result()
            });
            if completion.is_err() {
                std::mem::forget(bytes.take());
            }
            #[cfg(test)]
            if completion.is_ok()
                && let Some((limit, registered, released)) = super::DENSE_REGISTRATION.get()
            {
                super::DENSE_REGISTRATION.set(Some((limit, registered, released + 1)));
            }
            context.record_err(completion);
        }
    }
}

pub(super) struct DenseLayer {
    rewrite_fp16: bool,
    pub(super) slot: Option<usize>,
    next: Option<usize>,
    next_disk: Option<usize>,
    bytes: usize,
    source_bytes: usize,
    needs_staging: bool,
    entries: Vec<DenseEntry>,
    pub(super) host: Option<DenseHost>,
    checked: bool,
}

pub(super) struct DenseSlot {
    pub(super) device: CudaSlice<u8>,
    ready: crate::backend::gpu::CudaEvent,
    retired: crate::backend::gpu::CudaEvent,
    retired_valid: bool,
    loaded: Option<usize>,
}

/// One layer range the disk supply reads into its pinned slot.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) struct SupplyRange {
    pub(super) source_offset: usize,
    pub(super) shard: Arc<str>,
    pub(super) offset: u64,
    pub(super) len: u64,
}

/// Per-layer state of the disk supply: queued by the consumer's pump, claimed into a
/// slot by a worker, published for the consumer's demand, retired after its upload.
#[derive(Clone, Debug)]
pub(super) enum SupplyLayer {
    Waiting,
    Queued,
    Reading,
    Ready(usize),
    Consumed,
    Failed,
    /// The pump passed the layer while its device slot held its bytes. The upload of another
    /// streamed layer into that slot queues the read it reserves.
    Reserved,
}

pub(super) struct SupplyState {
    pub(super) layer: Vec<SupplyLayer>,
    /// Completed reads per layer.
    pub(super) reads: Vec<u64>,
    /// Visits of the stage, when the stage declares its count: one read of a layer for each of
    /// its visits that finds it unloaded. A stage with no count reads ahead across its visits.
    pub(super) visits: Option<usize>,
    /// Visits of each layer that found it loaded in its device slot and took no read.
    pub(super) held: Vec<usize>,
    /// A read of each layer was demanded since the layer's last visit began.
    pub(super) demanded: Vec<bool>,
    pub(super) pending: std::collections::VecDeque<usize>,
    pub(super) free: Vec<bool>,
    /// Single-visit FIFO rotation, or a fixed slot per worker.
    pub(super) next_slot: Option<usize>,
    pub(super) outstanding: usize,
    /// Reads reserved for passed layers.
    pub(super) reserved: usize,
    pub(super) failure: Option<String>,
    pub(super) published: u64,
    pub(super) retired: u64,
}

impl SupplyState {
    /// Admits `layer` unless it is already in flight, or is `held` in its device slot and no
    /// other streamed layer maps to that slot, or its reads and held visits reach the stage's
    /// visit count; `false` when capacity holds. A layer the consumer will demand next stays at
    /// or ahead of the pump cursor. A held layer that another streamed layer displaces reserves
    /// one read of the capacity.
    pub(super) fn admit(
        &mut self,
        layer: usize,
        capacity: usize,
        held: bool,
        displaced: bool,
    ) -> bool {
        if !matches!(
            self.layer[layer],
            SupplyLayer::Waiting | SupplyLayer::Consumed
        ) {
            return true;
        }
        if held && !displaced {
            return true;
        }
        if self.read_settled(layer) {
            return true;
        }
        if self.outstanding + self.reserved >= capacity {
            return false;
        }
        if held {
            self.layer[layer] = SupplyLayer::Reserved;
            self.reserved += 1;
        } else {
            self.layer[layer] = SupplyLayer::Queued;
            self.pending.push_back(layer);
            self.outstanding += 1;
        }
        true
    }

    /// The layer's reads and held visits reach the stage's visit count. A stage with no count
    /// settles no layer.
    pub(super) fn read_settled(&self, layer: usize) -> bool {
        self.visits
            .is_some_and(|visits| self.reads[layer] + self.held[layer] as u64 >= visits as u64)
    }

    /// One visit of `layer`, reported before it is demanded or found: a visit that finds the
    /// layer loaded and took no read since the layer's last visit holds it.
    pub(super) fn visit(&mut self, layer: usize, loaded: bool) {
        if loaded && !self.demanded[layer] {
            self.held[layer] += 1;
        }
        self.demanded[layer] = false;
    }

    fn queue(&mut self, layer: usize) {
        self.layer[layer] = SupplyLayer::Queued;
        self.pending.push_front(layer);
        self.outstanding += 1;
    }

    /// Queues the reserved read of `layer` ahead of the queued reads. `false` when the layer
    /// holds no reservation or its reads and held visits reach the count.
    pub(super) fn displace(&mut self, layer: usize) -> bool {
        if !matches!(self.layer[layer], SupplyLayer::Reserved) {
            return false;
        }
        self.reserved -= 1;
        if self.read_settled(layer) {
            self.layer[layer] = SupplyLayer::Consumed;
            return false;
        }
        self.queue(layer);
        true
    }

    /// The layer's published slot, `None` while its read is queued, in flight or failed.
    /// A layer with no read queued or in flight errors naming its next visit.
    pub(super) fn ready(&self, layer: usize) -> Result<Option<usize>> {
        match self.layer[layer] {
            SupplyLayer::Ready(slot) => Ok(Some(slot)),
            SupplyLayer::Queued | SupplyLayer::Reading | SupplyLayer::Failed => Ok(None),
            SupplyLayer::Waiting | SupplyLayer::Consumed | SupplyLayer::Reserved => bail!(
                "dense supply layer {layer} is demanded on visit {} with no read queued or in flight",
                self.reads[layer] + 1
            ),
        }
    }

    /// Ends the layer's entry after its upload; the published slot frees. A layer that holds no
    /// published read errors.
    pub(super) fn release(&mut self, layer: usize) -> Result<()> {
        let SupplyLayer::Ready(slot) = self.layer[layer] else {
            bail!("dense supply layer {layer} retired without a published read");
        };
        self.free[slot] = true;
        self.layer[layer] = SupplyLayer::Consumed;
        self.outstanding -= 1;
        Ok(())
    }
}

/// State shared between the dense consumer and the supply workers.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) struct SupplyShared {
    ranges: Vec<Vec<SupplyRange>>,
    source_bytes: Vec<usize>,
    slot_base: Vec<*mut u8>,
    readers: BTreeMap<String, crate::experts::disk::SpanReader>,
    events: Vec<crate::backend::gpu::CudaEvent>,
    context: Arc<CudaContext>,
    pub(super) state: std::sync::Mutex<SupplyState>,
    changed: std::sync::Condvar,
    abort: std::sync::atomic::AtomicBool,
}

// SAFETY: a slot's base is written only by its owning worker between the free claim and
// the ready publish, and read only by the consumer between demand and retire.
unsafe impl Send for SupplyShared {}

unsafe impl Sync for SupplyShared {}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl SupplyShared {
    /// Stores the abort flag under the state mutex, then wakes every waiter: a worker that has
    /// tested the flag and not yet waited holds that mutex, so it cannot miss the wakeup.
    fn stop(&self) {
        let state = self.state.lock().expect("dense supply lock");
        self.abort.store(true, std::sync::atomic::Ordering::SeqCst);
        drop(state);
        self.changed.notify_all();
    }
}

/// Concurrent disk supply of a dense streaming tier: `workers` threads read whole disk
/// layers through the aligned direct reader into per-layer pinned slots; the consumer
/// uploads from a slot and retires it by event, and a worker reuses a slot only after its
/// event completed. A failed read replays on every demand; `Drop` joins the workers and
/// synchronizes the context before the slots free.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) struct LayerSupply {
    pub(super) shared: Arc<SupplyShared>,
    pub(super) handles: Vec<std::thread::JoinHandle<()>>,
    /// Registered slot buffers; the destructor unregisters them after the workers joined and
    /// the context synchronized.
    registrations: SupplySlots,
}

/// Slot buffers of a dense supply. On discrete devices `Drop` unregisters every address before its
/// buffer frees: along a failed `LayerSupply::spawn` and at the supply's end. On a unified pool
/// slots are 2 MiB-aligned `MADV_HUGEPAGE` pageable buffers with no CUDA registration.
#[cfg(any(feature = "cuda", feature = "rocm"))]
struct SupplySlots {
    context: Arc<CudaContext>,
    registered: bool,
    buffers: Vec<(usize, crate::experts::disk::AlignedBytes)>,
    mapped: Vec<DenseHost>,
    #[cfg(all(test, feature = "cuda"))]
    slot_bytes: usize,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl SupplySlots {
    /// Unregisters every buffer; a call after the first finds none.
    fn unregister(&mut self) {
        self.mapped.clear();
        if self.buffers.is_empty() {
            return;
        }
        if !self.registered {
            self.buffers.clear();
            return;
        }
        let context = &self.context;
        context.record_err(context.bind_to_thread());
        for (address, _) in self.buffers.drain(..) {
            // SAFETY: `LayerSupply::spawn` registered each address once; it is unregistered
            // here once, before its buffer frees.
            #[cfg(feature = "cuda")]
            context.record_err(
                unsafe {
                    cudarc::driver::sys::cuMemHostUnregister(address as *mut std::ffi::c_void)
                }
                .result(),
            );
            #[cfg(feature = "rocm")]
            context.record_err(unsafe { context.unregister_host(address as u64) });
            #[cfg(test)]
            SUPPLY_UNREGISTERS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl Drop for SupplySlots {
    fn drop(&mut self) {
        self.unregister();
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl LayerSupply {
    pub(super) fn spawn(
        (workers, upload_slot): (usize, bool),
        visits: Option<usize>,
        ranges: Vec<Vec<SupplyRange>>,
        source_bytes: Vec<usize>,
        slot_bytes: usize,
        dir: &Path,
        (d, unified_pool, register): (&Device, bool, bool),
    ) -> Result<Self> {
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        let _ = unified_pool;
        ensure!(workers > 0, "dense supply worker count is zero");
        ensure!(visits != Some(0), "dense supply visit count is zero");
        ensure!(
            ranges.len() == source_bytes.len(),
            "dense supply ranges and sizes differ"
        );
        let disk_layers = ranges.iter().filter(|ranges| !ranges.is_empty()).count();
        ensure!(disk_layers > 0, "dense supply holds no disk layers");
        let workers = workers.min(disk_layers);
        let slot_count = workers + usize::from(upload_slot);
        ensure!(slot_bytes > 0, "dense supply slot bytes is zero");
        let mut readers = BTreeMap::new();
        for shard in ranges
            .iter()
            .flatten()
            .map(|range| range.shard.as_ref())
            .collect::<BTreeSet<_>>()
        {
            readers.insert(
                shard.to_string(),
                crate::experts::disk::SpanReader::open(&dir.join(shard), true)?,
            );
        }
        let alignment = readers
            .values()
            .map(|reader| reader.alignment as usize)
            .max()
            .unwrap_or(4096);
        let context = &d.ctx;
        context.bind_to_thread()?;
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let touch = if register {
            let total = slot_count
                .checked_mul(slot_bytes)
                .context("dense supply slot bytes overflow")?;
            DenseHost::touch_plan(d, unified_pool, total, slot_bytes)?.filter(|&(page, _)| {
                page.is_multiple_of(alignment) && slot_bytes.is_multiple_of(page)
            })
        } else {
            None
        };
        let mut slots = SupplySlots {
            mapped: Vec::new(),
            #[cfg(all(test, feature = "cuda"))]
            slot_bytes,
            context: context.clone(),
            registered: register,
            buffers: Vec::with_capacity(slot_count),
        };
        let mut slot_base = Vec::with_capacity(slot_count);
        let mut events = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            if let Some((page, workers)) = touch {
                let mut owner = DenseHost::register(context, slot_bytes, page, workers)
                    .with_context(|| {
                        format!("dense supply slot {} ({slot_bytes} bytes)", slot_base.len())
                    })?;
                #[cfg(test)]
                if super::DENSE_REGISTRATION.get().is_some() {
                    ensure!(
                        owner.as_slice()?.iter().all(|&b| b == 0),
                        "mapped supply slot is not zeroed"
                    );
                }
                slot_base.push(owner.as_mut_slice()?.as_mut_ptr());
                slots.mapped.push(owner);
                events.push(context.new_event(None)?);
                continue;
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            let mut buffer = if unified_pool {
                crate::experts::disk::AlignedBytes::new_huge(slot_bytes, alignment)?
            } else {
                crate::experts::disk::AlignedBytes::new(slot_bytes, alignment)?
            };
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            let mut buffer = crate::experts::disk::AlignedBytes::new(slot_bytes, alignment)?;
            let base = buffer.as_mut().as_mut_ptr();
            if register {
                // SAFETY: the buffer lives in `slots` until a drop of it unregisters the address
                // before the buffer frees.
                #[cfg(feature = "cuda")]
                unsafe {
                    cudarc::driver::sys::cuMemHostRegister_v2(base.cast(), slot_bytes, 0)
                        .result()
                        .context("register dense supply slot")?;
                }
                #[cfg(feature = "rocm")]
                unsafe {
                    context
                        .register_host(base as u64, slot_bytes, false)
                        .context("register dense supply slot")?;
                }
            }
            slots.buffers.push((base as usize, buffer));
            slot_base.push(base);
            events.push(context.new_event(None)?);
        }
        #[cfg(test)]
        if !slots.mapped.is_empty() {
            println!(
                "DENSE_SUPPLY_MAPPED slots={} bytes={slot_bytes}",
                slots.mapped.len()
            );
        }
        let state = SupplyState {
            layer: vec![SupplyLayer::Waiting; ranges.len()],
            reads: vec![0; ranges.len()],
            visits,
            held: vec![0; ranges.len()],
            demanded: vec![false; ranges.len()],
            pending: std::collections::VecDeque::new(),
            free: vec![true; slot_count],
            next_slot: upload_slot.then_some(0),
            outstanding: 0,
            reserved: 0,
            failure: None,
            published: 0,
            retired: 0,
        };
        let shared = Arc::new(SupplyShared {
            ranges,
            source_bytes,
            slot_base,
            readers,
            events,
            context: context.clone(),
            state: std::sync::Mutex::new(state),
            changed: std::sync::Condvar::new(),
            abort: std::sync::atomic::AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(workers);
        for slot in 0..workers {
            match spawn_supply_worker(&shared, slot, alignment) {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    shared.stop();
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(error);
                }
            }
        }
        Ok(Self {
            shared,
            handles,
            registrations: slots,
        })
    }

    /// Admits layers from the demand cursor while capacity holds, for at most one turn of the
    /// cyclic `chain` from the cursor's position. The cursor moves only past layers that are
    /// admitted, already in flight, `held` or settled by the stage's visit count, so it stops at
    /// the first layer capacity holds. A held layer queues no read: one that `displaced` names
    /// reserves a read, the others take none. A layer is read once per visit of the stage.
    pub(super) fn pump(
        &self,
        cursor: &mut Option<usize>,
        chain: impl Fn(usize) -> Option<usize>,
        held: impl Fn(usize) -> bool,
        displaced: impl Fn(usize) -> bool,
    ) {
        let capacity = self.shared.slot_base.len();
        let turn = *cursor;
        let mut state = self.shared.state.lock().expect("dense supply lock");
        while let Some(index) = *cursor {
            if !state.admit(index, capacity, held(index), displaced(index)) {
                break;
            }
            *cursor = chain(index);
            if *cursor == turn {
                break;
            }
        }
        drop(state);
        self.shared.changed.notify_all();
    }

    /// Errors when `layer` holds an entry: queued, reading or published.
    #[cfg(test)]
    fn passed(&self, layer: usize) -> Result<()> {
        let state = self.shared.state.lock().expect("dense supply lock");
        ensure!(
            matches!(
                state.layer[layer],
                SupplyLayer::Waiting | SupplyLayer::Consumed | SupplyLayer::Reserved
            ),
            "dense supply layer {layer} holds {:?} while its device slot is loaded",
            state.layer[layer]
        );
        Ok(())
    }

    /// Queues the read `layer` reserved once another streamed layer is uploaded into the device
    /// slot that held it.
    fn displace(&self, layer: usize) {
        let mut state = self.shared.state.lock().expect("dense supply lock");
        let displaced = state.displace(layer);
        drop(state);
        if displaced {
            self.shared.changed.notify_all();
        }
    }

    /// Reports one visit of `layer`: `loaded` when the consumer finds the layer in its device
    /// slot.
    fn visit(&self, layer: usize, loaded: bool) {
        self.shared
            .state
            .lock()
            .expect("dense supply lock")
            .visit(layer, loaded);
    }

    /// Waits the layer's pinned slot. The bytes stay live until [`Self::retire`]. A layer with
    /// no read queued or in flight errors, naming its next visit: one past the declared count.
    pub(super) fn demand(&self, layer: usize) -> Result<(*const u8, usize)> {
        let mut state = self.shared.state.lock().expect("dense supply lock");
        loop {
            if let Some(failure) = &state.failure {
                bail!("dense supply read failed: {failure}");
            }
            if let Some(slot) = state.ready(layer)? {
                state.demanded[layer] = true;
                return Ok((self.shared.slot_base[slot] as *const u8, slot));
            }
            state = self.shared.changed.wait(state).expect("dense supply lock");
        }
    }

    /// Retires the layer's slot after its upload was issued on `stream`.
    pub(super) fn retire(&self, layer: usize, slot: usize, stream: &Arc<CudaStream>) -> Result<()> {
        self.shared.events[slot].record(stream)?;
        let mut state = self.shared.state.lock().expect("dense supply lock");
        state.release(layer)?;
        state.retired = state
            .retired
            .checked_add(1)
            .expect("dense supply retired overflow");
        drop(state);
        self.shared.changed.notify_all();
        Ok(())
    }

    /// Waits until no layer is queued or reading; returns published and retired counts.
    #[cfg(test)]
    fn flush_counts(&self) -> Result<(u64, u64)> {
        let mut state = self.shared.state.lock().expect("dense supply lock");
        loop {
            if let Some(failure) = &state.failure {
                bail!("dense supply read failed: {failure}");
            }
            if state.pending.is_empty()
                && state
                    .layer
                    .iter()
                    .all(|layer| !matches!(layer, SupplyLayer::Reading))
            {
                let counts = (state.published, state.retired);
                return Ok(counts);
            }
            state = self.shared.changed.wait(state).expect("dense supply lock");
        }
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl Drop for LayerSupply {
    fn drop(&mut self) {
        self.shared.stop();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
        let context = &self.shared.context;
        let completion = context.synchronize();
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if completion.is_err() {
            for owner in &mut self.registrations.mapped {
                if let DenseHost::Registered(bytes, _) = owner {
                    std::mem::forget(bytes.take());
                }
            }
        }
        context.record_err(completion);
        self.registrations.unregister();
    }
}

/// Test park of a supply worker between its abort check and its wait, in microseconds.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(super) static SUPPLY_WAIT_PARK_MICROS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Test slot whose supply worker's spawn fails; `usize::MAX` for none.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(super) static SUPPLY_SPAWN_FAIL_SLOT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Test count of supply slot addresses passed to the unregister call.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(super) static SUPPLY_UNREGISTERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Test switch that lets the pump admit a disk layer whose device slot still holds it.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(super) static SUPPLY_ADMITS_LOADED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Test switch that frees an in-place layer's supply slot at its `begin` instead of its `end`.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(super) static IN_PLACE_SLOT_FREES_AT_BEGIN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Test switch that reads native disk layers in place on a device of two pools as well.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) static IN_PLACE_ON_TWO_POOLS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Spawns supply worker `slot`. A test refuses the worker that `SUPPLY_SPAWN_FAIL_SLOT` names.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn spawn_supply_worker(
    shared: &Arc<SupplyShared>,
    slot: usize,
    alignment: usize,
) -> Result<std::thread::JoinHandle<()>> {
    #[cfg(test)]
    if slot == SUPPLY_SPAWN_FAIL_SLOT.load(std::sync::atomic::Ordering::SeqCst) {
        bail!("the spawn of dense supply worker {slot} is refused");
    }
    std::thread::Builder::new()
        .name(format!("dense-supply-{slot}"))
        .spawn({
            let shared = Arc::clone(shared);
            move || supply_worker(shared, slot, alignment)
        })
        .context("spawn dense supply worker")
}

/// One supply worker: claims the next queued layer into its slot, waits the slot's
/// previous upload event, reads the layer's ranges through the aligned direct reader,
/// and publishes the slot or records the failure.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn supply_worker(shared: Arc<SupplyShared>, worker: usize, alignment: usize) {
    let init = || -> Result<_> {
        shared.context.bind_to_thread()?;
        crate::experts::disk::AlignedBytes::new(alignment, alignment)
    };
    let mut bounce = match init() {
        Ok(buffer) => buffer,
        Err(error) => {
            let mut state = shared.state.lock().expect("dense supply lock");
            state.failure = Some(format!("dense supply worker {worker}: {error:#}"));
            shared.changed.notify_all();
            return;
        }
    };
    loop {
        let (layer, slot) = {
            let mut state = shared.state.lock().expect("dense supply lock");
            loop {
                if shared.abort.load(std::sync::atomic::Ordering::SeqCst) || state.failure.is_some()
                {
                    return;
                }
                let slot = state.next_slot.unwrap_or(worker);
                if let Some(index) = state.pending.front().copied()
                    && matches!(state.layer[index], SupplyLayer::Queued)
                    && state.free[slot]
                {
                    state.pending.pop_front();
                    state.layer[index] = SupplyLayer::Reading;
                    state.free[slot] = false;
                    if state.next_slot.is_some() {
                        state.next_slot = Some((slot + 1) % state.free.len());
                    }
                    break (index, slot);
                }
                #[cfg(test)]
                if SUPPLY_WAIT_PARK_MICROS.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                    std::thread::sleep(std::time::Duration::from_micros(
                        SUPPLY_WAIT_PARK_MICROS.load(std::sync::atomic::Ordering::SeqCst),
                    ));
                }
                state = shared.changed.wait(state).expect("dense supply lock");
            }
        };
        let outcome = (|| -> Result<()> {
            shared.events[slot].synchronize()?;
            read_supply_layer(&shared, layer, slot, &mut bounce, alignment)
        })();
        let mut state = shared.state.lock().expect("dense supply lock");
        match outcome {
            Ok(()) => {
                state.layer[layer] = SupplyLayer::Ready(slot);
                state.reads[layer] = state.reads[layer]
                    .checked_add(1)
                    .expect("dense supply read count overflow");
                state.published = state
                    .published
                    .checked_add(1)
                    .expect("dense supply published overflow");
            }
            Err(error) => {
                state.layer[layer] = SupplyLayer::Failed;
                state.failure = Some(format!("{error:#}"));
            }
        }
        drop(state);
        shared.changed.notify_all();
    }
}

/// Reads the layer's ranges through the aligned direct reader into its slot.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn read_supply_layer(
    shared: &SupplyShared,
    layer: usize,
    slot: usize,
    bounce: &mut crate::experts::disk::AlignedBytes,
    alignment: usize,
) -> Result<()> {
    let bytes = shared.source_bytes[layer];
    // SAFETY: the worker owns the slot between its claim and the ready publish.
    let destination = unsafe { std::slice::from_raw_parts_mut(shared.slot_base[slot], bytes) };
    for range in &shared.ranges[layer] {
        let reader = shared
            .readers
            .get(range.shard.as_ref())
            .with_context(|| format!("dense layer {layer}: shard not open"))?;
        let head = (range.offset as usize) % alignment;
        let begin = range
            .offset
            .checked_sub(head as u64)
            .context("dense supply aligned begin underflow")?;
        let width = range
            .len
            .checked_add(head as u64)
            .and_then(|bytes| bytes.checked_add((alignment - 1) as u64))
            .context("dense supply span overflow")?
            & !((alignment - 1) as u64);
        let width = width
            .min(reader.file_len().saturating_sub(begin))
            .max(range.len + head as u64) as usize;
        if bounce.len() < width + alignment {
            *bounce = crate::experts::disk::AlignedBytes::new(width + alignment, alignment)?;
        }
        let span = bounce.as_mut();
        reader.read_direct(begin, width as u64, span)?;
        let source = &span[head..head + range.len as usize];
        destination[range.source_offset..range.source_offset + range.len as usize]
            .copy_from_slice(source);
    }
    Ok(())
}

pub(crate) struct DenseStreaming {
    pub(super) layers: Vec<DenseLayer>,
    pub(super) slots: Vec<DenseSlot>,
    pub(super) supply: Option<LayerSupply>,
    next_disk_read: Option<usize>,
    pub(super) upload: Arc<CudaStream>,
    staging: Option<CudaSlice<u8>>,
    /// One-pool disk layers that need cast or dequant read straight from their supply slot.
    zero_copy_staging: bool,
    quant: Option<QuantKernels>,
    narrow_f32: Option<(CudaFunction, Fp16Fault)>,
    pub plan: crate::generate::prefill::DensePlacement,
    /// sm below 80. Disk reads of BF16 weights are rewritten to FP16 before the copy.
    fp16_weights: bool,
    fp16_scratch: Vec<u8>,
    /// `begin` and `end` calls.
    #[cfg(test)]
    pub(crate) begins: usize,
    #[cfg(test)]
    pub(crate) ends: usize,
    #[cfg(test)]
    pub(crate) uploaded_bytes: usize,
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) staging_device_bytes: usize,
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) staging_htod_bytes: usize,
    /// Native disk layers the caller opted in: `begin_in_place` hands out the address of the
    /// supply slot holding them, and no device slot, copy, cast or dequant touches their bytes.
    zero_copy: Vec<bool>,
    /// The supply slot an in-place layer holds between its `begin_in_place` and `end_in_place`.
    bound: Vec<Option<usize>>,
    /// Host layers await [`Self::register_pending`] after their fill.
    deferred: bool,
}

pub(crate) struct SharedSlots {
    pub(crate) active: Option<&'static str>,
    slots: Vec<DenseSlot>,
    #[cfg(test)]
    pub(crate) keep_tag: bool,
    #[cfg(test)]
    identities: [u64; 2],
}

impl SharedSlots {
    pub(crate) fn new(d: &Device, bytes: usize) -> Result<Option<Self>> {
        if bytes == 0 {
            return Ok(None);
        }
        let slots = DenseSlot::allocate(d, 2, bytes)?;
        Ok(Some(Self {
            #[cfg(test)]
            identities: std::array::from_fn(|i| slots[i].device.device_ptr(&d.upload).0),
            slots,
            active: None,
            #[cfg(test)]
            keep_tag: false,
        }))
    }

    fn take(&mut self) -> Result<Vec<DenseSlot>> {
        ensure!(
            self.slots.len() == 2,
            "shared upload pair still held by a failed stage"
        );
        for (index, slot) in self.slots.iter().enumerate() {
            ensure!(
                slot.loaded.is_none(),
                "shared upload slot {index} still holds layer {:?}",
                slot.loaded
            );
        }
        Ok(std::mem::take(&mut self.slots))
    }

    pub(crate) fn enter(&mut self, stage: &'static str, dense: &mut DenseStreaming) -> Result<()> {
        ensure!(dense.slots.is_empty(), "stage already owns upload slots");
        dense.slots = self.take()?;
        self.active = Some(stage);
        Ok(())
    }

    pub(crate) fn park(&mut self, dense: &mut DenseStreaming) -> Result<()> {
        ensure!(
            self.slots.is_empty() && dense.slots.len() == 2,
            "shared upload ownership mismatch"
        );
        #[cfg(test)]
        for (i, slot) in dense.slots.iter().enumerate() {
            ensure!(
                slot.device.device_ptr(&dense.upload).0 == self.identities[i],
                "shared slot address changed"
            );
        }
        #[cfg(test)]
        let plant = self.keep_tag;
        let mut used = false;
        for slot in &mut dense.slots {
            if let Some(layer) = slot.loaded {
                used = true;
                ensure!(
                    slot.retired_valid,
                    "shared upload layer {layer} has no retirement event"
                );
                dense.upload.wait(&slot.retired)?;
                slot.retired_valid = false;
                if dense.layers[layer].host.is_none() {
                    dense
                        .supply
                        .as_ref()
                        .context("shared upload disk supply missing")?
                        .displace(layer);
                }
                #[cfg(test)]
                if std::mem::take(&mut self.keep_tag) {
                    continue;
                }
                slot.loaded = None;
            }
        }
        #[cfg(test)]
        if plant {
            self.slots = std::mem::take(&mut dense.slots);
            let error = self.take().err().context("stale upload tag accepted")?;
            ensure!(
                error
                    .to_string()
                    .contains("shared upload slot 0 still holds layer Some"),
                "unexpected stale tag error: {error}"
            );
            println!("H3_IMAGE_SHARED_CONTROL rejected={error}");
            self.slots[0].loaded = None;
            dense.slots = self.take()?;
        }
        if used {
            dense.pump_disk();
        }
        self.slots = std::mem::take(&mut dense.slots);
        self.active = None;
        Ok(())
    }
}

#[cfg(test)]
fn allocation_log(d: &Device) -> Result<impl FnMut(&str, usize, usize) -> Result<()>> {
    let mut allocation_before = d.ctx.mem_get_info()?.0;
    Ok(
        move |phase: &str, logical_bytes: usize, host_bytes: usize| -> Result<()> {
            let after = d.ctx.mem_get_info()?.0;
            eprintln!(
                "{}",
                serde_json::json!({"dense_allocation": {
                    "phase": phase, "logical_bytes": logical_bytes, "host_bytes": host_bytes,
                    "free_before": allocation_before, "free_after": after,
                    "synchronized": false
                }})
            );
            allocation_before = after;
            Ok(())
        },
    )
}

impl DenseSlot {
    fn allocate(d: &Device, slot_count: usize, bytes: usize) -> Result<Vec<Self>> {
        #[cfg(test)]
        let mut allocation_record = allocation_log(d)?;
        (0..slot_count)
            .map(|_| {
                let device = d.upload.alloc_zeros::<u8>(bytes)?;
                #[cfg(test)]
                allocation_record("slot_tensor", bytes, 0)?;
                let ready = d
                    .ctx
                    .new_event(Some(crate::backend::gpu::EVENT_DISABLE_TIMING))?;
                #[cfg(test)]
                allocation_record("slot_ready_event", 0, 0)?;
                let retired = d
                    .ctx
                    .new_event(Some(crate::backend::gpu::EVENT_DISABLE_TIMING))?;
                #[cfg(test)]
                allocation_record("slot_retired_event", 0, 0)?;
                Ok(DenseSlot {
                    device,
                    ready,
                    retired,
                    retired_valid: false,
                    loaded: None,
                })
            })
            .collect()
    }
}

impl Drop for DenseStreaming {
    fn drop(&mut self) {
        let context = self.upload.context();
        let _ = self.supply.take();
        let completion = context.synchronize();
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if completion.is_err() {
            for layer in &mut self.layers {
                if let Some(DenseHost::Registered(bytes, _)) = &mut layer.host {
                    std::mem::forget(bytes.take());
                }
            }
        }
        context.record_err(completion);
    }
}

/// The checkpoint a dense tier streams its layers from, and the readers of its disk supply.
struct DenseInput<'a> {
    manifest: &'a TensorManifest,
    shared: Option<&'a mut SharedSlots>,
    order: Option<&'a [Vec<String>]>,
    /// Threads the disk supply spawns, at most one a disk layer.
    workers: usize,
    upload_slot: bool,
    /// The caller rebinds its weight views on every visit, so native disk layers are read in
    /// place on a unified pool.
    in_place: bool,
    /// One cold pass fills the host tier before its first use.
    deferred: bool,
}

impl DenseStreaming {
    /// `visits` is the count of visits the stage makes of its layers, when the stage declares
    /// it: the disk supply reads a layer once per visit. A stage with no count keeps a read of
    /// every layer ahead of its visits. `workers` is the reader count of the disk supply.
    pub(crate) fn new(
        dir: &Path,
        manifest: &TensorManifest,
        plan: crate::generate::prefill::DensePlacement,
        d: &Device,
        order: Option<&[Vec<String>]>,
        visits: Option<usize>,
        workers: usize,
    ) -> Result<Self> {
        Self::new_with_upload_slot(dir, manifest, plan, d, order, visits, (workers, false))
    }

    pub(super) fn new_with_upload_slot(
        dir: &Path,
        manifest: &TensorManifest,
        plan: crate::generate::prefill::DensePlacement,
        d: &Device,
        order: Option<&[Vec<String>]>,
        visits: Option<usize>,
        (workers, upload_slot): (usize, bool),
    ) -> Result<Self> {
        Self::allocate(
            dir,
            Some(DenseInput {
                manifest,
                shared: None,
                order,
                workers,
                upload_slot,
                in_place: false,
                deferred: false,
            }),
            plan,
            d,
            None,
            None,
            visits,
        )
    }

    /// [`Self::new`] with native disk layers read in place on a unified pool: the caller takes
    /// the supply slot's address from [`Self::begin_in_place`] and rebinds its weight views to it
    /// on every visit. Each such layer holds one supply slot from its `begin` to its `end`, so
    /// the supply reads it once per visit.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn new_in_place(
        dir: &Path,
        manifest: &TensorManifest,
        plan: crate::generate::prefill::DensePlacement,
        d: &Device,
        visits: Option<usize>,
        workers: usize,
    ) -> Result<Self> {
        Self::new_in_place_ordered(
            dir,
            manifest,
            plan,
            d,
            (None, None, false),
            visits,
            (workers, false),
        )
    }

    pub(crate) fn new_in_place_ordered(
        dir: &Path,
        manifest: &TensorManifest,
        plan: crate::generate::prefill::DensePlacement,
        d: &Device,
        (order, shared, deferred): (Option<&[Vec<String>]>, Option<&mut SharedSlots>, bool),
        visits: Option<usize>,
        (workers, upload_slot): (usize, bool),
    ) -> Result<Self> {
        Self::allocate(
            dir,
            Some(DenseInput {
                manifest,
                shared,
                order,
                workers,
                upload_slot,
                in_place: true,
                deferred,
            }),
            plan,
            d,
            None,
            None,
            visits,
        )
    }

    /// `order` names the tensors of every layer and `narrow` the ones stored as F32 and read as
    /// BF16. `visits` is the count of visits the stage makes of its layers, when it declares it,
    /// and `workers` the reader count of the disk supply, the count of `dir`'s directory.
    pub(crate) fn with_f32_cast(
        dir: &Path,
        manifest: &TensorManifest,
        plan: crate::generate::prefill::DensePlacement,
        d: &Device,
        order: &[Vec<String>],
        narrow: fn(&str) -> bool,
        (visits, workers): (Option<usize>, usize),
    ) -> Result<Self> {
        Self::allocate(
            dir,
            Some(DenseInput {
                manifest,
                shared: None,
                order: Some(order),
                workers,
                upload_slot: false,
                in_place: false,
                deferred: false,
            }),
            plan,
            d,
            None,
            Some(narrow),
            visits,
        )
    }

    pub(crate) fn new_preloaded(
        dir: &Path,
        plan: crate::generate::prefill::DensePlacement,
        d: &Device,
        layer_bytes: &[usize],
    ) -> Result<Self> {
        ensure!(
            plan.disk_bytes == 0 && layer_bytes.len() == plan.slots.len(),
            "preloaded layer layout differs from host placement"
        );
        Self::allocate(dir, None, plan, d, Some(layer_bytes), None, None)
    }

    fn allocate(
        dir: &Path,
        input: Option<DenseInput<'_>>,
        plan: crate::generate::prefill::DensePlacement,
        d: &Device,
        preloaded: Option<&[usize]>,
        narrow: Option<fn(&str) -> bool>,
        visits: Option<usize>,
    ) -> Result<Self> {
        use crate::experts::catalogue::NativeRange;
        let fp16_weights = d.info.arch.fp16_stored_half();
        let mut layers: Vec<_> = plan
            .slots
            .iter()
            .map(|&slot| DenseLayer {
                rewrite_fp16: false,
                slot,
                next: None,
                next_disk: None,
                bytes: 0,
                source_bytes: 0,
                needs_staging: false,
                entries: Vec::new(),
                host: None,
                checked: false,
            })
            .collect();
        let mut ranges = vec![Vec::new(); layers.len()];
        let mut add = |name: &String, layer_index: usize, entry: &TensorEntry| -> Result<()> {
            let layer = &mut layers[layer_index];
            if layer.slot.is_none() {
                return Ok(());
            }
            let device_offset = layer.bytes;
            let source_offset = layer.source_bytes;
            let narrow_f32 = narrow.is_some_and(|narrow| narrow(name));
            let device_bytes = if narrow_f32 {
                ensure!(
                    entry.dtype == Dtype::F32
                        && entry.quant.is_none()
                        && entry.bytes.is_multiple_of(4),
                    "{name}: F32 to BF16 stream source"
                );
                entry.bytes / 2
            } else {
                device_slot_bytes(name, entry)?
            };
            layer.needs_staging |= narrow_f32 || dequantizes(entry.quant, fp16_weights);
            layer.bytes = layer
                .bytes
                .checked_add(device_bytes)
                .context("dense layer bytes overflow")?;
            layer.source_bytes = source_offset
                .checked_add(entry.bytes)
                .context("dense layer source bytes overflow")?;
            layer.entries.push(DenseEntry {
                name: name.clone(),
                device_offset,
                source_offset,
                entry: entry.clone(),
                narrow_f32,
            });
            if !plan.host[layer_index] {
                let offset = entry
                    .data_start
                    .checked_add(entry.data_offsets[0])
                    .context("dense source offset overflow")?;
                ranges[layer_index].push((
                    u64::try_from(source_offset)?,
                    NativeRange {
                        shard: Arc::from(entry.shard.as_str()),
                        offset,
                        len: entry.bytes as u64,
                    },
                ));
            }
            Ok(())
        };
        if let Some(input) = input.as_ref()
            && let Some(order) = input.order
        {
            for (layer_index, names) in order.iter().enumerate() {
                for name in names {
                    let entry = input
                        .manifest
                        .entries
                        .get(name)
                        .with_context(|| format!("dense ordered tensor {name} missing"))?;
                    let stored = entry.is_linear_projection()
                        || (entry.load
                            && entry.shape.len() == 2
                            && entry.role.ends_with(".qweight"));
                    ensure!(
                        (stored && entry.layer == Some(layer_index as u32))
                            || (entry.load
                                && entry.layer.is_none()
                                && entry.quant.is_none()
                                && entry.dtype == safetensors::Dtype::F32),
                        "dense ordered tensor {name} is outside layer {layer_index}"
                    );
                    add(name, layer_index, entry)?;
                }
            }
        } else if let Some(input) = input.as_ref() {
            for (name, entry) in input
                .manifest
                .entries
                .iter()
                .filter(|(_, entry)| entry.is_linear_projection() && entry.layer.is_some())
            {
                let layer_index = entry.layer.context("dense layer missing")? as usize;
                add(name, layer_index, entry)?;
            }
        } else if let Some(sizes) = preloaded {
            for (i, (layer, &bytes)) in layers.iter_mut().zip(sizes).enumerate() {
                if layer.slot.is_some() {
                    ensure!(
                        plan.host[i] && bytes > 0 && bytes <= plan.slot_bytes,
                        "preloaded layer {i} exceeds its pinned slot"
                    );
                    layer.bytes = bytes;
                    layer.source_bytes = bytes;
                }
            }
        }
        let unified_pool = d.unified_pool()?;
        let first_disk = (0..layers.len()).find(|&i| layers[i].slot.is_some() && !plan.host[i]);
        let mut next = None;
        let mut next_disk = first_disk;
        for (index, layer) in layers.iter_mut().enumerate().rev() {
            layer.rewrite_fp16 = fp16_weights
                && !plan.host[index]
                && layer.entries.iter().any(DenseEntry::stores_bf16);
            layer.next = next;
            layer.next_disk = next_disk;
            if layer.slot.is_some() {
                next = Some(index);
                if !plan.host[index] {
                    next_disk = Some(index);
                }
            }
        }
        let zero_copy_staging = unified_pool
            && layers
                .iter()
                .enumerate()
                .all(|(i, layer)| !layer.needs_staging || (!plan.host[i] && !layer.rewrite_fp16));
        // A native disk layer reads in place only on a unified pool, only when the caller opted
        // in, and only when nothing but its consumer kernels touch its bytes: no cast, no
        // dequant, no FP16 rewrite and no pinned copy. A test switch selects it on two pools too.
        #[cfg(test)]
        let in_place_pool =
            unified_pool || IN_PLACE_ON_TWO_POOLS.load(std::sync::atomic::Ordering::SeqCst);
        #[cfg(not(test))]
        let in_place_pool = unified_pool;
        let zero_copy: Vec<bool> = layers
            .iter()
            .enumerate()
            .map(|(i, layer)| {
                input.as_ref().is_some_and(|input| input.in_place)
                    && in_place_pool
                    && layer.slot.is_some()
                    && !plan.host[i]
                    && !layer.needs_staging
                    && !layer.rewrite_fp16
            })
            .collect();
        let staging_bytes = if zero_copy_staging {
            0
        } else {
            layers
                .iter()
                .filter(|layer| layer.needs_staging)
                .map(|layer| layer.source_bytes)
                .max()
                .unwrap_or(0)
        };
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let touch = DenseHost::touch_plan(
            d,
            unified_pool,
            plan.host_bytes,
            layers
                .iter()
                .zip(&plan.host)
                .filter_map(|(layer, &host)| host.then_some(layer.source_bytes))
                .min()
                .unwrap_or(0),
        )?;
        #[cfg(test)]
        let mut allocation_record = allocation_log(d)?;
        let deferred = input.as_ref().is_some_and(|input| input.deferred);
        for (index, layer) in layers.iter_mut().enumerate() {
            if plan.host[index] {
                let bytes = layer.source_bytes;
                let allocate = || -> Result<DenseHost> {
                    #[cfg(all(feature = "cuda", target_os = "linux"))]
                    if let Some((page, workers)) = touch
                        && bytes.is_multiple_of(page)
                    {
                        if deferred {
                            let map = memmap2::MmapMut::map_anon(bytes)?;
                            return Ok(DenseHost::Mapped(Some(map)));
                        }
                        return DenseHost::register(&d.ctx, bytes, page, workers);
                    }
                    Ok(DenseHost::Pinned(unsafe {
                        d.ctx.alloc_pinned_with_flags::<u8>(bytes, 0)?
                    }))
                };
                layer.host = Some(
                    allocate()
                        .with_context(|| format!("dense host layer {index} ({bytes} bytes)"))?,
                );
                #[cfg(test)]
                allocation_record(&format!("pinned_layer{index}"), 0, layer.source_bytes)?;
            }
        }
        ensure!(
            plan.slots.iter().any(Option::is_some),
            "dense streaming plan has no slot"
        );
        // A zero-copy layer holds a supply slot and no device slot.
        let slot_count = (0..layers.len())
            .filter(|&index| !zero_copy[index])
            .filter_map(|index| plan.slots[index])
            .max()
            .map_or(0, |index| index + 1);
        let supply = if plan.disk_bytes > 0 {
            let max_source = layers
                .iter()
                .enumerate()
                .filter(|(index, layer)| layer.slot.is_some() && !plan.host[*index])
                .map(|(_, layer)| layer.source_bytes)
                .max()
                .context("dense disk plan has no disk layers")?;
            let disk_slot_bytes = in_place_supply_slot_bytes(
                max_source,
                plan.slot_bytes,
                zero_copy.iter().any(|&z| z),
            );
            let supply_ranges = ranges
                .into_iter()
                .map(|mut layer_ranges| {
                    layer_ranges.sort_by_key(|(_, native)| (native.shard.clone(), native.offset));
                    layer_ranges
                        .into_iter()
                        .map(|(source_offset, native)| {
                            Ok(SupplyRange {
                                source_offset: usize::try_from(source_offset)
                                    .context("dense supply source offset")?,
                                shard: native.shard,
                                offset: native.offset,
                                len: native.len,
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?;
            let source_bytes = layers
                .iter()
                .map(|layer| layer.source_bytes)
                .collect::<Vec<_>>();
            let input = input.as_ref().context("dense supply needs a manifest")?;
            // Skip CUDA host registration only on a unified pool, and only when every streamed disk
            // layer entry is read directly by GPU kernels (no `htod_async`, which synchronizes on
            // unregistered host memory).
            let no_htod_on_supply = unified_pool
                && layers
                    .iter()
                    .enumerate()
                    .filter(|(i, layer)| layer.slot.is_some() && !plan.host[*i])
                    .all(|(i, layer)| {
                        zero_copy[i]
                            || (zero_copy_staging
                                && layer.needs_staging
                                && layer.entries.iter().all(|entry| {
                                    entry.narrow_f32 || dequantizes(entry.entry.quant, fp16_weights)
                                }))
                    });
            // A HIP pool reaches its supply slots through registration: its kernels read no pageable memory.
            let register = !no_htod_on_supply || (cfg!(feature = "rocm") && unified_pool);
            Some(LayerSupply::spawn(
                (input.workers, input.upload_slot),
                visits,
                supply_ranges,
                source_bytes,
                disk_slot_bytes,
                dir,
                (d, unified_pool, register),
            )?)
        } else {
            None
        };
        #[cfg(test)]
        allocation_record("disk_reader_events", 0, 0)?;
        let slots = if let Some(shared) = input.and_then(|input| input.shared) {
            ensure!(
                !unified_pool
                    && slot_count == 2
                    && staging_bytes == 0
                    && !zero_copy.contains(&true)
                    && shared
                        .slots
                        .iter()
                        .all(|slot| slot.device.len() >= plan.slot_bytes),
                "shared upload slots differ from the dense placement"
            );
            shared.take()?
        } else {
            DenseSlot::allocate(d, slot_count, plan.slot_bytes)?
        };
        let staging = (staging_bytes > 0)
            .then(|| d.upload.alloc_zeros::<u8>(staging_bytes))
            .transpose()?;
        let entries = || layers.iter().flat_map(|layer| &layer.entries);
        let quant = entries()
            .any(|entry| dequantizes(entry.entry.quant, fp16_weights))
            .then(|| QuantKernels::new(&d.ctx))
            .transpose()?;
        let narrow_f32 = if entries().any(|entry| entry.narrow_f32) {
            let symbol = d.info.arch.decoder_f32_narrow_symbol();
            let module = crate::backend::gpu::cubin::module(&d.ctx, "vision_ops")?;
            let fault = fp16_fault(&d.ctx, &module, "dense weight narrow_f32")?;
            Some((module.load_function(symbol)?, fault))
        } else {
            None
        };
        #[cfg(test)]
        allocation_record("staging_and_quant_modules", staging_bytes, 0)?;
        let bound = vec![None; layers.len()];
        Ok(Self {
            layers,
            slots,
            supply,
            next_disk_read: first_disk,
            upload: d.upload.clone(),
            staging,
            zero_copy_staging,
            quant,
            narrow_f32,
            plan,
            fp16_weights,
            fp16_scratch: Vec::new(),
            #[cfg(test)]
            begins: 0,
            #[cfg(test)]
            ends: 0,
            #[cfg(test)]
            uploaded_bytes: 0,
            #[cfg(all(test, feature = "cuda"))]
            staging_device_bytes: staging_bytes,
            #[cfg(all(test, feature = "cuda"))]
            staging_htod_bytes: 0,
            zero_copy,
            bound,
            deferred,
        })
    }

    /// Registers the host layers a fill wrote first; a failed layer stays unregistered.
    pub(crate) fn register_pending(&mut self) -> Result<()> {
        if !std::mem::take(&mut self.deferred) {
            return Ok(());
        }
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        for (layer, binding) in self.layers.iter_mut().enumerate() {
            let Some(DenseHost::Mapped(map)) = &mut binding.host else {
                continue;
            };
            self.upload.context().bind_to_thread()?;
            let map = map.take().context("dense host layer lost its mapping")?;
            binding.host = Some(
                DenseHost::register_touched(self.upload.context(), map)
                    .with_context(|| format!("dense host layer {layer}"))?,
            );
        }
        Ok(())
    }

    /// The layers whose disk bytes the consumer reads in place.
    pub(crate) fn in_place_layers(&self) -> Vec<usize> {
        self.zero_copy
            .iter()
            .enumerate()
            .filter_map(|(layer, &in_place)| in_place.then_some(layer))
            .collect()
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn supply_registered_slots(&self) -> usize {
        self.supply.as_ref().map_or(0, |supply| {
            if supply.registrations.registered {
                supply.shared.slot_base.len()
            } else {
                0
            }
        })
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn supply_slot_pointers(&self) -> Vec<(usize, usize)> {
        self.supply.as_ref().map_or_else(Vec::new, |supply| {
            supply
                .shared
                .slot_base
                .iter()
                .map(|&address| (address as usize, supply.registrations.slot_bytes))
                .collect()
        })
    }

    #[cfg(any(feature = "cuda", feature = "rocm", test))]
    pub(super) fn defer(
        &mut self,
        loader: &mut Loader<'_>,
        name: &str,
        entry: &TensorEntry,
        layer: usize,
        offset: usize,
    ) -> Result<()> {
        loader.defer(name)?;
        ensure!(
            entry.quant.is_none() && matches!(entry.dtype, Dtype::BF16 | Dtype::F8_E4M3),
            "tensor {name}: the loader dense path holds BF16 or F8_E4M3, not {:?} {:?}",
            entry.dtype,
            entry.quant
        );
        let binding = self
            .layers
            .get_mut(layer)
            .context("dense layer outside plan")?;
        let end = offset
            .checked_add(entry.bytes)
            .context("dense tensor offset overflow")?;
        ensure!(end <= binding.bytes, "dense tensor exceeds layer slot");
        let file = loader
            .source
            .index
            .weight_map
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let t = loader.source.tensor_in_shard(file, name)?;
        ensure!(
            t.dtype() == entry.dtype,
            "tensor {name}: expected {:?}, found {:?}",
            entry.dtype,
            t.dtype()
        );
        ensure!(
            t.shape() == entry.shape,
            "tensor {name}: expected {:?}, found {:?}",
            entry.shape,
            t.shape()
        );
        ensure!(
            t.data().len() == entry.bytes,
            "deferred tensor {name} length {} differs from {}",
            t.data().len(),
            entry.bytes
        );
        // One-visit disk layers defer finiteness/FP16-range checks to prefetch() on the O_DIRECT read.
        let one_visit = self.supply.as_ref().is_some_and(|supply| {
            supply
                .shared
                .state
                .lock()
                .expect("dense supply lock")
                .visits
                == Some(1)
        });
        if binding.host.is_none() && one_visit {
            return Ok(());
        }
        let mut cursor = offset;
        for mapped_chunk in t.data().chunks(UPLOAD_CHUNK_BYTES) {
            let len = mapped_chunk.len();
            let chunk = if loader.verify_upload {
                loader.source.read_mapped_range(
                    file,
                    mapped_chunk,
                    &mut loader.read_buffer[..len],
                )?;
                &loader.read_buffer[..len]
            } else {
                mapped_chunk
            };
            if entry.dtype == Dtype::BF16 {
                let destination = binding
                    .host
                    .as_mut()
                    .map(|host| host.as_mut_slice())
                    .transpose()?;
                stage_dense_bf16(
                    name,
                    chunk,
                    destination.map(|buf| &mut buf[cursor..cursor + len]),
                    self.fp16_weights,
                )?;
            } else {
                ensure!(
                    published_chunk_finite(name, entry.dtype, chunk)?,
                    "nonfinite {:?} tensor {name}",
                    entry.dtype
                );
                if let Some(host) = binding.host.as_mut() {
                    host.as_mut_slice()?[cursor..cursor + len].copy_from_slice(chunk);
                }
            }
            cursor += len;
        }
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "rocm", test))]
    pub(super) fn prime(&mut self) -> Result<()> {
        for slot in 0..self.slots.len() {
            if let Some(first) = (0..self.layers.len())
                .find(|&index| !self.zero_copy[index] && self.layers[index].slot == Some(slot))
            {
                self.prefetch(first)?;
            }
        }
        self.pump_disk();
        Ok(())
    }

    /// Admits the disk layers the read-ahead reaches. A layer whose device slot still holds it
    /// queues no read: the upload of another streamed layer into that slot queues the read it
    /// reserved, and a layer that no other streamed layer maps to is read once. An in-place
    /// layer holds no device slot: each of its visits takes a read.
    pub(in crate::backend::gpu) fn pump_disk(&mut self) {
        let Some(supply) = self.supply.as_ref() else {
            return;
        };
        let (layers, slots, zero_copy) = (&self.layers, &self.slots, &self.zero_copy);
        supply.pump(
            &mut self.next_disk_read,
            |index| layers[index].next_disk,
            |index| {
                #[cfg(test)]
                {
                    if SUPPLY_ADMITS_LOADED.load(std::sync::atomic::Ordering::SeqCst) {
                        return false;
                    }
                }
                !zero_copy[index]
                    && layers[index]
                        .slot
                        .is_some_and(|slot| slots[slot].loaded == Some(index))
            },
            |index| {
                !zero_copy[index]
                    && layers[index].slot.is_some_and(|slot| {
                        layers
                            .iter()
                            .enumerate()
                            .any(|(other, layer)| other != index && layer.slot == Some(slot))
                    })
            },
        );
    }

    /// Issued reads (including in-flight) and ready, unconsumed source bytes.
    #[cfg(test)]
    pub(crate) fn read_counts(&self) -> Result<(u64, usize)> {
        let Some(supply) = &self.supply else {
            return Ok((0, 0));
        };
        let state = supply.shared.state.lock().expect("dense supply lock");
        if let Some(failure) = &state.failure {
            bail!("dense supply read failed: {failure}");
        }
        ensure!(
            state.outstanding <= supply.shared.slot_base.len(),
            "unconsumed reads exceed the supply slots"
        );
        let bytes = state
            .layer
            .iter()
            .zip(&supply.shared.source_bytes)
            .filter_map(|(layer, bytes)| matches!(layer, SupplyLayer::Ready(_)).then_some(*bytes))
            .sum();
        Ok((state.retired + state.outstanding as u64, bytes))
    }

    /// Waits every outstanding supply layer; test counts of published and retired slots.
    #[cfg(test)]
    pub(crate) fn flush_ring_counts(&mut self) -> Result<(u64, u64)> {
        self.upload.synchronize()?;
        let (published, retired) = match self.supply.as_ref() {
            Some(supply) => supply.flush_counts()?,
            None => (0, 0),
        };
        self.pump_disk();
        Ok((published, retired))
    }

    #[cfg(test)]
    pub(crate) fn check_shared_visits(&self, visits: usize) -> Result<()> {
        ensure!(self.slots.is_empty(), "inactive stage owns slots");
        let uploaded = (self.plan.host_bytes + self.plan.disk_bytes) * visits;
        ensure!(
            self.begins == visits * self.layers.len()
                && self.ends == self.begins
                && self.uploaded_bytes == uploaded,
            "shared visit counts begins={} ends={} uploaded={} expected={uploaded}",
            self.begins,
            self.ends,
            self.uploaded_bytes
        );
        let (reads, ready) = self.read_counts()?;
        let disk = self
            .layers
            .iter()
            .filter(|l| l.slot.is_some() && l.host.is_none())
            .count();
        let consumed = (visits * disk) as u64;
        ensure!(
            reads >= consumed && reads - consumed <= self.supply_workers() as u64,
            "shared supply issued {reads} consumed {consumed}"
        );
        if let Some(supply) = &self.supply {
            let state = supply.shared.state.lock().expect("dense supply lock");
            ensure!(
                state.retired == consumed && state.reserved == 0,
                "shared supply retirement count"
            );
            if state.visits == Some(visits) {
                ensure!(
                    reads == consumed && ready == 0,
                    "reads beyond shared visit count"
                );
            }
        }
        println!(
            "H3_IMAGE_SHARED visits={visits} uploaded={uploaded} reads={reads} consumed={consumed} ready={ready}"
        );
        Ok(())
    }

    /// Test control: shift one layer entry's source offset by `delta` bytes.
    #[cfg(test)]
    pub(crate) fn shift_source_offset(
        &mut self,
        layer: usize,
        name: &str,
        delta: isize,
    ) -> Result<()> {
        let entry = self
            .layers
            .get_mut(layer)
            .context("dense layer outside plan")?
            .entries
            .iter_mut()
            .find(|entry| entry.name == name)
            .context("dense entry missing")?;
        entry.source_offset = entry
            .source_offset
            .checked_add_signed(delta)
            .context("dense source offset overflow")?;
        Ok(())
    }

    /// Pinned host copy of a host-tier layer, its linear projections packed in manifest-name order; `None` for
    /// resident and disk-tier layers. Callers outside the loader fill it before the first `begin`.
    pub(crate) fn host_layer(&mut self, layer: usize) -> Result<Option<&mut [u8]>> {
        let binding = self
            .layers
            .get_mut(layer)
            .context("dense layer outside plan")?;
        Ok(match binding.host.as_mut() {
            Some(host) => Some(host.as_mut_slice()?),
            None => None,
        })
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::gpu) fn disk_rewrite_bytes(&self) -> usize {
        self.fp16_scratch.len()
    }

    /// Worker count of the disk supply; 0 for a tier without disk layers.
    pub(crate) fn supply_workers(&self) -> usize {
        self.supply
            .as_ref()
            .map_or(0, |supply| supply.handles.len())
    }

    /// The layer's device slot; an in-place layer has none.
    fn device_slot(&self, layer: usize) -> Result<Option<usize>> {
        let binding = self.layers.get(layer).context("dense layer outside plan")?;
        ensure!(
            !self.zero_copy[layer],
            "dense layer {layer} is read in place and has no device slot"
        );
        Ok(binding.slot)
    }

    pub(crate) fn pointer(&self, layer: usize, offset: usize, bytes: usize) -> Result<u64> {
        let binding = self.layers.get(layer).context("dense layer outside plan")?;
        ensure!(
            offset
                .checked_add(bytes)
                .is_some_and(|end| end <= binding.bytes),
            "dense tensor exceeds layer slot"
        );
        let slot = &self.slots[self
            .device_slot(layer)?
            .context("dense layer is resident")?];
        Ok(slot.device.device_ptr(&self.upload).0 + offset as u64)
    }

    fn run_staging_entries(
        &self,
        index: usize,
        pointer: u64,
        source_pointer: u64,
        host_raw: Option<&[u8]>,
    ) -> Result<()> {
        for entry in &self.layers[index].entries {
            let destination = pointer + entry.device_offset as u64;
            if entry.narrow_f32 {
                let count = u32::try_from(entry.entry.bytes / 4)?;
                let (function, fault) = self
                    .narrow_f32
                    .as_ref()
                    .context("missing F32 cast kernel")?;
                run_fp16_fault(fault, &self.upload, || unsafe {
                    self.upload
                        .launch_builder(function)
                        .arg(&(source_pointer + entry.source_offset as u64))
                        .arg(&destination)
                        .arg(&count)
                        .launch(crate::backend::gpu::ops::common::flat(count as usize))?;
                    Ok(())
                })?;
            } else if dequantizes(entry.entry.quant, self.fp16_weights) {
                let quant = self.quant.as_ref().context("missing dequant kernels")?;
                let elements = entry.entry.shape[0] * entry.entry.shape[1];
                quant.dequant(
                    &self.upload,
                    &entry.name,
                    &entry.entry,
                    DequantCopy {
                        source: source_pointer + entry.source_offset as u64,
                        destination,
                        elements,
                        dtype: entry.entry.dtype,
                    },
                )?;
            } else if let Some(raw) = host_raw {
                let slice = &raw[entry.source_offset..entry.source_offset + entry.entry.bytes];
                unsafe {
                    crate::backend::gpu::copy::htod_async(destination, slice, &self.upload)?;
                }
            } else {
                unsafe {
                    crate::backend::gpu::copy::dtod_raw(
                        destination,
                        source_pointer + entry.source_offset as u64,
                        entry.entry.bytes,
                        &self.upload,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn prefetch(&mut self, index: usize) -> Result<()> {
        if self.zero_copy[index] {
            // An in-place layer has no device slot; its read is demanded at its own `begin`.
            return Ok(());
        }
        let Some(slot_index) = self.layers[index].slot else {
            return Ok(());
        };
        if self.slots[slot_index].loaded == Some(index) {
            // The pump queues no read for a layer whose device slot still holds it.
            #[cfg(test)]
            {
                if self.layers[index].host.is_none() {
                    self.supply
                        .as_ref()
                        .context("dense disk supply missing at a loaded disk layer")?
                        .passed(index)?;
                }
            }
            self.pump_disk();
            return Ok(());
        }
        if self.slots[slot_index].retired_valid {
            self.upload.wait(&self.slots[slot_index].retired)?;
        }
        let source_bytes = self.layers[index].source_bytes;
        let check_source = !self.layers[index].checked;
        let needs_staging = self.layers[index].needs_staging;
        let pointer = self.slots[slot_index].device.device_ptr(&self.upload).0;
        if needs_staging && self.zero_copy_staging {
            self.pump_disk();
            let (base, slot) = self
                .supply
                .as_ref()
                .context("dense disk supply missing after demand")?
                .demand(index)?;
            // SAFETY: the slot holds `source_bytes` initialized bytes until the retire below.
            let raw = unsafe { std::slice::from_raw_parts(base, source_bytes) };
            let checked = if check_source {
                check_layer_source(&self.layers[index], raw, self.fp16_weights)
            } else {
                Ok(())
            };
            let staged = checked
                .and_then(|()| self.run_staging_entries(index, pointer, base as u64, Some(raw)));
            let retired = self
                .supply
                .as_ref()
                .context("dense disk supply missing after demand")?
                .retire(index, slot, &self.upload);
            staged?;
            retired?;
        } else {
            let staging = needs_staging
                .then(|| {
                    self.staging
                        .as_ref()
                        .context("converted layer without a staging buffer")
                        .map(|staging| staging.device_ptr(&self.upload).0)
                })
                .transpose()?;
            let source_pointer = staging.unwrap_or(pointer);
            if let Some(host) = &self.layers[index].host {
                let source = &host.as_slice()?[..source_bytes];
                if check_source {
                    check_layer_source(&self.layers[index], source, self.fp16_weights)?;
                }
                unsafe {
                    crate::backend::gpu::copy::htod_async(source_pointer, source, &self.upload)?;
                }
                #[cfg(all(test, feature = "cuda"))]
                if needs_staging {
                    self.staging_htod_bytes += source.len();
                }
            } else {
                self.pump_disk();
                let (base, slot) = self
                    .supply
                    .as_ref()
                    .context("dense disk supply missing after demand")?
                    .demand(index)?;
                // SAFETY: the slot holds `source_bytes` initialized bytes until the retire.
                let raw = unsafe { std::slice::from_raw_parts(base, source_bytes) };
                if check_source {
                    check_layer_source(&self.layers[index], raw, self.fp16_weights)?;
                }
                let payload = if self.layers[index].rewrite_fp16 {
                    // The previous transfer from scratch completes before the host writes it again.
                    self.upload.synchronize()?;
                    if self.fp16_scratch.len() < source_bytes {
                        self.fp16_scratch.resize(source_bytes, 0);
                    }
                    let scratch = &mut self.fp16_scratch[..source_bytes];
                    scratch.copy_from_slice(raw);
                    rewrite_fp16_weights(&self.layers[index], scratch, check_source)?;
                    &*scratch
                } else {
                    raw
                };
                unsafe {
                    crate::backend::gpu::copy::htod_async(source_pointer, payload, &self.upload)?;
                }
                #[cfg(all(test, feature = "cuda"))]
                if needs_staging {
                    self.staging_htod_bytes += payload.len();
                }
                self.supply
                    .as_ref()
                    .context("dense disk supply missing after demand")?
                    .retire(index, slot, &self.upload)?;
            }
            if needs_staging {
                self.run_staging_entries(index, pointer, source_pointer, None)?;
            }
        }
        #[cfg(test)]
        if !(needs_staging && self.zero_copy_staging) {
            self.uploaded_bytes += source_bytes;
        }
        self.slots[slot_index].ready.record(&self.upload)?;
        self.layers[index].checked = true;
        if let Some(previous) = self.slots[slot_index].loaded
            && self.layers[previous].host.is_none()
        {
            // A disk layer loses its device slot to the upload of another streamed layer.
            self.supply
                .as_ref()
                .context("dense disk supply missing at the slot of a disk layer")?
                .displace(previous);
        }
        self.slots[slot_index].loaded = Some(index);
        self.pump_disk();
        Ok(())
    }

    pub(crate) fn begin(&mut self, layer: usize, stream: &Arc<CudaStream>) -> Result<()> {
        let slot = self.device_slot(layer)?;
        #[cfg(test)]
        {
            self.begins += 1;
        }
        // One visit of a disk layer is reported before it is demanded or found.
        if self.layers[layer].host.is_none()
            && let Some(supply) = self.supply.as_ref()
        {
            let loaded = slot.is_some_and(|slot| self.slots[slot].loaded == Some(layer));
            supply.visit(layer, loaded);
        }
        self.prefetch(layer)?;
        if let Some(slot) = slot {
            stream.wait(&self.slots[slot].ready)?;
        }
        Ok(())
    }

    /// [`Self::begin`] for an in-place layer: the address of its bytes, which stay valid until
    /// [`Self::end_in_place`]. The supply reads the layer on every visit; the address is the slot
    /// of that read, published by the reader before `demand` returns.
    pub(crate) fn begin_in_place(&mut self, layer: usize) -> Result<u64> {
        ensure!(
            self.zero_copy.get(layer).is_some_and(|&in_place| in_place),
            "dense layer {layer} is not read in place"
        );
        if let Some(held) = self.bound[layer] {
            bail!("dense in-place layer {layer} begins while it holds supply slot {held}");
        }
        self.pump_disk();
        let supply = self
            .supply
            .as_ref()
            .context("dense disk supply missing at an in-place layer")?;
        let (base, slot) = supply.demand(layer)?;
        if !self.layers[layer].checked {
            // SAFETY: the slot holds `source_bytes` initialized bytes until retired.
            let raw = unsafe { std::slice::from_raw_parts(base, self.layers[layer].source_bytes) };
            if let Err(err) = check_layer_source(&self.layers[layer], raw, self.fp16_weights) {
                let _ = supply.retire(layer, slot, &self.upload);
                return Err(err);
            }
            self.layers[layer].checked = true;
        }
        self.bound[layer] = Some(slot);
        // Test control: the slot frees at `begin`.
        #[cfg(test)]
        if IN_PLACE_SLOT_FREES_AT_BEGIN.load(std::sync::atomic::Ordering::SeqCst) {
            supply.retire(layer, slot, &self.upload)?;
        }
        Ok(base as u64)
    }

    /// [`Self::end`] for an in-place layer begun with [`Self::begin_in_place`]. The slot frees
    /// once the work this visit queued on `stream` has read it.
    pub(crate) fn end_in_place(&mut self, layer: usize, stream: &Arc<CudaStream>) -> Result<()> {
        let slot = self.bound[layer]
            .take()
            .context("dense in-place layer not bound")?;
        // Test control: the slot freed at `begin`.
        #[cfg(test)]
        if IN_PLACE_SLOT_FREES_AT_BEGIN.load(std::sync::atomic::Ordering::SeqCst) {
            self.pump_disk();
            return Ok(());
        }
        self.supply
            .as_ref()
            .context("dense disk supply missing at an in-place layer")?
            .retire(layer, slot, stream)?;
        self.pump_disk();
        Ok(())
    }

    pub(crate) fn end(&mut self, layer: usize, stream: &Arc<CudaStream>) -> Result<()> {
        #[cfg(test)]
        {
            self.ends += 1;
        }
        if let Some(slot) = self.device_slot(layer)? {
            self.slots[slot].retired.record(stream)?;
            self.slots[slot].retired_valid = true;
            if let Some(next) = self.layers[layer].next {
                self.prefetch(next)?;
            }
        }
        Ok(())
    }
}
