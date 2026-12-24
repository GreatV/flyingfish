mod catalog;
mod classic;
mod dense;
pub(in crate::backend::gpu) mod disk_read;
mod models;
mod moe_storage;
mod quant;

use super::Device;
#[cfg(feature = "cuda")]
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
#[cfg(test)]
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::PinnedHostSlice;
#[cfg(feature = "cuda")]
use crate::backend::gpu::PushKernelArg;
#[cfg(feature = "cuda")]
use crate::backend::gpu::ValidAsZeroBits;
#[cfg(all(test, feature = "cuda"))]
use crate::experts::{arena::SlotLayout, catalogue::ExpertGeometry};
use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::TensorEntry;
use crate::format::checkpoint::TensorManifest;
#[cfg(test)]
use crate::format::checkpoint::manifest::glm5_next;
#[cfg(test)]
use crate::format::gguf::GgmlType;
#[cfg(test)]
use crate::model_spec::config::Config;
#[cfg(all(test, feature = "cuda"))]
use anyhow::bail;
use anyhow::{Context, Result, ensure};
#[cfg(all(test, feature = "cuda"))]
use catalog::streamed_matrix_dtypes;
pub(crate) use catalog::{StoredTensor, WeightCatalog};
pub(crate) use classic::ClassicCatalog;
#[cfg(feature = "rocm")]
pub(crate) use classic::ClassicFused;
#[cfg(feature = "cuda")]
pub(crate) use classic::SlotWeight;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use classic::emit_classic_streamed;
#[cfg(all(test, feature = "cuda"))]
use classic::{classic_fused_specs, classic_gu_name, classic_qkv_name};
use classic::{classic_order, emit_classic_resident};
#[cfg(all(test, feature = "cuda"))]
use cudarc::driver::sys;
#[cfg(test)]
pub(crate) use dense::IN_PLACE_ON_TWO_POOLS;
#[cfg(test)]
pub(crate) use dense::LayerSupply;
pub(crate) use dense::{DenseStreaming, SharedSlots};
#[cfg(all(test, feature = "cuda"))]
use dense::{
    IN_PLACE_SLOT_FREES_AT_BEGIN, SUPPLY_SPAWN_FAIL_SLOT, SUPPLY_UNREGISTERS,
    SUPPLY_WAIT_PARK_MICROS, SupplyState,
};
#[cfg(test)]
use dense::{SUPPLY_ADMITS_LOADED, SupplyLayer, SupplyRange};
use half::bf16;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use models::DiffusionWeights;
pub(crate) use models::LoopvlVisionWeights;
pub use models::{Layer, Weights};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use moe_storage::CohortStorage;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use moe_storage::CohortTestMode;
pub use moe_storage::ExpertStorage;
pub(crate) use quant::{
    DequantCopy, QuantKernels, dequantizes, device_slot_bytes, quant_source_finite,
};
use safetensors::Dtype;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::{Arc, mpsc},
    time::Instant,
};

pub(crate) const UPLOAD_CHUNK_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, Default, serde::Serialize)]
struct UploadTimings {
    init_ms: f64,
    device_alloc_ms: f64,
    source_read_ms: f64,
    hash_ms: f64,
    decode_ms: f64,
    finite_check_ms: f64,
    h2d_ms: f64,
    dtoh_ms: f64,
    compare_ms: f64,
}

fn elapsed_ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

fn upload_entry(entry: &TensorEntry) -> bool {
    entry.is_non_expert_loaded()
}

pub(crate) struct Loader<'a> {
    source: &'a MappedCheckpoint,
    read_buffer: Vec<u8>,
    seen: BTreeSet<String>,
    staging: PinnedHostSlice<bf16>,
    staging_ready: crate::backend::gpu::CudaEvent,
    stream: Arc<CudaStream>,
    #[cfg(feature = "rocm")]
    compute: Arc<CudaStream>,
    byte_staging: Option<PinnedHostSlice<u8>>,
    verify_upload: bool,
    fp16_names: BTreeSet<String>,
    upload_hashers: BTreeMap<String, UploadHashWorker>,
    timings: UploadTimings,
    pub(crate) bytes: usize,
}

enum UploadHashMessage {
    Begin(String),
    Bytes(Vec<u8>),
}

struct UploadHashWorker {
    sender: mpsc::SyncSender<UploadHashMessage>,
    handle: Option<std::thread::JoinHandle<(usize, String)>>,
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
fn stage_dense_bf16(
    name: &str,
    source: &[u8],
    target: Option<&mut [u8]>,
    fp16: bool,
) -> Result<()> {
    let (words, tail) = source.as_chunks::<2>();
    ensure!(tail.is_empty(), "unaligned BF16 chunk in {name}");
    if let Some(target) = target {
        ensure!(target.len() == source.len(), "dense host extent for {name}");
        target.copy_from_slice(source);
        if fp16 {
            crate::format::tensors::bf16_weight_to_fp16(name, target, false)?;
            return Ok(());
        }
    }
    let maximum = if fp16 {
        half::f16::MAX.to_f32()
    } else {
        f32::MAX
    };
    ensure!(
        words
            .iter()
            .all(|v| bf16::from_bits(u16::from_le_bytes(*v)).to_f32().abs() <= maximum),
        "tensor {name} contains nonfinite or out-of-range dense weights"
    );
    Ok(())
}

impl UploadHashWorker {
    fn new() -> Self {
        let (sender, receiver) = mpsc::sync_channel(8);
        let handle = std::thread::spawn(move || {
            let mut hash = Sha256::new();
            let mut hashed_bytes = 0usize;
            let mut tensor_open = false;
            for message in receiver {
                match message {
                    UploadHashMessage::Begin(name) => {
                        if tensor_open {
                            hash.update([0]);
                        }
                        hash.update(name.as_bytes());
                        hash.update([0]);
                        tensor_open = true;
                    }
                    UploadHashMessage::Bytes(bytes) => {
                        hashed_bytes = hashed_bytes.saturating_add(bytes.len());
                        hash.update(&bytes);
                    }
                }
            }
            if tensor_open {
                hash.update([0]);
            }
            (hashed_bytes, format!("{:x}", hash.finalize()))
        });
        Self {
            sender,
            handle: Some(handle),
        }
    }

    fn begin(&self, name: &str) -> Result<()> {
        self.sender
            .send(UploadHashMessage::Begin(name.to_owned()))
            .context("upload hash worker exited")
    }

    fn bytes(&self, bytes: &[u8]) -> Result<()> {
        self.sender
            .send(UploadHashMessage::Bytes(bytes.to_vec()))
            .context("upload hash worker exited")
    }

    fn finish(mut self) -> Result<(usize, String)> {
        let handle = self
            .handle
            .take()
            .context("upload hash worker already finished")?;
        drop(self.sender);
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("upload hash worker panicked"))
    }
}

impl Loader<'_> {
    pub(super) fn select_fp16(
        &mut self,
        manifest: &TensorManifest,
        select: impl Fn(&TensorEntry) -> bool,
    ) {
        self.fp16_names.extend(
            manifest
                .entries
                .iter()
                .filter(|(_, entry)| {
                    entry.load
                        && entry.dtype == Dtype::BF16
                        && !entry.native_byte_storage()
                        && entry.quant.is_none()
                        && select(entry)
                })
                .map(|(name, _)| name.clone()),
        );
    }

    /// Marks one manifest tensor consumed without uploading it.
    pub(super) fn defer(&mut self, name: &str) -> Result<()> {
        ensure!(
            self.seen.insert(name.to_owned()),
            "tensor {name} deferred twice"
        );
        Ok(())
    }
    pub(crate) fn load(&mut self, specs: &[(String, Vec<usize>)]) -> Result<CudaSlice<bf16>> {
        let count = specs.iter().try_fold(0usize, |total, (_, shape)| {
            let n = shape.iter().try_fold(1usize, |n, &d| {
                n.checked_mul(d).context("weight shape overflow")
            })?;
            total.checked_add(n).context("weight allocation overflow")
        })?;
        let phase = Instant::now();
        let mut dst = unsafe { self.stream.alloc::<bf16>(count)? };
        self.timings.device_alloc_ms += elapsed_ms(phase);
        let mut offset = 0;
        for (name, shape) in specs {
            let file = self
                .source
                .index
                .weight_map
                .get(name)
                .with_context(|| format!("missing tensor {name}"))?;
            let t = self.source.tensor_in_shard(file, name)?;
            ensure!(
                t.dtype() == Dtype::BF16,
                "tensor {name}: expected BF16, found {:?}",
                t.dtype()
            );
            ensure!(
                t.shape() == shape,
                "tensor {name}: expected {shape:?}, found {:?}",
                t.shape()
            );
            ensure!(self.seen.insert(name.clone()), "tensor {name} loaded twice");
            if let Some(hasher) = self.upload_hashers.get(file) {
                hasher.begin(name)?;
            }
            let physical_fp16 = self.fp16_names.contains(name);
            for mapped_chunk in t.data().chunks(UPLOAD_CHUNK_BYTES) {
                let phase = Instant::now();
                let chunk = if self.verify_upload {
                    let len = mapped_chunk.len();
                    self.source.read_mapped_range(
                        file,
                        mapped_chunk,
                        &mut self.read_buffer[..len],
                    )?;
                    &self.read_buffer[..len]
                } else {
                    mapped_chunk
                };
                self.timings.source_read_ms += elapsed_ms(phase);
                let phase = Instant::now();
                if let Some(hasher) = self.upload_hashers.get(file) {
                    hasher.bytes(chunk)?;
                }
                self.timings.hash_ms += elapsed_ms(phase);
                let len = chunk.len() / 2;
                let phase = Instant::now();
                self.staging_ready.synchronize()?;
                let buf = self.staging.as_mut_slice()?;
                decode_bf16(chunk, &mut buf[..len]);
                self.timings.decode_ms += elapsed_ms(phase);
                let phase = Instant::now();
                if self.verify_upload {
                    ensure!(
                        buf[..len].iter().all(|v| v.to_bits() & 0x7f80 != 0x7f80),
                        "nonfinite BF16 tensor {name}"
                    );
                }
                if physical_fp16 {
                    crate::format::tensors::bf16_weight_to_fp16(
                        name,
                        bf16_bytes_mut(&mut buf[..len]),
                        false,
                    )?;
                }
                self.timings.finite_check_ms += elapsed_ms(phase);
                let phase = Instant::now();
                let mut view = dst.slice_mut(offset..offset + len);
                self.stream.memcpy_htod(&buf[..len], &mut view)?;
                self.staging_ready.record(&self.stream)?;
                self.timings.h2d_ms += elapsed_ms(phase);
                let phase = Instant::now();
                if self.verify_upload {
                    let received = self.stream.clone_dtoh(&view)?;
                    self.timings.dtoh_ms += elapsed_ms(phase);
                    let phase = Instant::now();
                    ensure!(
                        received
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(buf[..len].iter().map(|v| v.to_bits())),
                        "upload byte mismatch for {name}"
                    );
                    self.timings.compare_ms += elapsed_ms(phase);
                }
                offset += len;
            }
            self.bytes = self
                .bytes
                .checked_add(t.data().len())
                .context("uploaded byte count overflow")?;
        }
        #[cfg(feature = "rocm")]
        dst.handoff(&self.compute)?;
        Ok(dst)
    }
}

pub(crate) fn checkpoint<T>(
    dir: &Path,
    d: &Device,
    read: impl FnOnce(&mut Loader<'_>) -> Result<T>,
) -> Result<T> {
    let mapped = MappedCheckpoint::open(dir)?;
    let (value, _) = checkpoint_mapped(&mapped, d, None, false, read)?;
    Ok(value)
}

pub(super) fn checkpoint_mapped<T>(
    mapped: &MappedCheckpoint,
    d: &Device,
    manifest: Option<&TensorManifest>,
    hash_uploads: bool,
    read: impl FnOnce(&mut Loader<'_>) -> Result<T>,
) -> Result<(T, Option<(usize, String)>)> {
    let init_started = Instant::now();
    mapped.typed_headers()?;
    // Verified uploads read staging on the CPU, so they need cacheable pinned memory.
    let staging = unsafe {
        if manifest.is_some() {
            d.ctx
                .alloc_pinned_with_flags::<bf16>(UPLOAD_CHUNK_BYTES / 2, 0)?
        } else {
            #[cfg(feature = "cuda")]
            {
                d.ctx.alloc_pinned::<bf16>(UPLOAD_CHUNK_BYTES / 2)?
            }
            #[cfg(feature = "rocm")]
            {
                d.ctx
                    .alloc_pinned_with_flags::<bf16>(UPLOAD_CHUNK_BYTES / 2, 0)?
            }
        }
    };
    #[cfg(feature = "cuda")]
    let staging_ready = d.ctx.new_event(Some(
        cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
    ))?;
    #[cfg(feature = "rocm")]
    let staging_ready = d.ctx.new_event(Some(1))?;
    let upload_shards = if hash_uploads {
        manifest
            .map(|manifest| {
                manifest
                    .entries
                    .values()
                    .filter(|entry| entry.load)
                    .map(|entry| entry.shard.clone())
                    .collect::<BTreeSet<_>>()
            })
            .unwrap_or_default()
    } else {
        BTreeSet::new()
    };
    let init_ms = elapsed_ms(init_started);
    let mut l = Loader {
        source: mapped,
        read_buffer: if manifest.is_some() {
            vec![0; UPLOAD_CHUNK_BYTES]
        } else {
            Vec::new()
        },
        seen: manifest
            .map(|m| {
                m.entries
                    .iter()
                    .filter(|(_, e)| !e.load)
                    .map(|(n, _)| n.clone())
                    .collect()
            })
            .unwrap_or_default(),
        staging,
        staging_ready,
        stream: d.upload.clone(),
        #[cfg(feature = "rocm")]
        compute: d.stream.clone(),
        byte_staging: if manifest.is_some() {
            Some(unsafe { d.ctx.alloc_pinned_with_flags::<u8>(UPLOAD_CHUNK_BYTES, 0)? })
        } else {
            None
        },
        verify_upload: manifest.is_some(),
        fp16_names: BTreeSet::new(),
        upload_hashers: upload_shards
            .into_iter()
            .map(|shard| (shard.clone(), UploadHashWorker::new()))
            .collect(),
        timings: UploadTimings {
            init_ms,
            ..UploadTimings::default()
        },
        bytes: 0,
    };
    let value = read(&mut l)?;
    let upload_digest = if hash_uploads {
        let mut aggregate = Sha256::new();
        let mut hashed_bytes = 0usize;
        let upload_hashers = std::mem::take(&mut l.upload_hashers);
        for (shard, worker) in upload_hashers {
            let (count, digest) = worker.finish()?;
            hashed_bytes = hashed_bytes.saturating_add(count);
            aggregate.update(shard.as_bytes());
            aggregate.update([0]);
            aggregate.update(digest.as_bytes());
            aggregate.update([0]);
        }
        Some((hashed_bytes, format!("{:x}", aggregate.finalize())))
    } else {
        None
    };
    ensure!(
        l.seen.len() == mapped.index.weight_map.len(),
        "checkpoint contains unexpected tensors"
    );
    drop(l);
    d.finish_upload()?;
    Ok((value, upload_digest))
}

pub(in crate::backend::gpu) fn bf16_bytes_mut(values: &mut [bf16]) -> &mut [u8] {
    // SAFETY: bf16 is a transparent 16-bit word and every bit pattern is valid.
    unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), std::mem::size_of_val(values))
    }
}

#[cfg(feature = "cuda")]
use super::ops::common::{FiniteWords, Ops};

/// The published words of `bytes` as a slice of `T`, for a tensor that keeps its dtype at runtime.
#[cfg(feature = "cuda")]
pub(crate) fn published_words<'a, T: FiniteWords>(name: &str, bytes: &'a [u8]) -> Result<&'a [T]> {
    ensure!(
        bytes.len().is_multiple_of(size_of::<T>())
            && (bytes.is_empty() || (bytes.as_ptr() as usize).is_multiple_of(align_of::<T>())),
        "{name}: {} bytes are not a whole number of aligned {} byte words",
        bytes.len(),
        size_of::<T>()
    );
    // SAFETY: the length is a whole number of words and the address is aligned for T; every bit pattern of
    // these word types is a valid value.
    let words =
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / size_of::<T>()) };
    Ok(words)
}

/// Weights uploaded as published: the words of a tensor that keeps its dtype go from the mapped file to the
/// device as they are, a tensor of another runtime dtype is cast there, and one device scan a tensor sets
/// `nonfinite` on a value that is not finite. A BF16 tensor is refused on a device that stores BF16 as F16
/// words.
#[cfg(feature = "cuda")]
pub(crate) struct PublishedUpload {
    stream: Arc<CudaStream>,
    ops: Ops,
    nonfinite: CudaSlice<u32>,
    f16_store: bool,
}
#[cfg(feature = "cuda")]
impl PublishedUpload {
    pub(crate) fn new(d: &Device) -> Result<Self> {
        Ok(Self {
            stream: d.stream.clone(),
            ops: Ops::new(&d.ctx)?,
            nonfinite: d.stream.alloc_zeros(1)?,
            f16_store: d.info.arch.fp16_stored_half(),
        })
    }
    pub(crate) fn upload<T: FiniteWords>(
        &mut self,
        name: &str,
        bytes: &[u8],
    ) -> Result<CudaSlice<T>> {
        ensure!(
            !(self.f16_store && T::STORED_AS_F16_BELOW_SM80),
            "{name}: BF16 words are not uploaded as published on a device that stores BF16 as F16"
        );
        let values = self.stream.clone_htod(published_words::<T>(name, bytes)?)?;
        self.ops
            .finite_words(&self.stream, &values, &mut self.nonfinite)?;
        Ok(values)
    }
    /// The words go to the device as they are and are cast to `U` there with `cast` (a kernel of
    /// the count and two pointers); one device scan of the cast words sets `nonfinite`.
    pub(crate) fn upload_cast<T: FiniteWords, U: FiniteWords + ValidAsZeroBits>(
        &mut self,
        name: &str,
        bytes: &[u8],
        cast: &CudaFunction,
    ) -> Result<CudaSlice<U>> {
        let words = self.stream.clone_htod(published_words::<T>(name, bytes)?)?;
        let values = self.stream.alloc_zeros::<U>(words.len())?;
        unsafe {
            self.stream
                .launch_builder(cast)
                .arg(&words)
                .arg(&values)
                .arg(&u32::try_from(words.len())?)
                .launch(crate::backend::gpu::ops::common::flat(words.len()))?;
        }
        drop(words);
        self.ops
            .finite_words(&self.stream, &values, &mut self.nonfinite)?;
        Ok(values)
    }
    /// `nonfinite` runs when the flag is set: the host pass of the caller, which names the tensor.
    pub(crate) fn finish(self, nonfinite: impl FnOnce() -> Result<()>) -> Result<()> {
        if self.stream.clone_dtoh(&self.nonfinite)?[0] == 0 {
            Ok(())
        } else {
            nonfinite()
        }
    }
}

fn decode_bf16(bytes: &[u8], values: &mut [bf16]) {
    for (value, bytes) in values.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *value = bf16::from_bits(u16::from_le_bytes(*bytes));
    }
}

/// Whether `chunk` of a published `dtype` tensor holds only finite values: E4M3 excludes the NaN codes
/// 0x7f and 0xff, E8M0 excludes 0xff, BF16 and F32 chunks hold whole elements, I8 and U8 are all valid.
fn published_chunk_finite(name: &str, dtype: Dtype, chunk: &[u8]) -> Result<bool> {
    Ok(match dtype {
        Dtype::F8_E4M3 => chunk.iter().all(|c| c & 0x7f != 0x7f),
        Dtype::F8_E8M0 => chunk.iter().all(|c| *c != 0xff),
        Dtype::BF16 => {
            ensure!(
                chunk.len().is_multiple_of(2),
                "unaligned BF16 chunk in {name}"
            );
            chunk
                .as_chunks::<2>()
                .0
                .iter()
                .all(|c| bf16::from_bits(u16::from_le_bytes(*c)).is_finite())
        }
        Dtype::F32 => {
            ensure!(
                chunk.len().is_multiple_of(4),
                "unaligned F32 chunk in {name}"
            );
            chunk
                .as_chunks::<4>()
                .0
                .iter()
                .all(|c| f32::from_le_bytes(*c).is_finite())
        }
        // Packed E2M1 nibble pairs; every byte is a valid code pair.
        Dtype::I8 | Dtype::U8 => true,
        _ => anyhow::bail!("unsupported native byte dtype {dtype:?} for {name}"),
    })
}

impl Loader<'_> {
    #[cfg(feature = "cuda")]
    fn check_nvfp4_f16(&self, stem: &str) -> Result<()> {
        let tensor = |suffix: &str| {
            let name = format!("{stem}.{suffix}");
            let file = self
                .source
                .index
                .weight_map
                .get(&name)
                .with_context(|| format!("missing NVFP4 tensor {name}"))?;
            self.source
                .tensor_in_shard(file, &name)
                .with_context(|| format!("reading {name}"))
        };
        let global = tensor("weight_scale_2")?;
        let global = f32::from_le_bytes(
            global
                .data()
                .try_into()
                .with_context(|| format!("invalid {stem}.weight_scale_2 extent"))?,
        );
        crate::numerics::fp8::check_nvfp4_f16_range(
            stem,
            tensor("weight")?.data(),
            tensor("weight_scale")?.data(),
            global,
        )
    }

    #[cfg(feature = "cuda")]
    fn check_fp8_block_f16(
        &self,
        name: &str,
        scale_name: &str,
        shape: &[usize],
        block: [usize; 2],
    ) -> Result<()> {
        let [rows, cols]: [usize; 2] = shape
            .try_into()
            .map_err(|_| anyhow::anyhow!("block-FP8 tensor {name} is not 2D: {shape:?}"))?;
        let tensor = |tensor_name: &str| {
            let file = self
                .source
                .index
                .weight_map
                .get(tensor_name)
                .with_context(|| format!("missing block-FP8 tensor {tensor_name}"))?;
            self.source
                .tensor_in_shard(file, tensor_name)
                .with_context(|| format!("reading {tensor_name}"))
        };
        crate::numerics::fp8::validate_fp16_blocks(
            name,
            tensor(name)?.data(),
            tensor(scale_name)?.data(),
            [rows, cols],
            block,
        )
    }

    pub(super) fn load_bytes(
        &mut self,
        name: &str,
        shape: &[usize],
        dtype: Dtype,
    ) -> Result<CudaSlice<u8>> {
        let file = self
            .source
            .index
            .weight_map
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let t = self.source.tensor_in_shard(file, name)?;
        ensure!(
            t.dtype() == dtype && t.shape() == shape,
            "native dtype/shape mismatch: {name}"
        );
        ensure!(
            self.seen.insert(name.into()),
            "tensor {name} consumed twice"
        );
        if let Some(hasher) = self.upload_hashers.get(file) {
            hasher.begin(name)?;
        }
        let staging = self
            .byte_staging
            .as_mut()
            .context("native byte upload requires audited manifest")?;
        let mut dst = unsafe { self.stream.alloc::<u8>(t.data().len())? };
        for (i, mapped_chunk) in t.data().chunks(UPLOAD_CHUNK_BYTES).enumerate() {
            let len = mapped_chunk.len();
            self.source.read_mapped_range(
                file,
                mapped_chunk,
                &mut staging.as_mut_slice()?[..len],
            )?;
            if let Some(hasher) = self.upload_hashers.get(file) {
                hasher.bytes(&staging.as_slice()?[..len])?;
            }
            let valid = published_chunk_finite(name, dtype, &staging.as_slice()?[..len])?;
            ensure!(valid, "nonfinite native value in {name}");
            let start = i * staging.len();
            let mut view = dst.slice_mut(start..start + len);
            self.stream
                .memcpy_htod(&staging.as_slice()?[..len], &mut view)?;
            let received = self.stream.clone_dtoh(&view)?;
            ensure!(
                received.as_slice() == &staging.as_slice()?[..len],
                "native upload byte mismatch for {name}"
            );
        }

        self.bytes = self
            .bytes
            .checked_add(t.data().len())
            .context("uploaded byte count overflow")?;
        #[cfg(feature = "rocm")]
        dst.handoff(&self.compute)?;
        Ok(dst)
    }
    /// Reads F32 tensor `name` from the mapped checkpoint, converts to BF16 on the host
    /// (rejecting any non-finite value), and uploads once into `CudaSlice<T>` (`u8` or `bf16`).
    pub(super) fn load_bytes_bf16_from_f32<T: crate::backend::gpu::DeviceRepr>(
        &mut self,
        name: &str,
        shape: &[usize],
    ) -> Result<CudaSlice<T>> {
        const {
            assert!(
                (size_of::<T>() == 1 || size_of::<T>() == size_of::<bf16>())
                    && align_of::<T>() <= align_of::<bf16>()
            );
        }
        let file = self
            .source
            .index
            .weight_map
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let t = self.source.tensor_in_shard(file, name)?;
        ensure!(
            t.dtype() == Dtype::F32 && t.shape() == shape,
            "native dtype/shape mismatch: {name}"
        );
        ensure!(
            t.data().len().is_multiple_of(4),
            "F32 source extent for {name}"
        );
        ensure!(
            self.seen.insert(name.into()),
            "tensor {name} consumed twice"
        );
        if let Some(hasher) = self.upload_hashers.get(file) {
            hasher.begin(name)?;
        }
        let staging = self
            .byte_staging
            .as_mut()
            .context("native byte upload requires audited manifest")?;
        let mut converted = Vec::with_capacity(t.data().len() / 4);
        for mapped_chunk in t.data().chunks(UPLOAD_CHUNK_BYTES) {
            let len = mapped_chunk.len();
            self.source.read_mapped_range(
                file,
                mapped_chunk,
                &mut staging.as_mut_slice()?[..len],
            )?;
            let slice = &staging.as_slice()?[..len];
            if let Some(hasher) = self.upload_hashers.get(file) {
                hasher.bytes(slice)?;
            }
            for bytes in slice.as_chunks::<4>().0 {
                let value = f32::from_le_bytes(*bytes);
                let cast = bf16::from_f32(value);
                ensure!(
                    value.is_finite() && cast.is_finite(),
                    "nonfinite BF16 cast in {name}"
                );
                converted.push(cast);
            }
        }
        self.bytes = self
            .bytes
            .checked_add(t.data().len())
            .context("uploaded byte count overflow")?;
        // SAFETY: `T` is `DeviceRepr` (POD) with size 1 or 2 and alignment <= align_of::<bf16>().
        let payload: &[T] = unsafe {
            std::slice::from_raw_parts(
                converted.as_ptr().cast::<T>(),
                converted.len() * size_of::<bf16>() / size_of::<T>(),
            )
        };
        #[cfg(feature = "rocm")]
        {
            let mut dst = self.stream.clone_htod(payload)?;
            dst.handoff(&self.compute)?;
            Ok(dst)
        }
        #[cfg(not(feature = "rocm"))]
        Ok(self.stream.clone_htod(payload)?)
    }
}

#[cfg(test)]
thread_local! {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    /// Forced registration limit, successful registrations and successful unregisters.
    pub(crate) static DENSE_REGISTRATION: std::cell::Cell<Option<(usize, usize, usize)>> = const { std::cell::Cell::new(None) };

    /// A dense device budget that replaces the measured one in `load_dense_measured`.
    pub(crate) static DENSE_BUDGET: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// A synthetic checkpoint's config, spec, expected tensors and tensor bytes.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) type SyntheticQ38 = (
    serde_json::Value,
    crate::model_spec::ModelSpec,
    BTreeMap<String, crate::format::checkpoint::ExpectedTensor>,
    BTreeMap<String, Vec<u8>>,
);

/// A synthetic block-FP8 Q38-family checkpoint's config, spec, expected tensors and bytes: `layers`
/// layers, full attention every fourth and linear attention elsewhere, hidden 256, intermediate 512,
/// `attention` query and KV heads, no vision tower, `linear` key and value heads. F8_E4M3 codes stay
/// below 0x7f; BF16 scales are 1/512 to 7/512.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn synthetic_block_fp8_q38(
    attention: (u64, u64),
    linear: (u64, u64),
    layers: usize,
) -> Result<SyntheticQ38> {
    ensure!(
        layers >= 2,
        "a synthetic Q38 checkpoint needs two layers, not {layers}"
    );
    let mut root: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?;
    root.as_object_mut()
        .context("q38 config is not an object")?
        .remove("vision_config");
    let text = root.get_mut("text_config").context("text_config")?;
    for (key, value) in [
        ("num_hidden_layers", layers as u64),
        ("hidden_size", 256),
        ("intermediate_size", 512),
        ("num_attention_heads", attention.0),
        ("num_key_value_heads", attention.1),
        ("linear_num_key_heads", linear.0),
        ("linear_num_value_heads", linear.1),
    ] {
        text[key] = value.into();
    }
    // Full attention every fourth layer, the published config's full_attention_interval.
    let kinds: Vec<&str> = (0..layers)
        .map(|layer| {
            if (layer + 1).is_multiple_of(4) {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    text["layer_types"] = serde_json::json!(kinds);
    let spec = crate::model_spec::ModelSpec::qwen(&root, &serde_json::json!({}))?;
    ensure!(
        spec.vision.is_none()
            && matches!(
                spec.linear_format,
                crate::model_spec::LinearFormat::Fp8E4m3Block { .. }
            ),
        "q38 config is not text-only block FP8: {:?}",
        spec.linear_format
    );
    let expected = crate::format::checkpoint::MappedCheckpoint::qwen35_expected(&spec)?;
    let mut data = BTreeMap::new();
    for (k, (name, (dtype, shape, _))) in expected.iter().enumerate() {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = match dtype {
            Dtype::F8_E4M3 => (0..count)
                .map(|i| ((i * 37 + k * 11) % 0x7f) as u8)
                .collect(),
            Dtype::BF16 if name.ends_with("weight_scale_inv") => (0..count)
                .flat_map(|i| bf16::from_f32((1 + (i + k) % 7) as f32 / 512.0).to_le_bytes())
                .collect(),
            Dtype::BF16 => (0..count)
                .flat_map(|i| {
                    bf16::from_f32(((i * 13 + k) % 17) as f32 / 64.0 - 0.125).to_le_bytes()
                })
                .collect(),
            Dtype::F32 => (0..count)
                .flat_map(|i| (((i + k) % 11) as f32 / 32.0 - 0.125).to_le_bytes())
                .collect(),
            other => anyhow::bail!("no synthetic values for {other:?} tensor {name}"),
        };
        data.insert(name.clone(), bytes);
    }
    Ok((root, spec, expected, data))
}

/// Writes `root` as `config.json` and `data` as `model.safetensors` in `dir`.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn write_synthetic_q38(
    dir: &Path,
    root: &serde_json::Value,
    expected: &BTreeMap<String, crate::format::checkpoint::ExpectedTensor>,
    data: &BTreeMap<String, Vec<u8>>,
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(root)?)?;
    let mut views = Vec::with_capacity(expected.len());
    for (name, (dtype, shape, _)) in expected {
        views.push((
            name.clone(),
            safetensors::tensor::TensorView::new(*dtype, shape.clone(), &data[name])?,
        ));
    }
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors"))?;
    Ok(())
}

/// What a gate that forces a dense budget reads from a written synthetic checkpoint: the bytes of
/// each layer's loaded linear projections, the largest aligned staging extent of each layer's
/// projections, and the reader count its shard directory calibrates.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) type DenseStreamFacts = (Vec<usize>, Vec<usize>, usize);

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn dense_stream_facts(
    dir: &Path,
    manifest: &crate::format::checkpoint::TensorManifest,
    runtime: &Path,
) -> Result<DenseStreamFacts> {
    let count = manifest
        .entries
        .values()
        .filter_map(|entry| entry.layer)
        .map(|layer| layer as usize + 1)
        .max()
        .unwrap_or(0);
    let mut layers = vec![0usize; count];
    for entry in manifest.entries.values() {
        if entry.load
            && entry.is_linear_projection()
            && let Some(layer) = entry.layer
        {
            layers[layer as usize] += entry.bytes;
        }
    }
    let mut staging = vec![0usize; count];
    for &(layer, offset, len, alignment) in &catalog::WeightCatalog::dense_ranges(dir, manifest)? {
        staging[layer] = staging[layer].max(
            crate::experts::disk::DiskReader::aligned_staging_bytes(offset, len, alignment)?,
        );
    }
    let workers =
        super::weights::disk_read::dense_supply_workers(dir, manifest, Some(runtime))?.workers;
    Ok((layers, staging, workers))
}

/// `(layer count, layer room)` for a gate's forced dense budget on one pool of host and device,
/// read from a synthetic checkpoint of four layers: the room is two slots and the staging of the
/// readers beside the largest layer, and the count is the fewest whose layers outweigh that room.
/// The checkpoint holds a linear-attention layer of `linear` bytes and a full-attention layer of
/// `full` bytes every fourth place.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn one_pool_dense_budget(
    dir: &Path,
    manifest: &crate::format::checkpoint::TensorManifest,
    runtime: &Path,
) -> Result<(usize, usize)> {
    let (layers, staging, workers) = dense_stream_facts(dir, manifest, runtime)?;
    let largest = *layers.iter().max().context("no layers")?;
    let linear = layers.first().copied().context("no layers")?;
    let full = layers.last().copied().context("no layers")?;
    ensure!(
        linear > 0 && full > 0,
        "a layer of the synthetic checkpoint holds no projection"
    );
    let extent = staging.iter().copied().max().unwrap_or(0);
    let room = 2 * largest
        + crate::generate::prefill::supply_reserve((largest, extent, usize::MAX, workers))?;
    let bytes = |count: usize| (count - count / 4) * linear + (count / 4) * full;
    let count = (2..=4096)
        .find(|&count| bytes(count) > room)
        .context("no layer count up to 4096 outweighs the room on one pool")?;
    Ok((count, room))
}

/// The bytes a dense plan holds on one pool of host and device: its slots (one more than the
/// highest slot index, each of `slot_bytes`), its resident layers, its pinned layers and the staging
/// of the readers of its disk layers, one slot and one aligned extent per reader and never more
/// readers than disk layers.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn one_pool_plan_bytes(
    plan: &crate::generate::prefill::DensePlacement,
    (layers, staging, workers): &DenseStreamFacts,
) -> Result<usize> {
    let disk: Vec<usize> = (0..layers.len())
        .filter(|&layer| plan.slots[layer].is_some() && !plan.host[layer])
        .collect();
    let supply = crate::generate::prefill::supply_reserve((
        disk.iter().map(|&layer| layers[layer]).max().unwrap_or(0),
        disk.iter().map(|&layer| staging[layer]).max().unwrap_or(0),
        disk.len(),
        *workers,
    ))?;
    let slots = plan
        .slots
        .iter()
        .flatten()
        .copied()
        .max()
        .map_or(0, |slot| slot + 1);
    Ok(plan.host_bytes + plan.resident_bytes + slots * plan.slot_bytes + supply)
}

#[cfg(test)]
mod tests;
