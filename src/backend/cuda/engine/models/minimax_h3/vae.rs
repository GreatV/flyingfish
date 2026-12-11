//! MiniMax-H3 image/video VAEs: tiled ViT decoders and the causal CNN keyframe encoder.
use super::{
    DenseTier, Element, EntryReader, FillCast, FillCheck, Fp16StoreBatch, H3Budget, OwnedRead,
    ResidentRingSpec, Source, pointer, resident_ring_floor_bytes, rows_view,
};
use crate::backend::cuda::Device;
use crate::backend::cuda::engine::contracts::Tensor;
use crate::backend::cuda::engine::contracts::TensorMut;
use crate::backend::cuda::engine::contracts::spans_disjoint;
use crate::backend::cuda::engine::contracts::view;
use crate::backend::cuda::engine::cubin;
use crate::backend::cuda::ops::attention::flash::Flash;
use crate::backend::cuda::ops::attention::flash::Score;
use crate::backend::cuda::ops::blas::Blas;
use crate::backend::cuda::ops::common as ops;
use crate::backend::cuda::ops::common::flat;
use crate::backend::cuda::ops::linear::LinearBiasMode;
use crate::backend::cuda::ops::verification::Shape;
use crate::backend::cuda::weights::DenseStreaming;
use crate::backend::gpu::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr,
    LaunchConfig, PushKernelArg,
};
use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::TensorEntry;
use crate::format::checkpoint::TensorManifest;
use crate::models::minimax_h3::DecodePlan;
use crate::models::minimax_h3::VAE_PIXEL_MEAN;
use crate::models::minimax_h3::VAE_PIXEL_STD;
use crate::models::minimax_h3::VAE_TILE;
use crate::models::minimax_h3::VaeSpec;
use crate::models::minimax_h3::VaeTiles;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{path::Path, sync::Arc};

mod encoder;
mod image;

#[cfg(all(feature = "cuda", test))]
use encoder::publish_tap_buffers;
use encoder::rotary_table;
pub(crate) use encoder::{EncodeWork, KeyframeEncoder};
#[cfg(test)]
use encoder::{
    charge_keyframe_encoder, output_extent, pack_spatial_taps, single_frame_weight, spatial_taps,
    tap_chunk_rows, tap_pad_elements,
};
pub(crate) use image::planar_f32_to_rgb_u8;
use image::{DECODER_RESIDENT_BLOCK_WEIGHT, decoder_layer_names};
#[cfg(test)]
use image::{DecoderRows, ImageDecoder, ImageRows, image_encode_future, image_encode_shape};
pub(super) use image::{
    ImageDecodeStage, ImageEncodeSetup, ImageEncodeStage, decode_image_device, decoder_layer_sizes,
    decoder_preload_ring_bytes, encode_image_device, image_vae_manifest,
};

impl<T: DeviceRepr + Copy> Linear<T> {
    fn load(
        load: &mut impl FnMut(&str, usize) -> Result<Tensor<T, 1>>,
        base: &str,
        out: usize,
        input: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight: {
                let data = load(&format!("{base}.weight"), out * input)?;
                unsafe {
                    Tensor::new(
                        data.ptr,
                        [out as u32, input as u32],
                        [input as u64, 1],
                        data.span_bytes,
                    )?
                }
            },
            bias: load(&format!("{base}.bias"), out)?,
        })
    }
}

struct Linear<T> {
    weight: Tensor<T, 2>,
    bias: Tensor<T, 1>,
}

struct DecoderBlock<T> {
    q: Linear<T>,
    k: Linear<T>,
    v: Linear<T>,
    out: Linear<T>,
    ff_in: Linear<T>,
    ff_out: Linear<T>,
    norm1: Tensor<f32, 1>,
    norm2: Tensor<f32, 1>,
    scale1: Tensor<f32, 1>,
    scale2: Tensor<f32, 1>,
}

struct VaeKernels {
    video_stitch: CudaFunction,
    latent_rows: CudaFunction,
    rgb: CudaFunction,
    stitch: CudaFunction,
    append: CudaFunction,
    rms: CudaFunction,
    head_pack: CudaFunction,
    norm_out: CudaFunction,
    residual: CudaFunction,
    residual_rms: CudaFunction,
    patches: CudaFunction,
    swiglu: CudaFunction,
    vision: Arc<CudaModule>,
    common: Arc<CudaModule>,
    act: Arc<CudaModule>,
    fp16_store: bool,
}

pub(crate) struct VideoDecoder {
    spec: VaeSpec,
    post_quant: Linear<bf16>,
    proj_in: Linear<bf16>,
    registers: Tensor<bf16, 1>,
    norm_out: (Tensor<f32, 1>, Tensor<f32, 1>),
    proj_out: Linear<bf16>,
    blocks: Vec<DecoderBlock<bf16>>,
    tier: Option<std::cell::RefCell<DenseTier>>,
    _weights: Vec<CudaSlice<u8>>,
    kernels: VaeKernels,
    #[cfg(test)]
    prefix_only: bool,
}

impl Linear<bf16> {
    fn bind(&self, blas: &mut Blas, rows: usize) -> Result<()> {
        blas.prepare_biased(
            u32::try_from(rows)?,
            self.weight.shape[0],
            self.weight.shape[1],
            self.bias,
            LinearBiasMode::BeforeOutputRound,
        )
    }

    fn apply(&self, blas: &Blas, x: Tensor<bf16, 2>, y: Tensor<bf16, 2>) -> Result<()> {
        blas.linear_biased(
            self.weight,
            self.bias,
            x,
            &mut TensorMut(y),
            LinearBiasMode::BeforeOutputRound,
        )
    }
}

fn decoder_weight_width(name: &str) -> usize {
    if crate::models::minimax_h3::decoder_weight_is_raw_f32(name) {
        4
    } else {
        2
    }
}

fn decoder_cast(arch: &crate::backend::setup::DeviceArchitecture, name: &str) -> super::FillCast {
    use crate::models::minimax_h3::DecoderNarrow;
    match arch.decoder_weight_narrow(name) {
        DecoderNarrow::RawF32 => super::FillCast::Raw,
        DecoderNarrow::F32ToBf16 => super::FillCast::F32ToBf16,
        DecoderNarrow::F32ToFp16 => super::FillCast::F32ToFp16,
    }
}

fn fp16_store(
    enabled: bool,
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    tensor: &'static str,
    body: impl FnOnce() -> Result<()>,
) -> Result<()> {
    super::prepare_fp16_store_at(enabled, s, module, tensor)?;
    body()?;
    super::finish_fp16_store_at(enabled, s, module, tensor)
}

fn decoder_tensor_bytes(manifest: &TensorManifest, name: &str) -> usize {
    manifest.entries[name].bytes / 4 * decoder_weight_width(name)
}

pub(super) fn decoder_weight_bytes(manifest: &TensorManifest) -> usize {
    manifest
        .entries
        .keys()
        .filter(|name| name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
        .map(|name| decoder_tensor_bytes(manifest, name))
        .sum()
}

fn read_decoder_weight_chunk(
    source: &mut EntryReader,
    manifest: &TensorManifest,
    name: &str,
    destination_offset: usize,
    dst: &mut [u8],
    arch: &crate::backend::setup::DeviceArchitecture,
) -> Result<()> {
    let width = decoder_weight_width(name);
    ensure!(
        dst.len().is_multiple_of(width),
        "video weight {name} chunk alignment"
    );
    let src = source.read_range(
        name,
        &manifest.entries[name],
        destination_offset / width * 4,
        dst.len() / width * 4,
    )?;
    if width == 4 {
        ensure!(
            <f32 as Element>::finite(src),
            "nonfinite video weight {name}"
        );
        dst.copy_from_slice(src);
    } else {
        let fp16 = matches!(
            arch.decoder_weight_narrow(name),
            crate::models::minimax_h3::DecoderNarrow::F32ToFp16
        );
        crate::format::tensors::narrow_f32_weight_bytes(name, src, dst, fp16)?;
    }
    Ok(())
}

struct DecoderWeightLoad<'a> {
    manifest: &'a TensorManifest,
    arch: crate::backend::setup::DeviceArchitecture,
    reader: EntryReader,
    dense: Option<DenseTier>,
    offsets: std::collections::BTreeMap<String, (usize, usize)>,
    consumed: std::collections::BTreeSet<String>,
    storage: Vec<CudaSlice<u8>>,
    staging: Vec<u8>,
    resident: std::collections::BTreeMap<String, u64>,
}

impl<'a> DecoderWeightLoad<'a> {
    fn new(
        dir: &Path,
        manifest: &'a TensorManifest,
        arch: crate::backend::setup::DeviceArchitecture,
    ) -> Self {
        Self {
            manifest,
            arch,
            reader: EntryReader::new(dir),
            dense: None,
            offsets: Default::default(),
            consumed: Default::default(),
            storage: Vec::new(),
            staging: vec![0; 16 << 20],
            resident: Default::default(),
        }
    }

    /// Preloads every resident decoder tensor (no pinned offset) through a bounded pinned
    /// ring: fill workers read and narrow a tensor into a free slot, this thread uploads
    /// the slot on the upload stream and returns it after its event. The ring holds
    /// `in_flight` slots of the largest tensor; a host budget that denies it keeps the
    /// serial chunked staging in [`DecoderWeightLoad::tensor`]. Nothing is retried.
    fn preload_resident(
        &mut self,
        d: &Device,
        component: &'static str,
        budget: &super::H3Budget,
    ) -> Result<()> {
        self.preload_resident_from(d, component, &mut None, budget)
    }

    /// `hoist` sources every resident tensor from the arena instead of the ring.
    fn preload_resident_from(
        &mut self,
        d: &Device,
        component: &'static str,
        hoist: &mut Option<&mut VaeHoist>,
        budget: &super::H3Budget,
    ) -> Result<()> {
        if let Some(hoist) = hoist.as_deref_mut() {
            let names: Vec<String> = self
                .manifest
                .entries
                .keys()
                .filter(|name| {
                    (name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
                        && !self.offsets.contains_key(*name)
                })
                .cloned()
                .collect();
            for name in &names {
                let entry = &self.manifest.entries[name.as_str()];
                let bytes = decoder_tensor_bytes(self.manifest, name);
                let (at, hoisted) = hoist.windows[name.as_str()];
                ensure!(
                    hoisted == bytes && at + bytes <= hoist.arena.len(),
                    "video hoist window for {name}"
                );
                super::resident_raw_finite(
                    name,
                    entry,
                    decoder_cast(&self.arch, name),
                    &hoist.arena[at..at + bytes],
                )?;
                let buffer = unsafe { d.upload.alloc::<u8>(bytes)? };
                let ptr = buffer.device_ptr(&d.upload).0;
                unsafe {
                    super::super::super::copy::htod_async(
                        ptr,
                        &hoist.arena[at..at + bytes],
                        &d.upload,
                    )?;
                }
                self.resident.insert(name.clone(), ptr);
                self.storage.push(buffer);
            }
            d.upload.synchronize()?;
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "{}",
                    serde_json::json!({"h3_fill_schedule": {
                        "component": component, "decision": "hoisted",
                        "requests": names.len()}})
                );
            }
            return Ok(());
        }
        let names: Vec<(String, usize)> = self
            .manifest
            .entries
            .iter()
            .filter(|(name, _)| {
                (name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
                    && !self.offsets.contains_key(*name)
            })
            .map(|(name, _)| (name.clone(), decoder_tensor_bytes(self.manifest, name)))
            .collect();
        if names.is_empty() {
            return Ok(());
        }
        let dir = self.reader.dir.clone();
        let mut specs = Vec::with_capacity(names.len());
        let mut shards = std::collections::BTreeSet::new();
        for (name, _) in &names {
            let entry = &self.manifest.entries[name.as_str()];
            shards.insert(entry.shard.as_str());
            specs.push(super::ResidentRingSpec {
                src_bytes: entry.bytes,
                cast: decoder_cast(&self.arch, name),
            });
        }
        let plan = super::plan_resident_ring(component, &dir, &specs, shards.len(), budget)?;
        if !plan.ring {
            return Ok(());
        }
        let mut requests = Vec::with_capacity(names.len());
        for (name, bytes) in &names {
            let entry = &self.manifest.entries[name.as_str()];
            let buffer = unsafe { d.upload.alloc::<u8>(*bytes)? };
            let ptr = buffer.device_ptr(&d.upload).0;
            self.resident.insert(name.clone(), ptr);
            self.storage.push(buffer);
            requests.push(super::ResidentRingRequest {
                name: name.clone(),
                entry: entry.clone(),
                destination: ptr,
                dest_len: *bytes,
                cast: decoder_cast(&self.arch, name),
            });
        }
        super::run_resident_ring(d, &dir, &requests, &plan)
    }

    /// `runtime` names the directory that holds the record of `dir`'s reader count. `hoist` sources
    /// every resident tensor from the arena instead of the ring.
    fn with_plan(
        component: &'static str,
        device: &Device,
        spec: &VaeSpec,
        dir: &Path,
        manifest: &'a TensorManifest,
        (plan, budget, runtime): (
            crate::generate::prefill::DensePlacement,
            &super::H3Budget,
            Option<&Path>,
        ),
        hoist: &mut Option<&mut VaeHoist>,
    ) -> Result<Self> {
        let mut loader = DecoderWeightLoad::new(dir, manifest, device.info.arch.clone());
        if plan.slot_bytes > 0 {
            let order = decoder_layer_names(manifest, spec.layers);
            let slots = plan.slots.clone();
            let workers = crate::backend::cuda::weights::disk_read::dense_supply_workers(
                dir, manifest, runtime,
            )?
            .workers;
            let mut dense = DenseStreaming::with_f32_cast(
                dir,
                manifest,
                plan,
                device,
                &order,
                |name| decoder_weight_width(name) == 2,
                (None, workers),
            )?;
            let mut requests = Vec::new();
            let mut checks = Vec::new();
            let mut largest = 0usize;
            for (layer, names) in order
                .iter()
                .enumerate()
                .filter(|(layer, _)| slots[*layer].is_some())
            {
                let mut pinned = dense.host_layer(layer)?;
                let (mut source, mut runtime) = (0, 0);
                for name in names {
                    let entry = &manifest.entries[name.as_str()];
                    let end = source + entry.bytes;
                    if let Some(bytes) = &mut pinned {
                        requests.push(OwnedRead::new(
                            name,
                            entry,
                            unsafe { bytes.as_mut_ptr().add(source) },
                            entry.bytes,
                            FillCast::Raw,
                        ));
                        checks.push(FillCheck::finite(
                            layer,
                            name,
                            entry.dtype,
                            source,
                            entry.bytes,
                        ));
                        largest = largest.max(entry.bytes);
                    }
                    loader.offsets.insert(name.clone(), (layer, runtime));
                    source = end;
                    runtime += decoder_tensor_bytes(manifest, name);
                }
                ensure!(
                    pinned.is_none_or(|pinned| pinned.len() == source),
                    "{component} pinned layer byte count"
                );
            }
            let slot_bytes = dense.plan.slot_bytes;
            let slot_count = slots.iter().flatten().copied().max().map_or(0, |i| i + 1);
            loader.dense = Some(DenseTier::schedule(
                component,
                dense,
                dir,
                requests,
                checks,
                (slot_count, slot_bytes, largest),
                budget,
            )?);
        }
        loader.preload_resident_from(device, component, hoist, budget)?;
        Ok(loader)
    }

    fn tensor<T: Element + Copy>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        count: usize,
    ) -> Result<Tensor<T, 1>> {
        use safetensors::Dtype;
        let entry = self
            .manifest
            .entries
            .get(name)
            .with_context(|| format!("video weight {name} missing"))?;
        let width = decoder_weight_width(name);
        ensure!(
            self.consumed.insert(name.to_owned())
                && entry.dtype == Dtype::F32
                && entry.quant.is_none()
                && entry.bytes == 4 * count
                && T::DTYPE == if width == 4 { Dtype::F32 } else { Dtype::BF16 },
            "invalid source or runtime dtype for video weight {name}"
        );
        let bytes = count * width;
        let ptr = if let Some(&(layer, offset)) = self.offsets.get(name) {
            self.dense
                .as_ref()
                .context("video pinned tensor lacks stream binding")?
                .dense
                .pointer(layer, offset, bytes)?
        } else if let Some(ptr) = self.resident.get(name) {
            *ptr
        } else {
            let buffer = unsafe { s.alloc::<u8>(bytes)? };
            let ptr = {
                let (ptr, _record) = buffer.device_ptr(s);
                let chunk = self.staging.len();
                for offset in (0..bytes).step_by(chunk) {
                    let end = (offset + chunk).min(bytes);
                    let dst = &mut self.staging[..end - offset];
                    read_decoder_weight_chunk(
                        &mut self.reader,
                        self.manifest,
                        name,
                        offset,
                        dst,
                        &self.arch,
                    )?;
                    unsafe {
                        super::super::super::copy::htod_async(ptr + offset as u64, dst, s)?;
                    }
                }
                ptr
            };
            self.storage.push(buffer);
            ptr
        };
        ensure!(
            ptr.is_multiple_of(16),
            "video weight {name} pointer alignment"
        );
        unsafe { Tensor::new(ptr, [u32::try_from(count)?], [1], bytes as u64) }
    }

    fn linear(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        out: usize,
        input: usize,
    ) -> Result<Linear<bf16>> {
        Linear::load(
            &mut |name, count| self.tensor(s, name, count),
            name,
            out,
            input,
        )
    }
}

/// The video VAE weights read and narrowed beside the DiT compute: a pageable arena of
/// runtime-form windows plus the fill thread that produces it. No H2D happens before the
/// DiT drops; `video_weight_load` joins the thread before its first byte leaves the arena.
pub(super) struct VaeHoist {
    arena: Vec<u8>,
    windows: std::collections::BTreeMap<String, (usize, usize)>,
    fill: Option<super::PendingFill>,
}

impl VaeHoist {
    pub(super) fn arena_bytes(&self) -> usize {
        self.arena.len()
    }

    /// Joins the fill; a failed read propagates the reader's error text.
    fn join(&mut self) -> Result<()> {
        if let Some(fill) = self.fill.as_mut() {
            fill.join_fill()?;
            self.fill = None;
        }
        Ok(())
    }
}

impl Drop for VaeHoist {
    fn drop(&mut self) {
        self.join().ok();
    }
}

/// Validates one hoisted pinned window (the loader's finite checks) and copies it into the
/// dense pinned tier.
fn hoisted_pinned_window(
    arch: &crate::backend::setup::DeviceArchitecture,
    name: &str,
    entry: &TensorEntry,
    hoisted: &[u8],
    pinned: &mut [u8],
) -> Result<()> {
    super::resident_raw_finite(name, entry, decoder_cast(arch, name), hoisted)?;
    ensure!(
        pinned.len() == hoisted.len(),
        "video hoist pinned window for {name}"
    );
    pinned.copy_from_slice(hoisted);
    Ok(())
}

/// Hoist admission against remaining spendable host budget (`host_reserve` already deducted):
/// the arena stays live while decode sizes its pinned tier, so both must fit in `host_remaining`.
pub(super) fn hoist_fits(host_remaining: usize, total: usize) -> Result<bool> {
    Ok(host_remaining
        >= total
            .checked_mul(2)
            .context("video hoist admission overflow")?)
}

/// Reads and narrows every video VAE decoder tensor into a pageable arena on a background
/// fill thread when the DiT has no disk tier (`!disk_tier`) and `budget.host_remaining` holds
/// both the arena and the decoder's pinned tier. Charges `arena_bytes` to `budget`.
pub(super) fn hoist_video_vae(
    model: &Path,
    disk_tier: bool,
    arch: &crate::backend::setup::DeviceArchitecture,
    budget: &mut super::H3Budget,
) -> Result<Option<VaeHoist>> {
    let dir = model.join("vae");
    let spec = VaeSpec::read(model)?;
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_vae_manifest(&spec)?;
    let names: Vec<&String> = manifest
        .entries
        .keys()
        .filter(|name| name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
        .collect();
    let mut windows = std::collections::BTreeMap::new();
    let mut requests = Vec::new();
    let mut arena = Vec::new();
    let mut total = 0usize;
    for name in &names {
        let entry = &manifest.entries[name.as_str()];
        let bytes = decoder_tensor_bytes(&manifest, name);
        ensure!(total.is_multiple_of(16), "video hoist weight alignment");
        windows.insert((*name).clone(), (total, bytes));
        let cast = decoder_cast(arch, name);
        requests.push(OwnedRead::new(
            name,
            entry,
            std::ptr::null_mut(),
            bytes,
            cast,
        ));
        total += bytes;
    }
    let reason = if disk_tier { "skip:disk-tier" } else { "" };
    let fits = hoist_fits(budget.host_remaining, total)?;
    let decision = if !reason.is_empty() {
        reason
    } else if fits {
        "hoist"
    } else {
        "skip:host-budget"
    };
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_fill_schedule": {
                "component": "video-vae-hoist", "decision": decision,
                "arena_bytes": total, "requests": requests.len(),
                "host_remaining_bytes": budget.host_remaining, "host_reserve_bytes": budget.host_reserve}})
        );
    }
    if decision != "hoist" {
        return Ok(None);
    }
    budget.charge_host("video_vae_hoist", total)?;
    arena.resize(total, 0);
    let mut filled: Vec<OwnedRead> = Vec::with_capacity(requests.len());
    for mut request in requests {
        let (at, bytes) = windows[request.name()];
        request = OwnedRead::new(
            request.name(),
            request.entry(),
            unsafe { arena.as_mut_ptr().add(at) },
            bytes,
            request.cast(),
        );
        filled.push(request);
    }
    let (_, _, bounce) = super::fill_bounce_bound(&filled)?;
    let fill = super::PendingFill::spawn(&dir, filled, super::FillBounce::reserve(bounce))?;
    Ok(Some(VaeHoist {
        arena,
        windows,
        fill: Some(fill),
    }))
}

/// The weight plan of the video decoder over blocks of `sizes` device bytes, published as
/// `source` bytes a block with `largest_source` the largest published tensor, beside
/// `device_budget` free bytes. A derived placement keeps the blocks that fit and streams the rest;
/// a forced stream keeps two block slots. Two pools pin the streamed blocks in host memory, and no
/// block stays on disk. One pool holds no host tier: a derived placement still refuses disk
/// bytes, a forced stream takes its blocks from the disk tier, holds the staging of its readers
/// (`supply_workers` at most, one a streamed block: a slot of the largest published block and a
/// bounce buffer of the largest published tensor each) out of the device budget beside the two
/// slots, and returns that staging as the host charge. Returns the plan and the host bytes it
/// charges.
fn video_weight_plan(
    (sizes, source, largest_source, mode, device_budget, supply_workers): (
        &[usize],
        &[usize],
        usize,
        super::Placement,
        usize,
        usize,
    ),
    budget: &super::H3Budget,
) -> Result<(crate::generate::prefill::DensePlacement, usize)> {
    use crate::generate::prefill::DensePlacement;
    ensure!(
        source.len() == sizes.len(),
        "video VAE source and device block counts differ"
    );
    let largest = *sizes.iter().max().context("video VAE has no blocks")?;
    let free = device_budget;
    let mut device_budget = device_budget;
    if mode != super::Placement::Derived {
        let slots = 2 * largest;
        ensure!(
            slots <= device_budget,
            "video BF16 stream slots exceed device budget"
        );
        device_budget = slots;
    }
    let host = if budget.unified_pool || sizes.iter().sum::<usize>() <= device_budget {
        0
    } else {
        budget.host_remaining
    };
    let plan = DensePlacement::new(sizes, Some(sizes), device_budget, host)?;
    let disk = mode != super::Placement::Derived && budget.unified_pool;
    ensure!(
        disk || plan.disk_bytes == 0,
        "video BF16 pinned layer plan exceeds host budget"
    );
    ensure!(
        mode == super::Placement::Derived || plan.resident_bytes == 0,
        "forced streamed video decoder retained blocks"
    );
    let host_bytes = if disk {
        let slot = plan
            .slots
            .iter()
            .zip(&plan.host)
            .zip(source)
            .filter(|((slot, host), _)| slot.is_some() && !**host)
            .map(|(_, &bytes)| bytes)
            .max()
            .context("video VAE stream holds no disk block")?;
        let staging =
            super::placement::dense_host_charge(&plan, (largest_source, supply_workers, slot))?;
        let held = plan
            .resident_bytes
            .checked_add(2 * plan.slot_bytes)
            .and_then(|bytes| bytes.checked_add(staging))
            .context("video VAE device weight charge overflow")?;
        ensure!(
            held <= free,
            "video BF16 stream slots and supply staging exceed device budget"
        );
        staging
    } else {
        plan.host_bytes
    };
    Ok((plan, host_bytes))
}

fn video_weight_load<'a>(
    d: &Device,
    spec: &VaeSpec,
    dir: &Path,
    manifest: &'a TensorManifest,
    (future, mode): (usize, super::Placement),
    hoist: &mut Option<&mut VaeHoist>,
    budget: &mut super::H3Budget,
) -> Result<DecoderWeightLoad<'a>> {
    if let Some(hoist) = hoist.as_deref_mut() {
        hoist.join()?;
    }
    let mut order = vec![Vec::new(); spec.layers];
    let mut sizes = vec![0; spec.layers];
    let mut fixed_norm1 = 0usize;
    for (name, entry) in manifest
        .entries
        .iter()
        .filter(|(name, _)| name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
    {
        ensure!(
            entry.dtype == safetensors::Dtype::F32
                && entry.quant.is_none()
                && entry.bytes.is_multiple_of(4),
            "video decoder weight {name} is not published F32"
        );
        if let Some(rest) = name.strip_prefix("decoder.transformer_blocks.") {
            let (layer, field) = rest.split_once('.').context("video block role")?;
            let layer = layer.parse::<usize>()?;
            let dst = order.get_mut(layer).context("video block index")?;
            if field == DECODER_RESIDENT_BLOCK_WEIGHT {
                fixed_norm1 += 1;
                continue;
            }
            dst.push(name);
            sizes[layer] += decoder_tensor_bytes(manifest, name);
        }
    }
    ensure!(
        fixed_norm1 == spec.layers && order.iter().all(|names| names.len() == 15),
        "video block weight inventory"
    );
    let weights = decoder_weight_bytes(manifest);
    let fixed = weights - sizes.iter().sum::<usize>();
    let pending = fixed
        .checked_add(future)
        .context("video VAE weight pending overflow")?;
    let device_budget = budget.device_available_after("video_vae_weights", pending)?;
    let supply_workers = if mode != super::Placement::Derived && budget.unified_pool {
        crate::backend::cuda::weights::disk_read::dense_supply_workers(dir, manifest, None)?.workers
    } else {
        0
    };
    let ([_, source], _, largest_source) = decoder_layer_sizes(manifest, spec.layers);
    let (plan, host_bytes) = video_weight_plan(
        (
            &sizes,
            &source,
            largest_source,
            mode,
            device_budget,
            supply_workers,
        ),
        budget,
    )?;
    let device_used = fixed
        .checked_add(plan.resident_bytes)
        .and_then(|n| n.checked_add(2 * plan.slot_bytes))
        .context("video VAE device weight charge overflow")?;
    budget.charge_device("video_vae_weights", device_used)?;
    if host_bytes > 0 {
        if budget.unified_pool {
            budget.require_device("video_vae_weights", host_bytes)?;
        }
        budget.charge_host(
            if plan.disk_bytes > 0 {
                "video_vae_supply"
            } else {
                "video_vae_pinned"
            },
            host_bytes,
        )?;
    }
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"video_vae_precision_placement": {
                "weight_bytes":weights,"fixed_bytes":fixed,"resident_block_bytes":plan.resident_bytes,
                "slot_bytes":2*plan.slot_bytes,"pinned_bytes":plan.host_bytes,"future_bytes":future,
                "disk_bytes":plan.disk_bytes,"supply_bytes":host_bytes - plan.host_bytes,
                "device_remaining_bytes":budget.device_remaining,"total_bytes":budget.device_total,
                "reserve_bytes":budget.device_reserve,"dtype":"BF16/F32"
            }})
        );
    }
    if plan.disk_bytes > 0 {
        return DecoderWeightLoad::with_plan(
            "video-vae",
            d,
            spec,
            dir,
            manifest,
            (plan, budget, None),
            hoist,
        );
    }
    let mut loader = DecoderWeightLoad::new(dir, manifest, d.info.arch.clone());
    if plan.slot_bytes > 0 {
        let slot_count = plan
            .slots
            .iter()
            .flatten()
            .copied()
            .max()
            .map_or(0, |index| index + 1);
        let mut dense = DenseStreaming::new_preloaded(dir, plan, d, &sizes)?;
        let mut requests = Vec::new();
        let mut checks = Vec::new();
        let mut largest = 0usize;
        for (layer, names) in order.iter().enumerate() {
            if let Some(pinned) = dense.host_layer(layer)? {
                let mut offset = 0;
                for name in names {
                    let bytes = decoder_tensor_bytes(manifest, name);
                    let entry = &manifest.entries[name.as_str()];
                    ensure!(offset % 16 == 0, "video pinned weight alignment");
                    loader.offsets.insert((*name).clone(), (layer, offset));
                    let cast = decoder_cast(&loader.arch, name);
                    requests.push(OwnedRead::new(
                        name,
                        entry,
                        unsafe { pinned.as_mut_ptr().add(offset) },
                        bytes,
                        cast,
                    ));
                    checks.push(FillCheck::finite(
                        layer,
                        name,
                        super::fill_element_dtype(cast, entry.dtype),
                        offset,
                        bytes,
                    ));
                    largest = largest.max(bytes);
                    offset += bytes;
                }
                ensure!(offset == pinned.len(), "video pinned layer byte count");
            }
        }
        if hoist.is_some() {
            let source = hoist.as_deref_mut().expect("checked");
            for (layer, names) in order.iter().enumerate() {
                if let Some(pinned) = dense.host_layer(layer)? {
                    let mut offset = 0;
                    for name in names {
                        let bytes = decoder_tensor_bytes(manifest, name);
                        ensure!(offset % 16 == 0, "video pinned weight alignment");
                        loader.offsets.insert((*name).clone(), (layer, offset));
                        let (at, hoisted) = source.windows[name.as_str()];
                        ensure!(
                            hoisted == bytes && at + bytes <= source.arena.len(),
                            "video hoist window for {name}"
                        );
                        hoisted_pinned_window(
                            &loader.arch,
                            name,
                            &manifest.entries[name.as_str()],
                            &source.arena[at..at + bytes],
                            &mut pinned[offset..offset + bytes],
                        )?;
                        offset += bytes;
                    }
                    ensure!(offset == pinned.len(), "video pinned layer byte count");
                }
            }
            loader.dense = Some(DenseTier { fill: None, dense });
            loader.preload_resident_from(d, "video-vae", hoist, budget)?;
            return Ok(loader);
        }
        let slot_bytes = dense.plan.slot_bytes;
        loader.dense = Some(DenseTier::schedule(
            "video-vae",
            dense,
            dir,
            requests,
            checks,
            (slot_count, slot_bytes, largest),
            budget,
        )?);
    }
    loader.preload_resident_from(d, "video-vae", hoist, budget)?;
    Ok(loader)
}

impl VideoDecoder {
    pub(crate) fn new(
        d: &Device,
        spec: &VaeSpec,
        dir: &Path,
        manifest: &TensorManifest,
        placement: (usize, super::Placement),
        mut hoist: Option<&mut VaeHoist>,
        budget: &mut super::H3Budget,
    ) -> Result<Self> {
        Self::from_weights(
            d,
            spec,
            video_weight_load(d, spec, dir, manifest, placement, &mut hoist, budget)?,
        )
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(super) fn with_plan(
        device: &Device,
        (spec, dir, manifest): (&VaeSpec, &Path, &TensorManifest),
        plan: crate::generate::prefill::DensePlacement,
        budget: &super::H3Budget,
        runtime: &Path,
    ) -> Result<Self> {
        let weights = DecoderWeightLoad::with_plan(
            "video-vae",
            device,
            spec,
            dir,
            manifest,
            (plan, budget, Some(runtime)),
            &mut None,
        )?;
        Self::from_weights(device, spec, weights)
    }

    fn from_weights(d: &Device, spec: &VaeSpec, mut load: DecoderWeightLoad<'_>) -> Result<Self> {
        let vision = cubin::module(&d.ctx, "vision_ops")?;
        let common = cubin::module(&d.ctx, "q38_common")?;
        let act = cubin::module(&d.ctx, "act")?;
        let vision_mod = Arc::clone(&vision);
        let common_mod = Arc::clone(&common);
        let act_mod = Arc::clone(&act);
        let s = &d.stream;
        let manifest = load.manifest;
        ensure!(
            spec.dim <= 2048,
            "VAE decoder dim {} exceeds residual RMSNorm limit",
            spec.dim
        );
        let (dim, latent, ffn) = (spec.dim, spec.latent_channels, spec.ffn);
        let post_quant = load.linear(s, "post_quant_conv", latent, latent)?;
        let proj_in = load.linear(s, "decoder.proj_in", dim, latent)?;
        let registers = load.tensor(s, "decoder.register_tokens", spec.registers * dim)?;
        let norm_out = (
            load.tensor(s, "decoder.norm_out.weight", dim)?,
            load.tensor(s, "decoder.norm_out.bias", dim)?,
        );
        let proj_out = load.linear(s, "decoder.proj_out", spec.patch_width(), dim)?;
        let mut blocks = Vec::with_capacity(spec.layers);
        for layer in 0..spec.layers {
            let b = format!("decoder.transformer_blocks.{layer}");
            blocks.push(DecoderBlock {
                q: load.linear(s, &format!("{b}.attn.to_q"), dim, dim)?,
                k: load.linear(s, &format!("{b}.attn.to_k"), dim, dim)?,
                v: load.linear(s, &format!("{b}.attn.to_v"), dim, dim)?,
                out: load.linear(s, &format!("{b}.attn.to_out.0"), dim, dim)?,
                ff_in: load.linear(s, &format!("{b}.ff.net.0.proj"), 2 * ffn, dim)?,
                ff_out: load.linear(s, &format!("{b}.ff.net.2"), dim, ffn)?,
                norm1: load.tensor(s, &format!("{b}.norm1.weight"), dim)?,
                norm2: load.tensor(s, &format!("{b}.norm2.weight"), dim)?,
                scale1: load.tensor(s, &format!("{b}.scale1"), dim)?,
                scale2: load.tensor(s, &format!("{b}.scale2"), dim)?,
            });
        }
        ensure!(
            load.consumed.len()
                == manifest
                    .entries
                    .keys()
                    .filter(|n| { n.starts_with("decoder.") || n.starts_with("post_quant_conv.") })
                    .count(),
            "VAE decoder tensor inventory mismatch"
        );
        ensure!(
            spec.head_dim <= 64
                && spec.head_dim.is_multiple_of(2)
                && spec.rope_dims.is_multiple_of(2),
            "rms_rotary_pack_qkv_lanes_bf16 takes an even head_dim of at most 64 and even rotary dims, not {} and {}",
            spec.head_dim,
            spec.rope_dims
        );
        Ok(Self {
            spec: spec.clone(),
            post_quant,
            proj_in,
            registers,
            norm_out,
            proj_out,
            blocks,
            tier: load.dense.map(std::cell::RefCell::new),
            _weights: load.storage,
            kernels: VaeKernels {
                video_stitch: vision.load_function("video_tile_stitch_bf16")?,
                latent_rows: vision.load_function("latent_rows_bf16")?,
                rgb: vision.load_function("planar_bf16_to_rgb_u8")?,
                stitch: vision.load_function("tile_stitch_bf16")?,
                append: vision.load_function("append_register_rows_bf16_to_f32")?,
                rms: vision.load_function("vision_rms_scale_f32")?,
                head_pack: vision.load_function("rms_rotary_pack_qkv_lanes_bf16")?,
                norm_out: common.load_function("layer_norm_f32_to_bf16")?,
                residual: vision.load_function("scaled_residual_f32")?,
                residual_rms: vision.load_function("scaled_residual_rms_f32")?,
                patches: vision.load_function("unpatchify_bf16")?,
                swiglu: act.load_function("silu_mul")?,
                vision: vision_mod,
                common: common_mod,
                act: act_mod,
                fp16_store: d.info.arch.fp16_stored_half(),
            },
            #[cfg(test)]
            prefix_only: false,
        })
    }

    pub(crate) fn rgb(
        &self,
        d: &Device,
        decoded: &CudaSlice<bf16>,
        shape: (usize, usize, usize),
        budget: &super::H3Budget,
    ) -> Result<CudaSlice<u8>> {
        let count = shape
            .0
            .checked_mul(shape.2)
            .and_then(|n| n.checked_mul(3))
            .context("RGB output overflow")?;
        budget.require_device("video_rgb_output", count)?;
        let output = unsafe { d.stream.alloc::<u8>(count)? };
        self.rgb_into(d, decoded, &output, shape)?;
        Ok(output)
    }

    pub(super) fn rgb_into(
        &self,
        d: &Device,
        decoded: &CudaSlice<bf16>,
        output: &impl DevicePtr<u8>,
        shape: (usize, usize, usize),
    ) -> Result<()> {
        planar_f32_to_rgb_u8(
            d,
            &self.kernels.rgb,
            decoded,
            output,
            shape,
            (
                VAE_PIXEL_MEAN.map(|v| v as f32),
                VAE_PIXEL_STD.map(|v| v as f32),
            ),
        )
    }

    pub(crate) fn work(
        &self,
        d: &Device,
        tiles: &VaeTiles,
        shape: (usize, usize, usize),
        budget: &mut super::H3Budget,
    ) -> Result<TileWork> {
        let spec = &self.spec;
        let tile = (
            spec.chunk_latents() + spec.overlap_latents(),
            tiles.height / spec.spatial_ratio,
            tiles.width / spec.spatial_ratio,
        );
        let plan = DecodePlan::new(spec, shape.0)?;
        let total_frames = plan.chunks
            * (spec.chunk_latents() * spec.temporal_ratio - spec.frame_pre_padding())
            + tile.0 * spec.temporal_ratio
            - spec.chunk_latents() * spec.temporal_ratio
            - spec.frame_pre_padding();
        let canvas = (shape.1 * spec.spatial_ratio, shape.2 * spec.spatial_ratio);
        let mandatory = decode_bytes(spec, tiles)?
            + 2 * spec.out_channels * total_frames * canvas.0 * canvas.1
            + 2 * spec.latent_channels * shape.0 * shape.1 * shape.2;
        let work_budget = budget.device_available_after("video_vae_work", mandatory)?;
        let cap = Self::work_batch_cap(d, spec, tile, tiles.count())?;
        let (batch, bytes) = Self::work_batch(spec, tile, tiles.count(), cap, work_budget)?;
        budget.charge_device("video_vae_work", bytes)?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"video_vae_bf16_plan":{
            "linear_batch":batch,"attention_batch":batch,"work_bytes":bytes,"future_bytes":mandatory,"budget":work_budget}})
            );
        }
        TileWork::new(&d.stream, spec, tile, (batch, tiles.count()))
    }

    pub(super) fn work_batch(
        spec: &VaeSpec,
        tile: (usize, usize, usize),
        slots: usize,
        cap: usize,
        budget: usize,
    ) -> Result<(usize, usize)> {
        ensure!(cap > 0, "video BF16 decoder launch limits exclude one tile");
        for batch in (1..=cap).rev() {
            let bytes = TileWork::batch_bytes(spec, tile, batch, slots)?;
            if bytes <= budget {
                return Ok((batch, bytes));
            }
        }
        anyhow::bail!(
            "video BF16 decoder needs {} bytes for one tile; budget {budget}",
            TileWork::batch_bytes(spec, tile, 1, slots)?
        )
    }

    pub(super) fn work_batch_cap(
        d: &Device,
        spec: &VaeSpec,
        tile: (usize, usize, usize),
        slots: usize,
    ) -> Result<usize> {
        let tokens = tile.0 * tile.1 * tile.2 + spec.registers + 1;
        let [grid_x, _, grid_z] = crate::backend::cuda::max_grid_dim(&d.ctx)?;
        let (grid_x, grid_z) = (grid_x as usize, grid_z as usize);
        Ok(slots
            .min(grid_z)
            .min(grid_x / (2 * tokens * spec.heads))
            .min(i32::MAX as usize / (tokens * spec.ffn)))
    }

    pub(crate) fn bind(&self, blas: &mut Blas, work: &TileWork) -> Result<()> {
        self.bind_groups(blas, work, work.batch)
    }

    pub(super) fn bind_groups(&self, blas: &mut Blas, work: &TileWork, cap: usize) -> Result<()> {
        debug_assert!(work.batch <= cap);
        for &(active, _) in &work.attention {
            let mut bind = |linear: &Linear<bf16>, stride| {
                if let Some(result) = super::platform::bind_vae_group(
                    blas,
                    (work.batch, cap),
                    (active, stride),
                    linear.weight.shape,
                    linear.bias,
                ) {
                    return result;
                }
                linear.bind(blas, active * stride)
            };
            bind(&self.post_quant, work.patches)?;
            bind(&self.proj_in, work.patches)?;
            bind(&self.proj_out, work.tokens)?;
            for b in &self.blocks {
                for linear in [&b.q, &b.k, &b.v, &b.out, &b.ff_in, &b.ff_out] {
                    bind(linear, work.tokens)?;
                }
            }
        }
        Ok(())
    }

    fn block(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        w: &mut TileWork,
        (layer, active): (usize, usize),
        #[cfg(test)] observe: &mut impl FnMut(&str, ImageRows<'_>) -> Result<()>,
    ) -> Result<()> {
        let b = &self.blocks[layer];
        let spec = &self.spec;
        let rows = active * w.tokens;
        let dim = spec.dim;
        let n = rows * dim;
        let mat = |buffer| rows_view(buffer, s, 0, rows, dim, dim);
        let fp16 = self.kernels.fp16_store;
        let vision = Arc::clone(&self.kernels.vision);
        let act = Arc::clone(&self.kernels.act);
        let norm = |weight: Tensor<f32, 1>| -> Result<()> {
            fp16_store(fp16, s, &vision, "rms", || {
                unsafe {
                    s.launch_builder(&self.kernels.rms)
                        .arg(&pointer(&w.x, s))
                        .arg(&weight.ptr)
                        .arg(&1u32)
                        .arg(&0u64)
                        .arg(&pointer(&w.norm, s))
                        .arg(&(dim as u32))
                        .arg(&spec.norm_eps)
                        .launch(ops::grid(rows, 256))?;
                }
                Ok(())
            })
        };
        let residual = |scale: Tensor<f32, 1>| -> Result<()> {
            unsafe {
                s.launch_builder(&self.kernels.residual)
                    .arg(&pointer(&w.x, s))
                    .arg(&pointer(&w.o, s))
                    .arg(&scale.ptr)
                    .arg(&(n as u64))
                    .arg(&(dim as u32))
                    .launch(flat(n))?;
            }
            Ok(())
        };
        let residual_norm = |res_scale: Tensor<f32, 1>, norm_scale: Tensor<f32, 1>| -> Result<()> {
            fp16_store(fp16, s, &vision, "residual_rms", || {
                unsafe {
                    s.launch_builder(&self.kernels.residual_rms)
                        .arg(&pointer(&w.x, s))
                        .arg(&pointer(&w.o, s))
                        .arg(&res_scale.ptr)
                        .arg(&norm_scale.ptr)
                        .arg(&0u64)
                        .arg(&pointer(&w.norm, s))
                        .arg(&(dim as u32))
                        .arg(&spec.norm_eps)
                        .launch(ops::grid(rows, 256))?;
                }
                Ok(())
            })
        };
        if layer == 0 {
            norm(b.norm1)?;
        }
        for (j, linear) in [&b.q, &b.k, &b.v].into_iter().enumerate() {
            linear.apply(
                blas,
                mat(&w.norm)?,
                rows_view(&w.ff, s, j * n, rows, dim, dim)?,
            )?;
        }
        #[cfg(test)]
        if layer == 0 {
            observe("q0", (DecoderRows::Bf16(&w.ff), 0, w.tokens, dim))?;
            observe("k0", (DecoderRows::Bf16(&w.ff), n, w.tokens, dim))?;
        }
        fp16_store(fp16, s, &vision, "head_pack", || {
            unsafe {
                s.launch_builder(&self.kernels.head_pack)
                    .arg(&pointer(&w.ff, s))
                    .arg(&pointer(&w.rope, s))
                    .arg(&pointer(&w.q, s))
                    .arg(&pointer(&w.k, s))
                    .arg(&pointer(&w.v, s))
                    .arg(&(rows as u32))
                    .arg(&(w.tokens as u32))
                    .arg(&(spec.heads as u32))
                    .arg(&(spec.head_dim as u32))
                    .arg(&(spec.rope_dims as u32))
                    .arg(&spec.norm_eps)
                    .launch(ops::grid((rows * spec.heads).div_ceil(32), 256))?;
            }
            Ok(())
        })?;
        let (_, flash) = w
            .attention
            .iter_mut()
            .find(|(tiles, _)| *tiles == active)
            .context("video attention batch is outside setup")?;
        flash.run(
            &w.q,
            dim,
            &w.k,
            &w.v,
            &mut w.attn,
            Shape {
                rows,
                start: 0,
                q_heads: spec.heads,
                kv_heads: spec.heads,
                head_dim: spec.head_dim,
                capacity: rows,
                causal: false,
                window_left: None,
            },
        )?;
        b.out.apply(blas, mat(&w.attn)?, mat(&w.o)?)?;
        residual_norm(b.scale1, b.norm2)?;
        let f = spec.ffn;
        b.ff_in.apply(
            blas,
            mat(&w.norm)?,
            rows_view(&w.ff, s, 0, rows, 2 * f, 2 * f)?,
        )?;
        let (gu, y) = (pointer(&w.ff, s), pointer(&w.gated, s));
        fp16_store(fp16, s, &act, "swiglu", || {
            unsafe {
                s.launch_builder(&self.kernels.swiglu)
                    .arg(&gu)
                    .arg(&y)
                    .arg(&(rows as i32))
                    .arg(&(f as i32))
                    .arg(&3i32)
                    .launch(ops::silu_mul_grid(rows, f, gu, y)?)?;
            }
            Ok(())
        })?;
        b.ff_out
            .apply(blas, rows_view(&w.gated, s, 0, rows, f, f)?, mat(&w.o)?)?;
        if let Some(next) = self.blocks.get(layer + 1) {
            residual_norm(b.scale2, next.norm1)
        } else {
            residual(b.scale2)
        }
    }

    fn tile(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        w: &mut TileWork,
        z: &LatentVideo<'_>,
        (origins, first_frame): (&[(usize, usize)], usize),
        (raw, slot): (&CudaSlice<bf16>, usize),
    ) -> Result<()> {
        let spec = &self.spec;
        let active = origins.len();
        ensure!(active > 0 && active <= w.batch, "video tile batch capacity");
        ensure!(
            (slot + active) * w.pixels() <= raw.len(),
            "video raw tile capacity"
        );
        let p = w.patches;
        for (tile, &(row, col)) in origins.iter().enumerate() {
            ensure!(
                first_frame + w.frames <= z.frames
                    && row + w.height <= z.height
                    && col + w.width <= z.width,
                "video tile input capacity"
            );
            let target = pointer(&w.latent, s) + (2 * tile * p * spec.latent_channels) as u64;
            unsafe {
                s.launch_builder(&self.kernels.latent_rows)
                    .arg(&pointer(z.data, s))
                    .arg(&target)
                    .arg(&(spec.latent_channels as u32))
                    .arg(&(z.frames as u32))
                    .arg(&(z.height as u32))
                    .arg(&(z.width as u32))
                    .arg(&(first_frame as u32))
                    .arg(&(row as u32))
                    .arg(&(col as u32))
                    .arg(&(w.frames as u32))
                    .arg(&(w.height as u32))
                    .arg(&(w.width as u32))
                    .launch(flat(p * spec.latent_channels))?;
            }
        }
        self.project_tiles(
            (s, blas),
            w,
            active,
            (raw, slot),
            #[cfg(test)]
            |_, _| Ok(()),
        )
    }

    fn project_tiles(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        w: &mut TileWork,
        active: usize,
        (raw, slot): (&CudaSlice<bf16>, usize),
        #[cfg(test)] mut observe: impl FnMut(&str, ImageRows<'_>) -> Result<()>,
    ) -> Result<()> {
        let spec = &self.spec;
        let p = w.patches;
        let latent = |data| {
            rows_view(
                data,
                s,
                0,
                active * p,
                spec.latent_channels,
                spec.latent_channels,
            )
        };
        self.post_quant
            .apply(blas, latent(&w.latent)?, latent(&w.latent_q)?)?;
        self.proj_in.apply(
            blas,
            latent(&w.latent_q)?,
            rows_view(&w.o, s, 0, active * p, spec.dim, spec.dim)?,
        )?;
        #[cfg(test)]
        observe("proj_in", (DecoderRows::Bf16(&w.o), 0, p, spec.dim))?;
        #[cfg(test)]
        if self.prefix_only {
            return Ok(());
        }
        let rows = active * w.tokens;
        unsafe {
            s.launch_builder(&self.kernels.append)
                .arg(&pointer(&w.o, s))
                .arg(&self.registers.ptr)
                .arg(&pointer(&w.x, s))
                .arg(&(active as u32))
                .arg(&(p as u32))
                .arg(&(spec.registers as u32))
                .arg(&(spec.dim as u32))
                .launch(flat(rows * spec.dim))?;
        }
        for layer in 0..self.blocks.len() {
            if let Some(tier) = &self.tier {
                tier.borrow_mut().ready()?.begin(layer, s)?;
            }
            self.block(
                s,
                blas,
                w,
                (layer, active),
                #[cfg(test)]
                &mut observe,
            )?;
            #[cfg(test)]
            if layer == 0 || layer + 1 == spec.layers {
                let role = if layer == 0 { "block0" } else { "block_last" };
                observe(role, (DecoderRows::F32(&w.x), 0, w.tokens, spec.dim))?;
            }
            if let Some(tier) = &self.tier {
                tier.borrow_mut().ready()?.end(layer, s)?;
            }
        }
        let common = Arc::clone(&self.kernels.common);
        fp16_store(self.kernels.fp16_store, s, &common, "norm_out", || {
            unsafe {
                s.launch_builder(&self.kernels.norm_out)
                    .arg(&pointer(&w.x, s))
                    .arg(&self.norm_out.0.ptr)
                    .arg(&self.norm_out.1.ptr)
                    .arg(&pointer(&w.norm, s))
                    .arg(&(rows as u32))
                    .arg(&(spec.dim as u32))
                    .arg(&spec.norm_eps)
                    .launch(ops::grid(rows, 256))?;
            }
            Ok(())
        })?;
        let width = spec.patch_width();
        self.proj_out.apply(
            blas,
            rows_view(&w.norm, s, 0, rows, spec.dim, spec.dim)?,
            rows_view(&w.patch_rows, s, 0, rows, width, width)?,
        )?;
        for tile in 0..active {
            let source = pointer(&w.patch_rows, s) + (2 * tile * w.tokens * width) as u64;
            let target = pointer(raw, s) + (2 * (slot + tile) * w.pixels()) as u64;
            unsafe {
                s.launch_builder(&self.kernels.patches)
                    .arg(&source)
                    .arg(&target)
                    .arg(&(w.frames as u32))
                    .arg(&(w.height as u32))
                    .arg(&(w.width as u32))
                    .arg(&(spec.out_channels as u32))
                    .arg(&(spec.temporal_ratio as u32))
                    .arg(&(spec.spatial_ratio as u32))
                    .launch(flat(w.pixels()))?;
            }
        }
        Ok(())
    }

    pub(crate) fn decode(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        w: &mut TileWork,
        tiles: &VaeTiles,
        z: LatentVideo<'_>,
        out: &mut CudaSlice<bf16>,
    ) -> Result<DecodePlan> {
        let spec = &self.spec;
        let r = spec.spatial_ratio;
        let plan = DecodePlan::new(spec, z.frames)?;
        ensure!(
            plan.pad == 0,
            "padded latent lengths ({} pad frames) are not bound",
            plan.pad
        );
        let (chunk, overlap) = (spec.chunk_latents(), spec.overlap_latents());
        ensure!(
            w.frames == chunk + overlap
                && w.height * r == tiles.height
                && w.width * r == tiles.width,
            "tile work {}x{}x{} does not match the tile grid {}x{} px",
            w.frames,
            w.height,
            w.width,
            tiles.height,
            tiles.width
        );
        let height = z
            .height
            .checked_mul(r)
            .context("video stitch height overflow")?;
        let width = z
            .width
            .checked_mul(r)
            .context("video stitch width overflow")?;
        let stitch = VideoStitch::new(spec, tiles, [height, width], plan)?;
        ensure!(
            out.len() == stitch.output_words,
            "video stitch output extent mismatch"
        );
        let (rows, cols) = (&tiles.rows, &tiles.cols);
        let grid: Vec<u32> = rows
            .0
            .iter()
            .chain(&rows.1)
            .chain(&cols.0)
            .chain(&cols.1)
            .map(|&v| u32::try_from(v))
            .collect::<Result<_, _>>()?;
        let grid = s.clone_htod(&grid)?;
        let raw = s.alloc_zeros::<bf16>(stitch.raw_words)?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_vae_decode": {"chunks": plan.chunks, "tiles": tiles.count(), "tokens_per_tile": w.tokens,
                "frames": plan.frames, "raw_tile_bytes": 2 * raw.len(), "canvas_bytes": 0,
                "output_bytes": 2 * out.len()}})
            );
        }
        let origins: Vec<_> = rows
            .0
            .iter()
            .flat_map(|&row| cols.0.iter().map(move |&col| (row / r, col / r)))
            .collect();
        for i in 0..plan.chunks {
            let fp16_batch =
                super::Fp16StoreBatch::begin(self.kernels.fp16_store, s, "video_vae_decode")?;
            fp16_batch.arm(
                s,
                &[
                    (&self.kernels.vision, "vision"),
                    (&self.kernels.common, "common"),
                    (&self.kernels.act, "act"),
                ],
            )?;
            for (group, origins) in origins.chunks(w.batch).enumerate() {
                self.tile(
                    s,
                    blas,
                    w,
                    &z,
                    (origins, i * chunk),
                    (&raw, group * w.batch),
                )?;
            }
            fp16_store(
                self.kernels.fp16_store,
                s,
                &self.kernels.vision,
                "stitch",
                || stitch.launch(s, &self.kernels.video_stitch, &raw, &grid, out, i),
            )?;
            fp16_batch.finish(s)?;
        }
        Ok(plan)
    }
}

/// BF16 raw tile storage for one video clip.
pub(crate) fn decode_bytes(spec: &VaeSpec, tiles: &VaeTiles) -> Result<usize> {
    let latents = spec
        .chunk_latents()
        .checked_add(spec.overlap_latents())
        .context("video stitch latent extent overflow")?;
    [
        latents,
        spec.temporal_ratio,
        spec.out_channels,
        tiles.rows.0.len(),
        tiles.cols.0.len(),
        tiles.height,
        tiles.width,
        size_of::<bf16>(),
    ]
    .into_iter()
    .try_fold(1usize, |n, d| {
        n.checked_mul(d)
            .context("video stitch raw byte extent overflow")
    })
}

struct VideoStitch {
    grid: [u32; 2],
    tile: [u32; 2],
    canvas: [u32; 2],
    planes: u32,
    clip: u32,
    pre: u32,
    kept: u32,
    tail: u32,
    frames: u32,
    raw_words: usize,
    output_words: usize,
    clip_words: usize,
}

impl VideoStitch {
    fn new(spec: &VaeSpec, tiles: &VaeTiles, [h, w]: [usize; 2], plan: DecodePlan) -> Result<Self> {
        let raw_words = decode_bytes(spec, tiles)? / size_of::<bf16>();
        let pixels = h.checked_mul(w).context("video stitch canvas overflow")?;
        let clip = (spec.chunk_latents() + spec.overlap_latents()) * spec.temporal_ratio;
        let pre = spec.frame_pre_padding();
        let kept = (spec.chunk_latents() * spec.temporal_ratio)
            .checked_sub(pre)
            .context("video stitch pre-padding exceeds lead")?;
        let tail = if spec.token_drop == 0 {
            0
        } else {
            spec.frame_overlap()
        };
        ensure!(
            pixels > 0
                && raw_words > 0
                && kept > 0
                && tail <= kept
                && plan.pad == 0
                && plan
                    .chunks
                    .checked_mul(kept)
                    .and_then(|n| n.checked_add(tail))
                    == Some(plan.frames),
            "invalid video stitch frame layout"
        );
        let planes = spec.out_channels * clip;
        let clip_words = pixels
            .checked_mul(planes)
            .context("video stitch clip extent overflow")?;
        let output_words = pixels
            .checked_mul(spec.out_channels)
            .and_then(|n| n.checked_mul(plan.frames))
            .context("video stitch output extent overflow")?;
        Ok(Self {
            grid: [
                tiles.rows.0.len().try_into()?,
                tiles.cols.0.len().try_into()?,
            ],
            tile: [tiles.height.try_into()?, tiles.width.try_into()?],
            canvas: [h.try_into()?, w.try_into()?],
            planes: planes.try_into()?,
            clip: clip.try_into()?,
            pre: pre.try_into()?,
            kept: kept.try_into()?,
            tail: tail.try_into()?,
            frames: plan.frames.try_into()?,
            raw_words,
            output_words,
            clip_words,
        })
    }

    fn launch(
        &self,
        s: &Arc<CudaStream>,
        kernel: &CudaFunction,
        raw: &CudaSlice<bf16>,
        grid: &CudaSlice<u32>,
        out: &mut impl DevicePtrMut<bf16>,
        chunk: usize,
    ) -> Result<()> {
        let dst = u32::try_from(chunk)?
            .checked_mul(self.kept)
            .context("video stitch frame offset overflow")?;
        ensure!(
            u64::from(dst) + u64::from(self.kept) + u64::from(self.tail) <= u64::from(self.frames)
                && out.len() == self.output_words
                && raw.len() == self.raw_words
                && grid.len() == 2 * (self.grid[0] as usize + self.grid[1] as usize) - 2,
            "video stitch binding extent mismatch"
        );
        let (target, _hold) = out.device_ptr_mut(s);
        unsafe {
            s.launch_builder(kernel)
                .arg(raw)
                .arg(&target)
                .arg(grid)
                .arg(&self.grid[0])
                .arg(&self.grid[1])
                .arg(&self.planes)
                .arg(&self.tile[0])
                .arg(&self.tile[1])
                .arg(&self.canvas[0])
                .arg(&self.canvas[1])
                .arg(&self.clip)
                .arg(&self.pre)
                .arg(&self.kept)
                .arg(&self.tail)
                .arg(&dst)
                .arg(&self.frames)
                .launch(ops::grid(self.clip_words.div_ceil(256).min(65535), 256))?;
        }
        Ok(())
    }
}

/// A device latent video `[latent_channels, frames, height, width]` BF16.
pub(crate) struct LatentVideo<'a> {
    pub data: &'a CudaSlice<bf16>,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

pub(crate) struct TileWork {
    rope: CudaSlice<f32>,
    x: CudaSlice<f32>,
    norm: CudaSlice<bf16>,
    o: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    attn: CudaSlice<bf16>,
    ff: CudaSlice<bf16>,
    gated: CudaSlice<bf16>,
    latent: CudaSlice<bf16>,
    latent_q: CudaSlice<bf16>,
    patch_rows: CudaSlice<bf16>,
    attention: Vec<(usize, Flash)>,
    frames: usize,
    height: usize,
    width: usize,
    patches: usize,
    tokens: usize,
    batch: usize,
    spec: VaeSpec,
}

impl TileWork {
    pub(crate) fn batch_bytes(
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        batch: usize,
        slots: usize,
    ) -> Result<usize> {
        Self::charged_bytes(spec, shape, batch, slots, 1, 0)
    }

    pub(super) fn charged_bytes(
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        batch: usize,
        slots: usize,
        page: usize,
        rgb_bytes: usize,
    ) -> Result<usize> {
        ensure!(page > 0, "invalid video allocation page");
        ensure!(batch > 0 && batch <= slots, "invalid video tile batch");
        let (f, h, w) = shape;
        ensure!(f > 0 && h > 0 && w > 0, "empty video tile");
        let p = (f as u128)
            .checked_mul(h as u128)
            .and_then(|n| n.checked_mul(w as u128))
            .context("video tile overflow")?;
        ensure!(
            p <= u32::MAX as u128,
            "video patch count exceeds layout capacity"
        );
        let t = p + spec.registers as u128 + 1;
        let rows = batch as u128 * t;
        let dim = rows * spec.dim as u128;
        let ffn = rows * spec.ffn as u128;
        let latent = 2 * batch as u128 * p * spec.latent_channels as u128;
        let charge = |n: u128| n.div_ceil(page as u128) * page as u128;
        let attention = [batch, slots % batch]
            .into_iter()
            .filter(|&n| n != 0)
            .map(|n| charge(4 * n as u128 * t * spec.heads as u128) + charge(4 * (n as u128 + 1)))
            .sum::<u128>();
        Ok(usize::try_from(
            charge(4 * t * spec.rope_dims as u128)
                + charge(4 * dim)
                + 6 * charge(2 * dim)
                + charge((4 * ffn).max(2 * rgb_bytes.div_ceil(2) as u128))
                + charge(2 * ffn)
                + 2 * charge(latent)
                + charge(2 * rows * spec.patch_width() as u128)
                + attention,
        )?)
    }

    pub(crate) fn bytes(spec: &VaeSpec, shape: (usize, usize, usize)) -> usize {
        Self::batch_bytes(spec, shape, 1, 1).expect("validated video tile extent")
    }

    pub(crate) fn new(
        s: &Arc<CudaStream>,
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        (batch, slots): (usize, usize),
    ) -> Result<Self> {
        Self::with_output(s, spec, shape, (batch, slots), (3, 0))
    }

    pub(super) fn with_output(
        s: &Arc<CudaStream>,
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        (batch, slots): (usize, usize),
        (axes, rgb_bytes): (usize, usize),
    ) -> Result<Self> {
        let bytes = Self::charged_bytes(spec, shape, batch, slots, 1, rgb_bytes)?;
        let (frames, height, width) = shape;
        let patches = frames * height * width;
        let tokens = patches + spec.registers + 1;
        let rows = batch * tokens;
        let n = rows * spec.dim;
        let latent = batch * patches * spec.latent_channels;
        let alloc = |elements| unsafe { s.alloc::<bf16>(elements) };
        let mut attention = Vec::with_capacity(2);
        for active in [batch, slots % batch].into_iter().filter(|&n| n > 0) {
            let rows = active * tokens;
            let score = Score::from_tokens(1.0 / (spec.head_dim as f32).sqrt(), None)?;
            let mut flash = Flash::new_with_score(
                s.clone(),
                rows,
                spec.heads,
                spec.heads,
                spec.head_dim,
                score,
                rows,
            )?;
            let offsets = (0..=active)
                .map(|tile| u32::try_from(tile * tokens))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            flash.bind_bf16_windows(&offsets, axes == 3)?;
            attention.push((active, flash));
        }
        let work = Self {
            rope: s.clone_htod(&rotary_table(spec, shape, axes, |x| x))?,
            x: unsafe { s.alloc::<f32>(n)? },
            norm: alloc(n)?,
            o: alloc(n)?,
            q: alloc(n)?,
            k: alloc(n)?,
            v: alloc(n)?,
            attn: alloc(n)?,
            ff: alloc((rows * 2 * spec.ffn).max(rgb_bytes.div_ceil(2)))?,
            gated: alloc(rows * spec.ffn)?,
            latent: alloc(latent)?,
            latent_q: alloc(latent)?,
            patch_rows: alloc(rows * spec.patch_width())?,
            attention,
            frames,
            height,
            width,
            patches,
            tokens,
            batch,
            spec: spec.clone(),
        };
        ensure!(
            work.allocated_bytes() == bytes,
            "video work differs from counted plan"
        );
        Ok(work)
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(super) fn rgb_output(
        &mut self,
        bytes: usize,
    ) -> Result<crate::backend::gpu::CudaViewMut<'_, u8>> {
        // The final projection and all previous FFN reads precede RGB conversion on this stream.
        unsafe { self.ff.transmute_mut(bytes) }.context("decoder FFN storage is too small for RGB")
    }

    fn allocated_bytes(&self) -> usize {
        4 * (self.rope.len() + self.x.len())
            + 2 * [
                &self.norm,
                &self.o,
                &self.q,
                &self.k,
                &self.v,
                &self.attn,
                &self.ff,
                &self.gated,
                &self.latent,
                &self.latent_q,
                &self.patch_rows,
            ]
            .iter()
            .map(|v| v.len())
            .sum::<usize>()
            + self
                .attention
                .iter()
                .map(|(n, _)| 4 * (n * self.tokens * self.spec.heads + n + 1))
                .sum::<usize>()
    }

    fn pixels(&self) -> usize {
        self.spec.out_channels
            * self.frames
            * self.spec.temporal_ratio
            * self.height
            * self.spec.spatial_ratio
            * self.width
            * self.spec.spatial_ratio
    }
}
#[cfg(all(test, feature = "cuda"))]
use tests::*;

#[cfg(test)]
pub(in crate::backend::cuda) mod tests;
