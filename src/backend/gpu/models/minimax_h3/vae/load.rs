use super::hoist::VaeHoist;
use super::*;

pub(super) fn decoder_weight_width(name: &str) -> usize {
    if crate::models::minimax_h3::decoder_weight_is_raw_f32(name) {
        4
    } else {
        2
    }
}

pub(super) fn decoder_cast(
    arch: &crate::backend::setup::DeviceArchitecture,
    name: &str,
) -> super::super::FillCast {
    use crate::models::minimax_h3::DecoderNarrow;
    match arch.decoder_weight_narrow(name) {
        DecoderNarrow::RawF32 => super::super::FillCast::Raw,
        DecoderNarrow::F32ToBf16 => super::super::FillCast::F32ToBf16,
        DecoderNarrow::F32ToFp16 => super::super::FillCast::F32ToFp16,
    }
}

pub(super) fn fp16_store(
    enabled: bool,
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    tensor: &'static str,
    body: impl FnOnce() -> Result<()>,
) -> Result<()> {
    super::super::prepare_fp16_store_at(enabled, s, module, tensor)?;
    body()?;
    super::super::finish_fp16_store_at(enabled, s, module, tensor)
}

pub(super) fn decoder_tensor_bytes(manifest: &TensorManifest, name: &str) -> usize {
    manifest.entries[name].bytes / 4 * decoder_weight_width(name)
}

pub(in crate::backend::gpu::models::minimax_h3) fn decoder_weight_bytes(
    manifest: &TensorManifest,
) -> usize {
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

pub(super) struct DecoderWeightLoad<'a> {
    pub(super) manifest: &'a TensorManifest,
    pub(super) arch: crate::backend::setup::DeviceArchitecture,
    reader: EntryReader,
    pub(super) dense: Option<DenseTier>,
    pub(super) offsets: std::collections::BTreeMap<String, (usize, usize)>,
    pub(super) consumed: std::collections::BTreeSet<String>,
    pub(super) storage: Vec<CudaSlice<u8>>,
    staging: Vec<u8>,
    resident: std::collections::BTreeMap<String, u64>,
}

impl<'a> DecoderWeightLoad<'a> {
    pub(super) fn new(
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
    pub(super) fn preload_resident(
        &mut self,
        d: &Device,
        component: &'static str,
        budget: &super::super::H3Budget,
    ) -> Result<()> {
        self.preload_resident_from(d, component, &mut None, budget)
    }

    /// `hoist` sources every resident tensor from the arena instead of the ring.
    pub(super) fn preload_resident_from(
        &mut self,
        d: &Device,
        component: &'static str,
        hoist: &mut Option<&mut VaeHoist>,
        budget: &super::super::H3Budget,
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
                super::super::resident_raw_finite(
                    name,
                    entry,
                    decoder_cast(&self.arch, name),
                    &hoist.arena[at..at + bytes],
                )?;
                let buffer = unsafe { d.upload.alloc::<u8>(bytes)? };
                let ptr = buffer.device_ptr(&d.upload).0;
                unsafe {
                    crate::backend::gpu::copy::htod_async(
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
            specs.push(super::super::ResidentRingSpec {
                src_bytes: entry.bytes,
                cast: decoder_cast(&self.arch, name),
            });
        }
        let plan = super::super::plan_resident_ring(component, &dir, &specs, shards.len(), budget)?;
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
            requests.push(super::super::ResidentRingRequest {
                name: name.clone(),
                entry: entry.clone(),
                destination: ptr,
                dest_len: *bytes,
                cast: decoder_cast(&self.arch, name),
            });
        }
        super::super::run_resident_ring(d, &dir, &requests, &plan)
    }

    /// `runtime` names the directory that holds the record of `dir`'s reader count. `hoist` sources
    /// every resident tensor from the arena instead of the ring.
    pub(super) fn with_plan(
        component: &'static str,
        device: &Device,
        spec: &VaeSpec,
        dir: &Path,
        manifest: &'a TensorManifest,
        (plan, budget, runtime): (
            crate::generate::prefill::DensePlacement,
            &super::super::H3Budget,
            Option<&Path>,
        ),
        hoist: &mut Option<&mut VaeHoist>,
    ) -> Result<Self> {
        let mut loader = DecoderWeightLoad::new(dir, manifest, device.info.arch.clone());
        if plan.slot_bytes > 0 {
            let order = decoder_layer_names(manifest, spec.layers);
            let slots = plan.slots.clone();
            let workers = crate::backend::gpu::weights::disk_read::dense_supply_workers(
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

    pub(super) fn tensor<T: Element + Copy>(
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
                        crate::backend::gpu::copy::htod_async(ptr + offset as u64, dst, s)?;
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

    pub(super) fn linear(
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
