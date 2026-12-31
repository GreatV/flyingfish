use super::ClassicCatalog;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
use super::DENSE_BUDGET;
use super::Loader;
use super::UPLOAD_CHUNK_BYTES;
use super::Weights;
use super::checkpoint_mapped;
use super::classic_order;
use super::elapsed_ms;
use super::emit_classic_resident;
use super::upload_entry;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use super::{DenseStreaming, emit_classic_streamed};
use crate::backend::gpu::CudaSlice;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::Device;
use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::TensorEntry;
use crate::format::checkpoint::TensorManifest;
use crate::format::checkpoint::manifest::glm5_next;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use anyhow::bail;
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::sys;
use half::bf16;
use safetensors::Dtype;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
    time::Instant,
};

pub(crate) enum StoredTensor {
    Bf16(CudaSlice<bf16>),
    Bf16Pair {
        buffer: Arc<CudaSlice<bf16>>,
        offset: usize,
        len: usize,
    },
    Bytes(CudaSlice<u8>),
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    Slot {
        pointer: u64,
        bytes: usize,
    },
}

impl StoredTensor {
    fn contiguous_projection_pair(a: &TensorEntry, b: &TensorEntry) -> bool {
        a.load
            && b.load
            && upload_entry(a)
            && upload_entry(b)
            && !a.native_byte_storage()
            && !b.native_byte_storage()
            && a.dtype == Dtype::BF16
            && b.dtype == Dtype::BF16
            && a.layer.is_some()
            && a.layer == b.layer
            && a.shard == b.shard
            && a.data_start == b.data_start
            && a.data_offsets[1] == b.data_offsets[0]
            && a.shape.len() == 2
            && b.shape.len() == 2
            && a.shape[1] == b.shape[1]
            && matches!(
                (a.role.as_str(), b.role.as_str()),
                (glm5_next::GLM_MLP_GATE_PROJ, glm5_next::GLM_MLP_UP_PROJ)
                    | (glm5_next::GLM_ATTN_Q_PROJ, glm5_next::GLM_ATTN_V_PROJ)
            )
    }

    fn load_pair(
        loader: &mut Loader<'_>,
        first: (&String, &TensorEntry),
        second: (&String, &TensorEntry),
    ) -> Result<(Self, Self)> {
        let len_a = first.1.shape.iter().product::<usize>();
        let len_b = second.1.shape.iter().product::<usize>();
        let buffer = Arc::new(loader.load(&[
            (first.0.clone(), first.1.shape.clone()),
            (second.0.clone(), second.1.shape.clone()),
        ])?);
        Ok((
            Self::Bf16Pair {
                buffer: Arc::clone(&buffer),
                offset: 0,
                len: len_a,
            },
            Self::Bf16Pair {
                buffer,
                offset: len_a,
                len: len_b,
            },
        ))
    }

    pub(super) fn load(
        loader: &mut Loader<'_>,
        name: &str,
        entry: &TensorEntry,
        q38: bool,
    ) -> Result<Self> {
        if q38
            && entry.dtype == Dtype::F32
            && matches!(
                entry.role.as_str(),
                "linear_attn.A_log" | "linear_attn.norm.weight"
            )
        {
            Ok(Self::Bf16(
                loader.load_bytes_bf16_from_f32(name, &entry.shape)?,
            ))
        } else if entry.native_byte_storage() {
            Ok(Self::Bytes(loader.load_bytes(
                name,
                &entry.shape,
                entry.dtype,
            )?))
        } else {
            ensure!(
                entry.dtype == Dtype::BF16,
                "unsupported loaded dtype for {name}"
            );
            Ok(Self::Bf16(
                loader.load(&[(name.to_owned(), entry.shape.clone())])?,
            ))
        }
    }
}

pub(crate) struct WeightCatalog {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub dense: Option<DenseStreaming>,
    pub classic: Option<ClassicCatalog>,
    pub linear_format: crate::model_spec::LinearFormat,
    pub tensors: BTreeMap<String, StoredTensor>,
    pub manifest: TensorManifest,
    pub bytes: usize,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub upload_content_sha256: Option<String>,
    pub upload_hashed_bytes: Option<usize>,
    pub load_wall_ms: f64,
}

/// The stored dtypes of a streamed dense projection matrix under `format`: BF16, or published FP8
/// E4M3 codes with resident block scales beside the BF16 projections a block-FP8 checkpoint
/// publishes (GDN `in_proj_a` and `in_proj_b`).
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) fn streamed_matrix_dtypes(
    format: crate::model_spec::LinearFormat,
) -> Result<&'static [Dtype]> {
    match format {
        crate::model_spec::LinearFormat::Bf16 => Ok(&[Dtype::BF16]),
        crate::model_spec::LinearFormat::Fp8E4m3Block { .. } => Ok(&[Dtype::F8_E4M3, Dtype::BF16]),
        other => bail!("dense layer streaming does not implement linear_format={other:?}"),
    }
}

impl WeightCatalog {
    fn truncate_layer_exit(manifest: &mut TensorManifest, last: usize) {
        for entry in manifest.entries.values_mut() {
            if entry.layer.is_none_or(|layer| layer as usize > last) {
                entry.load = false;
            }
        }
    }

    pub(super) fn dense_host_fixed(
        layers: &[usize],
        ranges: &[(usize, u64, u64, u64)],
        budget: usize,
        available_host: usize,
        supply_workers: usize,
        unified_pool: bool,
        allow_cache: bool,
    ) -> Result<(usize, crate::generate::prefill::DensePlacement, bool)> {
        use crate::generate::prefill::DensePlacement;
        let mut layer_staging = vec![0usize; layers.len()];
        for &(layer, offset, len, alignment) in ranges {
            let staging =
                crate::experts::disk::DiskReader::aligned_staging_bytes(offset, len, alignment)?;
            let slot = layer_staging
                .get_mut(layer)
                .context("dense staging layer out of bounds")?;
            *slot = (*slot).max(staging);
        }
        ensure!(
            !layers.is_empty() && layer_staging.iter().all(|&n| n > 0),
            "invalid dense layer staging extent"
        );
        let slot_cap = (!allow_cache)
            .then(|| {
                layers
                    .len()
                    .min(2)
                    .checked_mul(layers.iter().copied().max().unwrap_or(0))
                    .context("dense slot extent overflow")
            })
            .transpose()?;
        let base_reserve = crate::generate::prefill::host_reserve(available_host);
        if allow_cache && !unified_pool && available_host >= base_reserve {
            let host_only =
                DensePlacement::new(layers, None, budget, available_host - base_reserve)?;
            if host_only.disk_bytes == 0 {
                return Ok((base_reserve, host_only, false));
            }
        }
        // The charge assumed never falls below the charge the plan needs: one slot and one
        // largest aligned extent per worker the plan's disk layers spawn.
        let mut host_fixed = base_reserve;
        let passes = (layers.len() + 1)
            .checked_mul(supply_workers + 1)
            .context("dense host staging overflow")?;
        for _ in 0..=passes {
            ensure!(
                available_host >= host_fixed,
                "dense pinned staging and host reserve exceed available RAM: need={host_fixed} available={available_host}"
            );
            // On one pool no layer is pinned and the staging is taken out of the device budget,
            // which already holds the pool's reserve.
            let dev_avail = if unified_pool {
                budget
                    .checked_sub(host_fixed - base_reserve)
                    .context("dense pinned staging exceeds the device budget of one pool")?
            } else {
                budget
            };
            let (dev_budget, host_budget) = match slot_cap {
                Some(cap) => {
                    ensure!(
                        dev_avail >= cap,
                        "dense streaming slots exceed device budget"
                    );
                    (cap, 0)
                }
                None if unified_pool => (dev_avail, 0),
                None => (dev_avail, available_host - host_fixed),
            };
            let plan = DensePlacement::new(layers, None, dev_budget, host_budget)?;
            let disk: Vec<usize> = (0..layers.len())
                .filter(|&i| plan.slots[i].is_some() && !plan.host[i])
                .collect();
            let required = crate::generate::prefill::supply_reserve((
                disk.iter().map(|&layer| layers[layer]).max().unwrap_or(0),
                disk.iter()
                    .map(|&layer| layer_staging[layer])
                    .max()
                    .unwrap_or(0),
                disk.len(),
                supply_workers,
            ))?
            .checked_add(base_reserve)
            .context("dense host staging overflow")?;
            if required <= host_fixed {
                let extra = (!allow_cache && !unified_pool && !disk.is_empty())
                    .then_some(plan.slot_bytes)
                    .filter(|&b| {
                        host_fixed
                            .checked_add(b)
                            .is_some_and(|total| total <= available_host)
                    });
                return Ok((host_fixed + extra.unwrap_or(0), plan, extra.is_some()));
            }
            host_fixed = required;
        }
        anyhow::bail!("dense disk staging extent did not converge")
    }

    pub(super) fn backbone_half(layer: Option<u32>, role: &str) -> bool {
        if layer.is_some() {
            matches!(
                role,
                "input_layernorm.weight"
                    | "post_attention_layernorm.weight"
                    | "self_attn.q_norm.weight"
                    | "self_attn.k_norm.weight"
            )
        } else {
            matches!(
                role,
                "model.embed_tokens.weight"
                    | "model.norm.weight"
                    | "lm_head.weight"
                    | "model.language_model.embed_tokens.weight"
                    | "model.language_model.norm.weight"
                    | "language_model.embed_tokens.weight"
                    | "language_model.norm.weight"
                    | "lm.embed_tokens.weight"
                    | "lm.norm.weight"
                    | "language_model.model.embed_tokens.weight"
                    | "language_model.lm_head.weight"
                    | "language_model.model.z_L_init"
                    | "vision_encoder.model.embeddings.patch_embedding.weight"
                    | "vision_encoder.model.embeddings.patch_embedding.bias"
                    | "vision_encoder.model.encoder.norm.weight"
            )
        }
    }

    pub(super) fn mtp_half(layer: Option<u32>, role: &str, is_linear_projection: bool) -> bool {
        if layer.is_some() {
            return (is_linear_projection && role.ends_with(".weight"))
                || Self::backbone_half(layer, role);
        }
        if matches!(
            role,
            "mtp.fc.weight"
                | "mtp.norm.weight"
                | "mtp.pre_fc_norm_embedding.weight"
                | "mtp.pre_fc_norm_hidden.weight"
        ) {
            return true;
        }
        let Some(suffix) = role
            .strip_prefix("mtp.layers.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(index, suffix)| index.parse::<u32>().ok().map(|_| suffix))
        else {
            return false;
        };
        (is_linear_projection && suffix.ends_with(".weight"))
            || Self::backbone_half(Some(0), suffix)
    }

    /// Whether `role` at `layer` in `scope` matches `policy` and converts published BF16 weights to FP16 on `arch`.
    pub(in crate::backend::gpu) fn dense_half_role(
        spec: &crate::model_spec::ModelSpec,
        arch: &crate::backend::setup::DeviceArchitecture,
        (policy, scope): (
            crate::format::checkpoint::LoadPolicy,
            crate::format::checkpoint::TensorScope,
        ),
        layer: Option<u32>,
        role: &str,
        dtype: Dtype,
        is_linear_projection: bool,
    ) -> bool {
        use crate::model_spec::LinearFormat;
        if !arch.fp16_stored_half() || !policy.selects_tensor(scope, role) || dtype != Dtype::BF16 {
            return false;
        }
        // Qwen vision position interpolation reads pos_embed.weight and patch_embed.proj.bias as raw BF16;
        // every other Qwen vision BF16 weight and bias converts to FP16 on sm75.
        if matches!(
            spec.architecture,
            crate::model_spec::Architecture::Qwen35Text | crate::model_spec::Architecture::Qwen3Vl
        ) && scope == crate::format::checkpoint::TensorScope::Vision
        {
            return !matches!(
                role,
                "model.visual.pos_embed.weight" | "model.visual.patch_embed.proj.bias"
            );
        }
        if scope == crate::format::checkpoint::TensorScope::Mtp {
            let supported = if spec.moe.is_some() {
                matches!(
                    spec.linear_format,
                    LinearFormat::Bf16 | LinearFormat::Fp8E4m3Channel
                )
            } else {
                matches!(
                    spec.linear_format,
                    LinearFormat::Bf16
                        | LinearFormat::Fp8E4m3Block { .. }
                        | LinearFormat::Fp8E4m3Channel
                )
            };
            return supported && Self::mtp_half(layer, role, is_linear_projection);
        }
        if spec.moe.is_some() {
            return matches!(
                spec.linear_format,
                LinearFormat::Bf16 | LinearFormat::Fp8E4m3Channel
            ) && !matches!(role, "mlp.gate.weight" | "mlp.shared_expert_gate.weight")
                && !role.starts_with("mlp.shared_expert.")
                && !role.starts_with("mlp.experts.")
                && ((layer.is_some() && is_linear_projection) || Self::backbone_half(layer, role));
        }
        match spec.linear_format {
            LinearFormat::Bf16 => {
                (layer.is_some() && is_linear_projection) || Self::backbone_half(layer, role)
            }
            LinearFormat::Fp8E4m3Block { .. } | LinearFormat::Fp8E4m3Channel => {
                layer.is_none() && Self::backbone_half(None, role)
            }
            _ => false,
        }
    }

    pub(super) fn select_dense_half(
        loader: &mut Loader<'_>,
        manifest: &TensorManifest,
        spec: &crate::model_spec::ModelSpec,
        arch: &crate::backend::setup::DeviceArchitecture,
        policy: crate::format::checkpoint::LoadPolicy,
    ) {
        loader.select_fp16(manifest, |e| {
            Self::dense_half_role(
                spec,
                arch,
                (policy, e.scope),
                e.layer,
                &e.role,
                e.dtype,
                e.is_linear_projection(),
            )
        });
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn dense_fixed_bytes(
        manifest: &crate::format::checkpoint::TensorManifest,
    ) -> Result<usize> {
        manifest
            .entries
            .values()
            .filter(|entry| entry.load)
            .filter(|entry| !(entry.is_linear_projection() && entry.layer.is_some()))
            .try_fold(0usize, |bytes, entry| {
                bytes
                    .checked_add(entry.bytes)
                    .context("dense fixed weights overflow")
            })
    }

    /// Streams the layers of `dir` that do not fit the device budget. `runtime` is the
    /// directory the disk supply's worker count is seeded from.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn load_dense(
        (dir, runtime): (&Path, &Path),
        spec: &crate::model_spec::ModelSpec,
        d: &Device,
        transient_bytes: usize,
        media_bytes: usize,
        prefix_cache: bool,
        host_bytes: usize,
    ) -> Result<Self> {
        let (free, total, _) = d.pool_memory()?;
        let host = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
        Self::load_dense_measured(
            (dir, runtime),
            spec,
            d,
            (transient_bytes, media_bytes, host_bytes),
            (prefix_cache, None),
            (free, total, host),
        )
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn load_dense_layer_exit(
        (dir, runtime): (&Path, &Path),
        spec: &crate::model_spec::ModelSpec,
        d: &Device,
        (transient_bytes, media_bytes, host_bytes): (usize, usize, usize),
        exit: (usize, usize),
    ) -> Result<Self> {
        let (free, total, _) = d.pool_memory()?;
        let host = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
        Self::load_dense_measured(
            (dir, runtime),
            spec,
            d,
            (transient_bytes, media_bytes, host_bytes),
            (false, Some(exit)),
            (free, total, host),
        )
    }

    /// The disk ranges of the linear projections of `manifest` in `dir`: `(layer, offset, bytes,
    /// alignment)` of each, with the alignment its shard reports for direct reads.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(super) fn dense_ranges(
        dir: &Path,
        manifest: &TensorManifest,
    ) -> Result<Vec<(usize, u64, u64, u64)>> {
        let mut shard_alignments = BTreeMap::new();
        let mut ranges = Vec::new();
        for entry in manifest
            .entries
            .values()
            .filter(|entry| entry.load && entry.is_linear_projection())
        {
            let Some(layer) = entry.layer else { continue };
            let alignment = if let Some(&align) = shard_alignments.get(&entry.shard) {
                align
            } else {
                let align = crate::experts::disk::SpanReader::open(&dir.join(&entry.shard), true)?
                    .alignment;
                shard_alignments.insert(entry.shard.clone(), align);
                align
            };
            let offset = entry
                .data_start
                .checked_add(entry.data_offsets[0])
                .context("dense source offset overflow")?;
            ranges.push((layer as usize, offset, entry.bytes as u64, alignment));
        }
        Ok(ranges)
    }

    /// `load_dense` from measured device free and total bytes and available host bytes.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(super) fn load_dense_measured(
        (dir, runtime): (&Path, &Path),
        spec: &crate::model_spec::ModelSpec,
        d: &Device,
        (transient_bytes, media_bytes, host_bytes): (usize, usize, usize),
        (prefix_cache, layer_exit): (bool, Option<(usize, usize)>),
        (free, total, available_host): (usize, usize, usize),
    ) -> Result<Self> {
        use crate::generate::prefill::DensePlacement;
        ensure!(
            spec.moe.is_none(),
            "dense layer streaming requires a dense model"
        );
        let matrix_dtypes = streamed_matrix_dtypes(spec.linear_format)?;
        ensure!(
            !matches!(
                spec.linear_format,
                crate::model_spec::LinearFormat::Fp8E4m3Block { .. }
            ) || !d.info.arch.fp16_stored_half(),
            "block-FP8 dense layer streaming requires BF16 storage; {} stores FP16 halves",
            d.info.arch
        );
        let mapped = MappedCheckpoint::open(dir)?;
        let mut manifest =
            mapped.manifest(spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
        if let Some((last, visits)) = layer_exit {
            ensure!(
                last < spec.layers.len() && visits > 0,
                "invalid layer exit ({last}, visits={visits}) for {} layers",
                spec.layers.len()
            );
            Self::truncate_layer_exit(&mut manifest, last);
        }
        // Block-FP8: the largest layer's dequant arena, which the engine allocates beside the placed weights.
        let arena = if matches!(
            spec.linear_format,
            crate::model_spec::LinearFormat::Fp8E4m3Block { .. }
        ) {
            (0..spec.layers.len()).try_fold(0u64, |largest, layer| {
                crate::plan::linear::LayerDequantPlan::from_model(&manifest, layer as u32, spec)
                    .map(|plan| largest.max(plan.bytes))
            })?
        } else {
            0
        };
        let transient_bytes = transient_bytes
            .checked_add(usize::try_from(arena)?)
            .context("dense transient and dequant arena overflow")?;
        let order = classic_order(dir, spec)?;
        let mut layers = vec![0usize; spec.layers.len()];
        let fixed = Self::dense_fixed_bytes(&manifest)?;
        for (name, entry) in manifest.entries.iter().filter(|(_, e)| e.load) {
            if entry.is_linear_projection()
                && let Some(layer) = entry.layer
            {
                ensure!(
                    matrix_dtypes.contains(&entry.dtype),
                    "dense layer matrix {name} is {:?}, not one of {matrix_dtypes:?}",
                    entry.dtype
                );
                let layer = layer as usize;
                layers[layer] = layers[layer]
                    .checked_add(entry.bytes)
                    .context("dense layer size overflow")?;
            }
        }
        let budget =
            DensePlacement::device_budget(free, total, fixed, transient_bytes, media_bytes)?;
        #[cfg(test)]
        let budget = DENSE_BUDGET
            .with(|replaced| replaced.get())
            .unwrap_or(budget);
        let active_layers = layer_exit.map_or(&layers[..], |(last, _)| &layers[..=last]);
        let allow_cache = layer_exit.is_none_or(|(_, visits)| visits > 1);
        let preliminary = DensePlacement::new(active_layers, None, budget, 0)?;
        if (allow_cache || active_layers.len() <= 2) && preliminary.slot_bytes == 0 {
            return Self::load_inner(
                dir,
                spec,
                d,
                crate::format::checkpoint::LoadPolicy::TextOnly,
                prefix_cache,
                layer_exit.map(|(last, _)| last),
            );
        }
        let ranges = Self::dense_ranges(dir, &manifest)?;
        ensure!(
            !prefix_cache,
            "prefix-cache identity for streamed dense weights is not bound"
        );
        let available_host = available_host
            .checked_sub(host_bytes)
            .context("dense host feature reservation exceeds available RAM")?;
        let supply_workers = crate::backend::gpu::weights::disk_read::dense_supply_workers(
            dir,
            &manifest,
            Some(runtime),
        )?
        .workers;
        let (_, mut plan, upload_slot) = Self::dense_host_fixed(
            active_layers,
            &ranges,
            budget,
            available_host,
            supply_workers,
            d.unified_pool()?,
            allow_cache,
        )?;
        if layer_exit.is_some() {
            plan.slots.resize(layers.len(), None);
            plan.host.resize(layers.len(), false);
        }
        ensure!(
            plan.slot_bytes > 0,
            "dense streaming placement produced zero slot bytes for {} active layers",
            active_layers.len()
        );
        let disk_layers = (0..layers.len())
            .filter(|&i| plan.slots[i].is_some() && !plan.host[i])
            .count();
        let supply_slots = if disk_layers > 0 {
            supply_workers.min(disk_layers) + usize::from(upload_slot)
        } else {
            0
        };
        #[cfg(feature = "cuda")]
        let (memory_bus_bits, copy_engines) = (
            d.ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?,
            d.ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT)?,
        );
        #[cfg(feature = "rocm")]
        let (memory_bus_bits, copy_engines) = (
            d.ctx.properties.memory_bus_bits,
            d.ctx.properties.async_engines,
        );
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"dense_placement": &plan, "fixed_bytes": fixed, "transient_bytes": transient_bytes, "host_available_bytes": available_host, "supply_workers": supply_workers, "supply_slots": supply_slots, "copy_engines": copy_engines, "memory_bus_bits": memory_bus_bits, "sms": d.info.sms})
            );
        }
        let started = Instant::now();
        let mut dense = DenseStreaming::new_with_upload_slot(
            dir,
            &manifest,
            plan,
            d,
            order.as_deref(),
            layer_exit.map(|(_, visits)| visits),
            (supply_workers, upload_slot),
        )?;
        let mut offsets = vec![0; layers.len()];
        let gemma = matches!(
            spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let q38 = spec.architecture == crate::model_spec::Architecture::Qwen35Text;
        let ((tensors, uploaded), _) =
            checkpoint_mapped(&mapped, d, Some(&manifest), false, |loader| {
                let mut tensors = BTreeMap::new();
                let mut processed = BTreeSet::new();
                let mut iter = manifest.entries.iter().peekable();
                Self::select_dense_half(
                    loader,
                    &manifest,
                    spec,
                    &d.info.arch,
                    crate::format::checkpoint::LoadPolicy::TextOnly,
                );
                while let Some((name, entry)) = iter.next() {
                    if !entry.load {
                        continue;
                    }
                    if let Some(order) = &order
                        && entry.is_linear_projection()
                        && let Some(layer) = entry.layer
                    {
                        let layer = layer as usize;
                        if processed.insert(layer) {
                            if dense.plan.slots[layer].is_some() {
                                emit_classic_streamed(
                                    loader,
                                    &mut tensors,
                                    &mut dense,
                                    &manifest,
                                    &order[layer],
                                    &mut offsets,
                                    layer,
                                )?;
                            } else {
                                emit_classic_resident(
                                    loader,
                                    &mut tensors,
                                    &manifest,
                                    &order[layer],
                                    layer,
                                )?;
                            }
                        }
                        continue;
                    }
                    if entry.is_linear_projection()
                        && let Some(layer) = entry.layer
                        && dense.plan.slots[layer as usize].is_some()
                    {
                        let layer = layer as usize;
                        let offset = offsets[layer];
                        ensure!(
                            entry.dtype != Dtype::F8_E4M3 || offset.is_multiple_of(16),
                            "FP8 {name} at slot offset {offset} is not 16-byte aligned"
                        );
                        let pointer = dense.pointer(layer, offset, entry.bytes)?;
                        offsets[layer] += entry.bytes;
                        dense.defer(loader, name, entry, layer, offset)?;
                        tensors.insert(
                            name.clone(),
                            StoredTensor::Slot {
                                pointer,
                                bytes: entry.bytes,
                            },
                        );
                        continue;
                    }
                    if gemma
                        && let Some(&(next_name, next_entry)) = iter.peek()
                        && StoredTensor::contiguous_projection_pair(entry, next_entry)
                        && next_entry
                            .layer
                            .is_none_or(|layer| dense.plan.slots[layer as usize].is_none())
                    {
                        iter.next();
                        let (first, second) = StoredTensor::load_pair(
                            loader,
                            (name, entry),
                            (next_name, next_entry),
                        )?;
                        tensors.insert(name.clone(), first);
                        tensors.insert(next_name.clone(), second);
                        continue;
                    }
                    tensors.insert(name.clone(), StoredTensor::load(loader, name, entry, q38)?);
                }
                Ok((tensors, loader.bytes))
            })?;
        dense.prime()?;
        ensure!(
            uploaded == fixed + dense.plan.resident_bytes,
            "dense resident byte count mismatch"
        );
        let bytes = uploaded
            .checked_add(2 * dense.plan.slot_bytes)
            .context("dense device extent overflow")?;
        let catalog = Self {
            dense: Some(dense),
            classic: order.map(|order| ClassicCatalog {
                order,
                #[cfg(feature = "cuda")]
                bindings: Vec::new(),
            }),
            linear_format: spec.linear_format,
            tensors,
            manifest,
            bytes,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            upload_content_sha256: None,
            upload_hashed_bytes: None,
            load_wall_ms: elapsed_ms(started),
        };
        #[cfg(feature = "cuda")]
        return catalog.bind_classic(&d.stream);
        #[cfg(not(feature = "cuda"))]
        Ok(catalog)
    }

    pub fn take_bf16(&mut self, name: &str, shape: &[usize]) -> Result<CudaSlice<bf16>> {
        let entry = self
            .manifest
            .entries
            .get(name)
            .context("BF16 manifest entry missing")?;
        anyhow::ensure!(
            entry.load && entry.dtype == safetensors::Dtype::BF16 && entry.shape == shape,
            "invalid BF16 tensor {name}"
        );
        match self.tensors.remove(name) {
            Some(StoredTensor::Bf16(buffer)) => Ok(buffer),
            _ => anyhow::bail!("tensor not uploaded as BF16: {name}"),
        }
    }

    /// Move shared global tensors into the existing Engine weight owner.
    pub fn take_globals(&mut self) -> Result<Weights> {
        let embed_name = if self.tensors.contains_key(glm5_next::GLM_EMBED_TOKENS) {
            glm5_next::GLM_EMBED_TOKENS
        } else if self.tensors.contains_key("model.embed_tokens.weight") {
            "model.embed_tokens.weight"
        } else if self.tensors.contains_key("lm.embed_tokens.weight") {
            "lm.embed_tokens.weight"
        } else {
            "language_model.embed_tokens.weight"
        };
        let norm_name = if self.tensors.contains_key(glm5_next::GLM_LANGUAGE_NORM) {
            glm5_next::GLM_LANGUAGE_NORM
        } else if self.tensors.contains_key("model.norm.weight") {
            "model.norm.weight"
        } else if self.tensors.contains_key("lm.norm.weight") {
            "lm.norm.weight"
        } else {
            "language_model.norm.weight"
        };
        let head_entry = self.tensors.get(glm5_next::GLM_LM_HEAD);
        let native_head = matches!(head_entry, Some(StoredTensor::Bytes(_)));
        let has_head = head_entry.is_some();
        let mut take = |name: &str| match self.tensors.remove(name) {
            Some(StoredTensor::Bf16(v)) => Ok(v),
            _ => anyhow::bail!("missing/non-BF16 global tensor {name}"),
        };
        let (embed, head) = if native_head {
            let embed = take(embed_name)?;
            let empty = embed.stream().alloc_zeros::<bf16>(0)?;
            (Some(embed), empty)
        } else if has_head {
            (Some(take(embed_name)?), take(glm5_next::GLM_LM_HEAD)?)
        } else {
            (None, take(embed_name)?)
        };
        Ok(Weights {
            embed,
            norm: Some(take(norm_name)?),
            head,
            layers: Vec::new(),
            bytes: self.bytes,
        })
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub fn take_layer_exit_globals(&self, d: &Device) -> Result<Weights> {
        Ok(Weights {
            embed: None,
            norm: None,
            head: d.stream.alloc_zeros::<bf16>(0)?,
            layers: Vec::new(),
            bytes: self.bytes,
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn layer_exit_embed(
        &self,
        dir: &Path,
    ) -> Result<(std::path::PathBuf, String, u64, [usize; 2])> {
        let (name, e) = self
            .manifest
            .entries
            .iter()
            .find(|(n, e)| {
                e.layer.is_none()
                    && e.dtype == Dtype::BF16
                    && e.shape.len() == 2
                    && n.ends_with("embed_tokens.weight")
            })
            .context("layer-exit BF16 embed_tokens entry missing")?;
        let base = e
            .data_start
            .checked_add(e.data_offsets[0])
            .context("embed offset overflow")?;
        Ok((
            dir.join(&e.shard),
            name.clone(),
            base,
            [e.shape[0], e.shape[1]],
        ))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn gather_embed_rows(
        (path, name, base, [vocab, hidden]): &(std::path::PathBuf, String, u64, [usize; 2]),
        ids: &[u32],
        fp16: bool,
    ) -> Result<Vec<bf16>> {
        let row_bytes = hidden.checked_mul(2).context("embed row overflow")?;
        let mut by_id: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (pos, &id) in ids.iter().enumerate() {
            ensure!(
                (id as usize) < *vocab,
                "token id {id} outside vocab {vocab}"
            );
            by_id.entry(id).or_default().push(pos);
        }
        let unique: Vec<(u32, Vec<usize>)> = by_id.into_iter().collect();
        let reqs: Vec<(u64, u64)> = unique
            .iter()
            .map(|&(id, _)| {
                Ok((
                    base.checked_add(u64::from(id) * row_bytes as u64)
                        .context("embed offset overflow")?,
                    row_bytes as u64,
                ))
            })
            .collect::<Result<_>>()?;
        let reader = crate::experts::disk::SpanReader::open(path, true)?;
        let align = reader.alignment;
        let chunk = (row_bytes as u64 + 2 * align) & !(align - 1);
        let mut staging = crate::experts::disk::AlignedBytes::new(
            usize::try_from(chunk)?,
            usize::try_from(align)?,
        )?;
        let mut out = vec![bf16::ZERO; ids.len() * hidden];
        let mut tmp = vec![0u8; if fp16 { row_bytes } else { 0 }];
        reader.read_spans(&reqs, chunk, &mut staging, |index, data| {
            let src = if fp16 {
                tmp.copy_from_slice(data);
                crate::format::tensors::bf16_weight_to_fp16(name, &mut tmp, false)?;
                tmp.as_slice()
            } else {
                ensure!(
                    crate::format::tensors::runtime_half_finite(data, Dtype::BF16),
                    "{name}: nonfinite BF16 embedding row"
                );
                data
            };
            let first = unique[index].1[0] * hidden;
            for (dst, pair) in out[first..first + hidden]
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                *dst = bf16::from_bits(u16::from_le_bytes(*pair));
            }
            for &pos in &unique[index].1[1..] {
                out.copy_within(first..first + hidden, pos * hidden);
            }
            Ok(())
        })?;
        Ok(out)
    }

    pub fn load(dir: &Path, spec: &crate::model_spec::ModelSpec, d: &Device) -> Result<Self> {
        Self::load_inner(
            dir,
            spec,
            d,
            crate::format::checkpoint::LoadPolicy::TextOnly,
            false,
            None,
        )
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub fn load_for_prefix_cache(
        dir: &Path,
        spec: &crate::model_spec::ModelSpec,
        d: &Device,
    ) -> Result<Self> {
        Self::load_inner(
            dir,
            spec,
            d,
            crate::format::checkpoint::LoadPolicy::TextOnly,
            true,
            None,
        )
    }

    pub fn load_with_policy(
        dir: &Path,
        spec: &crate::model_spec::ModelSpec,
        d: &Device,
        policy: crate::format::checkpoint::LoadPolicy,
    ) -> Result<Self> {
        Self::load_inner(dir, spec, d, policy, false, None)
    }

    fn load_inner(
        dir: &Path,
        spec: &crate::model_spec::ModelSpec,
        d: &Device,
        policy: crate::format::checkpoint::LoadPolicy,
        hash_uploads: bool,
        last_layer: Option<usize>,
    ) -> Result<Self> {
        let started = std::time::Instant::now();
        let phase = Instant::now();
        let mapped = MappedCheckpoint::open(dir)?;
        let mapped_open_ms = elapsed_ms(phase);
        let phase = Instant::now();
        let mut manifest = mapped.manifest(spec, policy)?;
        if let Some(last) = last_layer {
            Self::truncate_layer_exit(&mut manifest, last);
        }
        let manifest_ms = elapsed_ms(phase);
        let upload_bytes = manifest
            .entries
            .values()
            .filter(|entry| upload_entry(entry))
            .try_fold(0usize, |sum, entry| {
                sum.checked_add(entry.bytes)
                    .context("resident upload byte count overflow")
            })?;
        ensure!(
            !hash_uploads || upload_bytes == manifest.resident_bytes,
            "prefix-cache identity does not cover deferred expert bytes: uploaded={upload_bytes} selected={}",
            manifest.resident_bytes
        );
        let gemma = matches!(
            spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let q38 = spec.architecture == crate::model_spec::Architecture::Qwen35Text;
        let classic = classic_order(dir, spec)?;
        let phase = Instant::now();
        let ((tensors, bytes, upload_timings), upload_digest) =
            checkpoint_mapped(&mapped, d, Some(&manifest), hash_uploads, |loader| {
                #[cfg(feature = "cuda")]
                if spec.linear_format == crate::model_spec::LinearFormat::NvFp4
                    && d.info.arch.fp16_stored_half()
                {
                    for (name, entry) in &manifest.entries {
                        if entry.load
                            && let Some(stem) = name.strip_suffix(".weight_scale_2")
                        {
                            loader.check_nvfp4_f16(stem)?;
                        }
                    }
                }
                #[cfg(feature = "cuda")]
                if let crate::model_spec::LinearFormat::Fp8E4m3Block { block, scale_dtype } =
                    spec.linear_format
                    && scale_dtype == Dtype::BF16
                    && d.info.arch.fp16_stored_half()
                {
                    let block = block.map(|v| v as usize);
                    for (name, entry) in &manifest.entries {
                        if entry.load
                            && entry.dtype == Dtype::F8_E4M3
                            && let Some(scale_name) = entry.scale_name.as_deref()
                        {
                            loader.check_fp8_block_f16(name, scale_name, &entry.shape, block)?;
                        }
                    }
                }
                let mut tensors = BTreeMap::new();
                let mut processed = BTreeSet::new();
                let mut iter = manifest.entries.iter().peekable();
                Self::select_dense_half(loader, &manifest, spec, &d.info.arch, policy);
                while let Some((name, entry)) = iter.next() {
                    if !entry.load {
                        continue;
                    }
                    if !upload_entry(entry) {
                        ensure!(
                            loader.seen.insert(name.clone()),
                            "expert tensor delegated twice: name={name}"
                        );
                        continue;
                    }
                    if let Some(order) = &classic
                        && entry.is_linear_projection()
                        && let Some(layer) = entry.layer
                    {
                        let layer = layer as usize;
                        if processed.insert(layer) {
                            emit_classic_resident(
                                loader,
                                &mut tensors,
                                &manifest,
                                &order[layer],
                                layer,
                            )?;
                        }
                        continue;
                    }
                    if gemma
                        && let Some(&(next_name, next_entry)) = iter.peek()
                        && StoredTensor::contiguous_projection_pair(entry, next_entry)
                    {
                        iter.next();
                        let (first, second) = StoredTensor::load_pair(
                            loader,
                            (name, entry),
                            (next_name, next_entry),
                        )?;
                        tensors.insert(name.clone(), first);
                        tensors.insert(next_name.clone(), second);
                        continue;
                    }
                    let value = StoredTensor::load(loader, name, entry, q38)?;
                    tensors.insert(name.clone(), value);
                }
                Ok((tensors, loader.bytes, loader.timings))
            })?;
        let checkpoint_wall_ms = elapsed_ms(phase);
        ensure!(
            bytes == upload_bytes,
            "resident/upload byte count mismatch: uploaded={bytes} planned={upload_bytes} selected={}",
            manifest.resident_bytes
        );
        let load_wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"weight_load_phase": {
                    "bytes": bytes,
                    "tensors": tensors.len(),
                    "load_wall_ms": load_wall_ms,
                    "mapped_open_ms": mapped_open_ms,
                    "manifest_ms": manifest_ms,
                    "checkpoint_wall_ms": checkpoint_wall_ms,
                    "chunk_bytes": UPLOAD_CHUNK_BYTES,
                    "timings": upload_timings
                }})
            );
        }
        #[cfg(feature = "cuda")]
        let catalog = Self {
            dense: None,
            classic: classic.map(|order| ClassicCatalog {
                order,
                bindings: Vec::new(),
            }),
            linear_format: spec.linear_format,
            tensors,
            manifest,
            bytes,
            upload_content_sha256: upload_digest.as_ref().map(|x| x.1.clone()),
            upload_hashed_bytes: upload_digest.map(|x| x.0),
            load_wall_ms,
        };
        #[cfg(feature = "cuda")]
        return catalog.bind_classic(&d.stream);
        #[cfg(not(feature = "cuda"))]
        Ok(Self {
            #[cfg(feature = "rocm")]
            dense: None,
            classic: classic.map(|order| ClassicCatalog { order }),
            linear_format: spec.linear_format,
            tensors,
            manifest,
            bytes,
            #[cfg(feature = "rocm")]
            upload_content_sha256: upload_digest.as_ref().map(|x| x.1.clone()),
            upload_hashed_bytes: upload_digest.map(|x| x.0),
            load_wall_ms,
        })
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn bf16_mut(&mut self, name: &str) -> Result<&mut CudaSlice<bf16>> {
        match self.tensors.get_mut(name) {
            Some(StoredTensor::Bf16(v)) => Ok(v),
            _ => anyhow::bail!("missing/non-BF16 tensor {name}"),
        }
    }

    pub fn bf16(&self, name: &str) -> Result<&CudaSlice<bf16>> {
        match self.tensors.get(name) {
            Some(StoredTensor::Bf16(v)) => Ok(v),
            _ => anyhow::bail!("missing/non-BF16 tensor {name}"),
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn matrix(
        &self,
        stream: &Arc<CudaStream>,
        name: &str,
    ) -> Result<crate::backend::gpu::contracts::Tensor<bf16, 2>> {
        let entry = self
            .manifest
            .entries
            .get(name)
            .context("matrix manifest entry missing")?;
        ensure!(
            entry.shape.len() >= 2,
            "matrix manifest rank differs: {name}"
        );
        let rows = u32::try_from(entry.shape[0])?;
        let width = u32::try_from(entry.shape[1..].iter().product::<usize>())?;
        match self.tensors.get(name) {
            Some(StoredTensor::Bf16(values)) => crate::backend::gpu::contracts::view(
                values,
                stream,
                0,
                [rows, width],
                [u64::from(width), 1],
            ),
            Some(StoredTensor::Bf16Pair {
                buffer,
                offset,
                len,
            }) => {
                ensure!(
                    *len == (rows as usize) * (width as usize),
                    "paired matrix slice extent differs: {name}"
                );
                crate::backend::gpu::contracts::view(
                    buffer,
                    stream,
                    *offset,
                    [rows, width],
                    [u64::from(width), 1],
                )
            }
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Some(StoredTensor::Slot { pointer, bytes }) => unsafe {
                crate::backend::gpu::contracts::Tensor::new(
                    *pointer,
                    [rows, width],
                    [u64::from(width), 1],
                    *bytes as u64,
                )
            },
            _ => anyhow::bail!("missing/non-BF16 tensor {name}"),
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn vector(
        &self,
        stream: &Arc<CudaStream>,
        name: &str,
    ) -> Result<crate::backend::gpu::contracts::Tensor<bf16, 1>> {
        let values = self.bf16(name)?;
        crate::backend::gpu::contracts::view(values, stream, 0, [u32::try_from(values.len())?], [1])
    }
}
