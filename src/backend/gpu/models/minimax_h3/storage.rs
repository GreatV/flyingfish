use super::{
    budget_fill::{
        Element, EntryReader, FillCast, H3Budget, ResidentRingRequest, ResidentRingSpec,
        build_resident_chunks, execute_resident_ring, plan_resident_ring, upload_runtime_half,
    },
    launch::{BlockContext, StoredPtrs, apply_linear, pointer},
    placement::VectorArenaLayout,
};
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::CudaViewMut;
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::DevicePtrMut;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::convrot::ProductKernel;
use crate::backend::gpu::ops::linear::LinearBiasMode;
use crate::backend::gpu::weights::DequantCopy;
use crate::backend::gpu::weights::QuantKernels;
use crate::backend::gpu::weights::quant_source_finite;
use crate::format::checkpoint::TensorManifest;
use crate::format::gguf::GgmlType;
use crate::models::minimax_h3::AdalnPlan;
use crate::models::minimax_h3::H3Spec;
use crate::models::minimax_h3::LinearStorage;
use crate::models::minimax_h3::MODALITIES;
use crate::models::minimax_h3::adaln_pair_offset;
use crate::models::minimax_h3::adaln_tags;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::Dtype;
use std::{
    collections::BTreeMap,
    path::Path,
    rc::Rc,
    sync::{Arc, OnceLock},
};

pub(super) fn matrix<T: crate::backend::gpu::DeviceRepr + Copy>(
    b: &CudaSlice<T>,
    s: &Arc<CudaStream>,
    rows: usize,
    width: usize,
) -> Result<Tensor<T, 2>> {
    view(
        b,
        s,
        0,
        [u32::try_from(rows)?, u32::try_from(width)?],
        [width as u64, 1],
    )
}

pub(super) fn vector<T: crate::backend::gpu::DeviceRepr + Copy>(
    b: &CudaSlice<T>,
    s: &Arc<CudaStream>,
) -> Result<Tensor<T, 1>> {
    view(b, s, 0, [u32::try_from(b.len())?], [1])
}

/// Setup-time modulation tables, BF16: block rows `[layers, pairs, 6 * hidden]` in `AdalnPlan::pairs` order
/// (shift, scale, gate for attention, then for the FFN) and output-norm rows `[timesteps, 2 * hidden]` (shift, scale).
pub(crate) struct AdalnTable {
    pub blocks: CudaSlice<bf16>,
    pub norm_out: CudaSlice<bf16>,
    #[cfg(test)]
    pub(super) ring_slots: Option<usize>,
}

impl AdalnTable {
    fn elements(spec: &H3Spec, plan: &AdalnPlan) -> Result<(usize, usize)> {
        let h = spec.hidden as u128;
        Ok((
            usize::try_from(spec.layers as u128 * plan.pairs.len() as u128 * 6 * h)?,
            usize::try_from(plan.timesteps.len() as u128 * 2 * h)?,
        ))
    }

    pub(in crate::backend::gpu::models) fn image_bytes(
        spec: &H3Spec,
        plan: &AdalnPlan,
    ) -> Result<(usize, usize)> {
        let h = spec.hidden as u128;
        let time = plan.timesteps.len() as u128;
        let dim = spec.time_dim as u128;
        let norm = 2 * h;
        let compact = 6 * h * adaln_tags(&plan.pairs).len() as u128;
        let (blocks, output) = Self::elements(spec, plan)?;
        let retained = 2 * (blocks as u128 + output as u128);
        let compact_build = 2 * (time * dim + compact * (dim + 1 + time) + norm * (dim + 1));
        let rows = Self::time_rows(plan)?.1.len() as u128;
        let hidden = spec.time_hidden as u128;
        let freq = spec.freq_dim as u128;
        let first = hidden * (freq + 1) + rows * (freq + hidden);
        let second = dim * (hidden + 1) + rows * (hidden + dim);
        let time_peak = 4 * (freq / 2 + rows + first.max(second));
        let temporary = compact_build.max(time_peak.saturating_sub(retained));
        Ok((usize::try_from(retained)?, usize::try_from(temporary)?))
    }

    /// Rows of each evaluation's F32 linears and the schedule index of each row.
    fn time_rows(plan: &AdalnPlan) -> Result<(Vec<usize>, Vec<usize>)> {
        let n = plan.timesteps.len();
        ensure!(n > 0, "empty AdaLN schedule");
        if plan.row_timesteps.is_empty() {
            return Ok((vec![n], (0..n).collect()));
        }
        let mut batches = Vec::with_capacity(plan.row_timesteps.len());
        let mut rows = Vec::new();
        let mut seen = vec![false; n];
        for step in &plan.row_timesteps {
            let start = rows.len();
            for &i in step {
                let i = i as usize;
                ensure!(i < n, "AdaLN timestep index {i} outside {n}");
                if !seen[i] {
                    seen[i] = true;
                    rows.push(i);
                }
            }
            ensure!(start < rows.len(), "empty AdaLN evaluation");
            rows[start..].sort_unstable();
            for &i in &rows[start..] {
                seen[i] = false;
            }
            batches.push(rows.len() - start);
        }
        Ok((batches, rows))
    }

    fn time_input(
        d: &Device,
        blas: &Blas,
        source: &mut Source<'_>,
        spec: &H3Spec,
        plan: &AdalnPlan,
    ) -> Result<CudaSlice<bf16>> {
        let s = &d.stream;
        let (batches, rows) = Self::time_rows(plan)?;
        let n = rows.len();
        let half = spec.freq_dim / 2;
        ensure!(
            half > 0 && spec.freq_dim == 2 * half,
            "invalid AdaLN sinusoid width"
        );
        let module = cubin::module(&d.ctx, "vision_ops")?;
        let frequencies = s.alloc_zeros::<f32>(half)?;
        let freq = module.load_function("geometric_frequencies_f32")?;
        let sinusoid = module.load_function("sinusoidal_embed_f32")?;
        let silu = module.load_function("vision_add_row_silu_f32")?;
        #[cfg(feature = "rocm")]
        let bias = module.load_function("vision_bias_f32")?;
        let half32 = u32::try_from(half)?;
        let count = u32::try_from(n)?;
        unsafe {
            s.launch_builder(&freq)
                .arg(&frequencies)
                .arg(&half32)
                .arg(&(-10000.0f32.ln()))
                .launch(flat(half))?;
        }
        let mut embed = |prefix: &str, times: &[f32]| -> Result<CudaSlice<f32>> {
            let t = s.clone_htod(&rows.iter().map(|&i| times[i]).collect::<Vec<_>>())?;
            let mut x = s.alloc_zeros::<f32>(n * spec.freq_dim)?;
            unsafe {
                s.launch_builder(&sinusoid)
                    .arg(&t)
                    .arg(&frequencies)
                    .arg(&x)
                    .arg(&count)
                    .arg(&half32)
                    .arg(&0i32)
                    .launch(flat(n * half))?;
            }
            for (layer, input, output) in [
                (1, spec.freq_dim, spec.time_hidden),
                (2, spec.time_hidden, spec.time_dim),
            ] {
                let name = format!("{prefix}time_embedder.linear_{layer}");
                let weight = source.tensor::<f32>(s, &format!("{name}.weight"), input * output)?;
                let b = source.tensor::<f32>(s, &format!("{name}.bias"), output)?;
                let y = s.alloc_zeros::<f32>(n * output)?;
                let mut start = 0;
                for &batch in &batches {
                    let part = |data: &CudaSlice<f32>, width: usize| {
                        view(
                            data,
                            s,
                            start * width,
                            [u32::try_from(batch)?, u32::try_from(width)?],
                            [width as u64, 1],
                        )
                    };
                    let w = matrix(&weight, s, output, input)?;
                    let src = part(&x, input)?;
                    let mut dst = TensorMut(part(&y, output)?);
                    #[cfg(feature = "cuda")]
                    blas.linear_f32_affine(w, vector(&b, s)?, src, &mut dst)?;
                    #[cfg(feature = "rocm")]
                    blas.linear_f32(w, src, &mut dst)?;
                    start += batch;
                }
                if layer == 1 || plan.endpoints.is_empty() {
                    let add = if cfg!(feature = "rocm") {
                        pointer(&b, s)
                    } else {
                        0u64
                    };
                    unsafe {
                        s.launch_builder(&silu)
                            .arg(&y)
                            .arg(&add)
                            .arg(&y)
                            .arg(&u32::try_from(n * output)?)
                            .arg(&u32::try_from(output)?)
                            .launch(flat(n * output))?;
                    }
                } else {
                    #[cfg(feature = "rocm")]
                    unsafe {
                        s.launch_builder(&bias)
                            .arg(&y)
                            .arg(&b)
                            .arg(&y)
                            .arg(&count)
                            .arg(&u32::try_from(output)?)
                            .launch(flat(n * output))?;
                    }
                }
                x = y;
            }
            Ok(x)
        };
        let hyperflow = spec.is_hyperflow()?;
        ensure!(
            plan.endpoints.len() == if hyperflow { plan.timesteps.len() } else { 0 },
            "AdaLN endpoint schedule mismatch"
        );
        let current = embed("", &plan.timesteps)?;
        if hyperflow {
            let gate = spec.hyperflow_gate.context("HyperFlow gate")?;
            ensure!(gate.is_finite(), "non-finite HyperFlow gate");
            let endpoint = embed("endpoint_", &plan.endpoints)?;
            let mix = module.load_function("lerp_silu_f32")?;
            unsafe {
                s.launch_builder(&mix)
                    .arg(&current)
                    .arg(&endpoint)
                    .arg(&gate)
                    .arg(&u32::try_from(current.len())?)
                    .launch(flat(current.len()))?;
            }
        }
        let activated = s.clone_dtoh(&current)?;
        let mut table = vec![bf16::NAN; plan.timesteps.len() * spec.time_dim];
        for (&idx, values) in rows.iter().zip(activated.chunks_exact(spec.time_dim)) {
            let dest = &mut table[idx * spec.time_dim..][..spec.time_dim];
            if dest[0].is_nan() {
                for (out, &v) in dest.iter_mut().zip(values) {
                    *out = bf16::from_f32(v);
                }
            }
        }
        ensure!(
            activated.iter().all(|v| v.is_finite()) && crate::format::tensors::bf16_finite(&table),
            "non-finite or missing AdaLN time input"
        );
        upload_runtime_half(s, d.info.arch.fp16_stored_half(), "adaln", &table)
    }

    /// Kept blocks: `[6 * hidden * tags, time_dim]` projection of the plan embedding over the plan's addressed
    /// modality tags (full 3-tag tables read every block), bias before output rounding, keeping the addressed
    /// `(timestep, tag)` slices. HyperFlow's embedding is SiLU of `mix_temb` on the two f32
    /// time embedders, rounded to BF16. When the Lt operand is FP16, the upload stores that
    /// encoding. A dropped block's modulation rows stay zero.
    #[cfg(test)]
    pub(crate) fn build(
        d: &Device,
        blas: &mut Blas,
        transformer_dir: &Path,
        manifest: &TensorManifest,
        spec: &H3Spec,
        plan: &AdalnPlan,
    ) -> Result<Self> {
        Self::build_with_budget(d, blas, transformer_dir, manifest, spec, plan, None)
    }

    pub(super) fn build_with_budget(
        d: &Device,
        blas: &mut Blas,
        transformer_dir: &Path,
        manifest: &TensorManifest,
        spec: &H3Spec,
        plan: &AdalnPlan,
        ring_budget: Option<&H3Budget>,
    ) -> Result<Self> {
        let s = &d.stream;
        let timesteps = plan.timesteps.len();
        let width = 6 * spec.hidden;
        let modulation = width * MODALITIES as usize;
        let mut source = Source::new(transformer_dir, manifest, d.info.arch.fp16_stored_half());
        let check = GgufFp16Check::for_source(s, &source)?;
        let x = Self::time_input(d, blas, &mut source, spec, plan)?;
        let tags = adaln_tags(&plan.pairs);
        let compact = width * tags.len();
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_adaln_spans": {"tags": tags, "compact_modulation": compact,
                "full_modulation": modulation, "weight_block_bytes": width * spec.time_dim * 2,
                "bias_block_bytes": 2 * width}})
            );
        }
        let mut weight = s.alloc_zeros::<bf16>(compact * spec.time_dim)?;
        let mut bias = s.alloc_zeros::<bf16>(compact)?;
        let y = s.alloc_zeros::<bf16>(timesteps * compact)?;
        let (block_elements, norm_elements) = Self::elements(spec, plan)?;
        let mut blocks = s.alloc_zeros::<bf16>(block_elements)?;
        let mode = LinearBiasMode::BeforeOutputRound;
        blas.prepare_biased(
            u32::try_from(timesteps)?,
            u32::try_from(compact)?,
            u32::try_from(spec.time_dim)?,
            vector(&bias, s)?,
            mode,
        )?;
        let dropped = spec.dropped_blocks.as_deref().unwrap_or(&[]);
        let weight_block = width * spec.time_dim * 2;
        let layers: Vec<_> = (0..spec.layers)
            .filter(|layer| !dropped.contains(layer))
            .collect();
        let mut project = |layer: usize,
                           weight_name: String,
                           weight: &CudaSlice<bf16>,
                           bias: &CudaSlice<bf16>|
         -> Result<()> {
            let input = matrix(&x, s, timesteps, spec.time_dim)?;
            let output = matrix(&y, s, timesteps, compact)?;
            blas.linear_biased(
                matrix(weight, s, compact, spec.time_dim)?,
                vector(bias, s)?,
                input,
                &mut TensorMut(output),
                mode,
            )?;
            if let Some(check) = &check {
                check.scan(s, check.register([weight_name])?, input, output)?;
            }
            for (pair, &(t, tag)) in plan.pairs.iter().enumerate() {
                let source = adaln_pair_offset(&tags, width, t, tag)?;
                let target = (layer * plan.pairs.len() + pair) * width;
                s.memcpy_dtod(
                    &y.slice(source..source + width),
                    &mut blocks.slice_mut(target..target + width),
                )?;
            }
            Ok(())
        };
        let pipeline = if let Some(budget) = ring_budget
            .filter(|_| !layers.is_empty() && manifest.entries.values().all(|e| e.quant.is_none()))
        {
            source.reader = EntryReader::new(transformer_dir);
            let cast = if source.fp16_weights {
                FillCast::Bf16ToFp16
            } else {
                FillCast::Raw
            };
            let mut requests = Vec::new();
            for &layer in &layers {
                for (suffix, bytes, dst) in [
                    ("weight", weight_block, pointer(&weight, s)),
                    ("bias", 2 * width, pointer(&bias, s)),
                ] {
                    let name = format!("transformer_blocks.{layer}.adaln_proj.linear.{suffix}");
                    let tensor = manifest
                        .entries
                        .get(&name)
                        .with_context(|| format!("manifest lacks {name}"))?;
                    ensure!(
                        tensor.dtype == Dtype::BF16,
                        "{name}: expected BF16, found {:?}",
                        tensor.dtype
                    );
                    for (index, &tag) in tags.iter().enumerate() {
                        let first = bytes
                            .checked_mul(usize::from(tag))
                            .with_context(|| format!("{name}: tag offset overflow"))?;
                        let mut entry = tensor.clone();
                        entry.data_start = tensor.file_offset(&name, first, bytes)?;
                        entry.data_offsets = [0, u64::try_from(bytes)?];
                        entry.bytes = bytes;
                        let offset = index
                            .checked_mul(bytes)
                            .with_context(|| format!("{name}: compact offset overflow"))?;
                        let destination = dst
                            .checked_add(u64::try_from(offset)?)
                            .with_context(|| format!("{name}: compact pointer overflow"))?;
                        requests.push(ResidentRingRequest {
                            name: name.clone(),
                            entry,
                            destination,
                            dest_len: bytes,
                            cast,
                        });
                    }
                }
            }
            let specs = requests
                .iter()
                .map(|r| ResidentRingSpec {
                    src_bytes: r.entry.bytes,
                    cast,
                })
                .collect::<Vec<_>>();
            let shards = requests
                .iter()
                .map(|r| &r.entry.shard)
                .collect::<std::collections::BTreeSet<_>>()
                .len();
            let video = tags.len() == MODALITIES as usize;
            let component = if video { "video-adaln" } else { "image-adaln" };
            let mut available = budget.clone();
            if available.unified_pool {
                let (retained, temporary) = Self::image_bytes(spec, plan)?;
                available.charge_device("image-adaln table", retained)?;
                available.charge_device("image-adaln workspace", temporary)?;
            }
            let ring = plan_resident_ring(component, transformer_dir, &specs, shards, &available)?;
            ensure!(
                video || ring.ring,
                "image-adaln: insufficient host budget for two ring slots"
            );
            ring.ring.then_some((requests, ring))
        } else {
            None
        };
        #[cfg(test)]
        let ring_slots = pipeline.as_ref().map(|(_, p)| p.in_flight);
        if let Some((requests, ring)) = pipeline {
            let chunks = build_resident_chunks(&requests, ring.chunk_bytes)?;
            let group = 2 * tags.len();
            execute_resident_ring(
                d,
                transformer_dir,
                &requests,
                &chunks,
                &ring,
                group,
                |index| {
                    s.wait(
                        &d.upload
                            .record_event(Some(crate::backend::gpu::EVENT_DISABLE_TIMING))?,
                    )?;
                    project(
                        layers[index],
                        requests[index * group].name.clone(),
                        &weight,
                        &bias,
                    )?;
                    d.upload
                        .wait(&s.record_event(Some(crate::backend::gpu::EVENT_DISABLE_TIMING))?)?;
                    Ok(())
                },
            )?;
        } else {
            for layer in layers {
                let base = format!("transformer_blocks.{layer}.adaln_proj.linear");
                let weight_name = format!("{base}.weight");
                let quantized = manifest
                    .entries
                    .get(&weight_name)
                    .with_context(|| format!("manifest lacks {weight_name}"))?
                    .quant
                    .is_some();
                if quantized {
                    // GGUF adaln tensors are single quantized tensors; every quantized plan addresses all
                    // modality blocks, so the compact buffers already span the whole tensor.
                    ensure!(
                        tags.len() == MODALITIES as usize,
                        "{weight_name}: quantized tensor with a {}-tag plan",
                        tags.len()
                    );
                    source.fill(s, &weight_name, &mut weight.slice_mut(..))?;
                    source.fill(s, &format!("{base}.bias"), &mut bias.slice_mut(..))?;
                } else {
                    for (index, &tag) in tags.iter().enumerate() {
                        let first = usize::from(tag);
                        source.fill_span(
                            s,
                            &weight_name,
                            first * weight_block,
                            weight_block,
                            &mut weight.slice_mut(
                                index * width * spec.time_dim..(index + 1) * width * spec.time_dim,
                            ),
                        )?;
                        source.fill_span(
                            s,
                            &format!("{base}.bias"),
                            first * 2 * width,
                            2 * width,
                            &mut bias.slice_mut(index * width..(index + 1) * width),
                        )?;
                    }
                }
                project(layer, weight_name, &weight, &bias)?;
            }
        }
        let norm = 2 * spec.hidden;
        let mut norm_weight = s.alloc_zeros::<bf16>(norm * spec.time_dim)?;
        let mut norm_bias = s.alloc_zeros::<bf16>(norm)?;
        for (suffix, buffer) in [("weight", &mut norm_weight), ("bias", &mut norm_bias)] {
            let name = format!("norm_out.linear.{suffix}");
            source.fill(s, &name, &mut buffer.slice_mut(..))?;
        }
        let norm_out = s.alloc_zeros::<bf16>(norm_elements)?;
        blas.prepare_biased(
            u32::try_from(timesteps)?,
            u32::try_from(norm)?,
            u32::try_from(spec.time_dim)?,
            vector(&norm_bias, s)?,
            mode,
        )?;
        let input = matrix(&x, s, timesteps, spec.time_dim)?;
        let output = matrix(&norm_out, s, timesteps, norm)?;
        blas.linear_biased(
            matrix(&norm_weight, s, norm, spec.time_dim)?,
            vector(&norm_bias, s)?,
            input,
            &mut TensorMut(output),
            mode,
        )?;
        if let Some(check) = &check {
            check.scan(
                s,
                check.register(["norm_out.linear.weight".to_owned()])?,
                input,
                output,
            )?;
            check.finish(s)?;
        }
        s.synchronize()?;
        for (name, table) in [("adaln.blocks", &blocks), ("adaln.norm_out", &norm_out)] {
            ensure!(
                !table.is_empty() && pointer(table, s) != 0,
                "{name} is not device-resident"
            );
        }
        Ok(Self {
            blocks,
            norm_out,
            #[cfg(test)]
            ring_slots,
        })
    }

    pub(in crate::backend::gpu::models) fn device_bytes(&self) -> usize {
        (self.blocks.len() + self.norm_out.len()) * std::mem::size_of::<bf16>()
    }
}

/// Initial FFN chunk ceiling before weight placement.
pub(super) const FFN_CHUNK_ROWS: usize = 1024;

/// Rows per FFN chunk: `rows` split evenly over `ceil(rows / FFN_CHUNK_ROWS)` chunks, so the tail chunk holds at
/// least `chunk - (chunks - 1)` rows.
pub(super) fn ffn_chunk(rows: usize) -> usize {
    rows.div_ceil(rows.div_ceil(FFN_CHUNK_ROWS))
}

pub(super) fn ffn_projection_family(base_family: bool, index: usize) -> bool {
    index >= 2 || base_family
}

#[cfg(any(test, feature = "cuda"))]
pub(super) const QUALIFIED_ROLES: [usize; 4] = [Q, FF_IN, FF_OUT, OUT];

#[cfg(any(test, feature = "cuda"))]
pub(super) fn qualification_plan_family(base_family: bool, role: usize) -> bool {
    base_family && matches!(role, FF_IN | FF_OUT)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FfnStorage {
    FullAlias,
    HalfAlias,
    PaddedHalfAlias,
    Owned,
}

impl FfnStorage {
    pub(super) fn gated_pitch(self, ffn: usize) -> usize {
        ffn + 128 * usize::from(self == Self::PaddedHalfAlias)
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::FullAlias => "full_alias",
            Self::HalfAlias => "half_alias",
            Self::PaddedHalfAlias => "padded_half_alias",
            Self::Owned => "owned",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FfnPlan {
    pub(crate) chunk: usize,
    pub(crate) storage: FfnStorage,
    pub(crate) allocation: usize,
    pub(crate) workspace: usize,
    pub(crate) tensor_cost: f64,
    pub(crate) launches: usize,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::backend::gpu::models) struct BoundFfn {
    pub(in crate::backend::gpu::models) rows: usize,
    pub(in crate::backend::gpu::models) plan: FfnPlan,
    pub(in crate::backend::gpu::models) workspace_budget: usize,
}

impl BoundFfn {
    pub(in crate::backend::gpu::models) fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "rows": self.rows,
            "chunk": self.plan.chunk,
            "chunks": self.rows.div_ceil(self.plan.chunk),
            "tail": self.rows % self.plan.chunk,
            "storage": self.plan.storage.as_str(),
            "allocation_bytes": self.plan.allocation,
            "workspace_bytes": self.plan.workspace,
            "workspace_budget_bytes": self.workspace_budget,
            "estimated_tensor_cost": self.plan.tensor_cost,
            "estimated_launches_per_block": self.plan.launches,
        })
    }
}

/// Real per-block FFN weight bytes, FLOPs/row, and sensed hardware throughput for chunk costing.
#[derive(Clone, Copy, Debug)]
pub(super) struct FfnBlockProfile {
    pub(super) dense_in_blocks: usize,
    pub(super) dense_out_blocks: usize,
    pub(super) int8_in_blocks: usize,
    pub(super) int8_out_blocks: usize,
    lowrank_blocks: usize,
    pub(super) kept_blocks: usize,
    lowrank_flops_per_row: f64,
    pub(super) reload_weight_bytes: f64,
    pub(super) peak_bf16_ops_s: f64,
    peak_int8_ops_s: f64,
    pub(super) memory_bytes_per_second: f64,
    #[cfg(feature = "rocm")]
    pub(super) visits: usize,
    pub(super) sms: usize,
    convrot_tile_m: usize,
    convrot_tile_n: usize,
}

impl FfnBlockProfile {
    pub(super) fn has_dense_ffn(&self) -> bool {
        self.dense_in_blocks > 0 || self.dense_out_blocks > 0
    }

    pub(super) fn from_manifest(
        spec: &H3Spec,
        manifest: &TensorManifest,
        lora_rank: usize,
        info: &crate::backend::setup::DeviceInfo,
    ) -> Result<Self> {
        ensure!(
            info.sms > 0
                && info.memory_bytes_per_second.is_finite()
                && info.memory_bytes_per_second > 0.0,
            "invalid device topology for FFN profile"
        );
        let peak_bf16_ops_s = info.peak_tensor_ops_per_second(false)?;
        let peak_int8_ops_s = info.peak_tensor_ops_per_second(true)?;
        let (tile_m, tile_n) = ProductKernel::MFastLdsm { stages: 2 }.tile_dims(&info.arch);
        let hyperflow = spec.is_hyperflow()?;
        let dropped = spec.dropped_blocks.as_deref().unwrap_or(&[]);
        let (h, f) = (spec.hidden, spec.ffn);
        let mut kept_blocks = 0usize;
        let mut dense_in_blocks = 0usize;
        let mut dense_out_blocks = 0usize;
        let mut int8_in_blocks = 0usize;
        let mut int8_out_blocks = 0usize;
        let mut lowrank_blocks = 0usize;
        let mut lowrank_flops_sum = 0.0f64;
        let mut reload_weight_sum = 0.0f64;
        let lora_bytes = if !hyperflow && lora_rank > 0 {
            (lora_rank * (h + 2 * f) + lora_rank * (f + h)) * std::mem::size_of::<bf16>()
        } else {
            0
        };
        for layer in 0..spec.layers {
            if hyperflow && dropped.contains(&layer) {
                continue;
            }
            kept_blocks += 1;
            let mut block_bytes = lora_bytes;
            let mut block_lowrank = false;
            for (is_in, suffix, out, input) in
                [(true, "ff.net.0.proj", 2 * f, h), (false, "ff.net.2", h, f)]
            {
                let prefix = format!("transformer_blocks.{layer}.{suffix}");
                let qweight_key = format!("{prefix}.qweight");
                let down_key = format!("{prefix}.down.weight");
                let up_key = format!("{prefix}.up.weight");
                let weight_key = format!("{prefix}.weight");
                if let Some(entry) = manifest.entries.get(&qweight_key) {
                    if is_in {
                        int8_in_blocks += 1;
                    } else {
                        int8_out_blocks += 1;
                    }
                    block_bytes = block_bytes
                        .checked_add(entry.bytes)
                        .context("Int8 FFN weight bytes")?;
                    if let Some(scale) = manifest.entries.get(&format!("{prefix}.wscale")) {
                        block_bytes = block_bytes
                            .checked_add(scale.bytes)
                            .context("Int8 FFN wscale bytes")?;
                    }
                } else if let (Some(down), Some(up)) = (
                    manifest.entries.get(&down_key),
                    manifest.entries.get(&up_key),
                ) {
                    block_lowrank = true;
                    block_bytes = block_bytes
                        .checked_add(down.bytes)
                        .and_then(|n| n.checked_add(up.bytes))
                        .context("LowRank FFN weight bytes")?;
                    let rank = spec
                        .lowrank_ranks
                        .as_ref()
                        .and_then(|ranks| ranks.get(&prefix))
                        .copied()
                        .with_context(|| format!("{prefix}: missing low-rank rank"))?;
                    let pitch = crate::models::minimax_h3::stored_low_rank_pitch(rank);
                    lowrank_flops_sum +=
                        2.0 * ((pitch as f64) * (input as f64) + (out as f64) * (rank as f64));
                } else if let Some(entry) = manifest.entries.get(&weight_key) {
                    if is_in {
                        dense_in_blocks += 1;
                    } else {
                        dense_out_blocks += 1;
                    }
                    block_bytes = block_bytes
                        .checked_add(entry.bytes)
                        .context("Dense FFN weight bytes")?;
                } else {
                    bail!("{prefix}: FFN projection missing from manifest");
                }
            }
            if block_lowrank {
                lowrank_blocks += 1;
            }
            reload_weight_sum += block_bytes as f64;
        }
        ensure!(kept_blocks > 0, "no kept transformer blocks in manifest");
        let denom = kept_blocks as f64;
        Ok(Self {
            dense_in_blocks,
            dense_out_blocks,
            int8_in_blocks,
            int8_out_blocks,
            lowrank_blocks,
            kept_blocks,
            lowrank_flops_per_row: lowrank_flops_sum / denom,
            reload_weight_bytes: reload_weight_sum / denom,
            peak_bf16_ops_s,
            peak_int8_ops_s,
            memory_bytes_per_second: info.memory_bytes_per_second,
            #[cfg(feature = "rocm")]
            visits: 0,
            sms: info.sms,
            convrot_tile_m: tile_m as usize,
            convrot_tile_n: tile_n as usize,
        })
    }

    pub(super) fn image_visits<T>(visits: usize, shorter: &[T]) -> usize {
        if shorter.is_empty() { visits } else { 0 }
    }
    #[cfg(feature = "rocm")]
    pub(super) fn with_visits(self, visits: usize) -> Self {
        Self { visits, ..self }
    }
    #[cfg(not(feature = "rocm"))]
    pub(super) fn with_visits(self, _: usize) -> Self {
        self
    }

    #[cfg(test)]
    pub(super) fn dense_default(
        spec: &H3Spec,
        lora_rank: usize,
        info: &crate::backend::setup::DeviceInfo,
    ) -> Result<Self> {
        let peak_bf16_ops_s = info.peak_tensor_ops_per_second(false)?;
        let peak_int8_ops_s = info.peak_tensor_ops_per_second(true)?;
        let (tile_m, tile_n) = ProductKernel::MFastLdsm { stages: 2 }.tile_dims(&info.arch);
        let (h, f) = (spec.hidden, spec.ffn);
        let dense_bytes = (2 * f * h + h * f) * std::mem::size_of::<bf16>()
            + (lora_rank * (h + 2 * f) + lora_rank * (f + h)) * std::mem::size_of::<bf16>();
        let kept = spec.layers.max(1);
        Ok(Self {
            dense_in_blocks: kept,
            dense_out_blocks: kept,
            int8_in_blocks: 0,
            int8_out_blocks: 0,
            lowrank_blocks: 0,
            kept_blocks: kept,
            lowrank_flops_per_row: 0.0,
            reload_weight_bytes: dense_bytes as f64,
            peak_bf16_ops_s,
            peak_int8_ops_s,
            memory_bytes_per_second: info.memory_bytes_per_second,
            #[cfg(feature = "rocm")]
            visits: 0,
            sms: info.sms,
            convrot_tile_m: tile_m as usize,
            convrot_tile_n: tile_n as usize,
        })
    }

    pub(super) fn reload_seconds(&self, chunks: usize) -> f64 {
        (chunks as f64) * self.reload_weight_bytes / self.memory_bytes_per_second
    }

    pub(super) fn stored_compute_seconds_and_launches(
        &self,
        total_rows: usize,
        chunk: usize,
        spec: &H3Spec,
    ) -> (f64, usize) {
        let mut seconds = 0.0f64;
        let mut launches = 0usize;
        let kept = self.kept_blocks.max(1) as f64;
        let (h, f) = (spec.hidden, spec.ffn);
        for (rows, count) in [(chunk, total_rows / chunk), (total_rows % chunk, 1)] {
            if rows == 0 || count == 0 {
                continue;
            }
            let m_tiles = rows.div_ceil(self.convrot_tile_m);
            for (proj_blocks, out, input) in [
                (self.int8_in_blocks, 2 * f, h),
                (self.int8_out_blocks, h, f),
            ] {
                if proj_blocks == 0 {
                    continue;
                }
                let n_tiles = out.div_ceil(self.convrot_tile_n);
                let ctas = (m_tiles * n_tiles).max(1);
                let wave_cost = (ctas.div_ceil(self.sms) * self.sms) as f64 / ctas as f64;
                let flops = 2.0 * (rows as f64) * (out as f64) * (input as f64) * wave_cost;
                seconds +=
                    ((proj_blocks as f64 / kept) * flops * (count as f64)) / self.peak_int8_ops_s;
            }
            if self.lowrank_blocks > 0 {
                seconds += (self.lowrank_flops_per_row * (rows as f64) * (count as f64))
                    / self.peak_bf16_ops_s;
            }
            let per_chunk = if self.lowrank_blocks > 0 {
                5
            } else if self.int8_in_blocks > 0 || self.int8_out_blocks > 0 {
                4
            } else {
                0
            };
            launches += count * per_chunk;
        }
        (seconds, launches)
    }

    pub(super) fn stored_choices(
        &self,
        (total_rows, baseline_chunk, attention_elems, budget): (usize, usize, usize, usize),
        spec: &H3Spec,
    ) -> Result<Vec<FfnPlan>> {
        ensure!(
            !self.has_dense_ffn(),
            "stored FFN choices called on a profile with dense FFN blocks"
        );
        let mut choices = Vec::new();
        for chunks in 1..=total_rows.div_ceil(baseline_chunk) {
            let chunk = total_rows.div_ceil(chunks);
            let tail = total_rows % chunk;
            if tail > 0 && tail <= crate::plan::linear::MAX_SKINNY_ROWS {
                continue;
            }
            let (storage, allocation) =
                FfnPlan::storage_for(chunk, baseline_chunk, attention_elems, spec.ffn)?;
            if allocation > budget {
                continue;
            }
            let (compute_s, launches) =
                self.stored_compute_seconds_and_launches(total_rows, chunk, spec);
            choices.push(FfnPlan {
                chunk,
                storage,
                allocation,
                workspace: 0,
                tensor_cost: self.reload_seconds(total_rows.div_ceil(chunk)) + compute_s,
                launches,
            });
        }
        ensure!(
            choices
                .iter()
                .any(|p| p.chunk == baseline_chunk && p.allocation == 0),
            "existing FFN plan missing from workspace choices"
        );
        Ok(choices)
    }
}

impl FfnPlan {
    /// Max FFN chunk rows where `hidden [chunk, 2*ffn]` at offset 0 and 256-byte-aligned
    /// `gated [chunk, ffn]` at the high end of `attention_kv` fit disjointly (`0 B` new allocation).
    pub(super) fn full_alias_capacity(attention_kv_elems: usize, ffn: usize) -> Result<usize> {
        ensure!(ffn > 0, "zero FFN width");
        let hidden = ffn.checked_mul(2).context("FFN hidden width overflow")?;
        let per_row = hidden.checked_add(ffn).context("FFN row width overflow")?;
        let mut cap = attention_kv_elems / per_row;
        while cap > 0 {
            let hidden_elems = cap.checked_mul(hidden).context("FFN hidden elements")?;
            let gated_elems = cap.checked_mul(ffn).context("FFN gated elements")?;
            if let Some(tail) = attention_kv_elems.checked_sub(gated_elems) {
                let gated_offset = tail & !127usize;
                if hidden_elems <= gated_offset {
                    break;
                }
            }
            cap -= 1;
        }
        Ok(cap)
    }

    /// Max FFN chunk rows where `hidden [chunk, 2*ffn]` aliases `attention_kv` (`gated` owned).
    pub(super) fn half_alias_capacity(attention_kv_elems: usize, ffn: usize) -> Result<usize> {
        ensure!(ffn > 0, "zero FFN width");
        let hidden = ffn.checked_mul(2).context("FFN hidden width overflow")?;
        Ok(attention_kv_elems / hidden)
    }

    pub(super) fn gated_allocation(chunk: usize, ffn: usize) -> Result<usize> {
        chunk
            .checked_mul(ffn)
            .and_then(|n| n.checked_mul(std::mem::size_of::<bf16>()))
            .context("FFN gated workspace extent overflow")
    }

    pub(super) fn allocation(chunk: usize, ffn: usize) -> Result<usize> {
        chunk
            .checked_mul(ffn)
            .and_then(|n| n.checked_mul(3 * std::mem::size_of::<bf16>()))
            .context("FFN workspace extent overflow")
    }

    pub(super) fn storage_for(
        chunk: usize,
        baseline_chunk: usize,
        attention_kv_elems: usize,
        ffn: usize,
    ) -> Result<(FfnStorage, usize)> {
        if chunk <= Self::full_alias_capacity(attention_kv_elems, ffn)? {
            Ok((FfnStorage::FullAlias, 0))
        } else if chunk == baseline_chunk {
            Ok((FfnStorage::Owned, 0))
        } else if chunk <= Self::half_alias_capacity(attention_kv_elems, ffn)? {
            Ok((FfnStorage::HalfAlias, Self::gated_allocation(chunk, ffn)?))
        } else {
            Ok((FfnStorage::Owned, Self::allocation(chunk, ffn)?))
        }
    }

    pub(super) fn retained_bytes(self, ffn: usize) -> Result<usize> {
        match self.storage {
            FfnStorage::FullAlias => Ok(0),
            FfnStorage::HalfAlias | FfnStorage::PaddedHalfAlias => {
                Self::gated_allocation(self.chunk, self.storage.gated_pitch(ffn))
            }
            FfnStorage::Owned => Self::allocation(self.chunk, ffn),
        }
    }

    pub(super) fn price_image(
        choices: Vec<Self>,
        budget: &mut super::H3Budget,
        later: usize,
        (ffn, initial_charge, prepared_workspace): (usize, usize, usize),
    ) -> Result<Self> {
        use super::placement::stored_allocation_bytes;
        ensure!(!choices.is_empty(), "no legal image FFN descriptor");
        let room = budget.device_available_after("image_ffn", later)?;
        let page = budget.device_granularity;
        let mut fitting = Vec::new();
        let mut minimum = usize::MAX;
        for choice in choices {
            let replacement = stored_allocation_bytes(choice.workspace, page)?;
            let growth =
                stored_allocation_bytes(choice.workspace.saturating_sub(prepared_workspace), page)?;
            let extra = stored_allocation_bytes(choice.retained_bytes(ffn)?, page)?
                .saturating_sub(initial_charge);
            let cost = growth
                .checked_add(extra)
                .context("image FFN retained bytes overflow")?
                .max(replacement)
                .max(
                    choice
                        .allocation
                        .checked_add(choice.workspace)
                        .context("image FFN workspace overflow")?,
                );
            minimum = minimum.min(cost);
            if cost <= room {
                fitting.push(choice);
            }
        }
        budget.require_device(
            "image_ffn_workspace",
            later
                .checked_add(minimum)
                .context("image FFN stage reservation overflow")?,
        )?;
        let plan = FfnPlan::select(&fitting, room)?;
        budget.release_device(initial_charge)?;
        budget.charge_device("image_ffn", plan.retained_bytes(ffn)?)?;
        budget.charge_device(
            "image_ffn_workspace",
            plan.workspace.saturating_sub(prepared_workspace),
        )?;
        Ok(plan)
    }

    pub(super) fn select(choices: &[Self], budget: usize) -> Result<Self> {
        let mut best = None;
        for &plan in choices {
            let allocation = plan
                .allocation
                .checked_add(plan.workspace)
                .context("FFN allocation overflow")?;
            if allocation > budget {
                continue;
            }
            ensure!(
                plan.tensor_cost.is_finite() && plan.tensor_cost >= 0.0,
                "invalid FFN tensor cost"
            );
            let score = (plan.tensor_cost, plan.launches, allocation);
            if best.as_ref().is_none_or(|(_, previous)| score < *previous) {
                best = Some((plan, score));
            }
        }
        Ok(best
            .context("no FFN plan fits the measured workspace budget")?
            .0)
    }
}

/// A vector view and its owned allocation or shared byte arena.
pub(super) struct VectorWeight<T> {
    pub(super) tensor: Tensor<T, 1>,
    pub(super) _owned: Option<CudaSlice<T>>,
    pub(super) _arena: Option<Arc<CudaSlice<u8>>>,
}

impl<T> VectorWeight<T> {
    fn owned_bytes(&self) -> usize {
        self._owned
            .as_ref()
            .map_or(0, |b| b.len() * std::mem::size_of::<T>())
    }
}

/// One base linear: dense BF16, int8 convrot (`qweight` `[out, in]`, `wscale` `[out]`), or `up(down(x))`.
pub(super) enum BlockLinear {
    Dense {
        weight: Tensor<bf16, 2>,
        owned: Option<CudaSlice<bf16>>,
    },
    Int8 {
        qweight: Tensor<i8, 2>,
        wscale: VectorWeight<f32>,
        group: u32,
        owned: Option<CudaSlice<i8>>,
    },
    LowRank {
        down: Tensor<bf16, 2>,
        up: Tensor<bf16, 2>,
        owned: Vec<CudaSlice<bf16>>,
    },
    UnboundInPlace {
        block: String,
    },
}

impl BlockLinear {
    fn owned_bytes(&self) -> usize {
        match self {
            Self::Dense { owned, .. } => owned.as_ref().map_or(0, |b| b.len() * 2),
            Self::Int8 { wscale, owned, .. } => {
                wscale.owned_bytes() + owned.as_ref().map_or(0, |b| b.len())
            }
            Self::LowRank { owned, .. } => owned.iter().map(|b| b.len() * 2).sum(),
            Self::UnboundInPlace { .. } => 0,
        }
    }
}

enum InPlaceLinearSpec {
    Dense {
        offset: usize,
        shape: [u32; 2],
    },
    Int8 {
        qweight_offset: usize,
        shape: [usize; 2],
        wscale: VectorWeight<f32>,
        group: u32,
    },
    LowRank {
        down_offset: usize,
        down_shape: [usize; 2],
        up_offset: usize,
        up_shape: [usize; 2],
    },
}

struct InPlaceBlockLayout {
    block: String,
    linears: [InPlaceLinearSpec; 6],
}

/// One block's weights. `linears` is `LINEAR_ROLES` order. Dense MiniMax views point into `storage` or a streaming
/// slot. A dropped block's `linears` are 1×1 views of the vector arena and `dropped` is set.
pub(crate) struct BlockWeights {
    pub(super) norm1: VectorWeight<bf16>,
    pub(super) norm2: VectorWeight<bf16>,
    pub(super) norm_q: VectorWeight<bf16>,
    pub(super) norm_k: VectorWeight<bf16>,
    pub(super) linears: [BlockLinear; 6],
    in_place_layout: Option<InPlaceBlockLayout>,
    gguf_check: Option<(Rc<GgufFp16Check>, u32)>,
    pub(super) storage: Option<CudaSlice<bf16>>,
    pub(super) dropped: bool,
    pub(super) qkv_a: CudaSlice<bf16>,
    pub(super) q_b: CudaSlice<bf16>,
    pub(super) k_b: CudaSlice<bf16>,
    pub(super) v_b: CudaSlice<bf16>,
    pub(super) out_a: CudaSlice<bf16>,
    pub(super) out_b: CudaSlice<bf16>,
    pub(super) in_a: CudaSlice<bf16>,
    pub(super) in_b: CudaSlice<bf16>,
    pub(super) ffo_a: CudaSlice<bf16>,
    pub(super) ffo_b: CudaSlice<bf16>,
    pub(super) rank: usize,
}

impl BlockWeights {
    pub(super) fn apply_projection(
        &self,
        c: &BlockContext<'_>,
        index: usize,
        x: Tensor<bf16, 2>,
        y: Tensor<bf16, 2>,
        scratch: Option<StoredPtrs>,
    ) -> Result<()> {
        apply_linear(c, &self.linears[index], x, y, scratch)?;
        if let Some((check, first)) = &self.gguf_check {
            check.scan(c.s, first + u32::try_from(index)?, x, y)?;
        }
        Ok(())
    }

    pub(super) fn device_bytes(&self) -> usize {
        let norms = self.norm1.owned_bytes()
            + self.norm2.owned_bytes()
            + self.norm_q.owned_bytes()
            + self.norm_k.owned_bytes();
        let linears: usize = self.linears.iter().map(BlockLinear::owned_bytes).sum();
        let storage = self.storage.as_ref().map_or(0, |b| b.len() * 2);
        let lora = (self.qkv_a.len()
            + self.q_b.len()
            + self.k_b.len()
            + self.v_b.len()
            + self.out_a.len()
            + self.out_b.len()
            + self.in_a.len()
            + self.in_b.len()
            + self.ffo_a.len()
            + self.ffo_b.len())
            * 2;
        norms + linears + storage + lora
    }
}

/// One GGUF execution's first failing FP16 projection. Zero is the clean state.
pub(super) struct GgufFp16Check {
    scan: CudaFunction,
    pub(super) fault: std::cell::RefCell<CudaSlice<u32>>,
    names: std::cell::RefCell<Vec<String>>,
}

impl GgufFp16Check {
    pub(super) fn for_source(s: &Arc<CudaStream>, source: &Source<'_>) -> Result<Option<Rc<Self>>> {
        if !source.fp16_weights || !source.manifest.entries.values().any(|e| e.quant.is_some()) {
            return Ok(None);
        }
        Ok(Some(Rc::new(Self {
            scan: cubin::module(s.context(), "q4_0_linear")?.load_function("gguf_check_fp16_io")?,
            fault: std::cell::RefCell::new(s.alloc_zeros::<u32>(1)?),
            names: std::cell::RefCell::new(Vec::new()),
        })))
    }

    pub(super) fn register(&self, names: impl IntoIterator<Item = String>) -> Result<u32> {
        let mut registered = self.names.borrow_mut();
        let first = u32::try_from(registered.len())?
            .checked_add(1)
            .context("GGUF projection tag")?;
        registered.extend(names);
        u32::try_from(registered.len())?;
        Ok(first)
    }

    pub(super) fn scan(
        &self,
        s: &Arc<CudaStream>,
        tag: u32,
        x: Tensor<bf16, 2>,
        y: Tensor<bf16, 2>,
    ) -> Result<()> {
        let [rows, k] = x.shape;
        let n = y.shape[1];
        ensure!(
            y.shape[0] == rows && x.stride[1] == 1 && y.stride[1] == 1,
            "GGUF projection I/O shape or stride"
        );
        let count = usize::try_from(u64::from(rows) * u64::from(k.max(n)))?;
        let mut fault = self.fault.borrow_mut();
        unsafe {
            s.launch_builder(&self.scan)
                .arg(&x.ptr)
                .arg(&y.ptr)
                .arg(&rows)
                .arg(&k)
                .arg(&n)
                .arg(&x.stride[0])
                .arg(&y.stride[0])
                .arg(&tag)
                .arg(&mut *fault)
                .launch(flat(count))?;
        }
        Ok(())
    }

    pub(super) fn finish(&self, s: &Arc<CudaStream>) -> Result<()> {
        let tag = s.clone_dtoh(&*self.fault.borrow())?[0];
        if tag != 0 {
            let names = self.names.borrow();
            let name = names
                .get(tag as usize - 1)
                .context("unknown GGUF projection tag")?;
            bail!("{name}: nonfinite FP16 projection input or output");
        }
        Ok(())
    }
}

/// A checkpoint directory read through its manifest.
pub(crate) struct Source<'a> {
    pub(super) reader: EntryReader,
    pub(super) manifest: &'a TensorManifest,
    pub(super) fp16_weights: bool,
    pub(super) gguf_check: Option<Rc<GgufFp16Check>>,
    quant: OnceLock<QuantKernels>,
    pub(super) vectors: Option<(VectorArenaLayout, Arc<CudaSlice<u8>>)>,
    #[cfg(test)]
    pub(super) vector_bytes: Option<Vec<u8>>,
}

impl<'a> Source<'a> {
    pub(crate) fn new(dir: &Path, manifest: &'a TensorManifest, fp16_weights: bool) -> Self {
        Self {
            reader: EntryReader::new(dir),
            manifest,
            fp16_weights,
            gguf_check: None,
            quant: OnceLock::new(),
            vectors: None,
            #[cfg(test)]
            vector_bytes: None,
        }
    }

    fn quant_kernels(&self, s: &Arc<CudaStream>) -> Result<&QuantKernels> {
        if let Some(kernels) = self.quant.get() {
            return Ok(kernels);
        }
        let kernels = QuantKernels::new(s.context())?;
        let _ = self.quant.set(kernels);
        self.quant.get().context("quant kernels")
    }

    pub(super) fn fill<T: Element>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        destination: &mut CudaViewMut<'_, T>,
    ) -> Result<()> {
        let entry = self
            .manifest
            .entries
            .get(name)
            .with_context(|| format!("manifest lacks {name}"))?;
        let quant = match entry.quant {
            Some(quant) => quant,
            None => {
                return self
                    .reader
                    .upload(s, name, entry, destination, self.fp16_weights);
            }
        };
        match quant {
            GgmlType::F32 | GgmlType::Bf16 => {
                self.reader
                    .upload(s, name, entry, destination, self.fp16_weights)
            }
            GgmlType::F16 if self.fp16_weights => {
                ensure!(
                    T::DTYPE == Dtype::BF16
                        && entry.dtype == T::DTYPE
                        && destination.len().checked_mul(2) == Some(entry.bytes),
                    "{name}: F16 source does not fill its runtime half destination"
                );
                let bytes = self.reader.read(name, entry)?;
                quant_source_finite(name, entry, bytes, true)?;
                let (pointer, _record) = destination.device_ptr_mut(s);
                unsafe { crate::backend::gpu::copy::htod_async(pointer, bytes, s) }
            }
            GgmlType::F16 | GgmlType::Q4_0 => {
                ensure!(
                    entry.dtype == T::DTYPE,
                    "{name}: mismatched dequantized destination"
                );
                let src = self.reader.read_device(s, name, entry, self.fp16_weights)?;
                let kernels = self.quant_kernels(s)?;
                let elements = destination.len();
                let (pointer, _record) = destination.device_ptr_mut(s);
                kernels.dequant(
                    s,
                    name,
                    entry,
                    DequantCopy {
                        source: src.device_ptr(s).0,
                        destination: pointer,
                        elements,
                        dtype: T::DTYPE,
                    },
                )?;
                Ok(())
            }
            other => bail!("{name}: unsupported GGUF type {other:?}"),
        }
    }

    /// `bytes` of an unquantized tensor at entry-relative byte `first`, read through the shared staging path
    /// (`EntryReader::read_range`) into `destination`; no second reader.
    fn fill_span<T: Element>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        first: usize,
        bytes: usize,
        destination: &mut CudaViewMut<'_, T>,
    ) -> Result<()> {
        let entry = self
            .manifest
            .entries
            .get(name)
            .with_context(|| format!("manifest lacks {name}"))?;
        ensure!(
            entry.quant.is_none() && entry.dtype == T::DTYPE,
            "{name}: span fill needs an unquantized {:?} tensor, found {:?} quant {:?}",
            T::DTYPE,
            entry.dtype,
            entry.quant
        );
        ensure!(
            destination.len() * std::mem::size_of::<T>() == bytes,
            "{name}: span {bytes} B does not fill a {}-element {:?} buffer",
            destination.len(),
            T::DTYPE
        );
        let convert = self.fp16_weights && entry.dtype == Dtype::BF16;
        let slice = self.reader.read_range(name, entry, first, bytes)?;
        ensure!(T::finite(slice), "{name}: nonfinite value");
        let mut converted = Vec::new();
        let payload = if convert {
            converted.extend_from_slice(slice);
            crate::format::tensors::bf16_weight_to_fp16(name, &mut converted, true)?;
            converted.as_slice()
        } else {
            slice
        };
        let (pointer, _record) = destination.device_ptr_mut(s);
        unsafe {
            crate::backend::gpu::copy::htod_async(pointer, payload, s)?;
        }
        Ok(())
    }

    pub(super) fn tensor<T: Element + crate::backend::gpu::ValidAsZeroBits>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        elements: usize,
    ) -> Result<CudaSlice<T>> {
        #[cfg(test)]
        let free_before = s.context().mem_get_info()?.0;
        let mut buffer = s.alloc_zeros::<T>(elements)?;
        self.fill(s, name, &mut buffer.slice_mut(..))?;
        #[cfg(test)]
        eprintln!(
            "{}",
            serde_json::json!({"h3_allocation_tensor": {
                "name": name, "dtype": format!("{:?}", T::DTYPE),
                "logical_bytes": elements * std::mem::size_of::<T>(),
                "free_before": free_before, "free_after": s.context().mem_get_info()?.0,
                "synchronized": false
            }})
        );
        Ok(buffer)
    }

    pub(super) fn vector<T: Element + crate::backend::gpu::ValidAsZeroBits + Copy>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        elements: usize,
    ) -> Result<VectorWeight<T>> {
        if let Some((layout, buffer)) = &self.vectors {
            let &(offset, bytes, dtype) = layout
                .offsets
                .get(name)
                .with_context(|| format!("vector arena lacks {name}"))?;
            ensure!(
                dtype == T::DTYPE && bytes == elements * std::mem::size_of::<T>(),
                "{name}: vector arena type or extent"
            );
            let ptr = pointer(buffer, s)
                .checked_add(u64::try_from(offset)?)
                .context("vector arena address overflow")?;
            return Ok(VectorWeight {
                tensor: unsafe {
                    Tensor::new(ptr, [u32::try_from(elements)?], [1], u64::try_from(bytes)?)?
                },
                _owned: None,
                _arena: Some(buffer.clone()),
            });
        }
        let owned = self.tensor::<T>(s, name, elements)?;
        let tensor = view(&owned, s, 0, [u32::try_from(elements)?], [1])?;
        Ok(VectorWeight {
            tensor,
            _owned: Some(owned),
            _arena: None,
        })
    }

    pub(super) fn pack_vectors(&mut self, s: &Arc<CudaStream>, spec: &H3Spec) -> Result<()> {
        ensure!(self.vectors.is_none(), "vector arena already loaded");
        let layout = VectorArenaLayout::new(self.manifest, spec)?;
        let dropped = spec
            .dropped_blocks
            .as_deref()
            .context("HyperFlow dropped blocks")?;
        let mut bytes = vec![0u8; layout.bytes];
        for (name, &(offset, len, dtype)) in &layout.offsets {
            if let Some(entry) = self.manifest.entries.get(name) {
                ensure!(
                    entry.load
                        && entry.dtype == dtype
                        && entry.bytes == len
                        && entry.quant.is_none(),
                    "{name}: vector arena manifest extent or type"
                );
                self.reader.read_into(
                    name,
                    entry,
                    &mut bytes[offset..offset + len],
                    self.fp16_weights,
                )?;
            } else {
                ensure!(
                    dropped
                        .iter()
                        .any(|layer| name.starts_with(&format!("transformer_blocks.{layer}."))),
                    "manifest lacks vector arena tensor {name}"
                );
            }
        }
        let buffer = Arc::new(s.clone_htod(&bytes)?);
        #[cfg(test)]
        {
            self.vector_bytes = Some(bytes);
        }
        self.vectors = Some((layout, buffer));
        Ok(())
    }
}

/// Roles of `BlockWeights::linears`, in order.
pub(super) const LINEAR_ROLES: [&str; 6] = [
    "attn.to_q.weight",
    "attn.to_k.weight",
    "attn.to_v.weight",
    "attn.to_out.0.weight",
    "ff.net.0.proj.weight",
    "ff.net.2.weight",
];

pub(super) const Q: usize = 0;

pub(super) const K: usize = 1;

pub(super) const V: usize = 2;

pub(super) const OUT: usize = 3;

pub(super) const FF_IN: usize = 4;

pub(super) const FF_OUT: usize = 5;

/// Element offset and shape of each loaded matrix of `block` in manifest name order, the order `DenseStreaming`
/// fills a layer slot in, and the block's total matrix elements.
pub(super) type MatrixLayout = BTreeMap<String, (usize, [u32; 2])>;

pub(super) fn matrix_layout(
    manifest: &TensorManifest,
    block: &str,
    roles: &[&str],
) -> Result<(MatrixLayout, usize)> {
    let prefix = format!("{block}.");
    let mut layout = BTreeMap::new();
    let mut elements = 0usize;
    for (name, entry) in &manifest.entries {
        let Some(role) = name.strip_prefix(&prefix) else {
            continue;
        };
        if !entry.load || entry.shape.len() != 2 {
            continue;
        }
        ensure!(entry.dtype == Dtype::BF16, "{name} is not BF16");
        layout.insert(
            role.to_owned(),
            (
                elements,
                [
                    u32::try_from(entry.shape[0])?,
                    u32::try_from(entry.shape[1])?,
                ],
            ),
        );
        elements += entry.shape[0] * entry.shape[1];
    }
    ensure!(
        layout.len() == roles.len() && roles.iter().all(|r| layout.contains_key(*r)),
        "{block}: matrix set {:?}",
        layout.keys().collect::<Vec<_>>()
    );
    Ok((layout, elements))
}

impl BlockWeights {
    /// Base linears read into one owned buffer in `matrix_layout` order.
    pub(crate) fn resident<const LORA: bool>(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        block: &str,
        base: &mut Source<'_>,
        lora: Option<&mut Source<'_>>,
    ) -> Result<Self> {
        let (layout, elements) = matrix_layout(base.manifest, block, &LINEAR_ROLES)?;
        let mut storage = s.alloc_zeros::<bf16>(elements)?;
        for (role, (offset, shape)) in &layout {
            let count = shape[0] as usize * shape[1] as usize;
            base.fill(
                s,
                &format!("{block}.{role}"),
                &mut storage.slice_mut(*offset..offset + count),
            )?;
        }
        let at = pointer(&storage, s);
        let mut weights =
            Self::with_linears::<LORA>(s, spec, rank, block, (at, &layout), base, lora)?;
        weights.storage = Some(storage);
        Ok(weights)
    }

    /// Base linears read from the `DenseStreaming` slot at `slot`, valid between the layer's `begin` and `end`.
    pub(crate) fn streamed<const LORA: bool>(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        block: &str,
        slot: u64,
        base: &mut Source<'_>,
        lora: Option<&mut Source<'_>>,
    ) -> Result<Self> {
        let (layout, _) = matrix_layout(base.manifest, block, &LINEAR_ROLES)?;
        Self::with_linears::<LORA>(s, spec, rank, block, (slot, &layout), base, lora)
    }

    /// Base linears read in place from a `DenseStreaming` supply slot, bound only between `begin_in_place` and `end_in_place`.
    pub(crate) fn in_place<const LORA: bool>(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        block: &str,
        base: &mut Source<'_>,
        lora: Option<&mut Source<'_>>,
    ) -> Result<Self> {
        let (layout, _) = matrix_layout(base.manifest, block, &LINEAR_ROLES)?;
        let mut specs = Vec::with_capacity(LINEAR_ROLES.len());
        let mut linears = Vec::with_capacity(LINEAR_ROLES.len());
        for role in LINEAR_ROLES {
            let (offset, shape) = layout[role];
            specs.push(InPlaceLinearSpec::Dense {
                offset: 2 * offset,
                shape,
            });
            linears.push(BlockLinear::UnboundInPlace {
                block: block.to_owned(),
            });
        }
        let specs: [InPlaceLinearSpec; 6] = specs
            .try_into()
            .map_err(|_| anyhow::anyhow!("block linear count"))?;
        let linears: [BlockLinear; 6] = linears
            .try_into()
            .map_err(|_| anyhow::anyhow!("block linear count"))?;
        let mut weights =
            Self::with_linears_ready::<LORA>(s, spec, rank, block, linears, base, lora)?;
        weights.in_place_layout = Some(InPlaceBlockLayout {
            block: block.to_owned(),
            linears: specs,
        });
        Ok(weights)
    }

    pub(super) fn in_place_stored(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        block: &str,
        base: &mut Source<'_>,
        packed: &[(String, usize)],
    ) -> Result<Self> {
        let mut specs = Vec::with_capacity(LINEAR_ROLES.len());
        let mut linears = Vec::with_capacity(LINEAR_ROLES.len());
        for role in LINEAR_ROLES {
            let suffix = role.strip_suffix(".weight").context("linear role")?;
            let name = format!("{block}.{suffix}");
            specs.push(match spec.linear_storage(&name)? {
                LinearStorage::Dense => {
                    let wname = format!("{name}.weight");
                    let (rows, cols) = factor_shape(base, &wname, Dtype::BF16)?;
                    InPlaceLinearSpec::Dense {
                        offset: packed_offset(packed, &wname)?,
                        shape: [u32::try_from(rows)?, u32::try_from(cols)?],
                    }
                }
                LinearStorage::Int8 { group } => {
                    let qname = format!("{name}.qweight");
                    let (rows, cols) = factor_shape(base, &qname, Dtype::I8)?;
                    let group_usize = usize::try_from(group)?;
                    ensure!(
                        group_usize > 0 && cols.is_multiple_of(group_usize),
                        "{name} convrot group {group}"
                    );
                    let optin = crate::backend::gpu::optin_shared_bytes(s.context())?;
                    crate::backend::gpu::ops::convrot::ensure_group(group, optin)
                        .with_context(|| format!("{name} convrot group"))?;
                    let wscale = base.vector::<f32>(s, &format!("{name}.wscale"), rows)?;
                    InPlaceLinearSpec::Int8 {
                        qweight_offset: packed_offset(packed, &qname)?,
                        shape: [rows, cols],
                        wscale,
                        group,
                    }
                }
                LinearStorage::LowRank { rank } => {
                    let down_name = format!("{name}.down.weight");
                    let up_name = format!("{name}.up.weight");
                    let (down_rows, down_cols) = factor_shape(base, &down_name, Dtype::BF16)?;
                    let (up_rows, up_cols) = factor_shape(base, &up_name, Dtype::BF16)?;
                    ensure!(
                        down_rows == rank && up_cols == rank && rank > 0,
                        "{name} low-rank {rank}"
                    );
                    let (pitch, _) = low_rank_overread(&down_name, rank, down_cols)?;
                    InPlaceLinearSpec::LowRank {
                        down_offset: packed_offset(packed, &down_name)?,
                        down_shape: [pitch, down_cols],
                        up_offset: packed_offset(packed, &up_name)?,
                        up_shape: [up_rows, up_cols],
                    }
                }
            });
            linears.push(BlockLinear::UnboundInPlace {
                block: block.to_owned(),
            });
        }
        let specs: [InPlaceLinearSpec; 6] = specs
            .try_into()
            .map_err(|_| anyhow::anyhow!("block linear count"))?;
        let linears: [BlockLinear; 6] = linears
            .try_into()
            .map_err(|_| anyhow::anyhow!("block linear count"))?;
        let mut weights =
            Self::with_linears_ready::<false>(s, spec, 0, block, linears, base, None)?;
        weights.in_place_layout = Some(InPlaceBlockLayout {
            block: block.to_owned(),
            linears: specs,
        });
        Ok(weights)
    }

    pub(crate) fn is_in_place(&self) -> bool {
        self.in_place_layout.is_some()
    }

    pub(crate) fn bind_in_place(&mut self, at: u64) -> Result<()> {
        let layout = self
            .in_place_layout
            .as_ref()
            .context("bind_in_place called on a non-in-place DiT block")?;
        for (dst, spec) in self.linears.iter_mut().zip(layout.linears.iter()) {
            *dst = match spec {
                InPlaceLinearSpec::Dense { offset, shape } => BlockLinear::Dense {
                    weight: view_at(at, *offset, shape[0] as usize, shape[1] as usize)?,
                    owned: None,
                },
                InPlaceLinearSpec::Int8 {
                    qweight_offset,
                    shape,
                    wscale,
                    group,
                } => BlockLinear::Int8 {
                    qweight: view_at(at, *qweight_offset, shape[0], shape[1])?,
                    wscale: VectorWeight {
                        tensor: wscale.tensor,
                        _owned: None,
                        _arena: None,
                    },
                    group: *group,
                    owned: None,
                },
                InPlaceLinearSpec::LowRank {
                    down_offset,
                    down_shape,
                    up_offset,
                    up_shape,
                } => BlockLinear::LowRank {
                    down: view_at(at, *down_offset, down_shape[0], down_shape[1])?,
                    up: view_at(at, *up_offset, up_shape[0], up_shape[1])?,
                    owned: Vec::new(),
                },
            };
        }
        Ok(())
    }

    pub(crate) fn unbind_in_place(&mut self) -> Result<()> {
        let layout = self
            .in_place_layout
            .as_ref()
            .context("unbind_in_place called on a non-in-place DiT block")?;
        for dst in &mut self.linears {
            *dst = BlockLinear::UnboundInPlace {
                block: layout.block.clone(),
            };
        }
        Ok(())
    }

    pub(super) fn with_linears<const LORA: bool>(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        block: &str,
        (at, layout): (u64, &MatrixLayout),
        base: &mut Source<'_>,
        lora: Option<&mut Source<'_>>,
    ) -> Result<Self> {
        let mut linears = Vec::with_capacity(LINEAR_ROLES.len());
        for role in LINEAR_ROLES {
            let (offset, shape) = layout[role];
            let bytes = 2 * u64::from(shape[0]) * u64::from(shape[1]);
            linears.push(BlockLinear::Dense {
                weight: unsafe {
                    Tensor::new(
                        at + 2 * offset as u64,
                        shape,
                        [u64::from(shape[1]), 1],
                        bytes,
                    )?
                },
                owned: None,
            });
        }
        let linears: [BlockLinear; 6] = linears
            .try_into()
            .map_err(|_| anyhow::anyhow!("block linear count"))?;
        Self::with_linears_ready::<LORA>(s, spec, rank, block, linears, base, lora)
    }

    pub(super) fn with_linears_ready<const LORA: bool>(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        block: &str,
        linears: [BlockLinear; 6],
        base: &mut Source<'_>,
        lora: Option<&mut Source<'_>>,
    ) -> Result<Self> {
        ensure!(
            LORA == lora.is_some(),
            "{block}: LoRA source does not match the block mode"
        );
        let (h, w, f) = (spec.hidden, spec.heads * spec.head_dim, spec.ffn);
        let mut n =
            |name: &str, count: usize| base.vector(s, &format!("{block}.{name}.weight"), count);
        let (norm1, norm2) = (n("norm1", h)?, n("norm2", h)?);
        let (norm_q, norm_k) = (
            n("attn.norm_q", spec.head_dim)?,
            n("attn.norm_k", spec.head_dim)?,
        );
        let (qkv_a, q_b, k_b, v_b, out_a, out_b, in_a, in_b, ffo_a, ffo_b, rank) = if LORA {
            let lora = lora.context("LoRA block without a source")?;
            let r = rank;
            let mut qkv_a = s.alloc_zeros::<bf16>(3 * r * h)?;
            for (i, name) in ["to_q", "to_k", "to_v"].iter().enumerate() {
                lora.fill(
                    s,
                    &format!("{block}.attn.{name}.lora_A.default.weight"),
                    &mut qkv_a.slice_mut(i * r * h..(i + 1) * r * h),
                )?;
            }
            let mut l = |name: &str, factor: &str, count: usize| {
                lora.tensor(
                    s,
                    &format!("{block}.{name}.lora_{factor}.default.weight"),
                    count,
                )
            };
            (
                qkv_a,
                l("attn.to_q", "B", w * r)?,
                l("attn.to_k", "B", w * r)?,
                l("attn.to_v", "B", w * r)?,
                l("attn.to_out.0", "A", r * w)?,
                l("attn.to_out.0", "B", h * r)?,
                l("ff.net.0.proj", "A", r * h)?,
                l("ff.net.0.proj", "B", 2 * f * r)?,
                l("ff.net.2", "A", r * f)?,
                l("ff.net.2", "B", h * r)?,
                r,
            )
        } else {
            ensure!(rank == 0, "{block}: rank {rank} without LoRA");
            let empty = || s.alloc_zeros::<bf16>(0);
            (
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                0,
            )
        };
        for linear in &linears {
            linear.retain_resident(s)?;
        }
        let gguf_check = base
            .gguf_check
            .as_ref()
            .map(|check| -> Result<_> {
                let first = check.register(LINEAR_ROLES.map(|role| format!("{block}.{role}")))?;
                Ok((Rc::clone(check), first))
            })
            .transpose()?;
        Ok(Self {
            gguf_check,
            q_b,
            k_b,
            v_b,
            out_a,
            out_b,
            in_a,
            in_b,
            ffo_a,
            ffo_b,
            norm1,
            norm2,
            norm_q,
            norm_k,
            linears,
            in_place_layout: None,
            storage: None,
            dropped: false,
            qkv_a,
            rank,
        })
    }

    /// No checkpoint tensors. `block_forward` returns the input.
    pub(super) fn identity(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        base: &mut Source<'_>,
        layer: usize,
    ) -> Result<Self> {
        let block = format!("transformer_blocks.{layer}");
        let storage = base.vector::<bf16>(s, &format!("{block}.identity"), 1)?;
        let weight = unsafe { Tensor::new(storage.tensor.ptr, [1, 1], [1, 1], 2)? };
        let linears = std::array::from_fn(|_| BlockLinear::Dense {
            weight,
            owned: None,
        });
        let empty = || s.alloc_zeros::<bf16>(0);
        Ok(Self {
            norm1: base.vector(s, &format!("{block}.norm1.weight"), spec.hidden)?,
            norm2: base.vector(s, &format!("{block}.norm2.weight"), spec.hidden)?,
            norm_q: base.vector(s, &format!("{block}.attn.norm_q.weight"), spec.head_dim)?,
            norm_k: base.vector(s, &format!("{block}.attn.norm_k.weight"), spec.head_dim)?,
            linears,
            in_place_layout: None,
            storage: None,
            gguf_check: None,
            dropped: true,
            qkv_a: empty()?,
            q_b: empty()?,
            k_b: empty()?,
            v_b: empty()?,
            out_a: empty()?,
            out_b: empty()?,
            in_a: empty()?,
            in_b: empty()?,
            ffo_a: empty()?,
            ffo_b: empty()?,
            rank: 0,
        })
    }

    /// Stored HyperFlow factors. `slot` is `(base, packed offsets, allocation bytes)`; resident factors are owned.
    pub(super) fn stored(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        block: &str,
        base: &mut Source<'_>,
        slot: Option<FactorSlot<'_>>,
    ) -> Result<Self> {
        let mut linears = Vec::with_capacity(LINEAR_ROLES.len());
        for role in LINEAR_ROLES {
            let suffix = role.strip_suffix(".weight").context("linear role")?;
            let name = format!("{block}.{suffix}");
            linears.push(match spec.linear_storage(&name)? {
                LinearStorage::Dense => dense_factor(s, base, slot, &format!("{name}.weight"))?,
                LinearStorage::Int8 { group } => int8_factor(s, base, slot, &name, group)?,
                LinearStorage::LowRank { rank } => low_rank_factor(s, base, slot, &name, rank)?,
            });
        }
        let linears: [BlockLinear; 6] = linears
            .try_into()
            .map_err(|_| anyhow::anyhow!("block linear count"))?;
        Self::with_linears_ready::<false>(s, spec, 0, block, linears, base, None)
    }
}

type FactorSlot<'a> = (u64, &'a [(String, usize)], usize);

fn packed_offset(packed: &[(String, usize)], name: &str) -> Result<usize> {
    packed
        .iter()
        .find(|(entry, _)| entry == name)
        .map(|(_, offset)| *offset)
        .with_context(|| format!("{name} is outside the block slot"))
}

fn view_at<T: Copy>(base: u64, offset: usize, rows: usize, cols: usize) -> Result<Tensor<T, 2>> {
    let ptr = base
        .checked_add(u64::try_from(offset)?)
        .context("stored factor address")?;
    let span = u64::try_from(rows)?
        .checked_mul(u64::try_from(cols)?)
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<T>() as u64))
        .context("stored factor bytes")?;
    ensure!(
        offset.is_multiple_of(16) && ptr.is_multiple_of(16),
        "stored factor alignment"
    );
    unsafe {
        Tensor::new(
            ptr,
            [u32::try_from(rows)?, u32::try_from(cols)?],
            [u64::try_from(cols)?, 1],
            span,
        )
    }
}

pub(super) fn factor_shape(base: &Source<'_>, name: &str, dtype: Dtype) -> Result<(usize, usize)> {
    let entry = base
        .manifest
        .entries
        .get(name)
        .with_context(|| format!("manifest lacks {name}"))?;
    ensure!(
        entry.dtype == dtype && entry.shape.len() == 2 && entry.load,
        "{name} stored layout"
    );
    Ok((entry.shape[0], entry.shape[1]))
}

fn dense_factor(
    s: &Arc<CudaStream>,
    base: &mut Source<'_>,
    slot: Option<FactorSlot<'_>>,
    name: &str,
) -> Result<BlockLinear> {
    let (rows, cols) = factor_shape(base, name, Dtype::BF16)?;
    if let Some((ptr, packed, _)) = slot {
        Ok(BlockLinear::Dense {
            weight: view_at(ptr, packed_offset(packed, name)?, rows, cols)?,
            owned: None,
        })
    } else {
        let owned = base.tensor::<bf16>(s, name, rows * cols)?;
        let weight = matrix(&owned, s, rows, cols)?;
        Ok(BlockLinear::Dense {
            weight,
            owned: Some(owned),
        })
    }
}

fn int8_factor(
    s: &Arc<CudaStream>,
    base: &mut Source<'_>,
    slot: Option<FactorSlot<'_>>,
    name: &str,
    group: u32,
) -> Result<BlockLinear> {
    let qname = format!("{name}.qweight");
    let (rows, cols) = factor_shape(base, &qname, Dtype::I8)?;
    let group_usize = usize::try_from(group)?;
    ensure!(
        group_usize > 0 && cols.is_multiple_of(group_usize),
        "{name} convrot group {group}"
    );
    let optin = crate::backend::gpu::optin_shared_bytes(s.context())?;
    crate::backend::gpu::ops::convrot::ensure_group(group, optin)
        .with_context(|| format!("{name} convrot group"))?;
    let wscale = base.vector::<f32>(s, &format!("{name}.wscale"), rows)?;
    let (qweight, owned) = if let Some((ptr, packed, _)) = slot {
        (
            view_at(ptr, packed_offset(packed, &qname)?, rows, cols)?,
            None,
        )
    } else {
        let owned = base.tensor::<i8>(s, &qname, rows * cols)?;
        let qweight = view(
            &owned,
            s,
            0,
            [u32::try_from(rows)?, u32::try_from(cols)?],
            [u64::try_from(cols)?, 1],
        )?;
        (qweight, Some(owned))
    };
    Ok(BlockLinear::Int8 {
        qweight,
        wscale,
        group,
        owned,
    })
}

pub(super) fn low_rank_overread(name: &str, rank: usize, k: usize) -> Result<(usize, usize)> {
    let pitch = crate::models::minimax_h3::stored_low_rank_pitch(rank);
    let bytes = pitch
        .checked_mul(k)
        .and_then(|n| n.checked_mul(2))
        .with_context(|| format!("{name} low-rank down allocation"))?;
    Ok((pitch, bytes))
}

fn low_rank_factor(
    s: &Arc<CudaStream>,
    base: &mut Source<'_>,
    slot: Option<FactorSlot<'_>>,
    name: &str,
    rank: usize,
) -> Result<BlockLinear> {
    let down_name = format!("{name}.down.weight");
    let up_name = format!("{name}.up.weight");
    let (down_rows, down_cols) = factor_shape(base, &down_name, Dtype::BF16)?;
    let (up_rows, up_cols) = factor_shape(base, &up_name, Dtype::BF16)?;
    ensure!(
        down_rows == rank && up_cols == rank && rank > 0,
        "{name} low-rank {rank}"
    );
    let (pitch, bytes) = low_rank_overread(&down_name, rank, down_cols)?;
    if let Some((ptr, packed, allocation)) = slot {
        let offset = packed_offset(packed, &down_name)?;
        ensure!(
            offset
                .checked_add(bytes)
                .is_some_and(|end| end <= allocation),
            "{down_name}: low-rank over-read exceeds the allocation"
        );
        Ok(BlockLinear::LowRank {
            down: view_at(ptr, offset, pitch, down_cols)?,
            up: view_at(ptr, packed_offset(packed, &up_name)?, up_rows, up_cols)?,
            owned: Vec::new(),
        })
    } else {
        let elements = pitch
            .checked_mul(down_cols)
            .with_context(|| format!("{down_name} low-rank down allocation"))?;
        let stored = rank
            .checked_mul(down_cols)
            .with_context(|| format!("{down_name} low-rank down allocation"))?;
        let mut down_owned = s.alloc_zeros::<bf16>(elements)?;
        base.fill(s, &down_name, &mut down_owned.slice_mut(..stored))?;
        let base_ptr = pointer(&down_owned, s);
        let span = u64::try_from(
            down_owned
                .len()
                .checked_mul(2)
                .context("resident factor bytes")?,
        )?;
        let end = base_ptr
            .checked_add(span)
            .context("resident factor bytes")?;
        ensure!(
            base_ptr
                .checked_add(u64::try_from(bytes)?)
                .is_some_and(|stop| stop <= end),
            "{down_name}: low-rank over-read exceeds the allocation"
        );
        let down = matrix(&down_owned, s, pitch, down_cols)?;
        let up_owned = base.tensor::<bf16>(s, &up_name, up_rows * up_cols)?;
        let up = matrix(&up_owned, s, up_rows, up_cols)?;
        Ok(BlockLinear::LowRank {
            down,
            up,
            owned: vec![down_owned, up_owned],
        })
    }
}
