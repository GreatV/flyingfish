//! MiniMax-H3-Image end-to-end inference on TPU: Qwen3-VL conditioner, 50-block DiT, and 24-layer ViT VAE decoder.

#[path = "minimax_h3_dit.rs"]
mod dit;
#[path = "minimax_h3_vae.rs"]
mod vae;

#[cfg(test)]
use dit::{
    DIT_ACTIVE_BLOCK_BYTES_HEADROOM, active_dit_block_bytes, derive_image_dit_plan,
    refiner_head_chunk,
};
#[cfg(test)]
pub(crate) use dit::{
    DitSampleOptions, image_sample_with_device_controls, run_pdd_proj_out_with_device,
};
pub use dit::{DitSampleReport, TpuImageDit, image_sample, image_sample_with_device};
pub(super) use vae::validate_stitch_axis;
pub use vae::{TpuImageVae, VaeDecodeReport, image_decode, image_decode_with_device, image_encode};
#[cfg(test)]
pub(crate) use vae::{VaeDecodeOptions, stitch_tiles_bf16};
#[cfg(test)]
use vae::{
    image_vae_block_workspace_bytes, image_vae_live_act_hbm_bytes, image_vae_total_weight_bytes,
    select_image_vae_tile_batch, unpatchify_vae_tile_bf16, vae_2d_rotary_table,
    vae_2d_rotary_table_with_transpose,
};

use super::{
    TpuBuffer, TpuDevice, TpuEvent, TpuExecutable,
    dit_block::{
        ValidatedBf16Bytes, log_unaligned_scratch_once, plan_prefetch_schedule,
        prefetch_mmap_slice, validate_bf16_view_parallel,
    },
    hlo::{Qwen3VlLayerHloSpec, emit_bf16_add_2d, emit_qwen3_vl_text_layer},
    pjrt::{HostSemantics, MemoryKindInfo},
    plan::{BlockPlacement, ModelFootprint, TpuPlacementPlan, TpuTopology},
    vae_encoder::TpuImageVaeEncoder,
    vision::run_vision_tower_with_device,
};
#[cfg(test)]
use crate::minimax_h3::{AdalnPlan, ImageSchedule, ImageVaeSpec, VaeTiles, image_row_plan};
use crate::{
    backend::diagnostics_enabled,
    checkpoint::MappedCheckpoint,
    minimax_h3::{
        ImageLatents, ImageRequest, ImageRunOptions, ImageSpec, TEXT_ENCODER_LAYER, image_canvas,
        image_latent_extent, image_layout, image_noise_draw, image_presentation,
        image_reference_vae_input, image_rgb8, mix_and_patchify_reference_latent, mrope_table,
        unpatchify_latents,
    },
    model_spec::{Architecture, ModelSpec},
    vision_input::PositionPlan,
};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::Dtype;
use serde::Serialize;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    path::Path,
    time::Instant,
};

const COND_DIRECT_ATTN_MAX_ROWS: usize = 128;

/// Optional overrides for discriminating conditioner controls.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct ConditionerOptions {
    pub disable_causal_mask: bool,
    pub disable_deepstack: bool,
}

/// Optional multimodal vision inputs spliced into the Qwen3-VL conditioner sequence.
pub struct MultimodalConditionerInput<'a> {
    pub token_ids: &'a [u32],
    pub pos_plan: &'a PositionPlan,
    pub merged_vision: &'a [bf16],
    pub deepstack: &'a [Vec<bf16>],
}

#[cfg(not(test))]
type CondExecKey = usize;
#[cfg(test)]
type CondExecKey = (usize, bool);

#[derive(Clone, Debug, Serialize)]
pub struct ConditionerReport {
    pub prompt_rows: usize,
    pub hidden: usize,
    pub layers_run: usize,
    pub pinned_host_layers: usize,
    pub disk_layers: usize,
    pub unaligned_scratch_tensors: Vec<String>,
    pub open_ms: f64,
    pub compile_ms: f64,
    pub read_ms: f64,
    pub h2d_ms: f64,
    pub exec_ms: f64,
    pub hbm_before_bytes: i64,
    pub hbm_after_drop_bytes: i64,
    pub elapsed_ms: f64,
}

fn qwen_head_chunk(rows: usize, q_heads: usize) -> usize {
    if q_heads == 0 || rows <= COND_DIRECT_ATTN_MAX_ROWS {
        return q_heads;
    }
    let max_chunk = if rows <= 512 { 8 } else { 4 };
    (1..=q_heads.min(max_chunk))
        .rev()
        .find(|&hc| q_heads.is_multiple_of(hc))
        .unwrap_or(1)
}

fn qwen_layer_bytes(spec: &ModelSpec) -> Result<u64> {
    let d = u64::from(spec.hidden);
    let qw = u64::from(spec.q_width);
    let hd = u64::from(spec.head_dim);
    let kvw = u64::from(spec.kv_heads)
        .checked_mul(hd)
        .context("qwen_layer_bytes kv_width overflow")?;
    let inter = u64::from(spec.intermediate);
    let q_proj = qw
        .checked_mul(d)
        .context("qwen_layer_bytes q_proj overflow")?;
    let kv_proj = kvw
        .checked_mul(d)
        .and_then(|v| v.checked_mul(2))
        .context("qwen_layer_bytes kv_proj overflow")?;
    let qk_norm = hd
        .checked_mul(2)
        .context("qwen_layer_bytes qk_norm overflow")?;
    let o_proj = d
        .checked_mul(qw)
        .context("qwen_layer_bytes o_proj overflow")?;
    let gate_up = inter
        .checked_mul(d)
        .and_then(|v| v.checked_mul(2))
        .context("qwen_layer_bytes gate_up overflow")?;
    let down_proj = d
        .checked_mul(inter)
        .context("qwen_layer_bytes down_proj overflow")?;
    let elems = d
        .checked_add(q_proj)
        .and_then(|v| v.checked_add(kv_proj))
        .and_then(|v| v.checked_add(qk_norm))
        .and_then(|v| v.checked_add(o_proj))
        .and_then(|v| v.checked_add(d))
        .and_then(|v| v.checked_add(gate_up))
        .and_then(|v| v.checked_add(down_proj))
        .context("qwen_layer_bytes element count overflow")?;
    elems
        .checked_mul(2)
        .context("qwen_layer_bytes byte size overflow")
}

fn derive_conditioner_host_placements(
    topology: &TpuTopology,
    layer_bytes: u64,
    layers: usize,
) -> Result<Vec<BlockPlacement>> {
    ensure!(layers > 0, "conditioner has zero layers");
    let usable_hbm = topology.usable_hbm_bytes();
    ensure!(
        layer_bytes <= usable_hbm,
        "single conditioner layer ({layer_bytes} B) exceeds usable HBM ({usable_hbm} B) on {}",
        topology.chip_kind
    );
    let usable_host = topology.usable_host_bytes();
    let host_tier = if topology.has_pinned_host {
        BlockPlacement::PinnedHostStreamed
    } else {
        BlockPlacement::PageableHostStreamed
    };
    let mut placements = Vec::with_capacity(layers);
    let mut host_staged_bytes = 0u64;
    for _ in 0..layers {
        if host_staged_bytes.saturating_add(layer_bytes) <= usable_host {
            host_staged_bytes += layer_bytes;
            placements.push(host_tier);
        } else {
            placements.push(BlockPlacement::DiskStreamed);
        }
    }
    Ok(placements)
}

fn conditioner_layer_counts(placements: &[BlockPlacement]) -> (usize, usize) {
    let pinned_host_layers = placements
        .iter()
        .filter(|&&p| p == BlockPlacement::PinnedHostStreamed)
        .count();
    let disk_layers = placements
        .iter()
        .filter(|&&p| {
            matches!(
                p,
                BlockPlacement::PageableHostStreamed | BlockPlacement::DiskStreamed
            )
        })
        .count();
    (pinned_host_layers, disk_layers)
}

fn conditioner_persistent_hbm_bytes(
    rows: usize,
    hidden: usize,
    head_dim: usize,
    deepstack_layers: usize,
) -> Result<u64> {
    let act_bytes = u64::try_from(rows)
        .context("conditioner rows overflow u64")?
        .checked_mul(u64::try_from(hidden).context("conditioner hidden overflow u64")?)
        .and_then(|v| v.checked_mul(2))
        .context("conditioner activation bytes overflow u64")?;
    let rope_bytes = u64::try_from(rows)
        .context("conditioner rows overflow u64")?
        .checked_mul(u64::try_from(head_dim).context("conditioner head_dim overflow u64")?)
        .and_then(|v| v.checked_mul(2))
        .context("conditioner rope bytes overflow u64")?;
    // Two BF16 activation buffers (x + output/deepstack) plus rope and deepstack deltas.
    let act_count = u64::try_from(deepstack_layers)
        .context("deepstack layer count overflow u64")?
        .checked_add(2)
        .context("conditioner activation count overflow u64")?;
    act_bytes
        .checked_mul(act_count)
        .and_then(|v| v.checked_add(rope_bytes))
        .context("conditioner persistent HBM bytes overflow u64")
}

fn derive_conditioner_exec_plan(
    topology: &TpuTopology,
    layer_bytes: u64,
    layers: usize,
    persistent_hbm_bytes: u64,
    compiled_block_peak_bytes: u64,
) -> Result<TpuPlacementPlan> {
    let footprint = ModelFootprint {
        persistent_hbm_bytes,
        compiled_block_peak_bytes,
        compiled_block_weight_arg_bytes: layer_bytes,
        block_weight_bytes: vec![layer_bytes; layers],
    };
    TpuPlacementPlan::derive_host_streamed(topology, &footprint)
}

enum PlacedConditionerLayer {
    PinnedHost(Vec<TpuBuffer>),
    DiskStreamed { layer: usize },
}

/// Reusable Qwen3-VL text conditioner staged across host RAM per sensed TPU topology.
pub struct TpuConditioner {
    spec: ModelSpec,
    mrope_section: [u32; 3],
    ckpt: MappedCheckpoint,
    layer_bytes: u64,
    load_host_available_bytes: u64,
    block_placements: Vec<BlockPlacement>,
    last_plan: Option<TpuPlacementPlan>,
    layers: Vec<PlacedConditionerLayer>,
    unaligned_scratch_tensors: Vec<String>,
    logged_runtime_unaligned: bool,
    load_open_ms: f64,
    load_read_ms: f64,
    load_h2d_ms: f64,
    exec_cache: BTreeMap<CondExecKey, TpuExecutable>,
    add_exec_cache: BTreeMap<usize, TpuExecutable>,
}

impl TpuConditioner {
    /// Opens selective conditioner shards, derives host-streamed placement, and stages `pinned_host` layers once.
    pub fn load(dev: &TpuDevice, model: &Path) -> Result<Self> {
        #[cfg(not(test))]
        {
            Self::load_inner(dev, model)
        }
        #[cfg(test)]
        {
            Self::load_with_host_cap(dev, model, None)
        }
    }

    #[cfg(test)]
    pub(crate) fn load_with_host_cap(
        dev: &TpuDevice,
        model: &Path,
        host_available_cap_bytes: Option<u64>,
    ) -> Result<Self> {
        Self::load_inner(dev, model, host_available_cap_bytes)
    }

    fn load_inner(
        dev: &TpuDevice,
        model: &Path,
        #[cfg(test)] host_available_cap_bytes: Option<u64>,
    ) -> Result<Self> {
        let t_open = Instant::now();
        let text_dir = model.join("text_encoder");
        let spec = ModelSpec::read(&text_dir)?;
        ensure!(
            spec.architecture == Architecture::Qwen3Vl && spec.layers.len() > TEXT_ENCODER_LAYER,
            "expected Qwen3-VL text_encoder with > {TEXT_ENCODER_LAYER} layers"
        );
        let mrope_section = spec
            .vision
            .as_ref()
            .and_then(|v| v.mrope_section)
            .context("Qwen3-VL mrope_section missing")?;
        let ckpt = MappedCheckpoint::open_component_shards(&text_dir, "model", |name| {
            conditioner_text_tensor_needed(name, TEXT_ENCODER_LAYER)
        })?;
        let _manifest = ckpt.minimax_h3_conditioner_text_manifest(&spec, TEXT_ENCODER_LAYER)?;
        let load_open_ms = t_open.elapsed().as_secs_f64() * 1e3;

        #[cfg(not(test))]
        let live_topology = TpuTopology::detect(dev, None)?;
        #[cfg(test)]
        let mut live_topology = TpuTopology::detect(dev, None)?;
        #[cfg(test)]
        if let Some(cap) = host_available_cap_bytes {
            live_topology.host_available_bytes = live_topology.host_available_bytes.min(cap);
        }
        let layer_bytes = qwen_layer_bytes(&spec)?;
        let load_host_available_bytes = live_topology.host_available_bytes;
        let block_placements =
            derive_conditioner_host_placements(&live_topology, layer_bytes, TEXT_ENCODER_LAYER)?;

        let pinned_mem = dev.pinned_host_memory();
        let mut layers = Vec::with_capacity(TEXT_ENCODER_LAYER);
        let mut unaligned = Vec::new();
        let mut load_read_ms = 0.0f64;
        let mut load_h2d_ms = 0.0f64;

        if block_placements.first() == Some(&BlockPlacement::PinnedHostStreamed) {
            prefetch_qwen_layer_mmap(&ckpt, &spec, 0);
        }
        for (layer, &tier) in block_placements.iter().enumerate() {
            if block_placements.get(layer + 1) == Some(&BlockPlacement::PinnedHostStreamed) {
                prefetch_qwen_layer_mmap(&ckpt, &spec, layer + 1);
            }
            let placed = match tier {
                BlockPlacement::PinnedHostStreamed => {
                    let target = pinned_mem.context(
                        "conditioner plan assigned PinnedHostStreamed without pinned_host",
                    )?;
                    let (bufs, r_ms, h_ms) = stage_qwen_layer_from_mmap(
                        dev,
                        &ckpt,
                        &spec,
                        layer,
                        Some(target),
                        &mut unaligned,
                    )?;
                    load_read_ms += r_ms;
                    load_h2d_ms += h_ms;
                    PlacedConditionerLayer::PinnedHost(bufs)
                }
                BlockPlacement::PageableHostStreamed | BlockPlacement::DiskStreamed => {
                    PlacedConditionerLayer::DiskStreamed { layer }
                }
                BlockPlacement::HbmResident => {
                    bail!("conditioner host-streamed plan assigned HbmResident layer {layer}")
                }
            };
            layers.push(placed);
        }
        let t_wait = Instant::now();
        for (layer, placed) in layers.iter().enumerate() {
            let PlacedConditionerLayer::PinnedHost(bufs) = placed else {
                continue;
            };
            for buf in bufs {
                buf.await_ready()
                    .with_context(|| format!("await pinned_host layer {layer}"))?;
            }
        }
        load_h2d_ms += t_wait.elapsed().as_secs_f64() * 1e3;
        log_unaligned_scratch_once(&unaligned);

        Ok(Self {
            spec,
            mrope_section,
            ckpt,
            layer_bytes,
            load_host_available_bytes,
            block_placements,
            last_plan: None,
            layers,
            unaligned_scratch_tensors: unaligned,
            logged_runtime_unaligned: false,
            load_open_ms,
            load_read_ms,
            load_h2d_ms,
            exec_cache: BTreeMap::new(),
            add_exec_cache: BTreeMap::new(),
        })
    }

    pub fn plan(&self) -> Option<&TpuPlacementPlan> {
        self.last_plan.as_ref()
    }

    /// Returns `(open_ms, read_ms, h2d_ms)` spent during `TpuConditioner::load`.
    pub fn load_timings_ms(&self) -> (f64, f64, f64) {
        (self.load_open_ms, self.load_read_ms, self.load_h2d_ms)
    }

    pub fn unaligned_scratch_tensors(&self) -> &[String] {
        &self.unaligned_scratch_tensors
    }

    /// Measures one `pinned_host -> HBM` `CopyToMemory` transfer of layer 0 (`975.20 MB`), returning `(bytes, elapsed_ms, gb_s)`.
    pub fn measure_layer0_pinned_h2d(&self, dev: &TpuDevice) -> Result<Option<(usize, f64, f64)>> {
        let Some(PlacedConditionerLayer::PinnedHost(pinned)) = self.layers.first() else {
            return Ok(None);
        };
        let bytes = usize::try_from(qwen_layer_bytes(&self.spec)?)
            .context("conditioner layer bytes overflow usize")?;
        let t0 = Instant::now();
        let mut hbm_bufs = Vec::with_capacity(pinned.len());
        for buf in pinned {
            hbm_bufs.push(dev.copy_buffer_to_default_hbm_async(buf)?);
        }
        for buf in &hbm_bufs {
            buf.await_ready()?;
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        drop(hbm_bufs);
        let gb_s = if elapsed_s > 0.0 {
            (bytes as f64) / (elapsed_s * 1e9)
        } else {
            0.0
        };
        Ok(Some((bytes, elapsed_s * 1e3, gb_s)))
    }

    fn stage_layer_async(
        &self,
        dev: &TpuDevice,
        layer: usize,
        unaligned: &mut Vec<String>,
    ) -> Result<(Vec<TpuBuffer>, f64, f64)> {
        match &self.layers[layer] {
            PlacedConditionerLayer::PinnedHost(pinned) => {
                let t0 = Instant::now();
                let mut hbm = Vec::with_capacity(pinned.len());
                for buf in pinned {
                    hbm.push(dev.copy_buffer_to_default_hbm_async(buf)?);
                }
                Ok((hbm, 0.0, t0.elapsed().as_secs_f64() * 1e3))
            }
            PlacedConditionerLayer::DiskStreamed { layer: l } => {
                if *l + 1 < TEXT_ENCODER_LAYER {
                    prefetch_qwen_layer_mmap(&self.ckpt, &self.spec, *l + 1);
                }
                stage_qwen_layer_from_mmap(dev, &self.ckpt, &self.spec, *l, None, unaligned)
            }
        }
    }

    /// Runs the 50-layer conditioner on resident `pinned_host`/disk layers, reusing compiled executables by `rows`.
    pub fn encode(
        &mut self,
        dev: &TpuDevice,
        token_ids: &[u32],
    ) -> Result<(Vec<bf16>, ConditionerReport)> {
        ensure!(!token_ids.is_empty(), "conditioner token_ids is empty");
        let rows = token_ids.len();
        let pos_plan = PositionPlan::text(rows, rows)?;
        self.encode_multimodal(
            dev,
            &MultimodalConditionerInput {
                token_ids,
                pos_plan: &pos_plan,
                merged_vision: &[],
                deepstack: &[],
            },
        )
    }

    #[cfg(test)]
    pub(crate) fn encode_with_controls(
        &mut self,
        dev: &TpuDevice,
        token_ids: &[u32],
        opts: &ConditionerOptions,
    ) -> Result<(Vec<bf16>, ConditionerReport)> {
        ensure!(!token_ids.is_empty(), "conditioner token_ids is empty");
        let rows = token_ids.len();
        let pos_plan = PositionPlan::text(rows, rows)?;
        self.encode_multimodal_with_controls(
            dev,
            &MultimodalConditionerInput {
                token_ids,
                pos_plan: &pos_plan,
                merged_vision: &[],
                deepstack: &[],
            },
            opts,
        )
    }

    /// Runs the 50-layer conditioner with spliced vision embeddings, 3D mRoPE positions, and layers `0..2` deepstack injection.
    pub fn encode_multimodal(
        &mut self,
        dev: &TpuDevice,
        input: &MultimodalConditionerInput<'_>,
    ) -> Result<(Vec<bf16>, ConditionerReport)> {
        #[cfg(not(test))]
        {
            self.encode_multimodal_inner(dev, input)
        }
        #[cfg(test)]
        {
            self.encode_multimodal_with_controls(dev, input, &ConditionerOptions::default())
        }
    }

    #[cfg(test)]
    pub(crate) fn encode_multimodal_with_controls(
        &mut self,
        dev: &TpuDevice,
        input: &MultimodalConditionerInput<'_>,
        opts: &ConditionerOptions,
    ) -> Result<(Vec<bf16>, ConditionerReport)> {
        self.encode_multimodal_inner(dev, input, opts)
    }

    fn encode_multimodal_inner(
        &mut self,
        dev: &TpuDevice,
        input: &MultimodalConditionerInput<'_>,
        #[cfg(test)] opts: &ConditionerOptions,
    ) -> Result<(Vec<bf16>, ConditionerReport)> {
        ensure!(
            !input.token_ids.is_empty(),
            "conditioner token_ids is empty"
        );
        let t0 = Instant::now();
        let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;

        let t_prep = Instant::now();
        let rows = input.token_ids.len();
        let hidden = self.spec.hidden as usize;
        let q_heads = self.spec.q_heads as usize;
        let kv_heads = self.spec.kv_heads as usize;
        let head_dim = self.spec.head_dim as usize;
        let intermediate = self.spec.intermediate as usize;
        let mut embeds = lookup_bf16_embeddings(
            &self.ckpt,
            input.token_ids,
            self.spec.vocab as usize,
            hidden,
        )?;
        let splices = prepare_conditioner_inputs(input, &mut embeds, hidden)?;
        let rope_f32 = mrope_table(
            input.pos_plan,
            self.mrope_section,
            self.spec.rope_theta,
            self.spec.head_dim,
        )?;
        let rope_bf16: Vec<bf16> = rope_f32.into_iter().map(bf16::from_f32).collect();
        ensure!(
            rope_bf16.iter().all(|v| v.is_finite()),
            "conditioner mRoPE table contains non-finite value"
        );
        let open_ms = t_prep.elapsed().as_secs_f64() * 1e3;

        #[cfg(not(test))]
        let key = rows;
        #[cfg(test)]
        let causal = !opts.disable_causal_mask;
        #[cfg(test)]
        let key = (rows, causal);
        let mut compile_ms = match self.exec_cache.entry(key) {
            Entry::Occupied(_) => 0.0,
            Entry::Vacant(slot) => {
                let t_comp = Instant::now();
                let layer_mlir = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
                    rows,
                    hidden,
                    heads: q_heads,
                    kv_heads,
                    head_dim,
                    intermediate,
                    head_chunk: qwen_head_chunk(rows, q_heads),
                    rms_norm_eps: self.spec.rms_eps,
                    #[cfg(test)]
                    causal,
                })?;
                let compiled = dev.compile_mlir(&layer_mlir)?;
                let ms = t_comp.elapsed().as_secs_f64() * 1e3;
                slot.insert(compiled);
                ms
            }
        };
        #[cfg(not(test))]
        let use_deepstack = !input.deepstack.is_empty();
        #[cfg(test)]
        let use_deepstack = !input.deepstack.is_empty() && !opts.disable_deepstack;
        if use_deepstack && let Entry::Vacant(slot) = self.add_exec_cache.entry(rows) {
            let t_comp = Instant::now();
            slot.insert(dev.compile_mlir(&emit_bf16_add_2d(rows, hidden)?)?);
            compile_ms += t_comp.elapsed().as_secs_f64() * 1e3;
        }
        let compiled_block_peak_bytes = self
            .exec_cache
            .get(&key)
            .context("conditioner executable missing from cache")?
            .compiled_peak_bytes(self.layer_bytes, "conditioner layer")?;
        let mut exec_topology = TpuTopology::detect(dev, None)?;
        exec_topology.host_available_bytes = self.load_host_available_bytes;
        let deepstack_layers = if use_deepstack {
            input.deepstack.len()
        } else {
            0
        };
        let persistent_hbm_bytes =
            conditioner_persistent_hbm_bytes(rows, hidden, head_dim, deepstack_layers)?;
        let exec_plan = derive_conditioner_exec_plan(
            &exec_topology,
            self.layer_bytes,
            TEXT_ENCODER_LAYER,
            persistent_hbm_bytes,
            compiled_block_peak_bytes,
        )?;
        let schedule = plan_prefetch_schedule(&self.block_placements, exec_plan.prefetch_depth)?;
        self.last_plan = Some(exec_plan);

        let exec = self
            .exec_cache
            .get(&key)
            .context("conditioner executable missing from cache")?;
        let add_exec = if use_deepstack {
            Some(
                self.add_exec_cache
                    .get(&rows)
                    .context("conditioner deepstack add executable missing from cache")?,
            )
        } else {
            None
        };

        let t_in = Instant::now();
        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        let mut x = dev.upload_bf16(&embeds, &[rows as i64, hidden as i64], sem)?;
        let rope = dev.upload_bf16(&rope_bf16, &[rows as i64, head_dim as i64], sem)?;
        let mut ds_bufs: Vec<Option<TpuBuffer>> = if use_deepstack {
            upload_deepstack_deltas(dev, rows, hidden, input.deepstack, &splices, sem)?
                .into_iter()
                .map(Some)
                .collect()
        } else {
            Vec::new()
        };
        let mut h2d_ms = t_in.elapsed().as_secs_f64() * 1e3;
        let mut read_ms = 0.0f64;
        let mut exec_ms = 0.0f64;
        let mut runtime_unaligned = Vec::new();
        let out_bytes = rows * hidden * 2;

        let mut active_slot: Option<(usize, Vec<TpuBuffer>)> = None;
        let mut prefetched_slot: Option<(usize, Vec<TpuBuffer>)> = None;
        let mut pending_ds_events: Vec<TpuEvent> = Vec::with_capacity(ds_bufs.len());
        for step in &schedule {
            let layer = step.block;
            if let Some(load_l) = step.load_before {
                ensure!(
                    load_l == layer && active_slot.is_none(),
                    "conditioner prefetch load_before mismatch at layer {layer}"
                );
                let (bufs, r_ms, h_ms) =
                    self.stage_layer_async(dev, layer, &mut runtime_unaligned)?;
                read_ms += r_ms;
                h2d_ms += h_ms;
                active_slot = Some((layer, bufs));
            } else if step.release_after {
                let (pf_l, bufs) = prefetched_slot
                    .take()
                    .with_context(|| format!("missing prefetched conditioner layer {layer}"))?;
                ensure!(pf_l == layer, "prefetched layer {pf_l} != {layer}");
                active_slot = Some((layer, bufs));
            }

            let (_, cur_weights) = active_slot
                .as_ref()
                .with_context(|| format!("missing active conditioner layer {layer}"))?;
            let t_ready = Instant::now();
            for buf in cur_weights {
                buf.await_ready()
                    .with_context(|| format!("await conditioner layer {layer} weights"))?;
            }
            h2d_ms += t_ready.elapsed().as_secs_f64() * 1e3;

            let mut args: Vec<&TpuBuffer> = Vec::with_capacity(13);
            args.push(&x);
            args.push(&rope);
            for wb in cur_weights {
                args.push(wb);
            }
            let t_launch = Instant::now();
            let (mut outs, ev) = exec.execute_async(&args, &[out_bytes])?;
            let launch_ms = t_launch.elapsed().as_secs_f64() * 1e3;
            if let Some(next_l) = step.prefetch_during {
                ensure!(
                    prefetched_slot.is_none(),
                    "conditioner prefetch slot already occupied before layer {next_l}"
                );
                let (bufs, r_ms, h_ms) =
                    self.stage_layer_async(dev, next_l, &mut runtime_unaligned)?;
                read_ms += r_ms;
                h2d_ms += h_ms;
                prefetched_slot = Some((next_l, bufs));
            }
            let t_wait = Instant::now();
            ev.wait()
                .with_context(|| format!("Qwen3-VL layer {layer} execute"))?;
            exec_ms += launch_ms + t_wait.elapsed().as_secs_f64() * 1e3;
            x = outs.pop().context("Qwen3-VL layer returned zero outputs")?;
            if step.release_after {
                active_slot = None;
            }
            if let (Some(add_e), Some(ds)) =
                (add_exec, ds_bufs.get_mut(layer).and_then(Option::take))
            {
                let t_ds = Instant::now();
                let (mut add_outs, add_ev) = add_e.execute_async(&[&x, &ds], &[out_bytes])?;
                x = add_outs
                    .pop()
                    .context("conditioner deepstack add returned zero outputs")?;
                drop(ds);
                pending_ds_events.push(add_ev);
                exec_ms += t_ds.elapsed().as_secs_f64() * 1e3;
            }
        }
        ensure!(
            active_slot.is_none() && prefetched_slot.is_none(),
            "TpuConditioner leaked staging slot"
        );
        let t_ds_wait = Instant::now();
        for ev in pending_ds_events {
            ev.wait().context("conditioner deepstack add execute")?;
        }
        exec_ms += t_ds_wait.elapsed().as_secs_f64() * 1e3;
        let t_dl = Instant::now();
        let output = x.download_bf16()?;
        exec_ms += t_dl.elapsed().as_secs_f64() * 1e3;
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "Qwen3-VL conditioner output contains non-finite value"
        );
        drop((x, rope, ds_bufs));
        if !self.logged_runtime_unaligned && !runtime_unaligned.is_empty() {
            log_unaligned_scratch_once(&runtime_unaligned);
            self.logged_runtime_unaligned = true;
        }
        let hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
        let (pinned_host_layers, disk_layers) = conditioner_layer_counts(&self.block_placements);
        Ok((
            output,
            ConditionerReport {
                prompt_rows: rows,
                hidden,
                layers_run: TEXT_ENCODER_LAYER,
                pinned_host_layers,
                disk_layers,
                unaligned_scratch_tensors: runtime_unaligned,
                open_ms,
                compile_ms,
                read_ms,
                h2d_ms,
                exec_ms,
                hbm_before_bytes,
                hbm_after_drop_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            },
        ))
    }
}

fn prepare_conditioner_inputs(
    input: &MultimodalConditionerInput<'_>,
    embeds: &mut [bf16],
    hidden: usize,
) -> Result<Vec<crate::vision_input::SpliceRange>> {
    let rows = input.token_ids.len();
    ensure!(
        input.pos_plan.prompt_rows() == rows,
        "conditioner pos_plan prompt_rows {} != token_ids len {rows}",
        input.pos_plan.prompt_rows()
    );
    ensure!(
        input.deepstack.len() <= TEXT_ENCODER_LAYER,
        "conditioner deepstack layer count {} exceeds {TEXT_ENCODER_LAYER}",
        input.deepstack.len()
    );
    let splices = input.pos_plan.splices(0..rows)?;
    if !splices.is_empty() || !input.merged_vision.is_empty() {
        splice_vision_rows(embeds, input.merged_vision, &splices, hidden)?;
    }
    if !input.deepstack.is_empty() {
        ensure!(
            !splices.is_empty(),
            "conditioner deepstack supplied without image splice ranges"
        );
        for (idx, ds) in input.deepstack.iter().enumerate() {
            ensure!(
                ds.len() == input.merged_vision.len(),
                "conditioner deepstack[{idx}] len {} != merged_vision len {}",
                ds.len(),
                input.merged_vision.len()
            );
            ensure!(
                ds.iter().all(|v| v.is_finite()),
                "conditioner deepstack[{idx}] contains non-finite value"
            );
        }
    }
    Ok(splices)
}

fn splice_vision_rows(
    embeds: &mut [bf16],
    merged_vision: &[bf16],
    splices: &[crate::vision_input::SpliceRange],
    hidden: usize,
) -> Result<()> {
    ensure!(
        hidden > 0,
        "vision splice hidden dimension must be positive"
    );
    ensure!(
        !splices.is_empty(),
        "merged_vision supplied without image splice ranges"
    );
    ensure!(
        !merged_vision.is_empty(),
        "vision splice ranges require non-empty merged_vision"
    );
    ensure!(
        merged_vision.iter().all(|v| v.is_finite()),
        "vision splice features contain non-finite value"
    );
    let mut covered = 0usize;
    for sr in splices {
        ensure!(
            sr.chunk_rows.start <= sr.chunk_rows.end
                && sr.feature_rows.start <= sr.feature_rows.end,
            "inverted vision splice range: chunk={:?} feature={:?}",
            sr.chunk_rows,
            sr.feature_rows
        );
        let count = sr.chunk_rows.len();
        ensure!(
            count == sr.feature_rows.len(),
            "vision splice range mismatch"
        );
        let dst_start = sr
            .chunk_rows
            .start
            .checked_mul(hidden)
            .context("vision splice dst start overflow")?;
        let dst_end = sr
            .chunk_rows
            .end
            .checked_mul(hidden)
            .context("vision splice dst end overflow")?;
        let src_start = sr
            .feature_rows
            .start
            .checked_mul(hidden)
            .context("vision splice src start overflow")?;
        let src_end = sr
            .feature_rows
            .end
            .checked_mul(hidden)
            .context("vision splice src end overflow")?;
        ensure!(
            dst_end <= embeds.len() && src_end <= merged_vision.len(),
            "vision splice out of bounds: dst={dst_end}/{} src={src_end}/{}",
            embeds.len(),
            merged_vision.len()
        );
        embeds[dst_start..dst_end].copy_from_slice(&merged_vision[src_start..src_end]);
        covered = covered
            .checked_add(count)
            .context("vision splice covered rows overflow")?;
    }
    let expected_len = covered
        .checked_mul(hidden)
        .context("vision splice element count overflow")?;
    ensure!(
        expected_len == merged_vision.len(),
        "merged_vision len {} != covered {} * {hidden}",
        merged_vision.len(),
        covered
    );
    Ok(())
}

fn upload_deepstack_deltas(
    dev: &TpuDevice,
    rows: usize,
    hidden: usize,
    deepstack: &[Vec<bf16>],
    splices: &[crate::vision_input::SpliceRange],
    sem: HostSemantics,
) -> Result<Vec<TpuBuffer>> {
    if deepstack.is_empty() {
        return Ok(Vec::new());
    }
    let delta_len = rows
        .checked_mul(hidden)
        .context("deepstack delta length overflow")?;
    let mut delta = vec![bf16::ZERO; delta_len];
    let mut bufs = Vec::with_capacity(deepstack.len());
    for features in deepstack {
        splice_vision_rows(&mut delta, features, splices, hidden)?;
        bufs.push(dev.upload_bf16(&delta, &[rows as i64, hidden as i64], sem)?);
    }
    Ok(bufs)
}

/// Runs the Qwen3-VL text conditioner through `TEXT_ENCODER_LAYER` (50) on TPU, returning `[rows, 5120]` BF16.
pub fn run_conditioner_with_device(
    dev: &TpuDevice,
    model: &Path,
    token_ids: &[u32],
) -> Result<(Vec<bf16>, ConditionerReport)> {
    ensure!(!token_ids.is_empty(), "conditioner token_ids is empty");
    let rows = token_ids.len();
    let pos_plan = PositionPlan::text(rows, rows)?;
    run_conditioner_multimodal_with_device(
        dev,
        model,
        &MultimodalConditionerInput {
            token_ids,
            pos_plan: &pos_plan,
            merged_vision: &[],
            deepstack: &[],
        },
    )
}

/// Runs one-shot direct `Mmap -> HBM` Qwen3-VL multimodal conditioning with spliced vision and deepstack features.
pub fn run_conditioner_multimodal_with_device(
    dev: &TpuDevice,
    model: &Path,
    input: &MultimodalConditionerInput<'_>,
) -> Result<(Vec<bf16>, ConditionerReport)> {
    #[cfg(not(test))]
    {
        run_conditioner_multimodal_inner(dev, model, input)
    }
    #[cfg(test)]
    {
        run_conditioner_multimodal_with_device_controls(
            dev,
            model,
            input,
            &ConditionerOptions::default(),
        )
    }
}

#[cfg(test)]
fn run_conditioner_multimodal_with_device_controls(
    dev: &TpuDevice,
    model: &Path,
    input: &MultimodalConditionerInput<'_>,
    opts: &ConditionerOptions,
) -> Result<(Vec<bf16>, ConditionerReport)> {
    run_conditioner_multimodal_inner(dev, model, input, opts)
}

fn run_conditioner_multimodal_inner(
    dev: &TpuDevice,
    model: &Path,
    input: &MultimodalConditionerInput<'_>,
    #[cfg(test)] opts: &ConditionerOptions,
) -> Result<(Vec<bf16>, ConditionerReport)> {
    ensure!(
        !input.token_ids.is_empty(),
        "conditioner token_ids is empty"
    );
    let t0 = Instant::now();
    let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
    let text_dir = model.join("text_encoder");
    let spec = ModelSpec::read(&text_dir)?;
    ensure!(
        spec.architecture == Architecture::Qwen3Vl && spec.layers.len() > TEXT_ENCODER_LAYER,
        "expected Qwen3-VL text_encoder with > {TEXT_ENCODER_LAYER} layers"
    );
    let mrope_section = spec
        .vision
        .as_ref()
        .and_then(|v| v.mrope_section)
        .context("Qwen3-VL mrope_section missing")?;

    let ckpt = MappedCheckpoint::open_component_shards(&text_dir, "model", |name| {
        conditioner_text_tensor_needed(name, TEXT_ENCODER_LAYER)
    })?;
    let _manifest = ckpt.minimax_h3_conditioner_text_manifest(&spec, TEXT_ENCODER_LAYER)?;

    let rows = input.token_ids.len();
    let hidden = spec.hidden as usize;
    let q_heads = spec.q_heads as usize;
    let kv_heads = spec.kv_heads as usize;
    let head_dim = spec.head_dim as usize;
    let intermediate = spec.intermediate as usize;

    let mut embeds = lookup_bf16_embeddings(&ckpt, input.token_ids, spec.vocab as usize, hidden)?;
    let splices = prepare_conditioner_inputs(input, &mut embeds, hidden)?;
    let rope_f32 = mrope_table(
        input.pos_plan,
        mrope_section,
        spec.rope_theta,
        spec.head_dim,
    )?;
    let rope_bf16: Vec<bf16> = rope_f32.into_iter().map(bf16::from_f32).collect();
    ensure!(
        rope_bf16.iter().all(|v| v.is_finite()),
        "conditioner mRoPE table contains non-finite value"
    );
    let open_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t_comp = Instant::now();
    let layer_mlir = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
        rows,
        hidden,
        heads: q_heads,
        kv_heads,
        head_dim,
        intermediate,
        head_chunk: qwen_head_chunk(rows, q_heads),
        rms_norm_eps: spec.rms_eps,
        #[cfg(test)]
        causal: !opts.disable_causal_mask,
    })?;
    let exec = dev.compile_mlir(&layer_mlir)?;
    #[cfg(not(test))]
    let use_deepstack = !input.deepstack.is_empty();
    #[cfg(test)]
    let use_deepstack = !input.deepstack.is_empty() && !opts.disable_deepstack;
    let add_exec = if use_deepstack {
        Some(dev.compile_mlir(&emit_bf16_add_2d(rows, hidden)?)?)
    } else {
        None
    };
    let compile_ms = t_comp.elapsed().as_secs_f64() * 1e3;
    let layer_bytes = qwen_layer_bytes(&spec)?;
    let compiled_block_peak_bytes = exec.compiled_peak_bytes(layer_bytes, "conditioner layer")?;
    let live_topology = TpuTopology::detect(dev, None)?;
    let deepstack_layers = if use_deepstack {
        input.deepstack.len()
    } else {
        0
    };
    let persistent_hbm_bytes =
        conditioner_persistent_hbm_bytes(rows, hidden, head_dim, deepstack_layers)?;
    let exec_plan = derive_conditioner_exec_plan(
        &live_topology,
        layer_bytes,
        TEXT_ENCODER_LAYER,
        persistent_hbm_bytes,
        compiled_block_peak_bytes,
    )?;
    let overlap_next = exec_plan.prefetch_depth >= 2;

    let t_in = Instant::now();
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let mut x = dev.upload_bf16(&embeds, &[rows as i64, hidden as i64], sem)?;
    let rope = dev.upload_bf16(&rope_bf16, &[rows as i64, head_dim as i64], sem)?;
    let mut ds_bufs: Vec<Option<TpuBuffer>> = if use_deepstack {
        upload_deepstack_deltas(dev, rows, hidden, input.deepstack, &splices, sem)?
            .into_iter()
            .map(Some)
            .collect()
    } else {
        Vec::new()
    };
    let mut h2d_ms = t_in.elapsed().as_secs_f64() * 1e3;
    let mut read_ms = 0.0f64;
    let mut exec_ms = 0.0f64;
    let mut unaligned = Vec::new();
    let out_bytes = rows * hidden * 2;

    prefetch_qwen_layer_mmap(&ckpt, &spec, 0);
    if overlap_next && TEXT_ENCODER_LAYER > 1 {
        prefetch_qwen_layer_mmap(&ckpt, &spec, 1);
    }
    let (mut cur_weights, r0, h0) =
        stage_qwen_layer_from_mmap(dev, &ckpt, &spec, 0, None, &mut unaligned)?;
    read_ms += r0;
    h2d_ms += h0;
    let mut pending_ds_events: Vec<TpuEvent> = Vec::with_capacity(ds_bufs.len());
    for layer in 0..TEXT_ENCODER_LAYER {
        let t_ready = Instant::now();
        for wb in &cur_weights {
            wb.await_ready()
                .with_context(|| format!("await Qwen3-VL layer {layer} weights"))?;
        }
        h2d_ms += t_ready.elapsed().as_secs_f64() * 1e3;

        let mut args: Vec<&TpuBuffer> = Vec::with_capacity(13);
        args.push(&x);
        args.push(&rope);
        for wb in &cur_weights {
            args.push(wb);
        }
        let t_launch = Instant::now();
        let (mut outs, ev) = exec.execute_async(&args, &[out_bytes])?;
        let launch_ms = t_launch.elapsed().as_secs_f64() * 1e3;
        let mut next_weights = if overlap_next && layer + 1 < TEXT_ENCODER_LAYER {
            if layer + 2 < TEXT_ENCODER_LAYER {
                prefetch_qwen_layer_mmap(&ckpt, &spec, layer + 2);
            }
            let (bufs, r_ms, h_ms) =
                stage_qwen_layer_from_mmap(dev, &ckpt, &spec, layer + 1, None, &mut unaligned)?;
            read_ms += r_ms;
            h2d_ms += h_ms;
            Some(bufs)
        } else {
            None
        };
        let t_wait = Instant::now();
        ev.wait()
            .with_context(|| format!("Qwen3-VL layer {layer} execute"))?;
        exec_ms += launch_ms + t_wait.elapsed().as_secs_f64() * 1e3;
        x = outs.pop().context("Qwen3-VL layer returned zero outputs")?;
        drop(cur_weights);
        if let (Some(add_e), Some(ds)) = (
            add_exec.as_ref(),
            ds_bufs.get_mut(layer).and_then(Option::take),
        ) {
            let t_ds = Instant::now();
            let (mut add_outs, add_ev) = add_e.execute_async(&[&x, &ds], &[out_bytes])?;
            x = add_outs
                .pop()
                .context("conditioner deepstack add returned zero outputs")?;
            drop(ds);
            pending_ds_events.push(add_ev);
            exec_ms += t_ds.elapsed().as_secs_f64() * 1e3;
        }
        if !overlap_next && layer + 1 < TEXT_ENCODER_LAYER {
            prefetch_qwen_layer_mmap(&ckpt, &spec, layer + 1);
            let (bufs, r_ms, h_ms) =
                stage_qwen_layer_from_mmap(dev, &ckpt, &spec, layer + 1, None, &mut unaligned)?;
            read_ms += r_ms;
            h2d_ms += h_ms;
            next_weights = Some(bufs);
        }
        cur_weights = next_weights.unwrap_or_default();
    }
    let t_ds_wait = Instant::now();
    for ev in pending_ds_events {
        ev.wait().context("conditioner deepstack add execute")?;
    }
    exec_ms += t_ds_wait.elapsed().as_secs_f64() * 1e3;
    let t_dl = Instant::now();
    let output = x.download_bf16()?;
    exec_ms += t_dl.elapsed().as_secs_f64() * 1e3;
    ensure!(
        output.iter().all(|v| v.is_finite()),
        "Qwen3-VL conditioner output contains non-finite value"
    );
    drop((x, rope, ds_bufs, add_exec, exec, ckpt));
    log_unaligned_scratch_once(&unaligned);
    let hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
    Ok((
        output,
        ConditionerReport {
            prompt_rows: rows,
            hidden,
            layers_run: TEXT_ENCODER_LAYER,
            pinned_host_layers: 0,
            disk_layers: TEXT_ENCODER_LAYER,
            unaligned_scratch_tensors: unaligned,
            open_ms,
            compile_ms,
            read_ms,
            h2d_ms,
            exec_ms,
            hbm_before_bytes,
            hbm_after_drop_bytes,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        },
    ))
}

/// End-to-end MiniMax-H3-Image generation and reference editing on TPU, matching CUDA `image_latents`.
pub fn image_latents(
    model: &Path,
    options: &ImageRunOptions,
    request: &ImageRequest,
) -> Result<ImageLatents> {
    ensure!(
        !options.low_precision_attention,
        "low-precision attention is CUDA-only"
    );
    let dev = TpuDevice::open_default(options.device)?;
    image_latents_with_device(&dev, model, request, None)
}

/// End-to-end MiniMax-H3-Image generation and editing on an open [`TpuDevice`] with optional supplied noise.
pub fn image_latents_with_device(
    dev: &TpuDevice,
    model: &Path,
    request: &ImageRequest,
    supplied_noise: Option<&[f32]>,
) -> Result<ImageLatents> {
    ensure!(!request.prompt.is_empty(), "image prompt is empty");
    if request.expander.is_some() {
        bail!("TPU image generation does not yet support --expand");
    }
    let spec = ImageSpec::read(model)?;
    let (canvas_h, canvas_w) = image_canvas(
        &spec,
        request.height,
        request.width,
        request.min_generation_area,
    )?;
    let (latent_h, latent_w) = image_latent_extent(&spec, canvas_h, canvas_w)?;
    let patch_dim = spec.row_width();
    let generated_rows = (latent_h / spec.patch[1]) * (latent_w / spec.patch[2]);

    // Prepare reference VAE inputs and compute the single Philox noise split:
    // `[ref_posteriors | generated_init_rows | ref_mix_noise]`.
    let mut prepared_refs = Vec::with_capacity(request.references.len());
    let mut noise_count = 0usize;
    for reference in &request.references {
        let pref = image_reference_vae_input(&spec, &reference.image)?;
        noise_count = noise_count
            .checked_add(pref.posterior)
            .context("image noise count overflows")?;
        prepared_refs.push(pref);
    }
    let generated_at = noise_count;
    noise_count = noise_count
        .checked_add(generated_rows * patch_dim)
        .context("image noise count overflows")?;
    let mix_at = noise_count;
    for pref in &prepared_refs {
        noise_count = noise_count
            .checked_add(pref.cropped)
            .context("image noise count overflows")?;
    }

    let noise = match supplied_noise {
        Some(v) => {
            ensure!(
                v.len() == noise_count && v.iter().all(|x| x.is_finite()),
                "supplied noise len {} != {noise_count} or non-finite",
                v.len()
            );
            v.to_vec()
        }
        None => image_noise_draw(request.seed, noise_count),
    };

    // 1. Encode reference images with the single-frame F32 VAE encoder (dropped before conditioner loads).
    let mut reference_rows = Vec::new();
    let mut reference_extents = Vec::with_capacity(prepared_refs.len());
    if !prepared_refs.is_empty() {
        let mut encoder = TpuImageVaeEncoder::load(dev, model)?;
        let mut post_cursor = 0usize;
        let mut mix_cursor = mix_at;
        for (idx, pref) in prepared_refs.iter().enumerate() {
            let eps = &noise[post_cursor..post_cursor + pref.posterior];
            post_cursor += pref.posterior;
            let (latent, shape, enc_rep) = encoder.encode(dev, pref.extent, &pref.rgb_f32, eps)?;
            let [ref_lh, ref_lw] = pref.latent_extent;
            ensure!(
                shape == [ref_lh, ref_lw] && latent.len() == pref.cropped,
                "reference latent extent mismatch"
            );
            if diagnostics_enabled() {
                eprintln!(
                    "tpu image stage=vae_encode ref={} extent={}x{} tiles={} load_weights_ms={:.1} compile_ms={:.1} exec_ms={:.1} cpu_post_ms={:.1} total_ms={:.1}",
                    idx,
                    pref.extent[1],
                    pref.extent[0],
                    enc_rep.tile_count,
                    enc_rep.load_weights_ms,
                    enc_rep.compile_ms,
                    enc_rep.exec_ms,
                    enc_rep.cpu_post_ms,
                    enc_rep.elapsed_ms,
                );
            }
            let mix = &noise[mix_cursor..mix_cursor + pref.cropped];
            mix_cursor += pref.cropped;
            reference_rows.extend(mix_and_patchify_reference_latent(
                &spec,
                &latent,
                mix,
                pref.latent_extent,
            )?);
            reference_extents.push((ref_lh, ref_lw));
        }
        ensure!(
            post_cursor == generated_at && mix_cursor == noise.len(),
            "reference noise split mismatch"
        );
        drop(encoder);
    }
    drop(prepared_refs);

    // 2. Build presentation, run vision tower when references are present, then run 50-layer conditioner.
    let encoder = model.join("text_encoder");
    let tokenizer = crate::serve::detok::Shared::load(&encoder)?;
    let pres = image_presentation(
        model,
        &spec,
        &request.prompt,
        &request.references,
        (&encoder, &tokenizer),
    )?;
    drop((encoder, tokenizer));
    let layout = image_layout(
        &spec,
        &pres.text_tags,
        &reference_extents,
        latent_h,
        latent_w,
    )?;

    let (merged_vision, deepstack) = if pres.grids.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let (vis_out, vis_rep) =
            run_vision_tower_with_device(dev, model, &pres.grids, &pres.pixel_values)?;
        if diagnostics_enabled() {
            eprintln!(
                "tpu image stage=vision images={} patches={} tokens={} load_ms={:.1} compile_ms={:.1} exec_ms={:.1} total_ms={:.1}",
                vis_rep.image_count,
                vis_rep.patch_rows,
                vis_rep.merged_tokens,
                vis_rep.load_ms,
                vis_rep.compile_ms,
                vis_rep.exec_ms,
                vis_rep.elapsed_ms,
            );
        }
        (vis_out.merged, vis_out.deepstack)
    };

    let (prompt_embeds, cond_rep) = run_conditioner_multimodal_with_device(
        dev,
        model,
        &MultimodalConditionerInput {
            token_ids: &pres.token_ids,
            pos_plan: &pres.pos_plan,
            merged_vision: &merged_vision,
            deepstack: &deepstack,
        },
    )?;
    drop((merged_vision, deepstack, pres));
    if diagnostics_enabled() {
        eprintln!(
            "tpu image stage=conditioner rows={} open_ms={:.1} compile_ms={:.1} read_ms={:.1} h2d_ms={:.1} exec_ms={:.1} total_ms={:.1}",
            cond_rep.prompt_rows,
            cond_rep.open_ms,
            cond_rep.compile_ms,
            cond_rep.read_ms,
            cond_rep.h2d_ms,
            cond_rep.exec_ms,
            cond_rep.elapsed_ms,
        );
    }

    // 3. Denoise `[reference_rows | generated_rows]` while keeping reference rows bit-for-bit unchanged.
    let prefix = layout.reference_rows * patch_dim;
    ensure!(
        reference_rows.len() == prefix,
        "reference row count {} != {prefix}",
        reference_rows.len()
    );
    let mut init_rows = reference_rows.clone();
    init_rows.extend_from_slice(&noise[generated_at..mix_at]);
    drop(noise);
    let (sampled_rows, dit_rep) =
        image_sample_with_device(dev, model, &layout, &init_rows, &prompt_embeds)?;
    ensure!(
        sampled_rows.len() == init_rows.len() && sampled_rows[..prefix] == reference_rows[..],
        "TPU image sample moved a reference row"
    );
    drop((init_rows, reference_rows, prompt_embeds, layout));
    if diagnostics_enabled() {
        eprintln!(
            "tpu image stage=dit rows={} q_tile={} resident={} pinned={} disk={} load_open_ms={:.1} load_adaln_ms={:.1} load_compile_ms={:.1} load_blocks_ms={:.1} load_refiner_ms={:.1} refiner_pinned={} refiner_ms={:.1} blocks_ms={:.1} hbm_blocks_ms={:.1} streamed_blocks_ms={:.1} head_ms={:.1} total_ms={:.1}",
            dit_rep.total_rows,
            dit_rep.q_tile,
            dit_rep.live_plan.count(BlockPlacement::HbmResident),
            dit_rep.live_plan.count(BlockPlacement::PinnedHostStreamed),
            dit_rep.live_plan.count(BlockPlacement::DiskStreamed),
            dit_rep.load_open_ms,
            dit_rep.load_adaln_ms,
            dit_rep.load_compile_ms,
            dit_rep.load_blocks_ms,
            dit_rep.load_refiner_ms,
            dit_rep.refiner_pinned_host,
            dit_rep.refiner_ms,
            dit_rep.blocks_ms,
            dit_rep.hbm_blocks_ms,
            dit_rep.streamed_blocks_ms,
            dit_rep.head_ms,
            dit_rep.elapsed_ms,
        );
    }
    let values = unpatchify_latents(
        &sampled_rows[prefix..],
        (spec.in_channels, 1, latent_h, latent_w),
        spec.patch,
    );
    drop(sampled_rows);
    let (canvas, vae_rep) = image_decode_with_device(dev, model, [latent_h, latent_w], &values)?;
    if diagnostics_enabled() {
        eprintln!(
            "tpu image stage=vae tiles={} load_weights_ms={:.1} load_compile_ms={:.1} exec_ms={:.1} cpu_stitch_ms={:.1} total_ms={:.1}",
            vae_rep.tile_count,
            vae_rep.load_weights_ms,
            vae_rep.load_compile_ms,
            vae_rep.exec_ms,
            vae_rep.cpu_stitch_ms,
            vae_rep.elapsed_ms,
        );
    }
    let rgb = image_rgb8(
        &canvas,
        [canvas_h, canvas_w],
        [request.height, request.width],
    )?;
    Ok(ImageLatents {
        channels: spec.in_channels,
        height: latent_h,
        width: latent_w,
        values,
        canvas_height: canvas_h,
        canvas_width: canvas_w,
        rgb,
    })
}

fn conditioner_text_tensor_needed(name: &str, layers: usize) -> bool {
    if name == "model.language_model.embed_tokens.weight" {
        return true;
    }
    name.strip_prefix("model.language_model.layers.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|idx| idx.parse::<usize>().ok())
        .is_some_and(|idx| idx < layers)
}

fn lookup_bf16_embeddings(
    ckpt: &MappedCheckpoint,
    token_ids: &[u32],
    vocab: usize,
    hidden: usize,
) -> Result<Vec<bf16>> {
    let view = ckpt.tensor("model.language_model.embed_tokens.weight")?;
    ensure!(
        view.dtype() == Dtype::BF16 && view.shape() == [vocab, hidden],
        "embed_tokens dtype/shape mismatch: {:?} {:?}",
        view.dtype(),
        view.shape()
    );
    let bytes = view.data();
    let row_bytes = hidden * 2;
    let mut out = Vec::with_capacity(token_ids.len() * hidden);
    for &id in token_ids {
        let idx = id as usize;
        ensure!(idx < vocab, "token id {idx} >= vocab {vocab}");
        let start = idx * row_bytes;
        for &chunk in bytes[start..start + row_bytes].as_chunks::<2>().0 {
            let v = bf16::from_le_bytes(chunk);
            ensure!(v.is_finite(), "embed_tokens row {idx} has non-finite value");
            out.push(v);
        }
    }
    Ok(out)
}

fn qwen_layer_tensor_specs(spec: &ModelSpec, layer: usize) -> [(String, Vec<usize>); 11] {
    let d = spec.hidden as usize;
    let qw = spec.q_width as usize;
    let kvw = (spec.kv_heads * spec.head_dim) as usize;
    let hd = spec.head_dim as usize;
    let inter = spec.intermediate as usize;
    let p = format!("model.language_model.layers.{layer}");
    [
        (format!("{p}.input_layernorm.weight"), vec![d]),
        (format!("{p}.self_attn.q_proj.weight"), vec![qw, d]),
        (format!("{p}.self_attn.k_proj.weight"), vec![kvw, d]),
        (format!("{p}.self_attn.v_proj.weight"), vec![kvw, d]),
        (format!("{p}.self_attn.q_norm.weight"), vec![hd]),
        (format!("{p}.self_attn.k_norm.weight"), vec![hd]),
        (format!("{p}.self_attn.o_proj.weight"), vec![d, qw]),
        (format!("{p}.post_attention_layernorm.weight"), vec![d]),
        (format!("{p}.mlp.gate_proj.weight"), vec![inter, d]),
        (format!("{p}.mlp.up_proj.weight"), vec![inter, d]),
        (format!("{p}.mlp.down_proj.weight"), vec![d, inter]),
    ]
}

fn prefetch_qwen_layer_mmap(ckpt: &MappedCheckpoint, spec: &ModelSpec, layer: usize) {
    for (name, _) in qwen_layer_tensor_specs(spec, layer) {
        if let Ok(view) = ckpt.tensor(&name) {
            prefetch_mmap_slice(view.data());
        }
    }
}

fn stage_qwen_layer_from_mmap(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    spec: &ModelSpec,
    layer: usize,
    target_memory: Option<&MemoryKindInfo>,
    unaligned: &mut Vec<String>,
) -> Result<(Vec<TpuBuffer>, f64, f64)> {
    let specs = qwen_layer_tensor_specs(spec, layer);
    let t_read = Instant::now();
    // Declared before `done_events` so any `AlignedCopy` scratch drops after PJRT finishes reading it.
    let mut validated: Vec<(ValidatedBf16Bytes<'_>, Vec<i64>)> = Vec::with_capacity(specs.len());
    for (name, shape) in &specs {
        let view = ckpt.tensor(name)?;
        let bytes = validate_bf16_view_parallel(&view, name, shape)?;
        if bytes.is_aligned_copy() {
            unaligned.push(name.clone());
        }
        let dims: Vec<i64> = shape.iter().map(|&v| v as i64).collect();
        validated.push((bytes, dims));
    }
    let read_ms = t_read.elapsed().as_secs_f64() * 1e3;

    let t_h2d = Instant::now();
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let mut bufs = Vec::with_capacity(validated.len());
    let mut done_events: Vec<TpuEvent> = Vec::with_capacity(validated.len());
    for (bytes, dims) in &validated {
        // SAFETY: `done_events` is awaited (and drops before `validated` on error) so `bytes` outlives the transfer.
        let (buf, ev) =
            unsafe { dev.upload_bf16_bytes_async(bytes.as_bytes(), dims, sem, target_memory)? };
        bufs.push(buf);
        done_events.push(ev);
    }
    for ev in done_events {
        ev.wait()
            .with_context(|| format!("await Qwen3-VL layer {layer} host buffer release"))?;
    }
    drop(validated);
    let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
    Ok((bufs, read_ms, h2d_ms))
}

#[cfg(test)]
#[path = "minimax_h3_tests.rs"]
mod tests;
