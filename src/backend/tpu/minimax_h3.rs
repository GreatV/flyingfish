//! MiniMax-H3-Image end-to-end inference on TPU: Qwen3-VL conditioner, 50-block DiT, and 24-layer ViT VAE decoder.

#[cfg(test)]
use super::dit_block::compile_h3_dit_block_tiled_with_control;
use super::{
    TpuBuffer, TpuDevice, TpuEvent, TpuExecutable,
    dit_block::{
        DitBlockStack, StackStepStats, TpuAdalnCache, ValidatedBf16Bytes,
        compile_h3_dit_block_tiled, compute_all_adaln_tables, log_unaligned_scratch_once,
        plan_prefetch_schedule, prefetch_dit_block_mmap, prefetch_mmap_slice, read_bf16_ckpt,
        read_f32_ckpt, select_dit_attention_plan, stage_bf16_tensor_from_mmap,
        stage_dit_block_from_mmap, validate_bf16_view_parallel,
    },
    hlo::{
        DitNormOutSpec, DitRefinerBlockHloSpec, Qwen3VlLayerHloSpec, VaeBlockHloSpec,
        VaePostHloSpec, VaePreHloSpec, emit_bf16_add_2d, emit_bf16_rms_norm,
        emit_h3_dit_context_embedder, emit_h3_dit_norm_out, emit_h3_dit_pdd_proj_out,
        emit_h3_dit_proj_in_pack, emit_h3_dit_refiner_block, emit_h3_image_vae_block,
        emit_h3_image_vae_post, emit_h3_image_vae_pre, emit_qwen3_vl_text_layer,
    },
    pjrt::{HostSemantics, MemoryKindInfo},
    plan::{BlockPlacement, ModelFootprint, TpuPlacementPlan, TpuTopology},
    vae_encoder::{TpuImageVaeEncoder, image_encode_with_device},
    vision::run_vision_tower_with_device,
};
use crate::{
    backend::{diagnostics_enabled, setup::decoder_weight_is_raw_f32},
    checkpoint::MappedCheckpoint,
    minimax_h3::{
        AdalnPlan, ImageLatents, ImageLayout, ImageRequest, ImageRunOptions, ImageSchedule,
        ImageSpec, ImageVaeSpec, TEXT_ENCODER_LAYER, VAE_PIXEL_MEAN, VAE_PIXEL_STD, VaeTiles,
        image_canvas, image_latent_extent, image_layout, image_noise_draw, image_presentation,
        image_reference_vae_input, image_rgb8, image_row_plan, mix_and_patchify_reference_latent,
        mrope_table, rotary_rows, unpatchify_latents,
    },
    model_spec::{Architecture, ModelSpec},
    vision_input::PositionPlan,
};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::Dtype;
use serde::Serialize;
use std::{
    cell::Cell,
    collections::{BTreeMap, btree_map::Entry},
    fs,
    path::Path,
    time::Instant,
};

const DIT_ACTIVE_BLOCK_BYTES_HEADROOM: u64 = 64 * 1024 * 1024;
const COND_DIRECT_ATTN_MAX_ROWS: usize = 128;
const REFINER_DIRECT_ATTN_MAX_ROWS: usize = 128;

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

/// Optional overrides for discriminating gate controls and forced-tier verification.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct DitSampleOptions {
    pub transpose_rope_hw: bool,
    pub force_pdd_head: Option<usize>,
    pub wrong_step0_timestep_index: Option<usize>,
    pub skip_refiner_blocks: bool,
    pub force_q_tile: Option<usize>,
    pub mask_last_key_tile: bool,
    pub negate_euler_velocity: bool,
    pub unpin_reference_timestep: bool,
    pub mutate_reference_rows: bool,
    pub stop_after_step0: bool,
    pub host_available_cap_bytes: Option<u64>,
}

/// Optional overrides for discriminating VAE gate controls.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct VaeDecodeOptions {
    pub transpose_rope_hw: bool,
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

#[derive(Clone, Debug, Serialize)]
pub struct DitSampleReport {
    pub total_rows: usize,
    pub text_rows: usize,
    pub image_rows: usize,
    pub head_chunk: usize,
    pub q_tile: usize,
    pub steps_run: usize,
    pub live_topology: TpuTopology,
    pub live_plan: TpuPlacementPlan,
    pub per_step_stats: Vec<StackStepStats>,
    #[serde(skip_serializing)]
    pub step0_velocity: Vec<f32>,
    pub load_open_ms: f64,
    pub load_adaln_ms: f64,
    pub load_compile_ms: f64,
    pub load_blocks_ms: f64,
    pub load_refiner_ms: f64,
    pub refiner_pinned_host: bool,
    pub unaligned_scratch_tensors: Vec<String>,
    pub refiner_ms: f64,
    pub blocks_ms: f64,
    pub hbm_blocks_ms: f64,
    pub streamed_blocks_ms: f64,
    pub head_ms: f64,
    pub hbm_before_bytes: i64,
    pub hbm_after_drop_bytes: i64,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct VaeDecodeReport {
    pub latent_extent: [usize; 2],
    pub canvas_extent: [usize; 2],
    pub tile_count: usize,
    pub tile_batch: usize,
    pub load_weights_ms: f64,
    pub load_compile_ms: f64,
    pub exec_ms: f64,
    pub cpu_stitch_ms: f64,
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

/// Resident TPU DiT state loaded once for a `(model, layout)` pair and reused across sampling calls.
pub struct TpuImageDit {
    spec: ImageSpec,
    schedule: ImageSchedule,
    layout: ImageLayout,
    text_rows: usize,
    img_rows: usize,
    total_rows: usize,
    patch_dim: usize,
    head_chunk: usize,
    q_tile: usize,
    #[cfg(test)]
    adaln_pairs: usize,
    ckpt: MappedCheckpoint,
    norm_out_adaln_hbm: TpuBuffer,
    block_exec: TpuExecutable,
    proj_in_exec: TpuExecutable,
    norm_out_exec: TpuExecutable,
    pdd_proj_out_exec: TpuExecutable,
    proj_in_w: TpuBuffer,
    proj_in_b: TpuBuffer,
    norm_out_w: TpuBuffer,
    pdd_w: Vec<TpuBuffer>,
    pdd_b: Vec<TpuBuffer>,
    #[cfg(test)]
    step_row_pairs_host: Vec<Vec<i32>>,
    #[cfg(test)]
    step_row_timesteps_host: Vec<Vec<i32>>,
    step_row_pairs_hbm: Vec<TpuBuffer>,
    step_row_timesteps_hbm: Vec<TpuBuffer>,
    rotary_hbm: TpuBuffer,
    live_topology: TpuTopology,
    live_plan: TpuPlacementPlan,
    stack: DitBlockStack,
    refiner: TpuTextRefiner,
    unaligned_scratch_tensors: Vec<String>,
    load_open_ms: f64,
    load_adaln_ms: f64,
    load_compile_ms: f64,
    load_blocks_ms: f64,
    load_refiner_ms: f64,
}

impl TpuImageDit {
    /// Loads transformer weights, compiles DiT executables, and builds the placement stack once.
    pub fn load(dev: &TpuDevice, model: &Path, layout: &ImageLayout) -> Result<Self> {
        #[cfg(not(test))]
        {
            Self::load_inner(dev, model, layout)
        }
        #[cfg(test)]
        {
            Self::load_with_host_cap(dev, model, layout, None)
        }
    }

    #[cfg(test)]
    pub(crate) fn load_with_host_cap(
        dev: &TpuDevice,
        model: &Path,
        layout: &ImageLayout,
        host_available_cap_bytes: Option<u64>,
    ) -> Result<Self> {
        Self::load_inner(dev, model, layout, host_available_cap_bytes)
    }

    fn load_inner(
        dev: &TpuDevice,
        model: &Path,
        layout: &ImageLayout,
        #[cfg(test)] host_available_cap_bytes: Option<u64>,
    ) -> Result<Self> {
        let t_open = Instant::now();
        let spec = ImageSpec::read(model)?;
        let schedule = ImageSchedule::published()?;
        let patch_dim = spec.row_width();
        let text_rows = layout.text_indices.len();
        let img_rows = layout.image_indices.len();
        let total_rows = layout.rows();
        ensure!(
            layout.reference_rows < img_rows,
            "image layout reference_rows {} must be < img_rows {img_rows}",
            layout.reference_rows
        );
        ensure!(
            text_rows > 0 && img_rows > 0 && text_rows.checked_add(img_rows) == Some(total_rows),
            "invalid image layout counts: text={text_rows} img={img_rows} total={total_rows}"
        );
        ensure!(
            layout.position_ids.len() == total_rows,
            "image layout position_ids len {} != total_rows {total_rows}",
            layout.position_ids.len()
        );
        ensure!(
            layout
                .position_ids
                .iter()
                .all(|pos| pos.iter().all(|v| v.is_finite())),
            "image layout position_ids contains non-finite value"
        );
        ensure!(
            layout
                .text_indices
                .iter()
                .enumerate()
                .all(|(i, &idx)| idx as usize == i)
                && layout
                    .image_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &idx)| idx as usize == text_rows + i),
            "TPU image layout requires contiguous [text | image] row ordering"
        );

        let dir = model.join("transformer_diffusers");
        let ckpt = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?;
        let _manifest = ckpt.minimax_h3_image_manifest(&spec)?;

        let row_plan = image_row_plan(layout, &schedule)?;
        let adaln_plan = AdalnPlan::from_tags(&layout.token_tags, &row_plan)?;
        let load_open_ms = t_open.elapsed().as_secs_f64() * 1e3;

        // Schedule-keyed AdaLN tables for all 50 blocks + norm_out.
        let t_adaln = Instant::now();
        let mut unaligned = Vec::new();
        let mut adaln_cache = TpuAdalnCache::default();
        adaln_cache.ensure_all_for_plan(&adaln_plan, |p| {
            compute_all_adaln_tables(dev, &spec, &ckpt, p, &mut unaligned)
        })?;
        ensure!(
            adaln_cache.norm_out().iter().all(|v| v.is_finite())
                && adaln_cache
                    .layers()
                    .iter()
                    .all(|table| table.iter().all(|v| v.is_finite())),
            "image DiT AdaLN conditioning table contains non-finite value"
        );
        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        let norm_out_adaln_hbm = dev.upload_bf16(
            adaln_cache.norm_out(),
            &[adaln_plan.timesteps.len() as i64, 2, spec.hidden as i64],
            sem,
        )?;
        let load_adaln_ms = t_adaln.elapsed().as_secs_f64() * 1e3;

        // Compile DiT and refiner executables before sensing baseline HBM occupancy.
        let t_compile = Instant::now();
        let compile_topology = TpuTopology::detect(dev, None)?;
        let (head_chunk, q_tile) =
            select_dit_attention_plan(total_rows, spec.heads, compile_topology.usable_hbm_bytes())?;
        let adaln_pairs = adaln_plan.pairs.len();
        let block_exec =
            compile_h3_dit_block_tiled(dev, &spec, (total_rows, adaln_pairs, head_chunk), q_tile)?;
        let proj_in_exec = dev.compile_mlir(&emit_h3_dit_proj_in_pack(
            text_rows,
            img_rows,
            patch_dim,
            spec.hidden,
        )?)?;
        let norm_out_exec = dev.compile_mlir(&emit_h3_dit_norm_out(&DitNormOutSpec {
            rows: total_rows,
            text_rows,
            hidden: spec.hidden,
            timesteps: adaln_plan.timesteps.len(),
            final_norm_eps: spec.final_norm_eps,
        })?)?;
        let pdd_proj_out_exec =
            dev.compile_mlir(&emit_h3_dit_pdd_proj_out(img_rows, spec.hidden, patch_dim)?)?;
        let compiled_refiner = TpuTextRefiner::compile(dev, &spec, text_rows)?;
        let load_compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

        let t_blocks = Instant::now();

        let proj_in_w = dev.upload_f32(
            &read_f32_ckpt(&ckpt, "proj_in.weight", &[spec.hidden, patch_dim])?,
            &[spec.hidden as i64, patch_dim as i64],
            sem,
        )?;
        let proj_in_b = dev.upload_f32(
            &read_f32_ckpt(&ckpt, "proj_in.bias", &[spec.hidden])?,
            &[spec.hidden as i64],
            sem,
        )?;
        let norm_out_w = dev.upload_bf16(
            &read_bf16_ckpt(&ckpt, "norm_out.norm.weight", &[spec.hidden])?,
            &[spec.hidden as i64],
            sem,
        )?;
        let mut pdd_w = Vec::with_capacity(spec.pdd_heads);
        let mut pdd_b = Vec::with_capacity(spec.pdd_heads);
        for h in 0..spec.pdd_heads {
            pdd_w.push(dev.upload_f32(
                &read_f32_ckpt(
                    &ckpt,
                    &format!("pdd_proj_out.{h}.weight"),
                    &[patch_dim, spec.hidden],
                )?,
                &[patch_dim as i64, spec.hidden as i64],
                sem,
            )?);
            pdd_b.push(dev.upload_f32(
                &read_f32_ckpt(&ckpt, &format!("pdd_proj_out.{h}.bias"), &[patch_dim])?,
                &[patch_dim as i64],
                sem,
            )?);
        }

        #[cfg(test)]
        let mut step_row_pairs_host = Vec::with_capacity(spec.pdd_heads);
        #[cfg(test)]
        let mut step_row_timesteps_host = Vec::with_capacity(spec.pdd_heads);
        let mut step_row_pairs_hbm = Vec::with_capacity(spec.pdd_heads);
        let mut step_row_timesteps_hbm = Vec::with_capacity(spec.pdd_heads);
        for step in 0..spec.pdd_heads {
            let pairs_i32: Vec<i32> = adaln_plan.row_pairs[step]
                .iter()
                .map(|&v| i32::try_from(v).context("row_pair overflows i32"))
                .collect::<Result<Vec<_>>>()?;
            let ts_i32: Vec<i32> = adaln_plan.row_timesteps[step]
                .iter()
                .map(|&v| i32::try_from(v).context("row_timestep overflows i32"))
                .collect::<Result<Vec<_>>>()?;
            step_row_pairs_hbm.push(dev.upload_i32(&pairs_i32, &[total_rows as i64], sem)?);
            step_row_timesteps_hbm.push(dev.upload_i32(&ts_i32, &[total_rows as i64], sem)?);
            #[cfg(test)]
            {
                step_row_pairs_host.push(pairs_i32);
                step_row_timesteps_host.push(ts_i32);
            }
        }
        let rotary_dim = 6 * spec.rope_freq_dim;
        let rotary_data = rotary_rows(spec.rope_freq_dim, spec.rope_theta, &layout.position_ids);
        ensure!(
            rotary_data.iter().all(|v| v.is_finite()),
            "image DiT rotary table contains non-finite value"
        );
        let rotary_hbm =
            dev.upload_bf16(&rotary_data, &[total_rows as i64, rotary_dim as i64], sem)?;

        // Derive live placement plan from sensed HBM, compiled block+refiner peak memory, and host RAM.
        #[cfg(not(test))]
        let live_topology = TpuTopology::detect(dev, None)?;
        #[cfg(test)]
        let mut live_topology = TpuTopology::detect(dev, None)?;
        #[cfg(test)]
        if let Some(cap) = host_available_cap_bytes {
            live_topology.host_available_bytes = live_topology.host_available_bytes.min(cap);
        }
        let active_block_bytes = active_dit_block_bytes(&spec);
        let block_exec_peak =
            block_exec.compiled_peak_bytes(active_block_bytes, "image DiT block")?;
        let ref_exec_peak = if spec.refiner_layers > 0 {
            compiled_refiner
                .ref_exec
                .compiled_peak_bytes(active_block_bytes, "image DiT refiner block")?
        } else {
            0
        };
        let compiled_block_peak = block_exec_peak.max(ref_exec_peak);
        let live_plan = derive_image_dit_plan(
            &live_topology,
            &spec,
            (text_rows, total_rows, adaln_plan.pairs.len()),
            active_block_bytes,
            compiled_block_peak,
        )?;
        let stack = DitBlockStack::load(
            dev,
            &spec,
            &ckpt,
            &live_plan,
            (adaln_cache.layers(), adaln_plan.pairs.len()),
            &mut unaligned,
        )?;
        let load_blocks_ms = t_blocks.elapsed().as_secs_f64() * 1e3;

        let t_refiner = Instant::now();
        let refiner_bytes = ((spec.hidden * spec.text_dim + 2 * spec.hidden) * 2) as u64
            + (spec.refiner_layers as u64) * active_block_bytes;
        let refiner_pinned = dev.pinned_host_memory().filter(|_| {
            live_plan.host_staged_bytes.saturating_add(refiner_bytes) <= live_plan.usable_host_bytes
        });
        let refiner = compiled_refiner.stage(dev, &spec, &ckpt, refiner_pinned, &mut unaligned)?;
        let load_refiner_ms = t_refiner.elapsed().as_secs_f64() * 1e3;
        log_unaligned_scratch_once(&unaligned);

        Ok(Self {
            spec,
            schedule,
            layout: layout.clone(),
            text_rows,
            img_rows,
            total_rows,
            patch_dim,
            head_chunk,
            q_tile,
            #[cfg(test)]
            adaln_pairs,
            ckpt,
            norm_out_adaln_hbm,
            block_exec,
            proj_in_exec,
            norm_out_exec,
            pdd_proj_out_exec,
            proj_in_w,
            proj_in_b,
            norm_out_w,
            pdd_w,
            pdd_b,
            #[cfg(test)]
            step_row_pairs_host,
            #[cfg(test)]
            step_row_timesteps_host,
            step_row_pairs_hbm,
            step_row_timesteps_hbm,
            rotary_hbm,
            live_topology,
            live_plan,
            stack,
            refiner,
            unaligned_scratch_tensors: unaligned,
            load_open_ms,
            load_adaln_ms,
            load_compile_ms,
            load_blocks_ms,
            load_refiner_ms,
        })
    }

    /// Runs the 6-step denoising loop on resident weights. Placement is fixed at `load`.
    pub fn sample(
        &self,
        dev: &TpuDevice,
        rows: &[f32],
        text: &[bf16],
    ) -> Result<(Vec<f32>, DitSampleReport)> {
        #[cfg(not(test))]
        {
            self.sample_inner(dev, rows, text)
        }
        #[cfg(test)]
        {
            self.sample_with_controls(dev, rows, text, &DitSampleOptions::default())
        }
    }

    #[cfg(test)]
    pub(crate) fn sample_with_controls(
        &self,
        dev: &TpuDevice,
        rows: &[f32],
        text: &[bf16],
        opts: &DitSampleOptions,
    ) -> Result<(Vec<f32>, DitSampleReport)> {
        self.sample_inner(dev, rows, text, opts)
    }

    fn sample_inner(
        &self,
        dev: &TpuDevice,
        rows: &[f32],
        text: &[bf16],
        #[cfg(test)] opts: &DitSampleOptions,
    ) -> Result<(Vec<f32>, DitSampleReport)> {
        let t0 = Instant::now();
        let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
        ensure!(
            rows.len() == self.img_rows * self.patch_dim
                && text.len() == self.text_rows * self.spec.text_dim
                && rows.iter().all(|v| v.is_finite())
                && text.iter().all(|v| v.is_finite()),
            "image sample input extents or finiteness invalid"
        );
        #[cfg(test)]
        {
            if let Some(head) = opts.force_pdd_head {
                ensure!(
                    head < self.spec.pdd_heads,
                    "force_pdd_head {head} out of range"
                );
            }
            if let Some(ts_step) = opts.wrong_step0_timestep_index {
                ensure!(
                    ts_step < self.spec.pdd_heads,
                    "wrong_step0_timestep_index {ts_step} out of range"
                );
            }
        }

        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        #[cfg(not(test))]
        let active_q_tile = self.q_tile;
        #[cfg(test)]
        let active_q_tile = opts.force_q_tile.unwrap_or(self.q_tile);
        #[cfg(test)]
        let override_block_exec = if opts.force_q_tile.is_some() || opts.mask_last_key_tile {
            Some(compile_h3_dit_block_tiled_with_control(
                dev,
                &self.spec,
                (self.total_rows, self.adaln_pairs, self.head_chunk),
                active_q_tile,
                opts.mask_last_key_tile,
            )?)
        } else {
            None
        };
        #[cfg(not(test))]
        let active_block_exec = &self.block_exec;
        #[cfg(test)]
        let active_block_exec = override_block_exec.as_ref().unwrap_or(&self.block_exec);

        let t_refiner = Instant::now();
        let refined_text_hbm = self.refiner.run(
            dev,
            &self.ckpt,
            text,
            #[cfg(test)]
            opts.skip_refiner_blocks,
            self.live_plan.prefetch_depth >= 2,
        )?;
        #[cfg(test)]
        let transposed_rotary = if opts.transpose_rope_hw {
            let positions: Vec<[f64; 3]> = self
                .layout
                .position_ids
                .iter()
                .map(|&[t, h, w]| [t, w, h])
                .collect();
            let rotary_dim = 6 * self.spec.rope_freq_dim;
            let rotary_data =
                rotary_rows(self.spec.rope_freq_dim, self.spec.rope_theta, &positions);
            Some(dev.upload_bf16(
                &rotary_data,
                &[self.total_rows as i64, rotary_dim as i64],
                sem,
            )?)
        } else {
            None
        };
        #[cfg(not(test))]
        let rotary_hbm = &self.rotary_hbm;
        #[cfg(test)]
        let rotary_hbm = transposed_rotary.as_ref().unwrap_or(&self.rotary_hbm);
        let refiner_ms = t_refiner.elapsed().as_secs_f64() * 1e3;

        #[cfg(test)]
        let unpinned_indices = if opts.unpin_reference_timestep && self.layout.reference_rows > 0 {
            let ref_start = self.text_rows;
            let ref_end = self.text_rows + self.layout.reference_rows;
            let mut pairs_hbm = Vec::with_capacity(self.spec.pdd_heads);
            let mut ts_hbm = Vec::with_capacity(self.spec.pdd_heads);
            for step in 0..self.spec.pdd_heads {
                let mut pairs = self.step_row_pairs_host[step].clone();
                let mut ts = self.step_row_timesteps_host[step].clone();
                let tgt_pair = pairs[ref_end];
                let tgt_ts = ts[ref_end];
                pairs[ref_start..ref_end].fill(tgt_pair);
                ts[ref_start..ref_end].fill(tgt_ts);
                pairs_hbm.push(dev.upload_i32(&pairs, &[self.total_rows as i64], sem)?);
                ts_hbm.push(dev.upload_i32(&ts, &[self.total_rows as i64], sem)?);
            }
            Some((pairs_hbm, ts_hbm))
        } else {
            None
        };
        #[cfg(not(test))]
        let (step_row_pairs, step_row_timesteps) = (
            self.step_row_pairs_hbm.as_slice(),
            self.step_row_timesteps_hbm.as_slice(),
        );
        #[cfg(test)]
        let (step_row_pairs, step_row_timesteps) = (
            unpinned_indices
                .as_ref()
                .map_or(self.step_row_pairs_hbm.as_slice(), |(p, _)| p.as_slice()),
            unpinned_indices
                .as_ref()
                .map_or(self.step_row_timesteps_hbm.as_slice(), |(_, t)| {
                    t.as_slice()
                }),
        );

        let ref_elems = self.layout.reference_rows * self.patch_dim;
        let mut cur_latents = rows.to_vec();
        let mut step0_velocity = Vec::new();
        #[cfg(not(test))]
        let steps_to_run = self.spec.pdd_heads;
        #[cfg(test)]
        let steps_to_run = if opts.stop_after_step0 {
            1
        } else {
            self.spec.pdd_heads
        };
        let mut per_step_stats = Vec::with_capacity(steps_to_run);
        let packed_bytes = self.total_rows * self.spec.hidden * 2;
        let norm_img_bytes = self.img_rows * self.spec.hidden * 2;
        let vel_bytes = self.img_rows * self.patch_dim * 4;
        let mut blocks_ms = 0.0f64;
        let mut hbm_blocks_ms = 0.0f64;
        let mut streamed_blocks_ms = 0.0f64;
        let mut head_ms = 0.0f64;

        for step in 0..steps_to_run {
            let t_proj = Instant::now();
            let lat_buf = dev.upload_f32(
                &cur_latents,
                &[self.img_rows as i64, self.patch_dim as i64],
                sem,
            )?;
            let (mut packed_outs, proj_ev) = self.proj_in_exec.execute_async(
                &[
                    &refined_text_hbm,
                    &lat_buf,
                    &self.proj_in_w,
                    &self.proj_in_b,
                ],
                &[packed_bytes],
            )?;
            drop(lat_buf);
            let x = packed_outs
                .pop()
                .context("proj_in_pack returned zero outputs")?;
            head_ms += t_proj.elapsed().as_secs_f64() * 1e3;

            #[cfg(not(test))]
            let ts_slot = step;
            #[cfg(test)]
            let ts_slot = if step == 0 {
                opts.wrong_step0_timestep_index.unwrap_or(0)
            } else {
                step
            };
            let t_blk = Instant::now();
            let (x, stats) = self.stack.run_step(
                dev,
                active_block_exec,
                &self.ckpt,
                x,
                (&step_row_pairs[ts_slot], rotary_hbm, self.total_rows),
            )?;
            proj_ev
                .wait()
                .with_context(|| format!("proj_in_pack execute step {step}"))?;
            blocks_ms += t_blk.elapsed().as_secs_f64() * 1e3;
            hbm_blocks_ms += stats.hbm_blocks_ms;
            streamed_blocks_ms += stats.streamed_blocks_ms;
            per_step_stats.push(stats);

            let t_out = Instant::now();
            let (mut norm_outs, norm_ev) = self.norm_out_exec.execute_async(
                &[
                    &x,
                    &self.norm_out_w,
                    &self.norm_out_adaln_hbm,
                    &step_row_timesteps[ts_slot],
                ],
                &[norm_img_bytes],
            )?;
            drop(x);
            let norm_img = norm_outs.pop().context("norm_out returned zero outputs")?;
            #[cfg(not(test))]
            let head = step;
            #[cfg(test)]
            let head = opts.force_pdd_head.unwrap_or(step);
            let (mut vel_outs, vel_ev) = self.pdd_proj_out_exec.execute_async(
                &[&norm_img, &self.pdd_w[head], &self.pdd_b[head]],
                &[vel_bytes],
            )?;
            drop(norm_img);
            let vel_buf = vel_outs
                .pop()
                .context("pdd_proj_out returned zero outputs")?;
            norm_ev
                .wait()
                .with_context(|| format!("norm_out execute step {step}"))?;
            vel_ev
                .wait()
                .with_context(|| format!("pdd_proj_out execute step {step}"))?;
            let vel = vel_buf.download_f32()?;
            drop(vel_buf);
            ensure!(
                vel.len() == cur_latents.len() && vel.iter().all(|v| v.is_finite()),
                "non-finite or mismatched velocity at denoising step {step}"
            );

            let dt = self.schedule.sigmas[step] - self.schedule.sigmas[step + 1];
            #[cfg(not(test))]
            let (signed_dt, update_start) = (dt, ref_elems);
            #[cfg(test)]
            let (signed_dt, update_start) = (
                if opts.negate_euler_velocity { -dt } else { dt },
                if opts.mutate_reference_rows {
                    0
                } else {
                    ref_elems
                },
            );
            for (x_i, &v_i) in cur_latents[update_start..]
                .iter_mut()
                .zip(&vel[update_start..])
            {
                *x_i += signed_dt * v_i;
                ensure!(x_i.is_finite(), "non-finite latent after Euler step {step}");
            }
            if step == 0 {
                step0_velocity = vel;
            }
            head_ms += t_out.elapsed().as_secs_f64() * 1e3;
        }
        #[cfg(not(test))]
        ensure!(
            cur_latents[..ref_elems] == rows[..ref_elems],
            "TPU image sample moved a reference row"
        );
        #[cfg(test)]
        if !opts.mutate_reference_rows {
            ensure!(
                cur_latents[..ref_elems] == rows[..ref_elems],
                "TPU image sample moved a reference row"
            );
        }

        #[cfg(test)]
        drop((override_block_exec, transposed_rotary, unpinned_indices));
        drop(refined_text_hbm);
        let hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
        Ok((
            cur_latents,
            DitSampleReport {
                total_rows: self.total_rows,
                text_rows: self.text_rows,
                image_rows: self.img_rows,
                head_chunk: self.head_chunk,
                q_tile: active_q_tile,
                steps_run: steps_to_run,
                live_topology: self.live_topology.clone(),
                live_plan: self.live_plan.clone(),
                per_step_stats,
                step0_velocity,
                load_open_ms: self.load_open_ms,
                load_adaln_ms: self.load_adaln_ms,
                load_compile_ms: self.load_compile_ms,
                load_blocks_ms: self.load_blocks_ms,
                load_refiner_ms: self.load_refiner_ms,
                refiner_pinned_host: self.refiner.is_pinned_host(),
                unaligned_scratch_tensors: self.unaligned_scratch_tensors.clone(),
                refiner_ms,
                blocks_ms,
                hbm_blocks_ms,
                streamed_blocks_ms,
                head_ms,
                hbm_before_bytes,
                hbm_after_drop_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            },
        ))
    }
}

/// Six published image evaluations. `rows` is `[image rows, 96]`, matching CUDA `image_sample`.
pub fn image_sample(
    model: &Path,
    layout: &ImageLayout,
    (device, _runtime): (usize, &Path),
    rows: &[f32],
    text: &[bf16],
    low_precision_attention: bool,
) -> Result<Vec<f32>> {
    ensure!(
        !low_precision_attention,
        "low-precision attention is CUDA-only"
    );
    let dev = TpuDevice::open_default(device)?;
    let (sampled, _) = image_sample_with_device(&dev, model, layout, rows, text)?;
    Ok(sampled)
}

/// Six published image evaluations on an open [`TpuDevice`] with telemetry.
pub fn image_sample_with_device(
    dev: &TpuDevice,
    model: &Path,
    layout: &ImageLayout,
    rows: &[f32],
    text: &[bf16],
) -> Result<(Vec<f32>, DitSampleReport)> {
    let t0 = Instant::now();
    let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
    let dit = TpuImageDit::load(dev, model, layout)?;
    let (cur_latents, mut report) = dit.sample(dev, rows, text)?;
    drop(dit);
    report.hbm_before_bytes = hbm_before_bytes;
    report.hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
    report.elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((cur_latents, report))
}

#[cfg(test)]
pub(crate) fn image_sample_with_device_controls(
    dev: &TpuDevice,
    model: &Path,
    layout: &ImageLayout,
    rows: &[f32],
    text: &[bf16],
    opts: &DitSampleOptions,
) -> Result<(Vec<f32>, DitSampleReport)> {
    let t0 = Instant::now();
    let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
    let dit = TpuImageDit::load_with_host_cap(dev, model, layout, opts.host_available_cap_bytes)?;
    let (cur_latents, mut report) = dit.sample_with_controls(dev, rows, text, opts)?;
    drop(dit);
    report.hbm_before_bytes = hbm_before_bytes;
    report.hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
    report.elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((cur_latents, report))
}

/// Evaluates F32 `pdd_proj_out.{head_index}` (`precision = [HIGHEST, HIGHEST]`) on TPU
/// from a BF16 `norm_out` image-row tensor `[img_rows, hidden]` via the production executable.
#[cfg(test)]
pub(crate) fn run_pdd_proj_out_with_device(
    dev: &TpuDevice,
    model: &Path,
    norm_out_bf16: &[bf16],
    head_index: usize,
) -> Result<Vec<f32>> {
    let spec = ImageSpec::read(model)?;
    ensure!(
        head_index < spec.pdd_heads,
        "pdd_proj_out head index out of range: head={head_index}"
    );
    ensure!(
        !norm_out_bf16.is_empty() && norm_out_bf16.len().is_multiple_of(spec.hidden),
        "norm_out_bf16 len {} not positive multiple of hidden {}",
        norm_out_bf16.len(),
        spec.hidden
    );
    let img_rows = norm_out_bf16.len() / spec.hidden;
    let patch_dim = spec.row_width();

    let dir = model.join("transformer_diffusers");
    let ckpt = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?;
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let exec = dev.compile_mlir(&emit_h3_dit_pdd_proj_out(img_rows, spec.hidden, patch_dim)?)?;
    let x_buf = dev.upload_bf16(norm_out_bf16, &[img_rows as i64, spec.hidden as i64], sem)?;
    let w_out = dev.upload_f32(
        &read_f32_ckpt(
            &ckpt,
            &format!("pdd_proj_out.{head_index}.weight"),
            &[patch_dim, spec.hidden],
        )?,
        &[patch_dim as i64, spec.hidden as i64],
        sem,
    )?;
    let b_out = dev.upload_f32(
        &read_f32_ckpt(
            &ckpt,
            &format!("pdd_proj_out.{head_index}.bias"),
            &[patch_dim],
        )?,
        &[patch_dim as i64],
        sem,
    )?;
    let mut outs = exec.execute(&[&x_buf, &w_out, &b_out], &[img_rows * patch_dim * 4])?;
    let vel_buf = outs.pop().context("pdd_proj_out returned zero outputs")?;
    let vel = vel_buf.download_f32()?;
    drop((vel_buf, outs, x_buf, w_out, b_out, exec, ckpt));
    ensure!(
        vel.len() == img_rows * patch_dim && vel.iter().all(|v| v.is_finite()),
        "pdd_proj_out probe produced non-finite or mismatched output"
    );
    Ok(vel)
}

/// Resident TPU Image VAE decoder loaded once for a `(model, extent)` pair and reused across decodes.
pub struct TpuImageVae {
    vae_spec: ImageVaeSpec,
    latent_extent: [usize; 2],
    canvas_extent: [usize; 2],
    tiles: VaeTiles,
    tile_lh: usize,
    tile_lw: usize,
    patches: usize,
    tokens: usize,
    tile_count: usize,
    tile_batch: usize,
    patch_w: usize,
    origins: Vec<(usize, usize)>,
    weights: VaeDecoderHbmWeights,
    rotary_hbm: TpuBuffer,
    pre_exec: TpuExecutable,
    block_exec: TpuExecutable,
    post_exec: TpuExecutable,
    load_weights_ms: f64,
    load_compile_ms: f64,
}

impl TpuImageVae {
    /// Loads Image VAE decoder weights to HBM and compiles the tile executables once.
    pub fn load(dev: &TpuDevice, model: &Path, extent: [usize; 2]) -> Result<Self> {
        let t_weights = Instant::now();
        let vae_dir = model.join("vae_diffusers");
        let config_path = vae_dir.join("config.json");
        let vae_spec = ImageVaeSpec::parse(&serde_json::from_slice(
            &fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
        )?)?;
        ensure!(
            vae_spec.out_channels == VAE_PIXEL_STD.len()
                && vae_spec.out_channels == VAE_PIXEL_MEAN.len(),
            "image VAE out_channels {} != pixel stats len {}",
            vae_spec.out_channels,
            VAE_PIXEL_STD.len()
        );
        let single = vae_spec.single_frame();
        let [latent_h, latent_w] = extent;
        ensure!(
            latent_h > 0 && latent_w > 0,
            "image VAE latent extent must be positive: {extent:?}"
        );
        let canvas_h = latent_h
            .checked_mul(vae_spec.spatial_ratio)
            .context("image VAE canvas height overflow")?;
        let canvas_w = latent_w
            .checked_mul(vae_spec.spatial_ratio)
            .context("image VAE canvas width overflow")?;
        let tiles = VaeTiles::released(&single, canvas_h, canvas_w)?;
        let tile_lh = tiles.height / vae_spec.spatial_ratio;
        let tile_lw = tiles.width / vae_spec.spatial_ratio;
        let patches = tile_lh
            .checked_mul(tile_lw)
            .context("image VAE tile patch count overflow")?;
        let tokens = patches
            .checked_add(vae_spec.registers)
            .and_then(|n| n.checked_add(1))
            .context("image VAE token count overflow")?;
        let tile_count = tiles.count();
        let patch_w = single.patch_width();
        let topology = TpuTopology::detect(dev, None)?;
        let usable_hbm = topology.usable_hbm_bytes();
        let tile_batch = select_image_vae_tile_batch(
            &vae_spec, tile_count, tokens, patches, patch_w, usable_hbm,
        )?;

        let ckpt = MappedCheckpoint::open_component(&vae_dir, "diffusion_pytorch_model")?;
        let _manifest = ckpt.minimax_h3_image_vae_manifest(&vae_spec)?;
        let weights = VaeDecoderHbmWeights::load(dev, &ckpt, &vae_spec, patch_w)?;
        let rotary = vae_2d_rotary_table(&vae_spec, tile_lh, tile_lw)?;
        let rotary_hbm = dev.upload_bf16(
            &rotary,
            &[tokens as i64, vae_spec.rope_dims as i64],
            HostSemantics::ImmutableUntilTransferCompletes,
        )?;
        let load_weights_ms = t_weights.elapsed().as_secs_f64() * 1e3;

        let t_compile = Instant::now();
        let pre_exec = dev.compile_mlir(&emit_h3_image_vae_pre(&VaePreHloSpec {
            batch: tile_batch,
            patches,
            latent_channels: vae_spec.latent_channels,
            dim: vae_spec.dim,
            registers: vae_spec.registers,
        })?)?;
        let block_exec = dev.compile_mlir(&emit_h3_image_vae_block(&VaeBlockHloSpec {
            batch: tile_batch,
            tokens,
            dim: vae_spec.dim,
            heads: vae_spec.heads,
            head_dim: vae_spec.head_dim,
            ffn: vae_spec.ffn,
            rotary_dim: vae_spec.rope_dims,
            norm_eps: vae_spec.norm_eps,
        })?)?;
        let post_exec = dev.compile_mlir(&emit_h3_image_vae_post(&VaePostHloSpec {
            batch: tile_batch,
            tokens,
            num_patches: patches,
            dim: vae_spec.dim,
            patch_width: patch_w,
            norm_eps: vae_spec.norm_eps,
        })?)?;
        let load_compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

        let block_bytes = image_vae_block_runtime_bytes(&vae_spec);
        let pre_peak = pre_exec.compiled_peak_bytes(0, "image VAE pre")?;
        let block_peak = block_exec.compiled_peak_bytes(block_bytes, "image VAE block")?;
        let post_peak = post_exec.compiled_peak_bytes(0, "image VAE post")?;
        let max_exec_ws = pre_peak
            .max(block_peak.saturating_sub(block_bytes))
            .max(post_peak);
        let total_weights = image_vae_total_weight_bytes(&vae_spec, tokens, patch_w);
        let live_act =
            image_vae_live_act_hbm_bytes(&vae_spec, tile_batch, tokens, patches, patch_w);
        ensure!(
            total_weights
                .saturating_add(max_exec_ws)
                .saturating_add(live_act)
                <= usable_hbm,
            "image VAE weights ({total_weights} B) + compiled workspace ({max_exec_ws} B) + live activations ({live_act} B) exceed usable HBM ({usable_hbm} B) for tile_batch={tile_batch}"
        );

        let mut origins = Vec::with_capacity(tile_count);
        for &ry in &tiles.rows.0 {
            for &cx in &tiles.cols.0 {
                origins.push((ry / vae_spec.spatial_ratio, cx / vae_spec.spatial_ratio));
            }
        }

        Ok(Self {
            vae_spec,
            latent_extent: extent,
            canvas_extent: [canvas_h, canvas_w],
            tiles,
            tile_lh,
            tile_lw,
            patches,
            tokens,
            tile_count,
            tile_batch,
            patch_w,
            origins,
            weights,
            rotary_hbm,
            pre_exec,
            block_exec,
            post_exec,
            load_weights_ms,
            load_compile_ms,
        })
    }

    /// Decodes normalized F32 NCHW latents `[24, latent_h, latent_w]` to F32 RGB HWC `[H, W, 3]`.
    pub fn decode(
        &self,
        dev: &TpuDevice,
        normalized: &[f32],
    ) -> Result<(Vec<f32>, VaeDecodeReport)> {
        #[cfg(not(test))]
        {
            self.decode_inner(dev, normalized)
        }
        #[cfg(test)]
        {
            self.decode_with_controls(dev, normalized, &VaeDecodeOptions::default())
        }
    }

    #[cfg(test)]
    pub(crate) fn decode_with_controls(
        &self,
        dev: &TpuDevice,
        normalized: &[f32],
        opts: &VaeDecodeOptions,
    ) -> Result<(Vec<f32>, VaeDecodeReport)> {
        self.decode_inner(dev, normalized, opts)
    }

    fn decode_inner(
        &self,
        dev: &TpuDevice,
        normalized: &[f32],
        #[cfg(test)] opts: &VaeDecodeOptions,
    ) -> Result<(Vec<f32>, VaeDecodeReport)> {
        let t0 = Instant::now();
        let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
        ensure!(
            normalized.iter().all(|v| v.is_finite()),
            "image VAE input is non-finite"
        );
        let [latent_h, latent_w] = self.latent_extent;
        let [canvas_h, canvas_w] = self.canvas_extent;
        let c_lat = self.vae_spec.latent_channels;
        let elems = c_lat
            .checked_mul(latent_h)
            .and_then(|n| n.checked_mul(latent_w))
            .context("VAE latent extent overflow")?;
        ensure!(
            normalized.len() == elems,
            "image VAE latent extent mismatch: len={} expected={elems}",
            normalized.len()
        );

        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        #[cfg(test)]
        let t_rot = Instant::now();
        #[cfg(test)]
        let transposed_rotary = if opts.transpose_rope_hw {
            let rotary = vae_2d_rotary_table_with_transpose(
                &self.vae_spec,
                self.tile_lh,
                self.tile_lw,
                true,
            )?;
            Some(dev.upload_bf16(
                &rotary,
                &[self.tokens as i64, self.vae_spec.rope_dims as i64],
                sem,
            )?)
        } else {
            None
        };
        #[cfg(not(test))]
        let rotary_hbm = &self.rotary_hbm;
        #[cfg(test)]
        let rotary_hbm = transposed_rotary.as_ref().unwrap_or(&self.rotary_hbm);
        #[cfg(not(test))]
        let mut exec_ms = 0.0f64;
        #[cfg(test)]
        let mut exec_ms = t_rot.elapsed().as_secs_f64() * 1e3;
        let mut cpu_stitch_ms = 0.0f64;

        let stream_bytes = self
            .tile_batch
            .checked_mul(self.tokens)
            .and_then(|v| v.checked_mul(self.vae_spec.dim))
            .and_then(|v| v.checked_mul(4))
            .context("image VAE stream buffer bytes overflow")?;
        let post_bytes = self
            .tile_batch
            .checked_mul(self.patches)
            .and_then(|v| v.checked_mul(self.patch_w))
            .and_then(|v| v.checked_mul(2))
            .context("image VAE post buffer bytes overflow")?;
        let tile_pixels = self
            .vae_spec
            .out_channels
            .checked_mul(self.tiles.height)
            .and_then(|v| v.checked_mul(self.tiles.width))
            .context("image VAE tile pixel count overflow")?;
        let raw_tile_elems = self
            .tile_count
            .checked_mul(tile_pixels)
            .context("image VAE raw tile buffer overflow")?;
        let z_batch_elems = self
            .tile_batch
            .checked_mul(self.patches)
            .and_then(|v| v.checked_mul(c_lat))
            .context("image VAE latent batch buffer overflow")?;
        let mut raw_tiles = vec![bf16::ZERO; raw_tile_elems];
        let mut z_batch = vec![bf16::ZERO; z_batch_elems];

        for chunk_start in (0..self.tile_count).step_by(self.tile_batch) {
            let t_e = Instant::now();
            let active = (self.tile_count - chunk_start).min(self.tile_batch);
            for b in 0..active {
                let (ly0, lx0) = self.origins[chunk_start + b];
                let base = b * self.patches * c_lat;
                for py in 0..self.tile_lh {
                    for px in 0..self.tile_lw {
                        let tok_off = base + (py * self.tile_lw + px) * c_lat;
                        for c in 0..c_lat {
                            let raw = normalized[(c * latent_h + ly0 + py) * latent_w + (lx0 + px)];
                            let denorm =
                                raw * self.vae_spec.latents_std[c] + self.vae_spec.latents_mean[c];
                            let val = bf16::from_f32(denorm);
                            ensure!(val.is_finite(), "VAE denormalized latent is non-finite");
                            z_batch[tok_off + c] = val;
                        }
                    }
                }
            }
            if active < self.tile_batch {
                z_batch[active * self.patches * c_lat..].fill(bf16::ZERO);
            }
            let z_buf = dev.upload_bf16(
                &z_batch,
                &[self.tile_batch as i64, self.patches as i64, c_lat as i64],
                sem,
            )?;
            let (mut pre_outs, pre_ev) = self.pre_exec.execute_async(
                &[
                    &z_buf,
                    &self.weights.post_quant_w,
                    &self.weights.post_quant_b,
                    &self.weights.proj_in_w,
                    &self.weights.proj_in_b,
                    &self.weights.register_tokens,
                ],
                &[stream_bytes],
            )?;
            let mut pending = Some(super::video_vae::PendingExec::new(
                pre_ev,
                z_buf,
                "image VAE pre",
                None,
            ));
            let mut x = pre_outs.pop().context("vae_pre returned zero outputs")?;

            for (layer_idx, layer) in self.weights.blocks.iter().enumerate() {
                let (mut blk_outs, blk_ev) = self.block_exec.execute_async(
                    &[
                        &x,
                        rotary_hbm,
                        &layer.norm1,
                        &layer.wq,
                        &layer.bq,
                        &layer.wk,
                        &layer.bk,
                        &layer.wv,
                        &layer.bv,
                        &layer.wout,
                        &layer.bout,
                        &layer.scale1,
                        &layer.norm2,
                        &layer.wff0,
                        &layer.bff0,
                        &layer.wff2,
                        &layer.bff2,
                        &layer.scale2,
                    ],
                    &[stream_bytes],
                )?;
                if let Some(prev) = pending.take() {
                    prev.wait()?;
                }
                let next_x = blk_outs.pop().context("vae_block returned zero outputs")?;
                pending = Some(super::video_vae::PendingExec::new(
                    blk_ev,
                    x,
                    "image VAE",
                    Some(layer_idx),
                ));
                x = next_x;
            }

            let (mut post_outs, post_ev) = self.post_exec.execute_async(
                &[
                    &x,
                    &self.weights.norm_out_w,
                    &self.weights.norm_out_b,
                    &self.weights.proj_out_w,
                    &self.weights.proj_out_b,
                ],
                &[post_bytes],
            )?;
            let post_pending =
                super::video_vae::PendingExec::new(post_ev, x, "image VAE post", None);
            if let Some(prev) = pending.take() {
                prev.wait()?;
            }
            post_pending.wait()?;
            let out_buf = post_outs.pop().context("vae_post returned zero outputs")?;
            let out_bf16 = out_buf.download_bf16()?;
            drop(out_buf);
            ensure!(
                out_bf16.iter().all(|v| v.is_finite()),
                "image VAE decoder produced non-finite value"
            );
            exec_ms += t_e.elapsed().as_secs_f64() * 1e3;

            let t_unpatch = Instant::now();
            for b in 0..active {
                let src = &out_bf16
                    [b * self.patches * self.patch_w..(b + 1) * self.patches * self.patch_w];
                let dst = &mut raw_tiles
                    [(chunk_start + b) * tile_pixels..(chunk_start + b + 1) * tile_pixels];
                unpatchify_vae_tile_bf16(
                    src,
                    dst,
                    (
                        self.tile_lh,
                        self.tile_lw,
                        self.vae_spec.out_channels,
                        self.vae_spec.spatial_ratio,
                    ),
                );
            }
            cpu_stitch_ms += t_unpatch.elapsed().as_secs_f64() * 1e3;
        }

        #[cfg(test)]
        drop(transposed_rotary);
        let hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;

        let t_stitch = Instant::now();
        let stitched = stitch_tiles_bf16(
            &raw_tiles,
            &self.tiles,
            self.vae_spec.out_channels,
            [canvas_h, canvas_w],
        )?;
        let pixels = canvas_h
            .checked_mul(canvas_w)
            .context("image VAE canvas pixel count overflow")?;
        let c_out = self.vae_spec.out_channels;
        ensure!(
            c_out == VAE_PIXEL_STD.len() && c_out == VAE_PIXEL_MEAN.len(),
            "image VAE out_channels {c_out} != pixel stats len {}",
            VAE_PIXEL_STD.len()
        );
        let (p0, rest) = stitched.split_at(pixels);
        let (p1, p2) = rest.split_at(pixels);
        let (s0, s1, s2) = (
            VAE_PIXEL_STD[0] as f32,
            VAE_PIXEL_STD[1] as f32,
            VAE_PIXEL_STD[2] as f32,
        );
        let (m0, m1, m2) = (
            VAE_PIXEL_MEAN[0] as f32,
            VAE_PIXEL_MEAN[1] as f32,
            VAE_PIXEL_MEAN[2] as f32,
        );
        let mut hwc = vec![0.0f32; pixels * c_out];
        for (((dst, &r), &g), &b) in hwc
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(p0)
            .zip(p1)
            .zip(p2)
        {
            let v0 = r.to_f32() * s0 + m0;
            let v1 = g.to_f32() * s1 + m1;
            let v2 = b.to_f32() * s2 + m2;
            ensure!(
                v0.is_finite() && v1.is_finite() && v2.is_finite(),
                "image VAE denormalized pixel is non-finite"
            );
            dst[0] = v0;
            dst[1] = v1;
            dst[2] = v2;
        }
        cpu_stitch_ms += t_stitch.elapsed().as_secs_f64() * 1e3;
        Ok((
            hwc,
            VaeDecodeReport {
                latent_extent: self.latent_extent,
                canvas_extent: self.canvas_extent,
                tile_count: self.tile_count,
                tile_batch: self.tile_batch,
                load_weights_ms: self.load_weights_ms,
                load_compile_ms: self.load_compile_ms,
                exec_ms,
                cpu_stitch_ms,
                hbm_before_bytes,
                hbm_after_drop_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            },
        ))
    }
}

/// Decodes normalized F32 NCHW image latents `[24, latent_h, latent_w]` to F32 RGB HWC `[H, W, 3]`,
/// matching CUDA `image_decode`.
pub fn image_decode(
    model: &Path,
    (ordinal, _runtime): (usize, &Path),
    extent: [usize; 2],
    normalized: &[f32],
) -> Result<Vec<f32>> {
    let dev = TpuDevice::open_default(ordinal)?;
    let (canvas, _) = image_decode_with_device(&dev, model, extent, normalized)?;
    Ok(canvas)
}

/// Decodes normalized F32 NCHW image latents on an open [`TpuDevice`] with telemetry.
pub fn image_decode_with_device(
    dev: &TpuDevice,
    model: &Path,
    extent: [usize; 2],
    normalized: &[f32],
) -> Result<(Vec<f32>, VaeDecodeReport)> {
    let t0 = Instant::now();
    let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
    let vae = TpuImageVae::load(dev, model, extent)?;
    let (hwc, mut report) = vae.decode(dev, normalized)?;
    drop(vae);
    report.hbm_before_bytes = hbm_before_bytes;
    report.hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
    report.elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((hwc, report))
}

/// F32 RGB HWC in `[0,255]` and caller posterior noise to normalized F32 NCHW latents and their spatial extent.
pub fn image_encode(
    model: &Path,
    (device, _runtime): (usize, &Path),
    extent: [usize; 2],
    rgb: &[f32],
    epsilon: &[f32],
) -> Result<(Vec<f32>, [usize; 2])> {
    let dev = TpuDevice::open_default(device)?;
    let (latents, shape, _) = image_encode_with_device(&dev, model, extent, rgb, epsilon)?;
    Ok((latents, shape))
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

fn refiner_head_chunk(text_rows: usize, heads: usize) -> usize {
    if heads == 0 || text_rows <= REFINER_DIRECT_ATTN_MAX_ROWS {
        return heads;
    }
    let max_chunk = if text_rows <= 512 { 8 } else { 2 };
    (1..=heads.min(max_chunk))
        .rev()
        .find(|&hc| heads.is_multiple_of(hc))
        .unwrap_or(1)
}

struct CompiledTextRefiner {
    text_rows: usize,
    ctx_exec: TpuExecutable,
    ref_exec: TpuExecutable,
    norm_exec: TpuExecutable,
}

impl CompiledTextRefiner {
    fn stage(
        self,
        dev: &TpuDevice,
        spec: &ImageSpec,
        ckpt: &MappedCheckpoint,
        pinned_target: Option<&MemoryKindInfo>,
        unaligned: &mut Vec<String>,
    ) -> Result<TpuTextRefiner> {
        let weights = if let Some(pinned) = pinned_target {
            if let Ok(view) = ckpt.tensor("context_embedder.weight") {
                prefetch_mmap_slice(view.data());
            }
            for layer in 0..spec.refiner_layers {
                prefetch_dit_block_mmap(
                    ckpt,
                    spec,
                    &format!("token_refiner.refiner_blocks.{layer}"),
                );
            }
            let ctx_w = stage_bf16_tensor_from_mmap(
                dev,
                ckpt,
                "context_embedder.weight",
                &[spec.hidden, spec.text_dim],
                Some(pinned),
                unaligned,
            )?;
            let ctx_b = stage_bf16_tensor_from_mmap(
                dev,
                ckpt,
                "context_embedder.bias",
                &[spec.hidden],
                Some(pinned),
                unaligned,
            )?;
            let mut blocks = Vec::with_capacity(spec.refiner_layers);
            for layer in 0..spec.refiner_layers {
                blocks.push(stage_dit_block_from_mmap(
                    dev,
                    ckpt,
                    spec,
                    &format!("token_refiner.refiner_blocks.{layer}"),
                    Some(pinned),
                    unaligned,
                )?);
            }
            let final_norm_w = stage_bf16_tensor_from_mmap(
                dev,
                ckpt,
                "token_refiner.final_norm.weight",
                &[spec.hidden],
                Some(pinned),
                unaligned,
            )?;
            ctx_w
                .await_ready()
                .context("await pinned context_embedder.weight")?;
            ctx_b
                .await_ready()
                .context("await pinned context_embedder.bias")?;
            for (layer, block) in blocks.iter().enumerate() {
                for buf in block {
                    buf.await_ready()
                        .with_context(|| format!("await pinned refiner block {layer}"))?;
                }
            }
            final_norm_w
                .await_ready()
                .context("await pinned token_refiner.final_norm.weight")?;
            PlacedRefinerWeights::PinnedHost {
                ctx_w,
                ctx_b,
                blocks,
                final_norm_w,
            }
        } else {
            PlacedRefinerWeights::DiskStreamed
        };

        Ok(TpuTextRefiner {
            spec: spec.clone(),
            text_rows: self.text_rows,
            ctx_exec: self.ctx_exec,
            ref_exec: self.ref_exec,
            norm_exec: self.norm_exec,
            weights,
            logged_runtime_unaligned: Cell::new(false),
        })
    }
}

enum PlacedRefinerWeights {
    PinnedHost {
        ctx_w: TpuBuffer,
        ctx_b: TpuBuffer,
        blocks: Vec<[TpuBuffer; 10]>,
        final_norm_w: TpuBuffer,
    },
    DiskStreamed,
}

/// Reusable text refiner compiled once at `TpuImageDit::load` and staged in `pinned_host` when host budget allows.
struct TpuTextRefiner {
    spec: ImageSpec,
    text_rows: usize,
    ctx_exec: TpuExecutable,
    ref_exec: TpuExecutable,
    norm_exec: TpuExecutable,
    weights: PlacedRefinerWeights,
    logged_runtime_unaligned: Cell<bool>,
}

impl TpuTextRefiner {
    fn compile(dev: &TpuDevice, spec: &ImageSpec, text_rows: usize) -> Result<CompiledTextRefiner> {
        let ctx_exec = dev.compile_mlir(&emit_h3_dit_context_embedder(
            text_rows,
            spec.text_dim,
            spec.hidden,
        )?)?;
        let ref_exec = dev.compile_mlir(&emit_h3_dit_refiner_block(&DitRefinerBlockHloSpec {
            rows: text_rows,
            hidden: spec.hidden,
            heads: spec.heads,
            head_dim: spec.head_dim,
            ffn: spec.ffn,
            head_chunk: refiner_head_chunk(text_rows, spec.heads),
            lora_rank: 0,
            norm_eps: spec.norm_eps,
            qk_norm_eps: spec.qk_norm_eps,
        })?)?;
        let norm_exec = dev.compile_mlir(&emit_bf16_rms_norm(
            text_rows,
            spec.hidden,
            spec.final_norm_eps,
        )?)?;
        Ok(CompiledTextRefiner {
            text_rows,
            ctx_exec,
            ref_exec,
            norm_exec,
        })
    }

    fn is_pinned_host(&self) -> bool {
        matches!(self.weights, PlacedRefinerWeights::PinnedHost { .. })
    }

    fn stage_block_to_hbm_async(
        &self,
        dev: &TpuDevice,
        ckpt: &MappedCheckpoint,
        layer: usize,
        unaligned: &mut Vec<String>,
    ) -> Result<[TpuBuffer; 10]> {
        match &self.weights {
            PlacedRefinerWeights::PinnedHost { blocks, .. } => {
                let mut out = Vec::with_capacity(10);
                for buf in &blocks[layer] {
                    out.push(dev.copy_buffer_to_default_hbm_async(buf)?);
                }
                out.try_into()
                    .map_err(|_| anyhow::anyhow!("refiner block buffer count != 10"))
            }
            PlacedRefinerWeights::DiskStreamed => {
                if layer + 1 < self.spec.refiner_layers {
                    prefetch_dit_block_mmap(
                        ckpt,
                        &self.spec,
                        &format!("token_refiner.refiner_blocks.{}", layer + 1),
                    );
                }
                stage_dit_block_from_mmap(
                    dev,
                    ckpt,
                    &self.spec,
                    &format!("token_refiner.refiner_blocks.{layer}"),
                    None,
                    unaligned,
                )
            }
        }
    }

    fn stage_final_norm_async(
        &self,
        dev: &TpuDevice,
        ckpt: &MappedCheckpoint,
        unaligned: &mut Vec<String>,
    ) -> Result<TpuBuffer> {
        match &self.weights {
            PlacedRefinerWeights::PinnedHost { final_norm_w, .. } => {
                dev.copy_buffer_to_default_hbm_async(final_norm_w)
            }
            PlacedRefinerWeights::DiskStreamed => stage_bf16_tensor_from_mmap(
                dev,
                ckpt,
                "token_refiner.final_norm.weight",
                &[self.spec.hidden],
                None,
                unaligned,
            ),
        }
    }

    fn run(
        &self,
        dev: &TpuDevice,
        ckpt: &MappedCheckpoint,
        text: &[bf16],
        #[cfg(test)] skip_refiner_blocks: bool,
        double_buffer: bool,
    ) -> Result<TpuBuffer> {
        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        let x_in = dev.upload_bf16(
            text,
            &[self.text_rows as i64, self.spec.text_dim as i64],
            sem,
        )?;
        let mut runtime_unaligned = Vec::new();
        let (cw, cb) = match &self.weights {
            PlacedRefinerWeights::PinnedHost { ctx_w, ctx_b, .. } => (
                dev.copy_buffer_to_default_hbm_async(ctx_w)?,
                dev.copy_buffer_to_default_hbm_async(ctx_b)?,
            ),
            PlacedRefinerWeights::DiskStreamed => (
                stage_bf16_tensor_from_mmap(
                    dev,
                    ckpt,
                    "context_embedder.weight",
                    &[self.spec.hidden, self.spec.text_dim],
                    None,
                    &mut runtime_unaligned,
                )?,
                stage_bf16_tensor_from_mmap(
                    dev,
                    ckpt,
                    "context_embedder.bias",
                    &[self.spec.hidden],
                    None,
                    &mut runtime_unaligned,
                )?,
            ),
        };
        cw.await_ready().context("await context_embedder.weight")?;
        cb.await_ready().context("await context_embedder.bias")?;
        let out_bytes = self.text_rows * self.spec.hidden * 2;
        let (mut outs, ctx_ev) = self
            .ctx_exec
            .execute_async(&[&x_in, &cw, &cb], &[out_bytes])?;

        #[cfg(not(test))]
        let run_refiner_blocks = self.spec.refiner_layers > 0;
        #[cfg(test)]
        let run_refiner_blocks = !skip_refiner_blocks && self.spec.refiner_layers > 0;

        let mut prefetched_block0 = None;
        let mut fn_w = None;
        if run_refiner_blocks && double_buffer {
            prefetched_block0 =
                Some(self.stage_block_to_hbm_async(dev, ckpt, 0, &mut runtime_unaligned)?);
        } else if !run_refiner_blocks {
            fn_w = Some(self.stage_final_norm_async(dev, ckpt, &mut runtime_unaligned)?);
        }
        ctx_ev.wait().context("context_embedder execute")?;
        drop((x_in, cw, cb));
        let mut x = outs
            .pop()
            .context("context_embedder returned zero outputs")?;

        if run_refiner_blocks {
            if double_buffer {
                let mut cur = prefetched_block0
                    .take()
                    .context("missing overlapped refiner block 0")?;
                for layer in 0..self.spec.refiner_layers {
                    for wb in &cur {
                        wb.await_ready()
                            .with_context(|| format!("await refiner block {layer}"))?;
                    }
                    let mut args: Vec<&TpuBuffer> = Vec::with_capacity(11);
                    args.push(&x);
                    for wb in &cur {
                        args.push(wb);
                    }
                    let (mut r_outs, ev) = self.ref_exec.execute_async(&args, &[out_bytes])?;
                    let next = if layer + 1 < self.spec.refiner_layers {
                        Some(self.stage_block_to_hbm_async(
                            dev,
                            ckpt,
                            layer + 1,
                            &mut runtime_unaligned,
                        )?)
                    } else {
                        fn_w =
                            Some(self.stage_final_norm_async(dev, ckpt, &mut runtime_unaligned)?);
                        None
                    };
                    ev.wait()
                        .with_context(|| format!("refiner block {layer} execute"))?;
                    x = r_outs
                        .pop()
                        .context("refiner block returned zero outputs")?;
                    drop(cur);
                    if let Some(n) = next {
                        cur = n;
                    } else {
                        break;
                    }
                }
            } else {
                for layer in 0..self.spec.refiner_layers {
                    let cur =
                        self.stage_block_to_hbm_async(dev, ckpt, layer, &mut runtime_unaligned)?;
                    for wb in &cur {
                        wb.await_ready()
                            .with_context(|| format!("await refiner block {layer}"))?;
                    }
                    let mut args: Vec<&TpuBuffer> = Vec::with_capacity(11);
                    args.push(&x);
                    for wb in &cur {
                        args.push(wb);
                    }
                    let (mut r_outs, ev) = self.ref_exec.execute_async(&args, &[out_bytes])?;
                    if layer + 1 == self.spec.refiner_layers {
                        fn_w =
                            Some(self.stage_final_norm_async(dev, ckpt, &mut runtime_unaligned)?);
                    }
                    ev.wait()
                        .with_context(|| format!("refiner block {layer} execute"))?;
                    drop(cur);
                    x = r_outs
                        .pop()
                        .context("refiner block returned zero outputs")?;
                }
            }
        }

        let fn_w = fn_w.context("missing staged token_refiner.final_norm.weight")?;
        fn_w.await_ready()
            .context("await token_refiner.final_norm.weight")?;
        let mut n_outs = self.norm_exec.execute(&[&x, &fn_w], &[out_bytes])?;
        drop((x, fn_w));
        if !self.logged_runtime_unaligned.get() && !runtime_unaligned.is_empty() {
            log_unaligned_scratch_once(&runtime_unaligned);
            self.logged_runtime_unaligned.set(true);
        }
        n_outs
            .pop()
            .context("token_refiner.final_norm returned zero outputs")
    }
}

fn derive_image_dit_plan(
    topology: &TpuTopology,
    spec: &ImageSpec,
    (text_rows, total_rows, adaln_pairs): (usize, usize, usize),
    active_block_bytes: u64,
    compiled_block_peak: u64,
) -> Result<TpuPlacementPlan> {
    let adaln_tables_bytes = u64::try_from(spec.layers)
        .context("DiT layers overflow u64")?
        .checked_mul(u64::try_from(adaln_pairs).context("AdaLN pairs overflow u64")?)
        .and_then(|v| v.checked_mul(6))
        .and_then(|v| v.checked_mul(u64::try_from(spec.hidden).ok()?))
        .and_then(|v| v.checked_mul(2))
        .context("DiT AdaLN tables bytes overflow u64")?;
    let activation_bytes = u64::try_from(total_rows)
        .context("DiT total_rows overflow u64")?
        .checked_mul(u64::try_from(spec.hidden).context("DiT hidden overflow u64")?)
        .and_then(|v| v.checked_mul(4))
        .context("DiT activation bytes overflow u64")?;
    let refined_text_bytes = u64::try_from(text_rows)
        .context("DiT text_rows overflow u64")?
        .checked_mul(u64::try_from(spec.hidden).context("DiT hidden overflow u64")?)
        .and_then(|v| v.checked_mul(2))
        .context("DiT refined_text_hbm bytes overflow u64")?;
    let persistent_hbm_bytes = adaln_tables_bytes
        .checked_add(DIT_ACTIVE_BLOCK_BYTES_HEADROOM)
        .and_then(|v| v.checked_add(activation_bytes))
        .and_then(|v| v.checked_add(refined_text_bytes))
        .context("DiT persistent HBM bytes overflow u64")?;
    let footprint = ModelFootprint {
        persistent_hbm_bytes,
        compiled_block_peak_bytes: compiled_block_peak,
        compiled_block_weight_arg_bytes: active_block_bytes,
        block_weight_bytes: vec![active_block_bytes; spec.layers],
    };
    let plan = TpuPlacementPlan::derive(topology, &footprint)?;
    if plan.prefetch_depth == 0 && spec.refiner_layers > 0 {
        let persistent_with_refiner_slot = persistent_hbm_bytes
            .checked_add(active_block_bytes)
            .context("DiT persistent HBM bytes with refiner slot overflow u64")?;
        let re_footprint = ModelFootprint {
            persistent_hbm_bytes: persistent_with_refiner_slot,
            ..footprint
        };
        let mut re_plan = TpuPlacementPlan::derive(topology, &re_footprint)?;
        if re_plan.prefetch_depth > 0 {
            // Streaming reuses `prefetch_depth` staging slots for refiner layers instead of holding a third slot.
            re_plan.exec_workspace_bytes = re_plan
                .exec_workspace_bytes
                .saturating_sub(active_block_bytes);
            re_plan.hbm_weight_budget_bytes = re_plan
                .hbm_weight_budget_bytes
                .saturating_add(active_block_bytes);
        }
        return Ok(re_plan);
    }
    Ok(plan)
}

fn active_dit_block_bytes(spec: &ImageSpec) -> u64 {
    let d = spec.hidden as u64;
    let w = (spec.heads * spec.head_dim) as u64;
    let hd = spec.head_dim as u64;
    let f = spec.ffn as u64;
    (d + 3 * w * d + 2 * hd + d * w + d + 2 * f * d + d * f) * 2
}

struct VaeBlockHbmWeights {
    norm1: TpuBuffer,
    wq: TpuBuffer,
    bq: TpuBuffer,
    wk: TpuBuffer,
    bk: TpuBuffer,
    wv: TpuBuffer,
    bv: TpuBuffer,
    wout: TpuBuffer,
    bout: TpuBuffer,
    scale1: TpuBuffer,
    norm2: TpuBuffer,
    wff0: TpuBuffer,
    bff0: TpuBuffer,
    wff2: TpuBuffer,
    bff2: TpuBuffer,
    scale2: TpuBuffer,
}

struct VaeDecoderHbmWeights {
    post_quant_w: TpuBuffer,
    post_quant_b: TpuBuffer,
    proj_in_w: TpuBuffer,
    proj_in_b: TpuBuffer,
    register_tokens: TpuBuffer,
    blocks: Vec<VaeBlockHbmWeights>,
    norm_out_w: TpuBuffer,
    norm_out_b: TpuBuffer,
    proj_out_w: TpuBuffer,
    proj_out_b: TpuBuffer,
}

impl VaeDecoderHbmWeights {
    fn load(
        dev: &TpuDevice,
        ckpt: &MappedCheckpoint,
        spec: &ImageVaeSpec,
        patch_width: usize,
    ) -> Result<Self> {
        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        let c = spec.latent_channels;
        let d = spec.dim;
        let f = spec.ffn;
        let bf16_cap = spec
            .layers
            .checked_mul(12)
            .and_then(|v| v.checked_add(7))
            .context("image VAE BF16 tensor count overflow")?;
        // Declared in order `host_bf16`, `bf16_bufs`, `done_events` so drop awaits DMA before freeing buffers.
        let mut host_bf16: Vec<Vec<bf16>> = Vec::with_capacity(bf16_cap);
        let mut bf16_bufs: Vec<TpuBuffer> = Vec::with_capacity(bf16_cap);
        let mut done_events: Vec<TpuEvent> = Vec::with_capacity(bf16_cap);
        let mut queue_bf16 = |name: &str, file_shape: &[usize], tpu_dims: &[i64]| -> Result<()> {
            ensure!(
                !decoder_weight_is_raw_f32(name),
                "expected BF16-narrowed VAE weight, got raw F32 {name}"
            );
            let vals = super::video_vae::read_f32_cast_bf16(ckpt, name, file_shape)?;
            let idx = host_bf16.len();
            host_bf16.push(vals);
            let bytes = super::video_vae::bf16_as_le_bytes(&host_bf16[idx]);
            // SAFETY: `done_events` is declared after `bf16_bufs` and `host_bf16`, and awaited explicitly (and on drop).
            let (buf, ev) = unsafe { dev.upload_bf16_bytes_async(bytes, tpu_dims, sem, None)? };
            bf16_bufs.push(buf);
            done_events.push(ev);
            Ok(())
        };
        let read_f32 = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            ensure!(
                decoder_weight_is_raw_f32(name),
                "expected raw F32 VAE weight, got narrowed {name}"
            );
            read_f32_ckpt(ckpt, name, shape)
        };

        queue_bf16(
            "post_quant_conv.weight",
            &[c, c, 1, 1],
            &[c as i64, c as i64],
        )?;
        queue_bf16("post_quant_conv.bias", &[c], &[c as i64])?;
        queue_bf16("decoder.proj_in.weight", &[d, c], &[d as i64, c as i64])?;
        queue_bf16("decoder.proj_in.bias", &[d], &[d as i64])?;
        queue_bf16(
            "decoder.register_tokens",
            &[1, spec.registers, d],
            &[spec.registers as i64, d as i64],
        )?;

        let mut f32_blocks = Vec::with_capacity(spec.layers);
        for layer in 0..spec.layers {
            let p = format!("decoder.transformer_blocks.{layer}");
            queue_bf16(
                &format!("{p}.attn.to_q.weight"),
                &[d, d],
                &[d as i64, d as i64],
            )?;
            queue_bf16(&format!("{p}.attn.to_q.bias"), &[d], &[d as i64])?;
            queue_bf16(
                &format!("{p}.attn.to_k.weight"),
                &[d, d],
                &[d as i64, d as i64],
            )?;
            queue_bf16(&format!("{p}.attn.to_k.bias"), &[d], &[d as i64])?;
            queue_bf16(
                &format!("{p}.attn.to_v.weight"),
                &[d, d],
                &[d as i64, d as i64],
            )?;
            queue_bf16(&format!("{p}.attn.to_v.bias"), &[d], &[d as i64])?;
            queue_bf16(
                &format!("{p}.attn.to_out.0.weight"),
                &[d, d],
                &[d as i64, d as i64],
            )?;
            queue_bf16(&format!("{p}.attn.to_out.0.bias"), &[d], &[d as i64])?;
            queue_bf16(
                &format!("{p}.ff.net.0.proj.weight"),
                &[2 * f, d],
                &[(2 * f) as i64, d as i64],
            )?;
            queue_bf16(
                &format!("{p}.ff.net.0.proj.bias"),
                &[2 * f],
                &[(2 * f) as i64],
            )?;
            queue_bf16(
                &format!("{p}.ff.net.2.weight"),
                &[d, f],
                &[d as i64, f as i64],
            )?;
            queue_bf16(&format!("{p}.ff.net.2.bias"), &[d], &[d as i64])?;
            f32_blocks.push([
                read_f32(&format!("{p}.norm1.weight"), &[d])?,
                read_f32(&format!("{p}.scale1"), &[d])?,
                read_f32(&format!("{p}.norm2.weight"), &[d])?,
                read_f32(&format!("{p}.scale2"), &[d])?,
            ]);
        }
        queue_bf16(
            "decoder.proj_out.weight",
            &[patch_width, d],
            &[patch_width as i64, d as i64],
        )?;
        queue_bf16(
            "decoder.proj_out.bias",
            &[patch_width],
            &[patch_width as i64],
        )?;
        drop(queue_bf16);
        let norm_out_w_host = read_f32("decoder.norm_out.weight", &[d])?;
        let norm_out_b_host = read_f32("decoder.norm_out.bias", &[d])?;

        for ev in done_events.drain(..) {
            ev.wait().context("await image VAE weight host release")?;
        }
        drop(host_bf16);

        let mut bufs = bf16_bufs.into_iter();
        let mut next_buf = || bufs.next().context("missing staged image VAE BF16 buffer");
        let post_quant_w = next_buf()?;
        let post_quant_b = next_buf()?;
        let proj_in_w = next_buf()?;
        let proj_in_b = next_buf()?;
        let register_tokens = next_buf()?;

        let d_dims = [d as i64];
        let mut blocks = Vec::with_capacity(spec.layers);
        for [norm1_h, scale1_h, norm2_h, scale2_h] in f32_blocks {
            blocks.push(VaeBlockHbmWeights {
                norm1: dev.upload_f32(&norm1_h, &d_dims, sem)?,
                wq: next_buf()?,
                bq: next_buf()?,
                wk: next_buf()?,
                bk: next_buf()?,
                wv: next_buf()?,
                bv: next_buf()?,
                wout: next_buf()?,
                bout: next_buf()?,
                scale1: dev.upload_f32(&scale1_h, &d_dims, sem)?,
                norm2: dev.upload_f32(&norm2_h, &d_dims, sem)?,
                wff0: next_buf()?,
                bff0: next_buf()?,
                wff2: next_buf()?,
                bff2: next_buf()?,
                scale2: dev.upload_f32(&scale2_h, &d_dims, sem)?,
            });
        }
        let proj_out_w = next_buf()?;
        let proj_out_b = next_buf()?;
        let norm_out_w = dev.upload_f32(&norm_out_w_host, &d_dims, sem)?;
        let norm_out_b = dev.upload_f32(&norm_out_b_host, &d_dims, sem)?;

        for buf in [
            &post_quant_w,
            &post_quant_b,
            &proj_in_w,
            &proj_in_b,
            &register_tokens,
            &proj_out_w,
            &proj_out_b,
        ] {
            buf.await_ready()
                .context("await image VAE fixed BF16 weight")?;
        }
        for (layer, blk) in blocks.iter().enumerate() {
            for buf in [
                &blk.wq, &blk.bq, &blk.wk, &blk.bk, &blk.wv, &blk.bv, &blk.wout, &blk.bout,
                &blk.wff0, &blk.bff0, &blk.wff2, &blk.bff2,
            ] {
                buf.await_ready()
                    .with_context(|| format!("await image VAE block {layer} BF16 weight"))?;
            }
        }
        Ok(Self {
            post_quant_w,
            post_quant_b,
            proj_in_w,
            proj_in_b,
            register_tokens,
            blocks,
            norm_out_w,
            norm_out_b,
            proj_out_w,
            proj_out_b,
        })
    }
}

fn image_vae_block_runtime_bytes(spec: &ImageVaeSpec) -> u64 {
    let d = spec.dim as u64;
    let f = spec.ffn as u64;
    let f32_elems = 4 * d;
    let bf16_elems = 4 * d * d + 5 * d + 3 * f * d + 2 * f;
    f32_elems * 4 + bf16_elems * 2
}

fn image_vae_fixed_runtime_bytes(spec: &ImageVaeSpec, tokens: usize, patch_w: usize) -> u64 {
    let c = spec.latent_channels as u64;
    let d = spec.dim as u64;
    let r = spec.registers as u64;
    let pw = patch_w as u64;
    let bf16_elems =
        c * c + c + d * c + d + r * d + pw * d + pw + (tokens as u64) * (spec.rope_dims as u64);
    let f32_elems = 2 * d;
    bf16_elems * 2 + f32_elems * 4
}

fn image_vae_total_weight_bytes(spec: &ImageVaeSpec, tokens: usize, patch_w: usize) -> u64 {
    image_vae_fixed_runtime_bytes(spec, tokens, patch_w)
        + image_vae_block_runtime_bytes(spec) * (spec.layers as u64)
}

fn image_vae_block_workspace_bytes(spec: &ImageVaeSpec, batch: usize, tokens: usize) -> u64 {
    let b = batch as u64;
    let t = tokens as u64;
    let d = spec.dim as u64;
    let h = spec.heads as u64;
    let f = spec.ffn as u64;
    let per_tok = d.saturating_mul(10).saturating_add(f.saturating_mul(6));
    let base = b.saturating_mul(t).saturating_mul(per_tok);
    let attn = b
        .saturating_mul(h)
        .saturating_mul(t)
        .saturating_mul(t)
        .saturating_mul(6);
    base.saturating_add(attn).saturating_add(128 * 1024 * 1024)
}

/// Peak live activation buffers in HBM under depth-1 pipelining across `pre_exec`, `block_exec`, and `post_exec`.
fn image_vae_live_act_hbm_bytes(
    spec: &ImageVaeSpec,
    tile_batch: usize,
    tokens: usize,
    patches: usize,
    patch_w: usize,
) -> u64 {
    let b = tile_batch as u64;
    let stream_bytes = b
        .saturating_mul(tokens as u64)
        .saturating_mul(spec.dim as u64)
        .saturating_mul(4);
    let post_bytes = b
        .saturating_mul(patches as u64)
        .saturating_mul(patch_w as u64)
        .saturating_mul(2);
    let z_bytes = b
        .saturating_mul(patches as u64)
        .saturating_mul(spec.latent_channels as u64)
        .saturating_mul(2);
    stream_bytes
        .saturating_mul(2)
        .saturating_add(stream_bytes.max(post_bytes).max(z_bytes))
}

/// Derives Image VAE tile batch size in `1..=tile_count` minimizing decode iterations under sensed `usable_hbm`.
fn select_image_vae_tile_batch(
    spec: &ImageVaeSpec,
    tile_count: usize,
    tokens: usize,
    patches: usize,
    patch_w: usize,
    usable_hbm: u64,
) -> Result<usize> {
    ensure!(tile_count > 0, "image VAE tile_count must be positive");
    let total_weights = image_vae_total_weight_bytes(spec, tokens, patch_w);
    let mut best_b = 0usize;
    let mut best_iters = usize::MAX;
    for b in (1..=tile_count).rev() {
        let ws = image_vae_block_workspace_bytes(spec, b, tokens);
        let live_act = image_vae_live_act_hbm_bytes(spec, b, tokens, patches, patch_w);
        if total_weights.saturating_add(ws).saturating_add(live_act) <= usable_hbm {
            let iters = tile_count.div_ceil(b);
            if iters < best_iters || (iters == best_iters && b < best_b) {
                best_b = b;
                best_iters = iters;
            }
        }
    }
    if best_b == 0 {
        let min_ws = image_vae_block_workspace_bytes(spec, 1, tokens);
        let min_live = image_vae_live_act_hbm_bytes(spec, 1, tokens, patches, patch_w);
        bail!(
            "image VAE weights ({total_weights} B) + 1-tile workspace ({min_ws} B) + live activations ({min_live} B) exceed usable HBM ({usable_hbm} B)"
        );
    }
    Ok(best_b)
}

/// 2D ViT decoder rotary table `[tokens, rope_dims]` BF16: `[cos_h, cos_w, sin_h, sin_w]`.
fn vae_2d_rotary_table(spec: &ImageVaeSpec, tile_lh: usize, tile_lw: usize) -> Result<Vec<bf16>> {
    #[cfg(not(test))]
    {
        vae_2d_rotary_table_inner(spec, tile_lh, tile_lw)
    }
    #[cfg(test)]
    {
        vae_2d_rotary_table_with_transpose(spec, tile_lh, tile_lw, false)
    }
}

#[cfg(test)]
fn vae_2d_rotary_table_with_transpose(
    spec: &ImageVaeSpec,
    tile_lh: usize,
    tile_lw: usize,
    transpose_hw: bool,
) -> Result<Vec<bf16>> {
    vae_2d_rotary_table_inner(spec, tile_lh, tile_lw, transpose_hw)
}

fn vae_2d_rotary_table_inner(
    spec: &ImageVaeSpec,
    tile_lh: usize,
    tile_lw: usize,
    #[cfg(test)] transpose_hw: bool,
) -> Result<Vec<bf16>> {
    ensure!(
        spec.rope_dims.is_multiple_of(4)
            && spec.rope_theta.is_finite()
            && spec.rope_theta > 0.0
            && tile_lh > 0
            && tile_lw > 0,
        "invalid VAE 2D RoPE geometry"
    );
    let per_axis = spec.rope_dims / 4;
    let half = 2 * per_axis;
    let inv_freq: Vec<f32> = (0..per_axis)
        .map(|k| 1.0f32 / spec.rope_theta.powf((4 * k) as f32 / spec.rope_dims as f32))
        .collect();
    let tau = 2.0f32 * std::f32::consts::PI;
    let h_grid: Vec<f32> = (0..tile_lh)
        .map(|y| 2.0 * ((y as f32 + 0.5) / tile_lh as f32) - 1.0)
        .collect();
    let w_grid: Vec<f32> = (0..tile_lw)
        .map(|x| 2.0 * ((x as f32 + 0.5) / tile_lw as f32) - 1.0)
        .collect();

    let suffix = spec
        .registers
        .checked_add(1)
        .context("VAE 2D RoPE suffix overflow")?;
    let tokens = tile_lh
        .checked_mul(tile_lw)
        .and_then(|n| n.checked_add(suffix))
        .context("VAE 2D RoPE token count overflow")?;
    let table_elems = tokens
        .checked_mul(spec.rope_dims)
        .context("VAE 2D RoPE table size overflow")?;
    let mut table = Vec::with_capacity(table_elems);
    let mut angles = vec![0.0f32; half];
    for &hy in &h_grid {
        for &wx in &w_grid {
            #[cfg(not(test))]
            let (a0, a1) = (hy, wx);
            #[cfg(test)]
            let (a0, a1) = if transpose_hw { (wx, hy) } else { (hy, wx) };
            for k in 0..per_axis {
                angles[k] = tau * a0 * inv_freq[k];
                angles[per_axis + k] = tau * a1 * inv_freq[k];
            }
            table.extend(angles.iter().map(|a| bf16::from_f32(a.cos())));
            table.extend(angles.iter().map(|a| bf16::from_f32(a.sin())));
        }
    }
    for _ in 0..suffix {
        table.extend(std::iter::repeat_n(bf16::ONE, half));
        table.extend(std::iter::repeat_n(bf16::ZERO, half));
    }
    Ok(table)
}

/// Unpatchifies one decoded tile `[tile_lh * tile_lw, out_channels * ratio * ratio]` to planar `[out_channels, tile_h, tile_w]`.
fn unpatchify_vae_tile_bf16(
    src: &[bf16],
    dst: &mut [bf16],
    (tile_lh, tile_lw, channels, ratio): (usize, usize, usize, usize),
) {
    let tile_h = tile_lh * ratio;
    let tile_w = tile_lw * ratio;
    let plane = tile_h * tile_w;
    let patch_w = channels * ratio * ratio;
    debug_assert_eq!(src.len(), tile_lh * tile_lw * patch_w);
    debug_assert_eq!(dst.len(), channels * plane);
    for ly in 0..tile_lh {
        for lx in 0..tile_lw {
            let tok = &src[(ly * tile_lw + lx) * patch_w..];
            for c in 0..channels {
                for py in 0..ratio {
                    let y = ly * ratio + py;
                    let dst_row = c * plane + y * tile_w + lx * ratio;
                    let src_row = (c * ratio + py) * ratio;
                    dst[dst_row..dst_row + ratio].copy_from_slice(&tok[src_row..src_row + ratio]);
                }
            }
        }
    }
}

pub(super) fn validate_stitch_axis(
    starts: &[usize],
    overlaps: &[usize],
    tile_len: usize,
    canvas_len: usize,
    axis: &str,
) -> Result<()> {
    ensure!(
        !starts.is_empty() && tile_len > 0 && canvas_len > 0,
        "stitch_tiles invalid {axis} extent: tiles={} tile_len={tile_len} canvas_len={canvas_len}",
        starts.len()
    );
    ensure!(
        overlaps.len() == starts.len() - 1,
        "stitch_tiles {axis} overlap count {} != {}",
        overlaps.len(),
        starts.len() - 1
    );
    ensure!(
        starts[0] == 0,
        "stitch_tiles {axis} starts[0]={} must be 0",
        starts[0]
    );
    for (i, &overlap) in overlaps.iter().enumerate() {
        ensure!(
            overlap < tile_len,
            "stitch_tiles {axis} overlap[{i}]={overlap} >= tile_len={tile_len}"
        );
        let step = tile_len - overlap;
        let expected_next = starts[i]
            .checked_add(step)
            .with_context(|| format!("stitch_tiles {axis} start[{i}] overflow"))?;
        ensure!(
            starts[i + 1] == expected_next,
            "stitch_tiles {axis} start[{}]={} != expected {expected_next}",
            i + 1,
            starts[i + 1]
        );
        ensure!(
            starts[i + 1] < canvas_len,
            "stitch_tiles {axis} start[{}]={} >= canvas_len={canvas_len}",
            i + 1,
            starts[i + 1]
        );
    }
    let last_end = starts[starts.len() - 1]
        .checked_add(tile_len)
        .with_context(|| format!("stitch_tiles {axis} end overflow"))?;
    ensure!(
        last_end >= canvas_len,
        "stitch_tiles {axis} tiles end at {last_end} < canvas_len={canvas_len}"
    );
    Ok(())
}

/// Stitches raw planar BF16 tiles `[rows * cols, channels, tile_h, tile_w]` onto `[channels, canvas_h, canvas_w]`
/// with vertical blend against the raw tile above followed by horizontal blend against the raw tile to the left.
pub(crate) fn stitch_tiles_bf16(
    tiles_data: &[bf16],
    tiles: &VaeTiles,
    channels: usize,
    canvas_extent: [usize; 2],
) -> Result<Vec<bf16>> {
    let [canvas_h, canvas_w] = canvas_extent;
    let row_starts = &tiles.rows.0;
    let row_overlaps = &tiles.rows.1;
    let col_starts = &tiles.cols.0;
    let col_overlaps = &tiles.cols.1;
    let rows = row_starts.len();
    let cols = col_starts.len();
    let tile_h = tiles.height;
    let tile_w = tiles.width;

    ensure!(channels > 0, "stitch_tiles_bf16 channels must be positive");
    validate_stitch_axis(row_starts, row_overlaps, tile_h, canvas_h, "row")?;
    validate_stitch_axis(col_starts, col_overlaps, tile_w, canvas_w, "col")?;

    let tile_plane = tile_h
        .checked_mul(tile_w)
        .context("stitch_tiles_bf16 tile plane overflow")?;
    let tile_size = channels
        .checked_mul(tile_plane)
        .context("stitch_tiles_bf16 tile size overflow")?;
    let tile_count = rows
        .checked_mul(cols)
        .context("stitch_tiles_bf16 tile count overflow")?;
    let expected_tiles_len = tile_count
        .checked_mul(tile_size)
        .context("stitch_tiles_bf16 total tile length overflow")?;
    ensure!(
        tiles_data.len() == expected_tiles_len,
        "stitch_tiles_bf16 tile buffer length mismatch: got {} expected {expected_tiles_len}",
        tiles_data.len()
    );
    let canvas_plane = canvas_h
        .checked_mul(canvas_w)
        .context("stitch_tiles_bf16 canvas plane overflow")?;
    let canvas_len = channels
        .checked_mul(canvas_plane)
        .context("stitch_tiles_bf16 canvas length overflow")?;

    let row_spans: Vec<(usize, usize, usize, usize)> = (0..rows)
        .map(|r| {
            let start = row_starts[r];
            let end = if r + 1 < rows {
                row_starts[r + 1]
            } else {
                canvas_h
            };
            let len = end - start;
            let (ov, above_y0) = if r > 0 {
                let full_ov = row_overlaps[r - 1];
                (full_ov.min(len), tile_h - full_ov)
            } else {
                (0, 0)
            };
            (start, len, ov, above_y0)
        })
        .collect();
    let row_weights: Vec<Vec<super::video_vae::BlendWeights>> = (0..rows)
        .map(|r| {
            let ov = row_spans[r].2;
            if r > 0 && ov > 0 {
                let full_ov = row_overlaps[r - 1];
                (0..ov)
                    .map(|y| super::video_vae::BlendWeights::new(y, full_ov))
                    .collect()
            } else {
                Vec::new()
            }
        })
        .collect();

    let col_spans: Vec<(usize, usize, usize, usize)> = (0..cols)
        .map(|c_tile| {
            let start = col_starts[c_tile];
            let end = if c_tile + 1 < cols {
                col_starts[c_tile + 1]
            } else {
                canvas_w
            };
            let len = end - start;
            let (ov, left_x0) = if c_tile > 0 {
                let full_ov = col_overlaps[c_tile - 1];
                (full_ov.min(len), tile_w - full_ov)
            } else {
                (0, 0)
            };
            (start, len, ov, left_x0)
        })
        .collect();
    let col_weights: Vec<Vec<super::video_vae::BlendWeights>> = (0..cols)
        .map(|c_tile| {
            let ov = col_spans[c_tile].2;
            if c_tile > 0 && ov > 0 {
                let full_ov = col_overlaps[c_tile - 1];
                (0..ov)
                    .map(|x| super::video_vae::BlendWeights::new(x, full_ov))
                    .collect()
            } else {
                Vec::new()
            }
        })
        .collect();

    let mut canvas = vec![bf16::ZERO; canvas_len];
    for (ch, canvas_ch) in canvas.chunks_exact_mut(canvas_plane).enumerate() {
        let ch_tile_off = ch * tile_plane;
        for (r, &(row_start, r_len, v_ov, above_y0)) in row_spans.iter().enumerate() {
            let r_w = &row_weights[r];
            for (c_tile, &(col_start, c_len, h_ov, left_x0)) in col_spans.iter().enumerate() {
                let c_w = &col_weights[c_tile];
                let cur_base = (r * cols + c_tile) * tile_size + ch_tile_off;
                let above_base = if v_ov > 0 {
                    ((r - 1) * cols + c_tile) * tile_size + ch_tile_off
                } else {
                    0
                };
                let left_base = if h_ov > 0 {
                    (r * cols + c_tile - 1) * tile_size + ch_tile_off
                } else {
                    0
                };

                // Rows `0..v_ov`: vertical blend against tile above, then horizontal blend on `0..h_ov`.
                for (y, &vy) in r_w.iter().enumerate() {
                    let dst_off = (row_start + y) * canvas_w + col_start;
                    let dst_row = &mut canvas_ch[dst_off..dst_off + c_len];
                    let cur_off = cur_base + y * tile_w;
                    let cur_row = &tiles_data[cur_off..cur_off + c_len];
                    let above_off = above_base + (above_y0 + y) * tile_w;
                    let above_row = &tiles_data[above_off..above_off + c_len];
                    if h_ov > 0 {
                        let left_off = left_base + y * tile_w + left_x0;
                        let left_ov = &tiles_data[left_off..left_off + h_ov];
                        for ((((dst, &cur), &above), &left), &hx) in dst_row[..h_ov]
                            .iter_mut()
                            .zip(&cur_row[..h_ov])
                            .zip(&above_row[..h_ov])
                            .zip(left_ov)
                            .zip(c_w)
                        {
                            let vert = vy.apply(above, cur);
                            *dst = hx.apply(left, vert);
                        }
                    }
                    for ((dst, &cur), &above) in dst_row[h_ov..]
                        .iter_mut()
                        .zip(&cur_row[h_ov..])
                        .zip(&above_row[h_ov..])
                    {
                        *dst = vy.apply(above, cur);
                    }
                }

                // Rows `v_ov..r_len`: horizontal blend on `0..h_ov`, contiguous copy on `h_ov..c_len`.
                for y in v_ov..r_len {
                    let dst_off = (row_start + y) * canvas_w + col_start;
                    let dst_row = &mut canvas_ch[dst_off..dst_off + c_len];
                    let cur_off = cur_base + y * tile_w;
                    let cur_row = &tiles_data[cur_off..cur_off + c_len];
                    if h_ov > 0 {
                        let left_off = left_base + y * tile_w + left_x0;
                        let left_ov = &tiles_data[left_off..left_off + h_ov];
                        for (((dst, &cur), &left), &hx) in dst_row[..h_ov]
                            .iter_mut()
                            .zip(&cur_row[..h_ov])
                            .zip(left_ov)
                            .zip(c_w)
                        {
                            *dst = hx.apply(left, cur);
                        }
                    }
                    dst_row[h_ov..].copy_from_slice(&cur_row[h_ov..]);
                }
            }
        }
    }
    Ok(canvas)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vae_spec() -> ImageVaeSpec {
        ImageVaeSpec {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 24,
            block_out_channels: vec![128, 256, 256, 512, 512, 1024],
            layers_per_block: 2,
            spatial_factors: vec![2, 2, 2, 2, 1, 1],
            temporal_factors: vec![1, 2, 2, 1, 1, 1],
            spatial_ratio: 16,
            temporal_ratio: 4,
            dim: 1024,
            layers: 24,
            heads: 16,
            head_dim: 64,
            registers: 4,
            ffn: 4096,
            rope_theta: 100.0,
            rope_dims: 32,
            norm_eps: 1e-5,
            groups: 32,
            encoder_eps: 1e-6,
            latents_mean: vec![0.0; 24],
            latents_std: vec![1.0; 24],
        }
    }

    #[test]
    fn vae_rotary_table_matches_2d_grid_and_transpose_perturbs_off_diagonal() -> Result<()> {
        let spec = test_vae_spec();
        let normal = vae_2d_rotary_table(&spec, 16, 16)?;
        let swapped = vae_2d_rotary_table_with_transpose(&spec, 16, 16, true)?;
        let tokens = 16 * 16 + 5;
        assert_eq!(normal.len(), tokens * 32);
        assert_eq!(swapped.len(), tokens * 32);
        // Suffix register + cls tokens sit at (0, 0): cos=1, sin=0.
        for t in 256..tokens {
            let row = &normal[t * 32..(t + 1) * 32];
            assert!(row[..16].iter().all(|&v| v == bf16::ONE));
            assert!(row[16..].iter().all(|&v| v == bf16::ZERO));
        }
        // Diagonal token (0, 0) has h == w so swap leaves it unchanged; off-diagonal (0, 1) differs.
        assert_eq!(&normal[0..32], &swapped[0..32]);
        assert_ne!(&normal[32..64], &swapped[32..64]);
        Ok(())
    }

    #[test]
    fn unpatchify_and_stitch_match_vertical_then_horizontal_raw_blend() -> Result<()> {
        // 2x2 grid of 4x4 tiles with 2-px overlap -> 6x6 canvas, 1 channel.
        let tiles = VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![0, 2], vec![2]),
            cols: (vec![0, 2], vec![2]),
        };
        let vals = [1.0f32, 3.0, 5.0, 9.0];
        let mut raw = Vec::new();
        for &v in &vals {
            raw.extend(std::iter::repeat_n(bf16::from_f32(v), 16));
        }
        let stitched = stitch_tiles_bf16(&raw, &tiles, 1, [6, 6])?;
        // Corner (y=2, x=2): tile(1,1)=9 blended vertically at y=0 (w=0) with tile(0,1)=3 -> 3,
        // then blended horizontally at x=0 (w=0) with raw tile(1,0)=5 -> 5.
        assert_eq!(stitched[2 * 6 + 2], bf16::from_f32(5.0));
        // (y=3, x=3): tile(1,1)=9 blended vertically at y=1 (w=0.5) with tile(0,1)=3 -> 6,
        // then blended horizontally at x=1 (w=0.5) with raw tile(1,0)=5 -> 5.5.
        assert_eq!(stitched[3 * 6 + 3], bf16::from_f32(5.5));
        // Unpatchify sanity check: 2x2 latent patches of 2x2 pixels, 2 channels.
        let mut patches = Vec::new();
        for ly in 0..2 {
            for lx in 0..2 {
                for c in 0..2 {
                    for py in 0..2 {
                        for px in 0..2 {
                            let y = ly * 2 + py;
                            let x = lx * 2 + px;
                            patches.push(bf16::from_f32((c * 100 + y * 10 + x) as f32));
                        }
                    }
                }
            }
        }
        let mut planar = vec![bf16::ZERO; 2 * 16];
        unpatchify_vae_tile_bf16(&patches, &mut planar, (2, 2, 2, 2));
        for c in 0..2 {
            for y in 0..4 {
                for x in 0..4 {
                    assert_eq!(
                        planar[c * 16 + y * 4 + x],
                        bf16::from_f32((c * 100 + y * 10 + x) as f32)
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn splice_vision_rows_and_edit_adaln_unpin_invariants() -> Result<()> {
        let mut embeds = vec![bf16::from_f32(1.0); 5 * 4];
        let vis = vec![bf16::from_f32(9.0); 2 * 4];
        let splices = vec![crate::vision_input::SpliceRange {
            chunk_rows: 1..3,
            feature_rows: 0..2,
        }];
        splice_vision_rows(&mut embeds, &vis, &splices, 4)?;
        assert!(embeds[0..4].iter().all(|&v| v == bf16::from_f32(1.0)));
        assert!(embeds[4..12].iter().all(|&v| v == bf16::from_f32(9.0)));
        assert!(embeds[12..20].iter().all(|&v| v == bf16::from_f32(1.0)));
        // Mismatched feature length must error.
        assert!(splice_vision_rows(&mut embeds, &vis[..4], &splices, 4).is_err());

        // Edit layout with 1 reference (4x4 latent -> 4 ref rows) and target (4x4 latent -> 4 tgt rows).
        let spec = ImageSpec {
            heads: 56,
            head_dim: 128,
            hidden: 5376,
            layers: 50,
            refiner_layers: 2,
            ffn: 14336,
            in_channels: 24,
            patch: [1, 2, 2],
            text_dim: 5120,
            freq_dim: 256,
            time_hidden: 5376,
            time_dim: 2688,
            rope_freq_dim: 16,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
            pdd_heads: 6,
        };
        let text_tags = vec![1u8, 0, 0, 1];
        let layout = image_layout(&spec, &text_tags, &[(4, 4)], 4, 4)?;
        assert_eq!(layout.reference_rows, 4);
        assert_eq!(layout.text_indices.len(), 4);
        assert_eq!(layout.image_indices.len(), 8);
        let schedule = ImageSchedule::published()?;
        let row_plan = image_row_plan(&layout, &schedule)?;
        let adaln = AdalnPlan::from_tags(&layout.token_tags, &row_plan)?;
        // 6 schedule timesteps + KEYFRAME_NOISE_AUG (0.999) = 7 distinct timesteps.
        assert_eq!(adaln.timesteps.len(), 7);
        // Step 0: ref rows [4..8] differ from target rows [8..12] in both timestep and pair index.
        assert_ne!(adaln.row_timesteps[0][4], adaln.row_timesteps[0][8]);
        assert_ne!(adaln.row_pairs[0][4], adaln.row_pairs[0][8]);
        Ok(())
    }

    #[test]
    fn conditioner_plan_uses_measured_peak_and_rejects_hbm_overflow() -> Result<()> {
        let layer_bytes = 975_200_000u64;
        let gib = 1024 * 1024 * 1024u64;
        let mib = 1024 * 1024u64;
        let persistent = conditioner_persistent_hbm_bytes(1024, 5120, 128, 3)?;
        assert_eq!(persistent, 5 * 1024 * 5120 * 2 + 1024 * 128 * 2);

        // Tight HBM where old hand constants (32 MiB + 128 MiB) fit, while measured peak overflows.
        let tight_topo = TpuTopology {
            chip_kind: "TPU test".into(),
            hbm_limit_bytes: 2 * gib,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: 32 * gib,
            has_pinned_host: true,
            h2d_bytes_per_s: None,
        };
        let host_placements =
            derive_conditioner_host_placements(&tight_topo, layer_bytes, TEXT_ENCODER_LAYER)?;
        assert_eq!(host_placements.len(), TEXT_ENCODER_LAYER);
        assert!(
            host_placements
                .iter()
                .all(|&p| p != BlockPlacement::HbmResident)
        );
        let err = derive_conditioner_exec_plan(
            &tight_topo,
            layer_bytes,
            TEXT_ENCODER_LAYER,
            persistent,
            layer_bytes + 700 * mib,
        )
        .expect_err("measured peak exceeding usable HBM must error");
        assert!(
            err.to_string().contains("exceeds usable HBM"),
            "unexpected error: {err:#}"
        );

        // Usable HBM fitting 1 block + measured workspace but not 2 drops prefetch_depth from 2 to 1.
        let single_buf_topo = TpuTopology {
            hbm_limit_bytes: 3 * gib,
            ..tight_topo.clone()
        };
        let single_plan = derive_conditioner_exec_plan(
            &single_buf_topo,
            layer_bytes,
            TEXT_ENCODER_LAYER,
            persistent,
            layer_bytes + 700 * mib,
        )?;
        assert_eq!(single_plan.prefetch_depth, 1);
        assert_eq!(single_plan.count(BlockPlacement::HbmResident), 0);

        // v6e1 32 GiB HBM gets double-buffered host-streamed execution with 0 HBM-resident layers.
        let v6e1_topo = TpuTopology {
            chip_kind: "TPU v6 lite".into(),
            hbm_limit_bytes: 32 * gib,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: 160 * gib,
            has_pinned_host: true,
            h2d_bytes_per_s: None,
        };
        let v6e1_plan = derive_conditioner_exec_plan(
            &v6e1_topo,
            layer_bytes,
            TEXT_ENCODER_LAYER,
            persistent,
            layer_bytes + 700 * mib,
        )?;
        assert_eq!(v6e1_plan.prefetch_depth, 2);
        assert_eq!(v6e1_plan.count(BlockPlacement::HbmResident), 0);
        assert_eq!(
            v6e1_plan.blocks,
            derive_conditioner_host_placements(&v6e1_topo, layer_bytes, TEXT_ENCODER_LAYER)?
        );
        Ok(())
    }

    #[test]
    fn select_image_vae_tile_batch_scales_with_hbm_and_rejects_overflow() -> Result<()> {
        let spec = test_vae_spec();
        let patch_w = spec.single_frame().patch_width();
        let patches = 16 * 16;
        let tokens = patches + spec.registers + 1;
        let gib = 1024 * 1024 * 1024u64;
        let total_weights = image_vae_total_weight_bytes(&spec, tokens, patch_w);

        // 1024x1024 (25 tiles) fits in a single pass on v5e1 (15 GiB) and v6e1 (30 GiB) without a 16-tile cap.
        assert_eq!(
            select_image_vae_tile_batch(&spec, 25, tokens, patches, patch_w, 15 * gib)?,
            25
        );
        assert_eq!(
            select_image_vae_tile_batch(&spec, 25, tokens, patches, patch_w, 30 * gib)?,
            25
        );

        // Tight 1 GiB HBM accounts for depth-1 live activations and scales down to 6 tiles (3 passes).
        let ws8 = image_vae_block_workspace_bytes(&spec, 8, tokens);
        let live8 = image_vae_live_act_hbm_bytes(&spec, 8, tokens, patches, patch_w);
        assert!(total_weights + ws8 <= gib);
        assert!(total_weights + ws8 + live8 > gib);
        let tight_b = select_image_vae_tile_batch(&spec, 16, tokens, patches, patch_w, gib)?;
        assert_eq!(tight_b, 6);
        assert!(
            total_weights
                + image_vae_block_workspace_bytes(&spec, tight_b, tokens)
                + image_vae_live_act_hbm_bytes(&spec, tight_b, tokens, patches, patch_w)
                <= gib
        );

        // Usable HBM below 1-tile weights + workspace + live activations errors explicitly.
        let min_ws = image_vae_block_workspace_bytes(&spec, 1, tokens);
        let min_live = image_vae_live_act_hbm_bytes(&spec, 1, tokens, patches, patch_w);
        let min_need = total_weights + min_ws + min_live;
        assert_eq!(
            select_image_vae_tile_batch(&spec, 16, tokens, patches, patch_w, min_need)?,
            1
        );
        let err = select_image_vae_tile_batch(&spec, 16, tokens, patches, patch_w, min_need - 1)
            .expect_err("HBM below 1-tile footprint including live activations must error");
        assert!(
            err.to_string().contains("exceed usable HBM"),
            "unexpected error: {err:#}"
        );
        assert!(select_image_vae_tile_batch(&spec, 0, tokens, patches, patch_w, 15 * gib).is_err());
        Ok(())
    }

    #[test]
    fn stitch_tiles_bf16_validates_geometry_and_matches_naive_bit_exact() -> Result<()> {
        fn stitch_naive(
            tiles_data: &[bf16],
            tiles: &VaeTiles,
            channels: usize,
            [canvas_h, canvas_w]: [usize; 2],
        ) -> Vec<bf16> {
            let rows = tiles.rows.0.len();
            let cols = tiles.cols.0.len();
            let tile_h = tiles.height;
            let tile_w = tiles.width;
            let tile_plane = tile_h * tile_w;
            let tile_size = channels * tile_plane;
            let canvas_plane = canvas_h * canvas_w;
            let mut canvas = vec![bf16::ZERO; channels * canvas_plane];
            let blend = |a: bf16, b: bf16, pos: usize, ext: usize| -> bf16 {
                let p = bf16::from_f32(pos as f32).to_f32();
                let w = bf16::from_f32(p / ext as f32);
                let inv = bf16::from_f32(1.0f32 - w.to_f32());
                let ta = bf16::from_f32(a.to_f32() * inv.to_f32());
                let tb = bf16::from_f32(b.to_f32() * w.to_f32());
                bf16::from_f32(ta.to_f32() + tb.to_f32())
            };
            for y_out in 0..canvas_h {
                let mut r = 0usize;
                while r + 1 < rows && tiles.rows.0[r + 1] <= y_out {
                    r += 1;
                }
                let y = y_out - tiles.rows.0[r];
                for x_out in 0..canvas_w {
                    let mut c_tile = 0usize;
                    while c_tile + 1 < cols && tiles.cols.0[c_tile + 1] <= x_out {
                        c_tile += 1;
                    }
                    let x = x_out - tiles.cols.0[c_tile];
                    let cur_tile = (r * cols + c_tile) * tile_size;
                    for ch in 0..channels {
                        let base = ch * tile_plane;
                        let mut v = tiles_data[cur_tile + base + y * tile_w + x];
                        if r > 0 && y < tiles.rows.1[r - 1] {
                            let above_y = y + tile_h - tiles.rows.1[r - 1];
                            let above_tile = ((r - 1) * cols + c_tile) * tile_size;
                            let a = tiles_data[above_tile + base + above_y * tile_w + x];
                            v = blend(a, v, y, tiles.rows.1[r - 1]);
                        }
                        if c_tile > 0 && x < tiles.cols.1[c_tile - 1] {
                            let left_x = x + tile_w - tiles.cols.1[c_tile - 1];
                            let left_tile = (r * cols + c_tile - 1) * tile_size;
                            let a = tiles_data[left_tile + base + y * tile_w + left_x];
                            v = blend(a, v, x, tiles.cols.1[c_tile - 1]);
                        }
                        canvas[ch * canvas_plane + y_out * canvas_w + x_out] = v;
                    }
                }
            }
            canvas
        }

        // 3x4 multi-tile coprime layout with varying overlaps across 3 channels.
        let coprime_tiles = VaeTiles {
            height: 11,
            width: 13,
            rows: (vec![0, 7, 15], vec![4, 3]),
            cols: (vec![0, 9, 17, 24], vec![4, 5, 6]),
        };
        let raw: Vec<bf16> = (0..12 * 3 * 11 * 13)
            .map(|i| bf16::from_f32(((i * 37 + 19) % 251) as f32 / 64.0 - 2.0))
            .collect();
        let got = stitch_tiles_bf16(&raw, &coprime_tiles, 3, [26, 37])?;
        let want = stitch_naive(&raw, &coprime_tiles, 3, [26, 37]);
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "coprime stitch diverged from naive reference"
        );

        // Triple-overlap layout where overlap exceeds per-tile owned span (v_ov > r_len).
        let heavy_tiles = VaeTiles {
            height: 5,
            width: 5,
            rows: (vec![0, 2, 4], vec![3, 3]),
            cols: (vec![0, 2, 4], vec![3, 3]),
        };
        let heavy_raw: Vec<bf16> = (0..9 * 2 * 5 * 5)
            .map(|i| bf16::from_f32(((i * 29 + 7) % 199) as f32 / 32.0 - 3.0))
            .collect();
        let heavy_got = stitch_tiles_bf16(&heavy_raw, &heavy_tiles, 2, [9, 9])?;
        let heavy_want = stitch_naive(&heavy_raw, &heavy_tiles, 2, [9, 9]);
        assert!(
            heavy_got
                .iter()
                .zip(&heavy_want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );

        // Zero-overlap abutting tiles.
        let abut_tiles = VaeTiles {
            height: 4,
            width: 5,
            rows: (vec![0, 4], vec![0]),
            cols: (vec![0, 5], vec![0]),
        };
        let abut_raw: Vec<bf16> = (0..4 * 3 * 4 * 5)
            .map(|i| bf16::from_f32(((i * 17 + 3) % 127) as f32 / 16.0))
            .collect();
        let abut_got = stitch_tiles_bf16(&abut_raw, &abut_tiles, 3, [8, 10])?;
        let abut_want = stitch_naive(&abut_raw, &abut_tiles, 3, [8, 10]);
        assert!(
            abut_got
                .iter()
                .zip(&abut_want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );

        // Malformed geometry, OOB, cross-channel gap, and overflow cases error.
        let buf_2x2 = [bf16::ONE; 4 * 2 * 16];
        let bad_cases = [
            // Non-zero first start.
            (
                VaeTiles {
                    height: 4,
                    width: 4,
                    rows: (vec![1, 3], vec![2]),
                    cols: (vec![0, 2], vec![2]),
                },
                2,
                [6, 6],
            ),
            // Overlap >= tile height.
            (
                VaeTiles {
                    height: 4,
                    width: 4,
                    rows: (vec![0, 2], vec![5]),
                    cols: (vec![0, 2], vec![2]),
                },
                2,
                [6, 6],
            ),
            // Gap between tiles where y >= tile_h.
            (
                VaeTiles {
                    height: 4,
                    width: 4,
                    rows: (vec![0, 5], vec![0]),
                    cols: (vec![0, 2], vec![2]),
                },
                2,
                [9, 6],
            ),
            // Last tile does not cover canvas_h.
            (
                VaeTiles {
                    height: 4,
                    width: 4,
                    rows: (vec![0, 2], vec![2]),
                    cols: (vec![0, 2], vec![2]),
                },
                2,
                [7, 6],
            ),
            // Overlap count mismatch.
            (
                VaeTiles {
                    height: 4,
                    width: 4,
                    rows: (vec![0, 2], Vec::new()),
                    cols: (vec![0, 2], vec![2]),
                },
                2,
                [6, 6],
            ),
            // Empty starts.
            (
                VaeTiles {
                    height: 4,
                    width: 4,
                    rows: (Vec::new(), Vec::new()),
                    cols: (vec![0], Vec::new()),
                },
                2,
                [4, 4],
            ),
            // Zero channels.
            (
                VaeTiles {
                    height: 4,
                    width: 4,
                    rows: (vec![0], Vec::new()),
                    cols: (vec![0], Vec::new()),
                },
                0,
                [4, 4],
            ),
            // Tile element multiplication overflow.
            (
                VaeTiles {
                    height: usize::MAX,
                    width: 2,
                    rows: (vec![0], Vec::new()),
                    cols: (vec![0], Vec::new()),
                },
                2,
                [4, 2],
            ),
        ];
        for (tiles, ch, extent) in &bad_cases {
            assert!(
                stitch_tiles_bf16(&buf_2x2, tiles, *ch, *extent).is_err(),
                "malformed VaeTiles {tiles:?} ch={ch} extent={extent:?} must error"
            );
        }
        Ok(())
    }

    #[test]
    fn splice_vision_rows_and_conditioner_inputs_reject_malformed_and_non_finite() -> Result<()> {
        let mut embeds = [bf16::from_f32(1.0); 5 * 4];
        let vis = [bf16::from_f32(2.0); 2 * 4];
        let valid_splices = [crate::vision_input::SpliceRange {
            chunk_rows: 1..3,
            feature_rows: 0..2,
        }];

        // Inverted SpliceRange with both ranges having len() == 0 errors.
        let (c_hi, c_lo) = (std::hint::black_box(3usize), 1usize);
        let (f_hi, f_lo) = (std::hint::black_box(2usize), 0usize);
        let inverted_both = [crate::vision_input::SpliceRange {
            chunk_rows: c_hi..c_lo,
            feature_rows: f_hi..f_lo,
        }];
        assert!(splice_vision_rows(&mut embeds, &vis, &inverted_both, 4).is_err());

        let inverted_feat = [crate::vision_input::SpliceRange {
            chunk_rows: 1..3,
            feature_rows: f_hi..f_lo,
        }];
        assert!(splice_vision_rows(&mut embeds, &vis, &inverted_feat, 4).is_err());

        // Non-empty splices with empty merged_vision error.
        assert!(splice_vision_rows(&mut embeds, &[], &valid_splices, 4).is_err());

        // Non-finite values (NaN and Inf) in merged_vision error.
        let mut nan_vis = vis;
        nan_vis[3] = bf16::NAN;
        assert!(splice_vision_rows(&mut embeds, &nan_vis, &valid_splices, 4).is_err());
        let mut inf_vis = vis;
        inf_vis[0] = bf16::INFINITY;
        assert!(splice_vision_rows(&mut embeds, &inf_vis, &valid_splices, 4).is_err());

        // Conditioner input validation: prompt_rows mismatch, deepstack overflow, and text-only deepstack.
        let plan_5 = PositionPlan::text(5, 5)?;
        let mut text_embeds = [bf16::ONE; 3 * 4];
        assert!(
            prepare_conditioner_inputs(
                &MultimodalConditionerInput {
                    token_ids: &[1, 2, 3],
                    pos_plan: &plan_5,
                    merged_vision: &[],
                    deepstack: &[],
                },
                &mut text_embeds,
                4,
            )
            .is_err()
        );
        let plan_3 = PositionPlan::text(3, 3)?;
        let too_many_ds = vec![vec![bf16::ONE; 4]; TEXT_ENCODER_LAYER + 1];
        assert!(
            prepare_conditioner_inputs(
                &MultimodalConditionerInput {
                    token_ids: &[1, 2, 3],
                    pos_plan: &plan_3,
                    merged_vision: &[],
                    deepstack: &too_many_ds,
                },
                &mut text_embeds,
                4,
            )
            .is_err()
        );
        let orphan_ds = [vec![bf16::ONE; 4]];
        assert!(
            prepare_conditioner_inputs(
                &MultimodalConditionerInput {
                    token_ids: &[1, 2, 3],
                    pos_plan: &plan_3,
                    merged_vision: &[],
                    deepstack: &orphan_ds,
                },
                &mut text_embeds,
                4,
            )
            .is_err()
        );
        let splices = prepare_conditioner_inputs(
            &MultimodalConditionerInput {
                token_ids: &[1, 2, 3],
                pos_plan: &plan_3,
                merged_vision: &[],
                deepstack: &[],
            },
            &mut text_embeds,
            4,
        )?;
        assert!(splices.is_empty());
        Ok(())
    }

    #[test]
    fn head_chunk_helpers_enforce_exact_divisibility() {
        for heads in [1usize, 3, 6, 7, 12, 13, 15, 32, 42, 56, 64] {
            for rows in [1usize, 128, 129, 256, 512, 513, 2048] {
                let q_hc = qwen_head_chunk(rows, heads);
                assert!(
                    q_hc > 0 && heads.is_multiple_of(q_hc),
                    "qwen_head_chunk({rows}, {heads}) = {q_hc} does not divide {heads}"
                );
                let r_hc = refiner_head_chunk(rows, heads);
                assert!(
                    r_hc > 0 && heads.is_multiple_of(r_hc),
                    "refiner_head_chunk({rows}, {heads}) = {r_hc} does not divide {heads}"
                );
            }
        }
        assert_eq!(qwen_head_chunk(256, 6), 6);
        assert_eq!(qwen_head_chunk(1024, 6), 3);
        assert_eq!(qwen_head_chunk(256, 12), 6);
        assert_eq!(qwen_head_chunk(1024, 12), 4);
        assert_eq!(qwen_head_chunk(256, 15), 5);
        assert_eq!(qwen_head_chunk(1024, 15), 3);
        assert_eq!(qwen_head_chunk(256, 64), 8);
        assert_eq!(qwen_head_chunk(1024, 64), 4);
        assert_eq!(refiner_head_chunk(256, 6), 6);
        assert_eq!(refiner_head_chunk(1024, 6), 2);
        assert_eq!(refiner_head_chunk(256, 12), 6);
        assert_eq!(refiner_head_chunk(1024, 12), 2);
        assert_eq!(refiner_head_chunk(256, 15), 5);
        assert_eq!(refiner_head_chunk(1024, 15), 1);
        assert_eq!(refiner_head_chunk(256, 56), 8);
        assert_eq!(refiner_head_chunk(1024, 56), 2);
        assert_eq!(refiner_head_chunk(256, 42), 7);
    }

    #[test]
    fn qwen_layer_bytes_widens_u32_and_checks_u64_and_disk_layers_counts_pageable() -> Result<()> {
        fn make_spec(
            hidden: u32,
            q_width: u32,
            kv_heads: u32,
            head_dim: u32,
            intermediate: u32,
        ) -> ModelSpec {
            ModelSpec {
                abi_version: 1,
                architecture: Architecture::Qwen3Vl,
                hidden,
                intermediate,
                vocab: 1024,
                q_heads: 64,
                kv_heads,
                head_dim,
                q_width,
                max_position: 4096,
                rms_eps: 1e-6,
                rope_theta: 1_000_000.0,
                rotary_dim: head_dim,
                linear_format: crate::model_spec::LinearFormat::Bf16,
                expert_format: None,
                eos: vec![0],
                layers: Vec::new(),
                moe: None,
                gdn: None,
                glm5_next: None,
                deepseek_v41: None,
                logit_softcap: None,
                per_layer_input: None,
                canvas_length: None,
                diffusion: None,
                mtp_layers: 0,
                vision: None,
                audio: None,
            }
        }

        // Production Qwen3-VL-32B layer bytes.
        let prod = make_spec(5120, 8192, 8, 128, 25600);
        assert_eq!(qwen_layer_bytes(&prod)?, 975_196_672);

        // kv_heads * head_dim exceeds u32::MAX (10^10 > 2^32 - 1) and fits in u64.
        let wide_u32 = make_spec(2, 0, 100_000, 100_000, 0);
        assert_eq!(qwen_layer_bytes(&wide_u32)?, 80_000_400_008);

        // True u64 overflow returns an error.
        let overflow_u64 = make_spec(u32::MAX, 0, u32::MAX, u32::MAX, 0);
        assert!(qwen_layer_bytes(&overflow_u64).is_err());

        // When has_pinned_host == false, PageableHostStreamed layers stream from mmap and count in disk_layers.
        let gib = 1024 * 1024 * 1024u64;
        let layer_bytes = qwen_layer_bytes(&prod)?;
        let no_pinned_ample = TpuTopology {
            chip_kind: "TPU test".into(),
            hbm_limit_bytes: 32 * gib,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: 160 * gib,
            has_pinned_host: false,
            h2d_bytes_per_s: None,
        };
        let placements =
            derive_conditioner_host_placements(&no_pinned_ample, layer_bytes, TEXT_ENCODER_LAYER)?;
        assert!(
            placements
                .iter()
                .all(|&p| p == BlockPlacement::PageableHostStreamed)
        );
        let (pinned, disk) = conditioner_layer_counts(&placements);
        assert_eq!(pinned, 0);
        assert_eq!(disk, TEXT_ENCODER_LAYER);

        let no_pinned_tight = TpuTopology {
            host_available_bytes: 16 * gib,
            ..no_pinned_ample
        };
        let mixed =
            derive_conditioner_host_placements(&no_pinned_tight, layer_bytes, TEXT_ENCODER_LAYER)?;
        let (mixed_pinned, mixed_disk) = conditioner_layer_counts(&mixed);
        assert_eq!(mixed_pinned, 0);
        assert_eq!(mixed_disk, TEXT_ENCODER_LAYER);
        Ok(())
    }

    #[test]
    fn image_dit_plan_accounts_for_refined_text_and_refiner_staging_slot() -> Result<()> {
        let spec = ImageSpec {
            heads: 56,
            head_dim: 128,
            hidden: 5376,
            layers: 50,
            refiner_layers: 2,
            ffn: 14336,
            in_channels: 24,
            patch: [1, 2, 2],
            text_dim: 5120,
            freq_dim: 256,
            time_hidden: 5376,
            time_dim: 2688,
            rope_freq_dim: 16,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
            pdd_heads: 6,
        };
        let gib = 1024 * 1024 * 1024u64;
        let mib = 1024 * 1024u64;
        let active_block = active_dit_block_bytes(&spec);
        let non_weight = 512 * mib;
        let compiled_peak = active_block + non_weight;
        let (text_rows, total_rows, adaln_pairs) = (1024usize, 4096usize, 14usize);
        let refined_text_bytes = (text_rows * spec.hidden * 2) as u64;
        let base_ws = (spec.layers * adaln_pairs * 6 * spec.hidden * 2) as u64
            + DIT_ACTIVE_BLOCK_BYTES_HEADROOM
            + (total_rows * spec.hidden * 4) as u64
            + refined_text_bytes
            + non_weight;

        // Streamed v5e1 plan includes refined_text_bytes without double-charging refiner staging.
        let v5e1 = TpuTopology {
            chip_kind: "TPU v5 lite".into(),
            hbm_limit_bytes: 16 * gib,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: 64 * gib,
            has_pinned_host: true,
            h2d_bytes_per_s: None,
        };
        let streamed = derive_image_dit_plan(
            &v5e1,
            &spec,
            (text_rows, total_rows, adaln_pairs),
            active_block,
            compiled_peak,
        )?;
        assert_eq!(streamed.prefetch_depth, 2);
        assert_eq!(streamed.exec_workspace_bytes, base_ws);

        // Tight all-resident boundary (50 blocks fit without refiner slot, fail with 770.7 MB slot) spills.
        let target_usable = base_ws + 50 * active_block + 128 * mib;
        let tight_all_res = TpuTopology {
            chip_kind: "TPU large".into(),
            hbm_limit_bytes: 64 * gib,
            hbm_baseline_used_bytes: 60 * gib - target_usable,
            host_available_bytes: 64 * gib,
            has_pinned_host: true,
            h2d_bytes_per_s: None,
        };
        let spilled = derive_image_dit_plan(
            &tight_all_res,
            &spec,
            (text_rows, total_rows, adaln_pairs),
            active_block,
            compiled_peak,
        )?;
        assert!(spilled.prefetch_depth >= 1);
        assert!(spilled.count(BlockPlacement::HbmResident) < 50);
        assert_eq!(spilled.exec_workspace_bytes, base_ws);
        assert!(spilled.hbm_peak_accounted_bytes() <= spilled.usable_hbm_bytes);

        // Ample 64 GiB HBM keeps all 50 blocks resident with prefetch_depth==0 and accounts for refiner slot.
        let ample = TpuTopology {
            hbm_baseline_used_bytes: 0,
            ..tight_all_res
        };
        let all_res = derive_image_dit_plan(
            &ample,
            &spec,
            (text_rows, total_rows, adaln_pairs),
            active_block,
            compiled_peak,
        )?;
        assert_eq!(all_res.prefetch_depth, 0);
        assert_eq!(all_res.count(BlockPlacement::HbmResident), 50);
        assert_eq!(all_res.exec_workspace_bytes, base_ws + active_block);
        assert!(all_res.hbm_peak_accounted_bytes() <= all_res.usable_hbm_bytes);
        Ok(())
    }
}
