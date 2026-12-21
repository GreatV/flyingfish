//! MiniMax-H3 36-layer 3D ViT video VAE decoder on TPU.

#[cfg(test)]
use super::minimax_h3::stitch_tiles_bf16;
use super::{
    TpuBuffer, TpuDevice, TpuEvent, TpuExecutable,
    dit_block::{PrefetchStep, plan_prefetch_schedule, prefetch_mmap_slice},
    hlo::{
        VaeBlockHloSpec, VaePostHloSpec, VaePreHloSpec, emit_h3_image_vae_block,
        emit_h3_image_vae_post, emit_h3_image_vae_pre, emit_h3_vae_block_qtiled,
    },
    pjrt::{HostSemantics, MemoryKindInfo},
    plan::{BlockPlacement, ModelFootprint, TpuPlacementPlan, TpuTopology},
};
use crate::format::checkpoint::MappedCheckpoint;
use crate::models::minimax_h3::DecodePlan;
use crate::models::minimax_h3::VAE_PIXEL_MEAN;
use crate::models::minimax_h3::VAE_PIXEL_STD;
use crate::models::minimax_h3::VaeSpec;
use crate::models::minimax_h3::VaeTiles;
use anyhow::{Context, Result, ensure};
use half::bf16;
use safetensors::Dtype;
use serde::Serialize;
use std::{path::Path, time::Instant};

const MIB: u64 = 1024 * 1024;
#[cfg(test)]
const GIB: u64 = 1024 * MIB;
const MAX_VMEM_SCORE_TILE_BYTES: usize = 14 * 1024 * 1024;
const MIN_Q_TILE: usize = 64;
const PARALLEL_FINITE_MIN_ELEMS: usize = 524_288;
const PARALLEL_NARROW_MIN_ELEMS: usize = 65_536;
const VIDEO_RGB8_PARALLEL_MIN_PLANE: usize = 262_144;
const VIDEO_VAE_BLOCK_SUFFIXES: [&str; 16] = [
    "norm1.weight",
    "attn.to_q.weight",
    "attn.to_q.bias",
    "attn.to_k.weight",
    "attn.to_k.bias",
    "attn.to_v.weight",
    "attn.to_v.bias",
    "attn.to_out.0.weight",
    "attn.to_out.0.bias",
    "scale1",
    "norm2.weight",
    "ff.net.0.proj.weight",
    "ff.net.0.proj.bias",
    "ff.net.2.weight",
    "ff.net.2.bias",
    "scale2",
];

/// Setup options controlling HBM reservation for [`TpuVideoVae::load`].
#[derive(Clone, Debug, Default)]
pub struct VideoVaeLoadOptions {
    /// Additional HBM bytes reserved by peer stages (for example DiT + Audio VAE in a resident session).
    pub reserved_hbm_bytes: u64,
}

/// Test-only setup controls for [`TpuVideoVae::load_with_controls`].
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct VideoVaeLoadControls {
    pub reserved_hbm_bytes: u64,
    pub use_qtiled_attention: bool,
    pub force_hbm_block_cap: Option<usize>,
}

#[cfg(test)]
impl Default for VideoVaeLoadControls {
    fn default() -> Self {
        Self {
            reserved_hbm_bytes: 0,
            use_qtiled_attention: true,
            force_hbm_block_cap: None,
        }
    }
}

/// Per-decode discriminating gate controls for [`TpuVideoVae::decode_with_controls`].
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct VideoVaeDecodeOptions {
    /// Swaps `(h, w)` coordinates in 3D partial RoPE as a discriminating gate control.
    pub transpose_rope_hw: bool,
    /// Skips the 5-frame BF16 temporal cross-fade between clips as a discriminating gate control.
    pub disable_temporal_blend: bool,
    /// Reverses spatial tile stitch overlap weights `a*(p/N) + b*(1-p/N)` as a discriminating gate control.
    pub reverse_spatial_stitch: bool,
}

/// Per-decode execution telemetry and placement accounting for [`TpuVideoVae`].
#[derive(Clone, Debug, Serialize)]
pub struct VideoVaeDecodeReport {
    pub latent_shape: [usize; 3],
    pub output_frames: usize,
    pub canvas_extent: [usize; 2],
    pub chunks: usize,
    pub tile_count: usize,
    pub tile_batch: usize,
    pub qtiled_attention: bool,
    pub head_chunk: usize,
    pub q_tile: usize,
    pub live_plan: TpuPlacementPlan,
    pub runtime_weight_bytes: u64,
    pub load_weights_ms: f64,
    pub load_compile_ms: f64,
    pub exec_ms: f64,
    pub cpu_stitch_ms: f64,
    pub hbm_before_bytes: i64,
    pub hbm_after_drop_bytes: i64,
    pub elapsed_ms: f64,
}

struct VideoVaeBlockBuffers {
    norm1_w: TpuBuffer,
    wq: TpuBuffer,
    bq: TpuBuffer,
    wk: TpuBuffer,
    bk: TpuBuffer,
    wv: TpuBuffer,
    bv: TpuBuffer,
    wout: TpuBuffer,
    bout: TpuBuffer,
    scale1: TpuBuffer,
    norm2_w: TpuBuffer,
    wff0: TpuBuffer,
    bff0: TpuBuffer,
    wff2: TpuBuffer,
    bff2: TpuBuffer,
    scale2: TpuBuffer,
}

impl VideoVaeBlockBuffers {
    fn as_args<'a>(&'a self, x: &'a TpuBuffer, rotary: &'a TpuBuffer) -> [&'a TpuBuffer; 18] {
        [
            x,
            rotary,
            &self.norm1_w,
            &self.wq,
            &self.bq,
            &self.wk,
            &self.bk,
            &self.wv,
            &self.bv,
            &self.wout,
            &self.bout,
            &self.scale1,
            &self.norm2_w,
            &self.wff0,
            &self.bff0,
            &self.wff2,
            &self.bff2,
            &self.scale2,
        ]
    }

    fn copy_to_hbm_async(&self, dev: &TpuDevice) -> Result<Self> {
        Ok(Self {
            norm1_w: dev.copy_buffer_to_default_hbm_async(&self.norm1_w)?,
            wq: dev.copy_buffer_to_default_hbm_async(&self.wq)?,
            bq: dev.copy_buffer_to_default_hbm_async(&self.bq)?,
            wk: dev.copy_buffer_to_default_hbm_async(&self.wk)?,
            bk: dev.copy_buffer_to_default_hbm_async(&self.bk)?,
            wv: dev.copy_buffer_to_default_hbm_async(&self.wv)?,
            bv: dev.copy_buffer_to_default_hbm_async(&self.bv)?,
            wout: dev.copy_buffer_to_default_hbm_async(&self.wout)?,
            bout: dev.copy_buffer_to_default_hbm_async(&self.bout)?,
            scale1: dev.copy_buffer_to_default_hbm_async(&self.scale1)?,
            norm2_w: dev.copy_buffer_to_default_hbm_async(&self.norm2_w)?,
            wff0: dev.copy_buffer_to_default_hbm_async(&self.wff0)?,
            bff0: dev.copy_buffer_to_default_hbm_async(&self.bff0)?,
            wff2: dev.copy_buffer_to_default_hbm_async(&self.wff2)?,
            bff2: dev.copy_buffer_to_default_hbm_async(&self.bff2)?,
            scale2: dev.copy_buffer_to_default_hbm_async(&self.scale2)?,
        })
    }

    fn await_ready(&self) -> Result<()> {
        for buf in [
            &self.norm1_w,
            &self.wq,
            &self.bq,
            &self.wk,
            &self.bk,
            &self.wv,
            &self.bv,
            &self.wout,
            &self.bout,
            &self.scale1,
            &self.norm2_w,
            &self.wff0,
            &self.bff0,
            &self.wff2,
            &self.bff2,
            &self.scale2,
        ] {
            buf.await_ready()?;
        }
        Ok(())
    }
}

enum PlacedVideoVaeBlock {
    Hbm(VideoVaeBlockBuffers),
    PinnedHost(VideoVaeBlockBuffers),
    DiskStreamed { layer: usize },
}

struct VideoVaeFixedWeights {
    post_quant_w: TpuBuffer,
    post_quant_b: TpuBuffer,
    proj_in_w: TpuBuffer,
    proj_in_b: TpuBuffer,
    register_tokens: TpuBuffer,
    norm_out_w: TpuBuffer,
    norm_out_b: TpuBuffer,
    proj_out_w: TpuBuffer,
    proj_out_b: TpuBuffer,
    rotary_hbm: TpuBuffer,
}

impl VideoVaeFixedWeights {
    fn await_ready(&self) -> Result<()> {
        for buf in [
            &self.post_quant_w,
            &self.post_quant_b,
            &self.proj_in_w,
            &self.proj_in_b,
            &self.register_tokens,
            &self.norm_out_w,
            &self.norm_out_b,
            &self.proj_out_w,
            &self.proj_out_b,
            &self.rotary_hbm,
        ] {
            buf.await_ready()?;
        }
        Ok(())
    }
}

pub(super) struct PendingExec {
    // Field order: dropped before `held_input` so PJRT finishes reading the input buffer first.
    event: TpuEvent,
    held_input: TpuBuffer,
    label: &'static str,
    layer: Option<usize>,
}

impl PendingExec {
    pub(super) fn new(
        event: TpuEvent,
        held_input: TpuBuffer,
        label: &'static str,
        layer: Option<usize>,
    ) -> Self {
        Self {
            event,
            held_input,
            label,
            layer,
        }
    }

    pub(super) fn wait(self) -> Result<()> {
        let Self {
            event,
            held_input,
            label,
            layer,
        } = self;
        let res = match layer {
            Some(l) => event
                .wait()
                .with_context(|| format!("{label} block {l} execute")),
            None => event.wait().with_context(|| format!("{label} execute")),
        };
        drop(held_input);
        res
    }
}

/// Resident TPU 36-layer 3D video VAE decoder compiled once for a `(model, spatial_latent)` pair.
pub struct TpuVideoVae {
    spec: VaeSpec,
    ckpt: MappedCheckpoint,
    spatial_latent: [usize; 2],
    canvas_extent: [usize; 2],
    tiles: VaeTiles,
    stitch_plan: SpatialStitchPlan,
    tile_lf: usize,
    tile_lh: usize,
    tile_lw: usize,
    patches: usize,
    tokens: usize,
    tile_count: usize,
    tile_batch: usize,
    patch_w: usize,
    qtiled_attention: bool,
    head_chunk: usize,
    q_tile: usize,
    origins: Vec<(usize, usize)>,
    live_plan: TpuPlacementPlan,
    schedule: Vec<PrefetchStep>,
    fixed: VideoVaeFixedWeights,
    blocks: Vec<PlacedVideoVaeBlock>,
    runtime_weight_bytes: u64,
    pre_exec: TpuExecutable,
    block_exec: TpuExecutable,
    post_exec: TpuExecutable,
    load_weights_ms: f64,
    load_compile_ms: f64,
}

impl TpuVideoVae {
    /// Derives tile batching and per-block placement from sensed TPU topology, compiles once, and loads weights.
    pub fn load(
        dev: &TpuDevice,
        model: &Path,
        spatial_latent: [usize; 2],
        opts: &VideoVaeLoadOptions,
    ) -> Result<Self> {
        #[cfg(not(test))]
        {
            Self::load_inner(dev, model, spatial_latent, opts.reserved_hbm_bytes)
        }
        #[cfg(test)]
        {
            Self::load_with_controls(
                dev,
                model,
                spatial_latent,
                &VideoVaeLoadControls {
                    reserved_hbm_bytes: opts.reserved_hbm_bytes,
                    ..VideoVaeLoadControls::default()
                },
            )
        }
    }

    #[cfg(test)]
    pub(crate) fn load_with_controls(
        dev: &TpuDevice,
        model: &Path,
        spatial_latent: [usize; 2],
        controls: &VideoVaeLoadControls,
    ) -> Result<Self> {
        Self::load_inner(
            dev,
            model,
            spatial_latent,
            controls.reserved_hbm_bytes,
            controls,
        )
    }

    fn load_inner(
        dev: &TpuDevice,
        model: &Path,
        spatial_latent: [usize; 2],
        reserved_hbm_bytes: u64,
        #[cfg(test)] controls: &VideoVaeLoadControls,
    ) -> Result<Self> {
        let [latent_h, latent_w] = spatial_latent;
        ensure!(
            latent_h > 0 && latent_w > 0,
            "video VAE spatial latent extent must be positive: {spatial_latent:?}"
        );
        let spec = VaeSpec::read(model)?;
        let canvas_h = latent_h
            .checked_mul(spec.spatial_ratio)
            .context("video VAE canvas_h overflow")?;
        let canvas_w = latent_w
            .checked_mul(spec.spatial_ratio)
            .context("video VAE canvas_w overflow")?;
        let tiles = VaeTiles::released(&spec, canvas_h, canvas_w)?;
        let stitch_plan = SpatialStitchPlan::new(&tiles, [canvas_h, canvas_w])?;
        let tile_lf = spec
            .chunk_latents()
            .checked_add(spec.overlap_latents())
            .context("video VAE tile_lf overflow")?;
        let tile_lh = tiles.height / spec.spatial_ratio;
        let tile_lw = tiles.width / spec.spatial_ratio;
        let patches = tile_lf
            .checked_mul(tile_lh)
            .and_then(|n| n.checked_mul(tile_lw))
            .context("video VAE patch count overflow")?;
        let tokens = patches
            .checked_add(spec.registers)
            .and_then(|n| n.checked_add(1))
            .context("video VAE token count overflow")?;
        let tile_count = tiles.count();
        let patch_w = spec.patch_width();

        let vae_dir = model.join("vae");
        let ckpt = MappedCheckpoint::open_component(&vae_dir, "diffusion_pytorch_model")?;
        let _manifest = ckpt.minimax_h3_vae_manifest(&spec)?;

        let mut topology = TpuTopology::detect(dev, None)?;
        topology.hbm_baseline_used_bytes = topology
            .hbm_baseline_used_bytes
            .saturating_add(reserved_hbm_bytes);
        let usable_hbm = topology.usable_hbm_bytes();
        let block_bytes = video_vae_block_runtime_bytes(&spec);
        let fixed_bytes = video_vae_fixed_runtime_bytes(&spec, tokens);
        let total_weight_bytes = block_bytes
            .checked_mul(spec.layers as u64)
            .and_then(|v| fixed_bytes.checked_add(v))
            .context("video VAE total weight bytes overflow")?;

        #[cfg(not(test))]
        let (tile_batch, head_chunk, q_tile) = {
            let tb = select_tile_batch(
                &spec,
                tile_count,
                usable_hbm,
                total_weight_bytes,
                tokens,
                true,
            );
            let (hc, qt) = if tokens > 256 {
                select_qtiled_params(tb, tokens, spec.heads)
            } else {
                (spec.heads, 0)
            };
            (tb, hc, qt)
        };
        #[cfg(test)]
        let (tile_batch, head_chunk, q_tile) = {
            let tb = select_tile_batch(
                &spec,
                tile_count,
                usable_hbm,
                total_weight_bytes,
                tokens,
                controls.use_qtiled_attention,
            );
            let (hc, qt) = if controls.use_qtiled_attention && tokens > 256 {
                select_qtiled_params(tb, tokens, spec.heads)
            } else {
                (spec.heads, 0)
            };
            (tb, hc, qt)
        };
        let qtiled_attention = q_tile > 0;

        let t_compile = Instant::now();
        let pre_exec = dev.compile_mlir(&emit_h3_image_vae_pre(&VaePreHloSpec {
            batch: tile_batch,
            patches,
            latent_channels: spec.latent_channels,
            dim: spec.dim,
            registers: spec.registers,
        })?)?;
        let block_spec = VaeBlockHloSpec {
            batch: tile_batch,
            tokens,
            dim: spec.dim,
            heads: spec.heads,
            head_dim: spec.head_dim,
            ffn: spec.ffn,
            rotary_dim: spec.rope_dims,
            norm_eps: spec.norm_eps,
        };
        let block_mlir = if qtiled_attention {
            emit_h3_vae_block_qtiled(&block_spec, head_chunk, q_tile)?
        } else {
            emit_h3_image_vae_block(&block_spec)?
        };
        let block_exec = dev.compile_mlir(&block_mlir)?;
        let post_exec = dev.compile_mlir(&emit_h3_image_vae_post(&VaePostHloSpec {
            batch: tile_batch,
            tokens,
            num_patches: patches,
            dim: spec.dim,
            patch_width: patch_w,
            norm_eps: spec.norm_eps,
        })?)?;
        let load_compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

        let pre_weight_bytes = video_vae_pre_weight_bytes(&spec)?;
        let post_weight_bytes = video_vae_post_weight_bytes(&spec, patch_w)?;
        let pre_peak = pre_exec.compiled_peak_bytes(pre_weight_bytes, "video VAE pre")?;
        let block_peak = block_exec.compiled_peak_bytes(block_bytes, "video VAE block")?;
        let post_peak = post_exec.compiled_peak_bytes(post_weight_bytes, "video VAE post")?;
        let stream_bytes = tile_batch
            .checked_mul(tokens)
            .and_then(|n| n.checked_mul(spec.dim))
            .and_then(|n| n.checked_mul(4))
            .context("video VAE stream buffer bytes overflow")?;
        let post_bytes = tile_batch
            .checked_mul(patches)
            .and_then(|n| n.checked_mul(patch_w))
            .and_then(|n| n.checked_mul(2))
            .context("video VAE post buffer bytes overflow")?;
        let z_bytes = tile_batch
            .checked_mul(patches)
            .and_then(|n| n.checked_mul(spec.latent_channels))
            .and_then(|n| n.checked_mul(2))
            .context("video VAE z_batch bytes overflow")?;
        let stream_buf_bytes =
            u64::try_from(stream_bytes).context("video VAE stream buffer bytes overflow u64")?;
        let post_buf_bytes =
            u64::try_from(post_bytes).context("video VAE post buffer bytes overflow u64")?;
        let z_buf_bytes = u64::try_from(z_bytes).context("video VAE z_batch bytes overflow u64")?;
        let live_act_hbm_bytes = stream_buf_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(stream_buf_bytes.max(post_buf_bytes).max(z_buf_bytes)))
            .context("video VAE live activation HBM bytes overflow")?;
        let footprint = build_video_vae_footprint(
            spec.layers,
            fixed_bytes,
            live_act_hbm_bytes,
            &VideoVaeExecutablePeaks {
                pre_peak_bytes: pre_peak,
                pre_weight_bytes,
                block_peak_bytes: block_peak,
                block_weight_bytes: block_bytes,
                post_peak_bytes: post_peak,
                post_weight_bytes,
            },
        )?;
        #[cfg(not(test))]
        let plan_topology = topology.clone();
        #[cfg(test)]
        let plan_topology = match controls.force_hbm_block_cap {
            Some(cap) => {
                ensure!(
                    cap < spec.layers,
                    "force_hbm_block_cap {cap} must be < layers ({})",
                    spec.layers
                );
                let non_weight = footprint
                    .compiled_block_peak_bytes
                    .saturating_sub(footprint.compiled_block_weight_arg_bytes);
                let exec_ws = footprint
                    .persistent_hbm_bytes
                    .checked_add(non_weight)
                    .context("video VAE force_hbm_block_cap exec_ws overflow")?;
                let staging = block_bytes
                    .checked_mul(2)
                    .context("video VAE force_hbm_block_cap staging overflow")?;
                let cap_bytes = (cap as u64)
                    .checked_mul(block_bytes)
                    .context("video VAE force_hbm_block_cap cap bytes overflow")?;
                let target_usable = exec_ws
                    .checked_add(staging)
                    .and_then(|v| v.checked_add(cap_bytes))
                    .context("video VAE force_hbm_block_cap target_usable overflow")?;
                let capped_limit = hbm_limit_for_usable(
                    target_usable,
                    topology.hbm_baseline_used_bytes,
                    topology.hbm_limit_bytes,
                );
                TpuTopology {
                    hbm_limit_bytes: capped_limit,
                    ..topology.clone()
                }
            }
            None => topology.clone(),
        };
        let live_plan = TpuPlacementPlan::derive(&plan_topology, &footprint)?;
        let schedule = plan_prefetch_schedule(&live_plan.blocks, live_plan.prefetch_depth)?;

        let t_weights = Instant::now();
        for (lookahead, &placement) in live_plan.blocks.iter().enumerate().take(2) {
            if matches!(
                placement,
                BlockPlacement::HbmResident | BlockPlacement::PinnedHostStreamed
            ) {
                prefetch_video_vae_block_mmap(&ckpt, lookahead);
            }
        }
        let fixed = load_fixed_weights(
            dev,
            &ckpt,
            &spec,
            patch_w,
            (tile_lf, tile_lh, tile_lw),
            tokens,
        )?;
        let pinned_mem = dev.pinned_host_memory();
        let mut blocks = Vec::with_capacity(spec.layers);
        for (layer, &placement) in live_plan.blocks.iter().enumerate() {
            if let Some(&next_placement) = live_plan.blocks.get(layer + 2)
                && matches!(
                    next_placement,
                    BlockPlacement::HbmResident | BlockPlacement::PinnedHostStreamed
                )
            {
                prefetch_video_vae_block_mmap(&ckpt, layer + 2);
            }
            match placement {
                BlockPlacement::HbmResident => {
                    blocks.push(PlacedVideoVaeBlock::Hbm(load_block_buffers(
                        dev, &ckpt, &spec, layer, None,
                    )?));
                }
                BlockPlacement::PinnedHostStreamed => {
                    let target =
                        pinned_mem.context("plan chose PinnedHostStreamed without pinned_host")?;
                    blocks.push(PlacedVideoVaeBlock::PinnedHost(load_block_buffers(
                        dev,
                        &ckpt,
                        &spec,
                        layer,
                        Some(target),
                    )?));
                }
                BlockPlacement::PageableHostStreamed | BlockPlacement::DiskStreamed => {
                    blocks.push(PlacedVideoVaeBlock::DiskStreamed { layer });
                }
            }
        }
        fixed
            .await_ready()
            .context("await video VAE fixed weights")?;
        for (layer, placed) in blocks.iter().enumerate() {
            match placed {
                PlacedVideoVaeBlock::Hbm(bufs) | PlacedVideoVaeBlock::PinnedHost(bufs) => {
                    bufs.await_ready()
                        .with_context(|| format!("await video VAE block {layer}"))?;
                }
                PlacedVideoVaeBlock::DiskStreamed { .. } => {}
            }
        }
        let load_weights_ms = t_weights.elapsed().as_secs_f64() * 1e3;

        let mut origins = Vec::with_capacity(tile_count);
        for &ry in &tiles.rows.0 {
            for &cx in &tiles.cols.0 {
                origins.push((ry / spec.spatial_ratio, cx / spec.spatial_ratio));
            }
        }

        Ok(Self {
            spec,
            ckpt,
            spatial_latent,
            canvas_extent: [canvas_h, canvas_w],
            tiles,
            stitch_plan,
            tile_lf,
            tile_lh,
            tile_lw,
            patches,
            tokens,
            tile_count,
            tile_batch,
            patch_w,
            qtiled_attention,
            head_chunk,
            q_tile,
            origins,
            live_plan,
            schedule,
            fixed,
            blocks,
            runtime_weight_bytes: total_weight_bytes,
            pre_exec,
            block_exec,
            post_exec,
            load_weights_ms,
            load_compile_ms,
        })
    }

    pub fn spec(&self) -> &VaeSpec {
        &self.spec
    }

    pub fn live_plan(&self) -> &TpuPlacementPlan {
        &self.live_plan
    }

    pub fn tile_batch(&self) -> usize {
        self.tile_batch
    }

    pub fn runtime_weight_bytes(&self) -> u64 {
        self.runtime_weight_bytes
    }

    /// Decodes denormalized F32 NCTHW latents `[24, latent_frames, latent_h, latent_w]`
    /// to ImageNet-normalized BF16 `[3, output_frames, canvas_h, canvas_w]` matching
    /// `AutoencoderKLMiniMaxH3.decode` (BF16 spatial tile stitch and BF16 5-frame temporal cross-fade).
    pub fn decode(
        &self,
        dev: &TpuDevice,
        denorm_ncthw: &[f32],
        latent_frames: usize,
    ) -> Result<(Vec<bf16>, VideoVaeDecodeReport)> {
        #[cfg(not(test))]
        {
            self.decode_inner(dev, denorm_ncthw, latent_frames)
        }
        #[cfg(test)]
        {
            self.decode_with_controls(
                dev,
                denorm_ncthw,
                latent_frames,
                &VideoVaeDecodeOptions::default(),
            )
        }
    }

    #[cfg(test)]
    pub(crate) fn decode_with_controls(
        &self,
        dev: &TpuDevice,
        denorm_ncthw: &[f32],
        latent_frames: usize,
        opts: &VideoVaeDecodeOptions,
    ) -> Result<(Vec<bf16>, VideoVaeDecodeReport)> {
        self.decode_inner(dev, denorm_ncthw, latent_frames, opts)
    }

    fn decode_inner(
        &self,
        dev: &TpuDevice,
        denorm_ncthw: &[f32],
        latent_frames: usize,
        #[cfg(test)] opts: &VideoVaeDecodeOptions,
    ) -> Result<(Vec<bf16>, VideoVaeDecodeReport)> {
        let t0 = Instant::now();
        let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
        let [latent_h, latent_w] = self.spatial_latent;
        let [canvas_h, canvas_w] = self.canvas_extent;
        let c_lat = self.spec.latent_channels;
        let expected_in = c_lat
            .checked_mul(latent_frames)
            .and_then(|n| n.checked_mul(latent_h))
            .and_then(|n| n.checked_mul(latent_w))
            .context("video VAE latent extent overflow")?;
        ensure!(
            denorm_ncthw.len() == expected_in,
            "video VAE latent len {} != expected {expected_in}",
            denorm_ncthw.len()
        );
        ensure!(
            denorm_ncthw.iter().all(|v| v.is_finite()),
            "video VAE latent contains non-finite value"
        );

        let plan = DecodePlan::new(&self.spec, latent_frames)?;
        let chunk = self.spec.chunk_latents();
        let tr = self.spec.temporal_ratio;
        let clip_frames = self
            .tile_lf
            .checked_mul(tr)
            .context("video VAE clip_frames overflow")?;
        let pre = self.spec.frame_pre_padding();
        let fade = self.spec.frame_overlap();
        let lead = chunk
            .checked_mul(tr)
            .context("video VAE lead frames overflow")?;
        let kept = lead
            .checked_sub(pre)
            .context("video VAE pre padding exceeds lead frames")?;
        let tail = clip_frames
            .checked_sub(lead)
            .and_then(|n| n.checked_sub(pre))
            .context("video VAE clip_frames smaller than lead + pre")?;
        let has_token_drop = self.spec.token_drop > 0;
        let total_before_trim = plan
            .chunks
            .checked_mul(kept)
            .and_then(|n| n.checked_add(if has_token_drop { tail } else { 0 }))
            .context("video VAE total_before_trim overflow")?;
        ensure!(
            (1..=total_before_trim).contains(&plan.frames),
            "video VAE plan.frames {} outside 1..={total_before_trim}",
            plan.frames
        );
        ensure!(
            fade <= kept && fade <= tail,
            "video VAE temporal fade {fade} exceeds kept {kept} or tail {tail}"
        );

        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        #[cfg(not(test))]
        let (rotary_hbm, mut exec_ms) = (&self.fixed.rotary_hbm, 0.0f64);
        #[cfg(test)]
        let (transposed_rotary, mut exec_ms) = if opts.transpose_rope_hw {
            let t_rot = Instant::now();
            let rotary = vae_3d_rotary_table_with_transpose(
                &self.spec,
                (self.tile_lf, self.tile_lh, self.tile_lw),
                true,
            )?;
            let buf = dev.upload_bf16(
                &rotary,
                &[self.tokens as i64, self.spec.rope_dims as i64],
                sem,
            )?;
            (Some(buf), t_rot.elapsed().as_secs_f64() * 1e3)
        } else {
            (None, 0.0f64)
        };
        #[cfg(test)]
        let rotary_hbm = transposed_rotary.as_ref().unwrap_or(&self.fixed.rotary_hbm);
        #[cfg(not(test))]
        let active_stitch_plan = &self.stitch_plan;
        #[cfg(test)]
        let reversed_stitch_plan = if opts.reverse_spatial_stitch {
            Some(SpatialStitchPlan::new_reversed(
                &self.tiles,
                self.canvas_extent,
            )?)
        } else {
            None
        };
        #[cfg(test)]
        let active_stitch_plan = reversed_stitch_plan.as_ref().unwrap_or(&self.stitch_plan);
        let mut cpu_stitch_ms = 0.0f64;

        let channels = self.spec.out_channels;
        let planes_per_clip = channels
            .checked_mul(clip_frames)
            .context("video VAE planes_per_clip overflow")?;
        let tile_plane = self
            .tiles
            .height
            .checked_mul(self.tiles.width)
            .context("video VAE tile_plane overflow")?;
        let tile_elems = planes_per_clip
            .checked_mul(tile_plane)
            .context("video VAE tile_elems overflow")?;
        let canvas_plane = canvas_h
            .checked_mul(canvas_w)
            .context("video VAE canvas_plane overflow")?;
        let stream_bytes = self
            .tile_batch
            .checked_mul(self.tokens)
            .and_then(|n| n.checked_mul(self.spec.dim))
            .and_then(|n| n.checked_mul(4))
            .context("video VAE stream_bytes overflow")?;
        let tile_patch_elems = self
            .patches
            .checked_mul(self.patch_w)
            .context("video VAE tile_patch_elems overflow")?;
        let expected_patch_elems = self
            .tile_batch
            .checked_mul(tile_patch_elems)
            .context("video VAE post_exec elements overflow")?;
        let post_bytes = expected_patch_elems
            .checked_mul(2)
            .context("video VAE post_bytes overflow")?;
        let tile_z_elems = self
            .patches
            .checked_mul(c_lat)
            .context("video VAE tile_z_elems overflow")?;
        let z_batch_len = self
            .tile_batch
            .checked_mul(tile_z_elems)
            .context("video VAE z_batch length overflow")?;
        let raw_tiles_len = self
            .tile_count
            .checked_mul(tile_elems)
            .context("video VAE raw_tiles length overflow")?;
        let output_len = channels
            .checked_mul(plan.frames)
            .and_then(|n| n.checked_mul(canvas_plane))
            .context("video VAE output length overflow")?;
        let prev_tail_len = channels
            .checked_mul(tail)
            .and_then(|n| n.checked_mul(canvas_plane))
            .context("video VAE prev_tail length overflow")?;

        let mut z_batch = vec![bf16::ZERO; z_batch_len];
        let mut raw_tiles = vec![bf16::ZERO; raw_tiles_len];
        let mut output = vec![bf16::ZERO; output_len];
        let mut prev_tail = if has_token_drop && plan.chunks > 1 && tail > 0 {
            vec![bf16::ZERO; prev_tail_len]
        } else {
            Vec::new()
        };
        let stitch_ctx = ClipStitchContext {
            plan: active_stitch_plan,
            channels,
            clip_frames,
            tile_plane,
            pre,
            lead,
            kept,
            tail,
            fade,
            out_frames: plan.frames,
            has_token_drop,
        };

        for clip_idx in 0..plan.chunks {
            let t_start = clip_idx
                .checked_mul(chunk)
                .context("video VAE clip t_start overflow")?;
            for chunk_start in (0..self.tile_count).step_by(self.tile_batch) {
                let t_e = Instant::now();
                let active = (self.tile_count - chunk_start).min(self.tile_batch);
                for b in 0..active {
                    let (ly0, lx0) = self.origins[chunk_start + b];
                    let base = b * tile_z_elems;
                    for c in 0..c_lat {
                        let c_base = c * latent_frames;
                        for lt in 0..self.tile_lf {
                            let src_t = (t_start + lt).min(latent_frames - 1);
                            let t_base = (c_base + src_t) * latent_h + ly0;
                            let lt_patch_base = lt * self.tile_lh;
                            for py in 0..self.tile_lh {
                                let src_row_start = (t_base + py) * latent_w + lx0;
                                let src_row =
                                    &denorm_ncthw[src_row_start..src_row_start + self.tile_lw];
                                let mut dst_idx =
                                    base + (lt_patch_base + py) * self.tile_lw * c_lat + c;
                                for &raw in src_row {
                                    let val = bf16::from_f32(raw);
                                    ensure!(val.is_finite(), "video VAE latent overflowed bf16");
                                    z_batch[dst_idx] = val;
                                    dst_idx += c_lat;
                                }
                            }
                        }
                    }
                }
                if active < self.tile_batch {
                    z_batch[active * tile_z_elems..].fill(bf16::ZERO);
                }
                let z_buf = dev.upload_bf16(
                    &z_batch,
                    &[self.tile_batch as i64, self.patches as i64, c_lat as i64],
                    sem,
                )?;
                let (mut pre_outs, pre_ev) = self.pre_exec.execute_async(
                    &[
                        &z_buf,
                        &self.fixed.post_quant_w,
                        &self.fixed.post_quant_b,
                        &self.fixed.proj_in_w,
                        &self.fixed.proj_in_b,
                        &self.fixed.register_tokens,
                    ],
                    &[stream_bytes],
                )?;
                let x0 = pre_outs
                    .pop()
                    .context("video vae_pre returned zero outputs")?;
                let pre_pending = PendingExec::new(pre_ev, z_buf, "video VAE pre", None);

                let (x, mut pending) =
                    self.run_blocks(dev, x0, Some(pre_pending), rotary_hbm, stream_bytes)?;

                let (mut post_outs, post_ev) = self.post_exec.execute_async(
                    &[
                        &x,
                        &self.fixed.norm_out_w,
                        &self.fixed.norm_out_b,
                        &self.fixed.proj_out_w,
                        &self.fixed.proj_out_b,
                    ],
                    &[post_bytes],
                )?;
                if let Some(prev) = pending.take() {
                    prev.wait()?;
                }
                post_ev.wait().context("video VAE post execute")?;
                drop(x);
                let patches_buf = post_outs
                    .pop()
                    .context("video vae_post returned zero outputs")?;
                let patches_bf16 = patches_buf.download_bf16()?;
                drop(patches_buf);
                exec_ms += t_e.elapsed().as_secs_f64() * 1e3;

                let t_unpatch = Instant::now();
                validate_patches_bf16(&patches_bf16, expected_patch_elems)?;
                let batch_src = &patches_bf16[..active * tile_patch_elems];
                let batch_dst =
                    &mut raw_tiles[chunk_start * tile_elems..(chunk_start + active) * tile_elems];
                unpatchify_video_batch_filtered(
                    batch_src,
                    batch_dst,
                    active,
                    (self.tile_lf, self.tile_lh, self.tile_lw),
                    (channels, tr, self.spec.spatial_ratio),
                    (pre, lead, has_token_drop),
                );
                cpu_stitch_ms += t_unpatch.elapsed().as_secs_f64() * 1e3;
            }

            let t_stitch = Instant::now();
            #[cfg(not(test))]
            let do_temporal_blend = has_token_drop && clip_idx > 0 && fade > 0;
            #[cfg(test)]
            let do_temporal_blend =
                has_token_drop && clip_idx > 0 && fade > 0 && !opts.disable_temporal_blend;
            fuse_clip_stitch_and_blend(
                &stitch_ctx,
                ClipStitchStep {
                    clip_idx,
                    chunks: plan.chunks,
                    do_temporal_blend,
                },
                &raw_tiles,
                &mut prev_tail,
                &mut output,
            )?;
            cpu_stitch_ms += t_stitch.elapsed().as_secs_f64() * 1e3;
        }

        check_bf16_slice_finite(&output, "video VAE output")?;
        #[cfg(test)]
        drop(transposed_rotary);
        let hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;

        Ok((
            output,
            VideoVaeDecodeReport {
                latent_shape: [latent_frames, latent_h, latent_w],
                output_frames: plan.frames,
                canvas_extent: [canvas_h, canvas_w],
                chunks: plan.chunks,
                tile_count: self.tile_count,
                tile_batch: self.tile_batch,
                qtiled_attention: self.qtiled_attention,
                head_chunk: self.head_chunk,
                q_tile: self.q_tile,
                live_plan: self.live_plan.clone(),
                runtime_weight_bytes: self.runtime_weight_bytes,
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

    fn stage_block_to_hbm_async(
        &self,
        dev: &TpuDevice,
        layer: usize,
    ) -> Result<VideoVaeBlockBuffers> {
        match &self.blocks[layer] {
            PlacedVideoVaeBlock::PinnedHost(bufs) => bufs.copy_to_hbm_async(dev),
            PlacedVideoVaeBlock::DiskStreamed { layer: disk_layer } => {
                if *disk_layer + 1 < self.spec.layers
                    && matches!(
                        self.blocks[*disk_layer + 1],
                        PlacedVideoVaeBlock::DiskStreamed { .. }
                    )
                {
                    prefetch_video_vae_block_mmap(&self.ckpt, *disk_layer + 1);
                }
                load_block_buffers(dev, &self.ckpt, &self.spec, *disk_layer, None)
            }
            PlacedVideoVaeBlock::Hbm(_) => {
                anyhow::bail!("unexpected stage request for HBM-resident video VAE block {layer}")
            }
        }
    }

    fn run_blocks(
        &self,
        dev: &TpuDevice,
        mut x: TpuBuffer,
        mut pending: Option<PendingExec>,
        rotary_hbm: &TpuBuffer,
        stream_bytes: usize,
    ) -> Result<(TpuBuffer, Option<PendingExec>)> {
        let mut active_slot: Option<(usize, VideoVaeBlockBuffers)> = None;
        let mut prefetched_slot: Option<(usize, VideoVaeBlockBuffers)> = None;

        for step in &self.schedule {
            let layer = step.block;
            if let Some(load_l) = step.load_before {
                ensure!(
                    load_l == layer && active_slot.is_none(),
                    "video VAE prefetch load_before mismatch at layer {layer}"
                );
                let staged = self.stage_block_to_hbm_async(dev, layer)?;
                active_slot = Some((layer, staged));
            } else if step.release_after {
                let (pf_l, staged) = prefetched_slot
                    .take()
                    .with_context(|| format!("missing prefetched video VAE block {layer}"))?;
                ensure!(pf_l == layer, "prefetched block {pf_l} != {layer}");
                active_slot = Some((layer, staged));
            }

            let block_ref: &VideoVaeBlockBuffers = match &self.blocks[layer] {
                PlacedVideoVaeBlock::Hbm(bufs) => bufs,
                PlacedVideoVaeBlock::PinnedHost(_) | PlacedVideoVaeBlock::DiskStreamed { .. } => {
                    let (_, staged) = active_slot
                        .as_ref()
                        .with_context(|| format!("missing staged video VAE block {layer}"))?;
                    staged.await_ready()?;
                    staged
                }
            };

            let args = block_ref.as_args(&x, rotary_hbm);
            let (mut outs, ev) = self.block_exec.execute_async(&args, &[stream_bytes])?;
            if let Some(next_l) = step.prefetch_during {
                ensure!(
                    prefetched_slot.is_none(),
                    "video VAE prefetch slot already occupied before block {next_l}"
                );
                let staged = self.stage_block_to_hbm_async(dev, next_l)?;
                prefetched_slot = Some((next_l, staged));
            }
            if let Some(prev) = pending.take() {
                prev.wait()?;
            }
            if step.release_after {
                ev.wait()
                    .with_context(|| format!("video VAE block {layer} execute"))?;
                drop(x);
                x = outs
                    .pop()
                    .context("video vae_block returned zero outputs")?;
                active_slot = None;
            } else {
                let next_x = outs
                    .pop()
                    .context("video vae_block returned zero outputs")?;
                pending = Some(PendingExec::new(ev, x, "video VAE", Some(layer)));
                x = next_x;
            }
        }
        ensure!(
            active_slot.is_none() && prefetched_slot.is_none(),
            "TpuVideoVae leaked block staging slot"
        );
        Ok((x, pending))
    }
}

mod budget;
mod io;
mod stitch;

use budget::*;
pub use budget::{video_vae_block_runtime_bytes, video_vae_fixed_runtime_bytes};
use io::*;
pub(super) use io::{bf16_as_le_bytes, read_f32_cast_bf16};
pub(super) use stitch::BlendWeights;
pub use stitch::video_rgb8;
use stitch::*;

#[cfg(test)]
mod tests;
