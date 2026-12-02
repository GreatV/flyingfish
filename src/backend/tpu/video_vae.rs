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
use crate::checkpoint::MappedCheckpoint;
use crate::minimax_h3::{DecodePlan, VAE_PIXEL_MEAN, VAE_PIXEL_STD, VaeSpec, VaeTiles};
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
    pub force_tile_batch: Option<usize>,
    pub use_qtiled_attention: bool,
    pub force_hbm_block_cap: Option<usize>,
}

#[cfg(test)]
impl Default for VideoVaeLoadControls {
    fn default() -> Self {
        Self {
            reserved_hbm_bytes: 0,
            force_tile_batch: None,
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
            let tb = match controls.force_tile_batch {
                Some(b) => {
                    ensure!(
                        b > 0 && b <= tile_count,
                        "force_tile_batch {b} out of range 1..={tile_count}"
                    );
                    b
                }
                None => select_tile_batch(
                    &spec,
                    tile_count,
                    usable_hbm,
                    total_weight_bytes,
                    tokens,
                    controls.use_qtiled_attention,
                ),
            };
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

/// Converts ImageNet-normalized BF16 `[3, frames, height, width]` video canvas to F32-denormalized
/// RGB8 `[frames, height, width, 3]` clamped to `[0, 1]`.
pub fn video_rgb8(canvas_bf16: &[bf16], frames: usize, extent: [usize; 2]) -> Result<Vec<u8>> {
    let [height, width] = extent;
    let frame_plane = height
        .checked_mul(width)
        .context("video_rgb8 spatial extent overflow")?;
    let plane = frames
        .checked_mul(frame_plane)
        .context("video_rgb8 frame extent overflow")?;
    let workers = if plane >= VIDEO_RGB8_PARALLEL_MIN_PLANE {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(32)
    } else {
        1
    };
    video_rgb8_with_workers(canvas_bf16, frames, extent, workers)
}

fn video_rgb8_with_workers(
    canvas_bf16: &[bf16],
    frames: usize,
    extent: [usize; 2],
    workers: usize,
) -> Result<Vec<u8>> {
    let [height, width] = extent;
    let frame_plane = height
        .checked_mul(width)
        .context("video_rgb8 spatial extent overflow")?;
    let plane = frames
        .checked_mul(frame_plane)
        .context("video_rgb8 frame extent overflow")?;
    let total = plane
        .checked_mul(3)
        .context("video_rgb8 RGB buffer length overflow")?;
    ensure!(
        canvas_bf16.len() == total,
        "video_rgb8 input len {} != {total}",
        canvas_bf16.len(),
    );
    if plane == 0 {
        return Ok(Vec::new());
    }
    let mean = VAE_PIXEL_MEAN.map(|v| v as f32);
    let std = VAE_PIXEL_STD.map(|v| v as f32);
    let (r_plane, gb_planes) = canvas_bf16.split_at(plane);
    let (g_plane, b_plane) = gb_planes.split_at(plane);
    let mut rgb = vec![0u8; total];
    let workers = workers.clamp(1, plane);
    if workers <= 1 {
        convert_rgb8_chunk(r_plane, g_plane, b_plane, &mut rgb, mean, std)?;
    } else {
        let chunk_pixels = plane.div_ceil(workers);
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(workers);
            for (((rc, gc), bc), dst_c) in r_plane
                .chunks(chunk_pixels)
                .zip(g_plane.chunks(chunk_pixels))
                .zip(b_plane.chunks(chunk_pixels))
                .zip(rgb.chunks_mut(chunk_pixels * 3))
            {
                handles.push(scope.spawn(move || convert_rgb8_chunk(rc, gc, bc, dst_c, mean, std)));
            }
            for h in handles {
                h.join()
                    .map_err(|_| anyhow::anyhow!("video_rgb8 worker panicked"))??;
            }
            Ok(())
        })?;
    }
    Ok(rgb)
}

fn convert_rgb8_chunk(
    r: &[bf16],
    g: &[bf16],
    b: &[bf16],
    dst: &mut [u8],
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<()> {
    let (pixels, rem) = dst.as_chunks_mut::<3>();
    debug_assert!(
        rem.is_empty() && pixels.len() == r.len() && r.len() == g.len() && r.len() == b.len()
    );
    for (((&rv, &gv), &bv), out) in r.iter().zip(g).zip(b).zip(pixels) {
        let vr = rv.to_f32() * std[0] + mean[0];
        let vg = gv.to_f32() * std[1] + mean[1];
        let vb = bv.to_f32() * std[2] + mean[2];
        ensure!(
            vr.is_finite() && vg.is_finite() && vb.is_finite(),
            "video_rgb8 encountered non-finite pixel"
        );
        out[0] = (vr.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[1] = (vg.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[2] = (vb.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    Ok(())
}

/// Computes exact runtime weight bytes of one 3D Video VAE decoder transformer block
/// (`norm1`, `norm2`, `scale1`, `scale2` in F32; attention and FFN linears/biases in BF16).
pub fn video_vae_block_runtime_bytes(spec: &VaeSpec) -> u64 {
    let d = spec.dim as u64;
    let f = spec.ffn as u64;
    let f32_bytes = 4 * d * 4;
    let bf16_elems = 4 * d * d + 4 * d + 2 * f * d + 2 * f + d * f + d;
    f32_bytes + bf16_elems * 2
}

/// Computes exact runtime weight bytes of fixed Video VAE heads + 3D RoPE table.
pub fn video_vae_fixed_runtime_bytes(spec: &VaeSpec, tokens: usize) -> u64 {
    let c = spec.latent_channels as u64;
    let d = spec.dim as u64;
    let pw = spec.patch_width() as u64;
    let regs = spec.registers as u64;
    let f32_bytes = 2 * d * 4;
    let bf16_elems =
        c * c + c + d * c + d + regs * d + pw * d + pw + (tokens as u64) * (spec.rope_dims as u64);
    f32_bytes + bf16_elems * 2
}

fn video_vae_pre_weight_bytes(spec: &VaeSpec) -> Result<u64> {
    let c = spec.latent_channels as u64;
    let d = spec.dim as u64;
    let regs = spec.registers as u64;
    let elems = c
        .checked_mul(c)
        .and_then(|v| v.checked_add(c))
        .and_then(|v| d.checked_mul(c).and_then(|dc| v.checked_add(dc)))
        .and_then(|v| v.checked_add(d))
        .and_then(|v| regs.checked_mul(d).and_then(|rd| v.checked_add(rd)))
        .context("video VAE pre weight elements overflow")?;
    elems
        .checked_mul(2)
        .context("video VAE pre weight bytes overflow")
}

fn video_vae_post_weight_bytes(spec: &VaeSpec, patch_w: usize) -> Result<u64> {
    let d = spec.dim as u64;
    let pw = patch_w as u64;
    let f32_bytes = d
        .checked_mul(8)
        .context("video VAE post F32 weight bytes overflow")?;
    let bf16_bytes = pw
        .checked_mul(d)
        .and_then(|v| v.checked_add(pw))
        .and_then(|v| v.checked_mul(2))
        .context("video VAE post BF16 weight bytes overflow")?;
    f32_bytes
        .checked_add(bf16_bytes)
        .context("video VAE post weight bytes overflow")
}

struct VideoVaeExecutablePeaks {
    pre_peak_bytes: u64,
    pre_weight_bytes: u64,
    block_peak_bytes: u64,
    block_weight_bytes: u64,
    post_peak_bytes: u64,
    post_weight_bytes: u64,
}

fn build_video_vae_footprint(
    layers: usize,
    fixed_bytes: u64,
    live_act_hbm_bytes: u64,
    peaks: &VideoVaeExecutablePeaks,
) -> Result<ModelFootprint> {
    let exec_non_weight = peaks
        .block_peak_bytes
        .saturating_sub(peaks.block_weight_bytes)
        .max(peaks.pre_peak_bytes.saturating_sub(peaks.pre_weight_bytes))
        .max(
            peaks
                .post_peak_bytes
                .saturating_sub(peaks.post_weight_bytes),
        );
    let compiled_peak = peaks
        .block_weight_bytes
        .checked_add(exec_non_weight)
        .context("video VAE effective compiled peak overflow")?;
    let persistent_hbm_bytes = fixed_bytes
        .checked_add(live_act_hbm_bytes)
        .context("video VAE persistent HBM bytes overflow")?;
    Ok(ModelFootprint {
        persistent_hbm_bytes,
        compiled_block_peak_bytes: compiled_peak,
        compiled_block_weight_arg_bytes: peaks.block_weight_bytes,
        block_weight_bytes: vec![peaks.block_weight_bytes; layers],
    })
}

#[cfg(test)]
fn hbm_limit_for_usable(target_usable: u64, baseline: u64, max_limit: u64) -> u64 {
    let usable = |lim: u64| {
        let reserve = (lim / 16).max(512 * MIB);
        lim.saturating_sub(baseline).saturating_sub(reserve)
    };
    let need = target_usable.saturating_add(baseline);
    let mut limit = if need.saturating_add(512 * MIB) <= 8 * GIB {
        need.saturating_add(512 * MIB)
    } else {
        need.saturating_mul(16).div_ceil(15)
    };
    while limit < max_limit && usable(limit) < target_usable {
        limit = limit.saturating_add(1);
    }
    while limit > 0 && usable(limit - 1) >= target_usable {
        limit -= 1;
    }
    limit.min(max_limit)
}

fn select_qtiled_params(batch: usize, tokens: usize, heads: usize) -> (usize, usize) {
    let mut q_tile = 256usize.min(tokens.saturating_sub(1));
    while q_tile >= MIN_Q_TILE * 2
        && batch
            .saturating_mul(tokens)
            .saturating_mul(4)
            .saturating_mul(q_tile)
            > MAX_VMEM_SCORE_TILE_BYTES
    {
        q_tile /= 2;
    }
    let head_chunk = if heads.is_multiple_of(2)
        && batch
            .saturating_mul(2)
            .saturating_mul(tokens)
            .saturating_mul(4)
            .saturating_mul(q_tile)
            <= MAX_VMEM_SCORE_TILE_BYTES
    {
        2
    } else {
        1
    };
    (head_chunk, q_tile)
}

fn estimated_block_workspace_bytes(
    spec: &VaeSpec,
    batch: usize,
    tokens: usize,
    qtiled: bool,
) -> u64 {
    let b = batch as u64;
    let t = tokens as u64;
    let d = spec.dim as u64;
    let h = spec.heads as u64;
    let f = spec.ffn as u64;
    // x F32 + QKV BF16 + FFN up/act BF16 + attention scores.
    let per_tok = d
        .checked_mul(10)
        .and_then(|v| f.checked_mul(6).and_then(|ff| v.checked_add(ff)));
    let base = per_tok.and_then(|pt| b.checked_mul(t)?.checked_mul(pt));
    let attn = if qtiled {
        (MAX_VMEM_SCORE_TILE_BYTES as u64).checked_mul(2)
    } else {
        // Direct [B, heads, tok, tok] F32 + BF16.
        b.checked_mul(h)
            .and_then(|v| v.checked_mul(t))
            .and_then(|v| v.checked_mul(t))
            .and_then(|v| v.checked_mul(6))
    };
    base.and_then(|bs| attn.and_then(|at| bs.checked_add(at)))
        .and_then(|v| v.checked_add(128 * MIB))
        .unwrap_or(u64::MAX)
}

/// Derives tile batch size in `1..=tile_count` minimizing iteration count (`ceil(tile_count / b)`)
/// under both VMEM score-tile legality (`b * tokens * 4 * MIN_Q_TILE <= MAX_VMEM_SCORE_TILE_BYTES`
/// when Q-tiled with `tokens > 256`, or direct attention workspace when `tokens <= 256`) and
/// continuous transient HBM workspace budget (`<= usable_hbm / 12` and fitting
/// `total_weight_bytes + ws <= usable_hbm`).
fn select_tile_batch(
    spec: &VaeSpec,
    tile_count: usize,
    usable_hbm: u64,
    total_weight_bytes: u64,
    tokens: usize,
    qtiled: bool,
) -> usize {
    let effective_qtiled = qtiled && tokens > 256;
    let vmem_cap = if effective_qtiled {
        let denom = tokens
            .checked_mul(4)
            .and_then(|v| v.checked_mul(MIN_Q_TILE))
            .unwrap_or(usize::MAX)
            .max(1);
        (MAX_VMEM_SCORE_TILE_BYTES / denom).max(1)
    } else {
        tile_count.max(1)
    };
    let max_b = tile_count.min(vmem_cap).max(1);
    let ws_budget = usable_hbm / 12;
    let mut best_b = 1usize;
    let mut best_iters = tile_count;
    for b in (1..=max_b).rev() {
        let iters = tile_count.div_ceil(b);
        let ws = estimated_block_workspace_bytes(spec, b, tokens, effective_qtiled);
        let fits_all = ws <= ws_budget
            && total_weight_bytes
                .checked_add(ws)
                .is_some_and(|sum| sum <= usable_hbm);
        if fits_all && (iters < best_iters || (iters == best_iters && b < best_b)) {
            best_b = b;
            best_iters = iters;
        }
    }
    best_b
}

/// Builds 3D partial RoPE `[tokens, rope_dims]` BF16 (`[0..half] = cos`, `[half..rope_dims] = sin`)
/// for `(tile_lf, tile_lh, tile_lw)` patches followed by `registers + 1` zero-position suffix tokens.
fn vae_3d_rotary_table(spec: &VaeSpec, (lf, lh, lw): (usize, usize, usize)) -> Result<Vec<bf16>> {
    #[cfg(not(test))]
    {
        vae_3d_rotary_table_inner(spec, (lf, lh, lw))
    }
    #[cfg(test)]
    {
        vae_3d_rotary_table_with_transpose(spec, (lf, lh, lw), false)
    }
}

#[cfg(test)]
fn vae_3d_rotary_table_with_transpose(
    spec: &VaeSpec,
    (lf, lh, lw): (usize, usize, usize),
    transpose_hw: bool,
) -> Result<Vec<bf16>> {
    vae_3d_rotary_table_inner(spec, (lf, lh, lw), transpose_hw)
}

fn vae_3d_rotary_table_inner(
    spec: &VaeSpec,
    (lf, lh, lw): (usize, usize, usize),
    #[cfg(test)] transpose_hw: bool,
) -> Result<Vec<bf16>> {
    ensure!(
        spec.rope_dims > 0 && spec.rope_dims.is_multiple_of(6),
        "3D video VAE rope_dims {} must be positive multiple of 6",
        spec.rope_dims
    );
    let half = spec.rope_dims / 2;
    let per_axis = half / 3;
    let inv_freq: Vec<f64> = (0..per_axis)
        .map(|k| 1.0 / (spec.rope_theta as f64).powf((k * 6) as f64 / spec.rope_dims as f64))
        .collect();
    let patches = lf
        .checked_mul(lh)
        .and_then(|n| n.checked_mul(lw))
        .context("3D RoPE patch count overflow")?;
    let tokens = patches
        .checked_add(spec.registers)
        .and_then(|n| n.checked_add(1))
        .context("3D RoPE token count overflow")?;
    let table_len = tokens
        .checked_mul(spec.rope_dims)
        .context("3D RoPE table length overflow")?;
    let mut table = vec![bf16::ZERO; table_len];
    let two_pi = 2.0 * std::f64::consts::PI;

    for lt in 0..lf {
        let pt = 2.0 * (lt as f64 + 0.5) / lf as f64 - 1.0;
        for ly in 0..lh {
            let py = 2.0 * (ly as f64 + 0.5) / lh as f64 - 1.0;
            for lx in 0..lw {
                let px = 2.0 * (lx as f64 + 0.5) / lw as f64 - 1.0;
                #[cfg(not(test))]
                let coords = [pt, py, px];
                #[cfg(test)]
                let coords = if transpose_hw {
                    [pt, px, py]
                } else {
                    [pt, py, px]
                };
                let tok = (lt * lh + ly) * lw + lx;
                let row = &mut table[tok * spec.rope_dims..(tok + 1) * spec.rope_dims];
                for (axis, &pos) in coords.iter().enumerate() {
                    for (k, &freq) in inv_freq.iter().enumerate() {
                        let angle = (two_pi * pos * freq) as f32;
                        let col = axis * per_axis + k;
                        row[col] = bf16::from_f32(angle.cos());
                        row[half + col] = bf16::from_f32(angle.sin());
                    }
                }
            }
        }
    }
    for tok in patches..tokens {
        let row = &mut table[tok * spec.rope_dims..(tok + 1) * spec.rope_dims];
        for col in 0..half {
            row[col] = bf16::ONE;
            row[half + col] = bf16::ZERO;
        }
    }
    Ok(table)
}

fn bf16_chunk_is_finite(slice: &[bf16]) -> bool {
    slice.iter().all(|v| (v.to_bits() & 0x7f80) != 0x7f80)
}

fn check_bf16_slice_finite(data: &[bf16], context: &str) -> Result<()> {
    let finite = if data.len() < PARALLEL_FINITE_MIN_ELEMS {
        bf16_chunk_is_finite(data)
    } else {
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(32);
        if workers <= 1 {
            bf16_chunk_is_finite(data)
        } else {
            let chunk_len = data.len().div_ceil(workers);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for chunk in data.chunks(chunk_len) {
                    handles.push(scope.spawn(move || bf16_chunk_is_finite(chunk)));
                }
                handles.into_iter().all(|h| h.join().unwrap_or(false))
            })
        }
    };
    ensure!(finite, "{context} contains non-finite value");
    Ok(())
}

fn validate_patches_bf16(patches_bf16: &[bf16], expected_len: usize) -> Result<()> {
    ensure!(
        patches_bf16.len() == expected_len,
        "video VAE patches_bf16 len {} != expected {expected_len}",
        patches_bf16.len()
    );
    check_bf16_slice_finite(patches_bf16, "video VAE post_exec output")
}

/// Unpatchifies `[lf*lh*lw, C*tr*sr*sr]` BF16 tile output into planar `[C * (lf*tr), lh*sr, lw*sr]` BF16,
/// skipping frames where `keep_frame(frame)` is `false`.
fn unpatchify_video_tile_bf16_filtered(
    patches: &[bf16],
    planar: &mut [bf16],
    (lf, lh, lw): (usize, usize, usize),
    (channels, tr, sr): (usize, usize, usize),
    keep_frame: impl Fn(usize) -> bool,
) {
    let clip_frames = lf * tr;
    let tile_h = lh * sr;
    let tile_w = lw * sr;
    let tile_plane = tile_h * tile_w;
    let patch_w = channels * tr * sr * sr;
    let spatial_patch = sr * sr;
    for lt in 0..lf {
        for ly in 0..lh {
            for lx in 0..lw {
                let p_idx = (lt * lh + ly) * lw + lx;
                let mut src = p_idx * patch_w;
                for c in 0..channels {
                    for pt in 0..tr {
                        let frame = lt * tr + pt;
                        if !keep_frame(frame) {
                            src += spatial_patch;
                            continue;
                        }
                        let plane_base = (c * clip_frames + frame) * tile_plane;
                        for py in 0..sr {
                            let row_base = plane_base + (ly * sr + py) * tile_w + lx * sr;
                            planar[row_base..row_base + sr]
                                .copy_from_slice(&patches[src..src + sr]);
                            src += sr;
                        }
                    }
                }
            }
        }
    }
}

fn unpatchify_video_batch_filtered(
    batch_src: &[bf16],
    batch_dst: &mut [bf16],
    active: usize,
    latent: (usize, usize, usize),
    ratios: (usize, usize, usize),
    (pre, lead, has_token_drop): (usize, usize, bool),
) {
    if active == 0 {
        return;
    }
    let tile_patch_elems = batch_src.len() / active;
    let tile_elems = batch_dst.len() / active;
    if tile_patch_elems == 0 || tile_elems == 0 {
        return;
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(active)
        .min(32);
    if workers <= 1 {
        for (src_tile, dst_tile) in batch_src
            .chunks_exact(tile_patch_elems)
            .zip(batch_dst.chunks_exact_mut(tile_elems))
        {
            unpatchify_video_tile_bf16_filtered(src_tile, dst_tile, latent, ratios, |f| {
                (pre..lead).contains(&f) || (has_token_drop && f >= lead + pre)
            });
        }
    } else {
        let tiles_per_worker = active.div_ceil(workers);
        std::thread::scope(|scope| {
            for (src_grp, dst_grp) in batch_src
                .chunks(tiles_per_worker * tile_patch_elems)
                .zip(batch_dst.chunks_mut(tiles_per_worker * tile_elems))
            {
                scope.spawn(move || {
                    for (src_tile, dst_tile) in src_grp
                        .chunks_exact(tile_patch_elems)
                        .zip(dst_grp.chunks_exact_mut(tile_elems))
                    {
                        unpatchify_video_tile_bf16_filtered(
                            src_tile,
                            dst_tile,
                            latent,
                            ratios,
                            |f| (pre..lead).contains(&f) || (has_token_drop && f >= lead + pre),
                        );
                    }
                });
            }
        });
    }
}

#[cfg(test)]
fn unpatchify_video_tile_bf16(
    patches: &[bf16],
    planar: &mut [bf16],
    latent: (usize, usize, usize),
    ratios: (usize, usize, usize),
) {
    unpatchify_video_tile_bf16_filtered(patches, planar, latent, ratios, |_| true);
}

#[derive(Clone, Copy)]
pub(super) struct BlendWeights {
    inv: f32,
    w: f32,
}

impl BlendWeights {
    pub(super) fn new(position: usize, extent: usize) -> Self {
        let p = bf16::from_f32(position as f32).to_f32();
        let w = bf16::from_f32(p / extent as f32);
        let inv = bf16::from_f32(1.0_f32 - w.to_f32());
        Self {
            inv: inv.to_f32(),
            w: w.to_f32(),
        }
    }

    #[cfg(test)]
    fn swapped(self) -> Self {
        Self {
            inv: self.w,
            w: self.inv,
        }
    }

    #[inline(always)]
    pub(super) fn apply(self, a: bf16, b: bf16) -> bf16 {
        let ta = bf16::from_f32(a.to_f32() * self.inv);
        let tb = bf16::from_f32(b.to_f32() * self.w);
        bf16::from_f32(ta.to_f32() + tb.to_f32())
    }
}

#[derive(Clone, Copy)]
struct RowStitchInfo {
    r: usize,
    y: usize,
    above_y: usize,
    vert_blend: Option<BlendWeights>,
}

#[derive(Clone, Copy)]
struct ColStitchSegment {
    c_tile: usize,
    x_out_start: usize,
    x_local_start: usize,
    len: usize,
    left_x_start: usize,
    horiz_offset: Option<usize>,
}

#[derive(Clone, Copy)]
struct TilePlaneSource<'a> {
    raw_tiles: &'a [bf16],
    tile_stride: usize,
    plane_off: usize,
}

struct SpatialStitchPlan {
    rows: usize,
    cols: usize,
    tile_w: usize,
    canvas_w: usize,
    row_info: Vec<RowStitchInfo>,
    col_segments: Vec<ColStitchSegment>,
    horiz_weights: Vec<BlendWeights>,
}

impl SpatialStitchPlan {
    fn new(tiles: &VaeTiles, canvas_extent: [usize; 2]) -> Result<Self> {
        #[cfg(not(test))]
        {
            Self::build(tiles, canvas_extent)
        }
        #[cfg(test)]
        {
            Self::build(tiles, canvas_extent, false)
        }
    }

    #[cfg(test)]
    fn new_reversed(tiles: &VaeTiles, canvas_extent: [usize; 2]) -> Result<Self> {
        Self::build(tiles, canvas_extent, true)
    }

    fn build(
        tiles: &VaeTiles,
        canvas_extent: [usize; 2],
        #[cfg(test)] reverse: bool,
    ) -> Result<Self> {
        let [canvas_h, canvas_w] = canvas_extent;
        let rows = tiles.rows.0.len();
        let cols = tiles.cols.0.len();
        let tile_h = tiles.height;
        let tile_w = tiles.width;
        let row_starts = &tiles.rows.0;
        let row_overlaps = &tiles.rows.1;
        let col_starts = &tiles.cols.0;
        let col_overlaps = &tiles.cols.1;
        super::minimax_h3::validate_stitch_axis(row_starts, row_overlaps, tile_h, canvas_h, "row")?;
        super::minimax_h3::validate_stitch_axis(col_starts, col_overlaps, tile_w, canvas_w, "col")?;

        let mut row_info = Vec::with_capacity(canvas_h);
        let mut r = 0usize;
        for y_out in 0..canvas_h {
            while r + 1 < rows && row_starts[r + 1] <= y_out {
                r += 1;
            }
            let y = y_out - row_starts[r];
            ensure!(
                y < tile_h,
                "canvas row {y_out} exceeds tile {r} height {tile_h} (start {})",
                row_starts[r]
            );
            let (above_y, vert_blend) = if r > 0 && y < row_overlaps[r - 1] {
                let ov = row_overlaps[r - 1];
                #[cfg(not(test))]
                let bw = BlendWeights::new(y, ov);
                #[cfg(test)]
                let bw = {
                    let w = BlendWeights::new(y, ov);
                    if reverse { w.swapped() } else { w }
                };
                (tile_h - ov + y, Some(bw))
            } else {
                (0, None)
            };
            row_info.push(RowStitchInfo {
                r,
                y,
                above_y,
                vert_blend,
            });
        }

        let mut col_segments = Vec::with_capacity(cols * 2);
        let mut horiz_weights = Vec::new();
        for c_tile in 0..cols {
            let x_out_begin = col_starts[c_tile];
            let x_out_end = if c_tile + 1 < cols {
                col_starts[c_tile + 1]
            } else {
                canvas_w
            };
            let span = x_out_end - x_out_begin;
            ensure!(
                span <= tile_w,
                "canvas column span {x_out_begin}..{x_out_end} exceeds tile width {tile_w}"
            );
            if c_tile > 0 {
                let ov = col_overlaps[c_tile - 1];
                let blend_len = ov.min(span);
                if blend_len > 0 {
                    let h_off = horiz_weights.len();
                    for x in 0..blend_len {
                        #[cfg(not(test))]
                        let bw = BlendWeights::new(x, ov);
                        #[cfg(test)]
                        let bw = {
                            let w = BlendWeights::new(x, ov);
                            if reverse { w.swapped() } else { w }
                        };
                        horiz_weights.push(bw);
                    }
                    col_segments.push(ColStitchSegment {
                        c_tile,
                        x_out_start: x_out_begin,
                        x_local_start: 0,
                        len: blend_len,
                        left_x_start: tile_w - ov,
                        horiz_offset: Some(h_off),
                    });
                }
                if blend_len < span {
                    col_segments.push(ColStitchSegment {
                        c_tile,
                        x_out_start: x_out_begin + blend_len,
                        x_local_start: blend_len,
                        len: span - blend_len,
                        left_x_start: 0,
                        horiz_offset: None,
                    });
                }
            } else {
                col_segments.push(ColStitchSegment {
                    c_tile: 0,
                    x_out_start: x_out_begin,
                    x_local_start: 0,
                    len: span,
                    left_x_start: 0,
                    horiz_offset: None,
                });
            }
        }

        Ok(Self {
            rows,
            cols,
            tile_w,
            canvas_w,
            row_info,
            col_segments,
            horiz_weights,
        })
    }

    fn canvas_h(&self) -> usize {
        self.row_info.len()
    }

    fn stitch_plane(
        &self,
        src: TilePlaneSource<'_>,
        dst: &mut [bf16],
        temporal: Option<(BlendWeights, &[bf16])>,
    ) {
        let canvas_w = self.canvas_w;
        match temporal {
            None => {
                for (&row, out_row) in self.row_info.iter().zip(dst.chunks_exact_mut(canvas_w)) {
                    self.stitch_row(row, src, out_row, None);
                }
            }
            Some((tb, prev_plane)) => {
                for ((&row, out_row), prev_row) in self
                    .row_info
                    .iter()
                    .zip(dst.chunks_exact_mut(canvas_w))
                    .zip(prev_plane.chunks_exact(canvas_w))
                {
                    self.stitch_row(row, src, out_row, Some((tb, prev_row)));
                }
            }
        }
    }

    fn stitch_row(
        &self,
        row: RowStitchInfo,
        src: TilePlaneSource<'_>,
        out_row: &mut [bf16],
        temporal: Option<(BlendWeights, &[bf16])>,
    ) {
        let cols = self.cols;
        let tile_w = self.tile_w;
        let r_base = row.r * cols;
        let y_off = src.plane_off + row.y * tile_w;

        for seg in &self.col_segments {
            let cur_start = (r_base + seg.c_tile) * src.tile_stride + y_off + seg.x_local_start;
            let cur = &src.raw_tiles[cur_start..cur_start + seg.len];
            let dst = &mut out_row[seg.x_out_start..seg.x_out_start + seg.len];

            match (row.vert_blend, seg.horiz_offset, temporal) {
                (None, None, None) => {
                    dst.copy_from_slice(cur);
                }
                (None, None, Some((tb, prev_row))) => {
                    let prev = &prev_row[seg.x_out_start..seg.x_out_start + seg.len];
                    for ((d, &p), &v) in dst.iter_mut().zip(prev).zip(cur) {
                        *d = tb.apply(p, v);
                    }
                }
                (Some(vb), None, None) => {
                    let above_start = ((row.r - 1) * cols + seg.c_tile) * src.tile_stride
                        + src.plane_off
                        + row.above_y * tile_w
                        + seg.x_local_start;
                    let above = &src.raw_tiles[above_start..above_start + seg.len];
                    for ((d, &a), &v) in dst.iter_mut().zip(above).zip(cur) {
                        *d = vb.apply(a, v);
                    }
                }
                (Some(vb), None, Some((tb, prev_row))) => {
                    let above_start = ((row.r - 1) * cols + seg.c_tile) * src.tile_stride
                        + src.plane_off
                        + row.above_y * tile_w
                        + seg.x_local_start;
                    let above = &src.raw_tiles[above_start..above_start + seg.len];
                    let prev = &prev_row[seg.x_out_start..seg.x_out_start + seg.len];
                    for (((d, &p), &a), &v) in dst.iter_mut().zip(prev).zip(above).zip(cur) {
                        *d = tb.apply(p, vb.apply(a, v));
                    }
                }
                (None, Some(h_off), None) => {
                    let left_start =
                        (r_base + seg.c_tile - 1) * src.tile_stride + y_off + seg.left_x_start;
                    let left = &src.raw_tiles[left_start..left_start + seg.len];
                    let hw = &self.horiz_weights[h_off..h_off + seg.len];
                    for (((d, &l), &v), &hb) in dst.iter_mut().zip(left).zip(cur).zip(hw) {
                        *d = hb.apply(l, v);
                    }
                }
                (None, Some(h_off), Some((tb, prev_row))) => {
                    let left_start =
                        (r_base + seg.c_tile - 1) * src.tile_stride + y_off + seg.left_x_start;
                    let left = &src.raw_tiles[left_start..left_start + seg.len];
                    let hw = &self.horiz_weights[h_off..h_off + seg.len];
                    let prev = &prev_row[seg.x_out_start..seg.x_out_start + seg.len];
                    for ((((d, &p), &l), &v), &hb) in
                        dst.iter_mut().zip(prev).zip(left).zip(cur).zip(hw)
                    {
                        *d = tb.apply(p, hb.apply(l, v));
                    }
                }
                (Some(vb), Some(h_off), None) => {
                    let above_start = ((row.r - 1) * cols + seg.c_tile) * src.tile_stride
                        + src.plane_off
                        + row.above_y * tile_w
                        + seg.x_local_start;
                    let above = &src.raw_tiles[above_start..above_start + seg.len];
                    let left_start =
                        (r_base + seg.c_tile - 1) * src.tile_stride + y_off + seg.left_x_start;
                    let left = &src.raw_tiles[left_start..left_start + seg.len];
                    let hw = &self.horiz_weights[h_off..h_off + seg.len];
                    for ((((d, &a), &l), &v), &hb) in
                        dst.iter_mut().zip(above).zip(left).zip(cur).zip(hw)
                    {
                        *d = hb.apply(l, vb.apply(a, v));
                    }
                }
                (Some(vb), Some(h_off), Some((tb, prev_row))) => {
                    let above_start = ((row.r - 1) * cols + seg.c_tile) * src.tile_stride
                        + src.plane_off
                        + row.above_y * tile_w
                        + seg.x_local_start;
                    let above = &src.raw_tiles[above_start..above_start + seg.len];
                    let left_start =
                        (r_base + seg.c_tile - 1) * src.tile_stride + y_off + seg.left_x_start;
                    let left = &src.raw_tiles[left_start..left_start + seg.len];
                    let hw = &self.horiz_weights[h_off..h_off + seg.len];
                    let prev = &prev_row[seg.x_out_start..seg.x_out_start + seg.len];
                    for (((((d, &p), &a), &l), &v), &hb) in dst
                        .iter_mut()
                        .zip(prev)
                        .zip(above)
                        .zip(left)
                        .zip(cur)
                        .zip(hw)
                    {
                        *d = tb.apply(p, hb.apply(l, vb.apply(a, v)));
                    }
                }
            }
        }
    }
}

struct ClipStitchContext<'a> {
    plan: &'a SpatialStitchPlan,
    channels: usize,
    clip_frames: usize,
    tile_plane: usize,
    pre: usize,
    lead: usize,
    kept: usize,
    tail: usize,
    fade: usize,
    out_frames: usize,
    has_token_drop: bool,
}

struct ClipStitchStep {
    clip_idx: usize,
    chunks: usize,
    do_temporal_blend: bool,
}

enum PlaneStitchJob<'a> {
    Direct {
        c: usize,
        src_f: usize,
        dst: &'a mut [bf16],
    },
    TemporalBlendAndRefill {
        c: usize,
        src_f: usize,
        weights: BlendWeights,
        dst: &'a mut [bf16],
        prev_tail: &'a mut [bf16],
        next_tail_src_f: Option<usize>,
    },
}

fn execute_plane_stitch_job(
    ctx: &ClipStitchContext<'_>,
    raw_tiles: &[bf16],
    tile_stride: usize,
    job: PlaneStitchJob<'_>,
) {
    match job {
        PlaneStitchJob::Direct { c, src_f, dst } => {
            let plane_off = (c * ctx.clip_frames + src_f) * ctx.tile_plane;
            ctx.plan.stitch_plane(
                TilePlaneSource {
                    raw_tiles,
                    tile_stride,
                    plane_off,
                },
                dst,
                None,
            );
        }
        PlaneStitchJob::TemporalBlendAndRefill {
            c,
            src_f,
            weights,
            dst,
            prev_tail,
            next_tail_src_f,
        } => {
            let plane_off = (c * ctx.clip_frames + src_f) * ctx.tile_plane;
            ctx.plan.stitch_plane(
                TilePlaneSource {
                    raw_tiles,
                    tile_stride,
                    plane_off,
                },
                dst,
                Some((weights, prev_tail)),
            );
            if let Some(tf) = next_tail_src_f {
                let tail_off = (c * ctx.clip_frames + tf) * ctx.tile_plane;
                ctx.plan.stitch_plane(
                    TilePlaneSource {
                        raw_tiles,
                        tile_stride,
                        plane_off: tail_off,
                    },
                    prev_tail,
                    None,
                );
            }
        }
    }
}

fn fuse_clip_stitch_and_blend(
    ctx: &ClipStitchContext<'_>,
    step: ClipStitchStep,
    raw_tiles: &[bf16],
    prev_tail: &mut [bf16],
    output: &mut [bf16],
) -> Result<()> {
    let canvas_plane = ctx
        .plan
        .canvas_h()
        .checked_mul(ctx.plan.canvas_w)
        .context("fused stitch canvas_plane overflow")?;
    let tile_stride = ctx
        .channels
        .checked_mul(ctx.clip_frames)
        .and_then(|n| n.checked_mul(ctx.tile_plane))
        .context("fused stitch tile_stride overflow")?;
    let expected_raw = ctx
        .plan
        .rows
        .checked_mul(ctx.plan.cols)
        .and_then(|n| n.checked_mul(tile_stride))
        .context("fused stitch raw_tiles length overflow")?;
    ensure!(
        raw_tiles.len() == expected_raw,
        "fused stitch raw_tiles len {} != {expected_raw}",
        raw_tiles.len()
    );
    let channel_out_elems = ctx
        .out_frames
        .checked_mul(canvas_plane)
        .context("fused stitch channel output elems overflow")?;
    ensure!(
        channel_out_elems > 0 && canvas_plane > 0,
        "fused stitch output frame plane must be positive"
    );
    let expected_out = ctx
        .channels
        .checked_mul(channel_out_elems)
        .context("fused stitch output length overflow")?;
    ensure!(
        output.len() == expected_out,
        "fused stitch output len {} != {expected_out}",
        output.len()
    );
    let need_next_tail = ctx.has_token_drop && ctx.tail > 0 && step.clip_idx + 1 < step.chunks;
    let write_final_tail = ctx.has_token_drop && ctx.tail > 0 && step.clip_idx + 1 == step.chunks;
    let uses_tail = need_next_tail || write_final_tail;
    let use_prev_tail = step.do_temporal_blend || need_next_tail;
    ensure!(
        ctx.pre
            .checked_add(ctx.kept)
            .is_some_and(|n| n <= ctx.clip_frames)
            && (!uses_tail
                || ctx
                    .lead
                    .checked_add(ctx.pre)
                    .and_then(|n| n.checked_add(ctx.tail))
                    .is_some_and(|n| n <= ctx.clip_frames))
            && ctx.fade <= ctx.kept
            && (!use_prev_tail || ctx.fade <= ctx.tail),
        "fused stitch temporal bounds invalid"
    );
    let channel_tail_elems = ctx
        .tail
        .checked_mul(canvas_plane)
        .context("fused stitch channel tail elems overflow")?;
    if use_prev_tail {
        let expected_tail = ctx
            .channels
            .checked_mul(channel_tail_elems)
            .context("fused stitch prev_tail length overflow")?;
        ensure!(
            prev_tail.len() == expected_tail && channel_tail_elems > 0,
            "fused stitch prev_tail len {} != {expected_tail}",
            prev_tail.len()
        );
    }
    let dst_first = step
        .clip_idx
        .checked_mul(ctx.kept)
        .context("fused stitch dst_first overflow")?;
    let final_tail_first = step
        .chunks
        .checked_mul(ctx.kept)
        .context("fused stitch final_tail_first overflow")?;

    let job_cap = ctx
        .kept
        .checked_add(ctx.tail)
        .and_then(|n| n.checked_mul(ctx.channels))
        .context("fused stitch job capacity overflow")?;
    let mut jobs = Vec::with_capacity(job_cap);
    let mut prev_tail_iter = if use_prev_tail {
        Some(prev_tail.chunks_exact_mut(channel_tail_elems))
    } else {
        None
    };

    for (c, out_ch) in output.chunks_exact_mut(channel_out_elems).enumerate() {
        let prev_ch: &mut [bf16] = prev_tail_iter
            .as_mut()
            .and_then(Iterator::next)
            .unwrap_or_default();
        let kept_start = dst_first.min(ctx.out_frames);
        let kept_end = dst_first.saturating_add(ctx.kept).min(ctx.out_frames);
        let tail_start = final_tail_first.min(ctx.out_frames);
        let tail_end = final_tail_first
            .saturating_add(ctx.tail)
            .min(ctx.out_frames);
        let (_, after_kept_start) = out_ch.split_at_mut(kept_start * canvas_plane);
        let (kept_slice, after_kept_end) =
            after_kept_start.split_at_mut((kept_end - kept_start) * canvas_plane);
        let mut kept_planes = kept_slice.chunks_exact_mut(canvas_plane);
        let mut prev_planes = prev_ch.chunks_exact_mut(canvas_plane);

        if step.do_temporal_blend {
            for k in 0..ctx.fade {
                let prev_plane = prev_planes
                    .next()
                    .context("fused stitch prev_tail shorter than fade")?;
                let next_tail_src_f = need_next_tail.then_some(ctx.lead + ctx.pre + k);
                if let Some(dst_plane) = kept_planes.next() {
                    jobs.push(PlaneStitchJob::TemporalBlendAndRefill {
                        c,
                        src_f: ctx.pre + k,
                        weights: BlendWeights::new(k, ctx.fade),
                        dst: dst_plane,
                        prev_tail: prev_plane,
                        next_tail_src_f,
                    });
                } else if let Some(tf) = next_tail_src_f {
                    jobs.push(PlaneStitchJob::Direct {
                        c,
                        src_f: tf,
                        dst: prev_plane,
                    });
                }
            }
            for (offset, dst_plane) in kept_planes.enumerate() {
                jobs.push(PlaneStitchJob::Direct {
                    c,
                    src_f: ctx.pre + ctx.fade + offset,
                    dst: dst_plane,
                });
            }
            if need_next_tail {
                for (offset, prev_plane) in prev_planes.enumerate() {
                    jobs.push(PlaneStitchJob::Direct {
                        c,
                        src_f: ctx.lead + ctx.pre + ctx.fade + offset,
                        dst: prev_plane,
                    });
                }
            }
        } else {
            for (k, dst_plane) in kept_planes.enumerate() {
                jobs.push(PlaneStitchJob::Direct {
                    c,
                    src_f: ctx.pre + k,
                    dst: dst_plane,
                });
            }
            if need_next_tail {
                for (t, prev_plane) in prev_planes.enumerate() {
                    jobs.push(PlaneStitchJob::Direct {
                        c,
                        src_f: ctx.lead + ctx.pre + t,
                        dst: prev_plane,
                    });
                }
            }
        }
        if write_final_tail && tail_end > tail_start {
            let rel_start = (tail_start - kept_end) * canvas_plane;
            let rel_len = (tail_end - tail_start) * canvas_plane;
            let final_tail_slice = &mut after_kept_end[rel_start..rel_start + rel_len];
            for (t, dst_plane) in final_tail_slice.chunks_exact_mut(canvas_plane).enumerate() {
                jobs.push(PlaneStitchJob::Direct {
                    c,
                    src_f: ctx.lead + ctx.pre + t,
                    dst: dst_plane,
                });
            }
        }
    }

    if jobs.is_empty() {
        return Ok(());
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(jobs.len())
        .min(32);
    if workers <= 1 {
        for job in jobs {
            execute_plane_stitch_job(ctx, raw_tiles, tile_stride, job);
        }
    } else {
        let mut buckets: Vec<Vec<PlaneStitchJob<'_>>> = (0..workers)
            .map(|_| Vec::with_capacity(jobs.len().div_ceil(workers)))
            .collect();
        for (i, job) in jobs.into_iter().enumerate() {
            buckets[i % workers].push(job);
        }
        std::thread::scope(|scope| {
            for bucket in buckets {
                scope.spawn(move || {
                    for job in bucket {
                        execute_plane_stitch_job(ctx, raw_tiles, tile_stride, job);
                    }
                });
            }
        });
    }
    Ok(())
}

pub(super) fn bf16_as_le_bytes(vals: &[bf16]) -> &[u8] {
    const _: () = assert!(cfg!(target_endian = "little"));
    const _: () = assert!(std::mem::size_of::<bf16>() == 2);
    // SAFETY: `bf16` is 2-byte little-endian with no padding bytes; `vals` is live and valid.
    unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) }
}

fn validate_f32_view<'a>(
    ckpt: &'a MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<(&'a [u8], usize)> {
    let view = ckpt.tensor(name)?;
    ensure!(
        view.dtype() == Dtype::F32 && view.shape() == expected_shape,
        "{name} dtype/shape mismatch: {:?} {:?} != F32 {:?}",
        view.dtype(),
        view.shape(),
        expected_shape
    );
    let expected_elems = expected_shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .with_context(|| format!("{name} element count overflow: {expected_shape:?}"))
    })?;
    let expected_bytes = expected_elems
        .checked_mul(4)
        .with_context(|| format!("{name} byte length overflow: {expected_shape:?}"))?;
    let data = view.data();
    ensure!(
        data.len() == expected_bytes,
        "{name} byte len {} != {expected_bytes}",
        data.len()
    );
    Ok((data, expected_elems))
}

fn read_f32_ckpt(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let (data, expected_elems) = validate_f32_view(ckpt, name, expected_shape)?;
    let mut out = Vec::with_capacity(expected_elems);
    for &chunk in data.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        ensure!(v.is_finite(), "{name} contains non-finite value");
        out.push(v);
    }
    Ok(out)
}

fn narrow_f32_chunk_to_bf16(src: &[u8], dst: &mut [bf16]) -> bool {
    let mut ok = true;
    for (&raw, slot) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
        let b = bf16::from_f32(f32::from_le_bytes(raw));
        ok &= (b.to_bits() & 0x7f80) != 0x7f80;
        *slot = b;
    }
    ok
}

fn narrow_f32_bytes_to_bf16(data: &[u8], expected_elems: usize, name: &str) -> Result<Vec<bf16>> {
    debug_assert_eq!(data.len(), expected_elems * 4);
    let mut out = vec![bf16::ZERO; expected_elems];
    let finite = if expected_elems < PARALLEL_NARROW_MIN_ELEMS {
        narrow_f32_chunk_to_bf16(data, &mut out)
    } else {
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(32);
        if workers <= 1 {
            narrow_f32_chunk_to_bf16(data, &mut out)
        } else {
            let chunk_elems = expected_elems.div_ceil(workers);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for (src_c, dst_c) in data
                    .chunks(chunk_elems * 4)
                    .zip(out.chunks_mut(chunk_elems))
                {
                    handles.push(scope.spawn(move || narrow_f32_chunk_to_bf16(src_c, dst_c)));
                }
                handles.into_iter().all(|h| h.join().unwrap_or(false))
            })
        }
    };
    ensure!(
        finite,
        "{name} contains non-finite value or overflowed bf16 on cast"
    );
    Ok(out)
}

pub(super) fn read_f32_cast_bf16(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<bf16>> {
    let (data, expected_elems) = validate_f32_view(ckpt, name, expected_shape)?;
    narrow_f32_bytes_to_bf16(data, expected_elems, name)
}

fn prefetch_video_vae_block_mmap(ckpt: &MappedCheckpoint, layer: usize) {
    let p = format!("decoder.transformer_blocks.{layer}");
    for suffix in VIDEO_VAE_BLOCK_SUFFIXES {
        if let Ok(view) = ckpt.tensor(&format!("{p}.{suffix}")) {
            prefetch_mmap_slice(view.data());
        }
    }
}

fn load_fixed_weights(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    spec: &VaeSpec,
    patch_w: usize,
    tile_latent: (usize, usize, usize),
    tokens: usize,
) -> Result<VideoVaeFixedWeights> {
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let c = spec.latent_channels;
    let d = spec.dim;
    let regs = spec.registers;
    let norm_out_w = dev.upload_f32(
        &read_f32_ckpt(ckpt, "decoder.norm_out.weight", &[d])?,
        &[d as i64],
        sem,
    )?;
    let norm_out_b = dev.upload_f32(
        &read_f32_ckpt(ckpt, "decoder.norm_out.bias", &[d])?,
        &[d as i64],
        sem,
    )?;
    // Declared before `done_events`: drops after PJRT releases host buffers.
    let host_bf16: [(Vec<bf16>, Vec<i64>); 8] = [
        (
            read_f32_cast_bf16(ckpt, "post_quant_conv.weight", &[c, c, 1, 1, 1])?,
            vec![c as i64, c as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "post_quant_conv.bias", &[c])?,
            vec![c as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "decoder.proj_in.weight", &[d, c])?,
            vec![d as i64, c as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "decoder.proj_in.bias", &[d])?,
            vec![d as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "decoder.register_tokens", &[1, regs, d])?,
            vec![regs as i64, d as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "decoder.proj_out.weight", &[patch_w, d])?,
            vec![patch_w as i64, d as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "decoder.proj_out.bias", &[patch_w])?,
            vec![patch_w as i64],
        ),
        (
            vae_3d_rotary_table(spec, tile_latent)?,
            vec![tokens as i64, spec.rope_dims as i64],
        ),
    ];
    let mut bf16_bufs = Vec::with_capacity(host_bf16.len());
    let mut done_events: Vec<TpuEvent> = Vec::with_capacity(host_bf16.len());
    for (vals, dims) in &host_bf16 {
        // SAFETY: `done_events` is declared after `host_bf16` and awaited explicitly (and on Drop on error).
        let (buf, ev) =
            unsafe { dev.upload_bf16_bytes_async(bf16_as_le_bytes(vals), dims, sem, None)? };
        bf16_bufs.push(buf);
        done_events.push(ev);
    }
    for ev in done_events {
        ev.wait()
            .context("await video VAE fixed weight host buffer release")?;
    }
    drop(host_bf16);
    let [
        post_quant_w,
        post_quant_b,
        proj_in_w,
        proj_in_b,
        register_tokens,
        proj_out_w,
        proj_out_b,
        rotary_hbm,
    ]: [TpuBuffer; 8] = bf16_bufs
        .try_into()
        .map_err(|_| anyhow::anyhow!("video VAE fixed BF16 buffer count mismatch"))?;
    Ok(VideoVaeFixedWeights {
        post_quant_w,
        post_quant_b,
        proj_in_w,
        proj_in_b,
        register_tokens,
        norm_out_w,
        norm_out_b,
        proj_out_w,
        proj_out_b,
        rotary_hbm,
    })
}

fn load_block_buffers(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    spec: &VaeSpec,
    layer: usize,
    target_memory: Option<&MemoryKindInfo>,
) -> Result<VideoVaeBlockBuffers> {
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let d = spec.dim;
    let f = spec.ffn;
    let f2 = f.checked_mul(2).context("video VAE 2*ffn overflow")?;
    let p = format!("decoder.transformer_blocks.{layer}");
    let up_f32 = |suffix: &str, shape: &[usize]| -> Result<TpuBuffer> {
        let data = read_f32_ckpt(ckpt, &format!("{p}.{suffix}"), shape)?;
        let dims: Vec<i64> = shape.iter().map(|&v| v as i64).collect();
        dev.upload_f32_to_memory(&data, &dims, sem, target_memory)
    };
    let norm1_w = up_f32("norm1.weight", &[d])?;
    let scale1 = up_f32("scale1", &[d])?;
    let norm2_w = up_f32("norm2.weight", &[d])?;
    let scale2 = up_f32("scale2", &[d])?;

    let s_dd = [d, d];
    let s_d = [d];
    let s_f2d = [f2, d];
    let s_f2 = [f2];
    let s_df = [d, f];
    let bf16_specs: [(&str, &[usize]); 12] = [
        ("attn.to_q.weight", &s_dd),
        ("attn.to_q.bias", &s_d),
        ("attn.to_k.weight", &s_dd),
        ("attn.to_k.bias", &s_d),
        ("attn.to_v.weight", &s_dd),
        ("attn.to_v.bias", &s_d),
        ("attn.to_out.0.weight", &s_dd),
        ("attn.to_out.0.bias", &s_d),
        ("ff.net.0.proj.weight", &s_f2d),
        ("ff.net.0.proj.bias", &s_f2),
        ("ff.net.2.weight", &s_df),
        ("ff.net.2.bias", &s_d),
    ];
    // Declared before `done_events`: drops after PJRT releases host buffers.
    let mut host_bf16: Vec<(Vec<bf16>, Vec<i64>)> = Vec::with_capacity(bf16_specs.len());
    for (suffix, shape) in bf16_specs {
        let vals = read_f32_cast_bf16(ckpt, &format!("{p}.{suffix}"), shape)?;
        let dims: Vec<i64> = shape.iter().map(|&v| v as i64).collect();
        host_bf16.push((vals, dims));
    }
    let mut bf16_bufs = Vec::with_capacity(host_bf16.len());
    let mut done_events: Vec<TpuEvent> = Vec::with_capacity(host_bf16.len());
    for (vals, dims) in &host_bf16 {
        // SAFETY: `done_events` is declared after `host_bf16` and awaited explicitly (and on Drop on error).
        let (buf, ev) = unsafe {
            dev.upload_bf16_bytes_async(bf16_as_le_bytes(vals), dims, sem, target_memory)?
        };
        bf16_bufs.push(buf);
        done_events.push(ev);
    }
    for ev in done_events {
        ev.wait()
            .with_context(|| format!("await {p} host buffer release"))?;
    }
    drop(host_bf16);
    let [wq, bq, wk, bk, wv, bv, wout, bout, wff0, bff0, wff2, bff2]: [TpuBuffer; 12] = bf16_bufs
        .try_into()
        .map_err(|_| anyhow::anyhow!("video VAE block BF16 buffer count mismatch for {p}"))?;
    Ok(VideoVaeBlockBuffers {
        norm1_w,
        wq,
        bq,
        wk,
        bk,
        wv,
        bv,
        wout,
        bout,
        scale1,
        norm2_w,
        wff0,
        bff0,
        wff2,
        bff2,
        scale2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_video_vae_spec() -> VaeSpec {
        VaeSpec {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 24,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            spatial_factors: vec![2, 2, 2, 2],
            temporal_factors: vec![1, 2, 2, 1],
            spatial_ratio: 16,
            temporal_ratio: 4,
            dim: 2048,
            layers: 36,
            heads: 32,
            head_dim: 64,
            registers: 4,
            ffn: 8192,
            rope_theta: 100.0,
            rope_dims: 48,
            norm_eps: 1e-5,
            clip_length: 17,
            token_drop: 3,
            groups: 32,
            encoder_eps: 1e-6,
            latents_mean: vec![0.0; 24],
            latents_std: vec![1.0; 24],
        }
    }

    fn naive_linear_blend_bf16(a: bf16, b: bf16, position: usize, extent: usize) -> bf16 {
        let p = bf16::from_f32(position as f32).to_f32();
        let w = bf16::from_f32(p / extent as f32);
        let inv = bf16::from_f32(1.0_f32 - w.to_f32());
        let ta = bf16::from_f32(a.to_f32() * inv.to_f32());
        let tb = bf16::from_f32(b.to_f32() * w.to_f32());
        bf16::from_f32(ta.to_f32() + tb.to_f32())
    }

    fn naive_stitch_tiles_reversed_bf16(
        tiles_data: &[bf16],
        tiles: &VaeTiles,
        channels: usize,
        canvas_extent: [usize; 2],
    ) -> Result<Vec<bf16>> {
        let [canvas_h, canvas_w] = canvas_extent;
        let rows = tiles.rows.0.len();
        let cols = tiles.cols.0.len();
        let tile_h = tiles.height;
        let tile_w = tiles.width;
        let tile_plane = tile_h * tile_w;
        let tile_size = channels * tile_plane;
        ensure!(tiles_data.len() == rows * cols * tile_size);
        let canvas_plane = canvas_h * canvas_w;
        let mut canvas = vec![bf16::ZERO; channels * canvas_plane];
        let row_starts = &tiles.rows.0;
        let row_overlaps = &tiles.rows.1;
        let col_starts = &tiles.cols.0;
        let col_overlaps = &tiles.cols.1;

        for y_out in 0..canvas_h {
            let mut r = 0usize;
            while r + 1 < rows && row_starts[r + 1] <= y_out {
                r += 1;
            }
            let y = y_out - row_starts[r];
            for x_out in 0..canvas_w {
                let mut c_tile = 0usize;
                while c_tile + 1 < cols && col_starts[c_tile + 1] <= x_out {
                    c_tile += 1;
                }
                let x = x_out - col_starts[c_tile];
                let cur_tile = (r * cols + c_tile) * tile_size;
                for ch in 0..channels {
                    let base = ch * tile_plane;
                    let mut v = tiles_data[cur_tile + base + y * tile_w + x];
                    if r > 0 && y < row_overlaps[r - 1] {
                        let above_y = y + tile_h - row_overlaps[r - 1];
                        let above_tile = ((r - 1) * cols + c_tile) * tile_size;
                        let a = tiles_data[above_tile + base + above_y * tile_w + x];
                        v = naive_linear_blend_bf16(v, a, y, row_overlaps[r - 1]);
                    }
                    if c_tile > 0 && x < col_overlaps[c_tile - 1] {
                        let left_x = x + tile_w - col_overlaps[c_tile - 1];
                        let left_tile = (r * cols + c_tile - 1) * tile_size;
                        let a = tiles_data[left_tile + base + y * tile_w + left_x];
                        v = naive_linear_blend_bf16(v, a, x, col_overlaps[c_tile - 1]);
                    }
                    canvas[ch * canvas_plane + y_out * canvas_w + x_out] = v;
                }
            }
        }
        Ok(canvas)
    }

    #[derive(Clone, Copy)]
    struct NaiveTemporalGeom {
        channels: usize,
        clip_frames: usize,
        pre: usize,
        lead: usize,
        kept: usize,
        tail: usize,
        fade: usize,
        out_frames: usize,
        has_token_drop: bool,
    }

    fn naive_multi_clip_stitch(
        clips: &[Vec<bf16>],
        tiles: &VaeTiles,
        canvas_extent: [usize; 2],
        g: NaiveTemporalGeom,
        reverse_spatial: bool,
        enable_temporal: bool,
    ) -> Result<Vec<bf16>> {
        let [canvas_h, canvas_w] = canvas_extent;
        let canvas_plane = canvas_h * canvas_w;
        let planes_per_clip = g.channels * g.clip_frames;
        let chunks = clips.len();
        let total_before_trim = chunks * g.kept + if g.has_token_drop { g.tail } else { 0 };
        let mut out_full = vec![bf16::ZERO; g.channels * total_before_trim * canvas_plane];
        let mut prev_tail = vec![bf16::ZERO; g.channels * g.tail * canvas_plane];

        for (clip_idx, raw_tiles) in clips.iter().enumerate() {
            let clip_canvas = if reverse_spatial {
                naive_stitch_tiles_reversed_bf16(raw_tiles, tiles, planes_per_clip, canvas_extent)?
            } else {
                stitch_tiles_bf16(raw_tiles, tiles, planes_per_clip, canvas_extent)?
            };
            let dst_first = clip_idx * g.kept;
            let do_blend = clip_idx > 0 && g.fade > 0 && enable_temporal;
            for c in 0..g.channels {
                if do_blend {
                    for f in 0..g.fade {
                        let a_base = (c * g.tail + f) * canvas_plane;
                        let b_base = (c * g.clip_frames + g.pre + f) * canvas_plane;
                        let o_base = (c * total_before_trim + dst_first + f) * canvas_plane;
                        for p in 0..canvas_plane {
                            out_full[o_base + p] = naive_linear_blend_bf16(
                                prev_tail[a_base + p],
                                clip_canvas[b_base + p],
                                f,
                                g.fade,
                            );
                        }
                    }
                    let span = (g.kept - g.fade) * canvas_plane;
                    let src = (c * g.clip_frames + g.pre + g.fade) * canvas_plane;
                    let dst = (c * total_before_trim + dst_first + g.fade) * canvas_plane;
                    out_full[dst..dst + span].copy_from_slice(&clip_canvas[src..src + span]);
                } else {
                    let span = g.kept * canvas_plane;
                    let src = (c * g.clip_frames + g.pre) * canvas_plane;
                    let dst = (c * total_before_trim + dst_first) * canvas_plane;
                    out_full[dst..dst + span].copy_from_slice(&clip_canvas[src..src + span]);
                }
                if g.has_token_drop {
                    let span = g.tail * canvas_plane;
                    let src = (c * g.clip_frames + g.lead + g.pre) * canvas_plane;
                    let dst = c * g.tail * canvas_plane;
                    prev_tail[dst..dst + span].copy_from_slice(&clip_canvas[src..src + span]);
                }
            }
        }
        if g.has_token_drop {
            let span = g.tail * canvas_plane;
            for c in 0..g.channels {
                let src = c * g.tail * canvas_plane;
                let dst = (c * total_before_trim + chunks * g.kept) * canvas_plane;
                out_full[dst..dst + span].copy_from_slice(&prev_tail[src..src + span]);
            }
        }
        if g.out_frames == total_before_trim {
            Ok(out_full)
        } else {
            let mut trimmed = vec![bf16::ZERO; g.channels * g.out_frames * canvas_plane];
            let span = g.out_frames * canvas_plane;
            for c in 0..g.channels {
                let src = c * total_before_trim * canvas_plane;
                let dst = c * g.out_frames * canvas_plane;
                trimmed[dst..dst + span].copy_from_slice(&out_full[src..src + span]);
            }
            Ok(trimmed)
        }
    }

    #[test]
    fn video_vae_runtime_bytes_placement_and_3d_unpatchify_temporal_blend() -> Result<()> {
        let spec = test_video_vae_spec();
        let blk = video_vae_block_runtime_bytes(&spec);
        assert_eq!(blk, 134_303_744);
        let fixed = video_vae_fixed_runtime_bytes(&spec, 1797);
        assert_eq!(fixed, 12_897_936);
        let pre_w = video_vae_pre_weight_bytes(&spec)?;
        let post_w = video_vae_post_weight_bytes(&spec, spec.patch_width())?;
        assert_eq!(pre_w + post_w + 1797 * spec.rope_dims as u64 * 2, fixed);
        // 36 blocks + fixed heads (excluding rotary 172,512 B) = 4,847,660,208 B.
        assert_eq!(blk * 36 + fixed - 1797 * 48 * 2, 4_847_660_208);

        // v5e1 (16.91 GB HBM) and v6e1 (33.55 GB HBM) both place all 36 blocks HBM-resident.
        let v5e_b = select_tile_batch(&spec, 28, 15 * GIB, blk * 36 + fixed, 1797, true);
        assert_eq!(v5e_b, 7);
        let v6e_b = select_tile_batch(&spec, 28, 30 * GIB, blk * 36 + fixed, 1797, true);
        assert_eq!(v6e_b, 14);
        // Continuous HBM/VMEM scaling with no 20 GiB cliff: 18 GiB picks 10 (3 iters), 10 GiB drops below 7,
        // and 64 GiB with smaller 512-token tiles batches all 28 tiles (exceeding the old hardcoded cap of 14).
        assert_eq!(
            select_tile_batch(&spec, 28, 18 * GIB, blk * 36 + fixed, 1797, true),
            10
        );
        assert_eq!(
            select_tile_batch(&spec, 28, 10 * GIB, blk * 36 + fixed, 1797, true),
            5
        );
        assert_eq!(
            select_tile_batch(&spec, 28, 64 * GIB, blk * 36 + fixed, 512, true),
            28
        );
        assert_eq!(select_qtiled_params(7, 1797, 32), (1, 256));
        assert_eq!(select_qtiled_params(14, 1797, 32), (1, 128));

        // 3D RoPE transpose_hw swaps (h, w) while leaving (t) and suffix tokens intact.
        let r0 = vae_3d_rotary_table(&spec, (2, 2, 3))?;
        let r1 = vae_3d_rotary_table_with_transpose(&spec, (2, 2, 3), true)?;
        assert_eq!(r0.len(), (2 * 2 * 3 + 5) * 48);
        assert_ne!(r0, r1);
        // Suffix tokens have cos = 1, sin = 0.
        let suffix_start = 12 * 48;
        assert!(
            r0[suffix_start..suffix_start + 24]
                .iter()
                .all(|&v| v == bf16::ONE)
        );
        assert!(
            r0[suffix_start + 24..suffix_start + 48]
                .iter()
                .all(|&v| v == bf16::ZERO)
        );

        // 3D unpatchify exact index mapping on (lf=2, lh=2, lw=2), (C=2, tr=2, sr=2).
        let mut patches = Vec::new();
        for lt in 0..2 {
            for ly in 0..2 {
                for lx in 0..2 {
                    for c in 0..2 {
                        for pt in 0..2 {
                            for py in 0..2 {
                                for px in 0..2 {
                                    let f = lt * 2 + pt;
                                    let y = ly * 2 + py;
                                    let x = lx * 2 + px;
                                    patches.push(bf16::from_f32(
                                        (c * 1000 + f * 100 + y * 10 + x) as f32,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut planar = vec![bf16::ZERO; 2 * 4 * 4 * 4];
        unpatchify_video_tile_bf16(&patches, &mut planar, (2, 2, 2), (2, 2, 2));
        for c in 0..2 {
            for f in 0..4 {
                for y in 0..4 {
                    for x in 0..4 {
                        let got = planar[((c * 4 + f) * 4 + y) * 4 + x];
                        assert_eq!(
                            got,
                            bf16::from_f32((c * 1000 + f * 100 + y * 10 + x) as f32)
                        );
                    }
                }
            }
        }

        // Temporal BF16 cross-fade over 5 frames matches exact (1 - f/5)*a + (f/5)*b.
        let tile1 = VaeTiles::whole(1, 1);
        let plan1 = SpatialStitchPlan::new(&tile1, [1, 1])?;
        let mut prev_tail = vec![bf16::from_f32(10.0); 5];
        let mut clip = vec![bf16::ZERO; 13];
        clip[3..8].fill(bf16::from_f32(20.0));
        let mut out = vec![bf16::ZERO; 10];
        let ctx1 = ClipStitchContext {
            plan: &plan1,
            channels: 1,
            clip_frames: 13,
            tile_plane: 1,
            pre: 3,
            lead: 8,
            kept: 5,
            tail: 5,
            fade: 5,
            out_frames: 10,
            has_token_drop: false,
        };
        fuse_clip_stitch_and_blend(
            &ctx1,
            ClipStitchStep {
                clip_idx: 1,
                chunks: 2,
                do_temporal_blend: true,
            },
            &clip,
            &mut prev_tail,
            &mut out,
        )?;
        assert_eq!(out[5], bf16::from_f32(10.0));
        assert_eq!(
            out[6],
            naive_linear_blend_bf16(bf16::from_f32(10.0), bf16::from_f32(20.0), 1, 5)
        );
        assert_eq!(
            out[9],
            naive_linear_blend_bf16(bf16::from_f32(10.0), bf16::from_f32(20.0), 4, 5)
        );

        // Reversed spatial stitch swaps overlap weights against stitch_tiles_bf16.
        let tiles = VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![0, 2], vec![2]),
            cols: (vec![0, 2], vec![2]),
        };
        let mut raw = Vec::new();
        for &v in &[1.0_f32, 3.0, 5.0, 9.0] {
            raw.extend(std::iter::repeat_n(bf16::from_f32(v), 16));
        }
        let norm_ref = stitch_tiles_bf16(&raw, &tiles, 1, [6, 6])?;
        let norm_plan = SpatialStitchPlan::new(&tiles, [6, 6])?;
        let rev_plan = SpatialStitchPlan::new_reversed(&tiles, [6, 6])?;
        let mut norm_s = vec![bf16::ZERO; 36];
        let mut rev_s = vec![bf16::ZERO; 36];
        norm_plan.stitch_plane(
            TilePlaneSource {
                raw_tiles: &raw,
                tile_stride: 16,
                plane_off: 0,
            },
            &mut norm_s,
            None,
        );
        rev_plan.stitch_plane(
            TilePlaneSource {
                raw_tiles: &raw,
                tile_stride: 16,
                plane_off: 0,
            },
            &mut rev_s,
            None,
        );
        assert_eq!(norm_s, norm_ref);
        assert_eq!(norm_s[2 * 6 + 2], bf16::from_f32(5.0));
        // Reversed at (y=2, x=2): y=0 takes b=9, x=0 takes b=9 -> 9 (differs from 5).
        assert_eq!(rev_s[2 * 6 + 2], bf16::from_f32(9.0));
        assert_ne!(norm_s, rev_s);

        // hbm_limit_for_usable produces exact target_usable for forced 18-block cap on v5e1.
        let exec_ws = 172_677_264u64;
        let target_u = exec_ws + 2 * blk + 18 * blk;
        let lim = hbm_limit_for_usable(target_u, 0, 16_909_336_064);
        let cap_topo = TpuTopology {
            chip_kind: "TPU v5 lite".into(),
            hbm_limit_bytes: lim,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: 42 * GIB,
            has_pinned_host: true,
            h2d_bytes_per_s: None,
        };
        assert_eq!(cap_topo.usable_hbm_bytes(), target_u);
        let fp = ModelFootprint {
            persistent_hbm_bytes: exec_ws,
            compiled_block_peak_bytes: blk,
            compiled_block_weight_arg_bytes: blk,
            block_weight_bytes: vec![blk; 36],
        };
        let cap_plan = TpuPlacementPlan::derive(&cap_topo, &fp)?;
        assert_eq!(cap_plan.count(BlockPlacement::HbmResident), 18);
        assert_eq!(cap_plan.count(BlockPlacement::PinnedHostStreamed), 18);
        Ok(())
    }

    #[test]
    fn video_rgb8_rejects_overflow_and_parallel_matches_serial_bit_exact() -> Result<()> {
        let wrapped_len = 3usize.wrapping_mul(2usize.wrapping_mul(usize::MAX / 6 + 1));
        let dummy = vec![bf16::ZERO; wrapped_len.min(16)];
        let err = video_rgb8(&dummy, 2, [usize::MAX / 6 + 1, 1])
            .expect_err("3 * plane overflow must error instead of wrapping")
            .to_string();
        assert!(err.contains("overflow"), "unexpected error: {err}");
        assert!(video_rgb8(&[], usize::MAX / 2 + 1, [2, 1]).is_err());
        assert_eq!(video_rgb8(&[], 0, [4, 4])?, Vec::<u8>::new());

        // Coprime extent exceeding VIDEO_RGB8_PARALLEL_MIN_PLANE (262,144).
        let frames = 5usize;
        let extent = [229usize, 233usize];
        let plane = frames * extent[0] * extent[1];
        assert!(plane >= VIDEO_RGB8_PARALLEL_MIN_PLANE);
        let mut canvas = Vec::with_capacity(3 * plane);
        for c in 0..3 {
            for i in 0..plane {
                let raw = (((i * 37 + c * 97) % 1009) as f32 / 1008.0) * 6.0 - 3.0;
                canvas.push(bf16::from_f32(raw));
            }
        }
        let par = video_rgb8(&canvas, frames, extent)?;
        let par4 = video_rgb8_with_workers(&canvas, frames, extent, 4)?;
        let ser = video_rgb8_with_workers(&canvas, frames, extent, 1)?;
        assert_eq!(par, ser);
        assert_eq!(par4, ser);

        // Discriminating control: planted NaN in tail chunk and +Inf in head chunk both error.
        let mut bad_nan = canvas.clone();
        bad_nan[3 * plane - 1] = bf16::NAN;
        assert!(video_rgb8(&bad_nan, frames, extent).is_err());
        assert!(video_rgb8_with_workers(&bad_nan, frames, extent, 4).is_err());

        let mut bad_inf = canvas;
        bad_inf[plane / 3] = bf16::INFINITY;
        assert!(video_rgb8(&bad_inf, frames, extent).is_err());
        assert!(video_rgb8_with_workers(&bad_inf, frames, extent, 4).is_err());
        Ok(())
    }

    #[test]
    fn select_tile_batch_and_qtiled_params_enforce_vmem_direct_budget_and_heads() -> Result<()> {
        let spec = test_video_vae_spec();
        let blk = video_vae_block_runtime_bytes(&spec);
        let fixed = video_vae_fixed_runtime_bytes(&spec, 1797);

        // B=28 at 1797 tokens requires halving q_tile down to 64 to fit MAX_VMEM_SCORE_TILE_BYTES.
        let (hc28, qt28) = select_qtiled_params(28, 1797, spec.heads);
        assert_eq!((hc28, qt28), (1, 64));
        assert!(28 * hc28 * 1797 * 4 * qt28 <= MAX_VMEM_SCORE_TILE_BYTES);
        assert_eq!(
            select_tile_batch(&spec, 28, 64 * GIB, blk * 36 + fixed, 1797, true),
            28
        );

        // tokens <= 256 compiles direct attention (192 MiB at B=16), not Q-tiled (28 MiB).
        let ws_direct_16 = estimated_block_workspace_bytes(&spec, 16, 256, false);
        let ws_qtiled_16 = estimated_block_workspace_bytes(&spec, 16, 256, true);
        assert!(ws_direct_16 > ws_qtiled_16 + 160 * MIB);
        let usable_between = (ws_qtiled_16 + 50 * MIB) * 12;
        let selected_b = select_tile_batch(&spec, 16, usable_between, 0, 256, true);
        assert_eq!(selected_b, 8);
        assert!(
            estimated_block_workspace_bytes(&spec, selected_b, 256, false) <= usable_between / 12
        );

        // Direct attention workspace scales with spec.heads and saturates on overflow.
        let spec64 = VaeSpec {
            heads: 64,
            ..spec.clone()
        };
        let ws32 = estimated_block_workspace_bytes(&spec, 4, 256, false);
        let ws64 = estimated_block_workspace_bytes(&spec64, 4, 256, false);
        assert_eq!(ws64 - ws32, 4 * 32 * 256 * 256 * 6);
        assert_eq!(
            estimated_block_workspace_bytes(&spec, usize::MAX, 256, false),
            u64::MAX
        );

        // build_video_vae_footprint folds pre_exec and post_exec non-weight peaks into ModelFootprint.
        let pre_w = video_vae_pre_weight_bytes(&spec)?;
        let post_w = video_vae_post_weight_bytes(&spec, spec.patch_width())?;
        let fp_post = build_video_vae_footprint(
            spec.layers,
            fixed,
            300 * MIB,
            &VideoVaeExecutablePeaks {
                pre_peak_bytes: pre_w + 50 * MIB,
                pre_weight_bytes: pre_w,
                block_peak_bytes: blk + 100 * MIB,
                block_weight_bytes: blk,
                post_peak_bytes: post_w + 500 * MIB,
                post_weight_bytes: post_w,
            },
        )?;
        assert_eq!(
            fp_post.compiled_block_peak_bytes - fp_post.compiled_block_weight_arg_bytes,
            500 * MIB
        );
        let fp_pre = build_video_vae_footprint(
            spec.layers,
            fixed,
            300 * MIB,
            &VideoVaeExecutablePeaks {
                pre_peak_bytes: pre_w + 600 * MIB,
                pre_weight_bytes: pre_w,
                block_peak_bytes: blk + 100 * MIB,
                block_weight_bytes: blk,
                post_peak_bytes: post_w + 200 * MIB,
                post_weight_bytes: post_w,
            },
        )?;
        assert_eq!(
            fp_pre.compiled_block_peak_bytes - fp_pre.compiled_block_weight_arg_bytes,
            600 * MIB
        );
        Ok(())
    }

    #[test]
    fn validate_patches_bf16_rejects_non_finite_in_discarded_pre_pad_frame() -> Result<()> {
        let (lf, lh, lw) = (2usize, 1usize, 1usize);
        let (channels, tr, sr) = (3usize, 4usize, 2usize);
        let pre = 3usize;
        let lead = 4usize;
        let patches = lf * lh * lw;
        let patch_w = channels * tr * sr * sr;
        let total = patches * patch_w;
        let valid: Vec<bf16> = (0..total)
            .map(|i| bf16::from_f32(((i * 13) % 71) as f32 * 0.125 - 4.0))
            .collect();
        validate_patches_bf16(&valid, total)?;

        // Index 0 belongs to lt=0, c=0, pt=0 (frame 0 < pre=3, discarded by filtered unpatchify/stitch).
        for bad_val in [bf16::NAN, bf16::INFINITY, bf16::NEG_INFINITY] {
            let mut corrupted = valid.clone();
            corrupted[0] = bad_val;
            // Control: skipping pre-download validation would leave filtered unpatchify output 100% finite.
            let mut planar = vec![bf16::ZERO; channels * (lf * tr) * (lh * sr) * (lw * sr)];
            unpatchify_video_batch_filtered(
                &corrupted,
                &mut planar,
                1,
                (lf, lh, lw),
                (channels, tr, sr),
                (pre, lead, true),
            );
            assert!(planar.iter().all(|v| v.is_finite()));
            // Pre-discard validator rejects the non-finite pre-pad frame immediately.
            let err = validate_patches_bf16(&corrupted, total)
                .expect_err("non-finite pre-pad patch value must be rejected")
                .to_string();
            assert!(err.contains("non-finite"), "unexpected error: {err}");
        }

        // Parallel F32->BF16 narrowing matches scalar cast bit-for-bit and rejects NaN/Inf/BF16 overflow.
        let elems = PARALLEL_NARROW_MIN_ELEMS + 137;
        let mut raw_f32 = Vec::with_capacity(elems * 4);
        let mut expected = Vec::with_capacity(elems);
        for i in 0..elems {
            let v = ((i * 29) % 1021) as f32 * 0.0625 - 32.0;
            raw_f32.extend_from_slice(&v.to_le_bytes());
            expected.push(bf16::from_f32(v));
        }
        let narrowed = narrow_f32_bytes_to_bf16(&raw_f32, elems, "test_weight")?;
        assert!(
            narrowed
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        for bad_f32 in [f32::NAN, f32::INFINITY, f32::MAX] {
            let mut bad_bytes = raw_f32.clone();
            let off = (elems - 1) * 4;
            bad_bytes[off..off + 4].copy_from_slice(&bad_f32.to_le_bytes());
            assert!(narrow_f32_bytes_to_bf16(&bad_bytes, elems, "bad_weight").is_err());
        }
        Ok(())
    }

    #[test]
    fn fused_spatial_stitch_and_temporal_blend_matches_naive_reference_bit_exact() -> Result<()> {
        // Coprime 3x4 tile grid (19x23 tiles, unequal overlaps) -> 44x68 canvas, 3 channels.
        let tiles = VaeTiles {
            height: 19,
            width: 23,
            rows: (vec![0, 12, 25], vec![7, 6]),
            cols: (vec![0, 16, 30, 45], vec![7, 9, 8]),
        };
        let canvas_extent = [44usize, 68usize];
        let tile_plane = tiles.height * tiles.width;
        let canvas_plane = canvas_extent[0] * canvas_extent[1];
        let g = NaiveTemporalGeom {
            channels: 3,
            clip_frames: 19,
            pre: 3,
            lead: 11,
            kept: 8,
            tail: 5,
            fade: 5,
            out_frames: 29,
            has_token_drop: true,
        };
        let tile_count = tiles.count();
        let tile_elems = g.channels * g.clip_frames * tile_plane;

        let mut clips = Vec::with_capacity(3);
        for clip_idx in 0..3 {
            let mut raw = vec![bf16::ZERO; tile_count * tile_elems];
            for t in 0..tile_count {
                for c in 0..g.channels {
                    for f in 0..g.clip_frames {
                        let base =
                            (t * g.channels * g.clip_frames + c * g.clip_frames + f) * tile_plane;
                        let discarded = f < g.pre || (g.lead..g.lead + g.pre).contains(&f);
                        for (p, slot) in raw[base..base + tile_plane].iter_mut().enumerate() {
                            let val = if discarded {
                                999.0_f32
                            } else {
                                let seed =
                                    (clip_idx * 131 + t * 53 + c * 29 + f * 17 + p * 7) % 509;
                                seed as f32 * 0.03125 - 7.5
                            };
                            *slot = bf16::from_f32(val);
                        }
                    }
                }
            }
            clips.push(raw);
        }

        let run_fused = |clip_slice: &[Vec<bf16>],
                         plan: &SpatialStitchPlan,
                         out_frames: usize,
                         enable_temporal: bool|
         -> Result<Vec<bf16>> {
            let chunks = clip_slice.len();
            let mut out = vec![bf16::ZERO; g.channels * out_frames * canvas_plane];
            let mut prev_tail = if g.has_token_drop && chunks > 1 {
                vec![bf16::ZERO; g.channels * g.tail * canvas_plane]
            } else {
                Vec::new()
            };
            let ctx = ClipStitchContext {
                plan,
                channels: g.channels,
                clip_frames: g.clip_frames,
                tile_plane,
                pre: g.pre,
                lead: g.lead,
                kept: g.kept,
                tail: g.tail,
                fade: g.fade,
                out_frames,
                has_token_drop: g.has_token_drop,
            };
            for (clip_idx, raw) in clip_slice.iter().enumerate() {
                fuse_clip_stitch_and_blend(
                    &ctx,
                    ClipStitchStep {
                        clip_idx,
                        chunks,
                        do_temporal_blend: clip_idx > 0 && g.fade > 0 && enable_temporal,
                    },
                    raw,
                    &mut prev_tail,
                    &mut out,
                )?;
            }
            Ok(out)
        };

        let norm_plan = SpatialStitchPlan::new(&tiles, canvas_extent)?;
        let rev_plan = SpatialStitchPlan::new_reversed(&tiles, canvas_extent)?;

        // 1. 3-clip untrimmed (29 frames) normal spatial + temporal blend.
        let ref_29 = naive_multi_clip_stitch(&clips, &tiles, canvas_extent, g, false, true)?;
        let got_29 = run_fused(&clips, &norm_plan, 29, true)?;
        assert!(
            got_29
                .iter()
                .zip(&ref_29)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "3-clip untrimmed fused stitch differed from naive reference"
        );
        // Discarded sentinel (999.0) must never leak into output.
        assert!(got_29.iter().all(|v| v.to_f32().abs() < 100.0));

        // 2. 3-clip trimmed (27 frames, cutting 2 frames off final tail).
        let g_trim = NaiveTemporalGeom {
            out_frames: 27,
            ..g
        };
        let ref_27 = naive_multi_clip_stitch(&clips, &tiles, canvas_extent, g_trim, false, true)?;
        let got_27 = run_fused(&clips, &norm_plan, 27, true)?;
        assert!(
            got_27
                .iter()
                .zip(&ref_27)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "3-clip trimmed fused stitch differed from naive reference"
        );

        // 3. Single-clip (13 frames, empty prev_tail path).
        let g_one = NaiveTemporalGeom {
            out_frames: 13,
            ..g
        };
        let ref_one =
            naive_multi_clip_stitch(&clips[..1], &tiles, canvas_extent, g_one, false, true)?;
        let got_one = run_fused(&clips[..1], &norm_plan, 13, true)?;
        assert!(
            got_one
                .iter()
                .zip(&ref_one)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "1-clip fused stitch differed from naive reference"
        );

        // 4. Reversed spatial stitch matches naive reversed bit-exact and differs from normal.
        let ref_rev = naive_multi_clip_stitch(&clips, &tiles, canvas_extent, g, true, true)?;
        let got_rev = run_fused(&clips, &rev_plan, 29, true)?;
        assert!(
            got_rev
                .iter()
                .zip(&ref_rev)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "reversed fused stitch differed from naive reversed reference"
        );
        assert_ne!(got_rev, got_29);

        // 5. Disabled temporal cross-fade matches naive non-blended bit-exact and differs from blended.
        let ref_notb = naive_multi_clip_stitch(&clips, &tiles, canvas_extent, g, false, false)?;
        let got_notb = run_fused(&clips, &norm_plan, 29, false)?;
        assert!(
            got_notb
                .iter()
                .zip(&ref_notb)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "disabled-temporal fused stitch differed from naive reference"
        );
        assert_ne!(got_notb, got_29);

        // 6. 3-clip trimmed inside clip 2 temporal cross-fade (19 frames, clip 2 starts at 16).
        let g_mid = NaiveTemporalGeom {
            out_frames: 19,
            ..g
        };
        let ref_19 = naive_multi_clip_stitch(&clips, &tiles, canvas_extent, g_mid, false, true)?;
        let got_19 = run_fused(&clips, &norm_plan, 19, true)?;
        assert!(
            got_19
                .iter()
                .zip(&ref_19)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "mid-fade trimmed fused stitch differed from naive reference"
        );

        // 7. Malformed spatial tile geometry (mismatched step, ov == tile_len, trailing OOB tile) rejected.
        let bad_step = VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![0, 2], vec![3]),
            cols: (vec![0], vec![]),
        };
        assert!(SpatialStitchPlan::new(&bad_step, [6, 4]).is_err());
        let bad_ov = VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![0, 0], vec![4]),
            cols: (vec![0], vec![]),
        };
        assert!(SpatialStitchPlan::new(&bad_ov, [4, 4]).is_err());
        let trailing_oob = VaeTiles {
            height: 4,
            width: 4,
            rows: (vec![0], vec![]),
            cols: (vec![0, 4], vec![0]),
        };
        assert!(SpatialStitchPlan::new(&trailing_oob, [4, 4]).is_err());
        Ok(())
    }
}
