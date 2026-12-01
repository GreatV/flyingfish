//! MiniMax-H3 36-layer 3D ViT video VAE decoder on TPU.

use super::{
    TpuBuffer, TpuDevice, TpuExecutable,
    dit_block::{PrefetchStep, plan_prefetch_schedule},
    hlo::{
        VaeBlockHloSpec, VaePostHloSpec, VaePreHloSpec, emit_h3_image_vae_block,
        emit_h3_image_vae_post, emit_h3_image_vae_pre, emit_h3_vae_block_qtiled,
    },
    minimax_h3::stitch_tiles_bf16,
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
}

/// Resident TPU 36-layer 3D video VAE decoder compiled once for a `(model, spatial_latent)` pair.
pub struct TpuVideoVae {
    spec: VaeSpec,
    ckpt: MappedCheckpoint,
    spatial_latent: [usize; 2],
    canvas_extent: [usize; 2],
    tiles: VaeTiles,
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
        let canvas_h = latent_h * spec.spatial_ratio;
        let canvas_w = latent_w * spec.spatial_ratio;
        let tiles = VaeTiles::released(&spec, canvas_h, canvas_w)?;
        let tile_lf = spec.chunk_latents() + spec.overlap_latents();
        let tile_lh = tiles.height / spec.spatial_ratio;
        let tile_lw = tiles.width / spec.spatial_ratio;
        let patches = tile_lf * tile_lh * tile_lw;
        let tokens = patches + spec.registers + 1;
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
        let total_weight_bytes = fixed_bytes + block_bytes * (spec.layers as u64);

        #[cfg(not(test))]
        let (tile_batch, head_chunk, q_tile) = {
            let tb = select_tile_batch(
                tile_count,
                usable_hbm,
                total_weight_bytes,
                tokens,
                spec.dim,
                spec.ffn,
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
                    tile_count,
                    usable_hbm,
                    total_weight_bytes,
                    tokens,
                    spec.dim,
                    spec.ffn,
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

        let compiled_peak = block_exec.compiled_peak_bytes(block_bytes, "video VAE block")?;
        let stream_buf_bytes = (tile_batch * tokens * spec.dim * 4) as u64;
        let footprint = ModelFootprint {
            persistent_hbm_bytes: fixed_bytes + stream_buf_bytes,
            compiled_block_peak_bytes: compiled_peak,
            compiled_block_weight_arg_bytes: block_bytes,
            block_weight_bytes: vec![block_bytes; spec.layers],
        };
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
                let non_weight = compiled_peak.saturating_sub(block_bytes);
                let exec_ws = fixed_bytes + stream_buf_bytes + non_weight;
                let staging = 2 * block_bytes;
                let target_usable = exec_ws + staging + (cap as u64) * block_bytes;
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
        let fixed = load_fixed_weights(dev, &ckpt, &spec, patch_w)?;
        let pinned_mem = dev.pinned_host_memory();
        let mut blocks = Vec::with_capacity(spec.layers);
        for (layer, &placement) in live_plan.blocks.iter().enumerate() {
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
        let clip_frames = self.tile_lf * tr;
        let pre = self.spec.frame_pre_padding();
        let fade = self.spec.frame_overlap();
        let lead = chunk * tr;
        let kept = lead - pre;
        let tail = clip_frames - lead - pre;
        let total_before_trim =
            plan.chunks * kept + if self.spec.token_drop > 0 { tail } else { 0 };

        let t_rot = Instant::now();
        #[cfg(not(test))]
        let rotary = vae_3d_rotary_table(&self.spec, (self.tile_lf, self.tile_lh, self.tile_lw))?;
        #[cfg(test)]
        let rotary = vae_3d_rotary_table_with_transpose(
            &self.spec,
            (self.tile_lf, self.tile_lh, self.tile_lw),
            opts.transpose_rope_hw,
        )?;
        let sem = HostSemantics::ImmutableOnlyDuringCall;
        let rotary_hbm = dev.upload_bf16(
            &rotary,
            &[self.tokens as i64, self.spec.rope_dims as i64],
            sem,
        )?;
        let mut exec_ms = t_rot.elapsed().as_secs_f64() * 1e3;
        let mut cpu_stitch_ms = 0.0f64;

        let channels = self.spec.out_channels;
        let planes_per_clip = channels * clip_frames;
        let tile_plane = self.tiles.height * self.tiles.width;
        let tile_elems = planes_per_clip * tile_plane;
        let canvas_plane = canvas_h * canvas_w;
        let stream_bytes = self.tile_batch * self.tokens * self.spec.dim * 4;
        let post_bytes = self.tile_batch * self.patches * self.patch_w * 2;

        let mut raw_tiles = vec![bf16::ZERO; self.tile_count * tile_elems];
        let mut out_full = vec![bf16::ZERO; channels * total_before_trim * canvas_plane];
        let mut prev_tail = vec![bf16::ZERO; channels * tail * canvas_plane];

        for clip_idx in 0..plan.chunks {
            let t_start = clip_idx * chunk;
            for chunk_start in (0..self.tile_count).step_by(self.tile_batch) {
                let t_e = Instant::now();
                let active = (self.tile_count - chunk_start).min(self.tile_batch);
                let mut z_batch = vec![bf16::ZERO; self.tile_batch * self.patches * c_lat];
                for b in 0..active {
                    let (ly0, lx0) = self.origins[chunk_start + b];
                    let base = b * self.patches * c_lat;
                    for lt in 0..self.tile_lf {
                        let src_t = (t_start + lt).min(latent_frames - 1);
                        for py in 0..self.tile_lh {
                            for px in 0..self.tile_lw {
                                let p_idx = (lt * self.tile_lh + py) * self.tile_lw + px;
                                let tok_off = base + p_idx * c_lat;
                                for c in 0..c_lat {
                                    let idx = ((c * latent_frames + src_t) * latent_h + ly0 + py)
                                        * latent_w
                                        + (lx0 + px);
                                    let val = bf16::from_f32(denorm_ncthw[idx]);
                                    ensure!(val.is_finite(), "video VAE latent overflowed bf16");
                                    z_batch[tok_off + c] = val;
                                }
                            }
                        }
                    }
                }
                let z_buf = dev.upload_bf16(
                    &z_batch,
                    &[self.tile_batch as i64, self.patches as i64, c_lat as i64],
                    sem,
                )?;
                let mut x = self
                    .pre_exec
                    .execute(
                        &[
                            &z_buf,
                            &self.fixed.post_quant_w,
                            &self.fixed.post_quant_b,
                            &self.fixed.proj_in_w,
                            &self.fixed.proj_in_b,
                            &self.fixed.register_tokens,
                        ],
                        &[stream_bytes],
                    )?
                    .pop()
                    .context("video vae_pre returned zero outputs")?;
                drop(z_buf);

                x = self.run_blocks(dev, x, &rotary_hbm, stream_bytes)?;

                let patches_buf = self
                    .post_exec
                    .execute(
                        &[
                            &x,
                            &self.fixed.norm_out_w,
                            &self.fixed.norm_out_b,
                            &self.fixed.proj_out_w,
                            &self.fixed.proj_out_b,
                        ],
                        &[post_bytes],
                    )?
                    .pop()
                    .context("video vae_post returned zero outputs")?;
                drop(x);
                let patches_bf16 = patches_buf.download_bf16()?;
                drop(patches_buf);
                exec_ms += t_e.elapsed().as_secs_f64() * 1e3;

                let t_unpatch = Instant::now();
                for b in 0..active {
                    let src = &patches_bf16
                        [b * self.patches * self.patch_w..(b + 1) * self.patches * self.patch_w];
                    let dst_off = (chunk_start + b) * tile_elems;
                    unpatchify_video_tile_bf16(
                        src,
                        &mut raw_tiles[dst_off..dst_off + tile_elems],
                        (self.tile_lf, self.tile_lh, self.tile_lw),
                        (channels, tr, self.spec.spatial_ratio),
                    );
                }
                cpu_stitch_ms += t_unpatch.elapsed().as_secs_f64() * 1e3;
            }

            let t_stitch = Instant::now();
            #[cfg(not(test))]
            let clip_canvas = stitch_tiles_bf16(
                &raw_tiles,
                &self.tiles,
                planes_per_clip,
                [canvas_h, canvas_w],
            )?;
            #[cfg(test)]
            let clip_canvas = if opts.reverse_spatial_stitch {
                stitch_tiles_reversed_bf16(
                    &raw_tiles,
                    &self.tiles,
                    planes_per_clip,
                    [canvas_h, canvas_w],
                )?
            } else {
                stitch_tiles_bf16(
                    &raw_tiles,
                    &self.tiles,
                    planes_per_clip,
                    [canvas_h, canvas_w],
                )?
            };
            let dst_first = clip_idx * kept;
            #[cfg(not(test))]
            let do_temporal_blend = clip_idx > 0 && fade > 0;
            #[cfg(test)]
            let do_temporal_blend = clip_idx > 0 && fade > 0 && !opts.disable_temporal_blend;
            if do_temporal_blend {
                blend_temporal_bf16(
                    &prev_tail,
                    &clip_canvas,
                    &mut out_full,
                    TemporalBlendShape {
                        channels,
                        fade,
                        plane: canvas_plane,
                        tail_frames: tail,
                        clip_frames,
                        pre,
                        total_frames: total_before_trim,
                        dst_first,
                    },
                );
                copy_frames_bf16(
                    &clip_canvas,
                    &mut out_full,
                    FrameCopyShape {
                        channels,
                        plane: canvas_plane,
                        src_frames: clip_frames,
                        src_first: pre + fade,
                        dst_frames: total_before_trim,
                        dst_first: dst_first + fade,
                        count: kept - fade,
                    },
                );
            } else {
                copy_frames_bf16(
                    &clip_canvas,
                    &mut out_full,
                    FrameCopyShape {
                        channels,
                        plane: canvas_plane,
                        src_frames: clip_frames,
                        src_first: pre,
                        dst_frames: total_before_trim,
                        dst_first,
                        count: kept,
                    },
                );
            }
            if self.spec.token_drop > 0 {
                copy_frames_bf16(
                    &clip_canvas,
                    &mut prev_tail,
                    FrameCopyShape {
                        channels,
                        plane: canvas_plane,
                        src_frames: clip_frames,
                        src_first: lead + pre,
                        dst_frames: tail,
                        dst_first: 0,
                        count: tail,
                    },
                );
            }
            cpu_stitch_ms += t_stitch.elapsed().as_secs_f64() * 1e3;
        }

        let t_fin = Instant::now();
        if self.spec.token_drop > 0 {
            copy_frames_bf16(
                &prev_tail,
                &mut out_full,
                FrameCopyShape {
                    channels,
                    plane: canvas_plane,
                    src_frames: tail,
                    src_first: 0,
                    dst_frames: total_before_trim,
                    dst_first: plan.chunks * kept,
                    count: tail,
                },
            );
        }
        let output = if plan.frames == total_before_trim {
            out_full
        } else {
            let mut trimmed = vec![bf16::ZERO; channels * plan.frames * canvas_plane];
            copy_frames_bf16(
                &out_full,
                &mut trimmed,
                FrameCopyShape {
                    channels,
                    plane: canvas_plane,
                    src_frames: total_before_trim,
                    src_first: 0,
                    dst_frames: plan.frames,
                    dst_first: 0,
                    count: plan.frames,
                },
            );
            trimmed
        };
        cpu_stitch_ms += t_fin.elapsed().as_secs_f64() * 1e3;

        ensure!(
            output.iter().all(|v| v.is_finite()),
            "video VAE output contains non-finite value"
        );
        drop(rotary_hbm);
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
        rotary_hbm: &TpuBuffer,
        stream_bytes: usize,
    ) -> Result<TpuBuffer> {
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
            ev.wait()
                .with_context(|| format!("video VAE block {layer} execute"))?;
            x = outs
                .pop()
                .context("video vae_block returned zero outputs")?;
            if step.release_after {
                active_slot = None;
            }
        }
        ensure!(
            active_slot.is_none() && prefetched_slot.is_none(),
            "TpuVideoVae leaked block staging slot"
        );
        Ok(x)
    }
}

/// Converts ImageNet-normalized BF16 `[3, frames, height, width]` video canvas to F32-denormalized
/// RGB8 `[frames, height, width, 3]` clamped to `[0, 1]`.
pub fn video_rgb8(canvas_bf16: &[bf16], frames: usize, extent: [usize; 2]) -> Result<Vec<u8>> {
    let [height, width] = extent;
    let plane = frames
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .context("video_rgb8 extent overflow")?;
    ensure!(
        canvas_bf16.len() == 3 * plane,
        "video_rgb8 input len {} != {}",
        canvas_bf16.len(),
        3 * plane
    );
    let mean = VAE_PIXEL_MEAN.map(|v| v as f32);
    let std = VAE_PIXEL_STD.map(|v| v as f32);
    let mut rgb = vec![0u8; 3 * plane];
    for idx in 0..plane {
        for (c, (&s, &m)) in std.iter().zip(&mean).enumerate() {
            let v = canvas_bf16[c * plane + idx].to_f32() * s + m;
            ensure!(v.is_finite(), "video_rgb8 encountered non-finite pixel");
            rgb[idx * 3 + c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok(rgb)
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
    if q_tile >= 128 && batch * tokens * 4 * q_tile > MAX_VMEM_SCORE_TILE_BYTES {
        q_tile = 128;
    }
    let head_chunk = if heads.is_multiple_of(2)
        && batch * 2 * tokens * 4 * q_tile <= MAX_VMEM_SCORE_TILE_BYTES
    {
        2
    } else {
        1
    };
    (head_chunk, q_tile)
}

fn estimated_block_workspace_bytes(
    batch: usize,
    tokens: usize,
    dim: usize,
    ffn: usize,
    qtiled: bool,
) -> u64 {
    let b = batch as u64;
    let t = tokens as u64;
    let d = dim as u64;
    let f = ffn as u64;
    // x F32 + QKV BF16 + FFN up/act BF16 + attention scores.
    let base = b * t * (d * 4 + 3 * d * 2 + 3 * f * 2);
    let attn = if qtiled {
        (MAX_VMEM_SCORE_TILE_BYTES as u64) * 2
    } else {
        // Direct [B, heads=32, tok, tok] F32 + BF16.
        b * 32 * t * t * 6
    };
    base + attn + 128 * MIB
}

/// Derives tile batch size in `1..=tile_count` minimizing iteration count (`ceil(tile_count / b)`)
/// under both VMEM score-tile legality (`b * tokens * 4 * 128 <= MAX_VMEM_SCORE_TILE_BYTES` when
/// Q-tiled) and continuous transient HBM workspace budget (`<= usable_hbm / 12` and fitting
/// `total_weight_bytes + ws <= usable_hbm`).
fn select_tile_batch(
    tile_count: usize,
    usable_hbm: u64,
    total_weight_bytes: u64,
    tokens: usize,
    dim: usize,
    ffn: usize,
    qtiled: bool,
) -> usize {
    let vmem_cap = if qtiled && tokens > 256 {
        (MAX_VMEM_SCORE_TILE_BYTES / (tokens * 4 * 128)).max(1)
    } else {
        tile_count.max(1)
    };
    let max_b = tile_count.min(vmem_cap).max(1);
    let ws_budget = usable_hbm / 12;
    let mut best_b = 1usize;
    let mut best_iters = tile_count;
    for b in (1..=max_b).rev() {
        let iters = tile_count.div_ceil(b);
        let ws = estimated_block_workspace_bytes(b, tokens, dim, ffn, qtiled);
        let fits_all = ws <= ws_budget && total_weight_bytes.saturating_add(ws) <= usable_hbm;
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
    let patches = lf * lh * lw;
    let tokens = patches + spec.registers + 1;
    let mut table = vec![bf16::ZERO; tokens * spec.rope_dims];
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

/// Unpatchifies `[lf*lh*lw, C*tr*sr*sr]` BF16 tile output into planar `[C * (lf*tr), lh*sr, lw*sr]` BF16.
fn unpatchify_video_tile_bf16(
    patches: &[bf16],
    planar: &mut [bf16],
    (lf, lh, lw): (usize, usize, usize),
    (channels, tr, sr): (usize, usize, usize),
) {
    let clip_frames = lf * tr;
    let tile_h = lh * sr;
    let tile_w = lw * sr;
    let tile_plane = tile_h * tile_w;
    let patch_w = channels * tr * sr * sr;
    for lt in 0..lf {
        for ly in 0..lh {
            for lx in 0..lw {
                let p_idx = (lt * lh + ly) * lw + lx;
                let mut src = p_idx * patch_w;
                for c in 0..channels {
                    for pt in 0..tr {
                        let frame = lt * tr + pt;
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

fn linear_blend_bf16(a: bf16, b: bf16, position: usize, extent: usize) -> bf16 {
    let p = bf16::from_f32(position as f32).to_f32();
    let w = bf16::from_f32(p / extent as f32);
    let inv = bf16::from_f32(1.0_f32 - w.to_f32());
    let ta = bf16::from_f32(a.to_f32() * inv.to_f32());
    let tb = bf16::from_f32(b.to_f32() * w.to_f32());
    bf16::from_f32(ta.to_f32() + tb.to_f32())
}

#[cfg(test)]
fn stitch_tiles_reversed_bf16(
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
    ensure!(
        tiles_data.len() == rows * cols * tile_size,
        "stitch_tiles_reversed_bf16 tile buffer length mismatch"
    );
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
                    v = linear_blend_bf16(v, a, y, row_overlaps[r - 1]);
                }
                if c_tile > 0 && x < col_overlaps[c_tile - 1] {
                    let left_x = x + tile_w - col_overlaps[c_tile - 1];
                    let left_tile = (r * cols + c_tile - 1) * tile_size;
                    let a = tiles_data[left_tile + base + y * tile_w + left_x];
                    v = linear_blend_bf16(v, a, x, col_overlaps[c_tile - 1]);
                }
                canvas[ch * canvas_plane + y_out * canvas_w + x_out] = v;
            }
        }
    }
    Ok(canvas)
}

struct TemporalBlendShape {
    channels: usize,
    fade: usize,
    plane: usize,
    tail_frames: usize,
    clip_frames: usize,
    pre: usize,
    total_frames: usize,
    dst_first: usize,
}

fn blend_temporal_bf16(
    prev_tail: &[bf16],
    clip_canvas: &[bf16],
    out: &mut [bf16],
    s: TemporalBlendShape,
) {
    for c in 0..s.channels {
        for f in 0..s.fade {
            let a_base = (c * s.tail_frames + f) * s.plane;
            let b_base = (c * s.clip_frames + s.pre + f) * s.plane;
            let o_base = (c * s.total_frames + s.dst_first + f) * s.plane;
            for p in 0..s.plane {
                out[o_base + p] =
                    linear_blend_bf16(prev_tail[a_base + p], clip_canvas[b_base + p], f, s.fade);
            }
        }
    }
}

struct FrameCopyShape {
    channels: usize,
    plane: usize,
    src_frames: usize,
    src_first: usize,
    dst_frames: usize,
    dst_first: usize,
    count: usize,
}

fn copy_frames_bf16(src: &[bf16], dst: &mut [bf16], s: FrameCopyShape) {
    let span = s.count * s.plane;
    for c in 0..s.channels {
        let a = (c * s.src_frames + s.src_first) * s.plane;
        let b = (c * s.dst_frames + s.dst_first) * s.plane;
        dst[b..b + span].copy_from_slice(&src[a..a + span]);
    }
}

fn read_f32_ckpt(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let view = ckpt.tensor(name)?;
    ensure!(
        view.dtype() == Dtype::F32 && view.shape() == expected_shape,
        "{name} dtype/shape mismatch: {:?} {:?} != F32 {:?}",
        view.dtype(),
        view.shape(),
        expected_shape
    );
    let data = view.data();
    let expected_elems: usize = expected_shape.iter().product();
    ensure!(
        data.len() == expected_elems * 4,
        "{name} byte len {} != {}",
        data.len(),
        expected_elems * 4
    );
    let mut out = Vec::with_capacity(expected_elems);
    for &chunk in data.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        ensure!(v.is_finite(), "{name} contains non-finite value");
        out.push(v);
    }
    Ok(out)
}

fn read_f32_cast_bf16(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<bf16>> {
    let vals = read_f32_ckpt(ckpt, name, expected_shape)?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        let b = bf16::from_f32(v);
        ensure!(b.is_finite(), "{name} overflowed bf16 on cast");
        out.push(b);
    }
    Ok(out)
}

fn load_fixed_weights(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    spec: &VaeSpec,
    patch_w: usize,
) -> Result<VideoVaeFixedWeights> {
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let c = spec.latent_channels;
    let d = spec.dim;
    let regs = spec.registers;
    Ok(VideoVaeFixedWeights {
        post_quant_w: dev.upload_bf16(
            &read_f32_cast_bf16(ckpt, "post_quant_conv.weight", &[c, c, 1, 1, 1])?,
            &[c as i64, c as i64],
            sem,
        )?,
        post_quant_b: dev.upload_bf16(
            &read_f32_cast_bf16(ckpt, "post_quant_conv.bias", &[c])?,
            &[c as i64],
            sem,
        )?,
        proj_in_w: dev.upload_bf16(
            &read_f32_cast_bf16(ckpt, "decoder.proj_in.weight", &[d, c])?,
            &[d as i64, c as i64],
            sem,
        )?,
        proj_in_b: dev.upload_bf16(
            &read_f32_cast_bf16(ckpt, "decoder.proj_in.bias", &[d])?,
            &[d as i64],
            sem,
        )?,
        register_tokens: dev.upload_bf16(
            &read_f32_cast_bf16(ckpt, "decoder.register_tokens", &[1, regs, d])?,
            &[regs as i64, d as i64],
            sem,
        )?,
        norm_out_w: dev.upload_f32(
            &read_f32_ckpt(ckpt, "decoder.norm_out.weight", &[d])?,
            &[d as i64],
            sem,
        )?,
        norm_out_b: dev.upload_f32(
            &read_f32_ckpt(ckpt, "decoder.norm_out.bias", &[d])?,
            &[d as i64],
            sem,
        )?,
        proj_out_w: dev.upload_bf16(
            &read_f32_cast_bf16(ckpt, "decoder.proj_out.weight", &[patch_w, d])?,
            &[patch_w as i64, d as i64],
            sem,
        )?,
        proj_out_b: dev.upload_bf16(
            &read_f32_cast_bf16(ckpt, "decoder.proj_out.bias", &[patch_w])?,
            &[patch_w as i64],
            sem,
        )?,
    })
}

fn load_block_buffers(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    spec: &VaeSpec,
    layer: usize,
    target_memory: Option<&MemoryKindInfo>,
) -> Result<VideoVaeBlockBuffers> {
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let d = spec.dim;
    let f = spec.ffn;
    let f2 = 2 * f;
    let p = format!("decoder.transformer_blocks.{layer}");
    let up_f32 = |suffix: &str, shape: &[usize]| -> Result<TpuBuffer> {
        let data = read_f32_ckpt(ckpt, &format!("{p}.{suffix}"), shape)?;
        let dims: Vec<i64> = shape.iter().map(|&v| v as i64).collect();
        dev.upload_f32_to_memory(&data, &dims, sem, target_memory)
    };
    let up_bf16 = |suffix: &str, shape: &[usize]| -> Result<TpuBuffer> {
        let data = read_f32_cast_bf16(ckpt, &format!("{p}.{suffix}"), shape)?;
        let dims: Vec<i64> = shape.iter().map(|&v| v as i64).collect();
        dev.upload_bf16_to_memory(&data, &dims, sem, target_memory)
    };
    Ok(VideoVaeBlockBuffers {
        norm1_w: up_f32("norm1.weight", &[d])?,
        wq: up_bf16("attn.to_q.weight", &[d, d])?,
        bq: up_bf16("attn.to_q.bias", &[d])?,
        wk: up_bf16("attn.to_k.weight", &[d, d])?,
        bk: up_bf16("attn.to_k.bias", &[d])?,
        wv: up_bf16("attn.to_v.weight", &[d, d])?,
        bv: up_bf16("attn.to_v.bias", &[d])?,
        wout: up_bf16("attn.to_out.0.weight", &[d, d])?,
        bout: up_bf16("attn.to_out.0.bias", &[d])?,
        scale1: up_f32("scale1", &[d])?,
        norm2_w: up_f32("norm2.weight", &[d])?,
        wff0: up_bf16("ff.net.0.proj.weight", &[f2, d])?,
        bff0: up_bf16("ff.net.0.proj.bias", &[f2])?,
        wff2: up_bf16("ff.net.2.weight", &[d, f])?,
        bff2: up_bf16("ff.net.2.bias", &[d])?,
        scale2: up_f32("scale2", &[d])?,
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

    #[test]
    fn video_vae_runtime_bytes_placement_and_3d_unpatchify_temporal_blend() -> Result<()> {
        let spec = test_video_vae_spec();
        let blk = video_vae_block_runtime_bytes(&spec);
        assert_eq!(blk, 134_303_744);
        let fixed = video_vae_fixed_runtime_bytes(&spec, 1797);
        assert_eq!(fixed, 12_897_936);
        // 36 blocks + fixed heads (excluding rotary 172,512 B) = 4,847,660,208 B.
        assert_eq!(blk * 36 + fixed - 1797 * 48 * 2, 4_847_660_208);

        // v5e1 (16.91 GB HBM) and v6e1 (33.55 GB HBM) both place all 36 blocks HBM-resident.
        let v5e_b = select_tile_batch(28, 15 * GIB, blk * 36 + fixed, 1797, 2048, 8192, true);
        assert_eq!(v5e_b, 7);
        let v6e_b = select_tile_batch(28, 30 * GIB, blk * 36 + fixed, 1797, 2048, 8192, true);
        assert_eq!(v6e_b, 14);
        // Continuous HBM/VMEM scaling with no 20 GiB cliff: 18 GiB picks 10 (3 iters), 10 GiB drops below 7,
        // and 64 GiB with smaller 512-token tiles batches all 28 tiles (exceeding the old hardcoded cap of 14).
        assert_eq!(
            select_tile_batch(28, 18 * GIB, blk * 36 + fixed, 1797, 2048, 8192, true),
            10
        );
        assert_eq!(
            select_tile_batch(28, 10 * GIB, blk * 36 + fixed, 1797, 2048, 8192, true),
            5
        );
        assert_eq!(
            select_tile_batch(28, 64 * GIB, blk * 36 + fixed, 512, 2048, 8192, true),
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
        let prev_tail = vec![bf16::from_f32(10.0); 5];
        let mut clip = vec![bf16::ZERO; 10];
        for f in 0..5 {
            clip[3 + f] = bf16::from_f32(20.0);
        }
        let mut out = vec![bf16::ZERO; 10];
        blend_temporal_bf16(
            &prev_tail,
            &clip,
            &mut out,
            TemporalBlendShape {
                channels: 1,
                fade: 5,
                plane: 1,
                tail_frames: 5,
                clip_frames: 10,
                pre: 3,
                total_frames: 10,
                dst_first: 2,
            },
        );
        assert_eq!(out[2], bf16::from_f32(10.0));
        assert_eq!(
            out[3],
            linear_blend_bf16(bf16::from_f32(10.0), bf16::from_f32(20.0), 1, 5)
        );
        assert_eq!(
            out[6],
            linear_blend_bf16(bf16::from_f32(10.0), bf16::from_f32(20.0), 4, 5)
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
        let norm_s = stitch_tiles_bf16(&raw, &tiles, 1, [6, 6])?;
        let rev_s = stitch_tiles_reversed_bf16(&raw, &tiles, 1, [6, 6])?;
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
}
