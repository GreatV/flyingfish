//! MiniMax-H3 video DiT on TPU: online-softmax Q+K-tiled FlashAttention, row-chunked SwiGLU FFN,
//! online rank-128 Turbo LoRA, 3-modality AdaLN, dual Euler sampling, and denormalized decoder handoff.

use super::{
    TpuBuffer, TpuDevice, TpuExecutable,
    dit_block::{
        StackStepStats, TpuAdalnCache, active_h3_block_bytes_from_ckpt,
        compute_all_adaln_tables_h3, log_unaligned_scratch_once, read_bf16_ckpt, read_f32_ckpt,
    },
    hlo::{
        DitBlockHloSpec, VideoNormOutHeadsHloSpec, VideoProjInHloSpec, emit_h3_dit_block,
        emit_h3_video_norm_out_heads, emit_h3_video_proj_in_pack,
    },
    pjrt::HostSemantics,
    plan::{BlockPlacement, ModelFootprint, TpuPlacementPlan, TpuTopology},
};
use crate::format::checkpoint::MappedCheckpoint;
use crate::models::minimax_h3::AdalnPlan;
use crate::models::minimax_h3::AudioVaeSpec;
use crate::models::minimax_h3::Geometry;
use crate::models::minimax_h3::H3Spec;
use crate::models::minimax_h3::PackedLayout;
use crate::models::minimax_h3::RowTimesteps;
use crate::models::minimax_h3::Schedule;
use crate::models::minimax_h3::VaeSpec;
use crate::models::minimax_h3::rotary_rows;
use crate::models::minimax_h3::unpatchify_latents;
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde::Serialize;
use std::{path::Path, time::Instant};

#[cfg(test)]
mod isolated;
mod refiner;
mod stack;

#[cfg(test)]
use isolated::build_video_row_timesteps;
#[cfg(test)]
pub(crate) use isolated::{
    run_flash_attention_isolated, run_lora_branch_isolated, run_single_video_block_isolated,
    run_single_video_block_zero_scale_pair, run_video_norm_out_heads_isolated,
    run_video_proj_in_pack_isolated, run_video_refiner_isolated,
};
use refiner::TpuVideoTextRefiner;
use stack::{TpuVideoBlockStack, build_video_schedule_plan, open_lora_checkpoint};
pub(crate) use stack::{refiner_fits_pinned_host, video_refiner_weight_bytes};

/// Default query tile size for video DiT attention (`256` when `rows > 256`).
pub fn default_video_q_tile(rows: usize) -> usize {
    if rows > 256 { 256 } else { 0 }
}

/// Default key tile size for online-softmax FlashAttention (`1024` when `rows > 1024`).
pub fn default_video_k_tile(rows: usize) -> usize {
    if rows > 1024 { 1024 } else { 0 }
}

/// Default FFN token chunk size (`8192` when `rows > 8192`).
pub fn default_video_ffn_chunk(rows: usize) -> usize {
    if rows > 8192 { 8192 } else { 0 }
}

/// Default head chunk count dividing `heads` for video DiT attention.
pub fn default_video_head_chunk(rows: usize, heads: usize) -> usize {
    if rows <= 1024 && heads.is_multiple_of(4) {
        4
    } else if heads.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// Default `norm_out` + `proj_out` F32 head row chunk (`8192` when `gen_rows > 8192`).
pub fn default_video_norm_out_chunk(gen_rows: usize) -> usize {
    if gen_rows > 8192 { 8192 } else { 0 }
}

/// Per-call control overrides for [`TpuVideoDit::sample_latents_with_overrides`] requiring zero weight reload or recompile.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct VideoSampleOverrides {
    pub lora_scale_override: Option<f32>,
    pub unpin_keyframe_timestep: bool,
    pub mutate_keyframe_rows: bool,
    pub wrong_euler_sign: bool,
}

/// Execution options for [`TpuVideoDit::load`].
#[derive(Clone, Debug, Default)]
pub struct TpuVideoDitOptions {
    pub hbm_reserve_bytes: u64,
}

/// Test-only discriminating-control options for [`run_single_video_block_isolated`].
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct VideoDitControls {
    pub mask_last_key_tile: bool,
    pub transpose_rope_hw: bool,
    pub repeat_ffn_input: bool,
}

/// Per-run telemetry for [`TpuVideoDit::sample_latents`].
#[derive(Clone, Debug, Serialize)]
pub struct VideoDitReport {
    pub rows: usize,
    pub text_rows: usize,
    pub condition_video_rows: usize,
    pub audio_rows: usize,
    pub gen_video_rows: usize,
    pub evaluations: usize,
    pub q_tile: usize,
    pub k_tile: usize,
    pub ffn_chunk: usize,
    pub lora_rank: usize,
    pub lora_scale: f32,
    pub active_block_bytes: u64,
    pub compiled_block_peak_bytes: u64,
    pub hbm_resident_blocks: usize,
    pub pinned_host_blocks: usize,
    pub pageable_host_blocks: usize,
    pub disk_streamed_blocks: usize,
    pub anchor_bit_diffs: usize,
    pub load_open_ms: f64,
    pub load_adaln_ms: f64,
    pub load_compile_ms: f64,
    pub load_blocks_ms: f64,
    pub load_refiner_ms: f64,
    pub refiner_ms: f64,
    pub sample_ms: f64,
    pub step_stats: Vec<StackStepStats>,
}

/// Raw packed sampling output of [`TpuVideoDit::sample_latents`].
#[derive(Clone, Debug)]
pub struct VideoSampleOutput {
    pub packed_video_rows: Vec<f32>,
    pub packed_audio_rows: Vec<f32>,
    pub step0_video_velocity: Vec<f32>,
    pub step0_audio_velocity: Vec<f32>,
    pub anchor_bit_diffs: usize,
    pub report: VideoDitReport,
}

/// Sampled video and audio outputs plus denormalized F32 decoder inputs ready for 3D Video VAE and Audio VAE.
#[derive(Clone, Debug)]
pub struct VideoLatentsHandoff {
    pub video_shape: [usize; 5],
    pub video_latents: Vec<f32>,
    pub audio_shape: [usize; 3],
    pub audio_latents: Vec<f32>,
    pub packed_video_rows: Vec<f32>,
    pub packed_audio_rows: Vec<f32>,
    pub step0_video_velocity: Vec<f32>,
    pub step0_audio_velocity: Vec<f32>,
    pub anchor_bit_diffs: usize,
}

/// Inputs for single-block isolated execution (Stages 6A.1 and 14.375 s OOM proof).
#[cfg(test)]
pub(crate) struct SingleBlockInput<'a> {
    pub x: &'a [bf16],
    pub position_ids: &'a [[f64; 3]],
    pub token_tags: &'a [u8],
    pub timestep_indices: &'a [u32],
    pub timesteps: &'a [f32],
    pub opts: VideoDitControls,
}

/// Output and memory telemetry from single-block isolated execution.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct SingleBlockOutput {
    pub output: Vec<bf16>,
    pub compiled_peak_bytes: u64,
    pub active_block_bytes: u64,
    pub ffn_chunk: usize,
}

/// Applies `x = r * x + (1 - r) * (x + (1 - t) * v)` in place on F32 latents (`engine_minimax_h3.rs:8129-8156`).
pub fn euler_update_slice(
    x: &mut [f32],
    v: &[f32],
    grid: &Schedule,
    step_idx: usize,
) -> Result<()> {
    #[cfg(not(test))]
    {
        euler_update_slice_inner(x, v, grid, step_idx)
    }
    #[cfg(test)]
    {
        euler_update_slice_with_sign(x, v, grid, step_idx, false)
    }
}

#[cfg(test)]
pub(crate) fn euler_update_slice_with_sign(
    x: &mut [f32],
    v: &[f32],
    grid: &Schedule,
    step_idx: usize,
    wrong_sign: bool,
) -> Result<()> {
    euler_update_slice_inner(x, v, grid, step_idx, wrong_sign)
}

fn euler_update_slice_inner(
    x: &mut [f32],
    v: &[f32],
    grid: &Schedule,
    step_idx: usize,
    #[cfg(test)] wrong_sign: bool,
) -> Result<()> {
    ensure!(
        x.len() == v.len() && step_idx + 1 < grid.sigmas.len() && step_idx < grid.timesteps.len(),
        "Euler update slice or schedule mismatch: x={} v={} step={} sigmas={}",
        x.len(),
        v.len(),
        step_idx,
        grid.sigmas.len()
    );
    let raw_step = 1.0f32 - grid.timesteps[step_idx];
    #[cfg(not(test))]
    let step = raw_step;
    #[cfg(test)]
    let step = if wrong_sign { -raw_step } else { raw_step };
    let ratio = grid.sigmas[step_idx + 1] / grid.sigmas[step_idx];
    let one_minus_ratio = 1.0f32 - ratio;
    for (xi, &vi) in x.iter_mut().zip(v.iter()) {
        *xi = ratio * *xi + one_minus_ratio * (*xi + step * vi);
    }
    Ok(())
}

/// Unpatchifies generated video rows to NCTHW and stereo audio rows to NCL, both denormalized F32
/// (`engine_minimax_h3_pipeline.rs:372-414`).
pub fn decoder_handoff(
    (spec, vae, audio_spec): (&H3Spec, &VaeSpec, &AudioVaeSpec),
    (geometry, layout): (&Geometry, &PackedLayout),
    (video_rows, audio_rows): (&[f32], &[f32]),
) -> Result<(Vec<f32>, Vec<f32>)> {
    let width = spec.video_row_width();
    ensure!(
        video_rows.len() == layout.video_indices.len() * width
            && audio_rows.len() == layout.audio_indices.len() * spec.audio_in_channels
            && spec.in_channels == vae.latent_channels
            && spec.audio_in_channels == audio_spec.latent_channels,
        "decoder handoff differs from packed video/audio extents"
    );
    let generated = &video_rows[layout.condition_video_rows * width..];
    let mut video_latents = unpatchify_latents(
        generated,
        (
            vae.latent_channels,
            geometry.latent_frames,
            geometry.latent_height,
            geometry.latent_width,
        ),
        spec.patch,
    );
    let plane = geometry.latent_frames * geometry.latent_height * geometry.latent_width;
    for (c, chunk) in video_latents.chunks_mut(plane).enumerate() {
        let std = vae.latents_std[c];
        let mean = vae.latents_mean[c];
        for v in chunk {
            *v = *v * std + mean;
        }
    }
    let (ac, latents) = (audio_spec.latent_channels, geometry.audio_latents);
    ensure!(
        audio_rows.len() == 2 * latents * ac,
        "stereo audio row len {} != 2 * {latents} * {ac}",
        audio_rows.len()
    );
    let mut audio_latents = vec![0.0f32; audio_rows.len()];
    for ch in 0..2 {
        for t in 0..latents {
            for c in 0..ac {
                audio_latents[(ch * ac + c) * latents + t] =
                    audio_rows[(ch * latents + t) * ac + c] * audio_spec.latents_std[c]
                        + audio_spec.latents_mean[c];
            }
        }
    }
    Ok((video_latents, audio_latents))
}

/// Resident TPU MiniMax-H3 video DiT loaded once for `(transformer, lora, layout, schedule)`.
pub struct TpuVideoDit {
    spec: H3Spec,
    layout: PackedLayout,
    video_grid: Schedule,
    audio_grid: Schedule,
    evaluations: usize,
    text_rows: usize,
    condition_video_rows: usize,
    audio_rows: usize,
    gen_video_rows: usize,
    total_rows: usize,
    q_tile: usize,
    k_tile: usize,
    ffn_chunk: usize,
    lora_rank: usize,
    lora_scale: f32,
    active_block_bytes: u64,
    compiled_block_peak_bytes: u64,
    ckpt: MappedCheckpoint,
    lora_ckpt: Option<MappedCheckpoint>,
    lora_scale_hbm: Option<TpuBuffer>,
    norm_out_adaln_hbm: TpuBuffer,
    block_exec: TpuExecutable,
    proj_in_exec: TpuExecutable,
    norm_out_heads_exec: TpuExecutable,
    proj_in_w: TpuBuffer,
    proj_in_b: TpuBuffer,
    audio_proj_in_w: TpuBuffer,
    audio_proj_in_b: TpuBuffer,
    norm_out_w: TpuBuffer,
    proj_out_w: TpuBuffer,
    proj_out_b: TpuBuffer,
    audio_proj_out_w: TpuBuffer,
    audio_proj_out_b: TpuBuffer,
    step_row_pairs_hbm: Vec<TpuBuffer>,
    step_row_timesteps_hbm: Vec<TpuBuffer>,
    #[cfg(test)]
    adaln_plan: AdalnPlan,
    rotary_hbm: TpuBuffer,
    live_topology: TpuTopology,
    stack: TpuVideoBlockStack,
    refiner: TpuVideoTextRefiner,
    load_open_ms: f64,
    load_adaln_ms: f64,
    load_compile_ms: f64,
    load_blocks_ms: f64,
    load_refiner_ms: f64,
}

impl TpuVideoDit {
    /// Loads MiniMax-H3 video DiT weights, precomputes compact AdaLN tables, compiles StableHLO executables,
    /// and derives the HBM/pinned-host/disk placement plan from live TPU topology.
    pub fn load(
        dev: &TpuDevice,
        transformer_dir: &Path,
        lora_path: Option<&Path>,
        layout: &PackedLayout,
        (evaluations, shifts): (usize, (f64, f64)),
        opts: TpuVideoDitOptions,
    ) -> Result<Self> {
        let hbm_reserve_bytes = opts.hbm_reserve_bytes;
        let t_open = Instant::now();
        let config_path = transformer_dir.join("config.json");
        let spec = H3Spec::parse(&serde_json::from_slice(
            &std::fs::read(&config_path)
                .with_context(|| format!("read {}", config_path.display()))?,
        )?)?;
        ensure!(
            !spec.is_hyperflow()?,
            "TpuVideoDit expects MiniMax-H3 dense transformer, got HyperFlow config"
        );
        let text_rows = layout.text_indices.len();
        let cond_rows = layout.condition_video_rows;
        let audio_rows = layout.audio_indices.len();
        let video_rows = layout.video_indices.len();
        ensure!(
            video_rows > cond_rows,
            "packed layout has no generated video rows"
        );
        let gen_video_rows = video_rows - cond_rows;
        let total_rows = layout.rows();
        ensure!(
            text_rows + cond_rows + audio_rows + gen_video_rows == total_rows,
            "packed layout row sum mismatch"
        );
        // Verify contiguous [text | cond_video | audio | gen_video] layout expected by proj_in/norm_out_heads.
        let audio_start = text_rows + cond_rows;
        let gen_start = audio_start + audio_rows;
        ensure!(
            layout
                .text_indices
                .iter()
                .enumerate()
                .all(|(i, &v)| v as usize == i)
                && layout.video_indices[..cond_rows]
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v as usize == text_rows + i)
                && layout
                    .audio_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v as usize == audio_start + i)
                && layout.video_indices[cond_rows..]
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v as usize == gen_start + i),
            "TpuVideoDit requires contiguous [text | cond_video | audio | gen_video] layout"
        );

        let ckpt = MappedCheckpoint::open_component(transformer_dir, "diffusion_pytorch_model")?;
        let _manifest = ckpt.minimax_h3_manifest(&spec)?;
        let (lora_ckpt, lora_rank, lora_scale) = match lora_path {
            Some(p) => {
                let (lc, r, s) = open_lora_checkpoint(p, &spec)?;
                (Some(lc), r, s)
            }
            None => (None, 0, 0.0),
        };

        let (video_grid, audio_grid, row_plan) =
            build_video_schedule_plan(layout, evaluations, shifts)?;
        let adaln_plan = AdalnPlan::build(layout, &row_plan)?;
        let load_open_ms = t_open.elapsed().as_secs_f64() * 1e3;

        let t_adaln = Instant::now();
        let mut unaligned = Vec::new();
        let mut adaln_cache = TpuAdalnCache::default();
        adaln_cache.ensure_all_for_plan(&adaln_plan, |p| {
            compute_all_adaln_tables_h3(dev, &spec, &ckpt, p, &mut unaligned)
        })?;
        let sem = HostSemantics::ImmutableOnlyDuringCall;
        let norm_out_adaln_hbm = dev.upload_bf16(
            adaln_cache.norm_out(),
            &[adaln_plan.timesteps.len() as i64, 2, spec.hidden as i64],
            sem,
        )?;
        let load_adaln_ms = t_adaln.elapsed().as_secs_f64() * 1e3;

        let t_compile = Instant::now();
        let head_chunk = default_video_head_chunk(total_rows, spec.heads);
        let (q_tile, k_tile, ffn_chunk) = (
            default_video_q_tile(total_rows),
            default_video_k_tile(total_rows),
            default_video_ffn_chunk(total_rows),
        );
        let adaln_pairs = adaln_plan.pairs.len();
        let block_exec = dev.compile_mlir(&emit_h3_dit_block(&DitBlockHloSpec {
            rows: total_rows,
            hidden: spec.hidden,
            heads: spec.heads,
            head_dim: spec.head_dim,
            ffn: spec.ffn,
            rotary_dim: 6 * spec.rope_freq_dim,
            head_chunk,
            q_tile,
            k_tile,
            ffn_chunk,
            #[cfg(test)]
            repeat_ffn_input: false,
            lora_rank,
            #[cfg(test)]
            mask_last_key_tile: false,
            adaln_pairs,
            norm_eps: spec.norm_eps,
            qk_norm_eps: spec.qk_norm_eps,
        })?)?;
        let proj_in_exec = dev.compile_mlir(&emit_h3_video_proj_in_pack(&VideoProjInHloSpec {
            text_rows,
            condition_video_rows: cond_rows,
            audio_rows,
            gen_video_rows,
            video_patch_dim: spec.video_row_width(),
            audio_dim: spec.audio_in_channels,
            hidden: spec.hidden,
        })?)?;
        let norm_out_heads_exec =
            dev.compile_mlir(&emit_h3_video_norm_out_heads(&VideoNormOutHeadsHloSpec {
                rows: total_rows,
                audio_start,
                audio_rows,
                gen_video_start: gen_start,
                gen_video_rows,
                hidden: spec.hidden,
                video_patch_dim: spec.video_row_width(),
                audio_dim: spec.audio_in_channels,
                timesteps: adaln_plan.timesteps.len(),
                row_chunk: default_video_norm_out_chunk(gen_video_rows),
                final_norm_eps: spec.final_norm_eps,
            })?)?;
        let load_compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

        let t_blocks = Instant::now();
        let pv = spec.video_row_width();
        let pa = spec.audio_in_channels;
        let proj_in_w = dev.upload_f32(
            &read_f32_ckpt(&ckpt, "proj_in.weight", &[spec.hidden, pv])?,
            &[spec.hidden as i64, pv as i64],
            sem,
        )?;
        let proj_in_b = dev.upload_f32(
            &read_f32_ckpt(&ckpt, "proj_in.bias", &[spec.hidden])?,
            &[spec.hidden as i64],
            sem,
        )?;
        let audio_proj_in_w = dev.upload_f32(
            &read_f32_ckpt(&ckpt, "audio_proj_in.weight", &[spec.hidden, pa])?,
            &[spec.hidden as i64, pa as i64],
            sem,
        )?;
        let audio_proj_in_b = dev.upload_f32(
            &read_f32_ckpt(&ckpt, "audio_proj_in.bias", &[spec.hidden])?,
            &[spec.hidden as i64],
            sem,
        )?;
        let norm_out_w = dev.upload_bf16(
            &read_bf16_ckpt(&ckpt, "norm_out.norm.weight", &[spec.hidden])?,
            &[spec.hidden as i64],
            sem,
        )?;
        let proj_out_w = dev.upload_f32(
            &read_f32_ckpt(&ckpt, "proj_out.weight", &[pv, spec.hidden])?,
            &[pv as i64, spec.hidden as i64],
            sem,
        )?;
        let proj_out_b = dev.upload_f32(
            &read_f32_ckpt(&ckpt, "proj_out.bias", &[pv])?,
            &[pv as i64],
            sem,
        )?;
        let audio_proj_out_w = dev.upload_f32(
            &read_f32_ckpt(&ckpt, "audio_proj_out.weight", &[pa, spec.hidden])?,
            &[pa as i64, spec.hidden as i64],
            sem,
        )?;
        let audio_proj_out_b = dev.upload_f32(
            &read_f32_ckpt(&ckpt, "audio_proj_out.bias", &[pa])?,
            &[pa as i64],
            sem,
        )?;
        let lora_scale_hbm = if lora_rank > 0 {
            Some(dev.upload_f32(&[lora_scale], &[1], sem)?)
        } else {
            None
        };

        let mut step_row_pairs_hbm = Vec::with_capacity(evaluations);
        let mut step_row_timesteps_hbm = Vec::with_capacity(evaluations);
        for step in 0..evaluations {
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
        }
        let rotary_data = rotary_rows(spec.rope_freq_dim, spec.rope_theta, &layout.position_ids);
        let rotary_dim = 6 * spec.rope_freq_dim;
        let rotary_hbm =
            dev.upload_bf16(&rotary_data, &[total_rows as i64, rotary_dim as i64], sem)?;

        // Derive placement from live HBM, header-derived block weight bytes, XLA peak memory, and reserve.
        let live_topology = TpuTopology::detect(dev, None)?;
        let active_block_bytes = active_h3_block_bytes_from_ckpt(
            &ckpt,
            lora_ckpt.as_ref(),
            &spec,
            lora_rank,
            "transformer_blocks.0",
        )?;
        let compiled_block_peak_bytes =
            block_exec.compiled_peak_bytes(active_block_bytes, "video DiT block")?;
        let adaln_total_bytes = (spec.layers * adaln_pairs * 6 * spec.hidden * 2) as u64;
        let residual_pair_bytes = (total_rows * spec.hidden * 2 * 2) as u64;
        let persistent_hbm_bytes = adaln_total_bytes
            .saturating_add(residual_pair_bytes)
            .saturating_add(hbm_reserve_bytes)
            .saturating_add(160 * 1024 * 1024);
        let footprint = ModelFootprint {
            persistent_hbm_bytes,
            compiled_block_peak_bytes,
            compiled_block_weight_arg_bytes: active_block_bytes,
            block_weight_bytes: vec![active_block_bytes; spec.layers],
        };
        let live_plan = TpuPlacementPlan::derive(&live_topology, &footprint)?;
        let refiner_bytes = video_refiner_weight_bytes(&spec, active_block_bytes);
        let refiner_fits = refiner_fits_pinned_host(&live_plan, true, refiner_bytes);
        let refiner_pinned = dev.pinned_host_memory().filter(|_| refiner_fits);
        let stack = TpuVideoBlockStack::load(
            dev,
            (&spec, lora_rank),
            (&ckpt, lora_ckpt.as_ref()),
            live_plan,
            (adaln_cache.layers(), adaln_pairs),
            &mut unaligned,
        )?;
        let load_blocks_ms = t_blocks.elapsed().as_secs_f64() * 1e3;

        let t_ref = Instant::now();
        let refiner = TpuVideoTextRefiner::load(
            dev,
            &spec,
            (&ckpt, lora_ckpt.as_ref()),
            (text_rows, lora_rank),
            refiner_pinned,
            &mut unaligned,
        )?;
        let load_refiner_ms = t_ref.elapsed().as_secs_f64() * 1e3;
        log_unaligned_scratch_once(&unaligned);

        Ok(Self {
            spec,
            layout: layout.clone(),
            video_grid,
            audio_grid,
            evaluations,
            text_rows,
            condition_video_rows: cond_rows,
            audio_rows,
            gen_video_rows,
            total_rows,
            q_tile,
            k_tile,
            ffn_chunk,
            lora_rank,
            lora_scale,
            active_block_bytes,
            compiled_block_peak_bytes,
            ckpt,
            lora_ckpt,
            lora_scale_hbm,
            norm_out_adaln_hbm,
            block_exec,
            proj_in_exec,
            norm_out_heads_exec,
            proj_in_w,
            proj_in_b,
            audio_proj_in_w,
            audio_proj_in_b,
            norm_out_w,
            proj_out_w,
            proj_out_b,
            audio_proj_out_w,
            audio_proj_out_b,
            step_row_pairs_hbm,
            step_row_timesteps_hbm,
            #[cfg(test)]
            adaln_plan,
            rotary_hbm,
            live_topology,
            stack,
            refiner,
            load_open_ms,
            load_adaln_ms,
            load_compile_ms,
            load_blocks_ms,
            load_refiner_ms,
        })
    }

    pub fn spec(&self) -> &H3Spec {
        &self.spec
    }

    pub fn layout(&self) -> &PackedLayout {
        &self.layout
    }

    pub fn plan(&self) -> &TpuPlacementPlan {
        &self.stack.plan
    }

    pub fn topology(&self) -> &TpuTopology {
        &self.live_topology
    }

    pub fn active_block_bytes(&self) -> u64 {
        self.active_block_bytes
    }

    pub fn refiner_disk_streamed(&self) -> bool {
        self.refiner.is_disk_streamed()
    }

    /// Runs text refinement once and the full `evaluations`-step dual video+audio Euler loop.
    pub fn sample_latents(
        &self,
        dev: &TpuDevice,
        raw_text: &[bf16],
        init_video_rows: &[f32],
        init_audio_rows: &[f32],
    ) -> Result<VideoSampleOutput> {
        #[cfg(not(test))]
        {
            self.sample_latents_inner(dev, raw_text, init_video_rows, init_audio_rows)
        }
        #[cfg(test)]
        {
            self.sample_latents_with_overrides(
                dev,
                raw_text,
                init_video_rows,
                init_audio_rows,
                VideoSampleOverrides::default(),
            )
        }
    }

    /// Runs sampling on already-resident weights with per-call control overrides (zero reload or recompile).
    #[cfg(test)]
    pub(crate) fn sample_latents_with_overrides(
        &self,
        dev: &TpuDevice,
        raw_text: &[bf16],
        init_video_rows: &[f32],
        init_audio_rows: &[f32],
        overrides: VideoSampleOverrides,
    ) -> Result<VideoSampleOutput> {
        self.sample_latents_inner(dev, raw_text, init_video_rows, init_audio_rows, overrides)
    }

    fn sample_latents_inner(
        &self,
        dev: &TpuDevice,
        raw_text: &[bf16],
        init_video_rows: &[f32],
        init_audio_rows: &[f32],
        #[cfg(test)] overrides: VideoSampleOverrides,
    ) -> Result<VideoSampleOutput> {
        let pv = self.spec.video_row_width();
        let pa = self.spec.audio_in_channels;
        let v_rows = self.condition_video_rows + self.gen_video_rows;
        ensure!(
            raw_text.len() == self.text_rows * self.spec.text_dim
                && init_video_rows.len() == v_rows * pv
                && init_audio_rows.len() == self.audio_rows * pa,
            "sample_latents input shape mismatch"
        );
        let sem = HostSemantics::ImmutableOnlyDuringCall;
        #[cfg(not(test))]
        let (active_lora_scale, lora_scale_ref) = (self.lora_scale, self.lora_scale_hbm.as_ref());
        #[cfg(test)]
        let active_lora_scale = overrides.lora_scale_override.unwrap_or(self.lora_scale);
        #[cfg(test)]
        let override_scale_buf = match (self.lora_rank > 0, overrides.lora_scale_override) {
            (true, Some(s)) => Some(dev.upload_f32(&[s], &[1], sem)?),
            _ => None,
        };
        #[cfg(test)]
        let lora_scale_ref = override_scale_buf.as_ref().or(self.lora_scale_hbm.as_ref());
        #[cfg(test)]
        let mutate_keyframe = overrides.mutate_keyframe_rows;
        #[cfg(test)]
        let wrong_euler_sign = overrides.wrong_euler_sign;
        #[cfg(test)]
        let unpin_override = overrides.unpin_keyframe_timestep;

        let t_ref = Instant::now();
        let refined_text_hbm = self.refiner.run(
            dev,
            (&self.ckpt, self.lora_ckpt.as_ref()),
            raw_text,
            lora_scale_ref,
            #[cfg(test)]
            false,
        )?;
        let refiner_ms = t_ref.elapsed().as_secs_f64() * 1e3;

        let t_sample = Instant::now();
        let mut cur_video = init_video_rows.to_vec();
        let mut cur_audio = init_audio_rows.to_vec();
        let cond_elems = self.condition_video_rows * pv;
        let mut step0_video_vel = Vec::new();
        let mut step0_audio_vel = Vec::new();
        let mut step_stats = Vec::with_capacity(self.evaluations);
        let pack_bytes = self.total_rows * self.spec.hidden * 2;
        let v_vel_bytes = self.gen_video_rows * pv * 4;
        let a_vel_bytes = self.audio_rows * pa * 4;
        #[cfg(test)]
        let gen_first_row = self.text_rows + self.condition_video_rows + self.audio_rows;

        for step in 0..self.evaluations {
            #[cfg(test)]
            let (override_pairs, override_ts) = if unpin_override && self.condition_video_rows > 0 {
                let mut pairs: Vec<i32> = self.adaln_plan.row_pairs[step]
                    .iter()
                    .map(|&v| i32::try_from(v).context("row_pair i32"))
                    .collect::<Result<Vec<_>>>()?;
                let mut ts: Vec<i32> = self.adaln_plan.row_timesteps[step]
                    .iter()
                    .map(|&v| i32::try_from(v).context("row_timestep i32"))
                    .collect::<Result<Vec<_>>>()?;
                let gen_pair = pairs[gen_first_row];
                let gen_ts = ts[gen_first_row];
                for r in self.text_rows..self.text_rows + self.condition_video_rows {
                    pairs[r] = gen_pair;
                    ts[r] = gen_ts;
                }
                (
                    Some(dev.upload_i32(&pairs, &[self.total_rows as i64], sem)?),
                    Some(dev.upload_i32(&ts, &[self.total_rows as i64], sem)?),
                )
            } else {
                (None, None)
            };
            #[cfg(not(test))]
            let (pairs_ref, ts_ref) = (
                &self.step_row_pairs_hbm[step],
                &self.step_row_timesteps_hbm[step],
            );
            #[cfg(test)]
            let (pairs_ref, ts_ref) = (
                override_pairs
                    .as_ref()
                    .unwrap_or(&self.step_row_pairs_hbm[step]),
                override_ts
                    .as_ref()
                    .unwrap_or(&self.step_row_timesteps_hbm[step]),
            );

            let v_in = dev.upload_f32(&cur_video, &[v_rows as i64, pv as i64], sem)?;
            let a_in = dev.upload_f32(&cur_audio, &[self.audio_rows as i64, pa as i64], sem)?;
            let x = self
                .proj_in_exec
                .execute(
                    &[
                        &refined_text_hbm,
                        &v_in,
                        &a_in,
                        &self.proj_in_w,
                        &self.proj_in_b,
                        &self.audio_proj_in_w,
                        &self.audio_proj_in_b,
                    ],
                    &[pack_bytes],
                )?
                .pop()
                .context("proj_in_pack returned zero outputs")?;
            drop((v_in, a_in));

            let (x_out, stats) = self.stack.run_step(
                dev,
                &self.block_exec,
                (&self.ckpt, self.lora_ckpt.as_ref()),
                x,
                (pairs_ref, &self.rotary_hbm, lora_scale_ref, self.total_rows),
            )?;
            step_stats.push(stats);

            let mut head_outs = self.norm_out_heads_exec.execute(
                &[
                    &x_out,
                    &self.norm_out_w,
                    &self.norm_out_adaln_hbm,
                    ts_ref,
                    &self.proj_out_w,
                    &self.proj_out_b,
                    &self.audio_proj_out_w,
                    &self.audio_proj_out_b,
                ],
                &[v_vel_bytes, a_vel_bytes],
            )?;
            drop(x_out);
            #[cfg(test)]
            drop((override_pairs, override_ts));
            let a_vel_buf = head_outs.pop().context("missing audio velocity output")?;
            let v_vel_buf = head_outs.pop().context("missing video velocity output")?;
            let v_vel = v_vel_buf.download_f32()?;
            let a_vel = a_vel_buf.download_f32()?;
            drop((v_vel_buf, a_vel_buf));
            ensure!(
                v_vel.iter().chain(&a_vel).all(|v| v.is_finite()),
                "non-finite velocity at step {step}"
            );
            if step == 0 {
                step0_video_vel = v_vel.clone();
                step0_audio_vel = a_vel.clone();
            }
            #[cfg(not(test))]
            {
                euler_update_slice(&mut cur_video[cond_elems..], &v_vel, &self.video_grid, step)?;
                euler_update_slice(&mut cur_audio, &a_vel, &self.audio_grid, step)?;
            }
            #[cfg(test)]
            {
                euler_update_slice_with_sign(
                    &mut cur_video[cond_elems..],
                    &v_vel,
                    &self.video_grid,
                    step,
                    wrong_euler_sign,
                )?;
                if mutate_keyframe && cond_elems > 0 {
                    euler_update_slice_with_sign(
                        &mut cur_video[..cond_elems],
                        &v_vel[..cond_elems],
                        &self.video_grid,
                        step,
                        wrong_euler_sign,
                    )?;
                }
                euler_update_slice_with_sign(
                    &mut cur_audio,
                    &a_vel,
                    &self.audio_grid,
                    step,
                    wrong_euler_sign,
                )?;
            }
        }
        drop(refined_text_hbm);
        #[cfg(test)]
        drop(override_scale_buf);

        let anchor_bit_diffs = cur_video[..cond_elems]
            .iter()
            .zip(&init_video_rows[..cond_elems])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        #[cfg(not(test))]
        ensure!(
            anchor_bit_diffs == 0,
            "keyframe conditioning rows mutated during Euler sampling ({anchor_bit_diffs} diffs)"
        );
        #[cfg(test)]
        if !mutate_keyframe {
            ensure!(
                anchor_bit_diffs == 0,
                "keyframe conditioning rows mutated during Euler sampling ({anchor_bit_diffs} diffs)"
            );
        }
        let sample_ms = t_sample.elapsed().as_secs_f64() * 1e3;
        let report = VideoDitReport {
            rows: self.total_rows,
            text_rows: self.text_rows,
            condition_video_rows: self.condition_video_rows,
            audio_rows: self.audio_rows,
            gen_video_rows: self.gen_video_rows,
            evaluations: self.evaluations,
            q_tile: self.q_tile,
            k_tile: self.k_tile,
            ffn_chunk: self.ffn_chunk,
            lora_rank: self.lora_rank,
            lora_scale: active_lora_scale,
            active_block_bytes: self.active_block_bytes,
            compiled_block_peak_bytes: self.compiled_block_peak_bytes,
            hbm_resident_blocks: self.stack.plan.count(BlockPlacement::HbmResident),
            pinned_host_blocks: self.stack.plan.count(BlockPlacement::PinnedHostStreamed),
            pageable_host_blocks: self.stack.plan.count(BlockPlacement::PageableHostStreamed),
            disk_streamed_blocks: self.stack.plan.count(BlockPlacement::DiskStreamed),
            anchor_bit_diffs,
            load_open_ms: self.load_open_ms,
            load_adaln_ms: self.load_adaln_ms,
            load_compile_ms: self.load_compile_ms,
            load_blocks_ms: self.load_blocks_ms,
            load_refiner_ms: self.load_refiner_ms,
            refiner_ms,
            sample_ms,
            step_stats,
        };
        Ok(VideoSampleOutput {
            packed_video_rows: cur_video,
            packed_audio_rows: cur_audio,
            step0_video_velocity: step0_video_vel,
            step0_audio_velocity: step0_audio_vel,
            anchor_bit_diffs,
            report,
        })
    }
}

#[cfg(test)]
mod tests;
