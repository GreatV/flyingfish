//! MiniMax-H3 video DiT on TPU: online-softmax Q+K-tiled FlashAttention, row-chunked SwiGLU FFN,
//! online rank-128 Turbo LoRA, 3-modality AdaLN, dual Euler sampling, and denormalized decoder handoff.

use super::{
    TpuBuffer, TpuDevice, TpuEvent, TpuExecutable,
    dit_block::{
        StackStepStats, StepRunner, TpuAdalnCache, ValidatedBf16Bytes,
        active_h3_block_bytes_from_ckpt, compute_all_adaln_tables_h3, h3_block_tensor_specs,
        h3_lora_tensor_specs, log_unaligned_scratch_once, plan_prefetch_schedule,
        prefetch_mmap_slice, read_bf16_ckpt, read_f32_ckpt, run_step_schedule,
        stage_bf16_tensor_from_mmap, validate_bf16_view_parallel,
    },
    hlo::{
        DitBlockHloSpec, DitRefinerBlockHloSpec, VideoNormOutHeadsHloSpec, VideoProjInHloSpec,
        emit_bf16_rms_norm, emit_h3_dit_block, emit_h3_dit_context_embedder,
        emit_h3_dit_refiner_block, emit_h3_video_norm_out_heads, emit_h3_video_proj_in_pack,
    },
    pjrt::{HostSemantics, MemoryKindInfo},
    plan::{BlockPlacement, ModelFootprint, TpuPlacementPlan, TpuTopology},
};
#[cfg(test)]
use super::{
    dit_block::{compute_block_adaln_table_h3, load_time_embedder_h3, project_norm_out_adaln_h3},
    hlo::{FlashAttentionHloSpec, emit_bf16_flash_attention, emit_bf16_lora_branch},
};
use crate::checkpoint::MappedCheckpoint;
#[cfg(test)]
use crate::minimax_h3::adaln_input;
use crate::minimax_h3::{
    AdalnPlan, AudioVaeSpec, Geometry, H3Spec, PackedLayout, RowTimesteps, Schedule, VaeSpec,
    rotary_rows, unpatchify_latents,
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde::Serialize;
use std::{cell::Cell, path::Path, time::Instant};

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
    pub skip_refiner_blocks: bool,
}

/// Execution options for [`TpuVideoDit::load`].
#[derive(Clone, Debug, Default)]
pub struct TpuVideoDitOptions {
    pub hbm_reserve_bytes: u64,
}

/// Test-only load and discriminating-control options for [`TpuVideoDit::load_with_controls`].
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct VideoDitControls {
    pub lora_scale_override: Option<f32>,
    pub mask_last_key_tile: bool,
    pub unpin_keyframe_timestep: bool,
    pub mutate_keyframe_rows: bool,
    pub wrong_euler_sign: bool,
    pub skip_refiner_blocks: bool,
    pub transpose_rope_hw: bool,
    pub hbm_reserve_bytes: u64,
    pub host_available_cap_bytes: Option<u64>,
    pub q_tile_override: Option<usize>,
    pub k_tile_override: Option<usize>,
    pub ffn_chunk_override: Option<usize>,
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

fn open_lora_checkpoint(lora_path: &Path, spec: &H3Spec) -> Result<(MappedCheckpoint, usize, f32)> {
    let dir = lora_path.parent().context("LoRA path has no parent dir")?;
    let stem = lora_path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".safetensors"))
        .context("LoRA file must end in .safetensors")?;
    let ckpt = MappedCheckpoint::open_component(dir, stem)?;
    let (_manifest, adapter) = ckpt.minimax_h3_lora_manifest(spec)?;
    Ok((ckpt, adapter.rank, adapter.scale))
}

fn stage_video_block_tensors(
    dev: &TpuDevice,
    base_ckpt: &MappedCheckpoint,
    lora_ckpt: Option<&MappedCheckpoint>,
    (spec, lora_rank, prefix): (&H3Spec, usize, &str),
    target_memory: Option<&MemoryKindInfo>,
    unaligned: &mut Vec<String>,
) -> Result<Vec<TpuBuffer>> {
    let base_specs = h3_block_tensor_specs(spec, prefix);
    let lora_specs = if lora_rank > 0 {
        Some(h3_lora_tensor_specs(spec, prefix, lora_rank))
    } else {
        None
    };
    let total = base_specs.len() + lora_specs.as_ref().map_or(0, |s| s.len());
    let mut validated: Vec<(ValidatedBf16Bytes<'_>, Vec<i64>)> = Vec::with_capacity(total);
    for (name, shape) in &base_specs {
        let view = base_ckpt.tensor(name)?;
        let bytes = validate_bf16_view_parallel(&view, name, shape)?;
        if bytes.is_aligned_copy() {
            unaligned.push(name.clone());
        }
        validated.push((bytes, shape.iter().map(|&v| v as i64).collect()));
    }
    if let Some(specs) = &lora_specs {
        let lckpt = lora_ckpt.context("lora_rank > 0 requires LoRA checkpoint")?;
        for (name, shape) in specs {
            let view = lckpt.tensor(name)?;
            let bytes = validate_bf16_view_parallel(&view, name, shape)?;
            if bytes.is_aligned_copy() {
                unaligned.push(name.clone());
            }
            validated.push((bytes, shape.iter().map(|&v| v as i64).collect()));
        }
    }
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let mut bufs = Vec::with_capacity(total);
    let mut done_events: Vec<TpuEvent> = Vec::with_capacity(total);
    for (bytes, dims) in &validated {
        // SAFETY: `done_events` is awaited (and awaits on drop if error) before `validated` drops.
        let (buf, ev) =
            unsafe { dev.upload_bf16_bytes_async(bytes.as_bytes(), dims, sem, target_memory)? };
        bufs.push(buf);
        done_events.push(ev);
    }
    for ev in done_events {
        ev.wait()
            .with_context(|| format!("await {prefix} host buffer release"))?;
    }
    drop(validated);
    Ok(bufs)
}

#[cfg(test)]
fn stage_video_lora_tensors(
    dev: &TpuDevice,
    lora_ckpt: &MappedCheckpoint,
    (spec, lora_rank, prefix): (&H3Spec, usize, &str),
    target_memory: Option<&MemoryKindInfo>,
    unaligned: &mut Vec<String>,
) -> Result<Vec<TpuBuffer>> {
    let specs = h3_lora_tensor_specs(spec, prefix, lora_rank);
    let mut validated: Vec<(ValidatedBf16Bytes<'_>, Vec<i64>)> = Vec::with_capacity(specs.len());
    for (name, shape) in &specs {
        let view = lora_ckpt.tensor(name)?;
        let bytes = validate_bf16_view_parallel(&view, name, shape)?;
        if bytes.is_aligned_copy() {
            unaligned.push(name.clone());
        }
        validated.push((bytes, shape.iter().map(|&v| v as i64).collect()));
    }
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let mut bufs = Vec::with_capacity(specs.len());
    let mut done_events: Vec<TpuEvent> = Vec::with_capacity(specs.len());
    for (bytes, dims) in &validated {
        // SAFETY: `done_events` is awaited (and awaits on drop if error) before `validated` drops.
        let (buf, ev) =
            unsafe { dev.upload_bf16_bytes_async(bytes.as_bytes(), dims, sem, target_memory)? };
        bufs.push(buf);
        done_events.push(ev);
    }
    for ev in done_events {
        ev.wait()
            .with_context(|| format!("await {prefix} LoRA host buffer release"))?;
    }
    drop(validated);
    Ok(bufs)
}

fn prefetch_video_block_mmap(
    base_ckpt: &MappedCheckpoint,
    lora_ckpt: Option<&MappedCheckpoint>,
    spec: &H3Spec,
    lora_rank: usize,
    prefix: &str,
) {
    for (name, _) in h3_block_tensor_specs(spec, prefix) {
        if let Ok(view) = base_ckpt.tensor(&name) {
            prefetch_mmap_slice(view.data());
        }
    }
    if lora_rank > 0
        && let Some(lckpt) = lora_ckpt
    {
        for (name, _) in h3_lora_tensor_specs(spec, prefix, lora_rank) {
            if let Ok(view) = lckpt.tensor(&name) {
                prefetch_mmap_slice(view.data());
            }
        }
    }
}

fn load_pageable_video_block(
    base_ckpt: &MappedCheckpoint,
    lora_ckpt: Option<&MappedCheckpoint>,
    spec: &H3Spec,
    lora_rank: usize,
    prefix: &str,
) -> Result<Vec<(Vec<bf16>, Vec<i64>)>> {
    let base_specs = h3_block_tensor_specs(spec, prefix);
    let mut out = Vec::with_capacity(base_specs.len() + if lora_rank > 0 { 12 } else { 0 });
    for (name, shape) in &base_specs {
        let vals = read_bf16_ckpt(base_ckpt, name, shape)?;
        out.push((vals, shape.iter().map(|&v| v as i64).collect()));
    }
    if lora_rank > 0 {
        let lckpt = lora_ckpt.context("lora_rank > 0 requires LoRA checkpoint")?;
        for (name, shape) in &h3_lora_tensor_specs(spec, prefix, lora_rank) {
            let vals = read_bf16_ckpt(lckpt, name, shape)?;
            out.push((vals, shape.iter().map(|&v| v as i64).collect()));
        }
    }
    Ok(out)
}

fn refiner_head_chunk(rows: usize, heads: usize) -> usize {
    if rows <= 128 {
        heads
    } else if rows <= 512 && heads.is_multiple_of(8) {
        8
    } else if heads.is_multiple_of(4) {
        4
    } else if heads.is_multiple_of(2) {
        2
    } else {
        1
    }
}

enum PlacedRefinerWeights {
    PinnedHost {
        ctx_w: TpuBuffer,
        ctx_b: TpuBuffer,
        blocks: Vec<Vec<TpuBuffer>>,
        final_norm: TpuBuffer,
    },
    DiskStreamed,
}

/// Token refiner (`context_embedder` + 2 refiner blocks with optional online LoRA + `final_norm`),
/// staged in `pinned_host` so the 1.60 GB refiner does not evict HBM-resident DiT blocks.
struct TpuVideoTextRefiner {
    spec: H3Spec,
    text_rows: usize,
    lora_rank: usize,
    ctx_exec: TpuExecutable,
    ref_exec: TpuExecutable,
    norm_exec: TpuExecutable,
    weights: PlacedRefinerWeights,
    logged_runtime_unaligned: Cell<bool>,
}

impl TpuVideoTextRefiner {
    fn load(
        dev: &TpuDevice,
        spec: &H3Spec,
        (base_ckpt, lora_ckpt): (&MappedCheckpoint, Option<&MappedCheckpoint>),
        (text_rows, lora_rank): (usize, usize),
        pinned_target: Option<&MemoryKindInfo>,
        unaligned: &mut Vec<String>,
    ) -> Result<Self> {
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
            lora_rank,
            norm_eps: spec.norm_eps,
            qk_norm_eps: spec.qk_norm_eps,
        })?)?;
        let norm_exec = dev.compile_mlir(&emit_bf16_rms_norm(
            text_rows,
            spec.hidden,
            spec.final_norm_eps,
        )?)?;

        let weights = if let Some(pinned) = pinned_target {
            if let Ok(v) = base_ckpt.tensor("context_embedder.weight") {
                prefetch_mmap_slice(v.data());
            }
            for layer in 0..spec.refiner_layers {
                prefetch_video_block_mmap(
                    base_ckpt,
                    lora_ckpt,
                    spec,
                    lora_rank,
                    &format!("token_refiner.refiner_blocks.{layer}"),
                );
            }
            let ctx_w = stage_bf16_tensor_from_mmap(
                dev,
                base_ckpt,
                "context_embedder.weight",
                &[spec.hidden, spec.text_dim],
                Some(pinned),
                unaligned,
            )?;
            let ctx_b = stage_bf16_tensor_from_mmap(
                dev,
                base_ckpt,
                "context_embedder.bias",
                &[spec.hidden],
                Some(pinned),
                unaligned,
            )?;
            let mut blocks = Vec::with_capacity(spec.refiner_layers);
            for layer in 0..spec.refiner_layers {
                blocks.push(stage_video_block_tensors(
                    dev,
                    base_ckpt,
                    lora_ckpt,
                    (
                        spec,
                        lora_rank,
                        &format!("token_refiner.refiner_blocks.{layer}"),
                    ),
                    Some(pinned),
                    unaligned,
                )?);
            }
            let final_norm = stage_bf16_tensor_from_mmap(
                dev,
                base_ckpt,
                "token_refiner.final_norm.weight",
                &[spec.hidden],
                Some(pinned),
                unaligned,
            )?;
            ctx_w
                .await_ready()
                .context("await context_embedder.weight")?;
            ctx_b.await_ready().context("await context_embedder.bias")?;
            for (layer, bufs) in blocks.iter().enumerate() {
                for b in bufs {
                    b.await_ready()
                        .with_context(|| format!("await refiner block {layer}"))?;
                }
            }
            final_norm
                .await_ready()
                .context("await token_refiner.final_norm.weight")?;
            PlacedRefinerWeights::PinnedHost {
                ctx_w,
                ctx_b,
                blocks,
                final_norm,
            }
        } else {
            PlacedRefinerWeights::DiskStreamed
        };

        Ok(Self {
            spec: spec.clone(),
            text_rows,
            lora_rank,
            ctx_exec,
            ref_exec,
            norm_exec,
            weights,
            logged_runtime_unaligned: Cell::new(false),
        })
    }

    fn run(
        &self,
        dev: &TpuDevice,
        (base_ckpt, lora_ckpt): (&MappedCheckpoint, Option<&MappedCheckpoint>),
        raw_text: &[bf16],
        lora_scale_hbm: Option<&TpuBuffer>,
        #[cfg(test)] skip_refiner_blocks: bool,
    ) -> Result<TpuBuffer> {
        ensure!(
            raw_text.len() == self.text_rows * self.spec.text_dim,
            "raw text len {} != {} * {}",
            raw_text.len(),
            self.text_rows,
            self.spec.text_dim
        );
        let sem = HostSemantics::ImmutableOnlyDuringCall;
        let text_in = dev.upload_bf16(
            raw_text,
            &[self.text_rows as i64, self.spec.text_dim as i64],
            sem,
        )?;
        let out_bytes = self.text_rows * self.spec.hidden * 2;
        let mut runtime_unaligned = Vec::new();

        let (cw, cb) = match &self.weights {
            PlacedRefinerWeights::PinnedHost { ctx_w, ctx_b, .. } => (
                dev.copy_buffer_to_default_hbm_async(ctx_w)?,
                dev.copy_buffer_to_default_hbm_async(ctx_b)?,
            ),
            PlacedRefinerWeights::DiskStreamed => (
                stage_bf16_tensor_from_mmap(
                    dev,
                    base_ckpt,
                    "context_embedder.weight",
                    &[self.spec.hidden, self.spec.text_dim],
                    None,
                    &mut runtime_unaligned,
                )?,
                stage_bf16_tensor_from_mmap(
                    dev,
                    base_ckpt,
                    "context_embedder.bias",
                    &[self.spec.hidden],
                    None,
                    &mut runtime_unaligned,
                )?,
            ),
        };
        cw.await_ready()?;
        cb.await_ready()?;
        let mut x = self
            .ctx_exec
            .execute(&[&text_in, &cw, &cb], &[out_bytes])?
            .pop()
            .context("context_embedder returned zero outputs")?;
        drop((text_in, cw, cb));

        #[cfg(not(test))]
        let run_refiner_blocks = true;
        #[cfg(test)]
        let run_refiner_blocks = !skip_refiner_blocks;
        if run_refiner_blocks {
            for layer in 0..self.spec.refiner_layers {
                let block_bufs: Vec<TpuBuffer> = match &self.weights {
                    PlacedRefinerWeights::PinnedHost { blocks, .. } => blocks[layer]
                        .iter()
                        .map(|b| dev.copy_buffer_to_default_hbm_async(b))
                        .collect::<Result<Vec<_>>>()?,
                    PlacedRefinerWeights::DiskStreamed => stage_video_block_tensors(
                        dev,
                        base_ckpt,
                        lora_ckpt,
                        (
                            &self.spec,
                            self.lora_rank,
                            &format!("token_refiner.refiner_blocks.{layer}"),
                        ),
                        None,
                        &mut runtime_unaligned,
                    )?,
                };
                for b in &block_bufs {
                    b.await_ready()?;
                }
                let mut args: Vec<&TpuBuffer> =
                    Vec::with_capacity(1 + block_bufs.len() + usize::from(self.lora_rank > 0));
                args.push(&x);
                for b in &block_bufs[..10] {
                    args.push(b);
                }
                if self.lora_rank > 0 {
                    let scale =
                        lora_scale_hbm.context("refiner lora_rank > 0 requires lora_scale_hbm")?;
                    args.push(scale);
                    for b in &block_bufs[10..] {
                        args.push(b);
                    }
                }
                x = self
                    .ref_exec
                    .execute(&args, &[out_bytes])?
                    .pop()
                    .with_context(|| format!("refiner block {layer} returned zero outputs"))?;
                drop(block_bufs);
            }
        }

        let fn_w = match &self.weights {
            PlacedRefinerWeights::PinnedHost { final_norm, .. } => {
                dev.copy_buffer_to_default_hbm_async(final_norm)?
            }
            PlacedRefinerWeights::DiskStreamed => stage_bf16_tensor_from_mmap(
                dev,
                base_ckpt,
                "token_refiner.final_norm.weight",
                &[self.spec.hidden],
                None,
                &mut runtime_unaligned,
            )?,
        };
        fn_w.await_ready()?;
        let out = self
            .norm_exec
            .execute(&[&x, &fn_w], &[out_bytes])?
            .pop()
            .context("token_refiner.final_norm returned zero outputs")?;
        drop((x, fn_w));
        if !self.logged_runtime_unaligned.get() && !runtime_unaligned.is_empty() {
            log_unaligned_scratch_once(&runtime_unaligned);
            self.logged_runtime_unaligned.set(true);
        }
        Ok(out)
    }

    fn is_disk_streamed(&self) -> bool {
        matches!(self.weights, PlacedRefinerWeights::DiskStreamed)
    }
}

pub(crate) fn video_refiner_weight_bytes(spec: &H3Spec, active_block_bytes: u64) -> u64 {
    ((spec.hidden * spec.text_dim + 2 * spec.hidden) * 2) as u64
        + (spec.refiner_layers as u64) * active_block_bytes
}

pub(crate) fn refiner_fits_pinned_host(
    plan: &TpuPlacementPlan,
    has_pinned_host: bool,
    refiner_bytes: u64,
) -> bool {
    has_pinned_host
        && plan.host_staged_bytes.saturating_add(refiner_bytes) <= plan.usable_host_bytes
}

fn build_video_schedule_plan(
    layout: &PackedLayout,
    evaluations: usize,
    shifts: (f64, f64),
    #[cfg(test)] unpin_keyframe_timestep: bool,
) -> Result<(Schedule, Schedule, Vec<RowTimesteps>)> {
    let grid_points = evaluations
        .checked_add(1)
        .context("video evaluations overflow grid points")?;
    let video_grid = Schedule::new(grid_points, shifts.0)?;
    let audio_grid = Schedule::new(grid_points, shifts.1)?;
    ensure!(
        video_grid.timesteps.len() == evaluations
            && audio_grid.timesteps.len() == evaluations
            && video_grid.sigmas.len() == grid_points
            && audio_grid.sigmas.len() == grid_points,
        "shifted sigma grids collapsed below {evaluations} evaluations (video={} audio={}, shifts={shifts:?})",
        video_grid.timesteps.len(),
        audio_grid.timesteps.len()
    );
    let row_plan: Vec<RowTimesteps> = (0..evaluations)
        .map(|k| {
            #[cfg(not(test))]
            {
                RowTimesteps::build(layout, video_grid.timesteps[k], audio_grid.timesteps[k])
            }
            #[cfg(test)]
            {
                build_video_row_timesteps(
                    layout,
                    video_grid.timesteps[k],
                    audio_grid.timesteps[k],
                    unpin_keyframe_timestep,
                )
            }
        })
        .collect();
    Ok((video_grid, audio_grid, row_plan))
}

enum PlacedVideoBlock {
    HbmResident(Vec<TpuBuffer>),
    PinnedHost(Vec<TpuBuffer>),
    PageableHost(Vec<(Vec<bf16>, Vec<i64>)>),
    DiskStreamed { layer: usize },
}

/// 50-block video DiT stack (base + optional rank-128 LoRA) executing [`TpuPlacementPlan`]
/// with async HBM dispatch and double-buffered H2D prefetch overlap.
struct TpuVideoBlockStack {
    spec: H3Spec,
    lora_rank: usize,
    plan: TpuPlacementPlan,
    schedule: Vec<super::dit_block::PrefetchStep>,
    blocks: Vec<PlacedVideoBlock>,
    adaln_hbm: Vec<TpuBuffer>,
    logged_runtime_unaligned: Cell<bool>,
}

impl TpuVideoBlockStack {
    fn load(
        dev: &TpuDevice,
        (spec, lora_rank): (&H3Spec, usize),
        (base_ckpt, lora_ckpt): (&MappedCheckpoint, Option<&MappedCheckpoint>),
        plan: TpuPlacementPlan,
        (adaln_tables, adaln_pairs): (&[Vec<bf16>], usize),
        unaligned: &mut Vec<String>,
    ) -> Result<Self> {
        ensure!(
            plan.blocks.len() == spec.layers && adaln_tables.len() == spec.layers,
            "TpuVideoBlockStack layer mismatch: plan={} adaln={} spec={}",
            plan.blocks.len(),
            adaln_tables.len(),
            spec.layers
        );
        let schedule = plan_prefetch_schedule(&plan.blocks, plan.prefetch_depth)?;
        let sem = HostSemantics::ImmutableOnlyDuringCall;
        let mut adaln_hbm = Vec::with_capacity(spec.layers);
        for (layer, table) in adaln_tables.iter().enumerate() {
            adaln_hbm.push(
                dev.upload_bf16(table, &[adaln_pairs as i64, 6, spec.hidden as i64], sem)
                    .with_context(|| format!("upload video AdaLN table layer {layer}"))?,
            );
        }
        let mut blocks = Vec::with_capacity(spec.layers);
        for (lookahead, &tier) in plan.blocks.iter().enumerate().take(2) {
            if tier != BlockPlacement::DiskStreamed {
                prefetch_video_block_mmap(
                    base_ckpt,
                    lora_ckpt,
                    spec,
                    lora_rank,
                    &format!("transformer_blocks.{lookahead}"),
                );
            }
        }
        for (layer, &tier) in plan.blocks.iter().enumerate() {
            if let Some(&next_tier) = plan.blocks.get(layer + 2)
                && next_tier != BlockPlacement::DiskStreamed
            {
                prefetch_video_block_mmap(
                    base_ckpt,
                    lora_ckpt,
                    spec,
                    lora_rank,
                    &format!("transformer_blocks.{}", layer + 2),
                );
            }
            let prefix = format!("transformer_blocks.{layer}");
            let placed = match tier {
                BlockPlacement::HbmResident => {
                    PlacedVideoBlock::HbmResident(stage_video_block_tensors(
                        dev,
                        base_ckpt,
                        lora_ckpt,
                        (spec, lora_rank, &prefix),
                        None,
                        unaligned,
                    )?)
                }
                BlockPlacement::PinnedHostStreamed => {
                    let pinned = dev
                        .pinned_host_memory()
                        .context("plan assigned PinnedHostStreamed without pinned_host memory")?;
                    PlacedVideoBlock::PinnedHost(stage_video_block_tensors(
                        dev,
                        base_ckpt,
                        lora_ckpt,
                        (spec, lora_rank, &prefix),
                        Some(pinned),
                        unaligned,
                    )?)
                }
                BlockPlacement::PageableHostStreamed => PlacedVideoBlock::PageableHost(
                    load_pageable_video_block(base_ckpt, lora_ckpt, spec, lora_rank, &prefix)?,
                ),
                BlockPlacement::DiskStreamed => PlacedVideoBlock::DiskStreamed { layer },
            };
            blocks.push(placed);
        }
        for (layer, placed) in blocks.iter().enumerate() {
            let bufs = match placed {
                PlacedVideoBlock::HbmResident(b) | PlacedVideoBlock::PinnedHost(b) => b,
                PlacedVideoBlock::PageableHost(_) | PlacedVideoBlock::DiskStreamed { .. } => {
                    continue;
                }
            };
            for buf in bufs {
                buf.await_ready()
                    .with_context(|| format!("await staged video block {layer}"))?;
            }
        }
        Ok(Self {
            spec: spec.clone(),
            lora_rank,
            plan,
            schedule,
            blocks,
            adaln_hbm,
            logged_runtime_unaligned: Cell::new(false),
        })
    }

    fn stage_block_to_hbm_async(
        &self,
        dev: &TpuDevice,
        base_ckpt: &MappedCheckpoint,
        lora_ckpt: Option<&MappedCheckpoint>,
        layer: usize,
    ) -> Result<Vec<TpuBuffer>> {
        match &self.blocks[layer] {
            PlacedVideoBlock::PinnedHost(pinned) => pinned
                .iter()
                .map(|b| dev.copy_buffer_to_default_hbm_async(b))
                .collect(),
            PlacedVideoBlock::PageableHost(tensors) => {
                let sem = HostSemantics::ImmutableOnlyDuringCall;
                tensors
                    .iter()
                    .map(|(vals, dims)| dev.upload_bf16(vals, dims, sem))
                    .collect()
            }
            PlacedVideoBlock::DiskStreamed { layer: l } => {
                if *l + 1 < self.spec.layers
                    && matches!(self.blocks[*l + 1], PlacedVideoBlock::DiskStreamed { .. })
                {
                    prefetch_video_block_mmap(
                        base_ckpt,
                        lora_ckpt,
                        &self.spec,
                        self.lora_rank,
                        &format!("transformer_blocks.{}", *l + 1),
                    );
                }
                let mut runtime_unaligned = Vec::new();
                let bufs = stage_video_block_tensors(
                    dev,
                    base_ckpt,
                    lora_ckpt,
                    (
                        &self.spec,
                        self.lora_rank,
                        &format!("transformer_blocks.{l}"),
                    ),
                    None,
                    &mut runtime_unaligned,
                )?;
                if !self.logged_runtime_unaligned.get() && !runtime_unaligned.is_empty() {
                    log_unaligned_scratch_once(&runtime_unaligned);
                    self.logged_runtime_unaligned.set(true);
                }
                Ok(bufs)
            }
            PlacedVideoBlock::HbmResident(_) => {
                anyhow::bail!("stage_block_to_hbm_async called on HbmResident layer {layer}")
            }
        }
    }

    fn run_step(
        &self,
        dev: &TpuDevice,
        exec: &TpuExecutable,
        (base_ckpt, lora_ckpt): (&MappedCheckpoint, Option<&MappedCheckpoint>),
        x: TpuBuffer,
        (row_pairs, rotary, lora_scale_hbm, rows): (
            &TpuBuffer,
            &TpuBuffer,
            Option<&TpuBuffer>,
            usize,
        ),
    ) -> Result<(TpuBuffer, StackStepStats)> {
        struct VideoStepRunner<'a> {
            stack: &'a TpuVideoBlockStack,
            dev: &'a TpuDevice,
            exec: &'a TpuExecutable,
            base_ckpt: &'a MappedCheckpoint,
            lora_ckpt: Option<&'a MappedCheckpoint>,
            row_pairs: &'a TpuBuffer,
            rotary: &'a TpuBuffer,
            lora_scale_hbm: Option<&'a TpuBuffer>,
            out_bytes: usize,
            x: Option<TpuBuffer>,
        }

        impl StepRunner for VideoStepRunner<'_> {
            type Slot = Vec<TpuBuffer>;
            type Event = TpuEvent;

            fn is_hbm_resident(&self, block: usize) -> bool {
                matches!(self.stack.blocks[block], PlacedVideoBlock::HbmResident(_))
            }

            fn record_block_tier(&self, block: usize, stats: &mut StackStepStats) {
                match self.stack.blocks[block] {
                    PlacedVideoBlock::HbmResident(_) => stats.hbm_blocks_run += 1,
                    PlacedVideoBlock::PinnedHost(_) => stats.pinned_blocks_run += 1,
                    PlacedVideoBlock::PageableHost(_) => stats.pageable_blocks_run += 1,
                    PlacedVideoBlock::DiskStreamed { .. } => stats.disk_blocks_run += 1,
                }
            }

            fn stage_async(&mut self, block: usize) -> Result<Self::Slot> {
                self.stack
                    .stage_block_to_hbm_async(self.dev, self.base_ckpt, self.lora_ckpt, block)
            }

            fn await_staged(&mut self, block: usize, slot: &Self::Slot) -> Result<()> {
                for buf in slot {
                    buf.await_ready()
                        .with_context(|| format!("await staged video block {block}"))?;
                }
                Ok(())
            }

            fn execute_async(
                &mut self,
                block: usize,
                staged: Option<&Self::Slot>,
            ) -> Result<Self::Event> {
                let weights_ref: &[TpuBuffer] = match &self.stack.blocks[block] {
                    PlacedVideoBlock::HbmResident(bufs) => bufs.as_slice(),
                    PlacedVideoBlock::PinnedHost(_)
                    | PlacedVideoBlock::PageableHost(_)
                    | PlacedVideoBlock::DiskStreamed { .. } => staged
                        .with_context(|| format!("missing active slot for block {block}"))?
                        .as_slice(),
                };
                let cur_x = self.x.as_ref().context("missing activation buffer")?;
                let mut args: Vec<&TpuBuffer> = Vec::with_capacity(
                    4 + weights_ref.len() + usize::from(self.stack.lora_rank > 0),
                );
                args.push(cur_x);
                args.push(&self.stack.adaln_hbm[block]);
                args.push(self.row_pairs);
                args.push(self.rotary);
                for wb in &weights_ref[..10] {
                    args.push(wb);
                }
                if self.stack.lora_rank > 0 {
                    let ls = self
                        .lora_scale_hbm
                        .context("video block lora_rank > 0 requires lora_scale_hbm")?;
                    args.push(ls);
                    for wb in &weights_ref[10..] {
                        args.push(wb);
                    }
                }
                let (mut outs, ev) = self.exec.execute_async(&args, &[self.out_bytes])?;
                let next_x = outs
                    .pop()
                    .context("video DiT block returned zero outputs")?;
                self.x = Some(next_x);
                Ok(ev)
            }

            fn wait_event(&mut self, block: usize, event: Self::Event) -> Result<()> {
                event
                    .wait()
                    .with_context(|| format!("video DiT block {block} execute"))
            }

            fn release_staged(&mut self, _block: usize, slot: Self::Slot) {
                drop(slot);
            }
        }

        let mut runner = VideoStepRunner {
            stack: self,
            dev,
            exec,
            base_ckpt,
            lora_ckpt,
            row_pairs,
            rotary,
            lora_scale_hbm,
            out_bytes: rows * self.spec.hidden * 2,
            x: Some(x),
        };
        let stats = run_step_schedule(&self.schedule, self.plan.prefetch_depth, &mut runner)?;
        let out_x = runner.x.context("missing output activation after step")?;
        Ok((out_x, stats))
    }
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
    #[cfg(test)]
    controls: VideoDitControls,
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
        #[cfg(not(test))]
        {
            Self::load_inner(
                dev,
                transformer_dir,
                lora_path,
                layout,
                (evaluations, shifts),
                opts.hbm_reserve_bytes,
            )
        }
        #[cfg(test)]
        {
            Self::load_with_controls(
                dev,
                transformer_dir,
                lora_path,
                layout,
                (evaluations, shifts),
                VideoDitControls {
                    hbm_reserve_bytes: opts.hbm_reserve_bytes,
                    ..VideoDitControls::default()
                },
            )
        }
    }

    #[cfg(test)]
    pub(crate) fn load_with_controls(
        dev: &TpuDevice,
        transformer_dir: &Path,
        lora_path: Option<&Path>,
        layout: &PackedLayout,
        (evaluations, shifts): (usize, (f64, f64)),
        controls: VideoDitControls,
    ) -> Result<Self> {
        let reserve = controls.hbm_reserve_bytes;
        Self::load_inner(
            dev,
            transformer_dir,
            lora_path,
            layout,
            (evaluations, shifts),
            reserve,
            controls,
        )
    }

    fn load_inner(
        dev: &TpuDevice,
        transformer_dir: &Path,
        lora_path: Option<&Path>,
        layout: &PackedLayout,
        (evaluations, shifts): (usize, (f64, f64)),
        hbm_reserve_bytes: u64,
        #[cfg(test)] controls: VideoDitControls,
    ) -> Result<Self> {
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
        let (lora_ckpt, lora_rank, base_lora_scale) = match lora_path {
            Some(p) => {
                let (lc, r, s) = open_lora_checkpoint(p, &spec)?;
                (Some(lc), r, s)
            }
            None => (None, 0, 0.0),
        };
        #[cfg(not(test))]
        let lora_scale = base_lora_scale;
        #[cfg(test)]
        let lora_scale = controls.lora_scale_override.unwrap_or(base_lora_scale);

        let (video_grid, audio_grid, row_plan) = build_video_schedule_plan(
            layout,
            evaluations,
            shifts,
            #[cfg(test)]
            controls.unpin_keyframe_timestep,
        )?;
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
        #[cfg(not(test))]
        let (q_tile, k_tile, ffn_chunk) = (
            default_video_q_tile(total_rows),
            default_video_k_tile(total_rows),
            default_video_ffn_chunk(total_rows),
        );
        #[cfg(test)]
        let (q_tile, k_tile, ffn_chunk) = (
            controls
                .q_tile_override
                .unwrap_or_else(|| default_video_q_tile(total_rows)),
            controls
                .k_tile_override
                .unwrap_or_else(|| default_video_k_tile(total_rows)),
            controls
                .ffn_chunk_override
                .unwrap_or_else(|| default_video_ffn_chunk(total_rows)),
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
            repeat_ffn_input: controls.repeat_ffn_input,
            lora_rank,
            #[cfg(test)]
            mask_last_key_tile: controls.mask_last_key_tile,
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
        #[cfg(not(test))]
        let rotary_data = rotary_rows(spec.rope_freq_dim, spec.rope_theta, &layout.position_ids);
        #[cfg(test)]
        let rotary_data = {
            let pos_ids: Vec<[f64; 3]> = if controls.transpose_rope_hw {
                layout
                    .position_ids
                    .iter()
                    .map(|&[t, h, w]| [t, w, h])
                    .collect()
            } else {
                layout.position_ids.clone()
            };
            rotary_rows(spec.rope_freq_dim, spec.rope_theta, &pos_ids)
        };
        let rotary_dim = 6 * spec.rope_freq_dim;
        let rotary_hbm =
            dev.upload_bf16(&rotary_data, &[total_rows as i64, rotary_dim as i64], sem)?;

        // Derive placement from live HBM, header-derived block weight bytes, XLA peak memory, and reserve.
        #[cfg(not(test))]
        let live_topology = TpuTopology::detect(dev, None)?;
        #[cfg(test)]
        let mut live_topology = TpuTopology::detect(dev, None)?;
        #[cfg(test)]
        if let Some(cap) = controls.host_available_cap_bytes {
            live_topology.host_available_bytes = live_topology.host_available_bytes.min(cap);
        }
        let active_block_bytes = active_h3_block_bytes_from_ckpt(
            &ckpt,
            lora_ckpt.as_ref(),
            &spec,
            lora_rank,
            "transformer_blocks.0",
        )?;
        let compiled_block_peak_bytes = block_exec
            .compiled_memory_stats
            .as_ref()
            .map(|s| u64::try_from(s.peak_memory_in_bytes.max(0)).unwrap_or(0))
            .filter(|&v| v > active_block_bytes)
            .unwrap_or_else(|| {
                let ffn_rows = if ffn_chunk > 0 { ffn_chunk } else { total_rows };
                let act_bytes = (total_rows as u64) * (spec.hidden as u64) * 14
                    + (ffn_rows as u64) * (spec.ffn as u64) * 6;
                active_block_bytes + act_bytes
            });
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
            #[cfg(test)]
            controls,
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
        let skip_refiner = self.controls.skip_refiner_blocks || overrides.skip_refiner_blocks;
        #[cfg(test)]
        let mutate_keyframe = self.controls.mutate_keyframe_rows || overrides.mutate_keyframe_rows;
        #[cfg(test)]
        let wrong_euler_sign = self.controls.wrong_euler_sign || overrides.wrong_euler_sign;
        #[cfg(test)]
        let unpin_override =
            overrides.unpin_keyframe_timestep && !self.controls.unpin_keyframe_timestep;

        let t_ref = Instant::now();
        let refined_text_hbm = self.refiner.run(
            dev,
            (&self.ckpt, self.lora_ckpt.as_ref()),
            raw_text,
            lora_scale_ref,
            #[cfg(test)]
            skip_refiner,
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
fn build_video_row_timesteps(
    layout: &PackedLayout,
    video_t: f32,
    audio_t: f32,
    unpin_keyframe: bool,
) -> RowTimesteps {
    if !unpin_keyframe {
        return RowTimesteps::build(layout, video_t, audio_t);
    }
    let mut rows = vec![video_t; layout.rows()];
    for &row in &layout.audio_indices {
        rows[row as usize] = audio_t;
    }
    let mut timesteps = rows.clone();
    timesteps.sort_by(f32::total_cmp);
    timesteps.dedup();
    let indices = rows
        .iter()
        .map(|t| timesteps.partition_point(|v| v < t) as u32)
        .collect();
    RowTimesteps {
        timesteps,
        endpoints: Vec::new(),
        indices,
    }
}

/// Runs standalone online-softmax Q+K-tiled FlashAttention on TPU.
#[cfg(test)]
pub(crate) fn run_flash_attention_isolated(
    dev: &TpuDevice,
    spec: &FlashAttentionHloSpec,
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
) -> Result<Vec<bf16>> {
    let elems = spec.rows * spec.heads * spec.head_dim;
    ensure!(
        q.len() == elems && k.len() == elems && v.len() == elems,
        "flash attention input len mismatch"
    );
    let exec = dev.compile_mlir(&emit_bf16_flash_attention(spec)?)?;
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let dims = [spec.rows as i64, spec.heads as i64, spec.head_dim as i64];
    let qb = dev.upload_bf16(q, &dims, sem)?;
    let kb = dev.upload_bf16(k, &dims, sem)?;
    let vb = dev.upload_bf16(v, &dims, sem)?;
    let out = exec
        .execute(&[&qb, &kb, &vb], &[elems * 2])?
        .pop()
        .context("flash attention returned zero outputs")?;
    let vals = out.download_bf16()?;
    drop((out, qb, kb, vb, exec));
    Ok(vals)
}

/// Runs standalone BF16 LoRA branch `lora_scale * (x @ A^T) @ B^T` on TPU for `tensor_prefix` (e.g. `transformer_blocks.0.attn.to_q`).
#[cfg(test)]
pub(crate) fn run_lora_branch_isolated(
    dev: &TpuDevice,
    transformer_dir: &Path,
    lora_path: &Path,
    tensor_prefix: &str,
    (x, rows, in_dim, out_dim): (&[bf16], usize, usize, usize),
    scale_override: Option<f32>,
) -> Result<Vec<bf16>> {
    let config_path = transformer_dir.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
    )?)?;
    let (lora_ckpt, rank, base_scale) = open_lora_checkpoint(lora_path, &spec)?;
    let scale = scale_override.unwrap_or(base_scale);
    ensure!(
        x.len() == rows * in_dim,
        "lora branch x len {} != {rows} * {in_dim}",
        x.len()
    );
    let wa = read_bf16_ckpt(
        &lora_ckpt,
        &format!("{tensor_prefix}.lora_A.default.weight"),
        &[rank, in_dim],
    )?;
    let wb = read_bf16_ckpt(
        &lora_ckpt,
        &format!("{tensor_prefix}.lora_B.default.weight"),
        &[out_dim, rank],
    )?;
    let exec = dev.compile_mlir(&emit_bf16_lora_branch(rows, in_dim, rank, out_dim)?)?;
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let xb = dev.upload_bf16(x, &[rows as i64, in_dim as i64], sem)?;
    let wab = dev.upload_bf16(&wa, &[rank as i64, in_dim as i64], sem)?;
    let wbb = dev.upload_bf16(&wb, &[out_dim as i64, rank as i64], sem)?;
    let sb = dev.upload_f32(&[scale], &[1], sem)?;
    let out = exec
        .execute(&[&xb, &wab, &wbb, &sb], &[rows * out_dim * 2])?
        .pop()
        .context("lora branch returned zero outputs")?;
    let vals = out.download_bf16()?;
    drop((out, sb, wbb, wab, xb, exec));
    Ok(vals)
}

/// Runs one MiniMax-H3 video transformer block + optional LoRA using shard-filtered checkpoint open.
#[cfg(test)]
pub(crate) fn run_single_video_block_isolated(
    dev: &TpuDevice,
    transformer_dir: &Path,
    lora_path: Option<&Path>,
    layer: usize,
    input: &SingleBlockInput<'_>,
) -> Result<SingleBlockOutput> {
    let config_path = transformer_dir.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
    )?)?;
    let rows = input.token_tags.len();
    ensure!(
        rows > 0
            && input.x.len() == rows * spec.hidden
            && input.position_ids.len() == rows
            && input.timestep_indices.len() == rows
            && !input.timesteps.is_empty(),
        "single video block input shape mismatch"
    );
    let prefix = format!("transformer_blocks.{layer}");
    let prefix_dot = format!("{prefix}.");
    let ckpt =
        MappedCheckpoint::open_component_shards(transformer_dir, "diffusion_pytorch_model", |n| {
            n.starts_with(&prefix_dot) || n.starts_with("time_embedder.")
        })?;
    let (lora_ckpt, lora_rank, base_scale) = match lora_path {
        Some(p) => {
            let (lc, r, s) = open_lora_checkpoint(p, &spec)?;
            (Some(lc), r, s)
        }
        None => (None, 0, 0.0),
    };
    let lora_scale = input.opts.lora_scale_override.unwrap_or(base_scale);
    let active_block_bytes =
        active_h3_block_bytes_from_ckpt(&ckpt, lora_ckpt.as_ref(), &spec, lora_rank, &prefix)?;

    let row_ts = RowTimesteps {
        timesteps: input.timesteps.to_vec(),
        endpoints: Vec::new(),
        indices: input.timestep_indices.to_vec(),
    };
    let adaln_plan = AdalnPlan::from_tags(input.token_tags, &[row_ts])?;
    let mut unaligned = Vec::new();
    let adaln_table =
        compute_block_adaln_table_h3(dev, &spec, &ckpt, layer, &adaln_plan, &mut unaligned)?;

    let head_chunk = default_video_head_chunk(rows, spec.heads);
    let q_tile = input
        .opts
        .q_tile_override
        .unwrap_or_else(|| default_video_q_tile(rows));
    let k_tile = input
        .opts
        .k_tile_override
        .unwrap_or_else(|| default_video_k_tile(rows));
    let ffn_chunk = input
        .opts
        .ffn_chunk_override
        .unwrap_or_else(|| default_video_ffn_chunk(rows));

    let exec = dev.compile_mlir(&emit_h3_dit_block(&DitBlockHloSpec {
        rows,
        hidden: spec.hidden,
        heads: spec.heads,
        head_dim: spec.head_dim,
        ffn: spec.ffn,
        rotary_dim: 6 * spec.rope_freq_dim,
        head_chunk,
        q_tile,
        k_tile,
        ffn_chunk,
        repeat_ffn_input: input.opts.repeat_ffn_input,
        lora_rank,
        mask_last_key_tile: input.opts.mask_last_key_tile,
        adaln_pairs: adaln_plan.pairs.len(),
        norm_eps: spec.norm_eps,
        qk_norm_eps: spec.qk_norm_eps,
    })?)?;
    let compiled_peak_bytes = exec
        .compiled_memory_stats
        .as_ref()
        .map(|s| u64::try_from(s.peak_memory_in_bytes.max(0)).unwrap_or(0))
        .unwrap_or(0);

    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_buf = dev.upload_bf16(input.x, &[rows as i64, spec.hidden as i64], sem)?;
    let adaln_buf = dev.upload_bf16(
        &adaln_table,
        &[adaln_plan.pairs.len() as i64, 6, spec.hidden as i64],
        sem,
    )?;
    let pairs_i32: Vec<i32> = adaln_plan.row_pairs[0]
        .iter()
        .map(|&v| i32::try_from(v).context("row_pair i32"))
        .collect::<Result<Vec<_>>>()?;
    let pairs_buf = dev.upload_i32(&pairs_i32, &[rows as i64], sem)?;
    let pos_ids: Vec<[f64; 3]> = if input.opts.transpose_rope_hw {
        input
            .position_ids
            .iter()
            .map(|&[t, h, w]| [t, w, h])
            .collect()
    } else {
        input.position_ids.to_vec()
    };
    let rot_data = rotary_rows(spec.rope_freq_dim, spec.rope_theta, &pos_ids);
    let rot_buf = dev.upload_bf16(
        &rot_data,
        &[rows as i64, (6 * spec.rope_freq_dim) as i64],
        sem,
    )?;
    let w_bufs = stage_video_block_tensors(
        dev,
        &ckpt,
        lora_ckpt.as_ref(),
        (&spec, lora_rank, &prefix),
        None,
        &mut unaligned,
    )?;
    for b in &w_bufs {
        b.await_ready()?;
    }
    let scale_buf = if lora_rank > 0 {
        Some(dev.upload_f32(&[lora_scale], &[1], sem)?)
    } else {
        None
    };

    let mut args: Vec<&TpuBuffer> =
        Vec::with_capacity(4 + w_bufs.len() + usize::from(lora_rank > 0));
    args.push(&x_buf);
    args.push(&adaln_buf);
    args.push(&pairs_buf);
    args.push(&rot_buf);
    for b in &w_bufs[..10] {
        args.push(b);
    }
    if let Some(sb) = &scale_buf {
        args.push(sb);
        for b in &w_bufs[10..] {
            args.push(b);
        }
    }
    let out_buf = exec
        .execute(&args, &[rows * spec.hidden * 2])?
        .pop()
        .context("single block returned zero outputs")?;
    let output = out_buf.download_bf16()?;
    drop((
        out_buf, scale_buf, w_bufs, rot_buf, pairs_buf, adaln_buf, x_buf, exec,
    ));

    Ok(SingleBlockOutput {
        output,
        compiled_peak_bytes,
        active_block_bytes,
        ffn_chunk,
    })
}

/// Runs one compiled `lora_rank > 0` block executable twice at `lora_scale = 0.0` on identical base weights,
/// swapping only the 12 LoRA weight buffers between `base_layer` and `alt_lora_layer`.
#[cfg(test)]
pub(crate) fn run_single_video_block_zero_scale_pair(
    dev: &TpuDevice,
    transformer_dir: &Path,
    lora_path: &Path,
    (base_layer, alt_lora_layer): (usize, usize),
    input: &SingleBlockInput<'_>,
) -> Result<(Vec<bf16>, Vec<bf16>)> {
    let config_path = transformer_dir.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
    )?)?;
    let rows = input.token_tags.len();
    ensure!(
        rows > 0
            && input.x.len() == rows * spec.hidden
            && input.position_ids.len() == rows
            && input.timestep_indices.len() == rows
            && !input.timesteps.is_empty(),
        "zero-scale pair input shape mismatch"
    );
    let base_prefix = format!("transformer_blocks.{base_layer}");
    let alt_prefix = format!("transformer_blocks.{alt_lora_layer}");
    let prefix_dot = format!("{base_prefix}.");
    let ckpt =
        MappedCheckpoint::open_component_shards(transformer_dir, "diffusion_pytorch_model", |n| {
            n.starts_with(&prefix_dot) || n.starts_with("time_embedder.")
        })?;
    let (lora_ckpt, lora_rank, _) = open_lora_checkpoint(lora_path, &spec)?;
    ensure!(lora_rank > 0, "zero-scale pair requires lora_rank > 0");

    let row_ts = RowTimesteps {
        timesteps: input.timesteps.to_vec(),
        endpoints: Vec::new(),
        indices: input.timestep_indices.to_vec(),
    };
    let adaln_plan = AdalnPlan::from_tags(input.token_tags, &[row_ts])?;
    let mut unaligned = Vec::new();
    let adaln_table =
        compute_block_adaln_table_h3(dev, &spec, &ckpt, base_layer, &adaln_plan, &mut unaligned)?;

    let exec = dev.compile_mlir(&emit_h3_dit_block(&DitBlockHloSpec {
        rows,
        hidden: spec.hidden,
        heads: spec.heads,
        head_dim: spec.head_dim,
        ffn: spec.ffn,
        rotary_dim: 6 * spec.rope_freq_dim,
        head_chunk: default_video_head_chunk(rows, spec.heads),
        q_tile: input
            .opts
            .q_tile_override
            .unwrap_or_else(|| default_video_q_tile(rows)),
        k_tile: input
            .opts
            .k_tile_override
            .unwrap_or_else(|| default_video_k_tile(rows)),
        ffn_chunk: input
            .opts
            .ffn_chunk_override
            .unwrap_or_else(|| default_video_ffn_chunk(rows)),
        repeat_ffn_input: false,
        lora_rank,
        mask_last_key_tile: false,
        adaln_pairs: adaln_plan.pairs.len(),
        norm_eps: spec.norm_eps,
        qk_norm_eps: spec.qk_norm_eps,
    })?)?;

    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_buf = dev.upload_bf16(input.x, &[rows as i64, spec.hidden as i64], sem)?;
    let adaln_buf = dev.upload_bf16(
        &adaln_table,
        &[adaln_plan.pairs.len() as i64, 6, spec.hidden as i64],
        sem,
    )?;
    let pairs_i32: Vec<i32> = adaln_plan.row_pairs[0]
        .iter()
        .map(|&v| i32::try_from(v).context("row_pair i32"))
        .collect::<Result<Vec<_>>>()?;
    let pairs_buf = dev.upload_i32(&pairs_i32, &[rows as i64], sem)?;
    let rot_data = rotary_rows(spec.rope_freq_dim, spec.rope_theta, input.position_ids);
    let rot_buf = dev.upload_bf16(
        &rot_data,
        &[rows as i64, (6 * spec.rope_freq_dim) as i64],
        sem,
    )?;
    let base_bufs = stage_video_block_tensors(
        dev,
        &ckpt,
        None,
        (&spec, 0, &base_prefix),
        None,
        &mut unaligned,
    )?;
    for b in &base_bufs {
        b.await_ready()?;
    }
    let scale_buf = dev.upload_f32(&[0.0f32], &[1], sem)?;
    let out_bytes = rows * spec.hidden * 2;

    let mut run_with_lora = |lora_prefix: &str| -> Result<Vec<bf16>> {
        let lora_bufs = stage_video_lora_tensors(
            dev,
            &lora_ckpt,
            (&spec, lora_rank, lora_prefix),
            None,
            &mut unaligned,
        )?;
        for b in &lora_bufs {
            b.await_ready()?;
        }
        let cap = 5 + base_bufs.len() + lora_bufs.len();
        let mut args: Vec<&TpuBuffer> = Vec::with_capacity(cap);
        args.push(&x_buf);
        args.push(&adaln_buf);
        args.push(&pairs_buf);
        args.push(&rot_buf);
        for b in &base_bufs {
            args.push(b);
        }
        args.push(&scale_buf);
        for b in &lora_bufs {
            args.push(b);
        }
        let out_buf = exec
            .execute(&args, &[out_bytes])?
            .pop()
            .context("zero-scale block returned zero outputs")?;
        let vals = out_buf.download_bf16()?;
        drop((out_buf, lora_bufs));
        Ok(vals)
    };

    let out_base_lora = run_with_lora(&base_prefix)?;
    let out_alt_lora = run_with_lora(&alt_prefix)?;
    drop((
        scale_buf, base_bufs, rot_buf, pairs_buf, adaln_buf, x_buf, exec,
    ));
    Ok((out_base_lora, out_alt_lora))
}

/// Runs `context_embedder` + 2 refiner blocks (with optional LoRA) + `final_norm` using shard-filtered open.
#[cfg(test)]
pub(crate) fn run_video_refiner_isolated(
    dev: &TpuDevice,
    transformer_dir: &Path,
    lora_path: Option<&Path>,
    raw_text: &[bf16],
    text_rows: usize,
    (lora_scale_override, skip_refiner_blocks): (Option<f32>, bool),
) -> Result<Vec<bf16>> {
    let config_path = transformer_dir.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
    )?)?;
    let ckpt =
        MappedCheckpoint::open_component_shards(transformer_dir, "diffusion_pytorch_model", |n| {
            n.starts_with("context_embedder.") || n.starts_with("token_refiner.")
        })?;
    let (lora_ckpt, lora_rank, base_scale) = match lora_path {
        Some(p) => {
            let (lc, r, s) = open_lora_checkpoint(p, &spec)?;
            (Some(lc), r, s)
        }
        None => (None, 0, 0.0),
    };
    let lora_scale = lora_scale_override.unwrap_or(base_scale);
    let mut unaligned = Vec::new();
    let refiner = TpuVideoTextRefiner::load(
        dev,
        &spec,
        (&ckpt, lora_ckpt.as_ref()),
        (text_rows, lora_rank),
        dev.pinned_host_memory(),
        &mut unaligned,
    )?;
    let scale_buf = if lora_rank > 0 {
        Some(dev.upload_f32(&[lora_scale], &[1], HostSemantics::ImmutableOnlyDuringCall)?)
    } else {
        None
    };
    let out_buf = refiner.run(
        dev,
        (&ckpt, lora_ckpt.as_ref()),
        raw_text,
        scale_buf.as_ref(),
        skip_refiner_blocks,
    )?;
    let vals = out_buf.download_bf16()?;
    drop((out_buf, scale_buf, refiner));
    Ok(vals)
}

/// Runs F32 `HIGHEST` `proj_in` + `audio_proj_in` pack on TPU using shard-filtered open.
#[cfg(test)]
pub(crate) fn run_video_proj_in_pack_isolated(
    dev: &TpuDevice,
    transformer_dir: &Path,
    spec_hlo: &VideoProjInHloSpec,
    text: &[bf16],
    video_latents: &[f32],
    audio_latents: &[f32],
) -> Result<Vec<bf16>> {
    let ckpt =
        MappedCheckpoint::open_component_shards(transformer_dir, "diffusion_pytorch_model", |n| {
            n.starts_with("proj_in.") || n.starts_with("audio_proj_in.")
        })?;
    let exec = dev.compile_mlir(&emit_h3_video_proj_in_pack(spec_hlo)?)?;
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let d = spec_hlo.hidden;
    let pv = spec_hlo.video_patch_dim;
    let pa = spec_hlo.audio_dim;
    let v_rows = spec_hlo.condition_video_rows + spec_hlo.gen_video_rows;
    let total = spec_hlo.text_rows + v_rows + spec_hlo.audio_rows;
    let tb = dev.upload_bf16(text, &[spec_hlo.text_rows as i64, d as i64], sem)?;
    let vb = dev.upload_f32(video_latents, &[v_rows as i64, pv as i64], sem)?;
    let ab = dev.upload_f32(audio_latents, &[spec_hlo.audio_rows as i64, pa as i64], sem)?;
    let vw = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "proj_in.weight", &[d, pv])?,
        &[d as i64, pv as i64],
        sem,
    )?;
    let vbias = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "proj_in.bias", &[d])?,
        &[d as i64],
        sem,
    )?;
    let aw = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "audio_proj_in.weight", &[d, pa])?,
        &[d as i64, pa as i64],
        sem,
    )?;
    let abias = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "audio_proj_in.bias", &[d])?,
        &[d as i64],
        sem,
    )?;
    let out_buf = exec
        .execute(&[&tb, &vb, &ab, &vw, &vbias, &aw, &abias], &[total * d * 2])?
        .pop()
        .context("proj_in_pack returned zero outputs")?;
    let vals = out_buf.download_bf16()?;
    drop((out_buf, tb, vb, ab, vw, vbias, aw, abias, exec));
    Ok(vals)
}

/// Runs BF16 `norm_out` + dual F32 `HIGHEST` `proj_out` & `audio_proj_out` on TPU using shard-filtered open.
#[cfg(test)]
pub(crate) fn run_video_norm_out_heads_isolated(
    dev: &TpuDevice,
    transformer_dir: &Path,
    spec_hlo: &VideoNormOutHeadsHloSpec,
    x: &[bf16],
    timesteps: &[f32],
    row_timesteps: &[u32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let config_path = transformer_dir.join("config.json");
    let spec = H3Spec::parse(&serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
    )?)?;
    let ckpt =
        MappedCheckpoint::open_component_shards(transformer_dir, "diffusion_pytorch_model", |n| {
            n.starts_with("time_embedder.")
                || n.starts_with("norm_out.")
                || n.starts_with("proj_out.")
                || n.starts_with("audio_proj_out.")
        })?;
    let time_embedder = load_time_embedder_h3(&ckpt, &spec)?;
    let x_time = adaln_input(&spec, &time_embedder, timesteps);
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_time_buf = dev.upload_bf16(
        &x_time,
        &[timesteps.len() as i64, spec.time_dim as i64],
        sem,
    )?;
    let mut unaligned = Vec::new();
    let norm_adaln = project_norm_out_adaln_h3(
        dev,
        &spec,
        &ckpt,
        &x_time_buf,
        timesteps.len(),
        &mut unaligned,
    )?;
    drop(x_time_buf);

    let exec = dev.compile_mlir(&emit_h3_video_norm_out_heads(spec_hlo)?)?;
    let d = spec_hlo.hidden;
    let pv = spec_hlo.video_patch_dim;
    let pa = spec_hlo.audio_dim;
    let xb = dev.upload_bf16(x, &[spec_hlo.rows as i64, d as i64], sem)?;
    let nw = dev.upload_bf16(
        &read_bf16_ckpt(&ckpt, "norm_out.norm.weight", &[d])?,
        &[d as i64],
        sem,
    )?;
    let na = dev.upload_bf16(&norm_adaln, &[timesteps.len() as i64, 2, d as i64], sem)?;
    let ts_i32: Vec<i32> = row_timesteps
        .iter()
        .map(|&v| i32::try_from(v).context("row_timestep i32"))
        .collect::<Result<Vec<_>>>()?;
    let tsb = dev.upload_i32(&ts_i32, &[spec_hlo.rows as i64], sem)?;
    let vw = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "proj_out.weight", &[pv, d])?,
        &[pv as i64, d as i64],
        sem,
    )?;
    let vb = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "proj_out.bias", &[pv])?,
        &[pv as i64],
        sem,
    )?;
    let aw = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "audio_proj_out.weight", &[pa, d])?,
        &[pa as i64, d as i64],
        sem,
    )?;
    let ab = dev.upload_f32(
        &read_f32_ckpt(&ckpt, "audio_proj_out.bias", &[pa])?,
        &[pa as i64],
        sem,
    )?;

    let mut outs = exec.execute(
        &[&xb, &nw, &na, &tsb, &vw, &vb, &aw, &ab],
        &[
            spec_hlo.gen_video_rows * pv * 4,
            spec_hlo.audio_rows * pa * 4,
        ],
    )?;
    let a_buf = outs.pop().context("missing audio output")?;
    let v_buf = outs.pop().context("missing video output")?;
    let v_vel = v_buf.download_f32()?;
    let a_vel = a_buf.download_f32()?;
    drop((v_buf, a_buf, xb, nw, na, tsb, vw, vb, aw, ab, exec));
    Ok((v_vel, a_vel))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::minimax_h3::{
        AUDIO_TAG, KEYFRAME_NOISE_AUG, KeyframeAnchor, TEXT_TAG, VIDEO_TAG, patchify_latents_into,
    };

    #[test]
    fn euler_update_matches_schedule_and_wrong_sign_diverges() -> Result<()> {
        let grid = Schedule::new(9, 6.0)?;
        let x0 = vec![0.5f32, -1.25, 0.75, 2.0];
        let v = vec![0.25f32, 0.5, -0.75, 1.0];
        let mut x_ok = x0.clone();
        euler_update_slice(&mut x_ok, &v, &grid, 0)?;
        let mut x_bad = x0.clone();
        euler_update_slice_with_sign(&mut x_bad, &v, &grid, 0, true)?;
        let r = grid.sigmas[1] / grid.sigmas[0];
        let step = 1.0f32 - grid.timesteps[0];
        for i in 0..4 {
            let expected = r * x0[i] + (1.0 - r) * (x0[i] + step * v[i]);
            assert!((x_ok[i] - expected).abs() < 1e-6);
            assert!((x_ok[i] - x_bad[i]).abs() > 1e-3);
        }
        Ok(())
    }

    #[test]
    fn decoder_handoff_roundtrips_patches_and_denormalizes_video_and_stereo_audio() -> Result<()> {
        let spec = H3Spec {
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            layers: 50,
            refiner_layers: 2,
            ffn: 14336,
            in_channels: 2,
            audio_in_channels: 3,
            patch: [1, 2, 2],
            text_dim: 5120,
            freq_dim: 256,
            time_hidden: 5376,
            time_dim: 2688,
            rope_freq_dim: 16,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
            hyperflow_gate: None,
            dropped_blocks: None,
            lowrank_ranks: None,
            int8_convrot: None,
        };
        let geom = Geometry {
            height: 64,
            width: 64,
            frames: 5,
            latent_frames: 2,
            latent_height: 4,
            latent_width: 4,
            audio_latents: 5,
        };
        let layout = PackedLayout::build(&spec, &geom, &[TEXT_TAG; 3], &[KeyframeAnchor::First])?;
        assert_eq!(layout.condition_video_rows, 4);
        assert_eq!(layout.audio_indices.len(), 10);
        let vae = VaeSpec {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 2,
            block_out_channels: vec![64],
            layers_per_block: 1,
            spatial_factors: vec![2],
            temporal_factors: vec![2],
            spatial_ratio: 16,
            temporal_ratio: 4,
            dim: 64,
            layers: 1,
            heads: 1,
            head_dim: 64,
            registers: 0,
            ffn: 64,
            rope_theta: 100.0,
            rope_dims: 16,
            norm_eps: 1e-5,
            clip_length: 17,
            token_drop: 0,
            groups: 8,
            encoder_eps: 1e-6,
            latents_mean: vec![1.5, -2.0],
            latents_std: vec![0.5, 2.0],
        };
        let audio_spec = AudioVaeSpec {
            encoder_dim: 64,
            encoder_rates: vec![2, 5],
            latent_dim: 6,
            latent_channels: 3,
            heads: 2,
            decoder_dim: 64,
            decoder_rates: vec![5, 2],
            decoder_kernels: vec![9, 4],
            resblock_kernels: vec![3],
            resblock_dilations: vec![vec![1, 3]],
            sampling_rate: 32000,
            latents_mean: vec![0.25, -0.5, 1.0],
            latents_std: vec![2.0, 0.5, 4.0],
        };
        let raw_gen: Vec<f32> = (0..2 * 2 * 4 * 4).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let mut packed_v = vec![99.0f32; layout.condition_video_rows * spec.video_row_width()];
        patchify_latents_into(&raw_gen, (2, 2, 4, 4), spec.patch, &mut packed_v);
        let packed_a: Vec<f32> = (0..10 * 3).map(|i| (i as f32) * 0.05).collect();

        let (v_out, a_out) = decoder_handoff(
            (&spec, &vae, &audio_spec),
            (&geom, &layout),
            (&packed_v, &packed_a),
        )?;
        let plane = 2 * 4 * 4;
        for c in 0..2 {
            for j in 0..plane {
                let expected = raw_gen[c * plane + j] * vae.latents_std[c] + vae.latents_mean[c];
                assert!((v_out[c * plane + j] - expected).abs() < 1e-6);
            }
        }
        for ch in 0..2 {
            for t in 0..5 {
                for c in 0..3 {
                    let expected = packed_a[(ch * 5 + t) * 3 + c] * audio_spec.latents_std[c]
                        + audio_spec.latents_mean[c];
                    assert!((a_out[(ch * 3 + c) * 5 + t] - expected).abs() < 1e-6);
                }
            }
        }
        // Discriminating control: unpinning keyframe timestep changes RowTimesteps for conditioning rows.
        let pinned = build_video_row_timesteps(&layout, 0.0, 0.0, false);
        let unpinned = build_video_row_timesteps(&layout, 0.0, 0.0, true);
        assert!(
            pinned
                .timesteps
                .iter()
                .any(|&t| (t - KEYFRAME_NOISE_AUG as f32).abs() < 1e-6)
        );
        assert!(
            !unpinned
                .timesteps
                .iter()
                .any(|&t| (t - KEYFRAME_NOISE_AUG as f32).abs() < 1e-6)
        );
        assert!(layout.token_tags.contains(&VIDEO_TAG) && layout.token_tags.contains(&AUDIO_TAG));
        Ok(())
    }

    #[test]
    fn collapsed_shifted_schedule_returns_error_instead_of_panicking() -> Result<()> {
        let spec = H3Spec::parse(&serde_json::from_str(include_str!(
            "../../../tests/data/minimax-h3-transformer-config.json"
        ))?)?;
        let geom = Geometry::resolve(&spec, 768, 1344, 124)?;
        let tags = vec![TEXT_TAG; 16];
        let layout = PackedLayout::build(&spec, &geom, &tags, &[KeyframeAnchor::First])?;

        let (v_grid, a_grid, plan) = build_video_schedule_plan(&layout, 8, (6.0, 3.0), false)?;
        assert_eq!(v_grid.timesteps.len(), 8);
        assert_eq!(a_grid.timesteps.len(), 8);
        assert_eq!(plan.len(), 8);

        let err = build_video_schedule_plan(&layout, 8, (1.0e7, 3.0), false)
            .expect_err("collapsed shifted video schedule must error rather than panic")
            .to_string();
        assert!(err.contains("collapsed below 8 evaluations"), "{err}");
        Ok(())
    }
}
