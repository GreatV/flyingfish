//! H3-Image DiT block weight loading, schedule-keyed AdaLN table cache, and pinned-host streaming.

use super::{
    TpuBuffer, TpuDevice, TpuEvent, TpuExecutable,
    hlo::{DitBlockHloSpec, emit_bf16_adaln_proj, emit_h3_dit_block},
    pjrt::{HostSemantics, MemoryKindInfo},
    plan::{BlockPlacement, TpuPlacementPlan},
};
use crate::format::checkpoint::MappedCheckpoint;
use crate::models::minimax_h3::AdalnPlan;
use crate::models::minimax_h3::AdalnTimeEmbedder;
use crate::models::minimax_h3::H3Spec;
use crate::models::minimax_h3::ImageSpec;
use crate::models::minimax_h3::MODALITIES;
use crate::models::minimax_h3::adaln_input;
use crate::models::minimax_h3::adaln_pair_offset;
use crate::models::minimax_h3::adaln_tags;
use anyhow::{Context, Result, ensure};
use half::bf16;
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::{cell::Cell, fs::File, path::Path, time::Instant};

/// Cache key of setup-time AdaLN modulation tables derived from the active [`AdalnPlan`].
/// Recompute triggers whenever schedule timesteps, HyperFlow endpoints, or addressed `(timestep, modality)` pairs change.
#[derive(Clone, Debug, PartialEq, Eq)]
struct AdalnTableKey {
    timesteps_bits: Vec<u32>,
    endpoints_bits: Vec<u32>,
    pairs: Vec<(u32, u8)>,
}

impl AdalnTableKey {
    fn from_plan(plan: &AdalnPlan) -> Self {
        Self {
            timesteps_bits: plan.timesteps.iter().map(|v| v.to_bits()).collect(),
            endpoints_bits: plan.endpoints.iter().map(|v| v.to_bits()).collect(),
            pairs: plan.pairs.clone(),
        }
    }
}

/// Schedule-keyed cache holding per-layer compact `[pairs, 6, hidden]` BF16 AdaLN tables
/// and optional `[timesteps, 2, hidden]` `norm_out` table.
#[derive(Default)]
pub(crate) struct TpuAdalnCache {
    key: Option<AdalnTableKey>,
    layers: Vec<Vec<bf16>>,
    norm_out: Vec<bf16>,
}

impl TpuAdalnCache {
    #[cfg(test)]
    pub(crate) fn layer(&self, index: usize) -> Option<&[bf16]> {
        self.layers.get(index).map(Vec::as_slice)
    }

    pub(crate) fn layers(&self) -> &[Vec<bf16>] {
        &self.layers
    }

    pub(crate) fn norm_out(&self) -> &[bf16] {
        &self.norm_out
    }

    /// Recomputes cached layer tables when `plan` differs from the stored [`AdalnTableKey`].
    /// Returns `true` when recomputation ran and `false` on a cache hit.
    #[cfg(test)]
    pub(crate) fn ensure_for_plan<F>(&mut self, plan: &AdalnPlan, compute: F) -> Result<bool>
    where
        F: FnOnce(&AdalnPlan) -> Result<Vec<Vec<bf16>>>,
    {
        let next = AdalnTableKey::from_plan(plan);
        if self.key.as_ref() == Some(&next) {
            return Ok(false);
        }
        let layers = compute(plan)?;
        self.key = Some(next);
        self.layers = layers;
        self.norm_out.clear();
        Ok(true)
    }

    /// Recomputes cached per-layer and `norm_out` tables when `plan` differs from [`AdalnTableKey`].
    pub(crate) fn ensure_all_for_plan<F>(&mut self, plan: &AdalnPlan, compute: F) -> Result<bool>
    where
        F: FnOnce(&AdalnPlan) -> Result<(Vec<Vec<bf16>>, Vec<bf16>)>,
    {
        let next = AdalnTableKey::from_plan(plan);
        if self.key.as_ref() == Some(&next) && !self.norm_out.is_empty() {
            return Ok(false);
        }
        let (layers, norm_out) = compute(plan)?;
        self.key = Some(next);
        self.layers = layers;
        self.norm_out = norm_out;
        Ok(true)
    }
}

/// Setup-only AdaLN projection weights (`transformer_blocks.{layer}.adaln_proj.linear.{weight,bias}`).
pub struct BlockAdalnProjWeights {
    pub weight: Vec<bf16>,
    pub bias: Vec<bf16>,
}

/// Active BF16 weights of one MiniMax-H3 DiT block (10 tensors, `770,725,376 B` for H3-Image).
pub struct HostDitBlockWeights {
    pub norm1: Vec<bf16>,
    pub to_q: Vec<bf16>,
    pub to_k: Vec<bf16>,
    pub to_v: Vec<bf16>,
    pub norm_q: Vec<bf16>,
    pub norm_k: Vec<bf16>,
    pub to_out: Vec<bf16>,
    pub norm2: Vec<bf16>,
    pub ff_up: Vec<bf16>,
    pub ff_down: Vec<bf16>,
}

impl HostDitBlockWeights {
    pub fn active_bytes(&self) -> u64 {
        let elems = self.norm1.len()
            + self.to_q.len()
            + self.to_k.len()
            + self.to_v.len()
            + self.norm_q.len()
            + self.norm_k.len()
            + self.to_out.len()
            + self.norm2.len()
            + self.ff_up.len()
            + self.ff_down.len();
        (elems as u64) * 2
    }
}

/// Active weights staged in PJRT `"pinned_host"` memory space (or host fallback if absent) for H2D streaming.
enum StagedWeights {
    PinnedHost([TpuBuffer; 10]),
    HostFallback(HostDitBlockWeights),
}

pub struct StreamedDitBlock {
    spec: ImageSpec,
    staged: StagedWeights,
    pub active_bytes: u64,
    pub staged_in_pinned_host: bool,
}

#[derive(Clone, Copy)]
pub struct BlockRunInputs<'a> {
    pub x: &'a TpuBuffer,
    pub adaln: &'a TpuBuffer,
    pub row_pairs: &'a TpuBuffer,
    pub rotary: &'a TpuBuffer,
    pub rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct StreamRunTiming {
    pub h2d_ms: f64,
    pub execute_ms: f64,
    pub active_bytes: u64,
    pub used_pinned_host_copy: bool,
}

impl StreamedDitBlock {
    /// Stages active weights into `"pinned_host"` when the device exposes it, otherwise retains host buffers.
    pub fn stage(dev: &TpuDevice, spec: &ImageSpec, weights: HostDitBlockWeights) -> Result<Self> {
        let active_bytes = weights.active_bytes();
        let d = spec.hidden as i64;
        let w = (spec.heads * spec.head_dim) as i64;
        let hd = spec.head_dim as i64;
        let f = spec.ffn as i64;
        let f2 = (2 * spec.ffn) as i64;
        if let Some(pinned) = dev.pinned_host_memory() {
            let sem = HostSemantics::ImmutableOnlyDuringCall;
            let bufs = [
                dev.upload_bf16_to_memory(&weights.norm1, &[d], sem, Some(pinned))?,
                dev.upload_bf16_to_memory(&weights.to_q, &[w, d], sem, Some(pinned))?,
                dev.upload_bf16_to_memory(&weights.to_k, &[w, d], sem, Some(pinned))?,
                dev.upload_bf16_to_memory(&weights.to_v, &[w, d], sem, Some(pinned))?,
                dev.upload_bf16_to_memory(&weights.norm_q, &[hd], sem, Some(pinned))?,
                dev.upload_bf16_to_memory(&weights.norm_k, &[hd], sem, Some(pinned))?,
                dev.upload_bf16_to_memory(&weights.to_out, &[d, w], sem, Some(pinned))?,
                dev.upload_bf16_to_memory(&weights.norm2, &[d], sem, Some(pinned))?,
                dev.upload_bf16_to_memory(&weights.ff_up, &[f2, d], sem, Some(pinned))?,
                dev.upload_bf16_to_memory(&weights.ff_down, &[d, f], sem, Some(pinned))?,
            ];
            Ok(Self {
                spec: spec.clone(),
                staged: StagedWeights::PinnedHost(bufs),
                active_bytes,
                staged_in_pinned_host: true,
            })
        } else {
            Ok(Self {
                spec: spec.clone(),
                staged: StagedWeights::HostFallback(weights),
                active_bytes,
                staged_in_pinned_host: false,
            })
        }
    }

    /// Streams weights into HBM, runs `exec`, drops all temporary HBM weight buffers, and returns the output.
    pub fn execute_streamed(
        &self,
        dev: &TpuDevice,
        exec: &TpuExecutable,
        inputs: &BlockRunInputs<'_>,
    ) -> Result<(TpuBuffer, StreamRunTiming)> {
        let t_h2d = Instant::now();
        let device_weights: Vec<TpuBuffer> = match &self.staged {
            StagedWeights::PinnedHost(pinned) => pinned
                .iter()
                .map(|b| dev.copy_buffer_to_default_hbm(b))
                .collect::<Result<Vec<_>>>()?,
            StagedWeights::HostFallback(w) => {
                let d = self.spec.hidden as i64;
                let width = (self.spec.heads * self.spec.head_dim) as i64;
                let hd = self.spec.head_dim as i64;
                let f = self.spec.ffn as i64;
                let f2 = (2 * self.spec.ffn) as i64;
                let sem = HostSemantics::ImmutableUntilTransferCompletes;
                vec![
                    dev.upload_bf16(&w.norm1, &[d], sem)?,
                    dev.upload_bf16(&w.to_q, &[width, d], sem)?,
                    dev.upload_bf16(&w.to_k, &[width, d], sem)?,
                    dev.upload_bf16(&w.to_v, &[width, d], sem)?,
                    dev.upload_bf16(&w.norm_q, &[hd], sem)?,
                    dev.upload_bf16(&w.norm_k, &[hd], sem)?,
                    dev.upload_bf16(&w.to_out, &[d, width], sem)?,
                    dev.upload_bf16(&w.norm2, &[d], sem)?,
                    dev.upload_bf16(&w.ff_up, &[f2, d], sem)?,
                    dev.upload_bf16(&w.ff_down, &[d, f], sem)?,
                ]
            }
        };
        let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;

        let mut args: Vec<&TpuBuffer> = Vec::with_capacity(14);
        args.push(inputs.x);
        args.push(inputs.adaln);
        args.push(inputs.row_pairs);
        args.push(inputs.rotary);
        for wb in &device_weights {
            args.push(wb);
        }

        let out_bytes = inputs.rows * self.spec.hidden * 2;
        let t_exec = Instant::now();
        let mut outs = exec.execute(&args, &[out_bytes])?;
        let execute_ms = t_exec.elapsed().as_secs_f64() * 1e3;
        drop(device_weights);

        let out = outs.pop().context("DiT block returned zero outputs")?;
        Ok((
            out,
            StreamRunTiming {
                h2d_ms,
                execute_ms,
                active_bytes: self.active_bytes,
                used_pinned_host_copy: self.staged_in_pinned_host,
            },
        ))
    }
}

/// Derives `(head_chunk, q_tile)` (`q_tile == 0` untiled) for DiT attention from the F32+BF16
/// attention score-tensor footprint (`6 B` per element) bounded by sensed `usable_hbm`.
pub(crate) fn select_dit_attention_plan(
    rows: usize,
    heads: usize,
    usable_hbm: u64,
) -> Result<(usize, usize)> {
    ensure!(
        rows > 0 && heads > 0,
        "DiT attention plan requires positive rows ({rows}) and heads ({heads})"
    );
    const MIB: u64 = 1024 * 1024;
    let score_budget = (usable_hbm / 256).clamp(32 * MIB, 64 * MIB);
    let untiled_per_head = (rows as u64)
        .checked_mul(rows as u64)
        .and_then(|n| n.checked_mul(6))
        .unwrap_or(u64::MAX);
    let untiled_budget = score_budget / 2;
    if let Some(hc) = (1..=heads.min(4)).rev().find(|&hc| {
        heads.is_multiple_of(hc) && (hc as u64).saturating_mul(untiled_per_head) <= untiled_budget
    }) {
        return Ok((hc, 0));
    }
    let tiled_hc = (1..=heads.min(2))
        .rev()
        .find(|&hc| heads.is_multiple_of(hc))
        .unwrap_or(1);
    for &qt in &[256usize, 128] {
        if qt < rows {
            let bytes = (tiled_hc as u64)
                .saturating_mul(qt as u64)
                .saturating_mul(rows as u64)
                .saturating_mul(6);
            if bytes <= score_budget {
                return Ok((tiled_hc, qt));
            }
        }
    }
    let denom = (rows as u64).saturating_mul(6).max(1);
    let max_qt = (score_budget / denom) as usize;
    let max_valid = rows.saturating_sub(1).max(1);
    let min_qt = 64usize.min(max_valid);
    let qt = (max_qt / 64 * 64).clamp(min_qt, max_valid);
    Ok((1, if qt < rows { qt } else { 0 }))
}

/// Compiles one MiniMax-H3-Image DiT main block for `(rows, adaln_pairs, head_chunk)` using HBM-derived Q-tiling.
pub fn compile_h3_dit_block(
    dev: &TpuDevice,
    spec: &ImageSpec,
    rows: usize,
    adaln_pairs: usize,
    head_chunk: usize,
) -> Result<TpuExecutable> {
    let usable_hbm = super::plan::TpuTopology::detect(dev, None)?.usable_hbm_bytes();
    let (_, q_tile) = select_dit_attention_plan(rows, spec.heads, usable_hbm)?;
    compile_h3_dit_block_tiled(dev, spec, (rows, adaln_pairs, head_chunk), q_tile)
}

/// Compiles one MiniMax-H3-Image DiT main block with explicit `q_tile` (`0` = untiled).
pub(crate) fn compile_h3_dit_block_tiled(
    dev: &TpuDevice,
    spec: &ImageSpec,
    (rows, adaln_pairs, head_chunk): (usize, usize, usize),
    q_tile: usize,
) -> Result<TpuExecutable> {
    let hlo_spec = DitBlockHloSpec {
        rows,
        hidden: spec.hidden,
        heads: spec.heads,
        head_dim: spec.head_dim,
        ffn: spec.ffn,
        rotary_dim: 6 * spec.rope_freq_dim,
        head_chunk,
        q_tile,
        k_tile: 0,
        ffn_chunk: 0,
        #[cfg(test)]
        repeat_ffn_input: false,
        lora_rank: 0,
        #[cfg(test)]
        mask_last_key_tile: false,
        adaln_pairs,
        norm_eps: spec.norm_eps,
        qk_norm_eps: spec.qk_norm_eps,
    };
    let mlir = emit_h3_dit_block(&hlo_spec)?;
    dev.compile_mlir(&mlir)
}

#[cfg(test)]
pub(crate) fn compile_h3_dit_block_tiled_with_control(
    dev: &TpuDevice,
    spec: &ImageSpec,
    (rows, adaln_pairs, head_chunk): (usize, usize, usize),
    q_tile: usize,
    mask_last_key_tile: bool,
) -> Result<TpuExecutable> {
    let hlo_spec = DitBlockHloSpec {
        rows,
        hidden: spec.hidden,
        heads: spec.heads,
        head_dim: spec.head_dim,
        ffn: spec.ffn,
        rotary_dim: 6 * spec.rope_freq_dim,
        head_chunk,
        q_tile,
        k_tile: 0,
        ffn_chunk: 0,
        repeat_ffn_input: false,
        lora_rank: 0,
        mask_last_key_tile,
        adaln_pairs,
        norm_eps: spec.norm_eps,
        qk_norm_eps: spec.qk_norm_eps,
    };
    let mlir = emit_h3_dit_block(&hlo_spec)?;
    dev.compile_mlir(&mlir)
}

/// Projects `adaln_input(timesteps)` through `proj` on TPU for the modality tags addressed by `plan`,
/// returning compact `[plan.pairs.len(), 6, hidden]` BF16 rows in `plan.pairs` order.
pub fn compute_block_adaln_table(
    dev: &TpuDevice,
    spec: &ImageSpec,
    time_embedder: &AdalnTimeEmbedder,
    proj: &BlockAdalnProjWeights,
    plan: &AdalnPlan,
) -> Result<Vec<bf16>> {
    ensure!(!plan.timesteps.is_empty(), "AdalnPlan has zero timesteps");
    ensure!(!plan.pairs.is_empty(), "AdalnPlan has zero pairs");
    let width = 6 * spec.hidden;
    let tags = adaln_tags(&plan.pairs);
    ensure!(
        tags.iter().all(|&t| u32::from(t) < MODALITIES),
        "AdalnPlan tag out of range: {tags:?}"
    );

    let x_bf16 = adaln_input(&spec.to_h3_spec(), time_embedder, &plan.timesteps);
    let compact_out = tags.len() * width;
    let mut compact_w = Vec::with_capacity(compact_out * spec.time_dim);
    let mut compact_b = Vec::with_capacity(compact_out);
    for &tag in &tags {
        let row_start = usize::from(tag) * width;
        let w_start = row_start * spec.time_dim;
        let w_end = (row_start + width) * spec.time_dim;
        compact_w.extend_from_slice(&proj.weight[w_start..w_end]);
        compact_b.extend_from_slice(&proj.bias[row_start..row_start + width]);
    }

    let t = plan.timesteps.len();
    let mlir = emit_bf16_adaln_proj(t, spec.time_dim, compact_out)?;
    let exec = dev.compile_mlir(&mlir)?;
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let x_buf = dev.upload_bf16(&x_bf16, &[t as i64, spec.time_dim as i64], sem)?;
    let w_buf = dev.upload_bf16(&compact_w, &[compact_out as i64, spec.time_dim as i64], sem)?;
    let b_buf = dev.upload_bf16(&compact_b, &[compact_out as i64], sem)?;
    let outs = exec.execute(&[&x_buf, &w_buf, &b_buf], &[t * compact_out * 2])?;
    let y = outs[0].download_bf16()?;
    drop((outs, x_buf, w_buf, b_buf, exec));

    let mut table = Vec::with_capacity(plan.pairs.len() * width);
    for &(t_idx, tag) in &plan.pairs {
        let off = adaln_pair_offset(&tags, width, t_idx, tag)?;
        table.extend_from_slice(&y[off..off + width]);
    }
    Ok(table)
}

/// Projects `adaln_input(timesteps)` through every block's `adaln_proj.linear` and `norm_out.linear`
/// on TPU, pipelining zero-copy mmap validation and async uploads across layers.
pub(crate) fn compute_all_adaln_tables(
    dev: &TpuDevice,
    spec: &ImageSpec,
    ckpt: &MappedCheckpoint,
    plan: &AdalnPlan,
    unaligned: &mut Vec<String>,
) -> Result<(Vec<Vec<bf16>>, Vec<bf16>)> {
    compute_all_adaln_tables_h3(dev, &spec.to_h3_spec(), ckpt, plan, unaligned)
}

/// Projects `adaln_input(timesteps)` through every block's `adaln_proj.linear` and `norm_out.linear`
/// on TPU for a MiniMax-H3 [`H3Spec`], pipelining zero-copy mmap validation and async uploads across layers.
pub fn compute_all_adaln_tables_h3(
    dev: &TpuDevice,
    spec: &H3Spec,
    ckpt: &MappedCheckpoint,
    plan: &AdalnPlan,
    unaligned: &mut Vec<String>,
) -> Result<(Vec<Vec<bf16>>, Vec<bf16>)> {
    ensure!(!plan.timesteps.is_empty(), "AdalnPlan has zero timesteps");
    ensure!(!plan.pairs.is_empty(), "AdalnPlan has zero pairs");
    let width = 6 * spec.hidden;
    let tags = adaln_tags(&plan.pairs);
    ensure!(
        tags.iter().all(|&t| u32::from(t) < MODALITIES),
        "AdalnPlan tag out of range: {tags:?}"
    );
    let time_embedder = load_time_embedder_h3(ckpt, spec)?;
    let x_bf16 = adaln_input(spec, &time_embedder, &plan.timesteps);
    let t = plan.timesteps.len();
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_buf = dev.upload_bf16(&x_bf16, &[t as i64, spec.time_dim as i64], sem)?;

    let compact_out = tags.len() * width;
    let block_exec = dev.compile_mlir(&emit_bf16_adaln_proj(t, spec.time_dim, compact_out)?)?;
    let full_out = width * MODALITIES as usize;
    let mut layer_tables = Vec::with_capacity(spec.layers);
    if spec.layers > 0 {
        prefetch_adaln_layer_mmap(ckpt, 0, &tags, width, spec.time_dim);
        if spec.layers > 1 {
            prefetch_adaln_layer_mmap(ckpt, 1, &tags, width, spec.time_dim);
        }
        let mut cur = stage_adaln_layer_from_mmap(
            dev,
            ckpt,
            0,
            &tags,
            (full_out, width, spec.time_dim),
            unaligned,
        )?;
        for layer in 0..spec.layers {
            let (cur_w, cur_b) = cur;
            cur_w
                .await_ready()
                .with_context(|| format!("await AdaLN weight layer {layer}"))?;
            cur_b
                .await_ready()
                .with_context(|| format!("await AdaLN bias layer {layer}"))?;
            let (outs, ev) =
                block_exec.execute_async(&[&x_buf, &cur_w, &cur_b], &[t * compact_out * 2])?;
            let next = if layer + 1 < spec.layers {
                if layer + 2 < spec.layers {
                    prefetch_adaln_layer_mmap(ckpt, layer + 2, &tags, width, spec.time_dim);
                }
                Some(stage_adaln_layer_from_mmap(
                    dev,
                    ckpt,
                    layer + 1,
                    &tags,
                    (full_out, width, spec.time_dim),
                    unaligned,
                )?)
            } else {
                None
            };
            ev.wait()
                .with_context(|| format!("execute AdaLN proj layer {layer}"))?;
            let y = outs[0].download_bf16()?;
            drop((outs, cur_w, cur_b));
            let mut table = Vec::with_capacity(plan.pairs.len() * width);
            for &(t_idx, tag) in &plan.pairs {
                let off = adaln_pair_offset(&tags, width, t_idx, tag)?;
                table.extend_from_slice(&y[off..off + width]);
            }
            layer_tables.push(table);
            if let Some(n) = next {
                cur = n;
            } else {
                break;
            }
        }
    }
    drop(block_exec);

    let norm_out_table = project_norm_out_adaln_h3(dev, spec, ckpt, &x_buf, t, unaligned)?;
    drop(x_buf);
    Ok((layer_tables, norm_out_table))
}

/// Projects `adaln_input(timesteps)` through one block's `adaln_proj.linear` on TPU for an [`H3Spec`],
/// returning compact `[plan.pairs.len(), 6, spec.hidden]` BF16 rows in `plan.pairs` order.
#[cfg(test)]
pub(crate) fn compute_block_adaln_table_h3(
    dev: &TpuDevice,
    spec: &H3Spec,
    ckpt: &MappedCheckpoint,
    layer: usize,
    plan: &AdalnPlan,
    unaligned: &mut Vec<String>,
) -> Result<Vec<bf16>> {
    ensure!(!plan.timesteps.is_empty(), "AdalnPlan has zero timesteps");
    ensure!(!plan.pairs.is_empty(), "AdalnPlan has zero pairs");
    let width = 6 * spec.hidden;
    let tags = adaln_tags(&plan.pairs);
    ensure!(
        tags.iter().all(|&t| u32::from(t) < MODALITIES),
        "AdalnPlan tag out of range: {tags:?}"
    );
    let time_embedder = load_time_embedder_h3(ckpt, spec)?;
    let x_bf16 = adaln_input(spec, &time_embedder, &plan.timesteps);
    let t = plan.timesteps.len();
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let x_buf = dev.upload_bf16(&x_bf16, &[t as i64, spec.time_dim as i64], sem)?;
    let compact_out = tags.len() * width;
    let full_out = width * MODALITIES as usize;
    let block_exec = dev.compile_mlir(&emit_bf16_adaln_proj(t, spec.time_dim, compact_out)?)?;
    let (w_buf, b_buf) = stage_adaln_layer_from_mmap(
        dev,
        ckpt,
        layer,
        &tags,
        (full_out, width, spec.time_dim),
        unaligned,
    )?;
    w_buf
        .await_ready()
        .with_context(|| format!("await AdaLN weight layer {layer}"))?;
    b_buf
        .await_ready()
        .with_context(|| format!("await AdaLN bias layer {layer}"))?;
    let outs = block_exec.execute(&[&x_buf, &w_buf, &b_buf], &[t * compact_out * 2])?;
    let y = outs[0].download_bf16()?;
    drop((outs, w_buf, b_buf, x_buf, block_exec));

    let mut table = Vec::with_capacity(plan.pairs.len() * width);
    for &(t_idx, tag) in &plan.pairs {
        let off = adaln_pair_offset(&tags, width, t_idx, tag)?;
        table.extend_from_slice(&y[off..off + width]);
    }
    Ok(table)
}

fn prefetch_adaln_layer_mmap(
    ckpt: &MappedCheckpoint,
    layer: usize,
    tags: &[u8],
    width: usize,
    time_dim: usize,
) {
    let prefix = format!("transformer_blocks.{layer}.adaln_proj.linear");
    if let Ok(w_view) = ckpt.tensor(&format!("{prefix}.weight")) {
        let data = w_view.data();
        for &tag in tags {
            let start = usize::from(tag) * width * time_dim * 2;
            let end = (usize::from(tag) + 1) * width * time_dim * 2;
            if let Some(slice) = data.get(start..end) {
                prefetch_mmap_slice(slice);
            }
        }
    }
    if let Ok(b_view) = ckpt.tensor(&format!("{prefix}.bias")) {
        prefetch_mmap_slice(b_view.data());
    }
}

fn stage_adaln_layer_from_mmap(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    layer: usize,
    tags: &[u8],
    (full_out, width, time_dim): (usize, usize, usize),
    unaligned: &mut Vec<String>,
) -> Result<(TpuBuffer, TpuBuffer)> {
    let prefix = format!("transformer_blocks.{layer}.adaln_proj.linear");
    let w_view = ckpt.tensor(&format!("{prefix}.weight"))?;
    let b_view = ckpt.tensor(&format!("{prefix}.bias"))?;
    // Declared before `done_events` so any `AlignedCopy` scratch drops after PJRT finishes reading it.
    let (w_val, b_val) = extract_tag_adaln_bytes(
        &w_view,
        &b_view,
        tags,
        (full_out, width, time_dim),
        &prefix,
        unaligned,
    )?;
    let compact_out = (tags.len() * width) as i64;
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    // SAFETY: `w_ev` and `b_ev` are awaited (and await on drop if error) before `w_val`/`b_val` drop.
    let (w_buf, w_ev) = unsafe {
        dev.upload_bf16_bytes_async(w_val.as_bytes(), &[compact_out, time_dim as i64], sem, None)?
    };
    let (b_buf, b_ev) =
        unsafe { dev.upload_bf16_bytes_async(b_val.as_bytes(), &[compact_out], sem, None)? };
    let done_events: [TpuEvent; 2] = [w_ev, b_ev];
    for ev in done_events {
        ev.wait()
            .with_context(|| format!("await {prefix} host buffer release"))?;
    }
    drop((w_val, b_val));
    Ok((w_buf, b_buf))
}

pub(crate) fn project_norm_out_adaln_h3(
    dev: &TpuDevice,
    spec: &H3Spec,
    ckpt: &MappedCheckpoint,
    x_buf: &TpuBuffer,
    t: usize,
    unaligned: &mut Vec<String>,
) -> Result<Vec<bf16>> {
    let norm_out_dim = 2 * spec.hidden;
    let norm_exec = dev.compile_mlir(&emit_bf16_adaln_proj(t, spec.time_dim, norm_out_dim)?)?;
    let nw_buf = stage_bf16_tensor_from_mmap(
        dev,
        ckpt,
        "norm_out.linear.weight",
        &[norm_out_dim, spec.time_dim],
        None,
        unaligned,
    )?;
    let nb_buf = stage_bf16_tensor_from_mmap(
        dev,
        ckpt,
        "norm_out.linear.bias",
        &[norm_out_dim],
        None,
        unaligned,
    )?;
    nw_buf.await_ready()?;
    nb_buf.await_ready()?;
    let outs = norm_exec.execute(&[x_buf, &nw_buf, &nb_buf], &[t * norm_out_dim * 2])?;
    let norm_out_table = outs[0].download_bf16()?;
    drop((outs, nw_buf, nb_buf, norm_exec));
    Ok(norm_out_table)
}

fn extract_tag_adaln_bytes<'a>(
    w_view: &TensorView<'a>,
    b_view: &TensorView<'a>,
    tags: &[u8],
    (full_out, width, time_dim): (usize, usize, usize),
    prefix: &str,
    unaligned: &mut Vec<String>,
) -> Result<(ValidatedBf16Bytes<'a>, ValidatedBf16Bytes<'a>)> {
    ensure!(
        w_view.dtype() == Dtype::BF16 && w_view.shape() == [full_out, time_dim],
        "{prefix}.weight dtype/shape mismatch: {:?} {:?}",
        w_view.dtype(),
        w_view.shape()
    );
    ensure!(
        b_view.dtype() == Dtype::BF16 && b_view.shape() == [full_out],
        "{prefix}.bias dtype/shape mismatch: {:?} {:?}",
        b_view.dtype(),
        b_view.shape()
    );
    let w_bytes = w_view.data();
    let b_bytes = b_view.data();
    if !tags.is_empty() && tags.windows(2).all(|w| w[1] == w[0] + 1) {
        let row_start = usize::from(tags[0]) * width;
        let row_end = (usize::from(tags[0]) + tags.len()) * width;
        let w_name = format!("{prefix}.weight");
        let b_name = format!("{prefix}.bias");
        let w_val = validate_bf16_bytes_parallel(
            &w_bytes[row_start * time_dim * 2..row_end * time_dim * 2],
            &w_name,
        )?;
        if w_val.is_aligned_copy() {
            unaligned.push(w_name);
        }
        let b_val = validate_bf16_bytes_parallel(&b_bytes[row_start * 2..row_end * 2], &b_name)?;
        if b_val.is_aligned_copy() {
            unaligned.push(b_name);
        }
        return Ok((w_val, b_val));
    }

    let mut compact_w = Vec::with_capacity(tags.len() * width * time_dim);
    let mut compact_b = Vec::with_capacity(tags.len() * width);
    for &tag in tags {
        let row_start = usize::from(tag) * width;
        let w_slice = &w_bytes[row_start * time_dim * 2..(row_start + width) * time_dim * 2];
        ensure!(
            check_bf16_bytes_finite(w_slice),
            "{prefix}.weight contains non-finite value"
        );
        compact_w.extend(
            w_slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&chunk| bf16::from_le_bytes(chunk)),
        );
        let b_slice = &b_bytes[row_start * 2..(row_start + width) * 2];
        ensure!(
            check_bf16_bytes_finite(b_slice),
            "{prefix}.bias contains non-finite value"
        );
        compact_b.extend(
            b_slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&chunk| bf16::from_le_bytes(chunk)),
        );
    }
    Ok((
        ValidatedBf16Bytes::AlignedCopy(compact_w),
        ValidatedBf16Bytes::AlignedCopy(compact_b),
    ))
}

/// Deterministic HBM staging action for one block in a denoising pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PrefetchStep {
    pub(crate) block: usize,
    pub(crate) load_before: Option<usize>,
    pub(crate) prefetch_during: Option<usize>,
    pub(crate) release_after: bool,
}

/// Derives per-block load, overlapped prefetch, and HBM release actions bounded by `prefetch_depth`. With depth 2
/// the next streamed block, at any distance, is prefetched during the first block that finds the prefetch slot free.
pub(crate) fn plan_prefetch_schedule(
    placements: &[BlockPlacement],
    prefetch_depth: usize,
) -> Result<Vec<PrefetchStep>> {
    ensure!(!placements.is_empty(), "empty placement schedule");
    let any_streamed = placements.iter().any(|&p| p != BlockPlacement::HbmResident);
    if prefetch_depth == 0 {
        ensure!(
            !any_streamed,
            "prefetch_depth=0 cannot execute streamed blocks"
        );
    }
    let mut next_streamed = vec![None; placements.len()];
    for block in (0..placements.len().saturating_sub(1)).rev() {
        next_streamed[block] = if placements[block + 1] == BlockPlacement::HbmResident {
            next_streamed[block + 1]
        } else {
            Some(block + 1)
        };
    }
    let mut steps = Vec::with_capacity(placements.len());
    let mut prefetched: Option<usize> = None;
    for (block, &placement) in placements.iter().enumerate() {
        let is_streamed = placement != BlockPlacement::HbmResident;
        let load_before = if is_streamed && prefetched != Some(block) {
            Some(block)
        } else {
            None
        };
        if prefetched == Some(block) {
            prefetched = None;
        }
        let prefetch_during = if prefetch_depth >= 2 && prefetched.is_none() {
            prefetched = next_streamed[block];
            prefetched
        } else {
            None
        };
        steps.push(PrefetchStep {
            block,
            load_before,
            prefetch_during,
            release_after: is_streamed,
        });
    }
    Ok(steps)
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct StackStepStats {
    pub hbm_blocks_run: usize,
    pub pinned_blocks_run: usize,
    pub pageable_blocks_run: usize,
    pub disk_blocks_run: usize,
    pub overlapped_prefetches: usize,
    pub peak_staging_slots: usize,
    pub hbm_blocks_ms: f64,
    pub streamed_blocks_ms: f64,
}

pub(crate) trait StepRunner {
    type Slot;
    type Event;

    fn is_hbm_resident(&self, block: usize) -> bool;
    fn record_block_tier(&self, block: usize, stats: &mut StackStepStats);
    fn stage_async(&mut self, block: usize) -> Result<Self::Slot>;
    fn await_staged(&mut self, block: usize, slot: &Self::Slot) -> Result<()>;
    fn execute_async(&mut self, block: usize, staged: Option<&Self::Slot>) -> Result<Self::Event>;
    fn wait_event(&mut self, block: usize, event: Self::Event) -> Result<()>;
    fn release_staged(&mut self, block: usize, slot: Self::Slot);
}

pub(crate) fn run_step_schedule<R: StepRunner>(
    schedule: &[PrefetchStep],
    prefetch_depth: usize,
    runner: &mut R,
) -> Result<StackStepStats> {
    let mut stats = StackStepStats::default();
    let mut active_slot: Option<(usize, R::Slot)> = None;
    let mut prefetched_slot: Option<(usize, R::Slot)> = None;
    let mut pending_hbm_events: Vec<(usize, R::Event)> = Vec::new();
    let mut hbm_burst_start: Option<Instant> = None;

    for step in schedule {
        let b = step.block;
        if step.release_after && !pending_hbm_events.is_empty() {
            for (hb, ev) in pending_hbm_events.drain(..) {
                runner.wait_event(hb, ev)?;
            }
            if let Some(t0) = hbm_burst_start.take() {
                stats.hbm_blocks_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_stream = if step.release_after {
            Some(Instant::now())
        } else {
            if hbm_burst_start.is_none() {
                hbm_burst_start = Some(Instant::now());
            }
            None
        };

        if let Some(load_b) = step.load_before {
            ensure!(
                load_b == b && active_slot.is_none(),
                "prefetch schedule load_before mismatch at block {b}"
            );
            let staged = runner.stage_async(b)?;
            active_slot = Some((b, staged));
        } else if step.release_after {
            let (pf_b, staged) = prefetched_slot
                .take()
                .with_context(|| format!("missing prefetched weights for block {b}"))?;
            ensure!(pf_b == b, "prefetched block {pf_b} != {b}");
            active_slot = Some((b, staged));
        }

        if let Some((_, staged)) = active_slot.as_ref() {
            runner.await_staged(b, staged)?;
        }

        let live_before =
            usize::from(active_slot.is_some()) + usize::from(prefetched_slot.is_some());
        stats.peak_staging_slots = stats.peak_staging_slots.max(live_before);
        runner.record_block_tier(b, &mut stats);

        let staged_ref = if runner.is_hbm_resident(b) {
            None
        } else {
            Some(&active_slot.as_ref().context("missing active slot")?.1)
        };
        let ev = runner.execute_async(b, staged_ref)?;

        if let Some(next_b) = step.prefetch_during {
            ensure!(
                prefetched_slot.is_none(),
                "prefetch slot already occupied before block {next_b}"
            );
            let staged = runner.stage_async(next_b)?;
            prefetched_slot = Some((next_b, staged));
            stats.overlapped_prefetches += 1;
            let live_during =
                usize::from(active_slot.is_some()) + usize::from(prefetched_slot.is_some());
            stats.peak_staging_slots = stats.peak_staging_slots.max(live_during);
        }

        if step.release_after {
            runner.wait_event(b, ev)?;
            let (rel_b, slot) = active_slot
                .take()
                .with_context(|| format!("missing active slot to release for block {b}"))?;
            ensure!(rel_b == b, "release block {rel_b} != {b}");
            runner.release_staged(b, slot);
            if let Some(t0) = t_stream {
                stats.streamed_blocks_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        } else {
            pending_hbm_events.push((b, ev));
        }
    }

    if !pending_hbm_events.is_empty() {
        for (hb, ev) in pending_hbm_events.drain(..) {
            runner.wait_event(hb, ev)?;
        }
        if let Some(t0) = hbm_burst_start.take() {
            stats.hbm_blocks_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
    }

    ensure!(
        active_slot.is_none() && prefetched_slot.is_none(),
        "DitBlockStack leaked staging slot after step"
    );
    ensure!(
        stats.peak_staging_slots <= prefetch_depth,
        "staging slots {} exceeded prefetch_depth {}",
        stats.peak_staging_slots,
        prefetch_depth
    );
    Ok(stats)
}

enum PlacedDitBlock {
    HbmResident([TpuBuffer; 10]),
    PinnedHost([TpuBuffer; 10]),
    PageableHost(HostDitBlockWeights),
    DiskStreamed { layer: usize },
}

/// Multi-tier 50-block DiT stack executing the setup-derived [`TpuPlacementPlan`] with async prefetch overlap.
pub(crate) struct DitBlockStack {
    spec: ImageSpec,
    prefetch_depth: usize,
    schedule: Vec<PrefetchStep>,
    blocks: Vec<PlacedDitBlock>,
    adaln_hbm: Vec<TpuBuffer>,
    logged_runtime_unaligned: Cell<bool>,
}

impl DitBlockStack {
    pub(crate) fn load(
        dev: &TpuDevice,
        spec: &ImageSpec,
        ckpt: &MappedCheckpoint,
        plan: &TpuPlacementPlan,
        (adaln_tables, adaln_pairs): (&[Vec<bf16>], usize),
        unaligned: &mut Vec<String>,
    ) -> Result<Self> {
        ensure!(
            plan.blocks.len() == spec.layers && adaln_tables.len() == spec.layers,
            "DitBlockStack layer count mismatch: plan={} adaln={} spec={}",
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
                    .with_context(|| format!("upload AdaLN table layer {layer}"))?,
            );
        }
        let mut blocks = Vec::with_capacity(spec.layers);
        for (lookahead, &tier) in plan.blocks.iter().enumerate().take(2) {
            if tier != BlockPlacement::DiskStreamed {
                prefetch_dit_block_mmap(ckpt, spec, &format!("transformer_blocks.{lookahead}"));
            }
        }
        for (layer, &tier) in plan.blocks.iter().enumerate() {
            if let Some(&next_tier) = plan.blocks.get(layer + 2)
                && next_tier != BlockPlacement::DiskStreamed
            {
                prefetch_dit_block_mmap(ckpt, spec, &format!("transformer_blocks.{}", layer + 2));
            }
            let prefix = format!("transformer_blocks.{layer}");
            let placed = match tier {
                BlockPlacement::HbmResident => PlacedDitBlock::HbmResident(
                    stage_dit_block_from_mmap(dev, ckpt, spec, &prefix, None, unaligned)?,
                ),
                BlockPlacement::PinnedHostStreamed => {
                    let pinned = dev
                        .pinned_host_memory()
                        .context("plan assigned PinnedHostStreamed without pinned_host memory")?;
                    PlacedDitBlock::PinnedHost(stage_dit_block_from_mmap(
                        dev,
                        ckpt,
                        spec,
                        &prefix,
                        Some(pinned),
                        unaligned,
                    )?)
                }
                BlockPlacement::PageableHostStreamed => {
                    PlacedDitBlock::PageableHost(load_block_active_weights(ckpt, spec, layer)?)
                }
                BlockPlacement::DiskStreamed => PlacedDitBlock::DiskStreamed { layer },
            };
            blocks.push(placed);
        }
        for (layer, placed) in blocks.iter().enumerate() {
            let bufs = match placed {
                PlacedDitBlock::HbmResident(bufs) | PlacedDitBlock::PinnedHost(bufs) => bufs,
                PlacedDitBlock::PageableHost(_) | PlacedDitBlock::DiskStreamed { .. } => continue,
            };
            for buf in bufs {
                buf.await_ready()
                    .with_context(|| format!("await staged DiT block {layer}"))?;
            }
        }
        Ok(Self {
            spec: spec.clone(),
            prefetch_depth: plan.prefetch_depth,
            schedule,
            blocks,
            adaln_hbm,
            logged_runtime_unaligned: Cell::new(false),
        })
    }

    fn stage_block_to_hbm_async(
        &self,
        dev: &TpuDevice,
        ckpt: &MappedCheckpoint,
        layer: usize,
    ) -> Result<[TpuBuffer; 10]> {
        match &self.blocks[layer] {
            PlacedDitBlock::PinnedHost(pinned) => {
                let mut out = Vec::with_capacity(10);
                for buf in pinned {
                    out.push(dev.copy_buffer_to_default_hbm_async(buf)?);
                }
                out.try_into()
                    .map_err(|_| anyhow::anyhow!("block weight buffer count != 10"))
            }
            PlacedDitBlock::PageableHost(w) => upload_block_weights(dev, &self.spec, w, None),
            PlacedDitBlock::DiskStreamed { layer: l } => {
                if *l + 1 < self.spec.layers
                    && matches!(self.blocks[*l + 1], PlacedDitBlock::DiskStreamed { .. })
                {
                    prefetch_dit_block_mmap(
                        ckpt,
                        &self.spec,
                        &format!("transformer_blocks.{}", *l + 1),
                    );
                }
                let mut runtime_unaligned = Vec::new();
                let bufs = stage_dit_block_from_mmap(
                    dev,
                    ckpt,
                    &self.spec,
                    &format!("transformer_blocks.{l}"),
                    None,
                    &mut runtime_unaligned,
                )?;
                if !self.logged_runtime_unaligned.get() && !runtime_unaligned.is_empty() {
                    log_unaligned_scratch_once(&runtime_unaligned);
                    self.logged_runtime_unaligned.set(true);
                }
                Ok(bufs)
            }
            PlacedDitBlock::HbmResident(_) => {
                anyhow::bail!("stage_block_to_hbm_async called on HbmResident layer {layer}")
            }
        }
    }

    /// Runs all 50 blocks for one denoising step, dispatching HBM-resident blocks asynchronously
    /// and overlapping next-block H2D copies with TPU compute.
    pub(crate) fn run_step(
        &self,
        dev: &TpuDevice,
        exec: &TpuExecutable,
        ckpt: &MappedCheckpoint,
        x: TpuBuffer,
        (row_pairs, rotary, rows): (&TpuBuffer, &TpuBuffer, usize),
    ) -> Result<(TpuBuffer, StackStepStats)> {
        struct TpuStepRunner<'a> {
            stack: &'a DitBlockStack,
            dev: &'a TpuDevice,
            exec: &'a TpuExecutable,
            ckpt: &'a MappedCheckpoint,
            row_pairs: &'a TpuBuffer,
            rotary: &'a TpuBuffer,
            out_bytes: usize,
            x: Option<TpuBuffer>,
        }

        impl StepRunner for TpuStepRunner<'_> {
            type Slot = [TpuBuffer; 10];
            type Event = TpuEvent;

            fn is_hbm_resident(&self, block: usize) -> bool {
                matches!(self.stack.blocks[block], PlacedDitBlock::HbmResident(_))
            }

            fn record_block_tier(&self, block: usize, stats: &mut StackStepStats) {
                match self.stack.blocks[block] {
                    PlacedDitBlock::HbmResident(_) => stats.hbm_blocks_run += 1,
                    PlacedDitBlock::PinnedHost(_) => stats.pinned_blocks_run += 1,
                    PlacedDitBlock::PageableHost(_) => stats.pageable_blocks_run += 1,
                    PlacedDitBlock::DiskStreamed { .. } => stats.disk_blocks_run += 1,
                }
            }

            fn stage_async(&mut self, block: usize) -> Result<Self::Slot> {
                self.stack
                    .stage_block_to_hbm_async(self.dev, self.ckpt, block)
            }

            fn await_staged(&mut self, block: usize, slot: &Self::Slot) -> Result<()> {
                for buf in slot {
                    buf.await_ready()
                        .with_context(|| format!("await staged weights for block {block}"))?;
                }
                Ok(())
            }

            fn execute_async(
                &mut self,
                block: usize,
                staged: Option<&Self::Slot>,
            ) -> Result<Self::Event> {
                let weights_ref: &[TpuBuffer; 10] = match &self.stack.blocks[block] {
                    PlacedDitBlock::HbmResident(bufs) => bufs,
                    PlacedDitBlock::PinnedHost(_)
                    | PlacedDitBlock::PageableHost(_)
                    | PlacedDitBlock::DiskStreamed { .. } => {
                        staged.with_context(|| format!("missing active slot for block {block}"))?
                    }
                };
                let cur_x = self.x.as_ref().context("missing activation buffer")?;
                let mut args: Vec<&TpuBuffer> = Vec::with_capacity(14);
                args.push(cur_x);
                args.push(&self.stack.adaln_hbm[block]);
                args.push(self.row_pairs);
                args.push(self.rotary);
                for wb in weights_ref {
                    args.push(wb);
                }
                let (mut outs, ev) = self.exec.execute_async(&args, &[self.out_bytes])?;
                let next_x = outs.pop().context("DiT block returned zero outputs")?;
                self.x = Some(next_x);
                Ok(ev)
            }

            fn wait_event(&mut self, block: usize, event: Self::Event) -> Result<()> {
                event
                    .wait()
                    .with_context(|| format!("DiT block {block} execute"))
            }

            fn release_staged(&mut self, _block: usize, slot: Self::Slot) {
                drop(slot);
            }
        }

        let mut runner = TpuStepRunner {
            stack: self,
            dev,
            exec,
            ckpt,
            row_pairs,
            rotary,
            out_bytes: rows * self.spec.hidden * 2,
            x: Some(x),
        };
        let stats = run_step_schedule(&self.schedule, self.prefetch_depth, &mut runner)?;
        let out_x = runner.x.context("missing output activation after step")?;
        Ok((out_x, stats))
    }
}

pub(crate) fn log_unaligned_scratch_once(unaligned: &[String]) {
    if !unaligned.is_empty() {
        eprintln!(
            "tpu: aligned scratch copy for odd-offset BF16 tensors ({}): {}",
            unaligned.len(),
            unaligned.join(", ")
        );
    }
}

pub(crate) fn h3_block_tensor_specs(spec: &H3Spec, prefix: &str) -> [(String, Vec<usize>); 10] {
    let d = spec.hidden;
    let w = spec.heads * spec.head_dim;
    let hd = spec.head_dim;
    let f = spec.ffn;
    [
        (format!("{prefix}.norm1.weight"), vec![d]),
        (format!("{prefix}.attn.to_q.weight"), vec![w, d]),
        (format!("{prefix}.attn.to_k.weight"), vec![w, d]),
        (format!("{prefix}.attn.to_v.weight"), vec![w, d]),
        (format!("{prefix}.attn.norm_q.weight"), vec![hd]),
        (format!("{prefix}.attn.norm_k.weight"), vec![hd]),
        (format!("{prefix}.attn.to_out.0.weight"), vec![d, w]),
        (format!("{prefix}.norm2.weight"), vec![d]),
        (format!("{prefix}.ff.net.0.proj.weight"), vec![2 * f, d]),
        (format!("{prefix}.ff.net.2.weight"), vec![d, f]),
    ]
}

pub(crate) fn h3_lora_tensor_specs(
    spec: &H3Spec,
    prefix: &str,
    rank: usize,
) -> [(String, Vec<usize>); 12] {
    let d = spec.hidden;
    let w = spec.heads * spec.head_dim;
    let f = spec.ffn;
    [
        (
            format!("{prefix}.attn.to_q.lora_A.default.weight"),
            vec![rank, d],
        ),
        (
            format!("{prefix}.attn.to_q.lora_B.default.weight"),
            vec![w, rank],
        ),
        (
            format!("{prefix}.attn.to_k.lora_A.default.weight"),
            vec![rank, d],
        ),
        (
            format!("{prefix}.attn.to_k.lora_B.default.weight"),
            vec![w, rank],
        ),
        (
            format!("{prefix}.attn.to_v.lora_A.default.weight"),
            vec![rank, d],
        ),
        (
            format!("{prefix}.attn.to_v.lora_B.default.weight"),
            vec![w, rank],
        ),
        (
            format!("{prefix}.attn.to_out.0.lora_A.default.weight"),
            vec![rank, w],
        ),
        (
            format!("{prefix}.attn.to_out.0.lora_B.default.weight"),
            vec![d, rank],
        ),
        (
            format!("{prefix}.ff.net.0.proj.lora_A.default.weight"),
            vec![rank, d],
        ),
        (
            format!("{prefix}.ff.net.0.proj.lora_B.default.weight"),
            vec![2 * f, rank],
        ),
        (
            format!("{prefix}.ff.net.2.lora_A.default.weight"),
            vec![rank, f],
        ),
        (
            format!("{prefix}.ff.net.2.lora_B.default.weight"),
            vec![d, rank],
        ),
    ]
}

/// Derives active BF16 bytes of one MiniMax-H3 transformer block (plus optional online LoRA) from `spec`.
pub(crate) fn active_h3_block_bytes_from_spec(spec: &H3Spec, lora_rank: usize) -> u64 {
    let base: u64 = h3_block_tensor_specs(spec, "b")
        .iter()
        .map(|(_, shape)| shape.iter().product::<usize>() as u64 * 2)
        .sum();
    let lora: u64 = if lora_rank > 0 {
        h3_lora_tensor_specs(spec, "b", lora_rank)
            .iter()
            .map(|(_, shape)| shape.iter().product::<usize>() as u64 * 2)
            .sum()
    } else {
        0
    };
    base + lora
}

/// Derives active BF16 bytes of `prefix` directly from safetensors headers and verifies consistency with `spec`.
pub(crate) fn active_h3_block_bytes_from_ckpt(
    base_ckpt: &MappedCheckpoint,
    lora_ckpt: Option<&MappedCheckpoint>,
    spec: &H3Spec,
    lora_rank: usize,
    prefix: &str,
) -> Result<u64> {
    let mut total = 0u64;
    for (name, shape) in h3_block_tensor_specs(spec, prefix) {
        let view = base_ckpt.tensor(&name)?;
        ensure!(
            view.dtype() == Dtype::BF16 && view.shape() == shape.as_slice(),
            "tensor {name} header {:?}/{:?} != BF16/{shape:?}",
            view.dtype(),
            view.shape()
        );
        total = total
            .checked_add(view.data().len() as u64)
            .context("block byte sum overflow")?;
    }
    if lora_rank > 0 {
        let lckpt = lora_ckpt.context("lora_rank > 0 requires LoRA checkpoint")?;
        for (name, shape) in h3_lora_tensor_specs(spec, prefix, lora_rank) {
            let view = lckpt.tensor(&name)?;
            ensure!(
                view.dtype() == Dtype::BF16 && view.shape() == shape.as_slice(),
                "tensor {name} header {:?}/{:?} != BF16/{shape:?}",
                view.dtype(),
                view.shape()
            );
            total = total
                .checked_add(view.data().len() as u64)
                .context("LoRA block byte sum overflow")?;
        }
    }
    let expected = active_h3_block_bytes_from_spec(spec, lora_rank);
    ensure!(
        total == expected,
        "header-derived block bytes {total} != spec-derived {expected} for {prefix}"
    );
    Ok(total)
}

fn dit_block_tensor_specs(spec: &ImageSpec, prefix: &str) -> [(String, Vec<usize>); 10] {
    h3_block_tensor_specs(&spec.to_h3_spec(), prefix)
}

pub(crate) fn prefetch_dit_block_mmap(ckpt: &MappedCheckpoint, spec: &ImageSpec, prefix: &str) {
    for (name, _) in dit_block_tensor_specs(spec, prefix) {
        if let Ok(view) = ckpt.tensor(&name) {
            prefetch_mmap_slice(view.data());
        }
    }
}

/// Validates one BF16 tensor in parallel on mmap and uploads asynchronously, waiting only for host release.
pub(crate) fn stage_bf16_tensor_from_mmap(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
    target_memory: Option<&MemoryKindInfo>,
    unaligned: &mut Vec<String>,
) -> Result<TpuBuffer> {
    let view = ckpt.tensor(name)?;
    // Declared before `done_ev` so any `AlignedCopy` scratch drops after PJRT finishes reading it.
    let validated = validate_bf16_view_parallel(&view, name, expected_shape)?;
    if validated.is_aligned_copy() {
        unaligned.push(name.to_string());
    }
    let dims: Vec<i64> = expected_shape.iter().map(|&v| v as i64).collect();
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    // SAFETY: `done_ev` is awaited (and awaits on drop if error) before `validated` drops.
    let (buf, done_ev) =
        unsafe { dev.upload_bf16_bytes_async(validated.as_bytes(), &dims, sem, target_memory)? };
    done_ev
        .wait()
        .with_context(|| format!("await {name} host buffer release"))?;
    drop(validated);
    Ok(buf)
}

/// Validates the 10 BF16 tensors of a DiT or refiner block in parallel on mmap and uploads asynchronously in one batch.
pub(crate) fn stage_dit_block_from_mmap(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    spec: &ImageSpec,
    prefix: &str,
    target_memory: Option<&MemoryKindInfo>,
    unaligned: &mut Vec<String>,
) -> Result<[TpuBuffer; 10]> {
    let specs = dit_block_tensor_specs(spec, prefix);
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
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let mut bufs = Vec::with_capacity(validated.len());
    let mut done_events: Vec<TpuEvent> = Vec::with_capacity(validated.len());
    for (bytes, dims) in &validated {
        // SAFETY: `done_events` is awaited (and awaits on drop if error) so `bytes` outlives the transfer.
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
    bufs.try_into()
        .map_err(|_| anyhow::anyhow!("block weight buffer count != 10 for {prefix}"))
}

fn upload_block_weights(
    dev: &TpuDevice,
    spec: &ImageSpec,
    weights: &HostDitBlockWeights,
    target_memory: Option<&MemoryKindInfo>,
) -> Result<[TpuBuffer; 10]> {
    let d = spec.hidden as i64;
    let w = (spec.heads * spec.head_dim) as i64;
    let hd = spec.head_dim as i64;
    let f = spec.ffn as i64;
    let f2 = (2 * spec.ffn) as i64;
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    Ok([
        dev.upload_bf16_to_memory(&weights.norm1, &[d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.to_q, &[w, d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.to_k, &[w, d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.to_v, &[w, d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.norm_q, &[hd], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.norm_k, &[hd], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.to_out, &[d, w], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.norm2, &[d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.ff_up, &[f2, d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.ff_down, &[d, f], sem, target_memory)?,
    ])
}

/// Loads `time_embedder.linear_{1,2}.{weight,bias}` (F32) for an [`H3Spec`] from a multi-shard checkpoint.
pub(crate) fn load_time_embedder_h3(
    ckpt: &MappedCheckpoint,
    spec: &H3Spec,
) -> Result<AdalnTimeEmbedder> {
    Ok(AdalnTimeEmbedder {
        linear_1_weight: read_f32_ckpt(
            ckpt,
            "time_embedder.linear_1.weight",
            &[spec.time_hidden, spec.freq_dim],
        )?,
        linear_1_bias: read_f32_ckpt(ckpt, "time_embedder.linear_1.bias", &[spec.time_hidden])?,
        linear_2_weight: read_f32_ckpt(
            ckpt,
            "time_embedder.linear_2.weight",
            &[spec.time_dim, spec.time_hidden],
        )?,
        linear_2_bias: read_f32_ckpt(ckpt, "time_embedder.linear_2.bias", &[spec.time_dim])?,
    })
}

fn load_block_active_weights(
    ckpt: &MappedCheckpoint,
    spec: &ImageSpec,
    layer: usize,
) -> Result<HostDitBlockWeights> {
    let d = spec.hidden;
    let w = spec.heads * spec.head_dim;
    let hd = spec.head_dim;
    let f = spec.ffn;
    let p = format!("transformer_blocks.{layer}");
    Ok(HostDitBlockWeights {
        norm1: read_bf16_ckpt(ckpt, &format!("{p}.norm1.weight"), &[d])?,
        to_q: read_bf16_ckpt(ckpt, &format!("{p}.attn.to_q.weight"), &[w, d])?,
        to_k: read_bf16_ckpt(ckpt, &format!("{p}.attn.to_k.weight"), &[w, d])?,
        to_v: read_bf16_ckpt(ckpt, &format!("{p}.attn.to_v.weight"), &[w, d])?,
        norm_q: read_bf16_ckpt(ckpt, &format!("{p}.attn.norm_q.weight"), &[hd])?,
        norm_k: read_bf16_ckpt(ckpt, &format!("{p}.attn.norm_k.weight"), &[hd])?,
        to_out: read_bf16_ckpt(ckpt, &format!("{p}.attn.to_out.0.weight"), &[d, w])?,
        norm2: read_bf16_ckpt(ckpt, &format!("{p}.norm2.weight"), &[d])?,
        ff_up: read_bf16_ckpt(ckpt, &format!("{p}.ff.net.0.proj.weight"), &[2 * f, d])?,
        ff_down: read_bf16_ckpt(ckpt, &format!("{p}.ff.net.2.weight"), &[d, f])?,
    })
}

/// Loads `time_embedder.linear_{1,2}.{weight,bias}` (F32) read-only from a safetensors shard.
pub fn load_time_embedder_from_shard(
    shard_path: &Path,
    spec: &ImageSpec,
) -> Result<AdalnTimeEmbedder> {
    let file = File::open(shard_path).with_context(|| format!("open {}", shard_path.display()))?;
    // SAFETY: read-only memory map of an immutable checkpoint shard.
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("mmap {}", shard_path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parse safetensors {}", shard_path.display()))?;
    Ok(AdalnTimeEmbedder {
        linear_1_weight: read_f32_tensor(
            &st,
            "time_embedder.linear_1.weight",
            &[spec.time_hidden, spec.freq_dim],
        )?,
        linear_1_bias: read_f32_tensor(&st, "time_embedder.linear_1.bias", &[spec.time_hidden])?,
        linear_2_weight: read_f32_tensor(
            &st,
            "time_embedder.linear_2.weight",
            &[spec.time_dim, spec.time_hidden],
        )?,
        linear_2_bias: read_f32_tensor(&st, "time_embedder.linear_2.bias", &[spec.time_dim])?,
    })
}

/// Loads `transformer_blocks.{layer}.adaln_proj.linear.{weight,bias}` (BF16) read-only from a shard.
pub fn load_block_adaln_proj_from_shard(
    shard_path: &Path,
    spec: &ImageSpec,
    layer: usize,
) -> Result<BlockAdalnProjWeights> {
    let file = File::open(shard_path).with_context(|| format!("open {}", shard_path.display()))?;
    // SAFETY: read-only memory map of an immutable checkpoint shard.
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("mmap {}", shard_path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parse safetensors {}", shard_path.display()))?;
    let out_dim = 6 * spec.hidden * MODALITIES as usize;
    let prefix = format!("transformer_blocks.{layer}.adaln_proj.linear");
    Ok(BlockAdalnProjWeights {
        weight: read_bf16_tensor(&st, &format!("{prefix}.weight"), &[out_dim, spec.time_dim])?,
        bias: read_bf16_tensor(&st, &format!("{prefix}.bias"), &[out_dim])?,
    })
}

/// Loads the 10 active BF16 tensors of `transformer_blocks.{layer}` read-only from a safetensors shard.
pub fn load_block_active_weights_from_shard(
    shard_path: &Path,
    spec: &ImageSpec,
    layer: usize,
) -> Result<HostDitBlockWeights> {
    let file = File::open(shard_path).with_context(|| format!("open {}", shard_path.display()))?;
    // SAFETY: read-only memory map of an immutable checkpoint shard.
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("mmap {}", shard_path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parse safetensors {}", shard_path.display()))?;
    let d = spec.hidden;
    let w = spec.heads * spec.head_dim;
    let hd = spec.head_dim;
    let f = spec.ffn;
    let p = format!("transformer_blocks.{layer}");
    Ok(HostDitBlockWeights {
        norm1: read_bf16_tensor(&st, &format!("{p}.norm1.weight"), &[d])?,
        to_q: read_bf16_tensor(&st, &format!("{p}.attn.to_q.weight"), &[w, d])?,
        to_k: read_bf16_tensor(&st, &format!("{p}.attn.to_k.weight"), &[w, d])?,
        to_v: read_bf16_tensor(&st, &format!("{p}.attn.to_v.weight"), &[w, d])?,
        norm_q: read_bf16_tensor(&st, &format!("{p}.attn.norm_q.weight"), &[hd])?,
        norm_k: read_bf16_tensor(&st, &format!("{p}.attn.norm_k.weight"), &[hd])?,
        to_out: read_bf16_tensor(&st, &format!("{p}.attn.to_out.0.weight"), &[d, w])?,
        norm2: read_bf16_tensor(&st, &format!("{p}.norm2.weight"), &[d])?,
        ff_up: read_bf16_tensor(&st, &format!("{p}.ff.net.0.proj.weight"), &[2 * f, d])?,
        ff_down: read_bf16_tensor(&st, &format!("{p}.ff.net.2.weight"), &[d, f])?,
    })
}

pub(crate) fn read_bf16_ckpt(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<bf16>> {
    let view = ckpt.tensor(name)?;
    read_bf16_view(&view, name, expected_shape)
}

pub(crate) fn read_f32_ckpt(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let view = ckpt.tensor(name)?;
    read_f32_view(&view, name, expected_shape)
}

fn read_bf16_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<bf16>> {
    let view = st
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    read_bf16_view(&view, name, expected_shape)
}

const PARALLEL_FINITE_MIN_BYTES: usize = 1024 * 1024;

/// Validated BF16 tensor bytes ready for PJRT upload: zero-copy mmap borrow when 2-byte aligned,
/// or a 2-byte-aligned scratch copy when the shard byte offset is odd.
pub(crate) enum ValidatedBf16Bytes<'a> {
    Borrowed(&'a [u8]),
    AlignedCopy(Vec<bf16>),
}

impl ValidatedBf16Bytes<'_> {
    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::AlignedCopy(vals) => unsafe {
                std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 2)
            },
        }
    }

    pub(crate) fn is_aligned_copy(&self) -> bool {
        matches!(self, Self::AlignedCopy(_))
    }
}

/// Advises the kernel to prefetch an mmap byte range asynchronously (`MADV_WILLNEED`).
pub(crate) fn prefetch_mmap_slice(bytes: &[u8]) {
    #[cfg(unix)]
    if !bytes.is_empty() {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = usize::try_from(page)
            .ok()
            .filter(|&p| p > 0)
            .unwrap_or(4096);
        let addr = bytes.as_ptr() as usize;
        let aligned_addr = addr & !(page_size - 1);
        let aligned_len = (addr - aligned_addr).saturating_add(bytes.len());
        unsafe {
            let _ = libc::madvise(
                aligned_addr as *mut libc::c_void,
                aligned_len,
                libc::MADV_WILLNEED,
            );
        }
    }
}

fn check_bf16_bytes_finite(data: &[u8]) -> bool {
    let check_chunk = |slice: &[u8]| -> bool {
        slice
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&pair| (u16::from_le_bytes(pair) & 0x7f80) != 0x7f80)
    };
    if data.len() < PARALLEL_FINITE_MIN_BYTES {
        return check_chunk(data);
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(32);
    if workers <= 1 {
        return check_chunk(data);
    }
    let elems = data.len() / 2;
    let elems_per_chunk = elems.div_ceil(workers);
    let bytes_per_chunk = elems_per_chunk * 2;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for chunk in data.chunks(bytes_per_chunk) {
            handles.push(scope.spawn(move || check_chunk(chunk)));
        }
        handles.into_iter().all(|h| h.join().unwrap_or(false))
    })
}

/// Validates BF16 finiteness directly on raw bytes without copying when 2-byte aligned.
pub(crate) fn validate_bf16_bytes_parallel<'a>(
    data: &'a [u8],
    name: &str,
) -> Result<ValidatedBf16Bytes<'a>> {
    ensure!(
        data.len().is_multiple_of(2),
        "tensor {name} byte len {} is odd",
        data.len()
    );
    ensure!(
        check_bf16_bytes_finite(data),
        "tensor {name} contains non-finite value"
    );
    if (data.as_ptr() as usize).is_multiple_of(std::mem::align_of::<bf16>()) {
        Ok(ValidatedBf16Bytes::Borrowed(data))
    } else {
        let vals: Vec<bf16> = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| bf16::from_le_bytes(pair))
            .collect();
        Ok(ValidatedBf16Bytes::AlignedCopy(vals))
    }
}

/// Validates BF16 dtype, shape, and finiteness directly on `view` without copying when 2-byte aligned.
pub(crate) fn validate_bf16_view_parallel<'a>(
    view: &TensorView<'a>,
    name: &str,
    expected_shape: &[usize],
) -> Result<ValidatedBf16Bytes<'a>> {
    ensure!(
        view.dtype() == Dtype::BF16,
        "tensor {name} dtype {:?} != BF16",
        view.dtype()
    );
    ensure!(
        view.shape() == expected_shape,
        "tensor {name} shape {:?} != {expected_shape:?}",
        view.shape()
    );
    validate_bf16_bytes_parallel(view.data(), name)
}

fn read_bf16_view(
    view: &TensorView<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<bf16>> {
    ensure!(
        view.dtype() == Dtype::BF16,
        "tensor {name} dtype {:?} != BF16",
        view.dtype()
    );
    ensure!(
        view.shape() == expected_shape,
        "tensor {name} shape {:?} != {expected_shape:?}",
        view.shape()
    );
    let data = view.data();
    ensure!(
        data.len().is_multiple_of(2),
        "tensor {name} byte len {} is odd",
        data.len()
    );
    let mut out = Vec::with_capacity(data.len() / 2);
    for &chunk in data.as_chunks::<2>().0 {
        let v = bf16::from_le_bytes(chunk);
        ensure!(v.is_finite(), "tensor {name} contains non-finite value");
        out.push(v);
    }
    Ok(out)
}

fn read_f32_tensor(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let view = st
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    read_f32_view(&view, name, expected_shape)
}

fn read_f32_view(view: &TensorView<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    ensure!(
        view.dtype() == Dtype::F32,
        "tensor {name} dtype {:?} != F32",
        view.dtype()
    );
    ensure!(
        view.shape() == expected_shape,
        "tensor {name} shape {:?} != {expected_shape:?}",
        view.shape()
    );
    let data = view.data();
    ensure!(
        data.len().is_multiple_of(4),
        "tensor {name} byte len {} not divisible by 4",
        data.len()
    );
    let mut out = Vec::with_capacity(data.len() / 4);
    for &chunk in data.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        ensure!(v.is_finite(), "tensor {name} contains non-finite value");
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "dit_block_tests.rs"]
mod tests;
