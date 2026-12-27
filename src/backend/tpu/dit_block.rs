//! H3-Image DiT block weight loading, schedule-keyed AdaLN table cache, and pinned-host streaming.

mod adaln;
mod io;
mod stack;

#[cfg(test)]
use super::plan::BlockPlacement;
use super::{TpuBuffer, TpuDevice, TpuExecutable, pjrt::HostSemantics};
#[cfg(test)]
use crate::models::minimax_h3::MODALITIES;
use crate::models::minimax_h3::{AdalnPlan, ImageSpec};
#[cfg(test)]
use adaln::extract_tag_adaln_bytes;
pub use adaln::{compile_h3_dit_block, compute_all_adaln_tables_h3, compute_block_adaln_table};
pub(crate) use adaln::{
    compile_h3_dit_block_tiled, compute_all_adaln_tables, select_dit_attention_plan,
};
#[cfg(test)]
pub(crate) use adaln::{
    compile_h3_dit_block_tiled_with_control, compute_block_adaln_table_h3,
    project_norm_out_adaln_h3,
};
use anyhow::{Context, Result};
use half::bf16;
#[cfg(test)]
pub(crate) use io::active_h3_block_bytes_from_spec;
pub(in crate::backend::tpu) use io::join_bool_workers;
#[cfg(test)]
use io::{PARALLEL_FINITE_MIN_BYTES, check_bf16_bytes_finite};
pub(crate) use io::{
    ValidatedBf16Bytes, active_h3_block_bytes_from_ckpt, h3_block_tensor_specs,
    h3_lora_tensor_specs, load_time_embedder_h3, log_unaligned_scratch_once,
    prefetch_dit_block_mmap, prefetch_mmap_slice, read_bf16_ckpt, read_f32_ckpt,
    stage_bf16_tensor_from_mmap, stage_dit_block_from_mmap, validate_bf16_bytes_parallel,
    validate_bf16_view_parallel,
};
pub use io::{
    load_block_active_weights_from_shard, load_block_adaln_proj_from_shard,
    load_time_embedder_from_shard,
};
#[cfg(test)]
use safetensors::{Dtype, tensor::TensorView};
pub use stack::StackStepStats;
pub(crate) use stack::{
    DitBlockStack, PrefetchStep, StepRunner, plan_prefetch_schedule, run_step_schedule,
};
use std::time::Instant;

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

#[cfg(test)]
mod tests;
