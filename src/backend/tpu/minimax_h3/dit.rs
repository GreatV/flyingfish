use crate::backend::tpu::TpuBuffer;
use crate::backend::tpu::TpuDevice;
use crate::backend::tpu::TpuExecutable;
use crate::backend::tpu::dit_block::DitBlockStack;
use crate::backend::tpu::dit_block::StackStepStats;
use crate::backend::tpu::dit_block::TpuAdalnCache;
use crate::backend::tpu::dit_block::compile_h3_dit_block_tiled;
#[cfg(test)]
use crate::backend::tpu::dit_block::compile_h3_dit_block_tiled_with_control;
use crate::backend::tpu::dit_block::compute_all_adaln_tables;
use crate::backend::tpu::dit_block::log_unaligned_scratch_once;
use crate::backend::tpu::dit_block::prefetch_dit_block_mmap;
use crate::backend::tpu::dit_block::prefetch_mmap_slice;
use crate::backend::tpu::dit_block::read_bf16_ckpt;
use crate::backend::tpu::dit_block::read_f32_ckpt;
use crate::backend::tpu::dit_block::select_dit_attention_plan;
use crate::backend::tpu::dit_block::stage_bf16_tensor_from_mmap;
use crate::backend::tpu::dit_block::stage_dit_block_from_mmap;
use crate::backend::tpu::hlo::DitNormOutSpec;
use crate::backend::tpu::hlo::DitRefinerBlockHloSpec;
use crate::backend::tpu::hlo::emit_bf16_rms_norm;
use crate::backend::tpu::hlo::emit_h3_dit_context_embedder;
use crate::backend::tpu::hlo::emit_h3_dit_norm_out;
use crate::backend::tpu::hlo::emit_h3_dit_pdd_proj_out;
use crate::backend::tpu::hlo::emit_h3_dit_proj_in_pack;
use crate::backend::tpu::hlo::emit_h3_dit_refiner_block;
use crate::backend::tpu::pjrt::HostSemantics;
use crate::backend::tpu::pjrt::MemoryKindInfo;
use crate::backend::tpu::plan::ModelFootprint;
use crate::backend::tpu::plan::TpuPlacementPlan;
use crate::backend::tpu::plan::TpuTopology;
use crate::format::checkpoint::MappedCheckpoint;
use crate::models::minimax_h3::AdalnPlan;
use crate::models::minimax_h3::ImageLayout;
use crate::models::minimax_h3::ImageSchedule;
use crate::models::minimax_h3::ImageSpec;
use crate::models::minimax_h3::image_row_plan;
use crate::models::minimax_h3::rotary_rows;
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde::Serialize;
use std::{cell::Cell, path::Path, time::Instant};

pub(super) const DIT_ACTIVE_BLOCK_BYTES_HEADROOM: u64 = 64 * 1024 * 1024;
const REFINER_DIRECT_ATTN_MAX_ROWS: usize = 128;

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
            crate::format::tensors::bf16_finite(adaln_cache.norm_out())
                && adaln_cache
                    .layers()
                    .iter()
                    .all(|table| crate::format::tensors::bf16_finite(table)),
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
            crate::format::tensors::bf16_finite(&rotary_data),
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
                && crate::format::tensors::bf16_finite(text),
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

pub(super) fn refiner_head_chunk(text_rows: usize, heads: usize) -> usize {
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

pub(super) fn derive_image_dit_plan(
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

pub(super) fn active_dit_block_bytes(spec: &ImageSpec) -> u64 {
    let d = spec.hidden as u64;
    let w = (spec.heads * spec.head_dim) as u64;
    let hd = spec.head_dim as u64;
    let f = spec.ffn as u64;
    (d + 3 * w * d + 2 * hd + d * w + d + 2 * f * d + d * f) * 2
}
