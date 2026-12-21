use super::super::{
    TpuEvent,
    dit_block::{
        StepRunner, ValidatedBf16Bytes, h3_block_tensor_specs, h3_lora_tensor_specs,
        plan_prefetch_schedule, prefetch_mmap_slice, run_step_schedule,
        validate_bf16_view_parallel,
    },
    pjrt::MemoryKindInfo,
};
use super::*;
use std::cell::Cell;

pub(super) fn open_lora_checkpoint(
    lora_path: &Path,
    spec: &H3Spec,
) -> Result<(MappedCheckpoint, usize, f32)> {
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

pub(super) fn stage_video_block_tensors(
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
pub(super) fn stage_video_lora_tensors(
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

pub(super) fn prefetch_video_block_mmap(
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

pub(super) fn build_video_schedule_plan(
    layout: &PackedLayout,
    evaluations: usize,
    shifts: (f64, f64),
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
        .map(|k| RowTimesteps::build(layout, video_grid.timesteps[k], audio_grid.timesteps[k]))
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
pub(super) struct TpuVideoBlockStack {
    spec: H3Spec,
    lora_rank: usize,
    pub(super) plan: TpuPlacementPlan,
    schedule: Vec<super::super::dit_block::PrefetchStep>,
    blocks: Vec<PlacedVideoBlock>,
    adaln_hbm: Vec<TpuBuffer>,
    logged_runtime_unaligned: Cell<bool>,
}

impl TpuVideoBlockStack {
    pub(super) fn load(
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

    pub(super) fn run_step(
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
