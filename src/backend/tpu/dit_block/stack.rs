use super::super::{
    TpuEvent,
    plan::{BlockPlacement, TpuPlacementPlan},
};
use super::io::{load_block_active_weights, upload_block_weights};
use super::*;
use crate::format::checkpoint::MappedCheckpoint;
use anyhow::ensure;
use std::cell::Cell;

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
