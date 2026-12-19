//! Canvas GEMM, norm, activation, window, and tiered MoE helpers.
use super::super::super::*;
use super::{DISK_MARK, ExpertHost, HOST_MARK};
use crate::backend::gpu::contracts::RowDomain;
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::SeqRef;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::common::RmsMode;
use crate::backend::gpu::ops::common::RmsOptions;
use crate::backend::gpu::ops::moe::prefill::MoePrefillContribute;
use crate::backend::gpu::{CudaStream, DevicePtr};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

/// y[r, o] = x[r, :] @ w[o, :]^T over BF16 with w a [o, i] row-major slice, through the
/// shared Lt op.
pub(super) fn linear(
    blas: &Blas,
    w: &CudaSlice<bf16>,
    x: &CudaSlice<bf16>,
    y: &mut CudaSlice<bf16>,
    r: usize,
    o: usize,
    i: usize,
) -> Result<()> {
    let s = blas.stream();
    blas.linear_bf16_b_ld(
        view(w, s, 0, [o as u32, i as u32], [i as u64, 1])?,
        view(x, s, 0, [r as u32, i as u32], [i as u64, 1])?,
        &mut TensorMut(view(y, s, 0, [r as u32, o as u32], [o as u64, 1])?),
        i,
    )
}

/// y[r, o] = x[r, :] @ w[:, o] over BF16 with w an [i, o] row-major slice read in its stored
/// order (the soft-embedding leg: probs @ embed), through the shared Lt op.
pub(super) fn linear_stored_weight(
    blas: &Blas,
    w: &CudaSlice<bf16>,
    x: &CudaSlice<bf16>,
    y: &mut CudaSlice<bf16>,
    r: usize,
    o: usize,
    i: usize,
) -> Result<()> {
    let s = blas.stream();
    blas.linear_bf16_stored_weight(
        view(w, s, 0, [i as u32, o as u32], [o as u64, 1])?,
        view(x, s, 0, [r as u32, i as u32], [i as u64, 1])?,
        &mut TensorMut(view(y, s, 0, [r as u32, o as u32], [o as u64, 1])?),
    )
}

/// Shared context of the canvas norm calls: the op set, the row-metadata
/// device pointer and the model epsilon.
pub(super) struct NormCtx<'a> {
    pub(super) common: &'a CommonOpsRef,
    pub(super) meta: u64,
    pub(super) eps: f32,
}

pub(super) fn rms(
    s: &Arc<CudaStream>,
    ctx: &NormCtx<'_>,
    input: &CudaSlice<bf16>,
    weight: &CudaSlice<bf16>,
    out: &mut CudaSlice<bf16>,
    rows: usize,
    hidden: usize,
) -> Result<()> {
    let domain = RowDomain {
        meta: SeqRef { ptr: ctx.meta },
        row_base: 0,
        row_capacity: rows as u32,
    };
    ctx.common.norm.rms_with(
        s,
        domain,
        view(
            input,
            s,
            0,
            [rows as u32, 1, hidden as u32],
            [hidden as u64, hidden as u64, 1],
        )?,
        view(weight, s, 0, [hidden as u32], [1])?,
        &mut TensorMut(view(
            out,
            s,
            0,
            [rows as u32, 1, hidden as u32],
            [hidden as u64, hidden as u64, 1],
        )?),
        RmsOptions {
            mode: RmsMode::Unrounded,
            eps: ctx.eps,
        },
    )
}

pub(super) fn gelu_split(
    s: &Arc<CudaStream>,
    gate: &crate::backend::gpu::ops::common::GateOps,
    gu: &CudaSlice<bf16>,
    act: &mut CudaSlice<bf16>,
    rows: usize,
    inter: usize,
) -> Result<()> {
    gate.gelu_tanh_mul(
        s,
        view(
            gu,
            s,
            0,
            [rows as u32, 1, inter as u32],
            [(2 * inter) as u64, inter as u64, 1],
        )?,
        view(
            gu,
            s,
            inter,
            [rows as u32, 1, inter as u32],
            [(2 * inter) as u64, inter as u64, 1],
        )?,
        &mut TensorMut(view(
            act,
            s,
            0,
            [rows as u32, 1, inter as u32],
            [inter as u64, inter as u64, 1],
        )?),
    )
}

/// Bidirectional canvas read extent over the sliding ring: the window
/// [prefix-1023, prefix+canvas) occupies every ring slot exactly once once
/// prefix >= ring - canvas; earlier canvases see fewer keys.
pub(crate) fn canvas_window(prefix: usize, canvas: usize, ring: usize) -> (usize, usize) {
    let keys = (prefix + canvas).min(ring);
    (keys, keys - canvas)
}

/// Staged windowed-causal pass: the history extent (the visible prefix — the
/// canvas denoise writes already clobber the ring's oldest slots), the
/// copy-back length and its source/destination slots.
pub(crate) fn commit_window(
    prefix: usize,
    rows: usize,
    ring: usize,
    canvas: usize,
) -> (usize, usize, usize, usize) {
    let history = prefix.min(ring - canvas);
    let end = history + rows;
    let keep = end.min(ring);
    (history, keep, end - keep, prefix + rows - keep)
}

/// One layer's routed execution over the three tiers: resident experts
/// contribute once over the GPU slot table; host and disk experts stream
/// through the staging slots in fixed waves. Done bits accumulate across
/// cohorts; the caller joins once.
pub(crate) struct TieredCall<'a> {
    pub ops: &'a crate::backend::gpu::ops::moe::PrefillOps,
    pub stream: &'a Arc<CudaStream>,
    pub scratch: Scratch,
    pub gpu_slots: &'a CudaSlice<bf16>,
    pub tiers: &'a [u32],
    pub host_arena: &'a ExpertHost,
    pub disk_sources: &'a [(*const u8, usize, *const u8, usize)],
    pub staging_gu: &'a mut CudaSlice<bf16>,
    pub staging_dn: &'a mut CudaSlice<bf16>,
    /// Planned staging slot count; waves are sized by it, not by a constant.
    pub staging_slots: usize,
    pub wave_slots_gu: &'a mut CudaSlice<u64>,
    pub wave_slots_dn: &'a mut CudaSlice<u64>,
    pub wave_valid: &'a mut CudaSlice<u32>,
    pub wave_active: &'a mut CudaSlice<u32>,
    pub x_experts: &'a CudaSlice<bf16>,
    pub ids: &'a CudaSlice<i32>,
    pub ids_host: &'a [i32],
    pub weights: &'a CudaSlice<f32>,
    pub generation: &'a CudaSlice<u64>,
    pub slot_generation: &'a mut CudaSlice<u64>,
    pub shared_gate: &'a CudaSlice<bf16>,
    pub shared_down: &'a CudaSlice<bf16>,
    pub contributions: &'a mut CudaSlice<bf16>,
    pub done: &'a mut CudaSlice<u32>,
    pub rows: usize,
    pub experts: usize,
    pub top_k: usize,
    pub hidden: usize,
    pub expert_inter: usize,
}

pub(crate) fn layer_needs_route_ids(tiers: &[u32]) -> bool {
    tiers.iter().any(|tier| *tier >= HOST_MARK)
}

#[cfg(feature = "cuda")]
impl ExpertHost {
    pub(super) fn begin_denoise_step(
        &mut self,
        steps: u32,
        remaining: u32,
        tiers: &mut [u32],
        slots: &mut CudaSlice<bf16>,
        staging: &mut CudaSlice<bf16>,
        (experts, stride): (usize, usize),
    ) -> Result<()> {
        let Self::Pinned {
            arena,
            prefetch: Some(copy),
            ..
        } = self
        else {
            return Ok(());
        };
        let pass = steps - remaining + 1;
        copy.pass_mask = 0;
        if steps != 48 {
            return Ok(());
        }
        if copy.history.is_empty() {
            if matches!(pass, 4 | 12 | 24) {
                self.reset_placement()?;
            }
            return Ok(());
        }
        if matches!(pass, 4 | 16) {
            copy.history.fill((0, 0));
        }
        if matches!(pass, 4..=11 | 16..=23) {
            copy.pass_mask = 1 << pass;
            if pass == 4 {
                *copy
                    .next_layer
                    .as_mut()
                    .context("expert placement poisoned, reload required")? = 0;
            }
        }
        if !matches!(pass, 12 | 24) {
            return Ok(());
        }
        ensure!(
            stride != 0
                && tiers.iter().all(|&tier| if tier < HOST_MARK {
                    (tier as usize) < slots.len() / stride
                } else {
                    tier < DISK_MARK && ((tier ^ HOST_MARK) as usize) < arena.len() / stride
                }),
            "pooled expert slot outside allocation"
        );
        let layers = tiers.len() / experts;
        ensure!(
            copy.next_layer == Some(layers)
                && copy.history.len() == tiers.len()
                && tiers.len().is_multiple_of(experts)
                && copy.minimum < experts,
            "incomplete expert placement before pooled refresh"
        );
        let rank = |id: usize| {
            let (passes, hits) = copy.history[id];
            (
                std::cmp::Reverse((passes.count_ones(), hits)),
                tiers[id] >= HOST_MARK,
                id,
            )
        };
        // Each layer retains the planned minimum cohort and at least one host slot.
        let mut order: Vec<_> = (0..tiers.len()).collect();
        let mut priority = vec![1u8; tiers.len()];
        for layer in order.chunks_exact_mut(experts) {
            layer.sort_unstable_by_key(|&id| rank(id));
            for &id in &layer[..copy.minimum] {
                priority[id] = 0;
            }
            priority[layer[experts - 1]] = 2;
        }
        order.sort_unstable_by_key(|&id| (priority[id], rank(id)));
        self.exchange(tiers, &order, slots, staging, stride, layers)
    }

    pub(super) fn reset_placement(&mut self) -> Result<()> {
        if let Self::Pinned {
            prefetch: Some(copy),
            ..
        } = self
        {
            copy.pass_mask = 0;
            *copy
                .next_layer
                .as_mut()
                .context("expert placement poisoned, reload required")? = 0;
        }
        Ok(())
    }

    pub(super) fn place_first(
        &mut self,
        layer: usize,
        tiers: &mut [u32],
        ids: &[i32],
        slots: &mut CudaSlice<bf16>,
        staging: &mut CudaSlice<bf16>,
        stride: usize,
    ) -> Result<()> {
        let Self::Pinned {
            prefetch: Some(copy),
            ..
        } = self
        else {
            return Ok(());
        };
        let next = copy
            .next_layer
            .context("expert placement poisoned, reload required")?;
        if copy.pass_mask != 0 {
            let history = copy
                .history
                .chunks_exact_mut(tiers.len())
                .nth(layer)
                .context("expert history layer out of range")?;
            for &id in ids {
                let (passes, hits) = history
                    .get_mut(usize::try_from(id)?)
                    .context("expert ID outside layer")?;
                *passes |= copy.pass_mask;
                *hits += 1;
            }
        }
        if layer < next {
            return Ok(());
        }
        ensure!(layer == next, "expert placement skipped layer {next}");
        let mut counts = vec![0usize; tiers.len()];
        for &id in ids {
            *counts
                .get_mut(usize::try_from(id)?)
                .context("expert ID outside layer")? += 1;
        }
        let mut order: Vec<_> = (0..tiers.len()).collect();
        order.sort_unstable_by_key(|&id| {
            (std::cmp::Reverse(counts[id]), tiers[id] >= HOST_MARK, id)
        });
        self.exchange(tiers, &order, slots, staging, stride, next + 1)
    }

    fn exchange(
        &mut self,
        tiers: &mut [u32],
        order: &[usize],
        slots: &mut CudaSlice<bf16>,
        staging: &mut CudaSlice<bf16>,
        stride: usize,
        next: usize,
    ) -> Result<()> {
        let Self::Pinned {
            arena,
            compute,
            prefetch: Some(copy),
        } = self
        else {
            anyhow::bail!("expert placement requires pinned prefetch")
        };
        let resident = tiers.iter().filter(|&&tier| tier < HOST_MARK).count();
        let (hot, cold) = order.split_at(resident);
        let moves: Vec<_> = hot
            .iter()
            .copied()
            .filter(|&id| tiers[id] >= HOST_MARK)
            .zip(cold.iter().copied().filter(|&id| tiers[id] < HOST_MARK))
            .collect();
        if moves.is_empty() {
            copy.next_layer = Some(next);
            return Ok(());
        }
        let mut unique = tiers.to_vec();
        unique.sort_unstable();
        ensure!(
            unique.windows(2).all(|pair| pair[0] != pair[1]),
            "duplicate expert slot"
        );
        ensure!(
            stride != 0 && staging.len() >= stride,
            "expert exchange staging too small"
        );
        let upload = copy.upload.synchronize();
        let reader = compute.synchronize();
        upload.context("drain expert upload before placement")?;
        reader.context("drain expert compute before placement")?;
        let host = arena.as_mut_slice()?;
        copy.next_layer = None;
        let result = (|| -> Result<()> {
            for group in moves.chunks(staging.len() / stride) {
                for (j, &(incoming, outgoing)) in group.iter().enumerate() {
                    let cpu = (tiers[incoming] ^ HOST_MARK) as usize;
                    let gpu = tiers[outgoing] as usize;
                    ensure!(
                        cpu < host.len() / stride && gpu < slots.len() / stride,
                        "expert exchange outside allocation"
                    );
                    let range = gpu * stride..(gpu + 1) * stride;
                    compute.memcpy_dtod(
                        &slots.slice(range.clone()),
                        &mut staging.slice_mut(j * stride..(j + 1) * stride),
                    )?;
                    compute.memcpy_htod(
                        &host[cpu * stride..(cpu + 1) * stride],
                        &mut slots.slice_mut(range),
                    )?;
                }
                compute.synchronize()?;
                for (j, &(incoming, _)) in group.iter().enumerate() {
                    let cpu = (tiers[incoming] ^ HOST_MARK) as usize;
                    compute.memcpy_dtoh(
                        &staging.slice(j * stride..(j + 1) * stride),
                        &mut host[cpu * stride..(cpu + 1) * stride],
                    )?;
                }
                compute.synchronize()?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            let upload = copy.upload.synchronize();
            let reader = compute.synchronize();
            upload.context("drain failed placement upload")?;
            reader.context("drain failed placement compute")?;
            return Err(error);
        }
        for (incoming, outgoing) in moves {
            tiers.swap(incoming, outgoing);
        }
        copy.next_layer = Some(next);
        Ok(())
    }
}

pub(super) fn staged_expert_ids(tiers: &[u32], ids_host: &[i32]) -> Result<Vec<usize>> {
    let mut routed = vec![false; tiers.len()];
    for &id in ids_host {
        let id = usize::try_from(id).context("tiered route id negative")?;
        if id < routed.len() {
            routed[id] = true;
        }
    }
    let mut staged = Vec::new();
    for (expert, tier) in tiers.iter().enumerate() {
        if *tier >= HOST_MARK && routed[expert] {
            staged.push(expert);
        }
    }
    Ok(staged)
}

pub(crate) fn contribute_tiered(call: TieredCall<'_>) -> Result<()> {
    #[cfg(feature = "cuda")]
    if let ExpertHost::Pinned {
        compute, prefetch, ..
    } = call.host_arena
    {
        ensure!(
            Arc::ptr_eq(compute, call.stream),
            "pinned expert stream mismatch"
        );
        if let Some(copy) = prefetch {
            let result = contribute_waves(call, Some(copy));
            if result.is_err() {
                let upload = copy.upload.synchronize();
                let reader = compute.synchronize();
                upload.context("drain failed expert upload")?;
                reader.context("drain failed expert compute")?;
            }
            return result;
        }
    }
    contribute_waves(call, None)
}

fn contribute_waves(call: TieredCall<'_>, prefetch: Option<&super::ExpertPrefetch>) -> Result<()> {
    let TieredCall {
        ops,
        stream,
        scratch,
        gpu_slots,
        tiers,
        host_arena,
        disk_sources,
        staging_gu,
        staging_dn,
        staging_slots,
        wave_slots_gu,
        wave_slots_dn,
        wave_valid,
        wave_active,
        x_experts,
        ids,
        ids_host,
        weights,
        generation,
        slot_generation,
        shared_gate,
        shared_down,
        contributions,
        done,
        rows,
        experts,
        top_k,
        hidden,
        expert_inter,
    } = call;
    ensure!(
        tiers.len() == experts,
        "tiered extents mismatch rows={rows} experts={experts}"
    );
    if layer_needs_route_ids(tiers) {
        ensure!(
            ids_host.len() == rows * top_k,
            "tiered extents mismatch rows={rows} experts={experts}"
        );
    }
    let gu_stride = 2 * expert_inter * hidden;
    let dn_stride = hidden * expert_inter;
    let slot_elems = gu_stride + dn_stride;
    ensure!(
        gpu_slots.len() % slot_elems == 0,
        "gpu slot extent mismatch"
    );
    let (gpu_base, _) = gpu_slots.device_ptr(stream);
    let (stg_gu, _) = staging_gu.device_ptr(stream);
    let (stg_dn, _) = staging_dn.device_ptr(stream);
    let mut resident: Vec<usize> = Vec::new();
    for (expert, tier) in tiers.iter().enumerate() {
        if *tier < HOST_MARK {
            resident.push(expert);
        }
    }
    let staged = if layer_needs_route_ids(tiers) {
        staged_expert_ids(tiers, ids_host)?
    } else {
        Vec::new()
    };
    let mut run_cohort = |gu_table: &[u64],
                          dn_table: &[u64],
                          valid_table: &[u32],
                          active_table: &[u32],
                          from_slots: bool,
                          events: Option<&super::WaveEvents>|
     -> Result<()> {
        if from_slots {
            if valid_table.iter().all(|value| *value == 0) {
                return Ok(());
            }
        } else if active_table.iter().all(|value| *value == 0) {
            return Ok(());
        }
        stream.memcpy_htod(gu_table, wave_slots_gu)?;
        stream.memcpy_htod(dn_table, wave_slots_dn)?;
        stream.memcpy_htod(valid_table, wave_valid)?;
        if from_slots {
            // mask_from_slots requires generation 1 on every valid expert.
            let generation_host: Vec<u64> = valid_table
                .iter()
                .map(|valid| u64::from(*valid == 1))
                .collect();
            stream.memcpy_htod(&generation_host, slot_generation)?;
        } else {
            stream.memcpy_htod(active_table, wave_active)?;
            let assignment = stream.clone_dtoh(&generation.slice(..rows * top_k))?;
            ensure!(
                assignment.len() == rows * top_k,
                "staged assignment generation length {} != {}",
                assignment.len(),
                rows * top_k
            );
            let mut generation_host = vec![0u64; experts];
            let mut seen = vec![false; experts];
            for (index, active) in active_table.iter().enumerate() {
                if *active != 1 {
                    continue;
                }
                let id = usize::try_from(ids_host[index]).context("tiered route id negative")?;
                ensure!(id < experts, "tiered route id {id} outside {experts}");
                if seen[id] {
                    ensure!(
                        generation_host[id] == assignment[index],
                        "staged expert {id} assignment generations disagree"
                    );
                } else {
                    seen[id] = true;
                    generation_host[id] = assignment[index];
                }
            }
            stream.memcpy_htod(&generation_host, slot_generation)?;
        }
        let weights_view = unsafe {
            crate::backend::gpu::contracts::Tensor::<f32, 2>::new(
                weights.device_ptr(stream).0,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
                (rows * top_k) as u64 * 4,
            )?
        };
        let contrib = unsafe {
            crate::backend::gpu::contracts::Tensor::<bf16, 3>::new(
                contributions.device_ptr(stream).0,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
                (rows * top_k * hidden) as u64 * 2,
            )?
        };
        let id_view = view(
            ids,
            stream,
            0,
            [rows as u32, top_k as u32],
            [top_k as u64, 1],
        )?;
        let active_view = unsafe {
            crate::backend::gpu::contracts::Tensor::<u32, 2>::new(
                wave_active.device_ptr(stream).0,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
                (rows * top_k) as u64 * 4,
            )?
        };
        let shared = view(
            shared_gate,
            stream,
            0,
            [expert_inter as u32, hidden as u32],
            [hidden as u64, 1],
        )?;
        let input = MoePrefillContribute {
            mask_from_slots: from_slots,
            expert_inter: expert_inter as u32,
            wave: None,
            wait_copy: events.map(|bank| &bank.ready),
            reader_event: events.map(|bank| &bank.consumed),
            cpu_arithmetic: &vec![false; experts],
            fp8_slot: None,
            x: view(
                x_experts,
                stream,
                0,
                [rows as u32, hidden as u32],
                [hidden as u64, 1],
            )?,
            ids: id_view,
            weights: weights_view,
            active: active_view,
            assignment_gen: if from_slots {
                None
            } else {
                Some(view(
                    generation,
                    stream,
                    0,
                    [rows as u32, top_k as u32],
                    [top_k as u64, 1],
                )?)
            },
            slots_gate_up: view(wave_slots_gu, stream, 0, [experts as u32], [1])?,
            slots_down: view(wave_slots_dn, stream, 0, [experts as u32], [1])?,
            slot_valid: view(wave_valid, stream, 0, [experts as u32], [1])?,
            slot_generation: view(slot_generation, stream, 0, [experts as u32], [1])?,
            slots_gate_up_host: gu_table,
            slots_down_host: dn_table,
            shared_gate: shared,
            shared_up: shared,
            shared_down: view(
                shared_down,
                stream,
                0,
                [hidden as u32, expert_inter as u32],
                [expert_inter as u64, 1],
            )?,
            shared_expert_gate: None,
            contributions: contrib,
            done: TensorMut(view(
                done,
                stream,
                0,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?),
        };
        ops.prefill_contribute(stream, input, &scratch)
    };
    let mut gu_table = vec![0u64; experts];
    let mut dn_table = vec![0u64; experts];
    let mut valid_table = vec![0u32; experts];
    let mut active_table = vec![0u32; rows * top_k];
    if !resident.is_empty() {
        for &expert in &resident {
            let slot = tiers[expert] as usize;
            gu_table[expert] = gpu_base + (slot * slot_elems * 2) as u64;
            dn_table[expert] = gpu_base + (slot * slot_elems * 2 + gu_stride * 2) as u64;
            valid_table[expert] = 1;
        }
        run_cohort(
            &gu_table,
            &dn_table,
            &valid_table,
            &active_table,
            true,
            None,
        )?;
    }
    let width = if prefetch.is_some() {
        ensure!(
            staging_slots >= 2 && staging_slots.is_multiple_of(2),
            "uneven expert staging banks"
        );
        staging_slots / 2
    } else {
        staging_slots.max(1)
    };
    for (number, wave) in staged.chunks(width).enumerate() {
        let (copy_stream, base, events) = if let Some(copy) = prefetch {
            let index = number % copy.banks.len();
            let bank = &copy.banks[index];
            copy.upload.wait(&bank.consumed)?;
            (&copy.upload, index * width, Some(bank))
        } else {
            (stream, 0, None)
        };
        gu_table.iter_mut().for_each(|value| *value = 0);
        dn_table.iter_mut().for_each(|value| *value = 0);
        valid_table.iter_mut().for_each(|value| *value = 0);
        active_table.iter_mut().for_each(|value| *value = 0);
        for (slot, &expert) in wave.iter().enumerate() {
            let slot = base + slot;
            let tier = tiers[expert];
            gu_table[expert] = stg_gu + (slot * gu_stride * 2) as u64;
            dn_table[expert] = stg_dn + (slot * dn_stride * 2) as u64;
            valid_table[expert] = 1;
            let mut gu = staging_gu.slice_mut(slot * gu_stride..(slot + 1) * gu_stride);
            let mut dn = staging_dn.slice_mut(slot * dn_stride..(slot + 1) * dn_stride);
            if tier < DISK_MARK {
                let index = (tier ^ HOST_MARK) as usize;
                let block = match host_arena {
                    ExpertHost::Pageable(blocks) => blocks.get(index).map(Vec::as_slice),
                    #[cfg(feature = "cuda")]
                    ExpertHost::Pinned { arena, .. } => {
                        arena.as_slice()?.chunks_exact(slot_elems).nth(index)
                    }
                }
                .context("host arena index outside the tier")?;
                copy_stream.memcpy_htod(&block[..gu_stride], &mut gu)?;
                copy_stream.memcpy_htod(&block[gu_stride..], &mut dn)?;
            } else {
                let (gu_ptr, gu_len, dn_ptr, dn_len) = disk_sources[(tier ^ DISK_MARK) as usize];
                unsafe {
                    stream.memcpy_htod(
                        std::slice::from_raw_parts(gu_ptr as *const bf16, gu_len / 2),
                        &mut gu,
                    )?;
                    stream.memcpy_htod(
                        std::slice::from_raw_parts(dn_ptr as *const bf16, dn_len / 2),
                        &mut dn,
                    )?;
                }
            }
        }
        if let Some(bank) = events {
            bank.ready.record(copy_stream)?;
        }
        for (index, &id) in ids_host.iter().enumerate() {
            let id = usize::try_from(id).context("tiered route id negative")?;
            if valid_table.get(id).is_some_and(|valid| *valid == 1) {
                active_table[index] = 1;
            }
        }
        run_cohort(
            &gu_table,
            &dn_table,
            &valid_table,
            &active_table,
            false,
            events,
        )?;
    }
    Ok(())
}
