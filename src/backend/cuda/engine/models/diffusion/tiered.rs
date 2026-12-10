//! Canvas GEMM, norm, activation, window, and tiered MoE helpers.
use super::super::super::*;
use super::{DISK_MARK, HOST_MARK};
use crate::backend::cuda::engine::contracts::RowDomain;
use crate::backend::cuda::engine::contracts::Scratch;
use crate::backend::cuda::engine::contracts::SeqRef;
use crate::backend::cuda::engine::contracts::TensorMut;
use crate::backend::cuda::engine::contracts::view;
use crate::backend::cuda::moe::prefill::MoePrefillContribute;
use crate::backend::cuda::ops::common::CommonOpsRef;
use crate::backend::cuda::ops::common::RmsMode;
use crate::backend::cuda::ops::common::RmsOptions;
use crate::backend::gpu::{CudaStream, DevicePtr};
use anyhow::{Context, Result, ensure};
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
use half::bf16;
use std::sync::Arc;

/// y[r, o] = x[r, :] @ w[o, :]^T over BF16 with w a [o, i] row-major slice.
pub(super) fn gemm_t<W, X, Y>(
    gemm: &CudaBlas,
    w: &W,
    x: &X,
    y: &mut Y,
    r: usize,
    o: usize,
    i: usize,
) -> Result<()>
where
    W: crate::backend::gpu::DevicePtr<bf16>,
    X: crate::backend::gpu::DevicePtr<bf16>,
    Y: crate::backend::gpu::DevicePtrMut<bf16>,
{
    let config = GemmConfig {
        transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
        transb: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
        m: o as i32,
        n: r as i32,
        k: i as i32,
        alpha: bf16::ONE,
        lda: i as i32,
        ldb: i as i32,
        beta: bf16::ZERO,
        ldc: o as i32,
    };
    unsafe { gemm.gemm(config, w, x, y)? };
    Ok(())
}

/// y[r, o] = x[r, :] @ w[r-facing, :] with w an [i, o] row-major slice
/// (the soft-embedding leg: probs @ embed).
pub(super) fn gemm_n<W, X, Y>(
    gemm: &CudaBlas,
    w: &W,
    x: &X,
    y: &mut Y,
    r: usize,
    o: usize,
    i: usize,
) -> Result<()>
where
    W: crate::backend::gpu::DevicePtr<bf16>,
    X: crate::backend::gpu::DevicePtr<bf16>,
    Y: crate::backend::gpu::DevicePtrMut<bf16>,
{
    let config = GemmConfig {
        transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
        transb: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
        m: o as i32,
        n: r as i32,
        k: i as i32,
        alpha: bf16::ONE,
        lda: o as i32,
        ldb: i as i32,
        beta: bf16::ZERO,
        ldc: o as i32,
    };
    unsafe { gemm.gemm(config, w, x, y)? };
    Ok(())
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
    gate: &crate::backend::cuda::ops::common::GateOps,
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
    pub ops: &'a crate::backend::cuda::moe::PrefillOps,
    pub stream: &'a Arc<CudaStream>,
    pub scratch: Scratch,
    pub gpu_slots: &'a CudaSlice<bf16>,
    pub tiers: &'a [u32],
    pub host_arena: &'a [Vec<bf16>],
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
                          from_slots: bool|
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
            crate::backend::cuda::engine::contracts::Tensor::<f32, 2>::new(
                weights.device_ptr(stream).0,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
                (rows * top_k) as u64 * 4,
            )?
        };
        let contrib = unsafe {
            crate::backend::cuda::engine::contracts::Tensor::<bf16, 3>::new(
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
            crate::backend::cuda::engine::contracts::Tensor::<u32, 2>::new(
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
            wait_copy: None,
            reader_event: None,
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
        run_cohort(&gu_table, &dn_table, &valid_table, &active_table, true)?;
    }
    for wave in staged.chunks(staging_slots.max(1)) {
        gu_table.iter_mut().for_each(|value| *value = 0);
        dn_table.iter_mut().for_each(|value| *value = 0);
        valid_table.iter_mut().for_each(|value| *value = 0);
        active_table.iter_mut().for_each(|value| *value = 0);
        for (slot, &expert) in wave.iter().enumerate() {
            let tier = tiers[expert];
            if tier < DISK_MARK {
                let block = host_arena
                    .get((tier ^ HOST_MARK) as usize)
                    .context("host arena index outside the tier")?;
                stream.memcpy_htod(
                    &block[..gu_stride],
                    &mut staging_gu.slice_mut(slot * gu_stride..slot * gu_stride + gu_stride),
                )?;
                stream.memcpy_htod(
                    &block[gu_stride..],
                    &mut staging_dn.slice_mut(slot * dn_stride..slot * dn_stride + dn_stride),
                )?;
            } else {
                let (gu_ptr, gu_len, dn_ptr, dn_len) = disk_sources[(tier ^ DISK_MARK) as usize];
                unsafe {
                    stream.memcpy_htod(
                        std::slice::from_raw_parts(gu_ptr as *const bf16, gu_len / 2),
                        &mut staging_gu.slice_mut(slot * gu_stride..slot * gu_stride + gu_stride),
                    )?;
                    stream.memcpy_htod(
                        std::slice::from_raw_parts(dn_ptr as *const bf16, dn_len / 2),
                        &mut staging_dn.slice_mut(slot * dn_stride..slot * dn_stride + dn_stride),
                    )?;
                }
            }
            gu_table[expert] = stg_gu + (slot * gu_stride * 2) as u64;
            dn_table[expert] = stg_dn + (slot * dn_stride * 2) as u64;
            valid_table[expert] = 1;
        }
        for (index, &id) in ids_host.iter().enumerate() {
            let id = usize::try_from(id).context("tiered route id negative")?;
            if valid_table.get(id).is_some_and(|valid| *valid == 1) {
                active_table[index] = 1;
            }
        }
        run_cohort(&gu_table, &dn_table, &valid_table, &active_table, false)?;
    }
    Ok(())
}
