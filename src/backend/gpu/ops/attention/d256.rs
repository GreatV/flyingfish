//! HD256 full attention with bound 24/4 or 16/2 heads; the output gate is the caller's.
//!
//! `run` order: split Q/gate -> common Q/K norm -> partial RoPE and KV scatter -> segmented attention.
//! The segment count `ceil(max_rows / segment_rows)` is fixed by the plan, independent of device `valid_rows`.

use crate::backend::gpu::contracts::RowDomain;
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::SeqRef;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::spans_disjoint;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::common::RmsMode;
use crate::backend::gpu::ops::common::RmsOptions;
use crate::backend::gpu::ops::common::{
    Fp16Fault, begin_fp16_batch, fp16_fault, fp16_fault_enabled, run_fp16_fault,
};
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use crate::plan::op_contract::AttentionLimits;
use crate::plan::op_contract::AttentionWorkspace;
use crate::plan::op_contract::FullAttentionSpec;
use crate::plan::op_contract::WorkspaceReq;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::mem::size_of;
use std::sync::Arc;

pub(crate) const D: u32 = 256;

/// Narrow KT of the phase-1 kernel; `key_chunk` must be a positive multiple.
const KT: u32 = 32;
/// Maximum query rows in one phase-1/phase-2 segment (the 64-row pair tile).
const SEG_MAX: u32 = 64;
const PHASE2_THREADS: u32 = D;
const PREP_THREADS: u32 = 256;
fn phase1_shape(ctx: &CudaContext) -> Result<(u32, u32)> {
    #[cfg(feature = "cuda")]
    {
        let warps = if cubin::capability(ctx)? < 80 { 2 } else { 4 };
        let tile = warps * 16;
        Ok((warps * 32, (tile + 2 * KT) * (D + 8) * 2 + SEG_MAX * 8))
    }
    #[cfg(feature = "rocm")]
    {
        let _ = ctx;
        Ok((128, 62720))
    }
}
pub(in crate::backend::gpu) const MASK_LEN: u32 = 64;

fn rotary_query_extent(spec: &FullAttentionSpec, rows: u32) -> Result<u32> {
    let queries = spec
        .hq
        .checked_mul(spec.rotary_dim)
        .context("Q rotary extent overflow")?
        / 2;
    rows.checked_mul(queries).context("Q rotary grid overflow")
}

/// RoPE coordinate source: `Linear` = physical `prefix + row`; `Axes` = per-row (T, H, W) from a
/// `[max_rows, 3]` i32 table. KV slot and causal key count stay physical; T = H = W matches `Linear` bitwise.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PositionBindings {
    Linear,
    Axes(Tensor<i32, 2>),
}

/// Attention views; each carries an explicit stride and span validated against the registered layout.
#[derive(Debug)]
pub(crate) struct AttentionBindings {
    pub compact: Option<crate::backend::gpu::engine::mixer_state::CacheView>,
    /// Q projection `[max_rows,hq,256]`, or Q/gate `[max_rows,hq,512]` with gate present.
    pub q_gate: Tensor<bf16, 3>,
    /// Projection K and V, `[max_rows, hkv, 256]`, read-only.
    pub k: Tensor<bf16, 3>,
    pub v: Tensor<bf16, 3>,
    /// Independent Q and gate `[max_rows, hq, 256]`.
    pub q: TensorMut<bf16, 3>,
    pub gate: Option<TensorMut<bf16, 3>>,
    pub norm_mode: RmsMode,
    /// Head-major caches `[hkv, capacity, 256]`, two separate buffers.
    pub k_cache: TensorMut<bf16, 3>,
    pub v_cache: TensorMut<bf16, 3>,
    /// Ungated attention output `[max_rows, hq, 256]`.
    pub core_out: TensorMut<bf16, 3>,
    /// Zero-centred Q/K norm weights, `[256]`.
    pub q_norm: Tensor<bf16, 1>,
    pub k_norm: Tensor<bf16, 1>,
    /// Caller-prebuilt key visibility bits for each query, `u64[64]`.
    pub causal_mask: Tensor<u64, 1>,
    /// Coordinate source for the RoPE stage.
    pub positions: PositionBindings,
}

struct Kernels {
    ctx: Arc<CudaContext>,
    fp16_fault: Fp16Fault,
    write_ring: Option<CudaFunction>,
    qg_split: CudaFunction,
    rope_q: CudaFunction,
    rope_k_scatter: CudaFunction,
    v_scatter: CudaFunction,
    phase1: CudaFunction,
    phase2: CudaFunction,
    #[cfg(feature = "cuda")]
    prep_q_axes: CudaFunction,
    #[cfg(feature = "cuda")]
    prep_kv_axes: CudaFunction,
    #[cfg(feature = "cuda")]
    phase2_gate: CudaFunction,
}

pub(crate) struct FullAttentionPlan {
    spec: FullAttentionSpec,
    kernels: Arc<Kernels>,
    bindings: AttentionBindings,
    common: CommonOpsRef,
    limits: AttentionLimits,
    ws: AttentionWorkspace,
    segment_rows: u32,
    max_parts: u32,
    segments: u32,
    split_cfg: LaunchConfig,
    rope_q_cfg: LaunchConfig,
    scatter_cfg: LaunchConfig,
    phase1_cfg: LaunchConfig,
    phase2_cfg: LaunchConfig,
    fused_decode: bool,
}

fn single_row_workspace(
    spec: &FullAttentionSpec,
    limits: AttentionLimits,
    ws: AttentionWorkspace,
) -> Result<AttentionWorkspace> {
    let single = AttentionWorkspace::new(spec, 1, limits.capacity, limits.key_chunk)?;
    let k_norm_bytes = ws
        .bytes
        .checked_sub(ws.k_norm)
        .context("attention workspace k_norm extent underflow")?;
    Ok(AttentionWorkspace {
        bytes: single
            .k_norm
            .checked_add(k_norm_bytes)
            .context("single-row attention workspace overflow")?,
        ..single
    })
}

impl FullAttentionPlan {
    pub(crate) fn with_single_row_segments(mut self) -> Result<Self> {
        ensure!(
            self.limits.causal == 1,
            "single-row query segments require causal attention"
        );
        self.ws = single_row_workspace(&self.spec, self.limits, self.ws)?;
        self.segment_rows = 1;
        self.segments = self.limits.max_rows;
        self.phase1_cfg.grid_dim.2 =
            (self.spec.hq / self.spec.hkv).div_ceil(self.phase1_cfg.block_dim.0 / 2);
        self.phase2_cfg.grid_dim.0 = self.spec.hq;
        Ok(self)
    }

    /// Setup-only prefix view with the original coordinate mode and addresses.
    pub(crate) fn for_rows(&self, rows: u32) -> Result<Self> {
        ensure!(
            rows > 0 && rows <= self.limits.max_rows,
            "attention rows outside binding"
        );
        let b = &self.bindings;
        let positions = match b.positions {
            PositionBindings::Linear => PositionBindings::Linear,
            PositionBindings::Axes(axes) => PositionBindings::Axes(axes.prefix_rows(rows)?),
        };
        let bindings = AttentionBindings {
            compact: b.compact,
            q_gate: b.q_gate.prefix_rows(rows)?,
            k: b.k.prefix_rows(rows)?,
            v: b.v.prefix_rows(rows)?,
            q: TensorMut(b.q.read().prefix_rows(rows)?),
            gate: b
                .gate
                .as_ref()
                .map(|v| v.read().prefix_rows(rows).map(TensorMut))
                .transpose()?,
            norm_mode: b.norm_mode,
            k_cache: TensorMut(b.k_cache.read()),
            v_cache: TensorMut(b.v_cache.read()),
            core_out: TensorMut(b.core_out.read().prefix_rows(rows)?),
            q_norm: b.q_norm,
            k_norm: b.k_norm,
            causal_mask: b.causal_mask,
            positions,
        };
        let limits = AttentionLimits {
            max_rows: rows,
            ..self.limits
        };
        check_limits(&self.spec, limits)?;
        check_bindings(&bindings, limits, &self.spec)?;
        let ws = AttentionWorkspace::new(&self.spec, rows, limits.capacity, limits.key_chunk)?;
        let segment_rows = u32::try_from(ws.segment_rows)?;
        let mut split_cfg = self.split_cfg;
        split_cfg.grid_dim.0 = rows
            .checked_mul(self.spec.hq * D)
            .context("split grid overflow")?
            .div_ceil(PREP_THREADS);
        let mut scatter_cfg = self.scatter_cfg;
        scatter_cfg.grid_dim.0 = rows
            .checked_mul(self.spec.hkv * D)
            .context("scatter grid overflow")?
            .div_ceil(PREP_THREADS);
        let mut rope_q_cfg = self.rope_q_cfg;
        rope_q_cfg.grid_dim.0 = rotary_query_extent(&self.spec, rows)?.div_ceil(PREP_THREADS);
        let mut phase1_cfg = self.phase1_cfg;
        phase1_cfg.grid_dim.2 =
            ((self.spec.hq / self.spec.hkv) * segment_rows).div_ceil(phase1_cfg.block_dim.0 / 2);
        let mut phase2_cfg = self.phase2_cfg;
        phase2_cfg.grid_dim.0 = self.spec.hq * segment_rows;
        let plan = Self {
            spec: self.spec,
            kernels: self.kernels.clone(),
            bindings,
            common: self.common.clone(),
            limits,
            ws,
            segment_rows,
            max_parts: self.max_parts,
            segments: rows.div_ceil(segment_rows),
            split_cfg,
            rope_q_cfg,
            scatter_cfg,
            phase1_cfg,
            phase2_cfg,
            fused_decode: self.fused_decode && rows == 1,
        };
        if self.segment_rows == 1 && self.limits.max_rows > 1 {
            plan.with_single_row_segments()
        } else {
            Ok(plan)
        }
    }
}

pub(crate) struct FullAttentionOps;

fn check_limits(spec: &FullAttentionSpec, limits: AttentionLimits) -> Result<()> {
    spec.validate()?;
    ensure!(
        u64::from(limits.max_rows) * u64::from(spec.hq) * u64::from(D) <= i32::MAX as u64,
        "HD256 query grid exceeds signed kernel indexing"
    );
    ensure!(limits.causal <= 1, "invalid full attention causal mode");
    ensure!(
        limits.capacity > 0 && limits.capacity <= i32::MAX as u32,
        "invalid attention capacity"
    );
    ensure!(
        limits.max_rows > 0 && limits.max_rows <= limits.capacity,
        "max_rows must be positive and within capacity"
    );
    ensure!(
        limits.key_chunk >= KT && limits.key_chunk.is_multiple_of(KT),
        "key_chunk must be a positive multiple of the narrow KT=32"
    );
    ensure!(
        limits.key_chunk <= limits.capacity,
        "key_chunk exceeds capacity"
    );
    // The kernels take the KV head stride and key-partition start as 32-bit.
    ensure!(
        u64::from(limits.capacity) * u64::from(D) <= i32::MAX as u64,
        "KV cache head stride exceeds the kernel's 32-bit stride"
    );
    ensure!(
        limits.causal == 1 || limits.max_rows <= SEG_MAX,
        "bidirectional attention supports at most {SEG_MAX} rows per plan, got {}",
        limits.max_rows
    );
    Ok(())
}

fn want<T: Copy, const R: usize>(view: &Tensor<T, R>, shape: [u32; R], name: &str) -> Result<()> {
    view.validate()?;
    ensure!(
        view.shape == shape,
        "{name} must be {shape:?}, got {:?}",
        view.shape
    );
    Ok(())
}

fn check_bindings(
    b: &AttentionBindings,
    limits: AttentionLimits,
    spec: &FullAttentionSpec,
) -> Result<()> {
    ensure!(
        limits.causal == 1 || spec.rotary_dim == D,
        "bidirectional attention requires full rotary geometry"
    );
    if let Some(cache) = b.compact {
        ensure!(
            spec.hkv == 4,
            "compact attention requires hkv=4, got hkv={}",
            spec.hkv
        );
        cache.validate(limits.capacity, limits.max_rows)?;
        ensure!(
            cache.k_ring == b.k_cache.0.ptr && cache.v_ring == b.v_cache.0.ptr,
            "compact KV ring pointers differ from bindings"
        );
    }
    let rows = limits.max_rows;
    let cap = b.compact.map_or(limits.capacity, |v| v.ring as u32);
    let input_width = if b.gate.is_some() { 2 * D } else { D };
    want(&b.q_gate, [rows, spec.hq, input_width], "q_gate")?;
    ensure!(
        i32::try_from(b.q_gate.stride[0]).is_ok(),
        "HD256 projection row stride exceeds the signed kernel ABI"
    );
    ensure!(
        (if b.gate.is_some() {
            b.q_gate.stride[0] == u64::from(spec.hq) * u64::from(input_width)
        } else {
            b.q_gate.stride[0] >= u64::from(spec.hq) * u64::from(input_width)
        }) && b.q_gate.stride[1..] == [u64::from(input_width), 1],
        "Q input must have packed heads within each projection row"
    );
    if let Some(gate) = &b.gate {
        let t = gate.read();
        want(&t, [rows, spec.hq, D], "gate")?;
        ensure!(
            t.stride == [u64::from(spec.hq) * u64::from(D), u64::from(D), 1],
            "gate must be contiguous"
        );
    }
    for (view, name) in [(&b.q, "q"), (&b.core_out, "core_out")] {
        let t = view.read();
        want(&t, [rows, spec.hq, D], name)?;
        ensure!(
            t.stride == [u64::from(spec.hq) * u64::from(D), u64::from(D), 1],
            "{name} must be a contiguous [M,hq,256] view"
        );
    }
    for (view, name) in [(&b.k, "k"), (&b.v, "v")] {
        want(view, [rows, spec.hkv, D], name)?;
        let row_stride = u64::from(spec.hkv) * u64::from(D);
        ensure!(
            (view.stride[0] == row_stride
                || (b.gate.is_none() && view.stride[0] == b.q_gate.stride[0]))
                && view.stride[1..] == [u64::from(D), 1],
            "{name} must use packed heads in the declared projection row"
        );
    }
    for (view, name) in [(&b.k_cache, "k_cache"), (&b.v_cache, "v_cache")] {
        let t = view.read();
        want(&t, [spec.hkv, cap, D], name)?;
        ensure!(
            t.stride == [u64::from(cap) * u64::from(D), u64::from(D), 1],
            "{name} must be head-major [hkv,capacity,256]"
        );
    }
    for (view, name) in [(&b.q_norm, "q_norm"), (&b.k_norm, "k_norm")] {
        want(view, [D], name)?;
        ensure!(view.stride == [1], "{name} must be contiguous");
    }
    want(&b.causal_mask, [MASK_LEN], "causal_mask")?;
    ensure!(
        b.causal_mask.stride == [1],
        "causal_mask must be contiguous"
    );
    if let PositionBindings::Axes(table) = &b.positions {
        want(table, [rows, 3], "positions")?;
        ensure!(
            table.stride == [3, 1],
            "positions must be a dense [max_rows, 3] (T, H, W) table"
        );
    }
    check_binding_aliasing(b, limits, spec)?;
    Ok(())
}

fn exact_tensor_alias(a: Tensor<bf16, 3>, b: Tensor<bf16, 3>) -> bool {
    a.ptr == b.ptr && a.stride == b.stride && a.span_bytes == b.span_bytes
}

fn compact_backing_spans(
    cache: crate::backend::gpu::engine::mixer_state::CacheView,
    limits: AttentionLimits,
    spec: &FullAttentionSpec,
) -> Result<[(&'static str, u64, u64); 5]> {
    let layout = crate::generate::kv::KvFormat::Affine8.layout(
        limits.capacity as usize,
        spec.hkv as usize,
        D as usize,
    )?;
    let k_stats_bytes = (layout.k_stats as u64)
        .checked_mul(4)
        .context("compact k_stats byte extent overflow")?;
    let v_stats_bytes = (layout.v_stats as u64)
        .checked_mul(4)
        .context("compact v_stats byte extent overflow")?;
    Ok([
        ("compact.k_code", cache.k_code, layout.codes as u64),
        ("compact.v_code", cache.v_code, layout.codes as u64),
        ("compact.k_stats", cache.k_stats, k_stats_bytes),
        ("compact.v_stats", cache.v_stats, v_stats_bytes),
        ("compact.cursor", cache.cursor, 16),
    ])
}

fn check_binding_aliasing(
    b: &AttentionBindings,
    limits: AttentionLimits,
    spec: &FullAttentionSpec,
) -> Result<()> {
    let q = b.q.read();
    let core_out = b.core_out.read();
    let q_out_exact = exact_tensor_alias(q, core_out);
    let q_gate_exact = b.gate.is_none() && exact_tensor_alias(b.q_gate, q);

    let mut outputs = [
        ("q", q.ptr, q.span_bytes),
        ("core_out", core_out.ptr, core_out.span_bytes),
        ("k_cache", b.k_cache.0.ptr, b.k_cache.0.span_bytes),
        ("v_cache", b.v_cache.0.ptr, b.v_cache.0.span_bytes),
        ("gate", 0, 0),
    ];
    let out_count = if let Some(gate) = &b.gate {
        outputs[4] = ("gate", gate.0.ptr, gate.0.span_bytes);
        5
    } else {
        4
    };
    let active_outputs = &outputs[..out_count];
    for (i, &(n1, p1, s1)) in active_outputs.iter().enumerate() {
        for (j, &(n2, p2, s2)) in active_outputs.iter().enumerate().skip(i + 1) {
            if i == 0 && j == 1 && q_out_exact {
                continue;
            }
            ensure!(
                spans_disjoint(p1, s1, p2, s2)?,
                "attention writable outputs {n1} and {n2} overlap"
            );
        }
    }

    let mut inputs = [
        ("q_gate", b.q_gate.ptr, b.q_gate.span_bytes),
        ("k", b.k.ptr, b.k.span_bytes),
        ("v", b.v.ptr, b.v.span_bytes),
        ("q_norm", b.q_norm.ptr, b.q_norm.span_bytes),
        ("k_norm", b.k_norm.ptr, b.k_norm.span_bytes),
        ("causal_mask", b.causal_mask.ptr, b.causal_mask.span_bytes),
        ("positions", 0, 0),
    ];
    let in_count = if let PositionBindings::Axes(table) = &b.positions {
        inputs[6] = ("positions", table.ptr, table.span_bytes);
        7
    } else {
        6
    };
    for (oi, &(oname, optr, ospan)) in active_outputs.iter().enumerate() {
        for (ii, &(iname, iptr, ispan)) in inputs[..in_count].iter().enumerate() {
            if ii == 0 && q_gate_exact && (oi == 0 || (oi == 1 && q_out_exact)) {
                continue;
            }
            ensure!(
                spans_disjoint(optr, ospan, iptr, ispan)?,
                "attention output {oname} overlaps input {iname}"
            );
        }
    }

    if let Some(cache) = b.compact {
        let compact = compact_backing_spans(cache, limits, spec)?;
        for (i, &(c1, p1, s1)) in compact.iter().enumerate() {
            for &(c2, p2, s2) in &compact[i + 1..] {
                ensure!(
                    spans_disjoint(p1, s1, p2, s2)?,
                    "attention compact buffers {c1} and {c2} overlap"
                );
            }
            for &(oname, optr, ospan) in active_outputs {
                ensure!(
                    spans_disjoint(p1, s1, optr, ospan)?,
                    "attention compact buffer {c1} overlaps output {oname}"
                );
            }
            for &(iname, iptr, ispan) in &inputs[..in_count] {
                ensure!(
                    spans_disjoint(p1, s1, iptr, ispan)?,
                    "attention compact buffer {c1} overlaps input {iname}"
                );
            }
        }
    }
    Ok(())
}

fn check_runtime_aliasing(
    b: &AttentionBindings,
    limits: AttentionLimits,
    spec: &FullAttentionSpec,
    meta_ptr: u64,
    scratch_ptr: u64,
    scratch_bytes: u64,
) -> Result<()> {
    ensure!(
        spans_disjoint(meta_ptr, 32, scratch_ptr, scratch_bytes)?,
        "attention meta overlaps scratch workspace"
    );
    let mut binding_spans = [
        ("q_gate", b.q_gate.ptr, b.q_gate.span_bytes),
        ("k", b.k.ptr, b.k.span_bytes),
        ("v", b.v.ptr, b.v.span_bytes),
        ("q", b.q.0.ptr, b.q.0.span_bytes),
        ("core_out", b.core_out.0.ptr, b.core_out.0.span_bytes),
        ("k_cache", b.k_cache.0.ptr, b.k_cache.0.span_bytes),
        ("v_cache", b.v_cache.0.ptr, b.v_cache.0.span_bytes),
        ("q_norm", b.q_norm.ptr, b.q_norm.span_bytes),
        ("k_norm", b.k_norm.ptr, b.k_norm.span_bytes),
        ("causal_mask", b.causal_mask.ptr, b.causal_mask.span_bytes),
        ("gate", 0, 0),
        ("positions", 0, 0),
    ];
    let mut count = 10usize;
    if let Some(gate) = &b.gate {
        binding_spans[count] = ("gate", gate.0.ptr, gate.0.span_bytes);
        count += 1;
    }
    if let PositionBindings::Axes(table) = &b.positions {
        binding_spans[count] = ("positions", table.ptr, table.span_bytes);
        count += 1;
    }
    for &(name, ptr, span) in &binding_spans[..count] {
        ensure!(
            spans_disjoint(meta_ptr, 32, ptr, span)?,
            "attention meta overlaps {name}"
        );
        ensure!(
            spans_disjoint(scratch_ptr, scratch_bytes, ptr, span)?,
            "attention scratch overlaps {name}"
        );
    }
    if let Some(cache) = b.compact {
        for (name, ptr, span) in compact_backing_spans(cache, limits, spec)? {
            ensure!(
                spans_disjoint(meta_ptr, 32, ptr, span)?,
                "attention meta overlaps {name}"
            );
            ensure!(
                spans_disjoint(scratch_ptr, scratch_bytes, ptr, span)?,
                "attention scratch overlaps {name}"
            );
        }
    }
    Ok(())
}

fn select_decode_key_chunk(capacity: u32, wave: u64, optin: u64) -> Result<u32> {
    ensure!(capacity >= KT, "decode attention capacity is below KT=32");
    ensure!(
        u64::from(capacity) * u64::from(D) <= i32::MAX as u64,
        "KV cache head stride exceeds the kernel's 32-bit stride"
    );
    ensure!(wave > 0, "invalid decode occupancy wave");
    let max_parts_limit = (optin / 4)
        .checked_sub(u64::from(PHASE2_THREADS))
        .context("device opt-in shared memory cannot fit phase2 reduction")?
        / 2;
    ensure!(
        max_parts_limit > 0,
        "device opt-in shared memory cannot fit phase2 partials"
    );
    let max_chunk = capacity / KT * KT;
    let old = 256.min(max_chunk);
    let min_smem_chunk = u32::try_from(
        u64::from(capacity)
            .div_ceil(max_parts_limit)
            .next_multiple_of(u64::from(KT)),
    )
    .context("phase2-feasible key_chunk exceeds u32")?;
    ensure!(
        min_smem_chunk <= max_chunk,
        "capacity {capacity} cannot fit phase2 shared memory within opt-in limit {optin} B"
    );
    let upper = old.max(min_smem_chunk);
    let lower = old.min(128).max(min_smem_chunk);
    let raw = u32::try_from(
        u64::from(capacity).div_ceil(u64::from(KT).saturating_mul(wave)) * u64::from(KT),
    )
    .unwrap_or(upper);
    Ok(raw.clamp(lower, upper))
}

fn can_bypass_qg_split(b: &AttentionBindings) -> bool {
    b.gate.is_none() && (b.q_gate.ptr & 15) == 0 && (b.q_gate.stride[0] & 7) == 0
}

impl FullAttentionOps {
    pub(crate) fn decode_workspace(
        spec: &FullAttentionSpec,
        rows: u32,
        capacity: u32,
    ) -> Result<WorkspaceReq> {
        ensure!(capacity >= KT, "decode attention capacity is below KT=32");
        Self::workspace(
            spec,
            AttentionLimits {
                max_rows: rows,
                capacity,
                key_chunk: 128.min(capacity / KT * KT),
                causal: 1,
            },
        )
    }

    pub(crate) fn decode_key_chunk(
        ctx: &Arc<CudaContext>,
        spec: &FullAttentionSpec,
        capacity: u32,
        compact: bool,
    ) -> Result<u32> {
        spec.validate()?;
        ensure!(capacity >= KT, "decode attention capacity is below KT=32");
        ensure!(
            u64::from(capacity) * u64::from(D) <= i32::MAX as u64,
            "KV cache head stride exceeds the kernel's 32-bit stride"
        );
        ensure!(
            !compact || spec.hkv == 4,
            "compact attention requires hkv=4, got hkv={}",
            spec.hkv
        );
        #[cfg(feature = "rocm")]
        ctx.require_wmma().context("HD256 decode attention")?;
        #[cfg(feature = "cuda")]
        use cudarc::driver::sys::CUdevice_attribute as A;
        #[cfg(feature = "cuda")]
        let sms = u64::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?;
        #[cfg(feature = "rocm")]
        let sms = u64::try_from(ctx.properties.compute_units)?;
        ensure!(sms > 0, "decode attention device has no multiprocessors");
        let (phase1_threads, phase1_smem) = phase1_shape(ctx)?;
        let optin = i32::try_from(crate::backend::gpu::optin_shared_bytes(ctx)?)?;
        ensure!(
            optin >= phase1_smem as i32,
            "decode attention phase1 shared memory exceeds opt-in limit"
        );
        let module = cubin::module(ctx, spec.kernel_module()?)?;
        let function = module.load_function(if compact {
            "tcmqa_d256_phase1_compact"
        } else {
            "tcmqa_d256_phase1"
        })?;
        #[cfg(feature = "cuda")]
        crate::backend::gpu::set_max_dynamic_shared_bytes(&function, phase1_smem)?;
        let resident = function
            .occupancy_max_active_blocks_per_multiprocessor(
                phase1_threads,
                phase1_smem as usize,
                None,
            )
            .context("decode attention phase1 occupancy query")?;
        ensure!(resident > 0, "decode attention phase1 has zero occupancy");
        let resident = resident as u64;
        let wave = (sms
            .checked_mul(resident)
            .context("decode attention resident grid overflow")?
            / u64::from(spec.hkv))
        .max(1);
        let chunk = select_decode_key_chunk(capacity, wave, u64::try_from(optin)?)?;
        eprintln!(
            "{}",
            serde_json::json!({"decode_attention_split":{
                "sms":sms,"resident_blocks_per_sm":resident,"compact":compact,
                "hq":spec.hq,"hkv":spec.hkv,"capacity":capacity,
                "key_chunk":chunk,"max_parts":capacity.div_ceil(chunk),
                "phase1_threads":phase1_threads,"phase1_smem_bytes":phase1_smem
            }})
        );
        Ok(chunk)
    }

    /// CPU-only checked sizing: reads no GPU state and allocates nothing.
    pub(crate) fn workspace(
        spec: &FullAttentionSpec,
        limits: AttentionLimits,
    ) -> Result<WorkspaceReq> {
        check_limits(spec, limits)?;
        let ws = AttentionWorkspace::new(spec, limits.max_rows, limits.capacity, limits.key_chunk)?;
        Ok(WorkspaceReq {
            bytes: ws.bytes,
            alignment: ws.alignment,
        })
    }

    /// Setup binder: loads its own kernels, validates the registered layout,
    /// opts in the phase-1 shared memory and binds stable addresses.
    pub(crate) fn prepare(
        ctx: &Arc<CudaContext>,
        spec: &FullAttentionSpec,
        limits: AttentionLimits,
        bindings: AttentionBindings,
        common: CommonOpsRef,
    ) -> Result<FullAttentionPlan> {
        Self::prepare_reusing(ctx, spec, limits, bindings, common, None)
    }

    pub(crate) fn prepare_reusing(
        ctx: &Arc<CudaContext>,
        spec: &FullAttentionSpec,
        limits: AttentionLimits,
        bindings: AttentionBindings,
        common: CommonOpsRef,
        template: Option<&FullAttentionPlan>,
    ) -> Result<FullAttentionPlan> {
        check_limits(spec, limits)?;
        check_bindings(&bindings, limits, spec)?;
        #[cfg(feature = "rocm")]
        ctx.require_wmma().context("HD256 full attention")?;
        let ws = AttentionWorkspace::new(spec, limits.max_rows, limits.capacity, limits.key_chunk)?;
        let segment_rows = u32::try_from(ws.segment_rows)?;
        let max_parts = u32::try_from(ws.max_parts)?;
        ensure!(segment_rows <= SEG_MAX, "segment rows exceed the pair tile");

        // Phase 2 indexes `sm[0 .. 2*Pactive + blockDim.x)` with Pactive <= max_parts.
        let phase2_smem = u32::try_from(
            (2 * u64::from(max_parts) + u64::from(PHASE2_THREADS))
                .checked_mul(4)
                .context("phase-2 shared memory overflow")?,
        )
        .context("phase-2 shared memory exceeds u32")?;
        let (phase1_threads, phase1_smem) = phase1_shape(ctx)?;
        let optin = crate::backend::gpu::optin_shared_bytes(ctx)? as u64;
        for (name, bytes) in [
            ("phase 1", u64::from(phase1_smem)),
            ("phase 2", u64::from(phase2_smem)),
        ] {
            ensure!(
                bytes <= optin,
                "{name} dynamic shared memory {bytes} B exceeds the device opt-in limit {optin} B"
            );
        }

        let kernels = if let Some(template) = template {
            ensure!(
                Arc::ptr_eq(&template.kernels.ctx, ctx)
                    && template.spec == *spec
                    && template.limits.capacity == limits.capacity
                    && template.bindings.compact.is_some() == bindings.compact.is_some()
                    && template.max_parts == max_parts
                    && template.phase2_cfg.shared_mem_bytes >= phase2_smem
                    && std::mem::discriminant(&template.bindings.positions)
                        == std::mem::discriminant(&bindings.positions),
                "shared attention kernels have incompatible geometry/coordinates"
            );
            template.kernels.clone()
        } else {
            let module = cubin::module(ctx, spec.kernel_module()?)?;
            let phase1 = module.load_function(if bindings.compact.is_some() {
                "tcmqa_d256_phase1_compact"
            } else {
                "tcmqa_d256_phase1"
            })?;
            let phase2 = module.load_function("tcmqa_d256_phase2")?;
            #[cfg(feature = "cuda")]
            let phase2_gate = module.load_function("tcmqa_d256_phase2_gate")?;
            #[cfg(feature = "cuda")]
            for (function, bytes) in [
                (&phase1, phase1_smem),
                (&phase2, phase2_smem),
                (&phase2_gate, phase2_smem),
            ] {
                if bytes > 48 * 1024 {
                    crate::backend::gpu::set_max_dynamic_shared_bytes(function, bytes)?;
                }
            }
            let (rope_q_entry, rope_k_entry) = match &bindings.positions {
                PositionBindings::Linear => ("tcmqa_d256_rope_q", "tcmqa_d256_rope_k_scatter"),
                PositionBindings::Axes(_) => {
                    ("tcmqa_d256_rope_q_axes", "tcmqa_d256_rope_k_scatter_axes")
                }
            };
            let fp16_fault = fp16_fault(ctx, &module, "D256 attention")?;
            Arc::new(Kernels {
                ctx: ctx.clone(),
                fp16_fault,
                write_ring: bindings
                    .compact
                    .map(|_| module.load_function("tcmqa_d256_write_ring"))
                    .transpose()?,
                qg_split: module.load_function("tcmqa_d256_qg_split")?,
                rope_q: module.load_function(rope_q_entry)?,
                rope_k_scatter: module.load_function(rope_k_entry)?,
                v_scatter: module.load_function("tcmqa_d256_v_scatter")?,
                phase1,
                phase2,
                #[cfg(feature = "cuda")]
                prep_q_axes: module.load_function("tcmqa_d256_prep_q_axes")?,
                #[cfg(feature = "cuda")]
                prep_kv_axes: module.load_function("tcmqa_d256_prep_kv_axes")?,
                #[cfg(feature = "cuda")]
                phase2_gate,
            })
        };

        let rows = limits.max_rows;
        let flat = |elements: u32| -> Result<LaunchConfig> {
            Ok(LaunchConfig {
                grid_dim: (elements.div_ceil(PREP_THREADS), 1, 1),
                block_dim: (PREP_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        };
        // Grids are sized for max_rows; the device valid_rows bounds the work.
        let split_cfg = flat(
            rows.checked_mul(spec.hq * D)
                .context("Q/gate split grid overflow")?,
        )?;
        let scatter_cfg = flat(
            rows.checked_mul(spec.hkv * D)
                .context("KV scatter grid overflow")?,
        )?;
        let rope_q_cfg = flat(rotary_query_extent(spec, rows)?)?;
        let phase1_cfg = LaunchConfig {
            grid_dim: (
                max_parts,
                spec.hkv,
                ((spec.hq / spec.hkv) * segment_rows).div_ceil(phase1_threads / 2),
            ),
            block_dim: (phase1_threads, 1, 1),
            shared_mem_bytes: phase1_smem,
        };
        let phase2_cfg = LaunchConfig {
            grid_dim: (spec.hq * segment_rows, 1, 1),
            block_dim: (PHASE2_THREADS, 1, 1),
            shared_mem_bytes: phase2_smem,
        };
        #[cfg(feature = "cuda")]
        let fused_decode = {
            let aligned = bindings.q_gate.ptr
                | bindings.q.0.ptr
                | bindings.k.ptr
                | bindings.v.ptr
                | bindings.k_cache.0.ptr
                | bindings.v_cache.0.ptr
                | bindings.q_norm.ptr
                | bindings.k_norm.ptr
                | bindings.gate.as_ref().map_or(0, |gate| gate.0.ptr);
            let axes_ok = match &bindings.positions {
                PositionBindings::Axes(table) => (table.ptr & 3) == 0,
                PositionBindings::Linear => false,
            };
            limits.max_rows == 1
                && segment_rows == 1
                && bindings.compact.is_none()
                && axes_ok
                && bindings.gate.is_some()
                && matches!(bindings.norm_mode, RmsMode::ZeroCentered)
                && spec.rotary_dim == 64
                && (aligned & 15) == 0
                && cubin::capability(ctx)? >= 80
        };
        #[cfg(not(feature = "cuda"))]
        let fused_decode = false;
        Ok(FullAttentionPlan {
            spec: *spec,
            kernels,
            bindings,
            common,
            limits,
            ws,
            segment_rows,
            max_parts,
            segments: rows.div_ceil(segment_rows),
            split_cfg,
            rope_q_cfg,
            scatter_cfg,
            phase1_cfg,
            phase2_cfg,
            fused_decode,
        })
    }

    /// Scratch bytes of the preprocess chain alone: the K-norm temp at the end of the full workspace.
    pub(crate) fn preprocess_workspace(
        spec: &FullAttentionSpec,
        limits: AttentionLimits,
    ) -> Result<WorkspaceReq> {
        check_limits(spec, limits)?;
        let ws = AttentionWorkspace::new(spec, limits.max_rows, limits.capacity, limits.key_chunk)?;
        Ok(WorkspaceReq {
            bytes: ws.bytes - ws.k_norm,
            alignment: ws.alignment,
        })
    }

    /// Allocation-free, same-stream preprocess over device `valid_rows`; `scratch` holds only the K-norm temp.
    pub(crate) fn preprocess(
        plan: &FullAttentionPlan,
        stream: &Arc<CudaStream>,
        meta: SeqRef,
        scratch: Scratch,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&plan.kernels.ctx, stream.context()),
            "attention preprocess stream belongs to a different device context"
        );
        meta.validate()?;
        let k_norm_bytes = plan.ws.bytes - plan.ws.k_norm;
        scratch.validate(k_norm_bytes)?;
        let b = &plan.bindings;
        let limits = plan.limits;
        check_runtime_aliasing(b, limits, &plan.spec, meta.ptr, scratch.ptr, k_norm_bytes)?;
        let rows = limits.max_rows;
        let q_tok = b.q.0.stride[0] as i32;
        let k_norm_stride = (plan.spec.hkv * D) as i32;
        let v_tok = b.v.stride[0] as i32;
        let head_stride = (u64::from(limits.capacity) * u64::from(D)) as i32;
        let pos_stride = D as i32;
        let elem = size_of::<bf16>() as u64;
        let k_tmp = scratch.ptr;
        let k_tmp_span = u64::from(rows) * u64::from(plan.spec.hkv) * u64::from(D) * elem;

        let batch = begin_fp16_batch(fp16_fault_enabled(&plan.kernels.fp16_fault), stream)?;
        let q_in = if can_bypass_qg_split(b) {
            b.q_gate
        } else {
            unsafe {
                stream
                    .launch_builder(&plan.kernels.qg_split)
                    .arg(&b.q_gate.ptr)
                    .arg(&b.q.0.ptr)
                    .arg(&b.gate.as_ref().map_or(0, |v| v.0.ptr))
                    .arg(&meta.ptr)
                    .arg(&(b.q_gate.stride[0] as i32))
                    .arg(&q_tok)
                    .arg(&b.gate.as_ref().map_or(0, |v| v.0.stride[0] as i32))
                    .launch(plan.split_cfg)?;
            }
            b.q.read()
        };

        // Q norm into b.q; K norm out of place into the workspace temp.
        let domain = RowDomain {
            meta,
            row_base: 0,
            row_capacity: rows,
        };
        let mut q_out = TensorMut(b.q.read());
        plan.common.norm.rms_with(
            stream,
            domain,
            q_in,
            b.q_norm,
            &mut q_out,
            RmsOptions {
                mode: b.norm_mode,
                eps: plan.spec.rms_eps,
            },
        )?;
        let mut k_out = unsafe {
            TensorMut::new(
                k_tmp,
                [rows, plan.spec.hkv, D],
                [u64::from(plan.spec.hkv) * u64::from(D), u64::from(D), 1],
                k_tmp_span,
            )?
        };
        plan.common.norm.rms_with(
            stream,
            domain,
            b.k,
            b.k_norm,
            &mut k_out,
            RmsOptions {
                mode: b.norm_mode,
                eps: plan.spec.rms_eps,
            },
        )?;

        if let Some(cache) = b.compact {
            let axes = match b.positions {
                PositionBindings::Linear => 0,
                PositionBindings::Axes(t) => t.ptr,
            };
            run_fp16_fault(&plan.kernels.fp16_fault, stream, || {
                let mut launch = stream.launch_builder(&plan.kernels.rope_q);
                launch.arg(&b.q.0.ptr).arg(&meta.ptr);
                if axes != 0 {
                    launch.arg(&axes);
                }
                unsafe {
                    launch.arg(&q_tok).launch(plan.rope_q_cfg)?;
                    stream
                        .launch_builder(
                            plan.kernels
                                .write_ring
                                .as_ref()
                                .context("compact writer missing")?,
                        )
                        .arg(&k_tmp)
                        .arg(&b.v.ptr)
                        .arg(&meta.ptr)
                        .arg(&axes)
                        .arg(&k_norm_stride)
                        .arg(&v_tok)
                        .arg(&cache)
                        .launch(plan.scatter_cfg)?;
                }
                Ok(())
            })?;
            return batch.finish();
        }

        // Both coordinate branches keep the cache slot at `prefix + r`.
        run_fp16_fault(&plan.kernels.fp16_fault, stream, || {
            match &b.positions {
                PositionBindings::Linear => unsafe {
                    stream
                        .launch_builder(&plan.kernels.rope_q)
                        .arg(&b.q.0.ptr)
                        .arg(&meta.ptr)
                        .arg(&q_tok)
                        .launch(plan.rope_q_cfg)?;
                    stream
                        .launch_builder(&plan.kernels.rope_k_scatter)
                        .arg(&k_tmp)
                        .arg(&b.k_cache.0.ptr)
                        .arg(&meta.ptr)
                        .arg(&k_norm_stride)
                        .arg(&head_stride)
                        .arg(&pos_stride)
                        .launch(plan.scatter_cfg)?;
                },
                PositionBindings::Axes(table) => unsafe {
                    stream
                        .launch_builder(&plan.kernels.rope_q)
                        .arg(&b.q.0.ptr)
                        .arg(&meta.ptr)
                        .arg(&table.ptr)
                        .arg(&q_tok)
                        .launch(plan.rope_q_cfg)?;
                    stream
                        .launch_builder(&plan.kernels.rope_k_scatter)
                        .arg(&k_tmp)
                        .arg(&b.k_cache.0.ptr)
                        .arg(&meta.ptr)
                        .arg(&table.ptr)
                        .arg(&k_norm_stride)
                        .arg(&head_stride)
                        .arg(&pos_stride)
                        .launch(plan.scatter_cfg)?;
                },
            }
            unsafe {
                stream
                    .launch_builder(&plan.kernels.v_scatter)
                    .arg(&b.v.ptr)
                    .arg(&b.v_cache.0.ptr)
                    .arg(&meta.ptr)
                    .arg(&v_tok)
                    .arg(&head_stride)
                    .arg(&pos_stride)
                    .launch(plan.scatter_cfg)?;
            }
            Ok(())
        })?;
        batch.finish()
    }

    /// Allocation-free, same-stream forward over device `valid_rows`: preprocess, then segmented attention.
    pub(crate) fn run(
        plan: &FullAttentionPlan,
        stream: &Arc<CudaStream>,
        meta: SeqRef,
        scratch: Scratch,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&plan.kernels.ctx, stream.context()),
            "attention run stream belongs to a different device context"
        );
        meta.validate()?;
        scratch.validate(plan.ws.bytes)?;
        let b = &plan.bindings;
        let limits = plan.limits;
        check_runtime_aliasing(b, limits, &plan.spec, meta.ptr, scratch.ptr, plan.ws.bytes)?;
        let seg = plan.segment_rows;
        let key_chunk = limits.key_chunk as i32;
        let pmax = plan.max_parts as i32;
        let seg_rows = seg as i32;
        let q_tok = b.q.0.stride[0] as i32;
        let head_stride = (u64::from(limits.capacity) * u64::from(D)) as i32;
        let pos_stride = D as i32;
        let out_stride = b.core_out.0.stride[0] as i32;
        let elem = size_of::<bf16>() as u64;
        let p_max = scratch.ptr + plan.ws.p_max;
        let p_sum = scratch.ptr + plan.ws.p_sum;
        let p_out = scratch.ptr + plan.ws.p_out;
        let batch = begin_fp16_batch(fp16_fault_enabled(&plan.kernels.fp16_fault), stream)?;
        #[cfg(feature = "cuda")]
        if plan.fused_decode {
            Self::decode_prepare_fused(plan, stream, meta)?;
        } else {
            Self::preprocess(
                plan,
                stream,
                meta,
                Scratch {
                    ptr: scratch.ptr + plan.ws.k_norm,
                    bytes: scratch.bytes - plan.ws.k_norm,
                },
            )?;
        }
        #[cfg(not(feature = "cuda"))]
        Self::preprocess(
            plan,
            stream,
            meta,
            Scratch {
                ptr: scratch.ptr + plan.ws.k_norm,
                bytes: scratch.bytes - plan.ws.k_norm,
            },
        )?;
        #[cfg(feature = "cuda")]
        let gate_binding = if plan.fused_decode {
            let gate = b
                .gate
                .as_ref()
                .context("fused decode attention gate binding missing")?;
            Some((gate.0.ptr, gate.0.stride[0] as i32))
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let (gate_ptr, gate_stride) = gate_binding.unwrap_or((0u64, 0i32));
        #[cfg(feature = "cuda")]
        let phase2_kernel = if gate_binding.is_some() {
            &plan.kernels.phase2_gate
        } else {
            &plan.kernels.phase2
        };
        #[cfg(not(feature = "cuda"))]
        let phase2_kernel = &plan.kernels.phase2;

        // Segments share one partials region; a segment past device valid_rows writes nothing.
        let q_row_bytes = b.q.0.stride[0] * elem;
        let out_row_bytes = b.core_out.0.stride[0] * elem;
        run_fp16_fault(&plan.kernels.fp16_fault, stream, || {
            for segment in 0..plan.segments {
                let row_base = segment * seg;
                let base = row_base as i32;
                let q_ptr = b.q.0.ptr + u64::from(row_base) * q_row_bytes;
                let out_ptr = b.core_out.0.ptr + u64::from(row_base) * out_row_bytes;
                unsafe {
                    let mut launch = stream.launch_builder(&plan.kernels.phase1);
                    launch
                        .arg(&q_ptr)
                        .arg(&b.k_cache.0.ptr)
                        .arg(&b.v_cache.0.ptr)
                        .arg(&p_max)
                        .arg(&p_sum)
                        .arg(&p_out)
                        .arg(&b.causal_mask.ptr)
                        .arg(&meta.ptr)
                        .arg(&q_tok)
                        .arg(&head_stride)
                        .arg(&pos_stride)
                        .arg(&head_stride)
                        .arg(&pos_stride)
                        .arg(&key_chunk)
                        .arg(&pmax)
                        .arg(&seg_rows)
                        .arg(&base);
                    if let Some(cache) = b.compact.as_ref() {
                        launch.arg(cache);
                    }
                    launch.launch(plan.phase1_cfg)?;
                    let mut p2 = stream.launch_builder(phase2_kernel);
                    p2.arg(&p_max)
                        .arg(&p_sum)
                        .arg(&p_out)
                        .arg(&out_ptr)
                        .arg(&meta.ptr)
                        .arg(&out_stride)
                        .arg(&key_chunk)
                        .arg(&pmax)
                        .arg(&seg_rows)
                        .arg(&base);
                    #[cfg(feature = "cuda")]
                    if gate_binding.is_some() {
                        p2.arg(&gate_ptr).arg(&gate_stride);
                    }
                    p2.launch(plan.phase2_cfg)?;
                }
            }
            Ok(())
        })?;
        batch.finish()
    }

    #[cfg(feature = "cuda")]
    fn decode_prepare_fused(
        plan: &FullAttentionPlan,
        stream: &Arc<CudaStream>,
        meta: SeqRef,
    ) -> Result<()> {
        let b = &plan.bindings;
        let axes = match &b.positions {
            PositionBindings::Axes(table) => table.ptr,
            PositionBindings::Linear => {
                anyhow::bail!("fused decode preparation requires axes positions")
            }
        };
        let gate = b
            .gate
            .as_ref()
            .context("fused decode preparation requires the attention gate")?;
        let k_head_stride = b.k_cache.0.stride[0] as i32;
        let k_pos_stride = b.k_cache.0.stride[1] as i32;
        let v_head_stride = b.v_cache.0.stride[0] as i32;
        let v_pos_stride = b.v_cache.0.stride[1] as i32;
        let eps = plan.spec.rms_eps;
        unsafe {
            stream
                .launch_builder(&plan.kernels.prep_q_axes)
                .arg(&b.q_gate.ptr)
                .arg(&b.q.0.ptr)
                .arg(&gate.0.ptr)
                .arg(&b.q_norm.ptr)
                .arg(&meta.ptr)
                .arg(&axes)
                .arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (plan.spec.hq.div_ceil(8), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&plan.kernels.prep_kv_axes)
                .arg(&b.k.ptr)
                .arg(&b.v.ptr)
                .arg(&b.k_cache.0.ptr)
                .arg(&b.v_cache.0.ptr)
                .arg(&b.k_norm.ptr)
                .arg(&meta.ptr)
                .arg(&axes)
                .arg(&k_head_stride)
                .arg(&k_pos_stride)
                .arg(&v_head_stride)
                .arg(&v_pos_stride)
                .arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (plan.spec.hkv, 1, 1),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

impl FullAttentionPlan {
    /// Rows per phase-1/phase-2 segment: `min(max_rows, 64)`.
    pub(crate) fn segment_rows(&self) -> u32 {
        self.segment_rows
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn key_chunk(&self) -> u32 {
        self.limits.key_chunk
    }

    /// Key partitions the fixed-`Pmax` partial layout is sized for.
    pub(crate) fn max_parts(&self) -> u32 {
        self.max_parts
    }

    /// Segments launched per `run`, fixed by the plan.
    pub(crate) fn segments(&self) -> u32 {
        self.segments
    }

    /// Phase-1 dynamic shared memory per CTA.
    pub(crate) fn phase1_smem_bytes(&self) -> u32 {
        self.phase1_cfg.shared_mem_bytes
    }

    /// Phase-2 dynamic shared memory per CTA: `(2*max_parts + 256) * 4`.
    pub(crate) fn phase2_smem_bytes(&self) -> u32 {
        self.phase2_cfg.shared_mem_bytes
    }

    pub(crate) fn workspace(&self) -> AttentionWorkspace {
        self.ws
    }

    pub(crate) fn fused_decode_gated(&self) -> bool {
        self.fused_decode
    }
}

#[cfg(test)]
mod tests;
