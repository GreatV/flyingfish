//! HD256 full attention with bound 24/4 or 16/2 heads; the output gate is the caller's.
//!
//! `run` order: split Q/gate -> common Q/K norm -> partial RoPE and KV scatter -> segmented attention.
//! The segment count `ceil(max_rows / segment_rows)` is fixed by the plan, independent of device `valid_rows`.

use super::contracts::{RowDomain, Scratch, SeqRef, Tensor, TensorMut, spans_disjoint};
use super::cubin;
use super::ops::{CommonOpsRef, RmsMode, RmsOptions};
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use crate::op_contract::{AttentionLimits, AttentionWorkspace, FullAttentionSpec, WorkspaceReq};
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
pub(super) const MASK_LEN: u32 = 64;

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
    pub compact: Option<super::state::CacheView>,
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
    write_ring: Option<CudaFunction>,
    qg_split: CudaFunction,
    rope_q: CudaFunction,
    rope_k_scatter: CudaFunction,
    v_scatter: CudaFunction,
    phase1: CudaFunction,
    phase2: CudaFunction,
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
    cache: super::state::CacheView,
    limits: AttentionLimits,
    spec: &FullAttentionSpec,
) -> Result<[(&'static str, u64, u64); 5]> {
    let layout = crate::kv::KvFormat::Affine8.layout(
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
        use cudarc::driver::sys::{CUdevice_attribute as A, CUfunction_attribute_enum as F};
        #[cfg(feature = "cuda")]
        let sms = u64::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?;
        #[cfg(feature = "rocm")]
        let sms = u64::try_from(ctx.properties.compute_units)?;
        ensure!(sms > 0, "decode attention device has no multiprocessors");
        let (phase1_threads, phase1_smem) = phase1_shape(ctx)?;
        let optin = i32::try_from(super::optin_shared_bytes(ctx)?)?;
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
        function.set_attribute(
            F::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            phase1_smem as i32,
        )?;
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
        let optin = super::optin_shared_bytes(ctx)? as u64;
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
            for (function, bytes) in [(&phase1, phase1_smem), (&phase2, phase2_smem)] {
                if bytes > 48 * 1024 {
                    function.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as i32,
                )?;
                }
            }
            let (rope_q_entry, rope_k_entry) = match &bindings.positions {
                PositionBindings::Linear => ("tcmqa_d256_rope_q", "tcmqa_d256_rope_k_scatter"),
                PositionBindings::Axes(_) => {
                    ("tcmqa_d256_rope_q_axes", "tcmqa_d256_rope_k_scatter_axes")
                }
            };
            Arc::new(Kernels {
                ctx: ctx.clone(),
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
            let mut launch = stream.launch_builder(&plan.kernels.rope_q);
            launch.arg(&b.q.0.ptr).arg(&meta.ptr);
            if axes != 0 {
                launch.arg(&axes);
            }
            unsafe {
                launch.arg(&q_tok).launch(plan.rope_q_cfg)?;
            }
            unsafe {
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
            return Ok(());
        }

        // Both coordinate branches keep the cache slot at `prefix + r`.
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
        Self::preprocess(
            plan,
            stream,
            meta,
            Scratch {
                ptr: scratch.ptr + plan.ws.k_norm,
                bytes: scratch.bytes - plan.ws.k_norm,
            },
        )?;

        // Segments share one partials region; a segment past device valid_rows writes nothing.
        let q_row_bytes = b.q.0.stride[0] * elem;
        let out_row_bytes = b.core_out.0.stride[0] * elem;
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
                stream
                    .launch_builder(&plan.kernels.phase2)
                    .arg(&p_max)
                    .arg(&p_sum)
                    .arg(&p_out)
                    .arg(&out_ptr)
                    .arg(&meta.ptr)
                    .arg(&out_stride)
                    .arg(&key_chunk)
                    .arg(&pmax)
                    .arg(&seg_rows)
                    .arg(&base)
                    .launch(plan.phase2_cfg)?;
            }
        }
        Ok(())
    }
}

impl FullAttentionPlan {
    /// Rows per phase-1/phase-2 segment: `min(max_rows, 64)`.
    pub(crate) fn segment_rows(&self) -> u32 {
        self.segment_rows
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
}

#[cfg(test)]
mod tests {
    //! GPU probe of `workspace` -> `prepare` -> `run` through the real launch path, including the common `NormOps`.
    use super::*;
    use crate::backend::cuda::moe::testing::view;
    use crate::backend::cuda::{Device, bf16_chain_bound};
    use crate::backend::gpu::{CudaSlice, DevicePtr};
    use crate::op_contract::SequenceMeta;

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn haru_hd256_phase_storage_gpu() -> Result<()> {
        use cudarc::driver::sys::CUfunction_attribute_enum as F;
        let device = Device::new(0)?;
        let s = &device.stream;
        let fp16 = device.info.arch.fp16_stored_half();
        let word = |x: f32| {
            if fp16 {
                bf16::from_bits(half::f16::from_f32(x).to_bits())
            } else {
                bf16::from_f32(x)
            }
        };
        let widen = |x: bf16| {
            if fp16 {
                half::f16::from_bits(x.to_bits()).to_f32()
            } else {
                x.to_f32()
            }
        };
        let (threads, smem) = phase1_shape(&device.ctx)?;
        assert_eq!(
            (threads, smem),
            if fp16 { (64, 51200) } else { (128, 68096) }
        );
        let (rows, capacity, prefix, hq, hkv, d) =
            (33usize, 2240usize, 2176usize, 16usize, 4usize, 256usize);
        let mut queries = vec![word(0.0); rows * hq * d];
        let mut keys = vec![word(0.0); hkv * capacity * d];
        let mut values = vec![word(0.0); hkv * capacity * d];
        for (i, row) in queries.chunks_mut(d).enumerate() {
            row[0] = word(if i % 2 == 1 { 16.0 } else { 0.0 });
        }
        for group in 0..hkv {
            keys[group * capacity * d] = word(16.0);
            for pos in 0..capacity {
                values[(group * capacity + pos) * d..(group * capacity + pos + 1) * d]
                    .fill(word(group as f32 + if pos == 0 { 8.0 } else { 0.0 }));
            }
        }
        let q = s.clone_htod(&queries)?;
        let k = s.clone_htod(&keys)?;
        let v = s.clone_htod(&values)?;
        let mask = s.clone_htod(&(0..64).map(|i| u64::MAX >> (63 - i)).collect::<Vec<_>>())?;
        let (metadata, _) = meta_device(s, prefix as i32, rows as i32, capacity as i32, 1)?;
        let cursor = s.clone_htod(&[prefix as i32, 128])?;
        let parts = capacity.div_ceil(32);
        let k_code = s.alloc_zeros::<u8>(hkv * capacity * d)?;
        let mut codes = vec![0u8; hkv * capacity * d];
        let mut value_stats = Vec::with_capacity(2 * hkv * capacity);
        for group in 0..hkv {
            codes[(group * capacity + 64) * d..(group * capacity + 128) * d].fill(4);
            for _ in 0..capacity {
                value_stats.extend_from_slice(&[group as f32, 1.0]);
            }
        }
        let v_code = s.clone_htod(&codes)?;
        let key_stats = s.clone_htod(&[0.0f32, 1.0].repeat(hkv * capacity.div_ceil(128) * d))?;
        let value_stats = s.clone_htod(&value_stats)?;
        let mut max = s.alloc_zeros::<f32>(hq * rows * parts)?;
        let mut sum = s.alloc_zeros::<f32>(hq * rows * parts)?;
        let mut partial = s.alloc_zeros::<f32>(hq * rows * parts * d)?;
        let module = cubin::module(&device.ctx, "tcmqa_d256_q16_kv4")?;
        let cache = super::super::state::CacheView {
            k_code: k_code.device_ptr(s).0,
            v_code: v_code.device_ptr(s).0,
            k_stats: key_stats.device_ptr(s).0,
            v_stats: value_stats.device_ptr(s).0,
            k_ring: k.device_ptr(s).0,
            v_ring: v.device_ptr(s).0,
            cursor: cursor.device_ptr(s).0,
            capacity: capacity as i32,
            ring: capacity as i32,
        };
        for compact in [false, true] {
            let phase = module.load_function(if compact {
                "tcmqa_d256_phase1_compact"
            } else {
                "tcmqa_d256_phase1"
            })?;
            phase.set_attribute(
                F::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem as i32,
            )?;
            ensure!(
                phase.occupancy_max_active_blocks_per_multiprocessor(
                    threads,
                    smem as usize,
                    None
                )? > 0,
                "empty HD256 occupancy"
            );
            let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
            let first = LaunchConfig {
                grid_dim: (
                    parts as u32,
                    hkv as u32,
                    ((hq / hkv * rows) as u32).div_ceil(threads / 2),
                ),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: smem,
            };
            let second = LaunchConfig {
                grid_dim: ((hq * rows) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: ((2 * parts + d) * 4) as u32,
            };
            let stride = (hq * d) as i32;
            let head = (capacity * d) as i32;
            let dim = d as i32;
            let ps = parts as i32;
            let extent = rows as i32;
            unsafe {
                let mut call = s.launch_builder(&phase);
                call.arg(&q)
                    .arg(&k)
                    .arg(&v)
                    .arg(&mut max)
                    .arg(&mut sum)
                    .arg(&mut partial)
                    .arg(&mask)
                    .arg(&metadata)
                    .arg(&stride)
                    .arg(&head)
                    .arg(&dim)
                    .arg(&head)
                    .arg(&dim)
                    .arg(&32i32)
                    .arg(&ps)
                    .arg(&extent)
                    .arg(&0i32);
                if compact {
                    call.arg(&cache);
                }
                call.launch(first)?;
                s.launch_builder(&module.load_function("tcmqa_d256_phase2")?)
                    .arg(&max)
                    .arg(&sum)
                    .arg(&partial)
                    .arg(&mut out)
                    .arg(&metadata)
                    .arg(&stride)
                    .arg(&32i32)
                    .arg(&ps)
                    .arg(&extent)
                    .arg(&0i32)
                    .launch(second)?;
            }
            for (i, row) in s.clone_dtoh(&out)?.chunks(d).enumerate() {
                let head = i % hq;
                let count = (prefix + i / hq + 1) as f32;
                let boost = if head % 2 == 1 { 16.0f32.exp() } else { 1.0 };
                let sealed = if compact { 64.0 * 4.0 } else { 0.0 };
                let expected =
                    (head / (hq / hkv)) as f32 + (8.0 * boost + sealed) / (boost + count - 1.0);
                ensure!(
                    row.iter().all(|&x| (widen(x) - expected).abs() <= 0.033),
                    "HD256 mismatch row/head {i} compact={compact}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn haru_hd256_rotary_cache_gpu() -> Result<()> {
        let device = Device::new(0)?;
        let s = &device.stream;
        let module = cubin::module(&device.ctx, "tcmqa_d256_q16_kv4")?;
        let fp16 = device.info.arch.fp16_stored_half();
        let word = |x: f32| {
            if fp16 {
                bf16::from_bits(half::f16::from_f32(x).to_bits())
            } else {
                bf16::from_f32(x)
            }
        };
        let (rows, prefix, cap, hq, hkv, d) = (2usize, 3usize, 8usize, 16usize, 4usize, 256usize);
        let (meta, _) = meta_device(s, prefix as i32, rows as i32, cap as i32, 1)?;
        let axes = [4i32, 7, 11, 5, 9, 13];
        let positions = s.clone_htod(&axes)?;
        let row = |head: usize, lane: usize| {
            if lane < 32 {
                1.0 + head as f32 * 0.125
            } else if lane < 64 {
                -0.5
            } else {
                2.0
            }
        };
        for axis in [false, true] {
            let suffix = if axis { "_axes" } else { "" };
            let qr = module.load_function(&format!("tcmqa_d256_rope_q{suffix}"))?;
            let kr = module.load_function(&format!("tcmqa_d256_rope_k_scatter{suffix}"))?;
            let vr = module.load_function("tcmqa_d256_v_scatter")?;
            let data = |heads: usize| {
                (0..rows * heads * d)
                    .map(|i| word(row(i / d % heads, i % d)))
                    .collect::<Vec<_>>()
            };
            let mut q = s.clone_htod(&data(hq))?;
            let k = s.clone_htod(&data(hkv))?;
            let v = s.clone_htod(
                &(0..rows * hkv * d)
                    .map(|i| word(6.0 + (i / d) as f32))
                    .collect::<Vec<_>>(),
            )?;
            let mut kc = s.clone_htod(&vec![word(-9.0); hkv * cap * d])?;
            let mut vc = s.clone_htod(&vec![word(-9.0); hkv * cap * d])?;
            let qs = (hq * d) as i32;
            let ks = (hkv * d) as i32;
            let hs = (cap * d) as i32;
            let ds = d as i32;
            unsafe {
                let mut call = s.launch_builder(&qr);
                call.arg(&mut q).arg(&meta);
                if axis {
                    call.arg(&positions);
                }
                call.arg(&qs)
                    .launch(super::super::ops::flat(rows * hq * 32))?;
                let mut call = s.launch_builder(&kr);
                call.arg(&k).arg(&mut kc).arg(&meta);
                if axis {
                    call.arg(&positions);
                }
                call.arg(&ks)
                    .arg(&hs)
                    .arg(&ds)
                    .launch(super::super::ops::flat(rows * hkv * d))?;
                s.launch_builder(&vr)
                    .arg(&v)
                    .arg(&mut vc)
                    .arg(&meta)
                    .arg(&ks)
                    .arg(&hs)
                    .arg(&ds)
                    .launch(super::super::ops::flat(rows * hkv * d))?;
            }
            let q = s.clone_dtoh(&q)?;
            let kc = s.clone_dtoh(&kc)?;
            let vc = s.clone_dtoh(&vc)?;
            for r in 0..rows {
                for h in 0..hq {
                    let base = (r * hq + h) * d;
                    for j in 0..3 {
                        let pos = if axis {
                            axes[3 * r + j] as f32
                        } else {
                            (prefix + r) as f32
                        };
                        let (sn, cs) = (pos / 1.0e7f32.powf(2.0 * j as f32 / 64.0)).sin_cos();
                        let a = row(h, j);
                        let b = row(h, j + 32);
                        for (lane, expected) in
                            [(j, a * cs - b * sn), (32 + j, b * cs + a * sn), (68, 2.0)]
                        {
                            assert_eq!(q[base + lane], word(expected));
                            if h < hkv {
                                let slot = (h * cap + prefix + r) * d + lane;
                                assert_eq!(kc[slot], word(expected));
                                assert_eq!(vc[slot], word(6.0 + (r * hkv + h) as f32));
                            }
                        }
                    }
                }
            }
            assert_eq!(kc[0], word(-9.0));
        }
        Ok(())
    }

    #[test]
    fn new_head_geometry_rejects_old_kv_projection_and_cache_strides() -> Result<()> {
        let spec = FullAttentionSpec {
            hq: 16,
            hkv: 2,
            ..FullAttentionSpec::q38()
        };
        let limits = AttentionLimits {
            max_rows: 37,
            capacity: 8192,
            key_chunk: 256,
            causal: 1,
        };
        let mut next = 1u64 << 40;
        let mut view = |shape, stride| {
            let ptr = next;
            next += 1u64 << 32;
            unsafe { Tensor::<bf16, 3>::new(ptr, shape, stride, 1 << 30) }
        };
        let mut bindings = AttentionBindings {
            compact: None,
            q_gate: view([37, 16, 512], [8192, 512, 1])?,
            k: view([37, 2, 256], [512, 256, 1])?,
            v: view([37, 2, 256], [512, 256, 1])?,
            q: TensorMut(view([37, 16, 256], [4096, 256, 1])?),
            gate: Some(TensorMut(view([37, 16, 256], [4096, 256, 1])?)),
            norm_mode: RmsMode::ZeroCentered,
            core_out: TensorMut(view([37, 16, 256], [4096, 256, 1])?),
            k_cache: TensorMut(view([2, 8192, 256], [8192 * 256, 256, 1])?),
            v_cache: TensorMut(view([2, 8192, 256], [8192 * 256, 256, 1])?),
            q_norm: unsafe { Tensor::new((1u64 << 39) + 0x1000, [256], [1], 512)? },
            k_norm: unsafe { Tensor::new((1u64 << 39) + 0x2000, [256], [1], 512)? },
            causal_mask: unsafe { Tensor::new((1u64 << 39) + 0x3000, [64], [1], 512)? },
            positions: PositionBindings::Linear,
        };
        check_bindings(&bindings, limits, &spec)?;
        bindings.k.stride[0] = 4 * 256;
        assert!(check_bindings(&bindings, limits, &spec).is_err());
        bindings.k.stride[0] = 512;
        bindings.k_cache.0.shape[0] = 4;
        assert!(check_bindings(&bindings, limits, &spec).is_err());
        bindings.k_cache.0.shape[0] = 2;
        bindings.q_gate.stride[0] = 24 * 512;
        assert!(check_bindings(&bindings, limits, &spec).is_err());
        let draft_spec = FullAttentionSpec {
            hq: 8,
            hkv: 2,
            rotary_dim: 256,
            ..spec
        };
        assert_eq!(rotary_query_extent(&spec, 37)?, 37 * 512);
        assert_eq!(
            rotary_query_extent(&FullAttentionSpec::q38(), 37)?,
            37 * 768
        );
        assert_eq!(rotary_query_extent(&draft_spec, 37)?, 37 * 1024);
        assert!(rotary_query_extent(&draft_spec, u32::MAX).is_err());
        bindings.q_gate = view([37, 8, 256], [3072, 256, 1])?;
        bindings.q = TensorMut(view([37, 8, 256], [2048, 256, 1])?);
        bindings.core_out = TensorMut(bindings.q.read());
        bindings.gate = None;
        bindings.norm_mode = RmsMode::Standard;
        draft_spec.validate()?;
        check_bindings(&bindings, limits, &draft_spec)?;
        bindings.q_gate =
            unsafe { Tensor::new(0x1000, [37, 8, 256], [i32::MAX as u64, 256, 1], 1 << 38)? };
        check_bindings(&bindings, limits, &draft_spec)?;
        bindings.q_gate =
            unsafe { Tensor::new(0x1000, [37, 8, 256], [i32::MAX as u64 + 1, 256, 1], 1 << 38)? };
        assert!(check_bindings(&bindings, limits, &draft_spec).is_err());
        bindings.q_gate = view([37, 8, 256], [3072, 256, 1])?;
        bindings.q_gate.stride[1] = 512;
        assert!(check_bindings(&bindings, limits, &draft_spec).is_err());
        Ok(())
    }

    #[test]
    fn signed_flat_query_limit_is_checked_before_allocation() -> Result<()> {
        let spec = FullAttentionSpec::q38();
        let limits = AttentionLimits {
            capacity: 349_536,
            max_rows: 349_525,
            key_chunk: 128,
            causal: 1,
        };
        FullAttentionOps::workspace(&spec, limits)?;
        FullAttentionOps::preprocess_workspace(&spec, limits)?;
        let overflow = AttentionLimits {
            max_rows: 349_526,
            ..limits
        };
        assert!(FullAttentionOps::workspace(&spec, overflow).is_err());
        assert!(FullAttentionOps::preprocess_workspace(&spec, overflow).is_err());
        Ok(())
    }

    /// Deterministic xorshift.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 / 9007199254740992.0 * 2.0 - 1.0) as f32
        }
        fn bf(&mut self) -> bf16 {
            bf16::from_f32(self.next() * 1.5)
        }
    }

    fn meta_device(
        stream: &Arc<CudaStream>,
        prefix: i32,
        valid_rows: i32,
        capacity: i32,
        causal: i32,
    ) -> Result<(CudaSlice<i32>, SeqRef)> {
        let m = SequenceMeta {
            prefix,
            valid_rows,
            key_count: prefix + valid_rows,
            capacity,
            causal,
            reserved: [0; 3],
        };
        m.validate(capacity as u32, valid_rows as u32)?;
        let buffer = stream.clone_htod(&[
            m.prefix,
            m.valid_rows,
            m.key_count,
            m.capacity,
            m.causal,
            0,
            0,
            0,
        ])?;
        let ptr = {
            let (ptr, _hold) = buffer.device_ptr(stream);
            ptr
        };
        Ok((buffer, SeqRef { ptr }))
    }

    struct Inputs<'a> {
        spec: FullAttentionSpec,
        prefix: u32,
        valid_rows: u32,
        capacity: u32,
        q_gate: &'a [bf16],
        k_proj: &'a [bf16],
        v_proj: &'a [bf16],
        q_norm_w: &'a [bf16],
        k_norm_w: &'a [bf16],
        prefix_k: &'a [bf16],
        prefix_v: &'a [bf16],
    }

    /// FP32 reference of the `run` order with bf16 casts after the norm, after RoPE and on P before PV.
    struct Reference {
        spec: FullAttentionSpec,
        prefix: usize,
        valid_rows: usize,
        capacity: usize,
        cache_k: Vec<f32>,
        cache_v: Vec<f32>,
        q: Vec<f32>,
    }

    fn norm(x: &[bf16], w: &[bf16], spec: FullAttentionSpec) -> Vec<f32> {
        let values: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
        let mean = values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32;
        let inv = 1.0 / (mean + spec.rms_eps).sqrt();
        values
            .iter()
            .zip(w)
            .map(|(v, w)| {
                let scaled = if spec.rotary_dim == spec.d {
                    bf16::from_f32(v * inv).to_f32() * w.to_f32()
                } else {
                    v * inv * (1.0 + w.to_f32())
                };
                bf16::from_f32(scaled).to_f32()
            })
            .collect()
    }

    fn rope(x: &mut [f32], pos: u32, spec: FullAttentionSpec) {
        let rotary = spec.rotary_dim as usize;
        let half = rotary / 2;
        let (a, b): (Vec<f32>, Vec<f32>) = (x[..half].to_vec(), x[half..rotary].to_vec());
        for j in 0..half {
            let inv = 1.0 / spec.rope_theta.powf(2.0 * j as f32 / rotary as f32);
            let angle = pos as f32 * inv;
            let (sin, cos) = angle.sin_cos();
            if rotary == spec.d as usize {
                let sin = bf16::from_f32(sin).to_f32();
                let cos = bf16::from_f32(cos).to_f32();
                let mul = |a: f32, b: f32| bf16::from_f32(a * b).to_f32();
                x[j] = bf16::from_f32(mul(a[j], cos) - mul(b[j], sin)).to_f32();
                x[j + half] = bf16::from_f32(mul(b[j], cos) + mul(a[j], sin)).to_f32();
            } else {
                x[j] = bf16::from_f32(a[j] * cos - b[j] * sin).to_f32();
                x[j + half] = bf16::from_f32(b[j] * cos + a[j] * sin).to_f32();
            }
        }
    }

    impl Reference {
        fn new(i: &Inputs<'_>) -> Self {
            let spec = i.spec;
            let full = spec.rotary_dim == spec.d;
            let (d, hq, hkv) = (D as usize, spec.hq as usize, spec.hkv as usize);
            let q_width = if full { d } else { 2 * d };
            let mut q = vec![0f32; i.valid_rows as usize * hq * d];
            for row in 0..i.valid_rows as usize {
                for head in 0..hq {
                    let base = (row * hq + head) * q_width;
                    let mut values = norm(&i.q_gate[base..base + d], i.q_norm_w, spec);
                    rope(&mut values, i.prefix + row as u32, spec);
                    let out = (row * hq + head) * d;
                    q[out..out + d].copy_from_slice(&values);
                }
            }
            let span = i.capacity as usize * d;
            let mut cache_k = vec![0f32; hkv * span];
            let mut cache_v = vec![0f32; hkv * span];
            for kv in 0..hkv {
                for pos in 0..i.prefix as usize {
                    let src = (kv * i.prefix as usize + pos) * d;
                    let dst = kv * span + pos * d;
                    for j in 0..d {
                        cache_k[dst + j] = i.prefix_k[src + j].to_f32();
                        cache_v[dst + j] = i.prefix_v[src + j].to_f32();
                    }
                }
                for row in 0..i.valid_rows as usize {
                    let src = (row * hkv + kv) * d;
                    let mut values = norm(&i.k_proj[src..src + d], i.k_norm_w, spec);
                    rope(&mut values, i.prefix + row as u32, spec);
                    let dst = kv * span + (i.prefix as usize + row) * d;
                    cache_k[dst..dst + d].copy_from_slice(&values);
                    for j in 0..d {
                        cache_v[dst + j] = i.v_proj[src + j].to_f32();
                    }
                }
            }
            Self {
                spec,
                prefix: i.prefix as usize,
                valid_rows: i.valid_rows as usize,
                capacity: i.capacity as usize,
                cache_k,
                cache_v,
                q,
            }
        }

        fn core_out(&self) -> Vec<f32> {
            let spec = self.spec;
            let full = spec.rotary_dim == spec.d;
            let (d, hq) = (D as usize, spec.hq as usize);
            let span = self.capacity * d;
            let mut out = vec![0f32; self.valid_rows * hq * d];
            for row in 0..self.valid_rows {
                let limit = self.prefix + if full { self.valid_rows } else { row + 1 };
                for head in 0..hq {
                    let kv = head / (spec.hq / spec.hkv) as usize;
                    let q = &self.q[(row * hq + head) * d..][..d];
                    let mut scores = vec![0f32; limit];
                    for (pos, score) in scores.iter_mut().enumerate() {
                        let k = &self.cache_k[kv * span + pos * d..][..d];
                        *score = k.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * spec.scale;
                    }
                    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let p: Vec<f32> = scores.iter().map(|v| (v - max).exp()).collect();
                    let den: f32 = p.iter().sum();
                    let mut num = vec![0f32; d];
                    for (pos, pv) in p.iter().enumerate() {
                        let pb = bf16::from_f32(if full { *pv / den } else { *pv }).to_f32();
                        let v = &self.cache_v[kv * span + pos * d..][..d];
                        for (dst, src) in num.iter_mut().zip(v) {
                            *dst = pb.mul_add(*src, *dst);
                        }
                    }
                    let base = (row * hq + head) * d;
                    for j in 0..d {
                        out[base + j] =
                            bf16::from_f32(if full { num[j] } else { num[j] / den }).to_f32();
                    }
                }
            }
            out
        }
    }

    /// One `run_shape` case; `axes: None` is the linear path; `oracle` marks the fp32 reference valid.
    #[derive(Clone, Copy)]
    struct Case<'a> {
        spec: FullAttentionSpec,
        remap: bool,
        graph: bool,
        mutant: bool,
        flash: bool,
        prefix: u32,
        valid_rows: u32,
        max_rows: u32,
        capacity: u32,
        key_chunk: u32,
        axes: Option<&'a CudaSlice<i32>>,
        oracle: bool,
        boundary_probe: Option<bool>,
    }

    /// Everything one run leaves behind for bitwise cross-run comparison.
    struct RunDump {
        gate: Vec<bf16>,
        q: Vec<bf16>,
        core_out: Vec<bf16>,
        k_cache: Vec<bf16>,
        v_cache: Vec<bf16>,
        oracle_mismatches: usize,
        probe: Option<serde_json::Value>,
    }

    /// One `workspace` -> `prepare` -> `run` cycle, checked against the reference at `bf16_chain_bound`.
    fn run_shape(device: &Device, case: Case<'_>) -> Result<RunDump> {
        let Case {
            spec,
            remap,
            graph,
            mutant,
            flash,
            prefix,
            valid_rows,
            max_rows,
            capacity,
            key_chunk,
            axes,
            oracle,
            boundary_probe,
        } = case;
        let full = spec.rotary_dim == spec.d;
        let stream = &device.stream;
        let limits = AttentionLimits {
            max_rows,
            capacity,
            key_chunk,
            causal: u32::from(!full),
        };
        let request = FullAttentionOps::workspace(&spec, limits)?;
        ensure!(request.alignment == 256, "workspace alignment changed");
        let scratch_bytes = usize::try_from(request.bytes)?;

        // Both halves of Q, K and V carry nonzero signal.
        let mut rng = Rng(0x243F_6A88_5A30_8D3D ^ (u64::from(prefix) << 8) ^ u64::from(valid_rows));
        let (d, hq, hkv) = (spec.d as usize, spec.hq as usize, spec.hkv as usize);
        let q_width = if full { d } else { 2 * d };
        let mut q_gate: Vec<bf16> = (0..max_rows as usize * hq * q_width)
            .map(|_| rng.bf())
            .collect();
        let mut k_proj: Vec<bf16> = (0..max_rows as usize * hkv * d).map(|_| rng.bf()).collect();
        let mut v_proj: Vec<bf16> = (0..max_rows as usize * hkv * d).map(|_| rng.bf()).collect();
        let mut q_norm_w: Vec<bf16> = (0..d).map(|_| bf16::from_f32(rng.next() * 0.25)).collect();
        let mut k_norm_w: Vec<bf16> = (0..d).map(|_| bf16::from_f32(rng.next() * 0.25)).collect();
        let mut prefix_k: Vec<bf16> = (0..hkv * prefix as usize * d).map(|_| rng.bf()).collect();
        let mut prefix_v: Vec<bf16> = (0..hkv * prefix as usize * d).map(|_| rng.bf()).collect();

        if remap {
            let pattern = |i: usize| bf16::from_f32(((i % 53) as f32 - 26.0) / 64.0);
            let qhead = |h: usize| {
                if hq == 24 {
                    (h / 6 / 2) * 8 + ((h / 6) % 2) * 4 + (h % 6).min(3)
                } else {
                    h
                }
            };
            let kvhead = |h: usize| if hkv == 4 { h / 2 } else { h };
            for (i, v) in q_gate.iter_mut().enumerate() {
                *v = pattern(
                    i / (hq * q_width) * 19 + qhead(i / q_width % hq) * 37 + i % q_width * 13,
                );
            }
            for (i, v) in k_proj.iter_mut().enumerate() {
                *v = pattern(i / (hkv * d) * 17 + kvhead(i / d % hkv) * 23 + i % d * 7);
            }
            for (i, v) in v_proj.iter_mut().enumerate() {
                *v = pattern(i / (hkv * d) * 29 + kvhead(i / d % hkv) * 31 + i % d * 11);
            }
            for (i, v) in q_norm_w.iter_mut().enumerate() {
                *v = pattern(i * 3);
            }
            for (i, v) in k_norm_w.iter_mut().enumerate() {
                *v = pattern(i * 5);
            }
            for (i, v) in prefix_k.iter_mut().enumerate() {
                *v = pattern(
                    (i / d % prefix as usize) * 17
                        + kvhead(i / (prefix as usize * d)) * 23
                        + i % d * 7,
                );
            }
            for (i, v) in prefix_v.iter_mut().enumerate() {
                *v = pattern(
                    (i / d % prefix as usize) * 29
                        + kvhead(i / (prefix as usize * d)) * 31
                        + i % d * 11,
                );
            }
        }

        if flash {
            k_proj.fill(bf16::ZERO);
            prefix_k.fill(bf16::ZERO);
            let value = |head: usize, dim: usize| {
                let h = if hkv == 4 { head / 2 } else { head };
                bf16::from_f32(
                    if (h + dim).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    } * 2.0f32.powi(((dim * 3 + h * 5) % 7) as i32 - 3),
                )
            };
            for (i, v) in v_proj.iter_mut().enumerate() {
                *v = value(i / d % hkv, i % d);
            }
            for (i, v) in prefix_v.iter_mut().enumerate() {
                *v = value(i / (prefix as usize * d), i % d);
            }
        }

        #[cfg(feature = "rocm")]
        if mutant {
            prefix_k.rotate_left(prefix as usize * d);
        }
        if boundary_probe == Some(true) {
            ensure!(prefix > 0, "boundary control requires a cached key");
            let slot = 128.min(prefix as usize - 1);
            let mut query = norm(&q_gate[..d], &q_norm_w, spec);
            rope(&mut query, prefix, spec);
            for dim in 0..d {
                prefix_k[slot * d + dim] = bf16::from_f32(query[dim] * 8.0);
                prefix_v[slot * d + dim] = bf16::from_f32(4.0 + (dim % 53) as f32 / 53.0);
            }
        }

        // Caches and output are NaN past the visible extent.
        let nan = bf16::from_bits(0x7fc0);
        let mut k_cache = vec![nan; hkv * capacity as usize * d];
        let mut v_cache = vec![nan; hkv * capacity as usize * d];
        for kv in 0..hkv {
            for pos in 0..prefix as usize {
                let src = (kv * prefix as usize + pos) * d;
                let dst = kv * capacity as usize * d + pos * d;
                k_cache[dst..dst + d].copy_from_slice(&prefix_k[src..src + d]);
                v_cache[dst..dst + d].copy_from_slice(&prefix_v[src..src + d]);
            }
        }
        let mask: Vec<u64> = (0..MASK_LEN)
            .map(|r| {
                if full {
                    if r >= valid_rows {
                        0
                    } else if valid_rows == 64 {
                        u64::MAX
                    } else {
                        (1u64 << valid_rows) - 1
                    }
                } else if r < MASK_LEN - 1 {
                    (1u64 << (r + 1)) - 1
                } else {
                    u64::MAX
                }
            })
            .collect();

        let dev_q_gate = stream.clone_htod(&q_gate)?;
        let dev_k = stream.clone_htod(&k_proj)?;
        let dev_v = stream.clone_htod(&v_proj)?;
        let dev_q = stream.alloc_zeros::<bf16>(max_rows as usize * hq * d)?;
        let dev_gate = stream.alloc_zeros::<bf16>(max_rows as usize * hq * d)?;
        let dev_out = stream.clone_htod(&vec![nan; max_rows as usize * hq * d])?;
        #[cfg(feature = "cuda")]
        let mut dev_out = dev_out;
        let dev_k_cache = stream.clone_htod(&k_cache)?;
        let dev_v_cache = stream.clone_htod(&v_cache)?;
        let dev_q_norm = stream.clone_htod(&q_norm_w)?;
        let dev_k_norm = stream.clone_htod(&k_norm_w)?;
        let dev_mask = stream.clone_htod(&mask)?;
        let packed_width = (hq + 2 * hkv) * d;
        let mut packed = vec![bf16::ZERO; max_rows as usize * packed_width];
        if full {
            for row in 0..max_rows as usize {
                let out = &mut packed[row * packed_width..(row + 1) * packed_width];
                out[..hq * d].copy_from_slice(&q_gate[row * hq * d..(row + 1) * hq * d]);
                out[hq * d..(hq + hkv) * d]
                    .copy_from_slice(&k_proj[row * hkv * d..(row + 1) * hkv * d]);
                out[(hq + hkv) * d..].copy_from_slice(&v_proj[row * hkv * d..(row + 1) * hkv * d]);
            }
        }
        let dev_packed = stream.clone_htod(&packed)?;
        let (_metadata, meta_ref) = meta_device(
            stream,
            prefix as i32,
            valid_rows as i32,
            capacity as i32,
            limits.causal as i32,
        )?;
        let scratch = stream.alloc_zeros::<u8>(scratch_bytes)?;
        let (scratch_ptr, _hold) = scratch.device_ptr(stream);

        let bindings = AttentionBindings {
            compact: None,
            q_gate: if full {
                super::super::contracts::view(
                    &dev_packed,
                    stream,
                    0,
                    [max_rows, spec.hq, D],
                    [packed_width as u64, D as u64, 1],
                )?
            } else {
                view(
                    &dev_q_gate,
                    stream,
                    [max_rows, spec.hq, 2 * D],
                    [(spec.hq * 2 * D) as u64, (2 * D) as u64, 1],
                )?
            },
            k: if full {
                super::super::contracts::view(
                    &dev_packed,
                    stream,
                    hq * d,
                    [max_rows, spec.hkv, D],
                    [packed_width as u64, D as u64, 1],
                )?
            } else {
                view(
                    &dev_k,
                    stream,
                    [max_rows, spec.hkv, D],
                    [(spec.hkv * D) as u64, D as u64, 1],
                )?
            },
            v: if full {
                super::super::contracts::view(
                    &dev_packed,
                    stream,
                    (hq + hkv) * d,
                    [max_rows, spec.hkv, D],
                    [packed_width as u64, D as u64, 1],
                )?
            } else {
                view(
                    &dev_v,
                    stream,
                    [max_rows, spec.hkv, D],
                    [(spec.hkv * D) as u64, D as u64, 1],
                )?
            },
            q: TensorMut(view(
                &dev_q,
                stream,
                [max_rows, spec.hq, D],
                [(spec.hq * D) as u64, D as u64, 1],
            )?),
            gate: if full {
                None
            } else {
                Some(TensorMut(view(
                    &dev_gate,
                    stream,
                    [max_rows, spec.hq, D],
                    [(spec.hq * D) as u64, D as u64, 1],
                )?))
            },
            norm_mode: if full {
                RmsMode::Standard
            } else {
                RmsMode::ZeroCentered
            },
            k_cache: TensorMut(view(
                &dev_k_cache,
                stream,
                [spec.hkv, capacity, D],
                [(capacity * D) as u64, D as u64, 1],
            )?),
            v_cache: TensorMut(view(
                &dev_v_cache,
                stream,
                [spec.hkv, capacity, D],
                [(capacity * D) as u64, D as u64, 1],
            )?),
            core_out: TensorMut(view(
                &dev_out,
                stream,
                [max_rows, spec.hq, D],
                [(spec.hq * D) as u64, D as u64, 1],
            )?),
            q_norm: view(&dev_q_norm, stream, [D], [1])?,
            k_norm: view(&dev_k_norm, stream, [D], [1])?,
            causal_mask: view(&dev_mask, stream, [MASK_LEN], [1])?,
            positions: match axes {
                None => PositionBindings::Linear,
                Some(table) => PositionBindings::Axes(view(table, stream, [max_rows, 3], [3, 1])?),
            },
        };
        let common = CommonOpsRef::new(&device.ctx)?;
        let plan = FullAttentionOps::prepare(&device.ctx, &spec, limits, bindings, common)?;
        #[cfg(feature = "cuda")]
        let mut plan = plan;
        #[cfg(feature = "cuda")]
        if mutant {
            let root = std::path::PathBuf::from(
                std::env::var_os("FF_Q38_PROBE_DIR").context("FF_Q38_PROBE_DIR is required")?,
            );
            let module = device
                .ctx
                .load_module(cudarc::nvrtc::Ptx::from_binary(std::fs::read(root.join(
                    format!("tcmqa_d256_global_split_sm{}.cubin", device.info.arch),
                ))?))?;
            Arc::get_mut(&mut plan.kernels)
                .context("geometry fixture unexpectedly shares kernels")?
                .qg_split = module.load_function("tcmqa_d256_qg_split")?;
        }
        #[cfg(feature = "rocm")]
        ensure!(!flash, "HIP external Flash fixture is unsupported");
        #[cfg(feature = "cuda")]
        let mut flash_op = if flash {
            Some(super::super::flash::Flash::new(
                stream.clone(),
                max_rows as usize,
                hq,
                hkv,
                256,
            )?)
        } else {
            None
        };
        device.finish_upload()?;
        let execute = || -> Result<()> {
            #[cfg(feature = "cuda")]
            if let Some(op) = flash_op.as_mut() {
                FullAttentionOps::preprocess(
                    &plan,
                    stream,
                    meta_ref,
                    Scratch {
                        ptr: scratch_ptr,
                        bytes: request.bytes,
                    },
                )?;
                return op.run(
                    &dev_q,
                    hq * d,
                    &dev_k_cache,
                    &dev_v_cache,
                    &mut dev_out,
                    super::super::flash::Shape {
                        rows: valid_rows as usize,
                        start: prefix as usize,
                        q_heads: hq,
                        kv_heads: hkv,
                        capacity: capacity as usize,
                        head_dim: d,
                        causal: true,
                        window_left: None,
                    },
                );
            }
            FullAttentionOps::run(
                &plan,
                stream,
                meta_ref,
                Scratch {
                    ptr: scratch_ptr,
                    bytes: request.bytes,
                },
            )
        };
        #[cfg(feature = "cuda")]
        let mut execute = execute;
        if graph {
            super::super::moe::testing::capture(stream, execute)?.launch()?;
        } else {
            execute()?;
        }
        stream.synchronize()?;

        // The gate split is checked bitwise; the Q path and core_out under `bf16_chain_bound`.
        let gate = stream.clone_dtoh(&dev_gate)?;
        let q_roped = stream.clone_dtoh(&dev_q)?;
        let mut oracle_mismatches = 0;
        for row in 0..if mutant || full {
            0
        } else {
            valid_rows as usize
        } {
            for head in 0..hq {
                let src = (row * hq + head) * 2 * d + d;
                let dst = (row * hq + head) * d;
                oracle_mismatches += gate[dst..dst + d]
                    .iter()
                    .zip(&q_gate[src..src + d])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
        }
        let got = stream.clone_dtoh(&dev_out)?;
        if flash {
            for row in 0..valid_rows as usize {
                for head in 0..hq {
                    for dim in 0..d {
                        let expected = v_proj[(head / (hq / hkv)) * d + dim];
                        oracle_mismatches += usize::from(
                            got[(row * hq + head) * d + dim].to_bits() != expected.to_bits(),
                        );
                    }
                }
            }
        }
        ensure!(
            remap || oracle_mismatches == 0,
            "attention gate split oracle mismatch count={oracle_mismatches}"
        );
        let live = valid_rows as usize * hq * d;
        ensure!(
            got[live..].iter().all(|v| v.is_nan()),
            "rows at or past valid_rows were written (prefix={prefix} valid_rows={valid_rows})"
        );
        if oracle {
            let reference = Reference::new(&Inputs {
                spec,
                prefix,
                valid_rows,
                capacity,
                q_gate: &q_gate,
                k_proj: &k_proj,
                v_proj: &v_proj,
                q_norm_w: &q_norm_w,
                k_norm_w: &k_norm_w,
                prefix_k: &prefix_k,
                prefix_v: &prefix_v,
            });
            let want = reference.core_out();
            let (q_abs, _) = crate::verify::max_abs_rmse(
                "attention_d256.q",
                &q_roped[..reference.q.len()],
                &reference.q,
            )?;
            let q_scale = reference
                .q
                .iter()
                .map(|v| v.abs())
                .fold(0f32, f32::max)
                .max(1e-12);
            let q_rel = q_abs as f32 / q_scale;
            // Full rotary: two RMS rounds, cos/sin, two products and the sum; partial rotary: RMS and RoPE.
            let q_bound = bf16_chain_bound(if full { 6 } else { 2 }, &[d]) as f32;
            eprintln!("P1D_BINDER_Q rel={q_rel:e} bound={q_bound:e}");
            if full || boundary_probe.is_some() || cfg!(feature = "rocm") {
                oracle_mismatches += usize::from(q_rel > q_bound);
            } else {
                ensure!(
                    q_rel <= q_bound,
                    "Q norm + partial RoPE differs: rel={q_rel:e} bound={q_bound:e}"
                );
            }
            let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-12);
            let keys = (prefix + valid_rows) as usize;
            // Full rotary: six rounds on each of Q/K, P and O; partial rotary: two on Q/K, P and O.
            // FP32 reductions: Q/K RMS and QK over D; softmax and PV over visible keys.
            let bound = bf16_chain_bound(if full { 14 } else { 6 }, &[d, d, d, keys, keys]) as f32;
            let (worst, _) =
                crate::verify::max_abs_rmse("attention_d256.core", &got[..want.len()], &want)?;
            let rel = worst as f32 / scale;
            eprintln!(
                "P1D_BINDER prefix={prefix} valid_rows={valid_rows} max_rows={max_rows} \
                 capacity={capacity} key_chunk={key_chunk} segments={} max_parts={} \
                 phase2_smem={} rel={rel:e} bound={bound:e}",
                plan.segments(),
                plan.max_parts(),
                plan.phase2_smem_bytes()
            );
            if full || boundary_probe.is_some() || cfg!(feature = "rocm") {
                ensure!(
                    q_roped[..live]
                        .iter()
                        .chain(&got[..live])
                        .all(|v| v.is_finite()),
                    "nonfinite full rotary attention output"
                );
                oracle_mismatches += usize::from(rel > bound);
            } else {
                ensure!(
                    rel <= bound,
                    "binder output differs from the fp32 reference: rel={rel:e} bound={bound:e} (prefix={prefix} valid_rows={valid_rows})"
                );
            }
        }
        ensure!(
            plan.phase2_smem_bytes() == (2 * plan.max_parts() + PHASE2_THREADS) * 4,
            "phase-2 shared memory sizing changed"
        );
        let actual_k = stream.clone_dtoh(&dev_k_cache)?;
        let actual_v = stream.clone_dtoh(&dev_v_cache)?;
        if full || boundary_probe.is_some() {
            for (actual, initial) in [(&actual_k, &k_cache), (&actual_v, &v_cache)] {
                for head in 0..hkv {
                    let base = head * capacity as usize * d;
                    let prefix_end = base + prefix as usize * d;
                    let live_end = prefix_end + valid_rows as usize * d;
                    oracle_mismatches += actual[base..prefix_end]
                        .iter()
                        .zip(&initial[base..prefix_end])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    ensure!(
                        actual[base..live_end].iter().all(|v| v.is_finite()),
                        "nonfinite visible full rotary KV"
                    );
                    oracle_mismatches += actual[live_end..base + capacity as usize * d]
                        .iter()
                        .filter(|v| !v.is_nan())
                        .count();
                }
            }
        }
        let probe = if boundary_probe.is_some() {
            ensure!(valid_rows == 1, "split probe requires one live query");
            Some(split_probe(
                case,
                &q_roped,
                &got,
                (&actual_k, &actual_v),
                (plan.ws, &stream.clone_dtoh(&scratch)?),
            )?)
        } else {
            None
        };
        Ok(RunDump {
            gate,
            q: q_roped,
            core_out: got,
            k_cache: actual_k,
            v_cache: actual_v,
            oracle_mismatches,
            probe,
        })
    }

    fn split_probe(
        case: Case<'_>,
        query: &[bf16],
        output: &[bf16],
        caches: (&[bf16], &[bf16]),
        partials: (AttentionWorkspace, &[u8]),
    ) -> Result<serde_json::Value> {
        let (ws, bytes) = partials;
        let (hq, hkv, d) = (case.spec.hq as usize, case.spec.hkv as usize, D as usize);
        let keys = case.prefix as usize + 1;
        let active = keys.div_ceil(case.key_chunk as usize);
        let read = |offset: u64, index: usize| -> Result<f64> {
            let start = offset as usize + index * 4;
            let value = f32::from_le_bytes(bytes[start..start + 4].try_into()?);
            ensure!(value.is_finite(), "nonfinite attention partial");
            Ok(f64::from(value))
        };
        let mut oracle = Vec::with_capacity(hq * d);
        let mut oracle_lse = Vec::with_capacity(hq);
        let mut lse = Vec::with_capacity(hq);
        for head in 0..hq {
            let kv = head / (hq / hkv);
            let q = &query[head * d..][..d];
            let scores: Vec<f64> = (0..keys)
                .map(|pos| {
                    let base = (kv * case.capacity as usize + pos) * d;
                    caches.0[base..base + d]
                        .iter()
                        .zip(q)
                        .map(|(k, q)| f64::from(k.to_f32()) * f64::from(q.to_f32()))
                        .sum::<f64>()
                        * f64::from(case.spec.scale)
                })
                .collect();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let probabilities: Vec<f64> = scores.iter().map(|s| (s - maximum).exp()).collect();
            let denominator = probabilities.iter().sum::<f64>();
            oracle_lse.push(maximum + denominator.ln());
            let mut value = vec![0.0; d];
            for (pos, probability) in probabilities.iter().enumerate() {
                let base = (kv * case.capacity as usize + pos) * d;
                for (value, v) in value.iter_mut().zip(&caches.1[base..base + d]) {
                    *value += probability * f64::from(v.to_f32()) / denominator;
                }
            }
            oracle.extend(value);
            let indices = (0..active).map(|part| {
                ((kv * ws.max_parts as usize + part) * (hq / hkv) + head % (hq / hkv))
                    * ws.segment_rows as usize
            });
            let statistics = indices
                .map(|index| Ok((read(ws.p_max, index)?, read(ws.p_sum, index)?)))
                .collect::<Result<Vec<_>>>()?;
            let maximum = statistics
                .iter()
                .map(|v| v.0)
                .fold(f64::NEG_INFINITY, f64::max);
            lse.push(
                maximum
                    + statistics
                        .iter()
                        .map(|(m, s)| s * (m - maximum).exp())
                        .sum::<f64>()
                        .ln(),
            );
        }
        let output: Vec<f64> = output[..hq * d]
            .iter()
            .map(|v| f64::from(v.to_f32()))
            .collect();
        let q_bits: Vec<u16> = query[..hq * d].iter().map(|v| v.to_bits()).collect();
        let mut kv_bits = Vec::with_capacity(hkv * d * 2);
        for cache in [caches.0, caches.1] {
            for head in 0..hkv {
                let start = (head * case.capacity as usize + case.prefix as usize) * d;
                kv_bits.extend(cache[start..start + d].iter().map(|v| v.to_bits()));
            }
        }
        let (output_error, _) =
            crate::verify::max_abs_rmse("attention_d256.split.output", &output, &oracle)?;
        let (lse_error, _) =
            crate::verify::max_abs_rmse("attention_d256.split.lse", &lse, &oracle_lse)?;
        Ok(serde_json::json!({
            "hq":hq,"hkv":hkv,"keys":keys,"capacity":case.capacity,
            "max_rows":case.max_rows,"graph":case.graph,"control":case.boundary_probe,
            "key_chunk":case.key_chunk,"pmax":ws.max_parts,"active_ctas":active*hkv,
            "workspace_bytes":ws.bytes,"output":output,"lse":lse,"q_bits":q_bits,"kv_bits":kv_bits,
            "output_error":output_error,"lse_error":lse_error,
            "oracle_output":oracle,"oracle_lse":oracle_lse
        }))
    }

    #[test]
    #[ignore = "requires GPU window and FF_Q38_OPREF_DUMP"]
    fn decode_key_split_gpu() -> Result<()> {
        let lengths: Vec<u32> = [127, 128, 129, 255, 256, 257, 4096, 16320]
            .into_iter()
            .chain(1025..1280)
            .collect();
        check_decode_key_split(&lengths, &[(24, 4), (16, 2), (8, 2)])
    }

    #[test]
    #[ignore = "requires GPU window and FF_Q38_OPREF_DUMP; boundary/production sanitizer cases"]
    fn decode_key_split_bounds_gpu() -> Result<()> {
        check_decode_key_split(&[127, 128, 129, 255, 256, 257, 1025, 16320], &[(16, 2)])
    }

    fn check_decode_key_split(lengths: &[u32], geometries: &[(u32, u32)]) -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let directory = std::path::PathBuf::from(std::env::var("FF_Q38_OPREF_DUMP")?);
        std::fs::create_dir_all(&directory)?;
        let device = Device::new(0)?;
        let mut records = Vec::new();
        let mut defects = 0;
        for &(hq, hkv) in geometries {
            let spec = FullAttentionSpec {
                hq,
                hkv,
                rotary_dim: if hq == 8 { 256 } else { 64 },
                ..FullAttentionSpec::q38()
            };
            for &keys in lengths {
                let capacity = (keys + 32).next_multiple_of(32);
                let base = Case {
                    spec,
                    remap: true,
                    graph: false,
                    mutant: false,
                    flash: false,
                    prefix: keys - 1,
                    valid_rows: 1,
                    max_rows: 1,
                    capacity,
                    key_chunk: FullAttentionOps::decode_key_chunk(
                        &device.ctx,
                        &spec,
                        capacity,
                        false,
                    )?,
                    axes: None,
                    oracle: true,
                    boundary_probe: Some(false),
                };
                let expected = run_shape(&device, base)?;
                defects += expected.oracle_mismatches;
                records.push(
                    expected
                        .probe
                        .as_ref()
                        .context("split probe absent")?
                        .clone(),
                );
                for (max_rows, graph) in [(8, false), (1, true), (1, false)] {
                    let actual = run_shape(
                        &device,
                        Case {
                            max_rows,
                            graph,
                            ..base
                        },
                    )?;
                    defects += actual.oracle_mismatches;
                    for (a, b) in [
                        (&actual.q, &expected.q),
                        (&actual.k_cache, &expected.k_cache),
                        (&actual.v_cache, &expected.v_cache),
                    ] {
                        defects += a
                            .iter()
                            .zip(b)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                    }
                    if max_rows == 1 {
                        defects += actual
                            .core_out
                            .iter()
                            .zip(&expected.core_out)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                    }
                    records.push(actual.probe.context("split probe absent")?);
                }
                if [129, 257, 1025].contains(&keys) {
                    let control = run_shape(
                        &device,
                        Case {
                            boundary_probe: Some(true),
                            ..base
                        },
                    )?;
                    defects += control.oracle_mismatches;
                    defects += usize::from(
                        control
                            .core_out
                            .iter()
                            .zip(&expected.core_out)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    );
                    records.push(control.probe.context("control probe absent")?);
                }
            }
        }
        std::fs::write(
            directory.join("decode-key-split.json"),
            serde_json::to_vec(&records)?,
        )?;
        println!(
            "{} decode_key_split cells={} arch={} repeats=3 defects={defects}",
            if defects == 0 { "PASS" } else { "DEFECT" },
            records.len(),
            device.info.arch
        );
        ensure!(
            defects == 0,
            "DEFECT split attention identity/oracle/control"
        );
        Ok(())
    }

    fn geometry_mismatches(a: &RunDump, b: &RunDump, valid: u32, capacity: u32) -> Result<usize> {
        let mut mismatches = 0;
        for (a, b) in [(&a.q, &b.q), (&a.gate, &b.gate), (&a.core_out, &b.core_out)] {
            for row in 0..valid as usize {
                for head in 0..16 {
                    let reference = head / 8 * 12 + head % 8 / 4 * 6 + head % 4;
                    for dim in 0..256 {
                        let x = a[(row * 16 + head) * 256 + dim];
                        let y = b[(row * 24 + reference) * 256 + dim];
                        ensure!(
                            x.is_finite() && y.is_finite(),
                            "nonfinite attention geometry fixture"
                        );
                        mismatches += usize::from(x.to_bits() != y.to_bits());
                    }
                }
            }
        }
        for (a, b) in [(&a.k_cache, &b.k_cache), (&a.v_cache, &b.v_cache)] {
            for head in 0..2 {
                for position in 0..23 + valid as usize {
                    for dim in 0..256 {
                        let x = a[(head * capacity as usize + position) * 256 + dim];
                        let y = b[(head * 2 * capacity as usize + position) * 256 + dim];
                        ensure!(
                            x.is_finite() && y.is_finite(),
                            "nonfinite attention cache fixture"
                        );
                        mismatches += usize::from(x.to_bits() != y.to_bits());
                    }
                }
            }
        }
        Ok(mismatches)
    }

    #[test]
    #[ignore = "requires a GPU window acknowledged by FF_Q38_GPU_WINDOW"]
    fn full_rotary_plain_attention_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let spec = FullAttentionSpec {
            hq: 8,
            hkv: 2,
            d: 256,
            rotary_dim: 256,
            scale: 1.0 / 16.0,
            rms_eps: 1e-6,
            rope_theta: 1e7,
        };
        let device = Device::new(0)?;
        let mut defects = 0;
        let mut cases = 0;
        for (max_rows, valid_rows) in [(15, 15), (64, 15), (64, 64)] {
            let axes: Vec<i32> = (0..max_rows as i32).flat_map(|r| [257 + r; 3]).collect();
            let axes = device.stream.clone_htod(&axes)?;
            let base = Case {
                spec,
                remap: true,
                graph: false,
                mutant: false,
                flash: false,
                boundary_probe: None,
                prefix: 257,
                valid_rows,
                max_rows,
                capacity: 512,
                key_chunk: 32,
                axes: None,
                oracle: true,
            };
            let eager = run_shape(&device, base)?;
            defects += eager.oracle_mismatches;
            for graph in [false, true] {
                let actual = run_shape(
                    &device,
                    Case {
                        graph,
                        axes: Some(&axes),
                        ..base
                    },
                )?;
                let mut mismatches = actual.oracle_mismatches;
                for (a, b) in [
                    (&actual.q, &eager.q),
                    (&actual.core_out, &eager.core_out),
                    (&actual.k_cache, &eager.k_cache),
                    (&actual.v_cache, &eager.v_cache),
                ] {
                    mismatches += a
                        .iter()
                        .zip(b)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
                println!(
                    "FULL_ROTARY_ATTENTION qkv_layout=[{max_rows},3072] q=[{max_rows},8,256] kv=[2,512,256] valid={valid_rows} prefix=257 graph={graph} mismatches={mismatches} {}",
                    if mismatches == 0 { "PASS" } else { "DEFECT" }
                );
                cases += 1;
                defects += mismatches;
            }
        }
        println!(
            "FULL_ROTARY_ATTENTION_SUMMARY cases={cases} defects={defects} {}",
            if defects == 0 { "PASS" } else { "DEFECT" }
        );
        ensure!(defects == 0, "full rotary attention defects={defects}");
        Ok(())
    }

    #[cfg(feature = "rocm")]
    #[test]
    #[ignore = "requires HIP GPU lease and FF_Q38_GPU_WINDOW=granted"]
    fn hip_hd256_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let model = crate::model_spec::ModelSpec::minicpm(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/minicpm-config.json"
            )))?,
            &serde_json::json!({"eos_token_id": [248044, 248046]}),
        )?;
        let qwen = crate::model_spec::ModelSpec::qwen(
            &serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?,
            &serde_json::json!({}),
        )?;
        for model in [model, qwen] {
            let spec = FullAttentionSpec::from_model(&model)?;
            ensure!(
                matches!((spec.hq, spec.hkv), (16, 2) | (24, 4)) && spec.d == 256,
                "fixture geometry"
            );
            let mut cases = 0;
            let mut defects = 0;
            for (rows, valid, prefix) in [
                (1, 1, 257),
                (3, 3, 23),
                (17, 17, 127),
                (37, 33, 263),
                (65, 65, 23),
                (129, 127, 257),
            ] {
                for chunk in [128, 256] {
                    let base = Case {
                        spec,
                        remap: true,
                        graph: false,
                        mutant: false,
                        flash: false,
                        prefix,
                        valid_rows: valid,
                        max_rows: rows,
                        capacity: 4096,
                        key_chunk: chunk,
                        axes: None,
                        oracle: true,
                        boundary_probe: None,
                    };
                    let reference = run_shape(&device, base)?;
                    let graph = run_shape(
                        &device,
                        Case {
                            graph: true,
                            ..base
                        },
                    )?;
                    let mismatches = reference
                        .core_out
                        .iter()
                        .zip(&graph.core_out)
                        .chain(reference.q.iter().zip(&graph.q))
                        .chain(reference.k_cache.iter().zip(&graph.k_cache))
                        .chain(reference.v_cache.iter().zip(&graph.v_cache))
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    let bad = reference.oracle_mismatches + graph.oracle_mismatches + mismatches;
                    println!(
                        "HIP_HD256 rows={rows} valid={valid} prefix={prefix} key_chunk={chunk} mismatches={bad}"
                    );
                    cases += 2;
                    defects += usize::from(bad != 0);
                    let positions: Vec<i32> = (0..rows)
                        .flat_map(|row| [prefix as i32 + row as i32; 3])
                        .collect();
                    let positions = device.stream.clone_htod(&positions)?;
                    for captured in [false, true] {
                        let axes = run_shape(
                            &device,
                            Case {
                                axes: Some(&positions),
                                graph: captured,
                                ..base
                            },
                        )?;
                        let mismatch = reference
                            .core_out
                            .iter()
                            .zip(&axes.core_out)
                            .chain(reference.q.iter().zip(&axes.q))
                            .chain(reference.k_cache.iter().zip(&axes.k_cache))
                            .chain(reference.v_cache.iter().zip(&axes.v_cache))
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        println!(
                            "HIP_HD256_AXES rows={rows} valid={valid} prefix={prefix} key_chunk={chunk} graph={captured} mismatches={mismatch}"
                        );
                        cases += 1;
                        defects += usize::from(mismatch != 0 || axes.oracle_mismatches != 0);
                    }
                    if rows == 3 && chunk == 128 {
                        let mutant = run_shape(
                            &device,
                            Case {
                                mutant: true,
                                oracle: false,
                                ..base
                            },
                        )?;
                        let differences = reference
                            .core_out
                            .iter()
                            .zip(&mutant.core_out)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        ensure!(differences > 0, "HD256 cached K-head swap control escaped");
                        println!(
                            "PASS HIP_HD256_CONTROL swapped_cached_k_heads differences={differences}"
                        );
                    }
                }
            }
            println!(
                "HIP_HD256_SUMMARY hq={} hkv={} cases={cases} defects={defects}",
                spec.hq, spec.hkv
            );
            ensure!(defects == 0, "HD256 defects={defects}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU window and FF_Q38_PROBE_DIR/tcmqa_d256_global_split_sm{86,89}.cubin required"]
    fn mixer_geometry_attention_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let model = crate::model_spec::ModelSpec::minicpm(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/minicpm-config.json"
            )))?,
            &serde_json::json!({"eos_token_id": [248044, 248046]}),
        )?;
        let spec = FullAttentionSpec::from_model(&model)?;
        let mut defects = 0;
        let mut cases = 0;
        for (rows, valid) in [
            (1, 1),
            (2, 2),
            (5, 5),
            (8, 8),
            (37, 37),
            (64, 37),
            (512, 512),
            (512, 509),
            (4096, 4096),
        ] {
            let axes: Vec<i32> = (0..rows as i32)
                .flat_map(|r| [23 + r, 23 + 2 * r, 30 + 3 * r])
                .collect();
            let axes = device.stream.clone_htod(&axes)?;
            for positions in [None, Some(&axes)] {
                for graph in [false, true] {
                    for flash in [false, true] {
                        let base = Case {
                            spec,
                            remap: true,
                            graph,
                            flash,
                            boundary_probe: None,
                            mutant: false,
                            prefix: 23,
                            valid_rows: valid,
                            max_rows: rows,
                            capacity: 8192,
                            key_chunk: 256,
                            axes: positions,
                            oracle: false,
                        };
                        let reference = run_shape(
                            &device,
                            Case {
                                spec: FullAttentionSpec::q38(),
                                ..base
                            },
                        )?;
                        ensure!(
                            reference.oracle_mismatches == 0,
                            "attention reference oracle mismatches={}",
                            reference.oracle_mismatches
                        );
                        let candidate = run_shape(&device, base)?;
                        let mismatches = geometry_mismatches(&candidate, &reference, valid, 8192)?
                            + candidate.oracle_mismatches;
                        println!(
                            "ATTENTION_GEOMETRY rows={rows} valid={valid} prefix=23 axes={} graph={graph} flash={flash} mismatches={mismatches} {}",
                            positions.is_some(),
                            if mismatches == 0 { "PASS" } else { "DEFECT" }
                        );
                        defects += usize::from(mismatches != 0);
                        cases += 1;
                    }
                }
            }
        }
        let base = Case {
            spec,
            remap: true,
            graph: false,
            flash: false,
            boundary_probe: None,
            mutant: false,
            prefix: 23,
            valid_rows: 8,
            max_rows: 8,
            capacity: 8192,
            key_chunk: 256,
            axes: None,
            oracle: false,
        };
        let reference = run_shape(
            &device,
            Case {
                spec: FullAttentionSpec::q38(),
                ..base
            },
        )?;
        let mutant = run_shape(
            &device,
            Case {
                mutant: true,
                ..base
            },
        )?;
        let mismatches = geometry_mismatches(&mutant, &reference, 8, 8192)?;
        ensure!(
            mismatches > 0,
            "global Q/gate split mutant was not detected"
        );
        println!("ATTENTION_GLOBAL_SPLIT_MUTANT PASS mismatches={mismatches}");
        println!("ATTENTION_GEOMETRY_SUMMARY cases={cases} defects={defects}");
        ensure!(defects == 0, "ATTENTION_GEOMETRY DEFECT cases={defects}");
        Ok(())
    }

    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
    fn binder_matches_the_fp32_reference() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let ordinal: usize = std::env::var("FF_Q38_GPU_ORDINAL")
            .unwrap_or_else(|_| "0".into())
            .parse()?;
        let device = Device::new(ordinal)?;
        // Two segments: partials and merge.
        run_shape(&device, case(None, true))?;
        // 17 live rows of max_rows 64: the graph-replay shape.
        run_shape(
            &device,
            Case {
                prefix: 0,
                valid_rows: 17,
                max_rows: 64,
                capacity: 1024,
                key_chunk: 64,
                ..case(None, true)
            },
        )?;

        // T = H = W = physical Axes must be bit-identical to Linear; a shifted table must change the output.
        fn case<'a>(axes: Option<&'a CudaSlice<i32>>, oracle: bool) -> Case<'a> {
            Case {
                spec: FullAttentionSpec::q38(),
                remap: false,
                graph: false,
                mutant: false,
                flash: false,
                boundary_probe: None,
                prefix: 33,
                valid_rows: 65,
                max_rows: 65,
                capacity: 256,
                key_chunk: 32,
                axes,
                oracle,
            }
        }
        let linear = run_shape(&device, case(None, true))?;
        let degenerate: Vec<i32> = (0..65).flat_map(|r| [33 + r, 33 + r, 33 + r]).collect();
        let degenerate = device.stream.clone_htod(&degenerate)?;
        let axes = run_shape(&device, case(Some(&degenerate), true))?;
        for (name, a, b) in [
            ("q", &linear.q, &axes.q),
            ("core_out", &linear.core_out, &axes.core_out),
            ("k_cache", &linear.k_cache, &axes.k_cache),
            ("v_cache", &linear.v_cache, &axes.v_cache),
            ("gate", &linear.gate, &axes.gate),
        ] {
            ensure!(
                a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "degenerate axes changed {name}: the pure-text path must be bit-identical"
            );
        }
        eprintln!(
            "P1D_BINDER_AXES degenerate=bitwise_identical over q/core_out/k_cache/v_cache/gate"
        );

        // W = physical + 7 has no fp32 oracle.
        let shifted: Vec<i32> = (0..65).flat_map(|r| [33 + r, 33 + r, 40 + r]).collect();
        let shifted = device.stream.clone_htod(&shifted)?;
        let moved = run_shape(&device, case(Some(&shifted), false))?;
        ensure!(
            moved
                .core_out
                .iter()
                .zip(&linear.core_out)
                .any(|(x, y)| x.to_bits() != y.to_bits()),
            "a non-degenerate axes table changed nothing: the table is not read"
        );
        eprintln!("P1D_BINDER_AXES non-degenerate=differs (control)");
        eprintln!(
            "P1D_BINDER_PROBE ok=true shapes=2 axes=degenerate+control norm=common_rms ordinal={ordinal}"
        );
        Ok(())
    }

    #[test]
    fn bidirectional_rejects_multi_segment_rows() -> Result<()> {
        let spec = FullAttentionSpec::q38();
        let ok_64 = AttentionLimits {
            max_rows: 64,
            capacity: 256,
            key_chunk: 32,
            causal: 0,
        };
        FullAttentionOps::workspace(&spec, ok_64)?;
        FullAttentionOps::preprocess_workspace(&spec, ok_64)?;
        let bad_65 = AttentionLimits {
            max_rows: 65,
            ..ok_64
        };
        assert!(FullAttentionOps::workspace(&spec, bad_65).is_err());
        assert!(FullAttentionOps::preprocess_workspace(&spec, bad_65).is_err());
        let bad_128 = AttentionLimits {
            max_rows: 128,
            ..ok_64
        };
        assert!(FullAttentionOps::workspace(&spec, bad_128).is_err());
        let causal_65 = AttentionLimits {
            causal: 1,
            ..bad_65
        };
        FullAttentionOps::workspace(&spec, causal_65)?;
        Ok(())
    }

    #[test]
    fn select_decode_key_chunk_respects_phase2_smem_across_architectures() -> Result<()> {
        for (optin, sms, resident, hkv) in [
            (65_536u64, 96u64, 1u64, 4u64),
            (101_376, 48, 1, 4),
            (101_376, 128, 1, 4),
            (101_376, 170, 1, 4),
            (166_912, 108, 2, 4),
            (232_448, 132, 3, 4),
        ] {
            let wave = (sms * resident / hkv).max(1);
            for cap in [4_096u32, 32_768, 131_072, 2_097_152, 4_194_304, 8_388_607] {
                let chunk = select_decode_key_chunk(cap, wave, optin)?;
                assert!(chunk >= KT && chunk.is_multiple_of(KT) && chunk <= cap);
                let max_parts = u64::from(cap.div_ceil(chunk));
                let phase2_smem = (2 * max_parts + u64::from(PHASE2_THREADS)) * 4;
                assert!(
                    phase2_smem <= optin,
                    "cap={cap} optin={optin} chunk={chunk} phase2_smem={phase2_smem}"
                );
                let spec = FullAttentionSpec::q38();
                let ws_chunk = FullAttentionOps::workspace(
                    &spec,
                    AttentionLimits {
                        max_rows: 1,
                        capacity: cap,
                        key_chunk: chunk,
                        causal: 1,
                    },
                )?;
                let ws_decode = FullAttentionOps::decode_workspace(&spec, 1, cap)?;
                assert!(ws_chunk.bytes <= ws_decode.bytes);
            }
        }
        assert!(select_decode_key_chunk(31, 32, 101_376).is_err());
        assert!(select_decode_key_chunk(8_388_608, 32, 101_376).is_err());
        Ok(())
    }

    #[test]
    fn aliasing_guards_reject_overlaps_and_allow_packed_qkv_and_exact_q_out() -> Result<()> {
        let spec = FullAttentionSpec {
            hq: 8,
            hkv: 2,
            rotary_dim: 256,
            ..FullAttentionSpec::q38()
        };
        let limits = AttentionLimits {
            max_rows: 16,
            capacity: 256,
            key_chunk: 64,
            causal: 1,
        };
        let packed_base = 0x1_0000_0000u64;
        let q_ptr = 0x2_0000_0000u64;
        let mk = |ptr: u64, shape: [u32; 3], stride: [u64; 3], span: u64| unsafe {
            Tensor::<bf16, 3>::new(ptr, shape, stride, span)
        };
        let base_bindings = || -> Result<AttentionBindings> {
            let q_view = mk(q_ptr, [16, 8, 256], [2048, 256, 1], 1 << 20)?;
            Ok(AttentionBindings {
                compact: None,
                q_gate: mk(packed_base, [16, 8, 256], [3072, 256, 1], 1 << 20)?,
                k: mk(
                    packed_base + 2048 * 2,
                    [16, 2, 256],
                    [3072, 256, 1],
                    1 << 20,
                )?,
                v: mk(
                    packed_base + 2560 * 2,
                    [16, 2, 256],
                    [3072, 256, 1],
                    1 << 20,
                )?,
                q: TensorMut(q_view),
                gate: None,
                norm_mode: RmsMode::Standard,
                core_out: TensorMut(q_view),
                k_cache: TensorMut(mk(
                    0x3_0000_0000,
                    [2, 256, 256],
                    [256 * 256, 256, 1],
                    1 << 20,
                )?),
                v_cache: TensorMut(mk(
                    0x4_0000_0000,
                    [2, 256, 256],
                    [256 * 256, 256, 1],
                    1 << 20,
                )?),
                q_norm: unsafe { Tensor::new(0x5_0000_0000, [256], [1], 512)? },
                k_norm: unsafe { Tensor::new(0x5_0000_1000, [256], [1], 512)? },
                causal_mask: unsafe { Tensor::new(0x5_0000_2000, [64], [1], 512)? },
                positions: PositionBindings::Axes(unsafe {
                    Tensor::new(0x5_0000_3000, [16, 3], [3, 1], 512)?
                }),
            })
        };
        let valid = base_bindings()?;
        check_bindings(&valid, limits, &spec)?;
        assert!(can_bypass_qg_split(&valid));
        check_runtime_aliasing(&valid, limits, &spec, 0x6_0000_0000, 0x7_0000_0000, 1 << 20)?;

        // Partial overlap between q and core_out must be rejected.
        let mut partial = base_bindings()?;
        partial.core_out = TensorMut(mk(q_ptr + 256, [16, 8, 256], [2048, 256, 1], 1 << 20)?);
        assert!(check_bindings(&partial, limits, &spec).is_err());

        // k_cache overlapping v_cache must be rejected.
        let mut kv_alias = base_bindings()?;
        kv_alias.v_cache = TensorMut(kv_alias.k_cache.read());
        assert!(check_bindings(&kv_alias, limits, &spec).is_err());

        // q overlapping positions table must be rejected.
        let mut pos_overlap = base_bindings()?;
        pos_overlap.positions =
            PositionBindings::Axes(unsafe { Tensor::new(q_ptr, [16, 3], [3, 1], 512)? });
        assert!(check_bindings(&pos_overlap, limits, &spec).is_err());

        // Runtime meta/scratch overlap mutants must be rejected.
        assert!(
            check_runtime_aliasing(&valid, limits, &spec, 0x7_0000_0000, 0x7_0000_0000, 1 << 20)
                .is_err()
        );
        assert!(
            check_runtime_aliasing(&valid, limits, &spec, q_ptr, 0x7_0000_0000, 1 << 20).is_err()
        );
        assert!(
            check_runtime_aliasing(&valid, limits, &spec, 0x6_0000_0000, 0x3_0000_0000, 1 << 20)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn single_row_workspace_compaction_matches_one_row_partials() -> Result<()> {
        let spec = FullAttentionSpec::q38();
        let limits = AttentionLimits {
            max_rows: 16,
            capacity: 32_768,
            key_chunk: 128,
            causal: 1,
        };
        let multi = AttentionWorkspace::new(&spec, 16, limits.capacity, limits.key_chunk)?;
        let compact = single_row_workspace(&spec, limits, multi)?;
        let prep = FullAttentionOps::preprocess_workspace(&spec, limits)?;
        assert_eq!(compact.segment_rows, 1);
        assert_eq!(multi.bytes, 101_482_496);
        assert_eq!(compact.bytes, 6_373_376);
        assert_eq!(compact.bytes - compact.k_norm, prep.bytes);
        assert_eq!(compact.p_sum % 256, 0);
        assert_eq!(compact.p_out % 256, 0);
        assert_eq!(compact.k_norm % 256, 0);
        Ok(())
    }

    #[test]
    fn rotary_query_extent_matches_exact_q_rotary_pairs() -> Result<()> {
        assert_eq!(
            rotary_query_extent(&FullAttentionSpec::q38(), 16)?,
            16 * 768
        );
        let q16_kv4 = FullAttentionSpec {
            hq: 16,
            hkv: 4,
            ..FullAttentionSpec::q38()
        };
        assert_eq!(rotary_query_extent(&q16_kv4, 64)?, 64 * 512);
        let draft = FullAttentionSpec {
            hq: 8,
            hkv: 2,
            rotary_dim: 256,
            ..FullAttentionSpec::q38()
        };
        assert_eq!(rotary_query_extent(&draft, 15)?, 15 * 1024);
        assert!(rotary_query_extent(&draft, u32::MAX).is_err());
        Ok(())
    }
}
