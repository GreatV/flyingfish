//! Vision binder: 2D RoPE + MHA attention (head_dim 72) and the merger (LayerNorm + two biased BF16 linears + exact GELU).
//!
//! Layouts, all head-major over rows:
//!
//! | view | shape | semantics |
//! |---|---|---|
//! | `q_in`, `k_in` | `[16, rows, 72]` | real rows only, pre-RoPE |
//! | `q_rot`, `k_rot` | `[16, rows, 72]` | scratch; rotated Q, rotated K real rows |
//! | `k_pad` | `[16, krows, 72]` | attention K, shared with `k_rot` when every image is tile-aligned |
//! | `v` | `[16, krows, 72]` | image-padded V (no RoPE); caller-owned |
//! | `o` | `[rows, 16, 72]` | token-major — the following projection's `[rows, 1152]` |
//!
//! Image `b`'s keys occupy `[kb[b], kb[b] + n_b)` rounded up to a KT = 64 tile with `kb[b] % 64 == 0`;
//! padded rows of `k_pad` and `v` are never read from global memory.
//!
//! The merger requires merge-grouped packed patch order (2×2 blocks contiguous).

use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::dense_layout;
use crate::backend::gpu::contracts::no_overlap;
use crate::backend::gpu::contracts::spans_disjoint;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::{
    CommonOpsRef, Fp16Fault, GeluMode, begin_fp16_batch, fp16_fault, fp16_fault_enabled,
    run_fp16_fault,
};
use crate::backend::gpu::ops::linear::LinearBiasMode;
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::plan::op_contract::WorkspaceReq;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

pub(crate) const HQ: u32 = 16;
pub(crate) const D: u32 = 72;
/// Query rows per attention CTA and the key tile, from `kVisionTileSpec` in `kernels/attention/vision_attn.cu`.
const MT: u32 = 64;
const KT: u32 = 64;
const ATTN_THREADS: u32 = 128;
/// Threads per window-attention CTA, one per (window, head, query row).
const WINDOW_THREADS: u32 = 128;
const ROPE_THREADS: u32 = 256;
const MERGE: u32 = 2;
const HIDDEN: u32 = 1152;
const MERGER_FC1: u32 = HIDDEN * MERGE * MERGE;
const MERGER_FC2: u32 = 5120;
pub(crate) const LN_EPS: f32 = 1e-6;
/// Biased linears accumulate in FP32, add bias, then round once to BF16.
const BIAS_MODE: LinearBiasMode = LinearBiasMode::BeforeOutputRound;
const WS_ALIGN: u64 = 256;

/// LayerNorm placement relative to the merge grouping of a vision merger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MergerNorm {
    /// Normalize each patch row before grouping.
    PerPatch,
    /// Group rows, then normalize the grouped row.
    Grouped,
}

/// The declared vision-tower shape; `validate` rejects any shape the compiled kernels do not implement.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VisionSpec {
    pub hq: u32,
    pub d: u32,
    pub hidden: u32,
    pub merger_fc1: u32,
    pub merger_fc2: u32,
    pub merge: u32,
    pub merger_norm: MergerNorm,
    pub rope: bool,
    pub ln_eps: f32,
}

impl VisionSpec {
    pub const fn q38() -> Self {
        Self {
            hq: 16,
            d: 72,
            hidden: HIDDEN,
            merger_fc1: MERGER_FC1,
            merger_fc2: MERGER_FC2,
            merge: MERGE,
            merger_norm: MergerNorm::PerPatch,
            rope: true,
            ln_eps: LN_EPS,
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.hq == HQ && self.d == D && (!self.rope || self.merge == MERGE),
            "unsupported vision attention geometry"
        );
        ensure!(
            self.hidden > 0
                && self.merger_fc1 > 0
                && self.merger_fc1 <= i32::MAX as u32
                && self.merger_fc2 > 0
                && self.merger_fc2 <= i32::MAX as u32
                && self.merge > 0
                && self.ln_eps == LN_EPS,
            "unsupported vision merger geometry"
        );
        let merge_area = self
            .merge
            .checked_mul(self.merge)
            .context("vision merge area overflow")?;
        let covered = self
            .hidden
            .checked_mul(merge_area)
            .context("vision merger width overflow")?;
        ensure!(
            self.merger_fc1 == covered,
            "vision merger width does not cover one merge block"
        );
        Ok(())
    }
}

/// One image's patch grid, in patches (`image_grid_thw`'s `[h, w]`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PatchGrid {
    pub h: u32,
    pub w: u32,
}

/// Vision attention packing: image `b`'s real rows are `[cu_seqlens[b], cu_seqlens[b + 1])` in `grids` order;
/// its keys occupy `[k_bases[b], k_bases[b + 1])`, rounded up to a KT tile; every `k_bases[b]` is a multiple of KT.
/// A window packing holds `merge x merge` windows whose keys are their real rows, unpadded.
#[derive(Clone, Debug)]
pub(crate) struct PatchPacking {
    grids: Vec<PatchGrid>,
    cu_seqlens: Vec<i32>,
    k_bases: Vec<i32>,
    windows: bool,
}

impl PatchPacking {
    pub(crate) fn build(grids: &[PatchGrid]) -> Result<Self> {
        ensure!(
            !grids.is_empty(),
            "vision attention requires at least one image"
        );
        let mut cu: Vec<i32> = Vec::with_capacity(grids.len() + 1);
        let mut kb: Vec<i32> = Vec::with_capacity(grids.len() + 1);
        cu.push(0);
        kb.push(0);
        let mut rows = 0u64;
        let mut padded = 0u64;
        for g in grids {
            ensure!(g.h > 0 && g.w > 0, "empty patch grid");
            ensure!(
                g.h.is_multiple_of(MERGE) && g.w.is_multiple_of(MERGE),
                "patch grid {}x{} is not merge-aligned",
                g.h,
                g.w
            );
            let n = u64::from(g.h) * u64::from(g.w);
            rows = rows.checked_add(n).context("patch rows overflow")?;
            padded = padded
                .checked_add(n.div_ceil(u64::from(KT)) * u64::from(KT))
                .context("padded key rows overflow")?;
            ensure!(
                rows <= i32::MAX as u64 && padded <= i32::MAX as u64,
                "patch rows exceed the kernel's 32-bit extents"
            );
            cu.push(i32::try_from(rows)?);
            kb.push(i32::try_from(padded)?);
        }
        ensure!(
            grids.len() <= u16::MAX as usize,
            "image count exceeds the grid z limit"
        );
        Ok(Self {
            grids: grids.to_vec(),
            cu_seqlens: cu,
            k_bases: kb,
            windows: false,
        })
    }

    /// `count` windows of `MERGE x MERGE` consecutive rows; each window's keys are its own rows.
    pub(crate) fn windows(count: usize) -> Result<Self> {
        let window = (MERGE * MERGE) as usize;
        ensure!(
            count > 0,
            "vision window attention requires at least one window"
        );
        ensure!(
            count
                .checked_mul(window)
                .and_then(|rows| rows.checked_mul(HQ as usize))
                .is_some_and(|n| n <= i32::MAX as usize),
            "{count} vision windows exceed the kernel's 32-bit extents"
        );
        let bases: Vec<i32> = (0..=count)
            .map(|w| i32::try_from(w * window))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            grids: vec![PatchGrid { h: MERGE, w: MERGE }; count],
            cu_seqlens: bases.clone(),
            k_bases: bases,
            windows: true,
        })
    }

    /// The images in packing order — the attention launch's z order.
    pub(crate) fn grids(&self) -> &[PatchGrid] {
        &self.grids
    }

    /// Real-row offsets, `images + 1` entries, `[0, real_rows]`.
    pub(crate) fn cu_seqlens(&self) -> &[i32] {
        &self.cu_seqlens
    }

    /// Padded key offsets, `images + 1` entries, `[0, padded_rows]`.
    pub(crate) fn k_bases(&self) -> &[i32] {
        &self.k_bases
    }

    /// Total real patch rows across all images.
    pub(crate) fn real_rows(&self) -> u32 {
        *self.cu_seqlens.last().expect("packing has entries") as u32
    }

    /// Total key rows after per-image padding to the KT tile.
    pub(crate) fn padded_rows(&self) -> u32 {
        *self.k_bases.last().expect("packing has entries") as u32
    }

    pub(crate) fn images(&self) -> usize {
        self.grids.len()
    }
}

/// The attention stage's views; every pointer is stable through capture.
#[derive(Debug)]
pub(crate) struct VisionAttnBindings {
    /// The qkv projection's Q slice, head-major real rows `[16, rows, 72]`.
    pub q_in: Tensor<bf16, 3>,
    /// The qkv projection's K slice, head-major real rows `[16, rows, 72]`.
    pub k_in: Tensor<bf16, 3>,
    /// V, head-major and image-padded `[16, krows, 72]`, no RoPE.
    pub v: Tensor<bf16, 3>,
    /// `[rows, 16, 72]` token-major.
    pub o: TensorMut<bf16, 3>,
}

/// Merger views: per-row LayerNorm(1152, bias), then Linear(4608→4608)+GELU(exact)+Linear(4608→5120) over 2×2 blocks.
#[derive(Debug)]
pub(crate) struct VisionMergerBindings {
    /// The last block's output, `[rows, 1152]`, all rows real.
    pub x: Tensor<bf16, 2>,
    pub norm_w: Tensor<bf16, 1>,
    pub norm_b: Tensor<bf16, 1>,
    pub fc1_w: Tensor<bf16, 2>,
    pub fc1_b: Tensor<bf16, 1>,
    pub fc2_w: Tensor<bf16, 2>,
    pub fc2_b: Tensor<bf16, 1>,
    /// `[rows/4, 5120]`, the image features the splice consumes.
    pub out: TensorMut<bf16, 2>,
}

pub(crate) struct VisionAttnPlan {
    rope: CudaFunction,
    rope_fault: Fp16Fault,
    attn: CudaFunction,
    attn_fault: Fp16Fault,
    bindings: VisionAttnBindings,
    cu: CudaSlice<i32>,
    kb: CudaSlice<i32>,
    grid_h: CudaSlice<i32>,
    grid_w: CudaSlice<i32>,
    rows: u32,
    nblocks: u32,
    padded_rope_rows: Option<i32>,
    off_k_pad: u64,
    scratch_bytes: u64,
    rope_enabled: bool,
    rope_cfg: LaunchConfig,
    attn_cfg: LaunchConfig,
}

pub(crate) struct VisionMergerPlan {
    bindings: VisionMergerBindings,
    common: CommonOpsRef,
    rows: u32,
    tokens: u32,
    hidden: u32,
    fc1: u32,
    norm: MergerNorm,
    off_ln: u64,
    off_fc1: u64,
    scratch_bytes: u64,
}

pub(crate) struct VisionAttnOps;

pub(crate) struct VisionMergerOps;

fn align(n: u64) -> Result<u64> {
    Ok(n.checked_add(WS_ALIGN - 1)
        .context("workspace addition overflow")?
        & !(WS_ALIGN - 1))
}

/// Rotated Q starts at zero. K occupies the final head-major padded plane.
fn attn_layout(rows: u32, krows: u32, rope: bool) -> Result<(u64, u64)> {
    ensure!(
        rows > 0 && rows <= krows,
        "invalid vision attention row extents"
    );
    let row_bytes = u64::from(HQ) * u64::from(D) * 2;
    let off_k_pad = if rope {
        align(u64::from(rows) * row_bytes)?
    } else {
        0
    };
    let bytes = off_k_pad
        .checked_add(u64::from(krows) * row_bytes)
        .context("workspace addition overflow")?;
    Ok((off_k_pad, bytes))
}

/// Scratch layout of the merger: `(ln, fc1, bytes)`; both buffers are `rows * hidden * 2` bytes.
fn merger_layout(rows: u32, hidden: u32) -> Result<(u64, u64, u64)> {
    let buf = align(u64::from(rows) * u64::from(hidden) * 2)?;
    Ok((0, buf, buf.checked_mul(2).context("workspace overflow")?))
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

fn dense<T: Copy, const R: usize>(view: &Tensor<T, R>, name: &str) -> Result<()> {
    let (stride, _) = dense_layout(view.shape)?;
    ensure!(view.stride == stride, "{name} must be contiguous");
    Ok(())
}

impl VisionAttnPlan {
    /// Destination of the padded key rows when the spec skips RoPE.
    pub(crate) fn padded_key_ptr(&self, scratch: &Scratch) -> u64 {
        scratch.ptr + self.off_k_pad
    }
}

impl VisionAttnOps {
    /// CPU-only checked sizing of the RoPE outputs and the padded K staging.
    pub(crate) fn workspace(spec: &VisionSpec, packing: &PatchPacking) -> Result<WorkspaceReq> {
        spec.validate()?;
        let (_, bytes) = attn_layout(packing.real_rows(), packing.padded_rows(), spec.rope)?;
        Ok(WorkspaceReq {
            bytes,
            alignment: WS_ALIGN,
        })
    }

    /// Per-request setup binder; the image grid is part of the plan identity.
    pub(crate) fn prepare(
        device: &Device,
        spec: &VisionSpec,
        packing: &PatchPacking,
        bindings: VisionAttnBindings,
    ) -> Result<VisionAttnPlan> {
        spec.validate()?;
        #[cfg(feature = "rocm")]
        device.ctx.require_wmma().context("D72 vision attention")?;
        let grids = packing.grids();
        let cu = packing.cu_seqlens();
        let kb = packing.k_bases();
        let rows = packing.real_rows();
        let krows = packing.padded_rows();
        let nblocks = u32::try_from(packing.images())?;
        ensure!(
            nblocks > 0 && (packing.windows || nblocks <= u32::from(u16::MAX)),
            "image count {nblocks} exceeds the grid z limit"
        );

        want(&bindings.q_in, [HQ, rows, D], "q_in")?;
        want(&bindings.k_in, [HQ, rows, D], "k_in")?;
        want(&bindings.v, [HQ, krows, D], "v")?;
        let o = bindings.o.read();
        want(&o, [rows, HQ, D], "o")?;
        for (view, name) in [
            (&bindings.q_in, "q_in"),
            (&bindings.k_in, "k_in"),
            (&bindings.v, "v"),
            (&o, "o"),
        ] {
            dense(view, name)?;
        }
        // The RoPE kernel bounds its flat thread index by `rows * HQ` in 32-bit.
        ensure!(
            u64::from(rows) * u64::from(HQ) <= i32::MAX as u64,
            "rows x heads exceed the RoPE kernel's 32-bit index"
        );
        let max_n = grids
            .iter()
            .map(|g| u64::from(g.h) * u64::from(g.w))
            .max()
            .unwrap_or(0);
        ensure!(
            max_n.div_ceil(u64::from(MT)) <= u64::from(u16::MAX),
            "query tiles exceed the grid x limit"
        );

        let (off_k_pad, scratch_bytes) = attn_layout(rows, krows, spec.rope)?;

        let padded_rope_rows = (spec.rope && rows != krows)
            .then(|| i32::try_from(krows))
            .transpose()?;
        if padded_rope_rows.is_some() {
            ensure!(
                kb.first() == Some(&0)
                    && cu.len() == kb.len()
                    && cu.windows(2).zip(kb.windows(2)).all(|(r, k)| {
                        let count = i64::from(r[1]) - i64::from(r[0]);
                        count > 0
                            && i64::from(k[1]) - i64::from(k[0])
                                == (count + i64::from(KT) - 1) / i64::from(KT) * i64::from(KT)
                    }),
                "padded vision key segments do not match real rows"
            );
        }

        let stream = &device.stream;
        let cu_dev = stream.clone_htod(cu)?;
        let kb_dev = stream.clone_htod(kb)?;
        let grid_h = stream.clone_htod(
            &grids
                .iter()
                .map(|g| i32::try_from(g.h))
                .collect::<Result<Vec<_>, _>>()?,
        )?;
        let grid_w = stream.clone_htod(
            &grids
                .iter()
                .map(|g| i32::try_from(g.w))
                .collect::<Result<Vec<_>, _>>()?,
        )?;

        let module = cubin::module(&device.ctx, "vision_attn")?;
        let attn = module.load_function(if packing.windows {
            "vision_window_attn_kernel"
        } else {
            "vision_attn_kernel"
        })?;
        let attn_fault = fp16_fault(&device.ctx, &module, "vision attention")?;
        let rope_module = cubin::module(&device.ctx, "vision_rope")?;
        let rope = rope_module.load_function(if padded_rope_rows.is_some() {
            "vision_rope_padded_kernel"
        } else {
            "vision_rope_kernel"
        })?;
        let rope_fault = fp16_fault(&device.ctx, &rope_module, "vision RoPE")?;

        let rope_cfg = LaunchConfig {
            grid_dim: (
                (u64::from(rows) * u64::from(HQ)).div_ceil(u64::from(ROPE_THREADS)) as u32,
                1,
                1,
            ),
            block_dim: (ROPE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let attn_cfg = if packing.windows {
            LaunchConfig {
                grid_dim: (
                    (u64::from(rows) * u64::from(HQ)).div_ceil(u64::from(WINDOW_THREADS)) as u32,
                    1,
                    1,
                ),
                block_dim: (WINDOW_THREADS, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            LaunchConfig {
                grid_dim: (max_n.div_ceil(u64::from(MT)) as u32, HQ, nblocks),
                block_dim: (ATTN_THREADS, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        Ok(VisionAttnPlan {
            rope,
            rope_fault,
            attn,
            attn_fault,
            bindings,
            cu: cu_dev,
            kb: kb_dev,
            grid_h,
            grid_w,
            rows,
            nblocks,
            padded_rope_rows,
            off_k_pad,
            scratch_bytes,
            rope_enabled: spec.rope,
            rope_cfg,
            attn_cfg,
        })
    }

    /// Allocation-free, same-stream forward: optional RoPE into the attention layout, then attention.
    pub(crate) fn run(
        plan: &VisionAttnPlan,
        stream: &Arc<CudaStream>,
        scratch: Scratch,
    ) -> Result<()> {
        scratch.validate(plan.scratch_bytes)?;
        let b = &plan.bindings;
        let (cu_ptr, _cu_hold) = plan.cu.device_ptr(stream);
        let (kb_ptr, _kb_hold) = plan.kb.device_ptr(stream);
        let (gh_ptr, _gh_hold) = plan.grid_h.device_ptr(stream);
        let (gw_ptr, _gw_hold) = plan.grid_w.device_ptr(stream);
        let q_rot = scratch.ptr;
        if plan.padded_rope_rows.is_some() {
            for (ptr, bytes) in [
                (b.q_in.ptr, b.q_in.span_bytes),
                (b.k_in.ptr, b.k_in.span_bytes),
                (b.v.ptr, b.v.span_bytes),
                (b.o.0.ptr, b.o.0.span_bytes),
            ] {
                ensure!(
                    spans_disjoint(q_rot, plan.scratch_bytes, ptr, bytes)?,
                    "padded vision scratch overlaps attention tensor"
                );
            }
        }
        let k_pad = scratch.ptr + plan.off_k_pad;
        let rows = plan.rows as i32;
        let nblocks = plan.nblocks as i32;

        let batch = begin_fp16_batch(fp16_fault_enabled(&plan.attn_fault), stream)?;
        if plan.rope_enabled {
            run_fp16_fault(&plan.rope_fault, stream, || unsafe {
                let mut launch = stream.launch_builder(&plan.rope);
                launch
                    .arg(&b.q_in.ptr)
                    .arg(&b.k_in.ptr)
                    .arg(&q_rot)
                    .arg(&k_pad)
                    .arg(&cu_ptr)
                    .arg(&gh_ptr)
                    .arg(&gw_ptr)
                    .arg(&nblocks)
                    .arg(&rows);
                if let Some(padded_rows) = &plan.padded_rope_rows {
                    launch.arg(&kb_ptr).arg(padded_rows);
                }
                launch.launch(plan.rope_cfg)?;
                Ok(())
            })?;
        }
        let q_source = if plan.rope_enabled { q_rot } else { b.q_in.ptr };

        run_fp16_fault(&plan.attn_fault, stream, || unsafe {
            stream
                .launch_builder(&plan.attn)
                .arg(&q_source)
                .arg(&k_pad)
                .arg(&b.v.ptr)
                .arg(&b.o.0.ptr)
                .arg(&cu_ptr)
                .arg(&kb_ptr)
                .arg(&nblocks)
                .launch(plan.attn_cfg)?;
            Ok(())
        })?;
        batch.finish()
    }
}

fn merger_geometry(spec: &VisionSpec, rows: u32) -> Result<(u32, u32)> {
    spec.validate()?;
    let merge_area = spec
        .merge
        .checked_mul(spec.merge)
        .context("vision merge area overflow")?;
    ensure!(rows > 0, "merger needs at least one patch row");
    ensure!(
        rows.is_multiple_of(merge_area),
        "merger rows must be whole merge blocks"
    );
    let tokens = rows / merge_area;
    let (ln_rows, norm_width) = match spec.merger_norm {
        MergerNorm::PerPatch => (rows, spec.hidden),
        MergerNorm::Grouped => (tokens, spec.merger_fc1),
    };
    ensure!(
        tokens > 0 && tokens <= i32::MAX as u32 && ln_rows <= i32::MAX as u32,
        "merger row extent exceeds kernel i32 limit"
    );
    Ok((tokens, norm_width))
}

fn validate_merger_bindings(
    spec: &VisionSpec,
    bindings: &VisionMergerBindings,
) -> Result<(u32, u32)> {
    let rows = bindings.x.shape[0];
    let (tokens, norm_width) = merger_geometry(spec, rows)?;
    want(&bindings.x, [rows, spec.hidden], "x")?;
    dense(&bindings.x, "x")?;
    for (view, name) in [(&bindings.norm_w, "norm_w"), (&bindings.norm_b, "norm_b")] {
        want(view, [norm_width], name)?;
        dense(view, name)?;
    }
    want(&bindings.fc1_w, [spec.merger_fc1, spec.merger_fc1], "fc1_w")?;
    want(&bindings.fc1_b, [spec.merger_fc1], "fc1_b")?;
    want(&bindings.fc2_w, [spec.merger_fc2, spec.merger_fc1], "fc2_w")?;
    want(&bindings.fc2_b, [spec.merger_fc2], "fc2_b")?;
    let out = bindings.out.read();
    want(&out, [tokens, spec.merger_fc2], "out")?;
    dense(&out, "out")?;
    dense(&bindings.fc1_w, "fc1_w")?;
    dense(&bindings.fc2_w, "fc2_w")?;
    no_overlap(&out, &bindings.x, "out", "x")?;
    no_overlap(&out, &bindings.norm_w, "out", "norm_w")?;
    no_overlap(&out, &bindings.norm_b, "out", "norm_b")?;
    no_overlap(&out, &bindings.fc1_w, "out", "fc1_w")?;
    no_overlap(&out, &bindings.fc1_b, "out", "fc1_b")?;
    no_overlap(&out, &bindings.fc2_w, "out", "fc2_w")?;
    no_overlap(&out, &bindings.fc2_b, "out", "fc2_b")?;
    Ok((rows, tokens))
}

fn validate_merger_scratch(
    bindings: &VisionMergerBindings,
    scratch: &Scratch,
    scratch_bytes: u64,
) -> Result<()> {
    scratch.validate(scratch_bytes)?;
    let out = bindings.out.read();
    for (ptr, span_bytes, name) in [
        (bindings.x.ptr, bindings.x.span_bytes, "x"),
        (bindings.norm_w.ptr, bindings.norm_w.span_bytes, "norm_w"),
        (bindings.norm_b.ptr, bindings.norm_b.span_bytes, "norm_b"),
        (bindings.fc1_w.ptr, bindings.fc1_w.span_bytes, "fc1_w"),
        (bindings.fc1_b.ptr, bindings.fc1_b.span_bytes, "fc1_b"),
        (bindings.fc2_w.ptr, bindings.fc2_w.span_bytes, "fc2_w"),
        (bindings.fc2_b.ptr, bindings.fc2_b.span_bytes, "fc2_b"),
        (out.ptr, out.span_bytes, "out"),
    ] {
        ensure!(
            spans_disjoint(scratch.ptr, scratch_bytes, ptr, span_bytes)?,
            "vision merger scratch overlaps {name}"
        );
    }
    Ok(())
}

impl VisionMergerOps {
    /// CPU-only checked sizing of the LayerNorm output and the fc1 activation.
    pub(crate) fn workspace(spec: &VisionSpec, rows: u32) -> Result<WorkspaceReq> {
        merger_geometry(spec, rows)?;
        let (_, _, bytes) = merger_layout(rows, spec.hidden)?;
        Ok(WorkspaceReq {
            bytes,
            alignment: WS_ALIGN,
        })
    }

    /// Setup binder: validates the merger layout and binds the two biased linear plans in the shared [`Blas`].
    pub(crate) fn prepare(
        spec: &VisionSpec,
        bindings: VisionMergerBindings,
        common: CommonOpsRef,
        blas: &mut Blas,
    ) -> Result<VisionMergerPlan> {
        let (rows, tokens) = validate_merger_bindings(spec, &bindings)?;

        let (off_ln, off_fc1, scratch_bytes) = merger_layout(rows, spec.hidden)?;

        let canonical_tokens =
            (super::CANONICAL_VISION_ROWS / usize::try_from(spec.merge * spec.merge)?).max(1);
        blas.prepare_biased_invariant(
            (tokens as usize, canonical_tokens),
            [spec.merger_fc1, spec.merger_fc1],
            bindings.fc1_b,
            BIAS_MODE,
        )?;
        blas.prepare_biased_invariant(
            (tokens as usize, canonical_tokens),
            [spec.merger_fc2, spec.merger_fc1],
            bindings.fc2_b,
            BIAS_MODE,
        )?;
        Ok(VisionMergerPlan {
            bindings,
            common,
            rows,
            tokens,
            hidden: spec.hidden,
            fc1: spec.merger_fc1,
            norm: spec.merger_norm,
            off_ln,
            off_fc1,
            scratch_bytes,
        })
    }

    /// Allocation-free, same-stream forward: per-patch LayerNorm, then each 2×2 block as one 4608-wide row.
    pub(crate) fn run(
        plan: &VisionMergerPlan,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        scratch: Scratch,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream, blas.stream()),
            "vision merger run stream differs from Blas stream"
        );
        validate_merger_scratch(&plan.bindings, &scratch, plan.scratch_bytes)?;
        let b = &plan.bindings;
        let elem = std::mem::size_of::<bf16>() as u64;
        let ln_span = u64::from(plan.rows)
            .checked_mul(u64::from(plan.hidden))
            .and_then(|n| n.checked_mul(elem))
            .context("vision merger span overflow")?;

        // The LayerNorm output is the [tokens, fc1] linear input in place; the norm covers either
        // each patch row (before grouping) or the grouped row (after grouping).
        let (ln_rows, ln_width) = match plan.norm {
            MergerNorm::PerPatch => (plan.rows, plan.hidden),
            MergerNorm::Grouped => (plan.tokens, plan.fc1),
        };
        let ln_row = u64::from(ln_width);
        let x3 = unsafe {
            Tensor::new(
                b.x.ptr,
                [ln_rows, 1, ln_width],
                [ln_row, ln_row, 1],
                ln_span,
            )?
        };
        let mut ln3 = unsafe {
            TensorMut::new(
                scratch.ptr + plan.off_ln,
                [ln_rows, 1, ln_width],
                [ln_row, ln_row, 1],
                ln_span,
            )?
        };
        plan.common
            .norm
            .layer_norm(stream, x3, b.norm_w, b.norm_b, &mut ln3, LN_EPS)?;

        let fc1_row = u64::from(plan.fc1);
        let ln2 = unsafe {
            Tensor::new(
                scratch.ptr + plan.off_ln,
                [plan.tokens, plan.fc1],
                [fc1_row, 1],
                ln_span,
            )?
        };
        let mut fc1 = unsafe {
            TensorMut::new(
                scratch.ptr + plan.off_fc1,
                [plan.tokens, plan.fc1],
                [fc1_row, 1],
                ln_span,
            )?
        };
        blas.linear_biased(b.fc1_w, b.fc1_b, ln2, &mut fc1, BIAS_MODE)?;
        let mut fc1_3 = unsafe {
            TensorMut::new(
                scratch.ptr + plan.off_fc1,
                [plan.tokens, 1, plan.fc1],
                [fc1_row, fc1_row, 1],
                ln_span,
            )?
        };
        plan.common
            .gate
            .gelu(stream, fc1_3.read(), &mut fc1_3, GeluMode::Exact)?;
        let mut out = TensorMut(b.out.read());
        blas.linear_biased(b.fc2_w, b.fc2_b, fc1.read(), &mut out, BIAS_MODE)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod probe;
