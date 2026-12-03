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

use super::Device;
use super::blas::Blas;
use super::contracts::{Scratch, Tensor, TensorMut, dense_layout, no_overlap, spans_disjoint};
use super::cubin;
use super::linear::LinearBiasMode;
use super::ops::{CommonOpsRef, GeluMode};
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::op_contract::WorkspaceReq;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

pub(crate) const HQ: u32 = 16;
pub(crate) const D: u32 = 72;
/// Query rows per attention CTA and the key tile, from `kVisionTileSpec` in `kernels/vision_attn.cu`.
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
    attn: CudaFunction,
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
        let rope = cubin::module(&device.ctx, "vision_rope")?.load_function(
            if padded_rope_rows.is_some() {
                "vision_rope_padded_kernel"
            } else {
                "vision_rope_kernel"
            },
        )?;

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
            attn,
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

        if plan.rope_enabled {
            unsafe {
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
            }
        }
        let q_source = if plan.rope_enabled { q_rot } else { b.q_in.ptr };

        unsafe {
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
        }
        Ok(())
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

        blas.prepare_biased(
            tokens,
            spec.merger_fc1,
            spec.merger_fc1,
            bindings.fc1_b,
            BIAS_MODE,
        )?;
        blas.prepare_biased(
            tokens,
            spec.merger_fc2,
            spec.merger_fc1,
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
mod tests {
    use super::*;

    #[test]
    fn packing_pads_each_image_to_the_key_tile() {
        let packing = PatchPacking::build(&[
            PatchGrid { h: 64, w: 64 },
            PatchGrid { h: 10, w: 28 },
            PatchGrid { h: 16, w: 16 },
        ])
        .unwrap();
        // 4096 is tile-aligned; 280 pads to 320; 256 is tile-aligned.
        assert_eq!(packing.real_rows(), 4632);
        assert_eq!(packing.padded_rows(), 4672);
        assert_eq!(packing.images(), 3);
        assert_eq!(packing.grids().len(), 3);
        assert_eq!(packing.cu_seqlens(), [0, 4096, 4376, 4632]);
        assert_eq!(packing.k_bases(), [0, 4096, 4416, 4672]);
        for base in packing.k_bases() {
            assert_eq!(base % KT as i32, 0, "key base must be tile-aligned");
        }
    }

    #[test]
    fn rotated_key_plane_matches_packing() -> Result<()> {
        for (r, p) in [(6144, 6144), (88, 128), (1120, 1152), (4632, 4672)] {
            let plane = u64::from(r) * u64::from(HIDDEN) * 2;
            let padded = u64::from(p) * u64::from(HIDDEN) * 2;
            assert_eq!(attn_layout(r, p, true)?, (plane, plane + padded));
            assert_eq!(attn_layout(r, p, false)?, (0, padded));
        }
        assert!(attn_layout(65, 64, true).is_err());
        Ok(())
    }

    #[test]
    fn packing_rejects_empty_or_unaligned_grids() {
        assert!(PatchPacking::build(&[]).is_err());
        assert!(PatchPacking::build(&[PatchGrid { h: 0, w: 4 }]).is_err());
        assert!(PatchPacking::build(&[PatchGrid { h: 3, w: 4 }]).is_err());
        assert!(PatchPacking::build(&[PatchGrid { h: 4, w: 5 }]).is_err());
    }

    #[test]
    #[ignore = "requires a CUDA lease"]
    fn vision_key_plane_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        use crate::backend::cuda::contracts::view;
        let device = Device::new(0)?;
        let s = &device.stream;
        let compact =
            cubin::module(&device.ctx, "vision_rope")?.load_function("vision_rope_kernel")?;
        for grids in [
            vec![PatchGrid { h: 96, w: 74 }],
            vec![PatchGrid { h: 28, w: 40 }],
            vec![
                PatchGrid { h: 64, w: 64 },
                PatchGrid { h: 10, w: 28 },
                PatchGrid { h: 16, w: 16 },
            ],
            vec![PatchGrid { h: 4, w: 6 }, PatchGrid { h: 8, w: 8 }],
        ] {
            let packing = PatchPacking::build(&grids)?;
            let r = packing.real_rows();
            let p = packing.padded_rows();
            let n = (HQ * r * D) as usize;
            let np = (HQ * p * D) as usize;
            let values = |len: usize, mul: usize| {
                (0..len)
                    .map(|i| {
                        let value = ((i * mul % 251) as f32 - 125.0) / 128.0;
                        if device.info.arch.fp16_stored_half() {
                            bf16::from_bits(half::f16::from_f32(value).to_bits())
                        } else {
                            bf16::from_f32(value)
                        }
                    })
                    .collect::<Vec<_>>()
            };
            let q = s.clone_htod(&values(n, 13))?;
            let k = s.clone_htod(&values(n, 19))?;
            let v = s.clone_htod(&values(np, 23))?;
            let mut o = s.alloc_zeros::<bf16>(n)?;
            let bind = |input_q: &CudaSlice<bf16>| -> Result<_> {
                Ok(VisionAttnBindings {
                    q_in: view(
                        input_q,
                        s,
                        0,
                        [HQ, r, D],
                        [u64::from(r * D), u64::from(D), 1],
                    )?,
                    k_in: view(&k, s, 0, [HQ, r, D], [u64::from(r * D), u64::from(D), 1])?,
                    v: view(&v, s, 0, [HQ, p, D], [u64::from(p * D), u64::from(D), 1])?,
                    o: TensorMut(view(
                        &o,
                        s,
                        0,
                        [r, HQ, D],
                        [u64::from(HQ * D), u64::from(D), 1],
                    )?),
                })
            };
            let plan = VisionAttnOps::prepare(&device, &VisionSpec::q38(), &packing, bind(&q)?)?;
            let guard = bf16::from_bits(0x5aa5);
            let words = plan.scratch_bytes as usize / 2;
            let scratch = s.clone_htod(&vec![guard; words + 128])?;
            let (ptr, _hold) = scratch.device_ptr(s);
            VisionAttnOps::run(
                &plan,
                s,
                Scratch {
                    ptr,
                    bytes: plan.scratch_bytes,
                },
            )?;
            let actual = s.clone_dtoh(&o)?;
            assert!(actual.windows(2).any(|w| w[0].to_bits() != w[1].to_bits()));
            assert!(actual.iter().all(|word| {
                if device.info.arch.fp16_stored_half() {
                    half::f16::from_bits(word.to_bits()).is_finite()
                } else {
                    word.is_finite()
                }
            }));
            assert!(
                VisionAttnOps::run(
                    &plan,
                    s,
                    Scratch {
                        ptr,
                        bytes: plan.scratch_bytes - 1
                    }
                )
                .is_err()
            );
            let contents = s.clone_dtoh(&scratch)?;
            ensure!(
                contents[words..]
                    .iter()
                    .all(|x| x.to_bits() == guard.to_bits()),
                "attention scratch overrun"
            );
            let mut rq = s.alloc_zeros::<bf16>(n)?;
            let mut rk = s.alloc_zeros::<bf16>(n)?;
            unsafe {
                s.launch_builder(&compact)
                    .arg(&q)
                    .arg(&k)
                    .arg(&mut rq)
                    .arg(&mut rk)
                    .arg(&plan.cu)
                    .arg(&plan.grid_h)
                    .arg(&plan.grid_w)
                    .arg(&(packing.images() as i32))
                    .arg(&(r as i32))
                    .launch(plan.rope_cfg)?;
            }
            let rotated_q = s.clone_dtoh(&rq)?;
            ensure!(
                contents[..n]
                    .iter()
                    .zip(&rotated_q)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "compact Q differs"
            );
            let rotated = s.clone_dtoh(&rk)?;
            let mut padded = vec![guard; np];
            for h in 0..HQ as usize {
                for (image, w) in packing.cu_seqlens().windows(2).enumerate() {
                    let first = (h * r as usize + w[0] as usize) * D as usize;
                    let dst = (h * p as usize + packing.k_bases()[image] as usize) * D as usize;
                    let width = (w[1] - w[0]) as usize * D as usize;
                    padded[dst..dst + width].copy_from_slice(&rotated[first..first + width]);
                }
            }
            let offset = plan.off_k_pad as usize / 2;
            ensure!(
                contents[offset..offset + np]
                    .iter()
                    .zip(&padded)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "padded K or guard words differ"
            );
            let independent = VisionAttnOps::prepare(
                &device,
                &VisionSpec {
                    rope: false,
                    ..VisionSpec::q38()
                },
                &packing,
                bind(&rq)?,
            )?;
            let reference_k = s.clone_htod(&padded)?;
            let (ptr, _hold) = reference_k.device_ptr(s);
            VisionAttnOps::run(
                &independent,
                s,
                Scratch {
                    ptr,
                    bytes: (np * 2) as u64,
                },
            )?;
            ensure!(
                s.clone_dtoh(&o)?
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "padded attention output differs"
            );
            if packing.images() > 1 {
                let mut invalid = packing.clone();
                invalid.k_bases[1] -= 1;
                assert!(
                    VisionAttnOps::prepare(&device, &VisionSpec::q38(), &invalid, bind(&q)?)
                        .is_err()
                );
            }
            if r != p {
                for invalid_ptr in [plan.bindings.q_in.ptr, ptr + 2] {
                    let bad = Scratch {
                        ptr: invalid_ptr,
                        bytes: plan.scratch_bytes,
                    };
                    assert!(VisionAttnOps::run(&plan, s, bad).is_err());
                }
            }
            s.memset_zeros(&mut o)?;
            device.finish_upload()?;
            let replay = s.clone_htod(&vec![guard; words + 128])?;
            let replay_ptr = replay.device_ptr(s).0;
            let graph = crate::backend::cuda::moe::testing::capture(s, || {
                VisionAttnOps::run(
                    &plan,
                    s,
                    Scratch {
                        ptr: replay_ptr,
                        bytes: plan.scratch_bytes,
                    },
                )
            })?;
            graph.launch()?;
            let graph_words = s.clone_dtoh(&replay)?;
            ensure!(
                graph_words
                    .iter()
                    .zip(&contents)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "captured workspace differs"
            );
            ensure!(
                s.clone_dtoh(&o)?
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "captured attention differs"
            );
            println!(
                "VISION_PADDED_KEY_PASS rows={r} padded={p} images={} scratch={} eager_graph_word_diffs=0",
                packing.images(),
                plan.scratch_bytes
            );
        }
        Ok(())
    }

    #[test]
    fn merger_workspace_is_two_patch_row_buffers() {
        let req = VisionMergerOps::workspace(&VisionSpec::q38(), 4096).unwrap();
        assert_eq!(req.bytes, 2 * 4096 * 1152 * 2);
        assert!(VisionMergerOps::workspace(&VisionSpec::q38(), 4095).is_err());
    }

    #[test]
    fn vision_spec_and_merger_validation_reject_overflow_non_dense_and_overlaps() -> Result<()> {
        assert!(
            VisionSpec {
                hidden: 0x4000_0001,
                merge: 2,
                merger_fc1: 4,
                ..VisionSpec::q38()
            }
            .validate()
            .is_err()
        );
        assert!(
            VisionSpec {
                hidden: 1,
                merge: 65_537,
                merger_fc1: 131_073,
                rope: false,
                ..VisionSpec::q38()
            }
            .validate()
            .is_err()
        );
        assert!(
            VisionSpec {
                merge: 4,
                merger_fc1: HIDDEN * 16,
                rope: true,
                ..VisionSpec::q38()
            }
            .validate()
            .is_err()
        );
        VisionSpec {
            merge: 4,
            merger_fc1: HIDDEN * 16,
            rope: false,
            ..VisionSpec::q38()
        }
        .validate()?;

        let huge_spec = VisionSpec {
            hidden: 3_037_000_500,
            merge: 1,
            merger_fc1: 3_037_000_500,
            rope: false,
            ..VisionSpec::q38()
        };
        assert!(VisionMergerOps::workspace(&huge_spec, 3_037_000_500).is_err());
        assert!(VisionMergerOps::workspace(&VisionSpec::q38(), 0x8000_0000).is_err());
        let grouped = VisionSpec {
            merger_norm: MergerNorm::Grouped,
            ..VisionSpec::q38()
        };
        assert!(VisionMergerOps::workspace(&grouped, 0x8000_0000).is_ok());

        // Disjoint synthetic bindings & scratch: 4 rows, hidden=1152, fc1=4608, fc2=5120.
        let spec = VisionSpec::q38();
        let rows = 4u32;
        let tokens = 1u32;
        let mut next = 1u64 << 32;
        let mut alloc = |bytes: u64| -> u64 {
            let ptr = next;
            next += bytes.div_ceil(WS_ALIGN) * WS_ALIGN;
            ptr
        };
        let t2 = |ptr: u64, r: u32, c: u32| -> Result<Tensor<bf16, 2>> {
            let span = u64::from(r) * u64::from(c) * 2;
            unsafe { Tensor::new(ptr, [r, c], [u64::from(c), 1], span) }
        };
        let t1 = |ptr: u64, n: u32| -> Result<Tensor<bf16, 1>> {
            unsafe { Tensor::new(ptr, [n], [1], u64::from(n) * 2) }
        };
        let x_ptr = alloc(u64::from(rows) * u64::from(spec.hidden) * 2);
        let nw_ptr = alloc(u64::from(spec.hidden) * 2);
        let nb_ptr = alloc(u64::from(spec.hidden) * 2);
        let fc1_w_ptr = alloc(u64::from(spec.merger_fc1) * u64::from(spec.merger_fc1) * 2);
        let fc1_b_ptr = alloc(u64::from(spec.merger_fc1) * 2);
        let fc2_w_ptr = alloc(u64::from(spec.merger_fc2) * u64::from(spec.merger_fc1) * 2);
        let fc2_b_ptr = alloc(u64::from(spec.merger_fc2) * 2);
        let out_ptr = alloc(u64::from(tokens) * u64::from(spec.merger_fc2) * 2);
        let scratch_bytes = VisionMergerOps::workspace(&spec, rows)?.bytes;
        let scratch_ptr = alloc(scratch_bytes);

        let make = || -> Result<VisionMergerBindings> {
            Ok(VisionMergerBindings {
                x: t2(x_ptr, rows, spec.hidden)?,
                norm_w: t1(nw_ptr, spec.hidden)?,
                norm_b: t1(nb_ptr, spec.hidden)?,
                fc1_w: t2(fc1_w_ptr, spec.merger_fc1, spec.merger_fc1)?,
                fc1_b: t1(fc1_b_ptr, spec.merger_fc1)?,
                fc2_w: t2(fc2_w_ptr, spec.merger_fc2, spec.merger_fc1)?,
                fc2_b: t1(fc2_b_ptr, spec.merger_fc2)?,
                out: TensorMut(t2(out_ptr, tokens, spec.merger_fc2)?),
            })
        };
        let valid = make()?;
        assert_eq!(validate_merger_bindings(&spec, &valid)?, (rows, tokens));
        validate_merger_scratch(
            &valid,
            &Scratch {
                ptr: scratch_ptr,
                bytes: scratch_bytes,
            },
            scratch_bytes,
        )?;

        // Non-dense norm_w, norm_b, and out are rejected at prepare.
        let mut bad_nw = make()?;
        bad_nw.norm_w =
            unsafe { Tensor::new(nw_ptr, [spec.hidden], [2], u64::from(spec.hidden) * 4)? };
        assert!(validate_merger_bindings(&spec, &bad_nw).is_err());
        let mut bad_nb = make()?;
        bad_nb.norm_b =
            unsafe { Tensor::new(nb_ptr, [spec.hidden], [2], u64::from(spec.hidden) * 4)? };
        assert!(validate_merger_bindings(&spec, &bad_nb).is_err());
        let mut bad_out_stride = make()?;
        bad_out_stride.out = TensorMut(unsafe {
            Tensor::new(
                out_ptr,
                [tokens, spec.merger_fc2],
                [u64::from(spec.merger_fc2) + 8, 1],
                u64::from(spec.merger_fc2 + 8) * 2,
            )?
        });
        assert!(validate_merger_bindings(&spec, &bad_out_stride).is_err());

        // out overlapping each binding is rejected.
        for alias in [
            x_ptr, nw_ptr, nb_ptr, fc1_w_ptr, fc1_b_ptr, fc2_w_ptr, fc2_b_ptr,
        ] {
            let mut aliased = make()?;
            aliased.out = TensorMut(t2(alias, tokens, spec.merger_fc2)?);
            assert!(validate_merger_bindings(&spec, &aliased).is_err());
        }

        // scratch overlapping fc1_w, fc2_w, or out is rejected.
        for bad_scratch in [fc1_w_ptr, fc2_w_ptr, out_ptr] {
            assert!(
                validate_merger_scratch(
                    &valid,
                    &Scratch {
                        ptr: bad_scratch,
                        bytes: scratch_bytes,
                    },
                    scratch_bytes,
                )
                .is_err()
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod probe {
    //! GPU probe of `workspace` -> `prepare` -> `run` for the attention stage and the merger, with negative controls.
    use super::*;
    #[cfg(feature = "cuda")]
    use crate::backend::cuda::closure::Closure;
    use crate::backend::cuda::moe::testing::view;
    #[cfg(feature = "cuda")]
    use crate::backend::cuda::ops::Ops;
    use crate::backend::cuda::{Device, bf16_chain_bound};
    use crate::backend::gpu::DevicePtr;
    #[cfg(feature = "cuda")]
    use std::rc::Rc;

    /// From `kernels/vision_rope.cu` / `kernels/vision_attn.cu` (private there).
    const THETA: f32 = 1.0e4;
    const SCALE: f32 = 0.11785113; // fp32 nearest to 72**-0.5, same bits as the kernel

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 / 9007199254740992.0 * 2.0 - 1.0) as f32
        }
    }

    /// One (row, head) of 72 dims: pairs (i, i+36), 18 frequencies per axis,
    /// row axis for i < 18 and col axis above, merge-grouped positions.
    fn rope_row(x: &mut [f32], pos_row: f32, pos_col: f32) {
        let half = (D / 2) as usize;
        let nfreq = half / 2;
        let (a, b): (Vec<f32>, Vec<f32>) = (x[..half].to_vec(), x[half..].to_vec());
        for i in 0..half {
            let pos = if i < nfreq { pos_row } else { pos_col };
            let inv = 1.0 / THETA.powf((i % nfreq) as f32 / nfreq as f32);
            let (sin, cos) = (pos * inv).sin_cos();
            x[i] = bf16::from_f32(a[i] * cos - b[i] * sin).to_f32();
            x[i + half] = bf16::from_f32(b[i] * cos + a[i] * sin).to_f32();
        }
    }

    /// Patch p's (row, col) inside grid (h, w) under the merge-grouped order.
    fn patch_pos(p: usize, _h: usize, w: usize) -> (f32, f32) {
        let nw = w / MERGE as usize;
        let m = MERGE as usize;
        let blk = p / (m * m);
        let inb = p % (m * m);
        (
            ((blk / nw) * m + inb / m) as f32,
            ((blk % nw) * m + inb % m) as f32,
        )
    }

    /// FP32 attention reference with bf16 casts after rotation, on P before PV and on the output; non-causal per image.
    fn reference_attn(
        grids: &[PatchGrid],
        q_in: &[bf16],
        k_in: &[bf16],
        v_pad: &[bf16],
        kb: &[i32],
    ) -> Vec<f32> {
        let (hq, d) = (HQ as usize, D as usize);
        let rows: usize = grids.iter().map(|g| (g.h * g.w) as usize).sum();
        let krows: usize = *kb.last().unwrap() as usize;
        let mut out = vec![0f32; rows * hq * d];
        let mut cu = 0usize;
        for (b, g) in grids.iter().enumerate() {
            let n = (g.h * g.w) as usize;
            let kbase = kb[b] as usize;
            for h in 0..hq {
                for r in 0..n {
                    let (pr, pc) = patch_pos(r, g.h as usize, g.w as usize);
                    let mut q = vec![0f32; d];
                    let qsrc = (h * rows + cu + r) * d;
                    for j in 0..d {
                        q[j] = q_in[qsrc + j].to_f32();
                    }
                    rope_row(&mut q, pr, pc);
                    let mut scores = vec![0f32; n];
                    for (kk, score) in scores.iter_mut().enumerate() {
                        let (kr, kc) = patch_pos(kk, g.h as usize, g.w as usize);
                        let mut k = vec![0f32; d];
                        let ksrc = (h * rows + cu + kk) * d;
                        for j in 0..d {
                            k[j] = k_in[ksrc + j].to_f32();
                        }
                        rope_row(&mut k, kr, kc);
                        *score = q.iter().zip(&k).map(|(a, b)| a * b).sum::<f32>() * SCALE;
                    }
                    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let p: Vec<f32> = scores.iter().map(|v| (v - max).exp()).collect();
                    let den: f32 = p.iter().sum();
                    let mut num = vec![0f32; d];
                    for kk in 0..n {
                        let pb = bf16::from_f32(p[kk]).to_f32();
                        for j in 0..d {
                            num[j] = pb
                                .mul_add(v_pad[(h * krows + kbase + kk) * d + j].to_f32(), num[j]);
                        }
                    }
                    let dst = (cu + r) * hq * d + h * d;
                    for j in 0..d {
                        out[dst + j] = bf16::from_f32(num[j] / den).to_f32();
                    }
                }
            }
            cu += n;
        }
        out
    }

    /// Abramowitz & Stegun 7.1.26, |err| <= 1.5e-7.
    fn erf(x: f32) -> f32 {
        let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
        let x = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * x);
        let y = 1.0
            - ((((1.0614054 * t - 1.4531521) * t + 1.4214138) * t - 0.28449672) * t + 0.2548296)
                * t
                * (-x * x).exp();
        sign * y
    }

    struct MergerWeights<'a> {
        nw: &'a [bf16],
        nb: &'a [bf16],
        w1: &'a [bf16],
        b1: &'a [bf16],
        w2: &'a [bf16],
        b2: &'a [bf16],
    }

    /// FP32 merger reference; LayerNorm, each biased linear (bias before rounding) and exact GELU round once to bf16.
    fn reference_merger(
        x: &[bf16],
        rows: usize,
        w: &MergerWeights<'_>,
        postshuffle: bool,
    ) -> Vec<f32> {
        let (hidden, fc1, fc2) = (HIDDEN as usize, MERGER_FC1 as usize, MERGER_FC2 as usize);
        let tokens = rows / (MERGE * MERGE) as usize;
        let mut ln = vec![0f32; rows * hidden];
        if postshuffle {
            // `use_postshuffle_norm = True`: statistics over the whole 2x2 block (4608).
            for t in 0..tokens {
                let xr: Vec<f32> = x[t * fc1..(t + 1) * fc1]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
                let mean = xr.iter().sum::<f32>() / fc1 as f32;
                let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / fc1 as f32;
                let inv = 1.0 / (var + LN_EPS).sqrt();
                assert!(w.nw.len() == hidden || w.nw.len() == fc1);
                assert_eq!(w.nb.len(), w.nw.len());
                for j in 0..fc1 {
                    ln[t * fc1 + j] = bf16::from_f32(
                        (xr[j] - mean) * inv * w.nw[j % w.nw.len()].to_f32()
                            + w.nb[j % w.nb.len()].to_f32(),
                    )
                    .to_f32();
                }
            }
        } else {
            for r in 0..rows {
                let xr: Vec<f32> = x[r * hidden..(r + 1) * hidden]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
                let mean = xr.iter().sum::<f32>() / hidden as f32;
                let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hidden as f32;
                let inv = 1.0 / (var + LN_EPS).sqrt();
                for j in 0..hidden {
                    ln[r * hidden + j] =
                        bf16::from_f32((xr[j] - mean) * inv * w.nw[j].to_f32() + w.nb[j].to_f32())
                            .to_f32();
                }
            }
        }
        let mut fc1_out = vec![0f32; tokens * fc1];
        for t in 0..tokens {
            for o in 0..fc1 {
                let mut acc = w.b1[o].to_f32();
                for i in 0..fc1 {
                    acc += w.w1[o * fc1 + i].to_f32() * ln[t * fc1 + i];
                }
                fc1_out[t * fc1 + o] = bf16::from_f32(acc).to_f32();
            }
        }
        for v in fc1_out.iter_mut() {
            let x = *v;
            *v = bf16::from_f32(0.5 * x * (1.0 + erf(x / 2f32.sqrt()))).to_f32();
        }
        let mut out = vec![0f32; tokens * fc2];
        for t in 0..tokens {
            for o in 0..fc2 {
                let mut acc = w.b2[o].to_f32();
                for i in 0..fc1 {
                    acc += w.w2[o * fc1 + i].to_f32() * fc1_out[t * fc1 + i];
                }
                out[t * fc2 + o] = bf16::from_f32(acc).to_f32();
            }
        }
        out
    }

    fn max_rel(cell: &str, got: &[f32], reference: &[f32]) -> Result<(f64, f64)> {
        let (err, _) = crate::verify::max_abs_rmse(cell, got, reference)?;
        let peak = reference
            .iter()
            .map(|v| f64::from(v.abs()))
            .fold(0.0, f64::max)
            .max(1e-12);
        Ok((err, err / peak))
    }

    fn encode_runtime_half(fp16: bool, values: &[bf16]) -> Result<Vec<bf16>> {
        if !fp16 {
            return Ok(values.to_vec());
        }
        values
            .iter()
            .map(|&v| {
                let x = v.to_f32();
                ensure!(
                    x.is_finite() && x.abs() <= 65_504.0,
                    "vision sm75 FP16 input out of range: {x}"
                );
                Ok(bf16::from_bits(half::f16::from_f32(x).to_bits()))
            })
            .collect()
    }

    fn decode_runtime_half(fp16: bool, values: &[bf16]) -> Vec<f32> {
        if !fp16 {
            return values.iter().map(|v| v.to_f32()).collect();
        }
        values
            .iter()
            .map(|v| half::f16::from_bits(v.to_bits()).to_f32())
            .collect()
    }

    #[test]
    fn sm75_vision_fp16_encoding_roundtrip_and_overflow_bound() -> Result<()> {
        let samples = [
            bf16::from_f32(0.0),
            bf16::from_f32(-0.0),
            bf16::from_f32(1.25),
            bf16::from_f32(-65_280.0),
        ];
        let encoded = encode_runtime_half(true, &samples)?;
        let decoded = decode_runtime_half(true, &encoded);
        for (want, got) in samples.iter().zip(&decoded) {
            assert_eq!(want.to_f32().to_bits(), got.to_bits());
        }
        assert!(encode_runtime_half(true, &[bf16::from_f32(65_536.0)]).is_err());
        assert!(encode_runtime_half(true, &[bf16::NAN]).is_err());
        assert_eq!(encode_runtime_half(false, &samples)?, samples);
        // Axial RoPE tables remain raw BF16 while activations use FP16 stored half on sm_75.
        let cos_bf16 = bf16::from_f32(1.0);
        assert_eq!(cos_bf16.to_bits(), 0x3F80);
        assert_eq!(cos_bf16.to_f32(), 1.0);
        assert_ne!(half::f16::from_bits(cos_bf16.to_bits()).to_f32(), 1.0);
        // Rotation of finite FP16 inputs can exceed 65504 and must fail checked FP16 storage.
        let rotated = 60_000.0_f32 * 1.0_f32.cos() - (-60_000.0_f32) * 1.0_f32.sin();
        assert!(rotated.abs() > 65_504.0);
        assert!(encode_runtime_half(true, &[bf16::from_f32(rotated)]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
    fn vision_binder_probe() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let device = Device::new(0)?;
        let fp16 = device.info.arch.fp16_stored_half();
        let s = &device.stream;
        let (hq, d) = (HQ as usize, D as usize);
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);

        // Attention stage: two images, grids 4x4 and 2x6, one tail tile.
        let grids = [PatchGrid { h: 4, w: 4 }, PatchGrid { h: 2, w: 6 }];
        let packing = PatchPacking::build(&grids)?;
        let kb: Vec<i32> = vec![0, 64, 128];
        let rows = 28usize;
        let krows = 128usize;
        assert_eq!(packing.cu_seqlens(), [0, 16, 28]);
        assert_eq!(packing.k_bases(), kb.as_slice());
        assert_eq!(packing.real_rows(), rows as u32);
        assert_eq!(packing.padded_rows(), krows as u32);
        let mut q_in = vec![bf16::ZERO; hq * rows * d];
        let mut k_in = vec![bf16::ZERO; hq * rows * d];
        for v in q_in.iter_mut().chain(k_in.iter_mut()) {
            *v = bf16::from_f32(rng.next());
        }
        let mut v_pad = vec![bf16::ZERO; hq * krows * d];
        for h in 0..hq {
            for (b, g) in grids.iter().enumerate() {
                let n = (g.h * g.w) as usize;
                for r in 0..n {
                    for j in 0..d {
                        v_pad[(h * krows + kb[b] as usize + r) * d + j] =
                            bf16::from_f32(0.9 * rng.next());
                    }
                }
            }
        }
        let dev_q = s.clone_htod(&encode_runtime_half(fp16, &q_in)?)?;
        let dev_k = s.clone_htod(&encode_runtime_half(fp16, &k_in)?)?;
        let dev_v = s.clone_htod(&encode_runtime_half(fp16, &v_pad)?)?;
        let dev_o = s.alloc_zeros::<bf16>(rows * hq * d)?;
        let bindings = VisionAttnBindings {
            q_in: view(
                &dev_q,
                s,
                [HQ, rows as u32, D],
                [rows as u64 * d as u64, d as u64, 1],
            )?,
            k_in: view(
                &dev_k,
                s,
                [HQ, rows as u32, D],
                [rows as u64 * d as u64, d as u64, 1],
            )?,
            v: view(
                &dev_v,
                s,
                [HQ, krows as u32, D],
                [krows as u64 * d as u64, d as u64, 1],
            )?,
            o: TensorMut(view(
                &dev_o,
                s,
                [rows as u32, HQ, D],
                [hq as u64 * d as u64, d as u64, 1],
            )?),
        };
        let plan = VisionAttnOps::prepare(&device, &VisionSpec::q38(), &packing, bindings)?;
        let req = VisionAttnOps::workspace(&VisionSpec::q38(), &packing)?;
        let scratch_buf = s.alloc_zeros::<u8>(req.bytes as usize)?;
        let (sp, _hold) = scratch_buf.device_ptr(s);
        VisionAttnOps::run(
            &plan,
            s,
            Scratch {
                ptr: sp,
                bytes: req.bytes,
            },
        )?;
        s.synchronize()?;
        let got = decode_runtime_half(fp16, &s.clone_dtoh(&dev_o)?);
        let reference = reference_attn(&grids, &q_in, &k_in, &v_pad, &kb);
        let (err, rel) = max_rel("vision.attn", &got, &reference)?;
        let keys = grids.iter().map(|g| (g.h * g.w) as usize).max().unwrap();
        // BF16 roundings: rotated Q, rotated K, P, O. FP32 reductions: QK over D, softmax sum and PV over the image keys.
        let bound = bf16_chain_bound(4, &[d, keys, keys]) as f32;
        eprintln!("Q38_VISION_ATTN_BINDER max|d|={err:.3e} rel={rel:.3e} bound={bound:.3e}");
        ensure!(
            rel <= f64::from(bound),
            "attention binder output differs from the fp32 reference: rel={rel:.3e} bound={bound:.3e}"
        );

        // Negative control: Q rows swapped between the two images must exceed the bound.
        let mut q_swapped = q_in.clone();
        for h in 0..hq {
            for r in 0..4 {
                let a = (h * rows + r) * d;
                let b = (h * rows + 16 + r) * d;
                for j in 0..d {
                    q_swapped.swap(a + j, b + j);
                }
            }
        }
        let dev_q2 = s.clone_htod(&encode_runtime_half(fp16, &q_swapped)?)?;
        ensure!(
            dev_q2.len() == dev_q.len(),
            "internal control buffer mismatch"
        );
        let bindings2 = VisionAttnBindings {
            q_in: view(
                &dev_q2,
                s,
                [HQ, rows as u32, D],
                [rows as u64 * d as u64, d as u64, 1],
            )?,
            k_in: view(
                &dev_k,
                s,
                [HQ, rows as u32, D],
                [rows as u64 * d as u64, d as u64, 1],
            )?,
            v: view(
                &dev_v,
                s,
                [HQ, krows as u32, D],
                [krows as u64 * d as u64, d as u64, 1],
            )?,
            o: TensorMut(view(
                &dev_o,
                s,
                [rows as u32, HQ, D],
                [hq as u64 * d as u64, d as u64, 1],
            )?),
        };
        let plan2 = VisionAttnOps::prepare(&device, &VisionSpec::q38(), &packing, bindings2)?;
        VisionAttnOps::run(
            &plan2,
            s,
            Scratch {
                ptr: sp,
                bytes: req.bytes,
            },
        )?;
        s.synchronize()?;
        let got2 = decode_runtime_half(fp16, &s.clone_dtoh(&dev_o)?);
        let (_, ctl_rel) = max_rel("vision.attn.control", &got2, &reference)?;
        eprintln!(
            "Q38_VISION_ATTN_CONTROL rel={ctl_rel:.3e} bound={bound:.3e} rel/bound={:.3}",
            ctl_rel / f64::from(bound)
        );
        ensure!(
            ctl_rel > f64::from(bound),
            "negative control was not rejected: rel={ctl_rel:.3e} bound={bound:.3e}"
        );

        // Merger stage: 8 rows, two merged tokens.
        let (mrows, hidden, fc1, fc2) = (
            8usize,
            HIDDEN as usize,
            MERGER_FC1 as usize,
            MERGER_FC2 as usize,
        );
        let tokens = 2usize;
        // Distinct per-row scales separate per-patch from block-wise LayerNorm statistics.
        let x: Vec<bf16> = (0..mrows * hidden)
            .map(|i| bf16::from_f32((1.0 + 0.35 * (i / hidden) as f32) * rng.next()))
            .collect();
        let nw: Vec<bf16> = (0..hidden)
            .map(|_| bf16::from_f32(1.0 + 0.05 * rng.next()))
            .collect();
        let nb: Vec<bf16> = (0..hidden)
            .map(|_| bf16::from_f32(0.05 * rng.next()))
            .collect();
        let w1: Vec<bf16> = (0..fc1 * fc1)
            .map(|_| bf16::from_f32(0.02 * rng.next()))
            .collect();
        let b1: Vec<bf16> = (0..fc1)
            .map(|_| bf16::from_f32(0.05 * rng.next()))
            .collect();
        let w2: Vec<bf16> = (0..fc2 * fc1)
            .map(|_| bf16::from_f32(0.02 * rng.next()))
            .collect();
        let b2: Vec<bf16> = (0..fc2)
            .map(|_| bf16::from_f32(0.05 * rng.next()))
            .collect();
        let dev_x = s.clone_htod(&x)?;
        let dev_nw = s.clone_htod(&nw)?;
        let dev_nb = s.clone_htod(&nb)?;
        let dev_w1 = s.clone_htod(&w1)?;
        let dev_b1 = s.clone_htod(&b1)?;
        let dev_w2 = s.clone_htod(&w2)?;
        let dev_b2 = s.clone_htod(&b2)?;
        let dev_out = s.alloc_zeros::<bf16>(tokens * fc2)?;
        let mk = |rows_: usize, w: usize| [rows_ as u32, w as u32];
        let merger_bindings = VisionMergerBindings {
            x: view(&dev_x, s, mk(mrows, hidden), [hidden as u64, 1])?,
            norm_w: view(&dev_nw, s, [HIDDEN], [1])?,
            norm_b: view(&dev_nb, s, [HIDDEN], [1])?,
            fc1_w: view(&dev_w1, s, mk(fc1, fc1), [fc1 as u64, 1])?,
            fc1_b: view(&dev_b1, s, [MERGER_FC1], [1])?,
            fc2_w: view(&dev_w2, s, mk(fc2, fc1), [fc1 as u64, 1])?,
            fc2_b: view(&dev_b2, s, [MERGER_FC2], [1])?,
            out: TensorMut(view(&dev_out, s, mk(tokens, fc2), [fc2 as u64, 1])?),
        };
        let common = CommonOpsRef::new(&device.ctx)?;
        #[cfg(feature = "cuda")]
        let ops = Ops::new(&device.ctx)?;
        #[cfg(feature = "cuda")]
        let closure = Rc::new(Closure::new(false, "vision binder probe".into()));
        #[cfg(feature = "cuda")]
        let mut blas = Blas::new(&device, &ops, &std::env::temp_dir(), closure)?;
        #[cfg(feature = "rocm")]
        let mut blas = Blas::new(s.clone())?;
        let mplan =
            VisionMergerOps::prepare(&VisionSpec::q38(), merger_bindings, common, &mut blas)?;
        let mreq = VisionMergerOps::workspace(&VisionSpec::q38(), mrows as u32)?;
        let mscratch = s.alloc_zeros::<u8>(mreq.bytes as usize)?;
        let (mp, _mhold) = mscratch.device_ptr(s);
        VisionMergerOps::run(
            &mplan,
            s,
            &blas,
            Scratch {
                ptr: mp,
                bytes: mreq.bytes,
            },
        )?;
        s.synchronize()?;
        let mgot: Vec<f32> = s.clone_dtoh(&dev_out)?.iter().map(|v| v.to_f32()).collect();
        let mw = MergerWeights {
            nw: &nw,
            nb: &nb,
            w1: &w1,
            b1: &b1,
            w2: &w2,
            b2: &b2,
        };
        let mref = reference_merger(&x, mrows, &mw, false);
        let (merr, mrel) = max_rel("vision.merger", &mgot, &mref)?;
        // BF16 roundings: LayerNorm, fc1, GELU, fc2. FP32 reductions: LayerNorm mean and variance over HIDDEN, fc1 and fc2 over MERGER_FC1.
        let mbound = bf16_chain_bound(4, &[hidden, hidden, fc1, fc1]) as f32;
        eprintln!("Q38_VISION_MERGER_BINDER max|d|={merr:.3e} rel={mrel:.3e} bound={mbound:.3e}");
        ensure!(
            mrel <= f64::from(mbound),
            "merger binder output differs from the fp32 reference: rel={mrel:.3e} bound={mbound:.3e}"
        );

        // Negative control: block-wise (post-shuffle) LayerNorm statistics must exceed the bound.
        let mctl = reference_merger(&x, mrows, &mw, true);
        let (_, mctl_rel) = max_rel("vision.merger.control", &mgot, &mctl)?;
        eprintln!(
            "Q38_VISION_MERGER_CONTROL rel={mctl_rel:.3e} bound={mbound:.3e} rel/bound={:.3}",
            mctl_rel / f64::from(mbound)
        );
        ensure!(
            mctl_rel > f64::from(mbound),
            "post-shuffle-norm negative control was not rejected: rel={mctl_rel:.3e} bound={mbound:.3e}"
        );

        eprintln!("Q38_VISION_BINDER_PROBE PASS");
        Ok(())
    }

    /// F64 2x2 window attention from the stored 16-bit inputs, token-major `[rows, 16, 72]`; window `w`
    /// attends to the 4 rows starting at `4 * w + shift` (mod rows).
    fn window_reference(q: &[f32], k: &[f32], v: &[f32], rows: usize, shift: usize) -> Vec<f64> {
        let (hq, d) = (HQ as usize, D as usize);
        let scale = 1.0 / (d as f64).sqrt();
        let mut out = vec![0f64; rows * hq * d];
        for h in 0..hq {
            for row in 0..rows {
                let base = row - row % 4 + shift;
                let keys: Vec<usize> = (0..4).map(|j| (base + j) % rows).collect();
                let s: Vec<f64> = keys
                    .iter()
                    .map(|&key| {
                        (0..d)
                            .map(|c| {
                                f64::from(q[(h * rows + row) * d + c])
                                    * f64::from(k[(h * rows + key) * d + c])
                            })
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let sum: f64 = p.iter().sum();
                for c in 0..d {
                    out[(row * hq + h) * d + c] = keys
                        .iter()
                        .zip(&p)
                        .map(|(&key, &w)| w * f64::from(v[(h * rows + key) * d + c]))
                        .sum::<f64>()
                        / sum;
                }
            }
        }
        out
    }

    /// Window attention against F64 on 280 windows (1,120 rows): the bar is twice the largest error of
    /// rounding the F64 result to the stored 16-bit format; windows shifted by one row must exceed it.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
    fn vision_window_attention_matches_f64_within_twice_the_rounding_floor() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let device = Device::new(0)?;
        let fp16 = device.info.arch.fp16_stored_half();
        let s = &device.stream;
        let (hq, d, rows) = (HQ as usize, D as usize, 1120usize);
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let mut planes = [(); 3].map(|_| vec![bf16::ZERO; hq * rows * d]);
        for (i, plane) in planes.iter_mut().enumerate() {
            for x in plane.iter_mut() {
                *x = bf16::from_f32((0.5 + 0.25 * i as f32) * rng.next());
            }
        }
        let [q, k, v] = &planes;
        let mut devs = Vec::with_capacity(planes.len());
        for p in &planes {
            devs.push(s.clone_htod(&encode_runtime_half(fp16, p)?)?);
        }
        let dev_o = s.alloc_zeros::<bf16>(rows * hq * d)?;
        let head_major = [rows as u64 * d as u64, d as u64, 1];
        let shape = [HQ, rows as u32, D];
        let bindings = VisionAttnBindings {
            q_in: view(&devs[0], s, shape, head_major)?,
            k_in: view(&devs[1], s, shape, head_major)?,
            v: view(&devs[2], s, shape, head_major)?,
            o: TensorMut(view(
                &dev_o,
                s,
                [rows as u32, HQ, D],
                [hq as u64 * d as u64, d as u64, 1],
            )?),
        };
        let spec = VisionSpec {
            rope: false,
            ..VisionSpec::q38()
        };
        let packing = PatchPacking::windows(rows / 4)?;
        let plan = VisionAttnOps::prepare(&device, &spec, &packing, bindings)?;
        let req = VisionAttnOps::workspace(&spec, &packing)?;
        let scratch_buf = s.alloc_zeros::<u8>(req.bytes as usize)?;
        let (sp, _hold) = scratch_buf.device_ptr(s);
        // The caller writes unrotated K into the attention plane.
        let k_plane = plan.padded_key_ptr(&Scratch {
            ptr: sp,
            bytes: req.bytes,
        });
        let (k_ptr, _k_hold) = devs[1].device_ptr(s);
        unsafe {
            super::super::copy::dtod_raw(k_plane, k_ptr, hq * rows * d * 2, s)?;
        }
        VisionAttnOps::run(
            &plan,
            s,
            Scratch {
                ptr: sp,
                bytes: req.bytes,
            },
        )?;
        s.synchronize()?;
        let got = decode_runtime_half(fp16, &s.clone_dtoh(&dev_o)?);
        let decode = |p: &[bf16]| decode_runtime_half(fp16, &encode_runtime_half(fp16, p).unwrap());
        let (qf, kf, vf) = (decode(q), decode(k), decode(v));
        let reference = window_reference(&qf, &kf, &vf, rows, 0);
        let shifted = window_reference(&qf, &kf, &vf, rows, 1);
        let round = |x: f64| -> f64 {
            if fp16 {
                half::f16::from_f64(x).to_f64()
            } else {
                bf16::from_f64(x).to_f64()
            }
        };
        let floor = reference
            .iter()
            .map(|&x| (round(x) - x).abs())
            .fold(0f64, f64::max);
        let max_err = |r: &[f64]| {
            got.iter()
                .zip(r)
                .map(|(&g, &x)| (f64::from(g) - x).abs())
                .fold(0f64, f64::max)
        };
        let (err, control) = (max_err(&reference), max_err(&shifted));
        let bar = 2.0 * floor;
        let pass = err <= bar && control > bar;
        println!(
            "VISION_WINDOW_ATTN fp16={fp16} rows={rows} err={err:.6e} floor={floor:.6e} bar={bar:.6e} shift_control={control:.6e} {}",
            if pass { "PASS" } else { "FAIL" }
        );
        ensure!(
            pass,
            "window attention err {err} vs bar {bar}, control {control}"
        );
        Ok(())
    }
}
