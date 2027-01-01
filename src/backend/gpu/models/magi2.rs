//! MAGI-2 transformer layer on CUDA, BF16 projections/experts with F32 norms, mHC mixes,
//! attention gates/sinks, RoPE tables and router logits.
#[cfg(feature = "cuda")]
pub mod audio;
#[cfg(feature = "cuda")]
pub mod image;
#[cfg(feature = "cuda")]
pub mod render;
#[cfg(feature = "cuda")]
pub mod video;
use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::copy::htod_async;
use crate::backend::gpu::copy::pinned_zeros;
use crate::backend::gpu::engine::moe::residency::{Events, Reader, Ticket};
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::attention::flash::Query;
use crate::backend::gpu::ops::attention::flash::Shape;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::mhc::HcCombOrientation;
use crate::backend::gpu::ops::mhc::HcParams;
use crate::backend::gpu::ops::mhc::HcRounding;
use crate::backend::gpu::ops::mhc::HcUpdate;
use crate::backend::gpu::ops::mhc::MhcOps;
use crate::backend::gpu::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr,
    LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use crate::experts::catalogue::{ExpertCatalogue, ExpertGeometry};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::TensorEntry;
use crate::format::checkpoint::TensorManifest;
use crate::models::magi2::MODALITIES;
use crate::models::magi2::Magi2Moe;
use crate::models::magi2::Magi2Spec;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{
    cell::RefCell,
    collections::VecDeque,
    mem::ManuallyDrop,
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

mod layer;
mod model;
mod pool;
use pool::{chunk_parts, passes};

#[cfg(test)]
mod tests;

/// RMSNorm epsilon of every norm in the layer.
const NORM_EPS: f32 = 1e-6;
/// mHC Sinkhorn rounds and epsilon.
const SINKHORN_ITERS: u32 = 20;
const SINKHORN_EPS: f32 = 1e-12;
/// Clamped SwiGLU parameters: `alpha`, clamp limit and linear-branch offset.
const SWIGLU_ALPHA: f32 = 1.702;
const SWIGLU_LIMIT: f32 = 7.0;
const SWIGLU_OFFSET: f32 = 1.0;
/// Assignments per `moe_head_expert_ffn_t32` block and expert head width.
const EXPERT_TILE: usize = 32;
const EXPERT_WIDTH: usize = 512;
/// Intermediate columns `moe_head_expert_ffn_t32` stages per chunk.
const EXPERT_CHUNK: usize = 128;
/// Two-kernel sm_80+ BF16 expert FFN: 128-row tiles, 49,152 B dynamic + 512 B static shared.
const EXPERT_TILE_SM80: usize = 128;
const EXPERT_SM80_SHARED: usize = 49_152;
const EXPERT_SM80_STATIC_SHARED: usize = 512;

fn split_experts_arch(arch: &crate::backend::setup::DeviceArchitecture) -> bool {
    matches!(
        arch,
        crate::backend::setup::DeviceArchitecture::Cuda(86 | 89 | 90)
    )
}

/// Sub-batch row cap (before pass `budget` clamp) derived once at setup from `DeviceInfo`:
/// fits half of L2 while filling one `down_prob` wave (`sms * 64` rows). `None` on architectures
/// that run `moe_head_expert_ffn_t32` (sm75/sm80/sm120/sm121/ROCm).
fn expert_sub_cap(info: &crate::backend::gpu::DeviceInfo, expert_ffn: usize) -> Option<usize> {
    split_experts_arch(&info.arch).then(|| expert_sub_rows(info.l2_bytes, info.sms, expert_ffn))
}

fn expert_sub_rows(l2_bytes: usize, sms: usize, expert_ffn: usize) -> usize {
    let l2_rows = (l2_bytes / 2) / (expert_ffn * 2);
    let l2_half = if l2_rows > 0 { 1 << l2_rows.ilog2() } else { 0 };
    l2_half.max(sms * 64).max(EXPERT_TILE_SM80) / EXPERT_TILE_SM80 * EXPERT_TILE_SM80
}

/// Dynamic shared bytes of `moe_head_expert_ffn_t32`: `[32, 512]` input, `[32, 128]` hidden
/// 16-bit tiles and two `[16, 16]` F32 stages per warp (57,344 B).
fn expert_shared_bytes() -> usize {
    (EXPERT_TILE * EXPERT_WIDTH + EXPERT_TILE * EXPERT_CHUNK) * 2 + 8 * 2 * 256 * 4
}

/// Rows of one head per `moe_route_heads_sigmoid_rows_f32` block.
const ROUTE_ROWS: usize = 16;

/// Dynamic shared bytes of `moe_route_heads_sigmoid_rows_f32`: the larger of its staged x and its keys and scores.
fn route_shared_bytes(width: usize, experts: usize) -> usize {
    ROUTE_ROWS * width.max(2 * (experts + 1)) * 4
}

/// Dimensions used to size a layer workspace.
#[derive(Clone, Copy)]
struct WorkShape {
    hidden: usize,
    streams: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    dense_ffn: usize,
    ffn: usize,
    moe_mid: usize,
    route_heads: usize,
    top_k: usize,
    experts: usize,
    expert_ffn: usize,
    expert_sub: Option<usize>,
}

impl WorkShape {
    fn of(spec: &Magi2Spec, expert_sub: Option<usize>) -> Self {
        Self {
            hidden: spec.hidden,
            streams: spec.streams,
            heads: spec.heads,
            kv_heads: spec.kv_heads,
            head_dim: spec.head_dim,
            dense_ffn: spec.dense_ffn,
            ffn: spec.moe.shared_ffn,
            moe_mid: spec.moe_mid(),
            route_heads: spec.moe.heads,
            top_k: spec.moe.top_k,
            experts: spec.moe.experts,
            expert_ffn: spec.moe.expert_ffn,
            expert_sub,
        }
    }
}

fn contribution_rows(rows: usize, k: usize, experts: usize, batch: usize) -> usize {
    let mean = (rows * k * batch.min(experts)).div_ceil(experts);
    rows.max(mean).next_multiple_of(EXPERT_TILE)
}

#[derive(Clone, Copy)]
struct Blocks {
    query: usize,
    cache_norm: bool,
}

impl Blocks {
    fn whole(rows: usize) -> Self {
        Self {
            query: rows,
            cache_norm: true,
        }
    }
}

/// Peak live bytes of the layer phases, excluding state, RoPE and weights.
fn layer_work_bytes(
    rows: usize,
    shape: WorkShape,
    batch: usize,
    page: usize,
    blocks: Blocks,
) -> usize {
    let r = |bytes: usize| bytes.div_ceil(page) * page;
    let (h, n, d) = (shape.hidden, shape.streams, shape.head_dim);
    let c = rows.min(MLP_ROWS);
    let block = r(c * h * 2);
    let common = 2 * r(rows * n * 4) + r(rows * n * n * 4) + 3 * block;
    let q = shape.heads * d;
    let kv = shape.kv_heads * d;
    let gate = r(rows * shape.heads * 4);
    let attn = gate
        + r(rows * q * 2)
        + 2 * r(rows * (kv + d) * 2)
        + (r(c * h * 4) + r(c * (q + 2 * kv) * 2)).max(r(blocks.query.min(rows).max(c) * q * 2));
    let mlp = |width| r(c * width * 4) + r(c * width * 2);
    let b = batch.min(shape.experts);
    let j = contribution_rows(rows, shape.top_k, shape.experts, b);
    let slots = r(shape.route_heads * shape.experts * 4);
    let routes = r(rows * shape.route_heads * shape.top_k * 4);
    let h_sub = shape
        .expert_sub
        .map_or(0, |cap| r(cap.min(j) * shape.expert_ffn * 2));
    let experts = 6 * routes
        + 2 * slots
        + page
        + r(rows * EXPERT_WIDTH * 4)
        + r(j * EXPERT_WIDTH * 4)
        + h_sub
        + 4 * r((j.div_ceil(EXPERT_TILE) + b) * 4);
    let moe = r(rows * shape.moe_mid * 2)
        + if blocks.cache_norm {
            r(rows * h * 2)
        } else {
            block
        }
        + (2 * mlp(shape.ffn) + 2 * block).max(experts);
    common + attn.max(mlp(shape.dense_ffn)).max(moe)
}

/// Device bytes `Layer::upload_weights` allocates for layer `layer` (each `CudaSlice` rounded up
/// to `page`).
fn streamed_layer_bytes(spec: &Magi2Spec, layer: usize, page: usize) -> usize {
    layer_bytes(spec, layer, |bytes| bytes.next_multiple_of(page))
}

fn layer_bytes(spec: &Magi2Spec, layer: usize, round: impl Fn(usize) -> usize + Copy) -> usize {
    let m = spec.modalities(layer);
    let h = spec.hidden;
    let q = spec.heads * spec.head_dim;
    let qkv = q + 2 * spec.kv_heads * spec.head_dim;
    let wide = spec.streams * h;
    let mix = 2 * spec.streams + spec.streams * spec.streams;
    let is_moe = spec.moe.layers.contains(&layer);
    let common: usize = [
        m * h * 4,
        m * spec.heads * h * 4,
        m * qkv * h * 2,
        m * h * q * 2,
        m * spec.head_dim * 4,
        m * spec.head_dim * 4,
        spec.heads * 4,
        (if is_moe { MODALITIES } else { m }) * h * 4,
    ]
    .into_iter()
    .map(round)
    .sum();
    let sites = 2 * (round(m * mix * wide * 4) + round(mix * 4) + round(3 * 4));
    let mlp: usize = if is_moe {
        let moe = &spec.moe;
        let routed = moe.heads * moe.experts;
        let mid = spec.moe_mid();
        let d_head = mid / moe.heads;
        [
            mid * h * 2,
            h * mid * 2,
            2 * moe.shared_ffn * h * 2,
            h * moe.shared_ffn * 2,
            MODALITIES * 2 * moe.modality_ffn * h * 2,
            MODALITIES * h * moe.modality_ffn * 2,
            routed * d_head * 4,
            routed * 4,
        ]
        .into_iter()
        .map(round)
        .sum()
    } else {
        round(m * 2 * spec.dense_ffn * h * 2) + round(m * h * spec.dense_ffn * 2)
    };
    common + sites + mlp
}

/// A streamed dense layer is the only streamed weight set in flight.
fn streamed_pair_bytes(spec: &Magi2Spec, streamed: &[bool]) -> usize {
    let mut previous_moe = 0;
    let mut peak = 0;
    for (i, &load) in streamed.iter().enumerate() {
        let bytes = if load {
            streamed_layer_bytes(spec, i, ALIGN)
        } else {
            0
        };
        let moe = spec.moe.layers.contains(&i);
        peak = peak.max(bytes + if moe { previous_moe } else { 0 });
        previous_moe = if moe { bytes } else { 0 };
    }
    peak
}

/// Pre/post adapters run outside the streamed layer interval.
fn forward_reservation_bytes(
    spec: &Magi2Spec,
    page: usize,
    counts: [usize; 3],
    streamed: usize,
    batch: usize,
    expert_sub: Option<usize>,
) -> Result<usize> {
    Ok(forward_plan(spec, page, counts, streamed, batch, None, expert_sub)?.0)
}

/// None prices the minimum. Setup selects whole phases within the available bytes.
fn forward_plan(
    spec: &Magi2Spec,
    page: usize,
    counts: [usize; 3],
    streamed: usize,
    batch: usize,
    available: Option<usize>,
    expert_sub: Option<usize>,
) -> Result<(usize, Blocks)> {
    let rows = counts
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .context("MAGI-2 row count overflow")?;
    let routes = rows
        .checked_mul(spec.moe.heads)
        .and_then(|n| n.checked_mul(spec.moe.top_k));
    ensure!(
        rows > 0 && routes.is_some_and(|n| n <= i32::MAX as usize),
        "MAGI-2 routing index capacity exceeded for {rows} rows"
    );
    let bytes = |blocks| forward_bytes(spec, page, counts, streamed, batch, blocks, expert_sub);
    let c = rows.min(MLP_ROWS);
    let mut blocks = Blocks {
        query: c,
        cache_norm: rows <= c,
    };
    if let Some(free) = available {
        let need = bytes(blocks);
        ensure!(
            free >= need,
            "MAGI-2 forward needs {need} bytes, only {free} available"
        );
        blocks.query = if bytes(Blocks {
            query: rows,
            ..blocks
        }) <= free
        {
            rows
        } else {
            ensure!(
                c.is_multiple_of(Flash::tile(spec.head_dim)?),
                "unaligned MAGI-2 Flash block"
            );
            c
        };
        blocks.cache_norm = bytes(Blocks {
            cache_norm: true,
            ..blocks
        }) <= free;
    }
    Ok((bytes(blocks), blocks))
}

fn forward_bytes(
    spec: &Magi2Spec,
    page: usize,
    counts: [usize; 3],
    streamed: usize,
    batch: usize,
    blocks: Blocks,
    expert_sub: Option<usize>,
) -> usize {
    let rows: usize = counts.iter().sum();
    let r = align;
    let wide = spec.streams * spec.hidden;
    let [video, audio, text] = counts;
    let input = (video * spec.video_in)
        .max(audio * spec.audio_in)
        .max(text * spec.text_in);
    let shape = WorkShape::of(spec, expert_sub);
    let adapters = r(rows.min(MLP_ROWS) * wide * 4)
        + r(rows * crate::models::magi2::SamplerConfig::OFFICIAL.time_channels * 4)
        + r(input * 4);
    let layers = layer_work_bytes(rows, shape, batch, ALIGN, blocks)
        + r(rows * spec.rotary_dim() * 4)
        + streamed;
    (r(rows * wide * 2) + r(rows * spec.heads * 4) + adapters.max(layers)).next_multiple_of(page)
}

fn layer_tables(
    manifest: &TensorManifest,
    layer: usize,
) -> impl Iterator<Item = (&str, &TensorEntry)> {
    let prefix = format!("block.layers.{layer}.");
    manifest.entries.iter().filter_map(move |(name, entry)| {
        let role = name.strip_prefix(&prefix)?;
        (!role.starts_with("mlp.moe_mlp.W_")).then_some((role, entry))
    })
}

fn layer_weight_bytes(manifest: &TensorManifest, layer: usize) -> usize {
    layer_tables(manifest, layer).map(|(_, e)| e.bytes).sum()
}

struct SupplyBudget {
    segment: usize,
    page: usize,
    device_reserve: usize,
    host_reserve: usize,
    alignment: usize,
    unified: bool,
    expert_sub: Option<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Placement {
    Device,
    Pinned,
    Disk,
}

struct HostLayer<B = PinnedHostSlice<u8>> {
    bytes: B,
    spans: Vec<(String, usize, usize)>,
}

type LayerFiles = Vec<(String, TensorEntry, Arc<SpanReader>)>;

/// Registered before upload and unregistered after all uploads finish. Failed unregistration retains the allocation.
struct Registered(ManuallyDrop<AlignedBytes>, Arc<cudarc::driver::CudaContext>);

impl Drop for Registered {
    fn drop(&mut self) {
        let status = self.1.synchronize().and_then(|()| {
            // SAFETY: all uploads have completed and the mapping is still owned.
            unsafe { cudarc::driver::sys::cuMemHostUnregister(self.0.as_ptr() as *mut _).result() }
        });
        if status.is_ok() {
            // SAFETY: only a successful unregister releases the mapping.
            unsafe { ManuallyDrop::drop(&mut self.0) };
        }
        self.1.record_err(status);
    }
}

enum Home {
    Device(Box<Weights>),
    Pinned(HostLayer<Registered>),
    Disk(Arc<LayerFiles>),
}

/// Rows of one dense-MLP pass.
const MLP_ROWS: usize = 8192;
const READ_SPAN_BYTES: usize = 32 << 20;

pub(crate) type RowRuns<'a> = (&'a [(usize, usize, usize)], &'a [(usize, usize)]);
type SetRuns<'a> = (&'a [(usize, usize, usize)], &'a [(usize, usize, usize)]);
type Offset<'a> = (&'a CudaSlice<bf16>, usize);

/// One mHC site: F32 `proj` `[sets * 24, streams * hidden]`, `bias` `[24]` and unit `scale` `[3]`.
struct MhcSite {
    proj: Span<f32>,
    bias: Span<f32>,
    scale: Span<f32>,
}

struct Kernels {
    norm: CudaFunction,
    rotary_q: CudaFunction,
    rotary_kv: CudaFunction,
    swiglu: CudaFunction,
    gate: CudaFunction,
    to_f32: CudaFunction,
    add: CudaFunction,
    adapter: CudaFunction,
    ordered: CudaFunction,
    route: CudaFunction,
    slot_counts: CudaFunction,
    slot_scatter: CudaFunction,
    group_order: CudaFunction,
    experts: CudaFunction,
    experts_sm80: Option<(CudaFunction, CudaFunction)>,
    combine_range: CudaFunction,
    mixes: CudaFunction,
}

/// Weights of one layer; per-modality tensors keep `[sets * out, in]`.
struct Weights {
    attention_norm: Span<f32>,
    linear_g: Span<f32>,
    linear_qkv: Span<bf16>,
    linear_proj: Span<bf16>,
    q_norm: Span<f32>,
    k_norm: Span<f32>,
    sinks: Span<f32>,
    mlp_norm: Span<f32>,
    mlp: Mlp,
    sites: [MhcSite; 2],
}

enum Mlp {
    Dense {
        gate_up: Span<bf16>,
        down: Span<bf16>,
    },
    Moe(Box<MoeWeights>),
}

struct MoeWeights {
    split: Span<bf16>,
    merge: Span<bf16>,
    shared_fc1: Span<bf16>,
    shared_fc2: Span<bf16>,
    modality_fc1: Span<bf16>,
    modality_fc2: Span<bf16>,
    gate: Span<f32>,
    bias: Span<f32>,
}

/// One MoE layer's `W_gate_up` and `W_down` in their shards.
#[derive(Clone)]
struct ExpertFiles {
    dir: PathBuf,
    planes: [TensorEntry; 2],
}

#[derive(Clone, Copy)]
enum Batch {
    Device(usize),
    Host(usize),
    Disk,
}

struct SupplyPlan {
    staging: usize,
    width: usize,
    device: usize,
    host: usize,
    ring: usize,
    depth: usize,
}

/// The reader drains DMA before the device batches and pinned cache are dropped.
pub struct ExpertPool {
    reader: Reader,
    buffers: Vec<PinnedHostSlice<u8>>,
    rt: Rc<Runtime>,
    admitted: [usize; 3],
    workspace: (usize, usize),
    blocks: Blocks,
    turn: usize,
    failed: bool,
    indices: Vec<usize>,
    layers: Rc<Vec<Layer>>,
    copy: Arc<CudaStream>,
    entries: Vec<CudaSlice<u8>>,
    host: Vec<PinnedHostSlice<bf16>>,
    batches: Vec<Batch>,
    order: Vec<usize>,
    pending: VecDeque<(usize, u32)>,
    issued: usize,
    width: usize,
    gate_bytes: usize,
    events: Events,
    consumed: Vec<Option<Ticket>>,
    ready: VecDeque<(usize, usize, Ticket)>,
    loaded: u64,
}

pub struct Layer {
    rt: Rc<Runtime>,
    home: Home,
    experts: Option<ExpertFiles>,
    index: usize,
    upload_bytes: usize,
    sets: usize,
    streams: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ffn: usize,
    moe_mid: usize,
    rotary: usize,
    moe: Magi2Moe,
    expert_sub: Option<usize>,
}

fn in_sets((start, len, modality): (usize, usize, usize), sets: usize) -> (usize, usize, usize) {
    (start, len, if sets == 1 { 0 } else { modality })
}

#[cfg(test)]
fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[cfg(test)]
fn bf16s(bytes: &[u8]) -> Vec<bf16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

fn ptr<T: DeviceRepr>(slice: &CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    slice.device_ptr(s).0
}

fn ptr_mut<T: DeviceRepr>(slice: &mut CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    slice.device_ptr_mut(s).0
}

/// The same 16-bit storage viewed as FP16 (FP16 storage below sm80).
pub(in crate::backend::gpu) fn as_f16(t: Tensor<bf16, 2>) -> Result<Tensor<half::f16, 2>> {
    unsafe { Tensor::new(t.ptr, t.shape, t.stride, t.span_bytes) }
}

fn grid(elements: usize) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (
            u32::try_from(elements.div_ceil(256).clamp(1, 65_535))?,
            1,
            1,
        ),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}

struct Runtime {
    device: Device,
    blas: Blas,
    mhc: MhcOps,
    kernels: Kernels,
    half: bool,
    fault_modules: Vec<(&'static str, Arc<CudaModule>)>,
    #[cfg(test)]
    route_module: Arc<CudaModule>,
}

impl Runtime {
    fn new(ordinal: usize, runtime: &Path) -> Result<Rc<Self>> {
        let device = Device::new(ordinal)?;
        let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                false,
                "MAGI-2".into(),
            )),
        )?;
        let mhc = MhcOps::new(&device.ctx)?;
        let act = crate::backend::gpu::cubin::module(&device.ctx, "act")?;
        let norm = crate::backend::gpu::cubin::module(&device.ctx, "norm")?;
        let moe_ffn = crate::backend::gpu::cubin::module(&device.ctx, "moe_ffn")?;
        let route = crate::backend::gpu::cubin::module(&device.ctx, "moe_route")?;
        let mixes_rows = crate::backend::gpu::cubin::module(&device.ctx, "mhc_mixes_rows")?;
        let vision = crate::backend::gpu::cubin::module(&device.ctx, "vision_ops")?;
        let ffn = |name| crate::backend::gpu::cubin::bind(&moe_ffn, "moe_ffn", name);
        let kernels = Kernels {
            ordered: crate::backend::gpu::cubin::bind(&vision, "vision_ops", "linear_ordered_f32")?,
            norm: crate::backend::gpu::cubin::bind(&norm, "norm", "rms_norm_f32w")?,
            rotary_q: crate::backend::gpu::cubin::bind(&norm, "norm", "rmsnorm_rotary_q_f32")?,
            rotary_kv: crate::backend::gpu::cubin::bind(&norm, "norm", "rmsnorm_rotary_kv_f32")?,
            swiglu: crate::backend::gpu::cubin::bind(&act, "act", "swiglu_clamped_split")?,
            gate: crate::backend::gpu::cubin::bind(&act, "act", "sigmoid_gate_heads_f32")?,
            to_f32: crate::backend::gpu::cubin::bind(&act, "act", "stored_half_to_f32")?,
            add: crate::backend::gpu::cubin::bind(&act, "act", "residual_scale")?,
            adapter: crate::backend::gpu::cubin::bind(&act, "act", "add_bias_f32_head_to_bf16")?,
            route: crate::backend::gpu::cubin::bind(
                &route,
                "moe_route",
                "moe_route_heads_sigmoid_rows_f32",
            )?,
            slot_counts: crate::backend::gpu::cubin::bind(
                &route,
                "moe_route",
                "moe_route_slot_counts",
            )?,
            slot_scatter: crate::backend::gpu::cubin::bind(
                &route,
                "moe_route",
                "moe_route_slot_scatter",
            )?,
            group_order: crate::backend::gpu::cubin::bind(
                &route,
                "moe_route",
                "moe_route_group_order",
            )?,
            experts: ffn("moe_head_expert_ffn_t32")?,
            experts_sm80: split_experts_arch(&device.info.arch)
                .then(|| {
                    Ok::<_, anyhow::Error>((
                        ffn("moe_head_expert_ffn_gate_up_act_sm80")?,
                        ffn("moe_head_expert_ffn_down_prob_sm80")?,
                    ))
                })
                .transpose()?,
            combine_range: ffn("moe_combine_ordered_range_f32")?,
            mixes: crate::backend::gpu::cubin::bind(
                &mixes_rows,
                "mhc_mixes_rows",
                "mhc_mixes_rows_column_first",
            )?,
        };
        let fault_modules = vec![
            ("act", act.clone()),
            ("norm", norm.clone()),
            ("mhc", mhc.module().clone()),
            ("moe_route", route.clone()),
            ("moe_ffn", moe_ffn.clone()),
            ("mhc_mixes_rows", mixes_rows.clone()),
        ];
        Ok(Rc::new(Self {
            half: device.info.arch.fp16_stored_half(),
            device,
            blas,
            mhc,
            kernels,
            fault_modules,
            #[cfg(test)]
            route_module: route,
        }))
    }

    fn prepare_faults(&self, s: &Arc<CudaStream>) -> Result<()> {
        for (_, module) in &self.fault_modules {
            crate::backend::gpu::cubin::prepare_fp16_store_at(self.half, s, module)?;
        }
        Ok(())
    }

    fn finish_faults(&self, s: &Arc<CudaStream>, label: &str) -> Result<()> {
        for (name, module) in &self.fault_modules {
            crate::backend::gpu::cubin::finish_fp16_store_at(
                self.half,
                s,
                module,
                &format!("{label} {name} output"),
            )?;
        }
        Ok(())
    }

    fn widen(&self, values: &[bf16]) -> Vec<f32> {
        if self.half {
            values
                .iter()
                .map(|v| f32::from(half::f16::from_bits(v.to_bits())))
                .collect()
        } else {
            values.iter().map(|&v| f32::from(v)).collect()
        }
    }
}

/// Modality of each `Tokens` row block: video, audio, text, ref_audios, ref_visuals.
const KIND_MODALITY: [usize; 5] = [0, 1, 2, 1, 0];

/// One packed sequence, rows `video | audio | text | ref_audios | ref_visuals`: F32 features
/// `[rows, in]` per block, 4-axis coords `[rows, 10]` and per-row diffusion time.
pub struct Tokens<'a> {
    pub video: &'a [f32],
    pub audio: &'a [f32],
    pub text: &'a [f32],
    pub ref_audios: &'a [f32],
    pub ref_visuals: &'a [f32],
    pub coords: &'a [f32],
    pub time: &'a [f32],
}

/// `PostAdapter` output of one sequence: F32 `[video rows, video_in]` and
/// `[audio rows, audio_in]`.
pub struct Velocity {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

/// MAGI-2 transformer on one device: `PreAdapter` (F32 linears per modality, diffusion-time
/// embedding over the leading `time_channels` columns, BF16 cast), every layer and `PostAdapter`
/// (unweighted F32 RMSNorm and F32 linear for video and audio rows).
pub struct Model {
    rt: Rc<Runtime>,
    dir: PathBuf,
    manifest: Arc<TensorManifest>,
    checkpoint: Arc<MappedCheckpoint>,
    spec: Magi2Spec,
    time_channels: usize,
    /// `(weight [streams * hidden, in], bias [streams * hidden])` of video, audio, text.
    embed: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    /// `final_linear_{video,audio}.weight [in, streams * hidden]` F32.
    head: Vec<CudaSlice<f32>>,
    bands: Vec<f32>,
    expert_sub: Option<usize>,
}

unsafe fn allocate<T: DeviceRepr>(s: &Arc<CudaStream>, len: usize) -> Result<CudaSlice<T>> {
    unsafe { s.alloc(len) }.with_context(|| format!("allocate {} bytes", len * size_of::<T>()))
}

const ALIGN: usize = 256;
fn align(bytes: usize) -> usize {
    bytes.next_multiple_of(ALIGN)
}

struct Workspace(Option<Flash>);
impl Drop for Workspace {
    fn drop(&mut self) {
        let lse = self.0.take().unwrap().lse;
        let s = lse.stream().clone();
        let base = lse.leak();
        let ctx = s.context();
        ctx.record_err(ctx.synchronize());
        // SAFETY: all streams are drained and the last owner holds the cuMemAlloc base.
        ctx.record_err(unsafe { cudarc::driver::result::free_sync(base) });
    }
}

#[derive(Clone)]
struct Arena {
    flash: Rc<RefCell<Workspace>>,
    start: u64,
    end: u64,
}
struct Span<T>(ManuallyDrop<CudaSlice<T>>, Option<Rc<RefCell<Workspace>>>);
impl<T> Deref for Span<T> {
    type Target = CudaSlice<T>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl<T> DerefMut for Span<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
impl<T> Drop for Span<T> {
    fn drop(&mut self) {
        // SAFETY: the handle is taken exactly once. Only standalone allocations own their pointer.
        let slice = unsafe { ManuallyDrop::take(&mut self.0) };
        if self.1.is_some() {
            slice.leak();
        }
    }
}
impl Arena {
    fn new(s: &Arc<CudaStream>, shape: WorkShape, rows: usize, bytes: usize) -> Result<Self> {
        ensure!(bytes.is_multiple_of(ALIGN), "unaligned forward workspace");
        s.context().bind_to_thread()?;
        let lse = align(rows * shape.heads * 4);
        let prefix = lse + rows * shape.streams * shape.hidden * 2;
        ensure!(prefix <= bytes, "short MAGI-2 state workspace");
        let heads = [shape.heads, shape.kv_heads, shape.head_dim];
        let f = Flash::with_workspace(s.clone(), rows, heads, |s, n| {
            // SAFETY: the LSE starts at the base, owned by Workspace.
            let base = unsafe { cudarc::driver::result::malloc_sync(bytes) }
                .with_context(|| format!("MAGI-2 cuMemAlloc {bytes} bytes"))?;
            Ok(unsafe { s.upgrade_device_ptr(base, n) })
        })?
        .with_full_single_probability()?;
        let base = ptr(&f.lse, s);
        let flash = Rc::new(RefCell::new(Workspace(Some(f))));
        // SAFETY: the LSE and state prefix fits the live allocation.
        unsafe {
            cudarc::driver::result::memset_d8_async(base, 0, prefix, s.cu_stream())?;
        }
        #[cfg(test)]
        tests::dirty(s, base + prefix as u64, bytes - prefix)?;
        Ok(Self {
            flash,
            start: base + lse as u64,
            end: base + bytes as u64,
        })
    }
    fn take<T: DeviceRepr>(&mut self, s: &Arc<CudaStream>, len: usize) -> Result<Span<T>> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .context("MAGI-2 span size overflow")?;
        let addr = self.start;
        let left = self.end.saturating_sub(addr);
        self.start = addr
            .checked_add(
                bytes
                    .checked_next_multiple_of(ALIGN)
                    .context("span alignment overflow")? as u64,
            )
            .filter(|&v| v <= self.end)
            .with_context(|| format!("MAGI-2 span {bytes} bytes exceeds {left} left"))?;
        // SAFETY: the disjoint, aligned region stays in the LSE owner; Span never frees its address.
        Ok(Span(
            ManuallyDrop::new(unsafe { s.upgrade_device_ptr(addr, len) }),
            Some(self.flash.clone()),
        ))
    }
    fn copy<T: DeviceRepr>(&mut self, s: &Arc<CudaStream>, src: &[T]) -> Result<Span<T>> {
        let mut dst = self.take(s, src.len())?;
        s.memcpy_htod(src, &mut *dst)?;
        Ok(dst)
    }
}

struct Work {
    scratch: Arena,
    blocks: Blocks,
    rows: usize,
    pre: Span<f32>,
    post: Span<f32>,
    comb: Span<f32>,
    collapsed: Span<bf16>,
    normed: Span<bf16>,
    out: Span<bf16>,
}

struct AttentionWork {
    rows: usize,
    qkv: Span<bf16>,
    q: Span<bf16>,
    k: Span<bf16>,
    v: Span<bf16>,
}

struct MoeWork {
    routed_acc: Span<f32>,
    ids: Span<i32>,
    probs: Span<f32>,
    contrib: Span<f32>,
    counts: Span<i32>,
    fill: Span<i32>,
    fault: Span<i32>,
    token: Span<i32>,
    row: Span<i32>,
    order: Span<i32>,
    place: Span<i32>,
}
