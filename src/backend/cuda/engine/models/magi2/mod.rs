//! MAGI-2-preview transformer layer (the publisher's `TransformerLayer`, dense or `moe_layers`,
//! inference/model/magi2_preview.py at f68a0f9b) on CUDA, BF16 with F32 norms, mHC mixes, RoPE
//! tables, sink logits and router logits.
#[cfg(feature = "cuda")]
pub mod audio;
#[cfg(feature = "cuda")]
pub mod image;
#[cfg(feature = "cuda")]
pub mod render;
#[cfg(feature = "cuda")]
pub mod video;
use super::super::super::Device;
use super::super::super::engine::contracts::Tensor;
use super::super::super::engine::contracts::TensorMut;
use super::super::super::engine::contracts::view;
use super::super::super::engine::copy::htod_async;
use super::super::super::engine::copy::pinned_zeros;
use super::super::super::ops::attention::flash::Flash;
use super::super::super::ops::attention::flash::Query;
use super::super::super::ops::attention::flash::RowWindow;
use super::super::super::ops::attention::flash::RowWindows;
use super::super::super::ops::attention::flash::Shape;
use super::super::super::ops::blas::Blas;
use super::super::super::ops::mhc::HcCombOrientation;
use super::super::super::ops::mhc::HcParams;
use super::super::super::ops::mhc::HcRounding;
use super::super::super::ops::mhc::HcUpdate;
use super::super::super::ops::mhc::MhcOps;
use crate::backend::gpu::{
    CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
    DeviceRepr, LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::TensorManifest;
use crate::models::magi2::MODALITIES;
use crate::models::magi2::Magi2Moe;
use crate::models::magi2::Magi2Spec;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{collections::HashMap, path::Path, rc::Rc, sync::Arc};

mod refiner;
pub use refiner::{Refiner, RefinerLayer, RefinerSpec, Window, WindowPlan};
mod layer;
mod model;
mod pool;
use pool::{assignment_passes, chunk_parts, passes};
#[cfg(test)]
use pool::{contiguous_runs, overlap, plane_at};

#[cfg(test)]
mod tests;

/// `MultiModalityRMSNorm` epsilon of every norm in the layer.
const NORM_EPS: f32 = 1e-6;
/// `MHCHandler` sinkhorn rounds and epsilon.
const SINKHORN_ITERS: u32 = 20;
const SINKHORN_EPS: f32 = 1e-12;
/// swiglu7: `alpha`, clamp limit and the linear-branch offset.
const SWIGLU_ALPHA: f32 = 1.702;
const SWIGLU_LIMIT: f32 = 7.0;
const SWIGLU_OFFSET: f32 = 1.0;
/// Assignments per `moe_head_expert_ffn_t64` block; the expert head width the kernel computes.
const EXPERT_TILE: usize = 64;
const EXPERT_WIDTH: usize = 256;

/// Intermediate columns `moe_head_expert_ffn_t64` stages per chunk.
const EXPERT_CHUNK: usize = 128;

/// Dynamic shared bytes of `moe_head_expert_ffn_t64`: the `[64, 256]` input and `[64, 128]` hidden
/// 16-bit tiles and two `[16, 16]` F32 stages for each of 8 warps (65,536 B).
fn expert_shared_bytes() -> usize {
    (EXPERT_TILE * EXPERT_WIDTH + EXPERT_TILE * EXPERT_CHUNK) * 2 + 8 * 2 * 256 * 4
}

/// The dimensions `Work::shared` sizes its buffers from.
#[derive(Clone, Copy)]
struct WorkShape {
    hidden: usize,
    streams: usize,
    heads: usize,
    head_dim: usize,
    dense_ffn: usize,
    ffn: usize,
    route_heads: usize,
    top_k: usize,
    experts: usize,
}

impl WorkShape {
    fn of(spec: &Magi2Spec) -> Self {
        Self {
            hidden: spec.hidden,
            streams: spec.streams,
            heads: spec.heads,
            head_dim: spec.head_dim,
            dense_ffn: spec.dense_ffn,
            ffn: spec.moe.shared_ffn,
            route_heads: spec.moe.heads,
            top_k: spec.moe.top_k,
            experts: spec.moe.experts,
        }
    }
}

/// Device bytes a forward of `rows` tokens holds while its layers run: the shared work set, the
/// BF16 state pair, the RoPE table and the time embedding, each allocation rounded up to the 2
/// MiB allocation page.
fn forward_bytes(spec: &Magi2Spec, time_channels: usize, rows: usize) -> usize {
    let page = 2 << 20;
    let wide = spec.streams * spec.hidden;
    let rotary = 3 * (spec.head_dim / 8) * 2;
    let round = |bytes: usize| bytes.div_ceil(page) * page;
    Work::shared_bytes(rows, WorkShape::of(spec), page)
        + 2 * round(rows * wide * 2)
        + round(rows * rotary * 4)
        + round(rows * time_channels * 4)
}

/// Device bytes `Layer::upload_weights` allocates for layer `layer` (each `CudaSlice` rounded up
/// to `page`).
fn streamed_layer_bytes(spec: &Magi2Spec, layer: usize, page: usize) -> usize {
    let round = |bytes: usize| bytes.div_ceil(page) * page;
    let m = spec.modalities(layer);
    let h = spec.hidden;
    let q = spec.heads * spec.head_dim;
    let qkv = q + 2 * spec.kv_heads * spec.head_dim;
    let wide = spec.streams * h;
    let mix = 2 * spec.streams + spec.streams * spec.streams;
    let is_moe = spec.moe.layers.contains(&layer);
    let common: usize = [
        m * h * 4,
        m * spec.heads * h * 2,
        m * qkv * h * 2,
        m * h * q * 2,
        m * spec.head_dim * 4,
        m * spec.head_dim * 4,
        spec.sink_tokens * spec.heads * 4,
        (if is_moe { MODALITIES } else { m }) * h * 4,
    ]
    .into_iter()
    .map(round)
    .sum();
    let sites = 2 * (m * round(mix * wide * 4) + round(mix * 4) + round(3 * 4));
    let mlp: usize = if is_moe {
        let moe = &spec.moe;
        let routed = moe.heads * moe.experts;
        let d_head = h / moe.heads;
        [
            h * h * 2,
            h * h * 2,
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

/// Peak device bytes of simultaneously live streamed layer weights over the layer order: the
/// largest adjacent current+next pair where each layer in `streamed` is streamed from host.
fn streamed_pair_bytes(spec: &Magi2Spec, streamed: &[bool]) -> usize {
    let page = 2 << 20;
    let bytes = |i: usize| {
        if streamed[i] {
            streamed_layer_bytes(spec, i, page)
        } else {
            0
        }
    };
    match streamed.len() {
        0 => 0,
        1 => bytes(0),
        n => (0..n - 1)
            .map(|i| bytes(i) + bytes(i + 1))
            .max()
            .unwrap_or(0),
    }
}

/// Counted device bytes reserved beside the expert pool for a forward of `rows` tokens:
/// `forward_bytes`, the peak current+next streamed layer weight pair, Flash LSE, the step's
/// MoE tile descriptor uploads and 3-plane pool rounding, bounded below by the pre/post-adapter
/// peaks.
fn forward_reservation_bytes(
    spec: &Magi2Spec,
    time_channels: usize,
    rows: usize,
    streamed_pair: usize,
) -> usize {
    let page = 2 << 20;
    let round = |bytes: usize| bytes.div_ceil(page) * page;
    let wide = spec.streams * spec.hidden;
    let rotary = 3 * (spec.head_dim / 8) * 2;
    let flash_lse = round(rows * spec.heads * 4);
    let slots = spec.moe.heads * spec.moe.experts;
    let routes = rows * spec.moe.heads * spec.moe.top_k;
    let max_tiles = slots + routes / EXPERT_TILE;
    let step_temps = 4 * round(max_tiles * 4) + 3 * page;
    let layer_peak =
        forward_bytes(spec, time_channels, rows) + streamed_pair + flash_lse + step_temps;
    let max_in = spec.video_in.max(spec.audio_in).max(spec.text_in);
    let pre_peak = 2 * round(rows * wide * 2)
        + round(rows * rotary * 4)
        + round(rows * time_channels * 4)
        + round(rows * wide * 4)
        + round(rows * max_in * 4)
        + 3 * page;
    let post_peak = round(rows * wide * 2)
        + round(rows * wide * 4)
        + round(rows * spec.video_in.max(spec.audio_in) * 4)
        + 3 * page;
    layer_peak.max(pre_peak).max(post_peak)
}

/// Device bytes of layer `layer`'s non-expert weights as `Layer::host_tables` holds them:
/// every tensor under the layer but the routed experts and `mhc_norm.weight` (folded into the
/// `fn`s), each `mhc_phi_fused_*` once per weight set.
fn layer_weight_bytes(spec: &Magi2Spec, manifest: &TensorManifest, layer: usize) -> usize {
    let prefix = format!("block.layers.{layer}.");
    let sets = spec.modalities(layer);
    manifest
        .entries
        .iter()
        .filter_map(|(name, entry)| name.strip_prefix(&prefix).map(|role| (role, entry.bytes)))
        .map(|(role, bytes)| {
            if role.starts_with("mlp.moe_mlp.W_") || role == "mhc_norm.weight" {
                0
            } else if role.starts_with("mhc_phi_fused_") {
                sets * bytes
            } else {
                bytes
            }
        })
        .sum()
}

/// Where the non-expert weights live between forwards, counted from the manifest: on the device
/// when free device memory holds them beside a one-branch forward of the publisher's default
/// request (10 s at 512 x 896 with the longest text) and two expert entries; else in pinned host
/// memory when they take at most half of the available host memory; else read from the checkpoint
/// each forward.
fn weight_placement(
    rt: &Runtime,
    (spec, manifest): (&Magi2Spec, &TensorManifest),
    (sampler, time_channels): (&crate::models::magi2::SamplerConfig, usize),
) -> Result<Placement> {
    let weights: usize = (0..spec.layers)
        .map(|layer| layer_weight_bytes(spec, manifest, layer))
        .sum();
    let (frames, audio_rows) = sampler.lengths(10.0)?;
    let [_, sh, sw] = sampler.vae_stride;
    let rows =
        frames * (512 / sh) * (896 / sw) + audio_rows + crate::models::magi2::MAX_TEXT_TOKENS + 1;
    let moe = spec
        .moe
        .layers
        .first()
        .context("MAGI-2 preview has no MoE layer")?;
    let slot: usize = ["W_gate", "W_up", "W_down"]
        .iter()
        .map(|name| {
            let key = format!("block.layers.{moe}.mlp.moe_mlp.{name}");
            let entry = manifest
                .entries
                .get(&key)
                .with_context(|| format!("{key} missing"))?;
            let slots = *entry.shape.first().context("expert tensor rank 0")?;
            Ok(entry.bytes / slots)
        })
        .sum::<Result<usize>>()?;
    let (free, _) = rt.device.ctx.mem_get_info()?;
    let host = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
    Ok(
        if free >= weights + forward_reservation_bytes(spec, time_channels, rows, 0) + 2 * slot {
            Placement::Device
        } else if weights <= host / 2 {
            Placement::Pinned
        } else {
            Placement::Mapped
        },
    )
}

/// The `weight_placement` choice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Placement {
    Device,
    Pinned,
    Mapped,
}

/// Where one layer's non-expert weights live between forwards.
enum Home {
    Device(Box<Weights>),
    /// `Layer::host_tables` in one pinned allocation, with `(name, offset, bytes)` of each.
    Pinned(PinnedHostSlice<u8>, Vec<(String, usize, usize)>),
    Mapped,
}

/// The table named `name` of `tables`.
fn table_named<'a>(tables: &'a [(String, Vec<u8>)], name: &str) -> Result<&'a [u8]> {
    tables
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, t)| t.as_slice())
        .with_context(|| format!("no host table {name}"))
}

/// Whether the guidance branches run one a forward: `false` when `free` device bytes leave two
/// expert entries of `slot` bytes beside a packed forward of `whole` bytes, `true` when they do
/// beside a one-branch forward of `half` bytes; an error naming every figure otherwise.
fn branch_split(free: usize, (whole, half): (usize, usize), slot: usize) -> Result<bool> {
    if free.saturating_sub(whole) >= 2 * slot {
        Ok(false)
    } else if free.saturating_sub(half) >= 2 * slot {
        Ok(true)
    } else {
        anyhow::bail!(
            "{free} free device bytes hold no two expert entries of {slot} beside a forward of {whole} or {half} bytes"
        )
    }
}

/// Expert passes a MoE layer's routed contributions are spread over: the contribution buffer
/// holds `ceil(routes / CONTRIB_PASSES)` assignments.
const CONTRIB_PASSES: usize = 8;
/// Rows of one dense-MLP pass: the smallest M at which an M x 12,288 x 3,072 GEMM still spans at
/// least 64 row tiles of 128 on sm_75 through sm_120.
const MLP_ROWS: usize = 8192;
/// Merged direct expert reads are capped at this many bytes.
const READ_SPAN_BYTES: u64 = 16 << 20;

/// Entry of each assigned slot, and the `(slot, entry)` pairs whose bytes must be read.
type Assignment = (Vec<usize>, Vec<(usize, usize)>);
/// `(first row, rows, modality)` runs and the `(first row, rows)` attention sequences of a step.
pub(crate) type RowRuns<'a> = (&'a [(usize, usize, usize)], &'a [(usize, usize)]);
/// `(first row, rows, weight set)` runs of the shared and of the modality weights.
type SetRuns<'a> = (&'a [(usize, usize, usize)], &'a [(usize, usize, usize)]);
/// A 16-bit device buffer and an element offset into it.
type Offset<'a> = (&'a CudaSlice<bf16>, usize);

/// One mHC site (before attention or before the MLP): F32 fn `[24, streams*hidden]` per weight
/// set with `diag(mhc_norm + 1)` folded in, base `[pre 4 | post 4 | res 16]` and scale
/// `alpha * 1/sqrt(streams*hidden)` for pre, post and res.
struct MhcSite {
    fns: Vec<CudaSlice<f32>>,
    base: CudaSlice<f32>,
    scale: CudaSlice<f32>,
}

struct Kernels {
    norm: CudaFunction,
    rotary_q: CudaFunction,
    rotary_kv: CudaFunction,
    swiglu: CudaFunction,
    gate: CudaFunction,
    add: CudaFunction,
    adapter: CudaFunction,
    norm_f32x: CudaFunction,
    residual: CudaFunction,
    route: CudaFunction,
    slot_counts: CudaFunction,
    slot_scatter: CudaFunction,
    group_order: CudaFunction,
    experts: CudaFunction,
    combine_range: CudaFunction,
    mixes: CudaFunction,
}

/// Weights of one layer; per-modality tensors keep the published `[sets * out, in]` layout.
struct Weights {
    attention_norm: CudaSlice<f32>,
    linear_g: CudaSlice<bf16>,
    linear_qkv: CudaSlice<bf16>,
    linear_proj: CudaSlice<bf16>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    sinks: CudaSlice<f32>,
    mlp_norm: CudaSlice<f32>,
    mlp: Mlp,
    sites: [MhcSite; 2],
}

/// The MLP of a layer: swiglu7 `up_gate`/`down`, or the multi-head MoE with shared experts.
enum Mlp {
    Dense {
        up_gate: CudaSlice<bf16>,
        down: CudaSlice<bf16>,
    },
    Moe(Box<MoeWeights>),
}

/// `MultiHeadMoELayer` weights. Router `gate` `[heads * experts, 256]` F32, `bias` the
/// `expert_bias_ema` values; the routed experts stay in their shards (`Layer::experts`).
struct MoeWeights {
    split: CudaSlice<bf16>,
    merge: CudaSlice<bf16>,
    shared_fc1: CudaSlice<bf16>,
    shared_fc2: CudaSlice<bf16>,
    modality_fc1: CudaSlice<bf16>,
    modality_fc2: CudaSlice<bf16>,
    gate: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

/// One MoE layer's `W_gate`, `W_up` and `W_down` in their shards: a direct reader, the tensor's
/// first byte and the bytes of one slot, per tensor.
struct ExpertFiles {
    readers: Vec<SpanReader>,
    starts: [u64; 3],
    bytes: [u64; 3],
}

/// The `(layer, slot)` each of `tags.len()` pool entries holds. The first `fixed` distinct slots
/// assigned keep their entries until `clear`; every other slot takes the next entry of
/// `fixed..capacity` in cursor order that no slot of the same pass holds.
struct Entries {
    tags: Vec<Option<(usize, usize)>>,
    held: HashMap<(usize, usize), usize>,
    fixed: usize,
    homes: usize,
    cursor: usize,
}

/// One pass made ready on the host: the device entry of each slot and the `(host slot, entry)`
/// copies of its device misses.
struct Prepared {
    layer: usize,
    entries: Vec<usize>,
    copies: Vec<(usize, usize)>,
}

/// Per-layer expert supply counts since the pool was created: routed-slot unions (summed over
/// steps), their overlap with the layer's previous union, and where each union slot came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerCounters {
    pub steps: u64,
    pub union: u64,
    pub overlap: u64,
    pub device_hits: u64,
    pub host_hits: u64,
    pub disk_reads: u64,
    pub prefetched: u64,
}

/// Device expert entries shared by every MoE layer, over a pinned host cache of slots. Entry `i`
/// of each of `entries` (gate, up, down) holds the slot `tags` names; a layer step copies the
/// routed slots the device does not hold from the host cache, reading from the shards only the
/// slots the host cache does not hold, at most `pass_slots` per pass, the next pass's reads running
/// while the current pass computes. `prefetch` copies a layer's
/// previous union from the host cache on `copy` while the current layer computes.
pub struct ExpertPool {
    /// Entries hold FP16 (the runtime's 16-bit storage below sm80).
    half: bool,
    entries: [CudaSlice<u8>; 3],
    bytes: [usize; 3],
    capacity: usize,
    tags: Entries,
    host: PinnedHostSlice<u8>,
    host_tags: Entries,
    copy: Arc<CudaStream>,
    prefetched: Option<CudaEvent>,
    /// Recorded after the copies of the last commit.
    copied: Option<CudaEvent>,
    scratch: Option<AlignedBytes>,
    moe_layers: Vec<usize>,
    unions: HashMap<usize, Vec<usize>>,
    counters: std::collections::BTreeMap<usize, LayerCounters>,
    loaded: u64,
}

/// One layer resident on one device.
pub struct Layer {
    rt: Rc<Runtime>,
    home: Home,
    /// The routed experts' shards of a MoE layer.
    experts: Option<ExpertFiles>,
    /// The layer's index in the preview checkpoint.
    index: usize,
    sets: usize,
    streams: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    ffn: usize,
    rotary: usize,
    moe: Magi2Moe,
}

/// `range` with its modality mapped onto a weight group of `sets` sets.
fn in_sets((start, len, modality): (usize, usize, usize), sets: usize) -> (usize, usize, usize) {
    (start, len, if sets == 1 { 0 } else { modality })
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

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
pub(in crate::backend::cuda) fn as_f16(t: Tensor<bf16, 2>) -> Result<Tensor<half::f16, 2>> {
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

/// Device, BLAS and kernels shared by every layer and adapter of one model.
struct Runtime {
    device: Device,
    blas: Blas,
    mhc: MhcOps,
    kernels: Kernels,
    /// 16-bit storage is FP16 (CUDA below sm80): BF16 weights and activations are held as FP16.
    half: bool,
    /// Modules whose FP16 stores are checked around a forward when `half`.
    fault_modules: Vec<(&'static str, Arc<CudaModule>)>,
}

impl Runtime {
    fn new(ordinal: usize, runtime: &Path) -> Result<Rc<Self>> {
        let device = Device::new(ordinal)?;
        let ops = super::super::super::ops::common::Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(super::super::super::engine::closure::Closure::new(
                false,
                "MAGI-2".into(),
            )),
        )?;
        let mhc = MhcOps::new(&device.ctx)?;
        let act = super::super::super::engine::cubin::module(&device.ctx, "act")?;
        let norm = super::super::super::engine::cubin::module(&device.ctx, "norm")?;
        let moe_ffn = super::super::super::engine::cubin::module(&device.ctx, "moe_ffn")?;
        let route = super::super::super::engine::cubin::module(&device.ctx, "moe_route")?;
        let mixes_rows = super::super::super::engine::cubin::module(&device.ctx, "mhc_mixes_rows")?;
        let kernels = Kernels {
            norm: super::super::super::engine::cubin::bind(&norm, "norm", "rms_norm_offset_f32w")?,
            rotary_q: super::super::super::engine::cubin::bind(
                &norm,
                "norm",
                "rmsnorm_offset_rotary_q_f32",
            )?,
            rotary_kv: super::super::super::engine::cubin::bind(
                &norm,
                "norm",
                "rmsnorm_offset_rotary_kv_f32",
            )?,
            swiglu: super::super::super::engine::cubin::bind(
                &act,
                "act",
                "swiglu_clamped_interleaved",
            )?,
            gate: super::super::super::engine::cubin::bind(&act, "act", "sigmoid_gate_heads")?,
            add: super::super::super::engine::cubin::bind(&act, "act", "residual_scale")?,
            adapter: super::super::super::engine::cubin::bind(
                &act,
                "act",
                "add_bias_f32_head_to_bf16",
            )?,
            norm_f32x: super::super::super::engine::cubin::bind(
                &norm,
                "norm",
                "rms_norm_offset_f32x",
            )?,
            residual: super::super::super::engine::cubin::bind(
                &act,
                "act",
                "residual_add_f32_bf16",
            )?,
            route: super::super::super::engine::cubin::bind(
                &route,
                "moe_route",
                "moe_route_heads_sigmoid_f32",
            )?,
            slot_counts: super::super::super::engine::cubin::bind(
                &route,
                "moe_route",
                "moe_route_slot_counts",
            )?,
            slot_scatter: super::super::super::engine::cubin::bind(
                &route,
                "moe_route",
                "moe_route_slot_scatter",
            )?,
            group_order: super::super::super::engine::cubin::bind(
                &route,
                "moe_route",
                "moe_route_group_order",
            )?,
            experts: super::super::super::engine::cubin::bind(
                &moe_ffn,
                "moe_ffn",
                "moe_head_expert_ffn_t64",
            )?,
            combine_range: super::super::super::engine::cubin::bind(
                &moe_ffn,
                "moe_ffn",
                "moe_combine_ordered_range",
            )?,
            mixes: super::super::super::engine::cubin::bind(
                &mixes_rows,
                "mhc_mixes_rows",
                "mhc_mixes_rows_column_first",
            )?,
        };
        // `cubin::module` returns the instance a holder keeps, so `mhc` is the module `MhcOps` of this
        // context runs.
        let fault_modules = vec![
            ("act", act.clone()),
            ("norm", norm.clone()),
            (
                "mhc",
                super::super::super::engine::cubin::module(&device.ctx, "mhc")?,
            ),
            (
                "moe_route",
                super::super::super::engine::cubin::module(&device.ctx, "moe_route")?,
            ),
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
        }))
    }

    /// Zeroes the FP16 store flag of every checked module when `half`.
    fn prepare_faults(&self, s: &Arc<CudaStream>) -> Result<()> {
        for (_, module) in &self.fault_modules {
            super::super::super::engine::cubin::prepare_fp16_store_at(self.half, s, module)?;
        }
        Ok(())
    }

    /// Errors, naming `label` and the module, when an FP16 store overflowed since `prepare_faults`.
    fn finish_faults(&self, s: &Arc<CudaStream>, label: &str) -> Result<()> {
        for (name, module) in &self.fault_modules {
            super::super::super::engine::cubin::finish_fp16_store_at(
                self.half,
                s,
                module,
                &format!("{label} {name} output"),
            )?;
        }
        Ok(())
    }

    /// 16-bit device values to F32: FP16 bits when `half`, else BF16.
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

/// Modality of each `Tokens` row block: video, audio, text, reference image (video).
const KIND_MODALITY: [usize; 4] = [0, 1, 2, 0];

/// One packed sequence, rows `video | audio | text | image`: F32 features `[rows, in]` per block,
/// coords `[rows, 9]` and the diffusion time of each row.
pub struct Tokens<'a> {
    pub video: &'a [f32],
    pub audio: &'a [f32],
    pub text: &'a [f32],
    /// Reference-image rows `[rows, video_in]` (video modality) after the text; empty without one.
    pub image: &'a [f32],
    pub coords: &'a [f32],
    pub time: &'a [f32],
}

/// `PostAdapter` output of one sequence: F32 `[video rows, video_in]` and
/// `[audio rows, audio_in]`.
pub struct Velocity {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

/// The publisher's `Transformer` on one device: `PreAdapter` (F32 linears per modality, the
/// diffusion-time embedding over the leading `time_channels` columns, BF16 cast), every layer
/// and `PostAdapter` (F32 norm and linear for video and audio rows).
pub struct Model {
    rt: Rc<Runtime>,
    layers: Vec<Layer>,
    /// The preview checkpoint the streamed layers' weights are read from.
    checkpoint: MappedCheckpoint,
    spec: Magi2Spec,
    time_channels: usize,
    /// `(weight [streams * hidden, in], bias [streams * hidden])` of video, audio, text.
    embed: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    /// `(norm weight [streams * hidden], linear [in, streams * hidden])` of video, audio.
    head: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    bands: Vec<f32>,
}

/// Activation buffers of one forward over `rows` tokens. `k`, `v` are `[heads, rows, head_dim]`
/// plus `rows * head_dim` tail values, the extent a sequence window at a row offset spans;
/// `sequence` holds one sequence's attention output.
struct Work {
    rows: usize,
    pre: CudaSlice<f32>,
    post: CudaSlice<f32>,
    comb: CudaSlice<f32>,
    collapsed: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    qkv: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    attention: CudaSlice<bf16>,
    out: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    moe: Option<MoeWork>,
}

/// MoE MLP buffers: `up`/`act` of the modality experts, `[rows, hidden]` partial outputs,
/// routes `[rows, heads, top_k]` and one 256-wide contribution per route.
struct MoeWork {
    input: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    shared: CudaSlice<bf16>,
    modal: CudaSlice<bf16>,
    side: CudaSlice<bf16>,
    routed: CudaSlice<bf16>,
    merged: CudaSlice<bf16>,
    ids: CudaSlice<i32>,
    probs: CudaSlice<f32>,
    contrib: CudaSlice<bf16>,
    /// Routing tables: per-slot counts and fill cursors, an id-range fault flag, and per
    /// position token and assignment, and per group the assignments in expert order.
    counts: CudaSlice<i32>,
    fill: CudaSlice<i32>,
    fault: CudaSlice<i32>,
    token: CudaSlice<i32>,
    row: CudaSlice<i32>,
    order: CudaSlice<i32>,
    place: CudaSlice<i32>,
}
