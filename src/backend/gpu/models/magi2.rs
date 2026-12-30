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

mod layer;
mod model;
mod pool;
use pool::{assignment_passes, chunk_parts, passes};
#[cfg(test)]
use pool::{contiguous_runs, overlap, plane_at};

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

/// Dynamic shared bytes of `moe_head_expert_ffn_t32`: `[32, 512]` input, `[32, 128]` hidden
/// 16-bit tiles and two `[16, 16]` F32 stages per warp (57,344 B).
fn expert_shared_bytes() -> usize {
    (EXPERT_TILE * EXPERT_WIDTH + EXPERT_TILE * EXPERT_CHUNK) * 2 + 8 * 2 * 256 * 4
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
}

impl WorkShape {
    fn of(spec: &Magi2Spec) -> Self {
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
        }
    }
}

fn contribution_rows(rows: usize, k: usize, experts: usize, batch: usize) -> usize {
    let mean = (rows * k * batch.min(experts)).div_ceil(experts);
    rows.max(mean).next_multiple_of(EXPERT_TILE)
}

/// Peak live bytes of the layer phases, excluding state, RoPE and weights.
fn layer_work_bytes(rows: usize, shape: WorkShape, batch: usize, page: usize) -> usize {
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
        + (r(c * h * 4) + r(c * (q + 2 * kv) * 2)).max(r(rows * q * 2) + gate);
    let mlp = |width| r(c * width * 4) + r(c * width * 2);
    let b = batch.min(shape.experts);
    let j = contribution_rows(rows, shape.top_k, shape.experts, b);
    let slots = r(shape.route_heads * shape.experts * 4);
    let routes = r(rows * shape.route_heads * shape.top_k * 4);
    let experts = 6 * routes
        + 2 * slots
        + page
        + r(rows * EXPERT_WIDTH * 4)
        + r(j * EXPERT_WIDTH * 4)
        + 4 * r((j.div_ceil(EXPERT_TILE) + b) * 4);
    let moe = r(rows * shape.moe_mid * 2)
        + r(rows * h * 2)
        + (2 * mlp(shape.ffn) + 2 * block).max(experts);
    common + attn.max(mlp(shape.dense_ffn)).max(moe)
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
            streamed_layer_bytes(spec, i, 2 << 20)
        } else {
            0
        };
        let moe = spec.moe.layers.contains(&i);
        peak = peak.max(bytes + if moe { previous_moe } else { 0 });
        previous_moe = if moe { bytes } else { 0 };
    }
    peak
}

/// Expert batch size shared by runtime `Model::reservation_bytes` and pre-load `check_fit`.
fn reservation_batch(spec: &Magi2Spec) -> usize {
    spec.moe.experts
}

/// Pre/post adapters run outside the streamed layer interval.
fn forward_reservation_bytes(
    spec: &Magi2Spec,
    time_channels: usize,
    counts: [usize; 3],
    streamed: usize,
    batch: usize,
) -> Result<usize> {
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
    let page = 2 << 20;
    let r = |bytes: usize| bytes.div_ceil(page) * page;
    let wide = spec.streams * spec.hidden;
    let [video, audio, text] = counts;
    let input = (video * spec.video_in)
        .max(audio * spec.audio_in)
        .max(text * spec.text_in);
    let adapters = r(rows * wide * 4) + r(rows * time_channels * 4) + r(input * 4);
    let layers = layer_work_bytes(rows, WorkShape::of(spec), batch, page)
        + r(rows * spec.rotary_dim() * 4)
        + streamed;
    Ok(r(rows * wide * 2) + adapters.max(layers) + 2 * page)
}

/// Device bytes of layer `layer`'s non-expert weights.
fn layer_weight_bytes(manifest: &TensorManifest, layer: usize) -> usize {
    let prefix = format!("block.layers.{layer}.");
    manifest
        .entries
        .iter()
        .filter_map(|(name, entry)| name.strip_prefix(&prefix).map(|role| (role, entry.bytes)))
        .map(|(role, bytes)| {
            if role.starts_with("mlp.moe_mlp.W_") {
                0
            } else {
                bytes
            }
        })
        .sum()
}

/// Where non-expert weights live between forwards: device if they fit beside a reference 5s 540p
/// forward and two expert entries; else pinned host memory if within half of host memory; else
/// mapped from the checkpoint.
fn weight_placement(
    rt: &Runtime,
    (spec, manifest): (&Magi2Spec, &TensorManifest),
    time_channels: usize,
) -> Result<Placement> {
    let weights: usize = (0..spec.layers)
        .map(|layer| layer_weight_bytes(manifest, layer))
        .sum();
    let rows = [32 * 32 * 56, 218, 256];
    let moe = spec.moe.layers.first().context("MAGI-2 has no MoE layer")?;
    let slot: usize = ["W_gate_up", "W_down"]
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
        if free
            >= weights
                + forward_reservation_bytes(spec, time_channels, rows, 0, reservation_batch(spec))?
                + 2 * slot
        {
            Placement::Device
        } else if weights <= host / 2 {
            Placement::Pinned
        } else {
            Placement::Mapped
        },
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Placement {
    Device,
    Pinned,
    Mapped,
}

enum Home {
    Device(Box<Weights>),
    Pinned(PinnedHostSlice<u8>, Vec<(String, usize, usize)>),
    Mapped,
}

fn table_named<'a>(tables: &'a [(String, Vec<u8>)], name: &str) -> Result<&'a [u8]> {
    tables
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, t)| t.as_slice())
        .with_context(|| format!("no host table {name}"))
}

/// Rows of one dense-MLP pass.
const MLP_ROWS: usize = 8192;
/// Merged direct expert reads are capped at this many bytes.
const READ_SPAN_BYTES: u64 = 16 << 20;

type Assignment = (Vec<usize>, Vec<(usize, usize)>);
pub(crate) type RowRuns<'a> = (&'a [(usize, usize, usize)], &'a [(usize, usize)]);
type SetRuns<'a> = (&'a [(usize, usize, usize)], &'a [(usize, usize, usize)]);
type Offset<'a> = (&'a CudaSlice<bf16>, usize);

/// One mHC site: F32 `proj` `[sets * 24, streams * hidden]`, `bias` `[24]` and unit `scale` `[3]`.
struct MhcSite {
    proj: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    scale: CudaSlice<f32>,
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
    route: CudaFunction,
    slot_counts: CudaFunction,
    slot_scatter: CudaFunction,
    group_order: CudaFunction,
    experts: CudaFunction,
    combine_range: CudaFunction,
    mixes: CudaFunction,
}

/// Weights of one layer; per-modality tensors keep `[sets * out, in]`.
struct Weights {
    attention_norm: CudaSlice<f32>,
    linear_g: CudaSlice<f32>,
    linear_qkv: CudaSlice<bf16>,
    linear_proj: CudaSlice<bf16>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    sinks: CudaSlice<f32>,
    mlp_norm: CudaSlice<f32>,
    mlp: Mlp,
    sites: [MhcSite; 2],
}

enum Mlp {
    Dense {
        gate_up: CudaSlice<bf16>,
        down: CudaSlice<bf16>,
    },
    Moe(Box<MoeWeights>),
}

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

/// One MoE layer's `W_gate_up` and `W_down` in their shards.
struct ExpertFiles {
    readers: Vec<SpanReader>,
    starts: [u64; 2],
    bytes: [u64; 2],
}

struct Entries {
    tags: Vec<Option<(usize, usize)>>,
    held: HashMap<(usize, usize), usize>,
    fixed: usize,
    homes: usize,
    cursor: usize,
}

struct Prepared {
    layer: usize,
    entries: Vec<usize>,
    copies: Vec<(usize, usize)>,
}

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

/// Device expert entries shared by every MoE layer, over a pinned host cache of slots (2 planes:
/// `W_gate_up` and `W_down`).
pub struct ExpertPool {
    half: bool,
    entries: [CudaSlice<u8>; 2],
    bytes: [usize; 2],
    capacity: usize,
    tags: Entries,
    host: PinnedHostSlice<u8>,
    host_tags: Entries,
    copy: Arc<CudaStream>,
    prefetched: Option<CudaEvent>,
    copied: Option<CudaEvent>,
    scratch: Option<AlignedBytes>,
    moe_layers: Vec<usize>,
    unions: HashMap<usize, Vec<usize>>,
    counters: std::collections::BTreeMap<usize, LayerCounters>,
    loaded: u64,
}

pub struct Layer {
    rt: Rc<Runtime>,
    home: Home,
    experts: Option<ExpertFiles>,
    index: usize,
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
}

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
        let kernels = Kernels {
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
                "moe_route_heads_sigmoid_f32",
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
            experts: crate::backend::gpu::cubin::bind(
                &moe_ffn,
                "moe_ffn",
                "moe_head_expert_ffn_t32",
            )?,
            combine_range: crate::backend::gpu::cubin::bind(
                &moe_ffn,
                "moe_ffn",
                "moe_combine_ordered_range_f32",
            )?,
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

/// Modality of each `Tokens` row block: video, audio, text.
const KIND_MODALITY: [usize; 3] = [0, 1, 2];

/// One packed sequence, rows `video | audio | text`: F32 features `[rows, in]` per block,
/// 4-axis coords `[rows, 10]` and per-row diffusion time.
pub struct Tokens<'a> {
    pub video: &'a [f32],
    pub audio: &'a [f32],
    pub text: &'a [f32],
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
    layers: Vec<Layer>,
    checkpoint: MappedCheckpoint,
    spec: Magi2Spec,
    time_channels: usize,
    /// `(weight [streams * hidden, in], bias [streams * hidden])` of video, audio, text.
    embed: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    /// `final_linear_{video,audio}.weight [in, streams * hidden]` F32.
    head: Vec<CudaSlice<f32>>,
    bands: Vec<f32>,
}

struct Work {
    rows: usize,
    pre: CudaSlice<f32>,
    post: CudaSlice<f32>,
    comb: CudaSlice<f32>,
    collapsed: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    out: CudaSlice<bf16>,
}

struct AttentionWork {
    rows: usize,
    qkv: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
}

struct MoeWork {
    routed_acc: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    probs: CudaSlice<f32>,
    contrib: CudaSlice<f32>,
    counts: CudaSlice<i32>,
    fill: CudaSlice<i32>,
    fault: CudaSlice<i32>,
    token: CudaSlice<i32>,
    row: CudaSlice<i32>,
    order: CudaSlice<i32>,
    place: CudaSlice<i32>,
}
