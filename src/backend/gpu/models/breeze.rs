//! Breeze-TTS-2 M0 prefill and M1 greedy decode.
//! GEMM row count is 17 when `supports` is true for the logical row count.
//! Text full-attention layers are indices where `(index + 1)` is divisible by 6.
//! Depth head `k` reads post-norm position `k + 1`.
//! Rope table row: `dim/2` cos values, then `dim/2` sin values.

#[cfg(feature = "cuda")]
pub mod tok;
use crate::backend::gpu::Device;
use crate::backend::gpu::calibrate::closure::Closure;
use crate::backend::gpu::contracts;
use crate::backend::gpu::contracts::RowDomain;
use crate::backend::gpu::contracts::SeqRef;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::flash;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::attention::flash::Score;
use crate::backend::gpu::ops::attention::verification::Shape;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::ops::common::RmsMode;
use crate::backend::gpu::ops::common::RmsOptions;
use crate::backend::gpu::{
    CudaFunction, CudaGraph, CudaSlice, CudaStream, CudaViewMut, DevicePtr, DevicePtrMut,
    DeviceRepr, PushKernelArg,
};
use crate::backend::setup::LinearShape;
use crate::format::checkpoint::MappedCheckpoint;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::Dtype;
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

mod decode;
mod launch;
mod load;
mod sample;
use self::launch::{
    Embed, copy_d2d, copy_h2d, embed_tokens, gelu, gemm, qkv_layout, residual, rms, rope, set_meta,
    swiglu, upload_origin, with_graph,
};
use self::sample::{
    SampleRequest, alloc_buf, argmax_backbone, argmax_heads, audio_source_book, decode_shape,
    depth_d2d_bytes, depth_sample_counter, depth_sample_d2d_bytes, download_elems, download_f32,
    download_row, download_u32, sample_rows, take_backbone_id, take_depth_ids, traffic,
    traffic_ids,
};

const TEXT_LAYERS: usize = 26;
const TEXT_H: usize = 1152;
const TEXT_I: usize = 6912;
const TEXT_HEADS: usize = 4;
const TEXT_KV: usize = 1;
const TEXT_DIM: usize = 256;
const TEXT_Q: usize = TEXT_HEADS * TEXT_DIM;
const TEXT_KVW: usize = TEXT_KV * TEXT_DIM;
const TEXT_MAX: usize = 652;
const TEXT_VOCAB: u32 = 262_158;
const TEXT_EOI: u32 = 256_000;
const TEXT_EPS: f32 = 1e-6;
const TEXT_OUT: usize = 2048;
const TEXT_POSITIONS: usize = 653;

const BB_LAYERS: usize = 28;
const BB_H: usize = 2048;
const BB_I: usize = 6144;
const BB_HEADS: usize = 16;
const BB_KV: usize = 8;
const BB_DIM: usize = 128;
const BB_Q: usize = BB_HEADS * BB_DIM;
const BB_KVW: usize = BB_KV * BB_DIM;
const BB_MAX: usize = 716;
const BB_POSITION_MAX: usize = 2048;

#[derive(Clone, Copy)]
struct Geometry {
    backbone: usize,
    frames: usize,
}

const GREEDY_GEOMETRY: Geometry = Geometry {
    backbone: BB_MAX,
    frames: DP_FRAMES,
};

fn generation_geometry(text_rows: usize, max_new_tokens: usize) -> Result<Geometry> {
    ensure!((1..=TEXT_MAX).contains(&text_rows), "text rows {text_rows}");
    ensure!(max_new_tokens > 0, "generation token limit is zero");
    let available = BB_POSITION_MAX
        .checked_sub(text_rows)
        .context("text prompt exceeds backbone positions")?;
    let frames = max_new_tokens.min(available);
    ensure!(frames > 0, "no generation frames remain");
    Ok(Geometry {
        backbone: text_rows + frames,
        frames,
    })
}

const BB_EPS: f32 = 1e-6;
const BB_VOCAB: usize = 2052;

const DP_LAYERS: usize = 12;
const DP_H: usize = 1024;
const DP_I: usize = 8192;
const DP_HEADS: usize = 8;
const DP_KV: usize = 2;
const DP_DIM: usize = 128;
const DP_Q: usize = DP_HEADS * DP_DIM;
const DP_KVW: usize = DP_KV * DP_DIM;
const DP_ROWS: usize = 16;
const DP_EPS: f32 = 1e-5;
const DP_FRAMES: usize = 64;
const BOOKS: usize = 16;
const CODEBOOK: i32 = 2051;
const HEAD_N: usize = 15;
#[cfg(test)]
const AUDIO: i32 = 262_144;
#[cfg(test)]
const AUDIO_EOS: i32 = 262_145;

const EMBED_WS: usize = 17 * BB_H;

pub fn gemm_rows(logical: usize, input: usize) -> usize {
    if crate::backend::gpu::ops::linear::calibrate::supports(LinearShape {
        rows: logical,
        output: 1,
        input,
    }) {
        17
    } else {
        logical
    }
}

enum RopeLaw {
    Plain { theta: f32, divisor: f32 },
    Llama3,
}

fn inv_freqs(dim: usize, law: RopeLaw) -> Result<Vec<f32>> {
    ensure!(dim == 128 || dim == 256, "rope dim {dim}");
    let n = dim / 2;
    let mut out = Vec::with_capacity(n);
    match law {
        RopeLaw::Plain { theta, divisor } => {
            for i in 0..n {
                let inv = 1.0 / theta.powf((2 * i) as f32 / dim as f32) / divisor;
                ensure!(inv.is_finite(), "non-finite inverse frequency");
                out.push(inv);
            }
        }
        RopeLaw::Llama3 => {
            let theta = 500_000f32;
            let factor = 32f32;
            let low_freq = 0.001953125f32;
            let high_freq = 0.0078125f32;
            let old = 16f32;
            let low_w = old / low_freq;
            let high_w = old / high_freq;
            let two_pi = (2.0f64 * std::f64::consts::PI) as f32;
            for i in 0..n {
                let inv = 1.0 / theta.powf((2 * i) as f32 / dim as f32);
                let wavelen = two_pi / inv;
                let mut scaled = if wavelen > low_w { inv / factor } else { inv };
                if wavelen >= high_w && wavelen <= low_w {
                    let smooth = (old / wavelen - low_freq) / (high_freq - low_freq);
                    scaled = (1.0 - smooth) * inv / factor + smooth * inv;
                }
                ensure!(scaled.is_finite(), "non-finite llama3 inverse frequency");
                out.push(scaled);
            }
        }
    }
    Ok(out)
}

fn rope_table(positions: usize, dim: usize, law: RopeLaw) -> Result<Vec<bf16>> {
    ensure!(positions > 0, "empty rope table");
    let inv = inv_freqs(dim, law)?;
    let mut table = vec![bf16::ZERO; positions * dim];
    for p in 0..positions {
        for (d, &freq) in inv.iter().enumerate() {
            let angle = p as f32 * freq;
            table[p * dim + d] = bf16::from_f32(angle.cos());
            table[p * dim + dim / 2 + d] = bf16::from_f32(angle.sin());
        }
    }
    Ok(table)
}

fn text_rope_law(full: bool) -> RopeLaw {
    RopeLaw::Plain {
        theta: if full { 1_000_000.0 } else { 10_000.0 },
        divisor: if full { 8.0 } else { 1.0 },
    }
}

fn identity_rope_table(positions: usize, dim: usize) -> Result<Vec<bf16>> {
    ensure!(
        positions > 0 && dim.is_multiple_of(2),
        "identity rope table"
    );
    let mut table = vec![bf16::ZERO; positions * dim];
    for position in 0..positions {
        for pair in 0..dim / 2 {
            table[position * dim + pair] = bf16::ONE;
        }
    }
    Ok(table)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextPlant {
    Nominal,
    RopeOmitted,
    WindowIgnored,
}

pub struct Positions {
    pub text: Vec<usize>,
    pub audio: Vec<usize>,
    pub eos: Vec<usize>,
    pub seq: usize,
}

struct TextLayer {
    pre_attn: CudaSlice<bf16>,
    post_attn: CudaSlice<bf16>,
    pre_ffn: CudaSlice<bf16>,
    post_ffn: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    o: CudaSlice<bf16>,
    qn: CudaSlice<bf16>,
    kn: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    down: CudaSlice<bf16>,
    full: bool,
}

struct DecoderLayer {
    pre: CudaSlice<bf16>,
    post: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    o: CudaSlice<bf16>,
    qn: CudaSlice<bf16>,
    kn: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    down: CudaSlice<bf16>,
}

struct Weights {
    text_embed: CudaSlice<bf16>,
    text: Vec<TextLayer>,
    text_norm: CudaSlice<bf16>,
    text_proj: CudaSlice<bf16>,
    backbone: Vec<DecoderLayer>,
    backbone_norm: CudaSlice<bf16>,
    lm: CudaSlice<bf16>,
    audio: CudaSlice<bf16>,
    projector: CudaSlice<bf16>,
    depth: Vec<DecoderLayer>,
    depth_norm: CudaSlice<bf16>,
    heads: Vec<CudaSlice<bf16>>,
}

struct Kern {
    stream: Arc<CudaStream>,
    geometry: Geometry,
    ops: Ops,
    common: CommonOpsRef,
    rope_one_plus: CudaFunction,
    rope_cast: CudaFunction,
    rope_skip: CudaFunction,
    embed_rows_sum: CudaFunction,
    embed_code: CudaFunction,
    residual_scale: CudaFunction,
    distribution: CudaFunction,
    categorical: CudaFunction,
    table_slide: CudaSlice<bf16>,
    table_full: CudaSlice<bf16>,
    table_identity: CudaSlice<bf16>,
    table_backbone: CudaSlice<bf16>,
    table_depth: CudaSlice<bf16>,
    depth_starts: CudaSlice<i32>,
    depth_meta_one: CudaSlice<i32>,
    depth_meta_two: CudaSlice<i32>,
    drains: Cell<u64>,
    h2d: Cell<u64>,
    d2h: Cell<u64>,
    d2d: Cell<u64>,
    closure: Rc<Closure>,
    graph_on: Cell<bool>,
    captured: RefCell<Captured>,
    graph_launches: Cell<u64>,
    graph_captures: Cell<u64>,
    closure_frozen: Cell<bool>,
    #[cfg(test)]
    pad_plant: Cell<u8>, // 0 off, 1 pad rows, 2 backbone logical row, 3 depth logical row
    #[cfg(test)]
    pad_once: Cell<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Replay {
    Step,
    Depth,
    DepthSample,
    Prefill(usize),
    Text(usize),
}

struct Captured {
    step: Option<CudaGraph>,
    depth: Option<CudaGraph>,
    depth_sample: Option<CudaGraph>,
    prefill: Vec<(usize, CudaGraph)>,
    text: Vec<(usize, CudaGraph)>,
}

impl Captured {
    fn contains(&self, kind: Replay) -> bool {
        match kind {
            Replay::Step => self.step.is_some(),
            Replay::Depth => self.depth.is_some(),
            Replay::DepthSample => self.depth_sample.is_some(),
            Replay::Prefill(rows) => self.prefill.iter().any(|(n, _)| *n == rows),
            Replay::Text(rows) => self.text.iter().any(|(n, _)| *n == rows),
        }
    }

    fn get(&self, kind: Replay) -> Option<&CudaGraph> {
        match kind {
            Replay::Step => self.step.as_ref(),
            Replay::Depth => self.depth.as_ref(),
            Replay::DepthSample => self.depth_sample.as_ref(),
            Replay::Prefill(rows) => self
                .prefill
                .iter()
                .find(|(n, _)| *n == rows)
                .map(|(_, g)| g),
            Replay::Text(rows) => self.text.iter().find(|(n, _)| *n == rows).map(|(_, g)| g),
        }
    }

    fn insert(&mut self, kind: Replay, graph: CudaGraph) {
        match kind {
            Replay::Step => self.step = Some(graph),
            Replay::Depth => self.depth = Some(graph),
            Replay::DepthSample => self.depth_sample = Some(graph),
            Replay::Prefill(rows) => self.prefill.push((rows, graph)),
            Replay::Text(rows) => self.text.push((rows, graph)),
        }
    }
}

struct Buf {
    h: CudaSlice<bf16>,
    n: CudaSlice<bf16>,
    d: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    qkv: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    lk: Vec<CudaSlice<bf16>>,
    lv: Vec<CudaSlice<bf16>>,
    dk: CudaSlice<bf16>,
    dv: CudaSlice<bf16>,
    ldk: Vec<CudaSlice<bf16>>,
    ldv: Vec<CudaSlice<bf16>>,
    attn: CudaSlice<bf16>,
    audio: CudaSlice<bf16>,
    stack: CudaSlice<bf16>,
    head_in: CudaSlice<bf16>,
    head_out: CudaSlice<bf16>,
    embed_ws: CudaSlice<bf16>,
    meta: CudaSlice<i32>,
    start: CudaSlice<i32>,
    tok: CudaSlice<u32>,
    ids: CudaSlice<i32>,
    picked: CudaSlice<u32>, // slot 0 backbone, slots 1..15 depth heads
    probabilities: CudaSlice<f32>,
    backbone_history: CudaSlice<i32>,
    sample_counters: CudaSlice<u64>,
}

struct Flashes {
    text_full: Flash,
    text_slide: Flash,
    backbone: Flash,
    depth: Flash,
    slide_left: usize,
}

pub struct Breeze {
    w: Weights,
    k: Kern,
    flash: Flashes,
    buf: Buf,
    blas: Blas,
    pub weight_bytes: usize,
}

#[derive(Clone, Copy)]
enum RopeKind {
    OnePlus,
    Cast,
    Skip,
}

#[derive(Clone, Copy)]
enum KvSlot {
    Shared,
    Depth,
    DepthLayer(usize),
    Layer(usize),
}

#[derive(Clone, Copy)]
struct RopeGeom {
    rows: usize,
    q_heads: usize,
    kv_heads: usize,
    dim: usize,
    capacity: usize,
    q_row_stride: usize,
    k_offset: usize,
    k_row_stride: usize,
    v_offset: usize,
    v_row_stride: usize,
    eps: f32,
    kind: RopeKind,
    slot: KvSlot,
}

struct Gemm<'a> {
    w: &'a CudaSlice<bf16>,
    x: &'a mut CudaSlice<bf16>,
    y: &'a mut CudaSlice<bf16>,
    x_off: usize,
    y_off: usize,
    logical: usize,
    output: usize,
    input: usize,
}

struct Rms<'a> {
    x: &'a CudaSlice<bf16>,
    y: &'a mut CudaSlice<bf16>,
    w: &'a CudaSlice<bf16>,
    rows: usize,
    width: usize,
    mode: RmsMode,
    eps: f32,
}

#[derive(Clone, Copy)]
struct TextStep {
    rows: usize,
    plant: TextPlant,
    window_left: Option<usize>,
}

#[derive(Clone, Copy)]
struct DecGeom {
    rows: usize,
    hidden: usize,
    intermediate: usize,
    q_heads: usize,
    kv_heads: usize,
    dim: usize,
    eps: f32,
}

struct DecPass<'a> {
    layer: &'a DecoderLayer,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    kind: RopeKind,
    geom: DecGeom,
    origin: i32,
    capacity: usize,
    slot: KvSlot,
}

impl Breeze {
    #[cfg(test)]
    fn set_pad_plant(&self, mode: u8) -> Result<()> {
        ensure!(mode <= 3, "pad plant");
        self.k.pad_plant.set(mode);
        self.k.pad_once.set(false);
        Ok(())
    }

    #[cfg(test)]
    fn set_graph(&self, on: bool) {
        self.k.graph_on.set(on);
    }

    #[cfg(test)]
    fn graph_captures(&self) -> u64 {
        self.k.graph_captures.get()
    }

    #[cfg(test)]
    fn graph_launches(&self) -> u64 {
        self.k.graph_launches.get()
    }
}

#[cfg(test)]
mod tests;
