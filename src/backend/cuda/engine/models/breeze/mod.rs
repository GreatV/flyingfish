//! Breeze-TTS-2 M0 prefill and M1 greedy decode.
//! GEMM row count is 17 when `supports` is true for the logical row count.
//! Text full-attention layers are indices where `(index + 1)` is divisible by 6.
//! Depth head `k` reads post-norm position `k + 1`.
//! Rope table row: `dim/2` cos values, then `dim/2` sin values.

#[cfg(feature = "cuda")]
pub mod tok;
use super::super::super::Device;
use super::super::super::engine::closure::Closure;
use super::super::super::engine::contracts;
use super::super::super::engine::contracts::RowDomain;
use super::super::super::engine::contracts::SeqRef;
use super::super::super::engine::contracts::Tensor;
use super::super::super::engine::contracts::TensorMut;
use super::super::super::engine::cubin;
use super::super::super::ops::attention::flash;
use super::super::super::ops::attention::flash::Flash;
use super::super::super::ops::attention::flash::Score;
use super::super::super::ops::blas::Blas;
use super::super::super::ops::common as ops;
use super::super::super::ops::common::CommonOpsRef;
use super::super::super::ops::common::Ops;
use super::super::super::ops::common::RmsMode;
use super::super::super::ops::common::RmsOptions;
use super::super::super::ops::verification::Shape;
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
mod load;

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
    if super::super::super::ops::linear::calibrate::supports(LinearShape {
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

fn copy_h2d<T: DeviceRepr>(k: &Kern, host: &[T], device: &mut impl DevicePtrMut<T>) -> Result<()> {
    k.stream.memcpy_htod(host, device)?;
    k.stream.synchronize()?;
    k.h2d.set(k.h2d.get() + std::mem::size_of_val(host) as u64);
    k.drains.set(k.drains.get() + 1);
    Ok(())
}

fn copy_d2d<T: DeviceRepr>(
    k: &Kern,
    src: &impl DevicePtr<T>,
    dst: &mut impl DevicePtrMut<T>,
) -> Result<()> {
    k.stream.memcpy_dtod(src, dst)?;
    k.d2d.set(k.d2d.get() + src.num_bytes() as u64);
    Ok(())
}

fn replay_d2d(kind: Replay) -> u64 {
    match kind {
        Replay::Step => (BB_H * 2) as u64,
        Replay::Depth => depth_d2d_bytes(),
        Replay::DepthSample => depth_sample_d2d_bytes(),
        Replay::Prefill(_) | Replay::Text(_) => 0,
    }
}

fn with_graph(k: &Kern, kind: Replay, mut body: impl FnMut() -> Result<()>) -> Result<()> {
    if !k.graph_on.get() {
        return body();
    }
    if k.captured.borrow().contains(kind) {
        let graphs = k.captured.borrow();
        let graph = graphs.get(kind).context("graph")?;
        graph.launch().context("graph launch")?;
        drop(graphs);
        k.graph_launches.set(k.graph_launches.get() + 1);
        k.d2d.set(k.d2d.get() + replay_d2d(kind));
        return Ok(());
    }
    let saved = (k.drains.get(), k.h2d.get(), k.d2h.get(), k.d2d.get());
    body()?;
    k.stream.synchronize().context("graph warmup")?;
    k.drains.set(saved.0);
    k.h2d.set(saved.1);
    k.d2h.set(saved.2);
    k.d2d.set(saved.3);
    if !k.closure_frozen.get() {
        k.closure.freeze_fixed()?;
        k.closure_frozen.set(true);
    }
    k.closure.capture()?;
    k.stream
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .context("graph begin")?;
    let ran = body();
    let captured = crate::backend::cuda::ops::linear::skinny_fault::end_capture(
        k.stream.clone(),
        cudarc::driver::sys::CUgraphInstantiate_flags(0),
    );
    ran.context("graph body")?;
    let graph = captured?.context("empty graph")?;
    graph.upload().context("graph upload")?;
    k.stream.synchronize().context("graph upload")?;
    k.captured.borrow_mut().insert(kind, graph);
    k.graph_captures.set(k.graph_captures.get() + 1);
    Ok(())
}

fn upload_origin(k: &Kern, start: &mut CudaSlice<i32>, origin: i32) -> Result<()> {
    copy_h2d(k, &[origin], start)
}

fn rank3(
    buf: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    rows: usize,
    width: usize,
) -> Result<Tensor<bf16, 3>> {
    contracts::view(
        buf,
        stream,
        0,
        [u32::try_from(rows)?, 1, u32::try_from(width)?],
        [u64::try_from(width)?, u64::try_from(width)?, 1],
    )
}

fn weight1(buf: &CudaSlice<bf16>, stream: &Arc<CudaStream>, n: usize) -> Result<Tensor<bf16, 1>> {
    contracts::view(buf, stream, 0, [u32::try_from(n)?], [1])
}

fn domain(meta: &CudaSlice<i32>, stream: &Arc<CudaStream>, rows: usize) -> Result<RowDomain> {
    let (ptr, _guard) = meta.device_ptr(stream);
    Ok(RowDomain {
        meta: SeqRef { ptr },
        row_base: 0,
        row_capacity: u32::try_from(rows)?,
    })
}

fn set_meta(k: &Kern, meta: &mut CudaSlice<i32>, rows: usize) -> Result<()> {
    let rows = i32::try_from(rows)?;
    copy_h2d(k, &[0, rows, rows, rows, 1, 0, 0, 0], meta)
}

fn qkv_layout(
    logical: usize,
    input: usize,
    q_width: usize,
    kv_width: usize,
) -> Result<(usize, usize)> {
    let m = gemm_rows(logical, input);
    let k_off = m.checked_mul(q_width).context("qkv offset")?;
    let v_off = k_off
        .checked_add(m.checked_mul(kv_width).context("qkv offset")?)
        .context("qkv offset")?;
    Ok((k_off, v_off))
}

#[cfg(test)]
fn plant_gemm_rows(
    k: &Kern,
    x: &mut CudaSlice<bf16>,
    x_off: usize,
    logical: usize,
    input: usize,
    rows: usize,
) -> Result<()> {
    const BITS: u16 = 0x4280; // bf16 64
    let mode = k.pad_plant.get();
    let (off, n) = if mode == 1 && rows > logical {
        (x_off + logical * input, (rows - logical) * input)
    } else if mode == 2 && !k.pad_once.get() {
        k.pad_once.set(true);
        (x_off, input)
    } else if mode == 3 && !k.pad_once.get() && logical == DP_ROWS && input == BB_H {
        // Projector input row 0 is the depth cond row.
        k.pad_once.set(true);
        (x_off, input)
    } else {
        return Ok(());
    };
    ensure!(n > 0 && off.saturating_add(n) <= x.len(), "pad plant");
    let (ptr, _guard) = x.device_ptr_mut(&k.stream);
    let dst = ptr + (off * std::mem::size_of::<bf16>()) as u64;
    // SAFETY: dst names n bf16 elements inside this stream's slice.
    unsafe {
        cudarc::driver::sys::cuMemsetD16Async(dst, BITS, n, k.stream.cu_stream())
            .result()
            .context("pad plant")?;
    }
    Ok(())
}

fn gemm(k: &Kern, blas: &Blas, g: Gemm<'_>) -> Result<()> {
    let rows = gemm_rows(g.logical, g.input);
    let x_need = g
        .x_off
        .checked_add(rows.checked_mul(g.input).context("gemm extent")?)
        .context("gemm extent")?;
    let y_need = g
        .y_off
        .checked_add(rows.checked_mul(g.output).context("gemm extent")?)
        .context("gemm extent")?;
    ensure!(x_need <= g.x.len() && y_need <= g.y.len(), "gemm buffer");
    #[cfg(not(test))]
    let _ = k;
    #[cfg(test)]
    plant_gemm_rows(k, g.x, g.x_off, g.logical, g.input, rows)?;
    blas.linear(
        g.w,
        &g.x.slice(g.x_off..x_need),
        &mut g.y.slice_mut(g.y_off..y_need),
        rows,
        g.output,
        g.input,
    )
}

fn rms(k: &Kern, meta: &CudaSlice<i32>, call: Rms<'_>) -> Result<()> {
    let rows = domain(meta, &k.stream, call.rows)?;
    let x = rank3(call.x, &k.stream, call.rows, call.width)?;
    let mut y = TensorMut(rank3(call.y, &k.stream, call.rows, call.width)?);
    let weight = weight1(call.w, &k.stream, call.width)?;
    k.common.norm.rms_with(
        &k.stream,
        rows,
        x,
        weight,
        &mut y,
        RmsOptions {
            mode: call.mode,
            eps: call.eps,
        },
    )
}

fn gelu(
    k: &Kern,
    gate: &CudaSlice<bf16>,
    up: &CudaSlice<bf16>,
    act: &mut CudaSlice<bf16>,
    rows: usize,
    width: usize,
) -> Result<()> {
    let x = rank3(gate, &k.stream, rows, width)?;
    let up = rank3(up, &k.stream, rows, width)?;
    let mut y = TensorMut(rank3(act, &k.stream, rows, width)?);
    k.common.gate.gelu_tanh_mul(&k.stream, x, up, &mut y)
}

fn swiglu(
    k: &Kern,
    meta: &CudaSlice<i32>,
    gate: &CudaSlice<bf16>,
    up: &CudaSlice<bf16>,
    act: &mut CudaSlice<bf16>,
    rows: usize,
    width: usize,
) -> Result<()> {
    let rows_domain = domain(meta, &k.stream, rows)?;
    let x = rank3(gate, &k.stream, rows, width)?;
    let up = rank3(up, &k.stream, rows, width)?;
    let mut y = TensorMut(rank3(act, &k.stream, rows, width)?);
    k.common.gate.swiglu(&k.stream, rows_domain, x, up, &mut y)
}

fn residual(k: &Kern, a: &mut CudaSlice<bf16>, b: &CudaSlice<bf16>, n: usize) -> Result<()> {
    let count = i64::try_from(n)?;
    let (ap, _ag) = a.device_ptr_mut(&k.stream);
    let (bp, _bg) = b.device_ptr(&k.stream);
    unsafe {
        k.stream
            .launch_builder(&k.residual_scale)
            .arg(&ap)
            .arg(&bp)
            .arg(&1.0f32)
            .arg(&ap)
            .arg(&count)
            .launch(ops::flat(n))?;
    }
    Ok(())
}

struct RopeBind<'a> {
    qkv: &'a mut CudaSlice<bf16>,
    cache_k: &'a mut CudaSlice<bf16>,
    cache_v: &'a mut CudaSlice<bf16>,
    start: &'a CudaSlice<i32>,
    qn: &'a CudaSlice<bf16>,
    kn: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
}

fn rope(
    k: &Kern,
    buf: &mut Buf,
    qn: &CudaSlice<bf16>,
    kn: &CudaSlice<bf16>,
    table: &CudaSlice<bf16>,
    g: RopeGeom,
) -> Result<()> {
    match g.slot {
        KvSlot::Shared => rope_launch(
            k,
            RopeBind {
                qkv: &mut buf.qkv,
                cache_k: &mut buf.k,
                cache_v: &mut buf.v,
                start: &buf.start,
                qn,
                kn,
                table,
            },
            g,
        ),
        KvSlot::Depth => rope_launch(
            k,
            RopeBind {
                qkv: &mut buf.qkv,
                cache_k: &mut buf.dk,
                cache_v: &mut buf.dv,
                start: &buf.start,
                qn,
                kn,
                table,
            },
            g,
        ),
        KvSlot::DepthLayer(index) => {
            let Buf {
                qkv,
                ldk,
                ldv,
                start,
                ..
            } = buf;
            ensure!(index < ldk.len() && index < ldv.len(), "depth layer cache");
            rope_launch(
                k,
                RopeBind {
                    qkv,
                    cache_k: &mut ldk[index],
                    cache_v: &mut ldv[index],
                    start,
                    qn,
                    kn,
                    table,
                },
                g,
            )
        }
        KvSlot::Layer(index) => {
            let Buf {
                qkv, lk, lv, start, ..
            } = buf;
            ensure!(index < lk.len() && index < lv.len(), "layer cache");
            rope_launch(
                k,
                RopeBind {
                    qkv,
                    cache_k: &mut lk[index],
                    cache_v: &mut lv[index],
                    start,
                    qn,
                    kn,
                    table,
                },
                g,
            )
        }
    }
}

fn rope_launch(k: &Kern, bind: RopeBind<'_>, g: RopeGeom) -> Result<()> {
    let function = match g.kind {
        RopeKind::OnePlus => &k.rope_one_plus,
        RopeKind::Cast => &k.rope_cast,
        RopeKind::Skip => &k.rope_skip,
    };
    let rows = i32::try_from(g.rows)?;
    let q_heads = i32::try_from(g.q_heads)?;
    let kv_heads = i32::try_from(g.kv_heads)?;
    let dim = i32::try_from(g.dim)?;
    let capacity = i32::try_from(g.capacity)?;
    let q_stride = u64::try_from(g.q_row_stride)?;
    let k_offset = u64::try_from(g.k_offset)?;
    let k_stride = u64::try_from(g.k_row_stride)?;
    let v_offset = u64::try_from(g.v_offset)?;
    let v_stride = u64::try_from(g.v_row_stride)?;
    let ring = 0i32;
    let cache_start = -1i32; // cache_start < 0 writes KV at *start + row.
    let grid = g.rows * (g.q_heads + 2 * g.kv_heads);
    unsafe {
        k.stream
            .launch_builder(function)
            .arg(bind.qkv)
            .arg(bind.cache_k)
            .arg(bind.cache_v)
            .arg(bind.qn)
            .arg(bind.kn)
            .arg(bind.table)
            .arg(bind.start)
            .arg(&cache_start)
            .arg(&rows)
            .arg(&q_heads)
            .arg(&kv_heads)
            .arg(&dim)
            .arg(&capacity)
            .arg(&ring)
            .arg(&g.eps)
            .arg(&q_stride)
            .arg(&k_offset)
            .arg(&k_stride)
            .arg(&v_offset)
            .arg(&v_stride)
            .launch(ops::grid(grid, 128))?;
    }
    Ok(())
}

struct Embed<'a> {
    weight: &'a CudaSlice<bf16>,
    ids: &'a CudaSlice<u32>,
    y: &'a mut CudaSlice<bf16>,
    id_off: usize,
    y_off: usize,
    rows: usize,
    dim: usize,
}

fn embed_tokens(k: &Kern, call: Embed<'_>) -> Result<()> {
    let Embed {
        weight,
        ids,
        y,
        id_off,
        y_off,
        rows,
        dim,
    } = call;
    let id_end = id_off.checked_add(rows).context("embed ids")?;
    let y_elems = rows.checked_mul(dim).context("embed")?;
    let y_end = y_off.checked_add(y_elems).context("embed")?;
    ensure!(id_end <= ids.len() && y_end <= y.len(), "embed");
    let rows_i = i32::try_from(rows)?;
    let dim_i = i32::try_from(dim)?;
    let ids = ids.slice(id_off..id_end);
    let mut y = y.slice_mut(y_off..y_end);
    unsafe {
        k.stream
            .launch_builder(&k.ops.embed)
            .arg(weight)
            .arg(&ids)
            .arg(&mut y)
            .arg(&rows_i)
            .arg(&dim_i)
            .launch(ops::flat(y_elems))?;
    }
    Ok(())
}

fn download_elems(k: &Kern, src: &CudaSlice<bf16>, start: usize, n: usize) -> Result<Vec<f32>> {
    let end = start.checked_add(n).context("score offset")?;
    ensure!(end <= src.len(), "score row");
    let raw = k.stream.clone_dtoh(&src.slice(start..end))?;
    k.stream.synchronize()?;
    k.d2h.set(k.d2h.get() + (n * 2) as u64);
    k.drains.set(k.drains.get() + 1);
    let out: Vec<f32> = raw.iter().map(|value| value.to_f32()).collect();
    ensure!(
        out.iter().all(|value| value.is_finite()),
        "Runner FAIL non-finite candidate"
    );
    Ok(out)
}

fn download_f32(k: &Kern, src: &CudaSlice<bf16>, n: usize) -> Result<Vec<f32>> {
    download_elems(k, src, 0, n)
}

fn download_row(k: &Kern, src: &CudaSlice<bf16>, row: usize, width: usize) -> Result<Vec<f32>> {
    let start = row.checked_mul(width).context("score offset")?;
    download_elems(k, src, start, width)
}

fn download_u32(k: &Kern, src: &CudaSlice<u32>, start: usize, n: usize) -> Result<Vec<u32>> {
    let end = start.checked_add(n).context("id offset")?;
    ensure!(n > 0 && end <= src.len(), "id row");
    let raw = k.stream.clone_dtoh(&src.slice(start..end))?;
    k.stream.synchronize()?;
    k.d2h.set(k.d2h.get() + (n * 4) as u64);
    k.drains.set(k.drains.get() + 1);
    Ok(raw)
}

fn argmax_row(
    k: &Kern,
    logits: &CudaSlice<bf16>,
    row: usize,
    width: usize,
    token: &mut CudaViewMut<'_, u32>,
) -> Result<()> {
    let start = row.checked_mul(width).context("argmax row")?;
    let end = start.checked_add(width).context("argmax row")?;
    ensure!(width > 0 && end <= logits.len(), "argmax row");
    let view = logits.slice(start..end);
    let vocab = i32::try_from(width)?;
    // Strictly greater wins. An equal value keeps the lower index.
    unsafe {
        k.stream
            .launch_builder(&k.ops.argmax)
            .arg(&view)
            .arg(token)
            .arg(&vocab)
            .launch(ops::grid(1, 1024))?;
    }
    Ok(())
}

fn argmax_backbone(k: &Kern, buf: &mut Buf, row: usize) -> Result<()> {
    let Buf { d, picked, .. } = buf;
    let mut token = picked.slice_mut(0..1);
    argmax_row(k, d, row, BB_VOCAB, &mut token)
}

fn argmax_heads(k: &Kern, buf: &mut Buf) -> Result<()> {
    let vocab = CODEBOOK as usize;
    let base = gemm_rows(1, DP_H);
    let Buf {
        head_out, picked, ..
    } = buf;
    for book in 0..HEAD_N {
        let mut token = picked.slice_mut(book + 1..book + 2);
        argmax_row(k, head_out, base + book, vocab, &mut token)?;
    }
    Ok(())
}

fn depth_sample_counter(frame: usize) -> u64 {
    frame as u64 * HEAD_N as u64
}

struct SampleRequest {
    source_start: usize,
    picked_start: usize,
    rows: usize,
    vocab: usize,
    sampling: crate::generate::sampling::Sampling,
    seed: u64,
    stream: u64,
    counter_index: usize,
    allow: i32,
    repetition: bool,
}

fn sample_rows(
    k: &Kern,
    logits: &CudaSlice<bf16>,
    probabilities: &mut CudaSlice<f32>,
    picked: &mut CudaSlice<u32>,
    backbone_history: &mut CudaSlice<i32>,
    sample_counters: &CudaSlice<u64>,
    request: SampleRequest,
) -> Result<()> {
    let elements = request
        .rows
        .checked_mul(request.vocab)
        .context("sampling rows")?;
    ensure!(
        request.source_start + elements <= logits.len() && elements <= probabilities.len(),
        "sampling logits extent"
    );
    ensure!(
        request.picked_start + request.rows <= picked.len(),
        "sampling token extent"
    );
    ensure!(
        backbone_history.len() >= request.vocab,
        "sampling history extent"
    );
    ensure!(
        request.counter_index + request.rows <= sample_counters.len(),
        "sampling counter extent"
    );
    let counter = sample_counters.slice(request.counter_index..request.counter_index + 1);
    let source = logits.slice(request.source_start..request.source_start + elements);
    let mut probs = probabilities.slice_mut(..elements);
    let mut out = picked.slice_mut(request.picked_start..request.picked_start + request.rows);
    let rows_i = i32::try_from(request.rows)?;
    let vocab_i = i64::try_from(request.vocab)?;
    let top_k = i32::try_from(request.sampling.top_k)?;
    let repetition_penalty = if request.repetition {
        request.sampling.repetition_penalty
    } else {
        1.0
    };
    let track_history = request.repetition as i32;
    unsafe {
        k.stream
            .launch_builder(&k.distribution)
            .arg(&source)
            .arg(&mut probs)
            .arg(&rows_i)
            .arg(&vocab_i)
            .arg(&request.sampling.temperature)
            .arg(&top_k)
            .arg(&request.sampling.top_p)
            .arg(&*backbone_history)
            .arg(&repetition_penalty)
            .arg(&2048i32)
            .arg(&2050i32)
            .arg(&request.allow)
            .launch(ops::grid(request.rows, 256u32))?;
        k.stream
            .launch_builder(&k.categorical)
            .arg(&mut probs)
            .arg(&mut out)
            .arg(&rows_i)
            .arg(&vocab_i)
            .arg(&request.seed)
            .arg(&request.stream)
            .arg(&counter)
            .arg(&256i32)
            .arg(backbone_history)
            .arg(&track_history)
            .launch(ops::grid(request.rows, 256u32))?;
    }
    Ok(())
}

fn take_backbone_id(ids: &mut Vec<u32>, id: u32) -> Result<()> {
    ensure!((id as usize) < BB_VOCAB, "backbone id {id}");
    ids.push(id);
    Ok(())
}

fn take_depth_ids(ids: &mut Vec<u32>, row: &[u32]) -> Result<()> {
    ensure!(row.len() == HEAD_N, "depth ids");
    for &id in row {
        ensure!((id as usize) < CODEBOOK as usize, "depth id {id}");
        ids.push(id);
    }
    Ok(())
}

fn depth_d2d_bytes() -> u64 {
    (DP_ROWS * DP_H * 2 + HEAD_N * DP_H * 2 + 2 * HEAD_N * (CODEBOOK as usize) * 2) as u64
}

fn depth_sample_d2d_bytes() -> u64 {
    (HEAD_N * 9 * 4) as u64
}

fn traffic(text_rows: usize, audio_steps: usize, depth_frames: usize) -> (u64, u64, u64, u64) {
    let passes = audio_steps + 1;
    let h2d = (text_rows * BB_H * 2) as u64
        + (passes * 36) as u64
        + (audio_steps * BOOKS * 4) as u64
        + (depth_frames * (32 + 64 + BB_H * 2 + 4)) as u64;
    let d2h =
        (passes * BB_VOCAB * 2) as u64 + (depth_frames * HEAD_N * (CODEBOOK as usize) * 2) as u64;
    let d2d = (depth_frames as u64) * depth_d2d_bytes() + (audio_steps * BB_H * 2) as u64;
    let drains = (passes * 3 + 1 + audio_steps + depth_frames * 5) as u64;
    (drains, h2d, d2h, d2d)
}

fn traffic_ids(text_rows: usize, audio_steps: usize, depth_frames: usize) -> (u64, u64, u64, u64) {
    let (drains, h2d, _, d2d) = traffic(text_rows, audio_steps, depth_frames);
    let passes = (audio_steps + 1) as u64;
    let d2h = (passes + (depth_frames * HEAD_N) as u64) * 4;
    (drains - audio_steps as u64, h2d, d2h, d2d)
}

fn alloc_buf(stream: &Arc<CudaStream>, geometry: Geometry) -> Result<Buf> {
    let workspace_rows = geometry.backbone.max(17);
    let text_rows = geometry.backbone - geometry.frames;
    let mlp_elems = (gemm_rows(text_rows, TEXT_H) * TEXT_I)
        .max(gemm_rows(geometry.backbone, BB_H) * BB_I)
        .max(gemm_rows(geometry.frames, DP_H) * DP_I);
    let h_elems = (workspace_rows * BB_H).max(DP_ROWS * DP_H);
    let kv_elems = (BB_KV * geometry.backbone * BB_DIM).max(DP_KV * DP_ROWS * DP_DIM);
    let qkv_elems = (workspace_rows * (BB_Q + 2 * BB_KVW)).max(DP_ROWS * (DP_Q + 2 * DP_KVW));
    let mut lk = Vec::with_capacity(BB_LAYERS);
    let mut lv = Vec::with_capacity(BB_LAYERS);
    for _ in 0..BB_LAYERS {
        lk.push(stream.alloc_zeros(kv_elems)?);
        lv.push(stream.alloc_zeros(kv_elems)?);
    }
    let depth_kv_elems = DP_KV * DP_ROWS * DP_DIM;
    let mut ldk = Vec::with_capacity(DP_LAYERS);
    let mut ldv = Vec::with_capacity(DP_LAYERS);
    for _ in 0..DP_LAYERS {
        ldk.push(stream.alloc_zeros(depth_kv_elems)?);
        ldv.push(stream.alloc_zeros(depth_kv_elems)?);
    }
    let head_in_rows = geometry.frames.max(gemm_rows(1, DP_H));
    let head_out_rows = geometry.frames.max(gemm_rows(1, DP_H) + HEAD_N);
    Ok(Buf {
        h: stream.alloc_zeros(h_elems)?,
        n: stream.alloc_zeros(h_elems)?,
        d: stream.alloc_zeros(workspace_rows * BB_VOCAB)?,
        gate: stream.alloc_zeros(mlp_elems)?,
        up: stream.alloc_zeros(mlp_elems)?,
        act: stream.alloc_zeros(mlp_elems)?,
        qkv: stream.alloc_zeros(qkv_elems)?,
        k: stream.alloc_zeros(kv_elems)?,
        v: stream.alloc_zeros(kv_elems)?,
        lk,
        lv,
        dk: stream.alloc_zeros(DP_KV * DP_ROWS * DP_DIM)?,
        dv: stream.alloc_zeros(DP_KV * DP_ROWS * DP_DIM)?,
        ldk,
        ldv,
        attn: stream.alloc_zeros(h_elems)?,
        audio: stream.alloc_zeros(geometry.frames * BB_H)?,
        stack: stream.alloc_zeros(geometry.frames * DP_ROWS * DP_H)?,
        head_in: stream.alloc_zeros(head_in_rows * DP_H)?,
        head_out: stream.alloc_zeros(head_out_rows * (CODEBOOK as usize))?,
        embed_ws: stream.alloc_zeros(EMBED_WS)?,
        meta: stream.alloc_zeros(8)?,
        start: stream.alloc_zeros(1)?,
        tok: stream.alloc_zeros(TEXT_MAX)?,
        ids: stream.alloc_zeros(geometry.frames * BOOKS)?,
        picked: stream.alloc_zeros(BOOKS)?,
        probabilities: stream.alloc_zeros(BOOKS * BB_VOCAB)?,
        backbone_history: stream.alloc_zeros(BB_VOCAB)?,
        sample_counters: stream.alloc_zeros(HEAD_N)?,
    })
}

fn audio_source_book(book: usize) -> usize {
    (book + 1) % BOOKS
}

fn decode_shape(
    projected: &[f32],
    cond: &[f32],
    text_rows: usize,
    fed: &[i32],
    frames: &[i32],
    geometry: Geometry,
) -> Result<(usize, usize)> {
    ensure!(fed.len().is_multiple_of(BOOKS), "fed codes");
    ensure!(frames.len().is_multiple_of(BOOKS), "depth codes");
    ensure!(cond.len().is_multiple_of(BB_H), "cond");
    let audio_steps = fed.len() / BOOKS;
    let depth_frames = frames.len() / BOOKS;
    ensure!(
        (1..=geometry.frames).contains(&depth_frames),
        "frames {depth_frames}"
    );
    ensure!(cond.len() == depth_frames * BB_H, "cond length");
    ensure!((1..=TEXT_MAX).contains(&text_rows), "text rows {text_rows}");
    ensure!(
        audio_steps >= 1 && depth_frames >= audio_steps,
        "decode steps"
    );
    ensure!(
        text_rows + audio_steps <= geometry.backbone,
        "decode length"
    );
    ensure!(projected.len() == text_rows * BB_H, "projected length");
    ensure!(
        projected.iter().all(|value| value.is_finite()),
        "non-finite projected"
    );
    ensure!(
        cond.iter().all(|value| value.is_finite()),
        "non-finite cond"
    );
    Ok((audio_steps, depth_frames))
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
