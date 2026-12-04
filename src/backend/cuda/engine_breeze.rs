//! Breeze-TTS-2 M0 prefill and M1 greedy decode.
//! GEMM row count is 17 when `supports` is true for the logical row count.
//! Text full-attention layers are indices where `(index + 1)` is divisible by 6.
//! Depth head `k` reads post-norm position `k + 1`.
//! Rope table row: `dim/2` cos values, then `dim/2` sin values.

use super::{
    Device,
    blas::Blas,
    closure::Closure,
    contracts::{self, RowDomain, SeqRef, Tensor, TensorMut},
    cubin,
    flash::{self, Flash, Score},
    ops::{self, CommonOpsRef, Ops, RmsMode, RmsOptions},
    verification::Shape,
};
use crate::backend::gpu::{
    CudaFunction, CudaGraph, CudaSlice, CudaStream, CudaViewMut, DevicePtr, DevicePtrMut,
    DeviceRepr, PushKernelArg,
};
use crate::backend::setup::LinearShape;
use crate::checkpoint::MappedCheckpoint;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::Dtype;
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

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
    if super::linear_calibrate::supports(LinearShape {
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

#[derive(Clone, Copy)]
struct DecLoad {
    hidden: usize,
    intermediate: usize,
    q: usize,
    kv: usize,
    dim: usize,
    qk_norm: bool,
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
    let captured = crate::backend::cuda::skinny_fault::end_capture(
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
    sampling: crate::sampling::Sampling,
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

fn coverage() -> BTreeSet<(usize, usize)> {
    let mut pairs = BTreeSet::new();
    for pair in [
        (TEXT_Q, TEXT_H),
        (TEXT_KVW, TEXT_H),
        (TEXT_H, TEXT_Q),
        (TEXT_I, TEXT_H),
        (TEXT_H, TEXT_I),
        (TEXT_OUT, TEXT_H),
        (BB_Q, BB_H),
        (BB_KVW, BB_H),
        (BB_H, BB_Q),
        (BB_I, BB_H),
        (BB_H, BB_I),
        (BB_VOCAB, BB_H),
        (DP_Q, DP_H),
        (DP_KVW, DP_H),
        (DP_H, DP_Q),
        (DP_I, DP_H),
        (DP_H, DP_I),
        (DP_H, BB_H),
        (CODEBOOK as usize, DP_H),
    ] {
        pairs.insert(pair);
    }
    pairs
}

fn read_bf16(ckpt: &MappedCheckpoint, name: &str, shape: &[usize]) -> Result<Vec<bf16>> {
    let view = ckpt
        .tensor(name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(
        view.dtype() == Dtype::BF16,
        "{name} dtype {:?}",
        view.dtype()
    );
    ensure!(
        view.shape() == shape,
        "{name} shape {:?} != {shape:?}",
        view.shape()
    );
    let mut bytes = vec![0u8; view.data().len()];
    let shard = ckpt
        .index
        .weight_map
        .get(name)
        .with_context(|| format!("index lacks {name}"))?;
    ckpt.read_mapped_range(shard, view.data(), &mut bytes)?;
    let elems = shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim).context("shape"))?;
    ensure!(bytes.len() == elems * 2, "{name} byte length");
    let mut host = Vec::with_capacity(elems);
    for chunk in bytes.as_chunks::<2>().0 {
        host.push(bf16::from_bits(u16::from_le_bytes(*chunk)));
    }
    Ok(host)
}

fn upload(stream: &Arc<CudaStream>, host: &[bf16], bytes: &mut usize) -> Result<CudaSlice<bf16>> {
    let device = stream.clone_htod(host)?;
    stream.synchronize()?;
    *bytes += host.len() * 2;
    Ok(device)
}

fn load_vec(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    name: &str,
    len: usize,
    bytes: &mut usize,
) -> Result<CudaSlice<bf16>> {
    let host = read_bf16(ckpt, name, &[len])?;
    upload(stream, &host, bytes)
}

fn load_matrix(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    name: &str,
    output: usize,
    input: usize,
    bytes: &mut usize,
) -> Result<CudaSlice<bf16>> {
    let host = read_bf16(ckpt, name, &[output, input])?;
    upload(stream, &host, bytes)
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

fn upload_table(
    stream: &Arc<CudaStream>,
    positions: usize,
    dim: usize,
    law: RopeLaw,
) -> Result<CudaSlice<bf16>> {
    let host = rope_table(positions, dim, law)?;
    let device = stream.clone_htod(&host)?;
    stream.synchronize()?;
    Ok(device)
}

struct Attn<'a> {
    q: &'a CudaSlice<bf16>,
    k: &'a CudaSlice<bf16>,
    v: &'a CudaSlice<bf16>,
    o: &'a CudaSlice<bf16>,
    qn: &'a CudaSlice<bf16>,
    kn: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    rows: usize,
    hidden: usize,
    q_width: usize,
    kv_width: usize,
    q_heads: usize,
    kv_heads: usize,
    dim: usize,
    eps: f32,
    kind: RopeKind,
    start: i32,
    capacity: usize,
    slot: KvSlot,
    causal: bool,
    window_left: Option<usize>,
}

struct Mlp<'a> {
    gate: &'a CudaSlice<bf16>,
    up: &'a CudaSlice<bf16>,
    down: &'a CudaSlice<bf16>,
    rows: usize,
    hidden: usize,
    intermediate: usize,
    gelu: bool,
}

struct DepthIn<'a> {
    layers: &'a [DecoderLayer],
    norm: &'a CudaSlice<bf16>,
    projector: &'a CudaSlice<bf16>,
    embed: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    cond: &'a [f32],
    ids: &'a [u32],
    frame: usize,
    slot: KvSlot,
}

fn tensor_name(prefix: &str, index: usize, leaf: &str) -> String {
    format!("{prefix}.{index}.{leaf}")
}

fn load_text_embed(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    bytes: &mut usize,
) -> Result<CudaSlice<bf16>> {
    let mut host = read_bf16(
        ckpt,
        "text_encoder.embed_tokens.weight",
        &[TEXT_VOCAB as usize, TEXT_H],
    )?;
    let scale = bf16::from_f32((TEXT_H as f64).sqrt() as f32).to_f32();
    for value in &mut host {
        *value = bf16::from_f32(value.to_f32() * scale);
    }
    upload(stream, &host, bytes)
}

fn load_text_layer(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    index: usize,
    bytes: &mut usize,
) -> Result<TextLayer> {
    let prefix = "text_encoder.layers";
    Ok(TextLayer {
        pre_attn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "pre_self_attn_layernorm.weight"),
            TEXT_H,
            bytes,
        )?,
        post_attn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "post_self_attn_layernorm.weight"),
            TEXT_H,
            bytes,
        )?,
        pre_ffn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "pre_feedforward_layernorm.weight"),
            TEXT_H,
            bytes,
        )?,
        post_ffn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "post_feedforward_layernorm.weight"),
            TEXT_H,
            bytes,
        )?,
        q: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.q_proj.weight"),
            TEXT_Q,
            TEXT_H,
            bytes,
        )?,
        k: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.k_proj.weight"),
            TEXT_KVW,
            TEXT_H,
            bytes,
        )?,
        v: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.v_proj.weight"),
            TEXT_KVW,
            TEXT_H,
            bytes,
        )?,
        o: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.o_proj.weight"),
            TEXT_H,
            TEXT_Q,
            bytes,
        )?,
        qn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.q_norm.weight"),
            TEXT_DIM,
            bytes,
        )?,
        kn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.k_norm.weight"),
            TEXT_DIM,
            bytes,
        )?,
        gate: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.gate_proj.weight"),
            TEXT_I,
            TEXT_H,
            bytes,
        )?,
        up: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.up_proj.weight"),
            TEXT_I,
            TEXT_H,
            bytes,
        )?,
        down: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.down_proj.weight"),
            TEXT_H,
            TEXT_I,
            bytes,
        )?,
        full: (index + 1).is_multiple_of(6),
    })
}

fn load_decoder_layer(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    prefix: &str,
    index: usize,
    spec: DecLoad,
    bytes: &mut usize,
) -> Result<DecoderLayer> {
    let qn = if spec.qk_norm {
        load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.q_norm.weight"),
            spec.dim,
            bytes,
        )?
    } else {
        stream.alloc_zeros(spec.dim)?
    };
    let kn = if spec.qk_norm {
        load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.k_norm.weight"),
            spec.dim,
            bytes,
        )?
    } else {
        stream.alloc_zeros(spec.dim)?
    };
    Ok(DecoderLayer {
        pre: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "input_layernorm.weight"),
            spec.hidden,
            bytes,
        )?,
        post: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "post_attention_layernorm.weight"),
            spec.hidden,
            bytes,
        )?,
        q: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.q_proj.weight"),
            spec.q,
            spec.hidden,
            bytes,
        )?,
        k: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.k_proj.weight"),
            spec.kv,
            spec.hidden,
            bytes,
        )?,
        v: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.v_proj.weight"),
            spec.kv,
            spec.hidden,
            bytes,
        )?,
        o: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.o_proj.weight"),
            spec.hidden,
            spec.q,
            bytes,
        )?,
        qn,
        kn,
        gate: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.gate_proj.weight"),
            spec.intermediate,
            spec.hidden,
            bytes,
        )?,
        up: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.up_proj.weight"),
            spec.intermediate,
            spec.hidden,
            bytes,
        )?,
        down: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.down_proj.weight"),
            spec.hidden,
            spec.intermediate,
            bytes,
        )?,
    })
}

// Stored head is [1024, 2051]. The GEMM weight is [2051, 1024].
fn load_heads(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    bytes: &mut usize,
) -> Result<Vec<CudaSlice<bf16>>> {
    let vocab = CODEBOOK as usize;
    let host = read_bf16(
        ckpt,
        "depth_decoder.codebooks_head.weight",
        &[HEAD_N, DP_H, vocab],
    )?;
    let mut heads = Vec::with_capacity(HEAD_N);
    for head in 0..HEAD_N {
        let mut transposed = vec![bf16::ZERO; vocab * DP_H];
        for row in 0..DP_H {
            for col in 0..vocab {
                let src = (head * DP_H + row) * vocab + col;
                transposed[col * DP_H + row] = host[src];
            }
        }
        heads.push(upload(stream, &transposed, bytes)?);
    }
    Ok(heads)
}

fn load_weights(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    bytes: &mut usize,
) -> Result<Weights> {
    let text_embed = load_text_embed(ckpt, stream, bytes)?;
    let mut text = Vec::with_capacity(TEXT_LAYERS);
    for index in 0..TEXT_LAYERS {
        text.push(load_text_layer(ckpt, stream, index, bytes)?);
    }
    let text_norm = load_vec(ckpt, stream, "text_encoder.norm.weight", TEXT_H, bytes)?;
    let text_proj = load_matrix(
        ckpt,
        stream,
        "text_encoder_proj.weight",
        TEXT_OUT,
        TEXT_H,
        bytes,
    )?;
    let backbone_spec = DecLoad {
        hidden: BB_H,
        intermediate: BB_I,
        q: BB_Q,
        kv: BB_KVW,
        dim: BB_DIM,
        qk_norm: true,
    };
    let mut backbone = Vec::with_capacity(BB_LAYERS);
    for index in 0..BB_LAYERS {
        backbone.push(load_decoder_layer(
            ckpt,
            stream,
            "backbone_model.layers",
            index,
            backbone_spec,
            bytes,
        )?);
    }
    let backbone_norm = load_vec(ckpt, stream, "backbone_model.norm.weight", BB_H, bytes)?;
    let lm = load_matrix(ckpt, stream, "lm_head.weight", BB_VOCAB, BB_H, bytes)?;
    let audio = load_matrix(
        ckpt,
        stream,
        "depth_decoder.model.embed_tokens.weight",
        BOOKS * CODEBOOK as usize,
        BB_H,
        bytes,
    )?;
    let projector = load_matrix(
        ckpt,
        stream,
        "depth_decoder.model.inputs_embeds_projector.weight",
        DP_H,
        BB_H,
        bytes,
    )?;
    let depth_spec = DecLoad {
        hidden: DP_H,
        intermediate: DP_I,
        q: DP_Q,
        kv: DP_KVW,
        dim: DP_DIM,
        qk_norm: false,
    };
    let mut depth = Vec::with_capacity(DP_LAYERS);
    for index in 0..DP_LAYERS {
        depth.push(load_decoder_layer(
            ckpt,
            stream,
            "depth_decoder.model.layers",
            index,
            depth_spec,
            bytes,
        )?);
    }
    let depth_norm = load_vec(ckpt, stream, "depth_decoder.model.norm.weight", DP_H, bytes)?;
    let heads = load_heads(ckpt, stream, bytes)?;
    ensure!(
        text.len() == TEXT_LAYERS && backbone.len() == BB_LAYERS && depth.len() == DP_LAYERS,
        "layer count"
    );
    ensure!(heads.len() == HEAD_N, "head count");
    ensure!(!text[0].full && text[5].full, "text layer 0 is sliding");
    Ok(Weights {
        text_embed,
        text,
        text_norm,
        text_proj,
        backbone,
        backbone_norm,
        lm,
        audio,
        projector,
        depth,
        depth_norm,
        heads,
    })
}

fn attend(k: &Kern, buf: &mut Buf, blas: &Blas, call: Attn<'_>) -> Result<()> {
    ensure!(call.q_width == call.q_heads * call.dim, "q width");
    ensure!(call.kv_width == call.kv_heads * call.dim, "kv width");
    let rows = call.rows;
    let q_width = call.q_width;
    let kv_width = call.kv_width;
    let (k_off, v_off) = qkv_layout(rows, call.hidden, q_width, kv_width)?;
    gemm(
        k,
        blas,
        Gemm {
            w: call.q,
            x: &mut buf.n,
            y: &mut buf.qkv,
            x_off: 0,
            y_off: 0,
            logical: rows,
            output: q_width,
            input: call.hidden,
        },
    )?;
    gemm(
        k,
        blas,
        Gemm {
            w: call.k,
            x: &mut buf.n,
            y: &mut buf.qkv,
            x_off: 0,
            y_off: k_off,
            logical: rows,
            output: kv_width,
            input: call.hidden,
        },
    )?;
    gemm(
        k,
        blas,
        Gemm {
            w: call.v,
            x: &mut buf.n,
            y: &mut buf.qkv,
            x_off: 0,
            y_off: v_off,
            logical: rows,
            output: kv_width,
            input: call.hidden,
        },
    )?;
    ensure!(call.start >= 0, "attention origin");
    rope(
        k,
        buf,
        call.qn,
        call.kn,
        call.table,
        RopeGeom {
            rows,
            q_heads: call.q_heads,
            kv_heads: call.kv_heads,
            dim: call.dim,
            capacity: call.capacity,
            q_row_stride: q_width,
            k_offset: k_off,
            k_row_stride: kv_width,
            v_offset: v_off,
            v_row_stride: kv_width,
            eps: call.eps,
            kind: call.kind,
            slot: call.slot,
        },
    )?;
    let shape = Shape {
        rows,
        start: usize::try_from(call.start)?,
        q_heads: call.q_heads,
        kv_heads: call.kv_heads,
        capacity: call.capacity,
        head_dim: call.dim,
        causal: call.causal,
        window_left: call.window_left,
    };
    match call.slot {
        KvSlot::Shared => {
            call.flash
                .run(&buf.qkv, q_width, &buf.k, &buf.v, &mut buf.attn, shape)?;
        }
        KvSlot::Depth => {
            call.flash
                .run(&buf.qkv, q_width, &buf.dk, &buf.dv, &mut buf.attn, shape)?;
        }
        KvSlot::DepthLayer(index) => {
            let Buf {
                qkv,
                ldk,
                ldv,
                attn,
                ..
            } = buf;
            ensure!(index < ldk.len() && index < ldv.len(), "depth layer cache");
            call.flash
                .run(qkv, q_width, &ldk[index], &ldv[index], attn, shape)?;
        }
        KvSlot::Layer(index) => {
            let Buf {
                qkv, lk, lv, attn, ..
            } = buf;
            ensure!(index < lk.len() && index < lv.len(), "layer cache");
            call.flash
                .run(qkv, q_width, &lk[index], &lv[index], attn, shape)?;
        }
    }
    gemm(
        k,
        blas,
        Gemm {
            w: call.o,
            x: &mut buf.attn,
            y: &mut buf.n,
            x_off: 0,
            y_off: 0,
            logical: rows,
            output: call.hidden,
            input: q_width,
        },
    )
}

fn mlp(k: &Kern, buf: &mut Buf, blas: &Blas, call: Mlp<'_>) -> Result<()> {
    gemm(
        k,
        blas,
        Gemm {
            w: call.gate,
            x: &mut buf.n,
            y: &mut buf.gate,
            x_off: 0,
            y_off: 0,
            logical: call.rows,
            output: call.intermediate,
            input: call.hidden,
        },
    )?;
    gemm(
        k,
        blas,
        Gemm {
            w: call.up,
            x: &mut buf.n,
            y: &mut buf.up,
            x_off: 0,
            y_off: 0,
            logical: call.rows,
            output: call.intermediate,
            input: call.hidden,
        },
    )?;
    if call.gelu {
        gelu(
            k,
            &buf.gate,
            &buf.up,
            &mut buf.act,
            call.rows,
            call.intermediate,
        )?;
    } else {
        swiglu(
            k,
            &buf.meta,
            &buf.gate,
            &buf.up,
            &mut buf.act,
            call.rows,
            call.intermediate,
        )?;
    }
    gemm(
        k,
        blas,
        Gemm {
            w: call.down,
            x: &mut buf.act,
            y: &mut buf.n,
            x_off: 0,
            y_off: 0,
            logical: call.rows,
            output: call.hidden,
            input: call.intermediate,
        },
    )
}

fn text_layer(
    layer: &TextLayer,
    k: &Kern,
    flash: &mut Flash,
    buf: &mut Buf,
    blas: &Blas,
    step: TextStep,
) -> Result<()> {
    let rows = step.rows;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: &layer.pre_attn,
            rows,
            width: TEXT_H,
            mode: RmsMode::ZeroCentered,
            eps: TEXT_EPS,
        },
    )?;
    let table = if step.plant == TextPlant::RopeOmitted {
        &k.table_identity
    } else if layer.full {
        &k.table_full
    } else {
        &k.table_slide
    };
    let start = 0;
    attend(
        k,
        buf,
        blas,
        Attn {
            q: &layer.q,
            k: &layer.k,
            v: &layer.v,
            o: &layer.o,
            qn: &layer.qn,
            kn: &layer.kn,
            table,
            flash,
            rows,
            hidden: TEXT_H,
            q_width: TEXT_Q,
            kv_width: TEXT_KVW,
            q_heads: TEXT_HEADS,
            kv_heads: TEXT_KV,
            dim: TEXT_DIM,
            eps: TEXT_EPS,
            kind: RopeKind::OnePlus,
            start,
            capacity: rows,
            slot: KvSlot::Shared,
            causal: false,
            window_left: step.window_left,
        },
    )?;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.n,
            y: &mut buf.attn,
            w: &layer.post_attn,
            rows,
            width: TEXT_H,
            mode: RmsMode::ZeroCentered,
            eps: TEXT_EPS,
        },
    )?;
    residual(k, &mut buf.h, &buf.attn, rows * TEXT_H)?;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: &layer.pre_ffn,
            rows,
            width: TEXT_H,
            mode: RmsMode::ZeroCentered,
            eps: TEXT_EPS,
        },
    )?;
    mlp(
        k,
        buf,
        blas,
        Mlp {
            gate: &layer.gate,
            up: &layer.up,
            down: &layer.down,
            rows,
            hidden: TEXT_H,
            intermediate: TEXT_I,
            gelu: true,
        },
    )?;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.n,
            y: &mut buf.attn,
            w: &layer.post_ffn,
            rows,
            width: TEXT_H,
            mode: RmsMode::ZeroCentered,
            eps: TEXT_EPS,
        },
    )?;
    residual(k, &mut buf.h, &buf.attn, rows * TEXT_H)
}

fn decoder_layer(k: &Kern, buf: &mut Buf, blas: &Blas, pass: DecPass<'_>) -> Result<()> {
    let rows = pass.geom.rows;
    let hidden = pass.geom.hidden;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: &pass.layer.pre,
            rows,
            width: hidden,
            mode: RmsMode::Standard,
            eps: pass.geom.eps,
        },
    )?;
    attend(
        k,
        buf,
        blas,
        Attn {
            q: &pass.layer.q,
            k: &pass.layer.k,
            v: &pass.layer.v,
            o: &pass.layer.o,
            qn: &pass.layer.qn,
            kn: &pass.layer.kn,
            table: pass.table,
            flash: pass.flash,
            rows,
            hidden,
            q_width: pass.geom.q_heads * pass.geom.dim,
            kv_width: pass.geom.kv_heads * pass.geom.dim,
            q_heads: pass.geom.q_heads,
            kv_heads: pass.geom.kv_heads,
            dim: pass.geom.dim,
            eps: pass.geom.eps,
            kind: pass.kind,
            start: pass.origin,
            capacity: pass.capacity,
            slot: pass.slot,
            causal: true,
            window_left: None,
        },
    )?;
    residual(k, &mut buf.h, &buf.n, rows * hidden)?;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: &pass.layer.post,
            rows,
            width: hidden,
            mode: RmsMode::Standard,
            eps: pass.geom.eps,
        },
    )?;
    mlp(
        k,
        buf,
        blas,
        Mlp {
            gate: &pass.layer.gate,
            up: &pass.layer.up,
            down: &pass.layer.down,
            rows,
            hidden,
            intermediate: pass.geom.intermediate,
            gelu: false,
        },
    )?;
    residual(k, &mut buf.h, &buf.n, rows * hidden)
}

fn launch_row_sum(
    k: &Kern,
    table: &CudaSlice<bf16>,
    ids: &CudaSlice<i32>,
    out: &mut CudaSlice<bf16>,
    rows: usize,
    dim: usize,
) -> Result<()> {
    let rows_i = i32::try_from(rows)?;
    let books_i = i32::try_from(BOOKS)?;
    let dim_i = i32::try_from(dim)?;
    ensure!(
        rows * BOOKS <= ids.len() && rows * dim <= out.len(),
        "audio sum"
    );
    unsafe {
        k.stream
            .launch_builder(&k.embed_rows_sum)
            .arg(table)
            .arg(ids)
            .arg(out)
            .arg(&rows_i)
            .arg(&books_i)
            .arg(&CODEBOOK)
            .arg(&dim_i)
            .launch(ops::flat(rows * dim))?;
    }
    Ok(())
}

fn audio_source_book(book: usize) -> usize {
    (book + 1) % BOOKS
}

fn rotate_audio_table(k: &Kern, table: &CudaSlice<bf16>) -> Result<CudaSlice<bf16>> {
    let block = (CODEBOOK as usize) * BB_H;
    let total = BOOKS * block;
    ensure!(table.len() == total, "audio table");
    let mut scratch = k.stream.alloc_zeros::<bf16>(total)?;
    for book in 0..BOOKS {
        let src_book = audio_source_book(book);
        let src = src_book * block;
        let dst = book * block;
        copy_d2d(
            k,
            &table.slice(src..src + block),
            &mut scratch.slice_mut(dst..dst + block),
        )?;
    }
    Ok(scratch)
}

fn sum_audio(
    k: &Kern,
    table: &CudaSlice<bf16>,
    buf: &mut Buf,
    codes: &[i32],
    rows: usize,
) -> Result<Vec<bf16>> {
    ensure!(codes.len() == rows * BOOKS, "audio code length");
    ensure!(rows > 0 && rows <= k.geometry.frames, "audio rows {rows}");
    for &id in codes {
        ensure!((0..CODEBOOK).contains(&id), "audio code {id}");
    }
    copy_h2d(k, codes, &mut buf.ids.slice_mut(..codes.len()))?;
    launch_row_sum(k, table, &buf.ids, &mut buf.audio, rows, BB_H)?;
    let wide = download_f32(k, &buf.audio, rows * BB_H)?;
    Ok(wide.into_iter().map(bf16::from_f32).collect())
}

fn check_positions(positions: &Positions, geometry: Geometry) -> Result<()> {
    let Positions {
        text,
        audio,
        eos,
        seq,
    } = positions;
    ensure!((1..=geometry.backbone).contains(seq), "seq {seq}");
    ensure!(
        text.len() <= TEXT_MAX && audio.len() <= geometry.frames,
        "position counts"
    );
    let mut seen = vec![0u8; *seq];
    for &index in text {
        ensure!(index < *seq && seen[index] == 0, "text position {index}");
        seen[index] = 1;
    }
    for &index in audio {
        ensure!(index > 0 && index < *seq, "audio position {index}");
        ensure!(seen[index] == 0, "duplicate position {index}");
        seen[index] = 2;
    }
    for &index in eos {
        ensure!(index < *seq && seen[index] == 0, "eos position {index}");
        seen[index] = 3;
    }
    ensure!(seen.iter().all(|&slot| slot != 0), "unassigned position");
    Ok(())
}

fn assemble_hidden(
    projected: &[f32],
    positions: &Positions,
    audio: &[bf16],
    eos: Option<&[bf16]>,
) -> Result<Vec<bf16>> {
    ensure!(
        projected.len() == positions.text.len() * BB_H,
        "projected length"
    );
    ensure!(
        audio.len() == positions.audio.len() * BB_H,
        "audio sum length"
    );
    if positions.eos.is_empty() {
        ensure!(eos.is_none(), "eos embedding");
    } else {
        ensure!(eos.is_some_and(|row| row.len() == BB_H), "eos embedding");
    }
    let mut hidden = vec![bf16::ZERO; positions.seq * BB_H];
    for (row, &pos) in positions.text.iter().enumerate() {
        for col in 0..BB_H {
            hidden[pos * BB_H + col] = bf16::from_f32(projected[row * BB_H + col]);
        }
    }
    for (frame, &pos) in positions.audio.iter().enumerate() {
        let dst = pos * BB_H;
        let src = frame * BB_H;
        hidden[dst..dst + BB_H].copy_from_slice(&audio[src..src + BB_H]);
    }
    if let Some(row) = eos {
        for &pos in &positions.eos {
            let dst = pos * BB_H;
            hidden[dst..dst + BB_H].copy_from_slice(row);
        }
    }
    Ok(hidden)
}

fn depth_ids(codes: &[i32]) -> Result<[u32; DP_ROWS]> {
    ensure!(codes.len() == DP_ROWS, "depth frame codes");
    ensure!(codes[0] == 0, "depth pad");
    let mut ids = [0u32; DP_ROWS];
    let vocab = CODEBOOK as usize;
    for book in 0..HEAD_N {
        let code = codes[book + 1];
        ensure!((0..CODEBOOK).contains(&code), "depth code {code}");
        let index = book * vocab + usize::try_from(code)?;
        ensure!(index < BOOKS * vocab, "depth embed {index}");
        ids[book + 1] = u32::try_from(index)?;
    }
    Ok(ids)
}

fn depth_frame(k: &Kern, buf: &mut Buf, blas: &Blas, input: DepthIn<'_>) -> Result<()> {
    let DepthIn {
        layers,
        norm,
        projector,
        embed,
        table,
        flash,
        cond,
        ids,
        frame,
        slot,
    } = input;
    ensure!(cond.len() == BB_H && ids.len() == DP_ROWS, "depth frame");
    stage_depth_ids(k, buf, ids)?;
    embed_tokens(
        k,
        Embed {
            weight: embed,
            ids: &buf.tok,
            y: &mut buf.embed_ws,
            id_off: 0,
            y_off: 0,
            rows: DP_ROWS,
            dim: BB_H,
        },
    )?;
    stage_depth_cond(k, buf, cond)?;
    upload_origin(k, &mut buf.start, 0)?;
    depth_after(
        k,
        buf,
        blas,
        DepthRun {
            layers,
            norm,
            projector,
            table,
            flash,
            frame,
            slot,
        },
    )
}

fn stage_depth_ids(k: &Kern, buf: &mut Buf, ids: &[u32]) -> Result<()> {
    ensure!(ids.len() == DP_ROWS, "depth frame");
    k.stream.memset_zeros(&mut buf.embed_ws)?;
    copy_h2d(k, ids, &mut buf.tok.slice_mut(..DP_ROWS))
}

fn stage_depth_cond(k: &Kern, buf: &mut Buf, cond: &[f32]) -> Result<()> {
    ensure!(cond.len() == BB_H, "depth frame");
    let mut row = vec![bf16::ZERO; BB_H];
    for (dst, &value) in row.iter_mut().zip(cond.iter()) {
        *dst = bf16::from_f32(value);
    }
    copy_h2d(k, &row, &mut buf.embed_ws.slice_mut(..BB_H))
}

struct DepthRun<'a> {
    layers: &'a [DecoderLayer],
    norm: &'a CudaSlice<bf16>,
    projector: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    frame: usize,
    slot: KvSlot,
}

fn depth_after(k: &Kern, buf: &mut Buf, blas: &Blas, run: DepthRun<'_>) -> Result<()> {
    let DepthRun {
        layers,
        norm,
        projector,
        table,
        flash,
        frame,
        slot,
    } = run;
    gemm(
        k,
        blas,
        Gemm {
            w: projector,
            x: &mut buf.embed_ws,
            y: &mut buf.h,
            x_off: 0,
            y_off: 0,
            logical: DP_ROWS,
            output: DP_H,
            input: BB_H,
        },
    )?;
    let geom = DecGeom {
        rows: DP_ROWS,
        hidden: DP_H,
        intermediate: DP_I,
        q_heads: DP_HEADS,
        kv_heads: DP_KV,
        dim: DP_DIM,
        eps: DP_EPS,
    };
    for layer in layers {
        decoder_layer(
            k,
            buf,
            blas,
            DecPass {
                layer,
                table,
                flash: &mut *flash,
                kind: RopeKind::Skip,
                geom,
                origin: 0,
                capacity: DP_ROWS,
                slot,
            },
        )?;
    }
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: norm,
            rows: DP_ROWS,
            width: DP_H,
            mode: RmsMode::Standard,
            eps: DP_EPS,
        },
    )?;
    let n = DP_ROWS * DP_H;
    let dst = frame * n;
    copy_d2d(k, &buf.n.slice(..n), &mut buf.stack.slice_mut(dst..dst + n))
}

fn depth_heads(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    heads: &[CudaSlice<bf16>],
    frames: usize,
    plant: bool,
) -> Result<Vec<f32>> {
    ensure!(heads.len() == HEAD_N, "head count");
    let vocab = CODEBOOK as usize;
    let mut out = vec![0f32; frames * HEAD_N * vocab];
    for book in 0..HEAD_N {
        for frame in 0..frames {
            let src = (frame * DP_ROWS + book + 1) * DP_H;
            let dst = frame * DP_H;
            copy_d2d(
                k,
                &buf.stack.slice(src..src + DP_H),
                &mut buf.head_in.slice_mut(dst..dst + DP_H),
            )?;
        }
        let which = if plant && book == 0 { 1 } else { book };
        gemm(
            k,
            blas,
            Gemm {
                w: &heads[which],
                x: &mut buf.head_in,
                y: &mut buf.head_out,
                x_off: 0,
                y_off: 0,
                logical: frames,
                output: vocab,
                input: DP_H,
            },
        )?;
        let part = download_f32(k, &buf.head_out, frames * vocab)?;
        for frame in 0..frames {
            let dst = (frame * HEAD_N + book) * vocab;
            let src = frame * vocab;
            out[dst..dst + vocab].copy_from_slice(&part[src..src + vocab]);
        }
    }
    Ok(out)
}

struct ScorePass<'a> {
    layers: &'a [DecoderLayer],
    norm: &'a CudaSlice<bf16>,
    lm: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    rows: usize,
    origin: i32,
    score_row: usize,
}

struct DepthStep<'a> {
    w: &'a Weights,
    flash: &'a mut Flash,
    cond: &'a [f32],
    codes: &'a [i32],
    frame: usize,
    plant: bool,
}

fn upload_hidden(k: &Kern, buf: &mut Buf, src: &[f32]) -> Result<()> {
    ensure!(
        !src.is_empty() && src.len().is_multiple_of(BB_H),
        "hidden rows"
    );
    ensure!(
        src.iter().all(|value| value.is_finite()),
        "non-finite hidden"
    );
    let host: Vec<bf16> = src.iter().copied().map(bf16::from_f32).collect();
    copy_h2d(k, &host, &mut buf.h.slice_mut(..host.len()))
}

fn stage_audio_codes(k: &Kern, buf: &mut Buf, codes: &[i32]) -> Result<()> {
    ensure!(codes.len() == BOOKS, "audio row");
    for &id in codes {
        ensure!((0..CODEBOOK).contains(&id), "audio code {id}");
    }
    copy_h2d(k, codes, &mut buf.ids.slice_mut(..BOOKS))
}

fn apply_audio_row(k: &Kern, table: &CudaSlice<bf16>, buf: &mut Buf) -> Result<()> {
    launch_row_sum(k, table, &buf.ids, &mut buf.audio, 1, BB_H)?;
    copy_d2d(k, &buf.audio.slice(..BB_H), &mut buf.h.slice_mut(..BB_H))
}

fn backbone_rows(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    pass: ScorePass<'_>,
    audio: Option<&CudaSlice<bf16>>,
    keep_scores: bool,
) -> Result<Vec<f32>> {
    ensure!(pass.rows > 0 && pass.score_row < pass.rows, "score row");
    ensure!(pass.origin >= 0, "score origin");
    let end = usize::try_from(pass.origin)?
        .checked_add(pass.rows)
        .context("backbone cache")?;
    ensure!(end <= k.geometry.backbone, "backbone cache");
    ensure!(pass.layers.len() == BB_LAYERS, "backbone layers");
    set_meta(k, &mut buf.meta, pass.rows)?;
    upload_origin(k, &mut buf.start, pass.origin)?;
    let kind = if audio.is_some() {
        Replay::Step
    } else {
        Replay::Prefill(pass.rows)
    };
    with_graph(k, kind, || {
        if let Some(table) = audio {
            apply_audio_row(k, table, buf)?;
        }
        let geom = DecGeom {
            rows: pass.rows,
            hidden: BB_H,
            intermediate: BB_I,
            q_heads: BB_HEADS,
            kv_heads: BB_KV,
            dim: BB_DIM,
            eps: BB_EPS,
        };
        for (index, layer) in pass.layers.iter().enumerate() {
            decoder_layer(
                k,
                buf,
                blas,
                DecPass {
                    layer,
                    table: pass.table,
                    flash: &mut *pass.flash,
                    kind: RopeKind::Cast,
                    geom,
                    origin: pass.origin,
                    capacity: k.geometry.backbone,
                    slot: KvSlot::Layer(index),
                },
            )?;
        }
        rms(
            k,
            &buf.meta,
            Rms {
                x: &buf.h,
                y: &mut buf.n,
                w: pass.norm,
                rows: pass.rows,
                width: BB_H,
                mode: RmsMode::Standard,
                eps: BB_EPS,
            },
        )?;
        gemm(
            k,
            blas,
            Gemm {
                w: pass.lm,
                x: &mut buf.n,
                y: &mut buf.d,
                x_off: 0,
                y_off: 0,
                logical: pass.rows,
                output: BB_VOCAB,
                input: BB_H,
            },
        )?;
        argmax_backbone(k, buf, pass.score_row)
    })?;
    if !keep_scores {
        return Ok(Vec::new());
    }
    download_row(k, &buf.d, pass.score_row, BB_VOCAB)
}

fn depth_input(codes: &[i32]) -> Result<[u32; DP_ROWS]> {
    ensure!(codes.len() == BOOKS, "depth frame codes");
    let mut row = [0i32; DP_ROWS];
    for (book, &code) in codes.iter().take(HEAD_N).enumerate() {
        row[book + 1] = code;
    }
    depth_ids(&row)
}

fn depth_head_row(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    heads: &[CudaSlice<bf16>],
    frame: usize,
    book: usize,
    plant: bool,
) -> Result<()> {
    let vocab = CODEBOOK as usize;
    let src = (frame * DP_ROWS + book + 1) * DP_H;
    copy_d2d(
        k,
        &buf.stack.slice(src..src + DP_H),
        &mut buf.head_in.slice_mut(..DP_H),
    )?;
    let which = if plant && book == 0 { 1 } else { book };
    gemm(
        k,
        blas,
        Gemm {
            w: &heads[which],
            x: &mut buf.head_in,
            y: &mut buf.head_out,
            x_off: 0,
            y_off: 0,
            logical: 1,
            output: vocab,
            input: DP_H,
        },
    )
}

fn depth_pack(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    heads: &[CudaSlice<bf16>],
    frame: usize,
    plant: bool,
) -> Result<()> {
    let vocab = CODEBOOK as usize;
    let pack = gemm_rows(1, DP_H) * vocab;
    let packed = HEAD_N * vocab;
    ensure!(
        pack + packed <= buf.head_out.len() && vocab <= buf.head_in.len(),
        "head pack"
    );
    for book in 0..HEAD_N {
        depth_head_row(k, buf, blas, heads, frame, book, plant)?;
        copy_d2d(
            k,
            &buf.head_out.slice(..vocab),
            &mut buf.head_in.slice_mut(..vocab),
        )?;
        let dst = pack + book * vocab;
        copy_d2d(
            k,
            &buf.head_in.slice(..vocab),
            &mut buf.head_out.slice_mut(dst..dst + vocab),
        )?;
    }
    Ok(())
}

fn depth_step(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    step: DepthStep<'_>,
    keep_scores: bool,
) -> Result<Vec<f32>> {
    set_meta(k, &mut buf.meta, DP_ROWS)?;
    let ids = depth_input(step.codes)?;
    let vocab = CODEBOOK as usize;
    let pack = gemm_rows(1, DP_H) * vocab;
    let packed = HEAD_N * vocab;
    if !k.graph_on.get() || step.plant {
        depth_frame(
            k,
            buf,
            blas,
            DepthIn {
                layers: &step.w.depth,
                norm: &step.w.depth_norm,
                projector: &step.w.projector,
                embed: &step.w.audio,
                table: &k.table_depth,
                flash: step.flash,
                cond: step.cond,
                ids: &ids,
                frame: step.frame,
                slot: KvSlot::Depth,
            },
        )?;
        depth_pack(k, buf, blas, &step.w.heads, step.frame, step.plant)?;
        argmax_heads(k, buf)?;
        if !keep_scores {
            return Ok(Vec::new());
        }
        return download_elems(k, &buf.head_out, pack, packed);
    }
    // Row 0 is the cond. The graph embeds rows 1..15 and does not rewrite row 0.
    stage_depth_ids(k, buf, &ids)?;
    stage_depth_cond(k, buf, step.cond)?;
    upload_origin(k, &mut buf.start, 0)?;
    with_graph(k, Replay::Depth, || {
        embed_tokens(
            k,
            Embed {
                weight: &step.w.audio,
                ids: &buf.tok,
                y: &mut buf.embed_ws,
                id_off: 1,
                y_off: BB_H,
                rows: DP_ROWS - 1,
                dim: BB_H,
            },
        )?;
        depth_after(
            k,
            buf,
            blas,
            DepthRun {
                layers: &step.w.depth,
                norm: &step.w.depth_norm,
                projector: &step.w.projector,
                table: &k.table_depth,
                flash: &mut *step.flash,
                frame: 0,
                slot: KvSlot::Depth,
            },
        )?;
        depth_pack(k, buf, blas, &step.w.heads, 0, false)?;
        argmax_heads(k, buf)
    })?;
    if !keep_scores {
        return Ok(Vec::new());
    }
    download_elems(k, &buf.head_out, pack, packed)
}

fn depth_sample_d2d_bytes() -> u64 {
    (HEAD_N * 9 * 4) as u64
}

fn stage_depth_runtime(k: &Kern, buf: &mut Buf, rows: usize, start: usize) -> Result<()> {
    if k.graph_on.get() {
        let meta = match rows {
            1 => &k.depth_meta_one,
            2 => &k.depth_meta_two,
            _ => bail!("depth sample rows {rows}"),
        };
        copy_d2d(k, meta, &mut buf.meta)?;
        copy_d2d(k, &k.depth_starts.slice(start..start + 1), &mut buf.start)
    } else {
        set_meta(k, &mut buf.meta, rows)?;
        upload_origin(k, &mut buf.start, i32::try_from(start)?)
    }
}

struct DepthSampleRun<'a> {
    layers: &'a [DecoderLayer],
    norm: &'a CudaSlice<bf16>,
    projector: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    rows: usize,
    start: usize,
}

fn depth_sample_transform(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    run: DepthSampleRun<'_>,
) -> Result<()> {
    let DepthSampleRun {
        layers,
        norm,
        projector,
        table,
        flash,
        rows,
        start,
    } = run;
    gemm(
        k,
        blas,
        Gemm {
            w: projector,
            x: &mut buf.embed_ws,
            y: &mut buf.h,
            x_off: 0,
            y_off: 0,
            logical: rows,
            output: DP_H,
            input: BB_H,
        },
    )?;
    let geom = DecGeom {
        rows,
        hidden: DP_H,
        intermediate: DP_I,
        q_heads: DP_HEADS,
        kv_heads: DP_KV,
        dim: DP_DIM,
        eps: DP_EPS,
    };
    for (index, layer) in layers.iter().enumerate() {
        decoder_layer(
            k,
            buf,
            blas,
            DecPass {
                layer,
                table,
                flash: &mut *flash,
                kind: RopeKind::Skip,
                geom,
                origin: i32::try_from(start)?,
                capacity: DP_ROWS,
                slot: KvSlot::DepthLayer(index),
            },
        )?;
    }
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: norm,
            rows,
            width: DP_H,
            mode: RmsMode::Standard,
            eps: DP_EPS,
        },
    )
}

struct DepthSampleHead<'a> {
    weight: &'a CudaSlice<bf16>,
    head: usize,
    hidden_row: usize,
    counter_index: usize,
    sampling: crate::sampling::Sampling,
    seed: u64,
}

fn depth_sample_head(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    call: DepthSampleHead<'_>,
) -> Result<()> {
    ensure!(
        call.head < HEAD_N && call.hidden_row < DP_ROWS,
        "depth sample head"
    );
    gemm(
        k,
        blas,
        Gemm {
            w: call.weight,
            x: &mut buf.n,
            y: &mut buf.head_out,
            x_off: call.hidden_row * DP_H,
            y_off: 0,
            logical: 1,
            output: CODEBOOK as usize,
            input: DP_H,
        },
    )?;
    sample_rows(
        k,
        &buf.head_out,
        &mut buf.probabilities,
        &mut buf.picked,
        &mut buf.backbone_history,
        &buf.sample_counters,
        SampleRequest {
            source_start: 0,
            picked_start: call.head + 1,
            rows: 1,
            vocab: CODEBOOK as usize,
            sampling: call.sampling,
            seed: call.seed,
            stream: 1,
            counter_index: call.counter_index,
            allow: -1,
            repetition: false,
        },
    )
}

fn embed_sampled(
    k: &Kern,
    buf: &mut Buf,
    weight: &CudaSlice<bf16>,
    code_slot: usize,
    book: usize,
    row: usize,
) -> Result<()> {
    ensure!(
        code_slot < BOOKS && book < HEAD_N && row < DP_ROWS,
        "sampled embed"
    );
    let code = buf.picked.slice(code_slot..code_slot + 1);
    let mut out = buf.embed_ws.slice_mut(row * BB_H..(row + 1) * BB_H);
    let offset = i32::try_from(book * CODEBOOK as usize)?;
    unsafe {
        k.stream
            .launch_builder(&k.embed_code)
            .arg(weight)
            .arg(&code)
            .arg(&mut out)
            .arg(&offset)
            .arg(&CODEBOOK)
            .arg(&(BB_H as i32))
            .arg(&1i32)
            .launch(ops::flat(BB_H))?;
    }
    Ok(())
}

struct DepthSample<'a> {
    w: &'a Weights,
    flash: &'a mut Flash,
    cond: &'a [f32],
    frame: usize,
    sampling: crate::sampling::Sampling,
    seed: u64,
}

fn sample_depth(k: &Kern, buf: &mut Buf, blas: &Blas, step: DepthSample<'_>) -> Result<()> {
    stage_depth_cond(k, buf, step.cond)?;
    let flash = &mut *step.flash;
    let counters = (0..HEAD_N)
        .map(|head| depth_sample_counter(step.frame) + head as u64)
        .collect::<Vec<_>>();
    k.stream.memcpy_htod(&counters, &mut buf.sample_counters)?;
    k.h2d
        .set(k.h2d.get() + (HEAD_N * std::mem::size_of::<u64>()) as u64);
    with_graph(k, Replay::DepthSample, || {
        embed_sampled(k, buf, &step.w.audio, 0, 0, 1)?;
        stage_depth_runtime(k, buf, 2, 0)?;
        depth_sample_transform(
            k,
            buf,
            blas,
            DepthSampleRun {
                layers: &step.w.depth,
                norm: &step.w.depth_norm,
                projector: &step.w.projector,
                table: &k.table_depth,
                flash: &mut *flash,
                rows: 2,
                start: 0,
            },
        )?;
        depth_sample_head(
            k,
            buf,
            blas,
            DepthSampleHead {
                weight: &step.w.heads[0],
                head: 0,
                hidden_row: 1,
                counter_index: 0,
                sampling: step.sampling,
                seed: step.seed,
            },
        )?;
        for head in 1..HEAD_N {
            embed_sampled(k, buf, &step.w.audio, head, head, 0)?;
            stage_depth_runtime(k, buf, 1, head + 1)?;
            depth_sample_transform(
                k,
                buf,
                blas,
                DepthSampleRun {
                    layers: &step.w.depth,
                    norm: &step.w.depth_norm,
                    projector: &step.w.projector,
                    table: &k.table_depth,
                    flash: &mut *flash,
                    rows: 1,
                    start: head + 1,
                },
            )?;
            depth_sample_head(
                k,
                buf,
                blas,
                DepthSampleHead {
                    weight: &step.w.heads[head],
                    head,
                    hidden_row: 0,
                    counter_index: head,
                    sampling: step.sampling,
                    seed: step.seed,
                },
            )?;
        }
        Ok(())
    })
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

struct GreedyIn<'a> {
    projected: &'a [f32],
    cond: &'a [f32],
    text_rows: usize,
    fed: &'a [i32],
    frames: &'a [i32],
    plant_head: bool,
    ids_only: bool,
}

struct GreedyOut {
    backbone: Vec<f32>,
    depth: Vec<f32>,
    backbone_ids: Vec<u32>,
    depth_ids: Vec<u32>,
}

impl Breeze {
    pub fn load(weights: &Path, runtime: &Path) -> Result<Self> {
        Self::load_geometry(weights, runtime, GREEDY_GEOMETRY, 0)
    }

    pub fn load_for_generation(
        weights: &Path,
        runtime: &Path,
        ordinal: usize,
        text_rows: usize,
        max_new_tokens: usize,
    ) -> Result<Self> {
        let geometry = generation_geometry(text_rows, max_new_tokens)?;
        Self::load_geometry(weights, runtime, geometry, ordinal)
    }

    fn load_geometry(
        weights: &Path,
        runtime: &Path,
        geometry: Geometry,
        ordinal: usize,
    ) -> Result<Self> {
        ensure!(runtime.is_dir(), "runtime directory");
        let device = Device::new(ordinal)?;
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "Breeze requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        // Two streams enable event waits. Capture rejects a wait recorded outside it.
        unsafe {
            device.ctx.disable_event_tracking();
        }
        let ops = Ops::new(&device.ctx)?;
        let common = CommonOpsRef::new(&device.ctx)?;
        let rope_module = cubin::module(&device.ctx, "rope")?;
        let embed_module = cubin::module(&device.ctx, "embed")?;
        let act_module = cubin::module(&device.ctx, "act")?;
        let sample_module = cubin::module(&device.ctx, "sample")?;
        let rope_one_plus = rope_module.load_function("qknorm_rope_table_kv_one_plus")?;
        let rope_cast = rope_module.load_function("qknorm_rope_table_kv_cast")?;
        let rope_skip = rope_module.load_function("qknorm_rope_table_kv_skip")?;
        let embed_rows_sum = embed_module.load_function("embed_rows_sum")?;
        let embed_code = embed_module.load_function("embed_code_broadcast")?;
        let residual_scale = act_module.load_function("residual_scale")?;
        let distribution = sample_module.load_function("distribution_rows_bf16")?;
        let categorical = sample_module.load_function("categorical_sample_rows")?;
        let stream = device.stream.clone();
        let table_slide = upload_table(&stream, TEXT_POSITIONS, TEXT_DIM, text_rope_law(false))?;
        let table_full = upload_table(&stream, TEXT_POSITIONS, TEXT_DIM, text_rope_law(true))?;
        let identity = identity_rope_table(TEXT_POSITIONS, TEXT_DIM)?;
        let table_identity = stream.clone_htod(&identity)?;
        stream.synchronize()?;
        let table_backbone = upload_table(
            &stream,
            geometry.backbone,
            BB_DIM,
            RopeLaw::Plain {
                theta: 1_000_000.0,
                divisor: 1.0,
            },
        )?;
        let table_depth = upload_table(&stream, DP_ROWS, DP_DIM, RopeLaw::Llama3)?;
        let depth_starts = stream.clone_htod(&(0..i32::try_from(DP_ROWS)?).collect::<Vec<_>>())?;
        let depth_meta_one = stream.clone_htod(&[0, 1, 1, 1, 1, 0, 0, 0])?;
        let depth_meta_two = stream.clone_htod(&[0, 2, 2, 2, 1, 0, 0, 0])?;
        stream.synchronize()?;
        let (slide_left, slide_right) = flash::window_radii(512);
        ensure!(slide_left == 255 && slide_right == 256, "window radii");
        let text_full = Flash::new(stream.clone(), TEXT_MAX, TEXT_HEADS, TEXT_KV, TEXT_DIM)
            .context("text full attention")?;
        let text_slide = Flash::new_with_score(
            stream.clone(),
            TEXT_MAX,
            TEXT_HEADS,
            TEXT_KV,
            TEXT_DIM,
            Score {
                scale: 0.0625,
                window_left: Some(slide_left),
                window_right: Some(slide_right),
            },
            TEXT_MAX,
        )
        .context("text sliding attention")?;
        let mut backbone_flash =
            Flash::new(stream.clone(), geometry.backbone, BB_HEADS, BB_KV, BB_DIM)
                .context("backbone attention")?;
        let mut depth_flash = Flash::new(stream.clone(), DP_ROWS, DP_HEADS, DP_KV, DP_DIM)
            .context("depth attention")?;
        let buf = alloc_buf(&stream, geometry)?;
        backbone_flash.bind_position(&buf.start, geometry.backbone - 1)?;
        depth_flash.bind_position(&buf.start, DP_ROWS - 1)?;
        let closure = Rc::new(Closure::new(false, "breeze-m0".to_string()));
        let mut blas = Blas::new(&device, &ops, runtime, Rc::clone(&closure))?;
        blas.declare(1024, &coverage());
        let ckpt = MappedCheckpoint::open(weights).context("open breeze weights")?;
        let mut weight_bytes = 0usize;
        let w = load_weights(&ckpt, &stream, &mut weight_bytes)?;
        drop(ckpt);
        eprintln!("weight_bytes={weight_bytes}");
        Ok(Self {
            w,
            k: Kern {
                stream,
                geometry,
                ops,
                common,
                rope_one_plus,
                rope_cast,
                rope_skip,
                embed_rows_sum,
                embed_code,
                residual_scale,
                distribution,
                categorical,
                table_slide,
                table_full,
                table_identity,
                table_backbone,
                table_depth,
                depth_starts,
                depth_meta_one,
                depth_meta_two,
                drains: Cell::new(0),
                h2d: Cell::new(0),
                d2h: Cell::new(0),
                d2d: Cell::new(0),
                closure,
                graph_on: Cell::new(true),
                captured: RefCell::new(Captured {
                    step: None,
                    depth: None,
                    depth_sample: None,
                    prefill: Vec::new(),
                    text: Vec::new(),
                }),
                graph_launches: Cell::new(0),
                graph_captures: Cell::new(0),
                closure_frozen: Cell::new(false),
                #[cfg(test)]
                pad_plant: Cell::new(0),
                #[cfg(test)]
                pad_once: Cell::new(false),
            },
            flash: Flashes {
                text_full,
                text_slide,
                backbone: backbone_flash,
                depth: depth_flash,
                slide_left,
            },
            buf,
            blas,
            weight_bytes,
        })
    }

    pub fn text(&mut self, token_ids: &[u32], plant: TextPlant) -> Result<Vec<f32>> {
        let rows = token_ids.len();
        ensure!((1..=TEXT_MAX).contains(&rows), "text rows {rows}");
        ensure!(
            token_ids
                .iter()
                .all(|&id| id != TEXT_EOI && id < TEXT_VOCAB),
            "text token id"
        );
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        k.graph_launches.set(0);
        k.graph_captures.set(0);
        let slide_left = flash.slide_left;
        ensure!(slide_left > 0, "sliding window left");
        set_meta(k, &mut buf.meta, rows)?;
        copy_h2d(k, token_ids, &mut buf.tok.slice_mut(..rows))?;
        upload_origin(k, &mut buf.start, 0)?;
        {
            let mut body = || -> Result<()> {
                embed_tokens(
                    k,
                    Embed {
                        weight: &w.text_embed,
                        ids: &buf.tok,
                        y: &mut buf.h,
                        id_off: 0,
                        y_off: 0,
                        rows,
                        dim: TEXT_H,
                    },
                )?;
                for index in 0..w.text.len() {
                    let unwindowed = w.text[index].full || plant == TextPlant::WindowIgnored;
                    let window_left = if unwindowed { None } else { Some(slide_left) };
                    let step = TextStep {
                        rows,
                        plant,
                        window_left,
                    };
                    if unwindowed {
                        text_layer(&w.text[index], k, &mut flash.text_full, buf, blas, step)?;
                    } else {
                        text_layer(&w.text[index], k, &mut flash.text_slide, buf, blas, step)?;
                    }
                }
                rms(
                    k,
                    &buf.meta,
                    Rms {
                        x: &buf.h,
                        y: &mut buf.n,
                        w: &w.text_norm,
                        rows,
                        width: TEXT_H,
                        mode: RmsMode::ZeroCentered,
                        eps: TEXT_EPS,
                    },
                )?;
                gemm(
                    k,
                    blas,
                    Gemm {
                        w: &w.text_proj,
                        x: &mut buf.n,
                        y: &mut buf.d,
                        x_off: 0,
                        y_off: 0,
                        logical: rows,
                        output: TEXT_OUT,
                        input: TEXT_H,
                    },
                )
            };
            if plant == TextPlant::Nominal {
                with_graph(k, Replay::Text(rows), &mut body)?;
            } else {
                body()?;
            }
        }
        eprintln!(
            "GRAPH captures={} launches={}",
            k.graph_captures.get(),
            k.graph_launches.get()
        );
        download_f32(k, &buf.d, rows * TEXT_OUT)
    }

    pub fn sliding_layer(&mut self, hidden: &[f32], plant: TextPlant) -> Result<Vec<f32>> {
        ensure!(
            matches!(plant, TextPlant::Nominal | TextPlant::WindowIgnored),
            "sliding plant"
        );
        ensure!(hidden.len().is_multiple_of(TEXT_H), "sliding input");
        let rows = hidden.len() / TEXT_H;
        ensure!((1..=TEXT_MAX).contains(&rows), "sliding rows {rows}");
        ensure!(
            hidden.iter().all(|value| value.is_finite()),
            "non-finite sliding input"
        );
        let host: Vec<bf16> = hidden.iter().copied().map(bf16::from_f32).collect();
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        ensure!(!w.text[0].full, "layer 0 is full");
        copy_h2d(k, &host, &mut buf.h.slice_mut(..host.len()))?;
        set_meta(k, &mut buf.meta, rows)?;
        upload_origin(k, &mut buf.start, 0)?;
        let slide_left = flash.slide_left;
        ensure!(slide_left > 0, "sliding window left");
        let ignored = plant == TextPlant::WindowIgnored;
        let window_left = if ignored { None } else { Some(slide_left) };
        let step = TextStep {
            rows,
            plant,
            window_left,
        };
        if ignored {
            text_layer(&w.text[0], k, &mut flash.text_full, buf, blas, step)?;
        } else {
            text_layer(&w.text[0], k, &mut flash.text_slide, buf, blas, step)?;
        }
        download_f32(k, &buf.h, rows * TEXT_H)
    }

    pub fn backbone(
        &mut self,
        projected: &[f32],
        positions: &Positions,
        codes: &[i32],
        plant_audio: bool,
    ) -> Result<Vec<f32>> {
        check_positions(positions, self.k.geometry)?;
        ensure!(
            projected.len() == positions.text.len() * BB_H,
            "projected length"
        );
        ensure!(
            codes.len() == positions.audio.len() * BOOKS,
            "audio code length"
        );
        ensure!(
            projected.iter().all(|value| value.is_finite()),
            "non-finite projected"
        );
        for &id in codes {
            ensure!((0..CODEBOOK).contains(&id), "audio code {id}");
        }
        if plant_audio {
            ensure!(!positions.audio.is_empty(), "audio plant with no audio");
        }
        let rows = positions.seq;
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        let audio = if positions.audio.is_empty() {
            Vec::new()
        } else if plant_audio {
            let rotated = rotate_audio_table(k, &w.audio)?;
            sum_audio(k, &rotated, buf, codes, positions.audio.len())?
        } else {
            sum_audio(k, &w.audio, buf, codes, positions.audio.len())?
        };
        let eos = if positions.eos.is_empty() {
            None
        } else {
            let zeros = [0i32; BOOKS];
            Some(sum_audio(k, &w.audio, buf, &zeros, 1)?)
        };
        let hidden = assemble_hidden(projected, positions, &audio, eos.as_deref())?;
        copy_h2d(k, &hidden, &mut buf.h.slice_mut(..hidden.len()))?;
        set_meta(k, &mut buf.meta, rows)?;
        upload_origin(k, &mut buf.start, 0)?;
        let geom = DecGeom {
            rows,
            hidden: BB_H,
            intermediate: BB_I,
            q_heads: BB_HEADS,
            kv_heads: BB_KV,
            dim: BB_DIM,
            eps: BB_EPS,
        };
        for index in 0..w.backbone.len() {
            decoder_layer(
                k,
                buf,
                blas,
                DecPass {
                    layer: &w.backbone[index],
                    table: &k.table_backbone,
                    flash: &mut flash.backbone,
                    kind: RopeKind::Cast,
                    geom,
                    origin: 0,
                    capacity: rows,
                    slot: KvSlot::Shared,
                },
            )?;
        }
        rms(
            k,
            &buf.meta,
            Rms {
                x: &buf.h,
                y: &mut buf.n,
                w: &w.backbone_norm,
                rows,
                width: BB_H,
                mode: RmsMode::Standard,
                eps: BB_EPS,
            },
        )?;
        gemm(
            k,
            blas,
            Gemm {
                w: &w.lm,
                x: &mut buf.n,
                y: &mut buf.d,
                x_off: 0,
                y_off: 0,
                logical: rows,
                output: BB_VOCAB,
                input: BB_H,
            },
        )?;
        download_f32(k, &buf.d, rows * BB_VOCAB)
    }

    pub fn depth(
        &mut self,
        cond: &[f32],
        codes: &[i32],
        frames: usize,
        plant_head: bool,
    ) -> Result<Vec<f32>> {
        ensure!(
            (1..=self.k.geometry.frames).contains(&frames),
            "frames {frames}"
        );
        ensure!(cond.len() == frames * BB_H, "cond length");
        ensure!(codes.len() == frames * DP_ROWS, "depth code length");
        ensure!(
            cond.iter().all(|value| value.is_finite()),
            "non-finite cond"
        );
        let mut id_rows = Vec::with_capacity(frames);
        for frame in 0..frames {
            let start = frame * DP_ROWS;
            id_rows.push(depth_ids(&codes[start..start + DP_ROWS])?);
        }
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        let required_kv = DP_KV * DP_ROWS * DP_DIM;
        ensure!(
            buf.k.len() >= required_kv && buf.v.len() >= required_kv,
            "shared depth KV capacity {}/{} below {required_kv}",
            buf.k.len(),
            buf.v.len()
        );
        set_meta(k, &mut buf.meta, DP_ROWS)?;
        for frame in 0..frames {
            let cond_row = &cond[frame * BB_H..(frame + 1) * BB_H];
            depth_frame(
                k,
                buf,
                blas,
                DepthIn {
                    layers: &w.depth,
                    norm: &w.depth_norm,
                    projector: &w.projector,
                    embed: &w.audio,
                    table: &k.table_depth,
                    flash: &mut flash.depth,
                    cond: cond_row,
                    ids: &id_rows[frame],
                    frame,
                    slot: KvSlot::Shared,
                },
            )?;
        }
        depth_heads(k, buf, blas, &w.heads, frames, plant_head)
    }

    pub fn sample_decode(
        &mut self,
        projected: &[f32],
        text_rows: usize,
        sampling: crate::sampling::Sampling,
        seed: u64,
    ) -> Result<Vec<i32>> {
        ensure!((1..=TEXT_MAX).contains(&text_rows), "text rows {text_rows}");
        ensure!(
            projected.len() == text_rows * BB_H && projected.iter().all(|value| value.is_finite()),
            "sampled projected text"
        );
        ensure!(
            self.k.geometry.backbone == text_rows + self.k.geometry.frames,
            "sampled generation geometry"
        );
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        k.stream.memset_zeros(&mut buf.backbone_history)?;
        k.captured.borrow_mut().depth_sample = None;
        upload_hidden(k, buf, projected)?;
        let mut output = Vec::new();
        for frame in 0..k.geometry.frames {
            let prefill = frame == 0;
            let rows = if prefill { text_rows } else { 1 };
            let origin = if prefill { 0 } else { text_rows + frame - 1 };
            let score_row = if prefill { text_rows - 1 } else { 0 };
            backbone_rows(
                k,
                buf,
                blas,
                ScorePass {
                    layers: &w.backbone,
                    norm: &w.backbone_norm,
                    lm: &w.lm,
                    table: &k.table_backbone,
                    flash: &mut flash.backbone,
                    rows,
                    origin: i32::try_from(origin)?,
                    score_row,
                },
                (!prefill).then_some(&w.audio),
                false,
            )?;
            k.stream
                .memcpy_htod(&[frame as u64], &mut buf.sample_counters.slice_mut(0..1))?;
            k.h2d.set(k.h2d.get() + std::mem::size_of::<u64>() as u64);
            sample_rows(
                k,
                &buf.d,
                &mut buf.probabilities,
                &mut buf.picked,
                &mut buf.backbone_history,
                &buf.sample_counters,
                SampleRequest {
                    source_start: score_row * BB_VOCAB,
                    picked_start: 0,
                    rows: 1,
                    vocab: BB_VOCAB,
                    sampling,
                    seed,
                    stream: 0,
                    counter_index: 0,
                    allow: 2051,
                    repetition: true,
                },
            )?;
            let backbone = download_u32(k, &buf.picked, 0, 1)?[0];
            if backbone == 2051 {
                break;
            }
            ensure!(backbone < 2048, "reserved backbone token {backbone}");
            let cond = download_row(k, &buf.n, score_row, BB_H)?;
            let mut codes = [0i32; BOOKS];
            codes[0] = i32::try_from(backbone)?;
            sample_depth(
                k,
                buf,
                blas,
                DepthSample {
                    w,
                    flash: &mut flash.depth,
                    cond: &cond,
                    frame,
                    sampling,
                    seed,
                },
            )?;
            let depth = download_u32(k, &buf.picked, 1, HEAD_N)?;
            for (book, id) in depth.into_iter().enumerate() {
                ensure!(id < 2048, "reserved depth token {id}");
                codes[book + 1] = i32::try_from(id)?;
            }
            output.extend_from_slice(&codes);
            if frame + 1 < k.geometry.frames {
                stage_audio_codes(k, buf, &codes)?;
            }
        }
        ensure!(!output.is_empty(), "Breeze generated no audio frames");
        Ok(output)
    }

    /// Backbone KV is one BB_MAX cache per layer. Depth KV is DP_KV by DP_ROWS by DP_DIM, rewritten at positions 0..DP_ROWS before each depth attention.
    pub fn greedy_decode(
        &mut self,
        projected: &[f32],
        cond: &[f32],
        text_rows: usize,
        fed: &[i32],
        frames: &[i32],
        plant_head: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let out = self.decode_greedy(GreedyIn {
            projected,
            cond,
            text_rows,
            fed,
            frames,
            plant_head,
            ids_only: false,
        })?;
        Ok((out.backbone, out.depth))
    }

    pub fn greedy_ids(
        &mut self,
        projected: &[f32],
        cond: &[f32],
        text_rows: usize,
        fed: &[i32],
        frames: &[i32],
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let out = self.decode_greedy(GreedyIn {
            projected,
            cond,
            text_rows,
            fed,
            frames,
            plant_head: false,
            ids_only: true,
        })?;
        Ok((out.backbone_ids, out.depth_ids))
    }

    fn decode_greedy(&mut self, input: GreedyIn<'_>) -> Result<GreedyOut> {
        let GreedyIn {
            projected,
            cond,
            text_rows,
            fed,
            frames,
            plant_head,
            ids_only,
        } = input;
        let keep_scores = !ids_only;
        let (audio_steps, depth_frames) =
            decode_shape(projected, cond, text_rows, fed, frames, self.k.geometry)?;
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        k.drains.set(0);
        k.h2d.set(0);
        k.d2h.set(0);
        k.d2d.set(0);
        k.graph_launches.set(0);
        k.graph_captures.set(0);
        #[cfg(test)]
        if k.pad_plant.get() == 2 || k.pad_plant.get() == 3 {
            k.pad_once.set(false);
        }
        upload_hidden(k, buf, projected)?;
        let mut backbone = Vec::new();
        let mut depth = Vec::new();
        let mut backbone_ids = Vec::new();
        let mut depth_ids = Vec::new();
        if ids_only {
            backbone_ids.reserve(audio_steps + 1);
            depth_ids.reserve(depth_frames * HEAD_N);
        } else {
            backbone.reserve((audio_steps + 1) * BB_VOCAB);
            depth.reserve(depth_frames * HEAD_N * (CODEBOOK as usize));
        }
        let prefill_scores = backbone_rows(
            k,
            buf,
            blas,
            ScorePass {
                layers: &w.backbone,
                norm: &w.backbone_norm,
                lm: &w.lm,
                table: &k.table_backbone,
                flash: &mut flash.backbone,
                rows: text_rows,
                origin: 0,
                score_row: text_rows - 1,
            },
            None,
            keep_scores,
        )?;
        if ids_only {
            let id = download_u32(k, &buf.picked, 0, 1)?;
            take_backbone_id(&mut backbone_ids, id[0])?;
        } else {
            backbone.extend(prefill_scores);
        }
        let mut fed_rows = fed.chunks(BOOKS);
        let mut cond_rows = cond.chunks(BB_H);
        for (frame, codes) in frames.chunks(BOOKS).enumerate() {
            let row = cond_rows.next().context("cond row")?;
            let depth_scores = depth_step(
                k,
                buf,
                blas,
                DepthStep {
                    w,
                    flash: &mut flash.depth,
                    cond: row,
                    codes,
                    frame,
                    plant: plant_head,
                },
                keep_scores,
            )?;
            if frame < audio_steps {
                let fed_row = fed_rows.next().context("fed row")?;
                stage_audio_codes(k, buf, fed_row)?;
                let origin = i32::try_from(text_rows + frame)?;
                let step_scores = backbone_rows(
                    k,
                    buf,
                    blas,
                    ScorePass {
                        layers: &w.backbone,
                        norm: &w.backbone_norm,
                        lm: &w.lm,
                        table: &k.table_backbone,
                        flash: &mut flash.backbone,
                        rows: 1,
                        origin,
                        score_row: 0,
                    },
                    Some(&w.audio),
                    keep_scores,
                )?;
                if ids_only {
                    let packed = download_u32(k, &buf.picked, 0, BOOKS)?;
                    take_backbone_id(&mut backbone_ids, packed[0])?;
                    take_depth_ids(&mut depth_ids, &packed[1..])?;
                } else {
                    depth.extend(depth_scores);
                    backbone.extend(step_scores);
                }
            } else if ids_only {
                let heads = download_u32(k, &buf.picked, 1, HEAD_N)?;
                take_depth_ids(&mut depth_ids, &heads)?;
            } else {
                depth.extend(depth_scores);
            }
        }
        if ids_only {
            ensure!(backbone_ids.len() == audio_steps + 1, "backbone ids");
            ensure!(depth_ids.len() == depth_frames * HEAD_N, "depth ids");
        } else {
            ensure!(
                backbone.len() == (audio_steps + 1) * BB_VOCAB,
                "backbone scores"
            );
            ensure!(
                depth.len() == depth_frames * HEAD_N * (CODEBOOK as usize),
                "depth scores"
            );
        }
        // per_layer: 2 RMS, 4 QKV/O GEMMs, 1 RoPE, 1 attention, 2 residuals, 3 MLP GEMMs, 1 SwiGLU.
        let per_layer = 14;
        let prefill = BB_LAYERS * per_layer + 3;
        let step = prefill + 1;
        let frame_launches = 2 + DP_LAYERS * per_layer + 1 + HEAD_N + HEAD_N;
        eprintln!(
            "LAUNCH backbone_prefill={prefill} backbone_step={step} depth_frame={frame_launches}"
        );
        let (backbone_row_bytes, depth_row_bytes) = if ids_only {
            (4, 4)
        } else {
            (BB_VOCAB * 4, (CODEBOOK as usize) * 4)
        };
        eprintln!(
            "COPY backbone_row_bytes={backbone_row_bytes} backbone_copies={} depth_row_bytes={depth_row_bytes} depth_copies={} depth_kv_clears={}",
            audio_steps + 1,
            depth_frames * HEAD_N,
            0
        );
        let (drains, h2d, d2h, d2d) = if ids_only {
            traffic_ids(text_rows, audio_steps, depth_frames)
        } else {
            traffic(text_rows, audio_steps, depth_frames)
        };
        eprintln!(
            "TRAFFIC drains={drains} h2d={h2d} d2h={d2h} d2d={d2d} got_drains={} got_h2d={} got_d2h={} got_d2d={}",
            k.drains.get(),
            k.h2d.get(),
            k.d2h.get(),
            k.d2d.get()
        );
        eprintln!(
            "GRAPH captures={} launches={}",
            k.graph_captures.get(),
            k.graph_launches.get()
        );
        ensure!(
            k.drains.get() == drains
                && k.h2d.get() == h2d
                && k.d2h.get() == d2h
                && k.d2d.get() == d2d,
            "traffic"
        );
        Ok(GreedyOut {
            backbone,
            depth,
            backbone_ids,
            depth_ids,
        })
    }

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
#[path = "engine_breeze_tests.rs"]
mod tests;
