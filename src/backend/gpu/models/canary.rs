//! Teacher-forced Canary decoder over the shared FastConformer encoder.

mod decode;
mod layers;

#[cfg(all(test, feature = "cuda"))]
pub(in crate::backend::gpu) mod tests;
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaGraph;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
#[cfg(test)]
use crate::backend::gpu::Device;
use crate::backend::gpu::models::parakeet::ParakeetEncoder;
use crate::backend::gpu::ops::attention::flash::F32Attention;
use crate::format::checkpoint::MappedCheckpoint;
use anyhow::{Result, ensure};
use cudarc::cublas::CudaBlas;
#[cfg(test)]
use std::cell::RefCell;
#[cfg(test)]
use std::sync::atomic::AtomicU64;
use std::{cell::Cell, sync::Arc};

const HEADS: u32 = 8;
const HEAD_DIM: u32 = 128;
const INTERMEDIATE: u32 = 4096;
const MAX_POSITIONS: usize = 1024;

struct Linear {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    output: u32,
    input: u32,
}

struct Norm {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

struct Layer {
    input_norm: Norm,
    post_norm: Norm,
    final_norm: Norm,
    self_attn: Attention,
    cross_attn: Attention,
    fc1: Linear,
    fc2: Linear,
}

struct Ops {
    gather: CudaFunction,
    place: CudaFunction,
    residual: CudaFunction,
    activation: CudaFunction,
    bias: CudaFunction,
    bias_residual: CudaFunction,
    layer_norm: CudaFunction,
    argmax: CudaFunction,
    finite: CudaFunction,
}

enum Mark {
    GemmEx,
    Bias,
    BiasResidual,
    Norm,
    Residual,
    Activation,
    Gather,
    Place,
    Argmax,
    Finite,
    H2d,
    D2h,
    D2d,
    GraphLaunch,
    GraphCapture,
}

enum TokenSource {
    Host(u32),
    Device,
}

struct Pass<'a> {
    encoder: &'a CudaSlice<f32>,
    queries: u32,
    keys: u32,
    valid: u32,
    self_attn: &'a F32Attention,
    cross_attn: &'a F32Attention,
}

struct RowScratch {
    mix: CudaSlice<f32>,
    pos: CudaSlice<f32>,
    state: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kv: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    delta: CudaSlice<f32>,
    expanded: CudaSlice<f32>,
    activated: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    token: CudaSlice<i32>,
    bounds: CudaSlice<i32>,
    picked: CudaSlice<i32>,
    bound_ptr: u64,
    graph: Option<CudaGraph>,
}

struct KvCache {
    self_k: Vec<CudaSlice<f32>>,
    self_v: Vec<CudaSlice<f32>>,
    cross_k: Vec<CudaSlice<f32>>,
    cross_v: Vec<CudaSlice<f32>>,
    rows: u32,
    valid: u32,
    filled: u32,
    self_attn: F32Attention,
    cross_attn: F32Attention,
    scratch: RowScratch,
}

fn require_prompt_length(len: usize) -> Result<()> {
    ensure!(len > 0, "decoder sequence length is 0");
    ensure!(
        len <= MAX_POSITIONS,
        "decoder sequence length {len} exceeds {MAX_POSITIONS}"
    );
    Ok(())
}

fn require_step_position(filled: usize) -> Result<()> {
    ensure!(filled < MAX_POSITIONS, "decoder position {MAX_POSITIONS}");
    Ok(())
}

fn require_token_ids(tokens: &[u32], vocab: u32) -> Result<()> {
    ensure!(tokens.iter().all(|&id| id < vocab), "token id >= {vocab}");
    Ok(())
}

pub struct Canary {
    encoder: ParakeetEncoder,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    embed: CudaSlice<f32>,
    positions: CudaSlice<f32>,
    embedding_norm: Norm,
    layers: Vec<Layer>,
    norm: Norm,
    proj: Linear,
    ops: Ops,
    vocab: u32,
    hidden: u32,
    graph_on: Cell<bool>,
    #[cfg(test)]
    tally: Tally,
    #[cfg(test)]
    steps: RefCell<Vec<StepTally>>,
    #[cfg(test)]
    cross_writes: AtomicU64,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepTally {
    pub gemm_ex: u64,
    pub bias: u64,
    pub bias_residual: u64,
    pub norm: u64,
    pub residual: u64,
    pub activation: u64,
    pub gather: u64,
    pub place: u64,
    pub masked_softmax: u64,
    pub softmax: u64,
    pub sum_parts: u64,
    pub strided: u64,
    pub argmax: u64,
    pub finite: u64,
    pub h2d: u64,
    pub d2h: u64,
    pub d2d: u64,
    pub graph_launches: u64,
    pub graph_captures: u64,
}

#[cfg(test)]
struct Tally {
    gemm_ex: Cell<u64>,
    bias: Cell<u64>,
    bias_residual: Cell<u64>,
    norm: Cell<u64>,
    residual: Cell<u64>,
    activation: Cell<u64>,
    gather: Cell<u64>,
    place: Cell<u64>,
    argmax: Cell<u64>,
    finite: Cell<u64>,
    h2d: Cell<u64>,
    d2h: Cell<u64>,
    d2d: Cell<u64>,
    graph_launches: Cell<u64>,
    graph_captures: Cell<u64>,
}

#[cfg(test)]
struct Snap {
    host: StepTally,
    self_attn: [u64; 4],
    cross_attn: [u64; 4],
}

#[cfg(test)]
impl Tally {
    fn new() -> Self {
        Self {
            gemm_ex: Cell::new(0),
            bias: Cell::new(0),
            bias_residual: Cell::new(0),
            norm: Cell::new(0),
            residual: Cell::new(0),
            activation: Cell::new(0),
            gather: Cell::new(0),
            place: Cell::new(0),
            argmax: Cell::new(0),
            finite: Cell::new(0),
            h2d: Cell::new(0),
            d2h: Cell::new(0),
            d2d: Cell::new(0),
            graph_launches: Cell::new(0),
            graph_captures: Cell::new(0),
        }
    }

    fn mark(&self, kind: Mark) {
        let cell = match kind {
            Mark::GemmEx => &self.gemm_ex,
            Mark::Bias => &self.bias,
            Mark::BiasResidual => &self.bias_residual,
            Mark::Norm => &self.norm,
            Mark::Residual => &self.residual,
            Mark::Activation => &self.activation,
            Mark::Gather => &self.gather,
            Mark::Place => &self.place,
            Mark::Argmax => &self.argmax,
            Mark::Finite => &self.finite,
            Mark::GraphLaunch => &self.graph_launches,
            Mark::GraphCapture => &self.graph_captures,
            Mark::H2d | Mark::D2h | Mark::D2d => return,
        };
        cell.set(cell.get() + 1);
    }

    fn add_bytes(&self, kind: Mark, n: u64) {
        let cell = match kind {
            Mark::H2d => &self.h2d,
            Mark::D2h => &self.d2h,
            Mark::D2d => &self.d2d,
            _ => return,
        };
        cell.set(cell.get() + n);
    }

    fn host(&self) -> StepTally {
        StepTally {
            gemm_ex: self.gemm_ex.get(),
            bias: self.bias.get(),
            bias_residual: self.bias_residual.get(),
            norm: self.norm.get(),
            residual: self.residual.get(),
            activation: self.activation.get(),
            gather: self.gather.get(),
            place: self.place.get(),
            masked_softmax: 0,
            softmax: 0,
            sum_parts: 0,
            strided: 0,
            argmax: self.argmax.get(),
            finite: self.finite.get(),
            h2d: self.h2d.get(),
            d2h: self.d2h.get(),
            d2d: self.d2d.get(),
            graph_launches: self.graph_launches.get(),
            graph_captures: self.graph_captures.get(),
        }
    }

    fn store(&self, host: StepTally) {
        self.gemm_ex.set(host.gemm_ex);
        self.bias.set(host.bias);
        self.bias_residual.set(host.bias_residual);
        self.norm.set(host.norm);
        self.residual.set(host.residual);
        self.activation.set(host.activation);
        self.gather.set(host.gather);
        self.place.set(host.place);
        self.argmax.set(host.argmax);
        self.finite.set(host.finite);
        self.h2d.set(host.h2d);
        self.d2h.set(host.d2h);
        self.d2d.set(host.d2d);
        self.graph_launches.set(host.graph_launches);
        self.graph_captures.set(host.graph_captures);
    }
}

#[cfg(test)]
impl StepTally {
    fn sub(self, earlier: Self) -> Self {
        Self {
            gemm_ex: self.gemm_ex - earlier.gemm_ex,
            bias: self.bias - earlier.bias,
            bias_residual: self.bias_residual - earlier.bias_residual,
            norm: self.norm - earlier.norm,
            residual: self.residual - earlier.residual,
            activation: self.activation - earlier.activation,
            gather: self.gather - earlier.gather,
            place: self.place - earlier.place,
            masked_softmax: self.masked_softmax - earlier.masked_softmax,
            softmax: self.softmax - earlier.softmax,
            sum_parts: self.sum_parts - earlier.sum_parts,
            strided: self.strided - earlier.strided,
            argmax: self.argmax - earlier.argmax,
            finite: self.finite - earlier.finite,
            h2d: self.h2d - earlier.h2d,
            d2h: self.d2h - earlier.d2h,
            d2d: self.d2d - earlier.d2d,
            graph_launches: self.graph_launches - earlier.graph_launches,
            graph_captures: self.graph_captures - earlier.graph_captures,
        }
    }
}

fn tensor(
    checkpoint: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    name: &str,
    shape: &[usize],
) -> Result<CudaSlice<f32>> {
    let values = checkpoint.f32_tensor(name, shape)?;
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "non-finite published tensor {name}"
    );
    Ok(stream.clone_htod(&values)?)
}

fn linear(
    checkpoint: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    name: &str,
    output: u32,
    input: u32,
) -> Result<Linear> {
    Ok(Linear {
        weight: tensor(
            checkpoint,
            stream,
            &format!("{name}.weight"),
            &[output as usize, input as usize],
        )?,
        bias: tensor(
            checkpoint,
            stream,
            &format!("{name}.bias"),
            &[output as usize],
        )?,
        output,
        input,
    })
}

fn norm(checkpoint: &MappedCheckpoint, stream: &Arc<CudaStream>, prefix: &str) -> Result<Norm> {
    Ok(Norm {
        weight: tensor(checkpoint, stream, &format!("{prefix}.weight"), &[1024])?,
        bias: tensor(checkpoint, stream, &format!("{prefix}.bias"), &[1024])?,
    })
}

fn attention(
    checkpoint: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    prefix: &str,
) -> Result<Attention> {
    Ok(Attention {
        q: linear(checkpoint, stream, &format!("{prefix}.q_proj"), 1024, 1024)?,
        k: linear(checkpoint, stream, &format!("{prefix}.k_proj"), 1024, 1024)?,
        v: linear(checkpoint, stream, &format!("{prefix}.v_proj"), 1024, 1024)?,
        o: linear(checkpoint, stream, &format!("{prefix}.o_proj"), 1024, 1024)?,
    })
}

fn sinusoidal_rows(length: usize, channels: usize) -> Result<Vec<f32>> {
    ensure!(
        channels == 1024 && length > 0 && length <= MAX_POSITIONS,
        "decoder position shape"
    );
    let max_timescale = 10000f64.powf((channels as f64 - 2.0) / channels as f64);
    let increment = (max_timescale.ln() / (channels as f64 / 2.0 - 1.0)) as f32;
    let half = channels / 2;
    let scale = (channels as f32).sqrt();
    let mut rows = vec![0f32; length * channels];
    for position in 0..length {
        for index in 0..half {
            let phase = position as f32 * (-increment * index as f32).exp();
            let base = position * channels + index;
            rows[base] = phase.sin() / scale;
            rows[base + half] = phase.cos() / scale;
        }
    }
    Ok(rows)
}
