//! Native-F32 Parakeet FastConformer encoder.
#[cfg(test)]
use super::engine::profile;
use super::ops::common as ops;
use crate::backend::cuda::Device;
use crate::backend::cuda::engine::cubin;
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaGraph;
use crate::backend::gpu::CudaModule;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::CudaView;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::DevicePtrMut;
use crate::backend::gpu::LaunchConfig;
use crate::backend::gpu::PushKernelArg;
use crate::format::checkpoint::MappedCheckpoint;
use crate::models::parakeet::FastConformer;
use crate::models::parakeet::ParakeetSpec;
use crate::models::parakeet::conv_out;
use crate::models::parakeet::position_rows_fit;
use crate::models::parakeet::stream_conv_pads;
use anyhow::{Context, Result, ensure};
use cudarc::cublas::{CudaBlas, sys as cublas_sys};

/// Pinned f32 GEMM algorithm for the lane stack; AlgoChecked at 14/28/42/56 rows.
const LANE_GEMM_ALGO: cublas_sys::cublasGemmAlgo_t =
    cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_ALGO0;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::{
    borrow::Cow,
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

#[cfg(test)]
static ENCODE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(test)]
static ENCODE_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(test)]
static POSITION_UPLOADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(test)]
static ATTENTION_QUERY_ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

macro_rules! note_launch {
    () => {
        #[cfg(test)]
        {
            ENCODE_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    };
}

#[path = "engine_parakeet_encode.rs"]
mod encode;
#[path = "engine_parakeet_eou.rs"]
mod eou;
#[path = "engine_parakeet_load.rs"]
mod load;
#[path = "engine_parakeet_multitalker.rs"]
mod multitalker;
#[path = "engine_parakeet_stream.rs"]
mod stream;
#[path = "engine_parakeet_tdt.rs"]
mod tdt;

pub(crate) struct Linear {
    pub(crate) weight: CudaSlice<f32>,
    pub(crate) bias: Option<CudaSlice<f32>>,
    pub(crate) output: u32,
    pub(crate) input: u32,
}

struct Norm {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

struct FeedForward {
    norm: Norm,
    up: Linear,
    down: Linear,
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    relative: Linear,
    bias_u: CudaSlice<f32>,
    bias_v: CudaSlice<f32>,
}

struct Convolution {
    norm: Norm,
    pointwise1: Linear,
    depthwise: CudaSlice<f32>,
    depthwise_bias: Option<CudaSlice<f32>>,
    conv_weight: CudaSlice<f32>,
    conv_bias: CudaSlice<f32>,
    running_mean: Option<CudaSlice<f32>>,
    running_var: Option<CudaSlice<f32>>,
    pointwise2: Linear,
}

struct Block {
    ff1: FeedForward,
    ff2: FeedForward,
    attention: Attention,
    convolution: Convolution,
    attention_norm: Norm,
    output_norm: Norm,
}

struct SubsampleConv {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

struct Subsample {
    conv: [SubsampleConv; 3],
    pointwise: [Linear; 2],
}

pub(crate) struct Ops {
    pub(crate) conv2d: CudaFunction,
    pub(crate) mask_time: CudaFunction,
    pub(crate) pack: CudaFunction,
    depthwise: CudaFunction,
    batch_norm: CudaFunction,
    pub(crate) residual: CudaFunction,
    relative_attention: CudaFunction,
    pub(crate) lstm: CudaFunction,
    pub(crate) activation: CudaFunction,
    pub(crate) bias: CudaFunction,
    layer_norm: CudaFunction,
    pub(crate) argmax: CudaFunction,
    row_scale: CudaFunction,
}

struct PositionSlot {
    key_rows: u32,
    layers: Mutex<Option<Arc<[CudaSlice<f32>]>>>,
}

impl PositionSlot {
    fn within_budget(key_rows: &[u32], width: usize, layers: usize, mut bytes: usize) -> Vec<Self> {
        let mut slots = Vec::new();
        for &k in key_rows {
            let extent = (2 * k as usize - 1) * width * layers * size_of::<f32>();
            if extent <= bytes {
                bytes -= extent;
                slots.push(Self {
                    key_rows: k,
                    layers: Mutex::new(None),
                });
            }
        }
        slots
    }
}

enum PositionRows<'a> {
    Raw(Cow<'a, CudaSlice<f32>>),
    Projected(Arc<[CudaSlice<f32>]>),
}

impl PositionRows<'_> {
    fn for_layer(
        &self,
        encoder: &ParakeetEncoder,
        index: usize,
        key_rows: u32,
    ) -> Result<Cow<'_, CudaSlice<f32>>> {
        match self {
            Self::Raw(raw) => Ok(Cow::Owned(encoder.project_position(raw, index, key_rows)?)),
            Self::Projected(layers) => Ok(Cow::Borrowed(
                layers.get(index).context("position projection layer")?,
            )),
        }
    }
}

pub struct ParakeetEncoder {
    conformer: FastConformer,
    pub(crate) stream: Arc<CudaStream>,
    subsample: Subsample,
    subsample_linear: Linear,
    blas: CudaBlas,
    lane_up: Option<super::ops::blas::fp32::Fp32Projection>,
    blocks: Vec<Block>,
    position_slots: OnceLock<Vec<PositionSlot>>,
    pub(crate) ops: Ops,
    #[cfg(test)]
    encode_calls: AtomicU64,
}

pub(crate) struct LstmLayer {
    pub(crate) input: Linear,
    pub(crate) recurrent: Linear,
    pub(crate) bias_ih: CudaSlice<f32>,
    pub(crate) bias_hh: CudaSlice<f32>,
    pub(crate) hidden: CudaSlice<f32>,
    pub(crate) cell: CudaSlice<f32>,
    pub(crate) input_gates: CudaSlice<f32>,
    pub(crate) recurrent_gates: CudaSlice<f32>,
}

pub struct TdtTrajectory {
    pub tokens: Vec<u32>,
    pub durations: Vec<u32>,
    pub frames: Vec<usize>,
    pub capacity: usize,
}

pub struct ParakeetTdt {
    encoder: ParakeetEncoder,
    spec: ParakeetSpec,
    embedding: CudaSlice<f32>,
    lstm: Vec<LstmLayer>,
    decoder_projector: Linear,
    encoder_projector: Linear,
    joint: Linear,
    input: CudaSlice<f32>,
    cache: CudaSlice<f32>,
    joint_frame: CudaSlice<f32>,
    joint_sum: CudaSlice<f32>,
    joint_activated: CudaSlice<f32>,
    joint_logits: CudaSlice<f32>,
    selection: CudaSlice<u32>,
    step_index: CudaSlice<i32>,
    gather: CudaFunction,
    indexed_add_relu: CudaFunction,
    step_graphs: Option<(CudaGraph, CudaGraph)>,
    projected: Option<CudaSlice<f32>>,
    initialized: bool,
    #[cfg(test)]
    eager_steps: std::cell::Cell<bool>,
    #[cfg(test)]
    graph_captures: std::cell::Cell<u64>,
    #[cfg(test)]
    graph_launches: std::cell::Cell<u64>,
    #[cfg(test)]
    lstm_calls: std::cell::Cell<usize>,
}

pub(super) struct EncodedRows {
    pub(super) hidden: CudaSlice<f32>,
    mask: Vec<u8>,
    pub(super) valid: usize,
}

pub(crate) fn tensor(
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

pub(crate) fn linear(
    checkpoint: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    name: &str,
    output: u32,
    input: u32,
    bias: bool,
) -> Result<Linear> {
    linear_shaped(
        checkpoint,
        stream,
        name,
        output,
        input,
        bias,
        &[output as usize, input as usize],
    )
}

fn linear_shaped(
    checkpoint: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    name: &str,
    output: u32,
    input: u32,
    bias: bool,
    stored_shape: &[usize],
) -> Result<Linear> {
    Ok(Linear {
        weight: tensor(checkpoint, stream, &format!("{name}.weight"), stored_shape)?,
        bias: if bias {
            Some(tensor(
                checkpoint,
                stream,
                &format!("{name}.bias"),
                &[output as usize],
            )?)
        } else {
            None
        },
        output,
        input,
    })
}

fn norm(
    checkpoint: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    prefix: &str,
    hidden: u32,
) -> Result<Norm> {
    let size = [hidden as usize];
    Ok(Norm {
        weight: tensor(checkpoint, stream, &format!("{prefix}.weight"), &size)?,
        bias: tensor(checkpoint, stream, &format!("{prefix}.bias"), &size)?,
    })
}

fn flat(count: usize) -> LaunchConfig {
    super::ops::common::flat(count)
}

pub(crate) struct SpeechConvLaunch<'a> {
    pub(crate) input: &'a CudaSlice<f32>,
    pub(crate) weight: &'a CudaSlice<f32>,
    pub(crate) bias: &'a CudaSlice<f32>,
    pub(crate) output: &'a CudaSlice<f32>,
    pub(crate) time: u32,
    pub(crate) frequency: u32,
    pub(crate) in_channels: u32,
    pub(crate) out_channels: u32,
    pub(crate) groups: u32,
    pub(crate) valid_time: u32,
    pub(crate) pads: [u32; 4],
}

pub(crate) fn launch_speech_conv2d(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    call: SpeechConvLaunch<'_>,
) -> Result<()> {
    let lanes = 1u32;
    let [time_left, time_right, freq_left, freq_right] = call.pads;
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(call.input)
            .arg(call.weight)
            .arg(call.bias)
            .arg(call.output)
            .arg(&call.time)
            .arg(&call.frequency)
            .arg(&call.in_channels)
            .arg(&call.out_channels)
            .arg(&call.groups)
            .arg(&call.valid_time)
            .arg(&time_left)
            .arg(&time_right)
            .arg(&freq_left)
            .arg(&freq_right)
            .arg(&lanes)
            .launch(flat(call.output.len()))?;
    }
    note_launch!();
    Ok(())
}

fn duration_step(blank: bool, duration: u32) -> u32 {
    if blank && duration == 0 { 1 } else { duration }
}

fn decode_capacity(max_symbols: usize, physical_rows: usize) -> Result<usize> {
    ensure!(physical_rows > 0, "decode requires encoder rows");
    max_symbols
        .checked_mul(physical_rows)
        .context("decode capacity overflow")
}

fn decode_admit(generated: usize, capacity: usize) -> Result<()> {
    ensure!(
        generated < capacity,
        "decode capacity exceeded: generated={generated} capacity={capacity}"
    );
    Ok(())
}

fn relative_positions(rows: usize, hidden: usize) -> Result<Vec<f32>> {
    ensure!(
        rows > 0 && hidden >= 2 && hidden.is_multiple_of(2),
        "relative position shape"
    );
    let inverse: Vec<f32> = (0..hidden / 2)
        .map(|index| 1.0f32 / 10000f32.powf((2 * index) as f32 / hidden as f32))
        .collect();
    let mut positions = Vec::with_capacity((2 * rows - 1) * hidden);
    for row in 0..2 * rows - 1 {
        let position = (rows as isize - 1 - row as isize) as f32;
        for &frequency in &inverse {
            let phase = position * frequency;
            positions.push(phase.sin());
            positions.push(phase.cos());
        }
    }
    Ok(positions)
}

struct AttentionLaunch<'a> {
    q: CudaView<'a, f32>,
    k: &'a CudaSlice<f32>,
    v: &'a CudaSlice<f32>,
    relative: &'a CudaSlice<f32>,
    bias_u: &'a CudaSlice<f32>,
    bias_v: &'a CudaSlice<f32>,
    mask: &'a CudaSlice<u8>,
    output: &'a CudaSlice<f32>,
    rows: u32,
    key_rows: u32,
    query_offset: i64,
    kv_offset: i64,
    right_chunks: u32,
    valid_keys: u32,
    /// Speaker lanes: q/k/v/relative/output carry `lanes` planes; the mask is shared.
    lanes: u32,
    /// Sliding left window in rows (0 = chunk-aligned left_chunks semantics).
    left_slide: u32,
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StreamOmit {
    None,
    Keys,
    Conv,
}

#[derive(Default)]
pub struct StreamChunk {
    pub subsample: Vec<f32>,
    pub layer0: Vec<f32>,
    pub encoder: Vec<f32>,
}

struct ChunkCaches {
    conv: [CudaSlice<f32>; 3],
    keys: Vec<CudaSlice<f32>>,
    values: Vec<CudaSlice<f32>>,
    depthwise: Vec<CudaSlice<f32>>,
}

struct StreamWindow {
    key_rows: u32,
    query_offset: i64,
    kv_offset: i64,
    cached: u32,
    #[cfg(test)]
    omit: StreamOmit,
}

struct LayerStep {
    hidden: CudaSlice<f32>,
    key: CudaSlice<f32>,
    value: CudaSlice<f32>,
    depthwise: CudaSlice<f32>,
}

pub struct NemotronStream {
    tables: Vec<CudaSlice<f32>>,
    keys: Vec<CudaSlice<f32>>,
    values: Vec<CudaSlice<f32>>,
    depthwise: Vec<CudaSlice<f32>>,
    conv: [Option<CudaSlice<f32>>; 3],
    mask: CudaSlice<u8>,
    key_frames: usize,
    cumulative: u32,
    chunks: u32,
}

impl NemotronStream {
    pub fn key_frames(&self) -> usize {
        self.key_frames
    }

    pub fn cumulative(&self) -> u32 {
        self.cumulative
    }

    pub fn chunks(&self) -> u32 {
        self.chunks
    }
}

fn table_index(key_rows: u32) -> Result<usize> {
    ensure!(
        key_rows.is_multiple_of(4) && (4..=60).contains(&key_rows),
        "streaming key rows {key_rows}"
    );
    Ok((key_rows / 4 - 1) as usize)
}

fn stream_window(
    cumulative_before: u32,
    query_rows: u32,
    #[cfg(test)] omit: StreamOmit,
) -> Result<StreamWindow> {
    ensure!(query_rows == 4, "streaming query rows {query_rows}");
    let cached = if cumulative_before >= 57 {
        56
    } else {
        cumulative_before
    };
    let kv_offset = if cumulative_before >= 57 {
        cumulative_before - 56
    } else {
        0
    };
    let key_rows = cached + query_rows;
    table_index(key_rows)?;
    Ok(StreamWindow {
        key_rows,
        query_offset: i64::from(cumulative_before),
        kv_offset: i64::from(kv_offset),
        cached,
        #[cfg(test)]
        omit,
    })
}

fn attend_span(window: &StreamWindow, query_rows: u32) -> (u32, u32) {
    #[cfg(test)]
    if window.omit == StreamOmit::Keys {
        return (query_rows, u32::try_from(window.query_offset).unwrap_or(0));
    }
    #[cfg(not(test))]
    let _ = query_rows;
    (
        window.key_rows,
        u32::try_from(window.kv_offset).unwrap_or(0),
    )
}

fn copy_cached_keys(window: &StreamWindow) -> bool {
    #[cfg(test)]
    {
        window.omit != StreamOmit::Keys
    }
    #[cfg(not(test))]
    {
        let _ = window;
        true
    }
}

fn cached_key_dest(window: &StreamWindow, cached_elems: usize) -> usize {
    #[cfg(test)]
    if window.omit == StreamOmit::Keys {
        return 0;
    }
    #[cfg(not(test))]
    let _ = window;
    cached_elems
}

fn conv_cache_omitted(window: &StreamWindow) -> bool {
    #[cfg(test)]
    {
        window.omit == StreamOmit::Conv
    }
    #[cfg(not(test))]
    {
        let _ = window;
        false
    }
}

#[cfg(test)]
fn absolute_key_kept(
    q_abs: u32,
    k_abs: u32,
    chunk_size: u32,
    left_chunks: u32,
    right_chunks: u32,
) -> bool {
    let q_chunk = q_abs / chunk_size;
    let k_chunk = k_abs / chunk_size;
    let start = q_chunk.saturating_sub(left_chunks);
    (start..q_chunk + 1 + right_chunks).contains(&k_chunk)
}

/// EOU cache-aware streaming session: one encoder row per step under the
/// chunked_limited [70, 1] window, with hidden-row attention caches and
/// depthwise conv caches per layer.
pub struct EouStream {
    hidden_rows: Vec<CudaSlice<f32>>,
    depthwise: Vec<CudaSlice<f32>>,
    pub(crate) cache_len: usize,
    mask: CudaSlice<u8>,
}

pub struct EouStep {
    /// The two encoder query rows of this step, `[2, hidden]`.
    pub rows: Vec<f32>,
}

/// Multitalker streaming session state.
pub struct MultitalkerStream {
    keys: Vec<CudaSlice<f32>>,
    values: Vec<CudaSlice<f32>>,
    depthwise: Vec<CudaSlice<f32>>,
    mask: CudaSlice<u8>,
    lanes: u32,
    cumulative: u32,
    /// Per-lane encoded rows; an inactive lane's caches freeze at its own
    /// count until the reference's gating re-admits it.
    lane_cumulative: [u32; 4],
    /// A cold start on a mid-stream window convolves with the zero-filled
    /// 8-row left cache the reference initializes every lane with.
    cold_conv_pad: bool,
    steps: u32,
    pub(super) failed: bool,
    #[cfg(test)]
    trace_layers: bool,
    #[cfg(test)]
    pub(crate) trace: Vec<Vec<f32>>,
    #[cfg(test)]
    pub(crate) block_trace: Vec<Vec<f32>>,
}

impl MultitalkerStream {
    pub fn lanes(&self) -> u32 {
        self.lanes
    }

    pub fn cumulative(&self) -> u32 {
        self.cumulative
    }

    pub fn steps(&self) -> u32 {
        self.steps
    }
}

struct MultitalkerWindow {
    key_rows: u32,
    kv_offset: i64,
    // Zero-filled layout slots before absolute row zero at a cold start.
    zeros: u32,
    query_offset: i64,
    rows: u32,
    // The final keep_all step opens the window over every real key.
    right_chunks: u32,
    // Sliding left window in rows (the reference's att_left as rows).
    left_slide: u32,
}

/// Per-layer streaming caches produced by one multitalker layer step.
struct MultitalkerLayerStep {
    key: CudaSlice<f32>,
    value: CudaSlice<f32>,
    depthwise: CudaSlice<f32>,
}
/// Per-call mode flags for the multitalker encode step: keep-all rows
/// (kernel mode) versus the 14-row emission window, and whether the
/// pre-encode input is shared across the lane stack.
pub(crate) struct MultitalkerStepMode<'a> {
    pub(crate) taps: Option<&'a mut MultitalkerStep>,
    pub(crate) keep_all: bool,
    pub(crate) shared_pre_encode: bool,
}

/// Per-step diar masks `[lanes, 14]`.
pub(crate) struct MultitalkerMasks<'a> {
    pub spk: &'a [f32],
    pub bg: &'a [f32],
}

/// Layer-0 speaker and background kernel weights.
pub(crate) struct MultitalkerKernels<'a> {
    pub speaker_up: &'a Linear,
    pub speaker_down: &'a Linear,
    pub background_up: &'a Linear,
    pub background_down: &'a Linear,
}

/// One multitalker streaming step's outputs.
#[derive(Default)]
pub struct MultitalkerStep {
    /// Valid output rows `[lanes, out_rows, hidden]`.
    pub rows: Vec<f32>,
    /// Layer-0 input before the speaker kernels `[lanes, rows, hidden]`.
    pub layer0_in: Vec<f32>,
    /// Layer-0 input after the speaker kernels `[lanes, rows, hidden]`.
    pub layer0_post: Vec<f32>,
}

#[cfg(test)]
#[path = "engine_parakeet_position_tests.rs"]
mod position_tests;
