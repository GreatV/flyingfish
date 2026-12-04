//! F32 audio-tokenizer decoder. Rows are time-major. Codes are `[frames, 16]` in `0..=2047`.
use super::{
    Device,
    blas::{linear_f32_on, linear_f32_tf32_on},
    contracts::{Tensor, TensorMut, spans_disjoint, view},
    cubin,
    flash::{F32Attention, F32Mask},
    ops,
};
use crate::backend::gpu::{
    CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::checkpoint::{HeaderPolicy, SafetensorsHeader};
use anyhow::{Context, Result, ensure};
use cudarc::cublas::CudaBlas;
use safetensors::Dtype;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::{path::Path, sync::Arc};

const MAX_FRAMES: usize = 256;
const CODEC_MAX_FRAMES: usize = 750;
const FRAME_SAMPLES: usize = 1920;
const BOOKS: usize = 16;
const CODE_MAX: i32 = 2047;
const VOCAB: i32 = 2048;
const CODE_DIM: usize = 256;
const QUANT_DIM: usize = 512;
const LATENT: usize = 1024;
const HIDDEN: usize = 512;
const HEADS: i32 = 16;
const HEAD_DIM: i32 = 64;
const MLP: usize = 1024;
const WINDOW: i32 = 72;
const LAYERS: usize = 8;
const Q_WIDTH: usize = (HEADS as usize) * (HEAD_DIM as usize);
const RMS_EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-6;

pub fn check_codes_for(codes: &[i32], capacity: usize) -> Result<usize> {
    ensure!(!codes.is_empty(), "codes length");
    ensure!(codes.len().is_multiple_of(BOOKS), "codes length");
    let frames = codes.len() / BOOKS;
    ensure!((1..=capacity).contains(&frames), "codes length");
    for (index, code) in codes.iter().enumerate() {
        ensure!((0..=CODE_MAX).contains(code), "code {code} at {index}");
    }
    Ok(frames)
}

#[cfg(test)]
pub fn check_codes(codes: &[i32]) -> Result<usize> {
    check_codes_for(codes, MAX_FRAMES)
}

#[cfg(test)]
fn slide_keeps(q: i32, k: i32, window: i32) -> bool {
    k <= q && k > q - window
}

struct Kernels {
    rms: CudaFunction,
    bias: CudaFunction,
    split_sum: CudaFunction,
    causal: CudaFunction,
    trans: CudaFunction,
    rope: CudaFunction,
    rotate: CudaFunction,
    bias_residual: CudaFunction,
    snake: CudaFunction,
    bias_snake: CudaFunction,
    norm: CudaFunction,
    bias_gelu: CudaFunction,
    bias_scale_residual: CudaFunction,
    scale: CudaFunction,
    silu: CudaFunction,
    mono_clamp: CudaFunction,
}

struct Snake {
    frequency: CudaSlice<f32>,
    inv_beta: CudaSlice<f32>,
    channels: u32,
}

struct Causal {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    in_dim: i32,
    out_dim: i32,
    kernel: i32,
    dilation: i32,
    groups: i32,
    /// `weight` is `[kernel, out, in]` and runs as TF32 per-tap GEMMs; else `[kernel, in, out]`.
    taps: bool,
}

struct Trans {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    in_dim: i32,
    out_dim: i32,
    kernel: i32,
    stride: i32,
    trimmed: bool,
    /// `weight` is `[kernel, out, in]` and runs as TF32 per-tap GEMMs; else the published `[in, out, kernel]`.
    taps: bool,
}

struct Layer {
    rms1: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    o: CudaSlice<f32>,
    scale_attn: CudaSlice<f32>,
    rms2: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    down: CudaSlice<f32>,
    scale_mlp: CudaSlice<f32>,
}

struct Unit {
    act1: Snake,
    conv7: Causal,
    act2: Snake,
    conv1: Causal,
}

struct DecBlock {
    act: Snake,
    up: Trans,
    units: [Unit; 3],
    stride: i32,
}

struct ConvNext {
    dw: Causal,
    norm_w: CudaSlice<f32>,
    norm_b: CudaSlice<f32>,
    pw1: CudaSlice<f32>,
    pw1_b: CudaSlice<f32>,
    pw2: CudaSlice<f32>,
    pw2_b: CudaSlice<f32>,
    gamma: CudaSlice<f32>,
}

struct Work {
    codes: CudaSlice<i32>,
    e0: CudaSlice<f32>,
    e1: CudaSlice<f32>,
    s0: CudaSlice<f32>,
    s1: CudaSlice<f32>,
    wide: CudaSlice<f32>,
    h0: CudaSlice<f32>,
    h1: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    upw: CudaSlice<f32>,
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    c: CudaSlice<f32>,
}

struct Op<'a> {
    stream: &'a Arc<CudaStream>,
    blas: &'a CudaBlas,
    kernels: &'a Kernels,
    attention: &'a F32Attention,
    count: &'a mut u64,
}

impl Op<'_> {
    fn tick(&mut self) {
        *self.count += 1;
    }
}

pub struct Tokenizer {
    capacity: usize,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    kernels: Kernels,
    attention: F32Attention,
    books: Vec<CudaSlice<f32>>,
    book_ptrs: CudaSlice<u64>,
    quant_first: Causal,
    quant_rest: Causal,
    pre_conv: Causal,
    input_w: CudaSlice<f32>,
    input_b: CudaSlice<f32>,
    layers: Vec<Layer>,
    final_rms: CudaSlice<f32>,
    output_w: CudaSlice<f32>,
    output_b: CudaSlice<f32>,
    inv: CudaSlice<f32>,
    ups: [Trans; 2],
    nexts: [ConvNext; 2],
    dec0: Causal,
    blocks: [DecBlock; 4],
    tail_act: Snake,
    tail_conv: Causal,
    work: Work,
    weight_bytes: u64,
    launches: u64,
    graphs: RefCell<BTreeMap<i32, (CudaGraph, u64)>>,
    graph_on: Cell<bool>,
    graph_launches: Cell<u64>,
    graph_captures: Cell<u64>,
}

impl Tokenizer {
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    pub fn launches(&self) -> u64 {
        self.launches
    }

    #[cfg(test)]
    fn set_graph(&self, on: bool) {
        self.graph_on.set(on);
    }

    #[cfg(test)]
    fn graph_captures(&self) -> u64 {
        self.graph_captures.get()
    }

    #[cfg(test)]
    fn graph_launches(&self) -> u64 {
        self.graph_launches.get()
    }

    fn replay_forward(&self, frames: i32) -> Result<u64> {
        if !self.graph_on.get() {
            return forward(self, frames);
        }
        if self.graphs.borrow().contains_key(&frames) {
            let graphs = self.graphs.borrow();
            let (graph, launches) = graphs.get(&frames).context("tokenizer graph")?;
            let launches = *launches;
            graph.launch().context("tokenizer graph launch")?;
            drop(graphs);
            self.graph_launches.set(self.graph_launches.get() + 1);
            return Ok(launches);
        }
        let warmed = forward(self, frames)?;
        self.stream
            .synchronize()
            .context("tokenizer graph warmup")?;
        self.stream
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .context("tokenizer graph begin")?;
        let ran = forward(self, frames);
        let captured = crate::backend::cuda::skinny_fault::end_capture(
            self.stream.clone(),
            cudarc::driver::sys::CUgraphInstantiate_flags(0),
        );
        let launches = ran.context("tokenizer graph body")?;
        ensure!(launches == warmed, "tokenizer graph launches");
        let graph = captured?.context("empty tokenizer graph")?;
        graph.upload().context("tokenizer graph upload")?;
        self.stream
            .synchronize()
            .context("tokenizer graph upload")?;
        self.graphs.borrow_mut().insert(frames, (graph, launches));
        self.graph_captures.set(self.graph_captures.get() + 1);
        Ok(launches)
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        Self::load_for_frames(path, device, MAX_FRAMES)
    }

    pub fn load_for_frames(path: &Path, device: &Device, capacity: usize) -> Result<Self> {
        let tf32 = matches!(
            device.info.arch,
            crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 80
        );
        Self::load_with(path, device, capacity, tf32)
    }

    /// `tf32`: the dense convolutions run as TF32 per-tap GEMMs.
    fn load_with(path: &Path, device: &Device, capacity: usize, tf32: bool) -> Result<Self> {
        ensure!((1..=CODEC_MAX_FRAMES).contains(&capacity), "codec capacity");
        // Two streams enable event waits. Capture rejects a wait recorded outside it.
        unsafe {
            device.ctx.disable_event_tracking();
        }
        let bytes = std::fs::read(path).context("tokenizer weights")?;
        let header = SafetensorsHeader::parse_map(&bytes, HeaderPolicy::Checkpoint)
            .context("tokenizer safetensors")?;
        let st = (&header, bytes.as_slice());
        let stream = Arc::clone(&device.stream);
        let mut weight_bytes = 0u64;
        let common = cubin::module(&device.ctx, "q38_common")?;
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        let act = cubin::module(&device.ctx, "act")?;
        let kernel = |name: &str| {
            common
                .load_function(name)
                .with_context(|| format!("kernel {name}"))
        };
        let vision_kernel = |name: &str| {
            vision
                .load_function(name)
                .with_context(|| format!("kernel {name}"))
        };
        let kernels = Kernels {
            rms: vision_kernel("vision_rms_scale_f32")?,
            bias: vision_kernel("vision_bias_f32")?,
            split_sum: cubin::module(&device.ctx, "embed")?
                .load_function("embed_codebooks_split_sum_f32")?,
            causal: kernel("causal_conv_rows_f32")?,
            trans: kernel("conv_transpose_rows_f32")?,
            rope: kernel("rope_cos_sin_f32")?,
            rotate: kernel("rope_rotate_qk_half_f32")?,
            bias_residual: vision_kernel("bias_residual_f32")?,
            snake: kernel("snake_beta_prepared_rows_f32")?,
            bias_snake: kernel("bias_snake_beta_prepared_rows_f32")?,
            norm: kernel("q38_layer_norm_f32")?,
            bias_gelu: vision_kernel("vision_bias_gelu_f32")?,
            bias_scale_residual: kernel("bias_scale_residual_f32")?,
            scale: kernel("channel_scale_residual_f32")?,
            silu: act
                .load_function("silu_mul_split_f32")
                .context("kernel silu_mul_split_f32")?,
            mono_clamp: kernel("causal_conv_mono_clamp_f32")?,
        };
        let geometry = [
            u32::try_from(HEADS)?,
            u32::try_from(capacity)?,
            u32::try_from(capacity)?,
            u32::try_from(HEAD_DIM)?,
            u32::try_from(HEAD_DIM)?,
        ];
        let attention = F32Attention::new(
            Arc::clone(&stream),
            geometry,
            F32Attention::required_bytes(geometry)?,
        )?;
        let mut books = Vec::with_capacity(BOOKS);
        books.push(codebook(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.quantizer.rvq_first.vq.layers.0._codebook",
        )?);
        for layer in 0..BOOKS - 1 {
            books.push(codebook(
                st,
                &stream,
                &mut weight_bytes,
                &format!("decoder.quantizer.rvq_rest.vq.layers.{layer}._codebook"),
            )?);
        }
        let addresses: Vec<_> = books.iter().map(|table| dev(table, &stream)).collect();
        let book_ptrs = stream.clone_htod(&addresses).context("codebook pointers")?;
        let quant_first = causal_conv(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.quantizer.rvq_first.output_proj",
            CausalSpec {
                out_dim: QUANT_DIM,
                in_dim: CODE_DIM,
                kernel: 1,
                dilation: 1,
                groups: 1,
                bias: false,
            },
            tf32,
        )?;
        let quant_rest = causal_conv(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.quantizer.rvq_rest.output_proj",
            CausalSpec {
                out_dim: QUANT_DIM,
                in_dim: CODE_DIM,
                kernel: 1,
                dilation: 1,
                groups: 1,
                bias: false,
            },
            tf32,
        )?;
        let pre_conv = causal_conv(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.pre_conv.conv",
            CausalSpec {
                out_dim: LATENT,
                in_dim: QUANT_DIM,
                kernel: 3,
                dilation: 1,
                groups: 1,
                bias: true,
            },
            tf32,
        )?;
        let input_w = f32_tensor(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.pre_transformer.input_proj.weight",
            &[HIDDEN, LATENT],
        )?;
        let input_b = f32_tensor(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.pre_transformer.input_proj.bias",
            &[HIDDEN],
        )?;
        let mut layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            layers.push(load_layer(st, &stream, &mut weight_bytes, index)?);
        }
        let final_rms = f32_tensor(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.pre_transformer.norm.weight",
            &[HIDDEN],
        )?;
        let output_w = f32_tensor(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.pre_transformer.output_proj.weight",
            &[LATENT, HIDDEN],
        )?;
        let output_b = f32_tensor(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.pre_transformer.output_proj.bias",
            &[LATENT],
        )?;
        let inv_host = rope_inv();
        ensure!(
            inv_host.iter().all(|value| value.is_finite()),
            "non-finite rope table"
        );
        let inv = stream.clone_htod(&inv_host).context("upload rope table")?;
        let mut ups = Vec::with_capacity(2);
        let mut nexts = Vec::with_capacity(2);
        for index in 0..2 {
            ups.push(trans_conv(
                st,
                &stream,
                &mut weight_bytes,
                &format!("decoder.upsample.{index}.0.conv"),
                TransSpec {
                    in_dim: LATENT,
                    out_dim: LATENT,
                    kernel: 2,
                    stride: 2,
                    trimmed: false,
                },
                tf32,
            )?);
            nexts.push(load_next(
                st,
                &stream,
                &mut weight_bytes,
                &format!("decoder.upsample.{index}.1"),
                tf32,
            )?);
        }
        let dec0 = causal_conv(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.decoder.0.conv",
            CausalSpec {
                out_dim: 1536,
                in_dim: LATENT,
                kernel: 7,
                dilation: 1,
                groups: 1,
                bias: true,
            },
            tf32,
        )?;
        let specs = [(1536, 768, 8), (768, 384, 5), (384, 192, 4), (192, 96, 3)];
        let mut blocks = Vec::with_capacity(4);
        for (index, (in_dim, out_dim, rate)) in specs.iter().copied().enumerate() {
            blocks.push(load_block(
                st,
                &stream,
                &mut weight_bytes,
                index + 1,
                (in_dim, out_dim, rate),
                tf32,
            )?);
        }
        let mut tail_act = snake(st, &stream, &mut weight_bytes, "decoder.decoder.5", 96)?;
        let prepare = kernel("prepare_snake_beta_f32")?;
        let prepare_snake = |act: &mut Snake| -> Result<()> {
            unsafe {
                stream
                    .launch_builder(&prepare)
                    .arg(&mut act.frequency)
                    .arg(&mut act.inv_beta)
                    .arg(&act.channels)
                    .launch(ops::flat(act.channels as usize))?;
            }
            Ok(())
        };
        for block in &mut blocks {
            prepare_snake(&mut block.act)?;
            for unit in &mut block.units {
                prepare_snake(&mut unit.act1)?;
                prepare_snake(&mut unit.act2)?;
            }
        }
        prepare_snake(&mut tail_act)?;
        let tail_conv = causal_conv(
            st,
            &stream,
            &mut weight_bytes,
            "decoder.decoder.6.conv",
            CausalSpec {
                out_dim: 1,
                in_dim: 96,
                kernel: 7,
                dilation: 1,
                groups: 1,
                bias: true,
            },
            tf32,
        )?;
        let zeros = |n: usize| stream.alloc_zeros::<f32>(n).context("activation buffer");
        let peak = capacity * FRAME_SAMPLES * 96;
        let work = Work {
            codes: stream
                .alloc_zeros::<i32>(BOOKS * capacity)
                .context("code buffer")?,
            e0: zeros(capacity * CODE_DIM)?,
            e1: zeros(capacity * CODE_DIM)?,
            s0: zeros(capacity * QUANT_DIM)?,
            s1: zeros(capacity * QUANT_DIM)?,
            wide: zeros(capacity * LATENT)?,
            h0: zeros(capacity * HIDDEN)?,
            h1: zeros(capacity * HIDDEN)?,
            norm: zeros(capacity * HIDDEN)?,
            proj: zeros(capacity * HIDDEN)?,
            q: zeros(capacity * Q_WIDTH)?,
            k: zeros(capacity * Q_WIDTH)?,
            v: zeros(capacity * Q_WIDTH)?,
            attn: zeros(capacity * Q_WIDTH)?,
            gate: zeros(capacity * MLP)?,
            upw: zeros(capacity * MLP)?,
            cos: zeros(capacity * HEAD_DIM as usize)?,
            sin: zeros(capacity * HEAD_DIM as usize)?,
            a: zeros(peak)?,
            b: zeros(peak)?,
            c: zeros(peak)?,
        };
        let blas = CudaBlas::new(Arc::clone(&stream)).context("cublas")?;
        stream.synchronize().context("tokenizer load")?;
        let [up0, up1] = ups.try_into().ok().context("upsample count")?;
        let [next0, next1] = nexts.try_into().ok().context("convnext count")?;
        let [b0, b1, b2, b3] = blocks.try_into().ok().context("decoder block count")?;
        Ok(Self {
            capacity,
            stream,
            blas,
            kernels,
            attention,
            books,
            book_ptrs,
            quant_first,
            quant_rest,
            pre_conv,
            input_w,
            input_b,
            layers,
            final_rms,
            output_w,
            output_b,
            inv,
            ups: [up0, up1],
            nexts: [next0, next1],
            dec0,
            blocks: [b0, b1, b2, b3],
            tail_act,
            tail_conv,
            work,
            weight_bytes,
            launches: 0,
            graphs: RefCell::new(BTreeMap::new()),
            graph_on: Cell::new(true),
            graph_launches: Cell::new(0),
            graph_captures: Cell::new(0),
        })
    }

    pub fn decode(&mut self, codes: &[i32]) -> Result<Vec<f32>> {
        let frames_usize = check_codes_for(codes, self.capacity)?;
        let frames = i32::try_from(frames_usize).context("frames")?;
        self.stream
            .memcpy_htod(codes, &mut self.work.codes.slice_mut(..codes.len()))
            .context("upload codes")?;
        let launches = self.replay_forward(frames)?;
        self.launches = launches;
        let samples = usize::try_from(frames).unwrap_or(0) * FRAME_SAMPLES;
        ensure!(samples == frames_usize * FRAME_SAMPLES, "samples");
        self.stream.synchronize().context("decode synchronize")?;
        let mut host = vec![0f32; samples];
        self.stream
            .memcpy_dtoh(&self.work.a.slice(..samples), &mut host)
            .context("download waveform")?;
        self.stream.synchronize().context("download synchronize")?;
        ensure!(
            host.iter().all(|value| value.is_finite()),
            "non-finite waveform"
        );
        ensure!(
            host.iter().all(|value| (-1.0..=1.0).contains(value)),
            "waveform outside [-1, 1]"
        );
        Ok(host)
    }
}

fn rope_inv() -> [f32; 32] {
    let mut inv = [0f32; 32];
    for (index, slot) in inv.iter_mut().enumerate() {
        *slot = 1.0 / 10000f32.powf((2 * index) as f32 / 64.0);
    }
    inv
}

fn read_f32(st: (&SafetensorsHeader, &[u8]), key: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let view =
        st.0.tensor(st.1, key)
            .with_context(|| format!("missing {key}"))?;
    let count = shape.iter().product::<usize>();
    ensure!(view.dtype() == Dtype::F32, "{key} dtype");
    ensure!(view.shape() == shape, "{key} shape");
    let (chunks, rest) = view.data().as_chunks::<4>();
    ensure!(rest.is_empty() && chunks.len() == count, "{key} bytes");
    let mut values = Vec::with_capacity(count);
    for chunk in chunks {
        let value = f32::from_le_bytes(*chunk);
        ensure!(value.is_finite(), "non-finite {key}");
        values.push(value);
    }
    Ok(values)
}

fn f32_tensor(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    key: &str,
    shape: &[usize],
) -> Result<CudaSlice<f32>> {
    let values = read_f32(st, key, shape)?;
    *bytes += (values.len() * 4) as u64;
    stream
        .clone_htod(&values)
        .with_context(|| format!("upload {key}"))
}

fn codebook(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
) -> Result<CudaSlice<f32>> {
    let sum = read_f32(
        st,
        &format!("{prefix}.embedding_sum"),
        &[VOCAB as usize, CODE_DIM],
    )?;
    let usage = read_f32(st, &format!("{prefix}.cluster_usage"), &[VOCAB as usize])?;
    *bytes += ((sum.len() + usage.len()) * 4) as u64;
    let mut table = vec![0f32; sum.len()];
    for (row, used) in usage.iter().enumerate() {
        let denom = used.max(1e-5);
        for dim in 0..CODE_DIM {
            let value = sum[row * CODE_DIM + dim] / denom;
            ensure!(value.is_finite(), "non-finite {prefix}");
            table[row * CODE_DIM + dim] = value;
        }
    }
    stream
        .clone_htod(&table)
        .with_context(|| format!("upload {prefix}"))
}

fn pack_causal(published: &[f32], out: usize, in_pg: usize, kernel: usize) -> Vec<f32> {
    let mut device = vec![0f32; published.len()];
    for o in 0..out {
        for c in 0..in_pg {
            for k in 0..kernel {
                device[(k * in_pg + c) * out + o] = published[(o * in_pg + c) * kernel + k];
            }
        }
    }
    device
}

/// `[kernel, out, input]` from published values; `source(o, c, k)` is the published index of tap `k`.
fn pack_taps(
    published: &[f32],
    (out, input, kernel): (usize, usize, usize),
    source: impl Fn(usize, usize, usize) -> usize,
) -> Vec<f32> {
    let mut device = vec![0f32; published.len()];
    for k in 0..kernel {
        for o in 0..out {
            for c in 0..input {
                device[(k * out + o) * input + c] = published[source(o, c, k)];
            }
        }
    }
    device
}

struct CausalSpec {
    out_dim: usize,
    in_dim: usize,
    kernel: usize,
    dilation: usize,
    groups: usize,
    bias: bool,
}

struct TransSpec {
    in_dim: usize,
    out_dim: usize,
    kernel: usize,
    stride: usize,
    trimmed: bool,
}

fn causal_conv(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
    spec: CausalSpec,
    tf32: bool,
) -> Result<Causal> {
    ensure!(
        spec.groups > 0
            && spec.in_dim.is_multiple_of(spec.groups)
            && spec.out_dim.is_multiple_of(spec.groups),
        "{prefix} groups"
    );
    let in_pg = spec.in_dim / spec.groups;
    let published = read_f32(
        st,
        &format!("{prefix}.weight"),
        &[spec.out_dim, in_pg, spec.kernel],
    )?;
    *bytes += (published.len() * 4) as u64;
    let taps = tf32 && spec.groups == 1 && spec.out_dim.is_multiple_of(4);
    let packed = if taps {
        pack_taps(&published, (spec.out_dim, in_pg, spec.kernel), |o, c, k| {
            (o * in_pg + c) * spec.kernel + k
        })
    } else {
        pack_causal(&published, spec.out_dim, in_pg, spec.kernel)
    };
    let weight = stream
        .clone_htod(&packed)
        .with_context(|| format!("upload {prefix}.weight"))?;
    let bias = if spec.bias {
        f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.bias"),
            &[spec.out_dim],
        )?
    } else {
        stream
            .alloc_zeros::<f32>(spec.out_dim)
            .with_context(|| format!("zero bias {prefix}"))?
    };
    Ok(Causal {
        weight,
        bias,
        in_dim: i32::try_from(spec.in_dim)?,
        out_dim: i32::try_from(spec.out_dim)?,
        kernel: i32::try_from(spec.kernel)?,
        dilation: i32::try_from(spec.dilation)?,
        groups: i32::try_from(spec.groups)?,
        taps,
    })
}

fn trans_conv(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
    spec: TransSpec,
    tf32: bool,
) -> Result<Trans> {
    if spec.trimmed {
        ensure!(spec.kernel == 2 * spec.stride, "{prefix} trim geometry");
    } else {
        ensure!(spec.kernel == spec.stride, "{prefix} transpose geometry");
    }
    let shape = [spec.in_dim, spec.out_dim, spec.kernel];
    let taps = tf32 && spec.out_dim.is_multiple_of(4);
    let weight = if taps {
        let published = read_f32(st, &format!("{prefix}.weight"), &shape)?;
        *bytes += (published.len() * 4) as u64;
        let packed = pack_taps(
            &published,
            (spec.out_dim, spec.in_dim, spec.kernel),
            |o, c, k| (c * spec.out_dim + o) * spec.kernel + k,
        );
        stream
            .clone_htod(&packed)
            .with_context(|| format!("upload {prefix}.weight"))?
    } else {
        f32_tensor(st, stream, bytes, &format!("{prefix}.weight"), &shape)?
    };
    Ok(Trans {
        weight,
        bias: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.bias"),
            &[spec.out_dim],
        )?,
        in_dim: i32::try_from(spec.in_dim)?,
        out_dim: i32::try_from(spec.out_dim)?,
        kernel: i32::try_from(spec.kernel)?,
        stride: i32::try_from(spec.stride)?,
        trimmed: spec.trimmed,
        taps,
    })
}

fn snake(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
    channels: usize,
) -> Result<Snake> {
    Ok(Snake {
        frequency: f32_tensor(st, stream, bytes, &format!("{prefix}.alpha"), &[channels])?,
        inv_beta: f32_tensor(st, stream, bytes, &format!("{prefix}.beta"), &[channels])?,
        channels: u32::try_from(channels)?,
    })
}

fn load_layer(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    index: usize,
) -> Result<Layer> {
    let p = format!("decoder.pre_transformer.layers.{index}");
    let mut w =
        |name: &str, shape: &[usize]| f32_tensor(st, stream, bytes, &format!("{p}.{name}"), shape);
    Ok(Layer {
        rms1: w("input_layernorm.weight", &[HIDDEN])?,
        q: w("self_attn.q_proj.weight", &[Q_WIDTH, HIDDEN])?,
        k: w("self_attn.k_proj.weight", &[Q_WIDTH, HIDDEN])?,
        v: w("self_attn.v_proj.weight", &[Q_WIDTH, HIDDEN])?,
        o: w("self_attn.o_proj.weight", &[HIDDEN, Q_WIDTH])?,
        scale_attn: w("self_attn_layer_scale.scale", &[HIDDEN])?,
        rms2: w("post_attention_layernorm.weight", &[HIDDEN])?,
        gate: w("mlp.gate_proj.weight", &[MLP, HIDDEN])?,
        up: w("mlp.up_proj.weight", &[MLP, HIDDEN])?,
        down: w("mlp.down_proj.weight", &[HIDDEN, MLP])?,
        scale_mlp: w("mlp_layer_scale.scale", &[HIDDEN])?,
    })
}

fn load_next(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
    tf32: bool,
) -> Result<ConvNext> {
    Ok(ConvNext {
        dw: causal_conv(
            st,
            stream,
            bytes,
            &format!("{prefix}.dwconv.conv"),
            CausalSpec {
                out_dim: LATENT,
                in_dim: LATENT,
                kernel: 7,
                dilation: 1,
                groups: LATENT,
                bias: true,
            },
            tf32,
        )?,
        norm_w: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.norm.weight"),
            &[LATENT],
        )?,
        norm_b: f32_tensor(st, stream, bytes, &format!("{prefix}.norm.bias"), &[LATENT])?,
        pw1: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.pwconv1.weight"),
            &[LATENT * 4, LATENT],
        )?,
        pw1_b: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.pwconv1.bias"),
            &[LATENT * 4],
        )?,
        pw2: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.pwconv2.weight"),
            &[LATENT, LATENT * 4],
        )?,
        pw2_b: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.pwconv2.bias"),
            &[LATENT],
        )?,
        gamma: f32_tensor(st, stream, bytes, &format!("{prefix}.gamma"), &[LATENT])?,
    })
}

fn load_unit(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
    channels: usize,
    dilation: usize,
    tf32: bool,
) -> Result<Unit> {
    Ok(Unit {
        act1: snake(st, stream, bytes, &format!("{prefix}.act1"), channels)?,
        conv7: causal_conv(
            st,
            stream,
            bytes,
            &format!("{prefix}.conv1.conv"),
            CausalSpec {
                out_dim: channels,
                in_dim: channels,
                kernel: 7,
                dilation,
                groups: 1,
                bias: true,
            },
            tf32,
        )?,
        act2: snake(st, stream, bytes, &format!("{prefix}.act2"), channels)?,
        conv1: causal_conv(
            st,
            stream,
            bytes,
            &format!("{prefix}.conv2.conv"),
            CausalSpec {
                out_dim: channels,
                in_dim: channels,
                kernel: 1,
                dilation: 1,
                groups: 1,
                bias: true,
            },
            tf32,
        )?,
    })
}

fn load_block(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    index: usize,
    (in_dim, out_dim, rate): (usize, usize, usize),
    tf32: bool,
) -> Result<DecBlock> {
    let prefix = format!("decoder.decoder.{index}.block");
    Ok(DecBlock {
        act: snake(st, stream, bytes, &format!("{prefix}.0"), in_dim)?,
        up: trans_conv(
            st,
            stream,
            bytes,
            &format!("{prefix}.1.conv"),
            TransSpec {
                in_dim,
                out_dim,
                kernel: 2 * rate,
                stride: rate,
                trimmed: true,
            },
            tf32,
        )?,
        units: [
            load_unit(st, stream, bytes, &format!("{prefix}.2"), out_dim, 1, tf32)?,
            load_unit(st, stream, bytes, &format!("{prefix}.3"), out_dim, 3, tf32)?,
            load_unit(st, stream, bytes, &format!("{prefix}.4"), out_dim, 9, tf32)?,
        ],
        stride: i32::try_from(rate)?,
    })
}

fn dev<T>(slice: &CudaSlice<T>, stream: &CudaStream) -> u64
where
    T: cudarc::driver::DeviceRepr,
{
    slice.device_ptr(stream).0
}

fn fits(buf: &CudaSlice<f32>, rows: usize, cols: usize) -> Result<()> {
    let n = rows.checked_mul(cols).context("activation size")?;
    ensure!(n <= buf.len() && rows > 0 && cols > 0, "activation size");
    Ok(())
}

fn gemm(
    op: &mut Op<'_>,
    weight: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<()> {
    fits(weight, out_dim, in_dim)?;
    fits(x, rows, in_dim)?;
    fits(y, rows, out_dim)?;
    let stream = op.stream;
    let blas = op.blas;
    let w = view(
        weight,
        stream,
        0,
        [u32::try_from(out_dim)?, u32::try_from(in_dim)?],
        [in_dim as u64, 1],
    )?;
    let input = view(
        x,
        stream,
        0,
        [u32::try_from(rows)?, u32::try_from(in_dim)?],
        [in_dim as u64, 1],
    )?;
    let mut output = TensorMut(view(
        y,
        stream,
        0,
        [u32::try_from(rows)?, u32::try_from(out_dim)?],
        [out_dim as u64, 1],
    )?);
    linear_f32_on(blas, w, input, &mut output)?;
    op.tick();
    Ok(())
}

fn row_bias(
    op: &mut Op<'_>,
    y: &CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    rows: usize,
    width: usize,
) -> Result<()> {
    fits(y, rows, width)?;
    bias_at(op, &op.kernels.bias, bias, dev(y, op.stream), rows, width)
}

fn bias_at(
    op: &mut Op<'_>,
    kernel: &CudaFunction,
    bias: &CudaSlice<f32>,
    yp: u64,
    rows: usize,
    width: usize,
) -> Result<()> {
    ensure!(bias.len() >= width, "bias width");
    let rows_u = u32::try_from(rows)?;
    let width_u = u32::try_from(width)?;
    let count = rows_u.checked_mul(width_u).context("bias count")? as usize;
    let bp = dev(bias, op.stream);
    unsafe {
        op.stream
            .launch_builder(kernel)
            .arg(&yp)
            .arg(&bp)
            .arg(&yp)
            .arg(&rows_u)
            .arg(&width_u)
            .launch(ops::flat(count))?;
    }
    op.tick();
    Ok(())
}

fn gemm_bias(
    op: &mut Op<'_>,
    weight: &CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: usize,
    dims: (usize, usize),
) -> Result<()> {
    let (out_dim, in_dim) = dims;
    gemm(op, weight, x, y, rows, out_dim, in_dim)?;
    row_bias(op, y, bias, rows, out_dim)
}

fn rms(
    op: &mut Op<'_>,
    x: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: i32,
    width: i32,
) -> Result<()> {
    fits(x, rows as usize, width as usize)?;
    fits(y, rows as usize, width as usize)?;
    ensure!(weight.len() >= width as usize, "rms width");
    let xp = dev(x, op.stream);
    let wp = dev(weight, op.stream);
    let yp = dev(y, op.stream);
    let width_u = u32::try_from(width)?;
    let scale_stride = 1u32;
    let bf16 = 0u64;
    unsafe {
        op.stream
            .launch_builder(&op.kernels.rms)
            .arg(&xp)
            .arg(&wp)
            .arg(&scale_stride)
            .arg(&yp)
            .arg(&bf16)
            .arg(&width_u)
            .arg(&RMS_EPS)
            .launch(ops::grid(rows as usize, 256))?;
    }
    op.tick();
    Ok(())
}

fn causal(op: &mut Op<'_>, conv: &Causal, x: u64, y: u64, rows: i32, residual: u64) -> Result<()> {
    ensure!(rows > 0, "causal rows");
    if conv.taps {
        return causal_taps(op, conv, (x, y, residual), usize::try_from(rows)?);
    }
    let y_blocks = u32::try_from(conv.out_dim)?.div_ceil(256);
    let wp = dev(&conv.weight, op.stream);
    let bp = dev(&conv.bias, op.stream);
    let grid = LaunchConfig {
        grid_dim: (u32::try_from(rows)?, y_blocks, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        op.stream
            .launch_builder(&op.kernels.causal)
            .arg(&x)
            .arg(&wp)
            .arg(&bp)
            .arg(&residual)
            .arg(&y)
            .arg(&rows)
            .arg(&conv.in_dim)
            .arg(&conv.out_dim)
            .arg(&conv.kernel)
            .arg(&conv.dilation)
            .arg(&conv.groups)
            .launch(grid)?;
    }
    op.tick();
    Ok(())
}

/// Rows `[rows, width]` of F32 at `ptr`, `pitch` elements apart.
fn rows_view(ptr: u64, rows: usize, width: usize, pitch: usize) -> Result<Tensor<f32, 2>> {
    let elements = (rows - 1)
        .checked_mul(pitch)
        .and_then(|extent| extent.checked_add(width))
        .context("row view extent")?;
    unsafe {
        Tensor::new(
            ptr,
            [u32::try_from(rows)?, u32::try_from(width)?],
            [u64::try_from(pitch)?, 1],
            u64::try_from(elements * 4)?,
        )
    }
}

fn causal_output_extent(conv: &Causal, rows: usize) -> Result<(u32, u32)> {
    let width = u32::try_from(conv.out_dim)?;
    let count = u32::try_from(rows)?
        .checked_mul(width)
        .context("causal output extent")?;
    ensure!(
        count > 0 && conv.bias.len() >= width as usize,
        "causal bias extent"
    );
    Ok((width, count))
}

/// The shift-zero tap overwrites the destination. Later taps accumulate in descending tap order.
fn accumulate_causal_taps(
    op: &mut Op<'_>,
    conv: &Causal,
    x: u64,
    y: u64,
    rows: usize,
) -> Result<()> {
    let input = usize::try_from(conv.in_dim)?;
    let output = usize::try_from(conv.out_dim)?;
    let kernel = usize::try_from(conv.kernel)?;
    let dilation = usize::try_from(conv.dilation)?;
    for k in (0..kernel).rev() {
        let shift = (kernel - 1 - k) * dilation;
        if shift >= rows {
            break;
        }
        let weight = view(
            &conv.weight,
            op.stream,
            k * output * input,
            [u32::try_from(output)?, u32::try_from(input)?],
            [input as u64, 1],
        )?;
        let source = rows_view(x, rows - shift, input, input)?;
        let target = y + u64::try_from(shift * output * 4)?;
        let mut target = TensorMut(rows_view(target, rows - shift, output, output)?);
        linear_f32_tf32_on(op.blas, weight, source, &mut target, shift > 0)?;
        op.tick();
    }
    Ok(())
}

fn causal_taps(
    op: &mut Op<'_>,
    conv: &Causal,
    (x, y, residual): (u64, u64, u64),
    rows: usize,
) -> Result<()> {
    let (width, count) = causal_output_extent(conv, rows)?;
    if residual != 0 {
        let bytes = u64::from(count) * size_of::<f32>() as u64;
        ensure!(
            spans_disjoint(y, bytes, residual, bytes)?,
            "causal output overlaps residual"
        );
    }
    accumulate_causal_taps(op, conv, x, y, rows)?;
    if residual == 0 {
        return bias_at(op, &op.kernels.bias, &conv.bias, y, rows, width as usize);
    }
    unsafe {
        op.stream
            .launch_builder(&op.kernels.bias_residual)
            .arg(&y)
            .arg(&conv.bias)
            .arg(&residual)
            .arg(&u64::from(count))
            .arg(&width)
            .arg(&1u64)
            .launch(ops::flat(count as usize))?;
    }
    op.tick();
    Ok(())
}

/// Tap `j` writes output rows `t * stride + j` from input row `t` as one TF32 GEMM with row pitch
/// `stride * out`; taps `j >= stride` (trimmed) accumulate onto rows the taps `j - stride` wrote. Then bias.
fn transpose_taps(op: &mut Op<'_>, conv: &Trans, x: u64, y: u64, rows: usize) -> Result<()> {
    let input = usize::try_from(conv.in_dim)?;
    let output = usize::try_from(conv.out_dim)?;
    let kernel = usize::try_from(conv.kernel)?;
    let stride = usize::try_from(conv.stride)?;
    for j in 0..kernel {
        let accumulate = j >= stride;
        let count = if accumulate { rows - 1 } else { rows };
        if count == 0 {
            continue;
        }
        let weight = view(
            &conv.weight,
            op.stream,
            j * output * input,
            [u32::try_from(output)?, u32::try_from(input)?],
            [input as u64, 1],
        )?;
        let source = rows_view(x, count, input, input)?;
        let target = y + u64::try_from(j * output * 4)?;
        let mut target = TensorMut(rows_view(target, count, output, stride * output)?);
        linear_f32_tf32_on(op.blas, weight, source, &mut target, accumulate)?;
        op.tick();
    }
    bias_at(op, &op.kernels.bias, &conv.bias, y, rows * stride, output)
}

fn transpose(op: &mut Op<'_>, conv: &Trans, x: u64, y: u64, rows: i32) -> Result<()> {
    ensure!(rows > 0, "transpose rows");
    if conv.taps {
        return transpose_taps(op, conv, x, y, usize::try_from(rows)?);
    }
    let out_rows = rows.checked_mul(conv.stride).context("transpose rows")?;
    let wp = dev(&conv.weight, op.stream);
    let bp = dev(&conv.bias, op.stream);
    let grid_x = u32::try_from(out_rows)?.clamp(1, 65535);
    let trim = i32::from(conv.trimmed);
    if conv.trimmed {
        ensure!(conv.kernel == 2 * conv.stride, "trim tap");
    } else {
        ensure!(conv.kernel == conv.stride, "transpose tap");
    }
    let pad = 0i32;
    unsafe {
        op.stream
            .launch_builder(&op.kernels.trans)
            .arg(&x)
            .arg(&wp)
            .arg(&bp)
            .arg(&y)
            .arg(&rows)
            .arg(&conv.in_dim)
            .arg(&conv.out_dim)
            .arg(&conv.kernel)
            .arg(&conv.stride)
            .arg(&pad)
            .arg(&trim)
            .launch(ops::grid(grid_x as usize, 256))?;
    }
    op.tick();
    Ok(())
}

fn rope(
    op: &mut Op<'_>,
    inv: &CudaSlice<f32>,
    cos: &CudaSlice<f32>,
    sin: &CudaSlice<f32>,
    rows: i32,
) -> Result<()> {
    fits(cos, rows as usize, HEAD_DIM as usize)?;
    fits(sin, rows as usize, HEAD_DIM as usize)?;
    let ip = dev(inv, op.stream);
    let cp = dev(cos, op.stream);
    let sp = dev(sin, op.stream);
    let n = (rows as usize) * (HEAD_DIM as usize / 2);
    unsafe {
        op.stream
            .launch_builder(&op.kernels.rope)
            .arg(&ip)
            .arg(&cp)
            .arg(&sp)
            .arg(&rows)
            .arg(&HEAD_DIM)
            .launch(ops::flat(n))?;
    }
    op.tick();
    Ok(())
}

fn attend(
    op: &mut Op<'_>,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    rope: (&CudaSlice<f32>, &CudaSlice<f32>),
    y: &CudaSlice<f32>,
    rows: i32,
) -> Result<()> {
    let (cos, sin) = rope;
    fits(q, rows as usize, Q_WIDTH)?;
    fits(k, rows as usize, Q_WIDTH)?;
    fits(v, rows as usize, Q_WIDTH)?;
    fits(y, rows as usize, Q_WIDTH)?;
    fits(cos, rows as usize, HEAD_DIM as usize)?;
    fits(sin, rows as usize, HEAD_DIM as usize)?;
    let qp = dev(q, op.stream);
    let kp = dev(k, op.stream);
    ensure!(qp != kp, "rotary query and key buffers overlap");
    let queries = u32::try_from(rows)?;
    let grid = LaunchConfig {
        grid_dim: ((HEADS as u32).div_ceil(8), queries, 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        op.stream
            .launch_builder(&op.kernels.rotate)
            .arg(&qp)
            .arg(&kp)
            .arg(&dev(cos, op.stream))
            .arg(&dev(sin, op.stream))
            .arg(&rows)
            .arg(&HEADS)
            .arg(&HEAD_DIM)
            .launch(grid)?;
    }
    op.tick();
    let shape = [u32::try_from(HEADS)?, queries, u32::try_from(HEAD_DIM)?];
    let stride = [u64::from(HEAD_DIM as u32), u64::try_from(Q_WIDTH)?, 1];
    let qv = view(q, op.stream, 0, shape, stride)?;
    let kv = view(k, op.stream, 0, shape, stride)?;
    let vv = view(v, op.stream, 0, shape, stride)?;
    let out = view(y, op.stream, 0, shape, stride)?;
    let mask = F32Mask {
        causal: true,
        valid_keys: queries,
        query_base: 0,
        window: u32::try_from(WINDOW)?,
    };
    let launches = op.attention.issued_launches(queries, queries, &mask)?;
    op.attention
        .run_cublas(op.blas, qv, kv, vv, &mut TensorMut(out), mask)?;
    *op.count += launches;
    Ok(())
}

fn snake_act(op: &mut Op<'_>, act: &Snake, x: u64, y: u64, rows: i32) -> Result<()> {
    snake_act_with_bias(op, act, x, y, rows, None)
}

fn snake_act_with_bias(
    op: &mut Op<'_>,
    act: &Snake,
    x: u64,
    y: u64,
    rows: i32,
    bias: Option<&CudaSlice<f32>>,
) -> Result<()> {
    let rows = u32::try_from(rows)?;
    let grid = LaunchConfig {
        grid_dim: (rows.div_ceil(8), act.channels.div_ceil(32), 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    let kernel = if bias.is_some() {
        &op.kernels.bias_snake
    } else {
        &op.kernels.snake
    };
    unsafe {
        let mut launch = op.stream.launch_builder(kernel);
        launch
            .arg(&x)
            .arg(&act.frequency)
            .arg(&act.inv_beta)
            .arg(&y)
            .arg(&rows)
            .arg(&act.channels);
        if let Some(bias) = bias {
            launch.arg(bias);
        }
        launch.launch(grid)?;
    }
    op.tick();
    Ok(())
}

fn layernorm(
    op: &mut Op<'_>,
    x: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: u32,
    width: u32,
) -> Result<()> {
    fits(x, rows as usize, width as usize)?;
    fits(y, rows as usize, width as usize)?;
    let xp = dev(x, op.stream);
    let wp = dev(weight, op.stream);
    let bp = dev(bias, op.stream);
    let yp = dev(y, op.stream);
    let one = 1u32;
    let stride = u64::from(width);
    unsafe {
        op.stream
            .launch_builder(&op.kernels.norm)
            .arg(&xp)
            .arg(&wp)
            .arg(&bp)
            .arg(&yp)
            .arg(&rows)
            .arg(&one)
            .arg(&width)
            .arg(&stride)
            .arg(&stride)
            .arg(&1u64)
            .arg(&stride)
            .arg(&stride)
            .arg(&1u64)
            .arg(&LN_EPS)
            .launch(ops::grid(rows as usize, 256))?;
    }
    op.tick();
    Ok(())
}

fn silu_mul(
    op: &mut Op<'_>,
    gate: &CudaSlice<f32>,
    up: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: usize,
    width: usize,
) -> Result<()> {
    fits(gate, rows, width)?;
    fits(up, rows, width)?;
    fits(y, rows, width)?;
    let count = i32::try_from(rows * width)?;
    let gp = dev(gate, op.stream);
    let up_p = dev(up, op.stream);
    let yp = dev(y, op.stream);
    let mode = 0i32;
    unsafe {
        op.stream
            .launch_builder(&op.kernels.silu)
            .arg(&gp)
            .arg(&up_p)
            .arg(&yp)
            .arg(&count)
            .arg(&mode)
            .launch(ops::grid(
                (count as usize).div_ceil(256).clamp(1, 65535),
                256,
            ))?;
    }
    op.tick();
    Ok(())
}

fn scale_residual(
    op: &mut Op<'_>,
    residual: &CudaSlice<f32>,
    branch: &CudaSlice<f32>,
    scale: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: usize,
    width: usize,
) -> Result<()> {
    fits(residual, rows, width)?;
    fits(branch, rows, width)?;
    fits(y, rows, width)?;
    ensure!(scale.len() >= width, "scale width");
    let rp = dev(residual, op.stream);
    let bp = dev(branch, op.stream);
    let sp = dev(scale, op.stream);
    let yp = dev(y, op.stream);
    let rows_u = u32::try_from(rows)?;
    let width_u = u32::try_from(width)?;
    let count = rows * width;
    unsafe {
        op.stream
            .launch_builder(&op.kernels.scale)
            .arg(&rp)
            .arg(&bp)
            .arg(&sp)
            .arg(&yp)
            .arg(&rows_u)
            .arg(&width_u)
            .launch(ops::grid(count.div_ceil(256).clamp(1, 65535), 256))?;
    }
    op.tick();
    Ok(())
}

fn mono_wave(
    op: &mut Op<'_>,
    conv: &Causal,
    x: &CudaSlice<f32>,
    y: &CudaSlice<f32>,
    rows: i32,
) -> Result<()> {
    let n = usize::try_from(rows)?;
    fits(x, n, 96)?;
    fits(y, n, 1)?;
    ensure!(
        conv.weight.len() == 7 * 96 && conv.bias.len() == 1,
        "mono convolution weights"
    );
    let xp = dev(x, op.stream);
    let yp = dev(y, op.stream);
    let bytes = u64::try_from(rows)? * size_of::<f32>() as u64;
    ensure!(
        super::contracts::spans_disjoint(xp, bytes * 96, yp, bytes)?,
        "mono convolution output overlaps input"
    );
    unsafe {
        op.stream
            .launch_builder(&op.kernels.mono_clamp)
            .arg(&xp)
            .arg(&conv.weight)
            .arg(&conv.bias)
            .arg(&yp)
            .arg(&rows)
            .launch(ops::grid(n.div_ceil(64), 64))?;
    }
    op.tick();
    Ok(())
}

fn forward(tok: &Tokenizer, frames: i32) -> Result<u64> {
    let mut count = 0u64;
    let mut op = Op {
        stream: &tok.stream,
        blas: &tok.blas,
        kernels: &tok.kernels,
        attention: &tok.attention,
        count: &mut count,
    };
    let w = &tok.work;
    let rows = frames as usize;
    let e0 = dev(&w.e0, op.stream);
    let e1 = dev(&w.e1, op.stream);
    let s0 = dev(&w.s0, op.stream);
    let s1 = dev(&w.s1, op.stream);
    let wide = dev(&w.wide, op.stream);
    unsafe {
        op.stream
            .launch_builder(&op.kernels.split_sum)
            .arg(&tok.book_ptrs)
            .arg(&w.codes)
            .arg(&e0)
            .arg(&e1)
            .arg(&(frames as u32))
            .arg(&(tok.books.len() as u32))
            .arg(&(VOCAB as u32))
            .arg(&(CODE_DIM as u32))
            .launch(ops::grid(rows, 256))?;
    }
    op.tick();
    causal(&mut op, &tok.quant_first, e0, s0, frames, 0)?;
    causal(&mut op, &tok.quant_rest, e1, s1, frames, s0)?;
    causal(&mut op, &tok.pre_conv, s1, wide, frames, 0)?;
    rope(&mut op, &tok.inv, &w.cos, &w.sin, frames)?;
    gemm_bias(
        &mut op,
        &tok.input_w,
        &tok.input_b,
        &w.wide,
        &w.h0,
        rows,
        (HIDDEN, LATENT),
    )?;
    for layer in &tok.layers {
        rms(&mut op, &w.h0, &layer.rms1, &w.norm, frames, HIDDEN as i32)?;
        gemm(&mut op, &layer.q, &w.norm, &w.q, rows, Q_WIDTH, HIDDEN)?;
        gemm(&mut op, &layer.k, &w.norm, &w.k, rows, Q_WIDTH, HIDDEN)?;
        gemm(&mut op, &layer.v, &w.norm, &w.v, rows, Q_WIDTH, HIDDEN)?;
        attend(&mut op, &w.q, &w.k, &w.v, (&w.cos, &w.sin), &w.attn, frames)?;
        gemm(&mut op, &layer.o, &w.attn, &w.proj, rows, HIDDEN, Q_WIDTH)?;
        scale_residual(
            &mut op,
            &w.h0,
            &w.proj,
            &layer.scale_attn,
            &w.h1,
            rows,
            HIDDEN,
        )?;
        rms(&mut op, &w.h1, &layer.rms2, &w.norm, frames, HIDDEN as i32)?;
        gemm(&mut op, &layer.gate, &w.norm, &w.gate, rows, MLP, HIDDEN)?;
        gemm(&mut op, &layer.up, &w.norm, &w.upw, rows, MLP, HIDDEN)?;
        silu_mul(&mut op, &w.gate, &w.upw, &w.attn, rows, MLP)?;
        gemm(&mut op, &layer.down, &w.attn, &w.proj, rows, HIDDEN, MLP)?;
        scale_residual(
            &mut op,
            &w.h1,
            &w.proj,
            &layer.scale_mlp,
            &w.h0,
            rows,
            HIDDEN,
        )?;
    }
    rms(
        &mut op,
        &w.h0,
        &tok.final_rms,
        &w.norm,
        frames,
        HIDDEN as i32,
    )?;
    gemm_bias(
        &mut op,
        &tok.output_w,
        &tok.output_b,
        &w.norm,
        &w.wide,
        rows,
        (LATENT, HIDDEN),
    )?;
    let mut cur = frames;
    let wide = dev(&w.wide, &tok.stream);
    let a = dev(&w.a, &tok.stream);
    transpose(&mut op, &tok.ups[0], wide, a, cur)?;
    cur = cur.checked_mul(2).context("upsample rows")?;
    convnext(&mut op, &tok.nexts[0], w, cur)?;
    let c = dev(&w.c, &tok.stream);
    let a = dev(&w.a, &tok.stream);
    transpose(&mut op, &tok.ups[1], c, a, cur)?;
    cur = cur.checked_mul(2).context("upsample rows")?;
    convnext(&mut op, &tok.nexts[1], w, cur)?;
    let c = dev(&w.c, &tok.stream);
    let a = dev(&w.a, &tok.stream);
    causal(&mut op, &tok.dec0, c, a, cur, 0)?;
    for block in &tok.blocks {
        let out_rows = cur.checked_mul(block.stride).context("decoder rows")?;
        let a = dev(&w.a, &tok.stream);
        let b = dev(&w.b, &tok.stream);
        let c = dev(&w.c, &tok.stream);
        snake_act(&mut op, &block.act, a, b, cur)?;
        transpose(&mut op, &block.up, b, c, cur)?;
        unit(&mut op, &block.units[0], &w.c, &w.b, &w.a, out_rows)?;
        unit(&mut op, &block.units[1], &w.a, &w.b, &w.c, out_rows)?;
        unit(&mut op, &block.units[2], &w.c, &w.b, &w.a, out_rows)?;
        cur = out_rows;
    }
    ensure!(
        cur as usize == (frames as usize) * FRAME_SAMPLES,
        "waveform length"
    );
    let a = dev(&w.a, &tok.stream);
    let b = dev(&w.b, &tok.stream);
    snake_act(&mut op, &tok.tail_act, a, b, cur)?;
    mono_wave(&mut op, &tok.tail_conv, &w.b, &w.a, cur)?;
    Ok(count)
}

fn convnext(op: &mut Op<'_>, block: &ConvNext, w: &Work, rows: i32) -> Result<()> {
    let rows_u = usize::try_from(rows)?;
    fits(&w.a, rows_u, LATENT)?;
    fits(&w.b, rows_u, LATENT)?;
    fits(&w.c, rows_u, LATENT * 4)?;
    let a = dev(&w.a, op.stream);
    let b = dev(&w.b, op.stream);
    let c = dev(&w.c, op.stream);
    ensure!(a != c, "ConvNeXt residual and output overlap");
    causal(op, &block.dw, a, c, rows, 0)?;
    layernorm(
        op,
        &w.c,
        &block.norm_w,
        &block.norm_b,
        &w.b,
        rows as u32,
        LATENT as u32,
    )?;
    gemm(op, &block.pw1, &w.b, &w.c, rows_u, LATENT * 4, LATENT)?;
    bias_at(
        op,
        &op.kernels.bias_gelu,
        &block.pw1_b,
        c,
        rows_u,
        LATENT * 4,
    )?;
    gemm(op, &block.pw2, &w.c, &w.b, rows_u, LATENT, LATENT * 4)?;
    ensure!(
        block.pw2_b.len() == LATENT && block.gamma.len() == LATENT,
        "ConvNeXt bias and scale width"
    );
    let grid = LaunchConfig {
        grid_dim: ((LATENT as u32).div_ceil(256), rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        op.stream
            .launch_builder(&op.kernels.bias_scale_residual)
            .arg(&a)
            .arg(&b)
            .arg(&dev(&block.pw2_b, op.stream))
            .arg(&dev(&block.gamma, op.stream))
            .arg(&c)
            .arg(&(rows as u32))
            .arg(&(LATENT as u32))
            .launch(grid)?;
    }
    op.tick();
    Ok(())
}

fn unit(
    op: &mut Op<'_>,
    unit: &Unit,
    input: &CudaSlice<f32>,
    scratch: &CudaSlice<f32>,
    output: &CudaSlice<f32>,
    rows: i32,
) -> Result<()> {
    let (input_ptr, scratch_ptr, output_ptr) = (
        dev(input, op.stream),
        dev(scratch, op.stream),
        dev(output, op.stream),
    );
    let conv = &unit.conv7;
    let act = &unit.act2;
    if conv.taps {
        let n = usize::try_from(rows)?;
        let (width, count) = causal_output_extent(conv, n)?;
        ensure!(
            conv.in_dim == conv.out_dim
                && unit.act1.channels == width
                && unit.act1.frequency.len() == width as usize
                && unit.act1.inv_beta.len() == width as usize
                && act.channels == width
                && act.frequency.len() == width as usize
                && act.inv_beta.len() == width as usize,
            "causal SnakeBeta channel extent"
        );
        fits(input, n, width as usize)?;
        fits(scratch, n, width as usize)?;
        fits(output, n, width as usize)?;
        let bytes = u64::from(count) * size_of::<f32>() as u64;
        ensure!(
            spans_disjoint(input_ptr, bytes, scratch_ptr, bytes)?
                && spans_disjoint(scratch_ptr, bytes, output_ptr, bytes)?
                && spans_disjoint(output_ptr, bytes, input_ptr, bytes)?,
            "causal SnakeBeta buffers overlap"
        );
        snake_act(op, &unit.act1, input_ptr, scratch_ptr, rows)?;
        accumulate_causal_taps(op, conv, scratch_ptr, output_ptr, n)?;
        snake_act_with_bias(op, act, output_ptr, scratch_ptr, rows, Some(&conv.bias))?;
    } else {
        snake_act(op, &unit.act1, input_ptr, scratch_ptr, rows)?;
        causal(op, conv, scratch_ptr, output_ptr, rows, 0)?;
        snake_act(op, act, output_ptr, scratch_ptr, rows)?;
    }
    causal(op, &unit.conv1, scratch_ptr, output_ptr, rows, input_ptr)?;
    Ok(())
}

#[cfg(test)]
mod gate {
    use super::{
        BOOKS, CODE_MAX, FRAME_SAMPLES, MAX_FRAMES, check_codes, check_codes_for, slide_keeps,
    };
    use anyhow::{Context, Result, bail, ensure};
    use safetensors::{Dtype, SafeTensors};
    use serde_json::Value;
    use std::io::{BufWriter, Write};
    use std::path::PathBuf;

    const SHORT_MAX: f64 = f64::from_bits(0x3f5220e000000000);
    const SHORT_RMSE: f64 = f64::from_bits(0x3f2532090a48e54f);
    const SYN_MAX: f64 = f64::from_bits(0x3f88683c00000000);
    const SYN_RMSE: f64 = f64::from_bits(0x3f3cc9433704f29f);
    const REAL_MAX: f64 = f64::from_bits(0x3f447a6000000000);
    const REAL_RMSE: f64 = f64::from_bits(0x3f045a02280fdf2d);
    const EN_MAX: f64 = f64::from_bits(0x3f696c0000000000);
    const EN_RMSE: f64 = f64::from_bits(0x3f23faa28f7ccccc);
    const ZH_MAX: f64 = f64::from_bits(0x3f570e6000000000);
    const ZH_RMSE: f64 = f64::from_bits(0x3f162a4e3d528632);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum GateStatus {
        Pass,
        Defect,
        ProtocolFail,
    }

    impl GateStatus {
        fn label(self) -> &'static str {
            match self {
                Self::Pass => "PASS",
                Self::Defect => "DEFECT",
                Self::ProtocolFail => "PROTOCOL_FAIL",
            }
        }
    }

    fn difference(actual: &[f32], expected: &[f32]) -> Result<(f64, f64)> {
        crate::verify::max_abs_rmse("breeze_tok.difference", actual, expected)
    }

    fn emit(
        name: &str,
        plant: &str,
        detect: &str,
        max_abs: f64,
        rmse: f64,
        tau: (f64, f64),
        status: GateStatus,
    ) {
        let (tau_max, tau_rmse) = tau;
        let bar_max = 10.0 * tau_max;
        let bar_rmse = 10.0 * tau_rmse;
        println!(
            "METRIC tensor={name} plant={plant} bar_source=cells.{name}.tau max_abs={max_abs:?} rmse={rmse:?} tau_max_abs={tau_max:?} tau_rmse={tau_rmse:?} bar_max_abs={bar_max:?} bar_rmse={bar_rmse:?} detect={detect} status={}",
            status.label()
        );
    }

    fn score_nominal(
        name: &str,
        actual: &[f32],
        expected: &[f32],
        tau_max: f64,
        tau_rmse: f64,
    ) -> Result<GateStatus> {
        let (max_abs, rmse) = difference(actual, expected)?;
        let status = if max_abs <= tau_max && rmse <= tau_rmse {
            GateStatus::Pass
        } else {
            GateStatus::Defect
        };
        emit(
            name,
            "nominal",
            "nominal",
            max_abs,
            rmse,
            (tau_max, tau_rmse),
            status,
        );
        Ok(status)
    }

    fn score_control(
        name: &str,
        actual: &[f32],
        nominal: &[f32],
        tau_max: f64,
        tau_rmse: f64,
    ) -> Result<GateStatus> {
        let (max_abs, rmse) = difference(actual, nominal)?;
        let status = if max_abs >= 10.0 * tau_max && rmse >= 10.0 * tau_rmse {
            GateStatus::Pass
        } else {
            GateStatus::ProtocolFail
        };
        emit(
            name,
            "control",
            "both",
            max_abs,
            rmse,
            (tau_max, tau_rmse),
            status,
        );
        Ok(status)
    }

    fn measure_prefix(
        name: &str,
        planted: &[f32],
        reference: &[f32],
        tau_max: f64,
        tau_rmse: f64,
    ) -> Result<()> {
        ensure!(
            planted.len() >= FRAME_SAMPLES && reference.len() >= FRAME_SAMPLES,
            "Runner FAIL causal length"
        );
        let (max_abs, rmse) = difference(&planted[..FRAME_SAMPLES], &reference[..FRAME_SAMPLES])?;
        let bar_max = 10.0 * tau_max;
        let bar_rmse = 10.0 * tau_rmse;
        println!(
            "MEASURE tensor={name} plant=causal_ref bar_source=cells.{name}.tau max_abs={max_abs:?} rmse={rmse:?} tau_max_abs={tau_max:?} tau_rmse={tau_rmse:?} bar_max_abs={bar_max:?} bar_rmse={bar_rmse:?} detect=prefix status=UNSCORED"
        );
        Ok(())
    }

    fn measure_frame0(name: &str, actual: &[f32], reference: &[f32]) -> Result<()> {
        ensure!(
            actual.len() >= FRAME_SAMPLES && reference.len() >= FRAME_SAMPLES,
            "Runner FAIL frame0 length"
        );
        let (max_abs, rmse) = difference(&actual[..FRAME_SAMPLES], &reference[..FRAME_SAMPLES])?;
        println!(
            "MEASURE tensor={name} plant=frame0 bar_source=unscored max_abs={max_abs:?} rmse={rmse:?} status=UNSCORED"
        );
        Ok(())
    }

    fn score_causal(name: &str, planted: &[f32], unplanted: &[f32]) -> Result<GateStatus> {
        ensure!(
            planted.len() >= FRAME_SAMPLES && unplanted.len() >= FRAME_SAMPLES,
            "Runner FAIL causal length"
        );
        let got = &planted[..FRAME_SAMPLES];
        let base = &unplanted[..FRAME_SAMPLES];
        let (max_abs, rmse) = difference(got, base)?;
        let status = if same_bytes(got, base) && max_abs == 0.0 {
            GateStatus::Pass
        } else {
            GateStatus::ProtocolFail
        };
        println!(
            "METRIC tensor={name} plant=causal bar_source=bit_identity max_abs={max_abs:?} rmse={rmse:?} tau_max_abs=0 tau_rmse=0 bar_max_abs=0 bar_rmse=0 detect=prefix status={}",
            status.label()
        );
        Ok(status)
    }

    fn record(status: GateStatus, defect: &mut bool, protocol: &mut bool) {
        match status {
            GateStatus::Pass => {}
            GateStatus::Defect => *defect = true,
            GateStatus::ProtocolFail => *protocol = true,
        }
    }

    fn finish_gate(defect: bool, protocol: bool) -> Result<()> {
        match (defect, protocol) {
            (false, false) => Ok(()),
            (true, false) => bail!("candidate DEFECT"),
            (false, true) => bail!("protocol FAIL"),
            (true, true) => bail!("candidate DEFECT\nprotocol FAIL"),
        }
    }

    fn same_bytes(left: &[f32], right: &[f32]) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .zip(right)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    fn env_file(name: &str) -> Result<PathBuf> {
        let value = std::env::var(name).with_context(|| format!("missing {name}"))?;
        let path = PathBuf::from(value);
        ensure!(path.is_file(), "{name} is not a file");
        Ok(path)
    }

    fn lock_cell(
        floors: &Value,
        name: &str,
        samples: u64,
        frames: u64,
        max_bits: u64,
        rmse_bits: u64,
    ) -> Result<(f64, f64)> {
        ensure!(
            floors["cells"][name]["samples"].as_u64() == Some(samples),
            "{name} samples"
        );
        ensure!(
            floors["cells"][name]["frames"].as_u64() == Some(frames),
            "{name} frames"
        );
        let max_abs = floors["cells"][name]["tau"]["max_abs"]
            .as_f64()
            .with_context(|| format!("missing {name} max_abs"))?;
        let rmse = floors["cells"][name]["tau"]["rmse"]
            .as_f64()
            .with_context(|| format!("missing {name} rmse"))?;
        ensure!(max_abs.to_bits() == max_bits, "{name} max_abs bits");
        ensure!(rmse.to_bits() == rmse_bits, "{name} rmse bits");
        Ok((max_abs, rmse))
    }

    fn host_f32(path: &std::path::Path, key: &str, len: usize) -> Result<Vec<f32>> {
        let bytes = std::fs::read(path).context("reference wav")?;
        let st = SafeTensors::deserialize(&bytes).context("reference wav")?;
        let view = st.tensor(key).with_context(|| format!("missing {key}"))?;
        ensure!(view.dtype() == Dtype::F32, "{key} dtype");
        ensure!(view.shape() == [len], "{key} shape");
        let (chunks, rest) = view.data().as_chunks::<4>();
        ensure!(rest.is_empty() && chunks.len() == len, "{key} bytes");
        let mut values = Vec::with_capacity(len);
        for chunk in chunks {
            let value = f32::from_le_bytes(*chunk);
            ensure!(value.is_finite(), "Runner FAIL non-finite reference {key}");
            values.push(value);
        }
        Ok(values)
    }

    fn host_codes(path: &std::path::Path, frames: usize) -> Result<Vec<i32>> {
        let bytes = std::fs::read(path).context("codes")?;
        let st = SafeTensors::deserialize(&bytes).context("codes")?;
        let view = st.tensor("stored_codes").context("missing stored_codes")?;
        ensure!(view.dtype() == Dtype::I32, "stored_codes dtype");
        ensure!(view.shape() == [frames, BOOKS], "stored_codes shape");
        let (chunks, rest) = view.data().as_chunks::<4>();
        ensure!(
            rest.is_empty() && chunks.len() == frames * BOOKS,
            "stored_codes bytes"
        );
        let codes: Vec<i32> = chunks
            .iter()
            .map(|chunk| i32::from_le_bytes(*chunk))
            .collect();
        check_codes(&codes)?;
        Ok(codes)
    }

    fn synthetic(frames: usize) -> Vec<i32> {
        let mut codes = Vec::with_capacity(frames * BOOKS);
        for frame in 0..frames {
            for book in 0..BOOKS {
                let value = (frame * 17 + book * 13 + 3) % 2047;
                codes.push(i32::try_from(value).expect("synthetic code"));
            }
        }
        codes
    }

    fn plant(codes: &[i32], frame: usize) -> Result<Vec<i32>> {
        let mut out = codes.to_vec();
        let index = frame * BOOKS;
        let next = out[index].checked_add(1).context("plant code")?;
        ensure!(next <= CODE_MAX, "plant code");
        out[index] = next;
        Ok(out)
    }

    struct Decoded {
        samples: Vec<f32>,
        launches: u64,
    }

    fn decoded(tok: &mut super::Tokenizer, codes: &[i32], expect: usize) -> Result<Decoded> {
        let samples = tok.decode(codes)?;
        ensure!(samples.len() == expect, "Runner FAIL waveform length");
        Ok(Decoded {
            samples,
            launches: tok.launches(),
        })
    }

    #[test]
    #[ignore = "requires an admitted CUDA device"]
    fn split_codebooks_preserve_fp32_order_and_bounds() -> Result<()> {
        use super::{CODE_DIM, CODEC_MAX_FRAMES, Device, PushKernelArg, VOCAB, cubin, dev, ops};

        let device = Device::new(0)?;
        let stream = &device.stream;
        let kernel =
            cubin::module(&device.ctx, "embed")?.load_function("embed_codebooks_split_sum_f32")?;
        let value = |book: usize, id: usize, channel: usize| -> f32 {
            if channel == 0 && book != 0 {
                return match book {
                    1 => 1.0e20,
                    2 => -1.0e20,
                    3 => 1.0,
                    _ => 0.0,
                };
            }
            ((book * 71 + id * 17 + channel * 11) % 65521) as f32
        };
        let mut tables = Vec::new();
        for book in 0..BOOKS {
            let entries: Vec<_> = (0..VOCAB as usize * CODE_DIM)
                .map(|i| value(book, i / CODE_DIM, i % CODE_DIM))
                .collect();
            tables.push(stream.clone_htod(&entries)?);
        }
        let addresses: Vec<_> = tables.iter().map(|t| dev(t, stream)).collect();
        let pointers = stream.clone_htod(&addresses)?;
        let mut codes = synthetic(CODEC_MAX_FRAMES);
        codes[0] = 0;
        codes[1] = CODE_MAX;
        let ids = stream.clone_htod(&codes)?;
        let guard = -12345.0f32;
        for rows in [CODEC_MAX_FRAMES, 1, 80] {
            let n = rows * CODE_DIM;
            let mut first = stream.clone_htod(&vec![guard; n + 2])?;
            let mut rest = stream.clone_htod(&vec![guard; n + 2])?;
            unsafe {
                stream
                    .launch_builder(&kernel)
                    .arg(&pointers)
                    .arg(&ids)
                    .arg(&mut first.slice_mut(1..=n))
                    .arg(&mut rest.slice_mut(1..=n))
                    .arg(&(rows as u32))
                    .arg(&(BOOKS as u32))
                    .arg(&(VOCAB as u32))
                    .arg(&(CODE_DIM as u32))
                    .launch(ops::grid(rows, 256))?;
            }
            let first = stream.clone_dtoh(&first)?;
            let rest = stream.clone_dtoh(&rest)?;
            assert_eq!([first[0], first[n + 1], rest[0], rest[n + 1]], [guard; 4]);
            for (row, frame) in codes.as_chunks::<BOOKS>().0.iter().take(rows).enumerate() {
                for channel in 0..CODE_DIM {
                    let i = 1 + row * CODE_DIM + channel;
                    let semantic = value(0, frame[0] as usize, channel);
                    let mut sum = value(1, frame[1] as usize, channel);
                    for (book, &id) in frame.iter().enumerate().skip(2) {
                        sum += value(book, id as usize, channel);
                    }
                    assert_eq!(first[i].to_bits(), semantic.to_bits());
                    assert_eq!(rest[i].to_bits(), sum.to_bits());
                }
            }
            let reassociated = value(1, 0, 0) + (value(2, 0, 0) + value(3, 0, 0));
            assert_ne!(rest[1], reassociated);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an admitted CUDA device and tokenizer weights"]
    fn convnext_rejects_short_expansion_before_launch() -> Result<()> {
        let device = super::super::Device::new(0)?;
        let mut tok = super::Tokenizer::load_for_frames(&env_file("N8_M2_WEIGHTS")?, &device, 1)?;
        let rows = 4;
        tok.work.c = tok
            .stream
            .alloc_zeros::<f32>(rows * super::LATENT * 4 - 1)?;
        let mut count = 0;
        let mut op = super::Op {
            stream: &tok.stream,
            blas: &tok.blas,
            kernels: &tok.kernels,
            attention: &tok.attention,
            count: &mut count,
        };
        let result = super::convnext(&mut op, &tok.nexts[1], &tok.work, rows as i32);
        assert!(result.is_err(), "short expansion was accepted");
        assert_eq!(count, 0);
        Ok(())
    }

    #[test]
    fn codes_reject_out_of_range_and_bad_length() -> Result<()> {
        let mut row = vec![0i32; BOOKS];
        check_codes(&row)?;
        row[0] = CODE_MAX;
        check_codes(&row)?;
        row[3] = CODE_MAX + 1;
        ensure!(check_codes(&row).is_err(), "code 2048");
        row[3] = -1;
        ensure!(check_codes(&row).is_err(), "code -1");
        ensure!(check_codes(&[]).is_err(), "empty codes");
        ensure!(check_codes(&[0i32; BOOKS - 1]).is_err(), "short codes");
        let cap = vec![0i32; MAX_FRAMES * BOOKS];
        ensure!(check_codes(&cap)? == MAX_FRAMES, "max frames");
        let over = vec![0i32; (MAX_FRAMES + 1) * BOOKS];
        ensure!(check_codes(&over).is_err(), "frames above cap");
        ensure!(
            check_codes_for(&over, 750)? == MAX_FRAMES + 1,
            "derived codec capacity"
        );
        let above_generation = vec![0i32; 751 * BOOKS];
        ensure!(
            check_codes_for(&above_generation, 750).is_err(),
            "above generation cap"
        );
        Ok(())
    }

    #[test]
    fn sliding_window_keeps_the_causal_band() {
        let window = 72;
        assert!(slide_keeps(71, 0, window));
        assert!(!slide_keeps(72, 0, window));
        assert!(!slide_keeps(79, 0, window));
        assert!(slide_keeps(79, 8, window));
        assert!(!slide_keeps(79, 7, window));
        assert!(slide_keeps(3, 0, window));
        assert!(!slide_keeps(5, 6, window));
    }

    #[test]
    fn nominal_defect_and_causal_miss_use_separate_statuses() -> Result<()> {
        let got = [1.0f32];
        let zero = [0.0f32];
        let mut defect = false;
        let mut protocol = false;
        record(
            score_nominal("probe", &got, &zero, 0.0, 0.0)?,
            &mut defect,
            &mut protocol,
        );
        match finish_gate(defect, protocol) {
            Ok(()) => bail!("nominal defect"),
            Err(err) => ensure!(err.to_string() == "candidate DEFECT", "candidate DEFECT"),
        }
        defect = false;
        protocol = false;
        record(
            score_control("probe", &got, &zero, 1.0, 1.0)?,
            &mut defect,
            &mut protocol,
        );
        match finish_gate(defect, protocol) {
            Ok(()) => bail!("control miss"),
            Err(err) => ensure!(err.to_string() == "protocol FAIL", "protocol FAIL"),
        }
        let inside = [0.0f32; FRAME_SAMPLES];
        let mut outside = inside;
        outside[0] = f32::from_bits(1);
        defect = false;
        protocol = false;
        record(
            score_causal("probe", &outside, &inside)?,
            &mut defect,
            &mut protocol,
        );
        ensure!(!defect && protocol, "causal miss status");
        match finish_gate(defect, protocol) {
            Ok(()) => bail!("causal miss"),
            Err(err) => ensure!(err.to_string() == "protocol FAIL", "protocol FAIL"),
        }
        defect = false;
        protocol = false;
        record(
            score_causal("probe", &inside, &inside)?,
            &mut defect,
            &mut protocol,
        );
        finish_gate(defect, protocol)?;
        Ok(())
    }

    fn write_u32(out: &mut impl Write, value: u32) -> Result<()> {
        out.write_all(&value.to_le_bytes())?;
        Ok(())
    }

    fn write_u64(out: &mut impl Write, value: u64) -> Result<()> {
        out.write_all(&value.to_le_bytes())?;
        Ok(())
    }

    fn write_tokenizer_record(
        out: &mut impl Write,
        name: &str,
        dtype: Dtype,
        shape: &[usize],
        data: &[u8],
    ) -> Result<()> {
        let dtype_name = format!("{dtype:?}");
        write_u32(
            out,
            u32::try_from(name.len()).context("tensor name length")?,
        )?;
        out.write_all(name.as_bytes())?;
        write_u32(
            out,
            u32::try_from(dtype_name.len()).context("dtype name length")?,
        )?;
        out.write_all(dtype_name.as_bytes())?;
        write_u32(out, u32::try_from(shape.len()).context("shape rank")?)?;
        for dim in shape {
            write_u64(out, u64::try_from(*dim).context("shape dim")?)?;
        }
        write_u64(
            out,
            u64::try_from(data.len()).context("tensor byte length")?,
        )?;
        out.write_all(data)?;
        Ok(())
    }

    #[test]
    #[ignore = "Breeze tokenizer load parity: FF_BREEZE_TOKENIZER FF_BREEZE_INVENTORY"]
    fn breeze_tokenizer_load_matches_published_bytes() -> Result<()> {
        let path = PathBuf::from(
            std::env::var_os("FF_BREEZE_TOKENIZER").context("FF_BREEZE_TOKENIZER missing")?,
        );
        let inventory = PathBuf::from(
            std::env::var_os("FF_BREEZE_INVENTORY").context("FF_BREEZE_INVENTORY missing")?,
        );
        let bytes = std::fs::read(&path).context("tokenizer weights")?;
        let header = crate::checkpoint::SafetensorsHeader::parse_map(
            &bytes,
            crate::checkpoint::HeaderPolicy::Checkpoint,
        )
        .context("tokenizer safetensors")?;
        let published = SafeTensors::deserialize(&bytes).context("tokenizer safetensors")?;
        let mut header_names: Vec<String> = header
            .entries()
            .map(|(name, _, _, _)| name.to_string())
            .collect();
        header_names.sort();
        let mut published_names: Vec<String> =
            published.names().into_iter().map(str::to_string).collect();
        published_names.sort();
        ensure!(header_names == published_names, "tensor name set");
        let mut out = BufWriter::new(std::fs::File::create(&inventory)?);
        out.write_all(b"BRZTOK1\n")?;
        write_u64(
            &mut out,
            u64::try_from(header_names.len()).context("tensor count")?,
        )?;
        let mut total = 0u64;
        for name in &header_names {
            let view = header.tensor(&bytes, name)?;
            let published_view = published
                .tensor(name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(view.dtype() == published_view.dtype(), "{name} dtype");
            ensure!(view.shape() == published_view.shape(), "{name} shape");
            ensure!(view.data() == published_view.data(), "{name} bytes");
            write_tokenizer_record(&mut out, name, view.dtype(), view.shape(), view.data())?;
            total += u64::try_from(view.data().len()).context("tensor byte length")?;
        }
        out.flush()?;
        println!("BREEZE_TOK_OK tensors={} bytes={total}", header_names.len());
        Ok(())
    }

    #[test]
    #[ignore = "requires GPU lease, frozen floors, and external fixtures"]
    fn n8_m2_candidate() -> Result<()> {
        let floors_path = env_file("N8_M2_FLOORS")?;
        let weights = env_file("N8_M2_WEIGHTS")?;
        let wavs = env_file("N8_M2_REF_WAV")?;
        let short_path = env_file("N8_M2_SHORT_CODES")?;
        let real_path = env_file("N8_M2_REAL_CODES")?;
        let clone_a = env_file("N8_M2_CLONE_A")?;
        let clone_b = env_file("N8_M2_CLONE_B")?;
        let clone_report = env_file("N8_M2_CLONE_REPORT")?;
        let floors: Value = serde_json::from_slice(&std::fs::read(&floors_path).context("floors")?)
            .context("floors")?;
        ensure!(floors["schema"].as_str() == Some("n8-m2-wav-v1"), "schema");
        ensure!(
            floors["candidate_run"].as_bool() == Some(false),
            "candidate_run"
        );
        let (short_max, short_rmse) = lock_cell(
            &floors,
            "short",
            7680,
            4,
            SHORT_MAX.to_bits(),
            SHORT_RMSE.to_bits(),
        )?;
        let (syn_max, syn_rmse) = lock_cell(
            &floors,
            "syn",
            153600,
            80,
            SYN_MAX.to_bits(),
            SYN_RMSE.to_bits(),
        )?;
        let (real_max, real_rmse) = lock_cell(
            &floors,
            "real",
            153600,
            80,
            REAL_MAX.to_bits(),
            REAL_RMSE.to_bits(),
        )?;
        let sampled_path = env_file("N8_M2_SAMPLED_FLOORS")?;
        let sampled_wav = env_file("N8_M2_SAMPLED_WAV")?;
        let sampled_en = env_file("N8_M2_SAMPLED_EN")?;
        let sampled_zh = env_file("N8_M2_SAMPLED_ZH")?;
        let sampled: Value =
            serde_json::from_slice(&std::fs::read(&sampled_path).context("sampled floors")?)
                .context("sampled floors")?;
        ensure!(
            sampled["schema"].as_str() == Some("n8-m2-wav-sampled-v1"),
            "sampled schema"
        );
        ensure!(
            sampled["candidate_run"].as_bool() == Some(false),
            "sampled candidate_run"
        );
        let (en_max, en_rmse) = lock_cell(
            &sampled,
            "voice-design-en",
            71_040,
            37,
            EN_MAX.to_bits(),
            EN_RMSE.to_bits(),
        )?;
        let (zh_max, zh_rmse) = lock_cell(
            &sampled,
            "voice-design-zh",
            96_000,
            50,
            ZH_MAX.to_bits(),
            ZH_RMSE.to_bits(),
        )?;
        let report: Value =
            serde_json::from_slice(&std::fs::read(&clone_report).context("clone report")?)
                .context("clone report")?;
        ensure!(
            report["schema"].as_str() == Some("n8-m2-clone-v1"),
            "Runner FAIL clone schema"
        );
        ensure!(
            report["candidate_run"].as_bool() == Some(false),
            "Runner FAIL clone candidate_run"
        );
        ensure!(
            report["encoder_calls"].as_u64() == Some(2),
            "Runner FAIL encoder_calls"
        );
        ensure!(
            report["codes_differ"].as_bool() == Some(true),
            "Runner FAIL codes_differ"
        );
        let clone_frames = usize::try_from(
            report["frames"]
                .as_u64()
                .context("Runner FAIL clone frames")?,
        )?;
        ensure!(
            (1..=MAX_FRAMES).contains(&clone_frames),
            "Runner FAIL clone frames"
        );
        ensure!(
            report["samples"].as_u64() == Some((clone_frames * FRAME_SAMPLES) as u64),
            "Runner FAIL clone samples"
        );
        let short_codes = host_codes(&short_path, 4)?;
        let real_codes = host_codes(&real_path, 80)?;
        let syn_codes = synthetic(80);
        check_codes(&syn_codes)?;
        let clone_left = host_codes(&clone_a, clone_frames)?;
        let clone_right = host_codes(&clone_b, clone_frames)?;
        ensure!(clone_left != clone_right, "Runner FAIL clone codes");
        let short_ref = host_f32(&wavs, "short_nominal", 7680)?;
        let syn_ref = host_f32(&wavs, "syn_nominal", 153600)?;
        let real_ref = host_f32(&wavs, "real_nominal", 153600)?;
        let en_codes = host_codes(&sampled_en, 37)?;
        let zh_codes = host_codes(&sampled_zh, 50)?;
        let en_ref = host_f32(&sampled_wav, "voice-design-en", 71_040)?;
        let zh_ref = host_f32(&sampled_wav, "voice-design-zh", 96_000)?;
        let device = super::super::Device::new(0)?;
        let mut tok = super::Tokenizer::load(&weights, &device)?;
        tok.set_graph(false);
        let clone_samples = clone_frames * FRAME_SAMPLES;
        let eager_short_n = decoded(&mut tok, &short_codes, 7680)?;
        let eager_short_c = decoded(&mut tok, &plant(&short_codes, 0)?, 7680)?;
        let eager_short_k = decoded(&mut tok, &plant(&short_codes, 3)?, 7680)?;
        let eager_syn_n = decoded(&mut tok, &syn_codes, 153600)?;
        let eager_syn_c = decoded(&mut tok, &plant(&syn_codes, 0)?, 153600)?;
        let eager_syn_k = decoded(&mut tok, &plant(&syn_codes, 79)?, 153600)?;
        let eager_real_n = decoded(&mut tok, &real_codes, 153600)?;
        let eager_real_c = decoded(&mut tok, &plant(&real_codes, 0)?, 153600)?;
        let eager_real_k = decoded(&mut tok, &plant(&real_codes, 79)?, 153600)?;
        let eager_left = decoded(&mut tok, &clone_left, clone_samples)?;
        let eager_right = decoded(&mut tok, &clone_right, clone_samples)?;
        let eager_en_n = decoded(&mut tok, &en_codes, 71_040)?;
        let eager_en_c = decoded(&mut tok, &plant(&en_codes, 0)?, 71_040)?;
        let eager_en_k = decoded(&mut tok, &plant(&en_codes, 36)?, 71_040)?;
        let eager_zh_n = decoded(&mut tok, &zh_codes, 96_000)?;
        let eager_zh_c = decoded(&mut tok, &plant(&zh_codes, 0)?, 96_000)?;
        let eager_zh_k = decoded(&mut tok, &plant(&zh_codes, 49)?, 96_000)?;
        tok.set_graph(true);
        let short_n = decoded(&mut tok, &short_codes, 7680)?;
        let short_c = decoded(&mut tok, &plant(&short_codes, 0)?, 7680)?;
        let short_k = decoded(&mut tok, &plant(&short_codes, 3)?, 7680)?;
        let syn_n = decoded(&mut tok, &syn_codes, 153600)?;
        let syn_c = decoded(&mut tok, &plant(&syn_codes, 0)?, 153600)?;
        let syn_k = decoded(&mut tok, &plant(&syn_codes, 79)?, 153600)?;
        let real_n = decoded(&mut tok, &real_codes, 153600)?;
        let real_c = decoded(&mut tok, &plant(&real_codes, 0)?, 153600)?;
        let real_k = decoded(&mut tok, &plant(&real_codes, 79)?, 153600)?;
        let left = decoded(&mut tok, &clone_left, clone_samples)?;
        let right = decoded(&mut tok, &clone_right, clone_samples)?;
        let en_n = decoded(&mut tok, &en_codes, 71_040)?;
        let en_c = decoded(&mut tok, &plant(&en_codes, 0)?, 71_040)?;
        let en_k = decoded(&mut tok, &plant(&en_codes, 36)?, 71_040)?;
        let zh_n = decoded(&mut tok, &zh_codes, 96_000)?;
        let zh_c = decoded(&mut tok, &plant(&zh_codes, 0)?, 96_000)?;
        let zh_k = decoded(&mut tok, &plant(&zh_codes, 49)?, 96_000)?;
        let short_replay = decoded(&mut tok, &short_codes, 7680)?;
        let launches = real_n.launches;
        for count in [
            eager_short_n.launches,
            eager_real_n.launches,
            short_n.launches,
            short_c.launches,
            short_k.launches,
            syn_n.launches,
            syn_c.launches,
            syn_k.launches,
            real_n.launches,
            real_c.launches,
            real_k.launches,
            left.launches,
            right.launches,
            en_n.launches,
            en_c.launches,
            en_k.launches,
            zh_n.launches,
            zh_c.launches,
            zh_k.launches,
            short_replay.launches,
        ] {
            ensure!(count == launches, "Runner FAIL launch count");
        }
        let lengths = [4usize, 80, clone_frames, 37, 50];
        let mut distinct = 0u64;
        for (index, len) in lengths.iter().enumerate() {
            if !lengths[..index].contains(len) {
                distinct += 1;
            }
        }
        let graph_calls = 18u64;
        let captures = tok.graph_captures();
        let graph_launches = tok.graph_launches();
        println!("weight_bytes={}", tok.weight_bytes());
        println!("launches={launches}");
        println!("graphs captures={captures} launches={graph_launches}");
        ensure!(
            captures == distinct && graph_launches == graph_calls - distinct,
            "tokenizer graphs"
        );
        for (name, graph, eager) in [
            ("short", &short_n.samples, &eager_short_n.samples),
            ("short_control", &short_c.samples, &eager_short_c.samples),
            ("short_causal", &short_k.samples, &eager_short_k.samples),
            ("syn", &syn_n.samples, &eager_syn_n.samples),
            ("syn_control", &syn_c.samples, &eager_syn_c.samples),
            ("syn_causal", &syn_k.samples, &eager_syn_k.samples),
            ("real", &real_n.samples, &eager_real_n.samples),
            ("real_control", &real_c.samples, &eager_real_c.samples),
            ("real_causal", &real_k.samples, &eager_real_k.samples),
            ("clone_a", &left.samples, &eager_left.samples),
            ("clone_b", &right.samples, &eager_right.samples),
            ("en", &en_n.samples, &eager_en_n.samples),
            ("en_control", &en_c.samples, &eager_en_c.samples),
            ("en_causal", &en_k.samples, &eager_en_k.samples),
            ("zh", &zh_n.samples, &eager_zh_n.samples),
            ("zh_control", &zh_c.samples, &eager_zh_c.samples),
            ("zh_causal", &zh_k.samples, &eager_zh_k.samples),
            ("short_replay", &short_replay.samples, &short_n.samples),
        ] {
            ensure!(same_bytes(graph, eager), "graph waveform {name}");
            println!("GRAPH waveform={name} max_abs=0");
        }
        println!("host_download_bytes={}", real_n.samples.len() * 4);
        println!("mask=sliding_window_causal window=72");
        let mut defect = false;
        let mut protocol = false;
        record(
            score_nominal("short", &short_n.samples, &short_ref, short_max, short_rmse)?,
            &mut defect,
            &mut protocol,
        );
        record(
            score_control("short", &short_c.samples, &short_ref, short_max, short_rmse)?,
            &mut defect,
            &mut protocol,
        );
        measure_prefix("short", &short_k.samples, &short_ref, short_max, short_rmse)?;
        record(
            score_causal("short", &short_k.samples, &short_n.samples)?,
            &mut defect,
            &mut protocol,
        );
        record(
            score_nominal("syn", &syn_n.samples, &syn_ref, syn_max, syn_rmse)?,
            &mut defect,
            &mut protocol,
        );
        record(
            score_control("syn", &syn_c.samples, &syn_ref, syn_max, syn_rmse)?,
            &mut defect,
            &mut protocol,
        );
        measure_prefix("syn", &syn_k.samples, &syn_ref, syn_max, syn_rmse)?;
        record(
            score_causal("syn", &syn_k.samples, &syn_n.samples)?,
            &mut defect,
            &mut protocol,
        );
        record(
            score_nominal("real", &real_n.samples, &real_ref, real_max, real_rmse)?,
            &mut defect,
            &mut protocol,
        );
        record(
            score_control("real", &real_c.samples, &real_ref, real_max, real_rmse)?,
            &mut defect,
            &mut protocol,
        );
        measure_prefix("real", &real_k.samples, &real_ref, real_max, real_rmse)?;
        record(
            score_causal("real", &real_k.samples, &real_n.samples)?,
            &mut defect,
            &mut protocol,
        );
        record(
            score_nominal("voice-design-en", &en_n.samples, &en_ref, en_max, en_rmse)?,
            &mut defect,
            &mut protocol,
        );
        record(
            score_control("voice-design-en", &en_c.samples, &en_ref, en_max, en_rmse)?,
            &mut defect,
            &mut protocol,
        );
        measure_prefix("voice-design-en", &en_k.samples, &en_ref, en_max, en_rmse)?;
        record(
            score_causal("voice-design-en", &en_k.samples, &en_n.samples)?,
            &mut defect,
            &mut protocol,
        );
        measure_frame0("voice-design-en", &en_n.samples, &en_ref)?;
        record(
            score_nominal("voice-design-zh", &zh_n.samples, &zh_ref, zh_max, zh_rmse)?,
            &mut defect,
            &mut protocol,
        );
        record(
            score_control("voice-design-zh", &zh_c.samples, &zh_ref, zh_max, zh_rmse)?,
            &mut defect,
            &mut protocol,
        );
        measure_prefix("voice-design-zh", &zh_k.samples, &zh_ref, zh_max, zh_rmse)?;
        record(
            score_causal("voice-design-zh", &zh_k.samples, &zh_n.samples)?,
            &mut defect,
            &mut protocol,
        );
        let texts_equal = same_bytes(&short_n.samples, &real_n.samples);
        if texts_equal {
            protocol = true;
        }
        println!("TWO_TEXT equal={texts_equal}");
        let clone_equal = same_bytes(&left.samples, &right.samples);
        if clone_equal || left.samples.len() != right.samples.len() {
            protocol = true;
        }
        println!("CLONE frames={clone_frames} bytes_equal={clone_equal} encoder_calls=2");
        listen("short.wav", &short_n.samples)?;
        listen("real.wav", &real_n.samples)?;
        listen("clone-a.wav", &left.samples)?;
        listen("clone-b.wav", &right.samples)?;
        finish_gate(defect, protocol)
    }

    #[test]
    #[ignore = "requires GPU lease, frozen floors, and external fixtures"]
    fn tf32_taps_match_the_tf32_publisher_arm() -> Result<()> {
        let floors_path = env_file("N8_M2_FLOORS")?;
        let weights = env_file("N8_M2_WEIGHTS")?;
        let publisher = env_file("N8_M2_PUBLISHER_WAV")?;
        let short_path = env_file("N8_M2_SHORT_CODES")?;
        let real_path = env_file("N8_M2_REAL_CODES")?;
        let floors: Value = serde_json::from_slice(&std::fs::read(&floors_path).context("floors")?)
            .context("floors")?;
        ensure!(floors["schema"].as_str() == Some("n8-m2-wav-v1"), "schema");
        let cells = [
            (
                "short",
                host_codes(&short_path, 4)?,
                7680,
                lock_cell(
                    &floors,
                    "short",
                    7680,
                    4,
                    SHORT_MAX.to_bits(),
                    SHORT_RMSE.to_bits(),
                )?,
            ),
            (
                "syn",
                synthetic(80),
                153_600,
                lock_cell(
                    &floors,
                    "syn",
                    153_600,
                    80,
                    SYN_MAX.to_bits(),
                    SYN_RMSE.to_bits(),
                )?,
            ),
            (
                "real",
                host_codes(&real_path, 80)?,
                153_600,
                lock_cell(
                    &floors,
                    "real",
                    153_600,
                    80,
                    REAL_MAX.to_bits(),
                    REAL_RMSE.to_bits(),
                )?,
            ),
        ];
        let device = super::super::Device::new(0)?;
        ensure!(
            matches!(
                device.info.arch,
                crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 80
            ),
            "Runner FAIL TF32 needs sm80 or newer"
        );
        let mut tf32 = super::Tokenizer::load(&weights, &device)?;
        ensure!(
            tf32.pre_conv.taps
                && tf32.ups[0].taps
                && tf32.blocks[3].units[2].conv7.taps
                && !tf32.nexts[0].dw.taps
                && !tf32.tail_conv.taps,
            "Runner FAIL TF32 layer selection"
        );
        let mut plain = super::Tokenizer::load_with(&weights, &device, MAX_FRAMES, false)?;
        ensure!(
            !plain.pre_conv.taps && !plain.ups[0].taps,
            "Runner FAIL F32 layer selection"
        );
        plain.set_graph(false);
        let mut defect = false;
        let mut protocol = false;
        for (name, codes, samples, (tau_max, tau_rmse)) in &cells {
            let expected = host_f32(&publisher, &format!("{name}_nominal"), *samples)?;
            tf32.set_graph(false);
            let eager = decoded(&mut tf32, codes, *samples)?;
            let planted = decoded(&mut tf32, &plant(codes, codes.len() / BOOKS - 1)?, *samples)?;
            tf32.set_graph(true);
            let graph = decoded(&mut tf32, codes, *samples)?;
            let full = decoded(&mut plain, codes, *samples)?;
            record(
                score_nominal(
                    &format!("{name}_tf32"),
                    &eager.samples,
                    &expected,
                    *tau_max,
                    *tau_rmse,
                )?,
                &mut defect,
                &mut protocol,
            );
            let (max_abs, rmse) = difference(&full.samples, &expected)?;
            println!(
                "MEASURE tensor={name}_f32 plant=nominal bar_source=unscored max_abs={max_abs:?} rmse={rmse:?} status=UNSCORED"
            );
            record(
                score_causal(&format!("{name}_tf32"), &planted.samples, &eager.samples)?,
                &mut defect,
                &mut protocol,
            );
            let differs = !same_bytes(&eager.samples, &full.samples);
            println!(
                "METRIC tensor={name}_tf32_path plant=f32_layout bar_source=bit_identity detect=bits differs={differs} status={}",
                if differs { "PASS" } else { "PROTOCOL_FAIL" }
            );
            protocol |= !differs;
            ensure!(
                same_bytes(&graph.samples, &eager.samples),
                "graph waveform {name}"
            );
            ensure!(
                graph.launches == eager.launches,
                "Runner FAIL launch count {name}"
            );
        }
        finish_gate(defect, protocol)
    }

    fn listen(name: &str, samples: &[f32]) -> Result<()> {
        let Ok(dir) = std::env::var("N8_M2_LISTEN_DIR") else {
            return Ok(());
        };
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).context("N8_M2_LISTEN_DIR")?;
        let data_bytes = u32::try_from(samples.len().checked_mul(2).context("listen length")?)
            .context("listen length")?;
        let mut data = Vec::with_capacity(44 + data_bytes as usize);
        let rate = 24_000u32;
        data.extend_from_slice(b"RIFF");
        data.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        data.extend_from_slice(b"WAVEfmt ");
        data.extend_from_slice(&16u32.to_le_bytes());
        data.extend_from_slice(&1u16.to_le_bytes());
        data.extend_from_slice(&1u16.to_le_bytes());
        data.extend_from_slice(&rate.to_le_bytes());
        data.extend_from_slice(&(rate * 2).to_le_bytes());
        data.extend_from_slice(&2u16.to_le_bytes());
        data.extend_from_slice(&16u16.to_le_bytes());
        data.extend_from_slice(b"data");
        data.extend_from_slice(&data_bytes.to_le_bytes());
        for sample in samples {
            let pcm = (f64::from(sample.clamp(-1.0, 1.0)) * 32767.0).round() as i32;
            data.extend_from_slice(&(pcm.clamp(-32767, 32767) as i16).to_le_bytes());
        }
        std::fs::write(dir.join(name), data).with_context(|| format!("listen {name}"))?;
        println!("LISTEN file={name} samples={}", samples.len());
        Ok(())
    }
}
