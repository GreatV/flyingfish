//! F32 audio-tokenizer decoder. Rows are time-major. Codes are `[frames, 16]` in `0..=2047`.

mod layers;
mod load;

use crate::backend::gpu::Device;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::flash::F32Attention;
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::{CudaFunction, CudaGraph, CudaSlice, CudaStream, PushKernelArg};
use crate::format::checkpoint::HeaderPolicy;
use crate::format::checkpoint::SafetensorsHeader;
use anyhow::{Context, Result, ensure};
use cudarc::cublas::CudaBlas;
#[cfg(test)]
use layers::convnext;
use layers::{dev, forward};
use load::{
    CausalSpec, TransSpec, causal_conv, codebook, f32_tensor, load_block, load_layer, load_next,
    rope_inv, snake, trans_conv,
};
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
        let captured = crate::backend::gpu::ops::linear::skinny_fault::end_capture(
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

#[cfg(test)]
mod tests;
