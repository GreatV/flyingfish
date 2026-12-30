//! MAGI-2 audio decoder: the 44.1 kHz EAR-VAE decoder (model definition) on CUDA in F32 over
//! time-major rows `[T, C]`, preceded by latent denormalisation (`z * std + mean`) and its
//! 2-layer rotary self-attention transformer (F32 linears/norms/RoPE, FP16 FlashAttention).
//! Oobleck im2col convolutions use TF32 products from sm80 (`cudnn.allow_tf32`), F32 below;
//! transformer linears and transposed convolutions are F32. Weight-normed conv weights are folded
//! `g * v / ||v||` per dim-0 row once at load.
use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::flash::{Flash, Score};
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::backend::setup::DeviceArchitecture;
use crate::format::checkpoint::MappedCheckpoint;
use anyhow::{Context, Result, ensure};
use half::f16;
use safetensors::{Dtype, SafeTensors};
use std::{collections::BTreeSet, path::Path, rc::Rc, sync::Arc};

/// Audio output sample rate in Hz.
pub const SAMPLE_RATE: f64 = 44_100.0;
/// Latent channels and output stereo channels of the 44.1 kHz EAR-VAE.
const LATENT_DIM: usize = 64;
const OUT_CHANNELS: usize = 2;
/// Base channel width, per-block multipliers and upsampling strides (product 1024).
const CHANNELS: usize = 128;
const C_MULTS: [usize; 5] = [1, 2, 4, 8, 16];
const STRIDES: [usize; 5] = [2, 4, 4, 4, 8];
/// Residual-unit dilations and kernel of the input, residual and output convolutions.
const DILATIONS: [usize; 3] = [1, 3, 9];
const KERNEL: usize = 7;
/// Latent transformer geometry (`ContinuousTransformer(64, depth=2, dim_heads=32)`).
const TF_DEPTH: usize = 2;
const TF_HEADS: usize = 2;
const TF_HEAD_DIM: usize = 32;
const TF_FLASH_DIM: usize = 64;
const TF_FF_INNER: usize = LATENT_DIM * 4;
const LN_EPS: f32 = 1e-5;
const DECODER_PREFIX: &str = "decoder.layers";
const TF_PREFIX: &str = "transformers";

fn ptr<T>(slice: &CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    slice.device_ptr(s).0
}

struct Conv {
    weight: CudaSlice<f32>,
    bias: Option<CudaSlice<f32>>,
    out: usize,
    input: usize,
    kernel: usize,
    dilation: usize,
}

struct Snake {
    alpha: CudaSlice<f32>,
    beta: CudaSlice<f32>,
}

/// Transposed conv, folded weight in the published `[input, out * kernel]` layout.
struct Up {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    input: usize,
    out: usize,
    kernel: usize,
    stride: usize,
}

struct Unit {
    first: Snake,
    dilated: Conv,
    second: Snake,
    mix: Conv,
}

struct Block {
    snake: Snake,
    up: Up,
    units: Vec<Unit>,
}

struct TransformerLayer {
    pre_norm_gamma: CudaSlice<f32>,
    pre_norm_beta: CudaSlice<f32>,
    to_qkv: CudaSlice<f32>,
    to_out: CudaSlice<f32>,
    ff_norm_gamma: CudaSlice<f32>,
    ff_norm_beta: CudaSlice<f32>,
    ff_proj_w: CudaSlice<f32>,
    ff_proj_b: CudaSlice<f32>,
    ff_out_w: CudaSlice<f32>,
    ff_out_b: CudaSlice<f32>,
}

struct Kernels {
    fold: CudaFunction,
    pad: CudaFunction,
    im2col: CudaFunction,
    conv_transpose: CudaFunction,
    snake: CudaFunction,
    bias_residual: CudaFunction,
    layer_norm: CudaFunction,
}

/// Device buffers of one Oobleck decode: `x`, `y`, `z` hold `[rows, channels]` activations;
/// `padded` and `columns` hold im2col staging.
struct Work {
    x: CudaSlice<f32>,
    y: CudaSlice<f32>,
    z: CudaSlice<f32>,
    padded: CudaSlice<f32>,
    columns: CudaSlice<f32>,
}

pub struct AudioDecoder {
    device: Device,
    blas: Blas,
    kernels: Kernels,
    mean: [f32; LATENT_DIM],
    std: [f32; LATENT_DIM],
    inv_freq: Vec<f32>,
    tf_layers: Vec<TransformerLayer>,
    zero_bias: CudaSlice<f32>,
    input: Conv,
    blocks: Vec<Block>,
    snake: Snake,
    output: Conv,
    /// Convolution GEMMs take TF32 products (sm80 and newer).
    tf32: bool,
}

struct Loader<'a> {
    s: &'a Arc<CudaStream>,
    checkpoint: MappedCheckpoint,
    fold: &'a CudaFunction,
    read: BTreeSet<String>,
}

impl Loader<'_> {
    fn f32_host(&mut self, name: &str, elements: usize) -> Result<Vec<f32>> {
        let tensor = self.checkpoint.tensor(name)?;
        let bytes = tensor.data();
        ensure!(
            tensor.dtype() == Dtype::F32 && bytes.len() == 4 * elements,
            "{name} is {:?} with {} bytes, expected {elements} F32 values",
            tensor.dtype(),
            bytes.len()
        );
        self.read.insert(name.to_owned());
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    fn f32(&mut self, name: &str, elements: usize) -> Result<CudaSlice<f32>> {
        let values = self.f32_host(name, elements)?;
        Ok(self.s.clone_htod(&values)?)
    }

    /// `base.weight_v` `[rows, rest]` folded with `base.weight_g` `[rows]`.
    fn normed(&mut self, base: &str, rows: usize, rest: usize) -> Result<CudaSlice<f32>> {
        let g = self.f32(&format!("{base}.weight_g"), rows)?;
        let v = self.f32(&format!("{base}.weight_v"), rows * rest)?;
        let out = self.s.alloc_zeros::<f32>(rows * rest)?;
        unsafe {
            self.s
                .launch_builder(self.fold)
                .arg(&ptr(&g, self.s))
                .arg(&ptr(&v, self.s))
                .arg(&ptr(&out, self.s))
                .arg(&(rows as i64))
                .arg(&(rest as i64))
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(out)
    }

    fn conv(
        &mut self,
        base: &str,
        (out, input, kernel, dilation): (usize, usize, usize, usize),
        bias: bool,
    ) -> Result<Conv> {
        Ok(Conv {
            weight: self.normed(base, out, input * kernel)?,
            bias: if bias {
                Some(self.f32(&format!("{base}.bias"), out)?)
            } else {
                None
            },
            out,
            input,
            kernel,
            dilation,
        })
    }

    fn snake(&mut self, base: &str, channels: usize) -> Result<Snake> {
        Ok(Snake {
            alpha: self.f32(&format!("{base}.alpha"), channels)?,
            beta: self.f32(&format!("{base}.beta"), channels)?,
        })
    }
}

fn read_stat(tensors: &SafeTensors<'_>, name: &str) -> Result<[f32; LATENT_DIM]> {
    let tensor = tensors
        .tensor(name)
        .with_context(|| format!("audio latent stats missing {name}"))?;
    let bytes = tensor.data();
    let values: Vec<f32> = match tensor.dtype() {
        Dtype::F32 => {
            ensure!(
                bytes.len() == 4 * LATENT_DIM,
                "audio stats {name} has {} bytes, expected {LATENT_DIM} F32 values",
                bytes.len()
            );
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        }
        Dtype::BF16 => {
            ensure!(
                bytes.len() == 2 * LATENT_DIM,
                "audio stats {name} has {} bytes, expected {LATENT_DIM} BF16 values",
                bytes.len()
            );
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::bf16::from_bits(u16::from_le_bytes(*b)).to_f32())
                .collect()
        }
        Dtype::F16 => {
            ensure!(
                bytes.len() == 2 * LATENT_DIM,
                "audio stats {name} has {} bytes, expected {LATENT_DIM} F16 values",
                bytes.len()
            );
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_bits(u16::from_le_bytes(*b)).to_f32())
                .collect()
        }
        other => anyhow::bail!("audio stats {name} has unsupported dtype {other:?}"),
    };
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "audio stats {name} contains non-finite values"
    );
    values
        .try_into()
        .map_err(|_| anyhow::anyhow!("audio stats {name} length mismatch"))
}

impl AudioDecoder {
    /// Loads the 44.1 kHz EAR-VAE decoder from `model_dir/pretrained_weight/ear_vae_44k.pyt` and
    /// latent statistics from `stats_path` onto device `ordinal`.
    pub fn open(
        model_dir: &Path,
        stats_path: &Path,
        ordinal: usize,
        runtime: &Path,
    ) -> Result<Self> {
        let stats_bytes =
            std::fs::read(stats_path).with_context(|| format!("read {}", stats_path.display()))?;
        let stats = SafeTensors::deserialize(&stats_bytes)?;
        let mean = read_stat(&stats, "mean")?;
        let std = read_stat(&stats, "std")?;

        let device = Device::new(ordinal)?;
        let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                false,
                "MAGI-2 audio decoder".into(),
            )),
        )?;
        let q38 = cubin::module(&device.ctx, "q38_common")?;
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        let kernels = Kernels {
            fold: q38.load_function("weight_norm_fold_f32")?,
            pad: q38.load_function("pad_rows_n_f32")?,
            im2col: q38.load_function("conv_im2col_f32")?,
            conv_transpose: q38.load_function("conv_transpose_rows_f32")?,
            snake: q38.load_function("snake_beta_rows_f32")?,
            bias_residual: vision.load_function("bias_residual_f32")?,
            layer_norm: q38.load_function("q38_layer_norm_f32")?,
        };
        let s = &device.stream;
        let mut loader = Loader {
            s,
            checkpoint: MappedCheckpoint::open_component(
                &model_dir.join("pretrained_weight"),
                "ear_vae_44k.pyt",
            )?,
            fold: &kernels.fold,
            read: BTreeSet::new(),
        };

        let inv_freq = loader.f32_host(
            &format!("{TF_PREFIX}.rotary_pos_emb.inv_freq"),
            TF_HEAD_DIM / 2,
        )?;
        let mut tf_layers = Vec::with_capacity(TF_DEPTH);
        for i in 0..TF_DEPTH {
            let p = format!("{TF_PREFIX}.layers.{i}");
            tf_layers.push(TransformerLayer {
                pre_norm_gamma: loader.f32(&format!("{p}.pre_norm.gamma"), LATENT_DIM)?,
                pre_norm_beta: loader.f32(&format!("{p}.pre_norm.beta"), LATENT_DIM)?,
                to_qkv: loader.f32(
                    &format!("{p}.self_attn.to_qkv.weight"),
                    3 * LATENT_DIM * LATENT_DIM,
                )?,
                to_out: loader.f32(
                    &format!("{p}.self_attn.to_out.weight"),
                    LATENT_DIM * LATENT_DIM,
                )?,
                ff_norm_gamma: loader.f32(&format!("{p}.ff_norm.gamma"), LATENT_DIM)?,
                ff_norm_beta: loader.f32(&format!("{p}.ff_norm.beta"), LATENT_DIM)?,
                ff_proj_w: loader.f32(
                    &format!("{p}.ff.ff.0.proj.weight"),
                    2 * TF_FF_INNER * LATENT_DIM,
                )?,
                ff_proj_b: loader.f32(&format!("{p}.ff.ff.0.proj.bias"), 2 * TF_FF_INNER)?,
                ff_out_w: loader.f32(&format!("{p}.ff.ff.2.weight"), LATENT_DIM * TF_FF_INNER)?,
                ff_out_b: loader.f32(&format!("{p}.ff.ff.2.bias"), LATENT_DIM)?,
            });
        }

        let mut levels = Vec::with_capacity(C_MULTS.len() + 1);
        levels.push(CHANNELS);
        levels.extend(C_MULTS.iter().map(|&m| m * CHANNELS));
        let top = *levels.last().context("decoder levels")?;
        let input = loader.conv(
            &format!("{DECODER_PREFIX}.0"),
            (top, LATENT_DIM, KERNEL, 1),
            true,
        )?;
        let mut blocks = Vec::with_capacity(STRIDES.len());
        for (index, level) in (1..levels.len()).rev().enumerate() {
            let (cin, cout, stride) = (levels[level], levels[level - 1], STRIDES[level - 1]);
            let base = format!("{DECODER_PREFIX}.{}", index + 1);
            let up = Up {
                weight: loader.normed(&format!("{base}.layers.1"), cin, cout * 2 * stride)?,
                bias: loader.f32(&format!("{base}.layers.1.bias"), cout)?,
                input: cin,
                out: cout,
                kernel: 2 * stride,
                stride,
            };
            let mut units = Vec::with_capacity(DILATIONS.len());
            for (u, &dilation) in DILATIONS.iter().enumerate() {
                let unit = format!("{base}.layers.{}.layers", u + 2);
                units.push(Unit {
                    first: loader.snake(&format!("{unit}.0"), cout)?,
                    dilated: loader.conv(
                        &format!("{unit}.1"),
                        (cout, cout, KERNEL, dilation),
                        true,
                    )?,
                    second: loader.snake(&format!("{unit}.2"), cout)?,
                    mix: loader.conv(&format!("{unit}.3"), (cout, cout, 1, 1), true)?,
                });
            }
            blocks.push(Block {
                snake: loader.snake(&format!("{base}.layers.0"), cin)?,
                up,
                units,
            });
        }
        let last = blocks.len() + 1;
        let snake = loader.snake(&format!("{DECODER_PREFIX}.{last}"), levels[0])?;
        let output = loader.conv(
            &format!("{DECODER_PREFIX}.{}", last + 1),
            (OUT_CHANNELS, levels[0], KERNEL, 1),
            false,
        )?;
        let unread: Vec<String> = loader
            .checkpoint
            .tensor_names()
            .filter(|n| n.starts_with("decoder.") || n.starts_with("transformers."))
            .filter(|n| !loader.read.contains(*n))
            .cloned()
            .collect();
        ensure!(
            unread.is_empty(),
            "EAR-VAE checkpoint holds unread decoder/transformer tensors: {unread:?}"
        );
        drop(loader);
        let zero_bias = s.alloc_zeros::<f32>(LATENT_DIM)?;
        let tf32 = matches!(device.info.arch, DeviceArchitecture::Cuda(sm) if sm >= 80);
        Ok(Self {
            device,
            blas,
            kernels,
            mean,
            std,
            inv_freq,
            tf_layers,
            zero_bias,
            input,
            blocks,
            snake,
            output,
            tf32,
        })
    }

    /// Decodes normalised audio `latent` `[A, 64]` (time-major F32) to `[A * 1024, 2]`
    /// time-major stereo F32 waveform at 44.1 kHz.
    pub fn decode(&self, latent: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            !latent.is_empty() && latent.len().is_multiple_of(LATENT_DIM),
            "audio latent holds {} values, not rows of {LATENT_DIM}",
            latent.len()
        );
        let frames = latent.len() / LATENT_DIM;
        let mut denorm = vec![0f32; latent.len()];
        for (dst, src) in denorm
            .as_chunks_mut::<LATENT_DIM>()
            .0
            .iter_mut()
            .zip(latent.as_chunks::<LATENT_DIM>().0)
        {
            for c in 0..LATENT_DIM {
                dst[c] = src[c] * self.std[c] + self.mean[c];
            }
        }
        let s = self.device.stream.clone();
        let transformed = self.run_transformer(&s, &denorm, frames)?;

        let (mut rows, mut extent, mut columns, mut padded) = (frames, 0usize, 0usize, 0usize);
        let mut account = |rows: usize, conv: &Conv| {
            extent = extent.max(rows * conv.out.max(conv.input));
            columns = columns.max(rows * conv.input * conv.kernel);
            padded = padded.max((rows + conv.dilation * (conv.kernel - 1)) * conv.input);
        };
        account(rows, &self.input);
        for block in &self.blocks {
            rows *= block.up.stride;
            for unit in &block.units {
                account(rows, &unit.dilated);
            }
        }
        account(rows, &self.output);
        let mut rows_major = transformed;
        rows_major.resize(extent.max(rows_major.len()), 0.0);
        let mut w = Work {
            x: s.clone_htod(&rows_major)?,
            y: s.alloc_zeros(extent)?,
            z: s.alloc_zeros(extent)?,
            padded: s.alloc_zeros(padded.max(1))?,
            columns: s.alloc_zeros(columns.max(1))?,
        };
        let mut rows = frames;
        self.conv(&s, &self.input, (&w.x, rows), (&w.y, None), &w)?;
        std::mem::swap(&mut w.x, &mut w.y);
        for block in &self.blocks {
            self.snake(&s, &block.snake, (&w.x, &w.y), rows * block.up.input)?;
            unsafe {
                s.launch_builder(&self.kernels.conv_transpose)
                    .arg(&ptr(&w.y, &s))
                    .arg(&ptr(&block.up.weight, &s))
                    .arg(&ptr(&block.up.bias, &s))
                    .arg(&ptr(&w.x, &s))
                    .arg(&i32::try_from(rows)?)
                    .arg(&i32::try_from(block.up.input)?)
                    .arg(&i32::try_from(block.up.out)?)
                    .arg(&i32::try_from(block.up.kernel)?)
                    .arg(&i32::try_from(block.up.stride)?)
                    .arg(&i32::try_from((block.up.kernel - block.up.stride) / 2)?)
                    .arg(&0i32)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows * block.up.stride)?, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            rows *= block.up.stride;
            let count = rows * block.up.out;
            for unit in &block.units {
                self.snake(&s, &unit.first, (&w.x, &w.y), count)?;
                self.conv(&s, &unit.dilated, (&w.y, rows), (&w.z, None), &w)?;
                self.snake(&s, &unit.second, (&w.z, &w.y), count)?;
                self.conv(&s, &unit.mix, (&w.y, rows), (&w.z, Some(&w.x)), &w)?;
                std::mem::swap(&mut w.x, &mut w.z);
            }
        }
        self.snake(&s, &self.snake, (&w.x, &w.y), rows * self.output.input)?;
        self.conv(&s, &self.output, (&w.y, rows), (&w.z, None), &w)?;
        let samples = rows * self.output.out;
        Ok(s.clone_dtoh(&w.z.slice(..samples))?)
    }

    /// Runs the 2-layer rotary self-attention transformer on `[frames, 64]` F32 rows with FP16
    /// FlashAttention (head dim 32 zero-padded to 64 at explicit scale `1 / sqrt(32)`).
    fn run_transformer(
        &self,
        s: &Arc<CudaStream>,
        input: &[f32],
        frames: usize,
    ) -> Result<Vec<f32>> {
        let mut x = s.clone_htod(input)?;
        let normed = s.alloc_zeros::<f32>(frames * LATENT_DIM)?;
        let qkv = s.alloc_zeros::<f32>(frames * 3 * LATENT_DIM)?;
        let mut attn_out = s.alloc_zeros::<f32>(frames * LATENT_DIM)?;
        let ff_h = s.alloc_zeros::<f32>(frames * 2 * TF_FF_INNER)?;
        let mut ff_out = s.alloc_zeros::<f32>(frames * LATENT_DIM)?;
        let mut o_f16 = s.alloc_zeros::<f16>(frames * TF_HEADS * TF_FLASH_DIM)?;
        let mut flash = Flash::new_f16(
            s.clone(),
            frames,
            TF_HEADS,
            TF_HEADS,
            TF_FLASH_DIM,
            Score {
                scale: 1.0 / (TF_HEAD_DIM as f32).sqrt(),
                window_left: None,
                window_right: None,
            },
        )?;
        let (rows_u, dim_u, qkv_u, ff2_u, ff_u) = (
            u32::try_from(frames)?,
            u32::try_from(LATENT_DIM)?,
            u32::try_from(3 * LATENT_DIM)?,
            u32::try_from(2 * TF_FF_INNER)?,
            u32::try_from(TF_FF_INNER)?,
        );
        let half_rot = TF_HEAD_DIM / 2;
        let mut cos = vec![0f32; frames * half_rot];
        let mut sin = vec![0f32; frames * half_rot];
        for t in 0..frames {
            for d in 0..half_rot {
                let angle = t as f32 * self.inv_freq[d];
                cos[t * half_rot + d] = angle.cos();
                sin[t * half_rot + d] = angle.sin();
            }
        }
        let mut q_host = vec![f16::ZERO; frames * TF_HEADS * TF_FLASH_DIM];
        let mut k_host = vec![f16::ZERO; TF_HEADS * frames * TF_FLASH_DIM];
        let mut v_host = vec![f16::ZERO; TF_HEADS * frames * TF_FLASH_DIM];
        let mut attn_host = vec![0f32; frames * LATENT_DIM];
        let mut glu_host = vec![0f32; frames * TF_FF_INNER];

        for layer in &self.tf_layers {
            self.layer_norm(
                s,
                &x,
                &layer.pre_norm_gamma,
                &layer.pre_norm_beta,
                &normed,
                frames,
            )?;
            let mut qkv_mut = TensorMut(view(
                &qkv,
                s,
                0,
                [rows_u, qkv_u],
                [(3 * LATENT_DIM) as u64, 1],
            )?);
            self.blas.linear_f32(
                view(&layer.to_qkv, s, 0, [qkv_u, dim_u], [LATENT_DIM as u64, 1])?,
                view(&normed, s, 0, [rows_u, dim_u], [LATENT_DIM as u64, 1])?,
                &mut qkv_mut,
            )?;
            let qkv_host: Vec<f32> = s.clone_dtoh(&qkv)?;
            for t in 0..frames {
                let row = &qkv_host[t * 3 * LATENT_DIM..(t + 1) * 3 * LATENT_DIM];
                let c_row = &cos[t * half_rot..(t + 1) * half_rot];
                let s_row = &sin[t * half_rot..(t + 1) * half_rot];
                for h in 0..TF_HEADS {
                    let q_src = &row[h * TF_HEAD_DIM..(h + 1) * TF_HEAD_DIM];
                    let k_src =
                        &row[LATENT_DIM + h * TF_HEAD_DIM..LATENT_DIM + (h + 1) * TF_HEAD_DIM];
                    let v_src = &row
                        [2 * LATENT_DIM + h * TF_HEAD_DIM..2 * LATENT_DIM + (h + 1) * TF_HEAD_DIM];
                    let q_dst = &mut q_host[(t * TF_HEADS + h) * TF_FLASH_DIM..];
                    let k_dst = &mut k_host[(h * frames + t) * TF_FLASH_DIM..];
                    let v_dst = &mut v_host[(h * frames + t) * TF_FLASH_DIM..];
                    for d in 0..half_rot {
                        let (cv, sv) = (c_row[d], s_row[d]);
                        let (q0, q1) = (q_src[d], q_src[d + half_rot]);
                        q_dst[d] = f16::from_f32(q0 * cv - q1 * sv);
                        q_dst[d + half_rot] = f16::from_f32(q1 * cv + q0 * sv);
                        let (k0, k1) = (k_src[d], k_src[d + half_rot]);
                        k_dst[d] = f16::from_f32(k0 * cv - k1 * sv);
                        k_dst[d + half_rot] = f16::from_f32(k1 * cv + k0 * sv);
                        v_dst[d] = f16::from_f32(v_src[d]);
                        v_dst[d + half_rot] = f16::from_f32(v_src[d + half_rot]);
                    }
                }
            }
            let q_dev = s.clone_htod(&q_host)?;
            let k_dev = s.clone_htod(&k_host)?;
            let v_dev = s.clone_htod(&v_host)?;
            flash.run_f16(
                &q_dev.slice(..),
                TF_HEADS * TF_FLASH_DIM,
                &k_dev.slice(..),
                &v_dev.slice(..),
                &mut o_f16.slice_mut(..),
                (frames, frames, frames),
            )?;
            let o_host: Vec<f16> = s.clone_dtoh(&o_f16)?;
            for t in 0..frames {
                for h in 0..TF_HEADS {
                    let src = &o_host[(t * TF_HEADS + h) * TF_FLASH_DIM..];
                    let dst = &mut attn_host[t * LATENT_DIM + h * TF_HEAD_DIM..];
                    for d in 0..TF_HEAD_DIM {
                        dst[d] = src[d].to_f32();
                    }
                }
            }
            let attn_in = s.clone_htod(&attn_host)?;
            let mut attn_mut = TensorMut(view(
                &attn_out,
                s,
                0,
                [rows_u, dim_u],
                [LATENT_DIM as u64, 1],
            )?);
            self.blas.linear_f32(
                view(&layer.to_out, s, 0, [dim_u, dim_u], [LATENT_DIM as u64, 1])?,
                view(&attn_in, s, 0, [rows_u, dim_u], [LATENT_DIM as u64, 1])?,
                &mut attn_mut,
            )?;
            self.add_bias_residual(s, &attn_out, &self.zero_bias, Some(&x), frames, LATENT_DIM)?;
            std::mem::swap(&mut x, &mut attn_out);

            self.layer_norm(
                s,
                &x,
                &layer.ff_norm_gamma,
                &layer.ff_norm_beta,
                &normed,
                frames,
            )?;
            let mut ff_h_mut = TensorMut(view(
                &ff_h,
                s,
                0,
                [rows_u, ff2_u],
                [(2 * TF_FF_INNER) as u64, 1],
            )?);
            self.blas.linear_f32(
                view(
                    &layer.ff_proj_w,
                    s,
                    0,
                    [ff2_u, dim_u],
                    [LATENT_DIM as u64, 1],
                )?,
                view(&normed, s, 0, [rows_u, dim_u], [LATENT_DIM as u64, 1])?,
                &mut ff_h_mut,
            )?;
            self.add_bias_residual(s, &ff_h, &layer.ff_proj_b, None, frames, 2 * TF_FF_INNER)?;
            let h_host: Vec<f32> = s.clone_dtoh(&ff_h)?;
            for t in 0..frames {
                let row = &h_host[t * 2 * TF_FF_INNER..(t + 1) * 2 * TF_FF_INNER];
                let dst = &mut glu_host[t * TF_FF_INNER..(t + 1) * TF_FF_INNER];
                for c in 0..TF_FF_INNER {
                    let g = row[TF_FF_INNER + c];
                    dst[c] = row[c] * (g / (1.0 + (-g).exp()));
                }
            }
            let glu_dev = s.clone_htod(&glu_host)?;
            let mut ff_out_mut = TensorMut(view(
                &ff_out,
                s,
                0,
                [rows_u, dim_u],
                [LATENT_DIM as u64, 1],
            )?);
            self.blas.linear_f32(
                view(
                    &layer.ff_out_w,
                    s,
                    0,
                    [dim_u, ff_u],
                    [TF_FF_INNER as u64, 1],
                )?,
                view(&glu_dev, s, 0, [rows_u, ff_u], [TF_FF_INNER as u64, 1])?,
                &mut ff_out_mut,
            )?;
            self.add_bias_residual(s, &ff_out, &layer.ff_out_b, Some(&x), frames, LATENT_DIM)?;
            std::mem::swap(&mut x, &mut ff_out);
        }
        Ok(s.clone_dtoh(&x)?)
    }

    fn layer_norm(
        &self,
        s: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        y: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        let rows_u = u32::try_from(rows)?;
        let width_u = u32::try_from(LATENT_DIM)?;
        let stride = LATENT_DIM as u64;
        unsafe {
            s.launch_builder(&self.kernels.layer_norm)
                .arg(&ptr(x, s))
                .arg(&ptr(gamma, s))
                .arg(&ptr(beta, s))
                .arg(&ptr(y, s))
                .arg(&rows_u)
                .arg(&1u32)
                .arg(&width_u)
                .arg(&stride)
                .arg(&stride)
                .arg(&1u64)
                .arg(&stride)
                .arg(&stride)
                .arg(&1u64)
                .arg(&LN_EPS)
                .launch(LaunchConfig {
                    grid_dim: (rows_u, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn add_bias_residual(
        &self,
        s: &Arc<CudaStream>,
        y: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        residual: Option<&CudaSlice<f32>>,
        rows: usize,
        channels: usize,
    ) -> Result<()> {
        let residual = residual.map_or(0, |r| ptr(r, s));
        let count = rows * channels;
        unsafe {
            s.launch_builder(&self.kernels.bias_residual)
                .arg(&ptr(y, s))
                .arg(&ptr(bias, s))
                .arg(&residual)
                .arg(&(count as u64))
                .arg(&u32::try_from(channels)?)
                .arg(&1u64)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `y = SnakeBeta(x)` over `count` values of rows with the snake's channels.
    fn snake(
        &self,
        s: &Arc<CudaStream>,
        snake: &Snake,
        (x, y): (&CudaSlice<f32>, &CudaSlice<f32>),
        count: usize,
    ) -> Result<()> {
        unsafe {
            s.launch_builder(&self.kernels.snake)
                .arg(&ptr(x, s))
                .arg(&ptr(&snake.alpha, s))
                .arg(&ptr(&snake.beta, s))
                .arg(&ptr(y, s))
                .arg(&(count as i64))
                .arg(&i32::try_from(snake.alpha.len())?)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `y [rows, out] = conv(x [rows, input]) + bias (+ residual)`: zero pad, im2col and one F32
    /// GEMM (TF32 products when `tf32`) against the folded `[out, input * kernel]` weight.
    fn conv(
        &self,
        s: &Arc<CudaStream>,
        c: &Conv,
        (x, rows): (&CudaSlice<f32>, usize),
        (y, residual): (&CudaSlice<f32>, Option<&CudaSlice<f32>>),
        w: &Work,
    ) -> Result<()> {
        let k = c.input * c.kernel;
        let rows_u = u32::try_from(rows)?;
        let a = if c.kernel == 1 {
            x
        } else {
            let pad = c.dilation * (c.kernel - 1) / 2;
            unsafe {
                s.launch_builder(&self.kernels.pad)
                    .arg(&ptr(x, s))
                    .arg(&ptr(&w.padded, s))
                    .arg(&(rows as i64))
                    .arg(&(pad as i64))
                    .arg(&(c.input as i64))
                    .launch(flat((rows + 2 * pad) * c.input))?;
                s.launch_builder(&self.kernels.im2col)
                    .arg(&ptr(&w.padded, s))
                    .arg(&ptr(&w.columns, s))
                    .arg(&(rows as i64))
                    .arg(&i32::try_from(c.input)?)
                    .arg(&i32::try_from(c.kernel)?)
                    .arg(&i32::try_from(c.dilation)?)
                    .launch(flat(rows * k))?;
            }
            &w.columns
        };
        let weight = view(
            &c.weight,
            s,
            0,
            [u32::try_from(c.out)?, u32::try_from(k)?],
            [k as u64, 1],
        )?;
        let x = view(a, s, 0, [rows_u, u32::try_from(k)?], [k as u64, 1])?;
        let mut out = TensorMut(view(
            y,
            s,
            0,
            [rows_u, u32::try_from(c.out)?],
            [c.out as u64, 1],
        )?);
        if self.tf32 {
            self.blas.linear_f32_tf32(weight, x, &mut out)?;
        } else {
            self.blas.linear_f32(weight, x, &mut out)?;
        }
        let Some(bias) = &c.bias else {
            ensure!(residual.is_none(), "residual on a bias-less convolution");
            return Ok(());
        };
        self.add_bias_residual(s, y, bias, residual, rows, c.out)
    }
}

#[cfg(test)]
mod tests;
