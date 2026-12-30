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
/// Latent channels, output stereo channels, and sample-to-latent stride of the 44.1 kHz EAR-VAE.
const LATENT_DIM: usize = 64;
const OUT_CHANNELS: usize = 2;
const HOP: usize = 1024;
/// Chunks of 64 latent frames with 10-latent receptive-field halo (`[-8293, +9316]` samples).
const CHUNK_LATENTS: usize = 64;
const HALO_LATENTS: usize = 10;
/// Channel widths per level (`128 * [1, 1, 2, 4, 8, 16]`) and strides (product 1024).
const CHANNELS: usize = 128;
const LEVELS: [usize; 6] = [128, 128, 256, 512, 1024, 2048];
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
const ENCODER_PREFIX: &str = "encoder.layers";
const TF_PREFIX: &str = "transformers";

/// Worst-case single-chunk input samples for `samples` stereo frames (`>= HOP`).
fn chunk_input_cap(samples: usize, chunk_latents: usize, halo_latents: usize) -> usize {
    if samples / HOP <= chunk_latents {
        samples
    } else {
        samples.min((chunk_latents + 2 * halo_latents) * HOP + HOP - 1)
    }
}

// EAR-VAE 591453838-byte checkpoint and largest F32 weight_v [2048, 1024, 16].
const LOAD_SCRATCH: usize = 2048 * 1024 * 16 * 4;
pub(super) const AUDIO_LOAD_HOST: usize = (565 << 20) + LOAD_SCRATCH;
const WEIGHTS_AND_CUBLAS: usize = 352 << 20;
/// Each of the five `Work` buffers rounds up to a 32 MiB pool segment.
const POOL_ROUNDING: usize = 5 * (32 << 20);

/// Device peak bytes of `AudioEncoder::open` + `AudioEncoder::encode` for `samples` stereo frames:
/// 281.5 MiB folded F32 weights + cuBLAS/alignment (352 MiB) + max(single-chunk Work, 128 MiB load
/// fold scratch for `layers.5.layers.4.weight_v`) + pool rounding.
pub fn audio_encoder_peak_bytes(samples: usize) -> usize {
    let max_in = chunk_input_cap(samples.max(HOP), CHUNK_LATENTS, HALO_LATENTS);
    let work = (11 * max_in + 54) * CHANNELS * size_of::<f32>();
    WEIGHTS_AND_CUBLAS + work.max(LOAD_SCRATCH) + POOL_ROUNDING
}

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
    stride: usize,
    pad: usize,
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

struct EncBlock {
    units: Vec<Unit>,
    snake: Snake,
    down: Conv,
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

struct Core {
    device: Device,
    blas: Blas,
    kernels: Kernels,
    mean: [f32; LATENT_DIM],
    std: [f32; LATENT_DIM],
    /// Convolution GEMMs take TF32 products (sm80 and newer).
    tf32: bool,
}

pub struct AudioDecoder {
    core: Core,
    inv_freq: Vec<f32>,
    tf_layers: Vec<TransformerLayer>,
    zero_bias: CudaSlice<f32>,
    input: Conv,
    blocks: Vec<Block>,
    snake: Snake,
    output: Conv,
}

pub struct AudioEncoder {
    core: Core,
    input: Conv,
    blocks: Vec<EncBlock>,
    snake: Snake,
    output: Conv,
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
        (out, input, kernel, dilation, stride, pad): (usize, usize, usize, usize, usize, usize),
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
            stride,
            pad,
        })
    }

    fn units(&mut self, base: &str, start: usize, c: usize) -> Result<Vec<Unit>> {
        DILATIONS
            .iter()
            .enumerate()
            .map(|(u, &d)| {
                let p = format!("{base}.layers.{}.layers", u + start);
                Ok(Unit {
                    first: self.snake(&format!("{p}.0"), c)?,
                    dilated: self.conv(&format!("{p}.1"), (c, c, KERNEL, d, 1, d * 3), true)?,
                    second: self.snake(&format!("{p}.2"), c)?,
                    mix: self.conv(&format!("{p}.3"), (c, c, 1, 1, 1, 0), true)?,
                })
            })
            .collect()
    }

    fn snake(&mut self, base: &str, channels: usize) -> Result<Snake> {
        Ok(Snake {
            alpha: self.f32(&format!("{base}.alpha"), channels)?,
            beta: self.f32(&format!("{base}.beta"), channels)?,
        })
    }

    fn check_unread(&self, prefixes: &[&str]) -> Result<()> {
        let unread: Vec<&String> = self
            .checkpoint
            .tensor_names()
            .filter(|n| prefixes.iter().any(|p| n.starts_with(p)) && !self.read.contains(*n))
            .collect();
        ensure!(unread.is_empty(), "EAR-VAE unread tensors: {unread:?}");
        Ok(())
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

impl Core {
    fn open(stats_path: &Path, ordinal: usize, runtime: &Path, label: &str) -> Result<Self> {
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
                label.into(),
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
        let tf32 = matches!(device.info.arch, DeviceArchitecture::Cuda(sm) if sm >= 80);
        Ok(Self {
            device,
            blas,
            kernels,
            mean,
            std,
            tf32,
        })
    }

    fn loader<'a>(&'a self, model_dir: &Path) -> Result<Loader<'a>> {
        Ok(Loader {
            s: &self.device.stream,
            checkpoint: MappedCheckpoint::open_component(
                &model_dir.join("pretrained_weight"),
                "ear_vae_44k.pyt",
            )?,
            fold: &self.kernels.fold,
            read: BTreeSet::new(),
        })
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

    fn conv(
        &self,
        s: &Arc<CudaStream>,
        c: &Conv,
        (x, in_rows): (&CudaSlice<f32>, usize),
        (y, residual): (&CudaSlice<f32>, Option<&CudaSlice<f32>>),
        w: &Work,
    ) -> Result<usize> {
        let out_rows = (in_rows + 2 * c.pad - c.dilation * (c.kernel - 1) - 1) / c.stride + 1;
        let k = c.input * c.kernel;
        let rows_u = u32::try_from(out_rows)?;
        let a = if c.kernel == 1 && c.stride == 1 && c.pad == 0 {
            x
        } else {
            unsafe {
                s.launch_builder(&self.kernels.pad)
                    .arg(&ptr(x, s))
                    .arg(&ptr(&w.padded, s))
                    .arg(&(in_rows as i64))
                    .arg(&(c.pad as i64))
                    .arg(&(c.input as i64))
                    .launch(flat((in_rows + 2 * c.pad) * c.input))?;
                s.launch_builder(&self.kernels.im2col)
                    .arg(&ptr(&w.padded, s))
                    .arg(&ptr(&w.columns, s))
                    .arg(&(out_rows as i64))
                    .arg(&i32::try_from(c.input)?)
                    .arg(&i32::try_from(c.kernel)?)
                    .arg(&i32::try_from(c.dilation)?)
                    .arg(&i32::try_from(c.stride)?)
                    .launch(flat(out_rows * k))?;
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
            return Ok(out_rows);
        };
        self.add_bias_residual(s, y, bias, residual, out_rows, c.out)?;
        Ok(out_rows)
    }

    fn run_units(
        &self,
        s: &Arc<CudaStream>,
        units: &[Unit],
        count: usize,
        rows: usize,
        w: &mut Work,
    ) -> Result<()> {
        for u in units {
            self.snake(s, &u.first, (&w.x, &w.y), count)?;
            self.conv(s, &u.dilated, (&w.y, rows), (&w.z, None), w)?;
            self.snake(s, &u.second, (&w.z, &w.y), count)?;
            self.conv(s, &u.mix, (&w.y, rows), (&w.z, Some(&w.x)), w)?;
            std::mem::swap(&mut w.x, &mut w.z);
        }
        Ok(())
    }
}

impl AudioDecoder {
    // The final residual block has the largest row count times width and dilation 9.
    fn work(frames: usize) -> [usize; 3] {
        let extent = frames * HOP * CHANNELS;
        [
            extent,
            extent * KERNEL,
            extent + 6 * DILATIONS[2] * CHANNELS,
        ]
    }

    pub(super) fn peak(frames: usize) -> (usize, usize) {
        let [extent, columns, padded] = Self::work(frames);
        let work = 4 * (3 * extent + columns + padded);
        let host = 4 * (extent + frames * (LATENT_DIM + HOP * OUT_CHANNELS));
        // Folded weights and BLAS, weight_v load, and the mapped EAR checkpoint.
        (
            WEIGHTS_AND_CUBLAS + work.max(LOAD_SCRATCH) + POOL_ROUNDING,
            host.max(AUDIO_LOAD_HOST),
        )
    }

    /// Loads the 44.1 kHz EAR-VAE decoder from `model_dir/pretrained_weight/ear_vae_44k.pyt` and
    /// latent statistics from `stats_path` onto device `ordinal`.
    pub fn open(
        model_dir: &Path,
        stats_path: &Path,
        ordinal: usize,
        runtime: &Path,
    ) -> Result<Self> {
        let core = Core::open(stats_path, ordinal, runtime, "MAGI-2 audio decoder")?;
        let mut loader = core.loader(model_dir)?;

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

        let input = loader.conv(
            &format!("{DECODER_PREFIX}.0"),
            (LEVELS[5], LATENT_DIM, KERNEL, 1, 1, (KERNEL - 1) / 2),
            true,
        )?;
        let mut blocks = Vec::with_capacity(STRIDES.len());
        for (index, level) in (1..LEVELS.len()).rev().enumerate() {
            let (cin, cout, stride) = (LEVELS[level], LEVELS[level - 1], STRIDES[level - 1]);
            let base = format!("{DECODER_PREFIX}.{}", index + 1);
            let up = Up {
                weight: loader.normed(&format!("{base}.layers.1"), cin, cout * 2 * stride)?,
                bias: loader.f32(&format!("{base}.layers.1.bias"), cout)?,
                input: cin,
                out: cout,
                kernel: 2 * stride,
                stride,
            };
            blocks.push(Block {
                snake: loader.snake(&format!("{base}.layers.0"), cin)?,
                up,
                units: loader.units(&base, 2, cout)?,
            });
        }
        let last = blocks.len() + 1;
        let snake = loader.snake(&format!("{DECODER_PREFIX}.{last}"), LEVELS[0])?;
        let output = loader.conv(
            &format!("{DECODER_PREFIX}.{}", last + 1),
            (OUT_CHANNELS, LEVELS[0], KERNEL, 1, 1, (KERNEL - 1) / 2),
            false,
        )?;
        loader.check_unread(&["decoder.", "transformers."])?;
        drop(loader);
        let zero_bias = core.device.stream.alloc_zeros::<f32>(LATENT_DIM)?;
        Ok(Self {
            core,
            inv_freq,
            tf_layers,
            zero_bias,
            input,
            blocks,
            snake,
            output,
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
                dst[c] = src[c] * self.core.std[c] + self.core.mean[c];
            }
        }
        let s = self.core.device.stream.clone();
        let transformed = self.run_transformer(&s, &denorm, frames)?;

        let [extent, columns, padded] = Self::work(frames);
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
        self.core
            .conv(&s, &self.input, (&w.x, rows), (&w.y, None), &w)?;
        std::mem::swap(&mut w.x, &mut w.y);
        for block in &self.blocks {
            self.core
                .snake(&s, &block.snake, (&w.x, &w.y), rows * block.up.input)?;
            unsafe {
                s.launch_builder(&self.core.kernels.conv_transpose)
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
            self.core
                .run_units(&s, &block.units, rows * block.up.out, rows, &mut w)?;
        }
        self.core
            .snake(&s, &self.snake, (&w.x, &w.y), rows * self.output.input)?;
        self.core
            .conv(&s, &self.output, (&w.y, rows), (&w.z, None), &w)?;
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

        let c = &self.core;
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
            c.blas.linear_f32(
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
            c.blas.linear_f32(
                view(&layer.to_out, s, 0, [dim_u, dim_u], [LATENT_DIM as u64, 1])?,
                view(&attn_in, s, 0, [rows_u, dim_u], [LATENT_DIM as u64, 1])?,
                &mut attn_mut,
            )?;
            c.add_bias_residual(s, &attn_out, &self.zero_bias, Some(&x), frames, LATENT_DIM)?;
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
            c.blas.linear_f32(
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
            c.add_bias_residual(s, &ff_h, &layer.ff_proj_b, None, frames, 2 * TF_FF_INNER)?;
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
            c.blas.linear_f32(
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
            c.add_bias_residual(s, &ff_out, &layer.ff_out_b, Some(&x), frames, LATENT_DIM)?;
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
            s.launch_builder(&self.core.kernels.layer_norm)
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
}

impl AudioEncoder {
    /// Loads the 44.1 kHz EAR-VAE encoder (`encoder.*`) and latent statistics onto `ordinal`.
    pub fn open(
        model_dir: &Path,
        stats_path: &Path,
        ordinal: usize,
        runtime: &Path,
    ) -> Result<Self> {
        let core = Core::open(stats_path, ordinal, runtime, "MAGI-2 audio encoder")?;
        let mut l = core.loader(model_dir)?;
        let input = l.conv(
            &format!("{ENCODER_PREFIX}.0"),
            (LEVELS[0], OUT_CHANNELS, KERNEL, 1, 1, 3),
            true,
        )?;
        let mut blocks = Vec::with_capacity(STRIDES.len());
        for (i, &st) in STRIDES.iter().enumerate() {
            let (cin, cout, b) = (
                LEVELS[i],
                LEVELS[i + 1],
                format!("{ENCODER_PREFIX}.{}", i + 1),
            );
            blocks.push(EncBlock {
                units: l.units(&b, 0, cin)?,
                snake: l.snake(&format!("{b}.layers.3"), cin)?,
                down: l.conv(
                    &format!("{b}.layers.4"),
                    (cout, cin, 2 * st, 1, st, st.div_ceil(2)),
                    true,
                )?,
            });
        }
        let last = blocks.len() + 1;
        let snake = l.snake(&format!("{ENCODER_PREFIX}.{last}"), LEVELS[5])?;
        let output = l.conv(
            &format!("{ENCODER_PREFIX}.{}", last + 1),
            (2 * LATENT_DIM, LEVELS[5], 3, 1, 1, 1),
            true,
        )?;
        l.check_unread(&["encoder."])?;
        drop(l);
        Ok(Self {
            core,
            input,
            blocks,
            snake,
            output,
        })
    }

    /// Encodes `[S, 2]` F32 stereo waveform (`S >= 1024`) to normalised `[S / 1024, 64]` latents.
    pub fn encode(&self, waveform: &[f32]) -> Result<Vec<f32>> {
        self.encode_chunked(waveform, CHUNK_LATENTS, HALO_LATENTS)
    }

    pub(crate) fn encode_chunked(
        &self,
        waveform: &[f32],
        chunk_latents: usize,
        halo_latents: usize,
    ) -> Result<Vec<f32>> {
        let samples = waveform.len() / OUT_CHANNELS;
        ensure!(
            waveform.len().is_multiple_of(OUT_CHANNELS) && chunk_latents >= 1 && samples >= HOP,
            "audio waveform holds {} values (need >= {HOP} stereo samples, chunk {chunk_latents})",
            waveform.len()
        );
        let total_out = samples / HOP;
        let max_in = chunk_input_cap(samples, chunk_latents, halo_latents);
        let (c, s) = (&self.core, self.core.device.stream.clone());
        let (ext, pad, col) = (
            max_in * CHANNELS,
            (max_in + 54) * CHANNELS,
            max_in * CHANNELS * KERNEL,
        );
        let mut w = Work {
            x: s.alloc_zeros(ext)?,
            y: s.alloc_zeros(ext)?,
            z: s.alloc_zeros(ext)?,
            padded: s.alloc_zeros(pad)?,
            columns: s.alloc_zeros(col)?,
        };
        let mut out = Vec::with_capacity(total_out * LATENT_DIM);
        for out_lo in (0..total_out).step_by(chunk_latents) {
            let out_hi = (out_lo + chunk_latents).min(total_out);
            let left_l = out_lo.min(halo_latents);
            let in_lo = (out_lo - left_l) * HOP;
            let in_hi = if out_hi + halo_latents >= total_out {
                samples
            } else {
                (out_hi + halo_latents) * HOP
            };
            let in_rows = in_hi - in_lo;
            s.memcpy_htod(
                &waveform[in_lo * 2..in_hi * 2],
                &mut w.x.slice_mut(..in_rows * 2),
            )?;
            let mut cur = c.conv(&s, &self.input, (&w.x, in_rows), (&w.y, None), &w)?;
            std::mem::swap(&mut w.x, &mut w.y);
            for b in &self.blocks {
                let count = cur * b.down.input;
                c.run_units(&s, &b.units, count, cur, &mut w)?;
                c.snake(&s, &b.snake, (&w.x, &w.y), count)?;
                cur = c.conv(&s, &b.down, (&w.y, cur), (&w.x, None), &w)?;
            }
            c.snake(&s, &self.snake, (&w.x, &w.y), cur * self.output.input)?;
            cur = c.conv(&s, &self.output, (&w.y, cur), (&w.z, None), &w)?;
            let raw: Vec<f32> = s.clone_dtoh(&w.z.slice(..cur * 2 * LATENT_DIM))?;
            for t in left_l..left_l + (out_hi - out_lo) {
                let row = &raw[t * 2 * LATENT_DIM..t * 2 * LATENT_DIM + LATENT_DIM];
                for (ch, &v) in row.iter().enumerate() {
                    out.push((v - c.mean[ch]) / c.std[ch]);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
