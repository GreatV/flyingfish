//! MAGI-2-preview audio decoder: the stable-audio-open-1.0 Oobleck VAE decoder
//! (inference/model/sa_audio_vae.py at f68a0f9b, model definition) on CUDA in F32 over time-major
//! rows `[T, C]`. The im2col convolution products are TF32 from sm80 (PyTorch default
//! `cudnn.allow_tf32`), F32 below; the transposed convolutions are F32. Weight-normed weights are
//! folded `g * v / ||v||` per dim-0 row once at load.
use super::super::super::super::Device;
use super::super::super::super::engine::contracts::TensorMut;
use super::super::super::super::engine::contracts::view;
use super::super::super::super::engine::cubin;
use super::super::super::super::ops::blas::Blas;
use super::super::super::super::ops::common::flat;
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::backend::setup::DeviceArchitecture;
use crate::format::checkpoint::MappedCheckpoint;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{path::Path, rc::Rc, sync::Arc};

/// Decoder tensors of the stable-audio checkpoint.
const PREFIX: &str = "pretransform.model.decoder.layers";
/// Residual-unit dilations of every decoder block.
const DILATIONS: [usize; 3] = [1, 3, 9];
/// Kernel of the input, residual and output convolutions.
const KERNEL: usize = 7;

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

struct Kernels {
    fold: CudaFunction,
    pad: CudaFunction,
    im2col: CudaFunction,
    conv_transpose: CudaFunction,
    snake: CudaFunction,
    bias_residual: CudaFunction,
}

/// Device buffers of one decode: `x`, `y`, `z` hold `[rows, channels]` activations; `padded` and
/// `columns` the im2col staging.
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
    input: Conv,
    blocks: Vec<Block>,
    snake: Snake,
    output: Conv,
    latent: usize,
    /// Convolution GEMMs take TF32 products (sm80 and newer).
    tf32: bool,
}

struct Loader<'a> {
    s: &'a Arc<CudaStream>,
    checkpoint: MappedCheckpoint,
    fold: &'a CudaFunction,
}

impl Loader<'_> {
    fn f32(&self, name: &str, elements: usize) -> Result<CudaSlice<f32>> {
        let tensor = self.checkpoint.tensor(name)?;
        let bytes = tensor.data();
        ensure!(
            tensor.dtype() == safetensors::Dtype::F32 && bytes.len() == 4 * elements,
            "{name} is {:?} with {} bytes, expected {elements} F32 values",
            tensor.dtype(),
            bytes.len()
        );
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok(self.s.clone_htod(&values)?)
    }

    /// `base.weight_v` `[rows, rest]` folded with `base.weight_g` `[rows]`.
    fn normed(&self, base: &str, rows: usize, rest: usize) -> Result<CudaSlice<f32>> {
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
        &self,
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

    fn snake(&self, base: &str, channels: usize) -> Result<Snake> {
        Ok(Snake {
            alpha: self.f32(&format!("{base}.alpha"), channels)?,
            beta: self.f32(&format!("{base}.beta"), channels)?,
        })
    }
}

/// Decoder geometry from `model.pretransform.config` of `model_config.json`:
/// `(channels per level, strides, latent width, output channels)`.
fn geometry(dir: &Path) -> Result<(Vec<usize>, Vec<usize>, usize, usize)> {
    let path = dir.join("model_config.json");
    let root: Value = serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("read {}", path.display()))?,
    )?;
    let vae = root
        .pointer("/model/pretransform/config")
        .context("model.pretransform.config missing")?;
    let decoder = vae
        .pointer("/decoder/config")
        .context("decoder.config missing")?;
    let list = |key: &str| -> Result<Vec<usize>> {
        decoder
            .get(key)
            .and_then(Value::as_array)
            .with_context(|| format!("decoder {key} missing"))?
            .iter()
            .map(|v| v.as_u64().map(|n| n as usize).context("decoder list entry"))
            .collect()
    };
    let number = |key: &str| -> Result<usize> {
        decoder
            .get(key)
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .with_context(|| format!("decoder {key} missing"))
    };
    for (key, expected) in [("use_snake", true), ("final_tanh", false)] {
        ensure!(
            decoder.get(key).and_then(Value::as_bool) == Some(expected),
            "decoder {key} is not {expected}"
        );
    }
    for key in ["soft_clip", "use_nearest_upsample", "antialias_activation"] {
        ensure!(
            decoder.get(key).is_none_or(|v| v.as_bool() == Some(false)),
            "decoder {key} is not implemented"
        );
    }
    let channels = number("channels")?;
    let mut levels = vec![channels];
    levels.extend(list("c_mults")?.iter().map(|m| m * channels));
    let strides = list("strides")?;
    ensure!(
        strides.len() + 1 == levels.len() && !strides.is_empty(),
        "decoder strides {strides:?} for levels {levels:?}"
    );
    let ratio: usize = strides.iter().product();
    ensure!(
        vae.get("downsampling_ratio").and_then(Value::as_u64) == Some(ratio as u64),
        "downsampling_ratio differs from the stride product {ratio}"
    );
    Ok((
        levels,
        strides,
        number("latent_dim")?,
        number("out_channels")?,
    ))
}

impl AudioDecoder {
    /// Loads the decoder of the stable-audio checkpoint directory `dir` onto device `ordinal`.
    pub fn open(dir: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        let (levels, strides, latent, out_channels) = geometry(dir)?;
        let device = Device::new(ordinal)?;
        let ops = super::super::super::super::ops::common::Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(super::super::super::super::engine::closure::Closure::new(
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
        };
        let s = &device.stream;
        let loader = Loader {
            s,
            checkpoint: MappedCheckpoint::open(dir)?,
            fold: &kernels.fold,
        };
        let top = *levels.last().context("decoder levels")?;
        let input = loader.conv(&format!("{PREFIX}.0"), (top, latent, KERNEL, 1), true)?;
        let mut blocks = Vec::new();
        for (index, level) in (1..levels.len()).rev().enumerate() {
            let (cin, cout, stride) = (levels[level], levels[level - 1], strides[level - 1]);
            let base = format!("{PREFIX}.{}", index + 1);
            let up = Up {
                weight: loader.normed(&format!("{base}.layers.1"), cin, cout * 2 * stride)?,
                bias: loader.f32(&format!("{base}.layers.1.bias"), cout)?,
                input: cin,
                out: cout,
                kernel: 2 * stride,
                stride,
            };
            let mut units = Vec::new();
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
        let snake = loader.snake(&format!("{PREFIX}.{last}"), levels[0])?;
        let output = loader.conv(
            &format!("{PREFIX}.{}", last + 1),
            (out_channels, levels[0], KERNEL, 1),
            false,
        )?;
        let decoder_tensors = loader
            .checkpoint
            .component_tensors()?
            .keys()
            .filter(|n| n.starts_with(PREFIX))
            .count();
        let read = 3 + blocks.len() * (2 + 3 + DILATIONS.len() * (4 + 6)) + 2 + 2;
        ensure!(
            decoder_tensors == read,
            "stable-audio decoder holds {decoder_tensors} tensors, the decoder reads {read}"
        );
        drop(loader);
        let tf32 = matches!(device.info.arch, DeviceArchitecture::Cuda(sm) if sm >= 80);
        Ok(Self {
            device,
            blas,
            kernels,
            input,
            blocks,
            snake,
            output,
            latent,
            tf32,
        })
    }

    /// Decodes `latent` `[latent_dim, T]` (channel-major, as the publisher passes
    /// `audio_latent.T`) to `[out_channels, T * prod(strides)]` channel-major samples.
    pub fn decode(&self, latent: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            !latent.is_empty() && latent.len().is_multiple_of(self.latent),
            "audio latent holds {} values, not rows of {}",
            latent.len(),
            self.latent
        );
        let frames = latent.len() / self.latent;
        let mut rows_major = vec![0f32; latent.len()];
        for c in 0..self.latent {
            for t in 0..frames {
                rows_major[t * self.latent + c] = latent[c * frames + t];
            }
        }
        let s = self.device.stream.clone();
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
        let flat_out: Vec<f32> = s.clone_dtoh(&w.z.slice(..samples))?;
        let channels = self.output.out;
        let mut out = vec![0f32; samples];
        for t in 0..rows {
            for c in 0..channels {
                out[c * rows + t] = flat_out[t * channels + c];
            }
        }
        Ok(out)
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
        let residual = residual.map_or(0, |r| ptr(r, s));
        let count = rows * c.out;
        unsafe {
            s.launch_builder(&self.kernels.bias_residual)
                .arg(&ptr(y, s))
                .arg(&ptr(bias, s))
                .arg(&residual)
                .arg(&(count as u64))
                .arg(&u32::try_from(c.out)?)
                .arg(&1u64)
                .launch(flat(count))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
