//! MAGI-2-preview reference-image encoder: the Wan2.2 VAE encoder (inference/model/vae2_2.py at
//! f68a0f9b, model definition) for one image frame on CUDA in F32, channels-last `[h, w, c]`.
//! Convolution products are TF32 from sm80 (PyTorch default `cudnn.allow_tf32`), F32 below; the
//! attention matmuls are F32 (default `cuda.matmul.allow_tf32` off). With one
//! frame every causal 3x3x3 conv is the 2D 3x3 conv of its last temporal tap.
use super::Device;
use super::blas::Blas;
use super::contracts::{TensorMut, view};
use super::cubin;
use super::ops::flat;
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::backend::setup::DeviceArchitecture;
use crate::checkpoint::MappedCheckpoint;
use anyhow::{Result, ensure};
use std::{collections::BTreeSet, path::Path, rc::Rc, sync::Arc};

/// `WanVAE_` encoder geometry (vae2_2.py:875-882): base width, per-block multipliers, residual
/// blocks per stage, temporal downsampling per down stage, latent width.
const DIM: usize = 160;
const DIM_MULT: [usize; 4] = [1, 2, 4, 4];
const RES_BLOCKS: usize = 2;
const TEMPORAL_DOWN: [bool; 3] = [false, true, true];
const Z_DIM: usize = 48;
/// `Wan2_2_VAE.mean` and `.std` (vae2_2.py:900-1007), per latent channel.
const MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813,
    0.0891, 0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108,
    -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313,
    -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944,
    0.3573, -0.0548, -0.1681, -0.0667,
];
const STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

fn ptr<T>(slice: &CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    slice.device_ptr(s).0
}

/// 2D conv: F32 weight `[out, input * k * k]`, bias `[out]`, stride and top/left padding.
struct Conv {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    out: usize,
    input: usize,
    k: usize,
    stride: usize,
    pad: usize,
}

struct Res {
    gamma1: CudaSlice<f32>,
    conv1: Conv,
    gamma2: CudaSlice<f32>,
    conv2: Conv,
    shortcut: Option<Conv>,
}

struct Down {
    resnets: Vec<Res>,
    resample: Option<Conv>,
    factor_t: Option<usize>,
}

struct Attention {
    gamma: CudaSlice<f32>,
    q: Conv,
    k: Conv,
    v: Conv,
    proj: Conv,
}

struct Kernels {
    im2col: CudaFunction,
    avg_down: CudaFunction,
    norm: CudaFunction,
    silu: CudaFunction,
    bias: CudaFunction,
    softmax: CudaFunction,
    transpose: CudaFunction,
}

/// `[h, w, c]` activation geometry.
type Shape = (usize, usize, usize);

pub struct ImageEncoder {
    device: Device,
    blas: Blas,
    kernels: Kernels,
    tf32: bool,
    conv1: Conv,
    downs: Vec<Down>,
    middle: (Res, Attention, Res),
    head_gamma: CudaSlice<f32>,
    head: Conv,
    moments: Conv,
}

struct Loader {
    checkpoint: MappedCheckpoint,
    read: BTreeSet<String>,
}

impl Loader {
    fn values(&mut self, name: &str, elements: usize) -> Result<Vec<f32>> {
        let data = self.checkpoint.tensor(name)?.data().to_vec();
        ensure!(
            data.len() == 4 * elements,
            "{name} holds {} bytes, expected {elements} F32 values",
            data.len()
        );
        self.read.insert(name.to_owned());
        Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    /// `name.weight` (`[out, input, kt, k, k]` with the last temporal tap taken, or
    /// `[out, input, k, k]` when `kt` is 0) and `name.bias`.
    fn conv(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        (out, input, kt, k): (usize, usize, usize, usize),
        (stride, pad): (usize, usize),
    ) -> Result<Conv> {
        let taps = k * k;
        let full = self.values(&format!("{name}.weight"), out * input * kt.max(1) * taps)?;
        let weight: Vec<f32> = if kt > 1 {
            (0..out * input)
                .flat_map(|oc| {
                    let base = (oc * kt + kt - 1) * taps;
                    full[base..base + taps].to_vec()
                })
                .collect()
        } else {
            full
        };
        Ok(Conv {
            weight: s.clone_htod(&weight)?,
            bias: s.clone_htod(&self.values(&format!("{name}.bias"), out)?)?,
            out,
            input,
            k,
            stride,
            pad,
        })
    }

    fn res(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        (input, out): (usize, usize),
    ) -> Result<Res> {
        Ok(Res {
            gamma1: s.clone_htod(&self.values(&format!("{name}.residual.0.gamma"), input)?)?,
            conv1: self.conv(s, &format!("{name}.residual.2"), (out, input, 3, 3), (1, 1))?,
            gamma2: s.clone_htod(&self.values(&format!("{name}.residual.3.gamma"), out)?)?,
            conv2: self.conv(s, &format!("{name}.residual.6"), (out, out, 3, 3), (1, 1))?,
            shortcut: if input != out {
                Some(self.conv(s, &format!("{name}.shortcut"), (out, input, 1, 1), (1, 0))?)
            } else {
                None
            },
        })
    }
}

impl ImageEncoder {
    /// Loads the encoder from the publisher's `Wan2.2_VAE.pth` in `dir` onto device `ordinal`.
    pub fn open(dir: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        let device = Device::new(ordinal)?;
        let tf32 = matches!(device.info.arch, DeviceArchitecture::Cuda(sm) if sm >= 80);
        let ops = super::ops::Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(super::closure::Closure::new(
                false,
                "MAGI-2 image encoder".into(),
            )),
        )?;
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        let q38 = cubin::module(&device.ctx, "q38_common")?;
        let kernels = Kernels {
            im2col: vision.load_function("conv2d_im2col_f32")?,
            avg_down: vision.load_function("avg_down_frame_f32")?,
            norm: cubin::module(&device.ctx, "norm")?.load_function("l2_norm_scale_f32")?,
            silu: cubin::module(&device.ctx, "act")?.load_function("silu_f32")?,
            bias: vision.load_function("bias_residual_f32")?,
            softmax: q38.load_function("softmax_rows_f32")?,
            transpose: q38.load_function("transpose_f32")?,
        };
        let s = device.stream.clone();
        let mut l = Loader {
            checkpoint: MappedCheckpoint::open_component(dir, "Wan2.2_VAE.pth")?,
            read: BTreeSet::new(),
        };
        let widths: Vec<usize> = std::iter::once(DIM)
            .chain(DIM_MULT.iter().map(|m| m * DIM))
            .collect();
        let conv1 = l.conv(&s, "encoder.conv1", (DIM, 12, 3, 3), (1, 1))?;
        let mut downs = Vec::new();
        for b in 0..DIM_MULT.len() {
            let (input, out) = (widths[b], widths[b + 1]);
            let base = format!("encoder.downsamples.{b}.downsamples");
            let mut resnets = Vec::new();
            for r in 0..RES_BLOCKS {
                let from = if r == 0 { input } else { out };
                resnets.push(l.res(&s, &format!("{base}.{r}"), (from, out))?);
            }
            let last = b + 1 == DIM_MULT.len();
            let resample = if last {
                None
            } else {
                Some(l.conv(
                    &s,
                    &format!("{base}.{RES_BLOCKS}.resample.1"),
                    (out, out, 0, 3),
                    (2, 0),
                )?)
            };
            let factor_t = if last {
                None
            } else {
                Some(if TEMPORAL_DOWN[b] { 2 } else { 1 })
            };
            downs.push(Down {
                resnets,
                resample,
                factor_t,
            });
        }
        let top = *widths.last().unwrap_or(&DIM);
        let q = l.values("encoder.middle.1.to_qkv.weight", 3 * top * top)?;
        let qb = l.values("encoder.middle.1.to_qkv.bias", 3 * top)?;
        let scale = 1.0 / (top as f32).sqrt();
        let part = |i: usize, scaled: bool| -> Result<Conv> {
            let f = if scaled { scale } else { 1.0 };
            let w: Vec<f32> = q[i * top * top..(i + 1) * top * top]
                .iter()
                .map(|v| v * f)
                .collect();
            let b: Vec<f32> = qb[i * top..(i + 1) * top].iter().map(|v| v * f).collect();
            Ok(Conv {
                weight: s.clone_htod(&w)?,
                bias: s.clone_htod(&b)?,
                out: top,
                input: top,
                k: 1,
                stride: 1,
                pad: 0,
            })
        };
        let attention = Attention {
            gamma: s.clone_htod(&l.values("encoder.middle.1.norm.gamma", top)?)?,
            q: part(0, true)?,
            k: part(1, false)?,
            v: part(2, false)?,
            proj: l.conv(&s, "encoder.middle.1.proj", (top, top, 0, 1), (1, 0))?,
        };
        let middle = (
            l.res(&s, "encoder.middle.0", (top, top))?,
            attention,
            l.res(&s, "encoder.middle.2", (top, top))?,
        );
        let head_gamma = s.clone_htod(&l.values("encoder.head.0.gamma", top)?)?;
        let head = l.conv(&s, "encoder.head.2", (2 * Z_DIM, top, 3, 3), (1, 1))?;
        let moments = l.conv(&s, "conv1", (2 * Z_DIM, 2 * Z_DIM, 1, 1), (1, 0))?;
        let unread: Vec<String> = l
            .checkpoint
            .tensor_names()
            .filter(|n| !l.read.contains(*n))
            .filter(|n| !n.starts_with("decoder.") && !n.starts_with("conv2."))
            .filter(|n| !n.contains(".downsamples.2.time_conv."))
            .cloned()
            .collect();
        ensure!(
            unread.is_empty(),
            "Wan2.2 encoder tensors left unread: {unread:?}"
        );
        Ok(Self {
            device,
            blas,
            kernels,
            tf32,
            conv1,
            downs,
            middle,
            head_gamma,
            head,
            moments,
        })
    }

    /// Encodes `pixels` `[3, height, width]` (F32, the publisher's 2x-1 range, BF16-rounded) to
    /// the normalised latent mean `[48, height / 16, width / 16]`: patchify 2, the encoder, the
    /// first 48 moment channels, `(mu - mean) * (1 / std)`.
    pub fn encode(&self, pixels: &[f32], (height, width): (usize, usize)) -> Result<Vec<f32>> {
        ensure!(
            height.is_multiple_of(32)
                && width.is_multiple_of(32)
                && pixels.len() == 3 * height * width,
            "reference image {height}x{width} with {} values",
            pixels.len()
        );
        let (h, w) = (height / 2, width / 2);
        let mut rows = vec![0f32; h * w * 12];
        for i in 0..h {
            for j in 0..w {
                for c in 0..3 {
                    for r in 0..2 {
                        for q in 0..2 {
                            rows[(i * w + j) * 12 + c * 4 + r * 2 + q] =
                                pixels[(c * height + 2 * i + q) * width + 2 * j + r];
                        }
                    }
                }
            }
        }
        let s = self.device.stream.clone();
        let mut x = s.clone_htod(&rows)?;
        let mut shape = (h, w, 12);
        (x, shape) = self.conv(&s, &self.conv1, (&x, shape), None)?;
        for down in &self.downs {
            let input = (x.clone(), shape);
            for res in &down.resnets {
                (x, shape) = self.res(&s, res, (&x, shape))?;
            }
            let shortcut = match down.factor_t {
                Some(factor_t) => {
                    let (ih, iw, ic) = input.1;
                    let y = s.alloc_zeros::<f32>(ih / 2 * (iw / 2) * shape.2)?;
                    unsafe {
                        s.launch_builder(&self.kernels.avg_down)
                            .arg(&ptr(&input.0, &s))
                            .arg(&ptr(&y, &s))
                            .arg(&u32::try_from(ih)?)
                            .arg(&u32::try_from(iw)?)
                            .arg(&u32::try_from(ic)?)
                            .arg(&u32::try_from(shape.2)?)
                            .arg(&u32::try_from(factor_t)?)
                            .launch(flat(y.len()))?;
                    }
                    y
                }
                None => input.0,
            };
            (x, shape) = match &down.resample {
                Some(resample) => self.conv(&s, resample, (&x, shape), Some(&shortcut))?,
                None => {
                    self.add(&s, &x, &shortcut)?;
                    (x, shape)
                }
            };
        }
        (x, shape) = self.res(&s, &self.middle.0, (&x, shape))?;
        x = self.attention(&s, &self.middle.1, (&x, shape))?;
        (x, shape) = self.res(&s, &self.middle.2, (&x, shape))?;
        let n = self.norm(&s, (&x, shape), &self.head_gamma)?;
        self.silu(&s, &n)?;
        let (m, mshape) = self.conv(&s, &self.head, (&n, shape), None)?;
        let (moments, _) = self.conv(&s, &self.moments, (&m, mshape), None)?;
        let host: Vec<f32> = s.clone_dtoh(&moments)?;
        let positions = mshape.0 * mshape.1;
        let mut out = vec![0f32; Z_DIM * positions];
        for p in 0..positions {
            for c in 0..Z_DIM {
                out[c * positions + p] = (host[p * 2 * Z_DIM + c] - MEAN[c]) * (1.0 / STD[c]);
            }
        }
        Ok(out)
    }

    /// `conv(norm1 -> SiLU) -> norm2 -> SiLU -> conv`, plus `x` or the 1x1 shortcut of `x`.
    fn res(
        &self,
        s: &Arc<CudaStream>,
        res: &Res,
        (x, shape): (&CudaSlice<f32>, Shape),
    ) -> Result<(CudaSlice<f32>, Shape)> {
        let n1 = self.norm(s, (x, shape), &res.gamma1)?;
        self.silu(s, &n1)?;
        let (h, inner) = self.conv(s, &res.conv1, (&n1, shape), None)?;
        let n2 = self.norm(s, (&h, inner), &res.gamma2)?;
        self.silu(s, &n2)?;
        match &res.shortcut {
            Some(shortcut) => {
                let (skip, _) = self.conv(s, shortcut, (x, shape), None)?;
                self.conv(s, &res.conv2, (&n2, inner), Some(&skip))
            }
            None => self.conv(s, &res.conv2, (&n2, inner), Some(x)),
        }
    }

    /// Single-head attention over the `h * w` positions: RMSNorm, q (pre-scaled by
    /// `1 / sqrt(c)`), k, v 1x1, `softmax(q k^T) v`, `proj` plus `x`.
    fn attention(
        &self,
        s: &Arc<CudaStream>,
        a: &Attention,
        (x, shape): (&CudaSlice<f32>, Shape),
    ) -> Result<CudaSlice<f32>> {
        let positions = shape.0 * shape.1;
        let c = shape.2;
        let n = self.norm(s, (x, shape), &a.gamma)?;
        let (q, _) = self.conv(s, &a.q, (&n, shape), None)?;
        let (k, _) = self.conv(s, &a.k, (&n, shape), None)?;
        let (v, _) = self.conv(s, &a.v, (&n, shape), None)?;
        let scores = s.alloc_zeros::<f32>(positions * positions)?;
        let (p32, c32) = (u32::try_from(positions)?, u32::try_from(c)?);
        self.gemm(
            view(&k, s, 0, [p32, c32], [c as u64, 1])?,
            view(&q, s, 0, [p32, c32], [c as u64, 1])?,
            &scores,
            [p32, p32],
            false,
        )?;
        unsafe {
            s.launch_builder(&self.kernels.softmax)
                .arg(&ptr(&scores, s))
                .arg(&p32)
                .arg(&p32)
                .arg(&(positions as u64))
                .launch(LaunchConfig {
                    grid_dim: (p32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let vt = s.alloc_zeros::<f32>(positions * c)?;
        unsafe {
            s.launch_builder(&self.kernels.transpose)
                .arg(&ptr(&v, s))
                .arg(&ptr(&vt, s))
                .arg(&(positions as i64))
                .arg(&(c as i64))
                .launch(flat(positions * c))?;
        }
        let o = s.alloc_zeros::<f32>(positions * c)?;
        self.gemm(
            view(&vt, s, 0, [c32, p32], [positions as u64, 1])?,
            view(&scores, s, 0, [p32, p32], [positions as u64, 1])?,
            &o,
            [p32, c32],
            false,
        )?;
        Ok(self.conv(s, &a.proj, (&o, shape), Some(x))?.0)
    }

    fn gemm(
        &self,
        weight: super::contracts::Tensor<f32, 2>,
        x: super::contracts::Tensor<f32, 2>,
        y: &CudaSlice<f32>,
        [rows, cols]: [u32; 2],
        conv: bool,
    ) -> Result<()> {
        let s = &self.device.stream;
        let mut y = TensorMut(view(y, s, 0, [rows, cols], [u64::from(cols), 1])?);
        if conv && self.tf32 {
            self.blas.linear_f32_tf32(weight, x, &mut y)
        } else {
            self.blas.linear_f32(weight, x, &mut y)
        }
    }

    /// `x / max(||x||, 1e-12) * gamma * sqrt(c)` per position.
    fn norm(
        &self,
        s: &Arc<CudaStream>,
        (x, shape): (&CudaSlice<f32>, Shape),
        gamma: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>> {
        let rows = shape.0 * shape.1;
        let y = s.alloc_zeros::<f32>(rows * shape.2)?;
        unsafe {
            s.launch_builder(&self.kernels.norm)
                .arg(&ptr(x, s))
                .arg(&ptr(gamma, s))
                .arg(&ptr(&y, s))
                .arg(&i32::try_from(rows)?)
                .arg(&1i32)
                .arg(&i32::try_from(shape.2)?)
                .arg(&(shape.2 as f32).sqrt())
                .arg(&1e-12f32)
                .arg(&0i32)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(y)
    }

    fn silu(&self, s: &Arc<CudaStream>, x: &CudaSlice<f32>) -> Result<()> {
        unsafe {
            s.launch_builder(&self.kernels.silu)
                .arg(&ptr(x, s))
                .arg(&(x.len() as i64))
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(x.len().div_ceil(256))?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// `x += y` through `bias_residual_f32` with a zero bias.
    fn add(&self, s: &Arc<CudaStream>, x: &CudaSlice<f32>, y: &CudaSlice<f32>) -> Result<()> {
        let channels = 1u32;
        let zero = s.alloc_zeros::<f32>(1)?;
        unsafe {
            s.launch_builder(&self.kernels.bias)
                .arg(&ptr(x, s))
                .arg(&ptr(&zero, s))
                .arg(&ptr(y, s))
                .arg(&(x.len() as u64))
                .arg(&channels)
                .arg(&1u64)
                .launch(flat(x.len()))?;
        }
        Ok(())
    }

    /// `conv(x) + bias (+ residual)`: im2col (except 1x1 stride 1) and one GEMM.
    fn conv(
        &self,
        s: &Arc<CudaStream>,
        c: &Conv,
        (x, (h, w, channels)): (&CudaSlice<f32>, Shape),
        residual: Option<&CudaSlice<f32>>,
    ) -> Result<(CudaSlice<f32>, Shape)> {
        ensure!(
            channels == c.input,
            "conv input {channels} channels, weight {}",
            c.input
        );
        let (oh, ow) = if c.stride == 1 {
            (h, w)
        } else {
            ensure!(
                c.stride == 2 && c.pad == 0 && h.is_multiple_of(2) && w.is_multiple_of(2),
                "stride-{} conv over {h}x{w}",
                c.stride
            );
            (h / 2, w / 2)
        };
        let positions = oh * ow;
        let k = c.input * c.k * c.k;
        let a = if c.k == 1 && c.stride == 1 {
            None
        } else {
            let columns = s.alloc_zeros::<f32>(positions * k)?;
            unsafe {
                s.launch_builder(&self.kernels.im2col)
                    .arg(&ptr(x, s))
                    .arg(&ptr(&columns, s))
                    .arg(&u32::try_from(channels)?)
                    .arg(&u32::try_from(h)?)
                    .arg(&u32::try_from(w)?)
                    .arg(&u32::try_from(ow)?)
                    .arg(&u32::try_from(c.k)?)
                    .arg(&u32::try_from(c.stride)?)
                    .arg(&u32::try_from(c.pad)?)
                    .arg(&0u64)
                    .arg(&u32::try_from(positions)?)
                    .launch(flat(positions * k))?;
            }
            Some(columns)
        };
        let y = s.alloc_zeros::<f32>(positions * c.out)?;
        let (p32, k32, o32) = (
            u32::try_from(positions)?,
            u32::try_from(k)?,
            u32::try_from(c.out)?,
        );
        self.gemm(
            view(&c.weight, s, 0, [o32, k32], [k as u64, 1])?,
            view(a.as_ref().unwrap_or(x), s, 0, [p32, k32], [k as u64, 1])?,
            &y,
            [p32, o32],
            true,
        )?;
        let residual = residual.map_or(0, |r| ptr(r, s));
        unsafe {
            s.launch_builder(&self.kernels.bias)
                .arg(&ptr(&y, s))
                .arg(&ptr(&c.bias, s))
                .arg(&residual)
                .arg(&((positions * c.out) as u64))
                .arg(&o32)
                .arg(&1u64)
                .launch(flat(positions * c.out))?;
        }
        Ok((y, (oh, ow, c.out)))
    }
}

#[cfg(test)]
mod tests {
    use super::ImageEncoder;
    use anyhow::{Context, Result, ensure};
    use safetensors::{Dtype, SafeTensors};

    /// Latent `rel_l2` limit: 2 × the publisher encoder's TF32-on vs TF32-off floor (4.2766e-4) at
    /// 256x448.
    const ENCODE_LIMIT: f64 = 8.56e-4;

    fn values(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<f64>> {
        let t = tensors.tensor(name)?;
        Ok(match t.dtype() {
            Dtype::F32 => t
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect(),
            Dtype::F64 => t
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect(),
            other => anyhow::bail!("fixture tensor {name} has dtype {other:?}"),
        })
    }

    fn rel_l2(candidate: &[f64], reference: &[f64]) -> f64 {
        let (diff, norm) = candidate
            .iter()
            .zip(reference)
            .fold((0.0, 0.0), |(d, n), (&c, &r)| {
                (d + (c - r) * (c - r), n + r * r)
            });
        (diff / norm).sqrt()
    }

    /// The Wan2.2 encoder's normalised latent mean of the publisher's 256x448 BF16 image stays within
    /// the limit of the publisher's TF32-off latent. Control: the normalised log-variance half
    /// exceeds it.
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_WAN_VAE (the vae directory), FF_MAGI2_WAN_ENCODE (encode-cuda-tf32-off.safetensors)"]
    fn encoder_matches_the_publisher_latent() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let var = |key: &str| std::env::var_os(key).with_context(|| format!("{key} missing"));
        let bytes = std::fs::read(var("FF_MAGI2_WAN_ENCODE")?)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let shape = tensors.tensor("image")?.shape().to_vec();
        ensure!(
            shape.len() == 5 && shape[..3] == [1, 3, 1],
            "RUNNER_FAIL image shape {shape:?}"
        );
        let (height, width) = (shape[3], shape[4]);
        let pixels: Vec<f32> = values(&tensors, "image")?
            .iter()
            .map(|&v| v as f32)
            .collect();
        let runtime = std::env::temp_dir().join(format!("ff-magi2-encode-{}", std::process::id()));
        std::fs::create_dir(&runtime)?;
        let encoded = (|| {
            ImageEncoder::open(std::path::Path::new(&var("FF_MAGI2_WAN_VAE")?), 0, &runtime)?
                .encode(&pixels, (height, width))
        })();
        std::fs::remove_dir_all(&runtime)?;
        let candidate: Vec<f64> = encoded?.iter().map(|&v| f64::from(v)).collect();
        let reference = values(&tensors, "latent")?;
        ensure!(
            candidate.len() == reference.len(),
            "latent holds {} values, not {}",
            candidate.len(),
            reference.len()
        );
        let rel = rel_l2(&candidate, &reference);
        let control = rel_l2(&candidate, &values(&tensors, "latent_log_var")?);
        let pass = rel <= ENCODE_LIMIT && control > ENCODE_LIMIT;
        println!(
            "MAGI2_WAN_ENCODE rel_l2={rel:.4e} limit={ENCODE_LIMIT:.4e} control_log_var={control:.4e} {}",
            if pass { "PASS" } else { "FAIL" }
        );
        ensure!(
            pass,
            "the encoded latent exceeds its limit or the log-variance control stays within it"
        );
        Ok(())
    }
}
