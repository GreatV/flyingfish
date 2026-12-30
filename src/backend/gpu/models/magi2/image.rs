//! MAGI-2 image/video encoder: the Wan2.2 VAE encoder (model definition) on CUDA in F32,
//! channels-last `[t, h, w, c]`. Convolution products are TF32 from sm80 (`cudnn.allow_tf32`), F32
//! below; attention matmuls are F32 (`cuda.matmul.allow_tf32` off). Multi-frame video runs causal
//! chunks (`1 + 4 + ...`) with per-call 2-frame device feature caches.
use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::backend::setup::DeviceArchitecture;
use crate::format::checkpoint::MappedCheckpoint;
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

/// 2D/3D conv: F32 weight `[out, in * kt * k * k]`, bias `[out]`, `spec = [out, in, kt, k, st, ss]`.
struct Conv {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    spec: [usize; 6],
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
    time_conv: Option<Conv>,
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
    im2col3d: CudaFunction,
    avg_down: CudaFunction,
    norm: CudaFunction,
    silu: CudaFunction,
    bias: CudaFunction,
    softmax: CudaFunction,
    transpose: CudaFunction,
}

/// Cap on the single reusable im2col column buffer allocated per `encode_frames` call.
const COL_CAP_BYTES: usize = 256 << 20;

/// `[t, h, w, c]` activation geometry.
type Shape = (usize, usize, usize, usize);
/// Per-call causal conv feature caches, next slot index, save flag, and reusable im2col buffer.
type Cache = (
    Vec<Option<(CudaSlice<f32>, usize)>>,
    usize,
    bool,
    CudaSlice<f32>,
);

// Mapped encoder weights and both copies of the largest F32 3x3x3 convolution.
pub(super) const ENCODER_LOAD_HOST: usize = (608 << 20) + 2 * 27 * (4 * DIM) * (4 * DIM) * 4;

/// Peak device bytes of `ImageEncoder` for `chunk_t` frames (`1` image, `4` video) at
/// `height x width`: exact F32 weights + cuBLAS (`608 MiB`: `149.6M` floats = `570.7 MiB` plus
/// workspace), capped reusable im2col buffer (`<= 256 MiB`), `4x` simultaneously live stage-0
/// activations (`inp`, `x`, `n2`, `y`) plus `1x` pool slack (`20 * chunk_t * area * DIM`), and
/// for multi-frame chunks the 2-frame causal caches across all 24 slots (`area * (96 + 61 * DIM)`).
pub(crate) fn encoder_peak_bytes(chunk_t: usize, height: usize, width: usize) -> usize {
    let r = |b: usize| b.next_multiple_of(2 << 20);
    let area = (height / 2) * (width / 2);
    let col = r((36 * chunk_t * area * DIM).min(COL_CAP_BYTES));
    let caches = if chunk_t > 1 {
        r(area * (96 + 61 * DIM))
    } else {
        0
    };
    (608 << 20) + col + r(20 * chunk_t * area * DIM) + caches
}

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

    /// Loads `name.weight` (`spec = [out, in, kt, k, st, ss]`) and `name.bias` in F32. For
    /// `kt > 1`, permutes `[out, in, kt, k, k]` to `[kt, out, in, k, k]` so each temporal tap is
    /// a contiguous `[out, in * k * k]` matrix without duplicating weights on device.
    fn conv(&mut self, s: &Arc<CudaStream>, name: &str, spec: [usize; 6]) -> Result<Conv> {
        let [out, inp, kt, k, _, _] = spec;
        let raw = self.values(&format!("{name}.weight"), out * inp * kt.max(1) * k * k)?;
        let w = if kt <= 1 {
            raw
        } else {
            let mut permuted = vec![0f32; raw.len()];
            let spatial = k * k;
            for o in 0..out {
                for ic in 0..inp {
                    for dt in 0..kt {
                        let src = ((o * inp + ic) * kt + dt) * spatial;
                        let dst = ((dt * out + o) * inp + ic) * spatial;
                        permuted[dst..dst + spatial].copy_from_slice(&raw[src..src + spatial]);
                    }
                }
            }
            permuted
        };
        let b = self.values(&format!("{name}.bias"), out)?;
        Ok(Conv {
            weight: s.clone_htod(&w)?,
            bias: s.clone_htod(&b)?,
            spec,
        })
    }

    fn res(&mut self, s: &Arc<CudaStream>, name: &str, (i, o): (usize, usize)) -> Result<Res> {
        Ok(Res {
            gamma1: s.clone_htod(&self.values(&format!("{name}.residual.0.gamma"), i)?)?,
            conv1: self.conv(s, &format!("{name}.residual.2"), [o, i, 3, 3, 1, 1])?,
            gamma2: s.clone_htod(&self.values(&format!("{name}.residual.3.gamma"), o)?)?,
            conv2: self.conv(s, &format!("{name}.residual.6"), [o, o, 3, 3, 1, 1])?,
            shortcut: (i != o)
                .then(|| self.conv(s, &format!("{name}.shortcut"), [o, i, 1, 1, 1, 1]))
                .transpose()?,
        })
    }
}

impl ImageEncoder {
    /// Loads the encoder from the publisher's `Wan2.2_VAE.pth` in `dir` onto device `ordinal`.
    pub fn open(dir: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        let device = Device::new(ordinal)?;
        let tf32 = matches!(device.info.arch, DeviceArchitecture::Cuda(sm) if sm >= 80);
        let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                false,
                "MAGI-2 image encoder".into(),
            )),
        )?;
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        let q38 = cubin::module(&device.ctx, "q38_common")?;
        let kernels = Kernels {
            im2col: vision.load_function("conv2d_im2col_f32")?,
            im2col3d: vision.load_function("conv3d_causal_im2col_f32")?,
            avg_down: vision.load_function("avg_down_3d_f32")?,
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
        let conv1 = l.conv(&s, "encoder.conv1", [DIM, 12, 3, 3, 1, 1])?;
        let mut downs = Vec::new();
        for b in 0..DIM_MULT.len() {
            let (inp, out, last) = (widths[b], widths[b + 1], b + 1 == DIM_MULT.len());
            let base = format!("encoder.downsamples.{b}.downsamples");
            let resnets = (0..RES_BLOCKS)
                .map(|r| {
                    let i = if r == 0 { inp } else { out };
                    l.res(&s, &format!("{base}.{r}"), (i, out))
                })
                .collect::<Result<Vec<_>>>()?;
            let (rs, spec_r, spec_t) = (
                format!("{base}.{RES_BLOCKS}"),
                [out, out, 0, 3, 1, 2],
                [out, out, 3, 1, 2, 1],
            );
            let resample = (!last)
                .then(|| l.conv(&s, &format!("{rs}.resample.1"), spec_r))
                .transpose()?;
            let time_conv = (!last && TEMPORAL_DOWN[b])
                .then(|| l.conv(&s, &format!("{rs}.time_conv"), spec_t))
                .transpose()?;
            downs.push(Down {
                resnets,
                resample,
                time_conv,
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
                spec: [top, top, 0, 1, 1, 1],
            })
        };
        let attention = Attention {
            gamma: s.clone_htod(&l.values("encoder.middle.1.norm.gamma", top)?)?,
            q: part(0, true)?,
            k: part(1, false)?,
            v: part(2, false)?,
            proj: l.conv(&s, "encoder.middle.1.proj", [top, top, 0, 1, 1, 1])?,
        };
        let middle = (
            l.res(&s, "encoder.middle.0", (top, top))?,
            attention,
            l.res(&s, "encoder.middle.2", (top, top))?,
        );
        let head_gamma = s.clone_htod(&l.values("encoder.head.0.gamma", top)?)?;
        let head = l.conv(&s, "encoder.head.2", [2 * Z_DIM, top, 3, 3, 1, 1])?;
        let moments = l.conv(&s, "conv1", [2 * Z_DIM, 2 * Z_DIM, 1, 1, 1, 1])?;
        let unread: Vec<String> = l
            .checkpoint
            .tensor_names()
            .filter(|n| !l.read.contains(*n))
            .filter(|n| !n.starts_with("decoder.") && !n.starts_with("conv2."))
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

    /// Encodes one image `[3, height, width]` to `[48, height / 16, width / 16]`.
    pub fn encode(&self, pixels: &[f32], (height, width): (usize, usize)) -> Result<Vec<f32>> {
        self.encode_frames(pixels, (1, height, width))
    }

    /// Encodes `frames` (`4k + 1`) video frames `[3, frames, height, width]` in causal chunks
    /// (`1 + 4 + ...`) to `[48, 1 + (frames - 1) / 4, height / 16, width / 16]`.
    pub fn encode_frames(
        &self,
        pixels: &[f32],
        (frames, height, width): (usize, usize, usize),
    ) -> Result<Vec<f32>> {
        ensure!(
            frames >= 1
                && (frames - 1).is_multiple_of(4)
                && height >= 16
                && width >= 16
                && height.is_multiple_of(16)
                && width.is_multiple_of(16)
                && pixels.len() == 3 * frames * height * width,
            "Wan2.2 encode_frames requires 4k+1 frames and 16-aligned dimensions, got {frames}x{height}x{width} ({} values)",
            pixels.len()
        );
        let ((h, w), (lh, lw)) = ((height / 2, width / 2), (height / 16, width / 16));
        let (chunks, plane, s) = (1 + (frames - 1) / 4, lh * lw, self.device.stream.clone());
        let col_elems = (if frames > 1 { 4 } else { 1 } * h * w * DIM * 9)
            .clamp(4 * DIM * 9, COL_CAP_BYTES / 4);
        let col_buf = s.alloc_zeros::<f32>(col_elems)?;
        let (mut out, mut cache) = (
            vec![0f32; Z_DIM * chunks * plane],
            ((0..24).map(|_| None).collect(), 0, false, col_buf),
        );
        for ci in 0..chunks {
            let (f0, ct) = (
                ci.saturating_sub(1) * 4 + usize::from(ci > 0),
                if ci == 0 { 1 } else { 4 },
            );
            let mut rows = vec![0f32; ct * h * w * 12];
            for p in 0..ct * h * w {
                let (ft, i, j) = (p / (h * w), (p / w) % h, p % w);
                for k in 0..12 {
                    let (c, r, q) = (k / 4, (k / 2) % 2, k % 2);
                    rows[p * 12 + k] =
                        pixels[((c * frames + f0 + ft) * height + 2 * i + q) * width + 2 * j + r];
                }
            }
            cache.1 = 0;
            cache.2 = ci + 1 < chunks;
            let x0 = s.clone_htod(&rows)?;
            let (mut x, mut shape) =
                self.causal_conv(&s, &self.conv1, (&x0, (ct, h, w, 12)), None, &mut cache)?;
            for down in &self.downs {
                let inp = (x.clone(), shape);
                for res in &down.resnets {
                    (x, shape) = self.res(&s, res, (&x, shape), &mut cache)?;
                }
                if let Some(rs) = &down.resample {
                    let (ft, (it, ih, iw, ic)) =
                        (if down.time_conv.is_some() { 2 } else { 1 }, inp.1);
                    let ot = (it + (ft - it % ft) % ft) / ft;
                    let y = s.alloc_zeros::<f32>(ot * (ih / 2) * (iw / 2) * shape.3)?;
                    let (pa, da) = (
                        [ptr(&inp.0, &s), ptr(&y, &s)],
                        [it, ih, iw, ic, shape.3, ft].map(|v| v as u32),
                    );
                    launch_ptrs(&s, &self.kernels.avg_down, &pa, &da, None, y.len())?;
                    (x, shape) = if let Some(tc) = &down.time_conv
                        && (ci > 0 || cache.2)
                    {
                        let r = self.conv((&s, &cache.3), rs, (&x, shape), None, None)?;
                        self.time_down(&s, tc, (&r.0, r.1), &y, &mut cache)?
                    } else {
                        self.conv((&s, &cache.3), rs, (&x, shape), None, Some(&y))?
                    };
                } else {
                    self.add(&s, &x, &inp.0)?;
                }
            }
            (x, shape) = self.res(&s, &self.middle.0, (&x, shape), &mut cache)?;
            x = self.attention((&s, &cache.3), &self.middle.1, (&x, shape))?;
            (x, shape) = self.res(&s, &self.middle.2, (&x, shape), &mut cache)?;
            let n = self.norm(&s, (&x, shape), &self.head_gamma)?;
            self.silu(&s, &n)?;
            drop(x);
            let (m, ms) = self.causal_conv(&s, &self.head, (&n, shape), None, &mut cache)?;
            drop(n);
            let (moments, _) = self.conv((&s, &cache.3), &self.moments, (&m, ms), None, None)?;
            ensure!(
                ms.0 == 1 && ms.1 == lh && ms.2 == lw,
                "unexpected chunk latent shape {ms:?}, expected (1, {lh}, {lw}, _)"
            );
            let host: Vec<f32> = s.clone_dtoh(&moments)?;
            for p in 0..plane {
                for c in 0..Z_DIM {
                    out[(c * chunks + ci) * plane + p] =
                        (host[p * 2 * Z_DIM + c] - MEAN[c]) * (1.0 / STD[c]);
                }
            }
        }
        Ok(out)
    }

    fn copy_frames(
        s: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        off: usize,
        n: usize,
    ) -> Result<CudaSlice<f32>> {
        let mut buf = s.alloc_zeros::<f32>(n)?;
        s.memcpy_dtod(&x.slice(off..off + n), &mut buf)?;
        Ok(buf)
    }

    fn causal_conv(
        &self,
        s: &Arc<CudaStream>,
        c: &Conv,
        (x, shape): (&CudaSlice<f32>, Shape),
        residual: Option<&CudaSlice<f32>>,
        cache: &mut Cache,
    ) -> Result<(CudaSlice<f32>, Shape)> {
        let (slot, fe, keep) = (cache.1, shape.1 * shape.2 * shape.3, shape.0.min(2));
        cache.1 += 1;
        let out = self.conv(
            (s, &cache.3),
            c,
            (x, shape),
            cache.0[slot].as_ref().map(|(b, t)| (b, *t)),
            residual,
        )?;
        if cache.2 {
            let next = if shape.0 < 2
                && let Some((pb, pt)) = cache.0[slot].as_ref()
            {
                let mut buf = s.alloc_zeros::<f32>(2 * fe)?;
                s.memcpy_dtod(&pb.slice((pt - 1) * fe..pt * fe), &mut buf.slice_mut(..fe))?;
                s.memcpy_dtod(&x.slice(..fe), &mut buf.slice_mut(fe..))?;
                (buf, 2)
            } else {
                cache.0[slot] = None;
                (
                    Self::copy_frames(s, x, (shape.0 - keep) * fe, keep * fe)?,
                    keep,
                )
            };
            cache.0[slot] = Some(next);
        } else {
            cache.0[slot] = None;
        }
        Ok(out)
    }

    fn time_down(
        &self,
        s: &Arc<CudaStream>,
        tc: &Conv,
        (x, shape): (&CudaSlice<f32>, Shape),
        shortcut: &CudaSlice<f32>,
        cache: &mut Cache,
    ) -> Result<(CudaSlice<f32>, Shape)> {
        let (slot, fe) = (cache.1, shape.1 * shape.2 * shape.3);
        cache.1 += 1;
        if let Some((pb, pt)) = cache.0[slot].as_ref() {
            let lp = Self::copy_frames(s, pb, (pt - 1) * fe, fe)?;
            let res = self.conv(
                (s, &cache.3),
                tc,
                (x, shape),
                Some((&lp, 1)),
                Some(shortcut),
            )?;
            drop(lp);
            cache.0[slot] = None;
            if cache.2 {
                cache.0[slot] = Some((Self::copy_frames(s, x, (shape.0 - 1) * fe, fe)?, 1));
            }
            Ok(res)
        } else {
            if cache.2 {
                cache.0[slot] = Some((x.clone(), shape.0));
            }
            let y = x.clone();
            self.add(s, &y, shortcut)?;
            Ok((y, shape))
        }
    }

    /// `conv(norm1 -> SiLU) -> norm2 -> SiLU -> conv`, plus `x` or the 1x1 shortcut of `x`.
    fn res(
        &self,
        s: &Arc<CudaStream>,
        res: &Res,
        (x, shape): (&CudaSlice<f32>, Shape),
        cache: &mut Cache,
    ) -> Result<(CudaSlice<f32>, Shape)> {
        let n1 = self.norm(s, (x, shape), &res.gamma1)?;
        self.silu(s, &n1)?;
        let (h, inner) = self.causal_conv(s, &res.conv1, (&n1, shape), None, cache)?;
        drop(n1);
        let n2 = self.norm(s, (&h, inner), &res.gamma2)?;
        self.silu(s, &n2)?;
        drop(h);
        let skip = match &res.shortcut {
            Some(sc) => Some(self.conv((s, &cache.3), sc, (x, shape), None, None)?.0),
            None => None,
        };
        let r = skip.as_ref().unwrap_or(x);
        self.causal_conv(s, &res.conv2, (&n2, inner), Some(r), cache)
    }

    /// Per-frame single-head attention over `h * w` positions.
    fn attention(
        &self,
        (s, col): (&Arc<CudaStream>, &CudaSlice<f32>),
        a: &Attention,
        (x, shape): (&CudaSlice<f32>, Shape),
    ) -> Result<CudaSlice<f32>> {
        let (t, h, w, c) = shape;
        let positions = h * w;
        let frame_elems = positions * c;
        let n = self.norm(s, (x, shape), &a.gamma)?;
        let (q, _) = self.conv((s, col), &a.q, (&n, shape), None, None)?;
        let (k, _) = self.conv((s, col), &a.k, (&n, shape), None, None)?;
        let (v, _) = self.conv((s, col), &a.v, (&n, shape), None, None)?;
        let o = s.alloc_zeros::<f32>(t * frame_elems)?;
        let scores = s.alloc_zeros::<f32>(positions * positions)?;
        let vt = s.alloc_zeros::<f32>(frame_elems)?;
        let (p32, c32) = (u32::try_from(positions)?, u32::try_from(c)?);
        for f in 0..t {
            let off = f * frame_elems;
            self.gemm(
                view(&k, s, off, [p32, c32], [c as u64, 1])?,
                view(&q, s, off, [p32, c32], [c as u64, 1])?,
                (&scores, 0),
                [p32, p32],
                false,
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
                s.launch_builder(&self.kernels.transpose)
                    .arg(&(ptr(&v, s) + (off * 4) as u64))
                    .arg(&ptr(&vt, s))
                    .arg(&(positions as i64))
                    .arg(&(c as i64))
                    .launch(flat(frame_elems))?;
            }
            self.gemm(
                view(&vt, s, 0, [c32, p32], [positions as u64, 1])?,
                view(&scores, s, 0, [p32, p32], [positions as u64, 1])?,
                (&o, off),
                [p32, c32],
                false,
                false,
            )?;
        }
        Ok(self.conv((s, col), &a.proj, (&o, shape), None, Some(x))?.0)
    }

    fn gemm(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<f32, 2>,
        x: crate::backend::gpu::contracts::Tensor<f32, 2>,
        (y, y_off): (&CudaSlice<f32>, usize),
        [rows, cols]: [u32; 2],
        conv: bool,
        accumulate: bool,
    ) -> Result<()> {
        let s = &self.device.stream;
        let mut y = TensorMut(view(y, s, y_off, [rows, cols], [u64::from(cols), 1])?);
        self.blas
            .linear_f32_accum(weight, x, &mut y, conv && self.tf32, accumulate)
    }

    /// `x / max(||x||, 1e-12) * gamma * sqrt(c)` per `(t, h, w)` position.
    fn norm(
        &self,
        s: &Arc<CudaStream>,
        (x, shape): (&CudaSlice<f32>, Shape),
        gamma: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>> {
        let rows = shape.0 * shape.1 * shape.2;
        let y = s.alloc_zeros::<f32>(rows * shape.3)?;
        unsafe {
            s.launch_builder(&self.kernels.norm)
                .arg(&ptr(x, s))
                .arg(&ptr(gamma, s))
                .arg(&ptr(&y, s))
                .arg(&i32::try_from(rows)?)
                .arg(&1i32)
                .arg(&i32::try_from(shape.3)?)
                .arg(&(shape.3 as f32).sqrt())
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
                .launch(flat(x.len()))?;
        }
        Ok(())
    }

    /// `x += y` through `bias_residual_f32` with a zero bias.
    fn add(&self, s: &Arc<CudaStream>, x: &CudaSlice<f32>, y: &CudaSlice<f32>) -> Result<()> {
        let zero = s.alloc_zeros::<f32>(1)?;
        unsafe {
            s.launch_builder(&self.kernels.bias)
                .arg(&ptr(x, s))
                .arg(&ptr(&zero, s))
                .arg(&ptr(y, s))
                .arg(&(x.len() as u64))
                .arg(&1u32)
                .arg(&1u64)
                .launch(flat(x.len()))?;
        }
        Ok(())
    }

    /// `conv(x) + bias (+ residual)`: 1x1 pointwise, striped 2D im2col (`kt <= 1` or single-frame
    /// uncached), or striped single-tap causal 3D im2col (`kt > 1`), reusing the caller's `col`
    /// buffer across all convolutions.
    fn conv(
        &self,
        (s, col): (&Arc<CudaStream>, &CudaSlice<f32>),
        c: &Conv,
        (x, (t, h, w, ch)): (&CudaSlice<f32>, Shape),
        cache: Option<(&CudaSlice<f32>, usize)>,
        residual: Option<&CudaSlice<f32>>,
    ) -> Result<(CudaSlice<f32>, Shape)> {
        let [out, inp, kt, ks, st, ss] = c.spec;
        let (pt, ps, tc) = (
            usize::from(kt == 3 && st == 1),
            usize::from(ks == 3 && ss == 1),
            cache.map_or(0, |(_, n)| n),
        );
        ensure!(ch == inp, "conv input {ch} != {inp}");
        let (oh, ow) = if ss == 1 {
            (h, w)
        } else {
            ensure!(
                ss == 2 && ps == 0 && h.is_multiple_of(2) && w.is_multiple_of(2),
                "stride-{ss} over {h}x{w}"
            );
            (h / 2, w / 2)
        };
        let ot = if st == 1 {
            t
        } else {
            ensure!(
                st == 2 && pt == 0 && t + tc >= kt,
                "stride_t={st} over t={t} cache={tc}"
            );
            (t + tc - kt) / st + 1
        };
        let (positions, k2) = (ot * oh * ow, inp * ks * ks);
        let (y, p32, k32, o32) = (
            s.alloc_zeros::<f32>(positions * out)?,
            u32::try_from(positions)?,
            u32::try_from(k2)?,
            u32::try_from(out)?,
        );
        let last_tap_only = kt > 1 && st == 1 && t == 1 && cache.is_none();
        let strip = col.len() / k2;
        if kt <= 1 || last_tap_only {
            let tap = if last_tap_only { kt - 1 } else { 0 };
            let wv = view(&c.weight, s, tap * out * k2, [o32, k32], [k2 as u64, 1])?;
            if ks == 1 && ss == 1 {
                self.gemm(
                    wv,
                    view(x, s, 0, [p32, k32], [k2 as u64, 1])?,
                    (&y, 0),
                    [p32, o32],
                    true,
                    false,
                )?;
            } else {
                ensure!(strip > 0, "im2col buffer too small for row width {k2}");
                let (fp, d) = (oh * ow, [ch, h, w, ow, ks, ss, ps].map(|v| v as u32));
                for f in 0..t {
                    let pa = [ptr(x, s) + (f * h * w * ch * 4) as u64, ptr(col, s)];
                    let mut r0 = 0usize;
                    while r0 < fp {
                        let rn = (fp - r0).min(strip);
                        let rn32 = u32::try_from(rn)?;
                        let n = rn * k2;
                        launch_ptrs(s, &self.kernels.im2col, &pa, &d, Some((r0 as u64, rn32)), n)?;
                        self.gemm(
                            wv,
                            view(col, s, 0, [rn32, k32], [k2 as u64, 1])?,
                            (&y, (f * fp + r0) * out),
                            [rn32, o32],
                            true,
                            false,
                        )?;
                        r0 += rn;
                    }
                }
            }
        } else {
            ensure!(strip > 0, "im2col buffer too small for row width {k2}");
            let pa = [ptr(x, s), cache.map_or(0, |(b, _)| ptr(b, s)), ptr(col, s)];
            let zfront = (2 * pt).saturating_sub(tc);
            let mut r0 = 0usize;
            while r0 < positions {
                let rn = (positions - r0).min(strip);
                let rn32 = u32::try_from(rn)?;
                let mut written = false;
                for dt in 0..kt {
                    if (ot - 1) * st + dt < zfront {
                        continue;
                    }
                    let d = [ch, t, tc, h, w, ks, st, pt, ps, dt].map(|v| v as u32);
                    launch_ptrs(
                        s,
                        &self.kernels.im2col3d,
                        &pa,
                        &d,
                        Some((r0 as u64, rn32)),
                        rn * k2,
                    )?;
                    self.gemm(
                        view(&c.weight, s, dt * out * k2, [o32, k32], [k2 as u64, 1])?,
                        view(col, s, 0, [rn32, k32], [k2 as u64, 1])?,
                        (&y, r0 * out),
                        [rn32, o32],
                        true,
                        written,
                    )?;
                    written = true;
                }
                r0 += rn;
            }
        }
        let res = residual.map_or(0, |r| ptr(r, s));
        unsafe {
            s.launch_builder(&self.kernels.bias)
                .arg(&ptr(&y, s))
                .arg(&ptr(&c.bias, s))
                .arg(&res)
                .arg(&((positions * out) as u64))
                .arg(&o32)
                .arg(&1u64)
                .launch(flat(positions * out))?;
        }
        Ok((y, (ot, oh, ow, out)))
    }
}

fn launch_ptrs(
    s: &Arc<CudaStream>,
    f: &CudaFunction,
    ptrs: &[u64],
    dims: &[u32],
    tail: Option<(u64, u32)>,
    n: usize,
) -> Result<()> {
    let (first, count) = tail.unwrap_or((0, 0));
    unsafe {
        let mut b = s.launch_builder(f);
        for p in ptrs {
            b.arg(p);
        }
        for d in dims {
            b.arg(d);
        }
        if tail.is_some() {
            b.arg(&first).arg(&count);
        }
        b.launch(flat(n))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
