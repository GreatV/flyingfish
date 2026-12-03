//! MAGI-2-preview video decoder: the TurboVAED student decoder (inference/model/turbo_vaed.py at
//! f68a0f9b, model definition) on CUDA in BF16 as the publisher runs it, activations channels-last
//! `[frames, height, width, channels]`, with its sliding-window decode.
use super::Device;
use super::blas::Blas;
use super::contracts::{TensorMut, view};
use super::copy::dtod_raw;
use super::cubin;
use super::engine_magi2::as_f16;
use super::ops::flat;
use crate::backend::gpu::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::checkpoint::MappedCheckpoint;
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::Value;
use std::{collections::BTreeSet, path::Path, rc::Rc, sync::Arc};

/// `TurboVAED.mean` (turbo_vaed.py), per latent channel.
const MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813,
    0.0891, 0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108,
    -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313,
    -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944,
    0.3573, -0.0548, -0.1681, -0.0667,
];
/// `TurboVAED.std` (turbo_vaed.py), per latent channel.
const STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];
/// RMSNorm epsilon of `norm1`, `norm2` and the final norm; `norm3` uses `resnet_norm_eps`.
const NORM_EPS: f32 = 1e-8;
/// Activations alive at once in a res block: the residual, the normed input, the conv output and
/// the conv's time-padded input.
const LIVE: usize = 4;
/// im2col staging cap in BF16 values.
const COLUMNS: usize = 64 << 20;
const PREFIX: &str = "module.decoder";

fn ptr<T>(slice: &CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    slice.device_ptr(s).0
}

/// Conv with BF16 weight `[out, input * kt * k * k]`; `kt = 3` pads time by edge replication.
struct Conv {
    weight: CudaSlice<bf16>,
    bias: CudaSlice<bf16>,
    out: usize,
    input: usize,
    kt: usize,
    k: usize,
}

struct Res {
    conv1: Conv,
    conv2: Conv,
    shortcut: Option<Conv>,
    relu: bool,
}

struct Up {
    conv_in: Option<Res>,
    time_conv: Option<Conv>,
    resample: Option<Conv>,
    resnets: Vec<Res>,
}

struct Kernels {
    im2col: CudaFunction,
    bias: CudaFunction,
    relu: CudaFunction,
    silu: CudaFunction,
    norm: CudaFunction,
    unfold: CudaFunction,
    upsample: CudaFunction,
    unpatchify: CudaFunction,
}

/// Activation geometry `(frames, height, width, channels)` of a channels-last buffer.
type Shape = (usize, usize, usize, usize);

pub struct VideoDecoder {
    device: Device,
    blas: Blas,
    kernels: Kernels,
    conv_in: Conv,
    mid: Vec<Res>,
    ups: Vec<Up>,
    conv_out: Conv,
    /// Zeros: `rms_norm_offset_f32w` scales by `w + 1`.
    unit: CudaSlice<f32>,
    patch: usize,
    first_chunk: usize,
    /// Pixel frames per latent frame; the window overlap.
    overlap: usize,
    step: usize,
    norm3_eps: f32,
    out_channels: usize,
    /// 16-bit storage is FP16 (CUDA below sm80): BF16 weights and activations are held as FP16.
    half: bool,
    /// Modules whose FP16 stores are checked around a decode when `half`.
    faults: Vec<(&'static str, Arc<CudaModule>)>,
}

struct Loader {
    checkpoint: MappedCheckpoint,
    read: BTreeSet<String>,
    half: bool,
}

impl Loader {
    fn bf16(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        elements: usize,
    ) -> Result<CudaSlice<bf16>> {
        let full = format!("{PREFIX}.{name}");
        let tensor = self.checkpoint.tensor(&full)?;
        let bytes = tensor.data();
        ensure!(
            bytes.len() == 4 * elements,
            "{full} holds {} bytes, expected {elements} F32 values",
            bytes.len()
        );
        let mut values: Vec<bf16> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| bf16::from_f32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect();
        if self.half {
            crate::tensors::bf16_table_to_runtime_half(&full, &mut values)?;
        }
        self.read.insert(full);
        Ok(s.clone_htod(&values)?)
    }

    fn conv(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        (out, input, kt, k): (usize, usize, usize, usize),
    ) -> Result<Conv> {
        Ok(Conv {
            weight: self.bf16(s, &format!("{name}.weight"), out * input * kt * k * k)?,
            bias: self.bf16(s, &format!("{name}.bias"), out)?,
            out,
            input,
            kt,
            k,
        })
    }

    fn res(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        (input, out): (usize, usize),
        relu: bool,
    ) -> Result<Res> {
        Ok(Res {
            conv1: self.conv(s, &format!("{name}.conv1.conv"), (out, input, 3, 3))?,
            conv2: self.conv(s, &format!("{name}.conv2.conv"), (out, out, 3, 3))?,
            shortcut: if input != out {
                Some(self.conv(s, &format!("{name}.conv_shortcut.conv"), (out, input, 1, 1))?)
            } else {
                None
            },
            relu,
        })
    }
}

fn list<T>(config: &Value, key: &str, f: impl Fn(&Value) -> Option<T>) -> Result<Vec<T>> {
    config
        .get(key)
        .and_then(Value::as_array)
        .with_context(|| format!("TurboVAED config {key} missing"))?
        .iter()
        .map(|v| f(v).with_context(|| format!("TurboVAED config {key} entry")))
        .collect()
}

impl VideoDecoder {
    /// Loads the decoder from the publisher's `turbo_vae` directory: the config JSON `config` and
    /// `checkpoint.ckpt` (`ema_state_dict`), onto device `ordinal`.
    pub fn open(dir: &Path, config: &str, ordinal: usize, runtime: &Path) -> Result<Self> {
        let path = dir.join(config);
        let c: Value = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("read {}", path.display()))?,
        )?;
        let number = |key: &str| {
            c.get(key)
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .with_context(|| format!("TurboVAED config {key}"))
        };
        for (key, expected) in [
            ("decoder_causal", Value::from(false)),
            ("use_unpatchify", true.into()),
            ("patch_size_t", 1.into()),
        ] {
            ensure!(
                c.get(key) == Some(&expected),
                "TurboVAED config {key} is not {expected}"
            );
        }
        ensure!(
            list(&c, "decoder_is_dw_conv", Value::as_bool)?
                .iter()
                .all(|&dw| !dw),
            "depthwise-separable decoder convs are not implemented"
        );
        let mut channels = list(&c, "decoder_block_out_channels", |v| {
            v.as_u64().map(|n| n as usize)
        })?;
        let mut layers = list(&c, "decoder_layers_per_block", |v| {
            v.as_u64().map(|n| n as usize)
        })?;
        let mut scaling = list(&c, "decoder_spatio_temporal_scaling", Value::as_bool)?;
        let mut spatio_only = list(&c, "decoder_spatio_only", Value::as_bool)?;
        channels.reverse();
        layers.reverse();
        scaling.reverse();
        spatio_only.reverse();
        ensure!(
            layers.len() == channels.len() + 1
                && scaling.len() == channels.len()
                && spatio_only.len() == channels.len(),
            "TurboVAED block lists differ in length"
        );
        let (latent, out_channels, patch) = (
            number("latent_channels")?,
            number("out_channels")?,
            number("patch_size")?,
        );
        ensure!(latent == MEAN.len(), "TurboVAED latent_channels {latent}");
        let norm3_eps = c
            .get("resnet_norm_eps")
            .and_then(Value::as_f64)
            .context("resnet_norm_eps")? as f32;
        let device = Device::new(ordinal)?;
        let ops = super::ops::Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(super::closure::Closure::new(
                false,
                "MAGI-2 video decoder".into(),
            )),
        )?;
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        let act = cubin::module(&device.ctx, "act")?;
        let norm = cubin::module(&device.ctx, "norm")?;
        let half = device.info.arch.fp16_stored_half();
        let kernels = Kernels {
            im2col: vision.load_function("conv3d_im2col_kt_bf16")?,
            bias: vision.load_function("bias_residual_f32_to_bf16")?,
            relu: vision.load_function("relu_bf16")?,
            silu: act.load_function("silu_bf16")?,
            norm: norm.load_function("rms_norm_offset_f32w")?,
            unfold: vision.load_function("time_unfold_bf16")?,
            upsample: vision.load_function("upsample_nearest2_bf16")?,
            unpatchify: vision.load_function("unpatchify_width_major_bf16")?,
        };
        let s = device.stream.clone();
        let mut l = Loader {
            checkpoint: MappedCheckpoint::open_training_state(
                dir,
                "checkpoint.ckpt",
                "ema_state_dict",
            )?,
            read: BTreeSet::new(),
            half,
        };
        let conv_in = l.conv(&s, "conv_in.conv", (channels[0], latent, 3, 3))?;
        let mid = (0..layers[0])
            .map(|i| {
                l.res(
                    &s,
                    &format!("mid_block.resnets.{i}"),
                    (channels[0], channels[0]),
                    false,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut ups = Vec::new();
        for (i, &out) in channels.iter().enumerate() {
            let input = channels[i.saturating_sub(1)];
            let base = format!("up_blocks.{i}");
            let conv_in = if input != out {
                Some(l.res(&s, &format!("{base}.conv_in"), (input, out), false)?)
            } else {
                None
            };
            let (time_conv, resample) = if scaling[i] {
                let up = format!("{base}.upsamplers.0");
                let time = if spatio_only[i] {
                    None
                } else {
                    Some(l.conv(&s, &format!("{up}.time_conv.conv"), (2 * out, out, 3, 1))?)
                };
                (
                    time,
                    Some(l.conv(&s, &format!("{up}.resample.1"), (out, out, 1, 3))?),
                )
            } else {
                (None, None)
            };
            let resnets = (0..layers[i + 1])
                .map(|r| l.res(&s, &format!("{base}.resnets.{r}"), (out, out), scaling[i]))
                .collect::<Result<Vec<_>>>()?;
            ups.push(Up {
                conv_in,
                time_conv,
                resample,
                resnets,
            });
        }
        let last = *channels.last().context("TurboVAED channels")?;
        let conv_out = l.conv(
            &s,
            "conv_out.conv",
            (out_channels * patch * patch, last, 3, 3),
        )?;
        let names: BTreeSet<String> = l.checkpoint.tensor_names().cloned().collect();
        let unread: Vec<&String> = names.difference(&l.read).collect();
        ensure!(
            unread
                .iter()
                .all(|n| n.starts_with("module.aligned_feature_projection_heads.")),
            "TurboVAED EMA state holds unread decoder tensors: {unread:?}"
        );
        Ok(Self {
            unit: s.clone_htod(&vec![0f32; channels[0].max(out_channels * patch * patch)])?,
            device,
            blas,
            kernels,
            conv_in,
            mid,
            ups,
            conv_out,
            patch,
            first_chunk: number("first_chunk_size")?,
            overlap: number("temporal_compression_ratio")?,
            step: number("step_size")?,
            norm3_eps,
            out_channels,
            half,
            faults: vec![("vision_ops", vision), ("act", act), ("norm", norm)],
        })
    }
}

impl VideoDecoder {
    /// Decodes `latent` `[48, T, h, w]` (F32, as the sampler holds it) to BF16-valued F32 frames
    /// `[out_channels, 4T - 3, 16h, 16w]`: the latent rounded to BF16, denormalised
    /// `z / (1 / std) + mean` in F32 and rounded to BF16, padded by repeating its last frame to
    /// `first_chunk + k * step`, decoded in windows (one context latent each side, `overlap`
    /// pixel frames cut at inner edges) and trimmed by the padding's frames.
    pub fn decode(
        &self,
        latent: &[f32],
        (frames, height, width): (usize, usize, usize),
    ) -> Result<Vec<f32>> {
        let c = MEAN.len();
        for (_, module) in &self.faults {
            super::cubin::prepare_fp16_store_at(self.half, &self.device.stream, module)?;
        }
        let plane = height * width;
        ensure!(
            frames >= 1 && latent.len() == c * frames * plane,
            "video latent holds {} values for [{c}, {frames}, {height}, {width}]",
            latent.len()
        );
        let pad = if frames < self.first_chunk {
            self.first_chunk - frames
        } else {
            (self.step - (frames - self.first_chunk) % self.step) % self.step
        };
        let padded = frames + pad;
        let z = |ch: usize, t: usize, p: usize| -> bf16 {
            let v = bf16::from_f32(latent[(ch * frames + t.min(frames - 1)) * plane + p]).to_f32();
            bf16::from_f32(v / (1.0 / STD[ch]) + MEAN[ch])
        };
        let mut windows = Vec::new();
        if padded == self.first_chunk {
            windows.push((0, padded, true, 0, 0));
        } else {
            windows.push((0, self.first_chunk + 1, true, 0, self.overlap));
            let mut i = self.first_chunk;
            while i < padded {
                let last = i + self.step >= padded;
                let right = if last {
                    i + self.step
                } else {
                    i + self.step + 1
                };
                windows.push((
                    i - 1,
                    right,
                    false,
                    self.overlap,
                    if last { 0 } else { self.overlap },
                ));
                i += self.step;
            }
        }
        let longest = windows.iter().map(|w| w.1 - w.0).max().unwrap_or(0);
        let tiles = self.tiles(longest, height, width)?;
        let mut parts: Vec<(Vec<f32>, usize, usize, std::ops::Range<usize>)> = Vec::new();
        for &(left, right, first, head, tail) in &windows {
            let len = right - left;
            let mut rows = vec![bf16::ZERO; len * plane * c];
            for t in 0..len {
                for p in 0..plane {
                    for ch in 0..c {
                        rows[(t * plane + p) * c + ch] = z(ch, left + t, p);
                    }
                }
            }
            if self.half {
                crate::tensors::bf16_table_to_runtime_half("MAGI-2 video latent", &mut rows)?;
            }
            let (pixels, f, area) =
                self.tiled_window(&rows, (len, height, width, c), (first, tiles, self.halo()))?;
            parts.push((pixels, f, area, head..f - tail));
        }
        let keep = 4 * frames - 3;
        let area = parts.first().map(|p| p.2).context("no decode window")?;
        let mut out = vec![0f32; self.out_channels * keep * area];
        let mut frame = 0usize;
        for (pixels, f, area, range) in &parts {
            let (f, area) = (*f, *area);
            for t in range.clone() {
                if frame == keep {
                    break;
                }
                for ch in 0..self.out_channels {
                    let src = (ch * f + t) * area;
                    let dst = (ch * keep + frame) * area;
                    out[dst..dst + area].copy_from_slice(&pixels[src..src + area]);
                }
                frame += 1;
            }
        }
        ensure!(
            frame == keep,
            "decode windows yield {frame} frames, expected {keep}"
        );
        for (name, module) in &self.faults {
            super::cubin::finish_fp16_store_at(
                self.half,
                &self.device.stream,
                module,
                &format!("MAGI-2 video decoder {name} output"),
            )?;
        }
        Ok(out)
    }

    /// One decoder pass over channels-last BF16 `rows` of shape `shape`; returns F32 pixels
    /// `[out_channels, frames, 16h, 16w]` and their shape.
    /// Latent pixels each side a spatial tile reads beyond its interior: per resolution level, the
    /// spatial radii of its convs summed, divided by the level's scale (2 per resample) rounded up.
    fn halo(&self) -> usize {
        let radius = |c: &Conv| c.k / 2;
        let res = |r: &Res| radius(&r.conv1) + radius(&r.conv2);
        let mut levels = vec![radius(&self.conv_in) + self.mid.iter().map(res).sum::<usize>()];
        for up in &self.ups {
            let mut current = levels.pop().unwrap_or(0) + up.conv_in.as_ref().map_or(0, res);
            if let Some(resample) = &up.resample {
                levels.push(current);
                current = radius(resample);
            }
            levels.push(current + up.resnets.iter().map(res).sum::<usize>());
        }
        let last = levels.pop().unwrap_or(0) + radius(&self.conv_out);
        levels.push(last);
        levels
            .iter()
            .enumerate()
            .map(|(level, &r)| r.div_ceil(1 << level))
            .sum()
    }

    /// Bytes of the largest activation a window of `frames` latent frames over `area` latent
    /// positions holds: per block, frames (doubled by a time conv) x area (x4 per resample) x the
    /// block's widest channel count x 2 bytes.
    fn largest_activation(&self, frames: usize, area: usize) -> usize {
        let (mut f, mut a) = (frames, area);
        let mut largest = f * a * self.conv_in.out * 2;
        for up in &self.ups {
            if let Some(r) = &up.conv_in {
                largest = largest.max(f * a * r.conv1.out.max(r.conv2.out) * 2);
            }
            if let Some(time) = &up.time_conv {
                largest = largest.max(f * a * time.out * 2);
                f *= 2;
            }
            if up.resample.is_some() {
                a *= 4;
            }
            for r in &up.resnets {
                largest = largest.max(f * a * r.conv1.out.max(r.conv2.out) * 2);
            }
        }
        largest.max(f * a * self.conv_out.out * 2)
    }

    /// The fewest tiles per side, 1 to 8, whose decode of `frames` latent frames fits the free
    /// device memory: `LIVE` largest activations of a tile with its halo. An error names the bytes
    /// when 8 do not fit.
    fn tiles(&self, frames: usize, height: usize, width: usize) -> Result<usize> {
        let (free, _) = self.device.ctx.mem_get_info()?;
        let halo = self.halo();
        let mut need = 0;
        for n in 1..=8usize {
            let side = |extent: usize| (extent.div_ceil(n) + 2 * halo).min(extent);
            need = LIVE * self.largest_activation(frames, side(height) * side(width));
            if need <= free {
                return Ok(n);
            }
        }
        anyhow::bail!("an 8 x 8 tile decode needs {need} device bytes, {free} free")
    }

    /// `window` over `tiles x tiles` spatial tiles of the latent `rows`, each decoded with `halo`
    /// latent pixels of context and its interior kept: pixels `[channels, frames, h, w]`, frames and `h * w`.
    fn tiled_window(
        &self,
        rows: &[bf16],
        (len, height, width, c): Shape,
        (first, tiles, halo): (bool, usize, usize),
    ) -> Result<(Vec<f32>, usize, usize)> {
        if tiles == 1 {
            let (pixels, (f, h, w, _)) = self.window(rows, (len, height, width, c), first)?;
            return Ok((pixels, f, h * w));
        }
        let (mut out, mut frames, mut hp, mut wp) = (Vec::new(), 0, 0, 0);
        for ty in 0..tiles {
            for tx in 0..tiles {
                let (y0, y1) = (ty * height / tiles, (ty + 1) * height / tiles);
                let (x0, x1) = (tx * width / tiles, (tx + 1) * width / tiles);
                let (ya, yb) = (y0.saturating_sub(halo), (y1 + halo).min(height));
                let (xa, xb) = (x0.saturating_sub(halo), (x1 + halo).min(width));
                let (th, tw) = (yb - ya, xb - xa);
                let mut crop = vec![bf16::ZERO; len * th * tw * c];
                for t in 0..len {
                    for y in 0..th {
                        let src = ((t * height + ya + y) * width + xa) * c;
                        let dst = (t * th + y) * tw * c;
                        crop[dst..dst + tw * c].copy_from_slice(&rows[src..src + tw * c]);
                    }
                }
                let (pixels, (f, h, w, _)) = self.window(&crop, (len, th, tw, c), first)?;
                let scale = h / th;
                ensure!(
                    h == th * scale
                        && w == tw * scale
                        && pixels.len() == self.out_channels * f * h * w,
                    "tile decode of {th} x {tw} returned {h} x {w}"
                );
                if out.is_empty() {
                    (frames, hp, wp) = (f, height * scale, width * scale);
                    out = vec![0f32; self.out_channels * f * hp * wp];
                }
                ensure!(f == frames, "tiles decode {f} and {frames} frames");
                let n = (x1 - x0) * scale;
                for ch in 0..self.out_channels {
                    for t in 0..f {
                        for y in y0 * scale..y1 * scale {
                            let src = ((ch * f + t) * h + y - ya * scale) * w + (x0 - xa) * scale;
                            let dst = ((ch * f + t) * hp + y) * wp + x0 * scale;
                            out[dst..dst + n].copy_from_slice(&pixels[src..src + n]);
                        }
                    }
                }
            }
        }
        Ok((out, frames, hp * wp))
    }

    fn window(&self, rows: &[bf16], shape: Shape, first: bool) -> Result<(Vec<f32>, Shape)> {
        let s = self.device.stream.clone();
        let mut x = s.clone_htod(rows)?;
        let mut shape = shape;
        x = self.conv(&s, &self.conv_in, (&x, shape), None)?;
        shape.3 = self.conv_in.out;
        for res in &self.mid {
            x = self.res(&s, res, (&x, shape))?;
            shape.3 = res.conv2.out;
        }
        for up in &self.ups {
            if let Some(res) = &up.conv_in {
                x = self.res(&s, res, (&x, shape))?;
                shape.3 = res.conv2.out;
            }
            if let Some(time) = &up.time_conv {
                let doubled = self.conv(&s, time, (&x, shape), None)?;
                let drop = usize::from(first);
                let frames = 2 * shape.0 - drop;
                let unfolded = s.alloc_zeros::<bf16>(frames * shape.1 * shape.2 * shape.3)?;
                unsafe {
                    s.launch_builder(&self.kernels.unfold)
                        .arg(&ptr(&doubled, &s))
                        .arg(&ptr(&unfolded, &s))
                        .arg(&u32::try_from(shape.0)?)
                        .arg(&((shape.1 * shape.2) as u64))
                        .arg(&u32::try_from(shape.3)?)
                        .arg(&u32::try_from(drop)?)
                        .launch(flat(unfolded.len()))?;
                }
                x = unfolded;
                shape.0 = frames;
            }
            if let Some(resample) = &up.resample {
                let up2 = s.alloc_zeros::<bf16>(shape.0 * 4 * shape.1 * shape.2 * shape.3)?;
                unsafe {
                    s.launch_builder(&self.kernels.upsample)
                        .arg(&ptr(&x, &s))
                        .arg(&ptr(&up2, &s))
                        .arg(&u32::try_from(shape.0)?)
                        .arg(&u32::try_from(shape.1)?)
                        .arg(&u32::try_from(shape.2)?)
                        .arg(&u32::try_from(shape.3)?)
                        .launch(flat(up2.len()))?;
                }
                shape.1 *= 2;
                shape.2 *= 2;
                x = self.conv(&s, resample, (&up2, shape), None)?;
            }
            for res in &up.resnets {
                x = self.res(&s, res, (&x, shape))?;
            }
        }
        let normed = self.norm(&s, (&x, shape), NORM_EPS)?;
        self.silu(&s, &normed)?;
        let out = self.conv(&s, &self.conv_out, (&normed, shape), None)?;
        let p = self.patch;
        let pixels = s.alloc_zeros::<bf16>(out.len())?;
        unsafe {
            s.launch_builder(&self.kernels.unpatchify)
                .arg(&ptr(&out, &s))
                .arg(&ptr(&pixels, &s))
                .arg(&u32::try_from(shape.0)?)
                .arg(&u32::try_from(shape.1)?)
                .arg(&u32::try_from(shape.2)?)
                .arg(&u32::try_from(self.out_channels)?)
                .arg(&1u32)
                .arg(&u32::try_from(p)?)
                .launch(flat(pixels.len()))?;
        }
        let host: Vec<bf16> = s.clone_dtoh(&pixels)?;
        let widen = |v: &bf16| {
            if self.half {
                f32::from(half::f16::from_bits(v.to_bits()))
            } else {
                v.to_f32()
            }
        };
        Ok((
            host.iter().map(widen).collect(),
            (shape.0, shape.1 * p, shape.2 * p, self.out_channels),
        ))
    }

    /// `norm1 -> ReLU/SiLU -> conv1 -> norm2 -> SiLU -> conv2`, plus `x` or
    /// `conv_shortcut(norm3(x))`.
    fn res(
        &self,
        s: &Arc<CudaStream>,
        res: &Res,
        (x, shape): (&CudaSlice<bf16>, Shape),
    ) -> Result<CudaSlice<bf16>> {
        let n1 = self.norm(s, (x, shape), NORM_EPS)?;
        if res.relu {
            unsafe {
                s.launch_builder(&self.kernels.relu)
                    .arg(&ptr(&n1, s))
                    .arg(&(n1.len() as u64))
                    .launch(flat(n1.len()))?;
            }
        } else {
            self.silu(s, &n1)?;
        }
        let h = self.conv(s, &res.conv1, (&n1, shape), None)?;
        drop(n1);
        let inner = (shape.0, shape.1, shape.2, res.conv1.out);
        let n2 = self.norm(s, (&h, inner), NORM_EPS)?;
        drop(h);
        self.silu(s, &n2)?;
        match &res.shortcut {
            Some(shortcut) => {
                let n3 = self.norm(s, (x, shape), self.norm3_eps)?;
                let skip = self.conv(s, shortcut, (&n3, shape), None)?;
                drop(n3);
                self.conv(s, &res.conv2, (&n2, inner), Some(&skip))
            }
            None => self.conv(s, &res.conv2, (&n2, inner), Some(x)),
        }
    }

    /// RMSNorm over channels per position: `x * (1 / sqrt(mean(x^2) + eps))` in F32, rounded to BF16.
    fn norm(
        &self,
        s: &Arc<CudaStream>,
        (x, shape): (&CudaSlice<bf16>, Shape),
        eps: f32,
    ) -> Result<CudaSlice<bf16>> {
        let rows = shape.0 * shape.1 * shape.2;
        let y = s.alloc_zeros::<bf16>(rows * shape.3)?;
        unsafe {
            s.launch_builder(&self.kernels.norm)
                .arg(&ptr(x, s))
                .arg(&(shape.3 as i64))
                .arg(&ptr(&self.unit, s))
                .arg(&ptr(&y, s))
                .arg(&(shape.3 as i64))
                .arg(&i32::try_from(shape.3)?)
                .arg(&eps)
                .arg(&0i32)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(y)
    }

    fn silu(&self, s: &Arc<CudaStream>, x: &CudaSlice<bf16>) -> Result<()> {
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

    /// `conv(x) + bias` rounded to BF16 (then `+ residual`, rounded): edge-replicated time
    /// padding for `kt = 3`, zero spatial padding `k / 2`, im2col in row chunks and a BF16 GEMM
    /// with F32 output.
    fn conv(
        &self,
        s: &Arc<CudaStream>,
        c: &Conv,
        (x, shape): (&CudaSlice<bf16>, Shape),
        residual: Option<&CudaSlice<bf16>>,
    ) -> Result<CudaSlice<bf16>> {
        let (frames, height, width, channels) = shape;
        ensure!(
            channels == c.input,
            "conv input {channels} channels, weight {}",
            c.input
        );
        let plane = height * width;
        let positions = frames * plane;
        let k = c.input * c.kt * c.k * c.k;
        let y = s.alloc_zeros::<bf16>(positions * c.out)?;
        let padded;
        let (source, depth, offset) = if c.kt == 3 {
            let frame = plane * channels * 2;
            padded = s.alloc_zeros::<bf16>((frames + 2) * plane * channels)?;
            let (src, dst) = (ptr(x, s), ptr(&padded, s));
            // SAFETY: every span lies inside its allocation; copies are ordered on `s`.
            unsafe {
                dtod_raw(dst, src, frame, s)?;
                dtod_raw(dst + frame as u64, src, frames * frame, s)?;
                dtod_raw(
                    dst + ((frames + 1) * frame) as u64,
                    src + ((frames - 1) * frame) as u64,
                    frame,
                    s,
                )?;
            }
            (&padded, frames + 2, plane)
        } else {
            ensure!(c.kt == 1, "conv time kernel {}", c.kt);
            (x, frames, 0)
        };
        let chunk = (COLUMNS / k).clamp(1, positions);
        let columns = if c.k == 1 && c.kt == 1 {
            None
        } else {
            Some(s.alloc_zeros::<bf16>(chunk * k)?)
        };
        let partial = s.alloc_zeros::<f32>(chunk * c.out)?;
        let mut start = 0;
        while start < positions {
            let rows = chunk.min(positions - start);
            let a = match &columns {
                Some(columns) => {
                    unsafe {
                        s.launch_builder(&self.kernels.im2col)
                            .arg(&ptr(source, s))
                            .arg(&ptr(columns, s))
                            .arg(&u32::try_from(channels)?)
                            .arg(&u32::try_from(depth)?)
                            .arg(&u32::try_from(height)?)
                            .arg(&u32::try_from(width)?)
                            .arg(&u32::try_from(c.kt)?)
                            .arg(&u32::try_from(c.k)?)
                            .arg(&((offset + start) as u64))
                            .arg(&u32::try_from(rows)?)
                            .launch(flat(rows * k))?;
                    }
                    view(
                        columns,
                        s,
                        0,
                        [u32::try_from(rows)?, u32::try_from(k)?],
                        [k as u64, 1],
                    )?
                }
                None => view(
                    source,
                    s,
                    start * k,
                    [u32::try_from(rows)?, u32::try_from(k)?],
                    [k as u64, 1],
                )?,
            };
            let weight = view(
                &c.weight,
                s,
                0,
                [u32::try_from(c.out)?, u32::try_from(k)?],
                [k as u64, 1],
            )?;
            let mut y32 = TensorMut(view(
                &partial,
                s,
                0,
                [u32::try_from(rows)?, u32::try_from(c.out)?],
                [c.out as u64, 1],
            )?);
            if self.half {
                self.blas
                    .linear_f16_to_f32(as_f16(weight)?, as_f16(a)?, &mut y32)?;
            } else {
                self.blas.linear_bf16_to_f32(weight, a, &mut y32)?;
            }
            let residual = residual.map_or(0, |r| ptr(r, s) + (start * c.out * 2) as u64);
            unsafe {
                s.launch_builder(&self.kernels.bias)
                    .arg(&ptr(&partial, s))
                    .arg(&ptr(&c.bias, s))
                    .arg(&residual)
                    .arg(&(ptr(&y, s) + (start * c.out * 2) as u64))
                    .arg(&(rows as u64))
                    .arg(&u32::try_from(c.out)?)
                    .launch(flat(rows * c.out))?;
            }
            start += rows;
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One 7-frame window of a 40 x 40 latent decoded whole and as 2 x 2 tiles with the counted
    /// halo: every value within one BF16 unit, 2^-7 x max(|whole|, 2^-6), of the whole window
    /// (tiles change the cuBLAS GEMM M); one latent pixel less of halo must exceed it at a seam.
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TURBO"]
    fn tiled_window_interiors_match_the_whole_window() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let dir = std::path::PathBuf::from(
            std::env::var_os("FF_MAGI2_TURBO").context("FF_MAGI2_TURBO missing")?,
        );
        let runtime = std::env::temp_dir().join(format!("ff-magi2-tiles-{}", std::process::id()));
        std::fs::create_dir(&runtime)?;
        let result = (|| -> Result<()> {
            let decoder =
                VideoDecoder::open(&dir, "TurboV3-Wan22-TinyShallow_7_7.json", 0, &runtime)?;
            let (len, side, c) = (decoder.first_chunk, 40usize, MEAN.len());
            let mut state = 0x9E37_79B9u32;
            let mut rows: Vec<bf16> = (0..len * side * side * c)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    bf16::from_f32(((state >> 24) as f32 - 128.0) / 64.0)
                })
                .collect();
            if decoder.half {
                crate::tensors::bf16_table_to_runtime_half("tile test latent", &mut rows)?;
            }
            let shape = (len, side, side, c);
            let halo = decoder.halo();
            let (whole, ..) = decoder.tiled_window(&rows, shape, (true, 1, halo))?;
            let (tiled, ..) = decoder.tiled_window(&rows, shape, (true, 2, halo))?;
            let (short, ..) = decoder.tiled_window(&rows, shape, (true, 2, halo - 1))?;
            let beyond = |other: &[f32]| {
                whole
                    .iter()
                    .zip(other)
                    .filter(|(w, o)| (*w - *o).abs() > 2f32.powi(-7) * w.abs().max(2f32.powi(-6)))
                    .count()
            };
            let (differing, control) = (beyond(&tiled), beyond(&short));
            println!(
                "TURBOVAED_TILES halo={halo} values={} differing={differing} short_halo_differing={control} {}",
                whole.len(),
                if differing == 0 && control > 0 {
                    "PASS"
                } else {
                    "FAIL"
                }
            );
            ensure!(
                differing == 0,
                "{differing} tiled values exceed one BF16 unit of the whole window"
            );
            ensure!(
                control > 0,
                "a halo of {} matches: the gate does not discriminate",
                halo - 1
            );
            Ok(())
        })();
        std::fs::remove_dir_all(&runtime)?;
        result
    }
}
