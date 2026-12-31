//! MAGI-2 video decoder: the TurboVAED decoder (model definition) on CUDA in BF16, activations
//! channels-last `[frames, height, width, channels]`, with its sliding-window decode.
use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::copy::dtod_raw;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::format::checkpoint::MappedCheckpoint;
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
const PREFIX: &str = "decoder";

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
    unpatchify_rgb8: CudaFunction,
}

/// Activation geometry `(frames, height, width, channels)` of a channels-last buffer.
type Shape = (usize, usize, usize, usize);

struct WindowSlice {
    first: bool,
    frame: usize,
    head: usize,
    tail: usize,
    tiles: usize,
    halo: usize,
}

struct TileCrop {
    y0: usize,
    y1: usize,
    ya: usize,
    yb: usize,
    x0: usize,
    x1: usize,
    xa: usize,
    xb: usize,
}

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
    config: VideoConfig,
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
        let mut values: Vec<bf16> = match tensor.dtype() {
            safetensors::Dtype::F32 => {
                ensure!(
                    bytes.len() == 4 * elements,
                    "{full} holds {} bytes, expected {elements} F32 values",
                    bytes.len()
                );
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| bf16::from_f32(f32::from_le_bytes(*b)))
                    .collect()
            }
            safetensors::Dtype::BF16 => {
                ensure!(
                    bytes.len() == 2 * elements,
                    "{full} holds {} bytes, expected {elements} BF16 values",
                    bytes.len()
                );
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| bf16::from_bits(u16::from_le_bytes(*b)))
                    .collect()
            }
            other => anyhow::bail!("{full} has dtype {other:?}, expected F32 or BF16"),
        };
        if self.half {
            crate::format::tensors::bf16_table_to_runtime_half(&full, &mut values)?;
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
        .filter(|items| !items.is_empty())
        .with_context(|| format!("TurboVAED config {key} missing or empty"))?
        .iter()
        .map(|v| f(v).with_context(|| format!("TurboVAED config {key} entry")))
        .collect()
}

pub(super) struct VideoConfig {
    channels: Vec<usize>,
    layers: Vec<usize>,
    scaling: Vec<bool>,
    spatio_only: Vec<bool>,
    patch: usize,
    first_chunk: usize,
    overlap: usize,
    step: usize,
    norm3_eps: f32,
    out_channels: usize,
}

impl VideoConfig {
    pub(super) fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let c: Value = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("read {}", path.display()))?,
        )?;
        let positive = |v: &Value| v.as_u64().filter(|&n| n > 0).map(|n| n as usize);
        let number = |key: &str| {
            c.get(key)
                .and_then(positive)
                .with_context(|| format!("TurboVAED config {key} must be positive"))
        };
        let first_chunk = number("first_chunk_size")?;
        let step = number("step_size")?;
        let overlap = number("temporal_compression_ratio")?;
        ensure!(
            overlap == 4,
            "TurboVAED temporal_compression_ratio {overlap}, expected 4"
        );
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
        let mut channels = list(&c, "decoder_block_out_channels", positive)?;
        let mut layers = list(&c, "decoder_layers_per_block", positive)?;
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
        ensure!(
            out_channels == 3,
            "TurboVAED expected RGB, got {out_channels} channels"
        );
        Ok(Self {
            channels,
            layers,
            scaling,
            spatio_only,
            patch,
            first_chunk,
            overlap,
            step,
            norm3_eps,
            out_channels,
        })
    }

    fn windows(&self, frames: usize) -> impl Iterator<Item = (usize, usize, bool, usize, usize)> {
        let n = frames.saturating_sub(self.first_chunk).div_ceil(self.step);
        (0..=n).map(move |i| {
            let end = self.first_chunk + i * self.step;
            let left = if i == 0 { 0 } else { end - self.step - 1 };
            let head = if i == 0 { 0 } else { self.overlap };
            let tail = if i == n { 0 } else { self.overlap };
            (left, end + usize::from(i < n), i == 0, head, tail)
        })
    }

    // Convolution radii in output pixels and peak channels per input position.
    fn geometry(&self) -> (usize, usize) {
        let (mut scale, mut time, mut radius) = (1usize, 1, 1 + 2 * self.layers[0]);
        let mut largest = self.channels[0];
        for (i, &out) in self.channels.iter().enumerate() {
            if i > 0 && self.channels[i - 1] != out {
                radius += 2;
            }
            if self.scaling[i] {
                radius = radius * 2 + 1;
                scale *= 2;
                if !self.spatio_only[i] {
                    time *= 2;
                }
            }
            radius += 2 * self.layers[i + 1];
            largest = largest.max(out * time * scale * scale);
        }
        (
            (radius + 1).div_ceil(scale),
            largest.max(time * scale * scale * self.out_channels * self.patch * self.patch),
        )
    }

    // Official TurboVAED has 107122892 BF16 weights and the F32 norm unit.
    pub(super) fn weight_bytes(&self) -> usize {
        2 * 107_122_892 + 4 * self.channels[0].max(self.out_channels * self.patch * self.patch)
    }

    pub(super) fn peak(&self, frames: usize, h: usize, w: usize, tiles: usize) -> (usize, usize) {
        let len = self
            .windows(frames)
            .take(2)
            .map(|(a, b, ..)| b - a)
            .max()
            .unwrap();
        let (halo, largest) = self.geometry();
        let side = |n: usize| (n.div_ceil(tiles) + 2 * halo).min(n);
        let tile = side(h) * side(w);
        let activation = 2 * len * tile * largest;
        // im2col BF16 and the F32 partial output of a 1x1 shortcut.
        let work = LIVE * activation + 2 * COLUMNS + 2 * activation;
        let pixels = len * self.overlap * 16 * 16 * self.out_channels;
        // Full F32 window, one BF16/F32 tile, two BF16 latent rows.
        let host = h * w * (pixels * 10 + 4 * len * MEAN.len());
        // Mapped F32 checkpoint plus one converted [512,512,3,3,3] weight.
        (work, host.max((409 << 20) + 2 * 512 * 512 * 27))
    }
}

impl VideoDecoder {
    /// Loads the decoder from config.json and model.safetensors.
    pub fn open(dir: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        let config = VideoConfig::read(dir)?;
        let VideoConfig {
            ref channels,
            ref layers,
            ref scaling,
            ref spatio_only,
            patch,
            out_channels,
            ..
        } = config;
        let latent = MEAN.len();
        let device = Device::new(ordinal)?;
        let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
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
            unpatchify_rgb8: vision.load_function("unpatchify_rgb8_width_major_bf16")?,
        };
        let s = device.stream.clone();
        let mut l = Loader {
            checkpoint: MappedCheckpoint::open(dir)?,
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
            unread.is_empty(),
            "TurboVAED checkpoint holds unread tensors: {unread:?}"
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
            config,
            half,
            faults: vec![("vision_ops", vision), ("act", act), ("norm", norm)],
        })
    }
}

impl VideoDecoder {
    /// Decodes `latent` `[48, T, h, w]` (F32) to interleaved RGB8 `[4T - 3, 16h, 16w, 3]` on GPU.
    pub(super) fn decode_rgb8(
        &self,
        latent: &[f32],
        (frames, height, width): (usize, usize, usize),
        out: &mut [u8],
    ) -> Result<()> {
        let keep = 4 * frames - 3;
        let (out_h, out_w) = (height * 16, width * 16);
        ensure!(
            out.len() == keep * out_h * out_w * 3,
            "rgb8 output holds {} bytes, expected {}",
            out.len(),
            keep * out_h * out_w * 3
        );
        self.decode_windows(latent, (frames, height, width), |rows, shape, win| {
            let s = self.device.stream.clone();
            let flag = s.alloc_zeros::<u32>(1)?;
            let p = self.config.patch;
            let frame_bytes = out_h * out_w * 3;
            let mut decoded = None;
            self.for_each_tile(
                rows,
                shape,
                (win.first, win.tiles, win.halo),
                |conv_out, ts, crop| {
                    let (f, th, tw, _) = ts;
                    let (oh, ow) = (th * p, tw * p);
                    let scale = oh / (crop.yb - crop.ya);
                    ensure!(
                        oh == (crop.yb - crop.ya) * scale && ow == (crop.xb - crop.xa) * scale,
                        "tile decode of {} x {} returned {oh} x {ow}",
                        crop.yb - crop.ya,
                        crop.xb - crop.xa
                    );
                    let (y0, keep_h) = ((crop.y0 - crop.ya) * scale, (crop.y1 - crop.y0) * scale);
                    let (x0, keep_w) = ((crop.x0 - crop.xa) * scale, (crop.x1 - crop.x0) * scale);
                    ensure!(f >= win.head + win.tail, "invalid video window shape");
                    let take = (f - win.head - win.tail).min(keep - win.frame);
                    if let Some(prev) = decoded {
                        ensure!(prev == take, "tiles decode {take} and {prev} frames");
                    }
                    decoded = Some(take);
                    let rgb = s.alloc_zeros::<u8>(take * keep_h * keep_w * 3)?;
                    unsafe {
                        s.launch_builder(&self.kernels.unpatchify_rgb8)
                            .arg(&ptr(&conv_out, &s))
                            .arg(&ptr(&rgb, &s))
                            .arg(&ptr(&flag, &s))
                            .arg(&u32::try_from(f)?)
                            .arg(&u32::try_from(th)?)
                            .arg(&u32::try_from(tw)?)
                            .arg(&u32::try_from(p)?)
                            .arg(&u32::try_from(win.head)?)
                            .arg(&u32::try_from(take)?)
                            .arg(&u32::try_from(y0)?)
                            .arg(&u32::try_from(keep_h)?)
                            .arg(&u32::try_from(x0)?)
                            .arg(&u32::try_from(keep_w)?)
                            .launch(flat(rgb.len()))?;
                    }
                    let bad = s.clone_dtoh(&flag)?[0];
                    ensure!(
                        bad == 0,
                        "non-finite video pixel in frame window starting at {}",
                        win.frame
                    );
                    let host = s.clone_dtoh(&rgb)?;
                    if win.tiles == 1 {
                        let dst = win.frame * frame_bytes;
                        out[dst..dst + host.len()].copy_from_slice(&host);
                    } else {
                        let row_bytes = keep_w * 3;
                        for t in 0..take {
                            for y in 0..keep_h {
                                let src = (t * keep_h + y) * row_bytes;
                                let dst = (win.frame + t) * frame_bytes
                                    + ((crop.y0 * scale + y) * out_w + crop.x0 * scale) * 3;
                                out[dst..dst + row_bytes]
                                    .copy_from_slice(&host[src..src + row_bytes]);
                            }
                        }
                    }
                    Ok(())
                },
            )?;
            decoded.context("video decode produced no tiles")
        })
    }

    fn decode_windows(
        &self,
        latent: &[f32],
        (frames, height, width): (usize, usize, usize),
        mut on_window: impl FnMut(&[bf16], Shape, WindowSlice) -> Result<usize>,
    ) -> Result<()> {
        let c = MEAN.len();
        for (_, module) in &self.faults {
            crate::backend::gpu::cubin::prepare_fp16_store_at(
                self.half,
                &self.device.stream,
                module,
            )?;
        }
        let plane = height * width;
        ensure!(
            frames >= 1 && latent.len() == c * frames * plane,
            "video latent holds {} values for [{c}, {frames}, {height}, {width}]",
            latent.len()
        );
        let z = |ch: usize, t: usize, p: usize| -> bf16 {
            let v = bf16::from_f32(latent[(ch * frames + t.min(frames - 1)) * plane + p]).to_f32();
            bf16::from_f32(v / (1.0 / STD[ch]) + MEAN[ch])
        };
        let keep = 4 * frames - 3;
        let mut frame = 0;
        let (free, total) = self.device.ctx.mem_get_info()?;
        let mut available = free.saturating_sub(crate::generate::prefill::device_reserve(total));
        if self.device.unified_pool()? {
            let host = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
            let window = self.config.peak(frames, height, width, 1).1;
            available = available
                .min(host.saturating_sub(crate::generate::prefill::host_reserve(host) + window));
        }
        let segment = crate::backend::gpu::ops::sparse::pool_segment(&self.device)?;
        let tiles = (1..=8)
            .find(|&n| {
                self.config
                    .peak(frames, height, width, n)
                    .0
                    .next_multiple_of(segment)
                    <= available
            })
            .with_context(|| {
                format!(
                    "an 8 x 8 tile decode needs {} device bytes, {available} available",
                    self.config.peak(frames, height, width, 8).0
                )
            })?;
        let halo = self.config.geometry().0;
        for (left, right, first, head, tail) in self.config.windows(frames) {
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
                crate::format::tensors::bf16_table_to_runtime_half(
                    "MAGI-2 video latent",
                    &mut rows,
                )?;
            }
            frame += on_window(
                &rows,
                (len, height, width, c),
                WindowSlice {
                    first,
                    frame,
                    head,
                    tail,
                    tiles,
                    halo,
                },
            )?;
        }
        ensure!(
            frame == keep,
            "decode windows yield {frame} frames, expected {keep}"
        );
        for (name, module) in &self.faults {
            crate::backend::gpu::cubin::finish_fp16_store_at(
                self.half,
                &self.device.stream,
                module,
                &format!("MAGI-2 video decoder {name} output"),
            )?;
        }
        Ok(())
    }

    /// Runs `window_out` over `tiles x tiles` spatial tiles and passes each tile's `conv_out`
    /// buffer, `(frames, th, tw, channels)` shape and crop bounds.
    fn for_each_tile(
        &self,
        rows: &[bf16],
        (len, height, width, c): Shape,
        (first, tiles, halo): (bool, usize, usize),
        mut on_tile: impl FnMut(CudaSlice<bf16>, Shape, TileCrop) -> Result<()>,
    ) -> Result<()> {
        if tiles == 1 {
            let (out, ts) = self.window_out(rows, (len, height, width, c), first)?;
            return on_tile(
                out,
                ts,
                TileCrop {
                    y0: 0,
                    y1: height,
                    ya: 0,
                    yb: height,
                    x0: 0,
                    x1: width,
                    xa: 0,
                    xb: width,
                },
            );
        }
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
                let (out, ts) = self.window_out(&crop, (len, th, tw, c), first)?;
                on_tile(
                    out,
                    ts,
                    TileCrop {
                        y0,
                        y1,
                        ya,
                        yb,
                        x0,
                        x1,
                        xa,
                        xb,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// One decoder pass over channels-last 16-bit rows returns `conv_out` on device and its shape.
    fn window_out(
        &self,
        rows: &[bf16],
        shape: Shape,
        first: bool,
    ) -> Result<(CudaSlice<bf16>, Shape)> {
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
        Ok((out, shape))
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
                let n3 = self.norm(s, (x, shape), self.config.norm3_eps)?;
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
            ensure!(
                channels.is_multiple_of(8) && c.kt * c.k * c.k <= 27,
                "conv3d_im2col_kt_bf16 requires channels % 8 == 0 and kt*k*k <= 27, got channels={channels} kt={} k={}",
                c.kt,
                c.k
            );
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
                            .launch(LaunchConfig {
                                grid_dim: (u32::try_from(rows.min(65_535))?, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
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
            self.blas.linear_wide_f32_invariant(weight, a, &mut y32)?;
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
mod tests;
