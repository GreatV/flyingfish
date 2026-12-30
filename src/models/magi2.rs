//! MAGI-2: the diffusion transformer's `arch_config` from `configs/magi2.json`.

pub(crate) mod manifest;

use crate::model_spec::{exact_keys, positive, u32_list};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fs, path::Path};

#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::ExpertPool;
#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::Layer;
#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::Model;
#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::Tokens;
#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::Velocity;
#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::audio::AudioDecoder;
#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::image::ImageEncoder;
#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::render::Output;
#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::render::Pipeline;
#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::render::Request;
#[cfg(feature = "cuda")]
pub use crate::backend::gpu::models::magi2::video::VideoDecoder;

/// Per-modality grouped weights: video, audio, text.
pub const MODALITIES: usize = 3;

const ARCH_KEYS: [&str; 13] = [
    "num_layers",
    "hidden_size",
    "head_dim",
    "num_heads_q",
    "num_heads_kv",
    "video_in_channels",
    "audio_in_channels",
    "text_in_channels",
    "intermediate_size",
    "mm_layers",
    "use_multimodal_rope",
    "mhc_config",
    "moe_config",
];

const MOE_KEYS: [&str; 9] = [
    "num_experts",
    "top_k",
    "route_scale",
    "num_heads",
    "moe_layers",
    "expert_intermediate_size",
    "shared_expert_intermediate_size",
    "modality_specific_expert_intermediate_size",
    "split_merge_intermediate_size",
];

#[derive(Clone, Debug, PartialEq)]
pub struct Magi2Spec {
    pub layers: usize,
    pub hidden: usize,
    pub head_dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub video_in: usize,
    pub audio_in: usize,
    pub text_in: usize,
    /// Dense SwiGLU MLP intermediate width on non-MoE layers.
    pub dense_ffn: usize,
    /// Layers whose attention, mHC and dense MLP carry one weight set per modality.
    pub mm_layers: Vec<usize>,
    pub multimodal_rope: bool,
    /// mHC residual streams; the residual row is `streams * hidden` wide.
    pub streams: usize,
    pub moe: Magi2Moe,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Magi2Moe {
    pub layers: Vec<usize>,
    pub experts: usize,
    pub top_k: usize,
    /// Routing heads; each routes a `moe_mid() / heads` slice among its own `experts`.
    pub heads: usize,
    pub route_scale: f32,
    pub expert_ffn: usize,
    pub shared_ffn: usize,
    pub modality_ffn: usize,
    /// Optional projection width around routed experts (`None` keeps `hidden`).
    pub split_merge: Option<usize>,
}

impl Magi2Spec {
    /// Reads `arch_config` of a MAGI-2 config file.
    pub fn read(config: &Path) -> Result<Self> {
        let root: Value = serde_json::from_slice(
            &fs::read(config).with_context(|| format!("read {}", config.display()))?,
        )
        .with_context(|| format!("parse {}", config.display()))?;
        Self::parse(root.get("arch_config").context("missing arch_config")?)
    }

    pub fn parse(arch: &Value) -> Result<Self> {
        exact_keys(arch, &ARCH_KEYS, "MAGI-2 arch_config")?;
        let n = |v: &Value, key| positive(v, key).map(|n| n as usize);
        let mhc = arch.get("mhc_config").context("missing mhc_config")?;
        exact_keys(mhc, &["num_stream"], "mhc_config")?;
        let moe = arch.get("moe_config").context("missing moe_config")?;
        exact_keys(moe, &MOE_KEYS, "moe_config")?;
        let layers = n(arch, "num_layers")?;
        let list = |v: &Value, key| -> Result<Vec<usize>> {
            let mut out: Vec<usize> = u32_list(v, key)?.into_iter().map(|n| n as usize).collect();
            out.sort_unstable();
            out.dedup();
            ensure!(
                out.last().is_none_or(|&last| last < layers),
                "{key} names a layer beyond num_layers {layers}"
            );
            Ok(out)
        };
        let hidden = n(arch, "hidden_size")?;
        let head_dim = n(arch, "head_dim")?;
        let heads = n(arch, "num_heads_q")?;
        let kv_heads = n(arch, "num_heads_kv")?;
        let moe_heads = n(moe, "num_heads")?;
        let split_merge = match moe.get("split_merge_intermediate_size") {
            Some(Value::Null) | None => None,
            Some(_) => Some(n(moe, "split_merge_intermediate_size")?),
        };
        let moe_mid = split_merge.unwrap_or(hidden);
        let multimodal_rope = arch
            .get("use_multimodal_rope")
            .and_then(Value::as_bool)
            .context("missing/invalid use_multimodal_rope")?;
        ensure!(
            heads.is_multiple_of(kv_heads),
            "num_heads_q {heads} is not a multiple of num_heads_kv {kv_heads}"
        );
        ensure!(
            hidden.is_multiple_of(heads) && (hidden / heads).is_multiple_of(8),
            "hidden_size {hidden} / num_heads_q {heads} is not a multiple of 8"
        );
        ensure!(
            moe_mid.is_multiple_of(moe_heads),
            "MoE width {moe_mid} does not split into {moe_heads} routing heads"
        );
        ensure!(
            multimodal_rope,
            "use_multimodal_rope=false is not supported"
        );
        let route_scale = moe
            .get("route_scale")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .context("missing/invalid route_scale")? as f32;
        Ok(Self {
            layers,
            hidden,
            head_dim,
            heads,
            kv_heads,
            video_in: n(arch, "video_in_channels")?,
            audio_in: n(arch, "audio_in_channels")?,
            text_in: n(arch, "text_in_channels")?,
            dense_ffn: n(arch, "intermediate_size")?,
            mm_layers: list(arch, "mm_layers")?,
            multimodal_rope,
            streams: n(mhc, "num_stream")?,
            moe: Magi2Moe {
                layers: list(moe, "moe_layers")?,
                experts: n(moe, "num_experts")?,
                top_k: n(moe, "top_k")?,
                heads: moe_heads,
                route_scale,
                expert_ffn: n(moe, "expert_intermediate_size")?,
                shared_ffn: n(moe, "shared_expert_intermediate_size")?,
                modality_ffn: n(moe, "modality_specific_expert_intermediate_size")?,
                split_merge,
            },
        })
    }

    /// Weight sets of layer `layer`'s attention, mHC and dense MLP.
    pub fn modalities(&self, layer: usize) -> usize {
        if self.mm_layers.contains(&layer) {
            MODALITIES
        } else {
            1
        }
    }

    /// Width projected into and out of the routed MoE heads.
    pub fn moe_mid(&self) -> usize {
        self.moe.split_merge.unwrap_or(self.hidden)
    }

    /// Frequency bands per RoPE axis: `(hidden / num_heads_q) / 8`.
    pub fn rope_bands(&self) -> usize {
        (self.hidden / self.heads) / 8
    }

    /// Rotated head dimensions per token: `2 * 4 * rope_bands()`.
    pub fn rotary_dim(&self) -> usize {
        8 * self.rope_bands()
    }
}

/// Reads `evaluation_config.data_proxy_config.time_channel_dim` from a MAGI-2 config file.
pub fn read_time_channel_dim(config: &Path) -> Result<usize> {
    let root: Value = serde_json::from_slice(
        &fs::read(config).with_context(|| format!("read {}", config.display()))?,
    )
    .with_context(|| format!("parse {}", config.display()))?;
    let dim = root
        .pointer("/evaluation_config/data_proxy_config/time_channel_dim")
        .and_then(Value::as_u64)
        .filter(|&v| v > 0 && v.is_multiple_of(2))
        .context("missing/invalid evaluation_config.data_proxy_config.time_channel_dim")?;
    Ok(dim as usize)
}

/// `evaluation_config` of `configs/magi2.json` for the T2V/I2V sampler.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    pub steps: usize,
    pub shift: f64,
    pub audio_shift: f64,
    /// `[t, h, w]` VAE stride.
    pub vae_stride: [usize; 3],
    pub z_dim: usize,
    /// Leading residual columns the diffusion-time embedding replaces.
    pub time_channels: usize,
    pub audio_latent_fps: f64,
    pub time_pos_fps: f64,
    pub seed: u64,
}

/// Audio latent width (`audio_in_channels`).
pub const AUDIO_LATENT: usize = 64;
/// Supported generation frame rates.
pub const FRAME_RATES: [f64; 2] = [25.0, 12.5];
/// Output `(height, width)` in pixels for `(resolution, aspect_ratio)`.
pub fn resolution_size(resolution: &str, aspect_ratio: &str) -> Result<(usize, usize)> {
    let size = match (resolution, aspect_ratio) {
        ("540p", "16:9") => (512, 896),
        ("540p", "9:16") => (896, 512),
        ("540p", "4:3") => (624, 832),
        ("540p", "3:4") => (832, 624),
        ("540p", "1:1") => (720, 720),
        ("540p", "21:9") => (480, 1120),
        ("720p", "16:9") => (720, 1280),
        ("720p", "9:16") => (1280, 720),
        ("720p", "4:3") => (832, 1120),
        ("720p", "3:4") => (1120, 832),
        ("720p", "1:1") => (960, 960),
        ("720p", "21:9") => (640, 1472),
        _ => anyhow::bail!("unsupported MAGI-2 size ({resolution}, {aspect_ratio})"),
    };
    Ok(size)
}

/// Copies of the last decoded frame appended to a clip: 1 at 25 fps, 0 at 12.5 fps.
pub fn tail_frames(fps: f64) -> Result<usize> {
    if fps == 25.0 {
        Ok(1)
    } else if fps == 12.5 {
        Ok(0)
    } else {
        anyhow::bail!("unsupported MAGI-2 fps {fps}; expected 25.0 or 12.5")
    }
}

/// Shifted Euler schedule of `steps + 1` points from 1.0 down to 0.0 in F32:
/// `shift * t / (1 + (shift - 1) * t)` over `linspace(1.0, 0.0, steps + 1)`.
pub fn euler_schedule(steps: usize, shift: f64) -> Result<Vec<f32>> {
    ensure!(steps > 0, "MAGI-2 inference steps must be positive");
    ensure!(
        shift.is_finite() && shift > 0.0,
        "MAGI-2 schedule shift {shift} must be positive and finite"
    );
    let s = shift as f32;
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = if i == 0 {
            1.0f32
        } else if i == steps {
            0.0f32
        } else {
            1.0f32 - i as f32 / steps as f32
        };
        out.push(s * t / (1.0 + (s - 1.0) * t));
    }
    Ok(out)
}

/// 63-bit little-endian seed derived from `sha256("{seed}:{stream}")`.
pub fn noise_seed(seed: u64, stream: &str) -> u64 {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(format!("{seed}:{stream}").as_bytes());
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]) & ((1u64 << 63) - 1)
}

/// Standard 32-bit Mersenne Twister (MT19937, Matsumoto & Nishimura 1998).
struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            let prev = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.index == 624 {
            for k in 0..624 {
                let y = (self.state[k] & 0x8000_0000) | (self.state[(k + 1) % 624] & 0x7FFF_FFFF);
                let mut next = self.state[(k + 397) % 624] ^ (y >> 1);
                if (y & 1) != 0 {
                    next ^= 0x9908_B0DF;
                }
                self.state[k] = next;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    fn next_f32_unit(&mut self) -> f32 {
        ((self.next_u32() & 0x00FF_FFFF) as f32) * (1.0f32 / (1u32 << 24) as f32)
    }

    fn next_f64_unit(&mut self) -> f64 {
        let hi = u64::from(self.next_u32());
        let lo = u64::from(self.next_u32());
        let bits = ((hi << 32) | lo) & ((1u64 << 53) - 1);
        (bits as f64) * (1.0f64 / (1u64 << 53) as f64)
    }
}

fn box_muller_16(block: &mut [f32]) {
    for j in 0..8 {
        let u1 = 1.0f32 - block[j];
        let u2 = block[j + 8];
        let radius = (-2.0f32 * u1.ln()).sqrt();
        let theta = (2.0f64 * std::f64::consts::PI * f64::from(u2)) as f32;
        block[j] = radius * theta.cos();
        block[j + 8] = radius * theta.sin();
    }
}

/// F32 standard normal noise for `(seed, stream)` using MT19937 and 16-element Box-Muller
/// matching `sample_noise` (model definition).
pub fn sample_noise(seed: u64, stream: &str, count: usize) -> Vec<f32> {
    let mut rng = Mt19937::new(noise_seed(seed, stream) as u32);
    let mut out = vec![0.0f32; count];
    if count < 16 {
        let mut i = 0;
        while i < count {
            let u1 = rng.next_f64_unit();
            let u2 = rng.next_f64_unit();
            let radius = (-2.0f64 * (-u2).ln_1p()).sqrt();
            let theta = 2.0f64 * std::f64::consts::PI * u1;
            out[i] = (radius * theta.cos()) as f32;
            if i + 1 < count {
                out[i + 1] = (radius * theta.sin()) as f32;
            }
            i += 2;
        }
        return out;
    }
    for v in &mut out {
        *v = rng.next_f32_unit();
    }
    for chunk in out.as_chunks_mut::<16>().0 {
        box_muller_16(chunk);
    }
    if !count.is_multiple_of(16) {
        let tail = &mut out[count - 16..];
        for v in tail.iter_mut() {
            *v = rng.next_f32_unit();
        }
        box_muller_16(tail);
    }
    out
}

impl SamplerConfig {
    pub fn read(config: &Path) -> Result<Self> {
        let root: Value = serde_json::from_slice(
            &fs::read(config).with_context(|| format!("read {}", config.display()))?,
        )
        .with_context(|| format!("parse {}", config.display()))?;
        Self::parse(&root)
    }

    pub fn parse(root: &Value) -> Result<Self> {
        let e = root
            .get("evaluation_config")
            .context("missing evaluation_config")?;
        let d = e
            .get("data_proxy_config")
            .context("missing data_proxy_config")?;
        let number = |v: &Value, key: &str| -> Result<f64> {
            v.get(key)
                .with_context(|| format!("missing {key}"))?
                .as_f64()
                .with_context(|| format!("{key} is not a number"))
        };
        let decoder = e
            .get("video_decoder")
            .and_then(Value::as_str)
            .context("missing video_decoder")?;
        ensure!(
            decoder == "turbo",
            "video_decoder = {decoder:?} is not supported; expected \"turbo\""
        );
        let stride = u32_list(e, "vae_stride")?;
        ensure!(
            stride.len() == 3 && stride.iter().all(|&v| v > 0),
            "vae_stride {stride:?}"
        );
        let steps = number(e, "num_inference_steps")? as usize;
        let shift = number(e, "shift")?;
        let audio_shift = number(e, "audio_shift")?;
        let z_dim = number(e, "z_dim")? as usize;
        let time_channels = number(d, "time_channel_dim")? as usize;
        let audio_latent_fps = number(d, "audio_latent_fps")?;
        let time_pos_fps = number(d, "time_pos_fps")?;
        let seed = e
            .get("seed")
            .and_then(Value::as_u64)
            .context("missing evaluation_config.seed")?;
        ensure!(
            steps > 0
                && shift.is_finite()
                && shift > 0.0
                && audio_shift.is_finite()
                && audio_shift > 0.0
                && z_dim > 0
                && time_channels > 0
                && time_channels.is_multiple_of(2)
                && audio_latent_fps.is_finite()
                && audio_latent_fps > 0.0
                && time_pos_fps.is_finite()
                && time_pos_fps > 0.0,
            "invalid MAGI-2 evaluation_config parameters"
        );
        Ok(Self {
            steps,
            shift,
            audio_shift,
            vae_stride: [stride[0] as usize, stride[1] as usize, stride[2] as usize],
            z_dim,
            time_channels,
            audio_latent_fps,
            time_pos_fps,
            seed,
        })
    }

    /// `(video latent frames, audio latent rows)` of a `seconds` clip at `fps`.
    pub fn latent_lengths(&self, seconds: f64, fps: f64) -> Result<(usize, usize)> {
        ensure!(
            seconds.is_finite() && seconds > 0.0,
            "duration {seconds} must be positive and finite"
        );
        let tail = tail_frames(fps)?;
        let raw = seconds * fps;
        let snapped = if (raw - raw.round()).abs() <= 1e-6 {
            raw.round()
        } else {
            raw
        };
        let stride = self.vae_stride[0];
        let video =
            (((snapped - 1.0 - tail as f64) / stride as f64).ceil() as isize + 1).max(1) as usize;
        let clip = (1 + stride * (video - 1) + tail) as f64 / fps;
        let audio = ((clip * 44_100.0 / 1024.0).ceil() as isize).max(1) as usize;
        Ok((video, audio))
    }

    /// 10-column 4-axis coordinates `[V + A + L, 10]` in `[video | audio | text]` order:
    /// `[text_pos, t, h, w, T, H, W, ref_T, ref_H, ref_W]` with shared `time_pos_fps` clock.
    pub fn sequence_coords(
        &self,
        [t, h, w]: [usize; 3],
        fps: f64,
        audio_len: usize,
        text_len: usize,
    ) -> Result<Vec<f32>> {
        ensure!(t > 0 && h > 0 && w > 0, "empty video grid [{t}, {h}, {w}]");
        let _ = tail_frames(fps)?;
        let stride = self.vae_stride[0];
        let video_secs = (1.0 + ((t - 1) * stride) as f64) / fps;
        let audio_secs = if audio_len > 0 {
            audio_len as f64 / self.audio_latent_fps
        } else {
            0.0
        };
        let seconds = video_secs.max(audio_secs);
        let tpf = self.time_pos_fps as f32;

        let mut video_pos = Vec::with_capacity(t);
        video_pos.push(0.0f32);
        if t > 1 {
            let chunk = ((seconds - 1.0 / fps) / (t - 1) as f64) as f32;
            let first = (1.0 / fps) as f32;
            for idx in 0..(t - 1) {
                video_pos.push((first + chunk * (idx as f32 + 0.5)) * tpf);
            }
        }

        let total = t * h * w + audio_len + text_len;
        let mut coords = Vec::with_capacity(total * 10);
        let mut cursor = 0usize;
        let (tf, hf, wf) = (t as f32, h as f32, w as f32);
        for &tp in &video_pos {
            for hi in 0..h {
                for wi in 0..w {
                    coords.extend_from_slice(&[
                        cursor as f32,
                        tp,
                        hi as f32,
                        wi as f32,
                        tf,
                        hf,
                        wf,
                        tf,
                        hf,
                        wf,
                    ]);
                }
            }
        }
        cursor += 1;

        if audio_len > 0 {
            let step = (seconds / audio_len as f64) as f32;
            let af = audio_len as f32;
            for idx in 0..audio_len {
                let ap = (idx as f32 + 0.5) * step * tpf;
                coords.extend_from_slice(&[
                    cursor as f32,
                    ap,
                    0.0,
                    0.0,
                    af,
                    1.0,
                    1.0,
                    af,
                    1.0,
                    1.0,
                ]);
            }
            cursor += 1;
        }

        if text_len > 0 {
            let lf = text_len as f32;
            for idx in 0..text_len {
                coords.extend_from_slice(&[
                    (cursor + idx) as f32,
                    0.0,
                    0.0,
                    0.0,
                    lf,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                ]);
            }
        }
        Ok(coords)
    }
}

/// Per-row raw diffusion time `[V + A + L]`: video frame 0 is `0.0` when `pin_first_frame` (I2V)
/// else `video_t`, remaining video frames are `video_t`, audio rows are `audio_t`, text rows are
/// `0.0`.
pub fn step_time(
    [t, h, w]: [usize; 3],
    audio_len: usize,
    text_len: usize,
    video_t: f32,
    audio_t: f32,
    pin_first_frame: bool,
) -> Vec<f32> {
    let plane = h * w;
    let video_rows = t * plane;
    let mut time = Vec::with_capacity(video_rows + audio_len + text_len);
    if t > 0 {
        time.resize(plane, if pin_first_frame { 0.0 } else { video_t });
        time.resize(video_rows, video_t);
    }
    time.resize(video_rows + audio_len, audio_t);
    time.resize(video_rows + audio_len + text_len, 0.0);
    time
}

/// Channel-major latent `[z, T, H, W]` to row-major video tokens `[T * H * W, z]` in `(t, h, w)`
/// order.
pub fn video_tokens(latent: &[f32], [z, t, h, w]: [usize; 4]) -> Result<Vec<f32>> {
    let positions = t * h * w;
    ensure!(
        z > 0 && latent.len() == z * positions,
        "latent holds {} values for [{z}, {t}, {h}, {w}]",
        latent.len()
    );
    let mut out = Vec::with_capacity(latent.len());
    for p in 0..positions {
        out.extend((0..z).map(|c| latent[c * positions + p]));
    }
    Ok(out)
}

fn read_u16(bytes: &[u8], off: usize, le: bool) -> Option<u16> {
    let slice: [u8; 2] = bytes.get(off..off + 2)?.try_into().ok()?;
    Some(if le {
        u16::from_le_bytes(slice)
    } else {
        u16::from_be_bytes(slice)
    })
}

fn read_u32(bytes: &[u8], off: usize, le: bool) -> Option<u32> {
    let slice: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
    Some(if le {
        u32::from_le_bytes(slice)
    } else {
        u32::from_be_bytes(slice)
    })
}

fn parse_tiff_orientation(tiff: &[u8]) -> Option<u8> {
    let le = match tiff.get(0..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    if read_u16(tiff, 2, le)? != 42 {
        return None;
    }
    let ifd0 = read_u32(tiff, 4, le)? as usize;
    let count = read_u16(tiff, ifd0, le)? as usize;
    for i in 0..count {
        let entry = ifd0.checked_add(2)?.checked_add(i.checked_mul(12)?)?;
        if read_u16(tiff, entry, le)? == 0x0112 {
            let ty = read_u16(tiff, entry + 2, le)?;
            let n = read_u32(tiff, entry + 4, le)?;
            if ty == 3 && n == 1 {
                let val = read_u16(tiff, entry + 8, le)?;
                if (1..=8).contains(&val) {
                    return Some(val as u8);
                }
            }
            return None;
        }
    }
    None
}

/// Parses `tiff:Orientation` (`1..=8`) from XMP XML attribute or element form.
fn parse_xmp_orientation(xml: &str) -> Option<u8> {
    let key = "tiff:Orientation";
    let mut rest = xml;
    while let Some(pos) = rest.find(key) {
        let after = &rest[pos + key.len()..];
        let trimmed = after.trim_start();
        let val_str = if let Some(s) = trimmed.strip_prefix('=') {
            let s = s.trim_start();
            if let Some(q) = s.strip_prefix('"') {
                q.split('"').next()
            } else if let Some(q) = s.strip_prefix('\'') {
                q.split('\'').next()
            } else {
                None
            }
        } else if let Some(s) = trimmed.strip_prefix('>') {
            s.split('<').next()
        } else {
            None
        };
        if let Some(v) = val_str.and_then(|s| s.trim().parse::<u8>().ok())
            && (1..=8).contains(&v)
        {
            return Some(v);
        }
        rest = after;
    }
    None
}

/// Parses ImageMagick `Raw profile type exif` hex payload and returns TIFF orientation (`1..=8`).
fn parse_raw_profile_exif_orientation(text: &str) -> Option<u8> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let _kind = lines.next()?;
    let _len: usize = lines.next()?.parse().ok()?;
    let hex: Vec<u8> = lines
        .flat_map(|l| l.bytes().filter(|b| !b.is_ascii_whitespace()))
        .collect();
    if hex.len() < 16 || !hex.len().is_multiple_of(2) {
        return None;
    }
    let mut raw = Vec::with_capacity(hex.len() / 2);
    for pair in hex.as_chunks::<2>().0 {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        raw.push(((hi << 4) | lo) as u8);
    }
    let tiff = raw.strip_prefix(b"Exif\0\0").unwrap_or(&raw);
    parse_tiff_orientation(tiff)
}

fn check_png_non_exif_orientation(bytes: &[u8]) -> Result<()> {
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .context("read PNG metadata for orientation check")?;
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let _ = reader.next_frame(&mut buf);
    let _ = reader.finish();
    let info = reader.info();
    let check_chunk = |keyword: &str, text: &str| -> Result<()> {
        if keyword == "Raw profile type exif" {
            if let Some(o) = parse_raw_profile_exif_orientation(text)
                && o != 1
            {
                anyhow::bail!(
                    "PNG Raw profile type exif specifies orientation {o} without eXIf orientation tag; re-save with standard eXIf chunk"
                );
            }
        } else if keyword == "XML:com.adobe.xmp"
            && let Some(o) = parse_xmp_orientation(text)
            && o != 1
        {
            anyhow::bail!(
                "PNG XMP tiff:Orientation={o} without eXIf orientation tag is not supported; re-save with standard eXIf chunk"
            );
        }
        Ok(())
    };
    for c in &info.uncompressed_latin1_text {
        check_chunk(&c.keyword, &c.text)?;
    }
    for c in &info.compressed_latin1_text {
        if c.keyword == "Raw profile type exif" || c.keyword == "XML:com.adobe.xmp" {
            let text = c
                .get_text()
                .with_context(|| format!("decode PNG zTXt chunk {:?}", c.keyword))?;
            check_chunk(&c.keyword, &text)?;
        }
    }
    for c in &info.utf8_text {
        if c.keyword == "Raw profile type exif" || c.keyword == "XML:com.adobe.xmp" {
            let text = c
                .get_text()
                .with_context(|| format!("decode PNG iTXt chunk {:?}", c.keyword))?;
            check_chunk(&c.keyword, &text)?;
        }
    }
    Ok(())
}

/// Reads EXIF orientation (`1..=8`) from JPEG APP1 `Exif\0\0` or PNG `eXIf` chunk; defaults to 1.
/// Errors when no EXIF orientation tag is present but XMP `tiff:Orientation` or PNG
/// `Raw profile type exif` specifies a non-1 orientation.
pub(crate) fn exif_orientation(bytes: &[u8]) -> Result<u8> {
    if bytes.starts_with(&[0xFF, 0xD8]) {
        let mut xmp_orientation = None;
        let mut i = 2usize;
        while i + 1 < bytes.len() {
            while i < bytes.len() && bytes[i] != 0xFF {
                i += 1;
            }
            while i < bytes.len() && bytes[i] == 0xFF {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let marker = bytes[i];
            i += 1;
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
                continue;
            }
            if i + 2 > bytes.len() {
                break;
            }
            let len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
            if len < 2 || i + len > bytes.len() {
                break;
            }
            let payload = &bytes[i + 2..i + len];
            if marker == 0xE1 {
                if let Some(tiff) = payload.strip_prefix(b"Exif\0\0") {
                    if let Some(o) = parse_tiff_orientation(tiff) {
                        return Ok(o);
                    }
                } else if xmp_orientation.is_none()
                    && let Some(xmp) = payload.strip_prefix(b"http://ns.adobe.com/xap/1.0/\0")
                {
                    xmp_orientation = parse_xmp_orientation(&String::from_utf8_lossy(xmp));
                }
            }
            i += len;
        }
        if let Some(o) = xmp_orientation
            && o != 1
        {
            anyhow::bail!(
                "JPEG XMP tiff:Orientation={o} without EXIF orientation tag is not supported; re-save with standard EXIF orientation"
            );
        }
    } else if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let mut saw_profile_or_xmp = false;
        let mut i = 8usize;
        while i + 12 <= bytes.len() {
            let len =
                u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
            let kind = &bytes[i + 4..i + 8];
            let data_start = i + 8;
            let Some(data_end) = data_start.checked_add(len) else {
                break;
            };
            if data_end + 4 > bytes.len() {
                break;
            }
            let data = &bytes[data_start..data_end];
            if kind == b"eXIf" {
                if let Some(o) = parse_tiff_orientation(data) {
                    return Ok(o);
                }
            } else if matches!(kind, b"tEXt" | b"zTXt" | b"iTXt")
                && (data.starts_with(b"Raw profile type exif\0")
                    || data.starts_with(b"XML:com.adobe.xmp\0"))
            {
                saw_profile_or_xmp = true;
            }
            i = data_end + 4;
        }
        if saw_profile_or_xmp {
            check_png_non_exif_orientation(bytes)?;
        }
    }
    Ok(1)
}

/// Applies EXIF orientation `1..=8` to interleaved RGB8 pixels `[height, width, 3]`.
pub(crate) fn apply_exif_orientation(
    pixels: &[u8],
    width: usize,
    height: usize,
    orientation: u8,
) -> (Vec<u8>, usize, usize) {
    if orientation == 1 {
        return (pixels.to_vec(), width, height);
    }
    let (ow, oh) = if orientation >= 5 {
        (height, width)
    } else {
        (width, height)
    };
    let mut out = vec![0u8; ow * oh * 3];
    for dy in 0..oh {
        for dx in 0..ow {
            let (sx, sy) = match orientation {
                2 => (width - 1 - dx, dy),
                3 => (width - 1 - dx, height - 1 - dy),
                4 => (dx, height - 1 - dy),
                5 => (dy, dx),
                6 => (dy, height - 1 - dx),
                7 => (width - 1 - dy, height - 1 - dx),
                8 => (width - 1 - dy, dx),
                _ => (dx, dy),
            };
            let src = (sy * width + sx) * 3;
            let dst = (dy * ow + dx) * 3;
            out[dst..dst + 3].copy_from_slice(&pixels[src..src + 3]);
        }
    }
    (out, ow, oh)
}

/// I2V first-frame preparation: EXIF transpose, center aspect crop (`resizecrop`), Lanczos resize
/// to `(height, width)`, and `2x / 255 - 1` rounded to BF16 as `[3, height, width]` F32.
pub fn first_frame_pixels(encoded: &[u8], (height, width): (usize, usize)) -> Result<Vec<f32>> {
    use crate::media::image::{ResizeRounding, decode_image, resize_lanczos};
    ensure!(
        height > 0 && width > 0,
        "target size {height}x{width} is empty"
    );
    let orientation = exif_orientation(encoded)?;
    let image = decode_image(encoded, None)?;
    ensure!(
        image.width > 0 && image.height > 0,
        "first frame image has no pixels"
    );
    let (pixels, w, h) =
        apply_exif_orientation(&image.pixels, image.width, image.height, orientation);
    let (cropped, cw, ch) = if w == width && h == height {
        (pixels, w, h)
    } else {
        let (new_w, new_h) = if h as f64 / w as f64 > height as f64 / width as f64 {
            (w, ((w * height) as f64 / width as f64) as usize)
        } else {
            (((h * width) as f64 / height as f64) as usize, h)
        };
        let left = ((w - new_w) as f64 / 2.0).round_ties_even() as usize;
        let top = ((h - new_h) as f64 / 2.0).round_ties_even() as usize;
        let right = ((w + new_w) as f64 / 2.0).round_ties_even() as usize;
        let bottom = ((h + new_h) as f64 / 2.0).round_ties_even() as usize;
        let (cw, ch) = (right - left, bottom - top);
        ensure!(
            cw > 0 && ch > 0,
            "center crop of {w}x{h} to {width}x{height} is empty"
        );
        let mut buf = vec![0u8; cw * ch * 3];
        for y in 0..ch {
            let src = ((top + y) * w + left) * 3;
            let dst = y * cw * 3;
            buf[dst..dst + cw * 3].copy_from_slice(&pixels[src..src + cw * 3]);
        }
        (buf, cw, ch)
    };
    let fitted = if cw == width && ch == height {
        cropped
    } else {
        resize_lanczos(
            &cropped,
            [ch, cw, 3],
            [height, width],
            ResizeRounding::Fixed22,
        )?
    };
    let area = height * width;
    let mut out = vec![0f32; 3 * area];
    for p in 0..area {
        for c in 0..3 {
            let v = f32::from(fitted[p * 3 + c]) / 255.0 * 2.0 - 1.0;
            out[c * area + p] = half::bf16::from_f32(v).to_f32();
        }
    }
    Ok(out)
}

/// Video velocity rows `[T*H*W, z]` back to the latent layout `[z, T, H, W]`.
pub fn video_latent(rows: &[f32], z: usize) -> Result<Vec<f32>> {
    ensure!(
        z > 0 && rows.len().is_multiple_of(z),
        "{} video values over {z} channels",
        rows.len()
    );
    let positions = rows.len() / z;
    let mut out = vec![0f32; rows.len()];
    for (p, row) in rows.chunks_exact(z).enumerate() {
        for (c, &v) in row.iter().enumerate() {
            out[c * positions + p] = v;
        }
    }
    Ok(out)
}

/// `sinusoidal_embedding_1d(dim, t)` per row in F32: `[cos | sin]` of `t * 1000 * f_i`,
/// `f_i = exp(-ln(10000) * i / (dim / 2))`.
pub fn time_embedding(time: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let scale = -(10000f64.ln() as f32);
    let freqs: Vec<f32> = (0..half)
        .map(|i| (scale * i as f32 / half as f32).exp())
        .collect();
    let mut out = Vec::with_capacity(time.len() * dim);
    for &t in time {
        let position = t * 1000.0;
        out.extend(freqs.iter().map(|&f| (position * f).cos()));
        out.extend(freqs.iter().map(|&f| (position * f).sin()));
    }
    out
}

/// RoPE inverse frequencies `1 / 10000^(i / num_bands)` in F32.
pub fn freq_bands(num_bands: usize) -> Vec<f32> {
    (0..num_bands)
        .map(|i| 1.0f32 / 10000.0f32.powf(i as f32 / num_bands as f32))
        .collect()
}

/// 4-axis multimodal Fourier RoPE in F32: coords `[rows, 10]`
/// `(text_pos, t, h, w, T, H, W, ref_T, ref_H, ref_W)` and `bands` give `[rows, 8 * bands]` as
/// `[sin text | sin t | sin h | sin w | cos text | cos t | cos h | cos w]`. `text_pos` is used
/// raw; `(t, h, w)` use center `(size - 1) / 2` (0 for `t`) and scale `(ref - 1) / (size - 1)`
/// (1 when both are 1).
pub fn rope_table(coords: &[f32], bands: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        coords.len().is_multiple_of(10) && !bands.is_empty(),
        "coords hold {} values (expected multiple of 10), bands {}",
        coords.len(),
        bands.len()
    );
    let b = bands.len();
    let mut out = Vec::with_capacity(coords.len() / 10 * 8 * b);
    for row in coords.as_chunks::<10>().0 {
        let mut pos = [0f32; 4];
        pos[0] = row[0];
        for axis in 0..3 {
            let (x, size, reference) = (row[1 + axis], row[4 + axis], row[7 + axis]);
            let scale = if reference == 1.0 && size == 1.0 {
                1.0
            } else {
                (reference - 1.0) / (size - 1.0)
            };
            ensure!(
                scale.is_finite(),
                "RoPE scale of coords {row:?} is not finite"
            );
            let center = if axis == 0 { 0.0 } else { (size - 1.0) / 2.0 };
            pos[1 + axis] = (x - center) * scale;
        }
        for f in [f32::sin, f32::cos] {
            for &p in &pos {
                out.extend(bands.iter().map(|&band| f(p * band)));
            }
        }
    }
    Ok(out)
}

/// Conditioning chat rules prefix verbatim (model definition).
const RULES: &str = "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n\
audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n\
请结合参考素材理解后面的 User Prompt。\n\n";
const USER_PROMPT_LABEL: &str = "User Prompt:";

/// Hard limit on raw prompt tokens (excluding chat wrapper).
pub const MAX_TEXT_TOKENS: usize = 16_384;
/// Conditioning layer offset: `hidden_states[-(SKIP_LAYER + 1)]` (layer 61 of 64).
const SKIP_LAYER: usize = 2;

/// Full Qwen3.5 chat-template token ids and `prompt_start` index for `prompt` (T2V/I2V, no
/// references): `<|im_start|>user\n{RULES}User Prompt:` + separately tokenized `"\n"` + `prompt`
/// (hard error above `MAX_TEXT_TOKENS`) + `<|im_end|>\n`. Conditioning slices `[prompt_start..]`.
pub fn text_tokens(text_encoder: &Path, prompt: &str) -> Result<(Vec<u32>, usize)> {
    let tok = crate::format::detok::Shared::load(text_encoder)?;
    let prefix = format!("<|im_start|>user\n{RULES}{USER_PROMPT_LABEL}");
    let mut ids = tok.encode_chat(&prefix)?;
    let delimiter = tok.encode_chat("\n")?;
    let prompt_ids = tok.encode_chat(prompt)?;
    ensure!(
        prompt_ids.len() <= MAX_TEXT_TOKENS,
        "at most {MAX_TEXT_TOKENS} prompt tokens are supported, got {}",
        prompt_ids.len()
    );
    let suffix = tok.encode_chat("<|im_end|>\n")?;
    ids.extend_from_slice(&delimiter);
    let prompt_start = ids.len();
    ids.extend_from_slice(&prompt_ids);
    ids.extend_from_slice(&suffix);
    Ok((ids, prompt_start))
}

/// Decoder layer whose output is the conditioning: `num_hidden_layers - 1 - SKIP_LAYER`.
pub fn conditioning_layer(text_encoder: &Path) -> Result<usize> {
    let spec = crate::model_spec::ModelSpec::read(text_encoder)?;
    spec.layers
        .len()
        .checked_sub(1 + SKIP_LAYER)
        .context("MAGI-2 text encoder has fewer than three layers")
}

/// The capacity `load_text_encoder` binds for a prompt of `rows` tokens: `rows` raised to the Q38 binding's minimum.
#[cfg(feature = "cuda")]
fn text_encoder_capacity(rows: usize) -> usize {
    rows.max(crate::backend::gpu::engine::MIN_CAPACITY)
}

/// The text encoder loaded for prompts of up to `text_encoder_capacity(capacity)` tokens.
#[cfg(feature = "cuda")]
pub fn load_text_encoder(
    text_encoder: &Path,
    capacity: usize,
    options: crate::RunOptions,
) -> Result<crate::generate::model::Model> {
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(options.runtime_dir),
        device_budget_gib: None,
    };
    crate::generate::model::Model::load(
        text_encoder,
        options.device,
        text_encoder_capacity(capacity),
        None,
        settings,
    )
}

/// Full token ids, `prompt_start`, and the sliced BF16 conditioning `[rows, 5120]` (`[prompt_start..]`)
/// of `prompt`.
#[cfg(feature = "cuda")]
pub fn encode_text(
    text_encoder: &Path,
    prompt: &str,
    options: crate::RunOptions,
) -> Result<(Vec<u32>, usize, Vec<half::bf16>)> {
    let (ids, prompt_start) = text_tokens(text_encoder, prompt)?;
    let last = conditioning_layer(text_encoder)?;
    let hidden =
        load_text_encoder(text_encoder, ids.len(), options)?.hidden_after_layer(&ids, last)?;
    ensure!(
        !ids.is_empty() && hidden.len().is_multiple_of(ids.len()),
        "text encoder hidden size {} not divisible by {} tokens",
        hidden.len(),
        ids.len()
    );
    let cols = hidden.len() / ids.len();
    let suffix = hidden[prompt_start * cols..].to_vec();
    ensure!(
        suffix.iter().all(|v| v.is_finite()),
        "the text encoder returned nonfinite features"
    );
    Ok((ids, prompt_start, suffix))
}

#[cfg(test)]
mod tests;
