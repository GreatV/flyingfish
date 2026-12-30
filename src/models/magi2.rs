//! MAGI-2: the diffusion transformer's `arch_config` from `configs/magi2.json`.

pub(crate) mod manifest;

use crate::model_spec::{exact_keys, positive, u32_list};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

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
    /// Reads `base_dir/config.json` (official checkpoint layout, root JSON object).
    pub fn read(base_dir: &Path) -> Result<Self> {
        let path = base_dir.join("config.json");
        let root: Value = serde_json::from_slice(
            &fs::read(&path).with_context(|| format!("read {}", path.display()))?,
        )
        .with_context(|| format!("parse {}", path.display()))?;
        Self::parse(&root)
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

/// Official T2V/I2V sampler constants (`configs/magi2.json` `evaluation_config`).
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
/// Official CLI defaults (model definition `entry.py`).
pub const DEFAULT_SECONDS: f64 = 10.0;
pub const DEFAULT_SIZE: (usize, usize) = (1280, 720);
pub const DEFAULT_FPS: f64 = 25.0;
/// Reference media limits and video rate (model definition `references.py`).
pub const MAX_REFERENCE_IMAGES: usize = 50;
pub const MAX_REFERENCE_VIDEOS: usize = 10;
pub const MAX_REFERENCE_AUDIOS: usize = 10;
pub const MAX_REFERENCE_SECONDS: f64 = 30.0;
pub const REFERENCE_VIDEO_FPS: f64 = 12.5;
pub const REFERENCE_VIDEO_PIXELS: usize = 896 * 512;
const PAD_CELL: usize = 16;
const AUDIO_PLACEHOLDER: &str = "[音频素材]";
/// Reference image `(width, height)` aspect buckets (model definition `references.py`).
pub const IMAGE_BUCKETS: [(usize, usize); 14] = [
    (1024, 1024),
    (1200, 896),
    (896, 1200),
    (1248, 832),
    (832, 1248),
    (1360, 768),
    (768, 1360),
    (1440, 720),
    (720, 1440),
    (1568, 672),
    (1776, 592),
    (592, 1776),
    (2048, 512),
    (512, 2048),
];

/// One ordered R2V reference slot: still image, video (optionally with audio), or standalone audio.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReferenceGroup {
    Image(PathBuf),
    Video {
        video: PathBuf,
        audio: Option<PathBuf>,
    },
    Audio(PathBuf),
}

/// Parses `--reference-groups` (inline JSON list or path to a JSON file) and validates slot shapes
/// and count limits (`<= 50` images, `<= 10` videos, `<= 10` standalone audios).
pub fn parse_reference_groups(spec: &str) -> Result<Vec<ReferenceGroup>> {
    let raw = if Path::new(spec).is_file() {
        fs::read_to_string(spec).with_context(|| format!("read reference groups file {spec}"))?
    } else {
        spec.to_owned()
    };
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let val: Value = serde_json::from_str(&raw).context("parse reference groups JSON")?;
    let list = val
        .as_array()
        .context("reference groups must be a JSON list")?;
    let (mut groups, mut c) = (Vec::with_capacity(list.len()), [0usize; 3]);
    for item in list {
        let o = item
            .as_object()
            .context("each reference group must be an object")?;
        let get = |k| match o.get(k) {
            None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(None),
            Some(Value::String(s)) if s.is_empty() => Ok(None),
            Some(Value::String(s)) => Ok(Some(PathBuf::from(s))),
            Some(_) => bail!("reference paths must be strings"),
        };
        let (img, vid, aud) = (get("image_path")?, get("video_path")?, get("audio_path")?);
        groups.push(match (img, vid, aud) {
            (Some(p), None, None) => {
                c[0] += 1;
                ReferenceGroup::Image(p)
            }
            (None, Some(video), audio) => {
                c[1] += 1;
                ReferenceGroup::Video { video, audio }
            }
            (None, None, Some(p)) => {
                c[2] += 1;
                ReferenceGroup::Audio(p)
            }
            _ => bail!("expected an image, a video with an optional audio, or a standalone audio"),
        });
    }
    let errs: Vec<_> = [
        ("images", c[0], MAX_REFERENCE_IMAGES),
        ("videos", c[1], MAX_REFERENCE_VIDEOS),
        ("standalone audios", c[2], MAX_REFERENCE_AUDIOS),
    ]
    .into_iter()
    .filter(|&(_, n, l)| n > l)
    .map(|(k, n, l)| format!("at most {l} reference {k}, got {n}"))
    .collect();
    ensure!(
        errs.is_empty(),
        "references exceed the limits: {}",
        errs.join("; ")
    );
    Ok(groups)
}

/// Probed container metadata matching `references.py::{video_size,media_seconds,video_has_audio}`.
#[derive(Clone, Debug, PartialEq)]
pub struct MediaProbe {
    pub video_size: Option<(usize, usize)>,
    pub duration: Option<f64>,
    pub has_audio: bool,
}

/// Parses `ffprobe -v error -show_format -show_streams -of json` output.
pub fn parse_ffprobe_json(json_bytes: &[u8]) -> Result<MediaProbe> {
    let v: Value = serde_json::from_slice(json_bytes).context("parse ffprobe JSON")?;
    let duration = v["format"]["duration"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .filter(|d: &f64| d.is_finite() && *d >= 0.0);
    let streams = v["streams"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let has_audio = streams.iter().any(|s| s["codec_type"] == "audio");
    let video_size = streams
        .iter()
        .find(|s| s["codec_type"] == "video" && s["disposition"]["attached_pic"] != 1)
        .and_then(|s| {
            let (mut w, h) = (
                s["width"].as_u64()? as usize,
                s["height"].as_u64()? as usize,
            );
            if let Some((a, b)) = s["sample_aspect_ratio"]
                .as_str()
                .and_then(|r| r.split_once(':'))
                && let (Ok(n), Ok(d)) = (a.parse::<u64>(), b.parse::<u64>())
                && n > 0
                && d > 0
            {
                w = (w as f64 * n as f64 / d as f64).round_ties_even() as usize;
            }
            let num = |x: &Value| x.as_f64().or_else(|| x.as_str()?.parse().ok());
            let rot = s["side_data_list"]
                .as_array()
                .and_then(|a| a.iter().rev().find_map(|d| num(&d["rotation"])))
                .or_else(|| {
                    let (_, v) = s["tags"]
                        .as_object()?
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("rotate"))?;
                    num(v)
                })
                .unwrap_or(0.0);
            Some(if (rot.round_ties_even() as i64).rem_euclid(180) != 0 {
                (h, w)
            } else {
                (w, h)
            })
        });
    Ok(MediaProbe {
        video_size,
        duration,
        has_audio,
    })
}

/// Probes `path` with `ffprobe` (`-show_format -show_streams -of json`).
pub fn probe_media(path: &Path) -> Result<MediaProbe> {
    let p = path
        .to_str()
        .with_context(|| format!("media path is not valid UTF-8: {}", path.display()))?;
    let mut a: Vec<&str> = "-v error -show_format -show_streams -of json"
        .split(' ')
        .collect();
    a.push(p);
    let d = std::time::Duration::from_secs(30);
    let raw = crate::media::tool_stdout("media probing", "ffprobe", &a, d, 4 << 20)
        .with_context(|| format!("probing {}", path.display()))?;
    parse_ffprobe_json(&raw).with_context(|| format!("parsing ffprobe JSON for {}", path.display()))
}

/// Strips same-path video audio without an audio stream and enforces `2–30 s` / `<= 60 s` limits.
pub fn validate_reference_media(groups: &mut [ReferenceGroup]) -> Result<()> {
    let (mut sums, mut cnt, mut errs) = ([0.0f64; 2], [0usize; 2], Vec::new());
    let names = ["videos", "standalone audios"];
    for g in groups.iter_mut() {
        let (slot, dur) = match g {
            ReferenceGroup::Image(_) => continue,
            ReferenceGroup::Video { video, audio } => {
                let pr = probe_media(video)?;
                if audio.as_ref() == Some(video) && !pr.has_audio {
                    *audio = None;
                }
                (0, pr.duration)
            }
            ReferenceGroup::Audio(p) => (1, probe_media(p)?.duration),
        };
        if let Some(s) = dur {
            if !(1.9..=30.1).contains(&s) {
                errs.push(format!(
                    "reference {} run 2-30 s, got {s:.2} s",
                    names[slot]
                ));
            }
            sums[slot] += s;
            cnt[slot] += 1;
        }
    }
    for i in 0..2 {
        if sums[i] > 60.0 + 0.1 * cnt[i] as f64 {
            errs.push(format!(
                "reference {} exceed 60 s ({:.2} s)",
                names[i], sums[i]
            ));
        }
    }
    ensure!(
        errs.is_empty(),
        "references exceed the limits: {}",
        errs.join("; ")
    );
    Ok(())
}

/// Grid `(width, height)` on a `multiple` grid nearest `width / height` within `min(w*h, max_pixels)`.
pub fn area_resize(w0: usize, h0: usize, max_px: usize, mult: usize) -> Result<(usize, usize)> {
    let lim = w0
        .checked_mul(h0)
        .context("video area overflow")?
        .min(max_px);
    let cells = lim / (mult * mult);
    ensure!(
        cells >= 1,
        "source area {} < one {mult}x{mult} cell",
        w0 * h0
    );
    if w0.is_multiple_of(mult) && h0.is_multiple_of(mult) && w0 * h0 <= lim {
        return Ok((w0, h0));
    }
    let s = (lim as f64 / (w0 * h0) as f64).sqrt() / mult as f64;
    let (iw, ih) = (w0 as f64 * s, h0 as f64 * s);
    if iw.min(ih) < 1.0 {
        return Ok(if iw < ih {
            (mult, cells * mult)
        } else {
            (cells * mult, mult)
        });
    }
    let (wf, wc) = ((iw.floor() as usize).max(1), (iw.ceil() as usize).max(1));
    let (hf, hc) = ((ih.floor() as usize).max(1), (ih.ceil() as usize).max(1));
    let ar = w0 as f64 / h0 as f64;
    let cands = [wf, wc]
        .into_iter()
        .flat_map(|w| [hf, hc, hc.min(cells / w).max(1)].map(|h| (w, h)))
        .chain([hf, hc].map(|h| (wc.min(cells / h).max(1), h)));
    let (w, h) = cands
        .filter(|&(w, h)| w * h <= cells)
        .min_by(|&(aw, ah), &(bw, bh)| {
            ((aw as f64 / ah as f64) / ar)
                .ln()
                .abs()
                .total_cmp(&((bw as f64 / bh as f64) / ar).ln().abs())
                .then_with(|| (bw * bh).cmp(&(aw * ah)))
        })
        .with_context(|| {
            format!(
                "area_resize({w0}x{h0}, max_pixels={max_px}, multiple={mult}) found no candidate"
            )
        })?;
    Ok((w * mult, h * mult))
}

fn decode_ffmpeg_rgb(path: &Path, vf: &str, extra: &[&str]) -> Result<Vec<u8>> {
    let p = path
        .to_str()
        .with_context(|| format!("video path is not valid UTF-8: {}", path.display()))?;
    let mut a: Vec<&str> = "-hide_banner -loglevel error -threads 1 -filter_threads 1 -t 30 -i"
        .split(' ')
        .collect();
    a.push(p);
    a.extend("-map 0:V:0 -an -sn -vf".split(' '));
    a.push(vf);
    a.extend_from_slice(extra);
    a.extend("-pix_fmt rgb24 -f rawvideo pipe:1".split(' '));
    let dur = std::time::Duration::from_secs(120);
    crate::media::tool_stdout("video decode", "ffmpeg", &a, dur, 1 << 30)
        .with_context(|| format!("decoding video frames from {}", path.display()))
}

/// Decodes the first 30 s of a reference video at 12.5 fps via `ffmpeg` (`area_resize`, Lanczos),
/// tail-repeating to `4k + 1` frames; returns `(rgb_u8 [T, H, W, 3], [T, H, W])`.
pub fn prepare_reference_video_rgb(path: &Path) -> Result<(Vec<u8>, [usize; 3])> {
    let (sw, sh) = probe_media(path)?
        .video_size
        .with_context(|| format!("no video stream dimensions in {}", path.display()))?;
    let (w, h) = area_resize(sw, sh, REFERENCE_VIDEO_PIXELS, PAD_CELL)?;
    let vf = format!("fps={REFERENCE_VIDEO_FPS}:start_time=0,scale={w}:{h}:flags=lanczos");
    let (mut raw, fb) = (decode_ffmpeg_rgb(path, &vf, &[])?, w * h * 3);
    ensure!(
        !raw.is_empty() && raw.len().is_multiple_of(fb),
        "decoded incomplete video frames from {}: {} bytes for {w}x{h} RGB",
        path.display(),
        raw.len()
    );
    let t = raw.len() / fb;
    let pad = (5 - t % 4) % 4;
    for _ in 0..pad {
        raw.extend_from_within((t - 1) * fb..t * fb);
    }
    Ok((raw, [t + pad, h, w]))
}

/// Decodes a reference video to Wan2.2 F32 input `[3, T, H, W]` in `[-1, 1]` (`x / 127.5 - 1`).
pub fn prepare_reference_video(path: &Path) -> Result<(Vec<f32>, [usize; 3])> {
    let (raw, [t, h, w]) = prepare_reference_video_rgb(path)?;
    let (plane, mut out) = (t * h * w, vec![0.0f32; 3 * t * h * w]);
    for (p, rgb) in raw.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            out[c * plane + p] = f32::from(rgb[c]) / 127.5 - 1.0;
        }
    }
    Ok((out, [t, h, w]))
}

/// Extracts the first 30 s of stereo 44.1 kHz PCM F32 `[S, 2]` via `ffmpeg`, padding leading
/// silence with `aresample=async=1:first_pts=0` when `own_track` is true.
pub(crate) fn extract_reference_audio_raw(path: &Path, own_track: bool) -> Result<Vec<f32>> {
    let p = path
        .to_str()
        .with_context(|| format!("audio path is not valid UTF-8: {}", path.display()))?;
    let mut a: Vec<&str> = "-hide_banner -loglevel error -threads 1 -t 30 -i"
        .split(' ')
        .collect();
    a.extend([p, "-map", "0:a:0", "-vn"]);
    if own_track {
        a.extend(["-af", "aresample=async=1:first_pts=0"]);
    }
    a.extend("-ac 2 -ar 44100 -acodec pcm_f32le -f f32le pipe:1".split(' '));
    let dur = std::time::Duration::from_secs(120);
    let raw = crate::media::tool_stdout("audio decode", "ffmpeg", &a, dur, 64 << 20)
        .with_context(|| format!("decoding reference audio from {}", path.display()))?;
    ensure!(
        !raw.is_empty() && raw.len().is_multiple_of(8),
        "reference audio {} has no decodable stereo samples ({} bytes)",
        path.display(),
        raw.len()
    );
    let pcm: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    ensure!(
        pcm.iter().all(|v| v.is_finite()),
        "reference audio {} contains non-finite samples",
        path.display()
    );
    Ok(pcm)
}

/// Decodes the first 30 s of stereo 44.1 kHz reference audio `[S, 2]` and clamps RMS to `-31 dB`.
pub fn load_reference_audio(path: &Path, own_track: bool) -> Result<Vec<f32>> {
    let mut pcm = extract_reference_audio_raw(path, own_track)?;
    ensure!(
        pcm.len() / 2 >= 1024,
        "reference audio {} has {} stereo samples, need at least 1024",
        path.display(),
        pcm.len() / 2
    );
    let sum_sq: f64 = pcm.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let rms = (sum_sq / pcm.len() as f64).sqrt();
    if rms > 0.0 {
        let scale = (10.0f64.powf(-31.0 / 20.0) / rms).min(1.0) as f32;
        if scale < 1.0 {
            pcm.iter_mut().for_each(|v| *v *= scale);
        }
    }
    Ok(pcm)
}

type QwenVideo = (
    Vec<f32>,
    Vec<crate::media::vision_input::ImageGrid>,
    Vec<f64>,
);

fn check_qwen_resize(p: &Path, (n, h, w): (usize, usize, usize), b: (usize, usize)) -> Result<()> {
    let (h2, w2) = crate::media::image::video_smart_resize((n, h, w), b)?;
    ensure!(
        (h2, w2) == (h, w),
        "reference video {} decoded {n} frames requiring {w2}x{h2}, decoded at {w}x{h}",
        p.display()
    );
    Ok(())
}

fn prepare_qwen_video(path: &Path, budget: (usize, usize)) -> Result<QwenVideo> {
    let pr = probe_media(path)?;
    let (sw, sh) = pr
        .video_size
        .with_context(|| format!("no video stream dimensions in {}", path.display()))?;
    let Some(d) = pr.duration.filter(|s| s.is_finite() && *s > 0.0) else {
        bail!("no positive finite duration in {}", path.display());
    };
    let secs = d.min(MAX_REFERENCE_SECONDS);
    let fps = 2.0f64.min(767.0 / secs);
    let est = ((secs * fps).ceil() as usize).clamp(2, 768);
    let (oh, ow) = crate::media::image::video_smart_resize((est, sh, sw), budget)?;
    let vf = format!("fps={fps:.10},scale={ow}:{oh}:flags=lanczos");
    let (mut raw, fb) = (
        decode_ffmpeg_rgb(path, &vf, &["-frames:v", "768"])?,
        ow * oh * 3,
    );
    ensure!(
        !raw.is_empty() && raw.len().is_multiple_of(fb),
        "decoded incomplete Qwen video frames from {}: {} bytes for {ow}x{oh} RGB",
        path.display(),
        raw.len()
    );
    if raw.len() == fb {
        raw.extend_from_within(..fb);
    }
    let n = raw.len() / fb;
    check_qwen_resize(path, (n, oh, ow), budget)?;
    let (pixels, grids) = crate::media::image::qwen_pack_video_frames(&raw, (n, ow, oh))?;
    let ts = (0..grids.len())
        .map(|k| ((2 * k) as f64 + (2 * k + 1).min(n - 1) as f64) / (2.0 * fps))
        .collect();
    Ok((pixels, grids, ts))
}

/// Shapes of reference latents carried in a DiT forward (`[ref audios | ref images | ref videos]`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReferenceShapes {
    pub audio_lens: Vec<usize>,
    pub audio_parents: Vec<Option<usize>>,
    pub image_grids: Vec<[usize; 2]>,
    pub video_grids: Vec<[usize; 3]>,
}

impl ReferenceShapes {
    /// `(visual_rows, audio_rows)` of all reference latents.
    pub fn rows(&self) -> Result<(usize, usize)> {
        let audio = self.audio_lens.iter().try_fold(0usize, |s, &n| {
            s.checked_add(n).context("MAGI-2 ref audio overflow")
        })?;
        let img = self.image_grids.iter().try_fold(0usize, |s, &[h, w]| {
            h.checked_mul(w)
                .and_then(|n| s.checked_add(n))
                .context("MAGI-2 ref image overflow")
        })?;
        let visual = self.video_grids.iter().try_fold(img, |s, &[t, h, w]| {
            t.checked_mul(h)
                .and_then(|n| n.checked_mul(w))
                .and_then(|n| s.checked_add(n))
                .context("MAGI-2 ref video overflow")
        })?;
        Ok((visual, audio))
    }
}
/// Allowed `(width, height)` output sizes (540p and 720p across the 6 official aspect ratios).
pub const ALLOWED_SIZES: [(usize, usize); 12] = [
    (896, 512),
    (512, 896),
    (832, 624),
    (624, 832),
    (720, 720),
    (1120, 480),
    (1280, 720),
    (720, 1280),
    (1120, 832),
    (832, 1120),
    (960, 960),
    (1472, 640),
];

/// Validates that `(width, height)` is one of the 12 official MAGI-2 output sizes.
pub fn validate_size(width: usize, height: usize) -> Result<()> {
    if ALLOWED_SIZES.contains(&(width, height)) {
        return Ok(());
    }
    let allowed = ALLOWED_SIZES
        .iter()
        .map(|(w, h)| format!("{w}x{h}"))
        .collect::<Vec<_>>()
        .join(", ");
    anyhow::bail!("unsupported MAGI-2 size {width}x{height}; allowed: {allowed}")
}

/// Rational Y4M/MP4 frame rate `(num, den)` for `fps`: `25 -> (25, 1)`, `12.5 -> (25, 2)`.
pub fn rational_fps(fps: f64) -> Result<(u32, u32)> {
    if fps == 25.0 {
        Ok((25, 1))
    } else if fps == 12.5 {
        Ok((25, 2))
    } else {
        anyhow::bail!("unsupported MAGI-2 fps {fps}; allowed: 25, 12.5")
    }
}

/// MAGI-2 markers are `base`, `turbo_vae`, `ear_vae` and `vae/Wan2.2_VAE.pth`.
pub fn is_magi2_dir(root: &Path) -> bool {
    ["base", "turbo_vae", "ear_vae"]
        .iter()
        .any(|name| root.join(name).exists())
        || root.join("vae/Wan2.2_VAE.pth").exists()
}

/// Validates the official MAGI-2 checkpoint directory layout (README) and parses `base/config.json`.
pub fn validate_layout(root: &Path) -> Result<Magi2Spec> {
    let mut missing = Vec::new();
    for rel in [
        "base/config.json",
        "base/audio_latent_stats.safetensors",
        "turbo_vae/config.json",
        "turbo_vae/model.safetensors",
        "text_encoder/config.json",
        "vae/Wan2.2_VAE.pth",
        "ear_vae/pretrained_weight/ear_vae_44k.pyt",
    ] {
        if !root.join(rel).is_file() {
            missing.push(rel);
        }
    }
    if !root.join("base/model.safetensors.index.json").is_file()
        && !root.join("base/model.safetensors").is_file()
    {
        missing.push("base/model.safetensors.index.json (or base/model.safetensors)");
    }
    ensure!(
        missing.is_empty(),
        "MAGI-2 model directory {} is missing: {}",
        root.display(),
        missing.join(", ")
    );
    Magi2Spec::read(&root.join("base"))
}

/// Copies of the last decoded frame appended to a clip: 1 at 25 fps, 0 at 12.5 fps.
pub fn tail_frames(fps: f64) -> Result<usize> {
    Ok(usize::from(rational_fps(fps)?.1 == 1))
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
    pub const OFFICIAL: Self = Self {
        steps: 16,
        shift: 7.0,
        audio_shift: 3.0,
        vae_stride: [4, 16, 16],
        z_dim: 48,
        time_channels: 64,
        audio_latent_fps: 43.066,
        time_pos_fps: 5.0,
        seed: 42,
    };

    /// `(video latent frames, audio latent rows)` of a `seconds` clip at `fps`.
    pub fn latent_lengths(&self, seconds: f64, fps: f64) -> Result<(usize, usize)> {
        ensure!(
            seconds.is_finite() && seconds > 0.0,
            "duration {seconds} must be positive and finite"
        );
        let tail = tail_frames(fps)?;
        let raw = seconds * fps;
        ensure!(
            raw.is_finite() && raw <= (usize::MAX / 4) as f64,
            "duration {seconds}s at {fps} fps exceeds supported frame count"
        );
        let snapped = if (raw - raw.round()).abs() <= 1e-6 {
            raw.round()
        } else {
            raw
        };
        let stride = self.vae_stride[0];
        let video =
            (((snapped - 1.0 - tail as f64) / stride as f64).ceil() as isize + 1).max(1) as usize;
        let clip = (1 + stride * (video - 1) + tail) as f64 / fps;
        let raw_audio = clip * 44_100.0 / 1024.0;
        ensure!(
            raw_audio.is_finite() && raw_audio <= (usize::MAX / 4) as f64,
            "duration {seconds}s at {fps} fps exceeds supported audio length"
        );
        let audio = (raw_audio.ceil() as isize).max(1) as usize;
        Ok((video, audio))
    }

    /// 10-column 4-axis coordinates `[V + A + L, 10]` in `[video | audio | text]` order:
    /// `[text_pos, t, h, w, T, H, W, ref_T, ref_H, ref_W]` with shared `time_pos_fps` clock.
    pub fn sequence_coords(
        &self,
        grid: [usize; 3],
        fps: f64,
        audio_len: usize,
        text_len: usize,
    ) -> Result<Vec<f32>> {
        self.sequence_coords_with_refs(grid, fps, audio_len, text_len, &ReferenceShapes::default())
    }

    /// 10-column 4-axis coordinates in `[video | audio | text | ref_audios | ref_images | ref_videos]`
    /// order matching `data_proxy.py::_coords` (model definition).
    pub fn sequence_coords_with_refs(
        &self,
        [t, h, w]: [usize; 3],
        fps: f64,
        audio_len: usize,
        text_len: usize,
        refs: &ReferenceShapes,
    ) -> Result<Vec<f32>> {
        ensure!(t > 0 && h > 0 && w > 0, "empty video grid [{t}, {h}, {w}]");
        ensure!(
            refs.audio_lens.len() == refs.audio_parents.len(),
            "reference audio count {} != parent count {}",
            refs.audio_lens.len(),
            refs.audio_parents.len()
        );
        let _ = tail_frames(fps)?;
        let stride = self.vae_stride[0];
        let v_secs = |lt: usize, rate: f64| {
            if lt == 0 {
                0.0
            } else {
                (1.0 + ((lt - 1) * stride) as f64) / rate
            }
        };
        let a_secs = |n: usize| {
            if n == 0 {
                0.0
            } else {
                n as f64 / self.audio_latent_fps
            }
        };
        let seconds = v_secs(t, fps).max(a_secs(audio_len));
        let tpf = self.time_pos_fps as f32;
        let v_pos = |lt: usize, rate: f64, span: f64| -> Vec<f32> {
            let mut pos = Vec::with_capacity(lt);
            pos.push(0.0f32);
            if lt > 1 {
                let (chunk, first) = (
                    ((span - 1.0 / rate) / (lt - 1) as f64) as f32,
                    (1.0 / rate) as f32,
                );
                pos.extend((0..(lt - 1)).map(|i| (first + chunk * (i as f32 + 0.5)) * tpf));
            }
            pos
        };
        let (ref_vis, ref_aud) = refs.rows()?;
        let mut coords =
            Vec::with_capacity((t * h * w + audio_len + text_len + ref_vis + ref_aud) * 10);
        let mut cursor = 0usize;
        let push = |out: &mut Vec<f32>, grp: usize, [gt, gh, gw]: [usize; 3], ts: &[f32]| {
            let (tf, hf, wf) = (gt as f32, gh as f32, gw as f32);
            for &tp in ts {
                for hi in 0..gh {
                    for wi in 0..gw {
                        out.extend_from_slice(&[
                            grp as f32, tp, hi as f32, wi as f32, tf, hf, wf, tf, hf, wf,
                        ]);
                    }
                }
            }
        };
        push(&mut coords, cursor, [t, h, w], &v_pos(t, fps, seconds));
        cursor += 1;
        if audio_len > 0 {
            let step = (seconds / audio_len as f64) as f32;
            let ts: Vec<f32> = (0..audio_len)
                .map(|i| (i as f32 + 0.5) * step * tpf)
                .collect();
            push(&mut coords, cursor, [audio_len, 1, 1], &ts);
            cursor += 1;
        }
        if text_len > 0 {
            let lf = text_len as f32;
            for i in 0..text_len {
                let row = [
                    (cursor + i) as f32,
                    0.0,
                    0.0,
                    0.0,
                    lf,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                ];
                coords.extend_from_slice(&row);
            }
            cursor += text_len + 1;
        }
        let mut paired = vec![None; refs.video_grids.len()];
        for (k, &p) in refs.audio_parents.iter().enumerate() {
            if let Some(p) = p {
                ensure!(
                    p < refs.video_grids.len(),
                    "ref audio {k} parent video {p} out of range"
                );
                paired[p] = Some(k);
            }
        }
        let (mut start, tpf64) = ((seconds + 1.0) * self.time_pos_fps, self.time_pos_fps);
        let mut slot = |span: f64| {
            let s = (cursor, start as f32);
            cursor += 1;
            start += (span + 1.0) * tpf64;
            s
        };
        let mut audio_where = vec![(0usize, 0.0f32); refs.audio_lens.len()];
        for (k, (&n, &p)) in refs.audio_lens.iter().zip(&refs.audio_parents).enumerate() {
            ensure!(n > 0, "empty reference audio {k}");
            if p.is_none() {
                audio_where[k] = slot(a_secs(n));
            }
        }
        let mut image_where = Vec::with_capacity(refs.image_grids.len());
        for &[ih, iw] in &refs.image_grids {
            ensure!(ih > 0 && iw > 0, "empty reference image grid");
            image_where.push(slot(0.0));
        }
        let mut video_where = Vec::with_capacity(refs.video_grids.len());
        for (k, &[vt, vh, vw]) in refs.video_grids.iter().enumerate() {
            ensure!(vt > 0 && vh > 0 && vw > 0, "empty reference video grid {k}");
            let span = v_secs(vt, REFERENCE_VIDEO_FPS)
                .max(paired[k].map_or(0.0, |ak| a_secs(refs.audio_lens[ak])));
            video_where.push(slot(span));
        }
        let audio_step = (1.0 / self.audio_latent_fps) as f32;
        for (k, (&n, &p)) in refs.audio_lens.iter().zip(&refs.audio_parents).enumerate() {
            let (grp, t0) = p.map_or(audio_where[k], |p| video_where[p]);
            let ts: Vec<f32> = (0..n)
                .map(|i| t0 + (i as f32 + 0.5) * audio_step * tpf)
                .collect();
            push(&mut coords, grp, [n, 1, 1], &ts);
        }
        for (&[ih, iw], &(grp, t0)) in refs.image_grids.iter().zip(&image_where) {
            push(&mut coords, grp, [1, ih, iw], &[t0]);
        }
        for (&[vt, vh, vw], &(grp, t0)) in refs.video_grids.iter().zip(&video_where) {
            let ts: Vec<f32> = v_pos(vt, REFERENCE_VIDEO_FPS, v_secs(vt, REFERENCE_VIDEO_FPS))
                .into_iter()
                .map(|p| t0 + p)
                .collect();
            push(&mut coords, grp, [vt, vh, vw], &ts);
        }
        Ok(coords)
    }
}

/// Per-row raw diffusion time `[V + A + L]`: video frame 0 is `0.0` when `pin_first_frame` (I2V)
/// else `video_t`, remaining video frames are `video_t`, audio rows are `audio_t`, text rows are
/// `0.0`.
pub fn step_time(
    grid: [usize; 3],
    audio_len: usize,
    text_len: usize,
    video_t: f32,
    audio_t: f32,
    pin_first_frame: bool,
) -> Vec<f32> {
    step_time_with_refs(
        grid,
        audio_len,
        text_len,
        0,
        video_t,
        audio_t,
        pin_first_frame,
    )
}

/// Per-row raw diffusion time `[V + A + L + R]`, appending `ref_rows` zeros for reference tokens.
pub fn step_time_with_refs(
    [t, h, w]: [usize; 3],
    audio_len: usize,
    text_len: usize,
    ref_rows: usize,
    video_t: f32,
    audio_t: f32,
    pin_first_frame: bool,
) -> Vec<f32> {
    let plane = h * w;
    let video_rows = t * plane;
    let mut time = Vec::with_capacity(video_rows + audio_len + text_len + ref_rows);
    if t > 0 {
        time.resize(plane, if pin_first_frame { 0.0 } else { video_t });
        time.resize(video_rows, video_t);
    }
    time.resize(video_rows + audio_len, audio_t);
    time.resize(video_rows + audio_len + text_len + ref_rows, 0.0);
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
    let info = reader.info();
    crate::media::image::checked_pixels(info.width as usize, info.height as usize)?;
    let mut buf = vec![
        0u8;
        reader
            .output_buffer_size()
            .context("PNG output size overflow")?
    ];
    reader
        .next_frame(&mut buf)
        .context("read PNG frame for orientation")?;
    reader.finish().context("read trailing PNG metadata")?;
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
    use crate::media::image::{ResizeRounding, resize_lanczos};
    ensure!(
        height > 0 && width > 0,
        "target size {height}x{width} is empty"
    );
    let (pixels, w, h) = decode_upright_rgb(encoded)?;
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

/// Decodes and EXIF-transposes an encoded image to upright RGB8 `(pixels, width, height)`.
fn decode_upright_rgb(encoded: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
    let orientation = exif_orientation(encoded)?;
    let image = crate::media::image::decode_image(encoded, None)?;
    ensure!(
        image.width > 0 && image.height > 0,
        "reference image has no pixels"
    );
    Ok(apply_exif_orientation(
        &image.pixels,
        image.width,
        image.height,
        orientation,
    ))
}

/// Nearest aspect bucket `(width, height)` in `IMAGE_BUCKETS` by log-aspect distance.
pub fn select_image_bucket(width: usize, height: usize) -> (usize, usize) {
    let target = (width as f64 / height as f64).ln();
    IMAGE_BUCKETS
        .into_iter()
        .min_by(|&(aw, ah), &(bw, bh)| {
            (target - (aw as f64 / ah as f64).ln())
                .abs()
                .total_cmp(&(target - (bw as f64 / bh as f64).ln()).abs())
        })
        .expect("IMAGE_BUCKETS is non-empty")
}

/// Base reference image RGB8 `[height, width, 3]`: EXIF transpose, nearest `IMAGE_BUCKETS`
/// selection, Lanczos fit on black with each side's pad rounded to whole 16 px VAE cells.
pub fn prepare_reference_image_rgb(encoded: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
    use crate::media::image::{ResizeRounding, resize_lanczos};
    let (pixels, w, h) = decode_upright_rgb(encoded)?;
    let (bw, bh) = select_image_bucket(w, h);
    let (fit_w, fit_h) = match (w as f64 / h as f64).total_cmp(&(bw as f64 / bh as f64)) {
        std::cmp::Ordering::Greater => (
            bw,
            (h as f64 / w as f64 * bw as f64).round_ties_even() as usize,
        ),
        std::cmp::Ordering::Less => (
            (w as f64 / h as f64 * bh as f64).round_ties_even() as usize,
            bh,
        ),
        std::cmp::Ordering::Equal => (bw, bh),
    };
    let (pw, ph, cell) = (bw - fit_w, bh - fit_h, |p: usize| {
        (p + PAD_CELL / 2) / PAD_CELL * PAD_CELL
    });
    let (l, r, t, b) = (
        cell(pw / 2),
        cell(pw - pw / 2),
        cell(ph / 2),
        cell(ph - ph / 2),
    );
    let (l, t, dw, dh) = if l + r >= bw || t + b >= bh {
        (pw / 2, ph / 2, fit_w, fit_h)
    } else {
        (l, t, bw - l - r, bh - t - b)
    };
    ensure!(dw > 0 && dh > 0, "empty reference image fit in {bw}x{bh}");
    let fitted = if (dw, dh) == (w, h) {
        pixels
    } else {
        resize_lanczos(&pixels, [h, w, 3], [dh, dw], ResizeRounding::Fixed22)?
    };
    let mut canvas = vec![0u8; bh * bw * 3];
    for y in 0..dh {
        canvas[((t + y) * bw + l) * 3..((t + y) * bw + l + dw) * 3]
            .copy_from_slice(&fitted[y * dw * 3..(y + 1) * dw * 3]);
    }
    Ok((canvas, bh, bw))
}

/// Base reference image F32 `[3, height, width]` in `[-1, 1]` (`x / 127.5 - 1`, no BF16 rounding)
/// ready for `ImageEncoder::encode`.
pub fn prepare_reference_image(encoded: &[u8]) -> Result<(Vec<f32>, usize, usize)> {
    let (rgb, h, w) = prepare_reference_image_rgb(encoded)?;
    let (area, mut out) = (h * w, vec![0f32; 3 * h * w]);
    for (p, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            out[c * area + p] = f32::from(px[c]) / 127.5 - 1.0;
        }
    }
    Ok((out, h, w))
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
    let encoded = text_multimodal_input(text_encoder, prompt, &[])?;
    Ok((encoded.input_ids, encoded.prompt_start))
}

/// Decoder layer whose output is the conditioning: `num_hidden_layers - 1 - SKIP_LAYER`.
pub fn conditioning_layer(text_encoder: &Path) -> Result<usize> {
    let spec = crate::model_spec::ModelSpec::read(text_encoder)?;
    spec.layers
        .len()
        .checked_sub(1 + SKIP_LAYER)
        .context("MAGI-2 text encoder has fewer than three layers")
}

#[cfg(feature = "cuda")]
fn text_encoder_capacity(rows: usize) -> usize {
    rows.max(crate::backend::gpu::engine::MIN_CAPACITY)
}

#[cfg(feature = "cuda")]
fn text_encoder_settings(runtime_dir: PathBuf) -> crate::backend::Settings {
    crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(runtime_dir),
        device_budget_gib: None,
    }
}

/// The text encoder loaded for prompts of up to `text_encoder_capacity(capacity)` tokens.
#[cfg(feature = "cuda")]
pub fn load_text_encoder(
    text_encoder: &Path,
    capacity: usize,
    options: crate::RunOptions,
) -> Result<crate::generate::model::Model> {
    crate::generate::model::Model::load(
        text_encoder,
        options.device,
        text_encoder_capacity(capacity),
        None,
        text_encoder_settings(options.runtime_dir),
    )
}

/// Packed Qwen3.5 multimodal input for a MAGI-2 prompt and its reference media.
pub struct EncodedPromptInput {
    pub input_ids: Vec<u32>,
    pub modality_ids: Vec<u8>,
    pub grids: Vec<crate::media::vision_input::ImageGrid>,
    pub pixel_values: Vec<f32>,
    pub prompt_start: usize,
}

/// Builds Qwen3.5 multimodal token ids, modality masks, packed reference images, and `prompt_start`
/// matching `text_encoder.py::_inputs` (model definition).
pub fn text_multimodal_input(
    text_encoder: &Path,
    prompt: &str,
    groups: &[ReferenceGroup],
) -> Result<EncodedPromptInput> {
    let tok = crate::format::detok::Shared::load(text_encoder)?;
    let spec = crate::model_spec::ModelSpec::read(text_encoder)?;
    let processor = groups
        .iter()
        .any(|g| matches!(g, ReferenceGroup::Image(_)))
        .then(|| {
            crate::media::image::Processor::load(text_encoder, None)?
                .context("MAGI-2 text encoder lacks Qwen image processor configuration")
        })
        .transpose()?;
    let mut out = EncodedPromptInput {
        input_ids: Vec::new(),
        modality_ids: Vec::new(),
        grids: Vec::new(),
        pixel_values: Vec::new(),
        prompt_start: 0,
    };
    let mut pending = format!("<|im_start|>user\n{RULES}");
    let push_text = |s: &str, o: &mut EncodedPromptInput| -> Result<()> {
        let enc = tok.encode_chat(s)?;
        o.modality_ids.resize(o.modality_ids.len() + enc.len(), 0);
        o.input_ids.extend_from_slice(&enc);
        Ok(())
    };
    let push_tok = |o: &mut EncodedPromptInput, t: u32, m: u8, n: usize| {
        o.input_ids.resize(o.input_ids.len() + n, t);
        o.modality_ids.resize(o.modality_ids.len() + n, m);
    };
    let push_span = |v: &crate::model_spec::VisionConfig,
                     g: crate::media::vision_input::ImageGrid,
                     (tid, mid): (u32, u8),
                     o: &mut EncodedPromptInput|
     -> Result<()> {
        push_tok(o, v.start_token, 0, 1);
        push_tok(o, tid, mid, g.feature_rows(v.merge)?);
        push_tok(o, v.end_token, 0, 1);
        o.grids.push(g);
        Ok(())
    };
    let mut cnt = [0usize; 3];
    for (idx, group) in groups.iter().enumerate() {
        let ord = idx + 1;
        match group {
            ReferenceGroup::Image(path) => {
                cnt[0] += 1;
                pending.push_str(&format!("ref_{ord} / figure_{}: ", cnt[0]));
                push_text(&pending, &mut out)?;
                pending.clear();
                let v = spec
                    .vision
                    .as_ref()
                    .context("text encoder lacks vision config")?;
                let bytes = fs::read(path)
                    .with_context(|| format!("reading reference image {}", path.display()))?;
                let (pixels, width, height) = decode_upright_rgb(&bytes)
                    .with_context(|| format!("decoding reference image {}", path.display()))?;
                let p = processor
                    .as_ref()
                    .context("image processor missing")?
                    .prepare_rgb(&crate::media::image::RgbImage {
                        width,
                        height,
                        pixels,
                    })?;
                ensure!(
                    p.grids.len() == 1,
                    "expected one Qwen grid for {}",
                    path.display()
                );
                push_span(v, p.grids[0], (v.image_token, 1), &mut out)?;
                out.pixel_values.extend_from_slice(&p.pixel_values);
                pending.push('\n');
            }
            ReferenceGroup::Video { video, .. } => {
                cnt[1] += 1;
                pending.push_str(&format!("ref_{ord} / video_{}: ", cnt[1]));
                push_text(&pending, &mut out)?;
                pending.clear();
                let v = spec
                    .vision
                    .as_ref()
                    .context("text encoder lacks vision config")?;
                let cfg_path = text_encoder.join("video_preprocessor_config.json");
                let cfg_bytes = fs::read(&cfg_path)
                    .with_context(|| format!("reading {}", cfg_path.display()))?;
                let cfg: Value = serde_json::from_slice(&cfg_bytes)
                    .with_context(|| format!("parsing {}", cfg_path.display()))?;
                let sz = &cfg["size"];
                let (lo, hi) = (
                    sz["shortest_edge"].as_u64().with_context(|| {
                        format!("{} missing size.shortest_edge", cfg_path.display())
                    })?,
                    sz["longest_edge"].as_u64().with_context(|| {
                        format!("{} missing size.longest_edge", cfg_path.display())
                    })?,
                );
                let (vpix, vgrids, ts) = prepare_qwen_video(video, (lo as usize, hi as usize))?;
                push_tok(&mut out, v.start_token, 0, 1);
                for (&g, t) in vgrids.iter().zip(&ts) {
                    push_text(&format!("<{t:.1} seconds>"), &mut out)?;
                    push_span(v, g, (v.video_token, 2), &mut out)?;
                }
                push_tok(&mut out, v.end_token, 0, 1);
                out.pixel_values.extend_from_slice(&vpix);
                pending.push('\n');
            }
            ReferenceGroup::Audio(_) => {
                cnt[2] += 1;
                pending.push_str(&format!(
                    "ref_{ord} / audio_{}: {AUDIO_PLACEHOLDER}\n",
                    cnt[2]
                ));
            }
        }
    }
    pending.push_str(USER_PROMPT_LABEL);
    push_text(&pending, &mut out)?;
    push_text("\n", &mut out)?;
    out.prompt_start = out.input_ids.len();
    let prompt_ids = tok.encode_chat(prompt)?;
    ensure!(
        prompt_ids.len() <= MAX_TEXT_TOKENS,
        "at most {MAX_TEXT_TOKENS} prompt tokens, got {}",
        prompt_ids.len()
    );
    out.input_ids.extend_from_slice(&prompt_ids);
    out.modality_ids
        .resize(out.modality_ids.len() + prompt_ids.len(), 0);
    push_text("<|im_end|>\n", &mut out)?;
    Ok(out)
}

/// Full token ids, `prompt_start`, and the sliced BF16 conditioning `[rows, 5120]` (`[prompt_start..]`)
/// of `prompt` conditioned on `groups` (one-image-at-a-time vision tower when images are present).
#[cfg(feature = "cuda")]
pub fn encode_text_with_refs(
    text_encoder: &Path,
    prompt: &str,
    groups: &[ReferenceGroup],
    options: crate::RunOptions,
) -> Result<(Vec<u32>, usize, Vec<half::bf16>)> {
    use crate::generate::model::Model as TextModel;
    use crate::media::vision_input::MultimodalInput;
    let e = text_multimodal_input(text_encoder, prompt, groups)?;
    let last = conditioning_layer(text_encoder)?;
    let hidden = if e.grids.is_empty() {
        load_text_encoder(text_encoder, e.input_ids.len(), options)?
            .hidden_after_layer(&e.input_ids, last)?
    } else {
        let mm = MultimodalInput {
            input_ids: &e.input_ids,
            modality_ids: &e.modality_ids,
            pixel_values: &e.pixel_values,
            grids: &e.grids,
            audio: &[],
        };
        let cap = text_encoder_capacity(e.input_ids.len());
        let cfg = text_encoder_settings(options.runtime_dir);
        TextModel::load_multimodal_per_image(text_encoder, options.device, cap, cfg, &mm)?
            .hidden_after_layer_multimodal(&mm, last)?
    };
    let len = e.input_ids.len();
    ensure!(
        len > 0 && hidden.len().is_multiple_of(len),
        "text encoder hidden size mismatch"
    );
    let suffix = hidden[e.prompt_start * (hidden.len() / len)..].to_vec();
    ensure!(
        suffix.iter().all(|v| v.is_finite()),
        "the text encoder returned nonfinite features"
    );
    Ok((e.input_ids, e.prompt_start, suffix))
}

#[cfg(test)]
mod tests;
