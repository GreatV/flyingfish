//! MAGI-2-preview: the preview transformer's `arch_config` from the publisher's `configs/magi2_preview.json`.

pub(crate) mod manifest;

use crate::model_spec::{equal, exact_keys, positive, u32_list};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fs, path::Path};

#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::ExpertPool;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::Layer;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::Model;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::Refiner;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::RefinerLayer;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::RefinerSpec;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::Tokens;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::Velocity;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::Window;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::WindowPlan;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::audio::AudioDecoder;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::image::ImageEncoder;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::render::Output;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::render::Pipeline;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::render::Reference;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::render::Request;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::magi2::video::VideoDecoder;

/// Per-modality grouped weights: video, audio, text.
pub const MODALITIES: usize = 3;

const ARCH_KEYS: [&str; 16] = [
    "num_layers",
    "hidden_size",
    "head_dim",
    "num_query_groups",
    "video_in_channels",
    "audio_in_channels",
    "text_in_channels",
    "params_dtype",
    "intermediate_factor",
    "mm_layers",
    "activation_type",
    "attn_softcap",
    "attn_gating",
    "attn_sinks",
    "mhc_config",
    "moe_config",
];

const MOE_KEYS: [&str; 10] = [
    "num_experts",
    "top_k",
    "score_func",
    "route_norm",
    "route_scale",
    "moe_layers",
    "expert_intermediate_size",
    "shared_expert_intermediate_size",
    "modality_specific_expert_intermediate_size",
    "num_heads",
];

#[derive(Clone, Debug, PartialEq)]
pub struct Magi2Spec {
    pub layers: usize,
    pub hidden: usize,
    pub head_dim: usize,
    /// `hidden / head_dim`.
    pub heads: usize,
    /// `num_query_groups`.
    pub kv_heads: usize,
    pub video_in: usize,
    pub audio_in: usize,
    pub text_in: usize,
    /// Gated dense MLP width: `hidden * intermediate_factor * 2 / 3` rounded down to a multiple of 128.
    pub dense_ffn: usize,
    /// Layers whose attention and dense MLP carry one weight set per modality.
    pub mm_layers: Vec<usize>,
    /// mHC residual streams; the residual row is `streams * hidden` wide.
    pub streams: usize,
    pub sink_tokens: usize,
    pub moe: Magi2Moe,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Magi2Moe {
    pub layers: Vec<usize>,
    pub experts: usize,
    pub top_k: usize,
    /// Routing heads; each routes a `hidden / heads` slice among its own `experts`.
    pub heads: usize,
    pub route_scale: f32,
    pub expert_ffn: usize,
    pub shared_ffn: usize,
    pub modality_ffn: usize,
}

impl Magi2Spec {
    /// Reads `arch_config` of the publisher's preview config file.
    pub fn read(config: &Path) -> Result<Self> {
        let root: Value = serde_json::from_slice(
            &fs::read(config).with_context(|| format!("read {}", config.display()))?,
        )
        .with_context(|| format!("parse {}", config.display()))?;
        Self::parse(root.get("arch_config").context("missing arch_config")?)
    }

    pub fn parse(arch: &Value) -> Result<Self> {
        exact_keys(arch, &ARCH_KEYS, "MAGI-2 arch_config")?;
        equal(arch, "params_dtype", "bfloat16".into())?;
        equal(arch, "activation_type", "swiglu7".into())?;
        equal(arch, "attn_softcap", (-1.0).into())?;
        let n = |v: &Value, key| positive(v, key).map(|n| n as usize);
        let section = |key: &str, keys: &[&str]| -> Result<&Value> {
            let v = arch.get(key).with_context(|| format!("missing {key}"))?;
            exact_keys(v, keys, key)?;
            equal(v, "enable", true.into())?;
            Ok(v)
        };
        section("attn_gating", &["enable"])?;
        let sinks = section("attn_sinks", &["enable", "sink_token_num"])?;
        let mhc = section("mhc_config", &["enable", "num_stream", "alpha_init"])?;
        let moe = arch.get("moe_config").context("missing moe_config")?;
        exact_keys(moe, &MOE_KEYS, "moe_config")?;
        equal(moe, "score_func", "sigmoid".into())?;
        equal(moe, "route_norm", true.into())?;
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
        let moe_heads = n(moe, "num_heads")?;
        ensure!(
            hidden % head_dim == 0 && hidden % moe_heads == 0,
            "hidden_size {hidden} does not split into heads of {head_dim} and {moe_heads} routing heads"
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
            heads: hidden / head_dim,
            kv_heads: n(arch, "num_query_groups")?,
            video_in: n(arch, "video_in_channels")?,
            audio_in: n(arch, "audio_in_channels")?,
            text_in: n(arch, "text_in_channels")?,
            dense_ffn: hidden * n(arch, "intermediate_factor")? * 2 / 3 / 128 * 128,
            mm_layers: list(arch, "mm_layers")?,
            streams: n(mhc, "num_stream")?,
            sink_tokens: n(sinks, "sink_token_num")?,
            moe: Magi2Moe {
                layers: list(moe, "moe_layers")?,
                experts: n(moe, "num_experts")?,
                top_k: n(moe, "top_k")?,
                heads: moe_heads,
                route_scale,
                expert_ffn: n(moe, "expert_intermediate_size")?,
                shared_ffn: n(moe, "shared_expert_intermediate_size")?,
                modality_ffn: n(moe, "modality_specific_expert_intermediate_size")?,
            },
        })
    }

    /// Weight sets of layer `layer`'s attention and dense MLP.
    pub fn modalities(&self, layer: usize) -> usize {
        if self.mm_layers.contains(&layer) {
            MODALITIES
        } else {
            1
        }
    }
}

/// `evaluation_config` of the publisher's preview config as the text-to-video sampler uses it.
/// Guidance variants, patching and time tokens the sampler does not implement are rejected.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    pub fps: f64,
    pub shift: f64,
    pub steps: usize,
    pub video_guidance: f32,
    pub audio_guidance: f32,
    /// `[t, h, w]` VAE stride.
    pub vae_stride: [usize; 3],
    pub z_dim: usize,
    /// Leading residual columns the diffusion-time embedding replaces.
    pub time_channels: usize,
    pub audio_latent_fps: f64,
}

/// Audio latent width of the preview pipeline (`audio_latent_dim`).
pub const AUDIO_LATENT: usize = 64;

impl SamplerConfig {
    pub fn read(config: &Path) -> Result<Self> {
        let root: Value = serde_json::from_slice(
            &fs::read(config).with_context(|| format!("read {}", config.display()))?,
        )
        .with_context(|| format!("parse {}", config.display()))?;
        let e = root
            .get("evaluation_config")
            .context("missing evaluation_config")?;
        let d = e
            .get("data_proxy_config")
            .context("missing data_proxy_config")?;
        let get = |v: &Value, key: &str| -> Result<Value> {
            v.get(key)
                .cloned()
                .with_context(|| format!("missing {key}"))
        };
        let number = |v: &Value, key: &str| -> Result<f64> {
            get(v, key)?
                .as_f64()
                .with_context(|| format!("{key} is not a number"))
        };
        for (v, key, expected) in [
            (e, "use_cfg_trick", Value::from(false)),
            (e, "use_dynamic_cfg", false.into()),
            (e, "use_skimmed_cfg_linear", false.into()),
            (e, "cfg_rescale", 0.0.into()),
            (e, "use_negative_prompt", true.into()),
            (e, "patch_size", vec![1, 1, 1].into()),
            (d, "t_patch_size", 1.into()),
            (d, "patch_size", 1.into()),
            (d, "spatial_rope_interpolation", "extra".into()),
            (d, "add_time_token", false.into()),
            (d, "time_aligned_rope", false.into()),
        ] {
            ensure!(
                get(v, key)? == expected,
                "{key} = {} is not implemented; the sampler runs {expected}",
                get(v, key)?
            );
        }
        let stride = u32_list(e, "vae_stride")?;
        ensure!(stride.len() == 3, "vae_stride {stride:?}");
        let time_channels = number(d, "time_channel_dim")? as usize;
        ensure!(
            time_channels > 0 && time_channels.is_multiple_of(2),
            "time_channel_dim {time_channels} is not a positive even width"
        );
        Ok(Self {
            fps: number(e, "fps")?,
            shift: number(e, "shift")?,
            steps: number(e, "num_inference_steps")? as usize,
            video_guidance: number(e, "video_txt_guidance_scale")? as f32,
            audio_guidance: number(e, "audio_txt_guidance_scale")? as f32,
            vae_stride: [stride[0] as usize, stride[1] as usize, stride[2] as usize],
            z_dim: number(e, "z_dim")? as usize,
            time_channels,
            audio_latent_fps: number(d, "audio_latent_fps")?,
        })
    }

    /// `(video latent frames, audio latent rows)` of `seconds`: `round(seconds * fps * 2)` frames
    /// and `round(seconds * audio_latent_fps)` rows, ties to even.
    pub fn lengths(&self, seconds: f64) -> Result<(usize, usize)> {
        let frames = (seconds * self.fps * 2.0).round_ties_even();
        let audio = (seconds * self.audio_latent_fps).round_ties_even();
        ensure!(
            frames >= 1.0 && audio >= 1.0,
            "{seconds} s gives {frames} frames, {audio} audio rows"
        );
        Ok((
            (frames as usize - 1) / self.vae_stride[0] + 1,
            audio as usize,
        ))
    }
}

/// `get_coords`: rows `(t, h, w, T, H, W, ref T, ref H, ref W)` over the `[T, H, W]` grid in
/// `(t, h, w)` order, each index plus `offset`.
pub fn grid_coords(shape: [usize; 3], reference: [usize; 3], offset: [i64; 3]) -> Vec<f32> {
    let meta = [
        shape[0],
        shape[1],
        shape[2],
        reference[0],
        reference[1],
        reference[2],
    ]
    .map(|n| n as f32);
    let mut out = Vec::with_capacity(shape.iter().product::<usize>() * 9);
    for t in 0..shape[0] {
        for h in 0..shape[1] {
            for w in 0..shape[2] {
                out.extend([
                    (t as i64 + offset[0]) as f32,
                    (h as i64 + offset[1]) as f32,
                    (w as i64 + offset[2]) as f32,
                ]);
                out.extend(meta);
            }
        }
    }
    out
}

/// One sequence of the text-to-video data proxy: video tokens `[T*H*W, z]` (the latent
/// `[z, T, H, W]` per position in `(t, h, w)` order), audio rows, `text` rows, their coords
/// (video against its own grid, audio against `((A - 1) / 8 + 1, 1, 1)`, text at offset `-L`)
/// and the per-row diffusion time `timestep / 1000` on video and audio rows, 0 on text.
pub struct Sequence {
    pub video: Vec<f32>,
    pub coords: Vec<f32>,
    pub time: Vec<f32>,
}

pub fn sequence(
    latent: &[f32],
    [z, t, h, w]: [usize; 4],
    audio_rows: usize,
    text_rows: usize,
    timestep: i64,
) -> Result<Sequence> {
    let positions = t * h * w;
    ensure!(
        latent.len() == z * positions,
        "latent holds {} values for [{z}, {t}, {h}, {w}]",
        latent.len()
    );
    let mut video = Vec::with_capacity(latent.len());
    for p in 0..positions {
        video.extend((0..z).map(|c| latent[c * positions + p]));
    }
    let mut coords = grid_coords([t, h, w], [t, h, w], [0; 3]);
    coords.extend(grid_coords(
        [audio_rows, 1, 1],
        [(audio_rows.saturating_sub(1)) / 8 + 1, 1, 1],
        [0; 3],
    ));
    coords.extend(grid_coords(
        [text_rows, 1, 1],
        [1, 1, 1],
        [-(text_rows as i64), 0, 0],
    ));
    let normalized = timestep as f32 / 1000.0;
    let mut time = vec![normalized; positions + audio_rows];
    time.resize(positions + audio_rows + text_rows, 0.0);
    Ok(Sequence {
        video,
        coords,
        time,
    })
}

/// The reference image as `_encode_image` prepares it (inference_engine.py:309-331): the long side
/// scaled to `max(height, width)` (`int` truncation of the other), `resizepad` (Lanczos to
/// `round(side * scale)`, centred on white), floored to multiples of 32 and Lanczos-resized again,
/// `2 x / 255 - 1` rounded to BF16. Returns `[3, H, W]` F32 and `(H, W)`. EXIF orientation is not
/// applied.
pub fn reference_pixels(
    encoded: &[u8],
    (height, width): (usize, usize),
) -> Result<(Vec<f32>, (usize, usize))> {
    use crate::media::image::{ResizeRounding, decode_image, resize_lanczos};
    let image = decode_image(encoded, None)?;
    let (iw, ih) = (image.width, image.height);
    ensure!(iw > 0 && ih > 0, "reference image has no pixels");
    let max_length = height.max(width);
    let (th, tw) = if iw > ih {
        (
            (ih as f64 * max_length as f64 / iw as f64) as usize,
            max_length,
        )
    } else {
        (
            max_length,
            (iw as f64 * max_length as f64 / ih as f64) as usize,
        )
    };
    let scale = (tw as f64 / iw as f64).min(th as f64 / ih as f64);
    let nw = ((iw as f64 * scale).round_ties_even() as usize).max(1);
    let nh = ((ih as f64 * scale).round_ties_even() as usize).max(1);
    let resized = resize_lanczos(
        &image.pixels,
        [ih, iw, 3],
        [nh, nw],
        ResizeRounding::Fixed22,
    )?;
    let mut canvas = vec![255u8; th * tw * 3];
    let (x0, y0) = ((tw - nw) / 2, (th - nh) / 2);
    for y in 0..nh {
        let dst = ((y0 + y) * tw + x0) * 3;
        canvas[dst..dst + nw * 3].copy_from_slice(&resized[y * nw * 3..(y + 1) * nw * 3]);
    }
    let (h32, w32) = (th - th % 32, tw - tw % 32);
    ensure!(
        h32 > 0 && w32 > 0,
        "reference image {th}x{tw} is below 32 pixels"
    );
    let fitted = resize_lanczos(&canvas, [th, tw, 3], [h32, w32], ResizeRounding::Fixed22)?;
    let mut out = vec![0f32; 3 * h32 * w32];
    for p in 0..h32 * w32 {
        for c in 0..3 {
            let v = f32::from(fitted[p * 3 + c]) / 255.0 * 2.0 - 1.0;
            out[c * h32 * w32 + p] = half::bf16::from_f32(v).to_f32();
        }
    }
    Ok((out, (h32, w32)))
}

/// Coords and time of the reference rows that follow a sequence's text: the special token at
/// `(t_off, -1, -1)` of a `(1, h, w)` grid, then the image grid at time offset `t_off =
/// latent_frames + 2`, all at diffusion time 0 (preview_data_proxy.py:305-355).
pub fn reference_rows(latent_frames: usize, [h, w]: [usize; 2]) -> (Vec<f32>, Vec<f32>) {
    let t_off = (latent_frames + 2) as f32;
    let (hf, wf) = (h as f32, w as f32);
    let mut coords = vec![t_off, -1.0, -1.0, 1.0, hf, wf, 1.0, hf, wf];
    coords.extend(grid_coords(
        [1, h, w],
        [1, h, w],
        [latent_frames as i64 + 2, 0, 0],
    ));
    (coords, vec![0.0; 1 + h * w])
}

/// Refiner settings of `configs/magi2_refiner.json` `evaluation_config` (the publisher's refine
/// path, inference_engine.py:505-676). Variants the refine path does not implement are rejected.
#[derive(Clone, Debug, PartialEq)]
pub struct RefinerConfig {
    pub steps: usize,
    pub shift: f64,
    pub video_guidance: f32,
    /// Index into the zero-SNR sigmas of the noise re-injection.
    pub noise_value: usize,
    /// `[t, h, w]` VAE stride of the refiner latent.
    pub vae_stride: [usize; 3],
    /// Video attention block `[t, h, w]` and block radius `[t, h, w]`.
    pub block: [usize; 3],
    pub radius: [usize; 3],
}

impl RefinerConfig {
    pub fn read(config: &Path) -> Result<Self> {
        let root: Value = serde_json::from_slice(
            &fs::read(config).with_context(|| format!("read {}", config.display()))?,
        )?;
        let e = root
            .get("evaluation_config")
            .context("missing evaluation_config")?;
        let at = |path: &str| -> Result<&Value> {
            e.pointer(path)
                .with_context(|| format!("refiner {path} missing"))
        };
        let number = |path: &str| -> Result<f64> {
            at(path)?
                .as_f64()
                .with_context(|| format!("refiner {path} is not a number"))
        };
        for (path, expected) in [
            (
                "/magi2_refiner_data_proxy_config/magi2_refiner_condition_input",
                Value::from("none"),
            ),
            ("/magi2_refiner_data_proxy_config/patch_size", 1.into()),
            ("/magi2_refiner_data_proxy_config/t_patch_size", 1.into()),
            (
                "/magi2_refiner_data_proxy_config/attn_config/mode",
                "window".into(),
            ),
            (
                "/magi2_refiner_data_proxy_config/attn_config/window/level",
                "block".into(),
            ),
            (
                "/magi2_refiner_data_proxy_config/attn_config/window/block_mode",
                "grid".into(),
            ),
            (
                "/magi2_refiner_data_proxy_config/attn_config/window/full_attn_layers",
                Value::Array(Vec::new()),
            ),
        ] {
            ensure!(*at(path)? == expected, "refiner {path} is not {expected}");
        }
        ensure!(
            number("/magi2_refiner_audio_noise_scale")? < 0.0,
            "refiner audio tokens are not implemented"
        );
        let stride = u32_list(e, "magi2_refiner_vae_stride")?;
        ensure!(stride.len() == 3, "refiner vae stride {stride:?}");
        let window = "/magi2_refiner_data_proxy_config/attn_config";
        let hw = number(&format!("{window}/block_size"))? as usize;
        Ok(Self {
            steps: number("/magi2_refiner_num_inference_steps")? as usize,
            shift: number("/magi2_refiner_shift")?,
            video_guidance: number("/magi2_refiner_video_txt_guidance_scale")? as f32,
            noise_value: number("/magi2_refiner_noise_value")? as usize,
            vae_stride: [stride[0] as usize, stride[1] as usize, stride[2] as usize],
            block: [number(&format!("{window}/block_t_size"))? as usize, hw, hw],
            radius: [
                number(&format!("{window}/window/block_t_radius"))? as usize,
                number(&format!("{window}/window/block_h_radius"))? as usize,
                number(&format!("{window}/window/block_w_radius"))? as usize,
            ],
        })
    }
}

/// `ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True)[index]`
/// (inference_engine.py:804-873): `sqrt(alphas_cumprod)` of the scaled-linear betas
/// (`linspace(sqrt(0.00085), sqrt(0.012), 1000)^2`, F64 cumprod, F32 sqrt) shifted so the last
/// is 0 and scaled so the first is unchanged, in F32.
pub fn zero_snr_sigma(index: usize) -> Result<f32> {
    const STEPS: usize = 1000;
    ensure!(index < STEPS, "zero-SNR index {index} outside {STEPS}");
    let (start, end) = (0.00085f64.sqrt(), 0.012f64.sqrt());
    let step = (end - start) / (STEPS - 1) as f64;
    let mut product = 1.0f64;
    let roots: Vec<f32> = (0..STEPS)
        .map(|i| {
            let beta = if i == STEPS - 1 {
                end
            } else {
                start + i as f64 * step
            };
            product *= 1.0 - beta * beta;
            (product as f32).sqrt()
        })
        .collect();
    let (first, last) = (roots[0], roots[STEPS - 1]);
    Ok((roots[index] - last) * (first / (first - last)))
}

/// Trilinear `interpolate(..., align_corners=True)` of `x` `[channels, t, h, w]` to `out`
/// `[t', h', w']` in F32: per axis `src = dst * (in - 1) / (out - 1)`, `i0 = floor(src)`, `l = src -
/// i0`, `i1 = min(i0 + 1, in - 1)`, combined as `l0t (l0h (l0w x000 + l1w x001) + l1h (..)) + l1t (..)`.
pub fn trilinear_align_corners(
    x: &[f32],
    channels: usize,
    input: [usize; 3],
    out: [usize; 3],
) -> Result<Vec<f32>> {
    ensure!(
        x.len() == channels * input.iter().product::<usize>() && out.iter().all(|&n| n > 0),
        "trilinear input {} for {channels} x {input:?}",
        x.len()
    );
    let taps = |a: usize| -> Vec<(usize, usize, f32)> {
        let scale = if out[a] > 1 {
            (input[a] - 1) as f32 / (out[a] - 1) as f32
        } else {
            0.0
        };
        (0..out[a])
            .map(|d| {
                let src = scale * d as f32;
                let i0 = (src as usize).min(input[a] - 1);
                (i0, (i0 + 1).min(input[a] - 1), src - i0 as f32)
            })
            .collect()
    };
    let (tt, th, tw) = (taps(0), taps(1), taps(2));
    let [it, ih, iw] = input;
    let mut y = Vec::with_capacity(channels * out.iter().product::<usize>());
    for c in 0..channels {
        let at = |t: usize, h: usize, w: usize| x[((c * it + t) * ih + h) * iw + w];
        for &(t0, t1, lt) in &tt {
            for &(h0, h1, lh) in &th {
                for &(w0, w1, lw) in &tw {
                    let plane = |t: usize| {
                        (1.0 - lh) * ((1.0 - lw) * at(t, h0, w0) + lw * at(t, h0, w1))
                            + lh * ((1.0 - lw) * at(t, h1, w0) + lw * at(t, h1, w1))
                    };
                    y.push((1.0 - lt) * plane(t0) + lt * plane(t1));
                }
            }
        }
    }
    Ok(y)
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

/// `ElementWiseFourierEmbed.forward` in F32: coords `[rows, 9]` (t, h, w, T, H, W, ref T, ref H,
/// ref W) and `bands` give `[rows, 6 * bands]` as `[sin t | sin h | sin w | cos t | cos h | cos w]`
/// of `(x - center) * scale * band`, center `(size - 1) / 2` except time 0, scale
/// `(ref - 1) / (size - 1)` or 1 where both are 1.
pub fn rope_table(coords: &[f32], bands: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        coords.len().is_multiple_of(9) && !bands.is_empty(),
        "coords hold {} values, bands {}",
        coords.len(),
        bands.len()
    );
    let b = bands.len();
    let mut out = Vec::with_capacity(coords.len() / 9 * 6 * b);
    for row in coords.as_chunks::<9>().0 {
        let mut axes = [(0f32, 0f32); 3];
        for (axis, slot) in axes.iter_mut().enumerate() {
            let (x, size, reference) = (row[axis], row[3 + axis], row[6 + axis]);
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
            *slot = (x - center, scale);
        }
        for f in [f32::sin, f32::cos] {
            for &(x, scale) in &axes {
                out.extend(bands.iter().map(|&band| f(x * scale * band)));
            }
        }
    }
    Ok(out)
}

/// The publisher's `DEFAULT_NEGATIVE_PROMPT` (inference_engine.py:40-63), the uncond text.
pub const NEGATIVE_PROMPT: &str = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards, low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, disorganized, messy, cheap sound, emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, exaggerated, overly dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, off-key, autotune artifacts";

/// The reference text `_ensure_figure_tokens` appends to a plain prompt for one reference image
/// (inference_engine.py:283-300), and the span whose token rows are pooled into the special token.
pub const FIGURE_SUFFIX: &str = "reference_layer:The first frame refers to <Figure 1>";
const FIGURE_SPAN: &str = "<Figure 1>";

/// `Qwen35TextEncoder.max_length`; the tokenizer truncates longer prompts to this many tokens.
pub const MAX_TEXT_TOKENS: usize = 7000;
/// `initialize_text_encoder` `skip_layer`: the conditioning is `hidden_states[-(SKIP_LAYER + 1)]`.
const SKIP_LAYER: usize = 2;

/// Token ids of `prompt` under the text encoder's tokenizer with the CJK isolate split, special tokens added,
/// truncated to `MAX_TEXT_TOKENS`. JSON object and array prompts are rejected.
pub fn text_tokens(text_encoder: &Path, prompt: &str) -> Result<Vec<u32>> {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(prompt) {
        ensure!(
            !value.is_object() && !value.is_array(),
            "MAGI-2 structured JSON prompts are not supported"
        );
    }
    let mut ids = crate::format::detok::Shared::load_cjk_isolated(text_encoder)?.encode(prompt)?;
    ids.truncate(MAX_TEXT_TOKENS);
    ensure!(!ids.is_empty(), "MAGI-2 prompt has no tokens");
    Ok(ids)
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
    rows.max(crate::backend::cuda::engine::MIN_CAPACITY)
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

/// Token ids and the BF16 conditioning `[tokens, hidden]` of `prompt`.
#[cfg(feature = "cuda")]
pub fn encode_text(
    text_encoder: &Path,
    prompt: &str,
    options: crate::RunOptions,
) -> Result<(Vec<u32>, Vec<half::bf16>)> {
    let ids = text_tokens(text_encoder, prompt)?;
    let last = conditioning_layer(text_encoder)?;
    let hidden =
        load_text_encoder(text_encoder, ids.len(), options)?.hidden_after_layer(&ids, last)?;
    Ok((ids, hidden))
}

/// Token rows of `prompt` (as `text_tokens` encodes it) whose character span overlaps the first
/// `<Figure 1>` (qwen35.py:271-295: offsets `(0, 0)` are skipped except at row 0); empty when the
/// prompt has no such span.
pub fn figure_rows(text_encoder: &Path, prompt: &str) -> Result<Vec<usize>> {
    let offsets = crate::format::detok::Shared::load_cjk_isolated(text_encoder)?
        .encode_char_offsets(prompt)?;
    let Some(byte) = prompt.find(FIGURE_SPAN) else {
        return Ok(Vec::new());
    };
    let start = prompt[..byte].chars().count();
    let end = start + FIGURE_SPAN.chars().count();
    Ok(offsets
        .iter()
        .take(MAX_TEXT_TOKENS)
        .enumerate()
        .filter(|&(i, &(s, e))| !(s == 0 && e == 0 && i != 0) && s.max(start) < e.min(end))
        .map(|(i, _)| i)
        .collect())
}

/// The special-token row: the BF16 rounding of the F32 mean of `rows` of `hidden`
/// `[tokens, columns]` (`text_feature[0, indices].mean(0)`), zeros when `rows` is empty.
pub fn special_row(hidden: &[half::bf16], columns: usize, rows: &[usize]) -> Result<Vec<f32>> {
    ensure!(
        columns > 0 && hidden.len().is_multiple_of(columns),
        "hidden of {} values over {columns}",
        hidden.len()
    );
    let tokens = hidden.len() / columns;
    ensure!(
        rows.iter().all(|&r| r < tokens),
        "figure rows {rows:?} outside {tokens} tokens"
    );
    if rows.is_empty() {
        return Ok(vec![0.0; columns]);
    }
    Ok((0..columns)
        .map(|c| {
            let sum: f32 = rows.iter().map(|&r| hidden[r * columns + c].to_f32()).sum();
            half::bf16::from_f32(sum / rows.len() as f32).to_f32()
        })
        .collect())
}

#[cfg(test)]
mod tests;
