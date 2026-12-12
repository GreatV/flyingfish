//! MiniMax-H3 FL2VA geometry, and the MiniMax-H3-Image canvas, packed layout and sampling grid.

mod gguf;
mod image;
pub(crate) mod manifest;
mod video;

#[cfg(any(feature = "cuda", feature = "rocm", all(test, feature = "tpu")))]
pub(crate) use image::patchify_latents_into;
pub use image::{
    IMAGE_MAX_SEQUENCE_LENGTH, IMAGE_MIN_GENERATION_AREA, IMAGE_REFERENCE_MAX_SHORT,
    IMAGE_REFERENCE_MIN_SHORT, IMAGE_SAMPLE_SIGMAS, IMAGE_TAG, IMAGE_VISION_SHORT, ImageLatents,
    ImageLayout, ImagePresentation, ImageReference, ImageReferenceVaeInput, ImageRequest,
    ImageRunOptions, ImageSchedule, ImageSpec, ImageVaeSpec, fitted_rgb, image_canvas,
    image_edit_rows, image_latent_extent, image_layout, image_picture_label, image_presentation,
    image_reference_latent_extent, image_reference_size, image_reference_vae_input, image_rgb8,
    image_row_plan, image_row_timesteps, image_text_rows, image_vae_reference_size,
    image_vision_reference_size, mix_and_patchify_reference_latent, patchify_latents,
    unpatchify_latents,
};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use video::hyperflow_schedules;
#[cfg(test)]
pub(crate) use video::prepare_video;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use video::resident_hyperflow_component;
pub use video::{
    AdalnPlan, AdalnTimeEmbedder, DecodePlan, FlowStep, Geometry, H3Output, H3Request,
    HyperFlowH3Request, KeyframeAnchor, LoraAdapter, MiniMaxH3I2vaRequest, PackedLayout,
    RowTimesteps, Schedule, VaeTiles, adaln_block, adaln_input, adaln_pair_offset, adaln_tags,
    canvas_size, hyperflow_steps, is_hyperflow_model, mixed_adaln_input, mrope_table, noise_draws,
    prepare_i2va, presentation, rotary_rows, rotary_table, row_timestep_plan,
};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use video::{run_hyperflow_h3_video, run_minimax_h3_i2va};
#[cfg(test)]
use video::{select_hyperflow_component, video_keyframe_canvas};

use crate::model_spec::{equal, exact_keys, positive, u32_list};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use crate::backend::cuda::engine::models::minimax_h3::ImageSession;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use crate::backend::cuda::engine::models::minimax_h3::VideoSession;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use crate::backend::cuda::engine::models::minimax_h3::generate;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use crate::backend::cuda::engine::models::minimax_h3::image_decode;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use crate::backend::cuda::engine::models::minimax_h3::image_encode;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use crate::backend::cuda::engine::models::minimax_h3::image_latents;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use crate::backend::cuda::engine::models::minimax_h3::image_sample;
#[cfg(feature = "tpu")]
pub use crate::backend::tpu::minimax_h3::{
    image_decode, image_encode, image_latents, image_sample,
};

/// Row modality tags; the AdaLN table row of a sequence row is `timestep_index * MODALITIES + tag`.
pub const VIDEO_TAG: u8 = 0;
pub const TEXT_TAG: u8 = 1;
pub const AUDIO_TAG: u8 = 2;
pub const MODALITIES: u32 = 3;
/// Pixel frames per video VAE clip, the latent frames a clip keeps, and pixels per latent.
const VAE_CLIP_FRAMES: usize = 17;
const VAE_CLIP_LATENTS: usize = 5;
pub(crate) const VAE_SPATIAL_RATIO: usize = 16;
pub const FPS: u32 = 24;
const MIN_SECONDS: f64 = 5.0;
const MAX_SECONDS: f64 = 15.0;
const AUDIO_LATENTS_PER_SECOND: f64 = 40.0;
/// Stereo audio rows are packed channel-major, one block per channel.
const AUDIO_CHANNELS: usize = 2;
/// Packed text-prefix rows a request can carry: prompt tokens plus keyframe vision tokens.
const MAX_TEXT_ROWS: usize = 2044;
/// A request can pack a first keyframe and a last keyframe.
const MAX_KEYFRAME_ANCHORS: usize = 2;
/// Conditioning video rows are pinned at `max(t, KEYFRAME_NOISE_AUG)`; keyframe anchors are noised to it.
pub const KEYFRAME_NOISE_AUG: f64 = 0.999;
/// Qwen3-VL hidden state that conditions the transformer (model definition `text_encoder_layer`).
pub const TEXT_ENCODER_LAYER: usize = 50;
/// Seed of the conditioning posterior, fixed independently of the request generator (model definition
/// `modular_pipeline.py:279` `keyframe_encode_seed` returns 42; `encoders.py:134` samples the posterior
/// under a fresh `manual_seed(encode_seed)`).
pub const KEYFRAME_ENCODE_SEED: u64 = 42;
/// Philox counter streams of the four native normal draws; each (seed, stream) pair is a distinct counter range.
/// No identity with the model definition's torch generator is claimed.
pub const STREAM_POSTERIOR_EPS: u64 = 0;
pub const STREAM_ANCHOR_NOISE: u64 = 1;
pub const STREAM_VIDEO_NOISE: u64 = 2;
pub const STREAM_AUDIO_ROWS: u64 = 3;
/// Philox stream of the image generation noise. No identity with the model definition's torch generator is claimed.
pub const STREAM_IMAGE_NOISE: u64 = 4;

/// Standard-normal Philox4x32-10 draw on CPU matching `kernels/sampling/sample.cu::philox_normal_f32`.
pub fn philox_normal_f32(seed: u64, stream: u64, count: usize) -> Vec<f32> {
    const INV_2_24: f64 = 1.0 / 16_777_216.0;
    const TAU_F32: f32 = 6.283_185_5;
    let mut out = Vec::with_capacity(count);
    let blocks = count.div_ceil(4);
    for base in 0..blocks {
        let r = crate::generate::sampling::philox_words(seed, stream, base as u64);
        let u0 = ((((r[0] >> 8) as f64 + 0.5) * INV_2_24) as f32).max(1e-7f32);
        let u1 = ((((r[1] >> 8) as f64) * INV_2_24) as f32) * TAU_F32;
        let u2 = ((((r[2] >> 8) as f64 + 0.5) * INV_2_24) as f32).max(1e-7f32);
        let u3 = ((((r[3] >> 8) as f64) * INV_2_24) as f32) * TAU_F32;
        let rad0 = (-2.0f32 * u0.ln()).sqrt();
        let rad1 = (-2.0f32 * u2.ln()).sqrt();
        let vals = [
            rad0 * u1.cos(),
            rad0 * u1.sin(),
            rad1 * u3.cos(),
            rad1 * u3.sin(),
        ];
        let take = (count - base * 4).min(4);
        out.extend_from_slice(&vals[..take]);
    }
    out
}

/// Uniform `[0, 1)` Philox4x32-10 draw on CPU matching `kernels/sampling/sample.cu::philox_uniform_f32`.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn philox_uniform_f32(seed: u64, stream: u64, count: usize) -> Vec<f32> {
    const INV_2_24: f64 = 1.0 / 16_777_216.0;
    let mut out = Vec::with_capacity(count);
    let blocks = count.div_ceil(4);
    for base in 0..blocks {
        let r = crate::generate::sampling::philox_words(seed, stream, base as u64);
        let vals = r.map(|w| ((w >> 8) as f64 * INV_2_24) as f32);
        let take = (count - base * 4).min(4);
        out.extend_from_slice(&vals[..take]);
    }
    out
}

/// CPU image-generation normal draw on `STREAM_IMAGE_NOISE`.
pub fn image_noise_draw(seed: u64, count: usize) -> Vec<f32> {
    philox_normal_f32(seed, STREAM_IMAGE_NOISE, count)
}
/// Latent frame `i` spans `ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[i % 5]` rotary time units.
const ROPE_FRAME_RESCALE: f64 = 5.0 / 3.0;
const ROPE_FRAMES_PER_LATENT: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const ROPE_SPATIAL_SCALE: f64 = 32.0;
/// Grids of at most 15 points follow the scalar element form of CPU `torch.linspace` (vector chunks start at 16 f32 lanes).
const MAX_GRID_POINTS: usize = 15;
/// Released spatial tile geometry of the video VAE, pixels: tile side and minimum overlap between neighbours.
pub const VAE_TILE: usize = 256;
const VAE_TILE_MIN_OVERLAP: usize = 64;
/// Video VAE pixel normalisation, ImageNet's (model definition `MiniMaxH3ModularPipeline.pixel_mean` / `pixel_std`).
pub const VAE_PIXEL_MEAN: [f64; 3] = [0.485, 0.456, 0.406];
pub const VAE_PIXEL_STD: [f64; 3] = [0.229, 0.224, 0.225];
const VAE_KEYS: [&str; 24] = [
    "_class_name",
    "_diffusers_version",
    "in_channels",
    "out_channels",
    "latent_channels",
    "block_out_channels",
    "layers_per_block",
    "spatial_downsample_factors",
    "temporal_downsample_factors",
    "norm_num_groups",
    "norm_eps",
    "spatial_padding_mode",
    "decoder_num_layers",
    "decoder_num_attention_heads",
    "decoder_attention_head_dim",
    "decoder_num_register_tokens",
    "decoder_ffn_mult",
    "decoder_rope_theta",
    "decoder_rope_dim_ratio",
    "decoder_norm_eps",
    "clip_length",
    "token_drop",
    "latents_mean",
    "latents_std",
];
const TRANSFORMER_KEYS: [&str; 20] = [
    "_class_name",
    "_diffusers_version",
    "num_attention_heads",
    "attention_head_dim",
    "hidden_size",
    "num_layers",
    "num_refiner_layers",
    "ffn_dim",
    "in_channels",
    "audio_in_channels",
    "patch_size",
    "text_dim",
    "freq_dim",
    "time_embed_hidden_dim",
    "time_embed_dim",
    "rope_freq_dim",
    "rope_theta",
    "norm_eps",
    "qk_norm_eps",
    "final_norm_eps",
];
const HYPERFLOW_KEYS: [&str; 25] = [
    "_class_name",
    "_diffusers_version",
    "num_attention_heads",
    "attention_head_dim",
    "hidden_size",
    "num_layers",
    "num_refiner_layers",
    "ffn_dim",
    "in_channels",
    "audio_in_channels",
    "patch_size",
    "text_dim",
    "freq_dim",
    "time_embed_hidden_dim",
    "time_embed_dim",
    "rope_freq_dim",
    "rope_theta",
    "norm_eps",
    "qk_norm_eps",
    "final_norm_eps",
    "hyperflow_gate",
    "dropped_blocks",
    "lowrank_ranks",
    "auto_map",
    "quantization",
];
/// Block linear suffixes. `in_features` follow this order: hidden, hidden, hidden, head width, hidden, ffn.
const LINEAR_SUFFIXES: [&str; 6] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
];

#[derive(Clone, Debug, PartialEq)]
pub struct H3Spec {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub refiner_layers: usize,
    pub ffn: usize,
    pub in_channels: usize,
    pub audio_in_channels: usize,
    /// `(t, h, w)` latent patch.
    pub patch: [usize; 3],
    pub text_dim: usize,
    pub freq_dim: usize,
    pub time_hidden: usize,
    pub time_dim: usize,
    /// Frequencies per rotary axis; `6 * rope_freq_dim` leading channels of every head rotate.
    pub rope_freq_dim: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub final_norm_eps: f32,
    /// Absent on MiniMax-H3. Present together with `dropped_blocks` and `lowrank_ranks`; `int8_convrot` is present on quantized checkpoints.
    pub hyperflow_gate: Option<f32>,
    pub dropped_blocks: Option<Vec<usize>>,
    pub lowrank_ranks: Option<BTreeMap<String, usize>>,
    /// `(group, linear names)` of quantization method `int8_convrot`.
    pub int8_convrot: Option<(u32, BTreeSet<String>)>,
}

impl H3Spec {
    /// Reads `transformer/config.json` and checks `vae/config.json` against the layout constants.
    pub fn read(model_dir: &Path) -> Result<Self> {
        let read = |component: &str| -> Result<Value> {
            let path = model_dir.join(component).join("config.json");
            serde_json::from_slice(
                &fs::read(&path).with_context(|| format!("read {}", path.display()))?,
            )
            .with_context(|| format!("parse {}", path.display()))
        };
        VaeSpec::parse(&read("vae")?)?;
        Self::parse(&read("transformer")?)
    }

    pub fn parse(root: &Value) -> Result<Self> {
        let class = root
            .get("_class_name")
            .and_then(Value::as_str)
            .context("missing transformer class")?;
        let hyperflow = match class {
            "MiniMaxH3Transformer3DModel" => false,
            "HyperFlowH3FlashTransformer3DModel" => true,
            other => bail!("unsupported transformer class {other}"),
        };
        if hyperflow {
            let keys = if root.get("quantization").is_some() {
                &HYPERFLOW_KEYS[..]
            } else {
                &HYPERFLOW_KEYS[..HYPERFLOW_KEYS.len() - 1]
            };
            exact_keys(root, keys, "HyperFlow transformer config")?;
        } else {
            exact_keys(root, &TRANSFORMER_KEYS, "MiniMax-H3 transformer config")?;
            equal(root, "_class_name", "MiniMaxH3Transformer3DModel".into())?;
        }
        let mut spec = Self::geometry(root)?;
        if hyperflow {
            bind_hyperflow(&mut spec, root)?;
        }
        spec.is_hyperflow()?;
        Ok(spec)
    }

    fn geometry(root: &Value) -> Result<Self> {
        let n = |key| positive(root, key).map(|v| v as usize);
        let f = |key: &str| {
            root.get(key)
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| v as f32)
                .with_context(|| format!("missing/invalid {key}"))
        };
        let patch = u32_list(root, "patch_size")?;
        ensure!(patch.len() == 3, "patch_size is not (t, h, w)");
        let spec = Self {
            hidden: n("hidden_size")?,
            heads: n("num_attention_heads")?,
            head_dim: n("attention_head_dim")?,
            layers: n("num_layers")?,
            refiner_layers: n("num_refiner_layers")?,
            ffn: n("ffn_dim")?,
            in_channels: n("in_channels")?,
            audio_in_channels: n("audio_in_channels")?,
            patch: [patch[0] as usize, patch[1] as usize, patch[2] as usize],
            text_dim: n("text_dim")?,
            freq_dim: n("freq_dim")?,
            time_hidden: n("time_embed_hidden_dim")?,
            time_dim: n("time_embed_dim")?,
            rope_freq_dim: n("rope_freq_dim")?,
            rope_theta: f("rope_theta")?,
            norm_eps: f("norm_eps")?,
            qk_norm_eps: f("qk_norm_eps")?,
            final_norm_eps: f("final_norm_eps")?,
            hyperflow_gate: None,
            dropped_blocks: None,
            lowrank_ranks: None,
            int8_convrot: None,
        };
        ensure!(
            spec.head_dim == 128,
            "unsupported MiniMax-H3 head_dim {}",
            spec.head_dim
        );
        ensure!(
            6 * spec.rope_freq_dim <= spec.head_dim,
            "rotary width exceeds head_dim"
        );
        ensure!(
            spec.patch[0] == 1 && spec.patch[1] > 0 && spec.patch[2] > 0,
            "unsupported MiniMax-H3 patch {:?}",
            spec.patch
        );
        Ok(spec)
    }

    /// `hyperflow_gate`, `dropped_blocks` and `lowrank_ranks` are all set or all absent; `int8_convrot` requires them.
    pub fn is_hyperflow(&self) -> Result<bool> {
        let core = [
            self.hyperflow_gate.is_some(),
            self.dropped_blocks.is_some(),
            self.lowrank_ranks.is_some(),
        ];
        ensure!(
            (core.iter().all(|set| *set) || core.iter().all(|set| !*set))
                && (core[0] || self.int8_convrot.is_none()),
            "HyperFlow config fields are partially set"
        );
        Ok(core[0])
    }

    /// Storage of one block linear. MiniMax-H3 is dense. A HyperFlow name outside both sets is dense.
    pub fn linear_storage(&self, name: &str) -> Result<LinearStorage> {
        if !self.is_hyperflow()? {
            return Ok(LinearStorage::Dense);
        }
        if let Some((group, names)) = self.int8_convrot.as_ref()
            && names.contains(name)
        {
            return Ok(LinearStorage::Int8 { group: *group });
        }
        let ranks = self.lowrank_ranks.as_ref().context("HyperFlow rank set")?;
        if let Some(&rank) = ranks.get(name) {
            return Ok(LinearStorage::LowRank { rank });
        }
        Ok(LinearStorage::Dense)
    }

    /// Channels of one patchified video row.
    pub fn video_row_width(&self) -> usize {
        self.in_channels * self.patch.iter().product::<usize>()
    }

    /// `(name, out, in)` of every refiner linear, then every transformer linear. Dropped transformer blocks are omitted.
    pub fn block_linears(&self) -> Vec<(String, usize, usize)> {
        let width = self.heads * self.head_dim;
        let shapes = [
            (width, self.hidden),
            (width, self.hidden),
            (width, self.hidden),
            (self.hidden, width),
            (2 * self.ffn, self.hidden),
            (self.hidden, self.ffn),
        ];
        let dropped = self.dropped_blocks.as_deref().unwrap_or(&[]);
        let mut linears = Vec::new();
        for index in 0..self.refiner_layers {
            push_linears(
                &mut linears,
                &format!("token_refiner.refiner_blocks.{index}"),
                &shapes,
            );
        }
        for index in 0..self.layers {
            if dropped.contains(&index) {
                continue;
            }
            push_linears(
                &mut linears,
                &format!("transformer_blocks.{index}"),
                &shapes,
            );
        }
        linears
    }
}

/// Dense BF16, int8 convrot, or a rank-factorized pair with no base matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearStorage {
    Dense,
    Int8 { group: u32 },
    LowRank { rank: usize },
}

fn push_linears(linears: &mut Vec<(String, usize, usize)>, block: &str, shapes: &[(usize, usize)]) {
    for (suffix, &(out, input)) in LINEAR_SUFFIXES.iter().zip(shapes) {
        linears.push((format!("{block}.{suffix}"), out, input));
    }
}

fn bind_hyperflow(spec: &mut H3Spec, root: &Value) -> Result<()> {
    let gate = root
        .get("hyperflow_gate")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .context("missing/invalid hyperflow_gate")? as f32;
    spec.hyperflow_gate = Some(gate);
    spec.dropped_blocks = Some(parse_dropped(root, spec.layers)?);
    spec.lowrank_ranks = Some(parse_ranks(root)?);
    spec.int8_convrot = root
        .get("quantization")
        .map(|_| parse_quantization(root))
        .transpose()?;
    check_roles(spec)
}

fn parse_dropped(root: &Value, layers: usize) -> Result<Vec<usize>> {
    let values = root
        .get("dropped_blocks")
        .and_then(Value::as_array)
        .context("missing/invalid dropped_blocks")?;
    let mut dropped = Vec::with_capacity(values.len());
    for value in values {
        let index = value
            .as_u64()
            .context("dropped_blocks contains a non-unsigned integer")?;
        let index = usize::try_from(index).context("dropped block overflows usize")?;
        ensure!(
            index < layers,
            "dropped block {index} is outside {layers} layers"
        );
        ensure!(!dropped.contains(&index), "duplicate dropped block {index}");
        dropped.push(index);
    }
    Ok(dropped)
}

fn parse_ranks(root: &Value) -> Result<BTreeMap<String, usize>> {
    let object = root
        .get("lowrank_ranks")
        .and_then(Value::as_object)
        .context("missing/invalid lowrank_ranks")?;
    let mut ranks = BTreeMap::new();
    for (name, value) in object {
        let rank = value
            .as_u64()
            .with_context(|| format!("missing/invalid lowrank rank {name}"))?;
        ensure!(rank > 0, "lowrank rank of {name} is 0");
        ranks.insert(
            name.clone(),
            usize::try_from(rank).with_context(|| format!("lowrank rank of {name}"))?,
        );
    }
    Ok(ranks)
}

const QUANT_KEYS: [&str; 3] = ["method", "group", "linears"];

fn parse_quantization(root: &Value) -> Result<(u32, BTreeSet<String>)> {
    let quantization = root.get("quantization").context("missing quantization")?;
    exact_keys(quantization, &QUANT_KEYS, "HyperFlow quantization")?;
    equal(quantization, "method", "int8_convrot".into())?;
    let group = positive(quantization, "group")?;
    ensure!(
        group >= 4 && group.is_power_of_two() && group.trailing_zeros().is_multiple_of(2),
        "quantization group {group} is not a power of 4"
    );
    let values = quantization
        .get("linears")
        .and_then(Value::as_array)
        .context("missing/invalid quantization linears")?;
    let mut names = BTreeSet::new();
    for value in values {
        let name = value
            .as_str()
            .context("quantization linear is not a string")?;
        ensure!(
            names.insert(name.to_owned()),
            "duplicate quantization linear {name}"
        );
    }
    Ok((group, names))
}

fn check_roles(spec: &H3Spec) -> Result<()> {
    let ranks = spec.lowrank_ranks.as_ref().context("HyperFlow rank set")?;
    if let Some((group, names)) = spec.int8_convrot.as_ref() {
        for name in names {
            let input = linear_extent(spec, name)?;
            ensure!(
                input % usize::try_from(*group)? == 0,
                "{name} in_features {input} is not a multiple of group {group}"
            );
            ensure!(
                !ranks.contains_key(name),
                "{name} is both int8 and low-rank"
            );
        }
    }
    for name in ranks.keys() {
        linear_extent(spec, name)?;
    }
    Ok(())
}

/// `in_features` of `transformer_blocks.{index}.{suffix}`. The block is kept.
fn linear_extent(spec: &H3Spec, name: &str) -> Result<usize> {
    let rest = name
        .strip_prefix("transformer_blocks.")
        .with_context(|| format!("{name} is not a block linear"))?;
    let (index, suffix) = rest
        .split_once('.')
        .with_context(|| format!("{name} is not a block linear"))?;
    let index: usize = index
        .parse()
        .with_context(|| format!("{name} block index"))?;
    ensure!(
        index < spec.layers,
        "{name} block {index} is outside {} layers",
        spec.layers
    );
    if spec
        .dropped_blocks
        .as_ref()
        .is_some_and(|dropped| dropped.contains(&index))
    {
        bail!("{name} is on dropped block {index}");
    }
    let Some(slot) = LINEAR_SUFFIXES.iter().position(|item| *item == suffix) else {
        bail!("{name} is not a block linear");
    };
    let width = spec.heads * spec.head_dim;
    let inputs = [
        spec.hidden,
        spec.hidden,
        spec.hidden,
        width,
        spec.hidden,
        spec.ffn,
    ];
    Ok(inputs[slot])
}

/// `current + gate * (endpoint - current)`, both embeddings f32.
pub fn mix_temb(current: f32, endpoint: f32, gate: f32) -> f32 {
    current + gate * (endpoint - current)
}

/// A dropped block returns its input.
pub fn dropped_block(hidden: &[f32]) -> Vec<f32> {
    hidden.to_vec()
}

/// Zero-pads `down` `[rank, k]` with rows and `up` `[out, rank]` with columns to a multiple of `multiple`.
pub fn pad_lowrank(
    down: &[f32],
    up: &[f32],
    k: usize,
    rank: usize,
    out: usize,
    multiple: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(
        multiple > 0 && down.len() == rank * k && up.len() == out * rank,
        "low-rank pad shape"
    );
    let padded = rank.div_ceil(multiple) * multiple;
    let mut down_out = vec![0.0; padded * k];
    let mut up_out = vec![0.0; out * padded];
    for row in 0..rank {
        down_out[row * k..(row + 1) * k].copy_from_slice(&down[row * k..(row + 1) * k]);
        for column in 0..out {
            up_out[column * padded + row] = up[column * rank + row];
        }
    }
    Ok((down_out, up_out))
}

/// BF16 mid columns of a stored rank: 1 when `low_rank` is 0, otherwise `low_rank` rounded up to a multiple of 8.
pub fn stored_low_rank_pitch(low_rank: usize) -> usize {
    if low_rank == 0 {
        1
    } else {
        low_rank.div_ceil(8) * 8
    }
}

/// `(k, low_rank)` of the HyperFlow stored scratch one block workspace allocates. `k` is `max(hidden, width, ffn)`
/// when `int8_convrot` is present and 0 otherwise. `low_rank` is the maximum stored rank, or 0 when the rank map is
/// empty. `None` when the spec is not HyperFlow.
pub fn stored_scratch_extents(spec: &H3Spec) -> Result<Option<(usize, usize)>> {
    if !spec.is_hyperflow()? {
        return Ok(None);
    }
    let k = if spec.int8_convrot.is_some() {
        let width = spec
            .heads
            .checked_mul(spec.head_dim)
            .context("stored scratch width")?;
        spec.hidden.max(width).max(spec.ffn)
    } else {
        0
    };
    let low_rank = spec
        .lowrank_ranks
        .as_ref()
        .and_then(|ranks| ranks.values().copied().max())
        .unwrap_or(0);
    Ok(Some((k, low_rank)))
}

/// Bytes of one ConvRot activation/codes scratch for `rows` and `k`: `max(rows * k, min(rows, 16) * k * 4)`
/// rounded up to 4 bytes (`i8` codes at `TENSOR_CORE_ROWS` and above, `f32` upcast below), or 0 when `k == 0`.
pub fn convrot_scratch_bytes(rows: usize, k: usize) -> Result<u64> {
    if k == 0 {
        return Ok(0);
    }
    let rows = u64::try_from(rows)?;
    let k = u64::try_from(k)?;
    let codes = rows.checked_mul(k).context("convrot codes bytes")?;
    let upcast_cap = u64::try_from(crate::numerics::convrot::TENSOR_CORE_ROWS - 1)?;
    let upcast = rows
        .min(upcast_cap)
        .checked_mul(k)
        .and_then(|n| n.checked_mul(4))
        .context("convrot upcast bytes")?;
    codes
        .max(upcast)
        .checked_add(3)
        .map(|n| (n / 4) * 4)
        .context("convrot scratch alignment")
}

/// Bytes of one HyperFlow stored scratch for `rows`: when `k > 0`, `convrot_scratch_bytes(rows, k)`
/// plus one f32 scale per row; plus `rows * stored_low_rank_pitch(low_rank)` bf16 elements.
pub fn stored_scratch_bytes(spec: &H3Spec, rows: usize) -> Result<u64> {
    let Some((k, low_rank)) = stored_scratch_extents(spec)? else {
        return Ok(0);
    };
    let rows_u64 = u64::try_from(rows)?;
    let mid = u64::try_from(stored_low_rank_pitch(low_rank))?;
    let convrot = if k > 0 {
        convrot_scratch_bytes(rows, k)?
            .checked_add(rows_u64.checked_mul(4).context("convrot scale bytes")?)
            .context("stored scratch convrot bytes")?
    } else {
        0
    };
    convrot
        .checked_add(
            rows_u64
                .checked_mul(mid)
                .and_then(|n| n.checked_mul(2))
                .context("stored scratch mid bytes")?,
        )
        .context("stored scratch bytes")
}

/// t2va bytes for video rows plus stereo audio rows: `(2 * hidden + 5 * width) * 2 + 6 * rope_freq_dim * 2 + heads * 4` per row, plus f32 video scratch `hidden * 4`, video latent `video_row_width * 4` and audio latent `audio_in_channels * 4`. Text rows and keyframe rows are not included in those terms. A HyperFlow spec adds two convrot scratches: packed rows of that count plus `MAX_TEXT_ROWS` plus `MAX_KEYFRAME_ANCHORS` latent frames, and a second scratch of `MAX_TEXT_ROWS`.
pub fn unchunked_activation_bytes(spec: &H3Spec, geometry: &Geometry) -> Result<u64> {
    ensure!(
        geometry.latent_height.is_multiple_of(spec.patch[1])
            && geometry.latent_width.is_multiple_of(spec.patch[2]),
        "latent canvas is not divisible by the patch"
    );
    let frame_rows = u64::try_from(geometry.latent_height / spec.patch[1])?
        * u64::try_from(geometry.latent_width / spec.patch[2])?;
    let video_rows = u64::try_from(geometry.latent_frames)? * frame_rows;
    let audio_rows = u64::try_from(geometry.audio_latents)? * u64::try_from(AUDIO_CHANNELS)?;
    let sequence_rows = video_rows
        .checked_add(audio_rows)
        .context("activation rows")?;
    let width = u64::try_from(spec.heads)? * u64::try_from(spec.head_dim)?;
    let hidden = u64::try_from(spec.hidden)?;
    let rope = 6 * u64::try_from(spec.rope_freq_dim)? * 2;
    let lse = u64::try_from(spec.heads)? * 4;
    let per_row = (2 * hidden + 5 * width)
        .checked_mul(2)
        .and_then(|n| n.checked_add(rope))
        .and_then(|n| n.checked_add(lse))
        .context("activation row")?;
    let block = sequence_rows
        .checked_mul(per_row)
        .context("activation block")?;
    let scratch = video_rows
        .checked_mul(hidden)
        .and_then(|n| n.checked_mul(4))
        .context("activation scratch")?;
    let video = video_rows
        .checked_mul(u64::try_from(spec.video_row_width())?)
        .and_then(|n| n.checked_mul(4))
        .context("activation video")?;
    let audio = audio_rows
        .checked_mul(u64::try_from(spec.audio_in_channels)?)
        .and_then(|n| n.checked_mul(4))
        .context("activation audio")?;
    let anchor_rows = u64::try_from(MAX_KEYFRAME_ANCHORS)?
        .checked_mul(frame_rows)
        .context("anchor rows")?;
    let text_rows = u64::try_from(MAX_TEXT_ROWS)?;
    let packed_rows = sequence_rows
        .checked_add(text_rows)
        .and_then(|n| n.checked_add(anchor_rows))
        .context("packed scratch rows")?;
    let convrot = stored_scratch_bytes(
        spec,
        usize::try_from(packed_rows).context("packed scratch rows")?,
    )?
    .checked_add(stored_scratch_bytes(spec, MAX_TEXT_ROWS)?)
    .context("convrot scratch bytes")?;
    block
        .checked_add(scratch)
        .and_then(|n| n.checked_add(video))
        .and_then(|n| n.checked_add(audio))
        .and_then(|n| n.checked_add(convrot))
        .context("activation bytes")
}

/// Prints `resident` when stored weights plus the unchunked activations fit in `device_bytes`.
pub fn report_stored_placement(
    spec: &H3Spec,
    geometry: &Geometry,
    device_bytes: u64,
    weight_bytes: u64,
) -> Result<bool> {
    let activation_bytes = unchunked_activation_bytes(spec, geometry)?;
    let sum = weight_bytes
        .checked_add(activation_bytes)
        .context("placement byte sum")?;
    let resident = sum <= device_bytes;
    eprintln!(
        "{}",
        serde_json::json!({
            "hyperflow_placement": if resident { "resident" } else { "streamed" },
            "frames": geometry.frames,
            "device_bytes": device_bytes,
            "weight_bytes": weight_bytes,
            "activation_bytes": activation_bytes,
        })
    );
    Ok(resident)
}

/// MiniMax-H3 video VAE configuration and shared image/video execution geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct VaeSpec {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub spatial_factors: Vec<usize>,
    pub temporal_factors: Vec<usize>,
    pub spatial_ratio: usize,
    pub temporal_ratio: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub registers: usize,
    pub ffn: usize,
    pub rope_theta: f32,
    /// Rotated channels of every head: `head_dim * decoder_rope_dim_ratio`.
    pub rope_dims: usize,
    pub norm_eps: f32,
    pub clip_length: usize,
    pub token_drop: usize,
    /// Encoder GroupNorm groups and epsilon (`norm_num_groups`, `norm_eps`).
    pub groups: usize,
    pub encoder_eps: f32,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl VaeSpec {
    pub fn read(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("vae").join("config.json");
        Self::parse(
            &serde_json::from_slice(
                &fs::read(&path).with_context(|| format!("read {}", path.display()))?,
            )
            .with_context(|| format!("parse {}", path.display()))?,
        )
    }

    pub fn parse(root: &Value) -> Result<Self> {
        exact_keys(root, &VAE_KEYS, "MiniMax-H3 video VAE config")?;
        equal(root, "_class_name", "AutoencoderKLMiniMaxH3".into())?;
        equal(root, "spatial_padding_mode", "reflect".into())?;
        let n = |key| positive(root, key).map(|v| v as usize);
        let f = |key: &str| {
            root.get(key)
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
                .with_context(|| format!("missing/invalid {key}"))
        };
        let list = |key| -> Result<Vec<usize>> {
            Ok(u32_list(root, key)?
                .into_iter()
                .map(|v| v as usize)
                .collect())
        };
        let (spatial_factors, temporal_factors) = (
            list("spatial_downsample_factors")?,
            list("temporal_downsample_factors")?,
        );
        let head_dim = n("decoder_attention_head_dim")?;
        let rope = head_dim as f64 * f("decoder_rope_dim_ratio")?;
        let spec = Self {
            in_channels: n("in_channels")?,
            out_channels: n("out_channels")?,
            latent_channels: n("latent_channels")?,
            block_out_channels: list("block_out_channels")?,
            layers_per_block: n("layers_per_block")?,
            spatial_ratio: spatial_factors.iter().product(),
            temporal_ratio: temporal_factors.iter().product(),
            spatial_factors,
            temporal_factors,
            dim: n("decoder_num_attention_heads")? * head_dim,
            layers: n("decoder_num_layers")?,
            heads: n("decoder_num_attention_heads")?,
            head_dim,
            registers: n("decoder_num_register_tokens")?,
            ffn: n("decoder_ffn_mult")? * n("decoder_num_attention_heads")? * head_dim,
            rope_theta: f("decoder_rope_theta")? as f32,
            rope_dims: rope as usize,
            norm_eps: f("decoder_norm_eps")? as f32,
            clip_length: n("clip_length")?,
            token_drop: n("token_drop")?,
            groups: n("norm_num_groups")?,
            encoder_eps: f("norm_eps")? as f32,
            latents_mean: f32_list(root, "latents_mean")?,
            latents_std: f32_list(root, "latents_std")?,
        };
        let blocks = spec.block_out_channels.len();
        ensure!(
            spec.spatial_factors.len() == blocks
                && spec.temporal_factors.len() == blocks
                && spec.spatial_ratio == VAE_SPATIAL_RATIO
                && spec.clip_length == VAE_CLIP_FRAMES
                && spec.clip_length.div_ceil(spec.temporal_ratio) == VAE_CLIP_LATENTS
                && rope.fract() == 0.0
                && spec.rope_dims.is_multiple_of(6)
                && spec.rope_dims <= head_dim
                && spec.token_drop < VAE_CLIP_LATENTS
                && spec
                    .block_out_channels
                    .iter()
                    .all(|c| c.is_multiple_of(spec.groups))
                && spec
                    .spatial_factors
                    .iter()
                    .zip(&spec.temporal_factors)
                    .all(|(&s, &t)| s == 2 || (s == 1 && t == 1))
                && spec.latents_mean.len() == spec.latent_channels
                && spec.latents_std.len() == spec.latent_channels
                && spec.latents_std.iter().all(|v| *v > 0.0),
            "unsupported MiniMax-H3 video VAE geometry: {spec:?}"
        );
        Ok(spec)
    }

    /// Channels of one decoder output token: `out_channels x temporal_ratio x spatial_ratio^2` pixels.
    pub fn patch_width(&self) -> usize {
        self.out_channels * self.temporal_ratio * self.spatial_ratio * self.spatial_ratio
    }

    /// Latent frames per decoded chunk (`ceil(clip_length / temporal_ratio)`).
    pub fn chunk_latents(&self) -> usize {
        self.clip_length.div_ceil(self.temporal_ratio)
    }

    /// Latent frames a chunk shares with the next one: `(-token_drop) mod chunk_latents`.
    pub fn overlap_latents(&self) -> usize {
        (self.chunk_latents() - self.token_drop % self.chunk_latents()) % self.chunk_latents()
    }

    /// Leading pixel frames of every decoded chunk that `clip_length` leaves implicit: `(-clip_length) mod temporal_ratio`.
    pub fn frame_pre_padding(&self) -> usize {
        (self.temporal_ratio - self.clip_length % self.temporal_ratio) % self.temporal_ratio
    }

    /// Pixel frames that consecutive chunks cross-fade over.
    pub fn frame_overlap(&self) -> usize {
        (self.overlap_latents() * self.temporal_ratio).saturating_sub(self.frame_pre_padding())
    }
}

/// Spatial tiles over `length` pixels: the fewest `tile`-wide tiles whose overlaps are all at least `min_overlap`, the
/// remaining slack spread round-robin over the overlaps in `ratio` steps. Returns the tile side, starts and overlaps; a
/// length of at most one tile is one tile of that length.
pub fn vae_tiles(
    length: usize,
    tile: usize,
    min_overlap: usize,
    ratio: usize,
) -> Result<(usize, Vec<usize>, Vec<usize>)> {
    ensure!(
        length > 0 && min_overlap < tile && ratio > 0 && length.is_multiple_of(ratio),
        "invalid VAE tiling of {length} px by {tile} px tiles"
    );
    if tile >= length {
        return Ok((length, vec![0], Vec::new()));
    }
    let mut count = length.div_ceil(tile);
    while tile * count < min_overlap * (count - 1) + length {
        count += 1;
    }
    let mut overlaps = vec![min_overlap; count - 1];
    let slack = tile * count - min_overlap * (count - 1) - length;
    for i in 0..slack / ratio {
        overlaps[i % (count - 1)] += ratio;
    }
    let mut starts = vec![0];
    for overlap in &overlaps {
        starts.push(starts[starts.len() - 1] + tile - overlap);
    }
    Ok((tile, starts, overlaps))
}

const AUDIO_VAE_KEYS: [&str; 15] = [
    "_class_name",
    "_diffusers_version",
    "encoder_dim",
    "encoder_rates",
    "latent_dim",
    "latent_channels",
    "decoder_dim",
    "decoder_rates",
    "decoder_kernel_sizes",
    "num_attention_heads",
    "resblock_kernel_sizes",
    "resblock_dilation_sizes",
    "sampling_rate",
    "latents_mean",
    "latents_std",
];
/// Alias-free activation resampling of the audio decoder: ratio and Kaiser filter taps (model definition
/// `MiniMaxH3AudioActivation1d` defaults).
pub const AUDIO_RESAMPLE_RATIO: usize = 2;
pub const AUDIO_RESAMPLE_TAPS: usize = 12;

/// MiniMax-H3 audio VAE (`audio_vae/config.json`): DAC encoder, attention pre-block and BigVGAN decoder geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioVaeSpec {
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    pub latent_dim: usize,
    pub latent_channels: usize,
    pub heads: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub decoder_kernels: Vec<usize>,
    pub resblock_kernels: Vec<usize>,
    pub resblock_dilations: Vec<Vec<usize>>,
    pub sampling_rate: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl AudioVaeSpec {
    pub fn read(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("audio_vae").join("config.json");
        Self::parse(
            &serde_json::from_slice(
                &fs::read(&path).with_context(|| format!("read {}", path.display()))?,
            )
            .with_context(|| format!("parse {}", path.display()))?,
        )
    }

    pub fn parse(root: &Value) -> Result<Self> {
        exact_keys(root, &AUDIO_VAE_KEYS, "MiniMax-H3 audio VAE config")?;
        equal(root, "_class_name", "AutoencoderKLMiniMaxH3Audio".into())?;
        let n = |key| positive(root, key).map(|v| v as usize);
        let list = |key| -> Result<Vec<usize>> {
            Ok(u32_list(root, key)?
                .into_iter()
                .map(|v| v as usize)
                .collect())
        };
        let resblock_dilations = root
            .get("resblock_dilation_sizes")
            .and_then(Value::as_array)
            .context("missing/invalid resblock_dilation_sizes")?
            .iter()
            .map(|row| {
                row.as_array()
                    .context("resblock_dilation_sizes row is not a list")?
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .filter(|&v| v > 0)
                            .map(|v| v as usize)
                            .context("resblock dilation is not a positive integer")
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let spec = Self {
            encoder_dim: n("encoder_dim")?,
            encoder_rates: list("encoder_rates")?,
            latent_dim: n("latent_dim")?,
            latent_channels: n("latent_channels")?,
            heads: n("num_attention_heads")?,
            decoder_dim: n("decoder_dim")?,
            decoder_rates: list("decoder_rates")?,
            decoder_kernels: list("decoder_kernel_sizes")?,
            resblock_kernels: list("resblock_kernel_sizes")?,
            resblock_dilations,
            sampling_rate: n("sampling_rate")?,
            latents_mean: f32_list(root, "latents_mean")?,
            latents_std: f32_list(root, "latents_std")?,
        };
        let levels = spec.decoder_rates.len();
        ensure!(
            spec.decoder_rates.iter().product::<usize>()
                == spec.encoder_rates.iter().product::<usize>()
                && spec.decoder_kernels.len() == levels
                && spec
                    .decoder_rates
                    .iter()
                    .zip(&spec.decoder_kernels)
                    .all(|(&s, &k)| k > s && (k - s).is_multiple_of(2))
                && spec.decoder_dim.is_multiple_of(1 << levels)
                && spec.latent_dim.is_multiple_of(spec.latent_channels)
                && spec.latent_dim.is_multiple_of(spec.heads)
                && spec.resblock_kernels.len() == spec.resblock_dilations.len()
                && spec.resblock_kernels.iter().all(|k| k % 2 == 1)
                && spec.latents_mean.len() == spec.latent_channels
                && spec.latents_std.len() == spec.latent_channels,
            "unsupported MiniMax-H3 audio VAE geometry: {spec:?}"
        );
        Ok(spec)
    }

    /// Waveform samples per latent frame: the product of the decoder rates.
    pub fn hop(&self) -> usize {
        self.decoder_rates.iter().product()
    }
}

/// A JSON list of finite numbers as F32 (nearest).
fn f32_list(root: &Value, key: &str) -> Result<Vec<f32>> {
    root.get(key)
        .and_then(Value::as_array)
        .with_context(|| format!("missing/invalid {key}"))?
        .iter()
        .map(|v| {
            v.as_f64()
                .filter(|v| v.is_finite())
                .map(|v| v as f32)
                .with_context(|| format!("{key} contains a non-finite or non-number value"))
        })
        .collect()
}

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const DECODER_F32_NARROW_FP16: &str = "vision_downcast_f32_to_f16_checked";
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const DECODER_F32_NARROW_BF16: &str = "vision_downcast_f32_to_bf16_checked";

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecoderNarrow {
    RawF32,
    F32ToBf16,
    F32ToFp16,
}

#[cfg(any(test, feature = "cuda", feature = "rocm", feature = "tpu"))]
pub(crate) fn decoder_weight_is_raw_f32(name: &str) -> bool {
    name.split('.')
        .any(|part| matches!(part, "norm1" | "norm2" | "norm_out" | "scale1" | "scale2"))
}

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
impl crate::backend::setup::DeviceArchitecture {
    pub(crate) fn decoder_weight_narrow(&self, name: &str) -> DecoderNarrow {
        if decoder_weight_is_raw_f32(name) {
            DecoderNarrow::RawF32
        } else {
            match self {
                Self::Cuda(sm) if *sm < 80 => DecoderNarrow::F32ToFp16,
                Self::Cuda(_) | Self::Hip(_) | Self::Tpu(_) => DecoderNarrow::F32ToBf16,
            }
        }
    }

    pub(crate) fn decoder_f32_narrow_symbol(&self) -> &'static str {
        match self {
            Self::Cuda(sm) if *sm < 80 => DECODER_F32_NARROW_FP16,
            Self::Cuda(_) | Self::Hip(_) | Self::Tpu(_) => DECODER_F32_NARROW_BF16,
        }
    }
}

#[cfg(test)]
mod tests;
