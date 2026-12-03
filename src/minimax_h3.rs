//! MiniMax-H3 FL2VA geometry, and the MiniMax-H3-Image canvas, packed layout and sampling grid.
use crate::model_spec::{equal, exact_keys, positive, u32_list};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::minimax_h3::VideoSession;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use crate::backend::cuda::engine::minimax_h3::{
    ImageSession, generate, image_decode, image_encode, image_latents, image_sample,
};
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

/// Standard-normal Philox4x32-10 draw on CPU matching `kernels/sample.cu::philox_normal_f32`.
pub fn philox_normal_f32(seed: u64, stream: u64, count: usize) -> Vec<f32> {
    const INV_2_24: f64 = 1.0 / 16_777_216.0;
    const TAU_F32: f32 = 6.283_185_5;
    let mut out = Vec::with_capacity(count);
    let blocks = count.div_ceil(4);
    for base in 0..blocks {
        let r = crate::sampling::philox_words(seed, stream, base as u64);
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

/// Uniform `[0, 1)` Philox4x32-10 draw on CPU matching `kernels/sample.cu::philox_uniform_f32`.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn philox_uniform_f32(seed: u64, stream: u64, count: usize) -> Vec<f32> {
    const INV_2_24: f64 = 1.0 / 16_777_216.0;
    let mut out = Vec::with_capacity(count);
    let blocks = count.div_ceil(4);
    for base in 0..blocks {
        let r = crate::sampling::philox_words(seed, stream, base as u64);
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
    let upcast_cap = u64::try_from(crate::convrot::TENSOR_CORE_ROWS - 1)?;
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

/// Spatial tile grid of a pixel frame: tile height and width, and per axis the tile starts and neighbour overlaps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeTiles {
    pub height: usize,
    pub width: usize,
    pub rows: (Vec<usize>, Vec<usize>),
    pub cols: (Vec<usize>, Vec<usize>),
}

impl VaeTiles {
    /// The released tiling (`VAE_TILE` px tiles, at least `VAE_TILE_MIN_OVERLAP` px overlap).
    pub fn released(spec: &VaeSpec, height: usize, width: usize) -> Result<Self> {
        let (tile_height, row_starts, row_overlaps) =
            vae_tiles(height, VAE_TILE, VAE_TILE_MIN_OVERLAP, spec.spatial_ratio)?;
        let (tile_width, col_starts, col_overlaps) =
            vae_tiles(width, VAE_TILE, VAE_TILE_MIN_OVERLAP, spec.spatial_ratio)?;
        Ok(Self {
            height: tile_height,
            width: tile_width,
            rows: (row_starts, row_overlaps),
            cols: (col_starts, col_overlaps),
        })
    }

    /// One tile over the whole frame (tiling off).
    pub fn whole(height: usize, width: usize) -> Self {
        Self {
            height,
            width,
            rows: (vec![0], Vec::new()),
            cols: (vec![0], Vec::new()),
        }
    }

    pub fn count(&self) -> usize {
        self.rows.0.len() * self.cols.0.len()
    }
}

/// Temporal decode plan of `latent_frames` latent frames: the latent tail repeated `pad` times, `chunks` decoded
/// chunks of `chunk_latents() + overlap_latents()` latent frames starting every `chunk_latents()`, and the output
/// frame count after the pad frames are cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodePlan {
    pub latent_frames: usize,
    pub pad: usize,
    pub chunks: usize,
    pub frames: usize,
}

impl DecodePlan {
    pub fn new(spec: &VaeSpec, latent_frames: usize) -> Result<Self> {
        let chunk = spec.chunk_latents();
        ensure!(latent_frames > 0, "empty latent video");
        let tokens = latent_frames + spec.token_drop;
        let pad = (chunk - tokens % chunk) % chunk;
        let chunks = (tokens + pad) / chunk - usize::from(spec.token_drop > 0);
        ensure!(
            chunks > 0,
            "{latent_frames} latent frames give no decode chunk"
        );
        let kept = chunk * spec.temporal_ratio - spec.frame_pre_padding();
        let tail = (chunk + spec.overlap_latents()) * spec.temporal_ratio
            - chunk * spec.temporal_ratio
            - spec.frame_pre_padding();
        let intra_tail = spec.clip_length % spec.temporal_ratio;
        let pad_frames: usize = (0..pad)
            .map(|k| {
                if intra_tail != 0 && (latent_frames + k).is_multiple_of(chunk) {
                    intra_tail
                } else {
                    spec.temporal_ratio
                }
            })
            .sum();
        let frames = (chunks * kept + if spec.token_drop > 0 { tail } else { 0 })
            .checked_sub(pad_frames)
            .context("pad frames exceed the decoded frames")?;
        Ok(Self {
            latent_frames,
            pad,
            chunks,
            frames,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub height: usize,
    pub width: usize,
    /// Frame count of the form `17 n + 5`.
    pub frames: usize,
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    /// Audio latents per channel.
    pub audio_latents: usize,
}

impl Geometry {
    /// Frames align to `17 n + 5`; H3 admits 5–15 seconds, HyperFlow up to 362 frames, at 24 fps.
    pub fn resolve(spec: &H3Spec, height: usize, width: usize, frames: usize) -> Result<Self> {
        let multiple = VAE_SPATIAL_RATIO * spec.patch[2];
        ensure!(
            height > 0
                && width > 0
                && height.is_multiple_of(multiple)
                && width.is_multiple_of(multiple),
            "canvas {height}x{width} is not a positive multiple of {multiple}"
        );
        ensure!(frames > 0, "frame count must be positive");
        let frames = frames
            .checked_add(
                (VAE_CLIP_LATENTS + VAE_CLIP_FRAMES - frames % VAE_CLIP_FRAMES) % VAE_CLIP_FRAMES,
            )
            .context("aligned video frame count overflow")?;
        let seconds = frames as f64 / f64::from(FPS);
        let maximum = if spec.is_hyperflow()? {
            MAX_SECONDS + 2.0 / f64::from(FPS)
        } else {
            MAX_SECONDS
        };
        ensure!(
            (MIN_SECONDS..=maximum).contains(&seconds),
            "aligned frame count {frames} is {seconds} s, outside [{MIN_SECONDS}, {maximum}]"
        );
        Ok(Self {
            height,
            width,
            frames,
            latent_frames: (frames - VAE_CLIP_LATENTS) / VAE_CLIP_FRAMES * VAE_CLIP_LATENTS + 2,
            latent_height: height / VAE_SPATIAL_RATIO,
            latent_width: width / VAE_SPATIAL_RATIO,
            audio_latents: (frames as f64 / f64::from(FPS) * AUDIO_LATENTS_PER_SECOND)
                .round_ties_even() as usize,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyframeAnchor {
    First,
    Last,
}

/// `[text | keyframe conditions | audio | video]` rows of one request.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedLayout {
    /// `[rows, 3]` `(t, h, w)` rotary coordinates.
    pub position_ids: Vec<[f64; 3]>,
    pub token_tags: Vec<u8>,
    /// Sequence rows of the video stream, conditioning rows first.
    pub video_indices: Vec<u32>,
    /// Sequence rows of the audio stream, channel-major.
    pub audio_indices: Vec<u32>,
    pub text_indices: Vec<u32>,
    pub condition_video_rows: usize,
}

impl PackedLayout {
    pub fn build(
        spec: &H3Spec,
        geometry: &Geometry,
        text_tags: &[u8],
        anchors: &[KeyframeAnchor],
    ) -> Result<Self> {
        ensure!(
            text_tags
                .iter()
                .all(|&tag| tag == TEXT_TAG || tag == VIDEO_TAG),
            "text rows carry a tag other than text or video"
        );
        let (patch_h, patch_w) = (spec.patch[1], spec.patch[2]);
        ensure!(
            geometry.latent_height.is_multiple_of(patch_h)
                && geometry.latent_width.is_multiple_of(patch_w),
            "latent canvas is not divisible by the patch"
        );
        let grid_h = geometry.latent_height / patch_h;
        let grid_w = geometry.latent_width / patch_w;
        let frame_rows = grid_h * grid_w;
        let text = text_tags.len();
        let condition = anchors.len() * frame_rows;
        let audio_rows = geometry.audio_latents * AUDIO_CHANNELS;
        let condition_start = text;
        let audio_start = condition_start + condition;
        let video_start = audio_start + audio_rows;
        let rows = video_start + geometry.latent_frames * frame_rows;
        u32::try_from(rows).context("packed sequence exceeds u32 rows")?;

        let sqrt_area = ((geometry.latent_height * geometry.latent_width) as f64).sqrt();
        let height_grid = spatial_grid(geometry.latent_height, patch_h, sqrt_area);
        let width_grid = spatial_grid(geometry.latent_width, patch_w, sqrt_area);
        let frame_grid: Vec<[f64; 2]> = height_grid
            .iter()
            .flat_map(|&h| width_grid.iter().map(move |&w| [h, w]))
            .collect();
        let origin = text as f64;
        let spans: Vec<f64> = (0..geometry.latent_frames)
            .map(|i| ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[i % ROPE_FRAMES_PER_LATENT.len()])
            .collect();

        let mut position_ids = vec![[0.0f64; 3]; rows];
        for (row, position) in position_ids.iter_mut().take(text).enumerate() {
            position[0] = row as f64;
        }
        for (index, anchor) in anchors.iter().enumerate() {
            let time = match anchor {
                KeyframeAnchor::First => origin,
                KeyframeAnchor::Last => origin + pairwise_sum(&spans) - ROPE_FRAME_RESCALE,
            };
            let start = condition_start + index * frame_rows;
            for (position, &[h, w]) in position_ids[start..start + frame_rows]
                .iter_mut()
                .zip(&frame_grid)
            {
                *position = [time, h, w];
            }
        }
        let (first_w, last_w) = (width_grid[0], width_grid[width_grid.len() - 1]);
        for (offset, position) in position_ids[audio_start..video_start]
            .iter_mut()
            .enumerate()
        {
            let latent = offset % geometry.audio_latents;
            let w = if offset < geometry.audio_latents {
                first_w
            } else {
                last_w
            };
            *position = [origin + latent as f64, 0.0, w];
        }
        let mut elapsed = 0.0f64;
        for (frame, span) in spans.iter().enumerate() {
            let start = video_start + frame * frame_rows;
            for (position, &[h, w]) in position_ids[start..start + frame_rows]
                .iter_mut()
                .zip(&frame_grid)
            {
                *position = [origin + elapsed, h, w];
            }
            elapsed += span;
        }

        let mut token_tags = text_tags.to_vec();
        token_tags.extend(std::iter::repeat_n(VIDEO_TAG, condition));
        token_tags.extend(std::iter::repeat_n(AUDIO_TAG, audio_rows));
        token_tags.extend(std::iter::repeat_n(VIDEO_TAG, rows - video_start));
        let range = |a: usize, b: usize| (a as u32..b as u32).collect::<Vec<_>>();
        let mut video_indices = range(condition_start, audio_start);
        video_indices.extend(range(video_start, rows));
        Ok(Self {
            position_ids,
            token_tags,
            video_indices,
            audio_indices: range(audio_start, video_start),
            text_indices: range(0, text),
            condition_video_rows: condition,
        })
    }

    pub fn rows(&self) -> usize {
        self.token_tags.len()
    }
}

/// `dim / patch` coordinates `(i * step + left) * 32`, `step = (left + ratio - left) / count`, `ratio = dim / sqrt_area`.
fn spatial_grid(dim: usize, patch: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let left = (1.0 - ratio) / 2.0;
    let count = dim / patch;
    let step = (left + ratio - left) / count as f64;
    (0..count)
        .map(|i| (i as f64 * step + left) * ROPE_SPATIAL_SCALE)
        .collect()
}

/// Pairwise f64 sum: sequential below 8 values, 8 interleaved accumulators up to 128, halves split at a multiple of 8.
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        values.iter().fold(0.0, |sum, &v| sum + v)
    } else if n <= 128 {
        let mut lanes = [0.0f64; 8];
        lanes.copy_from_slice(&values[..8]);
        let blocked = n - n % 8;
        for chunk in values[8..blocked].as_chunks::<8>().0 {
            for (lane, &v) in lanes.iter_mut().zip(chunk) {
                *lane += v;
            }
        }
        let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for &v in &values[blocked..] {
            sum += v;
        }
        sum
    } else {
        let half = n / 2 - (n / 2) % 8;
        pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
    }
}

/// Rectified-flow grid: `linspace(1, 0, points)` through `s * x / (1 + (s - 1) * x)` in f32, consecutive duplicates
/// collapsed; one model evaluation at `t = 1 - sigma` per sigma except the terminal 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
}

impl Schedule {
    pub fn new(grid_points: usize, shift: f64) -> Result<Self> {
        ensure!(
            (2..=MAX_GRID_POINTS).contains(&grid_points),
            "sigma grid of {grid_points} points outside [2, {MAX_GRID_POINTS}]"
        );
        ensure!(
            shift.is_finite() && shift > 0.0,
            "shift must be finite and positive"
        );
        let step = (0.0f32 - 1.0f32) / (grid_points - 1) as f32;
        let half = grid_points / 2;
        let (scale, slope) = (shift as f32, (shift - 1.0) as f32);
        let mut sigmas: Vec<f32> = Vec::with_capacity(grid_points);
        for i in 0..grid_points {
            let base = if i < half {
                1.0f32 + step * i as f32
            } else {
                0.0f32 - step * (grid_points - i - 1) as f32
            };
            let sigma = scale * base / (slope * base + 1.0f32);
            if sigmas.last() != Some(&sigma) {
                sigmas.push(sigma);
            }
        }
        let timesteps = sigmas[..sigmas.len() - 1]
            .iter()
            .map(|&sigma| 1.0f32 - sigma)
            .collect();
        Ok(Self { sigmas, timesteps })
    }
}

/// One HyperFlow evaluation: `t = 1 - sigma_i`, `r = 1 - sigma_{i+1}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowStep {
    pub video_t: f32,
    pub video_r: f32,
    pub audio_t: f32,
    pub audio_r: f32,
    pub keyframe_t: f32,
    pub keyframe_r: f32,
    pub reference_t: f32,
    pub reference_r: f32,
}

/// 4, 6 or 8 steps. Raw decimals cast f64 to f32, then video shift 12 and audio shift 3 in f32.
pub(crate) fn hyperflow_schedules(steps: usize) -> Result<(Schedule, Schedule)> {
    let raw: &[f64] = match steps {
        4 => &[1.0, 0.681872, 0.205019, 0.036496, 0.0],
        6 => &[1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0],
        8 => &[
            1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0,
        ],
        _ => bail!("HyperFlow step count {steps} is not 4, 6 or 8"),
    };
    let schedule = |shift| {
        let sigmas = shifted_sigmas(raw, shift);
        let timesteps = sigmas[..steps].iter().map(|&sigma| 1.0 - sigma).collect();
        Schedule { sigmas, timesteps }
    };
    Ok((schedule(12.0), schedule(3.0)))
}

/// 4, 6 or 8 exact shifted grids, including each step's endpoint.
pub fn hyperflow_steps(steps: usize) -> Result<Vec<FlowStep>> {
    let (video, audio) = hyperflow_schedules(steps)?;
    let key = KEYFRAME_NOISE_AUG as f32;
    let mut out = Vec::with_capacity(steps);
    for index in 0..steps {
        out.push(FlowStep {
            video_t: video.timesteps[index],
            video_r: 1.0 - video.sigmas[index + 1],
            audio_t: audio.timesteps[index],
            audio_r: 1.0 - audio.sigmas[index + 1],
            keyframe_t: key,
            keyframe_r: key,
            reference_t: 1.0,
            reference_r: 1.0,
        });
    }
    Ok(out)
}

fn shifted_sigmas(raw: &[f64], shift: f32) -> Vec<f32> {
    raw.iter()
        .map(|&base| {
            let base = base as f32;
            shift * base / ((shift - 1.0) * base + 1.0)
        })
        .collect()
}

/// Distinct timesteps of one evaluation, ascending, and the index of every sequence row into them.
/// `endpoints` is parallel to `timesteps` for a HyperFlow `(t, r)` pair, and empty for one time.
#[derive(Clone, Debug, PartialEq)]
pub struct RowTimesteps {
    pub timesteps: Vec<f32>,
    pub endpoints: Vec<f32>,
    pub indices: Vec<u32>,
}

impl RowTimesteps {
    /// Text and generated video rows at `video`, generated audio rows at `audio`, conditioning video rows at
    /// `max(video, 0.999)`.
    pub fn build(layout: &PackedLayout, video: f32, audio: f32) -> Self {
        let mut rows = vec![video; layout.rows()];
        let condition = (video as f64).max(KEYFRAME_NOISE_AUG) as f32;
        for &row in &layout.video_indices[..layout.condition_video_rows] {
            rows[row as usize] = condition;
        }
        for &row in &layout.audio_indices {
            rows[row as usize] = audio;
        }
        let mut timesteps = rows.clone();
        timesteps.sort_by(f32::total_cmp);
        timesteps.dedup();
        let indices = rows
            .iter()
            .map(|t| timesteps.partition_point(|v| v < t) as u32)
            .collect();
        Self {
            timesteps,
            endpoints: Vec::new(),
            indices,
        }
    }

    /// Distinct `(t, r)` pairs, sorted by `t` then `r`.
    /// Text and generated video rows take the video pair. Generated audio rows take the audio pair.
    /// Conditioning video rows take the keyframe pair.
    pub fn hyperflow(layout: &PackedLayout, step: &FlowStep) -> Self {
        let mut pairs = vec![(step.video_t, step.video_r); layout.rows()];
        for &row in &layout.video_indices[..layout.condition_video_rows] {
            pairs[row as usize] = (step.keyframe_t, step.keyframe_r);
        }
        for &row in &layout.audio_indices {
            pairs[row as usize] = (step.audio_t, step.audio_r);
        }
        let mut unique = pairs.clone();
        unique.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        unique.dedup();
        let indices = pairs
            .iter()
            .map(|pair| {
                unique.partition_point(|v| {
                    v.0.total_cmp(&pair.0).then(v.1.total_cmp(&pair.1)).is_lt()
                }) as u32
            })
            .collect();
        Self {
            timesteps: unique.iter().map(|pair| pair.0).collect(),
            endpoints: unique.iter().map(|pair| pair.1).collect(),
            indices,
        }
    }

    pub fn adaln_indices(&self, layout: &PackedLayout) -> Vec<u32> {
        self.indices
            .iter()
            .zip(&layout.token_tags)
            .map(|(&index, &tag)| index * MODALITIES + u32::from(tag))
            .collect()
    }
}

/// One `RowTimesteps` per model evaluation; both grids must keep the same length after collapsing.
pub fn row_timestep_plan(
    layout: &PackedLayout,
    video: &Schedule,
    audio: &Schedule,
) -> Result<Vec<RowTimesteps>> {
    ensure!(
        video.timesteps.len() == audio.timesteps.len(),
        "video and audio grids collapse to {} and {} evaluations",
        video.timesteps.len(),
        audio.timesteps.len()
    );
    Ok(video
        .timesteps
        .iter()
        .zip(&audio.timesteps)
        .map(|(&v, &a)| RowTimesteps::build(layout, v, a))
        .collect())
}

/// Low-rank adapter: `rank` and the output scale `alpha / rank`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoraAdapter {
    pub rank: usize,
    pub scale: f32,
}

/// Every `(timestep, tag)` AdaLN pair addressed by any evaluation of a request, with per-evaluation row maps.
#[derive(Clone, Debug, PartialEq)]
pub struct AdalnPlan {
    /// Distinct timesteps over all evaluations, ascending. HyperFlow stores `t` here.
    pub timesteps: Vec<f32>,
    /// Endpoint `r` parallel to `timesteps`. Empty for a single-time plan.
    pub endpoints: Vec<f32>,
    /// `(index into timesteps, tag)` in ascending order.
    pub pairs: Vec<(u32, u8)>,
    /// Per evaluation, the pair of every sequence row.
    pub row_pairs: Vec<Vec<u32>>,
    /// Per evaluation, the index into `timesteps` of every sequence row.
    pub row_timesteps: Vec<Vec<u32>>,
}

impl AdalnPlan {
    pub fn build(layout: &PackedLayout, plan: &[RowTimesteps]) -> Result<Self> {
        Self::from_tags(&layout.token_tags, plan)
    }

    /// `(timestep, tag)` pairs addressed by `token_tags` over every evaluation in `plan`.
    /// A plan whose rows carry `endpoints` keys each row by `(t, r)`.
    pub fn from_tags(token_tags: &[u8], plan: &[RowTimesteps]) -> Result<Self> {
        if plan.iter().any(|step| !step.endpoints.is_empty()) {
            let (timesteps, endpoints, row_timesteps) = endpoint_rows(plan)?;
            return Ok(plan_from_rows(
                token_tags,
                timesteps,
                endpoints,
                row_timesteps,
            ));
        }
        let mut timesteps: Vec<f32> = plan
            .iter()
            .flat_map(|step| step.timesteps.clone())
            .collect();
        timesteps.sort_by(f32::total_cmp);
        timesteps.dedup();
        let global = |t: f32| timesteps.partition_point(|&v| v < t) as u32;
        let row_timesteps: Vec<Vec<u32>> = plan
            .iter()
            .map(|step| {
                let map: Vec<u32> = step.timesteps.iter().map(|&t| global(t)).collect();
                step.indices.iter().map(|&i| map[i as usize]).collect()
            })
            .collect();
        Ok(plan_from_rows(
            token_tags,
            timesteps,
            Vec::new(),
            row_timesteps,
        ))
    }
}

fn plan_from_rows(
    token_tags: &[u8],
    timesteps: Vec<f32>,
    endpoints: Vec<f32>,
    row_timesteps: Vec<Vec<u32>>,
) -> AdalnPlan {
    let mut pairs: Vec<(u32, u8)> = row_timesteps
        .iter()
        .flat_map(|rows| rows.iter().zip(token_tags).map(|(&t, &tag)| (t, tag)))
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    let row_pairs = row_timesteps
        .iter()
        .map(|rows| {
            rows.iter()
                .zip(token_tags)
                .map(|(&t, &tag)| pairs.partition_point(|&p| p < (t, tag)) as u32)
                .collect()
        })
        .collect();
    AdalnPlan {
        timesteps,
        endpoints,
        pairs,
        row_pairs,
        row_timesteps,
    }
}

/// Sorted distinct modality tags the plan's pairs address; one AdaLN weight block is read per tag.
pub fn adaln_tags(pairs: &[(u32, u8)]) -> Vec<u8> {
    let mut tags: Vec<u8> = pairs.iter().map(|&(_, tag)| tag).collect();
    tags.sort_unstable();
    tags.dedup();
    tags
}

/// Compact block index of `tag` among the plan's `tags`, erroring by name.
pub fn adaln_block(tags: &[u8], tag: u8) -> Result<usize> {
    tags.iter()
        .position(|&candidate| candidate == tag)
        .with_context(|| format!("adaln tag {tag} outside the plan's tag set"))
}

/// Flat element offset of pair `(t, tag)`'s `width` block in the compact table `[timesteps, tags.len() * width]`.
pub fn adaln_pair_offset(tags: &[u8], width: usize, t: u32, tag: u8) -> Result<usize> {
    Ok((t as usize * tags.len() + adaln_block(tags, tag)?) * width)
}

type EndpointRows = (Vec<f32>, Vec<f32>, Vec<Vec<u32>>);

fn endpoint_rows(plan: &[RowTimesteps]) -> Result<EndpointRows> {
    for step in plan {
        ensure!(
            step.endpoints.len() == step.timesteps.len(),
            "HyperFlow endpoints differ from its timesteps"
        );
    }
    let mut keys: Vec<(f32, f32)> = plan
        .iter()
        .flat_map(|step| {
            step.timesteps
                .iter()
                .copied()
                .zip(step.endpoints.iter().copied())
        })
        .collect();
    keys.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    keys.dedup();
    let global = |t: f32, r: f32| {
        keys.partition_point(|v| v.0.total_cmp(&t).then(v.1.total_cmp(&r)).is_lt()) as u32
    };
    let row_timesteps = plan
        .iter()
        .map(|step| {
            let map: Vec<u32> = step
                .timesteps
                .iter()
                .zip(&step.endpoints)
                .map(|(&t, &r)| global(t, r))
                .collect();
            step.indices.iter().map(|&i| map[i as usize]).collect()
        })
        .collect();
    Ok((
        keys.iter().map(|pair| pair.0).collect(),
        keys.iter().map(|pair| pair.1).collect(),
        row_timesteps,
    ))
}

/// The F32 time-embedder tensors (`time_embedder.linear_1/2`) the AdaLN input is computed from.
pub struct AdalnTimeEmbedder {
    pub linear_1_weight: Vec<f32>,
    pub linear_1_bias: Vec<f32>,
    pub linear_2_weight: Vec<f32>,
    pub linear_2_bias: Vec<f32>,
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// f32 `time_embedder(time_proj(t))`, `[timesteps, time_dim]`, before the AdaLN SiLU.
/// Sinusoid `[cos(t f_i), sin(t f_i)]`, `f_i = exp(-ln(10000) * i / half)` in f32; the two F32 linears accumulate in
/// f64 and round once.
fn time_embed(spec: &H3Spec, time: &AdalnTimeEmbedder, timesteps: &[f32]) -> Vec<f32> {
    let half = spec.freq_dim / 2;
    let log_period = -(10000.0f64.ln()) as f32;
    let frequencies: Vec<f32> = (0..half)
        .map(|i| (log_period * i as f32 / half as f32).exp())
        .collect();
    let mut x = Vec::with_capacity(timesteps.len() * spec.freq_dim);
    for &t in timesteps {
        x.extend(frequencies.iter().map(|&f| (t * f).cos()));
        x.extend(frequencies.iter().map(|&f| (t * f).sin()));
    }
    let hidden = f32_linear(
        &time.linear_1_weight,
        &time.linear_1_bias,
        &x,
        spec.freq_dim,
    );
    let hidden: Vec<f32> = hidden.into_iter().map(silu).collect();
    f32_linear(
        &time.linear_2_weight,
        &time.linear_2_bias,
        &hidden,
        spec.time_hidden,
    )
}

/// `silu(time_embedder(sinusoid(t)))` rounded to BF16, `[timesteps, time_dim]`: the input of every AdaLN projection.
pub fn adaln_input(spec: &H3Spec, time: &AdalnTimeEmbedder, timesteps: &[f32]) -> Vec<half::bf16> {
    time_embed(spec, time, timesteps)
        .into_iter()
        .map(|v| half::bf16::from_f32(silu(v)))
        .collect()
}

/// Pre-SiLU `mix_temb` lanes, `[timesteps, time_dim]`.
pub(crate) fn mixed_temb(
    spec: &H3Spec,
    current: &AdalnTimeEmbedder,
    endpoint: &AdalnTimeEmbedder,
    timesteps: &[f32],
    endpoints: &[f32],
    gate: f32,
) -> Result<Vec<f32>> {
    ensure!(
        timesteps.len() == endpoints.len() && gate.is_finite(),
        "HyperFlow temb extent"
    );
    let current = time_embed(spec, current, timesteps);
    let endpoint = time_embed(spec, endpoint, endpoints);
    ensure!(
        current.len() == endpoint.len() && current.iter().chain(&endpoint).all(|v| v.is_finite()),
        "HyperFlow temb is not finite"
    );
    Ok(current
        .into_iter()
        .zip(endpoint)
        .map(|(c, e)| mix_temb(c, e, gate))
        .collect())
}

/// SiLU of `mix_temb` on each f32 lane of the two time embedders, rounded to BF16.
pub fn mixed_adaln_input(
    spec: &H3Spec,
    current: &AdalnTimeEmbedder,
    endpoint: &AdalnTimeEmbedder,
    timesteps: &[f32],
    endpoints: &[f32],
    gate: f32,
) -> Result<Vec<half::bf16>> {
    Ok(
        mixed_temb(spec, current, endpoint, timesteps, endpoints, gate)?
            .into_iter()
            .map(|v| half::bf16::from_f32(silu(v)))
            .collect(),
    )
}

/// `x [rows, input] * weight[output, input]^T + bias`.
fn f32_linear(weight: &[f32], bias: &[f32], x: &[f32], input: usize) -> Vec<f32> {
    x.chunks_exact(input)
        .flat_map(|row| {
            weight
                .chunks_exact(input)
                .zip(bias)
                .map(|(w, &b)| {
                    (row.iter()
                        .zip(w)
                        .map(|(&a, &w)| f64::from(a) * f64::from(w))
                        .sum::<f64>()
                        + f64::from(b)) as f32
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// `[rows, 6 * rope_freq_dim]` BF16 rotary table: the cosines of each row's `3 * rope_freq_dim` angles, then their
/// sines. Angle `(axis, i)` is `f32(position[axis]) * inv_freq[i]` with `inv_freq[i] = 1 / theta^(2i / (2 *
/// rope_freq_dim))` in f32; axes in `(t, h, w)` order.
pub fn rotary_rows(
    rope_freq_dim: usize,
    rope_theta: f32,
    positions: &[[f64; 3]],
) -> Vec<half::bf16> {
    let width = 2 * rope_freq_dim;
    let inv_freq: Vec<f32> = (0..rope_freq_dim)
        .map(|i| 1.0f32 / rope_theta.powf((2 * i) as f32 / width as f32))
        .collect();
    let mut table = Vec::with_capacity(positions.len() * 3 * width);
    let mut angles = Vec::with_capacity(3 * rope_freq_dim);
    for position in positions {
        angles.clear();
        for &coordinate in position {
            angles.extend(inv_freq.iter().map(|&f| coordinate as f32 * f));
        }
        table.extend(angles.iter().map(|a| half::bf16::from_f32(a.cos())));
        table.extend(angles.iter().map(|a| half::bf16::from_f32(a.sin())));
    }
    table
}

pub fn rotary_table(spec: &H3Spec, layout: &PackedLayout) -> Vec<half::bf16> {
    rotary_rows(spec.rope_freq_dim, spec.rope_theta, &layout.position_ids)
}

/// `[rows, head_dim]` f32 interleaved-mRoPE table of the Qwen3-VL conditioner: the cosines of each prompt row's
/// `head_dim / 2` angles, then their sines. Angle `j` is `f32(position[axis(j)]) * inv_freq[j]` with `inv_freq[j] =
/// 1 / f32(theta^(2j / head_dim))`, the power in f64.
pub fn mrope_table(
    plan: &crate::vision_input::PositionPlan,
    section: [u32; 3],
    theta: f32,
    head_dim: u32,
) -> Result<Vec<f32>> {
    let half = head_dim as usize / 2;
    ensure!(
        section.iter().sum::<u32>() as usize == half,
        "mRoPE section {section:?} does not cover head_dim {head_dim}"
    );
    let inv_freq: Vec<f32> = (0..half)
        .map(|j| 1.0f32 / f64::from(theta).powf(f64::from((2 * j) as f32 / head_dim as f32)) as f32)
        .collect();
    let rows = plan.prompt_rows();
    let mut table = Vec::with_capacity(rows * 2 * half);
    let mut angles = vec![0f32; half];
    for row in 0..rows {
        for (j, angle) in angles.iter_mut().enumerate() {
            *angle = plan.rotary_position(section, j, row)? as f32 * inv_freq[j];
        }
        table.extend(angles.iter().map(|a| a.cos()));
        table.extend(angles.iter().map(|a| a.sin()));
    }
    Ok(table)
}

/// Conditioner token ids, row tags, image grids `[t, h, w]`, Qwen3-VL pixel rows, and ordered keyframe anchors.
/// Each keyframe stores planar u8 pixels `[3, height, width]`.
/// `seed` is the request input from which the four normal draws are generated on device; the conditioning posterior
/// uses `KEYFRAME_ENCODE_SEED` instead. There is no recorded-draw path. Sampling: pixel frames, evaluation count and
/// the video / audio grid shifts.
#[derive(Clone, Debug, PartialEq)]
pub struct H3Request {
    pub token_ids: Vec<u32>,
    pub text_tags: Vec<u8>,
    pub grids: Vec<crate::vision_input::ImageGrid>,
    pub pixel_values: Vec<f32>,
    pub keyframes: Vec<(KeyframeAnchor, Vec<u8>)>,
    pub height: usize,
    pub width: usize,
    pub frames: usize,
    pub seed: u64,
    pub evaluations: usize,
    pub shifts: (f64, f64),
}

impl H3Request {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn geometry(&self, spec: &H3Spec) -> Result<Geometry> {
        let frame_bytes = self
            .height
            .checked_mul(self.width)
            .and_then(|n| n.checked_mul(3))
            .context("video keyframe extent overflow")?;
        ensure!(
            !self.token_ids.is_empty()
                && self.token_ids.len() == self.text_tags.len()
                && self.keyframes.len() <= 2
                && self.keyframes.len() == self.grids.len()
                && self.keyframes.iter().all(|(_, p)| p.len() == frame_bytes)
                && self.keyframes.windows(2).all(|pair| {
                    pair[0].0 == KeyframeAnchor::First && pair[1].0 == KeyframeAnchor::Last
                })
                && self.pixel_values.iter().all(|v| v.is_finite()),
            "video prompt, keyframes or image grids differ from their declared extents"
        );
        ensure!(
            !self.keyframes.is_empty() || self.pixel_values.is_empty(),
            "video without keyframes has image pixels"
        );
        Geometry::resolve(spec, self.height, self.width, self.frames)
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn layout(&self, spec: &H3Spec) -> Result<(Geometry, PackedLayout)> {
        let geometry = self.geometry(spec)?;
        let anchors = self
            .keyframes
            .iter()
            .map(|(anchor, _)| *anchor)
            .collect::<Vec<_>>();
        let layout = PackedLayout::build(spec, &geometry, &self.text_tags, &anchors)?;
        Ok((geometry, layout))
    }
}

/// Released canvas of MiniMax-H3 (model definition `canvas_short_edge` and `canvas_max_pixels`) and the aspect
/// ratios it was trained over.
const CANVAS_SHORT_EDGE: f64 = 768.0;
const CANVAS_MAX_PIXELS: f64 = 768.0 * 1344.0;
const CANVAS_ASPECT: (f64, f64) = (0.25, 4.0);

/// The canvas `(height, width)` of an aspect `aspect_width : aspect_height` (model definition `resolve_canvas_size`):
/// short edge 768, area capped at 768 * 1344, both axes rounded half to even to a multiple of the latent patch (32).
pub fn canvas_size(spec: &H3Spec, aspect_width: f64, aspect_height: f64) -> Result<(usize, usize)> {
    ensure!(
        aspect_width > 0.0 && aspect_height > 0.0,
        "aspect ratio {aspect_width}:{aspect_height} is not positive"
    );
    let ratio = aspect_width / aspect_height;
    ensure!(
        (CANVAS_ASPECT.0..=CANVAS_ASPECT.1).contains(&ratio),
        "aspect ratio {ratio} lies outside [{}, {}]",
        CANVAS_ASPECT.0,
        CANVAS_ASPECT.1
    );
    let (mut width, mut height) = if ratio >= 1.0 {
        (CANVAS_SHORT_EDGE * ratio, CANVAS_SHORT_EDGE)
    } else {
        (CANVAS_SHORT_EDGE, CANVAS_SHORT_EDGE / ratio)
    };
    let area = width * height;
    if area > CANVAS_MAX_PIXELS {
        let scale = (CANVAS_MAX_PIXELS / area).powf(0.5);
        (width, height) = (width * scale, height * scale);
    }
    let multiple = (VAE_SPATIAL_RATIO * spec.patch[2]) as f64;
    let snap = |v: f64| ((v / multiple).round_ties_even() * multiple).max(multiple) as usize;
    Ok((snap(height), snap(width)))
}

/// Token ids and row tags of an i2va / fl2va presentation (model definition encoders.py:283-301): per keyframe the
/// label `"<Picture {i}>: "` (text rows) and `<|vision_start|>`, `image_tokens[i]` x `<|image_pad|>`,
/// `<|vision_end|>` (video rows), then the prompt verbatim (text rows), all without special tokens.
pub fn presentation(
    tokenizer: &crate::serve::detok::Shared,
    prompt: &str,
    image_tokens: &[usize],
) -> Result<(Vec<u32>, Vec<u8>)> {
    let (start, pad, end) = (
        tokenizer.token_id("<|vision_start|>")?,
        tokenizer.token_id("<|image_pad|>")?,
        tokenizer.token_id("<|vision_end|>")?,
    );
    let (mut ids, mut tags) = (Vec::new(), Vec::new());
    for (index, &count) in image_tokens.iter().enumerate() {
        let label = tokenizer.encode_chat(&format!("<Picture {}>: ", index + 1))?;
        tags.extend(std::iter::repeat_n(TEXT_TAG, label.len()));
        ids.extend(label);
        ids.push(start);
        ids.extend(std::iter::repeat_n(pad, count));
        ids.push(end);
        tags.extend(std::iter::repeat_n(VIDEO_TAG, count + 2));
    }
    let text = tokenizer.encode_chat(prompt)?;
    tags.extend(std::iter::repeat_n(TEXT_TAG, text.len()));
    ids.extend(text);
    Ok((ids, tags))
}

/// The four documented (seed, stream) pairs of one request, in the pipeline's draw order: conditioning posterior
/// eps, anchor noise, video noise, audio rows. The posterior uses the definition's fixed encode seed; the other three
/// use the request seed. Each pair is a distinct Philox counter range; no identity with the model definition's torch
/// generator is claimed.
pub fn noise_draws(seed: u64) -> [(u64, u64); 4] {
    [
        (KEYFRAME_ENCODE_SEED, STREAM_POSTERIOR_EPS),
        (seed, STREAM_ANCHOR_NOISE),
        (seed, STREAM_VIDEO_NOISE),
        (seed, STREAM_AUDIO_ROWS),
    ]
}

/// An i2va request from a prompt and a decoded keyframe image: the keyframe stretched onto the canvas of its own
/// aspect with Lanczos-3 (model definition before_encoder.py:141-144, PIL `resize(LANCZOS)`), its Qwen3-VL
/// `pixel_values` and grid through the text encoder's image processor, the presentation, the aligned frame count,
/// the request `seed` and sampling (evaluations, video / audio shifts). The conditioning posterior is seeded with
/// `KEYFRAME_ENCODE_SEED`, fixed independently of `seed` by the model definition.
pub fn prepare_i2va(
    model: &Path,
    prompt: &str,
    keyframe: &crate::serve::image::RgbImage,
    (frames, seed): (usize, u64),
    (evaluations, shifts): (usize, (f64, f64)),
    tokenizer: (&Path, &crate::serve::detok::Shared),
) -> Result<H3Request> {
    let spec = H3Spec::read(model)?;
    prepare_video(
        model,
        &spec,
        prompt,
        &[(KeyframeAnchor::First, keyframe)],
        ((frames, seed), (evaluations, shifts)),
        tokenizer,
    )
}

pub(crate) fn prepare_video(
    model: &Path,
    spec: &H3Spec,
    prompt: &str,
    keyframes: &[(KeyframeAnchor, &crate::serve::image::RgbImage)],
    ((frames, seed), (evaluations, shifts)): ((usize, u64), (usize, (f64, f64))),
    tokenizer: (&Path, &crate::serve::detok::Shared),
) -> Result<H3Request> {
    let encoder = model.join("text_encoder");
    ensure!(
        tokenizer.0 == encoder,
        "tokenizer loaded from {} but the request's text encoder is {}",
        tokenizer.0.display(),
        encoder.display()
    );
    ensure!(
        keyframes.len() <= 2
            && keyframes.windows(2).all(|pair| {
                pair[0].0 == KeyframeAnchor::First && pair[1].0 == KeyframeAnchor::Last
            }),
        "video keyframes must be first, last, or first followed by last"
    );
    let (aspect_width, aspect_height) = keyframes.first().map_or((16.0, 9.0), |(_, image)| {
        (image.width as f64, image.height as f64)
    });
    let (height, width) = canvas_size(spec, aspect_width, aspect_height)?;
    let geometry = Geometry::resolve(spec, height, width, frames)?;
    let mut grids = Vec::new();
    let mut pixel_values = Vec::new();
    let mut image_tokens = Vec::new();
    let mut pixels = Vec::with_capacity(keyframes.len());
    if !keyframes.is_empty() {
        let processor = crate::serve::image::Processor::load(&encoder, None)?
            .context("MiniMax-H3 text encoder without an image processor")?;
        let merge = (processor.merge() * processor.merge()) as usize;
        for (index, &(anchor, image)) in keyframes.iter().enumerate() {
            let canvas = video_keyframe_canvas(image, [height, width], index > 0)?;
            let packed = processor.prepare_rgb(&canvas)?;
            image_tokens.extend(
                packed
                    .grids
                    .iter()
                    .map(|g| (g.t * g.h * g.w) as usize / merge),
            );
            grids.extend(packed.grids);
            pixel_values.extend(packed.pixel_values);
            let planes = (0..3)
                .flat_map(|c| canvas.pixels.iter().skip(c).step_by(3).copied())
                .collect();
            pixels.push((anchor, planes));
        }
    }
    let (token_ids, text_tags) = presentation(tokenizer.1, prompt, &image_tokens)?;
    Ok(H3Request {
        token_ids,
        text_tags,
        grids,
        pixel_values,
        keyframes: pixels,
        height,
        width,
        frames: geometry.frames,
        seed,
        evaluations,
        shifts,
    })
}

fn video_keyframe_canvas(
    image: &crate::serve::image::RgbImage,
    [height, width]: [usize; 2],
    cover: bool,
) -> Result<crate::serve::image::RgbImage> {
    use crate::serve::image::{ResizeRounding, RgbImage, resize_lanczos};
    ensure!(
        image.width > 0
            && image.height > 0
            && image
                .width
                .checked_mul(image.height)
                .and_then(|n| n.checked_mul(3))
                == Some(image.pixels.len())
            && height > 0
            && width > 0,
        "video keyframe RGB extent mismatch"
    );
    let [out_h, out_w] = if cover {
        let scale = (width as f64 / image.width as f64).max(height as f64 / image.height as f64);
        [
            height.max((image.height as f64 * scale).round_ties_even() as usize),
            width.max((image.width as f64 * scale).round_ties_even() as usize),
        ]
    } else {
        [height, width]
    };
    let resized = resize_lanczos(
        &image.pixels,
        [image.height, image.width, 3],
        [out_h, out_w],
        ResizeRounding::Fixed22,
    )?;
    if [out_h, out_w] == [height, width] {
        return Ok(RgbImage {
            width,
            height,
            pixels: resized,
        });
    }
    let (top, left) = ((out_h - height) / 2, (out_w - width) / 2);
    let mut pixels = Vec::with_capacity(height * width * 3);
    for y in top..top + height {
        let start = (y * out_w + left) * 3;
        pixels.extend_from_slice(&resized[start..start + width * 3]);
    }
    Ok(RgbImage {
        width,
        height,
        pixels,
    })
}

/// Generated media: u8 frames `[frames, height, width, 3]` and stereo PCM `[2, samples]` F32 at `sampling_rate`.
#[derive(Clone, Debug, PartialEq)]
pub struct H3Output {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub video: Vec<u8>,
    pub samples: usize,
    pub sampling_rate: usize,
    pub audio: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct MiniMaxH3I2vaRequest {
    pub model: PathBuf,
    pub lora: PathBuf,
    pub keyframe: PathBuf,
    pub prompt: String,
    pub frames: usize,
    pub seed: u64,
    pub gguf: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct HyperFlowH3Request {
    pub model: PathBuf,
    pub base_model: PathBuf,
    pub first_frame: Option<PathBuf>,
    pub last_frame: Option<PathBuf>,
    pub prompt: String,
    pub frames: usize,
    pub seed: u64,
}

pub fn is_hyperflow_model(model: &Path) -> Result<bool> {
    let mut family = None;
    for (component, hyperflow) in [
        ("transformer", false),
        ("fl2va_int8_convrot", true),
        ("fl2va_bf16", true),
    ] {
        let path = model.join(component).join("config.json");
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
        };
        let config =
            serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
        let actual = H3Spec::parse(&config)?.is_hyperflow()?;
        ensure!(
            actual == hyperflow,
            "video transformer class differs from its published component at {}",
            path.display()
        );
        ensure!(
            family.is_none() || family == Some(actual),
            "ambiguous video transformer components in {}",
            model.display()
        );
        family = Some(actual);
    }
    family.with_context(|| {
        format!(
            "video needs transformer/config.json, fl2va_int8_convrot/config.json or fl2va_bf16/config.json in {}",
            model.display()
        )
    })
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn read_video_keyframe(path: &Path) -> Result<crate::serve::image::RgbImage> {
    crate::serve::image::decode_image(
        &fs::read(path).with_context(|| format!("read keyframe {}", path.display()))?,
        None,
    )
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl MiniMaxH3I2vaRequest {
    pub fn prepare(&self, tokenizer: (&Path, &crate::serve::detok::Shared)) -> Result<H3Request> {
        H3Spec::read(&self.model)?;
        let keyframe = read_video_keyframe(&self.keyframe)?;
        prepare_i2va(
            &self.model,
            &self.prompt,
            &keyframe,
            (self.frames, self.seed),
            (8, (6.0, 3.0)),
            tokenizer,
        )
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn run_minimax_h3_i2va(
    request: &MiniMaxH3I2vaRequest,
    tokenizer: (&Path, &crate::serve::detok::Shared),
    options: crate::RunOptions,
    low_precision_attention: bool,
) -> Result<H3Output> {
    crate::backend::with_verbose(options.verbose, || {
        let prepared = request.prepare(tokenizer)?;
        generate(
            &request.model,
            &request.lora,
            &prepared,
            (options.device, &options.runtime_dir),
            request.gguf.as_deref(),
            low_precision_attention,
        )
    })
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl HyperFlowH3Request {
    #[cfg(feature = "cuda")]
    pub fn prepare(&self, tokenizer: (&Path, &crate::serve::detok::Shared)) -> Result<H3Request> {
        let (_, spec) = load_hyperflow_component(&self.model, "fl2va_int8_convrot", true)?
            .with_context(|| {
                format!(
                    "CUDA HyperFlow requires fl2va_int8_convrot/config.json in {}",
                    self.model.display()
                )
            })?;
        self.prepare_with_spec(&spec, tokenizer)
    }

    fn prepare_with_spec(
        &self,
        spec: &H3Spec,
        tokenizer: (&Path, &crate::serve::detok::Shared),
    ) -> Result<H3Request> {
        let image = |path: &Option<PathBuf>| path.as_deref().map(read_video_keyframe).transpose();
        let (first, last) = (image(&self.first_frame)?, image(&self.last_frame)?);
        let anchors: Vec<_> = [
            (KeyframeAnchor::First, &first),
            (KeyframeAnchor::Last, &last),
        ]
        .into_iter()
        .filter_map(|(anchor, image)| image.as_ref().map(|image| (anchor, image)))
        .collect();
        prepare_video(
            &self.base_model,
            spec,
            &self.prompt,
            &anchors,
            ((self.frames, self.seed), (6, (12.0, 3.0))),
            tokenizer,
        )
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn load_hyperflow_component(
    model: &Path,
    name: &str,
    expect_quantized: bool,
) -> Result<Option<(PathBuf, H3Spec)>> {
    let component = model.join(name);
    let path = component.join("config.json");
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
    };
    let spec = H3Spec::parse(
        &serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?,
    )?;
    ensure!(spec.is_hyperflow()?, "{name} component is not HyperFlow");
    ensure!(
        spec.int8_convrot.is_some() == expect_quantized,
        "{name} quantization presence disagrees with component name"
    );
    Ok(Some((component, spec)))
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
fn select_hyperflow_component<'a>(
    model: &Path,
    bf16: Option<&'a (PathBuf, H3Spec)>,
    int8: Option<&'a (PathBuf, H3Spec)>,
    cuda: bool,
    prefer_bf16: impl FnOnce(&Path, &H3Spec) -> Result<bool>,
) -> Result<&'a Path> {
    if cuda {
        return int8.map(|(dir, _)| dir.as_path()).with_context(|| {
            format!(
                "CUDA HyperFlow requires fl2va_int8_convrot/config.json in {}",
                model.display()
            )
        });
    }
    match (bf16, int8) {
        (Some((bf16_dir, bf16_spec)), Some((int8_dir, _))) => {
            if prefer_bf16(bf16_dir, bf16_spec)? {
                Ok(bf16_dir.as_path())
            } else {
                Ok(int8_dir.as_path())
            }
        }
        (Some((dir, _)), None) | (None, Some((dir, _))) => Ok(dir.as_path()),
        (None, None) => bail!(
            "HyperFlow needs fl2va_int8_convrot/config.json or fl2va_bf16/config.json in {}",
            model.display()
        ),
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn run_hyperflow_h3_video(
    request: &HyperFlowH3Request,
    tokenizer: (&Path, &crate::serve::detok::Shared),
    options: crate::RunOptions,
    low_precision_attention: bool,
) -> Result<H3Output> {
    crate::backend::with_verbose(options.verbose, || {
        let bf16 = load_hyperflow_component(&request.model, "fl2va_bf16", false)?;
        let int8 = load_hyperflow_component(&request.model, "fl2va_int8_convrot", true)?;
        let cuda = cfg!(feature = "cuda");
        let spec = if cuda {
            &int8
                .as_ref()
                .with_context(|| {
                    format!(
                        "CUDA HyperFlow requires fl2va_int8_convrot/config.json in {}",
                        request.model.display()
                    )
                })?
                .1
        } else {
            bf16.as_ref()
                .or(int8.as_ref())
                .map(|(_, spec)| spec)
                .with_context(|| {
                    format!(
                        "HyperFlow needs fl2va_int8_convrot/config.json or fl2va_bf16/config.json in {}",
                        request.model.display()
                    )
                })?
        };
        let prepared = request.prepare_with_spec(spec, tokenizer)?;
        let component = select_hyperflow_component(
            &request.model,
            bf16.as_ref(),
            int8.as_ref(),
            cuda,
            |bf16_dir, bf16_spec| {
                let (geometry, _) = prepared.layout(bf16_spec)?;
                crate::backend::cuda::engine::minimax_h3::prefer_hyperflow_bf16(
                    options.device,
                    bf16_spec,
                    bf16_dir,
                    &geometry,
                )
            },
        )?;
        crate::backend::cuda::engine::minimax_h3::generate_hyperflow(
            &request.base_model,
            component,
            &prepared,
            (options.device, &options.runtime_dir),
            low_precision_attention,
        )
    })
}

/// Image-row AdaLN tag. Slot 0 of the 3-slot modulation table; text rows stay `TEXT_TAG`.
pub const IMAGE_TAG: u8 = 0;
/// Default smallest generation area, in pixels: `2048 * 2048`.
pub const IMAGE_MIN_GENERATION_AREA: usize = 2048 * 2048;
/// Tokens kept from a prompt or a picture label.
pub const IMAGE_MAX_SEQUENCE_LENGTH: usize = 4096;
/// Released VAE reference short-edge bounds, in pixels.
pub const IMAGE_REFERENCE_MIN_SHORT: usize = 1024;
pub const IMAGE_REFERENCE_MAX_SHORT: usize = 2048;
/// Released vision-tower short edge, in pixels. The minimum and the maximum are the same value.
pub const IMAGE_VISION_SHORT: usize = 1024;
const IMAGE_MIN_AREA_BOUND: usize = 1024;
const IMAGE_MAX_AREA_BOUND: usize = 4096 * 4096;
/// Published sampling grid, seven values, six evaluations. `shift_provided_sigmas` is false.
pub const IMAGE_SAMPLE_SIGMAS: [f64; 7] = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
];
const IMAGE_TRANSFORMER_KEYS: [&str; 20] = [
    "_class_name",
    "_diffusers_version",
    "num_attention_heads",
    "attention_head_dim",
    "hidden_size",
    "num_layers",
    "num_refiner_layers",
    "ffn_dim",
    "in_channels",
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
    "num_pdd_heads",
];
const IMAGE_VAE_KEYS: [&str; 22] = [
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
    "latents_mean",
    "latents_std",
];

/// MiniMax-H3-Image transformer (`transformer_diffusers/config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct ImageSpec {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub refiner_layers: usize,
    pub ffn: usize,
    pub in_channels: usize,
    /// `(t, h, w)` latent patch.
    pub patch: [usize; 3],
    pub text_dim: usize,
    pub freq_dim: usize,
    pub time_hidden: usize,
    pub time_dim: usize,
    pub rope_freq_dim: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub final_norm_eps: f32,
    /// One output head per sampling evaluation.
    pub pdd_heads: usize,
}

impl ImageSpec {
    /// Reads `transformer_diffusers/config.json` and checks `vae_diffusers/config.json`.
    pub fn read(model_dir: &Path) -> Result<Self> {
        let read = |component: &str| -> Result<Value> {
            let path = model_dir.join(component).join("config.json");
            serde_json::from_slice(
                &fs::read(&path).with_context(|| format!("read {}", path.display()))?,
            )
            .with_context(|| format!("parse {}", path.display()))
        };
        ImageVaeSpec::parse(&read("vae_diffusers")?)?;
        Self::parse(&read("transformer_diffusers")?)
    }

    pub fn parse(root: &Value) -> Result<Self> {
        exact_keys(
            root,
            &IMAGE_TRANSFORMER_KEYS,
            "MiniMax-H3-Image transformer config",
        )?;
        equal(
            root,
            "_class_name",
            "MiniMaxH3ImageTransformer2DModel".into(),
        )?;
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
            pdd_heads: n("num_pdd_heads")?,
        };
        ensure!(
            spec.head_dim == 128 && 6 * spec.rope_freq_dim <= spec.head_dim,
            "unsupported MiniMax-H3-Image head_dim {} rope_freq_dim {}",
            spec.head_dim,
            spec.rope_freq_dim
        );
        ensure!(
            spec.patch[0] == 1 && spec.patch[1] > 0 && spec.patch[1] == spec.patch[2],
            "unsupported MiniMax-H3-Image patch {:?}",
            spec.patch
        );
        ensure!(
            spec.pdd_heads == IMAGE_SAMPLE_SIGMAS.len() - 1,
            "num_pdd_heads {} is not the {} published evaluations",
            spec.pdd_heads,
            IMAGE_SAMPLE_SIGMAS.len() - 1
        );
        Ok(spec)
    }

    /// Channels of one patchified image row.
    pub fn row_width(&self) -> usize {
        self.in_channels * self.patch.iter().product::<usize>()
    }

    /// Block geometry of an image transformer as [`H3Spec`], with `audio_in_channels == 0`.
    pub fn to_h3_spec(&self) -> H3Spec {
        H3Spec {
            hidden: self.hidden,
            heads: self.heads,
            head_dim: self.head_dim,
            layers: self.layers,
            refiner_layers: self.refiner_layers,
            ffn: self.ffn,
            in_channels: self.in_channels,
            audio_in_channels: 0,
            patch: self.patch,
            text_dim: self.text_dim,
            freq_dim: self.freq_dim,
            time_hidden: self.time_hidden,
            time_dim: self.time_dim,
            rope_freq_dim: self.rope_freq_dim,
            rope_theta: self.rope_theta,
            norm_eps: self.norm_eps,
            qk_norm_eps: self.qk_norm_eps,
            final_norm_eps: self.final_norm_eps,
            hyperflow_gate: None,
            dropped_blocks: None,
            lowrank_ranks: None,
            int8_convrot: None,
        }
    }

    /// `(name, out, in)` of every refiner block, then every transformer block.
    pub fn block_linears(&self) -> Vec<(String, usize, usize)> {
        let width = self.heads * self.head_dim;
        let blocks = (0..self.refiner_layers)
            .map(|i| format!("token_refiner.refiner_blocks.{i}"))
            .chain((0..self.layers).map(|i| format!("transformer_blocks.{i}")));
        blocks
            .flat_map(|block| {
                [
                    ("attn.to_q", width, self.hidden),
                    ("attn.to_k", width, self.hidden),
                    ("attn.to_v", width, self.hidden),
                    ("attn.to_out.0", self.hidden, width),
                    ("ff.net.0.proj", 2 * self.ffn, self.hidden),
                    ("ff.net.2", self.hidden, self.ffn),
                ]
                .map(|(name, out, input)| (format!("{block}.{name}"), out, input))
            })
            .collect()
    }
}

/// MiniMax-H3-Image VAE (`vae_diffusers/config.json`): one-frame encoder and a 2D ViT decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageVaeSpec {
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
    /// Rotated channels of every head, split into two spatial axes of equal even width.
    pub rope_dims: usize,
    pub norm_eps: f32,
    pub groups: usize,
    pub encoder_eps: f32,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl ImageVaeSpec {
    pub fn parse(root: &Value) -> Result<Self> {
        exact_keys(root, &IMAGE_VAE_KEYS, "MiniMax-H3-Image VAE config")?;
        equal(root, "_class_name", "AutoencoderKLMiniMaxH3Image".into())?;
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
        let heads = n("decoder_num_attention_heads")?;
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
            dim: heads * head_dim,
            layers: n("decoder_num_layers")?,
            heads,
            head_dim,
            registers: n("decoder_num_register_tokens")?,
            ffn: n("decoder_ffn_mult")? * heads * head_dim,
            rope_theta: f("decoder_rope_theta")? as f32,
            rope_dims: rope as usize,
            norm_eps: f("decoder_norm_eps")? as f32,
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
                && rope.fract() == 0.0
                && spec.rope_dims.is_multiple_of(4)
                && spec.rope_dims <= head_dim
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
            "unsupported MiniMax-H3-Image VAE geometry: {spec:?}"
        );
        Ok(spec)
    }

    /// Shared encoder and decoder dimensions with one decoded frame per image token.
    pub(crate) fn single_frame(&self) -> VaeSpec {
        VaeSpec {
            in_channels: self.in_channels,
            out_channels: self.out_channels,
            latent_channels: self.latent_channels,
            block_out_channels: self.block_out_channels.clone(),
            layers_per_block: self.layers_per_block,
            spatial_factors: self.spatial_factors.clone(),
            temporal_factors: self.temporal_factors.clone(),
            spatial_ratio: self.spatial_ratio,
            temporal_ratio: 1,
            dim: self.dim,
            layers: self.layers,
            heads: self.heads,
            head_dim: self.head_dim,
            registers: self.registers,
            ffn: self.ffn,
            rope_theta: self.rope_theta,
            rope_dims: self.rope_dims,
            norm_eps: self.norm_eps,
            clip_length: 1,
            token_drop: 0,
            groups: self.groups,
            encoder_eps: self.encoder_eps,
            latents_mean: self.latents_mean.clone(),
            latents_std: self.latents_std.clone(),
        }
    }
}

/// Canvas `(height, width)` for a requested image. Sides scale by `max(1, sqrt(min_area / (width * height)))`, then
/// round half-to-even to `vae_spatial_ratio * patch_w` and land on at least one multiple.
pub fn image_canvas(
    spec: &ImageSpec,
    height: usize,
    width: usize,
    min_area: usize,
) -> Result<(usize, usize)> {
    ensure!(
        height > 0 && width > 0,
        "image size {height}x{width} is not positive"
    );
    ensure!(
        (IMAGE_MIN_AREA_BOUND..=IMAGE_MAX_AREA_BOUND).contains(&min_area),
        "min_generation_area {min_area} is outside [{IMAGE_MIN_AREA_BOUND}, {IMAGE_MAX_AREA_BOUND}]"
    );
    let area = height
        .checked_mul(width)
        .context("image canvas area overflows")?;
    let scale = ((min_area as f64) / (area as f64)).sqrt().max(1.0);
    let multiple = VAE_SPATIAL_RATIO * spec.patch[2];
    let snap = |side: usize| -> usize {
        let units = (side as f64 * scale / multiple as f64).round_ties_even();
        (units * multiple as f64).max(multiple as f64) as usize
    };
    Ok((snap(height), snap(width)))
}

/// `(width, height)` a reference is resized to. A short edge inside `[min_short, max_short]` keeps its size.
/// Otherwise the short edge lands on the nearer bound and both sides round half-to-even onto `multiple`.
/// A side shorter than `multiple` is an error.
pub fn image_reference_size(
    (width, height): (usize, usize),
    (min_short, max_short): (usize, usize),
    multiple: usize,
) -> Result<(usize, usize)> {
    ensure!(
        width > 0 && height > 0 && multiple > 0 && min_short > 0 && max_short >= min_short,
        "reference size {width}x{height} bounds {min_short}..={max_short} multiple {multiple}"
    );
    ensure!(
        width.min(height) >= multiple,
        "reference {width}x{height} is shorter than {multiple} on a side"
    );
    let short = width.min(height);
    if (min_short..=max_short).contains(&short) {
        return Ok((width, height));
    }
    let bound = if short < min_short {
        min_short
    } else {
        max_short
    };
    let scale = bound as f64 / short as f64;
    let snap = |side: usize| {
        let units = (side as f64 * scale / multiple as f64).round_ties_even();
        (units * multiple as f64).max(multiple as f64) as usize
    };
    Ok((snap(width), snap(height)))
}

/// VAE copy of [`image_reference_size`] at the released bounds and the canvas multiple.
pub fn image_vae_reference_size(
    spec: &ImageSpec,
    width: usize,
    height: usize,
) -> Result<(usize, usize)> {
    image_reference_size(
        (width, height),
        (IMAGE_REFERENCE_MIN_SHORT, IMAGE_REFERENCE_MAX_SHORT),
        VAE_SPATIAL_RATIO * spec.patch[2],
    )
}

/// Vision-tower copy of [`image_reference_size`]. The short-edge minimum and maximum are both 1024.
pub fn image_vision_reference_size(
    spec: &ImageSpec,
    width: usize,
    height: usize,
) -> Result<(usize, usize)> {
    image_reference_size(
        (width, height),
        (IMAGE_VISION_SHORT, IMAGE_VISION_SHORT),
        VAE_SPATIAL_RATIO * spec.patch[2],
    )
}

/// Latent `(height, width)` of a canvas whose sides are multiples of the VAE ratio and the patch.
pub fn image_latent_extent(
    spec: &ImageSpec,
    height: usize,
    width: usize,
) -> Result<(usize, usize)> {
    ensure!(
        height > 0
            && width > 0
            && height.is_multiple_of(VAE_SPATIAL_RATIO)
            && width.is_multiple_of(VAE_SPATIAL_RATIO),
        "canvas {height}x{width} is not a multiple of the VAE ratio"
    );
    let (latent_h, latent_w) = (height / VAE_SPATIAL_RATIO, width / VAE_SPATIAL_RATIO);
    ensure!(
        latent_h.is_multiple_of(spec.patch[1]) && latent_w.is_multiple_of(spec.patch[2]),
        "latent {latent_h}x{latent_w} is not a multiple of the patch"
    );
    Ok((latent_h, latent_w))
}

/// Latent `(height, width)` after the top-left crop of a resized reference to whole patches.
pub fn image_reference_latent_extent(
    spec: &ImageSpec,
    height: usize,
    width: usize,
) -> Result<(usize, usize)> {
    let (unit_h, unit_w) = (
        VAE_SPATIAL_RATIO * spec.patch[1],
        VAE_SPATIAL_RATIO * spec.patch[2],
    );
    ensure!(
        height >= unit_h && width >= unit_w,
        "reference {height}x{width} has no whole patch"
    );
    Ok((
        height / unit_h * spec.patch[1],
        width / unit_w * spec.patch[2],
    ))
}

/// Resizes an RGB image to `(width, height)` with Lanczos-3 (`ResizeRounding::F64`), cloning if already sized.
pub fn fitted_rgb(
    image: &crate::serve::image::RgbImage,
    width: usize,
    height: usize,
) -> Result<crate::serve::image::RgbImage> {
    let pixels = if width == image.width && height == image.height {
        image.pixels.clone()
    } else {
        crate::serve::image::resize_lanczos(
            &image.pixels,
            [image.height, image.width, 3],
            [height, width],
            crate::serve::image::ResizeRounding::F64,
        )?
    };
    Ok(crate::serve::image::RgbImage {
        width,
        height,
        pixels,
    })
}

/// Prepared VAE encoder input and posterior/cropped latent extents for one image reference.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageReferenceVaeInput {
    pub rgb_f32: Vec<f32>,
    pub extent: [usize; 2],
    pub posterior: usize,
    pub latent_extent: [usize; 2],
    pub cropped: usize,
}

/// Resizes one reference image to its VAE reference size, converts to F32 HWC in `[0, 255]`,
/// and computes its uncropped posterior-epsilon and cropped latent element counts.
pub fn image_reference_vae_input(
    spec: &ImageSpec,
    image: &crate::serve::image::RgbImage,
) -> Result<ImageReferenceVaeInput> {
    let (width, height) = image_vae_reference_size(spec, image.width, image.height)?;
    let fitted = fitted_rgb(image, width, height)?;
    let rgb_f32: Vec<f32> = fitted
        .pixels
        .iter()
        .map(|&pixel| f32::from(pixel))
        .collect();
    let posterior = (height / VAE_SPATIAL_RATIO)
        .checked_mul(width / VAE_SPATIAL_RATIO)
        .and_then(|plane| plane.checked_mul(spec.in_channels))
        .context("reference posterior extent overflows")?;
    let (lat_h, lat_w) = image_reference_latent_extent(spec, height, width)?;
    let cropped = spec
        .in_channels
        .checked_mul(lat_h)
        .and_then(|n| n.checked_mul(lat_w))
        .context("reference latent extent overflows")?;
    Ok(ImageReferenceVaeInput {
        rgb_f32,
        extent: [height, width],
        posterior,
        latent_extent: [lat_h, lat_w],
        cropped,
    })
}

/// Mixes one cropped reference VAE latent `[C, H, W]` with `mix_noise` at [`KEYFRAME_NOISE_AUG`]
/// and patchifies it into DiT input rows.
pub fn mix_and_patchify_reference_latent(
    spec: &ImageSpec,
    latent: &[f32],
    mix_noise: &[f32],
    [lat_h, lat_w]: [usize; 2],
) -> Result<Vec<f32>> {
    let expected = spec
        .in_channels
        .checked_mul(lat_h)
        .and_then(|n| n.checked_mul(lat_w))
        .context("reference latent extent overflows")?;
    ensure!(
        latent.len() == expected && mix_noise.len() == expected,
        "reference latent mix extent mismatch: latent={}, noise={}, expected={expected}",
        latent.len(),
        mix_noise.len()
    );
    let mix_scale = KEYFRAME_NOISE_AUG as f32;
    let mixed: Vec<f32> = latent
        .iter()
        .zip(mix_noise)
        .map(|(&value, &draw)| mix_scale * value + (1.0 - mix_scale) * draw)
        .collect();
    ensure!(
        mixed.iter().all(|value| value.is_finite()),
        "non-finite reference row"
    );
    Ok(patchify_latents(
        &mixed,
        (spec.in_channels, 1, lat_h, lat_w),
        spec.patch,
    ))
}

/// Tokenized text/edit prompt, row modality tags, validated mRoPE positions, and packed vision inputs.
#[derive(Clone, Debug)]
pub struct ImagePresentation {
    pub token_ids: Vec<u32>,
    pub text_tags: Vec<u8>,
    pub modality_ids: Vec<u8>,
    pub pos_plan: crate::vision_input::PositionPlan,
    pub grids: Vec<crate::vision_input::ImageGrid>,
    pub pixel_values: Vec<f32>,
}

/// Builds the Qwen3-VL conditioner presentation for an H3-Image text-to-image or reference-edit request.
pub fn image_presentation(
    model: &Path,
    spec: &ImageSpec,
    prompt: &str,
    references: &[ImageReference],
    tokenizer: (&Path, &crate::serve::detok::Shared),
) -> Result<ImagePresentation> {
    let encoder = model.join("text_encoder");
    ensure!(
        tokenizer.0 == encoder,
        "tokenizer loaded from {} but the request's text encoder is {}",
        tokenizer.0.display(),
        encoder.display()
    );
    let tokenizer = tokenizer.1;
    let text_spec = crate::model_spec::ModelSpec::read(&encoder)?;
    let vision = text_spec
        .vision
        .as_ref()
        .context("text encoder without vision")?;
    let prompt_ids = tokenizer.encode_chat(prompt)?;
    let modality_of = |ids: &[u32]| -> Vec<u8> {
        ids.iter()
            .map(|&id| u8::from(id == vision.image_token))
            .collect()
    };
    if references.is_empty() {
        let (token_ids, text_tags) = image_text_rows(&prompt_ids)?;
        let modality_ids = modality_of(&token_ids);
        let pos_plan = crate::vision_input::PositionPlan::text(token_ids.len(), token_ids.len())?;
        return Ok(ImagePresentation {
            token_ids,
            text_tags,
            modality_ids,
            pos_plan,
            grids: Vec::new(),
            pixel_values: Vec::new(),
        });
    }
    let processor = crate::serve::image::Processor::load(&encoder, Some(tokenizer))?
        .context("text encoder has no image processor")?;
    let start = tokenizer.token_id("<|vision_start|>")?;
    let pad = tokenizer.token_id("<|image_pad|>")?;
    let end = tokenizer.token_id("<|vision_end|>")?;
    ensure!(
        start == vision.start_token && pad == vision.image_token && end == vision.end_token,
        "vision special tokens"
    );
    let mut labels = Vec::with_capacity(references.len());
    let mut blocks = Vec::with_capacity(references.len());
    let mut grids = Vec::with_capacity(references.len());
    let mut pixel_values = Vec::new();
    for (index, reference) in references.iter().enumerate() {
        labels.push(tokenizer.encode_chat(&image_picture_label(index))?);
        let (width, height) =
            image_vision_reference_size(spec, reference.image.width, reference.image.height)?;
        let packed = processor.prepare_rgb(&fitted_rgb(&reference.image, width, height)?)?;
        ensure!(
            packed.grids.len() == 1,
            "vision processor returned no single grid"
        );
        let grid = packed.grids[0];
        let tokens = grid.feature_rows(vision.merge)?;
        let mut block = Vec::with_capacity(tokens + 2);
        block.push(start);
        block.extend(std::iter::repeat_n(pad, tokens));
        block.push(end);
        blocks.push(block);
        grids.push(grid);
        pixel_values.extend(packed.pixel_values);
    }
    let label_rows: Vec<&[u32]> = labels.iter().map(Vec::as_slice).collect();
    let block_rows: Vec<&[u32]> = blocks.iter().map(Vec::as_slice).collect();
    let (token_ids, text_tags) = image_edit_rows(&label_rows, &block_rows, &prompt_ids)?;
    let modality_ids = modality_of(&token_ids);
    let mm = crate::vision_input::MultimodalInput {
        input_ids: &token_ids,
        modality_ids: &modality_ids,
        pixel_values: &pixel_values,
        grids: &grids,
        audio: &[],
    };
    let pos_plan = mm.validate(&text_spec, token_ids.len())?;
    Ok(ImagePresentation {
        token_ids,
        text_tags,
        modality_ids,
        pos_plan,
        grids,
        pixel_values,
    })
}

/// Reference label `Picture {n}: `, `n` starting at 1. The label has no angle brackets.
pub fn image_picture_label(index: usize) -> String {
    format!("Picture {}: ", index + 1)
}

/// Text-to-image rows: `ids` truncated to [`IMAGE_MAX_SEQUENCE_LENGTH`], every tag [`TEXT_TAG`].
pub fn image_text_rows(ids: &[u32]) -> Result<(Vec<u32>, Vec<u8>)> {
    ensure!(!ids.is_empty(), "image prompt is empty");
    let ids: Vec<u32> = ids
        .iter()
        .take(IMAGE_MAX_SEQUENCE_LENGTH)
        .copied()
        .collect();
    let tags = vec![TEXT_TAG; ids.len()];
    Ok((ids, tags))
}

/// Edit rows. Each label and the prompt are truncated to [`IMAGE_MAX_SEQUENCE_LENGTH`]. A vision block is
/// tagged [`IMAGE_TAG`] and is not truncated. Labels and the prompt are [`TEXT_TAG`].
pub fn image_edit_rows(
    labels: &[&[u32]],
    vision: &[&[u32]],
    prompt: &[u32],
) -> Result<(Vec<u32>, Vec<u8>)> {
    ensure!(!prompt.is_empty(), "image prompt is empty");
    ensure!(
        !labels.is_empty() && labels.len() == vision.len(),
        "edit presentation references"
    );
    let mut ids = Vec::new();
    let mut tags = Vec::new();
    for (label, block) in labels.iter().zip(vision) {
        let label: Vec<u32> = label
            .iter()
            .take(IMAGE_MAX_SEQUENCE_LENGTH)
            .copied()
            .collect();
        ensure!(
            !label.is_empty() && !block.is_empty(),
            "empty picture label or vision block"
        );
        tags.extend(std::iter::repeat_n(TEXT_TAG, label.len()));
        ids.extend(label);
        tags.extend(std::iter::repeat_n(IMAGE_TAG, block.len()));
        ids.extend_from_slice(block);
    }
    let prompt: Vec<u32> = prompt
        .iter()
        .take(IMAGE_MAX_SEQUENCE_LENGTH)
        .copied()
        .collect();
    tags.extend(std::iter::repeat_n(TEXT_TAG, prompt.len()));
    ids.extend(prompt);
    Ok((ids, tags))
}

/// RGB8 of a denormalised canvas in `[0, 1]`: `(x * 255)` clamped into `0..=255` and truncated toward zero,
/// then Lanczos-3 to `(height, width)` when that differs from the canvas. The resize runs on the truncated bytes.
pub fn image_rgb8(canvas: &[f32], from: [usize; 2], to: [usize; 2]) -> Result<Vec<u8>> {
    let [height, width] = from;
    let [out_h, out_w] = to;
    let count = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(3))
        .context("image rgb extent overflows")?;
    ensure!(
        height > 0 && width > 0 && out_h > 0 && out_w > 0 && canvas.len() == count,
        "image rgb extent"
    );
    ensure!(
        canvas.iter().all(|v| v.is_finite()),
        "non-finite canvas pixel"
    );
    let bytes: Vec<u8> = canvas
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).trunc() as u8)
        .collect();
    crate::serve::image::resize_lanczos(
        &bytes,
        [height, width, 3],
        [out_h, out_w],
        crate::serve::image::ResizeRounding::F64,
    )
}

/// Rows `[(f / pt) * (h / ph) * (w / pw), channels * pt * ph * pw]` of `x` `[channels, frames, h, w]`: frame-major
/// then row-major, columns (channel, patch t, patch h, patch w).
pub fn patchify_latents(
    x: &[f32],
    shape: (usize, usize, usize, usize),
    patch: [usize; 3],
) -> Vec<f32> {
    let mut rows = Vec::with_capacity(x.len());
    patchify_latents_into(x, shape, patch, &mut rows);
    rows
}

/// Appends frame-major latent patches to `rows`.
pub(crate) fn patchify_latents_into(
    x: &[f32],
    (channels, frames, h, w): (usize, usize, usize, usize),
    patch: [usize; 3],
    rows: &mut Vec<f32>,
) {
    let [pt, ph, pw] = patch;
    rows.reserve(x.len());
    for f in 0..frames / pt {
        for i in 0..h / ph {
            for j in 0..w / pw {
                for c in 0..channels {
                    for a in 0..pt {
                        for y in 0..ph {
                            for z in 0..pw {
                                rows.push(
                                    x[((c * frames + f * pt + a) * h + i * ph + y) * w
                                        + j * pw
                                        + z],
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Inverse of [`patchify_latents`].
pub fn unpatchify_latents(
    rows: &[f32],
    (channels, frames, h, w): (usize, usize, usize, usize),
    patch: [usize; 3],
) -> Vec<f32> {
    let [pt, ph, pw] = patch;
    let mut x = vec![0f32; rows.len()];
    let mut next = rows.iter();
    for f in 0..frames / pt {
        for i in 0..h / ph {
            for j in 0..w / pw {
                for c in 0..channels {
                    for a in 0..pt {
                        for y in 0..ph {
                            for z in 0..pw {
                                x[((c * frames + f * pt + a) * h + i * ph + y) * w + j * pw + z] =
                                    *next.next().expect("rows cover the patch grid");
                            }
                        }
                    }
                }
            }
        }
    }
    x
}

/// Device ordinal and the cuBLAS calibration directory.
#[derive(Clone, Debug)]
pub struct ImageRunOptions {
    pub device: usize,
    pub runtime_dir: PathBuf,
    pub low_precision_attention: bool,
}

/// One edit reference: upright RGB8. The pipeline encodes it.
pub struct ImageReference {
    pub image: crate::serve::image::RgbImage,
}

/// One image request. `width` and `height` are the returned size. An expander replaces `prompt` and does not
/// change the size.
pub struct ImageRequest {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
    pub min_generation_area: usize,
    pub expander: Option<PathBuf>,
    pub references: Vec<ImageReference>,
}

impl ImageRequest {
    pub fn new(prompt: impl Into<String>, width: usize, height: usize, seed: u64) -> Self {
        Self {
            prompt: prompt.into(),
            width,
            height,
            seed,
            min_generation_area: IMAGE_MIN_GENERATION_AREA,
            expander: None,
            references: Vec::new(),
        }
    }
}

/// Normalised generated latent, NCHW `[1, channels, height, width]`, at `canvas_height` x `canvas_width` pixels.
/// `rgb` is HWC RGB8 at the requested size.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageLatents {
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    pub values: Vec<f32>,
    pub canvas_height: usize,
    pub canvas_width: usize,
    pub rgb: Vec<u8>,
}

/// Packed image sequence `[text | reference images | generated image]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageLayout {
    /// `[rows, 3]` `(t, h, w)` rotary coordinates, float64.
    pub position_ids: Vec<[f64; 3]>,
    pub token_tags: Vec<u8>,
    /// Image rows, reference rows first.
    pub image_indices: Vec<u32>,
    pub text_indices: Vec<u32>,
    /// Leading image rows that are references.
    pub reference_rows: usize,
}

impl ImageLayout {
    pub fn rows(&self) -> usize {
        self.token_tags.len()
    }

    /// AdaLN table row of every sequence row: `timestep_index * MODALITIES + tag`.
    pub fn adaln_indices(&self, step: &RowTimesteps) -> Vec<u32> {
        step.indices
            .iter()
            .zip(&self.token_tags)
            .map(|(&index, &tag)| index * MODALITIES + u32::from(tag))
            .collect()
    }
}

/// `(t, h, w)` layout. Each image takes one integer rotary time slot, references first, starting at the text length.
/// Spatial axes are the float64 linspace grid scaled by 32.
pub fn image_layout(
    spec: &ImageSpec,
    text_tags: &[u8],
    references: &[(usize, usize)],
    latent_height: usize,
    latent_width: usize,
) -> Result<ImageLayout> {
    ensure!(
        text_tags
            .iter()
            .all(|&tag| tag == TEXT_TAG || tag == IMAGE_TAG),
        "text rows carry a tag other than text or image"
    );
    let (patch_h, patch_w) = (spec.patch[1], spec.patch[2]);
    let frame = |height: usize, width: usize| -> Result<Vec<[f64; 2]>> {
        ensure!(
            height > 0 && width > 0,
            "latent {height}x{width} is not positive"
        );
        ensure!(
            height.is_multiple_of(patch_h) && width.is_multiple_of(patch_w),
            "latent {height}x{width} is not divisible by the patch"
        );
        let pixels = height.checked_mul(width).context("latent area overflows")?;
        let sqrt_area = (pixels as f64).sqrt();
        let height_grid = spatial_grid(height, patch_h, sqrt_area);
        let width_grid = spatial_grid(width, patch_w, sqrt_area);
        Ok(height_grid
            .iter()
            .flat_map(|&h| width_grid.iter().map(move |&w| [h, w]))
            .collect())
    };
    let reference_grids = references
        .iter()
        .map(|&(height, width)| frame(height, width))
        .collect::<Result<Vec<_>>>()?;
    let target = frame(latent_height, latent_width)?;
    let text = text_tags.len();
    let reference_rows = reference_grids.iter().map(Vec::len).sum::<usize>();
    let rows = text + reference_rows + target.len();
    u32::try_from(rows).context("packed image sequence exceeds u32 rows")?;

    let mut position_ids = vec![[0.0f64; 3]; rows];
    for (row, position) in position_ids.iter_mut().take(text).enumerate() {
        position[0] = row as f64;
    }
    let mut cursor = text;
    let mut rotary_time = text as f64;
    for grid in &reference_grids {
        for (position, &[h, w]) in position_ids[cursor..cursor + grid.len()]
            .iter_mut()
            .zip(grid)
        {
            *position = [rotary_time, h, w];
        }
        cursor += grid.len();
        rotary_time += 1.0;
    }
    for (position, &[h, w]) in position_ids[cursor..].iter_mut().zip(&target) {
        *position = [rotary_time, h, w];
    }
    let mut token_tags = text_tags.to_vec();
    token_tags.extend(std::iter::repeat_n(IMAGE_TAG, rows - text));
    let range = |a: usize, b: usize| (a as u32..b as u32).collect::<Vec<_>>();
    Ok(ImageLayout {
        position_ids,
        token_tags,
        image_indices: range(text, rows),
        text_indices: range(0, text),
        reference_rows,
    })
}

/// Published image grid after the float32 round trip `sigma = 1 - f32(1 - sigma)`, terminal 0, and the timesteps
/// `1 - sigma` of the six evaluations.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageSchedule {
    pub sigmas: [f32; IMAGE_SAMPLE_SIGMAS.len()],
    pub timesteps: [f32; IMAGE_SAMPLE_SIGMAS.len() - 1],
}

impl ImageSchedule {
    pub fn published() -> Result<Self> {
        let mut sigmas = [0f32; IMAGE_SAMPLE_SIGMAS.len()];
        let mut timesteps = [0f32; IMAGE_SAMPLE_SIGMAS.len() - 1];
        for i in 0..timesteps.len() {
            let sigma = IMAGE_SAMPLE_SIGMAS[i];
            ensure!(sigma.is_finite(), "image sample sigma is not finite");
            let cast = (1.0 - sigma) as f32;
            sigmas[i] = 1.0 - cast;
            timesteps[i] = 1.0 - sigmas[i];
        }
        ensure!(
            sigmas.windows(2).all(|pair| pair[0] > pair[1])
                && sigmas[IMAGE_SAMPLE_SIGMAS.len() - 1] == 0.0,
            "image sigma grid is not strictly decreasing to 0"
        );
        Ok(Self { sigmas, timesteps })
    }
}

/// One evaluation's row timesteps. Reference image rows are pinned at f32 `0.999`; text and generated rows take
/// `timestep`. Distinct values are sorted ascending.
pub fn image_row_timesteps(layout: &ImageLayout, timestep: f32) -> Result<RowTimesteps> {
    ensure!(timestep.is_finite(), "image timestep is not finite");
    let mut values = vec![timestep; layout.rows()];
    let pin = KEYFRAME_NOISE_AUG as f32;
    for &row in layout.image_indices.iter().take(layout.reference_rows) {
        values[row as usize] = pin;
    }
    let mut timesteps = values.clone();
    timesteps.sort_by(f32::total_cmp);
    timesteps.dedup();
    let indices = values
        .iter()
        .map(|t| timesteps.partition_point(|v| v < t) as u32)
        .collect();
    Ok(RowTimesteps {
        timesteps,
        endpoints: Vec::new(),
        indices,
    })
}

/// One [`RowTimesteps`] per published evaluation.
pub fn image_row_plan(layout: &ImageLayout, schedule: &ImageSchedule) -> Result<Vec<RowTimesteps>> {
    schedule
        .timesteps
        .iter()
        .map(|&timestep| image_row_timesteps(layout, timestep))
        .collect()
}

#[cfg(test)]
#[test]
#[ignore = "CPU; FF_MODEL companion root, FF_HYPERFLOW_MODEL component, FF_H3_S0 reference fixtures"]
fn hyperflow_preparation_matches_the_published_capture() -> Result<()> {
    use crate::serve::image::RgbImage;
    use safetensors::{Dtype, SafeTensors};
    use sha2::Digest;
    let path = |name| {
        std::env::var_os(name)
            .map(std::path::PathBuf::from)
            .with_context(|| format!("{name} missing"))
    };
    let (model, component, root) = (
        path("FF_MODEL")?,
        path("FF_HYPERFLOW_MODEL")?,
        path("FF_H3_S0")?,
    );
    let arm = root.join("arm-a");
    let integrity: Value = serde_json::from_slice(&fs::read(arm.join("fixture-integrity.json"))?)?;
    let load = |file: &Path| -> Result<(Dtype, Vec<usize>, Vec<u8>)> {
        let relative = file
            .strip_prefix(&arm)?
            .to_str()
            .context("fixture path UTF8")?;
        let bytes = fs::read(file).with_context(|| format!("read {}", file.display()))?;
        let digest = format!("{:x}", sha2::Sha256::digest(&bytes));
        ensure!(
            integrity[relative]["fixture_sha256"].as_str() == Some(digest.as_str()),
            "RUNNER_FAIL fixture integrity {relative}"
        );
        let values = SafeTensors::deserialize(&bytes)?;
        ensure!(
            values.names() == ["value"],
            "RUNNER_FAIL fixture field count {relative}"
        );
        let value = values.tensor("value")?;
        Ok((value.dtype(), value.shape().to_vec(), value.data().to_vec()))
    };
    let difference = |a: &[u8], b: &[u8]| {
        a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(a, b)| a != b).count()
    };
    let spec = H3Spec::parse(&serde_json::from_slice(&fs::read(
        component.join("config.json"),
    )?)?)?;
    ensure!(
        spec.is_hyperflow()?,
        "RUNNER_FAIL HyperFlow component required"
    );
    let text_spec = crate::model_spec::ModelSpec::read(&model.join("text_encoder"))?;
    let vision = text_spec
        .vision
        .as_ref()
        .context("RUNNER_FAIL conditioner vision config")?;
    let pixel_width = vision.patch_elements(text_spec.architecture)?;
    let image = |height, width, offset| RgbImage {
        height,
        width,
        pixels: (0..height * width * 3)
            .map(|i| ((i * 73 + offset) % 251) as u8)
            .collect(),
    };
    let (first, last) = (image(273, 481, 17), image(389, 267, 83));
    let encoder = model.join("text_encoder");
    let tokenizer = crate::serve::detok::Shared::load(&encoder)?;
    let mut defects = 0;
    let mut fields = 0;
    for (case, anchors) in [
        ("text", vec![]),
        ("first", vec![(KeyframeAnchor::First, &first)]),
        ("last", vec![(KeyframeAnchor::Last, &first)]),
        (
            "both",
            vec![
                (KeyframeAnchor::First, &first),
                (KeyframeAnchor::Last, &last),
            ],
        ),
    ] {
        let request = prepare_video(
            &model,
            &spec,
            "A small animal walks beside a wooden bridge in warm daylight.",
            &anchors,
            ((124, 42), (6, (12.0, 3.0))),
            (&encoder, &tokenizer),
        )?;
        let geometry = Geometry::resolve(&spec, request.height, request.width, request.frames)?;
        let layout = PackedLayout::build(
            &spec,
            &geometry,
            &request.text_tags,
            &request
                .keyframes
                .iter()
                .map(|&(anchor, _)| anchor)
                .collect::<Vec<_>>(),
        )?;
        ensure!(
            (
                geometry.height,
                geometry.width,
                geometry.frames,
                geometry.latent_frames,
                geometry.latent_height,
                geometry.latent_width,
                geometry.audio_latents
            ) == (768, 1344, 124, 37, 48, 84, 207),
            "RUNNER_FAIL published production geometry differs"
        );
        let prepared = arm.join("prep").join(case);
        let source = arm.join("a").join(case);
        let mut compare = |name: &str,
                           file: &Path,
                           dtype: Dtype,
                           shape: Vec<usize>,
                           bytes: Vec<u8>|
         -> Result<()> {
            let (wanted_dtype, wanted_shape, wanted) = load(file)?;
            ensure!(
                wanted_dtype == dtype,
                "RUNNER_FAIL reference dtype {case}/{name}"
            );
            let different = difference(&bytes, &wanted);
            let bad = different != 0 || shape != wanted_shape;
            println!(
                "HYPERFLOW_PREPARATION case={case} field={name} shape={shape:?} reference_shape={wanted_shape:?} byte_differences={different} status={}",
                if bad { "DEFECT" } else { "PASS" }
            );
            defects += usize::from(bad);
            fields += 1;
            Ok(())
        };
        let integers = |values: &[i64]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        compare(
            "token_ids",
            &source.join("input_ids.safetensors"),
            Dtype::I64,
            vec![1, request.token_ids.len()],
            integers(
                &request
                    .token_ids
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect::<Vec<_>>(),
            ),
        )?;
        compare(
            "text_tags",
            &source.join("tags.safetensors"),
            Dtype::I64,
            vec![request.text_tags.len()],
            integers(
                &request
                    .text_tags
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect::<Vec<_>>(),
            ),
        )?;
        compare(
            "modality",
            &source.join("mm_token_type_ids.safetensors"),
            Dtype::I64,
            vec![1, request.token_ids.len()],
            integers(
                &request
                    .token_ids
                    .iter()
                    .map(|&v| i64::from(v == vision.image_token))
                    .collect::<Vec<_>>(),
            ),
        )?;
        for (index, (_, bytes)) in request.keyframes.iter().enumerate() {
            compare(
                &format!("keyframe{index}"),
                &prepared.join(format!("keyframe-{index}.safetensors")),
                Dtype::U8,
                vec![3, request.height, request.width],
                bytes.clone(),
            )?;
        }
        if !request.keyframes.is_empty() {
            compare(
                "grids",
                &source.join("image_grid_thw.safetensors"),
                Dtype::I64,
                vec![request.grids.len(), 3],
                integers(
                    &request
                        .grids
                        .iter()
                        .flat_map(|g| [i64::from(g.t), i64::from(g.h), i64::from(g.w)])
                        .collect::<Vec<_>>(),
                ),
            )?;
            let rows = request
                .grids
                .iter()
                .map(|g| (g.t * g.h * g.w) as usize)
                .sum::<usize>();
            compare(
                "model_pixels_bf16",
                &source.join("pixel_values.safetensors"),
                Dtype::F32,
                vec![rows, pixel_width],
                request
                    .pixel_values
                    .iter()
                    .flat_map(|&v| half::bf16::from_f32(v).to_f32().to_le_bytes())
                    .collect(),
            )?;
        } else {
            ensure!(
                request.grids.is_empty() && request.pixel_values.is_empty(),
                "RUNNER_FAIL text-only vision rows"
            );
        }
        compare(
            "positions",
            &source.join("position_ids.safetensors"),
            Dtype::F64,
            vec![layout.rows(), 3],
            layout
                .position_ids
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        )?;
        compare(
            "token_tags",
            &source.join("token_tags.safetensors"),
            Dtype::I64,
            vec![layout.rows()],
            integers(
                &layout
                    .token_tags
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect::<Vec<_>>(),
            ),
        )?;
        for (name, indices) in [
            ("video_indices", &layout.video_indices),
            ("audio_indices", &layout.audio_indices),
            ("text_indices", &layout.text_indices),
        ] {
            compare(
                name,
                &source.join(format!("{name}.safetensors")),
                Dtype::I64,
                vec![indices.len()],
                integers(&indices.iter().map(|&v| i64::from(v)).collect::<Vec<_>>()),
            )?;
        }
        let wanted_anchors: Vec<String> =
            serde_json::from_slice(&fs::read(prepared.join("anchors.json"))?)?;
        let actual_anchors = request
            .keyframes
            .iter()
            .map(|(anchor, _)| match anchor {
                KeyframeAnchor::First => "first",
                KeyframeAnchor::Last => "last",
            })
            .collect::<Vec<_>>();
        defects += usize::from(wanted_anchors != actual_anchors);
        let (_, _, expected_audio) = load(&source.join("audio_indices.safetensors"))?;
        let mut wrong_row = expected_audio.clone();
        wrong_row.rotate_left(8);
        ensure!(
            difference(&wrong_row, &expected_audio) != 0,
            "RUNNER_FAIL audio-index control not detected"
        );
        println!("HYPERFLOW_PREPARATION_CONTROL case={case} wrong_audio_row=FAIL_AS_REQUIRED");
    }
    println!(
        "{} HYPERFLOW_PREPARATION cases=4 fields={fields} controls=4 defects={defects} GPU_calls=0",
        if defects == 0 { "PASS" } else { "FAIL" }
    );
    ensure!(
        defects == 0,
        "HyperFlow preparation has {defects} finite exact-contract defects"
    );
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "CPU; FF_H3_S0 published PIL keyframe fixtures"]
fn video_keyframe_canvas_matches_the_published_pil_bytes() -> Result<()> {
    use crate::serve::image::{ResizeRounding, RgbImage, resize_lanczos};
    use safetensors::{Dtype, SafeTensors};
    use sha2::Digest;
    let root = std::path::PathBuf::from(std::env::var_os("FF_H3_S0").context("FF_H3_S0 missing")?)
        .join("arm-a");
    let integrity: Value = serde_json::from_slice(&fs::read(root.join("fixture-integrity.json"))?)?;
    let mut first_reference = Vec::new();
    for (index, (height, width, offset)) in [(273, 481, 17), (389, 267, 83)].into_iter().enumerate()
    {
        let image = RgbImage {
            height,
            width,
            pixels: (0..height * width * 3)
                .map(|i| ((i * 73 + offset) % 251) as u8)
                .collect(),
        };
        let file = format!("prep/both/keyframe-{index}.safetensors");
        let bytes = fs::read(root.join(&file))?;
        let digest = format!("{:x}", sha2::Sha256::digest(&bytes));
        ensure!(
            integrity[&file]["fixture_sha256"].as_str() == Some(digest.as_str()),
            "RUNNER_FAIL keyframe fixture integrity"
        );
        let tensors = SafeTensors::deserialize(&bytes)?;
        let expected = tensors.tensor("value")?;
        ensure!(
            expected.dtype() == Dtype::U8 && expected.shape() == [3, 768, 1344],
            "RUNNER_FAIL keyframe fixture layout"
        );
        let canvas = video_keyframe_canvas(&image, [768, 1344], index > 0)?;
        let actual: Vec<u8> = (0..3)
            .flat_map(|c| canvas.pixels.iter().skip(c).step_by(3).copied())
            .collect();
        let different = actual
            .iter()
            .zip(expected.data())
            .filter(|(a, b)| a != b)
            .count();
        println!("KEYFRAME_PIL_EXACT case={index} shape=[3,768,1344] byte_differences={different}");
        ensure!(
            actual.as_slice() == expected.data(),
            "shared MiniMax-H3 keyframe differs from published PIL bytes"
        );
        if index == 0 {
            first_reference.extend_from_slice(expected.data());
        }
    }
    let image: Vec<u8> = (0..273 * 481 * 3)
        .map(|i| ((i * 73 + 17) % 251) as u8)
        .collect();
    let old = resize_lanczos(&image, [273, 481, 3], [768, 1344], ResizeRounding::F64)?;
    let old: Vec<u8> = (0..3)
        .flat_map(|c| old.iter().skip(c).step_by(3).copied())
        .collect();
    let different = old
        .iter()
        .zip(&first_reference)
        .filter(|(a, b)| a != b)
        .count();
    ensure!(
        different > 0,
        "RUNNER_FAIL old keyframe coefficient control not detected"
    );
    println!(
        "PASS KEYFRAME_PIL_EXACT cases=2 byte_differences=0 old_F64_control=FAIL_AS_REQUIRED control_differences={different} GPU_calls=0"
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn video_keyframes_preserve_cover_crop_and_anchor_bounds() -> Result<()> {
    use crate::serve::image::RgbImage;
    for (height, width) in [(3, 5), (5, 3)] {
        let image = RgbImage {
            width,
            height,
            pixels: (0..height * width * 3)
                .map(|i| ((i * 17 + 3) % 251) as u8)
                .collect(),
        };
        let got = video_keyframe_canvas(&image, [3, 3], true)?;
        let mut expected = Vec::new();
        for y in (height - 3) / 2..(height - 3) / 2 + 3 {
            let first = (y * width + (width - 3) / 2) * 3;
            expected.extend_from_slice(&image.pixels[first..first + 9]);
        }
        assert_eq!(got.pixels, expected);
        assert_ne!(
            got.pixels,
            video_keyframe_canvas(&image, [3, 3], false)?.pixels
        );
    }
    assert!(
        video_keyframe_canvas(
            &RgbImage {
                width: usize::MAX,
                height: 2,
                pixels: vec![],
            },
            [3, 3],
            true,
        )
        .is_err()
    );
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    {
        let spec = H3Spec::parse(&serde_json::from_str(include_str!(
            "../tests/data/minimax-h3-transformer-config.json"
        ))?)?;
        for anchors in [
            vec![],
            vec![KeyframeAnchor::First],
            vec![KeyframeAnchor::Last],
            vec![KeyframeAnchor::First, KeyframeAnchor::Last],
        ] {
            let mut request = H3Request {
                token_ids: vec![7, 11],
                text_tags: vec![TEXT_TAG; 2],
                grids: vec![crate::vision_input::ImageGrid { t: 1, h: 2, w: 4 }; anchors.len()],
                pixel_values: vec![],
                keyframes: anchors.iter().map(|&a| (a, vec![0; 3 * 32 * 64])).collect(),
                height: 32,
                width: 64,
                frames: 124,
                seed: 42,
                evaluations: 6,
                shifts: (12.0, 3.0),
            };
            let (_, layout) = request.layout(&spec)?;
            assert_eq!(layout.condition_video_rows, 2 * anchors.len());
            if let Some(anchor) = anchors.first() {
                let time = layout.position_ids[layout.video_indices[0] as usize][0];
                assert_eq!(time == 2.0, *anchor == KeyframeAnchor::First);
                request.keyframes[0].1.pop();
                assert!(request.layout(&spec).is_err());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn hyperflow_component_selection_rejects_bf16_only_on_cuda() -> Result<()> {
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let root = Path::new("hyperflow-root");
    let bf16 = (root.join("fl2va_bf16"), spec.clone());
    let int8 = (root.join("fl2va_int8_convrot"), spec);
    let err = select_hyperflow_component(root, Some(&bf16), None, true, |_, _| {
        bail!("cuda must not probe fl2va_bf16")
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("fl2va_int8_convrot"), "{err}");
    assert_eq!(
        select_hyperflow_component(root, Some(&bf16), None, false, |_, _| Ok(false))?,
        bf16.0.as_path()
    );
    assert_eq!(
        select_hyperflow_component(root, Some(&bf16), Some(&int8), true, |_, _| {
            bail!("cuda must not probe fl2va_bf16")
        })?,
        int8.0.as_path()
    );
    assert_eq!(
        select_hyperflow_component(root, Some(&bf16), Some(&int8), false, |_, _| Ok(true))?,
        bf16.0.as_path()
    );
    assert_eq!(
        select_hyperflow_component(root, Some(&bf16), Some(&int8), false, |_, _| Ok(false))?,
        int8.0.as_path()
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn convrot_scratch_bytes_matches_i8_at_tensor_core_rows_and_f32_below() -> Result<()> {
    let k = 14_336usize;
    assert_eq!(convrot_scratch_bytes(37_717, 0)?, 0);
    // Below TENSOR_CORE_ROWS (17), upcast f32 buffer is rows * k * 4.
    assert_eq!(convrot_scratch_bytes(7, k)?, (7 * k * 4) as u64);
    assert_eq!(convrot_scratch_bytes(16, k)?, (16 * k * 4) as u64);
    // At 17 rows, still covers any sub-17 f32 tail (16 * k * 4 = 917_504 B > 17 * k).
    assert_eq!(convrot_scratch_bytes(17, k)?, (16 * k * 4) as u64);
    // At production 37_717 rows, i8 codes dominate: 540_710_912 B (reclaiming 1_622_132_736 B vs f32).
    assert_eq!(convrot_scratch_bytes(37_717, k)?, 540_710_912);
    assert_eq!(
        (37_717 * k * 4) as u64 - convrot_scratch_bytes(37_717, k)?,
        1_622_132_736
    );
    // Odd byte count rounds up to 4-byte f32 alignment.
    assert_eq!(convrot_scratch_bytes(65, 1)?, 68);
    Ok(())
}

#[cfg(test)]
#[test]
fn consolidated_image_host_helpers_match_geometry_and_adaln_compaction() -> Result<()> {
    let spec = ImageSpec {
        heads: 56,
        head_dim: 128,
        hidden: 5376,
        layers: 50,
        refiner_layers: 2,
        ffn: 14336,
        in_channels: 24,
        patch: [1, 2, 2],
        text_dim: 5120,
        freq_dim: 256,
        time_hidden: 5376,
        time_dim: 2688,
        rope_freq_dim: 16,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
        final_norm_eps: 1e-5,
        pdd_heads: 6,
    };
    let h3 = spec.to_h3_spec();
    assert_eq!(h3.hidden, spec.hidden);
    assert_eq!(h3.layers, spec.layers);
    assert_eq!(h3.audio_in_channels, 0);
    assert!(h3.hyperflow_gate.is_none());
    assert!(h3.int8_convrot.is_none());

    let tags = adaln_tags(&[(1, TEXT_TAG), (0, VIDEO_TAG), (0, TEXT_TAG)]);
    assert_eq!(tags, vec![VIDEO_TAG, TEXT_TAG]);
    assert_eq!(adaln_block(&tags, VIDEO_TAG)?, 0);
    assert_eq!(adaln_block(&tags, TEXT_TAG)?, 1);
    assert!(adaln_block(&tags, AUDIO_TAG).is_err());
    assert_eq!(adaln_pair_offset(&tags, 32256, 1, TEXT_TAG)?, 3 * 32256);

    let img = crate::serve::image::RgbImage {
        width: 64,
        height: 48,
        pixels: vec![127u8; 64 * 48 * 3],
    };
    let same = fitted_rgb(&img, 64, 48)?;
    assert_eq!(same.pixels, img.pixels);
    let prepared = image_reference_vae_input(&spec, &img)?;
    assert_eq!(prepared.extent[0] % VAE_SPATIAL_RATIO, 0);
    assert_eq!(prepared.extent[1] % VAE_SPATIAL_RATIO, 0);
    assert_eq!(
        prepared.rgb_f32.len(),
        prepared.extent[0] * prepared.extent[1] * 3
    );
    assert_eq!(
        prepared.posterior,
        (prepared.extent[0] / VAE_SPATIAL_RATIO)
            * (prepared.extent[1] / VAE_SPATIAL_RATIO)
            * spec.in_channels
    );
    assert_eq!(
        prepared.cropped,
        spec.in_channels * prepared.latent_extent[0] * prepared.latent_extent[1]
    );

    let [lat_h, lat_w] = [2usize, 4usize];
    let total = spec.in_channels * lat_h * lat_w;
    let latent: Vec<f32> = (0..total)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.25)
        .collect();
    let mix_noise: Vec<f32> = (0..total)
        .map(|i| (((i * 23 + 7) % 31) as f32 - 15.0) * 0.5)
        .collect();
    let rows = mix_and_patchify_reference_latent(&spec, &latent, &mix_noise, [lat_h, lat_w])?;
    let t = KEYFRAME_NOISE_AUG as f32;
    let expected_mixed: Vec<f32> = latent
        .iter()
        .zip(&mix_noise)
        .map(|(&v, &n)| t * v + (1.0 - t) * n)
        .collect();
    assert_eq!(
        rows,
        patchify_latents(
            &expected_mixed,
            (spec.in_channels, 1, lat_h, lat_w),
            spec.patch
        )
    );
    assert!(
        mix_and_patchify_reference_latent(&spec, &latent[..total - 1], &mix_noise, [lat_h, lat_w])
            .is_err()
    );
    let mut bad_latent = latent.clone();
    bad_latent[5] = f32::NAN;
    assert!(
        mix_and_patchify_reference_latent(&spec, &bad_latent, &mix_noise, [lat_h, lat_w]).is_err()
    );
    let mut bad_noise = mix_noise.clone();
    bad_noise[7] = f32::INFINITY;
    assert!(mix_and_patchify_reference_latent(&spec, &latent, &bad_noise, [lat_h, lat_w]).is_err());
    Ok(())
}
