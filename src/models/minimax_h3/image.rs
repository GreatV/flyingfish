use super::{
    H3Spec, KEYFRAME_NOISE_AUG, MODALITIES, RowTimesteps, TEXT_TAG, VAE_SPATIAL_RATIO, VaeSpec,
    f32_list, video::spatial_grid,
};
use crate::model_spec::{equal, exact_keys, positive, u32_list};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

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
    image: &crate::media::image::RgbImage,
    width: usize,
    height: usize,
) -> Result<crate::media::image::RgbImage> {
    let pixels = if width == image.width && height == image.height {
        image.pixels.clone()
    } else {
        crate::media::image::resize_lanczos(
            &image.pixels,
            [image.height, image.width, 3],
            [height, width],
            crate::media::image::ResizeRounding::F64,
        )?
    };
    Ok(crate::media::image::RgbImage {
        width,
        height,
        pixels,
    })
}

/// Prepared VAE encoder input and posterior/cropped latent extents for one image reference.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageReferenceVaeInput {
    pub rgb8: Vec<u8>,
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
    image: &crate::media::image::RgbImage,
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
        rgb8: fitted.pixels,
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
    pub pos_plan: crate::media::vision_input::PositionPlan,
    pub grids: Vec<crate::media::vision_input::ImageGrid>,
    pub pixel_values: Vec<f32>,
}

/// Builds the Qwen3-VL conditioner presentation for an H3-Image text-to-image or reference-edit request.
pub fn image_presentation(
    model: &Path,
    spec: &ImageSpec,
    prompt: &str,
    references: &[ImageReference],
    tokenizer: (&Path, &crate::format::detok::Shared),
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
        let pos_plan =
            crate::media::vision_input::PositionPlan::text(token_ids.len(), token_ids.len())?;
        return Ok(ImagePresentation {
            token_ids,
            text_tags,
            modality_ids,
            pos_plan,
            grids: Vec::new(),
            pixel_values: Vec::new(),
        });
    }
    let processor = crate::media::image::Processor::load(&encoder, Some(tokenizer))?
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
    let mm = crate::media::vision_input::MultimodalInput {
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
    crate::media::image::resize_lanczos(
        &bytes,
        [height, width, 3],
        [out_h, out_w],
        crate::media::image::ResizeRounding::F64,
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
    pub image: crate::media::image::RgbImage,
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
