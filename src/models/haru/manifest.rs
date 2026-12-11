//! Haru checkpoint manifest entries.
use crate::format::checkpoint::{ExpectedTensor, MappedCheckpoint, TensorScope, put};
use anyhow::{Context, Result};
use safetensors::Dtype;
use std::collections::BTreeMap;

impl MappedCheckpoint {
    /// Haru: the backbone under `lm.` with a tied output embedding, the two audio projectors, the
    /// head, the codec and the two latent scalars; every tensor is BF16.
    pub(crate) fn haru_entries(
        config: &crate::models::haru::HaruConfig,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let audio = TensorScope::Audio;
        let hidden = config.lm.hidden as usize;
        let latent = config.latent_dim as usize;
        Self::text_entries_under(&config.lm, expected, "lm", true)?;
        let mut put_audio =
            |name: String, shape: Vec<usize>| put(expected, name, Dtype::BF16, shape, audio);
        for projector in ["user_audio_proj", "model_audio_proj"] {
            for (name, n, k) in [
                ("fc1.weight", hidden, latent),
                ("fc2.weight", hidden, hidden),
            ] {
                put_audio(format!("{projector}.{name}"), vec![n, k]);
            }
            for name in ["fc1.bias", "norm.weight", "fc2.bias"] {
                put_audio(format!("{projector}.{name}"), vec![hidden]);
            }
        }
        for name in ["latent_scale", "latent_bias"] {
            put_audio(name.to_owned(), vec![]);
        }
        haru_head_entries(&config.head, latent, expected);
        haru_codec_entries(&config.codec, latent, expected)
    }
}

/// Kernel of the Haru codec's stem, head and depthwise convolutions.
const HARU_CODEC_KERNEL: usize = 7;

fn haru_head_entries(
    head: &crate::models::haru::HeadConfig,
    latent: usize,
    expected: &mut BTreeMap<String, ExpectedTensor>,
) {
    let audio = TensorScope::Audio;
    let hidden = head.hidden as usize;
    let ffn = head.ffn as usize;
    let mut put_audio =
        |name: String, shape: Vec<usize>| put(expected, name, Dtype::BF16, shape, audio);
    // The head's latent projection is Linear(latent, hidden), its weight [hidden, latent]; the
    // condition projection and the final projection are Linear(hidden, hidden) and Linear(hidden, latent).
    for (name, n, k) in [
        ("latent_proj.weight", hidden, latent),
        ("cond_proj.weight", hidden, hidden),
    ] {
        put_audio(format!("head.{name}"), vec![n, k]);
    }
    for embed in ["t_embed", "dt_embed", "h_embed", "omega_embed"] {
        for (name, n, k) in [
            ("fc1.weight", hidden, crate::models::haru::SCALAR_FEATURES),
            ("fc2.weight", hidden, hidden),
        ] {
            put_audio(format!("head.{embed}.{name}"), vec![n, k]);
        }
    }
    for layer in 0..head.layers as usize {
        let p = format!("head.layers.{layer}");
        put_audio(format!("{p}.ada.weight"), vec![3 * hidden, hidden]);
        put_audio(format!("{p}.norm.weight"), vec![hidden]);
        for (name, n, k) in [
            ("gate_proj", ffn, hidden),
            ("up_proj", ffn, hidden),
            ("down_proj", hidden, ffn),
        ] {
            put_audio(format!("{p}.ffn.{name}.weight"), vec![n, k]);
        }
    }
    put_audio("head.final.ada.weight".to_owned(), vec![2 * hidden, hidden]);
    put_audio("head.final.proj.weight".to_owned(), vec![latent, hidden]);
}

/// Channels of the Haru codec stage that follows `stage` strides.
fn haru_codec_channels(codec: &crate::models::haru::CodecConfig, stage: usize) -> Result<usize> {
    let doubling = 1usize
        .checked_shl(stage as u32)
        .context("Haru codec stage count overflow")?;
    (codec.base_channels as usize)
        .checked_mul(doubling)
        .context("Haru codec channel count overflow")
}

/// One sub-block of a Haru codec stage at `channels` channels.
fn haru_codec_block(
    expected: &mut BTreeMap<String, ExpectedTensor>,
    base: String,
    channels: usize,
) {
    let audio = TensorScope::Audio;
    let mut put_audio = |suffix: &str, shape: Vec<usize>| {
        put(
            expected,
            format!("{base}.{suffix}"),
            Dtype::BF16,
            shape,
            audio,
        )
    };
    put_audio("conv.weight", vec![channels, 1, HARU_CODEC_KERNEL]);
    put_audio("conv.bias", vec![channels]);
    put_audio("norm.weight", vec![channels]);
    put_audio("gamma", vec![channels]);
    put_audio("fc1.weight", vec![4 * channels, channels]);
    put_audio("fc1.bias", vec![4 * channels]);
    put_audio("fc2.weight", vec![channels, 4 * channels]);
    put_audio("fc2.bias", vec![channels]);
    put_audio("ffn_norm.weight", vec![channels]);
    put_audio("ffn_gamma", vec![channels]);
}

/// The Haru codec: the encoder strides through `ratios` in reverse order, the decoder in order.
fn haru_codec_entries(
    codec: &crate::models::haru::CodecConfig,
    latent: usize,
    expected: &mut BTreeMap<String, ExpectedTensor>,
) -> Result<()> {
    let audio = TensorScope::Audio;
    let strides = codec.ratios.len();
    let base = codec.base_channels as usize;
    for (side, depths) in [
        ("encoder", &codec.encoder_depths),
        ("decoder", &codec.decoder_depths),
    ] {
        for (stage, depth) in depths.iter().enumerate() {
            let after = if side == "decoder" {
                strides - stage
            } else {
                stage
            };
            for block in 0..*depth as usize {
                haru_codec_block(
                    expected,
                    format!("codec.{side}.stages.{stage}.{block}"),
                    haru_codec_channels(codec, after)?,
                );
            }
        }
    }
    let mut put_audio =
        |name: String, shape: Vec<usize>| put(expected, name, Dtype::BF16, shape, audio);
    put_audio(
        "codec.encoder.stem.weight".to_owned(),
        vec![base, 1, HARU_CODEC_KERNEL],
    );
    put_audio("codec.encoder.stem.bias".to_owned(), vec![base]);
    for (i, &stride) in codec.ratios.iter().rev().enumerate() {
        let (from, to) = (
            haru_codec_channels(codec, i)?,
            haru_codec_channels(codec, i + 1)?,
        );
        put_audio(
            format!("codec.encoder.down.{i}.weight"),
            vec![to, from, 2 * stride as usize],
        );
        put_audio(format!("codec.encoder.down.{i}.bias"), vec![to]);
    }
    let widest = haru_codec_channels(codec, strides)?;
    put_audio(
        "codec.encoder.head.weight".to_owned(),
        vec![latent, widest, HARU_CODEC_KERNEL],
    );
    put_audio("codec.encoder.head.bias".to_owned(), vec![latent]);
    put_audio(
        "codec.decoder.stem.weight".to_owned(),
        vec![widest, latent, HARU_CODEC_KERNEL],
    );
    put_audio("codec.decoder.stem.bias".to_owned(), vec![widest]);
    for (i, &stride) in codec.ratios.iter().enumerate() {
        let (from, to) = (
            haru_codec_channels(codec, strides - i)?,
            haru_codec_channels(codec, strides - 1 - i)?,
        );
        put_audio(
            format!("codec.decoder.up.{i}.weight"),
            vec![from, to, 2 * stride as usize],
        );
        put_audio(format!("codec.decoder.up.{i}.bias"), vec![to]);
    }
    put_audio(
        "codec.decoder.head.weight".to_owned(),
        vec![1, base, HARU_CODEC_KERNEL],
    );
    put_audio("codec.decoder.head.bias".to_owned(), vec![1]);
    Ok(())
}
