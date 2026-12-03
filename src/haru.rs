//! Haru: the published `config.json` as the model's definition and the census of its checkpoint.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

use crate::{
    checkpoint::{ExpectedTensor, MappedCheckpoint},
    model_spec::{ModelSpec, equal, exact_keys, positive, u32_list},
};

/// The causal convolutional codec: `base_channels` channels, doubled at each of `ratios` strides.
#[derive(Debug)]
pub struct CodecConfig {
    pub base_channels: u32,
    pub ratios: Vec<u32>,
    pub encoder_depths: Vec<u32>,
    pub decoder_depths: Vec<u32>,
}

/// The head: `layers` blocks, each an FFN of width `ffn` modulated by a shift, a scale and a gate,
/// from the hidden state to one audio latent.
#[derive(Debug)]
pub struct HeadConfig {
    pub hidden: u32,
    pub layers: u32,
    pub ffn: u32,
}

/// Haru: a Qwen3.5 text backbone with a tied output embedding, two audio projectors of a
/// `latent_dim` latent, the head and the codec.
#[derive(Debug)]
pub struct HaruConfig {
    pub lm: ModelSpec,
    pub latent_dim: u32,
    pub codec: CodecConfig,
    pub head: HeadConfig,
}

impl CodecConfig {
    fn from_value(codec: &Value, latent_dim: u32, frame_samples: u64) -> Result<Self> {
        exact_keys(
            codec,
            &[
                "base_channels",
                "decoder_depths",
                "encoder_depths",
                "latent_dim",
                "latent_std",
                "norm_eps",
                "ratios",
            ],
            "Haru codec config",
        )?;
        equal(codec, "latent_dim", latent_dim.into())?;
        for key in ["latent_std", "norm_eps"] {
            let value = codec
                .get(key)
                .and_then(Value::as_f64)
                .with_context(|| format!("Haru codec {key}"))?;
            ensure!(
                value.is_finite() && value > 0.0,
                "Haru codec {key} is {value}"
            );
        }
        let ratios = u32_list(codec, "ratios")?;
        let frame = ratios.iter().try_fold(1u64, |frame, ratio| {
            ensure!(*ratio > 0, "Haru codec ratio {ratio} is not positive");
            frame
                .checked_mul(u64::from(*ratio))
                .context("Haru codec frame size overflow")
        })?;
        ensure!(
            frame == frame_samples,
            "Haru codec ratios multiply to {frame}, not frame_samples {frame_samples}"
        );
        let encoder_depths = u32_list(codec, "encoder_depths")?;
        let decoder_depths = u32_list(codec, "decoder_depths")?;
        ensure!(
            encoder_depths.len() == ratios.len() + 1 && decoder_depths.len() == ratios.len() + 1,
            "Haru codec has {} encoder and {} decoder stages for {} strides",
            encoder_depths.len(),
            decoder_depths.len(),
            ratios.len()
        );
        Ok(Self {
            base_channels: positive(codec, "base_channels")?,
            ratios,
            encoder_depths,
            decoder_depths,
        })
    }
}

impl HeadConfig {
    fn from_value(head: &Value, hidden: u32, latent_dim: u32) -> Result<Self> {
        exact_keys(
            head,
            &[
                "ffn_ratio",
                "guidance_range",
                "guidance_scale",
                "hidden_size",
                "interval_embed",
                "latent_dim",
                "norm_eps",
                "num_layers",
                "num_steps",
            ],
            "Haru head config",
        )?;
        equal(head, "latent_dim", latent_dim.into())?;
        equal(head, "hidden_size", hidden.into())?;
        equal(head, "num_steps", 1.into())?;
        let ratio = head
            .get("ffn_ratio")
            .and_then(Value::as_f64)
            .context("Haru head ffn_ratio")?;
        let width = f64::from(hidden) * ratio;
        ensure!(
            width.fract() == 0.0 && (1.0..=f64::from(u32::MAX)).contains(&width),
            "Haru head ffn_ratio {ratio} gives the FFN width {width}"
        );
        let guidance = head
            .get("guidance_scale")
            .and_then(Value::as_f64)
            .context("Haru head guidance_scale")?;
        let range = head
            .get("guidance_range")
            .and_then(Value::as_array)
            .filter(|range| range.len() == 2)
            .context("Haru head guidance_range")?;
        let bound = |index: usize| -> Result<f64> {
            range[index]
                .as_f64()
                .with_context(|| format!("Haru head guidance_range bound {index}"))
        };
        ensure!(
            bound(0)? <= guidance && guidance <= bound(1)?,
            "Haru head guidance {guidance} lies outside its range"
        );
        Ok(Self {
            hidden,
            layers: positive(head, "num_layers")?,
            ffn: width as u32,
        })
    }
}

impl HaruConfig {
    pub fn read(directory: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(directory.join("config.json")).context("read Haru config.json")?;
        Self::from_value(&serde_json::from_slice(&bytes)?)
    }

    pub fn from_value(root: &Value) -> Result<Self> {
        equal(root, "model_type", "haru".into())?;
        equal(
            root,
            "architectures",
            json!(["HaruForConditionalGeneration"]),
        )?;
        equal(root, "dtype", "bfloat16".into())?;
        exact_keys(
            root,
            &[
                "architectures",
                "codec",
                "dtype",
                "eop_token_id",
                "frame_rate",
                "frame_samples",
                "head",
                "latent_dim",
                "lm",
                "model_type",
                "pad_token_id",
                "sample_rate",
            ],
            "Haru config",
        )?;
        let lm = ModelSpec::haru_lm(&root["lm"])?;
        let latent_dim = positive(root, "latent_dim")?;
        let frame_samples = u64::from(positive(root, "frame_samples")?);
        let codec = CodecConfig::from_value(&root["codec"], latent_dim, frame_samples)?;
        let head = HeadConfig::from_value(&root["head"], lm.hidden, latent_dim)?;
        Ok(Self {
            lm,
            latent_dim,
            codec,
            head,
        })
    }

    /// Every tensor of the checkpoint by name, with its dtype, shape and scope.
    pub fn census(&self) -> Result<BTreeMap<String, ExpectedTensor>> {
        let mut expected = BTreeMap::new();
        MappedCheckpoint::haru_entries(self, &mut expected)?;
        Ok(expected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{ExpectedTensor, LoadPolicy, MappedCheckpoint, TensorScope};
    use crate::linear_plan::LayerDequantPlan;
    use crate::model_spec::{Architecture, LinearFormat};
    use safetensors::Dtype;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A checkpoint of `root` in a directory of its own: the config and every tensor of the
    /// census as zeros.
    fn write_checkpoint(
        root: &Value,
        census: &BTreeMap<String, ExpectedTensor>,
    ) -> Result<Scratch> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "flyingfish-haru-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("config.json"), serde_json::to_vec(root)?)?;
        let owned: Vec<(String, Vec<u8>)> = census
            .iter()
            .map(|(name, (dtype, shape, _))| {
                (
                    name.clone(),
                    vec![0u8; shape.iter().product::<usize>() * dtype.bitsize() / 8],
                )
            })
            .collect();
        let views = owned
            .iter()
            .zip(census.values())
            .map(|((name, data), (dtype, shape, _))| {
                Ok((
                    name.as_str(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), data)?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        safetensors::tensor::serialize_to_file(views, None, &dir.join("model.safetensors"))?;
        Ok(Scratch(dir))
    }

    /// A Haru config of two backbone layers, two codec strides and two head layers.
    fn small() -> Value {
        json!({
            "model_type": "haru",
            "architectures": ["HaruForConditionalGeneration"],
            "dtype": "bfloat16",
            "sample_rate": 8000,
            "frame_samples": 8,
            "frame_rate": 1000.0,
            "latent_dim": 4,
            "pad_token_id": 5,
            "eop_token_id": 6,
            "lm": {
                "model_type": "qwen3_5_text",
                "vocab_size": 100,
                "hidden_size": 64,
                "intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "hidden_act": "silu",
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
                "attention_bias": false,
                "attention_dropout": 0.0,
                "attn_output_gate": true,
                "full_attention_interval": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 2,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 2,
                "mamba_ssm_dtype": "float32",
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "tie_word_embeddings": true,
                "initializer_range": 0.02,
                "eos_token_id": 3
            },
            "codec": {
                "latent_dim": 4,
                "base_channels": 2,
                "ratios": [2, 4],
                "encoder_depths": [1, 1, 2],
                "decoder_depths": [2, 1, 1],
                "norm_eps": 1e-5,
                "latent_std": 0.5
            },
            "head": {
                "hidden_size": 64,
                "latent_dim": 4,
                "num_layers": 2,
                "ffn_ratio": 1.5,
                "norm_eps": 1e-5,
                "interval_embed": 7.0,
                "num_steps": 1,
                "guidance_scale": 1.5,
                "guidance_range": [1.0, 2.0]
            }
        })
    }

    fn tensor_bytes(census: &BTreeMap<String, ExpectedTensor>) -> usize {
        census.values().fold(0usize, |sum, (dtype, shape, _)| {
            sum + shape.iter().product::<usize>() * dtype.bitsize() / 8
        })
    }

    #[test]
    fn the_census_derives_every_tensor_from_the_config() -> Result<()> {
        let census = HaruConfig::from_value(&small())?.census()?;
        let shape_is =
            |name: &str, expected: &[usize]| assert_eq!(census[name].1, expected, "{name}");
        assert_eq!(census.len(), 157);
        assert!(census.values().all(|(dtype, _, _)| *dtype == Dtype::BF16));
        assert!(
            census
                .iter()
                .all(|(name, (_, _, scope))| (name.starts_with("lm.")
                    && *scope == TensorScope::Text)
                    || (!name.starts_with("lm.") && *scope == TensorScope::Audio))
        );
        assert!(census.keys().all(|name| !name.contains("lm_head")));
        shape_is("lm.embed_tokens.weight", &[100, 64]);
        shape_is("lm.layers.0.linear_attn.in_proj_qkv.weight", &[16, 64]);
        shape_is("lm.layers.1.self_attn.q_proj.weight", &[32, 64]);
        shape_is("user_audio_proj.fc1.weight", &[64, 4]);
        shape_is("model_audio_proj.fc2.weight", &[64, 64]);
        shape_is("latent_scale", &[]);
        shape_is("head.omega_embed.fc1.weight", &[64, 256]);
        shape_is("head.layers.0.ada.weight", &[192, 64]);
        shape_is("head.layers.1.ffn.down_proj.weight", &[64, 96]);
        shape_is("head.latent_proj.weight", &[64, 4]);
        shape_is("head.final.proj.weight", &[4, 64]);
        shape_is("codec.encoder.stem.weight", &[2, 1, 7]);
        shape_is("codec.encoder.stages.1.0.fc1.weight", &[16, 4]);
        shape_is("codec.encoder.stages.2.1.conv.weight", &[8, 1, 7]);
        shape_is("codec.encoder.down.0.weight", &[4, 2, 8]);
        shape_is("codec.encoder.down.1.weight", &[8, 4, 4]);
        shape_is("codec.encoder.head.weight", &[4, 8, 7]);
        shape_is("codec.decoder.stem.weight", &[8, 4, 7]);
        shape_is("codec.decoder.up.0.weight", &[8, 4, 4]);
        shape_is("codec.decoder.up.1.weight", &[4, 2, 8]);
        shape_is("codec.decoder.stages.0.1.conv.weight", &[8, 1, 7]);
        shape_is("codec.decoder.stages.2.0.fc2.weight", &[2, 8]);
        shape_is("codec.decoder.head.weight", &[1, 2, 7]);
        let untied = {
            let mut root = small();
            root["lm"]["tie_word_embeddings"] = false.into();
            root
        };
        assert!(HaruConfig::from_value(&untied).is_err());
        Ok(())
    }

    #[test]
    fn the_backbone_loads_under_lm_through_the_dense_qwen35_path() -> Result<()> {
        let root = small();
        let census = HaruConfig::from_value(&root)?.census()?;
        let scratch = write_checkpoint(&root, &census)?;
        let spec = ModelSpec::read(&scratch.0)?;
        ensure!(
            spec.architecture == Architecture::Qwen35Text
                && spec.linear_format == LinearFormat::Bf16
                && (spec.hidden, spec.vocab, spec.layers.len()) == (64, 100, 2),
            "the spec of a Haru directory is the backbone's"
        );
        let manifest = MappedCheckpoint::open(&scratch.0)?.manifest(&spec, LoadPolicy::TextOnly)?;
        let loaded = |name: &str| manifest.entries.get(name).is_some_and(|entry| entry.load);
        ensure!(
            loaded("lm.embed_tokens.weight")
                && loaded("lm.norm.weight")
                && loaded("lm.layers.1.self_attn.q_proj.weight")
                && !manifest.entries.contains_key("lm_head.weight"),
            "the backbone's tensors are the loaded ones"
        );
        ensure!(
            manifest
                .entries
                .iter()
                .filter(|(name, _)| !name.starts_with("lm."))
                .all(|(_, entry)| entry.scope == TensorScope::Audio && !entry.load)
                && manifest.entries.len() == census.len(),
            "the audio side is known and stays in the file"
        );
        let (layer, role) = {
            let entry = &manifest.entries["lm.layers.1.self_attn.q_proj.weight"];
            (entry.layer, entry.role.as_str())
        };
        ensure!(
            layer == Some(1) && role == "self_attn.q_proj.weight",
            "layer {layer:?} and role {role} of an attention projection"
        );
        for layer in 0..spec.layers.len() as u32 {
            let plan = LayerDequantPlan::from_manifest(&manifest, layer, LinearFormat::Bf16)?;
            ensure!(
                plan.prefix == format!("lm.layers.{layer}."),
                "layer {layer} takes the prefix {}",
                plan.prefix
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the Haru-4B checkpoint; FF_HARU_MODEL names its directory"]
    fn the_census_equals_the_published_checkpoint() -> Result<()> {
        let directory = std::env::var_os("FF_HARU_MODEL").context("FF_HARU_MODEL missing")?;
        let directory = Path::new(&directory);
        let census = HaruConfig::read(directory)?.census()?;
        let checkpoint = MappedCheckpoint::open(directory)?;
        let stored = checkpoint.component_tensors()?;
        let missing: Vec<String> = census
            .keys()
            .filter(|name| !stored.contains_key(*name))
            .cloned()
            .collect();
        let unexpected: Vec<String> = stored
            .keys()
            .filter(|name| !census.contains_key(*name))
            .cloned()
            .collect();
        let differing: Vec<String> = census
            .iter()
            .filter_map(|(name, (dtype, shape, _))| {
                let found = stored.get(name)?;
                (found.dtype != dtype.to_string() || found.shape != *shape).then(|| {
                    format!(
                        "{name}: {dtype} {shape:?} against {} {:?}",
                        found.dtype, found.shape
                    )
                })
            })
            .collect();
        let first = |names: &[String]| -> Vec<String> { names.iter().take(4).cloned().collect() };
        ensure!(
            missing.is_empty() && unexpected.is_empty() && differing.is_empty(),
            "the Haru census differs from the checkpoint: missing {:?}, unexpected {:?}, dtype or shape {:?}",
            first(&missing),
            first(&unexpected),
            first(&differing)
        );
        let bytes = tensor_bytes(&census);
        let bf16 = census
            .values()
            .filter(|(dtype, _, _)| *dtype == Dtype::BF16)
            .count();
        eprintln!(
            "PASS haru_census tensors={} bf16={bf16} bytes={bytes}",
            census.len()
        );
        Ok(())
    }
}
