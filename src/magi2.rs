//! MAGI-2-preview: the preview transformer's `arch_config` from the publisher's `configs/magi2_preview.json`.

use crate::model_spec::{equal, exact_keys, positive, u32_list};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fs, path::Path};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{TensorScope, magi2_preview_expected};

    /// `arch_config` of `configs/magi2_preview.json` at publisher commit f68a0f9b.
    fn preview_arch() -> Value {
        serde_json::json!({
            "num_layers": 40, "hidden_size": 3072, "head_dim": 128, "num_query_groups": 24,
            "video_in_channels": 48, "audio_in_channels": 64, "text_in_channels": 5120,
            "params_dtype": "bfloat16", "intermediate_factor": 4, "mm_layers": [0, 1, 38, 39],
            "activation_type": "swiglu7", "attn_softcap": -1.0, "attn_gating": {"enable": true},
            "attn_sinks": {"enable": true, "sink_token_num": 1},
            "mhc_config": {"enable": true, "num_stream": 4, "alpha_init": 0.01},
            "moe_config": {
                "num_experts": 256, "top_k": 6, "score_func": "sigmoid", "route_norm": true,
                "route_scale": 4.9, "moe_layers": (2..38).collect::<Vec<_>>(),
                "expert_intermediate_size": 1280, "shared_expert_intermediate_size": 1280,
                "modality_specific_expert_intermediate_size": 1280, "num_heads": 12
            }
        })
    }

    fn bytes(spec: &Magi2Spec) -> Result<(usize, usize, usize)> {
        let expected = magi2_preview_expected(spec)?;
        let mut sums = (expected.len(), 0, 0);
        for (dtype, shape, scope) in expected.values() {
            let n = shape.iter().product::<usize>() * dtype.bitsize() / 8;
            if *scope == TensorScope::Dormant {
                sums.2 += n;
            } else {
                sums.1 += n;
            }
        }
        Ok(sums)
    }

    /// Published index: 1371 tensors, `total_size` 228,107,858,176 bytes.
    #[test]
    fn preview_contract_matches_the_published_index_totals() -> Result<()> {
        let spec = Magi2Spec::parse(&preview_arch())?;
        assert_eq!((spec.heads, spec.kv_heads, spec.dense_ffn), (24, 24, 8192));
        let routed_bias = 36 * 12 * 256 * 4;
        assert_eq!(
            bytes(&spec)?,
            (1371, 228_107_858_176 - routed_bias, routed_bias)
        );
        let mut arch = preview_arch();
        arch["mm_layers"] = serde_json::json!([0, 1, 38]);
        let narrowed = Magi2Spec::parse(&arch)?;
        assert_ne!(bytes(&narrowed)?, bytes(&spec)?);
        let mut arch = preview_arch();
        arch["layer_activation_types"] = serde_json::json!({});
        assert!(Magi2Spec::parse(&arch).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "weights; FF_MAGI2_PREVIEW (preview checkpoint dir), FF_MAGI2_CONFIG (configs/magi2_preview.json)"]
    fn preview_manifest_matches_the_published_checkpoint() -> Result<()> {
        let dir = std::env::var_os("FF_MAGI2_PREVIEW").context("FF_MAGI2_PREVIEW missing")?;
        let config = std::env::var_os("FF_MAGI2_CONFIG").context("FF_MAGI2_CONFIG missing")?;
        let spec = Magi2Spec::read(Path::new(&config))?;
        let manifest = crate::checkpoint::MappedCheckpoint::open(Path::new(&dir))?
            .magi2_preview_manifest(&spec)?;
        assert_eq!(manifest.entries.len(), 1371);
        assert_eq!(manifest.resident_bytes, 228_107_858_176 - 36 * 12 * 256 * 4);
        let layer0 = manifest.entries.values().filter(|e| e.layer == Some(0));
        assert_eq!(layer0.map(|e| e.bytes).sum::<usize>(), 682_503_480);
        Ok(())
    }
}
