use super::{ExpertFormat, LinearFormat, Mixer, ModelSpec};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

pub(super) fn integer(v: &Value, key: &str) -> Result<u32> {
    let n = v
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing/invalid {key}"))?;
    u32::try_from(n).with_context(|| format!("{key} overflows u32"))
}
pub(crate) fn positive(v: &Value, key: &str) -> Result<u32> {
    let n = integer(v, key)?;
    ensure!(n > 0, "unsupported {key}: 0");
    Ok(n)
}
pub(crate) fn u32_list(v: &Value, key: &str) -> Result<Vec<u32>> {
    let values = v
        .get(key)
        .and_then(Value::as_array)
        .with_context(|| format!("missing/invalid {key}"))?;
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        let n = value
            .as_u64()
            .with_context(|| format!("{key} contains a non-unsigned integer"))?;
        out.push(u32::try_from(n).with_context(|| format!("{key} overflows u32"))?);
    }
    Ok(out)
}
pub(super) fn block_size(v: &Value, key: &str) -> Result<[u32; 2]> {
    let values = v
        .get(key)
        .and_then(Value::as_array)
        .with_context(|| format!("missing/invalid {key}"))?;
    ensure!(values.len() == 2, "{key} is not a two-element block size");
    let mut block = [0u32; 2];
    for (index, value) in values.iter().enumerate() {
        let n = value
            .as_u64()
            .with_context(|| format!("{key} contains a non-unsigned integer"))?;
        block[index] = u32::try_from(n).with_context(|| format!("{key} overflows u32"))?;
    }
    ensure!(
        block.iter().all(|&n| n > 0),
        "{key} contains a zero block extent"
    );
    Ok(block)
}
pub(super) fn integer_array(v: &Value, key: &str, limit: u32) -> Result<Vec<u32>> {
    let values = v
        .get(key)
        .and_then(Value::as_array)
        .with_context(|| format!("missing/invalid {key}"))?;
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        let n = value
            .as_u64()
            .with_context(|| format!("{key} contains a non-unsigned integer"))?;
        let n = u32::try_from(n).with_context(|| format!("{key} overflows u32"))?;
        ensure!(n < limit, "{key} contains out-of-range layer {n}");
        out.push(n);
    }
    Ok(out)
}
pub(crate) fn equal(v: &Value, key: &str, expected: Value) -> Result<()> {
    ensure!(
        v.get(key) == Some(&expected),
        "unsupported {key}: {:?}",
        v.get(key)
    );
    Ok(())
}
pub(crate) fn exact_keys(v: &Value, keys: &[&str], label: &str) -> Result<()> {
    let object = v
        .as_object()
        .with_context(|| format!("{label} is not an object"))?;
    if let Some(key) = object.keys().find(|key| !keys.contains(&key.as_str())) {
        bail!("unknown {label} key {key}");
    }
    for key in keys {
        ensure!(object.contains_key(*key), "{label} missing key {key}");
    }
    Ok(())
}
impl LinearFormat {
    pub fn fp8_block(block: [u32; 2], scale_dtype: safetensors::Dtype) -> Result<Self> {
        crate::numerics::fp8::Fp8BlockScale::new(block, scale_dtype)?;
        Ok(Self::Fp8E4m3Block { block, scale_dtype })
    }

    pub(super) fn read(root: &Value) -> Result<Self> {
        let Some(quant) = root
            .get("quantization_config")
            .filter(|value| !value.is_null())
        else {
            return Ok(Self::Bf16);
        };
        match quant.get("quant_method").and_then(Value::as_str) {
            Some("fp8") => {
                for (key, val) in [
                    ("quant_method", "fp8"),
                    ("fmt", "e4m3"),
                    ("activation_scheme", "dynamic"),
                ] {
                    equal(quant, key, val.into())?;
                }
                equal(quant, "weight_block_size", serde_json::json!([128, 128]))?;
                Self::fp8_block([128, 128], safetensors::Dtype::BF16)
            }
            Some("modelopt") => Self::read_modelopt_nvfp4(quant),
            other => anyhow::bail!("unsupported quantization_config.quant_method: {other:?}"),
        }
    }

    fn read_modelopt_nvfp4(quant: &Value) -> Result<Self> {
        let object = quant
            .as_object()
            .context("quantization_config must be a JSON object")?;
        for key in object.keys() {
            ensure!(
                matches!(
                    key.as_str(),
                    "config_groups"
                        | "group_size"
                        | "ignore"
                        | "kv_cache_quant_algo"
                        | "producer"
                        | "quant_algo"
                        | "quant_method"
                ),
                "quantization_config has unknown key {key}"
            );
        }
        equal(quant, "quant_method", "modelopt".into())?;
        equal(quant, "quant_algo", "NVFP4".into())?;
        equal(quant, "group_size", 16.into())?;
        ensure!(
            quant.get("kv_cache_quant_algo").is_none_or(Value::is_null),
            "unsupported quantization_config.kv_cache_quant_algo: {:?}",
            quant.get("kv_cache_quant_algo")
        );
        let producer = quant
            .get("producer")
            .context("quantization_config.producer missing")?;
        exact_keys(
            producer,
            &["name", "version"],
            "quantization_config.producer",
        )?;
        equal(producer, "name", "modelopt".into())?;
        ensure!(
            producer
                .get("version")
                .and_then(Value::as_str)
                .is_some_and(|version| !version.is_empty()),
            "quantization_config.producer.version missing"
        );
        let ignore = quant
            .get("ignore")
            .and_then(Value::as_array)
            .context("quantization_config.ignore missing")?;
        ensure!(!ignore.is_empty(), "quantization_config.ignore is empty");
        let ignore_names = ignore
            .iter()
            .map(|item| {
                item.as_str()
                    .context("quantization_config.ignore entry must be a string")
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            ignore_names.contains(&"model.language_model.embed_tokens")
                && ignore_names.contains(&"model.visual*")
                && !ignore_names.contains(&"lm_head"),
            "unsupported NVFP4 ignore policy"
        );
        let groups = quant
            .get("config_groups")
            .and_then(Value::as_object)
            .context("quantization_config.config_groups missing")?;
        ensure!(
            groups.len() == 1,
            "NVFP4 expects one config group, got {}",
            groups.len()
        );
        let group = groups.values().next().context("empty quantization group")?;
        exact_keys(
            group,
            &["input_activations", "targets", "weights"],
            "quantization_config.config_groups.group_0",
        )?;
        let expected_scheme = serde_json::json!({
            "dynamic": false,
            "group_size": 16,
            "num_bits": 4,
            "type": "float",
        });
        equal(group, "weights", expected_scheme.clone())?;
        equal(group, "input_activations", expected_scheme)?;
        let targets = group
            .get("targets")
            .and_then(Value::as_array)
            .context("quantization_config targets missing")?;
        let target_names = targets
            .iter()
            .map(|item| {
                item.as_str()
                    .context("quantization_config target entry must be a string")
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            !target_names.is_empty() && target_names.contains(&"lm_head"),
            "NVFP4 targets must include lm_head"
        );
        Ok(Self::NvFp4)
    }
}
impl ExpertFormat {
    /// Parses the published compressed-tensors FP8_DYNAMIC form; a partial or unknown config errors.
    pub(super) fn read(root: &Value) -> Result<Self> {
        let Some(quant) = root
            .get("quantization_config")
            .filter(|value| !value.is_null())
        else {
            return Ok(Self::Bf16);
        };
        exact_keys(
            quant,
            &[
                "config_groups",
                "format",
                "global_compression_ratio",
                "ignore",
                "kv_cache_scheme",
                "quant_method",
                "quantization_status",
                "sparsity_config",
                "transform_config",
                "version",
            ],
            "quantization_config",
        )?;
        for (key, value) in [
            ("quant_method", "compressed-tensors"),
            ("format", "float-quantized"),
            ("quantization_status", "compressed"),
        ] {
            equal(quant, key, value.into())?;
        }
        for key in ["global_compression_ratio", "kv_cache_scheme"] {
            ensure!(
                quant.get(key).is_none_or(Value::is_null),
                "unsupported quantization {key}: {:?}",
                quant.get(key)
            );
        }
        for key in ["sparsity_config", "transform_config"] {
            ensure!(
                quant
                    .get(key)
                    .is_none_or(|value| value == &serde_json::json!({})),
                "unsupported quantization {key}: {:?}",
                quant.get(key)
            );
        }
        ensure!(
            quant
                .get("version")
                .and_then(Value::as_str)
                .is_some_and(|version| !version.is_empty()),
            "quantization version missing"
        );
        ensure!(
            quant
                .get("ignore")
                .and_then(Value::as_array)
                .is_some_and(|ignore| !ignore.is_empty()),
            "quantization ignore list missing"
        );
        let groups = quant
            .get("config_groups")
            .and_then(Value::as_object)
            .context("quantization config_groups missing")?;
        ensure!(
            groups.len() == 1,
            "quantization expects one config group, got {}",
            groups.len()
        );
        let group = groups.values().next().context("empty quantization group")?;
        exact_keys(
            group,
            &[
                "format",
                "input_activations",
                "output_activations",
                "targets",
                "weights",
            ],
            "quantization config group",
        )?;
        equal(group, "format", "float-quantized".into())?;
        ensure!(
            group.get("output_activations").is_none_or(Value::is_null),
            "unsupported quantization output_activations"
        );
        equal(group, "targets", serde_json::json!(["Linear"]))?;
        let weights = group
            .get("weights")
            .context("quantization weights missing")?;
        exact_keys(
            weights,
            &[
                "actorder",
                "block_structure",
                "dynamic",
                "group_size",
                "num_bits",
                "observer",
                "observer_kwargs",
                "scale_dtype",
                "strategy",
                "symmetric",
                "type",
                "zp_dtype",
            ],
            "quantization weights",
        )?;
        equal(weights, "num_bits", 8.into())?;
        equal(weights, "type", "float".into())?;
        equal(weights, "strategy", "channel".into())?;
        equal(weights, "symmetric", true.into())?;
        equal(weights, "dynamic", false.into())?;
        equal(weights, "observer", "memoryless_minmax".into())?;
        for key in [
            "actorder",
            "block_structure",
            "group_size",
            "scale_dtype",
            "zp_dtype",
        ] {
            ensure!(
                weights.get(key).is_none_or(Value::is_null),
                "unsupported quantization weights {key}"
            );
        }
        ensure!(
            weights
                .get("observer_kwargs")
                .is_none_or(|value| value == &serde_json::json!({})),
            "unsupported quantization weights observer_kwargs"
        );
        let activations = group
            .get("input_activations")
            .context("quantization input_activations missing")?;
        exact_keys(
            activations,
            &[
                "actorder",
                "block_structure",
                "dynamic",
                "group_size",
                "num_bits",
                "observer",
                "observer_kwargs",
                "scale_dtype",
                "strategy",
                "symmetric",
                "type",
                "zp_dtype",
            ],
            "quantization input_activations",
        )?;
        equal(activations, "num_bits", 8.into())?;
        equal(activations, "type", "float".into())?;
        equal(activations, "strategy", "token".into())?;
        equal(activations, "symmetric", true.into())?;
        equal(activations, "dynamic", true.into())?;
        for key in [
            "actorder",
            "block_structure",
            "group_size",
            "observer",
            "scale_dtype",
            "zp_dtype",
        ] {
            ensure!(
                activations.get(key).is_none_or(Value::is_null),
                "unsupported quantization input_activations {key}"
            );
        }
        ensure!(
            activations
                .get("observer_kwargs")
                .is_none_or(|value| value == &serde_json::json!({})),
            "unsupported quantization input_activations observer_kwargs"
        );
        Ok(Self::Fp8W8a16)
    }

    /// The published ignore recipe: every tensor that stays in its stored dtype.
    fn expected_ignore(spec: &ModelSpec) -> Result<Vec<String>> {
        let vision = spec
            .vision
            .as_ref()
            .context("quantized checkpoints need the vision tower")?;
        let mut names = vec!["lm_head".to_owned()];
        for (layer, plan) in spec.layers.iter().enumerate() {
            let prefix = format!("model.language_model.layers.{layer}");
            if plan.mixer == Mixer::Gdn {
                names.push(format!("{prefix}.linear_attn"));
                for child in [
                    "in_proj_a",
                    "in_proj_b",
                    "in_proj_qkv",
                    "in_proj_z",
                    "norm",
                    "out_proj",
                ] {
                    names.push(format!("{prefix}.linear_attn.{child}"));
                }
            }
            for suffix in [
                "mlp.gate",
                "mlp.shared_expert.down_proj",
                "mlp.shared_expert.up_proj",
                "mlp.shared_expert.gate_proj",
                "mlp.shared_expert_gate",
            ] {
                names.push(format!("{prefix}.{suffix}"));
            }
        }
        names.push("model.merger.mlp.0.linear_1".to_owned());
        names.push("model.merger.mlp.0.linear_2".to_owned());
        for suffix in [
            "linear_1",
            "linear_2",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.q_proj",
            "self_attn.out_proj",
        ] {
            names.push(format!("model.vision_tower.vit_merger.{suffix}"));
        }
        for layer in 0..vision.depth {
            for suffix in [
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.q_proj",
                "self_attn.out_proj",
                "mlp.fc1",
                "mlp.fc2",
            ] {
                names.push(format!(
                    "model.vision_tower.encoder.layers.{layer}.{suffix}"
                ));
            }
        }
        names.sort_unstable();
        Ok(names)
    }

    /// Requires the published ignore list exactly, so an unexpected quantized role errors.
    pub(super) fn check_ignore(&self, root: &Value, spec: &ModelSpec) -> Result<()> {
        if *self == Self::Bf16 {
            return Ok(());
        }
        let quant = root
            .get("quantization_config")
            .context("quantization_config missing")?;
        let ignore = quant
            .get("ignore")
            .and_then(Value::as_array)
            .context("quantization ignore missing")?;
        let mut actual = Vec::with_capacity(ignore.len());
        for entry in ignore {
            actual.push(
                entry
                    .as_str()
                    .context("quantization ignore entry is not a string")?
                    .to_owned(),
            );
        }
        actual.sort_unstable();
        let expected = Self::expected_ignore(spec)?;
        if let Some(entry) = expected
            .iter()
            .find(|entry| actual.binary_search(entry).is_err())
        {
            bail!("quantization ignore missing {entry}");
        }
        if let Some(entry) = actual
            .iter()
            .find(|entry| expected.binary_search(entry).is_err())
        {
            bail!("quantization ignore has unexpected entry {entry}");
        }
        ensure!(
            actual.len() == expected.len(),
            "quantization ignore repeats an entry"
        );
        Ok(())
    }
}
pub(super) fn eos(v: &Value, vocab: u32) -> Result<Vec<u32>> {
    let values = match v {
        Value::Array(a) => a.clone(),
        Value::Number(_) => vec![v.clone()],
        _ => bail!("EOS must be an integer or array"),
    };
    let mut out = Vec::new();
    for value in values {
        let n = value.as_u64().context("EOS must be unsigned integer")?;
        ensure!(n < u64::from(vocab), "EOS outside vocabulary");
        out.push(n as u32);
    }
    out.sort_unstable();
    out.dedup();
    ensure!(!out.is_empty(), "empty EOS set");
    Ok(out)
}

impl LinearFormat {
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn for_mixer(self, mixer: Mixer) -> Self {
        match (self, mixer) {
            (Self::Fp8E4m3Channel, Mixer::Gdn) => Self::Bf16,
            _ => self,
        }
    }

    pub fn fp8_layout(self) -> Option<crate::numerics::fp8::Fp8ScaleLayout> {
        match self {
            Self::Bf16 | Self::NvFp4 => None,
            Self::Fp8E4m3Block { block, scale_dtype } => {
                Some(crate::numerics::fp8::Fp8ScaleLayout::Block(
                    crate::numerics::fp8::Fp8BlockScale::new(block, scale_dtype)
                        .expect("invalid FP8 block layout"),
                ))
            }
            Self::Fp8E4m3Channel => Some(crate::numerics::fp8::Fp8ScaleLayout::PerChannel),
        }
    }
}
