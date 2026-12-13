//! Text, Qwen, MiniCPM, and shared manifest-assembly builders.
use super::{
    ExpectedTensor, LoadPolicy, TensorEntry, TensorManifest, TensorScope, nvfp4_projection,
    opened_shard, projection, projection_scoped, put, split_layer_role,
};
use crate::format::checkpoint::MappedCheckpoint;
use anyhow::{Context, Result, bail, ensure};
use safetensors::Dtype;
use std::collections::BTreeMap;

impl MappedCheckpoint {
    pub(crate) fn text_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        use crate::model_spec::Architecture;
        let global_prefix = match spec.architecture {
            Architecture::Flint
            | Architecture::Clover
            | Architecture::Qwen3
            | Architecture::Llama => "model",
            Architecture::Qwen35Text | Architecture::MiniCpmV47 | Architecture::Qwen3Vl => {
                "model.language_model"
            }
            Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::DeepseekV41
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::DiffusionGemma => {
                unreachable!("architecture has a dedicated manifest path")
            }
        };
        Self::text_entries_under(spec, expected, global_prefix, false)
    }

    /// [`Self::text_entries`] with the tensors stored under `global_prefix`. `tied` is a model
    /// whose output embedding is its input embedding: no `lm_head` is stored.
    pub(crate) fn text_entries_under(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
        global_prefix: &str,
        tied: bool,
    ) -> Result<()> {
        use crate::model_spec::Architecture;
        use crate::model_spec::Mixer;
        let hidden = spec.hidden as usize;
        let vocab = spec.vocab as usize;
        let head_dim = spec.head_dim as usize;
        let q_width = spec.q_width as usize;
        let kv_width = spec.kv_heads as usize * head_dim;
        let fp8 = spec.linear_format.fp8_layout();
        let dense_fp8 = fp8.filter(|layout| layout.block_scale().is_some());
        let nvfp4 = spec.linear_format == crate::model_spec::LinearFormat::NvFp4;
        put(
            expected,
            format!("{global_prefix}.embed_tokens.weight"),
            Dtype::BF16,
            vec![vocab, hidden],
            TensorScope::Text,
        );
        if !tied && nvfp4 {
            nvfp4_projection(expected, "lm_head".to_owned(), vocab, hidden)?;
        } else if !tied {
            put(
                expected,
                "lm_head.weight".to_owned(),
                Dtype::BF16,
                vec![vocab, hidden],
                TensorScope::Text,
            );
        }
        put(
            expected,
            format!("{global_prefix}.norm.weight"),
            Dtype::BF16,
            vec![hidden],
            TensorScope::Text,
        );
        for (i, layer) in spec.layers.iter().enumerate() {
            let p = format!("{global_prefix}.layers.{i}");
            for name in ["input_layernorm", "post_attention_layernorm"] {
                put(
                    expected,
                    format!("{p}.{name}.weight"),
                    Dtype::BF16,
                    vec![hidden],
                    TensorScope::Text,
                );
            }
            match layer.ffn {
                crate::model_spec::FfnKind::Moe => {
                    let moe = spec
                        .moe
                        .as_ref()
                        .context("MoE layer has no global MoE geometry")?;
                    let experts = moe.experts as usize;
                    let expert_i = moe.expert_intermediate as usize;
                    let shared_i = moe.shared_intermediate as usize;
                    put(
                        expected,
                        format!("{p}.mlp.gate.weight"),
                        Dtype::BF16,
                        vec![experts, hidden],
                        TensorScope::Text,
                    );
                    if spec.expert_format == Some(crate::model_spec::ExpertFormat::Fp8W8a16) {
                        for expert in 0..experts {
                            for (role, n, k) in [
                                ("gate_proj", expert_i, hidden),
                                ("up_proj", expert_i, hidden),
                                ("down_proj", hidden, expert_i),
                            ] {
                                projection(
                                    expected,
                                    format!("{p}.mlp.experts.{expert}.{role}"),
                                    n,
                                    k,
                                    Some(crate::numerics::fp8::Fp8ScaleLayout::PerChannel),
                                );
                            }
                        }
                    } else if spec.expert_format
                        == Some(crate::model_spec::ExpertFormat::Bf16Separate)
                    {
                        for expert in 0..experts {
                            for (role, n, k) in [
                                ("gate_proj", expert_i, hidden),
                                ("up_proj", expert_i, hidden),
                                ("down_proj", hidden, expert_i),
                            ] {
                                put(
                                    expected,
                                    format!("{p}.mlp.experts.{expert}.{role}.weight"),
                                    Dtype::BF16,
                                    vec![n, k],
                                    TensorScope::Text,
                                );
                            }
                        }
                    } else {
                        put(
                            expected,
                            format!("{p}.mlp.experts.gate_up_proj"),
                            Dtype::BF16,
                            vec![experts, 2 * expert_i, hidden],
                            TensorScope::Text,
                        );
                        put(
                            expected,
                            format!("{p}.mlp.experts.down_proj"),
                            Dtype::BF16,
                            vec![experts, hidden, expert_i],
                            TensorScope::Text,
                        );
                    }
                    put(
                        expected,
                        format!("{p}.mlp.shared_expert.gate_proj.weight"),
                        Dtype::BF16,
                        vec![shared_i, hidden],
                        TensorScope::Text,
                    );
                    put(
                        expected,
                        format!("{p}.mlp.shared_expert.up_proj.weight"),
                        Dtype::BF16,
                        vec![shared_i, hidden],
                        TensorScope::Text,
                    );
                    put(
                        expected,
                        format!("{p}.mlp.shared_expert.down_proj.weight"),
                        Dtype::BF16,
                        vec![hidden, shared_i],
                        TensorScope::Text,
                    );
                    if moe.shared_gate {
                        put(
                            expected,
                            format!("{p}.mlp.shared_expert_gate.weight"),
                            Dtype::BF16,
                            vec![1, hidden],
                            TensorScope::Text,
                        );
                    }
                }
                crate::model_spec::FfnKind::Dense => {
                    let intermediate = spec.intermediate as usize;
                    for (role, n, k) in [
                        ("gate_proj", intermediate, hidden),
                        ("up_proj", intermediate, hidden),
                        ("down_proj", hidden, intermediate),
                    ] {
                        let base = format!("{p}.mlp.{role}");
                        if nvfp4 {
                            nvfp4_projection(expected, base, n, k)?;
                        } else {
                            projection(expected, base, n, k, dense_fp8);
                        }
                    }
                }
            }
            match layer.mixer {
                Mixer::FullAttention => {
                    let q_out = match spec.architecture {
                        Architecture::Flint
                        | Architecture::Qwen3
                        | Architecture::Qwen3Vl
                        | Architecture::Llama => q_width,
                        Architecture::Qwen35Text
                        | Architecture::Clover
                        | Architecture::MiniCpmV47 => 2 * q_width,
                        Architecture::Glm5Next
                        | Architecture::LoopVl
                        | Architecture::Gemma4
                        | Architecture::EmbeddingGemma2
                        | Architecture::DiffusionGemma => {
                            unreachable!("architecture has a dedicated manifest path")
                        }
                        Architecture::DeepseekV41 => {
                            unreachable!("DeepSeek-V4.1 has a dedicated manifest path")
                        }
                    };
                    for (role, n, k) in [
                        ("q_proj", q_out, hidden),
                        ("k_proj", kv_width, hidden),
                        ("v_proj", kv_width, hidden),
                        ("o_proj", hidden, q_width),
                    ] {
                        let base = format!("{p}.self_attn.{role}");
                        if nvfp4 {
                            nvfp4_projection(expected, base, n, k)?;
                        } else {
                            projection(expected, base, n, k, fp8);
                        }
                    }
                    if spec.architecture != Architecture::Llama {
                        for name in ["q_norm", "k_norm"] {
                            put(
                                expected,
                                format!("{p}.self_attn.{name}.weight"),
                                Dtype::BF16,
                                vec![head_dim],
                                TensorScope::Text,
                            );
                        }
                    }
                    if spec.architecture == Architecture::Flint {
                        put(
                            expected,
                            format!("{p}.self_attn.softmax_offset"),
                            Dtype::BF16,
                            vec![spec.q_heads as usize],
                            TensorScope::Text,
                        );
                    }
                }
                Mixer::Gdn => {
                    let g = spec.gdn.as_ref().context("GDN geometry missing")?;
                    let key_dim = g.key_heads as usize * g.key_head_dim as usize;
                    let value_heads = g.value_heads as usize;
                    let value_dim = value_heads * g.value_head_dim as usize;
                    let conv_dim = 2 * key_dim + value_dim;
                    for (role, n, k) in [
                        ("in_proj_qkv", conv_dim, hidden),
                        ("in_proj_z", value_dim, hidden),
                        ("out_proj", hidden, value_dim),
                    ] {
                        let base = format!("{p}.linear_attn.{role}");
                        if nvfp4 {
                            nvfp4_projection(expected, base, n, k)?;
                        } else {
                            projection(expected, base, n, k, dense_fp8);
                        }
                    }
                    for name in ["in_proj_a", "in_proj_b"] {
                        put(
                            expected,
                            format!("{p}.linear_attn.{name}.weight"),
                            Dtype::BF16,
                            vec![value_heads, hidden],
                            TensorScope::Text,
                        );
                    }
                    put(
                        expected,
                        format!("{p}.linear_attn.conv1d.weight"),
                        Dtype::BF16,
                        vec![conv_dim, 1, g.conv_kernel as usize],
                        TensorScope::Text,
                    );
                    if spec.architecture == Architecture::Clover {
                        put(
                            expected,
                            format!("{p}.linear_attn.conv_right_weight"),
                            Dtype::BF16,
                            vec![conv_dim, 1, g.conv_kernel as usize - 1],
                            TensorScope::Text,
                        );
                        for name in [
                            "bd_softmax_logit_scale",
                            "bd_softmax_history_bias",
                            "bd_softmax_history_c",
                        ] {
                            put(
                                expected,
                                format!("{p}.linear_attn.{name}"),
                                Dtype::BF16,
                                vec![value_heads],
                                TensorScope::Text,
                            );
                        }
                    }
                    put(
                        expected,
                        format!("{p}.linear_attn.norm.weight"),
                        Dtype::BF16,
                        vec![g.value_head_dim as usize],
                        TensorScope::Text,
                    );
                    for name in ["A_log", "dt_bias"] {
                        put(
                            expected,
                            format!("{p}.linear_attn.{name}"),
                            Dtype::BF16,
                            vec![value_heads],
                            TensorScope::Text,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Qwen3-VL and Qwen3.5 vision tower: patch embedding, learned positions, `depth` LayerNorm blocks, the final merger
    /// (LayerNorm per patch) and one deepstack merger per tap (LayerNorm over the merged row), all BF16.
    pub(crate) fn qwen_vision_entries(
        spec: &crate::model_spec::ModelSpec,
        architecture: crate::model_spec::Architecture,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let v = spec
            .vision
            .as_ref()
            .context("Qwen vision configuration missing")?;
        v.validate(architecture)?;
        let (hidden, mlp, output) = (
            v.hidden as usize,
            v.intermediate as usize,
            v.output as usize,
        );
        let merged = hidden * (v.merge * v.merge) as usize;
        let mut add = |name: String, shape: Vec<usize>| {
            put(expected, name, Dtype::BF16, shape, TensorScope::Vision)
        };
        add(
            "model.visual.patch_embed.proj.weight".into(),
            vec![
                hidden,
                v.channels as usize,
                v.temporal_patch as usize,
                v.patch as usize,
                v.patch as usize,
            ],
        );
        add("model.visual.patch_embed.proj.bias".into(), vec![hidden]);
        add(
            "model.visual.pos_embed.weight".into(),
            vec![(v.position_side * v.position_side) as usize, hidden],
        );
        for i in 0..v.depth {
            let p = format!("model.visual.blocks.{i}");
            for (name, shape) in [
                ("attn.qkv.weight", vec![3 * hidden, hidden]),
                ("attn.qkv.bias", vec![3 * hidden]),
                ("attn.proj.weight", vec![hidden, hidden]),
                ("attn.proj.bias", vec![hidden]),
                ("mlp.linear_fc1.weight", vec![mlp, hidden]),
                ("mlp.linear_fc1.bias", vec![mlp]),
                ("mlp.linear_fc2.weight", vec![hidden, mlp]),
                ("mlp.linear_fc2.bias", vec![hidden]),
                ("norm1.weight", vec![hidden]),
                ("norm1.bias", vec![hidden]),
                ("norm2.weight", vec![hidden]),
                ("norm2.bias", vec![hidden]),
            ] {
                add(format!("{p}.{name}"), shape);
            }
        }
        let mergers = std::iter::once(("model.visual.merger".to_owned(), hidden)).chain(
            (0..v.deepstack.len())
                .map(|k| (format!("model.visual.deepstack_merger_list.{k}"), merged)),
        );
        for (p, norm) in mergers {
            add(format!("{p}.norm.weight"), vec![norm]);
            add(format!("{p}.norm.bias"), vec![norm]);
            add(format!("{p}.linear_fc1.weight"), vec![merged, merged]);
            add(format!("{p}.linear_fc1.bias"), vec![merged]);
            add(format!("{p}.linear_fc2.weight"), vec![output, merged]);
            add(format!("{p}.linear_fc2.bias"), vec![output]);
        }
        Ok(())
    }

    /// The tensors a Q38-family checkpoint of `spec` publishes, as `manifest` expects them: text,
    /// vision when `spec.vision` is set, and MTP.
    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(crate) fn qwen35_expected(
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<BTreeMap<String, ExpectedTensor>> {
        let mut expected = BTreeMap::new();
        Self::text_entries(spec, &mut expected)?;
        if spec.vision.is_some() {
            Self::qwen_vision_entries(
                spec,
                crate::model_spec::Architecture::Qwen35Text,
                &mut expected,
            )?;
        }
        Self::qwen35_mtp_entries(spec, &mut expected);
        Ok(expected)
    }

    /// Qwen3.5 MTP decoder: `mtp_layers` full-attention dense layers in the text layers' linear format, the
    /// `[hidden, 2 * hidden]` BF16 fusion projection and three BF16 RMSNorms; none when `mtp_layers` is 0.
    pub(in crate::format::checkpoint) fn qwen35_mtp_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) {
        if spec.mtp_layers == 0 {
            return;
        }
        let hidden = spec.hidden as usize;
        let head_dim = spec.head_dim as usize;
        let q_width = spec.q_width as usize;
        let kv_width = spec.kv_heads as usize * head_dim;
        let intermediate = spec.intermediate as usize;
        let fp8 = spec.linear_format.fp8_layout();
        let dense_fp8 = fp8.filter(|layout| layout.block_scale().is_some());
        let mut norm = |name: String, width: usize| {
            put(expected, name, Dtype::BF16, vec![width], TensorScope::Mtp)
        };
        for name in ["norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"] {
            norm(format!("mtp.{name}.weight"), hidden);
        }
        for i in 0..spec.mtp_layers {
            let p = format!("mtp.layers.{i}");
            for name in ["input_layernorm", "post_attention_layernorm"] {
                norm(format!("{p}.{name}.weight"), hidden);
            }
            for name in ["q_norm", "k_norm"] {
                norm(format!("{p}.self_attn.{name}.weight"), head_dim);
            }
        }
        put(
            expected,
            "mtp.fc.weight".into(),
            Dtype::BF16,
            vec![hidden, 2 * hidden],
            TensorScope::Mtp,
        );
        for i in 0..spec.mtp_layers {
            let p = format!("mtp.layers.{i}");
            for (role, n, k, layout) in [
                ("self_attn.q_proj", 2 * q_width, hidden, fp8),
                ("self_attn.k_proj", kv_width, hidden, fp8),
                ("self_attn.v_proj", kv_width, hidden, fp8),
                ("self_attn.o_proj", hidden, q_width, fp8),
                ("mlp.gate_proj", intermediate, hidden, dense_fp8),
                ("mlp.up_proj", intermediate, hidden, dense_fp8),
                ("mlp.down_proj", hidden, intermediate, dense_fp8),
            ] {
                projection_scoped(
                    expected,
                    format!("{p}.{role}"),
                    n,
                    k,
                    layout,
                    TensorScope::Mtp,
                );
            }
        }
    }

    pub(super) fn minicpm_vision_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let vision = spec
            .vision
            .as_ref()
            .context("MiniCPM vision configuration missing")?;
        vision.validate(crate::model_spec::Architecture::MiniCpmV47)?;
        let vh = vision.hidden as usize;
        let vi = vision.intermediate as usize;
        let patch = vision.patch as usize;
        // MiniCPMV4_7ViTWindowAttentionMerger windows are 2x2; the DownsampleMLP stacks two 2x2 merges.
        let window_hidden = vh * 4;
        let window_intermediate = vi * 4;
        let merged = vh * 4;
        put(
            expected,
            "model.vision_tower.embeddings.patch_embedding.weight".into(),
            Dtype::BF16,
            vec![vh, vision.channels as usize, patch, patch],
            TensorScope::Vision,
        );
        put(
            expected,
            "model.vision_tower.embeddings.patch_embedding.bias".into(),
            Dtype::BF16,
            vec![vh],
            TensorScope::Vision,
        );
        put(
            expected,
            "model.vision_tower.embeddings.position_embedding.weight".into(),
            Dtype::BF16,
            vec![(vision.position_side as usize).pow(2), vh],
            TensorScope::Vision,
        );
        for name in ["post_layernorm.weight", "post_layernorm.bias"] {
            put(
                expected,
                format!("model.vision_tower.{name}"),
                Dtype::BF16,
                vec![vh],
                TensorScope::Vision,
            );
        }
        for i in 0..vision.depth as usize {
            let p = format!("model.vision_tower.encoder.layers.{i}");
            for name in ["layer_norm1", "layer_norm2"] {
                for suffix in ["weight", "bias"] {
                    put(
                        expected,
                        format!("{p}.{name}.{suffix}"),
                        Dtype::BF16,
                        vec![vh],
                        TensorScope::Vision,
                    );
                }
            }
            for (name, shape) in [
                ("mlp.fc1.weight", vec![vi, vh]),
                ("mlp.fc1.bias", vec![vi]),
                ("mlp.fc2.weight", vec![vh, vi]),
                ("mlp.fc2.bias", vec![vh]),
            ] {
                put(
                    expected,
                    format!("{p}.{name}"),
                    Dtype::BF16,
                    shape,
                    TensorScope::Vision,
                );
            }
            for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                for (suffix, shape) in [("weight", vec![vh, vh]), ("bias", vec![vh])] {
                    put(
                        expected,
                        format!("{p}.self_attn.{name}.{suffix}"),
                        Dtype::BF16,
                        shape,
                        TensorScope::Vision,
                    );
                }
            }
        }
        let p = "model.vision_tower.vit_merger";
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            for (suffix, shape) in [("weight", vec![vh, vh]), ("bias", vec![vh])] {
                put(
                    expected,
                    format!("{p}.self_attn.{name}.{suffix}"),
                    Dtype::BF16,
                    shape,
                    TensorScope::Vision,
                );
            }
        }
        for (name, width) in [("layer_norm1", vh), ("pre_norm", window_hidden)] {
            for suffix in ["weight", "bias"] {
                put(
                    expected,
                    format!("{p}.{name}.{suffix}"),
                    Dtype::BF16,
                    vec![width],
                    TensorScope::Vision,
                );
            }
        }
        put(
            expected,
            format!("{p}.linear_1.weight"),
            Dtype::BF16,
            vec![window_intermediate, window_hidden],
            TensorScope::Vision,
        );
        put(
            expected,
            format!("{p}.linear_1.bias"),
            Dtype::BF16,
            vec![window_intermediate],
            TensorScope::Vision,
        );
        put(
            expected,
            format!("{p}.linear_2.weight"),
            Dtype::BF16,
            vec![vh, window_intermediate],
            TensorScope::Vision,
        );
        put(
            expected,
            format!("{p}.linear_2.bias"),
            Dtype::BF16,
            vec![vh],
            TensorScope::Vision,
        );
        let p = "model.merger.mlp.0";
        for suffix in ["weight", "bias"] {
            put(
                expected,
                format!("{p}.pre_norm.{suffix}"),
                Dtype::BF16,
                vec![merged],
                TensorScope::Vision,
            );
        }
        for (name, n, k) in [
            ("linear_1.weight", merged, merged),
            ("linear_2.weight", vision.output as usize, merged),
        ] {
            put(
                expected,
                format!("{p}.{name}"),
                Dtype::BF16,
                vec![n, k],
                TensorScope::Vision,
            );
        }
        for (name, width) in [
            ("linear_1.bias", merged),
            ("linear_2.bias", vision.output as usize),
        ] {
            put(
                expected,
                format!("{p}.{name}"),
                Dtype::BF16,
                vec![width],
                TensorScope::Vision,
            );
        }
        Ok(())
    }

    pub(crate) fn assemble_manifest(
        &self,
        label: &str,
        mut expected: BTreeMap<String, ExpectedTensor>,
        policy: LoadPolicy,
        expected_bytes: usize,
        scale_suffix: Option<&str>,
    ) -> Result<TensorManifest> {
        if expected.len() != self.index.weight_map.len() {
            let missing: Vec<_> = expected
                .keys()
                .filter(|name| !self.index.weight_map.contains_key(*name))
                .take(3)
                .collect();
            let unexpected: Vec<_> = self
                .index
                .weight_map
                .keys()
                .filter(|name| !expected.contains_key(*name))
                .take(3)
                .collect();
            bail!(
                "{label} tensor count mismatch: expected={} actual={} missing={missing:?} unexpected={unexpected:?}",
                expected.len(),
                self.index.weight_map.len()
            );
        }
        let headers = self.typed_headers()?;
        let mut entries = BTreeMap::new();
        let mut resident_bytes = 0usize;
        let mut expected_bytes = expected_bytes;
        for (name, shard) in &self.index.weight_map {
            let (dtype, shape, scope) = expected
                .remove(name)
                .with_context(|| format!("unknown {label} tensor {name}"))?;
            let load = policy.selects_tensor(scope, name);
            let header = opened_shard(headers, shard, name)?;
            let (stored_dtype, t) = header.descriptor(name)?;
            let gdn_f32_override = label == "Q38"
                && dtype == Dtype::BF16
                && stored_dtype == Dtype::F32
                && (name.ends_with(".linear_attn.A_log")
                    || name.ends_with(".linear_attn.norm.weight"));
            ensure!(
                (stored_dtype == dtype || gdn_f32_override) && t.shape == shape,
                "{label} dtype/shape mismatch: {name}"
            );
            let dtype = stored_dtype;
            if load && gdn_f32_override {
                expected_bytes = expected_bytes
                    .checked_add(t.range.len() / 2)
                    .context("expected size overflow")?;
            }
            if load {
                resident_bytes = resident_bytes
                    .checked_add(t.range.len())
                    .context("resident size overflow")?;
            }
            let data_start = header.data_start as u64;
            let start = (t.range.start - header.data_start) as u64;
            let end = (t.range.end - header.data_start) as u64;
            let (layer, role) = split_layer_role(name)?;
            let scale_name = if dtype == Dtype::F8_E4M3 {
                if scale_suffix.is_none() && name.ends_with(".weight_scale") {
                    None
                } else {
                    Some(format!(
                        "{}.{}",
                        name.strip_suffix(".weight")
                            .context("invalid FP8 tensor suffix")?,
                        scale_suffix.context("FP8 tensor without scale layout")?
                    ))
                }
            } else if dtype == Dtype::U8 {
                let stem = name
                    .strip_suffix(".weight")
                    .context("invalid NVFP4 tensor suffix")?;
                Some(format!("{stem}.weight_scale"))
            } else {
                None
            };
            entries.insert(
                name.clone(),
                TensorEntry {
                    dtype,
                    shape,
                    shard: shard.clone(),
                    bytes: t.range.len(),
                    load,
                    data_start,
                    data_offsets: [start, end],
                    scope,
                    layer,
                    role,
                    scale_name,
                    quant: None,
                    swap_halves: false,
                },
            );
        }
        ensure!(
            expected.is_empty() && resident_bytes == expected_bytes,
            "{label} manifest incomplete"
        );
        Ok(TensorManifest {
            entries,
            resident_bytes,
        })
    }
}
