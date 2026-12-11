//! Multimodal, Gemma4, LoopVL, DiffusionGemma, and Haru checkpoint manifests.
use super::super::MappedCheckpoint;
use super::{
    ExpectedTensor, LoadPolicy, TensorManifest, TensorScope, opened_shard, planned_bytes, put,
    tensor_bytes,
};
use anyhow::{Context, Result, bail, ensure};
use safetensors::Dtype;
use std::collections::BTreeMap;

impl MappedCheckpoint {
    pub fn manifest(
        &self,
        spec: &crate::model_spec::ModelSpec,
        policy: LoadPolicy,
    ) -> Result<TensorManifest> {
        use crate::model_spec::Architecture;
        if spec.architecture == Architecture::LoopVl {
            ensure!(
                matches!(
                    policy,
                    LoadPolicy::TextOnly | LoadPolicy::TextWithVision | LoadPolicy::VisionOnly
                ),
                "LoopVL load policy requires text and/or vision"
            );
            let mut expected = BTreeMap::new();
            Self::loopvl_entries(&mut expected);
            let planned = expected
                .iter()
                .filter(|(name, (_, _, scope))| policy.selects_tensor(*scope, name))
                .try_fold(0usize, |sum, (_, (dtype, shape, _))| {
                    sum.checked_add(tensor_bytes(*dtype, shape)?)
                        .context("LoopVL resident size overflow")
                })?;
            return self.assemble_manifest("LoopVL", expected, policy, planned, None);
        }
        if spec.architecture == Architecture::EmbeddingGemma2 {
            let expected = self.gemma4_expected(spec)?;
            let planned = planned_bytes(&expected, policy)?;
            return self.assemble_manifest("EmbeddingGemma2", expected, policy, planned, None);
        }
        if spec.architecture == Architecture::Gemma4 {
            ensure!(
                matches!(
                    policy,
                    LoadPolicy::TextOnly
                        | LoadPolicy::TextWithVision
                        | LoadPolicy::VisionOnly
                        | LoadPolicy::AudioOnly
                ),
                "Gemma 4 load policy requires text, vision or audio"
            );
            let expected = self.gemma4_expected(spec)?;
            let planned = Self::planned_bytes(&expected, policy)?;
            return self.assemble_manifest("Gemma4", expected, policy, planned, None);
        }
        if spec.architecture == Architecture::DiffusionGemma {
            ensure!(
                policy == LoadPolicy::TextOnly,
                "DiffusionGemma text-only loading is required for DG1a"
            );
            let expected = self.diffusion_gemma_expected(spec)?;
            let planned = Self::planned_bytes(&expected, policy)?;
            return self.assemble_manifest("DiffusionGemma", expected, policy, planned, None);
        }
        if spec.architecture == Architecture::Glm5Next {
            let mut expected = BTreeMap::new();
            Self::glm5_next_entries(spec, &mut expected)?;
            let headers = self.typed_headers()?;
            let mut vision_count = 0usize;
            let mut vision_bytes = 0usize;
            for (name, shard) in self
                .index
                .weight_map
                .iter()
                .filter(|(name, _)| name.starts_with("model.visual."))
            {
                let (dtype, tensor) = opened_shard(headers, shard, name)?.descriptor(name)?;
                put(
                    &mut expected,
                    name.clone(),
                    dtype,
                    tensor.shape.clone(),
                    TensorScope::Vision,
                );
                vision_count += 1;
                vision_bytes = vision_bytes
                    .checked_add(tensor.range.len())
                    .context("vision payload size overflow")?;
            }
            ensure!(
                vision_count == 347 && vision_bytes == 1_127_254_016,
                "GLM-5.3 vision scope mismatch: tensors={vision_count} bytes={vision_bytes}"
            );
            let planned = planned_bytes(&expected, policy)?;
            return self.assemble_manifest(
                "GLM53",
                expected,
                policy,
                planned,
                spec.linear_format
                    .fp8_layout()
                    .map(|layout| layout.scale_suffix()),
            );
        }
        if spec.architecture == Architecture::DeepseekV41 {
            let mut expected = BTreeMap::new();
            Self::deepseek_v41_entries(spec, &mut expected)?;
            let planned = planned_bytes(&expected, policy)?;
            return self.assemble_manifest("DeepSeek41", expected, policy, planned, Some("scale"));
        }
        // Haru: the backbone is stored under `lm.` with a tied output embedding; every other
        // tensor is the audio side and stays in the file under the text load policy.
        if spec.architecture == Architecture::Qwen35Text
            && self.index.weight_map.contains_key("lm.embed_tokens.weight")
        {
            let mut expected = BTreeMap::new();
            Self::text_entries_under(spec, &mut expected, "lm", true)?;
            let headers = self.typed_headers()?;
            for (name, shard) in &self.index.weight_map {
                if name.starts_with("lm.") {
                    continue;
                }
                let (dtype, tensor) = opened_shard(headers, shard, name)?.descriptor(name)?;
                put(
                    &mut expected,
                    name.clone(),
                    dtype,
                    tensor.shape.clone(),
                    TensorScope::Audio,
                );
            }
            let planned = planned_bytes(&expected, policy)?;
            return self.assemble_manifest("Haru", expected, policy, planned, None);
        }
        let label = match spec.architecture {
            Architecture::Qwen3 => "Qwen3",
            Architecture::Qwen35Text => "Q38",
            Architecture::MiniCpmV47 => "MiniCPM",
            Architecture::Flint => "Flint",
            Architecture::Clover => "Clover",
            Architecture::Qwen3Vl => "Qwen3-VL",
            Architecture::Llama => "Llama",
            Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2 => {
                bail!("checkpoint manifest requires a Qwen3.5-family spec")
            }
            Architecture::DeepseekV41 | Architecture::DiffusionGemma => {
                unreachable!("architecture has a dedicated manifest path")
            }
        };
        let mut expected = BTreeMap::new();
        Self::text_entries(spec, &mut expected)?;
        match spec.architecture {
            Architecture::Qwen35Text => {
                if policy.selects(TensorScope::Vision) {
                    ensure!(
                        spec.vision.is_some(),
                        "vision load policy requires vision configuration"
                    );
                }
                if spec.vision.is_some() {
                    Self::qwen_vision_entries(spec, Architecture::Qwen35Text, &mut expected)?;
                }
                Self::qwen35_mtp_entries(spec, &mut expected);
            }
            Architecture::MiniCpmV47 => Self::minicpm_vision_entries(spec, &mut expected)?,
            Architecture::Qwen3Vl => {
                Self::qwen_vision_entries(spec, Architecture::Qwen3Vl, &mut expected)?
            }
            Architecture::Flint
            | Architecture::Clover
            | Architecture::Qwen3
            | Architecture::Llama => {}
            Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::DiffusionGemma => unreachable!(),
            Architecture::DeepseekV41 => {
                unreachable!("DeepSeek-V4.1 has a dedicated manifest path")
            }
        }
        if policy.selects(TensorScope::Mtp)
            && !expected
                .values()
                .any(|(_, _, scope)| *scope == TensorScope::Mtp)
        {
            bail!("{label} checkpoint has no MTP component");
        }
        let planned = planned_bytes(&expected, policy)?;
        self.assemble_manifest(
            label,
            expected,
            policy,
            planned,
            spec.linear_format
                .fp8_layout()
                .map(|layout| layout.scale_suffix()),
        )
    }

    pub(crate) fn loopvl_entries(expected: &mut BTreeMap<String, ExpectedTensor>) {
        use TensorScope::{Text, Vision};
        let mut add = |name: String, shape: Vec<usize>, dtype, scope| {
            put(expected, name, dtype, shape, scope)
        };
        for stack in ["L", "H"] {
            for layer in 0..16 {
                let p = format!("language_model.model.{stack}_module.layers.{layer}");
                for role in ["q", "k", "v", "o", "gate"] {
                    add(
                        format!("{p}.self_attn.{role}_proj.weight"),
                        vec![1536, 1536],
                        Dtype::BF16,
                        Text,
                    );
                }
                for role in ["gate", "up"] {
                    add(
                        format!("{p}.mlp.{role}_proj.weight"),
                        vec![4096, 1536],
                        Dtype::BF16,
                        Text,
                    );
                }
                add(
                    format!("{p}.mlp.down_proj.weight"),
                    vec![1536, 4096],
                    Dtype::BF16,
                    Text,
                );
            }
        }
        for (name, shape) in [
            (
                "language_model.model.embed_tokens.weight",
                vec![65536, 1536],
            ),
            ("language_model.lm_head.weight", vec![65536, 1536]),
            ("language_model.model.z_L_init", vec![1536]),
        ] {
            add(name.into(), shape, Dtype::BF16, Text);
        }
        for (name, shape) in [
            ("language_model.model.visual_anchor.raw_alpha", vec![2]),
            ("language_model.model.visual_gate.out_proj.bias", vec![1]),
            (
                "language_model.model.visual_gate.out_proj.weight",
                vec![1, 256],
            ),
            (
                "language_model.model.visual_gate.query_proj.weight",
                vec![256, 1536],
            ),
            (
                "language_model.model.visual_gate.visual_proj.weight",
                vec![256, 1536],
            ),
            ("projector.fc1.weight", vec![1536, 1024]),
            ("projector.fc1.bias", vec![1536]),
            ("projector.fc2.weight", vec![1536, 1536]),
            ("projector.fc2.bias", vec![1536]),
            ("projector.visual_embedding_scale", vec![]),
        ] {
            add(name.into(), shape, Dtype::F32, Vision);
        }
        for layer in 0..28 {
            let p = format!("vision_encoder.model.encoder.layers.{layer}");
            for (role, shape) in [
                ("input_layernorm.weight", vec![1024]),
                ("post_attention_layernorm.weight", vec![1024]),
                ("self_attn.q_norm.weight", vec![128]),
                ("self_attn.k_norm.weight", vec![128]),
                ("self_attn.q_proj.weight", vec![2048, 1024]),
                ("self_attn.k_proj.weight", vec![1024, 1024]),
                ("self_attn.v_proj.weight", vec![1024, 1024]),
                ("self_attn.o_proj.weight", vec![1024, 2048]),
                ("mlp.gate_proj.weight", vec![3072, 1024]),
                ("mlp.up_proj.weight", vec![3072, 1024]),
                ("mlp.down_proj.weight", vec![1024, 3072]),
            ] {
                add(format!("{p}.{role}"), shape, Dtype::BF16, Vision);
            }
        }
        for (name, shape) in [
            ("embeddings.patch_embedding.weight", vec![1024, 3, 14, 14]),
            ("embeddings.patch_embedding.bias", vec![1024]),
            ("encoder.norm.weight", vec![1024]),
        ] {
            add(
                format!("vision_encoder.model.{name}"),
                shape,
                Dtype::BF16,
                Vision,
            );
        }
    }

    pub(in super::super) fn gemma4_expected(
        &self,
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<BTreeMap<String, ExpectedTensor>> {
        let mut expected = BTreeMap::new();
        Self::gemma4_entries(spec, &mut expected)?;
        if let Some(vision) = &spec.vision {
            if vision.unified.is_some() {
                Self::unified_vision_entries(vision, &mut expected)?;
            } else {
                let (tower, projection) =
                    if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                        ("vision_tower", "embed_vision.embedding_projection.weight")
                    } else {
                        (
                            "model.vision_tower",
                            "model.embed_vision.embedding_projection.weight",
                        )
                    };
                Self::axial_vision_entries(vision, tower, projection, &mut expected)?;
            }
        }
        Self::audio_entries(spec, &mut expected)?;
        let headers = self.typed_headers()?;
        for (name, shard) in &self.index.weight_map {
            let scope = if spec.vision.is_none()
                && (name.starts_with("model.vision_tower.")
                    || name.starts_with("model.embed_vision.")
                    || name.starts_with("model.vision_embedder.")
                    || name.starts_with("vision_tower.")
                    || name.starts_with("embed_vision."))
            {
                TensorScope::Vision
            } else if spec.audio.is_none()
                && (name.starts_with("model.audio_tower.")
                    || name.starts_with("model.embed_audio.")
                    || name.starts_with("audio_tower.")
                    || name.starts_with("embed_audio."))
            {
                TensorScope::Audio
            } else {
                continue;
            };
            let (dtype, tensor) = opened_shard(headers, shard, name)?.descriptor(name)?;
            put(
                &mut expected,
                name.clone(),
                dtype,
                tensor.shape.clone(),
                scope,
            );
        }
        Ok(expected)
    }

    fn audio_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let Some(audio) = &spec.audio else {
            return Ok(());
        };
        let a = match audio {
            crate::model_spec::AudioConfig::Raw(a) => {
                put(
                    expected,
                    "model.embed_audio.embedding_projection.weight".into(),
                    Dtype::BF16,
                    vec![a.output as usize, a.frame as usize],
                    TensorScope::Audio,
                );
                return Ok(());
            }
            crate::model_spec::AudioConfig::Encoder(a) => a,
        };
        let h = a.hidden as usize;
        let mut add = |name, shape| put(expected, name, Dtype::BF16, shape, TensorScope::Audio);
        let p = if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            "audio_tower"
        } else {
            "model.audio_tower"
        };
        let [c0, c1] = a.subsample_channels.map(|n| n as usize);
        for (i, input, output) in [(0, 1, c0), (1, c0, c1)] {
            add(
                format!("{p}.subsample_conv_projection.layer{i}.conv.weight"),
                vec![output, input, 3, 3],
            );
            add(
                format!("{p}.subsample_conv_projection.layer{i}.norm.weight"),
                vec![output],
            );
        }
        add(
            format!("{p}.subsample_conv_projection.input_proj_linear.weight"),
            vec![h, 32 * c1],
        );
        add(
            format!("{p}.output_proj.weight"),
            vec![a.output as usize, h],
        );
        add(format!("{p}.output_proj.bias"), vec![a.output as usize]);
        add(
            if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                "embed_audio.embedding_projection.weight".into()
            } else {
                "model.embed_audio.embedding_projection.weight".into()
            },
            vec![spec.hidden as usize, a.output as usize],
        );
        for layer in 0..a.layers {
            let p = format!("{p}.layers.{layer}");
            for (name, shape) in [
                ("feed_forward1.ffw_layer_1", vec![4 * h, h]),
                ("feed_forward1.ffw_layer_2", vec![h, 4 * h]),
                ("feed_forward2.ffw_layer_1", vec![4 * h, h]),
                ("feed_forward2.ffw_layer_2", vec![h, 4 * h]),
                ("self_attn.q_proj", vec![h, h]),
                ("self_attn.k_proj", vec![h, h]),
                ("self_attn.v_proj", vec![h, h]),
                ("self_attn.post", vec![h, h]),
                ("lconv1d.linear_start", vec![2 * h, h]),
                ("lconv1d.linear_end", vec![h, h]),
            ] {
                add(format!("{p}.{name}.linear.weight"), shape);
                for bound in ["input_min", "input_max", "output_min", "output_max"] {
                    add(format!("{p}.{name}.{bound}"), vec![]);
                }
            }
            for name in [
                "feed_forward1.pre_layer_norm",
                "feed_forward1.post_layer_norm",
                "feed_forward2.pre_layer_norm",
                "feed_forward2.post_layer_norm",
                "lconv1d.pre_layer_norm",
                "lconv1d.conv_norm",
                "norm_pre_attn",
                "norm_post_attn",
                "norm_out",
            ] {
                add(format!("{p}.{name}.weight"), vec![h]);
            }
            add(format!("{p}.self_attn.relative_k_proj.weight"), vec![h, h]);
            add(
                format!("{p}.self_attn.per_dim_scale"),
                vec![h / a.heads as usize],
            );
            add(
                format!("{p}.lconv1d.depthwise_conv1d.weight"),
                vec![h, 1, a.conv_kernel as usize],
            );
        }
        Ok(())
    }

    pub(in super::super) fn unified_vision_entries(
        vision: &crate::model_spec::VisionConfig,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        vision.validate(crate::model_spec::Architecture::Gemma4)?;
        ensure!(
            vision.unified.is_some(),
            "unified vision configuration missing"
        );
        let h = vision.hidden as usize;
        let patch = vision.patch_elements(crate::model_spec::Architecture::Gemma4)?;
        let mut add = |name: &str, shape: Vec<usize>| {
            put(
                expected,
                name.into(),
                Dtype::BF16,
                shape,
                TensorScope::Vision,
            );
        };
        for (name, shape) in [
            ("model.vision_embedder.patch_dense.weight", vec![h, patch]),
            ("model.vision_embedder.patch_dense.bias", vec![h]),
            (
                "model.vision_embedder.pos_embedding",
                vec![vision.position_side as usize, 2, h],
            ),
            (
                "model.embed_vision.embedding_projection.weight",
                vec![vision.output as usize, h],
            ),
        ] {
            add(name, shape);
        }
        for (name, width) in [("patch_ln1", patch), ("patch_ln2", h), ("pos_norm", h)] {
            for suffix in ["weight", "bias"] {
                add(
                    &format!("model.vision_embedder.{name}.{suffix}"),
                    vec![width],
                );
            }
        }
        Ok(())
    }

    pub(crate) fn axial_vision_entries(
        vision: &crate::model_spec::VisionConfig,
        tower_prefix: &str,
        projection_name: &str,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        vision.validate(crate::model_spec::Architecture::Gemma4)?;
        let axial = vision
            .axial
            .as_ref()
            .context("axial vision configuration missing")?;
        let h = vision.hidden as usize;
        let d = axial.head_dim as usize;
        let i = vision.intermediate as usize;
        let mut add = |name: String, shape: Vec<usize>| {
            put(expected, name, Dtype::BF16, shape, TensorScope::Vision);
        };
        for (name, shape) in [
            (
                format!("{tower_prefix}.patch_embedder.input_proj.weight"),
                vec![
                    h,
                    vision.patch_elements(crate::model_spec::Architecture::Gemma4)?,
                ],
            ),
            (
                format!("{tower_prefix}.patch_embedder.position_embedding_table"),
                vec![2, vision.position_side as usize, h],
            ),
            (projection_name.to_owned(), vec![vision.output as usize, h]),
        ] {
            add(name, shape);
        }
        if axial.standardize {
            for name in ["std_bias", "std_scale"] {
                add(format!("{tower_prefix}.{name}"), vec![h]);
            }
        }
        for layer in 0..vision.depth {
            let prefix = format!("{tower_prefix}.encoder.layers.{layer}");
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                add(format!("{prefix}.{name}.weight"), vec![h]);
            }
            for name in ["q_norm", "k_norm"] {
                add(format!("{prefix}.self_attn.{name}.weight"), vec![d]);
            }
            for (name, shape) in [
                ("self_attn.q_proj", vec![h, h]),
                ("self_attn.k_proj", vec![h, h]),
                ("self_attn.v_proj", vec![h, h]),
                ("self_attn.o_proj", vec![h, h]),
                ("mlp.gate_proj", vec![i, h]),
                ("mlp.up_proj", vec![i, h]),
                ("mlp.down_proj", vec![h, i]),
            ] {
                add(format!("{prefix}.{name}.linear.weight"), shape);
                if axial.clipped_linears {
                    for bound in ["input_min", "input_max", "output_min", "output_max"] {
                        add(format!("{prefix}.{name}.{bound}"), vec![]);
                    }
                }
            }
        }
        Ok(())
    }

    pub(in super::super) fn planned_bytes(
        expected: &BTreeMap<String, ExpectedTensor>,
        policy: LoadPolicy,
    ) -> Result<usize> {
        expected
            .iter()
            .try_fold(0usize, |sum, (name, (dtype, shape, scope))| {
                if !policy.selects_tensor(*scope, name) {
                    return Ok(sum);
                }
                sum.checked_add(tensor_bytes(*dtype, shape)?)
                    .context("resident size overflow")
            })
    }

    pub(in super::super) fn gemma4_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let hidden = spec.hidden as usize;
        let depth = spec.layers.len();
        let ple = spec.per_layer_input.map(|width| width as usize);
        let q_heads = spec.q_heads as usize;
        let text = if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            "language_model"
        } else {
            "model.language_model"
        };
        let mut add = |name: String, shape: Vec<usize>, scope| {
            put(expected, name, Dtype::BF16, shape, scope);
        };
        add(
            format!("{text}.embed_tokens.weight"),
            vec![spec.vocab as usize, hidden],
            TensorScope::Text,
        );
        if let Some(ple) = ple {
            let module = if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                "ple."
            } else {
                ""
            };
            if spec.architecture != crate::model_spec::Architecture::EmbeddingGemma2 {
                add(
                    format!("{text}.embed_tokens_per_layer.weight"),
                    vec![spec.vocab as usize, depth * ple],
                    TensorScope::Text,
                );
            }
            for (name, shape) in [
                ("per_layer_model_projection", vec![depth * ple, hidden]),
                ("per_layer_projection_norm", vec![ple]),
            ] {
                add(
                    format!("{text}.{module}{name}.weight"),
                    shape,
                    TensorScope::Text,
                );
            }
        }
        add(
            format!("{text}.norm.weight"),
            vec![hidden],
            TensorScope::Text,
        );
        if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            add(
                format!("{text}.embedding_projection.weight"),
                vec![768, hidden],
                TensorScope::Text,
            );
        }
        for (i, layer) in spec.layers.iter().enumerate() {
            let g = layer
                .geometry
                .with_context(|| format!("Gemma 4 layer {i} has no geometry"))?;
            let (head_dim, inter) = (g.head_dim as usize, g.intermediate as usize);
            let kv_heads = g.kv_heads.unwrap_or(spec.kv_heads) as usize;
            let p = format!("{text}.layers.{i}");
            let own = if g.kv_reader {
                TensorScope::Dormant
            } else {
                TensorScope::Text
            };
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                add(
                    format!("{p}.{name}.weight"),
                    vec![hidden],
                    TensorScope::Text,
                );
            }
            if let Some(ple) = ple {
                let block = if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
                {
                    ".ple_block"
                } else {
                    ""
                };
                for (name, shape) in [
                    ("post_per_layer_input_norm", vec![hidden]),
                    ("per_layer_input_gate", vec![ple, hidden]),
                    ("per_layer_projection", vec![hidden, ple]),
                ] {
                    add(
                        format!("{p}{block}.{name}.weight"),
                        shape,
                        TensorScope::Text,
                    );
                }
            }
            add(format!("{p}.layer_scalar"), vec![1], TensorScope::Text);
            for (name, shape) in [
                ("mlp.gate_proj", vec![inter, hidden]),
                ("mlp.up_proj", vec![inter, hidden]),
                ("mlp.down_proj", vec![hidden, inter]),
                ("self_attn.q_proj", vec![q_heads * head_dim, hidden]),
                ("self_attn.o_proj", vec![hidden, q_heads * head_dim]),
            ] {
                add(format!("{p}.{name}.weight"), shape, TensorScope::Text);
            }
            add(
                format!("{p}.self_attn.q_norm.weight"),
                vec![head_dim],
                TensorScope::Text,
            );
            for (name, shape) in [
                ("self_attn.k_proj", vec![kv_heads * head_dim, hidden]),
                ("self_attn.k_norm", vec![head_dim]),
            ] {
                add(format!("{p}.{name}.weight"), shape, own);
            }
            if ple.is_some() || layer.sliding_window.is_some() {
                add(
                    format!("{p}.self_attn.v_proj.weight"),
                    vec![kv_heads * head_dim, hidden],
                    own,
                );
            }
        }
        Ok(())
    }

    pub(in super::super) fn diffusion_gemma_expected(
        &self,
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<BTreeMap<String, ExpectedTensor>> {
        let mut expected = BTreeMap::new();
        Self::diffusion_gemma_entries(spec, &mut expected)?;
        let headers = self.typed_headers()?;
        for (name, shard) in &self.index.weight_map {
            let scope = if name.starts_with("model.encoder.vision_tower.")
                || name.starts_with("model.encoder.embed_vision.")
            {
                TensorScope::Vision
            } else {
                continue;
            };
            let (dtype, tensor) = opened_shard(headers, shard, name)?.descriptor(name)?;
            put(
                &mut expected,
                name.clone(),
                dtype,
                tensor.shape.clone(),
                scope,
            );
        }
        Ok(expected)
    }

    pub(in super::super) fn diffusion_gemma_entries(
        spec: &crate::model_spec::ModelSpec,
        expected: &mut BTreeMap<String, ExpectedTensor>,
    ) -> Result<()> {
        let moe = spec
            .moe
            .as_ref()
            .context("DiffusionGemma spec is missing its MoE configuration")?;
        let hidden = spec.hidden as usize;
        let dense = spec.intermediate as usize;
        let experts = moe.experts as usize;
        let expert_i = moe.expert_intermediate as usize;
        let canvas = spec
            .canvas_length
            .context("DiffusionGemma canvas length missing from the spec")?
            as usize;
        ensure!(
            canvas > 0 && spec.vocab == 262_144,
            "DiffusionGemma manifest requires a positive canvas and the published vocabulary"
        );
        let q_heads = spec.q_heads as usize;
        let text = "model.decoder";
        let mut add = |name: String, shape: Vec<usize>, scope| {
            put(expected, name, Dtype::BF16, shape, scope);
        };
        add(
            format!("{text}.embed_tokens.weight"),
            vec![spec.vocab as usize, hidden],
            TensorScope::Text,
        );
        add(
            format!("{text}.norm.weight"),
            vec![hidden],
            TensorScope::Text,
        );
        for (name, shape) in [
            ("self_conditioning.pre_norm", vec![hidden]),
            ("self_conditioning.gate_proj", vec![dense, hidden]),
            ("self_conditioning.up_proj", vec![dense, hidden]),
            ("self_conditioning.down_proj", vec![hidden, dense]),
        ] {
            add(format!("{text}.{name}.weight"), shape, TensorScope::Text);
        }
        for (i, layer) in spec.layers.iter().enumerate() {
            let g = layer
                .geometry
                .with_context(|| format!("DiffusionGemma layer {i} has no geometry"))?;
            let head_dim = g.head_dim as usize;
            let kv_heads = g.kv_heads.unwrap_or(spec.kv_heads) as usize;
            let p = format!("{text}.layers.{i}");
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm",
                "post_feedforward_layernorm_1",
                "post_feedforward_layernorm_2",
            ] {
                add(
                    format!("{p}.{name}.weight"),
                    vec![hidden],
                    TensorScope::Text,
                );
            }
            add(format!("{p}.layer_scalar"), vec![1], TensorScope::Text);
            add(
                format!("model.encoder.language_model.layers.{i}.layer_scalar"),
                vec![1],
                TensorScope::Text,
            );
            for (name, shape) in [
                ("self_attn.q_proj", vec![q_heads * head_dim, hidden]),
                ("self_attn.o_proj", vec![hidden, q_heads * head_dim]),
                ("self_attn.q_norm", vec![head_dim]),
                ("self_attn.k_proj", vec![kv_heads * head_dim, hidden]),
                ("self_attn.k_norm", vec![head_dim]),
                ("mlp.gate_proj", vec![dense, hidden]),
                ("mlp.up_proj", vec![dense, hidden]),
                ("mlp.down_proj", vec![hidden, dense]),
                ("router.proj", vec![experts, hidden]),
            ] {
                add(format!("{p}.{name}.weight"), shape, TensorScope::Text);
            }
            for (name, shape) in [
                ("router.scale", vec![hidden]),
                ("router.per_expert_scale", vec![experts]),
                ("experts.gate_up_proj", vec![experts, 2 * expert_i, hidden]),
                ("experts.down_proj", vec![experts, hidden, expert_i]),
            ] {
                add(format!("{p}.{name}"), shape, TensorScope::Text);
            }
            if layer.sliding_window.is_some() {
                add(
                    format!("{p}.self_attn.v_proj.weight"),
                    vec![kv_heads * head_dim, hidden],
                    TensorScope::Text,
                );
            }
        }
        Ok(())
    }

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
