//! MiniMax-H3 and Magi2 checkpoint manifest builders.
use super::super::MappedCheckpoint;
use super::{
    ExpectedTensor, LoadPolicy, TensorEntry, TensorManifest, TensorScope, planned_bytes, put,
    split_layer_role,
};
use anyhow::{Context, Result, bail, ensure};
use safetensors::Dtype;
use std::collections::BTreeMap;

impl MappedCheckpoint {
    /// MiniMax-H3 transformer: F32 patch, time-embedding and output projections, BF16 elsewhere. The per-block AdaLN
    /// projections are Dormant: read once at setup into the modulation table, never part of the per-step layer set.
    pub fn minimax_h3_manifest(
        &self,
        spec: &crate::models::minimax_h3::H3Spec,
    ) -> Result<TensorManifest> {
        let label = if spec.is_hyperflow()? {
            "HyperFlow"
        } else {
            "MiniMax-H3"
        };
        let expected = minimax_h3_expected(spec)?;
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        self.assemble_manifest(label, expected, LoadPolicy::TextOnly, planned, None)
    }

    /// MAGI-2-preview transformer: F32 adapters, norms, mHC, sinks and routers, BF16 projections and experts.
    /// The raw router `expert_bias` is Dormant: the publisher's load replaces it with `expert_bias_ema`.
    pub fn magi2_preview_manifest(
        &self,
        spec: &crate::models::magi2::Magi2Spec,
    ) -> Result<TensorManifest> {
        let expected = magi2_preview_expected(spec)?;
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        self.assemble_manifest(
            "MAGI-2-preview",
            expected,
            LoadPolicy::TextOnly,
            planned,
            None,
        )
    }

    /// MiniMax-H3-Image transformer: F32 patch, time-embedding and per-step heads, BF16 elsewhere. Per-block AdaLN
    /// projections are Dormant.
    pub fn minimax_h3_image_manifest(
        &self,
        spec: &crate::models::minimax_h3::ImageSpec,
    ) -> Result<TensorManifest> {
        let expected = minimax_h3_image_expected(spec)?;
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        self.assemble_manifest(
            "MiniMax-H3-Image",
            expected,
            LoadPolicy::TextOnly,
            planned,
            None,
        )
    }

    /// MiniMax-H3 video VAE (published F32): every tensor's name and shape from `vae/config.json`. The decoder side
    /// (post_quant_conv and the ViT decoder) is Text scope, the keyframe encoder side (encoder and quant_conv) Vision
    /// scope; both load.
    pub fn minimax_h3_vae_manifest(
        &self,
        vae: &crate::models::minimax_h3::VaeSpec,
    ) -> Result<TensorManifest> {
        self.minimax_h3_vae_parts(vae, false)
    }

    /// Published F32 image VAE: a spatial post-quant convolution and one-frame decoder patches.
    pub fn minimax_h3_image_vae_manifest(
        &self,
        vae: &crate::models::minimax_h3::ImageVaeSpec,
    ) -> Result<TensorManifest> {
        self.minimax_h3_vae_parts(&vae.single_frame(), true)
    }

    fn minimax_h3_vae_parts(
        &self,
        vae: &crate::models::minimax_h3::VaeSpec,
        image: bool,
    ) -> Result<TensorManifest> {
        let mut expected = BTreeMap::new();
        let mut entry = |name: String, shape: Vec<usize>, scope: TensorScope| {
            put(&mut expected, name, Dtype::F32, shape, scope)
        };
        let (latent, dim) = (vae.latent_channels, vae.dim);
        let decoder = TensorScope::Text;
        for (name, shape) in [
            (
                "post_quant_conv.weight",
                if image {
                    vec![latent, latent, 1, 1]
                } else {
                    vec![latent, latent, 1, 1, 1]
                },
            ),
            ("post_quant_conv.bias", vec![latent]),
            ("decoder.proj_in.weight", vec![dim, latent]),
            ("decoder.proj_in.bias", vec![dim]),
            ("decoder.register_tokens", vec![1, vae.registers, dim]),
            ("decoder.norm_out.weight", vec![dim]),
            ("decoder.norm_out.bias", vec![dim]),
            ("decoder.proj_out.weight", vec![vae.patch_width(), dim]),
            ("decoder.proj_out.bias", vec![vae.patch_width()]),
        ] {
            entry(name.to_owned(), shape, decoder);
        }
        for layer in 0..vae.layers {
            let block = format!("decoder.transformer_blocks.{layer}");
            for (name, shape) in [
                ("attn.to_q.weight", vec![dim, dim]),
                ("attn.to_k.weight", vec![dim, dim]),
                ("attn.to_v.weight", vec![dim, dim]),
                ("attn.to_out.0.weight", vec![dim, dim]),
                ("ff.net.0.proj.weight", vec![2 * vae.ffn, dim]),
                ("ff.net.2.weight", vec![dim, vae.ffn]),
                ("attn.to_q.bias", vec![dim]),
                ("attn.to_k.bias", vec![dim]),
                ("attn.to_v.bias", vec![dim]),
                ("attn.to_out.0.bias", vec![dim]),
                ("ff.net.0.proj.bias", vec![2 * vae.ffn]),
                ("ff.net.2.bias", vec![dim]),
                ("norm1.weight", vec![dim]),
                ("norm2.weight", vec![dim]),
                ("scale1", vec![dim]),
                ("scale2", vec![dim]),
            ] {
                entry(format!("{block}.{name}"), shape, decoder);
            }
        }
        let encoder = TensorScope::Vision;
        let conv = |out: usize, input: usize, k: usize| vec![out, input, k, k, k];
        let first = *vae
            .block_out_channels
            .first()
            .context("empty VAE encoder")?;
        let last = *vae.block_out_channels.last().context("empty VAE encoder")?;
        entry(
            "encoder.conv_in.weight".into(),
            conv(first, vae.in_channels, 3),
            encoder,
        );
        entry("encoder.conv_in.bias".into(), vec![first], encoder);
        let mut input = first;
        for (i, &out) in vae.block_out_channels.iter().enumerate() {
            for j in 0..vae.layers_per_block {
                let resnet = format!("encoder.down_blocks.{i}.resnets.{j}");
                let channels = if j == 0 { input } else { out };
                for (name, shape) in [
                    ("norm1.weight", vec![channels]),
                    ("norm1.bias", vec![channels]),
                    ("conv1.weight", conv(out, channels, 3)),
                    ("conv1.bias", vec![out]),
                    ("norm2.weight", vec![out]),
                    ("norm2.bias", vec![out]),
                    ("conv2.weight", conv(out, out, 3)),
                    ("conv2.bias", vec![out]),
                ] {
                    entry(format!("{resnet}.{name}"), shape, encoder);
                }
                if channels != out {
                    entry(
                        format!("{resnet}.conv_shortcut.weight"),
                        conv(out, channels, 1),
                        encoder,
                    );
                    entry(format!("{resnet}.conv_shortcut.bias"), vec![out], encoder);
                }
            }
            if vae.spatial_factors[i] * vae.temporal_factors[i] > 1 {
                let down = format!("encoder.down_blocks.{i}.downsamplers.0.conv");
                entry(format!("{down}.weight"), conv(out, out, 3), encoder);
                entry(format!("{down}.bias"), vec![out], encoder);
            }
            input = out;
        }
        entry("encoder.norm_out.weight".into(), vec![last], encoder);
        entry("encoder.norm_out.bias".into(), vec![last], encoder);
        entry(
            "encoder.conv_out.weight".into(),
            conv(2 * latent, last, 3),
            encoder,
        );
        entry("encoder.conv_out.bias".into(), vec![2 * latent], encoder);
        entry(
            "quant_conv.weight".into(),
            conv(2 * latent, 2 * latent, 1),
            encoder,
        );
        entry("quant_conv.bias".into(), vec![2 * latent], encoder);
        let planned = planned_bytes(&expected, LoadPolicy::TextWithVision)?;
        self.assemble_manifest(
            if image {
                "MiniMax-H3-Image VAE"
            } else {
                "MiniMax-H3 video VAE"
            },
            expected,
            LoadPolicy::TextWithVision,
            planned,
            None,
        )
    }

    /// MiniMax-H3 audio VAE (published F32): every tensor's name and shape from `audio_vae/config.json`. The decoder
    /// side (dec_in_proj and the BigVGAN decoder) is Audio scope and loads; the DAC encoder, pre_block, mean_proj and
    /// logs_proj are Dormant.
    pub fn minimax_h3_audio_vae_manifest(
        &self,
        a: &crate::models::minimax_h3::AudioVaeSpec,
    ) -> Result<TensorManifest> {
        type Entry<'a> = dyn FnMut(String, Vec<usize>, TensorScope) + 'a;
        /// A weight-normed convolution: `weight_g [dim0, 1, 1]`, `weight_v [dim0, dim1, k]`, optional `bias [width]`.
        fn normed(
            e: &mut Entry<'_>,
            base: &str,
            v: [usize; 3],
            bias: Option<usize>,
            scope: TensorScope,
        ) {
            e(format!("{base}.weight_g"), vec![v[0], 1, 1], scope);
            e(format!("{base}.weight_v"), v.to_vec(), scope);
            if let Some(width) = bias {
                e(format!("{base}.bias"), vec![width], scope);
            }
        }
        let mut expected = BTreeMap::new();
        let e: &mut Entry<'_> = &mut |name: String, shape: Vec<usize>, scope: TensorScope| {
            put(&mut expected, name, Dtype::F32, shape, scope)
        };
        let (encoder, decoder) = (TensorScope::Dormant, TensorScope::Audio);
        let snake = |e: &mut Entry<'_>, base: String, dim: usize| {
            e(format!("{base}.alpha"), vec![1, dim, 1], encoder)
        };
        normed(
            e,
            "encoder.block.0",
            [a.encoder_dim, 1, 7],
            Some(a.encoder_dim),
            encoder,
        );
        let mut dim = a.encoder_dim;
        for (i, &stride) in a.encoder_rates.iter().enumerate() {
            let block = format!("encoder.block.{}", i + 1);
            for unit in 0..3 {
                let base = format!("{block}.block.{unit}.block");
                snake(e, format!("{base}.0"), dim);
                normed(e, &format!("{base}.1"), [dim, dim, 7], Some(dim), encoder);
                snake(e, format!("{base}.2"), dim);
                normed(e, &format!("{base}.3"), [dim, dim, 1], Some(dim), encoder);
            }
            snake(e, format!("{block}.block.3"), dim);
            normed(
                e,
                &format!("{block}.block.4"),
                [2 * dim, dim, 2 * stride],
                Some(2 * dim),
                encoder,
            );
            dim *= 2;
        }
        let tail = a.encoder_rates.len() + 1;
        snake(e, format!("encoder.block.{tail}"), dim);
        normed(
            e,
            &format!("encoder.block.{}", tail + 1),
            [a.latent_dim, dim, 3],
            Some(a.latent_dim),
            encoder,
        );
        let (latent, lc) = (a.latent_dim, a.latent_channels);
        for (name, shape) in [
            ("pre_block.norm1.weight", vec![latent]),
            ("pre_block.norm1.bias", vec![latent]),
            ("pre_block.norm3.weight", vec![latent]),
            ("pre_block.norm3.bias", vec![latent]),
            ("pre_block.norm2.weight", vec![lc]),
            ("pre_block.norm2.bias", vec![lc]),
            ("pre_block.attn.qkv.weight", vec![3 * latent, latent]),
            ("pre_block.attn.q_bias", vec![latent]),
            ("pre_block.attn.v_bias", vec![latent]),
            ("pre_block.attn.zero_k_bias", vec![latent]),
            ("pre_block.attn.proj.weight", vec![lc, lc]),
            ("pre_block.attn.proj.bias", vec![lc]),
            ("pre_block.proj.weight", vec![lc, latent]),
            ("pre_block.proj.bias", vec![lc]),
            ("pre_block.mlp.norm.weight", vec![lc]),
            ("pre_block.mlp.norm.bias", vec![lc]),
            ("pre_block.mlp.w0.weight", vec![2 * lc, lc]),
            ("pre_block.mlp.w0.bias", vec![2 * lc]),
            ("pre_block.mlp.w1.weight", vec![2 * lc, lc]),
            ("pre_block.mlp.w1.bias", vec![2 * lc]),
            ("pre_block.mlp.w2.weight", vec![lc, 2 * lc]),
            ("pre_block.mlp.w2.bias", vec![lc]),
            ("mean_proj.weight", vec![lc, lc, 1]),
            ("mean_proj.bias", vec![lc]),
            ("logs_proj.weight", vec![lc, lc, 1]),
            ("logs_proj.bias", vec![lc]),
        ] {
            e(name.to_owned(), shape, encoder);
        }
        e("dec_in_proj.weight".into(), vec![latent, lc, 1], decoder);
        e("dec_in_proj.bias".into(), vec![latent], decoder);
        normed(
            e,
            "decoder.conv_pre",
            [a.decoder_dim, latent, 7],
            Some(a.decoder_dim),
            decoder,
        );
        let activation = |e: &mut Entry<'_>, base: String, channels: usize| {
            let taps = vec![1, 1, crate::models::minimax_h3::AUDIO_RESAMPLE_TAPS];
            e(format!("{base}.act.alpha"), vec![channels], decoder);
            e(format!("{base}.act.beta"), vec![channels], decoder);
            e(format!("{base}.upsample.filter"), taps.clone(), decoder);
            e(format!("{base}.downsample.lowpass.filter"), taps, decoder);
        };
        let blocks = a.resblock_kernels.len();
        let mut channels = a.decoder_dim;
        for (i, &kernel) in a.decoder_kernels.iter().enumerate() {
            let half = channels / 2;
            normed(
                e,
                &format!("decoder.ups.{i}.0"),
                [channels, half, kernel],
                Some(half),
                decoder,
            );
            channels = half;
            for (j, (&k, dilations)) in a
                .resblock_kernels
                .iter()
                .zip(&a.resblock_dilations)
                .enumerate()
            {
                let block = format!("decoder.resblocks.{}", i * blocks + j);
                for m in 0..dilations.len() {
                    for convs in ["convs1", "convs2"] {
                        normed(
                            e,
                            &format!("{block}.{convs}.{m}"),
                            [channels, channels, k],
                            Some(channels),
                            decoder,
                        );
                    }
                }
                for m in 0..2 * dilations.len() {
                    activation(e, format!("{block}.activations.{m}"), channels);
                }
            }
        }
        activation(e, "decoder.activation_post".into(), channels);
        normed(e, "decoder.conv_post", [1, channels, 7], None, decoder);
        let planned = planned_bytes(&expected, LoadPolicy::AudioOnly)?;
        self.assemble_manifest(
            "MiniMax-H3 audio VAE",
            expected,
            LoadPolicy::AudioOnly,
            planned,
            None,
        )
    }

    /// MiniMax-H3 Qwen3-VL conditioner: decoder layers `0..layers` load; the embedding table (read by row), the later
    /// layers, the final norm and the LM head are Dormant; the vision tower is Vision scope.
    pub fn minimax_h3_conditioner_manifest(
        &self,
        spec: &crate::model_spec::ModelSpec,
        layers: usize,
    ) -> Result<TensorManifest> {
        ensure!(
            spec.architecture == crate::model_spec::Architecture::Qwen3Vl
                && layers <= spec.layers.len(),
            "conditioner manifest needs Qwen3-VL with at least {layers} decoder layers"
        );
        let mut expected = BTreeMap::new();
        Self::text_entries(spec, &mut expected)?;
        Self::qwen_vision_entries(
            spec,
            crate::model_spec::Architecture::Qwen3Vl,
            &mut expected,
        )?;
        for (name, (_, _, scope)) in expected.iter_mut() {
            let layer = name
                .strip_prefix("model.language_model.layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|index| index.parse::<usize>().ok());
            if *scope == TensorScope::Text && layer.is_none_or(|layer| layer >= layers) {
                *scope = TensorScope::Dormant;
            }
        }
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        self.assemble_manifest(
            "MiniMax-H3 conditioner",
            expected,
            LoadPolicy::TextOnly,
            planned,
            None,
        )
    }

    /// Validates the full Qwen3-VL conditioner index key set while inspecting only opened shards covering
    /// `embed_tokens` and decoder layers `0..layers` (permitting dormant/vision-only shards to remain unopened).
    pub fn minimax_h3_conditioner_text_manifest(
        &self,
        spec: &crate::model_spec::ModelSpec,
        layers: usize,
    ) -> Result<TensorManifest> {
        ensure!(
            spec.architecture == crate::model_spec::Architecture::Qwen3Vl
                && layers <= spec.layers.len(),
            "conditioner manifest needs Qwen3-VL with at least {layers} decoder layers"
        );
        let mut expected = BTreeMap::new();
        Self::text_entries(spec, &mut expected)?;
        Self::qwen_vision_entries(
            spec,
            crate::model_spec::Architecture::Qwen3Vl,
            &mut expected,
        )?;
        for (name, (_, _, scope)) in expected.iter_mut() {
            let layer = name
                .strip_prefix("model.language_model.layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|index| index.parse::<usize>().ok());
            if *scope == TensorScope::Text && layer.is_none_or(|layer| layer >= layers) {
                *scope = TensorScope::Dormant;
            }
        }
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
                "MiniMax-H3 conditioner tensor count mismatch: expected={} actual={} missing={missing:?} unexpected={unexpected:?}",
                expected.len(),
                self.index.weight_map.len()
            );
        }
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        let headers = self.typed_headers()?;
        let mut entries = BTreeMap::new();
        let mut resident_bytes = 0usize;
        for (name, shard) in &self.index.weight_map {
            let (dtype, shape, scope) = expected
                .remove(name)
                .with_context(|| format!("unknown MiniMax-H3 conditioner tensor {name}"))?;
            let load = LoadPolicy::TextOnly.selects_tensor(scope, name);
            let required = load || name == "model.language_model.embed_tokens.weight";
            let Some(header) = headers.get(shard) else {
                ensure!(
                    !required,
                    "required MiniMax-H3 conditioner tensor {name} resides in unopened shard {shard}"
                );
                continue;
            };
            let (stored_dtype, t) = header.descriptor(name)?;
            ensure!(
                stored_dtype == dtype && t.shape == shape,
                "MiniMax-H3 conditioner dtype/shape mismatch: {name}"
            );
            if load {
                resident_bytes = resident_bytes
                    .checked_add(t.range.len())
                    .context("resident size overflow")?;
            }
            let data_start = header.data_start as u64;
            let start = (t.range.start - header.data_start) as u64;
            let end = (t.range.end - header.data_start) as u64;
            let (layer, role) = split_layer_role(name)?;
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
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            );
        }
        ensure!(
            expected.is_empty() && resident_bytes == planned,
            "MiniMax-H3 conditioner manifest incomplete"
        );
        Ok(TensorManifest {
            entries,
            resident_bytes,
        })
    }

    /// MiniMax-H3 LoRA file: `{linear}.lora_A.default.weight [rank, in]` and `{linear}.lora_B.default.weight
    /// [out, rank]` in BF16 for every block linear; scale is the metadata `alpha` over the rank.
    pub fn minimax_h3_lora_manifest(
        &self,
        spec: &crate::models::minimax_h3::H3Spec,
    ) -> Result<(TensorManifest, crate::models::minimax_h3::LoraAdapter)> {
        ensure!(
            self.maps.len() == 1,
            "MiniMax-H3 LoRA spans {} files",
            self.maps.len()
        );
        let (shard, header) = self
            .typed_headers()?
            .iter()
            .next()
            .context("empty LoRA checkpoint")?;
        let metadata = header
            .metadata
            .as_ref()
            .context("MiniMax-H3 LoRA metadata missing")?;
        let field = |key: &str| metadata.get(key).map(String::as_str);
        ensure!(
            field("key_format") == Some("minimax-h3-diffusers")
                && field("floating_dtype") == Some("bfloat16"),
            "unsupported MiniMax-H3 LoRA metadata {metadata:?}"
        );
        ensure!(
            !spec.is_hyperflow()?,
            "HyperFlow linears are not a LoRA residual"
        );
        let alpha: f32 = field("alpha")
            .context("MiniMax-H3 LoRA alpha missing")?
            .parse()
            .context("MiniMax-H3 LoRA alpha")?;
        let linears = spec.block_linears();
        let probe = format!("{}.lora_A.default.weight", linears[0].0);
        let rank = *header
            .descriptor(&probe)
            .with_context(|| format!("{shard} lacks {probe}"))?
            .1
            .shape
            .first()
            .context("LoRA rank")?;
        ensure!(
            rank > 0 && alpha.is_finite() && alpha > 0.0,
            "invalid MiniMax-H3 LoRA rank {rank} alpha {alpha}"
        );
        let mut expected = BTreeMap::new();
        for (base, n, k) in linears {
            let a = format!("{base}.lora_A.default.weight");
            let b = format!("{base}.lora_B.default.weight");
            put(
                &mut expected,
                a,
                Dtype::BF16,
                vec![rank, k],
                TensorScope::Text,
            );
            put(
                &mut expected,
                b,
                Dtype::BF16,
                vec![n, rank],
                TensorScope::Text,
            );
        }
        let planned = planned_bytes(&expected, LoadPolicy::TextOnly)?;
        let manifest = self.assemble_manifest(
            "MiniMax-H3 LoRA",
            expected,
            LoadPolicy::TextOnly,
            planned,
            None,
        )?;
        Ok((
            manifest,
            crate::models::minimax_h3::LoraAdapter {
                rank,
                scale: alpha / rank as f32,
            },
        ))
    }
}

/// MiniMax-H3 tensor set. HyperFlow adds the endpoint time embedder, stores int8 convrot as I8 `qweight`
/// `[out, in]` plus F32 `wscale` `[out]`, and stores a low-rank linear as BF16 `down` `[rank, in]` and `up`
/// `[out, rank]`. Dropped blocks are absent. Other linears are BF16. AdaLN projections are Dormant.
/// Linear weights are `[modalities * out, in]`; norm weights are `[modalities * width]`.
pub(crate) fn magi2_preview_expected(
    spec: &crate::models::magi2::Magi2Spec,
) -> Result<BTreeMap<String, ExpectedTensor>> {
    use Dtype::{BF16, F32};
    let (h, n) = (spec.hidden, spec.streams);
    let wide = n * h;
    let mut expected = BTreeMap::new();
    let mut add = |name: String, dtype, shape: Vec<usize>, scope| {
        put(&mut expected, name, dtype, shape, scope);
    };
    let text = TensorScope::Text;
    for (modality, channels) in [
        ("video", spec.video_in),
        ("audio", spec.audio_in),
        ("text", spec.text_in),
    ] {
        add(
            format!("pre_adapter.{modality}_embedder.weight"),
            F32,
            vec![wide, channels],
            text,
        );
        add(
            format!("pre_adapter.{modality}_embedder.bias"),
            F32,
            vec![wide],
            text,
        );
    }
    add(
        "pre_adapter.rope.bands".into(),
        F32,
        vec![spec.head_dim / 8],
        text,
    );
    for (modality, channels) in [("video", spec.video_in), ("audio", spec.audio_in)] {
        add(
            format!("post_adapter.final_norm_{modality}.weight"),
            F32,
            vec![wide],
            text,
        );
        add(
            format!("post_adapter.final_linear_{modality}.weight"),
            F32,
            vec![channels, wide],
            text,
        );
    }
    let q = spec.heads * spec.head_dim;
    let qkv = q + 2 * spec.kv_heads * spec.head_dim;
    let mix = 2 * n + n * n;
    for layer in 0..spec.layers {
        let p = format!("block.layers.{layer}");
        let m = spec.modalities(layer);
        for (name, dtype, shape) in [
            ("attention.pre_norm.weight", F32, vec![m * h]),
            ("attention.linear_g.weight", BF16, vec![m * spec.heads, h]),
            ("attention.linear_qkv.weight", BF16, vec![m * qkv, h]),
            ("attention.linear_proj.weight", BF16, vec![m * h, q]),
            ("attention.q_norm.weight", F32, vec![m * spec.head_dim]),
            ("attention.k_norm.weight", F32, vec![m * spec.head_dim]),
            ("attention.sinks", F32, vec![spec.sink_tokens, spec.heads]),
            ("mhc_norm.weight", F32, vec![m * wide]),
        ] {
            add(format!("{p}.{name}"), dtype, shape, text);
        }
        for site in ["attn", "mlp"] {
            for stage in ["pre", "post", "res"] {
                add(format!("{p}.mhc_alpha_{stage}_{site}"), F32, vec![1], text);
            }
            add(format!("{p}.mhc_bias_pre_{site}"), F32, vec![n], text);
            add(format!("{p}.mhc_bias_post_{site}"), F32, vec![n], text);
            add(format!("{p}.mhc_bias_res_{site}"), F32, vec![n, n], text);
            add(
                format!("{p}.mhc_phi_fused_{site}"),
                F32,
                vec![wide, mix],
                text,
            );
        }
        if !spec.moe.layers.contains(&layer) {
            let f = spec.dense_ffn;
            add(format!("{p}.mlp.pre_norm.weight"), F32, vec![m * h], text);
            add(
                format!("{p}.mlp.up_gate_proj.weight"),
                BF16,
                vec![m * 2 * f, h],
                text,
            );
            add(
                format!("{p}.mlp.down_proj.weight"),
                BF16,
                vec![m * h, f],
                text,
            );
            continue;
        }
        let moe = &spec.moe;
        let mm = crate::models::magi2::MODALITIES;
        let routed = moe.heads * moe.experts;
        let d_head = h / moe.heads;
        for (name, dtype, shape, scope) in [
            ("pre_norm.weight", F32, vec![mm * h], text),
            ("split_linear.weight", BF16, vec![h, h], text),
            ("merge_linear.weight", BF16, vec![h, h], text),
            (
                "shared_expert_fc1.weight",
                BF16,
                vec![2 * moe.shared_ffn, h],
                text,
            ),
            (
                "shared_expert_fc2.weight",
                BF16,
                vec![h, moe.shared_ffn],
                text,
            ),
            (
                "modality_specific_shared_expert_fc1.weight",
                BF16,
                vec![mm * 2 * moe.modality_ffn, h],
                text,
            ),
            (
                "modality_specific_shared_expert_fc2.weight",
                BF16,
                vec![mm * h, moe.modality_ffn],
                text,
            ),
            ("moe_mlp.gate", F32, vec![routed, d_head], text),
            (
                "moe_mlp.router.expert_bias",
                F32,
                vec![routed],
                TensorScope::Dormant,
            ),
            ("moe_mlp.router.expert_bias_ema", F32, vec![routed], text),
            (
                "moe_mlp.W_gate",
                BF16,
                vec![routed, d_head, moe.expert_ffn],
                text,
            ),
            (
                "moe_mlp.W_up",
                BF16,
                vec![routed, d_head, moe.expert_ffn],
                text,
            ),
            (
                "moe_mlp.W_down",
                BF16,
                vec![routed, moe.expert_ffn, d_head],
                text,
            ),
        ] {
            add(format!("{p}.mlp.{name}"), dtype, shape, scope);
        }
    }
    Ok(expected)
}

pub(crate) fn minimax_h3_expected(
    spec: &crate::models::minimax_h3::H3Spec,
) -> Result<BTreeMap<String, ExpectedTensor>> {
    let hyperflow = spec.is_hyperflow()?;
    let scope = TensorScope::Text;
    let mut expected = BTreeMap::new();
    let mut projections = vec![
        ("proj_in", spec.hidden, spec.video_row_width()),
        ("audio_proj_in", spec.hidden, spec.audio_in_channels),
        ("time_embedder.linear_1", spec.time_hidden, spec.freq_dim),
        ("time_embedder.linear_2", spec.time_dim, spec.time_hidden),
        ("proj_out", spec.video_row_width(), spec.hidden),
        ("audio_proj_out", spec.audio_in_channels, spec.hidden),
    ];
    if hyperflow {
        projections.extend([
            (
                "endpoint_time_embedder.linear_1",
                spec.time_hidden,
                spec.freq_dim,
            ),
            (
                "endpoint_time_embedder.linear_2",
                spec.time_dim,
                spec.time_hidden,
            ),
        ]);
    }
    for (base, n, k) in projections {
        put(
            &mut expected,
            format!("{base}.weight"),
            Dtype::F32,
            vec![n, k],
            scope,
        );
        put(
            &mut expected,
            format!("{base}.bias"),
            Dtype::F32,
            vec![n],
            scope,
        );
    }
    let modulation = 6 * spec.hidden * crate::models::minimax_h3::MODALITIES as usize;
    for (name, shape) in [
        ("context_embedder.weight", vec![spec.hidden, spec.text_dim]),
        ("context_embedder.bias", vec![spec.hidden]),
        ("token_refiner.final_norm.weight", vec![spec.hidden]),
        ("norm_out.norm.weight", vec![spec.hidden]),
        (
            "norm_out.linear.weight",
            vec![2 * spec.hidden, spec.time_dim],
        ),
        ("norm_out.linear.bias", vec![2 * spec.hidden]),
    ] {
        put(&mut expected, name.to_owned(), Dtype::BF16, shape, scope);
    }
    let dropped = spec.dropped_blocks.as_deref().unwrap_or(&[]);
    let blocks = (0..spec.refiner_layers)
        .map(|i| (format!("token_refiner.refiner_blocks.{i}"), false))
        .chain((0..spec.layers).filter_map(|i| {
            if dropped.contains(&i) {
                None
            } else {
                Some((format!("transformer_blocks.{i}"), true))
            }
        }));
    for (block, adaln) in blocks {
        for (name, shape) in [
            ("norm1.weight", vec![spec.hidden]),
            ("norm2.weight", vec![spec.hidden]),
            ("attn.norm_q.weight", vec![spec.head_dim]),
            ("attn.norm_k.weight", vec![spec.head_dim]),
        ] {
            put(
                &mut expected,
                format!("{block}.{name}"),
                Dtype::BF16,
                shape,
                scope,
            );
        }
        if adaln {
            let base = format!("{block}.adaln_proj.linear");
            put(
                &mut expected,
                format!("{base}.weight"),
                Dtype::BF16,
                vec![modulation, spec.time_dim],
                TensorScope::Dormant,
            );
            put(
                &mut expected,
                format!("{base}.bias"),
                Dtype::BF16,
                vec![modulation],
                TensorScope::Dormant,
            );
        }
    }
    for (base, n, k) in spec.block_linears() {
        match spec.linear_storage(&base)? {
            crate::models::minimax_h3::LinearStorage::Dense => {
                put(
                    &mut expected,
                    format!("{base}.weight"),
                    Dtype::BF16,
                    vec![n, k],
                    scope,
                );
            }
            crate::models::minimax_h3::LinearStorage::Int8 { .. } => {
                put(
                    &mut expected,
                    format!("{base}.qweight"),
                    Dtype::I8,
                    vec![n, k],
                    scope,
                );
                put(
                    &mut expected,
                    format!("{base}.wscale"),
                    Dtype::F32,
                    vec![n],
                    scope,
                );
            }
            crate::models::minimax_h3::LinearStorage::LowRank { rank } => {
                put(
                    &mut expected,
                    format!("{base}.down.weight"),
                    Dtype::BF16,
                    vec![rank, k],
                    scope,
                );
                put(
                    &mut expected,
                    format!("{base}.up.weight"),
                    Dtype::BF16,
                    vec![n, rank],
                    scope,
                );
            }
        }
    }
    Ok(expected)
}

/// Official MiniMax-H3-Image tensor set. F32 `proj_in`, the time MLP and `pdd_proj_out.{i}`; no audio projection and
/// no single `proj_out`. Per-block AdaLN projections are Dormant.
pub(crate) fn minimax_h3_image_expected(
    spec: &crate::models::minimax_h3::ImageSpec,
) -> Result<BTreeMap<String, ExpectedTensor>> {
    let scope = TensorScope::Text;
    let mut expected = BTreeMap::new();
    let row = spec.row_width();
    for (base, n, k) in [
        ("proj_in", spec.hidden, row),
        ("time_embedder.linear_1", spec.time_hidden, spec.freq_dim),
        ("time_embedder.linear_2", spec.time_dim, spec.time_hidden),
    ] {
        put(
            &mut expected,
            format!("{base}.weight"),
            Dtype::F32,
            vec![n, k],
            scope,
        );
        put(
            &mut expected,
            format!("{base}.bias"),
            Dtype::F32,
            vec![n],
            scope,
        );
    }
    for head in 0..spec.pdd_heads {
        let base = format!("pdd_proj_out.{head}");
        put(
            &mut expected,
            format!("{base}.weight"),
            Dtype::F32,
            vec![row, spec.hidden],
            scope,
        );
        put(
            &mut expected,
            format!("{base}.bias"),
            Dtype::F32,
            vec![row],
            scope,
        );
    }
    let modulation = 6 * spec.hidden * crate::models::minimax_h3::MODALITIES as usize;
    for (name, shape) in [
        ("context_embedder.weight", vec![spec.hidden, spec.text_dim]),
        ("context_embedder.bias", vec![spec.hidden]),
        ("token_refiner.final_norm.weight", vec![spec.hidden]),
        ("norm_out.norm.weight", vec![spec.hidden]),
        (
            "norm_out.linear.weight",
            vec![2 * spec.hidden, spec.time_dim],
        ),
        ("norm_out.linear.bias", vec![2 * spec.hidden]),
    ] {
        put(&mut expected, name.to_owned(), Dtype::BF16, shape, scope);
    }
    let blocks = (0..spec.refiner_layers)
        .map(|i| (format!("token_refiner.refiner_blocks.{i}"), false))
        .chain((0..spec.layers).map(|i| (format!("transformer_blocks.{i}"), true)));
    for (block, adaln) in blocks {
        for (name, shape) in [
            ("norm1.weight", vec![spec.hidden]),
            ("norm2.weight", vec![spec.hidden]),
            ("attn.norm_q.weight", vec![spec.head_dim]),
            ("attn.norm_k.weight", vec![spec.head_dim]),
        ] {
            put(
                &mut expected,
                format!("{block}.{name}"),
                Dtype::BF16,
                shape,
                scope,
            );
        }
        if adaln {
            let base = format!("{block}.adaln_proj.linear");
            put(
                &mut expected,
                format!("{base}.weight"),
                Dtype::BF16,
                vec![modulation, spec.time_dim],
                TensorScope::Dormant,
            );
            put(
                &mut expected,
                format!("{base}.bias"),
                Dtype::BF16,
                vec![modulation],
                TensorScope::Dormant,
            );
        }
    }
    for (base, n, k) in spec.block_linears() {
        put(
            &mut expected,
            format!("{base}.weight"),
            Dtype::BF16,
            vec![n, k],
            scope,
        );
    }
    Ok(expected)
}
