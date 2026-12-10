use super::format::{eos, equal, exact_keys, integer, positive};
use super::{
    Architecture, AudioConfig, FfnKind, LayerGeometry, LayerPlan, LinearFormat, Mixer, ModelSpec,
    MoeConfig, RopeSpec, RouterScore, VisionConfig,
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// DiffusionGemma sampler schedule from generation_config.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiffusionConfig {
    pub denoise_steps: u32,
    pub t_min: f32,
    pub t_max: f32,
    pub entropy_bound: f32,
    pub confidence: f32,
    pub pad: u32,
}

impl ModelSpec {
    pub fn gemma4(root: &Value, generation: &Value) -> Result<Self> {
        let unified = root.get("model_type").and_then(Value::as_str) == Some("gemma4_unified");
        for (key, value) in [
            (
                "model_type",
                if unified { "gemma4_unified" } else { "gemma4" }.into(),
            ),
            (
                "architectures",
                serde_json::json!([if unified {
                    "Gemma4UnifiedForConditionalGeneration"
                } else {
                    "Gemma4ForConditionalGeneration"
                }]),
            ),
            ("tie_word_embeddings", true.into()),
            ("dtype", "bfloat16".into()),
        ] {
            equal(root, key, value)?;
        }
        exact_keys(
            root,
            &[
                "architectures",
                "audio_config",
                "audio_token_id",
                "boa_token_id",
                "boi_token_id",
                "dtype",
                "eoa_token_id",
                "eoa_token_index",
                "eoi_token_id",
                "image_token_id",
                "initializer_range",
                "model_type",
                "text_config",
                "tie_word_embeddings",
                "transformers_version",
                "video_token_id",
                "vision_config",
                "vision_soft_tokens_per_image",
            ]
            .into_iter()
            .filter(|key| {
                !unified || !matches!(*key, "eoa_token_id" | "vision_soft_tokens_per_image")
            })
            .collect::<Vec<_>>(),
            "gemma4 config",
        )?;
        let t = root.get("text_config").context("missing text_config")?;
        let ple = integer(t, "hidden_size_per_layer_input")?;
        ensure!(
            matches!(ple, 0 | 256),
            "unsupported Gemma per-layer input width {ple}"
        );
        let shared_projection = ple == 0;
        ensure!(
            !unified || shared_projection,
            "unified text does not use per-layer inputs"
        );
        exact_keys(
            t,
            &[
                "attention_bias",
                "attention_dropout",
                "attention_k_eq_v",
                "bos_token_id",
                "dtype",
                "enable_moe_block",
                "eos_token_id",
                if unified {
                    "moe_intermediate_size"
                } else {
                    "expert_intermediate_size"
                },
                "final_logit_softcapping",
                "global_head_dim",
                "head_dim",
                "hidden_activation",
                "hidden_size",
                "hidden_size_per_layer_input",
                "initializer_range",
                "intermediate_size",
                "layer_types",
                "max_position_embeddings",
                "model_type",
                "num_attention_heads",
                "num_experts",
                "num_global_key_value_heads",
                "num_hidden_layers",
                "num_key_value_heads",
                "num_kv_shared_layers",
                "pad_token_id",
                "rms_norm_eps",
                "rope_parameters",
                "sliding_window",
                "tie_word_embeddings",
                "top_k_experts",
                "use_bidirectional_attention",
                "use_cache",
                "use_double_wide_mlp",
                "vocab_size",
                "vocab_size_per_layer_input",
            ]
            .into_iter()
            .filter(|key| !unified || *key != "dtype")
            .collect::<Vec<_>>(),
            "gemma4 text_config",
        )?;
        for (key, value) in [
            (
                "model_type",
                if unified {
                    "gemma4_unified_text"
                } else {
                    "gemma4_text"
                }
                .into(),
            ),
            ("attention_bias", false.into()),
            ("attention_dropout", 0.0.into()),
            ("attention_k_eq_v", shared_projection.into()),
            ("enable_moe_block", false.into()),
            (
                if unified {
                    "moe_intermediate_size"
                } else {
                    "expert_intermediate_size"
                },
                Value::Null,
            ),
            ("num_experts", Value::Null),
            ("top_k_experts", Value::Null),
            (
                "use_bidirectional_attention",
                if shared_projection {
                    "vision".into()
                } else {
                    Value::Null
                },
            ),
            ("hidden_activation", "gelu_pytorch_tanh".into()),
            ("tie_word_embeddings", true.into()),
            ("final_logit_softcapping", 30.0.into()),
            ("head_dim", 256.into()),
            ("global_head_dim", 512.into()),
            ("vocab_size", 262144.into()),
            ("vocab_size_per_layer_input", 262144.into()),
            ("rms_norm_eps", 1e-6.into()),
            ("bos_token_id", 2.into()),
            ("pad_token_id", 0.into()),
            ("use_cache", true.into()),
        ] {
            equal(t, key, value)?;
        }
        if !unified {
            equal(t, "dtype", "bfloat16".into())?;
        }
        if shared_projection {
            equal(t, "num_kv_shared_layers", 0.into())?;
            equal(t, "use_double_wide_mlp", false.into())?;
        } else {
            equal(t, "num_global_key_value_heads", Value::Null)?;
        }
        let rope = t
            .get("rope_parameters")
            .context("missing rope_parameters")?;
        exact_keys(
            rope,
            &["full_attention", "sliding_attention"],
            "gemma4 rope_parameters",
        )?;
        let full_rope = &rope["full_attention"];
        exact_keys(
            full_rope,
            &["partial_rotary_factor", "rope_theta", "rope_type"],
            "gemma4 full_attention rope",
        )?;
        equal(full_rope, "rope_type", "proportional".into())?;
        equal(full_rope, "partial_rotary_factor", 0.25.into())?;
        equal(full_rope, "rope_theta", 1000000.0.into())?;
        let sliding_rope = &rope["sliding_attention"];
        exact_keys(
            sliding_rope,
            &["rope_theta", "rope_type"],
            "gemma4 sliding_attention rope",
        )?;
        equal(sliding_rope, "rope_type", "default".into())?;
        equal(sliding_rope, "rope_theta", 10000.0.into())?;
        const SLIDING_HEAD_DIM: u32 = 256;
        const GLOBAL_HEAD_DIM: u32 = 512;
        let sliding = RopeSpec {
            theta: 10000.0,
            pairs: SLIDING_HEAD_DIM / 2,
            pair_stride: SLIDING_HEAD_DIM / 2,
            denominator: SLIDING_HEAD_DIM,
        };
        let global = RopeSpec {
            theta: 1000000.0,
            pairs: GLOBAL_HEAD_DIM / 8,
            pair_stride: GLOBAL_HEAD_DIM / 2,
            denominator: GLOBAL_HEAD_DIM,
        };
        let hidden = positive(t, "hidden_size")?;
        let base = positive(t, "intermediate_size")?;
        let depth = positive(t, "num_hidden_layers")?;
        let shared = integer(t, "num_kv_shared_layers")?;
        ensure!(
            shared < depth,
            "num_kv_shared_layers {shared} leaves no KV-owning layer"
        );
        let first_shared = depth - shared;
        let window = positive(t, "sliding_window")?;
        let q_heads = positive(t, "num_attention_heads")?;
        let kv_heads = positive(t, "num_key_value_heads")?;
        let global_kv_heads = shared_projection
            .then(|| positive(t, "num_global_key_value_heads"))
            .transpose()?;
        ensure!(
            q_heads.is_multiple_of(kv_heads)
                && global_kv_heads.is_none_or(|heads| q_heads.is_multiple_of(heads)),
            "num_attention_heads is not a multiple of num_key_value_heads"
        );
        let double_wide = t
            .get("use_double_wide_mlp")
            .and_then(Value::as_bool)
            .context("missing/invalid use_double_wide_mlp")?;
        let types = t
            .get("layer_types")
            .and_then(Value::as_array)
            .context("missing layer_types")?;
        ensure!(
            types.len() == depth as usize,
            "layer_types length differs from num_hidden_layers"
        );
        let mut publishers = [None; 2];
        let mut layers = Vec::with_capacity(types.len());
        for (i, kind) in types.iter().enumerate() {
            let i = i as u32;
            let (full, slot) = match kind.as_str() {
                Some("sliding_attention") => (false, 0),
                Some("full_attention") => (true, 1),
                _ => bail!("unsupported Gemma 4 layer type at {i}: {kind:?}"),
            };
            let reader = i >= first_shared;
            if !reader {
                publishers[slot] = Some(i);
            }
            let state_index = if reader {
                publishers[slot].with_context(|| {
                    format!("KV-shared layer {i} has no publisher of its layer type")
                })?
            } else {
                i
            };
            layers.push(LayerPlan {
                mixer: Mixer::FullAttention,
                state_index,
                rope: true,
                sliding_window: (!full).then_some(window),
                ffn: FfnKind::Dense,
                geometry: Some(LayerGeometry {
                    head_dim: if full {
                        GLOBAL_HEAD_DIM
                    } else {
                        SLIDING_HEAD_DIM
                    },
                    intermediate: if reader && double_wide {
                        base.checked_mul(2)
                            .context("double-wide MLP overflows u32")?
                    } else {
                        base
                    },
                    rope: if full { global } else { sliding },
                    kv_reader: reader,
                    kv_heads: if full { global_kv_heads } else { None },
                }),
            });
        }
        let vocab = 262144;
        let eos_value = generation
            .get("eos_token_id")
            .filter(|x| !x.is_null())
            .or_else(|| t.get("eos_token_id"))
            .context("missing Gemma 4 EOS")?;
        Ok(Self {
            abi_version: 1,
            architecture: Architecture::Gemma4,
            hidden,
            intermediate: base,
            vocab,
            q_heads,
            kv_heads,
            head_dim: SLIDING_HEAD_DIM,
            q_width: q_heads
                .checked_mul(SLIDING_HEAD_DIM)
                .context("Q width overflows u32")?,
            max_position: positive(t, "max_position_embeddings")?,
            rms_eps: 1e-6,
            rope_theta: sliding.theta,
            rotary_dim: SLIDING_HEAD_DIM,
            linear_format: LinearFormat::Bf16,
            expert_format: None,
            eos: eos(eos_value, vocab)?,
            layers,
            moe: None,
            gdn: None,
            glm5_next: None,
            deepseek_v41: None,
            logit_softcap: Some(30.0),
            per_layer_input: (ple != 0).then_some(ple),
            audio: AudioConfig::from_root(root)?,
            vision: VisionConfig::from_root(root)?,
            mtp_layers: 0,
            canvas_length: None,
            diffusion: None,
        })
    }
    pub fn diffusion_gemma(root: &Value, generation: &Value) -> Result<Self> {
        for (key, value) in [
            ("model_type", "diffusion_gemma".into()),
            (
                "architectures",
                serde_json::json!(["DiffusionGemmaForBlockDiffusion"]),
            ),
            ("tie_word_embeddings", true.into()),
            ("dtype", "bfloat16".into()),
            ("initializer_range", 0.02.into()),
            ("boi_token_id", 255_999.into()),
            ("eoi_token_id", 258_882.into()),
            ("image_token_id", 258_880.into()),
            ("eos_token_id", serde_json::json!([1, 106])),
            ("vision_soft_tokens_per_image", 280.into()),
        ] {
            equal(root, key, value)?;
        }
        exact_keys(
            root,
            &[
                "architectures",
                "boi_token_id",
                "canvas_length",
                "dtype",
                "eoi_token_id",
                "eos_token_id",
                "image_token_id",
                "initializer_range",
                "model_type",
                "text_config",
                "tie_word_embeddings",
                "transformers_version",
                "vision_config",
                "vision_soft_tokens_per_image",
            ],
            "diffusion_gemma config",
        )?;
        let canvas = positive(root, "canvas_length")?;
        let t = root.get("text_config").context("missing text_config")?;
        exact_keys(
            t,
            &[
                "attention_bias",
                "attention_dropout",
                "bos_token_id",
                "dtype",
                "eos_token_id",
                "final_logit_softcapping",
                "global_head_dim",
                "head_dim",
                "hidden_activation",
                "hidden_size",
                "initializer_range",
                "intermediate_size",
                "layer_types",
                "max_position_embeddings",
                "model_type",
                "moe_intermediate_size",
                "num_attention_heads",
                "num_experts",
                "num_global_key_value_heads",
                "num_hidden_layers",
                "num_key_value_heads",
                "pad_token_id",
                "rms_norm_eps",
                "rope_parameters",
                "sliding_window",
                "tie_word_embeddings",
                "top_k_experts",
                "use_bidirectional_attention",
                "vocab_size",
            ],
            "diffusion_gemma text_config",
        )?;
        for (key, value) in [
            ("model_type", "diffusion_gemma_text".into()),
            ("dtype", "bfloat16".into()),
            ("attention_bias", false.into()),
            ("attention_dropout", 0.0.into()),
            ("hidden_activation", "gelu_pytorch_tanh".into()),
            ("tie_word_embeddings", true.into()),
            ("final_logit_softcapping", 30.0.into()),
            ("use_bidirectional_attention", "vision".into()),
            ("head_dim", 256.into()),
            ("global_head_dim", 512.into()),
            ("vocab_size", 262_144.into()),
            ("rms_norm_eps", 1e-6.into()),
            ("bos_token_id", 2.into()),
            ("pad_token_id", 0.into()),
            ("eos_token_id", 1.into()),
            ("initializer_range", 0.02.into()),
        ] {
            equal(t, key, value)?;
        }
        let rope = t
            .get("rope_parameters")
            .context("missing rope_parameters")?;
        exact_keys(
            rope,
            &["full_attention", "sliding_attention"],
            "diffusion_gemma rope_parameters",
        )?;
        let full_rope = &rope["full_attention"];
        exact_keys(
            full_rope,
            &["partial_rotary_factor", "rope_theta", "rope_type"],
            "diffusion_gemma full_attention rope",
        )?;
        equal(full_rope, "rope_type", "proportional".into())?;
        equal(full_rope, "partial_rotary_factor", 0.25.into())?;
        equal(full_rope, "rope_theta", 1_000_000.0.into())?;
        let sliding_rope = &rope["sliding_attention"];
        exact_keys(
            sliding_rope,
            &["rope_theta", "rope_type"],
            "diffusion_gemma sliding_attention rope",
        )?;
        equal(sliding_rope, "rope_type", "default".into())?;
        equal(sliding_rope, "rope_theta", 10_000.0.into())?;
        const SLIDING_HEAD_DIM: u32 = 256;
        const GLOBAL_HEAD_DIM: u32 = 512;
        let sliding = RopeSpec {
            theta: 10_000.0,
            pairs: SLIDING_HEAD_DIM / 2,
            pair_stride: SLIDING_HEAD_DIM / 2,
            denominator: SLIDING_HEAD_DIM,
        };
        // Proportional partial rope (modeling_rope_utils
        // _compute_proportional_rope_parameters): 64 real angles with
        // exponent over head_dim, zero frequencies for the remaining pairs.
        let global = RopeSpec {
            theta: 1_000_000.0,
            pairs: GLOBAL_HEAD_DIM / 8,
            pair_stride: GLOBAL_HEAD_DIM / 2,
            denominator: GLOBAL_HEAD_DIM,
        };
        let hidden = positive(t, "hidden_size")?;
        let base = positive(t, "intermediate_size")?;
        let depth = positive(t, "num_hidden_layers")?;
        let window = positive(t, "sliding_window")?;
        let q_heads = positive(t, "num_attention_heads")?;
        let kv_heads = positive(t, "num_key_value_heads")?;
        ensure!(
            q_heads.is_multiple_of(kv_heads),
            "num_attention_heads is not a multiple of num_key_value_heads"
        );
        let experts = positive(t, "num_experts")?;
        let top_k = positive(t, "top_k_experts")?;
        let expert_intermediate = positive(t, "moe_intermediate_size")?;
        ensure!(experts > top_k, "num_experts must exceed top_k_experts");
        let global_kv_heads = positive(t, "num_global_key_value_heads")?;
        ensure!(
            global_kv_heads < kv_heads && q_heads.is_multiple_of(global_kv_heads),
            "num_global_key_value_heads must divide num_attention_heads and be smaller than the sliding set"
        );
        let types = t
            .get("layer_types")
            .and_then(Value::as_array)
            .context("missing layer_types")?;
        ensure!(
            types.len() == depth as usize,
            "layer_types length differs from num_hidden_layers"
        );
        let mut layers = Vec::with_capacity(types.len());
        for (i, kind) in types.iter().enumerate() {
            let full = match kind.as_str() {
                Some("sliding_attention") => false,
                Some("full_attention") => true,
                _ => bail!("unsupported DiffusionGemma layer type at {i}: {kind:?}"),
            };
            layers.push(LayerPlan {
                mixer: Mixer::FullAttention,
                state_index: u32::try_from(i).context("layer index overflows u32")?,
                rope: true,
                sliding_window: (!full).then_some(window),
                ffn: FfnKind::Moe,
                geometry: Some(LayerGeometry {
                    head_dim: if full {
                        GLOBAL_HEAD_DIM
                    } else {
                        SLIDING_HEAD_DIM
                    },
                    intermediate: base,
                    rope: if full { global } else { sliding },
                    // Full layers publish no v_proj: V = v_norm(k_proj(x)).
                    kv_reader: false,
                    kv_heads: full.then_some(global_kv_heads),
                }),
            });
        }
        ensure!(
            layers.last().is_some_and(|l| l.sliding_window.is_none()),
            "the last DiffusionGemma layer must be full attention"
        );
        let f32_field = |value: &Value, name: &str| -> Result<f32> {
            let v = value
                .get(name)
                .and_then(Value::as_f64)
                .with_context(|| format!("missing DiffusionGemma {name}"))?
                as f32;
            ensure!(
                v.is_finite() && v > 0.0,
                "DiffusionGemma {name} must be positive"
            );
            Ok(v)
        };
        let sampler = generation
            .get("sampler_config")
            .context("missing DiffusionGemma sampler_config")?;
        let diffusion = DiffusionConfig {
            denoise_steps: positive(generation, "max_denoising_steps")?,
            t_min: f32_field(generation, "t_min")?,
            t_max: f32_field(generation, "t_max")?,
            entropy_bound: f32_field(sampler, "entropy_bound")?,
            confidence: f32_field(generation, "confidence_threshold")?,
            pad: u32::try_from(
                generation
                    .get("pad_token_id")
                    .and_then(Value::as_u64)
                    .context("missing DiffusionGemma pad_token_id")?,
            )
            .context("DiffusionGemma pad_token_id overflows u32")?,
        };
        ensure!(
            diffusion.t_min <= diffusion.t_max,
            "DiffusionGemma t_min exceeds t_max"
        );
        let eos_value = generation
            .get("eos_token_id")
            .filter(|x| !x.is_null())
            .or_else(|| t.get("eos_token_id"))
            .context("missing DiffusionGemma EOS")?;
        Ok(Self {
            abi_version: 1,
            architecture: Architecture::DiffusionGemma,
            mtp_layers: 0,
            hidden,
            intermediate: base,
            vocab: 262_144,
            q_heads,
            kv_heads,
            head_dim: SLIDING_HEAD_DIM,
            q_width: q_heads
                .checked_mul(SLIDING_HEAD_DIM)
                .context("Q width overflows u32")?,
            max_position: positive(t, "max_position_embeddings")?,
            rms_eps: 1e-6,
            rope_theta: sliding.theta,
            rotary_dim: SLIDING_HEAD_DIM,
            linear_format: LinearFormat::Bf16,
            expert_format: Some(crate::model_spec::ExpertFormat::Bf16),
            eos: eos(eos_value, 262_144)?,
            layers,
            moe: Some(MoeConfig {
                experts,
                experts_per_tok: top_k,
                expert_intermediate,
                shared_intermediate: base,
                score: RouterScore::Softmax,
                shared_gate: false,
            }),
            gdn: None,
            glm5_next: None,
            deepseek_v41: None,
            logit_softcap: Some(30.0),
            per_layer_input: None,
            canvas_length: Some(canvas),
            diffusion: Some(diffusion),
            audio: None,
            vision: None,
        })
    }
    pub fn embedding_gemma2(root: &Value, generation: &Value) -> Result<Self> {
        for (key, value) in [
            ("model_type", "embedding_gemma2".into()),
            ("architectures", serde_json::json!(["EmbeddingGemma2Model"])),
            ("dtype", "bfloat16".into()),
        ] {
            equal(root, key, value)?;
        }
        exact_keys(
            root,
            &[
                "architectures",
                "audio_config",
                "audio_token_id",
                "boa_token_id",
                "boi_token_id",
                "dtype",
                "eoa_token_index",
                "eoi_token_id",
                "image_token_id",
                "initializer_range",
                "model_type",
                "text_config",
                "transformers_version",
                "video_token_id",
                "vision_config",
                "vision_soft_tokens_per_image",
            ],
            "embedding_gemma2 config",
        )?;
        let t = root.get("text_config").context("missing text_config")?;
        exact_keys(
            t,
            &[
                "attention_bias",
                "attention_dropout",
                "bos_token_id",
                "dtype",
                "embedding_dim",
                "eos_token_id",
                "head_dim",
                "hidden_activation",
                "hidden_size",
                "hidden_size_per_layer_input",
                "initializer_range",
                "intermediate_size",
                "layer_types",
                "max_position_embeddings",
                "model_type",
                "num_attention_heads",
                "num_hidden_layers",
                "num_key_value_heads",
                "pad_token_id",
                "per_layer_config",
                "rms_norm_eps",
                "rope_parameters",
                "sliding_window",
                "vocab_size",
            ],
            "embedding_gemma2 text_config",
        )?;
        for (key, value) in [
            ("model_type", "embedding_gemma2_text".into()),
            ("attention_bias", false.into()),
            ("attention_dropout", 0.0.into()),
            ("hidden_activation", "gelu_pytorch_tanh".into()),
            ("embedding_dim", 768.into()),
            ("hidden_size", 512.into()),
            ("hidden_size_per_layer_input", 512.into()),
            ("intermediate_size", 2048.into()),
            ("num_hidden_layers", 24.into()),
            ("num_attention_heads", 4.into()),
            ("num_key_value_heads", 2.into()),
            ("head_dim", 256.into()),
            ("sliding_window", 512.into()),
            ("vocab_size", 262144.into()),
            ("rms_norm_eps", 1e-6.into()),
            ("bos_token_id", 2.into()),
            ("pad_token_id", 0.into()),
        ] {
            equal(t, key, value)?;
        }
        let rope = t
            .get("rope_parameters")
            .context("missing rope_parameters")?;
        exact_keys(
            rope,
            &["full_attention", "sliding_attention"],
            "embedding_gemma2 rope_parameters",
        )?;
        for (kind, theta) in [
            ("full_attention", 1000000.0),
            ("sliding_attention", 10000.0),
        ] {
            let value = &rope[kind];
            exact_keys(value, &["rope_theta", "rope_type"], "embedding_gemma2 rope")?;
            equal(value, "rope_type", "default".into())?;
            equal(value, "rope_theta", theta.into())?;
        }
        let per_layer = t
            .get("per_layer_config")
            .context("missing per_layer_config")?;
        exact_keys(
            per_layer,
            &["05", "11", "17", "23"],
            "embedding_gemma2 per_layer_config",
        )?;
        for index in ["05", "11", "17", "23"] {
            let value = &per_layer[index];
            exact_keys(
                value,
                &["head_dim", "num_key_value_heads"],
                "embedding_gemma2 full layer",
            )?;
            equal(value, "head_dim", 512.into())?;
            equal(value, "num_key_value_heads", 1.into())?;
        }
        let types = t
            .get("layer_types")
            .and_then(Value::as_array)
            .context("missing layer_types")?;
        ensure!(types.len() == 24, "layer_types length differs from 24");
        let sliding = RopeSpec {
            theta: 10000.0,
            pairs: 128,
            pair_stride: 128,
            denominator: 256,
        };
        let global = RopeSpec {
            theta: 1000000.0,
            pairs: 256,
            pair_stride: 256,
            denominator: 512,
        };
        let mut layers = Vec::with_capacity(24);
        for (i, kind) in types.iter().enumerate() {
            let full = match kind.as_str() {
                Some("sliding_attention") => false,
                Some("full_attention") => true,
                _ => bail!("unsupported EmbeddingGemma-2 layer type at {i}: {kind:?}"),
            };
            ensure!(
                full == matches!(i, 5 | 11 | 17 | 23),
                "full layer layout mismatch at {i}"
            );
            layers.push(LayerPlan {
                mixer: Mixer::FullAttention,
                state_index: i as u32,
                rope: true,
                sliding_window: (!full).then_some(512),
                ffn: FfnKind::Dense,
                geometry: Some(LayerGeometry {
                    head_dim: if full { 512 } else { 256 },
                    intermediate: 2048,
                    rope: if full { global } else { sliding },
                    kv_reader: false,
                    kv_heads: full.then_some(1),
                }),
            });
        }
        let eos_value = generation
            .get("eos_token_id")
            .filter(|x| !x.is_null())
            .or_else(|| t.get("eos_token_id"))
            .context("missing EmbeddingGemma-2 EOS")?;
        Ok(Self {
            abi_version: 1,
            architecture: Architecture::EmbeddingGemma2,
            hidden: 512,
            intermediate: 2048,
            vocab: 262144,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 256,
            q_width: 1024,
            max_position: positive(t, "max_position_embeddings")?,
            rms_eps: 1e-6,
            rope_theta: 10000.0,
            rotary_dim: 256,
            linear_format: LinearFormat::Bf16,
            expert_format: None,
            eos: eos(eos_value, 262144)?,
            layers,
            moe: None,
            gdn: None,
            glm5_next: None,
            deepseek_v41: None,
            logit_softcap: None,
            per_layer_input: Some(512),
            vision: VisionConfig::from_root(root)?,
            audio: AudioConfig::from_root(root)?,
            mtp_layers: 0,
            canvas_length: None,
            diffusion: None,
        })
    }
}
