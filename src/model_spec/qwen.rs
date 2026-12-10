use super::format::{eos, equal, exact_keys, positive};
use super::{
    Architecture, ExpertFormat, FfnKind, GdnConfig, LayerPlan, LinearFormat, Mixer, ModelSpec,
    MoeConfig, RouterScore, VisionConfig,
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

pub(super) struct TextGeometry {
    hidden: u32,
    intermediate: u32,
    pub(super) vocab: u32,
    q_heads: u32,
    kv_heads: u32,
    pub(super) head_dim: u32,
    q_width: u32,
    max_position: u32,
    rms_eps: f32,
    rope_theta: f32,
    pub(super) rotary_dim: u32,
    layers: Vec<LayerPlan>,
    moe: Option<MoeConfig>,
    pub(super) gdn: GdnConfig,
}

impl TextGeometry {
    pub(super) fn read(t: &Value, model_type: &str) -> Result<Self> {
        Self::read_embeddings(t, model_type, false, false)
    }

    /// [`Self::read`] when the root config already validated `tie_word_embeddings = false`.
    fn read_inherited_untied(t: &Value, model_type: &str) -> Result<Self> {
        Self::read_embeddings(t, model_type, false, true)
    }

    /// [`Self::read`] for a text model whose output embedding is its input embedding.
    fn read_tied(t: &Value, model_type: &str) -> Result<Self> {
        Self::read_embeddings(t, model_type, true, false)
    }

    fn read_embeddings(
        t: &Value,
        model_type: &str,
        tied: bool,
        allow_absent_tied: bool,
    ) -> Result<Self> {
        equal(t, "model_type", model_type.into())?;
        if let Some(dtype) = t.get("dtype") {
            ensure!(
                dtype == &Value::String("bfloat16".into()),
                "unsupported dtype: {dtype:?}"
            );
        }
        for (key, val) in [("hidden_act", "silu"), ("mamba_ssm_dtype", "float32")] {
            equal(t, key, val.into())?;
        }
        if let Some(gate) = t.get("output_gate_type") {
            ensure!(
                gate == &Value::String("swish".into()),
                "unsupported output_gate_type: {gate:?}"
            );
        }
        equal(t, "attention_bias", false.into())?;
        equal(t, "attn_output_gate", true.into())?;
        equal(t, "attention_dropout", 0.0.into())?;
        if allow_absent_tied {
            if let Some(value) = t.get("tie_word_embeddings") {
                ensure!(
                    value == &Value::Bool(tied),
                    "unsupported tie_word_embeddings: {value:?}"
                );
            }
        } else {
            equal(t, "tie_word_embeddings", tied.into())?;
        }
        if let Some(bias) = t.get("mlp_bias") {
            ensure!(
                bias == &Value::Bool(false),
                "unsupported mlp_bias: {bias:?}"
            );
        }
        let hidden = positive(t, "hidden_size")?;
        let vocab = positive(t, "vocab_size")?;
        let depth = positive(t, "num_hidden_layers")?;
        let q_heads = positive(t, "num_attention_heads")?;
        let kv_heads = positive(t, "num_key_value_heads")?;
        let head_dim = positive(t, "head_dim")?;
        let max_position = positive(t, "max_position_embeddings")?;
        ensure!(
            q_heads.is_multiple_of(kv_heads),
            "num_attention_heads is not a multiple of num_key_value_heads"
        );
        let interval = positive(t, "full_attention_interval")?;
        let eps = t
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .context("missing/invalid rms_norm_eps")?;
        ensure!(
            eps.is_finite() && eps > 0.0,
            "unsupported rms_norm_eps: {eps}"
        );
        let rope = t
            .get("rope_parameters")
            .context("missing rope_parameters")?;
        equal(rope, "rope_type", "default".into())?;
        if model_type == "clover_moe" {
            exact_keys(
                rope,
                &["rope_type", "rope_theta", "partial_rotary_factor"],
                "Clover RoPE",
            )?;
        } else {
            equal(rope, "mrope_interleaved", true.into())?;
            equal(rope, "mrope_section", serde_json::json!([11, 11, 10]))?;
        }
        let theta = positive(rope, "rope_theta")?;
        let top_partial = t.get("partial_rotary_factor");
        let rope_partial = rope.get("partial_rotary_factor");
        if let (Some(a), Some(b)) = (top_partial, rope_partial) {
            ensure!(
                a == b,
                "partial_rotary_factor differs between text_config and rope_parameters"
            );
        }
        let partial = top_partial
            .or(rope_partial)
            .and_then(Value::as_f64)
            .context("missing partial_rotary_factor")?;
        ensure!(
            partial > 0.0 && partial <= 1.0,
            "unsupported partial_rotary_factor: {partial}"
        );
        let rotary = f64::from(head_dim) * partial;
        ensure!(
            rotary.fract() == 0.0 && rotary >= 1.0,
            "partial_rotary_factor does not yield an integer rotary_dim: {partial}"
        );
        let types = t
            .get("layer_types")
            .and_then(Value::as_array)
            .context("missing layer_types")?;
        ensure!(
            types.len() == depth as usize,
            "layer_types length differs from num_hidden_layers"
        );
        let mut counts = [0u32, 0u32];
        let mut layers = Vec::with_capacity(types.len());
        for (i, kind) in types.iter().enumerate() {
            let full = (i as u32 + 1).is_multiple_of(interval);
            let (mixer, slot, expected) = if full {
                (Mixer::FullAttention, 0, "full_attention")
            } else {
                (Mixer::Gdn, 1, "linear_attention")
            };
            ensure!(
                kind.as_str() == Some(expected),
                "unsupported mixer at layer {i}: {kind:?}"
            );
            layers.push(LayerPlan {
                geometry: None,
                mixer,
                state_index: counts[slot],
                rope: full,
                sliding_window: None,
                ffn: if matches!(model_type, "qwen3_5_moe_text" | "clover_moe") {
                    FfnKind::Moe
                } else {
                    FfnKind::Dense
                },
            });
            counts[slot] += 1;
        }
        let gdn = GdnConfig {
            key_heads: positive(t, "linear_num_key_heads")?,
            value_heads: positive(t, "linear_num_value_heads")?,
            key_head_dim: positive(t, "linear_key_head_dim")?,
            value_head_dim: positive(t, "linear_value_head_dim")?,
            conv_kernel: positive(t, "linear_conv_kernel_dim")?,
        };
        ensure!(
            gdn.value_heads.is_multiple_of(gdn.key_heads),
            "linear_num_value_heads is not a multiple of linear_num_key_heads"
        );
        let moe = if matches!(model_type, "qwen3_5_moe_text" | "clover_moe") {
            equal(t, "output_router_logits", false.into())?;
            ensure!(
                t.get("intermediate_size").is_none(),
                "unexpected intermediate_size on a MoE text tower"
            );
            let experts = positive(t, "num_experts")?;
            let experts_per_tok = positive(t, "num_experts_per_tok")?;
            ensure!(
                experts_per_tok <= experts,
                "num_experts_per_tok exceeds num_experts"
            );
            Some(MoeConfig {
                experts,
                experts_per_tok,
                expert_intermediate: positive(t, "moe_intermediate_size")?,
                shared_intermediate: positive(t, "shared_expert_intermediate_size")?,
                score: RouterScore::Softmax,
                shared_gate: true,
            })
        } else {
            for key in [
                "num_experts",
                "num_experts_per_tok",
                "moe_intermediate_size",
                "shared_expert_intermediate_size",
                "output_router_logits",
            ] {
                ensure!(
                    t.get(key).is_none(),
                    "unexpected {key} on a dense text tower"
                );
            }
            None
        };
        let intermediate = match &moe {
            Some(moe) => moe.expert_intermediate,
            None => positive(t, "intermediate_size")?,
        };
        let q_width = q_heads
            .checked_mul(head_dim)
            .context("Q width overflows u32")?;
        Ok(Self {
            hidden,
            intermediate,
            vocab,
            q_heads,
            kv_heads,
            head_dim,
            q_width,
            max_position,
            rms_eps: eps as f32,
            rope_theta: theta as f32,
            rotary_dim: rotary as u32,
            layers,
            moe,
            gdn,
        })
    }
}

impl ModelSpec {
    pub fn qwen3(root: &Value) -> Result<Self> {
        exact_keys(
            root,
            &[
                "architectures",
                "attention_bias",
                "attention_dropout",
                "bos_token_id",
                "dtype",
                "eos_token_id",
                "head_dim",
                "hidden_act",
                "hidden_size",
                "initializer_range",
                "intermediate_size",
                "layer_types",
                "max_position_embeddings",
                "max_window_layers",
                "model_type",
                "num_attention_heads",
                "num_hidden_layers",
                "num_key_value_heads",
                "pad_token_id",
                "rms_norm_eps",
                "rope_parameters",
                "sliding_window",
                "tie_word_embeddings",
                "transformers_version",
                "use_cache",
                "use_sliding_window",
                "vocab_size",
            ],
            "Qwen3 config",
        )?;
        for (key, value) in [
            ("architectures", serde_json::json!(["Qwen3ForCausalLM"])),
            ("model_type", "qwen3".into()),
            ("dtype", "bfloat16".into()),
            ("hidden_act", "silu".into()),
            ("attention_bias", false.into()),
            ("attention_dropout", 0.0.into()),
            ("tie_word_embeddings", false.into()),
            ("use_sliding_window", false.into()),
            ("sliding_window", Value::Null),
            ("use_cache", true.into()),
        ] {
            equal(root, key, value)?;
        }
        let h = positive(root, "hidden_size")?;
        let q = positive(root, "num_attention_heads")?;
        let kv = positive(root, "num_key_value_heads")?;
        let d = positive(root, "head_dim")?;
        let n = positive(root, "num_hidden_layers")?;
        ensure!(
            q.is_multiple_of(kv) && d.is_multiple_of(2),
            "invalid Qwen3 attention geometry"
        );
        let q_width = q.checked_mul(d).context("Qwen3 query width overflow")?;
        kv.checked_mul(d).context("Qwen3 KV width overflow")?;
        equal(
            root,
            "layer_types",
            serde_json::json!(vec!["full_attention"; n as usize]),
        )?;
        let rope = &root["rope_parameters"];
        exact_keys(rope, &["rope_type", "rope_theta"], "Qwen3 rope_parameters")?;
        equal(rope, "rope_type", "default".into())?;
        let theta = rope["rope_theta"]
            .as_f64()
            .context("invalid Qwen3 rope_theta")? as f32;
        let eps = root["rms_norm_eps"]
            .as_f64()
            .context("invalid Qwen3 rms_norm_eps")? as f32;
        ensure!(
            theta.is_finite() && theta > 0.0 && eps.is_finite() && eps > 0.0,
            "invalid Qwen3 RoPE/norm constants"
        );
        let vocab = positive(root, "vocab_size")?;
        let eos = if root["eos_token_id"].is_null() {
            Vec::new()
        } else {
            eos(&root["eos_token_id"], vocab)?
        };
        Ok(Self {
            abi_version: 1,
            architecture: Architecture::Qwen3,
            hidden: h,
            intermediate: positive(root, "intermediate_size")?,
            vocab,
            q_heads: q,
            kv_heads: kv,
            head_dim: d,
            q_width,
            max_position: positive(root, "max_position_embeddings")?,
            rms_eps: eps,
            rope_theta: theta,
            rotary_dim: d,
            linear_format: LinearFormat::Bf16,
            expert_format: None,
            eos,
            layers: (0..n)
                .map(|state_index| LayerPlan {
                    geometry: None,
                    mixer: Mixer::FullAttention,
                    state_index,
                    rope: true,
                    sliding_window: None,
                    ffn: FfnKind::Dense,
                })
                .collect(),
            moe: None,
            gdn: None,
            glm5_next: None,
            deepseek_v41: None,
            logit_softcap: None,
            per_layer_input: None,
            audio: None,
            vision: None,
            mtp_layers: 0,
            canvas_length: None,
            diffusion: None,
        })
    }
    pub fn qwen(root: &Value, generation: &Value) -> Result<Self> {
        equal(root, "model_type", "qwen3_5".into())?;
        equal(
            root,
            "architectures",
            serde_json::json!(["Qwen3_5ForConditionalGeneration"]),
        )?;
        equal(root, "tie_word_embeddings", false.into())?;
        let t = root.get("text_config").context("missing text_config")?;
        let text = TextGeometry::read_inherited_untied(t, "qwen3_5_text")?;
        Self::from_text(
            Architecture::Qwen35Text,
            text,
            t,
            generation,
            VisionConfig::from_root(root)?,
            LinearFormat::read(root)?,
            None,
        )
    }

    /// Haru's text backbone: the `lm` block of its config, a Qwen3.5 text model with a tied
    /// output embedding and no vision tower.
    pub(crate) fn haru_lm(root: &Value) -> Result<Self> {
        let text = TextGeometry::read_tied(root, "qwen3_5_text")?;
        Self::from_text(
            Architecture::Qwen35Text,
            text,
            root,
            &Value::Null,
            None,
            LinearFormat::Bf16,
            None,
        )
    }

    /// Qwen3-VL: dense full-attention text decoder (GQA, per-head q/k RMSNorm, interleaved mRoPE) with a
    /// deepstack vision tower.
    pub fn qwen3_vl(root: &Value) -> Result<Self> {
        exact_keys(
            root,
            &[
                "architectures",
                "image_token_id",
                "model_type",
                "text_config",
                "tie_word_embeddings",
                "transformers_version",
                "video_token_id",
                "vision_config",
                "vision_end_token_id",
                "vision_start_token_id",
            ],
            "Qwen3-VL config",
        )?;
        equal(
            root,
            "architectures",
            serde_json::json!(["Qwen3VLForConditionalGeneration"]),
        )?;
        equal(root, "tie_word_embeddings", false.into())?;
        let t = root.get("text_config").context("missing text_config")?;
        exact_keys(
            t,
            &[
                "attention_bias",
                "attention_dropout",
                "bos_token_id",
                "dtype",
                "eos_token_id",
                "head_dim",
                "hidden_act",
                "hidden_size",
                "initializer_range",
                "intermediate_size",
                "max_position_embeddings",
                "model_type",
                "num_attention_heads",
                "num_hidden_layers",
                "num_key_value_heads",
                "rms_norm_eps",
                "rope_scaling",
                "rope_theta",
                "use_cache",
                "vocab_size",
            ],
            "Qwen3-VL text_config",
        )?;
        for (key, value) in [
            ("model_type", "qwen3_vl_text".into()),
            ("attention_bias", false.into()),
            ("attention_dropout", 0.0.into()),
            ("dtype", "bfloat16".into()),
            ("hidden_act", "silu".into()),
        ] {
            equal(t, key, value)?;
        }
        let rope = t.get("rope_scaling").context("missing rope_scaling")?;
        exact_keys(
            rope,
            &["mrope_interleaved", "mrope_section", "rope_type"],
            "Qwen3-VL rope_scaling",
        )?;
        equal(rope, "mrope_interleaved", true.into())?;
        equal(rope, "rope_type", "default".into())?;
        let float = |key: &str| -> Result<f32> {
            let value = t
                .get(key)
                .and_then(Value::as_f64)
                .with_context(|| format!("missing/invalid {key}"))?;
            ensure!(
                value.is_finite() && value > 0.0,
                "unsupported {key}: {value}"
            );
            Ok(value as f32)
        };
        let head_dim = positive(t, "head_dim")?;
        let q_heads = positive(t, "num_attention_heads")?;
        let kv_heads = positive(t, "num_key_value_heads")?;
        ensure!(
            q_heads.is_multiple_of(kv_heads),
            "query heads {q_heads} are not a multiple of KV heads {kv_heads}"
        );
        let vision = VisionConfig::from_root(root)?.context("Qwen3-VL vision_config missing")?;
        let section = vision
            .mrope_section
            .context("Qwen3-VL mRoPE section missing")?;
        ensure!(
            section.iter().sum::<u32>() * 2 == head_dim,
            "mRoPE section {section:?} does not cover head_dim {head_dim}"
        );
        Ok(Self {
            abi_version: 1,
            architecture: Architecture::Qwen3Vl,
            hidden: positive(t, "hidden_size")?,
            intermediate: positive(t, "intermediate_size")?,
            vocab: positive(t, "vocab_size")?,
            q_heads,
            kv_heads,
            head_dim,
            q_width: q_heads.checked_mul(head_dim).context("q width overflow")?,
            max_position: positive(t, "max_position_embeddings")?,
            rms_eps: float("rms_norm_eps")?,
            rope_theta: float("rope_theta")?,
            rotary_dim: head_dim,
            linear_format: LinearFormat::Bf16,
            expert_format: None,
            eos: vec![positive(t, "eos_token_id")?],
            vision: Some(vision),
            moe: None,
            gdn: None,
            glm5_next: None,
            deepseek_v41: None,
            logit_softcap: None,
            per_layer_input: None,
            audio: None,
            mtp_layers: 0,
            canvas_length: None,
            diffusion: None,
            layers: (0..positive(t, "num_hidden_layers")?)
                .map(|state_index| LayerPlan {
                    geometry: None,
                    mixer: Mixer::FullAttention,
                    state_index,
                    rope: true,
                    sliding_window: None,
                    ffn: FfnKind::Dense,
                })
                .collect(),
        })
    }
    pub fn minicpm(root: &Value, generation: &Value) -> Result<Self> {
        equal(root, "model_type", "minicpmv4_7".into())?;
        equal(
            root,
            "architectures",
            serde_json::json!(["MiniCPMV4_7ForConditionalGeneration"]),
        )?;
        equal(root, "tie_word_embeddings", false.into())?;
        equal(root, "dtype", "bfloat16".into())?;
        equal(root, "mrope_mode", "canvas".into())?;
        let t = root.get("text_config").context("missing text_config")?;
        // Declared by text_config; the checkpoint contains no mtp.* tensors.
        equal(t, "mtp_num_hidden_layers", 1.into())?;
        equal(t, "mtp_use_dedicated_embeddings", false.into())?;
        let text = TextGeometry::read(t, "qwen3_5_moe_text")?;
        let expert_format = ExpertFormat::read(root)?;
        let linear_format = match expert_format {
            ExpertFormat::Bf16 | ExpertFormat::Bf16Separate => LinearFormat::Bf16,
            ExpertFormat::Fp8W8a16 => LinearFormat::Fp8E4m3Channel,
            ExpertFormat::Fp8W8a16Block { .. } => {
                bail!("MiniCPM does not use F32 block-scale experts")
            }
            ExpertFormat::Fp4E2m1Block { .. } => {
                bail!("MiniCPM does not use E2M1 experts")
            }
        };
        let spec = Self::from_text(
            Architecture::MiniCpmV47,
            text,
            t,
            generation,
            VisionConfig::from_root(root)?,
            linear_format,
            Some(expert_format),
        )?;
        expert_format.check_ignore(root, &spec)?;
        Ok(spec)
    }
    pub(super) fn from_text(
        architecture: Architecture,
        text: TextGeometry,
        t: &Value,
        generation: &Value,
        vision: Option<VisionConfig>,
        linear_format: LinearFormat,
        expert_format: Option<ExpertFormat>,
    ) -> Result<Self> {
        let eos_value = generation
            .get("eos_token_id")
            .filter(|x| !x.is_null())
            .or_else(|| t.get("eos_token_id"))
            .context("missing EOS")?;
        let mtp_layers = match t.get("mtp_num_hidden_layers") {
            Some(n) => {
                let layers = n.as_u64().context("mtp_num_hidden_layers type")?;
                ensure!(layers <= 1, "unsupported mtp_num_hidden_layers {layers}");
                layers as u32
            }
            None => 0,
        };
        Ok(Self {
            mtp_layers,
            abi_version: 1,
            architecture,
            hidden: text.hidden,
            intermediate: text.intermediate,
            vocab: text.vocab,
            q_heads: text.q_heads,
            kv_heads: text.kv_heads,
            head_dim: text.head_dim,
            q_width: text.q_width,
            max_position: text.max_position,
            rms_eps: text.rms_eps,
            rope_theta: text.rope_theta,
            rotary_dim: text.rotary_dim,
            linear_format,
            expert_format,
            eos: eos(eos_value, text.vocab)?,
            layers: text.layers,
            moe: text.moe,
            gdn: Some(text.gdn),
            glm5_next: None,
            deepseek_v41: None,
            logit_softcap: None,
            per_layer_input: None,
            audio: None,
            canvas_length: None,
            diffusion: None,
            vision,
        })
    }
}
