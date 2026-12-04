//! Normalized model geometry. Device execution remains gated by backend capability.
#[path = "model_spec_audio.rs"]
mod audio;
#[path = "model_spec_clover.rs"]
mod clover;
#[path = "model_spec_deepseek.rs"]
mod deepseek;
#[path = "model_spec_flint.rs"]
mod flint;
#[path = "model_spec_format.rs"]
mod format;
#[path = "model_spec_gemma.rs"]
mod gemma;
#[path = "model_spec_glm.rs"]
mod glm;
#[path = "model_spec_loopvl.rs"]
mod loopvl;
#[path = "model_spec_qwen.rs"]
mod qwen;
#[path = "model_spec_vision.rs"]
mod vision;

pub use audio::{AudioConfig, AudioEncoderConfig, RawAudioConfig};
pub use clover::BlockGeneration;
pub use deepseek::{DeepseekSelectionShape, DeepseekV41Config};
pub(crate) use format::{equal, exact_keys, positive, u32_list};
pub use gemma::DiffusionConfig;
pub use glm::Glm5NextConfig;
pub use vision::{AxialVision, MiniCpmVision, UnifiedVision, VisionConfig};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fs, path::Path};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Architecture {
    Llama,
    Qwen3,
    Qwen35Text,
    MiniCpmV47,
    Flint,
    Glm5Next,
    LoopVl,
    DeepseekV41,
    Gemma4,
    EmbeddingGemma2,
    Clover,
    DiffusionGemma,
    Qwen3Vl,
}
impl Architecture {
    /// Architectures with a bound MTP decode path.
    pub fn mtp_decode(self) -> bool {
        matches!(self, Self::Qwen35Text | Self::Glm5Next | Self::DeepseekV41)
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Mixer {
    FullAttention,
    Gdn,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MoeConfig {
    pub experts: u32,
    pub experts_per_tok: u32,
    pub expert_intermediate: u32,
    pub shared_intermediate: u32,
    #[serde(
        default = "RouterScore::softmax",
        skip_serializing_if = "RouterScore::is_softmax"
    )]
    pub score: RouterScore,
    pub shared_gate: bool,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RouterScore {
    Softmax,
    Sigmoid,
    SqrtSoftplus,
}
impl RouterScore {
    fn softmax() -> Self {
        Self::Softmax
    }
    fn is_softmax(&self) -> bool {
        *self == Self::Softmax
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SwigluRounding {
    Twice,
    Once,
    ClampedTwice,
    ClampedOnce,
    /// tanh-GELU gated product with two BF16 roundings (gelu_pytorch_tanh).
    GeluTwice,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutedWeightBoundary {
    AfterDownBf16,
    BeforeContributionBf16,
    BeforeDownQuantization,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum LinearFormat {
    Bf16,
    Fp8E4m3Block {
        block: [u32; 2],
        scale_dtype: safetensors::Dtype,
    },
    /// compressed-tensors FP8_DYNAMIC per-output-channel weights plus token activations.
    Fp8E4m3Channel,
    /// ModelOpt NVFP4 packed E2M1 weights (`U8 [N, K/2]`), E4M3 group-16 scales, F32 global scale.
    NvFp4,
}
/// Routed-expert checkpoint layout: fused or separate BF16 tensors, per-channel BF16 scales,
/// block scales beside per-expert E4M3 weights, or block scales beside per-expert E2M1 weights.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExpertFormat {
    Bf16,
    Bf16Separate,
    Fp8W8a16,
    Fp8W8a16Block {
        block: [u32; 2],
        scale_dtype: safetensors::Dtype,
    },
    /// Per-expert E2M1 weights packed two values per byte, with block scales beside them.
    Fp4E2m1Block {
        block: [u32; 2],
        scale_dtype: safetensors::Dtype,
    },
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GdnConfig {
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerPlan {
    pub mixer: Mixer,
    pub state_index: u32,
    pub rope: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sliding_window: Option<u32>,
    pub ffn: FfnKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<LayerGeometry>,
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RopeSpec {
    pub theta: f32,
    pub pairs: u32,
    pub pair_stride: u32,
    pub denominator: u32,
}
impl RopeSpec {
    /// `[capacity, head_dim]` rows of `cos[0..head_dim/2] | sin[0..head_dim/2]`; frequencies
    /// `theta^(-2i/denominator)` for the first `pairs` indices and zero (cos 1, sin 0) for the rest,
    /// evaluated in F32; element `i` pairs with `i + head_dim/2`.
    pub fn table(&self, head_dim: u32, capacity: usize) -> Result<Vec<half::bf16>> {
        let half = head_dim / 2;
        ensure!(
            head_dim.is_multiple_of(2) && self.pair_stride == half && self.pairs <= half,
            "rope spec {self:?} does not fit head_dim {head_dim}"
        );
        let inv: Vec<f32> = (0..half)
            .map(|i| {
                if i < self.pairs {
                    1.0 / self.theta.powf((2 * i) as f32 / self.denominator as f32)
                } else {
                    0.0
                }
            })
            .collect();
        let mut table = Vec::with_capacity(capacity * head_dim as usize);
        for position in 0..capacity {
            let position = position as f32;
            table.extend(
                inv.iter()
                    .map(|f| half::bf16::from_f32((position * f).cos())),
            );
            table.extend(
                inv.iter()
                    .map(|f| half::bf16::from_f32((position * f).sin())),
            );
        }
        Ok(table)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerGeometry {
    pub head_dim: u32,
    pub intermediate: u32,
    pub rope: RopeSpec,
    pub kv_reader: bool,
    /// Per-layer KV head count; absent means the model-wide `kv_heads`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_heads: Option<u32>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum FfnKind {
    Dense,
    Moe,
}

#[test]
fn block_generation_requires_publisher_penalties_and_bounded_state() -> Result<()> {
    let root = serde_json::from_str(include_str!("../tests/fixtures/clover_config.json"))?;
    let generation: Value = serde_json::from_str(include_str!(
        "../tests/fixtures/clover_generation_config.json"
    ))?;
    let policy = BlockGeneration::clover(&root, &generation)?;
    ensure!(
        policy.presence == 0.9
            && policy.frequency == 0.0
            && policy.repetition == 1.05
            && policy.length_start == 8192
            && policy.length_window == 8192
            && policy.close_start == 4096
            && policy.close_window == 4096
            && policy.close_token == 248069
            && policy.mask == 151669
            && policy.eos == [248044, 248046]
            && policy.threshold == 0.95,
        "publisher generation definition differs"
    );
    for key in [
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "pad_token_id",
        "eos_token_id",
        "dllm_length_penalty_window",
        "dllm_think_end_token_id",
    ] {
        let mut missing = generation.clone();
        missing.as_object_mut().unwrap().remove(key);
        ensure!(
            BlockGeneration::clover(&root, &missing).is_err(),
            "accepted missing {key}"
        );
    }
    let mut stopped = generation.clone();
    stopped["stop_token_ids"] = serde_json::json!([17, 248044, 17]);
    let spec = ModelSpec::clover(&root, &stopped)?;
    let stopped_policy = BlockGeneration::clover(&root, &stopped)?;
    ensure!(
        spec.eos == [17, 248044, 248046]
            && stopped_policy.eos == spec.eos
            && spec.config().eos_token_id == spec.eos,
        "Clover sampler and host generation stop sets differ"
    );
    stopped["stop_token_ids"] = serde_json::json!([]);
    ensure!(
        ModelSpec::clover(&root, &stopped)?.eos == policy.eos,
        "empty extra stop set changes EOS"
    );
    for stops in [serde_json::json!([spec.vocab]), serde_json::json!([-1])] {
        stopped["stop_token_ids"] = stops;
        ensure!(
            ModelSpec::clover(&root, &stopped).is_err()
                && BlockGeneration::clover(&root, &stopped).is_err(),
            "accepted invalid Clover stop token"
        );
    }
    let mut invalid = policy;
    invalid.rows = 33;
    ensure!(
        invalid.validate().is_err(),
        "accepted block beyond warp extent"
    );
    invalid.rows = 32;
    invalid.close_token = invalid.vocab;
    ensure!(invalid.validate().is_err(), "accepted count-table overflow");
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelSpec {
    pub abi_version: u32,
    pub architecture: Architecture,
    pub hidden: u32,
    pub intermediate: u32,
    pub vocab: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub q_width: u32,
    pub max_position: u32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rotary_dim: u32,
    pub linear_format: LinearFormat,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_format: Option<ExpertFormat>,
    pub eos: Vec<u32>,
    pub layers: Vec<LayerPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<MoeConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gdn: Option<GdnConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glm5_next: Option<Glm5NextConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deepseek_v41: Option<DeepseekV41Config>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit_softcap: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_layer_input: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canvas_length: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diffusion: Option<DiffusionConfig>,
    #[serde(default)]
    /// Declared MTP decoder layers; 0 when the checkpoint ships none.
    pub mtp_layers: u32,
    pub vision: Option<VisionConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioConfig>,
}

impl ModelSpec {
    pub fn swiglu_rounding(&self) -> SwigluRounding {
        match self.architecture {
            Architecture::Flint | Architecture::Clover => SwigluRounding::Once,
            Architecture::Glm5Next | Architecture::DeepseekV41 => SwigluRounding::ClampedTwice,
            Architecture::Llama
            | Architecture::Qwen3
            | Architecture::Qwen35Text
            | Architecture::MiniCpmV47
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::Qwen3Vl => SwigluRounding::Twice,
            Architecture::DiffusionGemma => SwigluRounding::GeluTwice,
        }
    }

    pub fn swiglu_limit(&self) -> f32 {
        match self.architecture {
            Architecture::Glm5Next => self
                .glm5_next
                .as_ref()
                .map_or(0.0, |config| config.swiglu_limit),
            Architecture::DeepseekV41 => self
                .deepseek_v41
                .as_ref()
                .map_or(0.0, |config| config.swiglu_limit),
            Architecture::Llama
            | Architecture::Qwen3
            | Architecture::Qwen35Text
            | Architecture::MiniCpmV47
            | Architecture::Flint
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::Clover
            | Architecture::DiffusionGemma
            | Architecture::Qwen3Vl => 0.0,
        }
    }

    /// The GLM-5.3 draft layer's routed scaling, SwiGLU limit and RMS norm eps.
    pub fn glm_mtp_constants(&self) -> Result<(f32, f32, f32)> {
        let glm = self
            .glm5_next
            .as_ref()
            .context("the spec holds no GLM-5.3 config")?;
        Ok((glm.routed_scaling_factor, glm.swiglu_limit, self.rms_eps))
    }

    pub fn routed_weight_boundary(&self) -> RoutedWeightBoundary {
        match self.architecture {
            Architecture::Flint | Architecture::Glm5Next | Architecture::Clover => {
                RoutedWeightBoundary::BeforeContributionBf16
            }
            Architecture::DeepseekV41 => RoutedWeightBoundary::BeforeDownQuantization,
            Architecture::Llama
            | Architecture::Qwen3
            | Architecture::Qwen35Text
            | Architecture::MiniCpmV47
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::DiffusionGemma
            | Architecture::Qwen3Vl => RoutedWeightBoundary::AfterDownBf16,
        }
    }

    /// `Config` view for the model/CLI surface; does not relax Config::read's Llama validation.
    pub fn config(&self) -> crate::config::Config {
        crate::config::Config {
            model_type: match self.architecture {
                Architecture::Llama => "llama",
                Architecture::Qwen3 => "qwen3",
                Architecture::Qwen35Text => "qwen3_5_text",
                Architecture::MiniCpmV47 => "qwen3_5_moe_text",
                Architecture::Flint => "flint",
                Architecture::Glm5Next => "glm5_next_text",
                Architecture::LoopVl => "hrm_text",
                Architecture::DeepseekV41 => "deepseek_v41_text",
                Architecture::Gemma4 => "gemma4_text",
                Architecture::EmbeddingGemma2 => "embedding_gemma2_text",
                Architecture::Clover => "clover_moe",
                Architecture::DiffusionGemma => "diffusion_gemma_text",
                Architecture::Qwen3Vl => "qwen3_vl_text",
            }
            .into(),
            hidden_size: self.hidden as usize,
            intermediate_size: self.intermediate as usize,
            num_hidden_layers: self.layers.len(),
            num_attention_heads: self.q_heads as usize,
            num_key_value_heads: self.kv_heads as usize,
            head_dim: self.head_dim as usize,
            vocab_size: self.vocab as usize,
            max_position_embeddings: self.max_position as usize,
            rms_norm_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            rope_scaling: None,
            hidden_act: if matches!(
                self.architecture,
                Architecture::Gemma4 | Architecture::EmbeddingGemma2
            ) {
                "gelu_pytorch_tanh"
            } else {
                "silu"
            }
            .into(),
            tie_word_embeddings: self.architecture == Architecture::Gemma4,
            torch_dtype: "bfloat16".into(),
            eos_token_id: self.eos.clone(),
            attention_bias: false,
            mlp_bias: false,
        }
    }
    pub fn read(dir: &Path) -> Result<Self> {
        let root: Value = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
        if root.get("model_type").and_then(Value::as_str) == Some("qwen3") {
            return Self::qwen3(&root);
        }
        if root.get("model_type").and_then(Value::as_str) == Some("llama") {
            let c = crate::config::Config::read(dir)?;
            return Self::from_llama(&c);
        }
        if root.get("model_type").and_then(Value::as_str) == Some("haru") {
            return Ok(crate::haru::HaruConfig::from_value(&root)?.lm);
        }
        let path = dir.join("generation_config.json");
        let generation = if path.exists() {
            serde_json::from_slice(&fs::read(path)?)?
        } else {
            Value::Null
        };
        if root.get("model_type").and_then(Value::as_str) == Some("minicpmv4_7") {
            Self::minicpm(&root, &generation)
        } else if root.get("model_type").and_then(Value::as_str) == Some("flint") {
            Self::flint(&root, &generation)
        } else if root.get("model_type").and_then(Value::as_str) == Some("glm5_next") {
            Self::glm5_next(&root, &generation)
        } else if root.get("model_type").and_then(Value::as_str) == Some("loopvl") {
            Self::loopvl(&root, &generation)
        } else if root.get("model_type").and_then(Value::as_str) == Some("deepseek_v41") {
            Self::deepseek_v41(&root, &generation)
        } else if root.get("model_type").and_then(Value::as_str) == Some("embedding_gemma2") {
            Self::embedding_gemma2(&root, &generation)
        } else if matches!(
            root.get("model_type").and_then(Value::as_str),
            Some("gemma4" | "gemma4_unified")
        ) {
            Self::gemma4(&root, &generation)
        } else if root.get("model_type").and_then(Value::as_str) == Some("clover_moe") {
            Self::clover(&root, &generation)
        } else if root.get("model_type").and_then(Value::as_str) == Some("diffusion_gemma") {
            Self::diffusion_gemma(&root, &generation)
        } else if root.get("model_type").and_then(Value::as_str) == Some("qwen3_vl") {
            Self::qwen3_vl(&root)
        } else {
            Self::qwen(&root, &generation)
        }
    }
    pub fn from_llama(c: &crate::config::Config) -> Result<Self> {
        let u = |n: usize| u32::try_from(n).context("Llama dimension overflows u32");
        Ok(Self {
            abi_version: 1,
            architecture: Architecture::Llama,
            hidden: u(c.hidden_size)?,
            intermediate: u(c.intermediate_size)?,
            vocab: u(c.vocab_size)?,
            q_heads: u(c.num_attention_heads)?,
            kv_heads: u(c.num_key_value_heads)?,
            head_dim: u(c.head_dim)?,
            q_width: u(c.hidden_size)?,
            max_position: u(c.max_position_embeddings)?,
            rms_eps: c.rms_norm_eps,
            rope_theta: c.rope_theta,
            rotary_dim: u(c.head_dim)?,
            linear_format: LinearFormat::Bf16,
            expert_format: None,
            eos: c.eos_token_id.clone(),
            vision: None,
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
            layers: (0..u(c.num_hidden_layers)?)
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
}

#[cfg(test)]
#[path = "model_spec_diffusion_rope_tests.rs"]
mod diffusion_rope_tests;

#[cfg(test)]
#[path = "model_spec_glm_mtp_tests.rs"]
mod glm_mtp_tests;

#[cfg(test)]
#[path = "model_spec_qwen35_config_tests.rs"]
mod qwen35_config_tests;
