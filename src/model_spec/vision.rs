use super::Architecture;
use super::format::{equal, integer, positive, u32_list};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MiniCpmVision {
    pub image_size: u32,
    pub insert_layer: u32,
    pub slice_start_token: u32,
    pub slice_end_token: u32,
    pub newline_token: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AxialVision {
    pub head_dim: u32,
    pub soft_tokens: u32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub standardize: bool,
    pub clipped_linears: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedVision {
    pub soft_tokens: u32,
    pub rms_eps: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VisionConfig {
    pub depth: u32,
    pub hidden: u32,
    pub heads: u32,
    pub intermediate: u32,
    pub channels: u32,
    pub patch: u32,
    pub temporal_patch: u32,
    pub merge: u32,
    pub output: u32,
    pub position_side: u32,
    pub image_token: u32,
    pub video_token: u32,
    pub start_token: u32,
    pub end_token: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minicpm: Option<MiniCpmVision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axial: Option<AxialVision>,
    /// Encoder blocks whose outputs feed a deepstack merger; empty without deepstack.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deepstack: Vec<u32>,
    /// Interleaved mRoPE section `[t, h, w]` in rotary frequencies of the Qwen3-VL text decoder; Q38's `[11, 11, 10]`
    /// is checked in its text geometry and not stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mrope_section: Option<[u32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unified: Option<UnifiedVision>,
}

impl VisionConfig {
    pub fn validate(&self, architecture: Architecture) -> Result<()> {
        ensure!(
            self.deepstack.is_empty() || architecture == Architecture::Qwen3Vl,
            "deepstack vision taps are bound only for Qwen3-VL"
        );
        match architecture {
            Architecture::Qwen3Vl => {
                ensure!(
                    [
                        self.depth,
                        self.hidden,
                        self.heads,
                        self.intermediate,
                        self.channels,
                        self.patch,
                        self.temporal_patch,
                        self.merge,
                        self.output,
                        self.position_side
                    ] == [27, 1152, 16, 4304, 3, 16, 2, 2, 5120, 48],
                    "unsupported Qwen3-VL vision geometry"
                );
                ensure!(
                    [
                        self.image_token,
                        self.video_token,
                        self.start_token,
                        self.end_token
                    ] == [151655, 151656, 151652, 151653],
                    "unsupported Qwen3-VL image token IDs"
                );
                ensure!(
                    self.deepstack == [8, 16, 24],
                    "unsupported Qwen3-VL deepstack taps: {:?}",
                    self.deepstack
                );
                ensure!(
                    self.mrope_section == Some([24, 20, 20]),
                    "unsupported Qwen3-VL mRoPE section: {:?}",
                    self.mrope_section
                );
                ensure!(self.minicpm.is_none(), "unexpected MiniCPM vision fields");
                ensure!(self.axial.is_none(), "unexpected axial vision fields");
            }
            Architecture::Qwen35Text => {
                ensure!(
                    self.mrope_section.is_none(),
                    "unexpected stored mRoPE section for Q38"
                );
                ensure!(
                    [
                        self.depth,
                        self.hidden,
                        self.heads,
                        self.intermediate,
                        self.channels,
                        self.patch,
                        self.temporal_patch,
                        self.merge,
                        self.position_side
                    ] == [27, 1152, 16, 4304, 3, 16, 2, 2, 48],
                    "unsupported Q38 vision geometry"
                );
                ensure!(
                    [
                        self.image_token,
                        self.video_token,
                        self.start_token,
                        self.end_token
                    ] == [248056, 248057, 248053, 248054],
                    "unsupported Q38 image token IDs"
                );
                ensure!(self.minicpm.is_none(), "unexpected MiniCPM vision fields");
                ensure!(self.axial.is_none(), "unexpected axial vision fields");
            }
            Architecture::MiniCpmV47 => {
                ensure!(self.axial.is_none(), "unexpected axial vision fields");
                ensure!(
                    [
                        self.depth,
                        self.hidden,
                        self.heads,
                        self.intermediate,
                        self.channels,
                        self.patch,
                        self.temporal_patch,
                        self.merge,
                        self.output,
                        self.position_side
                    ] == [27, 1152, 16, 4304, 3, 14, 1, 4, 2048, 70],
                    "unsupported MiniCPM vision geometry"
                );
                ensure!(
                    [
                        self.image_token,
                        self.video_token,
                        self.start_token,
                        self.end_token
                    ] == [248056, 248057, 248078, 248079],
                    "unsupported MiniCPM image token IDs"
                );
                let v = self
                    .minicpm
                    .as_ref()
                    .context("MiniCPM vision configuration missing")?;
                ensure!(
                    v.image_size == 980,
                    "unsupported image_size: {}",
                    v.image_size
                );
                ensure!(
                    v.insert_layer == 6,
                    "unsupported insert_layer_id: {}",
                    v.insert_layer
                );
                ensure!(
                    v.slice_start_token == 248088,
                    "unsupported slice_start_id: {}",
                    v.slice_start_token
                );
                ensure!(
                    v.slice_end_token == 248089,
                    "unsupported slice_end_id: {}",
                    v.slice_end_token
                );
                ensure!(
                    v.newline_token == 198,
                    "unsupported newline_id: {}",
                    v.newline_token
                );
            }
            Architecture::Gemma4 | Architecture::EmbeddingGemma2 => {
                if let Some(unified) = &self.unified {
                    ensure!(
                        architecture == Architecture::Gemma4
                            && self.depth == 0
                            && self.heads == 0
                            && self.intermediate == 0
                            && self.hidden == 3840
                            && self.output == self.hidden
                            && self.channels == 3
                            && self.patch == 48
                            && self.merge == 1
                            && self.temporal_patch == 1
                            && self.position_side == 1120
                            && unified.soft_tokens == 280
                            && unified.rms_eps == 1e-6
                            && self.axial.is_none()
                            && self.minicpm.is_none()
                            && [self.image_token, self.start_token, self.end_token]
                                == [258880, 255999, 258882],
                        "unsupported unified vision geometry"
                    );
                    return Ok(());
                }
                let axial = self
                    .axial
                    .as_ref()
                    .context("axial vision configuration missing")?;
                ensure!(
                    self.depth > 0
                        && self.hidden > 0
                        && self.heads > 0
                        && self.intermediate > 0
                        && self.output > 0
                        && axial.head_dim > 0
                        && axial.head_dim.is_multiple_of(4)
                        && self.heads.checked_mul(axial.head_dim) == Some(self.hidden)
                        && self.channels == 3
                        && self.patch == 16
                        && self.temporal_patch == 1
                        && self.merge == 3
                        && self.position_side > 0
                        && axial.soft_tokens > 0
                        && axial.soft_tokens.checked_mul(9).is_some()
                        && axial.rms_eps.is_finite()
                        && axial.rms_eps > 0.0
                        && axial.rope_theta.is_finite()
                        && axial.rope_theta > 0.0
                        && self.minicpm.is_none(),
                    "unsupported axial vision geometry"
                );
                ensure!(
                    [self.image_token, self.start_token, self.end_token]
                        == [258880, 255999, 258882],
                    "unsupported image token IDs"
                );
            }
            Architecture::Llama
            | Architecture::Qwen3
            | Architecture::Flint
            | Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::Clover
            | Architecture::DiffusionGemma => {
                bail!("vision configuration requires a supported multimodal architecture")
            }
            Architecture::DeepseekV41 => {
                bail!("vision configuration requires a supported multimodal architecture")
            }
        }
        Ok(())
    }

    pub fn patch_elements(&self, architecture: Architecture) -> Result<usize> {
        self.validate(architecture)?;
        Ok((self.channels * self.temporal_patch * self.patch * self.patch) as usize)
    }

    pub fn from_root(root: &Value) -> Result<Option<Self>> {
        let Some(v) = root.get("vision_config") else {
            return Ok(None);
        };
        match v.get("model_type").and_then(Value::as_str) {
            Some("qwen3_5" | "qwen3_5_vision") => {
                Self::qwen_from_root(root, v, Architecture::Qwen35Text).map(Some)
            }
            Some("qwen3_vl") => Self::qwen_from_root(root, v, Architecture::Qwen3Vl).map(Some),
            Some("minicpmv4_7_vision") => Self::minicpm_from_root(root, v).map(Some),
            Some("gemma4_vision") => Self::axial_from_root(root, v).map(Some),
            Some("gemma4_unified_vision") => Self::unified_from_root(root, v).map(Some),
            other => bail!("unsupported vision_config model_type: {other:?}"),
        }
    }

    fn unified_from_root(root: &Value, v: &Value) -> Result<Self> {
        for (key, value) in [
            ("mm_embed_dim", 3840.into()),
            ("mm_posemb_size", 1120.into()),
            ("model_patch_size", 48.into()),
            ("num_soft_tokens", 280.into()),
            ("output_proj_dims", 3840.into()),
            ("patch_size", 16.into()),
            ("pooling_kernel_size", 3.into()),
            ("rms_norm_eps", 1e-6.into()),
        ] {
            equal(v, key, value)?;
        }
        let spec = Self {
            depth: 0,
            hidden: positive(v, "mm_embed_dim")?,
            heads: 0,
            intermediate: 0,
            channels: 3,
            patch: positive(v, "model_patch_size")?,
            temporal_patch: 1,
            merge: 1,
            output: positive(
                root.get("text_config").context("text_config missing")?,
                "hidden_size",
            )?,
            position_side: positive(v, "mm_posemb_size")?,
            image_token: integer(root, "image_token_id")?,
            video_token: integer(root, "video_token_id")?,
            start_token: integer(root, "boi_token_id")?,
            end_token: integer(root, "eoi_token_id")?,
            minicpm: None,
            axial: None,
            unified: Some(UnifiedVision {
                soft_tokens: positive(v, "num_soft_tokens")?,
                rms_eps: 1e-6,
            }),
            deepstack: Vec::new(),
            mrope_section: None,
        };
        spec.validate(Architecture::Gemma4)?;
        Ok(spec)
    }

    fn axial_from_root(root: &Value, v: &Value) -> Result<Self> {
        if root.get("video_token_id").is_some() {
            equal(root, "video_token_id", 258884.into())?;
        }
        for (key, value) in [
            ("attention_bias", false.into()),
            ("attention_dropout", 0.0.into()),
            ("hidden_activation", "gelu_pytorch_tanh".into()),
            ("dtype", "bfloat16".into()),
        ] {
            equal(v, key, value)?;
        }
        let head_dim = positive(v, "head_dim")?;
        let heads = positive(v, "num_attention_heads")?;
        ensure!(
            integer(v, "global_head_dim")? == head_dim
                && integer(v, "num_key_value_heads")? == heads,
            "axial vision requires equal query/key/value head geometry"
        );
        let rope = v
            .get("rope_parameters")
            .context("vision rope_parameters missing")?;
        equal(
            rope,
            "rope_type",
            if root.get("model_type").and_then(Value::as_str) == Some("embedding_gemma2") {
                "axial".into()
            } else {
                "default".into()
            },
        )?;
        let number = |object: &Value, key: &str| -> Result<f32> {
            Ok(object
                .get(key)
                .and_then(Value::as_f64)
                .with_context(|| format!("missing/invalid vision {key}"))? as f32)
        };
        let flag = |key: &str| -> Result<bool> {
            v.get(key)
                .and_then(Value::as_bool)
                .with_context(|| format!("missing/invalid vision {key}"))
        };
        let soft_tokens = positive(root, "vision_soft_tokens_per_image")?;
        ensure!(
            integer(v, "default_output_length")? == soft_tokens,
            "vision output token budgets differ"
        );
        let spec = Self {
            depth: positive(v, "num_hidden_layers")?,
            hidden: positive(v, "hidden_size")?,
            heads,
            intermediate: positive(v, "intermediate_size")?,
            channels: 3,
            patch: positive(v, "patch_size")?,
            temporal_patch: 1,
            merge: positive(v, "pooling_kernel_size")?,
            output: positive(
                root.get("text_config").context("text_config missing")?,
                "hidden_size",
            )?,
            position_side: positive(v, "position_embedding_size")?,
            image_token: integer(root, "image_token_id")?,
            video_token: 258884,
            start_token: integer(root, "boi_token_id")?,
            end_token: integer(root, "eoi_token_id")?,
            minicpm: None,
            axial: Some(AxialVision {
                head_dim,
                soft_tokens,
                rms_eps: number(v, "rms_norm_eps")?,
                rope_theta: number(rope, "rope_theta")?,
                standardize: flag("standardize")?,
                clipped_linears: flag("use_clipped_linears")?,
            }),
            deepstack: Vec::new(),
            mrope_section: None,
            unified: None,
        };
        spec.validate(Architecture::Gemma4)?;
        Ok(spec)
    }

    fn qwen_from_root(root: &Value, v: &Value, architecture: Architecture) -> Result<Self> {
        equal(v, "hidden_act", "gelu_pytorch_tanh".into())?;
        let text_hidden = integer(
            root.get("text_config").context("missing text_config")?,
            "hidden_size",
        )?;
        ensure!(
            integer(v, "out_hidden_size")? == text_hidden,
            "vision out_hidden_size does not feed the text hidden size: {} vs {text_hidden}",
            integer(v, "out_hidden_size")?
        );
        let (deepstack, mrope_section) = if architecture == Architecture::Qwen3Vl {
            let rope = root
                .get("text_config")
                .and_then(|text| text.get("rope_scaling"))
                .context("Qwen3-VL text_config.rope_scaling missing")?;
            let section: [u32; 3] =
                u32_list(rope, "mrope_section")?
                    .try_into()
                    .map_err(|section| {
                        anyhow::anyhow!("mrope_section is not three axes: {section:?}")
                    })?;
            (u32_list(v, "deepstack_visual_indexes")?, Some(section))
        } else {
            equal(v, "deepstack_visual_indexes", serde_json::json!([]))?;
            (Vec::new(), None)
        };
        ensure!(
            integer(v, "num_position_embeddings")? == 2304,
            "unsupported vision position table"
        );
        let spec = Self {
            depth: integer(v, "depth")?,
            hidden: integer(v, "hidden_size")?,
            heads: integer(v, "num_heads")?,
            intermediate: integer(v, "intermediate_size")?,
            channels: integer(v, "in_channels")?,
            patch: integer(v, "patch_size")?,
            temporal_patch: integer(v, "temporal_patch_size")?,
            merge: integer(v, "spatial_merge_size")?,
            output: integer(v, "out_hidden_size")?,
            position_side: 48,
            image_token: integer(root, "image_token_id")?,
            video_token: integer(root, "video_token_id")?,
            start_token: integer(root, "vision_start_token_id")?,
            end_token: integer(root, "vision_end_token_id")?,
            minicpm: None,
            axial: None,
            deepstack,
            mrope_section,
            unified: None,
        };
        spec.validate(architecture)?;
        Ok(spec)
    }

    fn minicpm_from_root(root: &Value, v: &Value) -> Result<Self> {
        equal(v, "hidden_act", "gelu_pytorch_tanh".into())?;
        if let Some(kernel) = v.get("window_kernel_size") {
            ensure!(
                kernel == &serde_json::json!([2, 2]),
                "unsupported window_kernel_size: {kernel:?}"
            );
        }
        let image_size = integer(v, "image_size")?;
        let patch = integer(v, "patch_size")?;
        ensure!(
            patch > 0 && image_size.is_multiple_of(patch),
            "image_size is not a patch multiple"
        );
        // MiniCPMV4_7Config defaults: merge_kernel_size (2, 2), merger_times 1.
        if let Some(kernel) = root.get("merge_kernel_size") {
            ensure!(
                kernel == &serde_json::json!([2, 2]),
                "unsupported merge_kernel_size: {kernel:?}"
            );
        }
        if let Some(times) = root.get("merger_times") {
            ensure!(
                integer(root, "merger_times")? == 1,
                "unsupported merger_times: {times:?}"
            );
        }
        let merge = match root.get("downsample_mode").and_then(Value::as_str) {
            Some("16x") => 4,
            other => bail!("unsupported downsample_mode: {other:?}"),
        };
        let spec = Self {
            depth: integer(v, "num_hidden_layers")?,
            hidden: integer(v, "hidden_size")?,
            heads: integer(v, "num_attention_heads")?,
            intermediate: integer(v, "intermediate_size")?,
            channels: integer(v, "num_channels")?,
            patch,
            temporal_patch: 1,
            merge,
            output: u32::try_from(
                root.get("text_config")
                    .and_then(|t| t.get("hidden_size"))
                    .and_then(Value::as_u64)
                    .context("missing text_config.hidden_size")?,
            )
            .context("hidden_size overflows u32")?,
            position_side: image_size / patch,
            image_token: integer(root, "image_token_id")?,
            video_token: integer(root, "video_token_id")?,
            start_token: integer(root, "image_start_id")?,
            end_token: integer(root, "image_end_id")?,
            minicpm: Some(MiniCpmVision {
                image_size,
                insert_layer: integer(root, "insert_layer_id")?,
                slice_start_token: integer(root, "slice_start_id")?,
                slice_end_token: integer(root, "slice_end_id")?,
                newline_token: integer(root, "newline_id")?,
            }),
            axial: None,
            deepstack: Vec::new(),
            mrope_section: None,
            unified: None,
        };
        spec.validate(Architecture::MiniCpmV47)?;
        Ok(spec)
    }
}
