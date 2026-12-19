use super::backend::{DinoEncoderStorage, DinoWorkspaceStorage};
use super::{
    AffineWeights, Arc, BiasedWeight, Blas, CommonOpsRef, Context, CudaContext, CudaFunction,
    CudaModule, CudaSlice, CudaStream, Device, DevicePtr, Flash, LinearBiasMode, PushKernelArg,
    Result, SafetensorsLoader, Score, Shape, Tensor, TensorMut, UnbiasedWeight, bf16, cubin, dense,
    dense_at, ensure, grid, load_affine_weights, load_biased_weight, size_of, stage_view,
};

#[derive(Clone, Debug, serde::Deserialize)]
pub struct VisionEncoderConfig {
    pub hidden_act: String,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub key_bias: bool,
    pub layer_norm_eps: f32,
    pub mlp_bias: bool,
    pub model_type: String,
    pub num_attention_heads: u32,
    pub num_channels: u32,
    pub num_hidden_layers: usize,
    pub num_register_tokens: usize,
    pub patch_size: u32,
    pub proj_bias: bool,
    pub query_bias: bool,
    pub rope_theta: f32,
    pub use_gated_mlp: bool,
    pub value_bias: bool,
    #[serde(skip)]
    pub position_size: u32,
}

impl VisionEncoderConfig {
    pub fn from_dir(dir: &std::path::Path) -> Result<Self> {
        let definition: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        if definition["model_type"] != "dinov3_vit" {
            return Self::from_absolute_definition(&definition);
        }
        let cfg: Self = serde_json::from_value(definition)?;
        ensure!(
            cfg.model_type == "dinov3_vit"
                && ((cfg.hidden_act == "silu" && cfg.use_gated_mlp)
                    || (cfg.hidden_act == "gelu" && !cfg.use_gated_mlp))
                && cfg.query_bias
                && !cfg.key_bias
                && cfg.value_bias
                && cfg.proj_bias
                && cfg.mlp_bias
                && cfg.hidden_size > 0
                && cfg.intermediate_size >= cfg.hidden_size
                && cfg.num_attention_heads > 0
                && cfg.hidden_size.is_multiple_of(cfg.num_attention_heads)
                && (cfg.hidden_size / cfg.num_attention_heads).is_multiple_of(4)
                && cfg.patch_size > 0
                && cfg.num_channels == 3
                && cfg.num_hidden_layers > 0
                && cfg.layer_norm_eps.is_finite()
                && cfg.layer_norm_eps > 0.0
                && cfg.rope_theta.is_finite()
                && cfg.rope_theta > 0.0,
            "unsupported DINOv3 configuration"
        );
        Ok(cfg)
    }

    fn from_absolute_definition(d: &serde_json::Value) -> Result<Self> {
        let clip = d["model_type"] == "clip";
        ensure!(
            (clip && d["architectures"] == serde_json::json!(["CLIPModel"]))
                || (d["model_type"] == "dinov2"
                    && d["architectures"] == serde_json::json!(["Dinov2Model"])),
            "unsupported absolute-position vision definition"
        );
        let c = if clip { &d["vision_config"] } else { d };
        let integer = |key: &str| -> Result<u32> {
            u32::try_from(
                c[key]
                    .as_u64()
                    .with_context(|| format!("missing vision {key}"))?,
            )
            .context("vision integer extent overflow")
        };
        let cfg = Self {
            hidden_act: c["hidden_act"]
                .as_str()
                .context("vision activation missing")?
                .into(),
            hidden_size: integer("hidden_size")?,
            intermediate_size: if clip {
                integer("intermediate_size")?
            } else {
                ensure!(
                    c["mlp_ratio"].as_f64() == Some(4.0),
                    "unsupported vision MLP ratio"
                );
                integer("hidden_size")?
                    .checked_mul(4)
                    .context("vision MLP overflow")?
            },
            key_bias: true,
            layer_norm_eps: c["layer_norm_eps"]
                .as_f64()
                .context("vision norm epsilon missing")? as f32,
            mlp_bias: true,
            model_type: d["model_type"]
                .as_str()
                .context("vision model_type missing")?
                .into(),
            num_attention_heads: integer("num_attention_heads")?,
            num_channels: 3,
            num_hidden_layers: integer("num_hidden_layers")? as usize,
            num_register_tokens: 0,
            patch_size: integer("patch_size")?,
            proj_bias: true,
            query_bias: true,
            rope_theta: 0.0,
            use_gated_mlp: false,
            value_bias: true,
            position_size: integer("image_size")?,
        };
        ensure!(
            cfg.hidden_size == 1024
                && cfg.intermediate_size == 4096
                && cfg.num_attention_heads == 16
                && cfg.num_hidden_layers == 24
                && cfg.patch_size == 14
                && cfg.position_size == if clip { 224 } else { 518 }
                && cfg.hidden_act == if clip { "quick_gelu" } else { "gelu" }
                && cfg.layer_norm_eps == if clip { 1e-5 } else { 1e-6 },
            "unsupported absolute-position vision geometry"
        );
        if clip {
            let t = &d["text_config"];
            ensure!(
                d["projection_dim"] == 768
                    && t["hidden_size"] == 768
                    && t["intermediate_size"] == 3072
                    && t["num_hidden_layers"] == 12
                    && t["num_attention_heads"] == 12
                    && t["max_position_embeddings"] == 77
                    && t["vocab_size"] == 49408,
                "unsupported full CLIP catalogue geometry"
            );
        } else {
            ensure!(
                c["qkv_bias"] == true && c["use_swiglu_ffn"] == false && c["num_channels"] == 3,
                "unsupported DINOv2 projection/activation contract"
            );
        }
        Ok(cfg)
    }

    pub fn head_dim(&self) -> u32 {
        self.hidden_size / self.num_attention_heads
    }

    pub fn patch_dim(&self) -> u32 {
        self.num_channels * self.patch_size * self.patch_size
    }

    pub fn prefix_rows(&self) -> usize {
        1 + self.num_register_tokens
    }

    pub fn patch_rows(&self, image_side: u32) -> Result<u32> {
        ensure!(
            image_side > 0 && image_side.is_multiple_of(self.patch_size),
            "image_side {image_side} not divisible by patch_size {}",
            self.patch_size
        );
        let grid = image_side / self.patch_size;
        grid.checked_mul(grid).context("DINOv3 patch_rows overflow")
    }

    pub fn total_rows(&self, image_side: u32) -> Result<u32> {
        u32::try_from(self.prefix_rows())?
            .checked_add(self.patch_rows(image_side)?)
            .context("DINOv3 total_rows overflow")
    }

    pub fn expected_loaded_elements(&self) -> usize {
        let h = self.hidden_size as usize;
        let inter = self.intermediate_size as usize;
        let patch_dim = self.patch_dim() as usize;
        let prefix = self.prefix_rows() * h;
        let clip = self.model_type == "clip";
        let patch_embed = h * patch_dim + if clip { 0 } else { h };
        let mlp_projections = if self.use_gated_mlp { 3 } else { 2 };
        let per_layer = 2 * (2 * h)
            + 4 * (h * h)
            + (3 + usize::from(self.key_bias)) * h
            + if clip { 0 } else { 2 * h }
            + mlp_projections * (inter * h)
            + (mlp_projections - 1) * inter
            + h;
        let final_norm = 2 * h;
        let positions = if self.position_size > 0 {
            ((self.position_size / self.patch_size).pow(2) as usize + 1) * h
        } else {
            0
        };
        prefix
            + patch_embed
            + self.num_hidden_layers * per_layer
            + final_norm
            + positions
            + if clip { 2 * h } else { 0 }
    }

    pub fn workspace_bytes(&self, image_side: u32) -> Result<usize> {
        let rows = self.total_rows(image_side)? as usize;
        let hu = self.hidden_size as usize;
        let patch_elems = self.patch_rows(image_side)? as usize * self.patch_dim() as usize;
        let scalar_bytes = if self.use_gated_mlp { 2 } else { 4 };
        let mlp_buffers = if self.use_gated_mlp { 3 } else { 2 };
        Ok(patch_elems * size_of::<f32>()
            + patch_elems * scalar_bytes
            + (if self.position_size > 0 { 3 } else { 5 }) * rows * hu * scalar_bytes
            + mlp_buffers * rows * self.intermediate_size as usize * scalar_bytes
            + usize::from(self.position_size == 0) * rows * self.head_dim() as usize * scalar_bytes
            + (if self.model_type == "clip" { 1 } else { rows }) * hu * size_of::<f32>())
    }
}

type VisionLayerTap<'a, T> = dyn FnMut(usize, &CudaSlice<T>) -> Result<()> + 'a;
#[cfg(feature = "cuda")]
pub(super) type VisionEncoderTap<'a> = dyn FnMut(usize, usize, &CudaSlice<f32>) -> Result<()> + 'a;

pub(super) struct VisionEncoderLayer<T: DinoScalar> {
    pub(super) norm1: AffineWeights<T>,
    q: BiasedWeight<T>,
    k: UnbiasedWeight<T>,
    k_bias: Option<CudaSlice<T>>,
    v: BiasedWeight<T>,
    o: BiasedWeight<T>,
    pub(super) scale1: CudaSlice<T>,
    pub(super) norm2: AffineWeights<T>,
    gate: Option<BiasedWeight<T>>,
    up: BiasedWeight<T>,
    down: BiasedWeight<T>,
    pub(super) scale2: CudaSlice<T>,
}

pub(super) struct DinoWorkspace<T: DinoScalar> {
    pixel_packed: CudaSlice<f32>,
    patches: CudaSlice<T>,
    pub(super) x_a: CudaSlice<T>,
    x_b: CudaSlice<T>,
    x_c: CudaSlice<T>,
    k_cache: CudaSlice<T>,
    v_cache: CudaSlice<T>,
    mlp_a: CudaSlice<T>,
    mlp_b: CudaSlice<T>,
    mlp_c: CudaSlice<T>,
    rope_table: CudaSlice<T>,
    pub(super) feature1: CudaSlice<f32>,
    pub(super) flash_d64: T::Attention,
    pub(super) completed_encodes: u64,
}

pub(super) struct DinoKernels {
    add: CudaFunction,
    unit_norm: CudaFunction,
    ordered_linear: CudaFunction,
    rotary_prefix: CudaFunction,
    patch_rows: CudaFunction,
    pub(super) gelu: CudaFunction,
    channel_scale_residual: CudaFunction,
    layer_norm_f32: CudaFunction,
    upcast_f32: CudaFunction,
    silu_mul_split: CudaFunction,
}

impl DinoKernels {
    fn bind<T: DinoScalar>(
        ctx: &Arc<CudaContext>,
        vis_mod: &Arc<CudaModule>,
        common: &CommonOpsRef,
        clip: bool,
    ) -> Result<Self> {
        let q38_mod = common.q38_common_module();
        let act_mod = common.act_module();
        let norm_mod = cubin::module(ctx, "norm")?;
        let rope_mod = cubin::module(ctx, "rope")?;
        Ok(Self {
            add: cubin::bind(q38_mod, "q38_common", "add_scale_f32")?,
            unit_norm: cubin::bind(&norm_mod, "norm", "l2_norm_scale_f32")?,
            ordered_linear: cubin::bind(vis_mod, "vision_ops", "linear_ordered_f32")?,
            rotary_prefix: cubin::bind(
                &rope_mod,
                "rope",
                if T::F32 {
                    "rotary_prefix_kv_f32"
                } else {
                    "rotary_prefix_kv"
                },
            )?,
            patch_rows: cubin::bind(
                vis_mod,
                "vision_ops",
                if T::F32 {
                    "vision_patch_rows_f32"
                } else {
                    "vision_patch_rows"
                },
            )?,
            gelu: cubin::bind(
                vis_mod,
                "vision_ops",
                if clip {
                    "vision_bias_quick_gelu_f32"
                } else {
                    "vision_bias_gelu_f32"
                },
            )?,
            channel_scale_residual: cubin::bind(
                q38_mod,
                "q38_common",
                if T::F32 {
                    "channel_scale_residual_f32"
                } else {
                    "channel_scale_residual_bf16"
                },
            )?,
            layer_norm_f32: cubin::bind(q38_mod, "q38_common", "q38_layer_norm_f32")?,
            upcast_f32: cubin::bind(vis_mod, "vision_ops", "vision_upcast_f32")?,
            silu_mul_split: cubin::bind(act_mod, "act", "silu_mul_split")?,
        })
    }
}

pub(super) struct DinoEncoder<T: DinoScalar> {
    pub(super) cfg: VisionEncoderConfig,
    pub(super) image_side: u32,
    prefix_tokens: CudaSlice<T>,
    positions: CudaSlice<T>,
    pre_norm: Option<AffineWeights<T>>,
    unit_gamma: CudaSlice<f32>,
    patch_embed: BiasedWeight<T>,
    pub(super) layers: Vec<VisionEncoderLayer<T>>,
    final_norm: AffineWeights<T>,
    common: CommonOpsRef,
    final_affine: bool,
    pub(super) kernels: DinoKernels,
}

pub struct DinoV3Output {
    pub layer0: Option<Vec<f32>>,
    pub layer15: Option<Vec<f32>>,
    pub feature1: Vec<f32>,
}

impl<T: DinoScalar> DinoEncoder<T> {
    pub fn load(
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
        cfg: VisionEncoderConfig,
        image_side: u32,
        safetensors_bytes: &[u8],
        final_affine: bool,
    ) -> Result<(Self, DinoWorkspace<T>)> {
        ensure!(
            T::F32 != cfg.use_gated_mlp,
            "DINO scalar/MLP contract requires F32 GELU or BF16 gated SiLU"
        );
        ensure!(
            T::F32 || !device.info.arch.fp16_stored_half(),
            "BF16 DinoEncoder requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        let vis_mod = cubin::module(&device.ctx, "vision_ops")?;
        let f32_bias = if T::F32 {
            Some(cubin::bind(&vis_mod, "vision_ops", "vision_bias_f32")?)
        } else {
            None
        };
        let s = &device.stream;
        let h = cfg.hidden_size;
        let hu = h as usize;
        let inter = cfg.intermediate_size;
        let inter_u = inter as usize;
        let patch = cfg.patch_size;
        let patch_u = patch as usize;
        let patch_dim = cfg.patch_dim();
        let patch_rows = cfg.patch_rows(image_side)?;
        let rows = cfg.total_rows(image_side)?;
        let patches_side = image_side / patch;

        let absolute = cfg.position_size > 0;
        let clip = cfg.model_type == "clip";
        ensure!(
            !absolute || (T::F32 && final_affine),
            "absolute positions require F32 and learned output norm"
        );
        ensure!(
            !absolute || image_side == if clip { 224 } else { 756 },
            "unsupported absolute vision input size"
        );
        let mut loader = SafetensorsLoader::new(safetensors_bytes)?;
        if absolute {
            loader.validate_absolute_vision(&cfg)?;
        }
        let prefix_tokens = if clip {
            loader.take_scalar::<T>(s, "vision_model.embeddings.class_embedding", &[hu])?
        } else if absolute {
            loader.remove_unused("embeddings.mask_token", &[1, hu])?;
            loader.take_scalar::<T>(s, "embeddings.cls_token", &[1, 1, hu])?
        } else {
            let cls = loader.take_scalar::<T>(s, "embeddings.cls_token", &[1, 1, hu])?;
            let reg = loader.take_scalar::<T>(
                s,
                "embeddings.register_tokens",
                &[1, cfg.num_register_tokens, hu],
            )?;
            loader.remove_unused("embeddings.mask_token", &[1, 1, hu])?;
            let mut host = s.clone_dtoh(&cls)?;
            host.extend(s.clone_dtoh(&reg)?);
            s.clone_htod(&host)?
        };
        let positions = if absolute {
            let source_side = (cfg.position_size / patch) as usize;
            let name = if clip {
                "vision_model.embeddings.position_embedding.weight"
            } else {
                "embeddings.position_embeddings"
            };
            let shape = if clip {
                vec![257, hu]
            } else {
                vec![1, 1370, hu]
            };
            let source = loader.take_f32_host(name, &shape)?;
            let source_bytes = source.len() * size_of::<f32>();
            let host = if cfg.position_size == image_side {
                source
            } else {
                let mut host = source[..hu].to_vec();
                host.extend(crate::media::vision_input::resize_bicubic_hwc_f32(
                    &source[hu..],
                    [source_side, source_side, hu],
                    [patches_side as usize, patches_side as usize],
                )?);
                host
            };
            loader.runtime_bytes =
                loader.runtime_bytes - source_bytes + host.len() * size_of::<T>();
            s.clone_htod(&host.into_iter().map(T::from_float).collect::<Vec<_>>())?
        } else {
            s.alloc_zeros(0)?
        };
        let pre_norm = if clip {
            Some(load_affine_weights(
                &mut loader,
                s,
                "vision_model.pre_layrnorm",
                h,
            )?)
        } else {
            None
        };
        let patch_name = if clip {
            "vision_model.embeddings.patch_embedding"
        } else if absolute {
            "embeddings.patch_embeddings.projection"
        } else {
            "embeddings.patch_embeddings"
        };
        let patch_embed = if clip {
            BiasedWeight {
                weight: loader.take_scalar(
                    s,
                    &format!("{patch_name}.weight"),
                    &[hu, 3, patch_u, patch_u],
                )?,
                bias: s.alloc_zeros(0)?,
                f32_bias: None,
                shape: [h, patch_dim],
                bias_mode: LinearBiasMode::AfterOutputRound,
            }
        } else {
            load_biased_weight(
                &mut loader,
                s,
                patch_name,
                [h, patch_dim],
                &[hu, cfg.num_channels as usize, patch_u, patch_u],
                LinearBiasMode::AfterOutputRound,
                f32_bias.as_ref(),
            )?
        };
        patch_embed.prepare(s, blas, patch_rows)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = if clip {
                format!("vision_model.encoder.layers.{i}")
            } else if absolute {
                format!("encoder.layer.{i}")
            } else {
                format!("layer.{i}")
            };
            let attention = |name: &str| -> String {
                if clip {
                    format!(
                        "{p}.self_attn.{}_proj",
                        if name == "o" { "out" } else { name }
                    )
                } else if absolute {
                    format!(
                        "{p}.attention.{}",
                        match name {
                            "q" => "attention.query",
                            "k" => "attention.key",
                            "v" => "attention.value",
                            _ => "output.dense",
                        }
                    )
                } else {
                    format!("{p}.attention.{name}_proj")
                }
            };
            let norm1 = load_affine_weights(
                &mut loader,
                s,
                &format!("{p}.{}", if clip { "layer_norm1" } else { "norm1" }),
                h,
            )?;
            let q = load_biased_weight(
                &mut loader,
                s,
                &attention("q"),
                [h, h],
                &[hu, hu],
                LinearBiasMode::BeforeOutputRound,
                f32_bias.as_ref(),
            )?;
            let k = UnbiasedWeight::load(&mut loader, s, &attention("k"), [h, h])?;
            let k_bias = if cfg.key_bias {
                Some(loader.take_scalar(s, &format!("{}.bias", attention("k")), &[hu])?)
            } else {
                None
            };
            let v = load_biased_weight(
                &mut loader,
                s,
                &attention("v"),
                [h, h],
                &[hu, hu],
                LinearBiasMode::BeforeOutputRound,
                f32_bias.as_ref(),
            )?;
            let o = load_biased_weight(
                &mut loader,
                s,
                &attention("o"),
                [h, h],
                &[hu, hu],
                LinearBiasMode::BeforeOutputRound,
                f32_bias.as_ref(),
            )?;
            let scale1 = if clip {
                s.alloc_zeros(0)?
            } else {
                loader.take_scalar::<T>(s, &format!("{p}.layer_scale1.lambda1"), &[hu])?
            };
            let norm2 = load_affine_weights(
                &mut loader,
                s,
                &format!("{p}.{}", if clip { "layer_norm2" } else { "norm2" }),
                h,
            )?;
            let gate = if cfg.use_gated_mlp {
                Some(load_biased_weight(
                    &mut loader,
                    s,
                    &format!("{p}.mlp.gate_proj"),
                    [inter, h],
                    &[inter_u, hu],
                    LinearBiasMode::BeforeOutputRound,
                    f32_bias.as_ref(),
                )?)
            } else {
                None
            };
            let up = load_biased_weight(
                &mut loader,
                s,
                &format!("{p}.mlp.{}", if absolute { "fc1" } else { "up_proj" }),
                [inter, h],
                &[inter_u, hu],
                LinearBiasMode::BeforeOutputRound,
                f32_bias.as_ref(),
            )?;
            let down = load_biased_weight(
                &mut loader,
                s,
                &format!("{p}.mlp.{}", if absolute { "fc2" } else { "down_proj" }),
                [h, inter],
                &[hu, inter_u],
                LinearBiasMode::BeforeOutputRound,
                f32_bias.as_ref(),
            )?;
            let scale2 = if clip {
                s.alloc_zeros(0)?
            } else {
                loader.take_scalar::<T>(s, &format!("{p}.layer_scale2.lambda1"), &[hu])?
            };
            for w in [&q, &v, &o, &up, &down] {
                w.prepare(s, blas, rows)?;
            }
            if let Some(gate) = &gate {
                gate.prepare(s, blas, rows)?;
            }
            k.prepare(blas, rows)?;
            layers.push(VisionEncoderLayer {
                norm1,
                q,
                k,
                k_bias,
                v,
                o,
                scale1,
                norm2,
                gate,
                up,
                down,
                scale2,
            });
        }
        let final_norm = load_affine_weights(
            &mut loader,
            s,
            if clip {
                "vision_model.post_layernorm"
            } else if absolute {
                "layernorm"
            } else {
                "norm"
            },
            h,
        )?;
        ensure!(
            loader.remaining.is_empty(),
            "unconsumed DINOv3 safetensors keys: {:?}",
            loader.remaining
        );
        let expected_elems = cfg.expected_loaded_elements();
        ensure!(
            loader.loaded_elements == expected_elems,
            "DINOv3 loaded element count {} != {expected_elems}",
            loader.loaded_elements
        );
        let kernels = DinoKernels::bind::<T>(&device.ctx, &vis_mod, &common, clip)?;
        let ws_bytes = cfg.workspace_bytes(image_side)?;
        let component = if absolute {
            cfg.model_type.as_str()
        } else {
            "dinov3"
        };
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "I1_LOAD component={component} tensors={} elems={} weight_bytes={} ws_bytes={}",
                loader.loaded_tensors, loader.loaded_elements, loader.runtime_bytes, ws_bytes
            );
        }
        let encoder = Self {
            cfg,
            image_side,
            prefix_tokens,
            positions,
            pre_norm,
            unit_gamma: s.clone_htod(&if absolute {
                vec![1.0f32; hu]
            } else {
                Vec::new()
            })?,
            patch_embed,
            layers,
            final_norm,
            common,
            final_affine,
            kernels,
        };
        let ws = encoder.workspace_of_side(device, image_side)?;
        Ok((encoder, ws))
    }

    /// The workspace of `image_side`: the patch and block buffers, the RoPE table and the
    /// attention setup.
    fn workspace_of_side(&self, device: &Device, image_side: u32) -> Result<DinoWorkspace<T>> {
        let s = &device.stream;
        let cfg = &self.cfg;
        let hu = cfg.hidden_size as usize;
        let inter_u = cfg.intermediate_size as usize;
        let absolute = cfg.position_size > 0;
        let clip = cfg.model_type == "clip";
        let patch_rows = cfg.patch_rows(image_side)? as usize;
        let rows = cfg.total_rows(image_side)?;
        let rows_u = rows as usize;
        let patches_side = image_side / cfg.patch_size;
        let head_dim = cfg.head_dim();
        let rope_host = if absolute {
            Vec::new()
        } else {
            crate::media::vision_input::dinov3_rope_table_f32(
                cfg.prefix_rows(),
                patches_side,
                patches_side,
                head_dim,
                cfg.rope_theta,
            )?
            .into_iter()
            .map(T::from_float)
            .collect::<Vec<_>>()
        };
        ensure!(
            absolute || rope_host.len() == rows_u * (head_dim as usize),
            "DINOv3 RoPE table length {} != rows x head_dim",
            rope_host.len()
        );
        let patch_elems = patch_rows * (cfg.patch_dim() as usize);
        Ok(DinoWorkspace {
            pixel_packed: s.alloc_zeros(patch_elems)?,
            patches: s.alloc_zeros(patch_elems)?,
            x_a: s.alloc_zeros(rows_u * hu)?,
            x_b: s.alloc_zeros(rows_u * hu)?,
            x_c: s.alloc_zeros(rows_u * hu)?,
            k_cache: s.alloc_zeros(if absolute { 0 } else { rows_u * hu })?,
            v_cache: s.alloc_zeros(if absolute { 0 } else { rows_u * hu })?,
            mlp_a: s.alloc_zeros(rows_u * inter_u)?,
            mlp_b: s.alloc_zeros(rows_u * inter_u)?,
            mlp_c: s.alloc_zeros(if cfg.use_gated_mlp {
                rows_u * inter_u
            } else {
                0
            })?,
            rope_table: s.clone_htod(&rope_host)?,
            feature1: s.alloc_zeros(if clip { hu } else { rows_u * hu })?,
            flash_d64: {
                let (free, total) = device.ctx.mem_get_info()?;
                let used = device.memory_used()?;
                let budget = device.workspace_budget(free, used, total, total / 16)?;
                T::attention_setup(s, [rows, cfg.num_attention_heads, head_dim], budget)?
            },
            completed_encodes: 0,
        })
    }

    /// Binds the encoder to another image side: the weights are prepared for the rows of that side
    /// and its workspace is built; the loaded weights stay. An encoder of absolute positions keeps
    /// the side it was loaded for.
    #[cfg(feature = "cuda")]
    pub(super) fn rebind(
        &mut self,
        device: &Device,
        blas: &mut Blas,
        image_side: u32,
    ) -> Result<DinoWorkspace<T>> {
        let cfg = &self.cfg;
        ensure!(
            cfg.position_size == 0,
            "an encoder of absolute positions is bound to image side {}",
            self.image_side
        );
        let patch_rows = cfg.patch_rows(image_side)?;
        let rows = cfg.total_rows(image_side)?;
        let s = &device.stream;
        self.patch_embed.prepare(s, blas, patch_rows)?;
        for layer in &self.layers {
            for w in [&layer.q, &layer.v, &layer.o, &layer.up, &layer.down] {
                w.prepare(s, blas, rows)?;
            }
            if let Some(gate) = &layer.gate {
                gate.prepare(s, blas, rows)?;
            }
            layer.k.prepare(blas, rows)?;
        }
        let workspace = self.workspace_of_side(device, image_side)?;
        self.image_side = image_side;
        Ok(workspace)
    }

    pub(super) fn layer_norm(
        &self,
        s: &Arc<CudaStream>,
        norm: &AffineWeights<T>,
        input: &CudaSlice<T>,
        output: &CudaSlice<T>,
        rows: u32,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        if T::F32 {
            unsafe {
                s.launch_builder(&self.kernels.layer_norm_f32)
                    .arg(input)
                    .arg(&norm.weight)
                    .arg(&norm.bias)
                    .arg(output)
                    .arg(&rows)
                    .arg(&1u32)
                    .arg(&h)
                    .arg(&u64::from(h))
                    .arg(&u64::from(h))
                    .arg(&1u64)
                    .arg(&u64::from(h))
                    .arg(&u64::from(h))
                    .arg(&1u64)
                    .arg(&self.cfg.layer_norm_eps)
                    .launch(grid(rows as usize, 256))?;
            }
            return Ok(());
        }
        self.common.norm.layer_norm(
            s,
            dino_tensor_cast(dense(input, s, [rows, 1, h])?)?,
            dino_tensor_cast(dense(&norm.weight, s, [h])?)?,
            dino_tensor_cast(dense(&norm.bias, s, [h])?)?,
            &mut TensorMut(dino_tensor_cast(dense(output, s, [rows, 1, h])?)?),
            self.cfg.layer_norm_eps,
        )
    }

    pub(super) fn scale_residual(
        &self,
        s: &Arc<CudaStream>,
        residual: &CudaSlice<T>,
        branch: &CudaSlice<T>,
        scale: &CudaSlice<T>,
        rows: u32,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let count = u64::from(rows) * u64::from(h);
        if scale.is_empty() {
            ensure!(T::F32, "unscaled residual requires F32");
            unsafe {
                s.launch_builder(&self.kernels.add)
                    .arg(residual)
                    .arg(branch)
                    .arg(&i64::try_from(count)?)
                    .arg(&1.0f32)
                    .launch(grid(count.div_ceil(256) as usize, 256))?;
            }
            return Ok(());
        }
        unsafe {
            s.launch_builder(&self.kernels.channel_scale_residual)
                .arg(residual)
                .arg(branch)
                .arg(scale)
                .arg(residual)
                .arg(&rows)
                .arg(&h)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }

    pub(super) fn stage_input(
        &self,
        s: &Arc<CudaStream>,
        ws: &mut DinoWorkspace<T>,
        chw_f32: &[f32],
    ) -> Result<()> {
        let side = self.image_side as usize;
        let patch = self.cfg.patch_size;
        let (mean, std) = if self.cfg.model_type == "clip" {
            (
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.261_302_6, 0.275_777_1],
            )
        } else {
            ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        };
        let packed_host = crate::media::vision_input::dinov3_pack_normalized_chw(
            chw_f32,
            side,
            side,
            patch as usize,
            mean,
            std,
        )?;
        s.memcpy_htod(&packed_host, &mut ws.pixel_packed)?;
        Ok(())
    }

    pub(super) fn embed(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut DinoWorkspace<T>,
    ) -> Result<()> {
        let patch = self.cfg.patch_size;
        let patch_dim = self.cfg.patch_dim();
        let patch_rows = self.cfg.patch_rows(self.image_side)?;
        let prefix_rows = self.cfg.prefix_rows();
        let h = self.cfg.hidden_size;
        unsafe {
            s.launch_builder(&self.kernels.patch_rows)
                .arg(&ws.pixel_packed)
                .arg(&ws.patches)
                .arg(&patch_rows)
                .arg(&self.cfg.num_channels)
                .arg(&patch)
                .launch(grid(
                    (u64::from(patch_rows) * u64::from(patch_dim))
                        .div_ceil(256)
                        .min(65535) as usize,
                    256,
                ))?;
        }
        s.memcpy_dtod(
            &self.prefix_tokens,
            &mut ws.x_a.slice_mut(0..prefix_rows * h as usize),
        )?;
        if T::F32 {
            let output = dense_at(&ws.x_a, s, [patch_rows, h], prefix_rows * h as usize)?;
            let bias = if self.patch_embed.bias.is_empty() {
                0
            } else {
                self.patch_embed.bias.device_ptr(s).0
            };
            unsafe {
                s.launch_builder(&self.kernels.ordered_linear)
                    .arg(&ws.patches)
                    .arg(&self.patch_embed.weight)
                    .arg(&bias)
                    .arg(&output.ptr)
                    .arg(&patch_rows)
                    .arg(&h)
                    .arg(&patch_dim)
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (h.div_ceil(64), patch_rows.div_ceil(16), 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            self.patch_embed.run(
                s,
                blas,
                dense(&ws.patches, s, [patch_rows, patch_dim])?,
                &mut TensorMut(dense_at(
                    &ws.x_a,
                    s,
                    [patch_rows, h],
                    prefix_rows * h as usize,
                )?),
            )?;
        }
        if !self.positions.is_empty() {
            let count = i64::from(self.cfg.total_rows(self.image_side)?) * i64::from(h);
            unsafe {
                s.launch_builder(&self.kernels.add)
                    .arg(&ws.x_a)
                    .arg(&self.positions)
                    .arg(&count)
                    .arg(&1.0f32)
                    .launch(grid((count as usize).div_ceil(256), 256))?;
            }
        }
        if let Some(norm) = &self.pre_norm {
            self.layer_norm(
                s,
                norm,
                &ws.x_a,
                &ws.x_b,
                self.cfg.total_rows(self.image_side)?,
            )?;
            std::mem::swap(&mut ws.x_a, &mut ws.x_b);
        }
        Ok(())
    }

    pub(super) fn transform(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut DinoWorkspace<T>,
        rope_override: Option<&CudaSlice<T>>,
        capture_layers: bool,
        mut tap: Option<&mut VisionLayerTap<'_, T>>,
    ) -> Result<[Option<Vec<f32>>; 2]> {
        let rows = self.cfg.total_rows(self.image_side)?;
        let h = self.cfg.hidden_size;
        let heads = self.cfg.num_attention_heads;
        let head_dim = self.cfg.head_dim();
        let inter = self.cfg.intermediate_size;
        let absolute = self.cfg.position_size > 0;
        let _ = i32::try_from(u64::from(rows) * u64::from(h))
            .context("DINO activation element count exceeds i32")?;
        if let Some(rope) = rope_override {
            let expected = (rows as usize)
                .checked_mul(head_dim as usize)
                .context("DINO RoPE override length overflow")?;
            ensure!(
                !absolute && rope.len() == expected,
                "DINO RoPE override length {} != expected {expected}",
                rope.len()
            );
        }
        let rope_slice = rope_override.unwrap_or(&ws.rope_table);
        let mut layer0 = None;
        let mut layer15 = None;
        for (idx, layer) in self.layers.iter().enumerate() {
            self.layer_norm(s, &layer.norm1, &ws.x_a, &ws.x_b, rows)?;
            layer.q.run(
                s,
                blas,
                dense(&ws.x_b, s, [rows, h])?,
                &mut TensorMut(dense(&ws.x_c, s, [rows, h])?),
            )?;
            layer.k.run(
                s,
                blas,
                dense(&ws.x_b, s, [rows, h])?,
                &mut TensorMut(stage_view(&ws.mlp_a, s, [rows, h])?),
            )?;
            if let Some(bias) = &layer.k_bias {
                unsafe {
                    s.launch_builder(
                        layer
                            .q
                            .f32_bias
                            .as_ref()
                            .context("F32 key bias binding missing")?,
                    )
                    .arg(&ws.mlp_a)
                    .arg(bias)
                    .arg(&ws.mlp_a)
                    .arg(&rows)
                    .arg(&h)
                    .launch(grid(
                        (rows as usize * h as usize).div_ceil(256).min(65535),
                        256,
                    ))?;
                }
            }
            layer.v.run(
                s,
                blas,
                dense(&ws.x_b, s, [rows, h])?,
                &mut TensorMut(stage_view(&ws.mlp_b, s, [rows, h])?),
            )?;
            if !absolute {
                unsafe {
                    s.launch_builder(&self.kernels.rotary_prefix)
                        .arg(&ws.x_c)
                        .arg(&ws.mlp_a)
                        .arg(&ws.mlp_b)
                        .arg(&ws.k_cache)
                        .arg(&ws.v_cache)
                        .arg(rope_slice)
                        .arg(&0i32)
                        .arg(&i32::try_from(rows)?)
                        .arg(&i32::try_from(heads)?)
                        .arg(&i32::try_from(heads)?)
                        .arg(&i32::try_from(head_dim)?)
                        .arg(&i32::try_from(head_dim)?)
                        .arg(&i32::try_from(rows)?)
                        .launch(grid(
                            (u64::from(rows) * u64::from(2 * heads) * u64::from(head_dim))
                                .div_ceil(256) as usize,
                            256,
                        ))?;
                }
            }
            T::attention_run(
                &mut ws.flash_d64,
                s,
                blas,
                DinoAttentionBuffers {
                    q: &ws.x_c,
                    k: if absolute { &ws.mlp_a } else { &ws.k_cache },
                    v: if absolute { &ws.mlp_b } else { &ws.v_cache },
                    output: &mut ws.x_b,
                    token_major_kv: absolute,
                },
                [rows, heads, head_dim],
            )?;
            layer.o.run(
                s,
                blas,
                dense(&ws.x_b, s, [rows, h])?,
                &mut TensorMut(dense(&ws.x_c, s, [rows, h])?),
            )?;
            self.scale_residual(s, &ws.x_a, &ws.x_c, &layer.scale1, rows)?;
            self.layer_norm(s, &layer.norm2, &ws.x_a, &ws.x_b, rows)?;
            if let Some(gate) = &layer.gate {
                gate.run(
                    s,
                    blas,
                    dense(&ws.x_b, s, [rows, h])?,
                    &mut TensorMut(dense(&ws.mlp_a, s, [rows, inter])?),
                )?;
                layer.up.run(
                    s,
                    blas,
                    dense(&ws.x_b, s, [rows, h])?,
                    &mut TensorMut(dense(&ws.mlp_b, s, [rows, inter])?),
                )?;
                let mlp_elems = (rows * inter) as usize;
                let cfg = crate::backend::gpu::ops::common::silu_mul_split_grid(
                    mlp_elems,
                    ws.mlp_a.device_ptr(s).0,
                    ws.mlp_b.device_ptr(s).0,
                    ws.mlp_c.device_ptr(s).0,
                )?;
                let mlp_count = i32::try_from(mlp_elems)?;
                unsafe {
                    s.launch_builder(&self.kernels.silu_mul_split)
                        .arg(&ws.mlp_a)
                        .arg(&ws.mlp_b)
                        .arg(&ws.mlp_c)
                        .arg(&mlp_count)
                        .arg(&0i32)
                        .launch(cfg)?;
                }
            } else {
                ensure!(T::F32, "un-gated GELU MLP requires F32");
                blas.linear_f32(
                    dino_tensor_cast(dense(&layer.up.weight, s, layer.up.shape)?)?,
                    dino_tensor_cast(dense(&ws.x_b, s, [rows, h])?)?,
                    &mut TensorMut(dino_tensor_cast(dense(&ws.mlp_b, s, [rows, inter])?)?),
                )?;
                let gelu_elems = u32::try_from(u64::from(rows) * u64::from(inter))
                    .context("DINO GELU element count exceeds u32")?;
                unsafe {
                    s.launch_builder(&self.kernels.gelu)
                        .arg(&ws.mlp_b)
                        .arg(&layer.up.bias)
                        .arg(&ws.mlp_b)
                        .arg(&rows)
                        .arg(&inter)
                        .launch(grid((gelu_elems as usize).div_ceil(256).min(65535), 256))?;
                }
            }
            let mlp_out = if layer.gate.is_some() {
                &ws.mlp_c
            } else {
                &ws.mlp_b
            };
            layer.down.run(
                s,
                blas,
                dense(mlp_out, s, [rows, inter])?,
                &mut TensorMut(dense(&ws.x_c, s, [rows, h])?),
            )?;
            self.scale_residual(s, &ws.x_a, &ws.x_c, &layer.scale2, rows)?;
            if let Some(tap) = &mut tap {
                tap(idx, &ws.x_a)?;
            }
            if capture_layers && idx == 0 {
                layer0 = Some(
                    s.clone_dtoh(&ws.x_a)?
                        .into_iter()
                        .map(T::into_float)
                        .collect(),
                );
            } else if capture_layers && idx == 15 {
                layer15 = Some(
                    s.clone_dtoh(&ws.x_a)?
                        .into_iter()
                        .map(T::into_float)
                        .collect(),
                );
            }
        }
        let output_rows = if self.cfg.model_type == "clip" {
            1
        } else {
            rows
        };
        if self.final_affine {
            self.layer_norm(s, &self.final_norm, &ws.x_a, &ws.x_b, output_rows)?;
        }
        if self.cfg.position_size > 0 {
            unsafe {
                s.launch_builder(&self.kernels.unit_norm)
                    .arg(&ws.x_b)
                    .arg(&self.unit_gamma)
                    .arg(&ws.feature1)
                    .arg(&i32::try_from(output_rows)?)
                    .arg(&1i32)
                    .arg(&i32::try_from(h)?)
                    .arg(&1.0f32)
                    .arg(&1e-12f32)
                    .arg(&0i32)
                    .launch(grid(output_rows as usize, 256))?;
            }
            ws.completed_encodes += 1;
            return Ok([layer0, layer15]);
        }
        let total_elems = rows * h;
        let last = if self.final_affine { &ws.x_b } else { &ws.x_a };
        let source_ptr = if T::F32 {
            last.device_ptr(s).0
        } else {
            unsafe {
                s.launch_builder(&self.kernels.upcast_f32)
                    .arg(last)
                    .arg(&ws.feature1)
                    .arg(&total_elems)
                    .launch(grid((total_elems as usize).div_ceil(256).min(65535), 256))?;
            }
            ws.feature1.device_ptr(s).0
        };
        unsafe {
            s.launch_builder(&self.kernels.layer_norm_f32)
                .arg(&source_ptr)
                .arg(&0u64)
                .arg(&0u64)
                .arg(&ws.feature1)
                .arg(&rows)
                .arg(&1u32)
                .arg(&h)
                .arg(&u64::from(h))
                .arg(&u64::from(h))
                .arg(&1u64)
                .arg(&u64::from(h))
                .arg(&u64::from(h))
                .arg(&1u64)
                .arg(&self.cfg.layer_norm_eps)
                .launch(grid(rows as usize, 256))?;
        }
        ws.completed_encodes += 1;
        Ok([layer0, layer15])
    }

    pub fn encode(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut DinoWorkspace<T>,
        chw_f32: &[f32],
        rope_override: Option<&CudaSlice<T>>,
        capture_layers: bool,
    ) -> Result<DinoV3Output> {
        self.stage_input(s, ws, chw_f32)?;
        self.embed(s, blas, ws)?;
        let [layer0, layer15] = self.transform(s, blas, ws, rope_override, capture_layers, None)?;
        Ok(DinoV3Output {
            layer0,
            layer15,
            feature1: s.clone_dtoh(&ws.feature1)?,
        })
    }
}

pub(super) trait DinoScalar:
    crate::backend::gpu::DeviceRepr + crate::backend::gpu::ValidAsZeroBits + Copy
{
    const F32: bool;
    type Attention;
    fn from_float(value: f32) -> Self;
    fn into_float(self) -> f32;
    fn attention_setup(
        stream: &Arc<CudaStream>,
        shape: [u32; 3],
        workspace_bytes: usize,
    ) -> Result<Self::Attention>;
    fn attention_run(
        attention: &mut Self::Attention,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        buffers: DinoAttentionBuffers<'_, Self>,
        shape: [u32; 3],
    ) -> Result<()>;
}

pub(super) struct DinoAttentionBuffers<'a, T> {
    q: &'a CudaSlice<T>,
    k: &'a CudaSlice<T>,
    v: &'a CudaSlice<T>,
    output: &'a mut CudaSlice<T>,
    token_major_kv: bool,
}

impl DinoScalar for bf16 {
    const F32: bool = false;
    type Attention = Flash;
    fn from_float(value: f32) -> Self {
        Self::from_f32(value)
    }
    fn into_float(self) -> f32 {
        self.to_f32()
    }
    fn attention_setup(
        stream: &Arc<CudaStream>,
        [rows, heads, dim]: [u32; 3],
        _: usize,
    ) -> Result<Flash> {
        Flash::new_with_score(
            stream.clone(),
            rows as usize,
            heads as usize,
            heads as usize,
            dim as usize,
            Score::from_tokens((dim as f32).sqrt().recip(), None)?,
            rows as usize,
        )
    }
    fn attention_run(
        attention: &mut Flash,
        _: &Arc<CudaStream>,
        _: &Blas,
        b: DinoAttentionBuffers<'_, Self>,
        [rows, heads, dim]: [u32; 3],
    ) -> Result<()> {
        ensure!(!b.token_major_kv, "BF16 attention requires head-major KV");
        attention.run(
            b.q,
            (heads * dim) as usize,
            b.k,
            b.v,
            b.output,
            Shape {
                rows: rows as usize,
                start: 0,
                capacity: rows as usize,
                q_heads: heads as usize,
                kv_heads: heads as usize,
                head_dim: dim as usize,
                causal: false,
                window_left: None,
            },
        )
    }
}

#[cfg(feature = "cuda")]
impl DinoScalar for f32 {
    const F32: bool = true;
    type Attention = crate::backend::gpu::ops::attention::flash::F32Attention;
    fn from_float(value: f32) -> Self {
        value
    }
    fn into_float(self) -> f32 {
        self
    }
    fn attention_setup(
        stream: &Arc<CudaStream>,
        [rows, heads, dim]: [u32; 3],
        workspace_bytes: usize,
    ) -> Result<Self::Attention> {
        crate::backend::gpu::ops::attention::flash::F32Attention::new(
            stream.clone(),
            [heads, rows, rows, dim, dim],
            workspace_bytes,
        )
    }
    fn attention_run(
        attention: &mut Self::Attention,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        b: DinoAttentionBuffers<'_, Self>,
        [rows, heads, dim]: [u32; 3],
    ) -> Result<()> {
        let token_major = |buffer: &CudaSlice<f32>| -> Result<Tensor<f32, 3>> {
            unsafe {
                Tensor::new(
                    buffer.device_ptr(stream).0,
                    [heads, rows, dim],
                    [u64::from(dim), u64::from(heads) * u64::from(dim), 1],
                    buffer.len() as u64 * 4,
                )
            }
        };
        attention.run(
            blas,
            token_major(b.q)?,
            if b.token_major_kv {
                token_major(b.k)?
            } else {
                dense(b.k, stream, [heads, rows, dim])?
            },
            if b.token_major_kv {
                token_major(b.v)?
            } else {
                dense(b.v, stream, [heads, rows, dim])?
            },
            &mut TensorMut(token_major(b.output)?),
            crate::backend::gpu::ops::attention::flash::F32Mask {
                causal: false,
                valid_keys: rows,
                query_base: 0,
                window: 0,
            },
        )
    }
}

pub(super) fn dino_tensor_cast<T: Copy, U: Copy, const R: usize>(
    tensor: Tensor<T, R>,
) -> Result<Tensor<U, R>> {
    ensure!(
        size_of::<T>() == size_of::<U>(),
        "DINO scalar binding mismatch"
    );
    unsafe { Tensor::new(tensor.ptr, tensor.shape, tensor.stride, tensor.span_bytes) }
}

pub struct DinoV3Encoder {
    pub(super) inner: DinoEncoderStorage,
}

pub struct DinoV3Workspace {
    inner: DinoWorkspaceStorage,
}

#[derive(Clone, Copy)]
#[cfg(feature = "cuda")]
pub enum DinoV3OutputNormalization {
    LearnedThenUnit,
    UnitHidden,
}

impl DinoV3Encoder {
    pub fn load(
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
        cfg: VisionEncoderConfig,
        image_side: u32,
        bytes: &[u8],
    ) -> Result<(Self, DinoV3Workspace)> {
        let (encoder, workspace) =
            DinoEncoder::<bf16>::load(device, blas, common, cfg, image_side, bytes, true)?;
        Ok((
            Self {
                inner: DinoEncoderStorage::Bf16(Box::new(encoder)),
            },
            DinoV3Workspace {
                inner: DinoWorkspaceStorage::Bf16(Box::new(workspace)),
            },
        ))
    }
    #[cfg(feature = "cuda")]
    pub fn load_f32(
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
        cfg: VisionEncoderConfig,
        image_side: u32,
        bytes: &[u8],
        output: DinoV3OutputNormalization,
    ) -> Result<(Self, DinoV3Workspace)> {
        let (encoder, workspace) = DinoEncoder::<f32>::load(
            device,
            blas,
            common,
            cfg,
            image_side,
            bytes,
            matches!(output, DinoV3OutputNormalization::LearnedThenUnit),
        )?;
        Ok((
            Self {
                inner: DinoEncoderStorage::F32(Box::new(encoder)),
            },
            DinoV3Workspace {
                inner: DinoWorkspaceStorage::F32(Box::new(workspace)),
            },
        ))
    }
    pub fn encode(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut DinoV3Workspace,
        chw_f32: &[f32],
        rope_override: Option<&CudaSlice<bf16>>,
        capture_layers: bool,
    ) -> Result<DinoV3Output> {
        self.inner.encode(
            &mut ws.inner,
            s,
            blas,
            chw_f32,
            rope_override,
            capture_layers,
        )
    }
}

#[cfg(feature = "cuda")]
pub struct TrellisImageConditioner {
    stream: Arc<CudaStream>,
    encoder: DinoEncoder<f32>,
    workspace: DinoWorkspace<f32>,
    capture: Vec<CudaSlice<f32>>,
    captured_order: Vec<usize>,
    encoded: bool,
    pub allocated_bytes: usize,
}

#[cfg(feature = "cuda")]
pub struct TrellisConditioningStages {
    pub embedding: Vec<f32>,
    pub blocks: Vec<(usize, Vec<f32>)>,
    pub final_hidden: Vec<f32>,
    pub features: Vec<f32>,
}

#[cfg(feature = "cuda")]
impl TrellisImageConditioner {
    pub fn load(
        device: &Device,
        blas: &mut Blas,
        dino_dir: &std::path::Path,
        image_side: u32,
        captured_blocks: &[usize],
        limit: usize,
    ) -> Result<Self> {
        device.finish_upload()?;
        let (free_before, total) = device.ctx.mem_get_info()?;
        let used_before = device.memory_used()?;
        ensure!(
            limit > 0 && limit <= total,
            "invalid image conditioner device limit"
        );
        let cfg = VisionEncoderConfig::from_dir(dino_dir)?;
        ensure!(
            cfg.model_type == "dinov3_vit",
            "TRELLIS.2 image encoder family mismatch"
        );
        let last = cfg.num_hidden_layers - 1;
        for &block in captured_blocks {
            ensure!(
                block < cfg.num_hidden_layers,
                "captured block {block} out of range for {} layers",
                cfg.num_hidden_layers
            );
        }
        let non_last = captured_blocks
            .iter()
            .copied()
            .filter(|&block| block != last)
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        let rows = cfg.total_rows(image_side)? as usize * cfg.hidden_size as usize;
        let live = cfg.expected_loaded_elements() * 4
            + cfg.workspace_bytes(image_side)?
            + rows * 4
            + (1 + non_last) * rows * 4;
        device.workspace_budget(free_before, used_before, limit, live)?;
        let file = std::fs::File::open(dino_dir.join("model.safetensors"))?;
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let (encoder, workspace) = DinoEncoder::<f32>::load(
            device,
            blas,
            CommonOpsRef::new(&device.ctx)?,
            cfg,
            image_side,
            &map,
            false,
        )?;
        let capture = (0..1 + non_last)
            .map(|_| device.stream.alloc_zeros::<f32>(rows))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let (free_after, _) = device.ctx.mem_get_info()?;
        // One pool shared with the host: the bytes this load allocated from the default memory pool.
        let allocated_bytes = if device.unified_pool()? {
            device.stream.synchronize()?;
            device.memory_used()?.saturating_sub(used_before)
        } else {
            free_before.saturating_sub(free_after)
        };
        ensure!(
            allocated_bytes <= limit,
            "image conditioner exceeded whole-request device limit"
        );
        Ok(Self {
            stream: device.stream.clone(),
            encoder,
            workspace,
            capture,
            captured_order: Vec::new(),
            encoded: false,
            allocated_bytes,
        })
    }

    /// Binds this conditioner to another image side: the workspace and the capture buffers are
    /// built for it, the weights are not loaded again.
    pub fn retarget(
        &mut self,
        device: &Device,
        blas: &mut Blas,
        image_side: u32,
        captured_blocks: &[usize],
        limit: usize,
    ) -> Result<()> {
        let (free_before, total) = device.ctx.mem_get_info()?;
        let used_before = device.memory_used()?;
        ensure!(
            limit > 0 && limit <= total,
            "invalid image conditioner device limit"
        );
        let cfg = &self.encoder.cfg;
        let last = cfg.num_hidden_layers - 1;
        for &block in captured_blocks {
            ensure!(
                block < cfg.num_hidden_layers,
                "captured block {block} out of range for {} layers",
                cfg.num_hidden_layers
            );
        }
        let non_last = captured_blocks
            .iter()
            .copied()
            .filter(|&block| block != last)
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        let rows = cfg.total_rows(image_side)? as usize * cfg.hidden_size as usize;
        let live = cfg.workspace_bytes(image_side)? + rows * 4 + (1 + non_last) * rows * 4;
        device.workspace_budget(free_before, used_before, limit, live)?;
        let workspace = self.encoder.rebind(device, blas, image_side)?;
        let capture = (0..1 + non_last)
            .map(|_| device.stream.alloc_zeros::<f32>(rows))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        self.encoded = false;
        self.captured_order.clear();
        self.workspace = workspace;
        self.capture = capture;
        Ok(())
    }

    /// `embedding` is the embeddings module output, `blocks` holds the requested layer
    /// outputs, `final_hidden` the last layer output, `features` the per-token unit-norm
    /// output (definition image_feature_extractor.py:81-92,118).
    pub fn stage(&mut self, chw_f32: &[f32]) -> Result<()> {
        self.encoded = false;
        self.encoder
            .stage_input(&self.stream, &mut self.workspace, chw_f32)
    }

    pub fn compute(&mut self, blas: &Blas, captured_blocks: &[usize]) -> Result<()> {
        self.encoded = false;
        let last = self.encoder.layers.len() - 1;
        for &block in captured_blocks {
            ensure!(
                block < self.encoder.layers.len(),
                "captured block {block} out of range for {} layers",
                self.encoder.layers.len()
            );
        }
        let non_last = captured_blocks
            .iter()
            .copied()
            .filter(|&block| block != last)
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        ensure!(
            non_last <= self.capture.len().saturating_sub(1),
            "requested {non_last} captured blocks exceeds {} allocated capture slots",
            self.capture.len().saturating_sub(1)
        );
        self.encoder
            .embed(&self.stream, blas, &mut self.workspace)?;
        self.captured_order.clear();
        {
            let capture = &mut self.capture;
            let stream = &self.stream;
            let order = &mut self.captured_order;
            stream.memcpy_dtod(&self.workspace.x_a, &mut capture[0])?;
            let mut slot = 1usize;
            let mut tap = |index: usize, values: &CudaSlice<f32>| -> Result<()> {
                if index != last && captured_blocks.contains(&index) {
                    stream.memcpy_dtod(values, &mut capture[slot])?;
                    order.push(index);
                    slot += 1;
                }
                Ok(())
            };
            self.encoder.transform(
                &self.stream,
                blas,
                &mut self.workspace,
                None,
                false,
                Some(&mut tap),
            )?;
        }
        self.encoded = true;
        Ok(())
    }

    pub fn read_stages(&self, captured_blocks: &[usize]) -> Result<TrellisConditioningStages> {
        ensure!(
            self.encoded,
            "image conditioner stages requested before compute"
        );
        let final_hidden = self.stream.clone_dtoh(&self.workspace.x_a)?.to_vec();
        let features = self.stream.clone_dtoh(&self.workspace.feature1)?.to_vec();
        let last = self.encoder.layers.len() - 1;
        let embedding = self.stream.clone_dtoh(&self.capture[0])?.to_vec();
        let mut blocks: Vec<(usize, Vec<f32>)> = Vec::with_capacity(captured_blocks.len());
        for block in captured_blocks {
            let values = if *block == last {
                final_hidden.clone()
            } else {
                let slot = self
                    .captured_order
                    .iter()
                    .position(|index| index == block)
                    .with_context(|| format!("block {block} stage missing"))?;
                self.stream.clone_dtoh(&self.capture[1 + slot])?.to_vec()
            };
            blocks.push((*block, values));
        }
        Ok(TrellisConditioningStages {
            embedding,
            blocks,
            final_hidden,
            features,
        })
    }

    pub fn encode_stages(
        &mut self,
        blas: &Blas,
        chw_f32: &[f32],
        captured_blocks: &[usize],
    ) -> Result<TrellisConditioningStages> {
        self.stage(chw_f32)?;
        self.compute(blas, captured_blocks)?;
        self.read_stages(captured_blocks)
    }

    /// The definition preprocess chain (trellis2_image_to_3d.py:135-158): alpha>204
    /// bounding box, square side `int(size * factor)`, float center crop box with
    /// python `round` coordinates and zero padding outside the image, then F32
    /// alpha premultiplication with u8 truncation. `factor` is the audit control
    /// site (`size = int(size * 1)` in the definition).
    pub fn preprocess_rgba(
        rgba_hwc_u8: &[u8],
        shape: [usize; 3],
        factor: f64,
    ) -> Result<(Vec<u8>, [usize; 2])> {
        let [height, width, channels] = shape;
        ensure!(
            factor.is_finite() && factor > 0.0,
            "preprocess RGBA crop factor must be finite and positive, got {factor}"
        );
        let expected_len = height
            .checked_mul(width)
            .and_then(|n| n.checked_mul(4))
            .context("preprocess RGBA dimensions overflow")?;
        ensure!(
            height > 0 && width > 0 && channels == 4 && rgba_hwc_u8.len() == expected_len,
            "preprocess RGBA extent mismatch"
        );
        let mut x_min = usize::MAX;
        let mut y_min = usize::MAX;
        let mut x_max = 0usize;
        let mut y_max = 0usize;
        for y in 0..height {
            for x in 0..width {
                if rgba_hwc_u8[(y * width + x) * 4 + 3] > 204 {
                    x_min = x_min.min(x);
                    y_min = y_min.min(y);
                    x_max = x.max(x_max);
                    y_max = y.max(y_max);
                }
            }
        }
        ensure!(x_min <= x_max && y_min <= y_max, "empty alpha mask");
        let span = (x_max - x_min).max(y_max - y_min);
        let size_f = (span as f64 * factor).trunc();
        ensure!(
            size_f.is_finite() && size_f > 0.0 && size_f <= (i64::MAX / 2) as f64,
            "degenerate crop side"
        );
        let size = size_f as i64;
        let half = (size / 2) as f64;
        let center_x = (x_min + x_max) as f64 / 2.0;
        let center_y = (y_min + y_max) as f64 / 2.0;
        let round = |value: f64| -> i64 {
            let floor = value.floor();
            match (value - floor, (floor as i64) % 2) {
                (fraction, _) if fraction != 0.5 => value.round() as i64,
                (_, 0) => floor as i64,
                _ => floor as i64 + 1,
            }
        };
        let left = round(center_x - half);
        let top = round(center_y - half);
        let right = round(center_x + half);
        let bottom = round(center_y + half);
        ensure!(right > left && bottom > top, "empty crop box");
        let crop_w = usize::try_from(right - left).context("crop width overflow")?;
        let crop_h = usize::try_from(bottom - top).context("crop height overflow")?;
        let out_bytes = crop_w
            .checked_mul(crop_h)
            .and_then(|n| n.checked_mul(3))
            .context("preprocess RGBA crop output overflow")?;
        let mut output = vec![0u8; out_bytes];
        for y in 0..crop_h {
            let source_y = top + y as i64;
            let inside_y = (0..height as i64).contains(&source_y);
            for x in 0..crop_w {
                let source_x = left + x as i64;
                let inside = inside_y && (0..width as i64).contains(&source_x);
                let dst = (y * crop_w + x) * 3;
                if inside {
                    let src = ((source_y as usize) * width + source_x as usize) * 4;
                    let rgb = [
                        f32::from(rgba_hwc_u8[src]) / 255.0,
                        f32::from(rgba_hwc_u8[src + 1]) / 255.0,
                        f32::from(rgba_hwc_u8[src + 2]) / 255.0,
                    ];
                    let alpha = f32::from(rgba_hwc_u8[src + 3]) / 255.0;
                    for (index, value) in rgb.iter().enumerate() {
                        output[dst + index] = (value * alpha * 255.0) as u8;
                    }
                }
            }
        }
        Ok((output, [crop_h, crop_w]))
    }

    /// PIL LANCZOS resize (Fixed22), /255, HWC RGB to CHW F32
    /// (definition image_feature_extractor.py:109-112). The ImageNet normalization is
    /// applied by `stage_input` (dinov3_pack_normalized_chw), not here.
    pub fn prepare_chw(rgb_hwc_u8: &[u8], shape: [usize; 3], side: u32) -> Result<Vec<f32>> {
        ensure!(
            shape[2] == 3,
            "prepare_chw requires 3-channel RGB input, got {}",
            shape[2]
        );
        let resized = crate::media::image::resize_lanczos(
            rgb_hwc_u8,
            shape,
            [side as usize, side as usize],
            crate::media::image::ResizeRounding::Fixed22,
        )?;
        Ok((0..3)
            .flat_map(|c| {
                resized
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(move |p| f32::from(p[c]) / 255.0)
            })
            .collect())
    }
}
