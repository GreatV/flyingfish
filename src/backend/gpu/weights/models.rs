use super::Loader;
use super::checkpoint_mapped;
#[cfg(feature = "rocm")]
use super::{ClassicFused, checkpoint};
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::Device;
use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::manifest::glm5_next;
#[cfg(feature = "rocm")]
use crate::model_spec::config::Config;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use anyhow::Context;
use anyhow::{Result, ensure};
use half::bf16;
use safetensors::Dtype;
use std::path::Path;

pub struct Layer {
    pub input_norm: Option<CudaSlice<bf16>>,
    pub qkv: CudaSlice<bf16>,
    pub o: CudaSlice<bf16>,
    pub post_norm: Option<CudaSlice<bf16>>,
    pub gu: CudaSlice<bf16>,
    pub down: CudaSlice<bf16>,
}

pub struct Weights {
    pub embed: Option<CudaSlice<bf16>>,
    pub layers: Vec<Layer>,
    pub norm: Option<CudaSlice<bf16>>,
    pub head: CudaSlice<bf16>,
    pub bytes: usize,
}

pub(crate) struct LoopvlVisionLayer {
    pub input_norm: CudaSlice<bf16>,
    pub post_norm: CudaSlice<bf16>,
    pub q_norm: CudaSlice<bf16>,
    pub k_norm: CudaSlice<bf16>,
    pub qkv: CudaSlice<bf16>,
    pub o: CudaSlice<bf16>,
    pub gu: CudaSlice<bf16>,
    pub down: CudaSlice<bf16>,
}

pub(crate) struct LoopvlVisionWeights {
    pub layers: Vec<LoopvlVisionLayer>,
    pub patch_weight: CudaSlice<bf16>,
    pub patch_bias: CudaSlice<bf16>,
    pub norm: CudaSlice<bf16>,
    pub fc1_weight: CudaSlice<u8>,
    pub fc1_bias: CudaSlice<u8>,
    pub fc2_weight: CudaSlice<u8>,
    pub fc2_bias: CudaSlice<u8>,
    pub visual_scale: CudaSlice<u8>,
    pub gate_visual: CudaSlice<u8>,
    pub gate_query: CudaSlice<u8>,
    pub gate_out: CudaSlice<u8>,
    pub gate_bias: CudaSlice<u8>,
    pub raw_alpha: CudaSlice<u8>,
    pub bytes: usize,
}

impl Weights {
    pub fn embedding(&self) -> &CudaSlice<bf16> {
        self.embed.as_ref().unwrap_or(&self.head)
    }

    pub fn load_loopvl(
        dir: &Path,
        spec: &crate::model_spec::ModelSpec,
        d: &Device,
    ) -> Result<(Self, CudaSlice<bf16>)> {
        let mapped = MappedCheckpoint::open(dir)?;
        let manifest = mapped.manifest(spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
        let (weights, _) = checkpoint_mapped(&mapped, d, Some(&manifest), false, |l| {
            super::catalog::WeightCatalog::select_dense_half(
                l,
                &manifest,
                spec,
                &d.info.arch,
                crate::format::checkpoint::LoadPolicy::TextOnly,
            );
            let h = spec.hidden as usize;
            let f = spec.intermediate as usize;
            let mut layers = Vec::new();
            for stack in ["L", "H"] {
                for i in 0..16 {
                    let p = format!("language_model.model.{stack}_module.layers.{i}");
                    let qkv = l
                        .load(&["q", "k", "v", "gate"].map(|role| {
                            (format!("{p}.self_attn.{role}_proj.weight"), vec![h, h])
                        }))?;
                    let gu = l.load(
                        &["gate", "up"]
                            .map(|role| (format!("{p}.mlp.{role}_proj.weight"), vec![f, h])),
                    )?;
                    layers.push(Layer {
                        input_norm: None,
                        post_norm: None,
                        qkv,
                        gu,
                        o: l.load(&[(format!("{p}.self_attn.o_proj.weight"), vec![h, h])])?,
                        down: l.load(&[(format!("{p}.mlp.down_proj.weight"), vec![h, f])])?,
                    });
                }
            }
            let embed = l.load(&[(
                "language_model.model.embed_tokens.weight".into(),
                vec![spec.vocab as usize, h],
            )])?;
            let head = l.load(&[(
                "language_model.lm_head.weight".into(),
                vec![spec.vocab as usize, h],
            )])?;
            let initial = l.load(&[("language_model.model.z_L_init".into(), vec![h])])?;
            ensure!(
                l.bytes == manifest.resident_bytes,
                "LoopVL upload byte count mismatch"
            );
            Ok((
                Self {
                    embed: Some(embed),
                    head,
                    norm: None,
                    layers,
                    bytes: l.bytes,
                },
                initial,
            ))
        })?;
        Ok(weights)
    }

    #[cfg(feature = "rocm")]
    pub fn load(dir: &Path, c: &Config, d: &Device) -> Result<Self> {
        checkpoint(dir, d, |l| {
            let h = c.hidden_size;
            let f = c.intermediate_size;
            let embed = l.load(&[("model.embed_tokens.weight".into(), vec![c.vocab_size, h])])?;
            let mut layers = Vec::new();
            for i in 0..c.num_hidden_layers {
                let prefix = format!("model.layers.{i}");
                let mut one = |suffix: &str, shape: Vec<usize>| {
                    l.load(&[(format!("{prefix}.{suffix}.weight"), shape)])
                };
                let input_norm = one("input_layernorm", vec![h])?;
                let post_norm = one("post_attention_layernorm", vec![h])?;
                let o = one("self_attn.o_proj", vec![h, h])?;
                let down = one("mlp.down_proj", vec![h, f])?;
                let fused = ClassicFused::new(c, i);
                fused.validate(i)?;
                let qkv = l.load(&fused.qkv)?;
                let gu = l.load(&fused.gu)?;
                layers.push(Layer {
                    input_norm: Some(input_norm),
                    qkv,
                    o,
                    post_norm: Some(post_norm),
                    gu,
                    down,
                });
            }
            let norm = l.load(&[("model.norm.weight".into(), vec![h])])?;
            let head = l.load(&[("lm_head.weight".into(), vec![c.vocab_size, h])])?;
            let bytes = l.bytes;
            Ok(Self {
                embed: Some(embed),
                layers,
                norm: Some(norm),
                head,
                bytes,
            })
        })
    }
}

impl LoopvlVisionWeights {
    pub(crate) fn load(
        dir: &Path,
        spec: &crate::model_spec::ModelSpec,
        d: &Device,
    ) -> Result<Self> {
        let mapped = MappedCheckpoint::open(dir)?;
        let manifest = mapped.manifest(spec, crate::format::checkpoint::LoadPolicy::VisionOnly)?;
        let (weights, _) = checkpoint_mapped(&mapped, d, Some(&manifest), false, |l| {
            super::catalog::WeightCatalog::select_dense_half(
                l,
                &manifest,
                spec,
                &d.info.arch,
                crate::format::checkpoint::LoadPolicy::VisionOnly,
            );
            let mut layers = Vec::new();
            for layer in 0..28 {
                let p = format!("vision_encoder.model.encoder.layers.{layer}");
                let qkv = l.load(&["q", "k", "v"].map(|role| {
                    (
                        format!("{p}.self_attn.{role}_proj.weight"),
                        if role == "q" {
                            vec![2048, 1024]
                        } else {
                            vec![1024, 1024]
                        },
                    )
                }))?;
                let gu = l.load(
                    &["gate", "up"]
                        .map(|role| (format!("{p}.mlp.{role}_proj.weight"), vec![3072, 1024])),
                )?;
                layers.push(LoopvlVisionLayer {
                    input_norm: l.load(&[(
                        format!("{p}.{}", glm5_next::GLM_INPUT_LAYERNORM),
                        vec![1024],
                    )])?,
                    post_norm: l.load(&[(
                        format!("{p}.{}", glm5_next::GLM_POST_ATTENTION_LAYERNORM),
                        vec![1024],
                    )])?,
                    q_norm: l.load(&[(format!("{p}.self_attn.q_norm.weight"), vec![128])])?,
                    k_norm: l.load(&[(format!("{p}.self_attn.k_norm.weight"), vec![128])])?,
                    qkv,
                    o: l.load(&[(format!("{p}.self_attn.o_proj.weight"), vec![1024, 2048])])?,
                    gu,
                    down: l.load(&[(format!("{p}.mlp.down_proj.weight"), vec![1024, 3072])])?,
                });
            }
            let f32 = |l: &mut Loader<'_>, name: &str, shape: &[usize]| {
                l.load_bytes(name, shape, Dtype::F32)
            };
            let weights = Self {
                layers,
                patch_weight: l.load(&[(
                    "vision_encoder.model.embeddings.patch_embedding.weight".into(),
                    vec![1024, 3, 14, 14],
                )])?,
                patch_bias: l.load(&[(
                    "vision_encoder.model.embeddings.patch_embedding.bias".into(),
                    vec![1024],
                )])?,
                norm: l.load(&[(
                    "vision_encoder.model.encoder.norm.weight".into(),
                    vec![1024],
                )])?,
                fc1_weight: f32(l, "projector.fc1.weight", &[1536, 1024])?,
                fc1_bias: f32(l, "projector.fc1.bias", &[1536])?,
                fc2_weight: f32(l, "projector.fc2.weight", &[1536, 1536])?,
                fc2_bias: f32(l, "projector.fc2.bias", &[1536])?,
                visual_scale: f32(l, "projector.visual_embedding_scale", &[])?,
                gate_visual: f32(
                    l,
                    "language_model.model.visual_gate.visual_proj.weight",
                    &[256, 1536],
                )?,
                gate_query: f32(
                    l,
                    "language_model.model.visual_gate.query_proj.weight",
                    &[256, 1536],
                )?,
                gate_out: f32(
                    l,
                    "language_model.model.visual_gate.out_proj.weight",
                    &[1, 256],
                )?,
                gate_bias: f32(l, "language_model.model.visual_gate.out_proj.bias", &[1])?,
                raw_alpha: f32(l, "language_model.model.visual_anchor.raw_alpha", &[2])?,
                bytes: l.bytes,
            };
            ensure!(
                weights.bytes == manifest.resident_bytes,
                "LoopVL vision upload byte count mismatch"
            );
            Ok(weights)
        })?;
        Ok(weights)
    }
}

/// DiffusionGemma decoder layer. The published BF16 tensors are placed
/// adjacent at upload; values are unchanged. Sliding layers pack q|k|v; full
/// layers pack q|k and derive V from the shared projection (k_eq_v). Experts
/// hold the fused [experts, 2*inter, hidden] / [experts, hidden, inter] form
/// of the checkpoint, device-resident.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) struct DiffusionLayer {
    pub qkv: CudaSlice<bf16>,
    pub q_norm: CudaSlice<bf16>,
    pub k_norm: CudaSlice<bf16>,
    pub o: CudaSlice<bf16>,
    pub input_norm: CudaSlice<bf16>,
    pub post_attn: CudaSlice<bf16>,
    pub pre_ffn: CudaSlice<bf16>,
    pub pre_ffn2: CudaSlice<bf16>,
    pub post1: CudaSlice<bf16>,
    pub post2: CudaSlice<bf16>,
    pub post: CudaSlice<bf16>,
    pub dense_gu: CudaSlice<bf16>,
    pub dense_down: CudaSlice<bf16>,
    pub router_proj: CudaSlice<bf16>,
    pub router_scale: CudaSlice<bf16>,
    pub per_expert_scale: CudaSlice<bf16>,
    pub layer_scalar: CudaSlice<bf16>,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) struct DiffusionWeights {
    pub embed: CudaSlice<bf16>,
    pub final_norm: CudaSlice<bf16>,
    pub layers: Vec<DiffusionLayer>,
    pub encoder_scalars: Vec<CudaSlice<bf16>>,
    pub sc_pre_norm: CudaSlice<bf16>,
    pub sc_gu: CudaSlice<bf16>,
    pub sc_down: CudaSlice<bf16>,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl DiffusionWeights {
    pub(crate) fn load(
        dir: &Path,
        spec: &crate::model_spec::ModelSpec,
        d: &Device,
    ) -> Result<Self> {
        let mapped = MappedCheckpoint::open(dir)?;
        let manifest = mapped.manifest(spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
        let (weights, _) = checkpoint_mapped(&mapped, d, Some(&manifest), false, |l| {
            let h = spec.hidden as usize;
            let dense = spec.intermediate as usize;
            let moe = spec.moe.as_ref().context("DiffusionGemma MoE missing")?;
            let e = moe.experts as usize;
            let mut layers = Vec::new();
            for (i, plan) in spec.layers.iter().enumerate() {
                let g = plan.geometry.context("layer geometry missing")?;
                let dim = g.head_dim as usize;
                let kvh = g.kv_heads.unwrap_or(spec.kv_heads) as usize;
                let qh = spec.q_heads as usize;
                let p = format!("model.decoder.layers.{i}");
                let mut qkv_specs = vec![
                    (format!("{p}.self_attn.q_proj.weight"), vec![qh * dim, h]),
                    (format!("{p}.self_attn.k_proj.weight"), vec![kvh * dim, h]),
                ];
                if plan.sliding_window.is_some() {
                    qkv_specs.push((format!("{p}.self_attn.v_proj.weight"), vec![kvh * dim, h]));
                }
                let qkv = l.load(&qkv_specs)?;

                let layer = DiffusionLayer {
                    qkv,
                    q_norm: l.load(&[(format!("{p}.self_attn.q_norm.weight"), vec![dim])])?,
                    k_norm: l.load(&[(format!("{p}.self_attn.k_norm.weight"), vec![dim])])?,
                    o: l.load(&[(format!("{p}.self_attn.o_proj.weight"), vec![h, qh * dim])])?,
                    input_norm: l
                        .load(&[(format!("{p}.{}", glm5_next::GLM_INPUT_LAYERNORM), vec![h])])?,
                    post_attn: l.load(&[(
                        format!("{p}.{}", glm5_next::GLM_POST_ATTENTION_LAYERNORM),
                        vec![h],
                    )])?,
                    pre_ffn: l
                        .load(&[(format!("{p}.pre_feedforward_layernorm.weight"), vec![h])])?,
                    pre_ffn2: l
                        .load(&[(format!("{p}.pre_feedforward_layernorm_2.weight"), vec![h])])?,
                    post1: l
                        .load(&[(format!("{p}.post_feedforward_layernorm_1.weight"), vec![h])])?,
                    post2: l
                        .load(&[(format!("{p}.post_feedforward_layernorm_2.weight"), vec![h])])?,
                    post: l.load(&[(format!("{p}.post_feedforward_layernorm.weight"), vec![h])])?,
                    dense_gu: l.load(&[
                        (format!("{p}.mlp.gate_proj.weight"), vec![dense, h]),
                        (format!("{p}.mlp.up_proj.weight"), vec![dense, h]),
                    ])?,
                    dense_down: l.load(&[(format!("{p}.mlp.down_proj.weight"), vec![h, dense])])?,
                    router_proj: l.load(&[(format!("{p}.router.proj.weight"), vec![e, h])])?,
                    router_scale: l.load(&[(format!("{p}.router.scale"), vec![h])])?,
                    per_expert_scale: l
                        .load(&[(format!("{p}.router.per_expert_scale"), vec![e])])?,
                    layer_scalar: l.load(&[(format!("{p}.layer_scalar"), vec![1])])?,
                };
                layers.push(layer);
            }
            let mut encoder_scalars = Vec::new();
            for i in 0..spec.layers.len() {
                encoder_scalars.push(l.load(&[(
                    format!("model.encoder.language_model.layers.{i}.layer_scalar"),
                    vec![1],
                )])?);
                let p = format!("model.decoder.layers.{i}");
                for name in [
                    format!("{p}.experts.gate_up_proj"),
                    format!("{p}.experts.down_proj"),
                ] {
                    l.defer(&name)?;
                }
            }
            let embed = l.load(&[(
                "model.decoder.embed_tokens.weight".to_owned(),
                vec![spec.vocab as usize, h],
            )])?;
            let final_norm = l.load(&[("model.decoder.norm.weight".to_owned(), vec![h])])?;
            Ok(Self {
                embed,
                final_norm,
                layers,
                encoder_scalars,
                sc_pre_norm: l.load(&[(
                    "model.decoder.self_conditioning.pre_norm.weight".to_owned(),
                    vec![h],
                )])?,
                sc_gu: l.load(&[
                    (
                        "model.decoder.self_conditioning.gate_proj.weight".to_owned(),
                        vec![dense, h],
                    ),
                    (
                        "model.decoder.self_conditioning.up_proj.weight".to_owned(),
                        vec![dense, h],
                    ),
                ])?,
                sc_down: l.load(&[(
                    "model.decoder.self_conditioning.down_proj.weight".to_owned(),
                    vec![h, dense],
                )])?,
            })
        })?;
        Ok(weights)
    }
}
