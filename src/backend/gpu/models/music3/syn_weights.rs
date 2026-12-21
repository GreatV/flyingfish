use crate::backend::gpu::weights::{Loader, checkpoint_mapped};
use crate::backend::gpu::{CudaSlice, Device};
use anyhow::{Context, Result, ensure};
use std::path::Path;

/// Normal-draw stream offset: counter[1] = 1, disjoint from the AR
/// categorical draw whose counter is (draw, 0, 0, 0).
pub(crate) const MUSIC3_NORMAL_STREAM: u64 = 1 << 32;

/// BF16 resident weights, vocoder folds, and the largest F32 tensor
/// temporarily resident during in-memory conversion.
pub(super) fn syn_resident_bytes(model: &Path) -> Result<usize> {
    let spec = crate::models::music3::SynSpec::read(model)?;
    let mut tensors = Vec::new();
    for component in ["transformer", "condition_encoder", "vocoder"] {
        let mapped = crate::format::checkpoint::MappedCheckpoint::open_component(
            &model.join(component),
            "diffusion_pytorch_model",
        )?;
        let manifest = match component {
            "transformer" => spec.manifest_transformer(&mapped)?,
            "condition_encoder" => spec.manifest_condition(&mapped)?,
            "vocoder" => spec.manifest_vocoder(&mapped)?,
            _ => unreachable!(),
        };
        for (name, entry) in &manifest.entries {
            if entry.load {
                ensure!(
                    entry.dtype == safetensors::Dtype::F32,
                    "synthesis source {name} is not F32"
                );
                tensors.push((component, name.clone(), entry.bytes));
            }
        }
    }
    synthesis_bytes(&tensors)
}

pub(super) fn synthesis_bytes(tensors: &[(&str, String, usize)]) -> Result<usize> {
    let mut resident = 0usize;
    let mut folds = 0usize;
    let mut conversion_peak = 0usize;
    for (component, name, bytes) in tensors {
        ensure!(bytes % 2 == 0, "odd synthesis tensor byte count {name}");
        resident = resident
            .checked_add(bytes / 2)
            .context("synthesis BF16 byte count overflow")?;
        if *component == "vocoder" && name.ends_with(".weight_v") {
            folds = folds
                .checked_add(bytes / 2)
                .context("vocoder fold byte count overflow")?;
        }
        conversion_peak = conversion_peak.max(*bytes);
    }
    resident
        .checked_add(folds)
        .and_then(|bytes| bytes.checked_add(conversion_peak))
        .context("synthesis loading peak overflow")
}

pub(super) fn synthesis_fits(free: usize, syn_bytes: usize) -> bool {
    syn_bytes
        .checked_add(1 << 30)
        .is_some_and(|required| free > required)
}

/// Published F32 synthesis weights stored as BF16 device bytes.
pub struct Music3SynWeights {
    pub flow: Music3FlowWeights,
    pub cond: Music3CondWeights,
    pub vocoder: Music3VocoderWeights,
}

pub struct Music3FlowWeights {
    pub blocks: Vec<Music3FlowBlock>,
    /// k=1 conv over the concat channels, stored [out, in].
    pub preprocess: CudaSlice<u8>,
    pub postprocess: CudaSlice<u8>,
    pub proj_in: CudaSlice<u8>,
    pub proj_out: CudaSlice<u8>,
    /// Fourier projection weight [fourier_dim / 2, 1].
    pub time_proj: CudaSlice<u8>,
    pub time_l1_w: CudaSlice<u8>,
    pub time_l1_b: CudaSlice<u8>,
    pub time_l2_w: CudaSlice<u8>,
    pub time_l2_b: CudaSlice<u8>,
}

pub struct Music3FlowBlock {
    pub to_q: CudaSlice<u8>,
    pub to_k: CudaSlice<u8>,
    pub to_v: CudaSlice<u8>,
    pub to_out: CudaSlice<u8>,
    pub norm1_w: CudaSlice<u8>,
    pub norm1_b: CudaSlice<u8>,
    pub norm2_w: CudaSlice<u8>,
    pub norm2_b: CudaSlice<u8>,
    pub ff_in_w: CudaSlice<u8>,
    pub ff_in_b: CudaSlice<u8>,
    pub ff_out_w: CudaSlice<u8>,
    pub ff_out_b: CudaSlice<u8>,
}

pub struct Music3CondWeights {
    /// Conv1d k=3 over the fused condition layers, stored [out, in, 3].
    pub proj_w: CudaSlice<u8>,
    pub proj_b: CudaSlice<u8>,
    pub layer_weight_logits: CudaSlice<u8>,
    pub layer_scale: CudaSlice<u8>,
}

pub struct Music3VocoderWeights {
    pub dec_in_proj_w: CudaSlice<u8>,
    pub dec_in_proj_b: CudaSlice<u8>,
    pub conv_in_g: CudaSlice<u8>,
    pub conv_in_v: CudaSlice<u8>,
    pub conv_in_b: CudaSlice<u8>,
    pub blocks: Vec<Music3VocoderBlock>,
    pub snake_out_alpha: CudaSlice<u8>,
    pub conv_out_g: CudaSlice<u8>,
    pub conv_out_v: CudaSlice<u8>,
    pub conv_out_b: CudaSlice<u8>,
}

pub struct Music3VocoderBlock {
    pub snake1_alpha: CudaSlice<u8>,
    /// Weight-norm transposed conv: g [out, 1, 1], v [in, out, kernel].
    pub conv_t_g: CudaSlice<u8>,
    pub conv_t_v: CudaSlice<u8>,
    pub conv_t_b: CudaSlice<u8>,
    /// Dilations 1, 3, 9 in unit order.
    pub units: Vec<Music3VocoderResUnit>,
}

pub struct Music3VocoderResUnit {
    pub snake1_alpha: CudaSlice<u8>,
    pub snake2_alpha: CudaSlice<u8>,
    pub c1_g: CudaSlice<u8>,
    pub c1_v: CudaSlice<u8>,
    pub c1_b: CudaSlice<u8>,
    pub c2_g: CudaSlice<u8>,
    pub c2_v: CudaSlice<u8>,
    pub c2_b: CudaSlice<u8>,
}

impl Music3SynWeights {
    pub(crate) fn load(
        dir: &Path,
        spec: &crate::models::music3::SynSpec,
        d: &Device,
    ) -> Result<Self> {
        let dim = spec.flow_dim() as usize;
        let concat = spec.concat_channels() as usize;
        let ff = spec.flow_ff_inner as usize;
        let mapped_transformer = crate::format::checkpoint::MappedCheckpoint::open_component(
            &dir.join("transformer"),
            "diffusion_pytorch_model",
        )?;
        let manifest_transformer = spec.manifest_transformer(&mapped_transformer)?;
        let (flow, _) = checkpoint_mapped(
            &mapped_transformer,
            d,
            Some(&manifest_transformer),
            false,
            |l| {
                let bf16 = |l: &mut Loader<'_>, name: &str, shape: &[usize]| {
                    l.load_bytes_bf16_from_f32(name, shape)
                };
                let mut blocks = Vec::with_capacity(spec.flow_layers as usize);
                for i in 0..spec.flow_layers as usize {
                    let p = format!("transformer_blocks.{i}");
                    blocks.push(Music3FlowBlock {
                        to_q: bf16(l, &format!("{p}.attn.to_q.weight"), &[dim, dim])?,
                        to_k: bf16(l, &format!("{p}.attn.to_k.weight"), &[dim, dim])?,
                        to_v: bf16(l, &format!("{p}.attn.to_v.weight"), &[dim, dim])?,
                        to_out: bf16(l, &format!("{p}.attn.to_out.0.weight"), &[dim, dim])?,
                        norm1_w: bf16(l, &format!("{p}.norm1.weight"), &[dim])?,
                        norm1_b: bf16(l, &format!("{p}.norm1.bias"), &[dim])?,
                        norm2_w: bf16(l, &format!("{p}.norm2.weight"), &[dim])?,
                        norm2_b: bf16(l, &format!("{p}.norm2.bias"), &[dim])?,
                        ff_in_w: bf16(l, &format!("{p}.ff_in.weight"), &[2 * ff, dim])?,
                        ff_in_b: bf16(l, &format!("{p}.ff_in.bias"), &[2 * ff])?,
                        ff_out_w: bf16(l, &format!("{p}.ff_out.weight"), &[dim, ff])?,
                        ff_out_b: bf16(l, &format!("{p}.ff_out.bias"), &[dim])?,
                    });
                }
                Ok(Music3FlowWeights {
                    blocks,
                    preprocess: bf16(l, "preprocess_conv.weight", &[concat, concat, 1])?,
                    postprocess: bf16(
                        l,
                        "postprocess_conv.weight",
                        &[spec.in_channels as usize, spec.in_channels as usize, 1],
                    )?,
                    proj_in: bf16(l, "proj_in.weight", &[dim, concat])?,
                    proj_out: bf16(l, "proj_out.weight", &[spec.in_channels as usize, dim])?,
                    time_proj: bf16(l, "time_proj.weight", &[spec.fourier_dim as usize / 2, 1])?,
                    time_l1_w: bf16(
                        l,
                        "time_embed.linear_1.weight",
                        &[dim, spec.fourier_dim as usize],
                    )?,
                    time_l1_b: bf16(l, "time_embed.linear_1.bias", &[dim])?,
                    time_l2_w: bf16(l, "time_embed.linear_2.weight", &[dim, dim])?,
                    time_l2_b: bf16(l, "time_embed.linear_2.bias", &[dim])?,
                })
            },
        )?;

        let cond_hidden = spec.cond_hidden as usize;
        let layers = spec.cond_layers as usize;
        let mapped_condition_encoder = crate::format::checkpoint::MappedCheckpoint::open_component(
            &dir.join("condition_encoder"),
            "diffusion_pytorch_model",
        )?;
        let manifest_condition_encoder = spec.manifest_condition(&mapped_condition_encoder)?;
        let (cond, _) = checkpoint_mapped(
            &mapped_condition_encoder,
            d,
            Some(&manifest_condition_encoder),
            false,
            |l| {
                let bf16 = |l: &mut Loader<'_>, name: &str, shape: &[usize]| {
                    l.load_bytes_bf16_from_f32(name, shape)
                };
                Ok(Music3CondWeights {
                    proj_w: bf16(l, "proj.weight", &[spec.cond_out as usize, cond_hidden, 3])?,
                    proj_b: bf16(l, "proj.bias", &[spec.cond_out as usize])?,
                    layer_weight_logits: bf16(l, "layer_weight_logits", &[layers])?,
                    layer_scale: bf16(l, "layer_scale", &[1])?,
                })
            },
        )?;

        // DAC-style decoder: each stage halves the channels while upsampling
        // by its ratio; conv_t kernel = 2 * stride, res units at stage output.
        let hidden = spec.decoder_hidden as usize;
        let mut block_dims = Vec::with_capacity(spec.upsampling.len());
        let mut stage_input = hidden;
        for ratio in &spec.upsampling {
            let output = stage_input / 2;
            block_dims.push((stage_input, output, *ratio as usize));
            stage_input = output;
        }
        let tail = stage_input;
        let mapped_vocoder = crate::format::checkpoint::MappedCheckpoint::open_component(
            &dir.join("vocoder"),
            "diffusion_pytorch_model",
        )?;
        let manifest_vocoder = spec.manifest_vocoder(&mapped_vocoder)?;
        let (vocoder, _) =
            checkpoint_mapped(&mapped_vocoder, d, Some(&manifest_vocoder), false, |l| {
                let bf16 = |l: &mut Loader<'_>, name: &str, shape: &[usize]| {
                    l.load_bytes_bf16_from_f32(name, shape)
                };
                let mut blocks = Vec::with_capacity(block_dims.len());
                for (i, &(in_dim, out_dim, stride)) in block_dims.iter().enumerate() {
                    let kernel = 2 * stride;
                    let b = format!("blocks.{i}");
                    let mut units = Vec::with_capacity(3);
                    for u in 1..=3 {
                        let ru = format!("{b}.res_unit{u}");
                        units.push(Music3VocoderResUnit {
                            snake1_alpha: bf16(l, &format!("{ru}.snake1.alpha"), &[1, out_dim, 1])?,
                            snake2_alpha: bf16(l, &format!("{ru}.snake2.alpha"), &[1, out_dim, 1])?,
                            c1_g: bf16(l, &format!("{ru}.conv1.weight_g"), &[out_dim, 1, 1])?,
                            c1_v: bf16(l, &format!("{ru}.conv1.weight_v"), &[out_dim, out_dim, 7])?,
                            c1_b: bf16(l, &format!("{ru}.conv1.bias"), &[out_dim])?,
                            c2_g: bf16(l, &format!("{ru}.conv2.weight_g"), &[out_dim, 1, 1])?,
                            c2_v: bf16(l, &format!("{ru}.conv2.weight_v"), &[out_dim, out_dim, 1])?,
                            c2_b: bf16(l, &format!("{ru}.conv2.bias"), &[out_dim])?,
                        });
                    }
                    blocks.push(Music3VocoderBlock {
                        snake1_alpha: bf16(l, &format!("{b}.snake1.alpha"), &[1, in_dim, 1])?,
                        conv_t_g: bf16(l, &format!("{b}.conv_t1.weight_g"), &[in_dim, 1, 1])?,
                        conv_t_v: bf16(
                            l,
                            &format!("{b}.conv_t1.weight_v"),
                            &[in_dim, out_dim, kernel],
                        )?,
                        conv_t_b: bf16(l, &format!("{b}.conv_t1.bias"), &[out_dim])?,
                        units,
                    });
                }
                Ok(Music3VocoderWeights {
                    dec_in_proj_w: bf16(
                        l,
                        "dec_in_proj.weight",
                        &[
                            spec.decoder_input as usize,
                            spec.vocoder_stream_channels() as usize,
                            1,
                        ],
                    )?,
                    dec_in_proj_b: bf16(l, "dec_in_proj.bias", &[spec.decoder_input as usize])?,
                    conv_in_g: bf16(l, "conv_in.weight_g", &[hidden, 1, 1])?,
                    conv_in_v: bf16(
                        l,
                        "conv_in.weight_v",
                        &[hidden, spec.decoder_input as usize, 7],
                    )?,
                    conv_in_b: bf16(l, "conv_in.bias", &[hidden])?,
                    blocks,
                    snake_out_alpha: bf16(l, "snake_out.alpha", &[1, tail, 1])?,
                    conv_out_g: bf16(l, "conv_out.weight_g", &[1, 1, 1])?,
                    conv_out_v: bf16(l, "conv_out.weight_v", &[1, tail, 7])?,
                    conv_out_b: bf16(l, "conv_out.bias", &[1])?,
                })
            })?;
        Ok(Self {
            flow,
            cond,
            vocoder,
        })
    }
}
