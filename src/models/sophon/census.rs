//! Generated name, dtype, and shape maps for the published Sophon headers.
use anyhow::{Context, Result, ensure};

use super::{Census, HeaderDtype, TensorHeader};

struct Builder {
    map: Census,
}

impl Builder {
    fn new() -> Self {
        Self { map: Census::new() }
    }

    fn put(&mut self, name: impl AsRef<str>, dtype: HeaderDtype, shape: &[u64]) -> Result<()> {
        let name = name.as_ref();
        let header = TensorHeader::new(dtype, shape).with_context(|| name.to_string())?;
        ensure!(
            self.map.insert(name.to_string(), header).is_none(),
            "duplicate tensor {name}"
        );
        Ok(())
    }

    fn finish(self) -> Census {
        self.map
    }
}

macro_rules! t {
    ($b:ident, $name:expr, $dt:expr, [$($dim:expr),+ $(,)?]) => {
        $b.put($name, $dt, &[$($dim as u64),+])?;
    };
}

const F8: HeaderDtype = HeaderDtype::F8E4M3;
const BF: HeaderDtype = HeaderDtype::Bf16;
const F32: HeaderDtype = HeaderDtype::F32;

fn text_layers(b: &mut Builder, linear: HeaderDtype, scale: bool) -> Result<()> {
    for i in 0..64 {
        let p = format!("language_model.model.layers.{i}.");
        let pairs: [(&str, [u64; 2]); 7] = [
            ("self_attn.q_proj", [8192, 5120]),
            ("self_attn.k_proj", [1024, 5120]),
            ("self_attn.v_proj", [1024, 5120]),
            ("self_attn.o_proj", [5120, 8192]),
            ("mlp.gate_proj", [25600, 5120]),
            ("mlp.up_proj", [25600, 5120]),
            ("mlp.down_proj", [5120, 25600]),
        ];
        for (name, shape) in pairs {
            b.put(format!("{p}{name}.weight"), linear, &shape)?;
            if scale {
                b.put(format!("{p}{name}.weight_scale"), BF, &[shape[0], 1])?;
            }
        }
        t!(b, format!("{p}input_layernorm.weight"), BF, [5120]);
        t!(b, format!("{p}post_attention_layernorm.weight"), BF, [5120]);
        t!(b, format!("{p}self_attn.q_norm.weight"), BF, [128]);
        t!(b, format!("{p}self_attn.k_norm.weight"), BF, [128]);
    }
    Ok(())
}

fn audio_tower(b: &mut Builder) -> Result<()> {
    t!(b, "audio_tower.conv2d1.bias", BF, [480]);
    t!(b, "audio_tower.conv2d1.weight", BF, [480, 1, 3, 3]);
    t!(b, "audio_tower.conv2d2.bias", BF, [480]);
    t!(b, "audio_tower.conv2d2.weight", BF, [480, 480, 3, 3]);
    t!(b, "audio_tower.conv2d3.bias", BF, [480]);
    t!(b, "audio_tower.conv2d3.weight", BF, [480, 480, 3, 3]);
    t!(b, "audio_tower.conv_out.weight", BF, [896, 7680]);
    for i in 0..18 {
        let p = format!("audio_tower.layers.{i}.");
        let stems: [(&str, [u64; 2]); 6] = [
            ("self_attn.q_proj", [896, 896]),
            ("self_attn.k_proj", [896, 896]),
            ("self_attn.v_proj", [896, 896]),
            ("self_attn.out_proj", [896, 896]),
            ("fc1", [3584, 896]),
            ("fc2", [896, 3584]),
        ];
        for (stem, shape) in stems {
            b.put(format!("{p}{stem}.weight"), BF, &shape)?;
            b.put(format!("{p}{stem}.bias"), BF, &[shape[0]])?;
        }
        for stem in ["self_attn_layer_norm", "final_layer_norm"] {
            t!(b, format!("{p}{stem}.weight"), BF, [896]);
            t!(b, format!("{p}{stem}.bias"), BF, [896]);
        }
    }
    t!(b, "audio_tower.ln_post.weight", BF, [896]);
    t!(b, "audio_tower.ln_post.bias", BF, [896]);
    Ok(())
}

fn projector(b: &mut Builder) -> Result<()> {
    t!(b, "multi_modal_projector.ln_pre.weight", BF, [1792]);
    t!(b, "multi_modal_projector.linear_1.weight", BF, [4096, 1792]);
    t!(b, "multi_modal_projector.ln_mid.weight", BF, [2048]);
    t!(b, "multi_modal_projector.linear_2.weight", BF, [5120, 2048]);
    Ok(())
}

fn language_shell(b: &mut Builder, linear: HeaderDtype, scale: bool) -> Result<()> {
    t!(
        b,
        "language_model.model.embed_tokens.weight",
        BF,
        [151936, 5120]
    );
    t!(b, "language_model.model.norm.weight", BF, [5120]);
    t!(b, "language_model.lm_head.weight", BF, [151936, 5120]);
    text_layers(b, linear, scale)?;
    audio_tower(b)?;
    projector(b)?;
    Ok(())
}

pub fn thinker_shard_union() -> Result<Census> {
    let mut b = Builder::new();
    language_shell(&mut b, F8, true)?;
    Ok(b.finish())
}

pub fn audio_file_census() -> Result<Census> {
    let mut b = Builder::new();
    audio_tower(&mut b)?;
    projector(&mut b)?;
    Ok(b.finish())
}

pub fn base_bf16_census() -> Result<Census> {
    let mut b = Builder::new();
    language_shell(&mut b, BF, false)?;
    Ok(b.finish())
}

pub fn visual_census() -> Result<Census> {
    let mut b = Builder::new();
    t!(
        b,
        "model.visual.patch_embed.proj.weight",
        BF,
        [1152, 3, 2, 16, 16]
    );
    t!(b, "model.visual.patch_embed.proj.bias", BF, [1152]);
    t!(b, "model.visual.pos_embed.weight", BF, [2304, 1152]);
    for i in 0..27 {
        let p = format!("model.visual.blocks.{i}.");
        let rows: [(&str, [u64; 2], u64); 4] = [
            ("attn.qkv", [3456, 1152], 3456),
            ("attn.proj", [1152, 1152], 1152),
            ("mlp.linear_fc1", [4304, 1152], 4304),
            ("mlp.linear_fc2", [1152, 4304], 1152),
        ];
        for (stem, shape, bias) in rows {
            b.put(format!("{p}{stem}.weight"), BF, &shape)?;
            b.put(format!("{p}{stem}.bias"), BF, &[bias])?;
        }
        for stem in ["norm1", "norm2"] {
            t!(b, format!("{p}{stem}.weight"), BF, [1152]);
            t!(b, format!("{p}{stem}.bias"), BF, [1152]);
        }
    }
    t!(b, "model.visual.merger.norm.weight", BF, [1152]);
    t!(b, "model.visual.merger.norm.bias", BF, [1152]);
    t!(b, "model.visual.merger.linear_fc1.weight", BF, [4608, 4608]);
    t!(b, "model.visual.merger.linear_fc1.bias", BF, [4608]);
    t!(b, "model.visual.merger.linear_fc2.weight", BF, [5120, 4608]);
    t!(b, "model.visual.merger.linear_fc2.bias", BF, [5120]);
    for i in 0..3 {
        let p = format!("model.visual.deepstack_merger_list.{i}.");
        t!(b, format!("{p}norm.weight"), BF, [4608]);
        t!(b, format!("{p}norm.bias"), BF, [4608]);
        t!(b, format!("{p}linear_fc1.weight"), BF, [4608, 4608]);
        t!(b, format!("{p}linear_fc1.bias"), BF, [4608]);
        t!(b, format!("{p}linear_fc2.weight"), BF, [5120, 4608]);
        t!(b, format!("{p}linear_fc2.bias"), BF, [5120]);
    }
    Ok(b.finish())
}

pub fn blanken_census() -> Result<Census> {
    let mut b = Builder::new();
    t!(b, "model.embed_tokens.weight", BF, [151936, 896]);
    t!(b, "model.norm.weight", BF, [896]);
    for i in 0..24 {
        let p = format!("model.layers.{i}.");
        t!(b, format!("{p}input_layernorm.weight"), BF, [896]);
        t!(b, format!("{p}post_attention_layernorm.weight"), BF, [896]);
        t!(b, format!("{p}self_attn.q_proj.weight"), BF, [896, 896]);
        t!(b, format!("{p}self_attn.q_proj.bias"), BF, [896]);
        t!(b, format!("{p}self_attn.k_proj.weight"), BF, [128, 896]);
        t!(b, format!("{p}self_attn.k_proj.bias"), BF, [128]);
        t!(b, format!("{p}self_attn.v_proj.weight"), BF, [128, 896]);
        t!(b, format!("{p}self_attn.v_proj.bias"), BF, [128]);
        t!(b, format!("{p}self_attn.o_proj.weight"), BF, [896, 896]);
        t!(b, format!("{p}mlp.gate_proj.weight"), BF, [4864, 896]);
        t!(b, format!("{p}mlp.up_proj.weight"), BF, [4864, 896]);
        t!(b, format!("{p}mlp.down_proj.weight"), BF, [896, 4864]);
    }
    Ok(b.finish())
}

fn qwen_block(
    b: &mut Builder,
    prefix: &str,
    layers: usize,
    hidden: u64,
    q: u64,
    kv: u64,
    inter: u64,
) -> Result<()> {
    for i in 0..layers {
        let p = format!("{prefix}{i}.");
        b.put(format!("{p}input_layernorm.weight"), BF, &[hidden])?;
        b.put(format!("{p}post_attention_layernorm.weight"), BF, &[hidden])?;
        b.put(format!("{p}self_attn.q_proj.weight"), BF, &[q, hidden])?;
        b.put(format!("{p}self_attn.k_proj.weight"), BF, &[kv, hidden])?;
        b.put(format!("{p}self_attn.v_proj.weight"), BF, &[kv, hidden])?;
        b.put(format!("{p}self_attn.o_proj.weight"), BF, &[hidden, q])?;
        t!(b, format!("{p}self_attn.q_norm.weight"), BF, [128]);
        t!(b, format!("{p}self_attn.k_norm.weight"), BF, [128]);
        b.put(format!("{p}mlp.gate_proj.weight"), BF, &[inter, hidden])?;
        b.put(format!("{p}mlp.up_proj.weight"), BF, &[inter, hidden])?;
        b.put(format!("{p}mlp.down_proj.weight"), BF, &[hidden, inter])?;
    }
    Ok(())
}

pub fn flash_talker_census() -> Result<Census> {
    let mut b = Builder::new();
    qwen_block(&mut b, "talker.model.layers.", 28, 2048, 2048, 1024, 6144)?;
    t!(b, "talker.model.norm.weight", BF, [2048]);
    t!(b, "talker.model.text_embedding.weight", BF, [151936, 2048]);
    t!(b, "talker.model.codec_embedding.weight", BF, [3072, 2048]);
    t!(b, "talker.codec_head.weight", BF, [3072, 2048]);
    t!(
        b,
        "talker.text_projection.linear_fc1.weight",
        BF,
        [2048, 2048]
    );
    t!(b, "talker.text_projection.linear_fc1.bias", BF, [2048]);
    t!(
        b,
        "talker.text_projection.linear_fc2.weight",
        BF,
        [2048, 2048]
    );
    t!(b, "talker.text_projection.linear_fc2.bias", BF, [2048]);
    // o_proj shape is [1024, 2048].
    for i in 0..5 {
        let p = format!("talker.code_predictor.model.layers.{i}.");
        t!(b, format!("{p}input_layernorm.weight"), BF, [1024]);
        t!(b, format!("{p}post_attention_layernorm.weight"), BF, [1024]);
        t!(b, format!("{p}self_attn.q_proj.weight"), BF, [2048, 1024]);
        t!(b, format!("{p}self_attn.k_proj.weight"), BF, [1024, 1024]);
        t!(b, format!("{p}self_attn.v_proj.weight"), BF, [1024, 1024]);
        t!(b, format!("{p}self_attn.o_proj.weight"), BF, [1024, 2048]);
        t!(b, format!("{p}self_attn.q_norm.weight"), BF, [128]);
        t!(b, format!("{p}self_attn.k_norm.weight"), BF, [128]);
        t!(b, format!("{p}mlp.gate_proj.weight"), BF, [3072, 1024]);
        t!(b, format!("{p}mlp.up_proj.weight"), BF, [3072, 1024]);
        t!(b, format!("{p}mlp.down_proj.weight"), BF, [1024, 3072]);
    }
    t!(b, "talker.code_predictor.model.norm.weight", BF, [1024]);
    t!(
        b,
        "talker.code_predictor.small_to_mtp_projection.weight",
        BF,
        [1024, 2048]
    );
    t!(
        b,
        "talker.code_predictor.small_to_mtp_projection.bias",
        BF,
        [1024]
    );
    for i in 0..15 {
        t!(
            b,
            format!("talker.code_predictor.model.codec_embedding.{i}.weight"),
            BF,
            [2048, 2048]
        );
        t!(
            b,
            format!("talker.code_predictor.lm_head.{i}.weight"),
            BF,
            [2048, 1024]
        );
    }
    t!(b, "speaker_encoder.blocks.0.conv.weight", BF, [512, 128, 5]);
    t!(b, "speaker_encoder.blocks.0.conv.bias", BF, [512]);
    for block in 1..=3 {
        for j in 0..7 {
            let p = format!("speaker_encoder.blocks.{block}.res2net_block.blocks.{j}.conv.");
            t!(b, format!("{p}weight"), BF, [64, 64, 3]);
            t!(b, format!("{p}bias"), BF, [64]);
        }
        let p = format!("speaker_encoder.blocks.{block}.");
        t!(b, format!("{p}se_block.conv1.weight"), BF, [128, 512, 1]);
        t!(b, format!("{p}se_block.conv1.bias"), BF, [128]);
        t!(b, format!("{p}se_block.conv2.weight"), BF, [512, 128, 1]);
        t!(b, format!("{p}se_block.conv2.bias"), BF, [512]);
        t!(b, format!("{p}tdnn1.conv.weight"), BF, [512, 512, 1]);
        t!(b, format!("{p}tdnn1.conv.bias"), BF, [512]);
        t!(b, format!("{p}tdnn2.conv.weight"), BF, [512, 512, 1]);
        t!(b, format!("{p}tdnn2.conv.bias"), BF, [512]);
    }
    t!(b, "speaker_encoder.asp.conv.weight", BF, [1536, 128, 1]);
    t!(b, "speaker_encoder.asp.conv.bias", BF, [1536]);
    t!(
        b,
        "speaker_encoder.asp.tdnn.conv.weight",
        BF,
        [128, 4608, 1]
    );
    t!(b, "speaker_encoder.asp.tdnn.conv.bias", BF, [128]);
    t!(b, "speaker_encoder.mfa.conv.weight", BF, [1536, 1536, 1]);
    t!(b, "speaker_encoder.mfa.conv.bias", BF, [1536]);
    t!(b, "speaker_encoder.fc.weight", BF, [2048, 3072, 1]);
    t!(b, "speaker_encoder.fc.bias", BF, [2048]);
    Ok(b.finish())
}

pub fn flash_tokenizer_census() -> Result<Census> {
    let mut b = Builder::new();
    t!(b, "decoder.pre_conv.conv.weight", F32, [1024, 512, 3]);
    t!(b, "decoder.pre_conv.conv.bias", F32, [1024]);
    t!(
        b,
        "decoder.pre_transformer.input_proj.weight",
        F32,
        [512, 1024]
    );
    t!(b, "decoder.pre_transformer.input_proj.bias", F32, [512]);
    t!(
        b,
        "decoder.pre_transformer.output_proj.weight",
        F32,
        [1024, 512]
    );
    t!(b, "decoder.pre_transformer.output_proj.bias", F32, [1024]);
    t!(b, "decoder.pre_transformer.norm.weight", F32, [512]);
    for i in 0..8 {
        let p = format!("decoder.pre_transformer.layers.{i}.");
        t!(b, format!("{p}input_layernorm.weight"), F32, [512]);
        t!(b, format!("{p}post_attention_layernorm.weight"), F32, [512]);
        t!(b, format!("{p}self_attn.q_proj.weight"), F32, [1024, 512]);
        t!(b, format!("{p}self_attn.k_proj.weight"), F32, [1024, 512]);
        t!(b, format!("{p}self_attn.v_proj.weight"), F32, [1024, 512]);
        t!(b, format!("{p}self_attn.o_proj.weight"), F32, [512, 1024]);
        t!(b, format!("{p}mlp.gate_proj.weight"), F32, [1024, 512]);
        t!(b, format!("{p}mlp.up_proj.weight"), F32, [1024, 512]);
        t!(b, format!("{p}mlp.down_proj.weight"), F32, [512, 1024]);
        t!(b, format!("{p}self_attn_layer_scale.scale"), F32, [512]);
        t!(b, format!("{p}mlp_layer_scale.scale"), F32, [512]);
    }
    t!(
        b,
        "decoder.quantizer.rvq_first.input_proj.weight",
        F32,
        [256, 512, 1]
    );
    t!(
        b,
        "decoder.quantizer.rvq_first.output_proj.weight",
        F32,
        [512, 256, 1]
    );
    t!(
        b,
        "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage",
        F32,
        [2048]
    );
    t!(
        b,
        "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum",
        F32,
        [2048, 256]
    );
    t!(
        b,
        "decoder.quantizer.rvq_rest.input_proj.weight",
        F32,
        [256, 512, 1]
    );
    t!(
        b,
        "decoder.quantizer.rvq_rest.output_proj.weight",
        F32,
        [512, 256, 1]
    );
    for i in 0..15 {
        let p = format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.");
        t!(b, format!("{p}cluster_usage"), F32, [2048]);
        t!(b, format!("{p}embedding_sum"), F32, [2048, 256]);
    }
    for stage in 0..2 {
        let p = format!("decoder.upsample.{stage}.");
        t!(b, format!("{p}0.conv.weight"), F32, [1024, 1024, 2]);
        t!(b, format!("{p}0.conv.bias"), F32, [1024]);
        t!(b, format!("{p}1.dwconv.conv.weight"), F32, [1024, 1, 7]);
        t!(b, format!("{p}1.dwconv.conv.bias"), F32, [1024]);
        t!(b, format!("{p}1.gamma"), F32, [1024]);
        t!(b, format!("{p}1.norm.weight"), F32, [1024]);
        t!(b, format!("{p}1.norm.bias"), F32, [1024]);
        t!(b, format!("{p}1.pwconv1.weight"), F32, [4096, 1024]);
        t!(b, format!("{p}1.pwconv1.bias"), F32, [4096]);
        t!(b, format!("{p}1.pwconv2.weight"), F32, [1024, 4096]);
        t!(b, format!("{p}1.pwconv2.bias"), F32, [1024]);
    }
    // (stage, in_channels, mid_channels, block_1_kernel)
    let stages: [(u64, u64, u64, u64); 4] = [
        (1, 1536, 768, 16),
        (2, 768, 384, 10),
        (3, 384, 192, 8),
        (4, 192, 96, 6),
    ];
    for (idx, inn, mid, kern) in stages {
        let p = format!("decoder.decoder.{idx}.block.");
        b.put(format!("{p}0.alpha"), F32, &[inn])?;
        b.put(format!("{p}0.beta"), F32, &[inn])?;
        b.put(format!("{p}1.conv.weight"), F32, &[inn, mid, kern])?;
        b.put(format!("{p}1.conv.bias"), F32, &[mid])?;
        for block in 2..=4 {
            b.put(format!("{p}{block}.act1.alpha"), F32, &[mid])?;
            b.put(format!("{p}{block}.act1.beta"), F32, &[mid])?;
            b.put(format!("{p}{block}.act2.alpha"), F32, &[mid])?;
            b.put(format!("{p}{block}.act2.beta"), F32, &[mid])?;
            b.put(format!("{p}{block}.conv1.conv.weight"), F32, &[mid, mid, 7])?;
            b.put(format!("{p}{block}.conv1.conv.bias"), F32, &[mid])?;
            b.put(format!("{p}{block}.conv2.conv.weight"), F32, &[mid, mid, 1])?;
            b.put(format!("{p}{block}.conv2.conv.bias"), F32, &[mid])?;
        }
    }
    t!(b, "decoder.decoder.0.conv.weight", F32, [1536, 1024, 7]);
    t!(b, "decoder.decoder.0.conv.bias", F32, [1536]);
    t!(b, "decoder.decoder.5.alpha", F32, [96]);
    t!(b, "decoder.decoder.5.beta", F32, [96]);
    t!(b, "decoder.decoder.6.conv.weight", F32, [1, 96, 7]);
    t!(b, "decoder.decoder.6.conv.bias", F32, [1]);
    t!(b, "encoder.downsample.conv.weight", F32, [512, 512, 4]);
    let convs: [(u64, [u64; 3], u64); 6] = [
        (0, [64, 1, 7], 64),
        (3, [128, 64, 8], 128),
        (6, [256, 128, 10], 256),
        (9, [512, 256, 12], 512),
        (12, [1024, 512, 16], 1024),
        (14, [512, 1024, 3], 512),
    ];
    for (i, weight, bias) in convs {
        b.put(
            format!("encoder.encoder.layers.{i}.conv.weight"),
            F32,
            &weight,
        )?;
        b.put(
            format!("encoder.encoder.layers.{i}.conv.bias"),
            F32,
            &[bias],
        )?;
    }
    // layer, block.1 weight [out, in, k], bias, block.3 weight, bias.
    struct EncResidual {
        layer: u64,
        w1: [u64; 3],
        b1: u64,
        w3: [u64; 3],
        b3: u64,
    }
    let blocks = [
        EncResidual {
            layer: 1,
            w1: [32, 64, 3],
            b1: 32,
            w3: [64, 32, 1],
            b3: 64,
        },
        EncResidual {
            layer: 4,
            w1: [64, 128, 3],
            b1: 64,
            w3: [128, 64, 1],
            b3: 128,
        },
        EncResidual {
            layer: 7,
            w1: [128, 256, 3],
            b1: 128,
            w3: [256, 128, 1],
            b3: 256,
        },
        EncResidual {
            layer: 10,
            w1: [256, 512, 3],
            b1: 256,
            w3: [512, 256, 1],
            b3: 512,
        },
    ];
    for block in blocks {
        let p = format!("encoder.encoder.layers.{}.block.", block.layer);
        b.put(format!("{p}1.conv.weight"), F32, &block.w1)?;
        b.put(format!("{p}1.conv.bias"), F32, &[block.b1])?;
        b.put(format!("{p}3.conv.weight"), F32, &block.w3)?;
        b.put(format!("{p}3.conv.bias"), F32, &[block.b3])?;
    }
    for i in 0..8 {
        let p = format!("encoder.encoder_transformer.layers.{i}.");
        t!(b, format!("{p}input_layernorm.weight"), F32, [512]);
        t!(b, format!("{p}input_layernorm.bias"), F32, [512]);
        t!(b, format!("{p}post_attention_layernorm.weight"), F32, [512]);
        t!(b, format!("{p}post_attention_layernorm.bias"), F32, [512]);
        t!(b, format!("{p}self_attn.q_proj.weight"), F32, [512, 512]);
        t!(b, format!("{p}self_attn.k_proj.weight"), F32, [512, 512]);
        t!(b, format!("{p}self_attn.v_proj.weight"), F32, [512, 512]);
        t!(b, format!("{p}self_attn.o_proj.weight"), F32, [512, 512]);
        t!(b, format!("{p}mlp.fc1.weight"), F32, [2048, 512]);
        t!(b, format!("{p}mlp.fc2.weight"), F32, [512, 2048]);
        t!(b, format!("{p}self_attn_layer_scale.scale"), F32, [512]);
        t!(b, format!("{p}mlp_layer_scale.scale"), F32, [512]);
    }
    let semantic = "encoder.quantizer.semantic_residual_vector_quantizer.";
    t!(
        b,
        format!("{semantic}input_proj.weight"),
        F32,
        [256, 512, 1]
    );
    t!(
        b,
        format!("{semantic}output_proj.weight"),
        F32,
        [512, 256, 1]
    );
    t!(
        b,
        format!("{semantic}layers.0.codebook.cluster_usage"),
        F32,
        [2048]
    );
    t!(
        b,
        format!("{semantic}layers.0.codebook.embed_sum"),
        F32,
        [2048, 256]
    );
    t!(
        b,
        format!("{semantic}layers.0.codebook.initialized"),
        F32,
        [1]
    );
    let acoustic = "encoder.quantizer.acoustic_residual_vector_quantizer.";
    t!(
        b,
        format!("{acoustic}input_proj.weight"),
        F32,
        [256, 512, 1]
    );
    t!(
        b,
        format!("{acoustic}output_proj.weight"),
        F32,
        [512, 256, 1]
    );
    for i in 0..31 {
        let p = format!("{acoustic}layers.{i}.codebook.");
        t!(b, format!("{p}cluster_usage"), F32, [2048]);
        t!(b, format!("{p}embed_sum"), F32, [2048, 256]);
        t!(b, format!("{p}initialized"), F32, [1]);
    }
    Ok(b.finish())
}

fn encoder_layer(b: &mut Builder, prefix: &str, n: usize) -> Result<()> {
    for i in 0..n {
        let p = format!("{prefix}.{i}.");
        for norm in ["norm1", "norm2"] {
            t!(b, format!("{p}{norm}.weight"), F32, [1024]);
            t!(b, format!("{p}{norm}.bias"), F32, [1024]);
        }
        t!(b, format!("{p}self_attn.in_proj_weight"), F32, [3072, 1024]);
        t!(b, format!("{p}self_attn.in_proj_bias"), F32, [3072]);
        t!(
            b,
            format!("{p}self_attn.out_proj.weight"),
            F32,
            [1024, 1024]
        );
        t!(b, format!("{p}self_attn.out_proj.bias"), F32, [1024]);
        t!(b, format!("{p}linear1.weight"), F32, [4096, 1024]);
        t!(b, format!("{p}linear1.bias"), F32, [4096]);
        t!(b, format!("{p}linear2.weight"), F32, [1024, 4096]);
        t!(b, format!("{p}linear2.bias"), F32, [1024]);
    }
    Ok(())
}

pub fn talker220_census() -> Result<Census> {
    let mut b = Builder::new();
    encoder_layer(&mut b, "ctx_enc.layers", 2)?;
    encoder_layer(&mut b, "enc.layers", 4)?;
    for i in 0..12 {
        let p = format!("dec.layers.{i}.");
        for norm in ["norm1", "norm2", "norm3"] {
            t!(b, format!("{p}{norm}.weight"), F32, [1024]);
            t!(b, format!("{p}{norm}.bias"), F32, [1024]);
        }
        for att in ["self_attn", "multihead_attn"] {
            t!(b, format!("{p}{att}.in_proj_weight"), F32, [3072, 1024]);
            t!(b, format!("{p}{att}.in_proj_bias"), F32, [3072]);
            t!(b, format!("{p}{att}.out_proj.weight"), F32, [1024, 1024]);
            t!(b, format!("{p}{att}.out_proj.bias"), F32, [1024]);
        }
        t!(b, format!("{p}linear1.weight"), F32, [4096, 1024]);
        t!(b, format!("{p}linear1.bias"), F32, [4096]);
        t!(b, format!("{p}linear2.weight"), F32, [1024, 4096]);
        t!(b, format!("{p}linear2.bias"), F32, [1024]);
    }
    t!(b, "bos", F32, [1024]);
    t!(b, "ctx_kind.weight", F32, [2, 1024]);
    t!(b, "ctx_out.weight", F32, [1024, 1024]);
    t!(b, "ctx_out.bias", F32, [1024]);
    t!(b, "lang.weight", F32, [3, 1024]);
    t!(b, "ln.weight", F32, [1024]);
    t!(b, "ln.bias", F32, [1024]);
    t!(b, "mu", F32, [5120]);
    t!(b, "sd", F32, [5120]);
    t!(b, "out.weight", F32, [5120, 1024]);
    t!(b, "out.bias", F32, [5120]);
    t!(b, "stop.weight", F32, [1, 1024]);
    t!(b, "stop.bias", F32, [1]);
    t!(b, "adv.weight", F32, [4, 1024]);
    t!(b, "adv.bias", F32, [4]);
    t!(b, "reg.weight", F32, [4, 1024]);
    t!(b, "lead_up.weight", F32, [1024, 12]);
    t!(b, "lead_up.bias", F32, [1024]);
    t!(b, "cin.0.weight", F32, [1024, 5120]);
    t!(b, "cin.0.bias", F32, [1024]);
    t!(b, "cin.1.weight", F32, [1024]);
    t!(b, "cin.1.bias", F32, [1024]);
    t!(b, "tin.0.weight", F32, [1024, 2560]);
    t!(b, "tin.0.bias", F32, [1024]);
    t!(b, "tin.1.weight", F32, [1024]);
    t!(b, "tin.1.bias", F32, [1024]);
    t!(b, "vin.0.weight", F32, [1024, 5120]);
    t!(b, "vin.0.bias", F32, [1024]);
    t!(b, "vin.1.weight", F32, [1024]);
    t!(b, "vin.1.bias", F32, [1024]);
    t!(b, "ev_up.0.weight", F32, [256, 12]);
    t!(b, "ev_up.0.bias", F32, [256]);
    t!(b, "ev_up.2.weight", F32, [1024, 256]);
    t!(b, "ev_up.2.bias", F32, [1024]);
    t!(b, "para_up.0.weight", F32, [256, 15]);
    t!(b, "para_up.0.bias", F32, [256]);
    t!(b, "para_up.2.weight", F32, [1024, 256]);
    t!(b, "para_up.2.bias", F32, [1024]);
    t!(b, "fm.U", F32, [5120, 5120]);
    t!(b, "fm.mu", F32, [5120]);
    t!(b, "fm.ws", F32, [5120]);
    t!(b, "fm.ado.weight", F32, [1536, 768]);
    t!(b, "fm.ado.bias", F32, [1536]);
    t!(b, "fm.out.weight", F32, [1024, 768]);
    t!(b, "fm.out.bias", F32, [1024]);
    t!(b, "fm.xin.weight", F32, [768, 1024]);
    t!(b, "fm.xin.bias", F32, [768]);
    t!(b, "fm.cin.0.weight", F32, [1024]);
    t!(b, "fm.cin.0.bias", F32, [1024]);
    t!(b, "fm.cin.1.weight", F32, [768, 1024]);
    t!(b, "fm.cin.1.bias", F32, [768]);
    t!(b, "fm.tin.0.weight", F32, [768, 256]);
    t!(b, "fm.tin.0.bias", F32, [768]);
    t!(b, "fm.tin.2.weight", F32, [768, 768]);
    t!(b, "fm.tin.2.bias", F32, [768]);
    for i in 0..4 {
        let p = format!("fm.blk.{i}.");
        t!(b, format!("{p}ada.weight"), F32, [2304, 768]);
        t!(b, format!("{p}ada.bias"), F32, [2304]);
        t!(b, format!("{p}mlp.0.weight"), F32, [3072, 768]);
        t!(b, format!("{p}mlp.0.bias"), F32, [3072]);
        t!(b, format!("{p}mlp.2.weight"), F32, [768, 3072]);
        t!(b, format!("{p}mlp.2.bias"), F32, [768]);
    }
    Ok(b.finish())
}

pub fn e2e_embed_census() -> Result<Census> {
    let mut b = Builder::new();
    t!(b, "emb", BF, [151936, 2560]);
    Ok(b.finish())
}

fn adapter_block(b: &mut Builder, prefix: &str, n: usize) -> Result<()> {
    for i in 0..n {
        let p = format!("{prefix}.{i}.");
        t!(b, format!("{p}att.in_proj_weight"), F32, [3840, 1280]);
        t!(b, format!("{p}att.in_proj_bias"), F32, [3840]);
        t!(b, format!("{p}att.out_proj.weight"), F32, [1280, 1280]);
        t!(b, format!("{p}att.out_proj.bias"), F32, [1280]);
        t!(b, format!("{p}ff.0.weight"), F32, [5120, 1280]);
        t!(b, format!("{p}ff.0.bias"), F32, [5120]);
        t!(b, format!("{p}ff.3.weight"), F32, [1280, 5120]);
        t!(b, format!("{p}ff.3.bias"), F32, [1280]);
        t!(b, format!("{p}ln1.weight"), F32, [1280]);
        t!(b, format!("{p}ln1.bias"), F32, [1280]);
        t!(b, format!("{p}ln2.weight"), F32, [1280]);
        t!(b, format!("{p}ln2.bias"), F32, [1280]);
    }
    Ok(())
}

pub fn e2_model_census() -> Result<Census> {
    let mut b = Builder::new();
    adapter_block(&mut b, "adapter.ad.ablocks", 20)?;
    adapter_block(&mut b, "adapter.ad.fblocks", 2)?;
    t!(b, "adapter.ad.aconv.weight", F32, [1280, 1280, 3]);
    t!(b, "adapter.ad.aconv.bias", F32, [1280]);
    t!(b, "adapter.ad.fconv.weight", F32, [1280, 1280, 5]);
    t!(b, "adapter.ad.fconv.bias", F32, [1280]);
    t!(b, "adapter.ad.ain.0.weight", F32, [5120]);
    t!(b, "adapter.ad.ain.0.bias", F32, [5120]);
    t!(b, "adapter.ad.ain.1.weight", F32, [1280, 5120]);
    t!(b, "adapter.ad.ain.1.bias", F32, [1280]);
    t!(b, "adapter.ad.ln.weight", F32, [1280]);
    t!(b, "adapter.ad.ln.bias", F32, [1280]);
    t!(b, "adapter.ad.out.weight", F32, [6561, 1280]);
    t!(b, "adapter.ad.out.bias", F32, [6561]);
    t!(b, "adapter.ad.sub", F32, [4, 1280]);
    t!(b, "adapter.emb.weight", F32, [6561, 80]);
    t!(b, "adapter.pla.conv1.weight", F32, [1024, 80, 4]);
    t!(b, "adapter.pla.conv1.bias", F32, [1024]);
    t!(b, "adapter.pla.conv2.weight", F32, [80, 1024, 3]);
    t!(b, "adapter.pla.conv2.bias", F32, [80]);
    t!(b, "adapter.res.weight", F32, [160, 1280]);
    t!(b, "adapter.res.bias", F32, [160]);
    t!(b, "aff.weight", F32, [80, 192]);
    t!(b, "aff.bias", F32, [80]);
    t!(
        b,
        "decoder.estimator.input_embed.conv_pos_embed.conv1.0.weight",
        F32,
        [1024, 64, 31]
    );
    t!(
        b,
        "decoder.estimator.input_embed.conv_pos_embed.conv1.0.bias",
        F32,
        [1024]
    );
    t!(
        b,
        "decoder.estimator.input_embed.conv_pos_embed.conv2.0.weight",
        F32,
        [1024, 64, 31]
    );
    t!(
        b,
        "decoder.estimator.input_embed.conv_pos_embed.conv2.0.bias",
        F32,
        [1024]
    );
    t!(
        b,
        "decoder.estimator.input_embed.proj.weight",
        F32,
        [1024, 320]
    );
    t!(b, "decoder.estimator.input_embed.proj.bias", F32, [1024]);
    t!(
        b,
        "decoder.estimator.norm_out.linear.weight",
        F32,
        [2048, 1024]
    );
    t!(b, "decoder.estimator.norm_out.linear.bias", F32, [2048]);
    t!(b, "decoder.estimator.proj_out.weight", F32, [80, 1024]);
    t!(b, "decoder.estimator.proj_out.bias", F32, [80]);
    t!(b, "decoder.estimator.rotary_embed.inv_freq", F32, [32]);
    t!(
        b,
        "decoder.estimator.time_embed.time_mlp.0.weight",
        F32,
        [1024, 256]
    );
    t!(
        b,
        "decoder.estimator.time_embed.time_mlp.0.bias",
        F32,
        [1024]
    );
    t!(
        b,
        "decoder.estimator.time_embed.time_mlp.2.weight",
        F32,
        [1024, 1024]
    );
    t!(
        b,
        "decoder.estimator.time_embed.time_mlp.2.bias",
        F32,
        [1024]
    );
    for i in 0..22 {
        let p = format!("decoder.estimator.transformer_blocks.{i}.");
        for q in ["to_q", "to_k", "to_v"] {
            t!(b, format!("{p}attn.{q}.weight"), F32, [1024, 1024]);
            t!(b, format!("{p}attn.{q}.bias"), F32, [1024]);
        }
        t!(b, format!("{p}attn.to_out.0.weight"), F32, [1024, 1024]);
        t!(b, format!("{p}attn.to_out.0.bias"), F32, [1024]);
        t!(b, format!("{p}attn_norm.linear.weight"), F32, [6144, 1024]);
        t!(b, format!("{p}attn_norm.linear.bias"), F32, [6144]);
        t!(b, format!("{p}ff.ff.0.0.weight"), F32, [2048, 1024]);
        t!(b, format!("{p}ff.ff.0.0.bias"), F32, [2048]);
        t!(b, format!("{p}ff.ff.2.weight"), F32, [1024, 2048]);
        t!(b, format!("{p}ff.ff.2.bias"), F32, [1024]);
    }
    Ok(b.finish())
}

fn weight_norm(b: &mut Builder, prefix: &str, bias: u64, original1: &[u64]) -> Result<()> {
    b.put(format!("{prefix}.bias"), F32, &[bias])?;
    b.put(
        format!("{prefix}.parametrizations.weight.original0"),
        F32,
        &[bias, 1, 1],
    )?;
    b.put(
        format!("{prefix}.parametrizations.weight.original1"),
        F32,
        original1,
    )?;
    Ok(())
}

fn res_bank(
    b: &mut Builder,
    prefix: &str,
    n: usize,
    channels: &[u64],
    kernels: &[u64],
) -> Result<()> {
    for i in 0..n {
        let ch = channels[i];
        let kern = kernels[i];
        for which in ["convs1", "convs2"] {
            for d in 0..3 {
                let p = format!("{prefix}.{i}.{which}.{d}");
                b.put(format!("{p}.bias"), F32, &[ch])?;
                b.put(
                    format!("{p}.parametrizations.weight.original0"),
                    F32,
                    &[ch, 1, 1],
                )?;
                b.put(
                    format!("{p}.parametrizations.weight.original1"),
                    F32,
                    &[ch, ch, kern],
                )?;
            }
        }
        for which in ["activations1", "activations2"] {
            for d in 0..3 {
                b.put(format!("{prefix}.{i}.{which}.{d}.alpha"), F32, &[ch])?;
            }
        }
    }
    Ok(())
}

pub fn e2_hift_census() -> Result<Census> {
    let mut b = Builder::new();
    weight_norm(&mut b, "conv_pre", 512, &[512, 80, 5])?;
    weight_norm(&mut b, "conv_post", 18, &[18, 64, 7])?;
    t!(b, "m_source.l_linear.weight", F32, [1, 9]);
    t!(b, "m_source.l_linear.bias", F32, [1]);
    t!(b, "f0_predictor.classifier.weight", F32, [1, 512]);
    t!(b, "f0_predictor.classifier.bias", F32, [1]);
    let cond: [(u64, [u64; 3]); 5] = [
        (0, [512, 80, 4]),
        (2, [512, 512, 3]),
        (4, [512, 512, 3]),
        (6, [512, 512, 3]),
        (8, [512, 512, 3]),
    ];
    for (i, shape) in cond {
        weight_norm(&mut b, &format!("f0_predictor.condnet.{i}"), 512, &shape)?;
    }
    let channels = [256, 256, 256, 128, 128, 128, 64, 64, 64];
    let kernels = [3, 7, 11, 3, 7, 11, 3, 7, 11];
    res_bank(&mut b, "resblocks", 9, &channels, &kernels)?;
    let ups: [(u64, u64, u64, u64); 3] = [(0, 256, 512, 16), (1, 128, 256, 11), (2, 64, 128, 7)];
    for (i, out_ch, in_ch, kern) in ups {
        weight_norm(&mut b, &format!("ups.{i}"), out_ch, &[out_ch, in_ch, kern])?;
    }
    let downs: [(u64, u64, u64); 3] = [(0, 256, 30), (1, 128, 6), (2, 64, 1)];
    for (i, ch, kern) in downs {
        b.put(format!("source_downs.{i}.bias"), F32, &[ch])?;
        b.put(format!("source_downs.{i}.weight"), F32, &[ch, 18, kern])?;
    }
    res_bank(&mut b, "source_resblocks", 3, &[256, 128, 64], &[7, 7, 11])?;
    Ok(b.finish())
}

pub fn lora_census() -> Result<Census> {
    let mut b = Builder::new();
    let specs: [(&str, [u64; 2], [u64; 2]); 7] = [
        ("self_attn.q_proj", [16, 5120], [8192, 16]),
        ("self_attn.k_proj", [16, 5120], [1024, 16]),
        ("self_attn.v_proj", [16, 5120], [1024, 16]),
        ("self_attn.o_proj", [16, 8192], [5120, 16]),
        ("mlp.gate_proj", [16, 5120], [25600, 16]),
        ("mlp.up_proj", [16, 5120], [25600, 16]),
        ("mlp.down_proj", [16, 25600], [5120, 16]),
    ];
    for i in 0..64 {
        for (name, a, bb) in specs {
            let p = format!("base_model.model.language_model.model.layers.{i}.{name}.");
            b.put(format!("{p}lora_A.weight"), F32, &a)?;
            b.put(format!("{p}lora_B.weight"), F32, &bb)?;
        }
    }
    Ok(b.finish())
}

pub fn chelsie_census() -> Result<Census> {
    let mut b = Builder::new();
    let langs: [(&str, u64); 3] = [("en", 216), ("ja", 200), ("zh", 232)];
    for (lang, frames) in langs {
        b.put(format!("ctx.{lang}"), F32, &[29, 5120])?;
        b.put(format!("prompt_mel.{lang}"), F32, &[1, 80, frames])?;
        b.put(format!("prompt_mu.{lang}"), F32, &[1, 80, frames])?;
        b.put(format!("spk.{lang}"), F32, &[1, 192])?;
    }
    Ok(b.finish())
}
