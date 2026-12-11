//! Parakeet realtime EOU 120m: spec from the .nemo model_config.yaml, read in place.

#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::eou::Eou;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine::models::eou::EouUtterance;

use anyhow::{Context, Result, bail, ensure};
use memmap2::MmapOptions;
use std::{fs::File, path::Path};

use crate::format::yaml::{self, u32_of};

pub struct EouSpec {
    pub sample_rate: u32,
    pub features: u32,
    pub n_fft: u32,
    pub window_size: f64,
    pub window_stride: f64,
    pub frame_splicing: u32,
    pub dither: f64,
    pub pad_to: u32,
    pub n_layers: u32,
    pub d_model: u32,
    pub feat_in: u32,
    pub subsampling_factor: u32,
    pub subsampling_conv_channels: u32,
    pub causal_downsampling: bool,
    pub ff_expansion_factor: u32,
    pub n_heads: u32,
    pub att_left: u32,
    pub att_right: u32,
    pub pos_emb_max_len: u32,
    pub conv_kernel_size: u32,
    pub pred_hidden: u32,
    pub pred_rnn_layers: u32,
    pub vocab_size: u32,
    pub blank_as_pad: bool,
    pub joint_hidden: u32,
    pub num_classes: u32,
}

impl EouSpec {
    /// Reads `model_config.yaml` out of the `.nemo` tar archive in place.
    pub fn read(nemo: &Path) -> Result<Self> {
        let root = crate::format::checkpoint::read_nemo_config(nemo)?;
        let preprocessor = root.mapping("preprocessor")?;
        let encoder = root.mapping("encoder")?;
        let decoder = root.mapping("decoder")?;
        let prednet = decoder.mapping("prednet")?;
        let joint = root.mapping("joint")?;
        let jointnet = joint.mapping("jointnet")?;
        ensure!(
            root.text("token_init_method")? == "constant",
            "EOU token init method"
        );
        ensure!(
            preprocessor.text("normalize")? == "NA",
            "EOU preprocessor normalization"
        );
        let context = encoder.sequence("att_context_size")?;
        let context_value = |index: usize| -> Result<u32> {
            let yaml::Value::Scalar(text) = context
                .get(index)
                .with_context(|| format!("att_context_size item {index}"))?
            else {
                bail!("att_context_size item {index} is not a scalar");
            };
            Ok(u32::try_from(text.parse::<i64>()?)?)
        };
        ensure!(
            encoder.text("subsampling")? == "dw_striding"
                && encoder.text("self_attention_model")? == "rel_pos"
                && encoder.text("att_context_style")? == "chunked_limited"
                && encoder.text("conv_context_size")? == "causal"
                && encoder.text("conv_norm_type")? == "layer_norm"
                && !encoder.boolean("xscaling")?
                && !encoder.boolean("use_bias")?,
            "EOU encoder architecture variant"
        );
        ensure!(
            jointnet.text("activation")? == "relu",
            "EOU joint activation"
        );
        ensure!(decoder.boolean("blank_as_pad")?, "EOU blank as pad");
        Ok(Self {
            sample_rate: u32_of(&root, "sample_rate")?,
            features: u32_of(preprocessor, "features")?,
            n_fft: u32_of(preprocessor, "n_fft")?,
            window_size: preprocessor.float("window_size")?,
            window_stride: preprocessor.float("window_stride")?,
            frame_splicing: u32_of(preprocessor, "frame_splicing")?,
            dither: preprocessor.float("dither")?,
            pad_to: u32_of(preprocessor, "pad_to")?,
            n_layers: u32_of(encoder, "n_layers")?,
            d_model: u32_of(encoder, "d_model")?,
            feat_in: u32_of(encoder, "feat_in")?,
            subsampling_factor: u32_of(encoder, "subsampling_factor")?,
            subsampling_conv_channels: u32_of(encoder, "subsampling_conv_channels")?,
            causal_downsampling: encoder.boolean("causal_downsampling")?,
            ff_expansion_factor: u32_of(encoder, "ff_expansion_factor")?,
            n_heads: u32_of(encoder, "n_heads")?,
            att_left: context_value(0)?,
            att_right: context_value(1)?,
            pos_emb_max_len: u32_of(encoder, "pos_emb_max_len")?,
            conv_kernel_size: u32_of(encoder, "conv_kernel_size")?,
            pred_hidden: u32_of(prednet, "pred_hidden")?,
            pred_rnn_layers: u32_of(prednet, "pred_rnn_layers")?,
            vocab_size: u32_of(decoder, "vocab_size")?,
            blank_as_pad: decoder.boolean("blank_as_pad")?,
            joint_hidden: u32_of(jointnet, "joint_hidden")?,
            num_classes: u32_of(joint, "num_classes")?,
        })
    }

    pub fn conformer(&self) -> crate::models::parakeet::FastConformer {
        crate::models::parakeet::FastConformer {
            layers: self.n_layers,
            hidden: self.d_model,
            heads: self.n_heads,
            conv_kernel: self.conv_kernel_size,
            attention_bias: false,
            convolution_bias: false,
            prefix: "encoder",
            max_position: self.pos_emb_max_len,
            conv_batch_norm: false,
            pad_left: 2,
            pad_right: 1,
            depthwise_left: self.conv_kernel_size - 1,
            // 256 channels times 128/8 + 1 subsampled rows = 4352
            linear_in: 4352,
            // chunked_limited [70, 1]: chunk = right + 1 = 2 rows, 35 left chunks
            chunk_size: 2,
            left_chunks: 35,
            conv_names: [
                "pre_encode.conv.0",
                "pre_encode.conv.2",
                "pre_encode.conv.5",
            ],
            pointwise_names: ["pre_encode.conv.3", "pre_encode.conv.6"],
            linear_name: "pre_encode.out",
            attention_names: [
                "linear_q",
                "linear_k",
                "linear_v",
                "linear_out",
                "linear_pos",
                "pos_bias_u",
                "pos_bias_v",
            ],
            conv_norm_name: "batch_norm",
        }
    }

    pub fn mel(&self) -> crate::media::audio::LogMelConfig {
        crate::media::audio::LogMelConfig::from_nemo_windows(
            self.sample_rate,
            self.n_fft,
            self.window_size,
            self.window_stride,
            self.features,
        )
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.sample_rate == 16_000
                && self.features == 128
                && self.n_fft == 512
                && self.window_size == 0.025
                && self.window_stride == 0.01
                && self.frame_splicing == 1
                && self.dither == 1e-5
                && self.pad_to == 0,
            "EOU preprocessor mismatch"
        );
        ensure!(
            self.n_layers == 17
                && self.d_model == 512
                && self.feat_in == 128
                && self.subsampling_factor == 8
                && self.subsampling_conv_channels == 256
                && self.causal_downsampling
                && self.ff_expansion_factor == 4
                && self.n_heads == 8
                && self.att_left == 70
                && self.att_right == 1
                && self.pos_emb_max_len == 5000
                && self.conv_kernel_size == 9,
            "EOU encoder mismatch"
        );
        ensure!(
            self.pred_hidden == 640
                && self.pred_rnn_layers == 1
                && self.vocab_size == 1026
                && self.blank_as_pad
                && self.joint_hidden == 640
                && self.num_classes == 1026,
            "EOU decoder/joint mismatch"
        );
        Ok(())
    }
}

fn unigram(vocabulary: &str) -> Result<tokenizers::Tokenizer> {
    let mut pieces = Vec::new();
    for line in vocabulary.lines() {
        let (piece, score) = line.rsplit_once('\t').context("EOU vocabulary row")?;
        let score = score.parse::<f64>()?;
        ensure!(score.is_finite(), "EOU vocabulary score is not finite");
        pieces.push((piece.to_string(), score));
    }
    let model = tokenizers::models::unigram::Unigram::from(pieces, Some(0), false)
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_decoder(Some(tokenizers::pre_tokenizers::metaspace::Metaspace::new(
        '▁',
        tokenizers::pre_tokenizers::metaspace::PrependScheme::Always,
        true,
    )));
    Ok(tokenizer)
}

pub fn eou_decode(nemo: &Path, ids: &[u32]) -> Result<String> {
    crate::format::tokenizer::decode_with(&eou_tokenizer(nemo)?, ids)
}

fn eou_tokenizer(nemo: &Path) -> Result<tokenizers::Tokenizer> {
    let file = File::open(nemo)?;
    let map = unsafe { MmapOptions::new().map(&file)? };
    let bytes = &map[crate::format::checkpoint::tar_member_suffix(&map, "_tokenizer.vocab")?];
    unigram(std::str::from_utf8(bytes)?)
}

#[cfg(feature = "cuda")]
pub fn transcribe(
    nemo: &Path,
    waveform: &[f32],
    stream: bool,
    options: crate::RunOptions,
) -> Result<crate::media::Transcription> {
    let spec = EouSpec::read(nemo)?;
    spec.validate()?;
    let device = crate::backend::cuda::Device::new(options.device)?;
    let mut model = Eou::load(nemo, &device)?;
    let features = model.features(waveform)?;
    if stream {
        let (utterances, _) = model.stream_decode_timed(&features)?;
        let mut segments = Vec::new();
        if !utterances.is_empty() {
            let mut start = 0.0;
            let tokenizer = eou_tokenizer(nemo)?;
            for utterance in utterances {
                let ids: Vec<_> = utterance
                    .tokens
                    .into_iter()
                    .filter(|token| *token != spec.vocab_size - 2)
                    .collect();
                let text = crate::format::tokenizer::decode_with(&tokenizer, &ids)?;
                let end = utterance.end_step as f64 * 0.08;
                segments.push(crate::media::TextSegment { start, end, text });
                start = end;
            }
        }
        let text = segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Ok(crate::media::Transcription {
            text,
            segments,
            words: Vec::new(),
        })
    } else {
        let valid = features.len() / spec.features as usize;
        let ids = model.decode(&features, valid)?;
        let text = eou_decode(nemo, &ids)?;
        crate::media::Transcription::whole_clip(text, waveform.len() as f64 / 16000.0)
    }
}

#[cfg(test)]
mod tests;
