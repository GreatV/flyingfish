//! Parakeet TDT published configuration and tensor contract.
#[cfg(all(feature = "cuda", test))]
pub use crate::backend::cuda::engine_parakeet::StreamOmit;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::engine_parakeet::{
    NemotronStream, ParakeetEncoder, ParakeetTdt, StreamChunk, TdtTrajectory,
};

use crate::{
    audio::LogMelConfig,
    checkpoint::MappedCheckpoint,
    model_spec::{equal, exact_keys, positive, u32_list},
};
use anyhow::{Context, Result, ensure};
use safetensors::Dtype;
use serde_json::Value;
use std::{collections::BTreeMap, path::Path};

#[derive(Clone, Copy)]
pub struct FastConformer {
    pub layers: u32,
    pub hidden: u32,
    pub heads: u32,
    pub conv_kernel: u32,
    pub attention_bias: bool,
    pub convolution_bias: bool,
    pub prefix: &'static str,
    pub max_position: u32,
    pub conv_batch_norm: bool,
    pub pad_left: u32,
    pub pad_right: u32,
    pub depthwise_left: u32,
    pub linear_in: u32,
    pub chunk_size: u32,
    pub left_chunks: u32,
    pub conv_names: [&'static str; 3],
    pub pointwise_names: [&'static str; 2],
    pub linear_name: &'static str,
    pub attention_names: [&'static str; 7],
    pub conv_norm_name: &'static str,
}

/// Stride-2 kernel-3 output length for the given left and right pads.
pub fn conv_out(n: usize, left: u32, right: u32) -> Result<usize> {
    let span = n
        .checked_add(left as usize)
        .and_then(|value| value.checked_add(right as usize))
        .context("convolution span overflow")?;
    ensure!(
        span >= 3,
        "convolution span {span} is shorter than the kernel"
    );
    Ok((span - 3) / 2 + 1)
}

/// `[time_left, time_right, freq_left, freq_right]`. Time pads are 0.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn stream_conv_pads(pad_left: u32, pad_right: u32) -> [u32; 4] {
    [0, 0, pad_left, pad_right]
}

pub fn position_rows_fit(rows: usize, max_position: u32) -> Result<()> {
    ensure!(
        rows > 0 && rows <= max_position as usize,
        "position rows {rows} exceed max_position_embeddings {max_position}"
    );
    Ok(())
}

impl FastConformer {
    pub fn insert_tensors(&self, expected: &mut BTreeMap<String, (Dtype, Vec<usize>)>) {
        let hidden = self.hidden as usize;
        let intermediate = 4096usize;
        let channels = 256usize;
        let heads = self.heads as usize;
        let head_dim = hidden / heads;
        let kernel = self.conv_kernel as usize;
        let mut put = |name: String, dtype: Dtype, shape: &[usize]| {
            expected.insert(name, (dtype, shape.to_vec()));
        };
        for layer in 0..self.layers {
            let prefix = format!("{}.layers.{layer}", self.prefix);
            for branch in ["feed_forward1", "feed_forward2"] {
                put(
                    format!("{prefix}.{branch}.linear1.weight"),
                    Dtype::F32,
                    &[intermediate, hidden],
                );
                put(
                    format!("{prefix}.{branch}.linear2.weight"),
                    Dtype::F32,
                    &[hidden, intermediate],
                );
                if self.attention_bias {
                    put(
                        format!("{prefix}.{branch}.linear1.bias"),
                        Dtype::F32,
                        &[intermediate],
                    );
                    put(
                        format!("{prefix}.{branch}.linear2.bias"),
                        Dtype::F32,
                        &[hidden],
                    );
                }
            }
            for norm in [
                "norm_feed_forward1",
                "norm_self_att",
                "norm_conv",
                "norm_feed_forward2",
                "norm_out",
            ] {
                put(format!("{prefix}.{norm}.weight"), Dtype::F32, &[hidden]);
                put(format!("{prefix}.{norm}.bias"), Dtype::F32, &[hidden]);
            }
            for projection in ["q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj"] {
                put(
                    format!("{prefix}.self_attn.{projection}.weight"),
                    Dtype::F32,
                    &[hidden, hidden],
                );
            }
            if self.attention_bias {
                for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    put(
                        format!("{prefix}.self_attn.{projection}.bias"),
                        Dtype::F32,
                        &[hidden],
                    );
                }
            }
            put(
                format!("{prefix}.self_attn.bias_u"),
                Dtype::F32,
                &[heads, head_dim],
            );
            put(
                format!("{prefix}.self_attn.bias_v"),
                Dtype::F32,
                &[heads, head_dim],
            );
            put(
                format!("{prefix}.conv.pointwise_conv1.weight"),
                Dtype::F32,
                &[2 * hidden, hidden, 1],
            );
            put(
                format!("{prefix}.conv.pointwise_conv2.weight"),
                Dtype::F32,
                &[hidden, hidden, 1],
            );
            put(
                format!("{prefix}.conv.depthwise_conv.weight"),
                Dtype::F32,
                &[hidden, 1, kernel],
            );
            if self.convolution_bias {
                put(
                    format!("{prefix}.conv.pointwise_conv1.bias"),
                    Dtype::F32,
                    &[2 * hidden],
                );
                put(
                    format!("{prefix}.conv.pointwise_conv2.bias"),
                    Dtype::F32,
                    &[hidden],
                );
                put(
                    format!("{prefix}.conv.depthwise_conv.bias"),
                    Dtype::F32,
                    &[hidden],
                );
            }
            if self.conv_batch_norm {
                for name in ["weight", "bias", "running_mean", "running_var"] {
                    put(format!("{prefix}.conv.norm.{name}"), Dtype::F32, &[hidden]);
                }
                put(
                    format!("{prefix}.conv.norm.num_batches_tracked"),
                    Dtype::I64,
                    &[],
                );
            } else {
                put(format!("{prefix}.conv.norm.weight"), Dtype::F32, &[hidden]);
                put(format!("{prefix}.conv.norm.bias"), Dtype::F32, &[hidden]);
            }
        }
        for name in self.conv_names {
            put(
                format!("{}.{name}.weight", self.prefix),
                Dtype::F32,
                &[channels, 1, 3, 3],
            );
            put(
                format!("{}.{name}.bias", self.prefix),
                Dtype::F32,
                &[channels],
            );
        }
        for name in self.pointwise_names {
            put(
                format!("{}.{name}.weight", self.prefix),
                Dtype::F32,
                &[channels, channels, 1, 1],
            );
            put(
                format!("{}.{name}.bias", self.prefix),
                Dtype::F32,
                &[channels],
            );
        }
        put(
            format!("{}.subsampling.linear.weight", self.prefix),
            Dtype::F32,
            &[hidden, self.linear_in as usize],
        );
        put(
            format!("{}.subsampling.linear.bias", self.prefix),
            Dtype::F32,
            &[hidden],
        );
    }
}

pub fn feature_log_mel(features: &Value, extractor_type: &str) -> Result<LogMelConfig> {
    exact_keys(
        features,
        &[
            "feature_extractor_type",
            "feature_size",
            "hop_length",
            "n_fft",
            "padding_side",
            "padding_value",
            "preemphasis",
            "return_attention_mask",
            "sampling_rate",
            "win_length",
        ],
        "Parakeet feature extractor",
    )?;
    for (key, value) in [
        ("feature_extractor_type", extractor_type.into()),
        ("padding_side", "right".into()),
        ("padding_value", 0.0.into()),
        ("return_attention_mask", true.into()),
    ] {
        equal(features, key, value)?;
    }
    ensure!(
        positive(features, "feature_size")? == 128
            && positive(features, "hop_length")? == 160
            && positive(features, "n_fft")? == 512
            && positive(features, "sampling_rate")? == 16000
            && positive(features, "win_length")? == 400,
        "unsupported mel geometry"
    );
    let preemphasis = features["preemphasis"]
        .as_f64()
        .context("invalid preemphasis")? as f32;
    ensure!(preemphasis == 0.97, "unsupported preemphasis");
    Ok(LogMelConfig {
        sampling_rate: 16000,
        n_fft: 512,
        win_length: 400,
        hop_length: 160,
        mel_bins: 128,
        preemphasis,
        log_guard: 2.0f32.powi(-24),
        norm_eps: 1e-5,
    })
}

pub(crate) fn require_checkpoint(
    checkpoint: &MappedCheckpoint,
    mut expected: BTreeMap<String, (Dtype, Vec<usize>)>,
    label: &str,
) -> Result<usize> {
    let count = expected.len();
    for shard in checkpoint.views()?.values() {
        for (name, tensor) in shard.iter() {
            let (dtype, shape) = expected
                .remove(name)
                .with_context(|| format!("{label} tensor unexpected: {name}"))?;
            ensure!(
                tensor.dtype() == dtype && tensor.shape() == shape,
                "{label} tensor contract mismatch: {name}"
            );
        }
    }
    if let Some((name, _)) = expected.first_key_value() {
        anyhow::bail!("{label} tensor missing: {name}");
    }
    Ok(count)
}

pub(crate) fn read_speech_spec<S>(
    directory: &Path,
    from_json: fn(&Value, &Value, &Value) -> Result<S>,
    validate_checkpoint: fn(&S, &MappedCheckpoint) -> Result<usize>,
) -> Result<S> {
    let root = serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
    let processor =
        serde_json::from_slice(&std::fs::read(directory.join("processor_config.json"))?)?;
    let generation =
        serde_json::from_slice(&std::fs::read(directory.join("generation_config.json"))?)?;
    let spec = from_json(&root, &processor, &generation)?;
    validate_checkpoint(&spec, &MappedCheckpoint::open(directory)?)?;
    Ok(spec)
}

pub struct ParakeetSpec {
    pub hidden: u32,
    pub intermediate: u32,
    pub layers: u32,
    pub heads: u32,
    pub max_position: u32,
    pub conv_kernel: u32,
    pub attention_bias: bool,
    pub convolution_bias: bool,
    pub subsampling_channels: u32,
    pub decoder_hidden: u32,
    pub decoder_layers: u32,
    pub vocab: u32,
    pub blank: u32,
    pub max_symbols: u32,
    pub eos: u32,
    pub durations: Vec<u32>,
    pub mel: LogMelConfig,
}

impl ParakeetSpec {
    pub fn read(directory: &Path) -> Result<Self> {
        read_speech_spec(directory, Self::from_json, Self::validate_checkpoint)
    }

    pub fn from_json(root: &Value, processor: &Value, generation: &Value) -> Result<Self> {
        exact_keys(
            root,
            &[
                "architectures",
                "blank_token_id",
                "decoder_hidden_size",
                "dtype",
                "durations",
                "encoder_config",
                "hidden_act",
                "initializer_range",
                "is_encoder_decoder",
                "max_symbols_per_step",
                "model_type",
                "num_decoder_layers",
                "pad_token_id",
                "transformers_version",
                "vocab_size",
            ],
            "Parakeet config",
        )?;
        for (key, value) in [
            ("architectures", serde_json::json!(["ParakeetForTDT"])),
            ("model_type", "parakeet_tdt".into()),
            ("dtype", "float32".into()),
            ("hidden_act", "relu".into()),
            ("initializer_range", 0.02.into()),
            ("is_encoder_decoder", true.into()),
            ("pad_token_id", 2.into()),
        ] {
            equal(root, key, value)?;
        }
        let encoder = root
            .get("encoder_config")
            .context("encoder_config missing")?;
        exact_keys(
            encoder,
            &[
                "activation_dropout",
                "attention_bias",
                "attention_dropout",
                "conv_kernel_size",
                "convolution_bias",
                "dropout",
                "dropout_positions",
                "hidden_act",
                "hidden_size",
                "initializer_range",
                "intermediate_size",
                "layerdrop",
                "max_position_embeddings",
                "model_type",
                "num_attention_heads",
                "num_hidden_layers",
                "num_key_value_heads",
                "num_mel_bins",
                "scale_input",
                "subsampling_conv_channels",
                "subsampling_conv_kernel_size",
                "subsampling_conv_stride",
                "subsampling_factor",
            ],
            "Parakeet encoder config",
        )?;
        for (key, value) in [
            ("model_type", "parakeet_encoder".into()),
            ("hidden_act", "silu".into()),
            ("initializer_range", 0.02.into()),
            ("attention_bias", false.into()),
            ("convolution_bias", false.into()),
            ("scale_input", false.into()),
            ("activation_dropout", 0.1.into()),
            ("attention_dropout", 0.1.into()),
            ("dropout", 0.1.into()),
            ("dropout_positions", 0.0.into()),
            ("layerdrop", 0.1.into()),
            ("subsampling_conv_kernel_size", 3.into()),
            ("subsampling_conv_stride", 2.into()),
            ("subsampling_factor", 8.into()),
        ] {
            equal(encoder, key, value)?;
        }
        let hidden = positive(encoder, "hidden_size")?;
        let heads = positive(encoder, "num_attention_heads")?;
        ensure!(
            hidden == 1024
                && heads == 8
                && positive(encoder, "num_key_value_heads")? == heads
                && positive(encoder, "num_hidden_layers")? == 24
                && positive(encoder, "intermediate_size")? == 4096
                && positive(encoder, "num_mel_bins")? == 128
                && positive(encoder, "max_position_embeddings")? == 5000
                && positive(encoder, "subsampling_conv_channels")? == 256
                && positive(encoder, "conv_kernel_size")? == 9,
            "unsupported Parakeet encoder geometry"
        );
        let attention_bias = encoder["attention_bias"]
            .as_bool()
            .context("invalid attention_bias")?;
        let convolution_bias = encoder["convolution_bias"]
            .as_bool()
            .context("invalid convolution_bias")?;
        let vocab = positive(root, "vocab_size")?;
        let blank = positive(root, "blank_token_id")?;
        let durations = u32_list(root, "durations")?;
        let decoder_hidden = positive(root, "decoder_hidden_size")?;
        let decoder_layers = positive(root, "num_decoder_layers")?;
        let max_symbols = positive(root, "max_symbols_per_step")?;
        ensure!(
            vocab == 8193
                && blank == 8192
                && decoder_hidden == 640
                && decoder_layers == 2
                && max_symbols == 10
                && durations == [0, 1, 2, 3, 4],
            "unsupported Parakeet TDT decoder geometry"
        );
        exact_keys(
            processor,
            &["blank_token", "feature_extractor", "processor_class"],
            "Parakeet processor config",
        )?;
        equal(processor, "processor_class", "ParakeetProcessor".into())?;
        equal(processor, "blank_token", "<blank>".into())?;
        let features = processor
            .get("feature_extractor")
            .context("Parakeet feature_extractor missing")?;
        let mel = feature_log_mel(features, "ParakeetFeatureExtractor")?;
        exact_keys(
            generation,
            &[
                "_from_model_config",
                "decoder_start_token_id",
                "eos_token_id",
                "output_attentions",
                "output_hidden_states",
                "pad_token_id",
                "suppress_tokens",
                "transformers_version",
            ],
            "Parakeet generation config",
        )?;
        for (key, value) in [
            ("_from_model_config", true.into()),
            ("decoder_start_token_id", blank.into()),
            ("eos_token_id", 3.into()),
            ("pad_token_id", 2.into()),
            ("output_attentions", false.into()),
            ("output_hidden_states", false.into()),
            (
                "suppress_tokens",
                serde_json::json!([8193, 8194, 8195, 8196, 8197]),
            ),
        ] {
            equal(generation, key, value)?;
        }
        let eos = positive(generation, "eos_token_id")?;
        Ok(Self {
            hidden,
            intermediate: 4096,
            layers: 24,
            heads,
            max_position: 5000,
            conv_kernel: 9,
            attention_bias,
            convolution_bias,
            subsampling_channels: 256,
            decoder_hidden,
            decoder_layers,
            vocab,
            blank,
            max_symbols,
            eos,
            durations,
            mel,
        })
    }

    pub fn conformer(&self) -> FastConformer {
        FastConformer {
            layers: self.layers,
            hidden: self.hidden,
            heads: self.heads,
            conv_kernel: self.conv_kernel,
            attention_bias: self.attention_bias,
            convolution_bias: self.convolution_bias,
            prefix: "encoder",
            max_position: self.max_position,
            conv_batch_norm: true,
            pad_left: 1,
            pad_right: 1,
            depthwise_left: self.conv_kernel / 2,
            linear_in: self.intermediate,
            chunk_size: 0,
            left_chunks: 0,
            conv_names: [
                "subsampling.layers.0",
                "subsampling.layers.2",
                "subsampling.layers.5",
            ],
            pointwise_names: ["subsampling.layers.3", "subsampling.layers.6"],
            linear_name: "subsampling.linear",
            attention_names: [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "relative_k_proj",
                "bias_u",
                "bias_v",
            ],
            conv_norm_name: "norm",
        }
    }

    pub fn validate_checkpoint(&self, checkpoint: &MappedCheckpoint) -> Result<usize> {
        let mut expected = BTreeMap::new();
        self.conformer().insert_tensors(&mut expected);
        let mut insert = |name: String, dtype: Dtype, shape: &[usize]| {
            expected.insert(name, (dtype, shape.to_vec()));
        };
        let h = self.hidden as usize;
        let d = self.decoder_hidden as usize;
        let gate = 4 * d;
        let vocab = self.vocab as usize;
        let joint = vocab + self.durations.len();
        insert("encoder_projector.weight".into(), Dtype::F32, &[d, h]);
        insert("encoder_projector.bias".into(), Dtype::F32, &[d]);
        insert("decoder.embedding.weight".into(), Dtype::F32, &[vocab, d]);
        insert(
            "decoder.decoder_projector.weight".into(),
            Dtype::F32,
            &[d, d],
        );
        insert("decoder.decoder_projector.bias".into(), Dtype::F32, &[d]);
        for layer in 0..self.decoder_layers {
            for kind in ["weight_ih", "weight_hh"] {
                insert(
                    format!("decoder.lstm.{kind}_l{layer}"),
                    Dtype::F32,
                    &[gate, d],
                );
            }
            for kind in ["bias_ih", "bias_hh"] {
                insert(format!("decoder.lstm.{kind}_l{layer}"), Dtype::F32, &[gate]);
            }
        }
        insert("joint.head.weight".into(), Dtype::F32, &[joint, d]);
        insert("joint.head.bias".into(), Dtype::F32, &[joint]);
        require_checkpoint(checkpoint, expected, "Parakeet")
    }
}

#[cfg(any(feature = "cuda", test))]
fn token_starts_word(tokenizer: &tokenizers::Tokenizer, token: u32) -> bool {
    use tokenizers::Model;
    tokenizer
        .get_model()
        .id_to_token(token)
        .is_some_and(|piece| piece.starts_with('▁'))
}

#[cfg(any(feature = "cuda", test))]
fn tdt_word_segments(
    token_cues: Vec<(bool, crate::media::TextSegment)>,
) -> (
    Vec<crate::media::TextSegment>,
    Vec<crate::media::TextSegment>,
) {
    let mut words: Vec<crate::media::TextSegment> = Vec::new();
    let mut pending_boundary = false;
    for (marked, cue) in token_cues {
        let text = cue.text.trim();
        let boundary = cue.text.starts_with(char::is_whitespace) || cue.text.starts_with('▁');
        if text.is_empty() {
            pending_boundary |= marked || boundary;
            continue;
        }
        let marked = marked || pending_boundary;
        let boundary = boundary || pending_boundary;
        pending_boundary = false;
        let punctuation = ["?", "'", "¡", "¿", "-", ":", ",", "%", "/", ".", "!"].contains(&text);
        if words.is_empty() || marked || !punctuation && boundary {
            words.push(crate::media::TextSegment {
                start: cue.start,
                end: cue.end,
                text: text.to_string(),
            });
        } else {
            let word = words.last_mut().expect("nonempty words");
            word.end = cue.end;
            word.text.push_str(text);
        }
    }
    let mut segments = Vec::new();
    let mut current: Option<crate::media::TextSegment> = None;
    for word in words.iter() {
        if let Some(segment) = current.as_mut() {
            segment.end = word.end;
            segment.text.push(' ');
            segment.text.push_str(&word.text);
        } else {
            current = Some(word.clone());
        }
        if current
            .as_ref()
            .expect("segment exists")
            .text
            .ends_with(['.', '?', '!'])
        {
            segments.push(current.take().expect("segment exists"));
        }
    }
    if let Some(current) = current {
        segments.push(current);
    }
    (words, segments)
}

#[cfg(any(feature = "cuda", test))]
fn tdt_cues_with(
    directory: &Path,
    tokens: &[u32],
    durations: &[u32],
    blank: u32,
    mut decode: impl FnMut(&Path, &[u32]) -> Result<String>,
    mut boundary: impl FnMut(u32) -> bool,
) -> Result<crate::media::Transcription> {
    ensure!(tokens.len() == durations.len(), "TDT token/duration extent");
    let full_text = decode(directory, tokens)?;
    let mut cues: Vec<(bool, crate::media::TextSegment)> = Vec::new();
    let mut frame = 0usize;
    for (&token, &duration) in tokens.iter().zip(durations) {
        if token == blank || token == 2 {
            frame += duration as usize;
            continue;
        }
        let chunk = decode(directory, &[token])?;
        if chunk.is_empty() {
            frame += duration as usize;
            continue;
        }
        let start = frame as f64 * 0.08;
        let end = (frame + duration as usize) as f64 * 0.08;
        let marked = boundary(token);
        if ["?", "'", "¡", "¿", "-", ":", ",", "%", "/", ".", "!"].contains(&chunk.as_str())
            && !marked
            && !cues.is_empty()
        {
            let previous_end = cues.last().expect("nonempty cues").1.end;
            cues.push((
                marked,
                crate::media::TextSegment {
                    start: previous_end,
                    end: previous_end,
                    text: chunk,
                },
            ));
        } else {
            cues.push((
                marked,
                crate::media::TextSegment {
                    start,
                    end,
                    text: chunk,
                },
            ));
        }
        frame += duration as usize;
    }
    let (words, segments) = tdt_word_segments(cues);
    Ok(crate::media::Transcription {
        text: full_text,
        segments,
        words,
    })
}

#[cfg(feature = "cuda")]
pub fn tdt_transcription(
    directory: &Path,
    trajectory: &TdtTrajectory,
    blank: u32,
) -> Result<crate::media::Transcription> {
    let tokenizer = crate::tokenizer::load(directory)?;
    tdt_cues_with(
        directory,
        &trajectory.tokens,
        &trajectory.durations,
        blank,
        |_, ids| crate::tokenizer::decode_with(&tokenizer, ids),
        |token| token_starts_word(&tokenizer, token),
    )
}

#[cfg(feature = "cuda")]
pub fn transcribe(
    directory: &Path,
    waveform: &[f32],
    options: crate::RunOptions,
) -> Result<crate::media::Transcription> {
    let spec = ParakeetSpec::read(directory)?;
    let device = crate::backend::cuda::Device::new(options.device)?;
    let mut model = ParakeetTdt::load(directory, &device)?;
    let mel = crate::audio::LogMel::new(spec.mel)?.extract(&[waveform], true, true, false)?;
    let valid = mel.mask.iter().filter(|flag| **flag).count();
    let trajectory = model.decode(&mel.features, valid)?;
    tdt_transcription(directory, &trajectory, spec.blank)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(time: usize, frequency: usize, channels: usize, salt: usize) -> Vec<f32> {
        let mut values = vec![0f32; time * frequency * channels];
        for t in 0..time {
            for f in 0..frequency {
                for c in 0..channels {
                    let n = t * 17 + f * 19 + c * 23 + salt;
                    values[(t * frequency + f) * channels + c] = (n % 29) as f32;
                }
            }
        }
        values
    }

    fn freq_pad_explicit(
        input: &[f32],
        time: usize,
        frequency: usize,
        channels: usize,
        left: usize,
        right: usize,
    ) -> Vec<f32> {
        let padded = frequency + left + right;
        let mut out = vec![0f32; time * padded * channels];
        let row = frequency * channels;
        let dest_row = padded * channels;
        for frame in 0..time {
            let src = frame * row;
            let dst = frame * dest_row + left * channels;
            out[dst..dst + row].copy_from_slice(&input[src..src + row]);
        }
        out
    }

    fn prepend(frames: &[f32], input: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames.len() + input.len());
        out.extend_from_slice(frames);
        out.extend_from_slice(input);
        out
    }

    struct HostConv<'a> {
        input: &'a [f32],
        time: usize,
        frequency: usize,
        in_channels: usize,
        out_channels: usize,
        groups: usize,
        weight: &'a [f32],
        bias: &'a [f32],
        pads: [u32; 4],
    }

    fn host_conv(spec: HostConv<'_>) -> Result<Vec<f32>> {
        let [time_left, time_right, freq_left, freq_right] = spec.pads;
        let out_time = conv_out(spec.time, time_left, time_right)?;
        let out_frequency = conv_out(spec.frequency, freq_left, freq_right)?;
        let group_width = spec.in_channels / spec.groups;
        let group_count = spec.out_channels / spec.groups;
        let mut output = vec![0f32; out_time * out_frequency * spec.out_channels];
        for ot in 0..out_time {
            for of in 0..out_frequency {
                for channel in 0..spec.out_channels {
                    let first = channel / group_count * group_width;
                    let mut sum = 0f32;
                    for ic in 0..group_width {
                        for ky in 0..3usize {
                            for kx in 0..3usize {
                                let it = ot as isize * 2 - time_left as isize + ky as isize;
                                let iff = of as isize * 2 - freq_left as isize + kx as isize;
                                if it >= 0
                                    && it < spec.time as isize
                                    && iff >= 0
                                    && iff < spec.frequency as isize
                                {
                                    let source = ((it as usize) * spec.frequency + iff as usize)
                                        * spec.in_channels
                                        + first
                                        + ic;
                                    let tap = ((channel * group_width + ic) * 3 + ky) * 3 + kx;
                                    sum += spec.input[source] * spec.weight[tap];
                                }
                            }
                        }
                    }
                    output[(ot * out_frequency + of) * spec.out_channels + channel] =
                        sum + spec.bias[channel];
                }
            }
        }
        Ok(output)
    }

    fn weights(out_channels: usize, group_width: usize) -> (Vec<f32>, Vec<f32>) {
        let mut weight = vec![0f32; out_channels * group_width * 9];
        for (index, value) in weight.iter_mut().enumerate() {
            *value = ((index * 7 + 3) % 19) as f32;
        }
        let bias = (0..out_channels).map(|channel| channel as f32).collect();
        (weight, bias)
    }

    fn explicit_matches(
        time: usize,
        frequency: usize,
        channels: usize,
        groups: usize,
        prepend_frames: usize,
        cache: Option<&[f32]>,
    ) -> Result<()> {
        let input = fill(time, frequency, channels, 1);
        let (weight, bias) = weights(channels, channels / groups);
        let left = 2usize;
        let right = 1usize;
        let padded = freq_pad_explicit(&input, time, frequency, channels, left, right);
        let old_prefix = if let Some(cache) = cache {
            freq_pad_explicit(cache, 1, frequency, channels, left, right)
        } else {
            vec![0f32; prepend_frames * (frequency + left + right) * channels]
        };
        let old_in = prepend(&old_prefix, &padded);
        let old_time = time + if cache.is_some() { 1 } else { prepend_frames };
        let old = host_conv(HostConv {
            input: &old_in,
            time: old_time,
            frequency: frequency + left + right,
            in_channels: channels,
            out_channels: channels,
            groups,
            weight: &weight,
            bias: &bias,
            pads: [0, 0, 0, 0],
        })?;
        let new_prefix = if let Some(cache) = cache {
            cache.to_vec()
        } else {
            vec![0f32; prepend_frames * frequency * channels]
        };
        let new_in = prepend(&new_prefix, &input);
        let pads = stream_conv_pads(left as u32, right as u32);
        assert_eq!(pads, [0, 0, 2, 1]);
        let new = host_conv(HostConv {
            input: &new_in,
            time: old_time,
            frequency,
            in_channels: channels,
            out_channels: channels,
            groups,
            weight: &weight,
            bias: &bias,
            pads,
        })?;
        assert_eq!(new, old);
        if cache.is_none() {
            let mut direct = pads;
            direct[0] = u32::try_from(prepend_frames)?;
            let direct = host_conv(HostConv {
                input: &input,
                time,
                frequency,
                in_channels: channels,
                out_channels: channels,
                groups,
                weight: &weight,
                bias: &bias,
                pads: direct,
            })?;
            assert_eq!(direct, old);
        }
        let swapped = host_conv(HostConv {
            input: &new_in,
            time: old_time,
            frequency,
            in_channels: channels,
            out_channels: channels,
            groups,
            weight: &weight,
            bias: &bias,
            pads: [0, 0, 1, 2],
        })?;
        assert_eq!(swapped.len(), old.len());
        assert_ne!(swapped, old);
        Ok(())
    }

    #[test]
    fn stream_subsample_conv_matches_explicit_frequency_pad() -> Result<()> {
        explicit_matches(25, 128, 1, 1, 2, None)?;
        let cache = fill(1, 128, 1, 9);
        explicit_matches(32, 128, 1, 1, 0, Some(&cache))?;
        let wide = fill(1, 65, 256, 11);
        explicit_matches(16, 65, 256, 256, 0, Some(&wide))?;
        Ok(())
    }

    #[test]
    #[ignore = "requires the published Parakeet tokenizer"]
    fn tdt_boundary_uses_only_base_model_pieces() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FF_PARAKEET_MODEL")?);
        let mut tokenizer = crate::tokenizer::load(&dir)?;
        let vocabulary = tokenizer.get_vocab(false);
        assert_eq!(vocabulary.len(), 8192);
        for (piece, id) in vocabulary {
            assert_eq!(token_starts_word(&tokenizer, id), piece.starts_with('▁'));
        }
        let added = "▁boundary-control-only";
        tokenizer.add_tokens(&[tokenizers::AddedToken::from(added, false)]);
        assert!(!token_starts_word(
            &tokenizer,
            tokenizer.token_to_id(added).unwrap()
        ));
        assert!(!token_starts_word(&tokenizer, u32::MAX));
        Ok(())
    }

    #[test]
    fn tdt_cues_use_durations_and_previous_token_punctuation() -> Result<()> {
        let tokens = [8192, 10, 11, 12, 2, 13, 14, 15, 16, 17, 18];
        let durations = [0, 2, 1, 1, 0, 1, 1, 1, 2, 1, 1];
        let decode_calls = std::cell::Cell::new(0usize);
        let decode = |_: &Path, ids: &[u32]| -> Result<String> {
            decode_calls.set(decode_calls.get() + 1);
            Ok(match ids {
                [8192, 10, 11, 12, 2, 13, 14, 15, 16, 17, 18] => {
                    "hello world. Next sentence!'cause".into()
                }
                [10] => "hello".into(),
                [11] => " wo".into(),
                [12] => "rld".into(),
                [13] => ".".into(),
                [14] => " Next".into(),
                [15] => " sentence".into(),
                [16] => "!".into(),
                [17] => "'".into(),
                [18] => "cause".into(),
                _ => String::new(),
            })
        };
        let result = tdt_cues_with(
            Path::new("model"),
            &tokens,
            &durations,
            8192,
            decode,
            |token| token == 17,
        )?;
        assert_eq!(result.text, "hello world. Next sentence!'cause");
        assert_eq!(decode_calls.get(), 10);
        assert_eq!(result.words.len(), 5, "{:?}", result.words);
        assert_eq!(result.words[0].text, "hello");
        assert_eq!((result.words[0].start, result.words[0].end), (0.0, 0.16));
        assert_eq!(result.words[1].text, "world.");
        assert_eq!((result.words[1].start, result.words[1].end), (0.16, 0.32));
        assert_eq!(result.words[2].text, "Next");
        assert_eq!((result.words[2].start, result.words[2].end), (0.4, 0.48));
        assert_eq!(result.words[3].text, "sentence!");
        assert_eq!((result.words[3].start, result.words[3].end), (0.48, 0.56));
        assert_eq!(result.words[4].text, "'cause");
        assert_eq!((result.words[4].start, result.words[4].end), (0.72, 0.88));
        assert!(
            result
                .words
                .iter()
                .all(|word| word.text == word.text.trim())
        );
        assert_eq!(result.segments.len(), 3);
        assert_eq!(result.segments[0].text, "hello world.");
        assert_eq!(
            (result.segments[0].start, result.segments[0].end),
            (0.0, 0.32)
        );
        assert_eq!(result.segments[1].text, "Next sentence!");
        assert_eq!(
            (result.segments[1].start, result.segments[1].end),
            (0.4, 0.56)
        );
        assert_eq!(result.segments[2].text, "'cause");
        assert_eq!(
            (result.segments[2].start, result.segments[2].end),
            (0.72, 0.88)
        );
        let (_, undelimited) = tdt_word_segments(vec![
            (
                false,
                crate::media::TextSegment {
                    start: 0.0,
                    end: 0.08,
                    text: "hello".into(),
                },
            ),
            (
                false,
                crate::media::TextSegment {
                    start: 0.08,
                    end: 0.16,
                    text: " world".into(),
                },
            ),
        ]);
        assert_eq!(undelimited.len(), 1);
        assert_eq!(undelimited[0].text, "hello world");
        assert_eq!((undelimited[0].start, undelimited[0].end), (0.0, 0.16));
        let boundary_calls = std::cell::Cell::new(0usize);
        let boundary_decode = |_: &Path, ids: &[u32]| -> Result<String> {
            boundary_calls.set(boundary_calls.get() + 1);
            Ok(match ids {
                [8192, 20, 21, 22] => "hello world".into(),
                [20] => "hello".into(),
                [21] => " ".into(),
                [22] => "world".into(),
                _ => String::new(),
            })
        };
        let boundary_only = tdt_cues_with(
            Path::new("model"),
            &[8192, 20, 21, 22],
            &[0, 1, 1, 1],
            8192,
            boundary_decode,
            |token| token == 21,
        )?;
        assert_eq!(boundary_calls.get(), 4);
        assert_eq!(boundary_only.text, "hello world");
        assert_eq!(boundary_only.words.len(), 2);
        assert_eq!(boundary_only.words[0].text, "hello");
        assert_eq!(boundary_only.words[1].text, "world");
        assert_eq!(
            (boundary_only.words[1].start, boundary_only.words[1].end),
            (0.16, 0.24)
        );
        assert_eq!(boundary_only.segments.len(), 1);
        assert_eq!(boundary_only.segments[0].text, "hello world");
        Ok(())
    }
    #[test]
    #[ignore = "requires four published speech checkpoints"]
    fn published_speech_manifests_match_four_headers() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("FF_SPEECH_MODELS")?);
        for (name, count) in [
            ("parakeet-tdt-0.6b-v3", 723),
            ("nemotron-3.5-asr-streaming-0.6b", 655),
            ("canary-1b-v2", 1507),
            ("Nemotron-3-Diarization", 417),
        ] {
            let dir = root.join(name);
            match name {
                "parakeet-tdt-0.6b-v3" => {
                    ParakeetSpec::read(&dir)?;
                }
                "nemotron-3.5-asr-streaming-0.6b" => {
                    crate::nemotron::NemotronSpec::read(&dir)?;
                }
                "canary-1b-v2" => {
                    crate::canary::CanarySpec::read(&dir)?;
                }
                _ => {
                    crate::diarization::DiarizationSpec::read(&dir)?;
                }
            }
            assert_eq!(
                MappedCheckpoint::open(&dir)?
                    .views()?
                    .values()
                    .map(|shard| shard.len())
                    .sum::<usize>(),
                count
            );
        }
        Ok(())
    }
}
