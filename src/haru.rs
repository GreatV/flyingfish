//! Haru: the published `config.json` as the model's definition, the census of its checkpoint and the
//! host side of a frame's text decision.
use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};
use std::sync::Arc;
use std::{collections::BTreeMap, path::Path};

use crate::{
    checkpoint::{ExpectedTensor, MappedCheckpoint},
    model_spec::{ModelSpec, equal, exact_keys, positive, u32_list},
};

/// The causal convolutional codec: `base_channels` channels, doubled at each of `ratios` strides.
#[derive(Debug)]
pub struct CodecConfig {
    pub base_channels: u32,
    pub ratios: Vec<u32>,
    pub encoder_depths: Vec<u32>,
    pub decoder_depths: Vec<u32>,
    /// The epsilon of the stacks' RMS norms.
    pub norm_eps: f32,
    /// The standard deviation of the latents the codec's sample draws around its means.
    pub latent_std: f64,
}

/// The head: `layers` blocks, each an FFN of width `ffn` modulated by a shift, a scale and a gate,
/// from the hidden state to one audio latent.
#[derive(Debug)]
pub struct HeadConfig {
    pub hidden: u32,
    pub layers: u32,
    pub ffn: u32,
    /// The scalar the publisher feeds its interval embedding.
    pub interval_embed: f32,
    /// The epsilon of the head's RMS norms.
    pub norm_eps: f32,
}

/// The sinusoidal features a scalar's embedding takes: half cosines, half sines.
pub const SCALAR_FEATURES: usize = 256;

/// The frequencies of the scalar features, `exp(-ln(10000) * i / 128)` in F32 for `i` below half
/// the feature count.
pub fn scalar_frequencies() -> Vec<f32> {
    (0..SCALAR_FEATURES / 2)
        .map(|i| (-9.2103405_f32 * i as f32 / (SCALAR_FEATURES / 2) as f32).exp())
        .collect()
}

/// Haru: a Qwen3.5 text backbone with a tied output embedding, two audio projectors of a
/// `latent_dim` latent, the head and the codec.
#[derive(Debug)]
pub struct HaruConfig {
    pub lm: ModelSpec,
    pub latent_dim: u32,
    pub codec: CodecConfig,
    pub head: HeadConfig,
    /// The token of a frame without text.
    pub pad_token_id: u32,
    /// The token of the frame a turn ends on.
    pub eop_token_id: u32,
    /// The model's audio rate, samples a second.
    pub sample_rate: u32,
}

impl CodecConfig {
    fn from_value(codec: &Value, latent_dim: u32, frame_samples: u64) -> Result<Self> {
        exact_keys(
            codec,
            &[
                "base_channels",
                "decoder_depths",
                "encoder_depths",
                "latent_dim",
                "latent_std",
                "norm_eps",
                "ratios",
            ],
            "Haru codec config",
        )?;
        equal(codec, "latent_dim", latent_dim.into())?;
        let positive_value = |key: &str| -> Result<f64> {
            let value = codec
                .get(key)
                .and_then(Value::as_f64)
                .with_context(|| format!("Haru codec {key}"))?;
            ensure!(
                value.is_finite() && value > 0.0,
                "Haru codec {key} is {value}"
            );
            Ok(value)
        };
        let latent_std = positive_value("latent_std")?;
        let norm_eps = positive_value("norm_eps")? as f32;
        let ratios = u32_list(codec, "ratios")?;
        let frame = ratios.iter().try_fold(1u64, |frame, ratio| {
            ensure!(*ratio > 0, "Haru codec ratio {ratio} is not positive");
            frame
                .checked_mul(u64::from(*ratio))
                .context("Haru codec frame size overflow")
        })?;
        ensure!(
            frame == frame_samples,
            "Haru codec ratios multiply to {frame}, not frame_samples {frame_samples}"
        );
        let encoder_depths = u32_list(codec, "encoder_depths")?;
        let decoder_depths = u32_list(codec, "decoder_depths")?;
        ensure!(
            encoder_depths.len() == ratios.len() + 1 && decoder_depths.len() == ratios.len() + 1,
            "Haru codec has {} encoder and {} decoder stages for {} strides",
            encoder_depths.len(),
            decoder_depths.len(),
            ratios.len()
        );
        Ok(Self {
            base_channels: positive(codec, "base_channels")?,
            ratios,
            encoder_depths,
            decoder_depths,
            norm_eps,
            latent_std,
        })
    }

    /// The samples of a frame: the product of the ratios.
    pub fn frame_samples(&self) -> u64 {
        self.ratios
            .iter()
            .fold(1u64, |frame, ratio| frame * u64::from(*ratio))
    }

    /// The encoder's modules in the order the stack runs them: the stem, then each later
    /// stage's stride and its blocks, then the head of `latent` channels. The encoder strides
    /// down by the ratios in reverse.
    pub fn encoder_modules(&self, latent: u32) -> Vec<CodecModule> {
        let channels = self.base_channels;
        let stages = self.encoder_depths.len();
        let mut rows = self.frame_samples();
        let mut modules = Vec::new();
        for (index, depth) in self.encoder_depths.iter().enumerate() {
            let width = channels << index;
            if index == 0 {
                modules.push(CodecModule::conv(
                    1,
                    width,
                    7,
                    1,
                    rows,
                    "codec.encoder.stem",
                ));
            } else {
                let stride = self.ratios[stages - 1 - index];
                rows /= u64::from(stride);
                modules.push(CodecModule::conv(
                    width >> 1,
                    width,
                    2 * stride,
                    stride,
                    rows,
                    &format!("codec.encoder.down.{}", index - 1),
                ));
            }
            modules.extend(CodecModule::blocks(
                width,
                rows,
                *depth,
                &format!("codec.encoder.stages.{index}"),
            ));
        }
        modules.push(CodecModule::conv(
            channels << (stages - 1),
            latent,
            7,
            1,
            rows,
            "codec.encoder.head",
        ));
        modules
    }

    /// The decoder's modules in the order the stack runs them: the stem of `latent` channels,
    /// then each later stage's stride and its blocks, then the head. The decoder strides up by
    /// the ratios as listed.
    pub fn decoder_modules(&self, latent: u32) -> Vec<CodecModule> {
        let channels = self.base_channels;
        let stages = self.decoder_depths.len();
        let mut rows = 1u64;
        let mut modules = Vec::new();
        for (index, depth) in self.decoder_depths.iter().enumerate() {
            let width = channels << (stages - 1 - index);
            if index == 0 {
                modules.push(CodecModule::conv(
                    latent,
                    width,
                    7,
                    1,
                    rows,
                    "codec.decoder.stem",
                ));
            } else {
                let stride = self.ratios[index - 1];
                rows *= u64::from(stride);
                modules.push(CodecModule::transpose(
                    width << 1,
                    width,
                    stride,
                    rows,
                    &format!("codec.decoder.up.{}", index - 1),
                ));
            }
            modules.extend(CodecModule::blocks(
                width,
                rows,
                *depth,
                &format!("codec.decoder.stages.{index}"),
            ));
        }
        modules.push(CodecModule::conv(
            channels,
            1,
            7,
            1,
            rows,
            "codec.decoder.head",
        ));
        modules
    }
}

/// What a codec module computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecModuleKind {
    /// A causal convolution over full channels: im2col and a biased GEMM.
    Conv,
    /// A transposed convolution of kernel `2 * stride`; its first `stride` output rows take the
    /// overlap state.
    Transpose,
    /// A depthwise causal convolution mixer and an FFN, each with a scaled residual.
    Block,
}

/// One module of a codec stack, in the order the stack runs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecModule {
    pub kind: CodecModuleKind,
    /// The channels into and out of the module; a block's are its width, twice.
    pub channels: (u32, u32),
    /// The taps of a convolution module's kernel.
    pub kernel: u32,
    /// The input rows an output row moves on.
    pub stride: u32,
    /// The rows of state the module carries between calls: the last rows of its input.
    pub context: u32,
    /// The rows a frame leaves after the module.
    pub rows: u64,
    /// The prefix of the module's tensors in the checkpoint.
    pub name: String,
}

impl CodecModule {
    fn conv(input: u32, output: u32, kernel: u32, stride: u32, rows: u64, name: &str) -> Self {
        Self {
            kind: CodecModuleKind::Conv,
            channels: (input, output),
            kernel,
            stride,
            context: kernel - stride,
            rows,
            name: name.to_owned(),
        }
    }

    fn transpose(input: u32, output: u32, stride: u32, rows: u64, name: &str) -> Self {
        Self {
            kind: CodecModuleKind::Transpose,
            channels: (input, output),
            kernel: 2 * stride,
            stride,
            context: stride,
            rows,
            name: name.to_owned(),
        }
    }

    /// The module's tensors in the checkpoint: their names and shapes.
    pub fn tensors(&self) -> Vec<(String, Vec<usize>)> {
        let (input, output) = (self.channels.0 as usize, self.channels.1 as usize);
        let kernel = self.kernel as usize;
        let tensors: Vec<(&str, Vec<usize>)> = match self.kind {
            CodecModuleKind::Conv => vec![
                ("weight", vec![output, input, kernel]),
                ("bias", vec![output]),
            ],
            CodecModuleKind::Transpose => vec![
                ("weight", vec![input, output, kernel]),
                ("bias", vec![output]),
            ],
            CodecModuleKind::Block => vec![
                ("norm.weight", vec![output]),
                ("conv.weight", vec![output, 1, kernel]),
                ("conv.bias", vec![output]),
                ("gamma", vec![output]),
                ("ffn_norm.weight", vec![output]),
                ("fc1.weight", vec![4 * output, output]),
                ("fc1.bias", vec![4 * output]),
                ("fc2.weight", vec![output, 4 * output]),
                ("fc2.bias", vec![output]),
                ("ffn_gamma", vec![output]),
            ],
        };
        tensors
            .into_iter()
            .map(|(suffix, shape)| (format!("{}.{}", self.name, suffix), shape))
            .collect()
    }

    fn blocks(width: u32, rows: u64, depth: u32, prefix: &str) -> impl Iterator<Item = Self> {
        (0..depth).map(move |block| Self {
            kind: CodecModuleKind::Block,
            channels: (width, width),
            kernel: 7,
            stride: 1,
            context: 6,
            rows,
            name: format!("{prefix}.{block}"),
        })
    }
}

/// The input row of tap `k` of output row `t` of a causal convolution of stride `stride`: the
/// im2col column `c * kernel + k` of output row `t` holds column `c` of that input row.
pub fn conv_source_row(t: u64, k: u32, stride: u32) -> u64 {
    t * u64::from(stride) + u64::from(k)
}

/// The first input row a causal convolution keeps as its state after `rows` output rows: its
/// input holds `context + rows * stride` rows and the state is its last `context` rows.
pub fn conv_state_start(rows: u64, stride: u32) -> u64 {
    rows * u64::from(stride)
}

/// The taps of output position `t` of the overlap transposed convolution of stride `stride`:
/// `(tap, source row)`. A source row below zero or at the input's rows is no tap; the positions
/// from `rows * stride` on give the new state.
pub fn transpose_taps(t: u64, stride: u32) -> [(u32, i64); 2] {
    let stride = u64::from(stride);
    let (row, first) = (t / stride, t % stride);
    [
        (first as u32, row as i64),
        ((first + stride) as u32, row as i64 - 1),
    ]
}

impl HeadConfig {
    fn from_value(head: &Value, hidden: u32, latent_dim: u32) -> Result<Self> {
        exact_keys(
            head,
            &[
                "ffn_ratio",
                "guidance_range",
                "guidance_scale",
                "hidden_size",
                "interval_embed",
                "latent_dim",
                "norm_eps",
                "num_layers",
                "num_steps",
            ],
            "Haru head config",
        )?;
        equal(head, "latent_dim", latent_dim.into())?;
        equal(head, "hidden_size", hidden.into())?;
        equal(head, "num_steps", 1.into())?;
        let ratio = head
            .get("ffn_ratio")
            .and_then(Value::as_f64)
            .context("Haru head ffn_ratio")?;
        let width = f64::from(hidden) * ratio;
        ensure!(
            width.fract() == 0.0 && (1.0..=f64::from(u32::MAX)).contains(&width),
            "Haru head ffn_ratio {ratio} gives the FFN width {width}"
        );
        let guidance = head
            .get("guidance_scale")
            .and_then(Value::as_f64)
            .context("Haru head guidance_scale")?;
        let range = head
            .get("guidance_range")
            .and_then(Value::as_array)
            .filter(|range| range.len() == 2)
            .context("Haru head guidance_range")?;
        let bound = |index: usize| -> Result<f64> {
            range[index]
                .as_f64()
                .with_context(|| format!("Haru head guidance_range bound {index}"))
        };
        ensure!(
            bound(0)? <= guidance && guidance <= bound(1)?,
            "Haru head guidance {guidance} lies outside its range"
        );
        let scalar = |key: &str| -> Result<f64> {
            let value = head
                .get(key)
                .and_then(Value::as_f64)
                .with_context(|| format!("Haru head {key}"))?;
            ensure!(
                value.is_finite() && value > 0.0,
                "Haru head {key} is {value}"
            );
            Ok(value)
        };
        Ok(Self {
            hidden,
            layers: positive(head, "num_layers")?,
            ffn: width as u32,
            interval_embed: scalar("interval_embed")? as f32,
            norm_eps: scalar("norm_eps")? as f32,
        })
    }
}

impl HaruConfig {
    pub fn read(directory: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(directory.join("config.json")).context("read Haru config.json")?;
        Self::from_value(&serde_json::from_slice(&bytes)?)
    }

    pub fn from_value(root: &Value) -> Result<Self> {
        equal(root, "model_type", "haru".into())?;
        equal(
            root,
            "architectures",
            json!(["HaruForConditionalGeneration"]),
        )?;
        equal(root, "dtype", "bfloat16".into())?;
        exact_keys(
            root,
            &[
                "architectures",
                "codec",
                "dtype",
                "eop_token_id",
                "frame_rate",
                "frame_samples",
                "head",
                "latent_dim",
                "lm",
                "model_type",
                "pad_token_id",
                "sample_rate",
            ],
            "Haru config",
        )?;
        let lm = ModelSpec::haru_lm(&root["lm"])?;
        let latent_dim = positive(root, "latent_dim")?;
        let frame_samples = u64::from(positive(root, "frame_samples")?);
        let codec = CodecConfig::from_value(&root["codec"], latent_dim, frame_samples)?;
        let head = HeadConfig::from_value(&root["head"], lm.hidden, latent_dim)?;
        let pad_token_id = positive(root, "pad_token_id")?;
        let eop_token_id = positive(root, "eop_token_id")?;
        ensure!(
            pad_token_id < lm.vocab && eop_token_id < lm.vocab,
            "Haru pad_token_id ({pad_token_id}) and eop_token_id ({eop_token_id}) must lie below vocab {}",
            lm.vocab
        );
        Ok(Self {
            lm,
            latent_dim,
            codec,
            head,
            pad_token_id,
            eop_token_id,
            sample_rate: positive(root, "sample_rate")?,
        })
    }

    /// Every tensor of the checkpoint by name, with its dtype, shape and scope.
    pub fn census(&self) -> Result<BTreeMap<String, ExpectedTensor>> {
        let mut expected = BTreeMap::new();
        MappedCheckpoint::haru_entries(self, &mut expected)?;
        Ok(expected)
    }

    /// The tokens that never enter the DRY history and are never penalized: PAD, EOP and the
    /// backbone's end-of-text tokens.
    pub fn silent_tokens(&self) -> Vec<u32> {
        [&self.pad_token_id, &self.eop_token_id]
            .into_iter()
            .chain(self.lm.eos.iter())
            .copied()
            .collect()
    }
}

/// The DRY repetition penalty of the publisher's sampling: a token that would extend an earlier repeat
/// of `match` tokens loses `min(max_penalty, multiplier * base ^ (match - allowed_length))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DryRule {
    pub multiplier: f64,
    pub base: f64,
    pub allowed_length: usize,
    pub lookback: usize,
    pub max_match_length: usize,
    pub max_penalty: f64,
}

impl DryRule {
    /// The publisher's session defaults.
    pub const PUBLISHED: Self = Self {
        multiplier: 0.8,
        base: 1.75,
        allowed_length: 1,
        lookback: 1024,
        max_match_length: 32,
        max_penalty: 32.0,
    };

    /// The tokens of the history a penalty reads: the lookback, the longest match and the last token.
    pub fn history_size(&self) -> usize {
        self.lookback + self.max_match_length + 1
    }
}

/// The penalties of the tokens that would extend an earlier repeat of the end of `history`, in the
/// order of their first match, each at its longest match: the publisher's `dry_penalties`. The
/// values are F32, the type the logits hold.
pub fn dry_penalties(history: &[u32], rule: &DryRule) -> Vec<(u32, f32)> {
    let n = history.len();
    if n < rule.allowed_length.max(1) {
        return Vec::new();
    }
    let last = history[n - 1];
    let first = (n as isize - 1 - rule.lookback as isize).max(0) as usize;
    let mut longest: Vec<(u32, usize)> = Vec::new();
    for j in (first..n - 1).rev() {
        if history[j] != last {
            continue;
        }
        let mut length = 1;
        while length < rule.max_match_length
            && j >= length
            && history[j - length] == history[n - 1 - length]
        {
            length += 1;
        }
        if length < rule.allowed_length {
            continue;
        }
        let candidate = history[j + 1];
        match longest.iter_mut().find(|entry| entry.0 == candidate) {
            Some((_, kept)) => *kept = (*kept).max(length),
            None => longest.push((candidate, length)),
        }
    }
    longest
        .into_iter()
        .map(|(token, length)| {
            (
                token,
                rule.max_penalty
                    .min(rule.multiplier * rule.base.powf((length - rule.allowed_length) as f64))
                    as f32,
            )
        })
        .collect()
}

/// The DRY history of one text stream, the publisher's `DryState`: the tokens that are not exempt,
/// the newest `history_size` of them, and the table `dry_penalties` gives over them.
#[derive(Debug)]
pub struct DryState {
    rule: DryRule,
    /// The tokens that never enter the history and are never penalized.
    exempt: Vec<u32>,
    history: Vec<u32>,
    penalties: Vec<(u32, f32)>,
}

impl DryState {
    pub fn new(rule: DryRule, exempt: impl IntoIterator<Item = u32>) -> Self {
        Self {
            rule,
            exempt: exempt.into_iter().collect(),
            history: Vec::new(),
            penalties: Vec::new(),
        }
    }

    /// Takes a frame's token; an exempt one changes nothing.
    pub fn update(&mut self, token: u32) {
        if self.exempt.contains(&token) {
            return;
        }
        self.history.push(token);
        let extra = self.history.len().saturating_sub(self.rule.history_size());
        self.history.drain(..extra);
        self.penalties = dry_penalties(&self.history, &self.rule)
            .into_iter()
            .filter(|(token, _)| !self.exempt.contains(token))
            .collect();
    }

    /// The penalties of the frame in flight: each token and the value subtracted from its logit.
    pub fn penalties(&self) -> &[(u32, f32)] {
        &self.penalties
    }

    #[cfg(test)]
    fn history(&self) -> &[u32] {
        &self.history
    }
}

/// The text of the model's token stream, the publisher's `StreamDetokenizer`: a run of PAD and EOP
/// renders as one space; a token whose text ends in an incomplete character waits for the tokens
/// that complete it.
#[derive(Debug)]
pub struct TextStream {
    tokenizer: Arc<tokenizers::Tokenizer>,
    /// PAD and EOP: the frames without text.
    silent: [u32; 2],
    pending: Vec<u32>,
    in_gap: bool,
}

impl TextStream {
    pub fn new(tokenizer: Arc<tokenizers::Tokenizer>, silent: [u32; 2]) -> Self {
        Self {
            tokenizer,
            silent,
            pending: Vec::new(),
            in_gap: false,
        }
    }

    /// The new text of a frame.
    pub fn push(&mut self, token: u32) -> Result<String> {
        if self.silent.contains(&token) {
            if self.in_gap {
                return Ok(String::new());
            }
            self.in_gap = true;
            return Ok(" ".to_owned());
        }
        self.in_gap = false;
        self.pending.push(token);
        let text = self
            .tokenizer
            .decode(&self.pending, false)
            .map_err(|error| anyhow!("tokenizer decode: {error}"))?;
        if text.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        self.pending.clear();
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{ExpectedTensor, LoadPolicy, MappedCheckpoint, TensorScope};
    use crate::linear_plan::LayerDequantPlan;
    use crate::model_spec::{Architecture, LinearFormat};
    use safetensors::Dtype;
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A checkpoint of `root` in a directory of its own: the config and every tensor of the
    /// census as zeros.
    fn write_checkpoint(
        root: &Value,
        census: &BTreeMap<String, ExpectedTensor>,
    ) -> Result<Scratch> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "flyingfish-haru-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("config.json"), serde_json::to_vec(root)?)?;
        let owned: Vec<(String, Vec<u8>)> = census
            .iter()
            .map(|(name, (dtype, shape, _))| {
                (
                    name.clone(),
                    vec![0u8; shape.iter().product::<usize>() * dtype.bitsize() / 8],
                )
            })
            .collect();
        let views = owned
            .iter()
            .zip(census.values())
            .map(|((name, data), (dtype, shape, _))| {
                Ok((
                    name.as_str(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), data)?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        safetensors::tensor::serialize_to_file(views, None, &dir.join("model.safetensors"))?;
        Ok(Scratch(dir))
    }

    /// A Haru config of two backbone layers, two codec strides and two head layers.
    fn small() -> Value {
        json!({
            "model_type": "haru",
            "architectures": ["HaruForConditionalGeneration"],
            "dtype": "bfloat16",
            "sample_rate": 8000,
            "frame_samples": 8,
            "frame_rate": 1000.0,
            "latent_dim": 4,
            "pad_token_id": 5,
            "eop_token_id": 6,
            "lm": {
                "model_type": "qwen3_5_text",
                "vocab_size": 100,
                "hidden_size": 64,
                "intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "hidden_act": "silu",
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
                "attention_bias": false,
                "attention_dropout": 0.0,
                "attn_output_gate": true,
                "full_attention_interval": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 2,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 2,
                "mamba_ssm_dtype": "float32",
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "tie_word_embeddings": true,
                "initializer_range": 0.02,
                "eos_token_id": 3
            },
            "codec": {
                "latent_dim": 4,
                "base_channels": 2,
                "ratios": [2, 4],
                "encoder_depths": [1, 1, 2],
                "decoder_depths": [2, 1, 1],
                "norm_eps": 1e-5,
                "latent_std": 0.5
            },
            "head": {
                "hidden_size": 64,
                "latent_dim": 4,
                "num_layers": 2,
                "ffn_ratio": 1.5,
                "norm_eps": 1e-5,
                "interval_embed": 7.0,
                "num_steps": 1,
                "guidance_scale": 1.5,
                "guidance_range": [1.0, 2.0]
            }
        })
    }

    fn tensor_bytes(census: &BTreeMap<String, ExpectedTensor>) -> usize {
        census.values().fold(0usize, |sum, (dtype, shape, _)| {
            sum + shape.iter().product::<usize>() * dtype.bitsize() / 8
        })
    }

    #[test]
    fn the_census_derives_every_tensor_from_the_config() -> Result<()> {
        let census = HaruConfig::from_value(&small())?.census()?;
        let shape_is =
            |name: &str, expected: &[usize]| assert_eq!(census[name].1, expected, "{name}");
        assert_eq!(census.len(), 157);
        assert!(census.values().all(|(dtype, _, _)| *dtype == Dtype::BF16));
        assert!(
            census
                .iter()
                .all(|(name, (_, _, scope))| (name.starts_with("lm.")
                    && *scope == TensorScope::Text)
                    || (!name.starts_with("lm.") && *scope == TensorScope::Audio))
        );
        assert!(census.keys().all(|name| !name.contains("lm_head")));
        shape_is("lm.embed_tokens.weight", &[100, 64]);
        shape_is("lm.layers.0.linear_attn.in_proj_qkv.weight", &[16, 64]);
        shape_is("lm.layers.1.self_attn.q_proj.weight", &[32, 64]);
        shape_is("user_audio_proj.fc1.weight", &[64, 4]);
        shape_is("model_audio_proj.fc2.weight", &[64, 64]);
        shape_is("latent_scale", &[]);
        shape_is("head.omega_embed.fc1.weight", &[64, 256]);
        shape_is("head.layers.0.ada.weight", &[192, 64]);
        shape_is("head.layers.1.ffn.down_proj.weight", &[64, 96]);
        shape_is("head.latent_proj.weight", &[64, 4]);
        shape_is("head.final.proj.weight", &[4, 64]);
        shape_is("codec.encoder.stem.weight", &[2, 1, 7]);
        shape_is("codec.encoder.stages.1.0.fc1.weight", &[16, 4]);
        shape_is("codec.encoder.stages.2.1.conv.weight", &[8, 1, 7]);
        shape_is("codec.encoder.down.0.weight", &[4, 2, 8]);
        shape_is("codec.encoder.down.1.weight", &[8, 4, 4]);
        shape_is("codec.encoder.head.weight", &[4, 8, 7]);
        shape_is("codec.decoder.stem.weight", &[8, 4, 7]);
        shape_is("codec.decoder.up.0.weight", &[8, 4, 4]);
        shape_is("codec.decoder.up.1.weight", &[4, 2, 8]);
        shape_is("codec.decoder.stages.0.1.conv.weight", &[8, 1, 7]);
        shape_is("codec.decoder.stages.2.0.fc2.weight", &[2, 8]);
        shape_is("codec.decoder.head.weight", &[1, 2, 7]);
        let untied = {
            let mut root = small();
            root["lm"]["tie_word_embeddings"] = false.into();
            root
        };
        assert!(HaruConfig::from_value(&untied).is_err());
        Ok(())
    }

    #[test]
    fn the_backbone_loads_under_lm_through_the_dense_qwen35_path() -> Result<()> {
        let root = small();
        let census = HaruConfig::from_value(&root)?.census()?;
        let scratch = write_checkpoint(&root, &census)?;
        let spec = ModelSpec::read(&scratch.0)?;
        ensure!(
            spec.architecture == Architecture::Qwen35Text
                && spec.linear_format == LinearFormat::Bf16
                && (spec.hidden, spec.vocab, spec.layers.len()) == (64, 100, 2),
            "the spec of a Haru directory is the backbone's"
        );
        let manifest = MappedCheckpoint::open(&scratch.0)?.manifest(&spec, LoadPolicy::TextOnly)?;
        let loaded = |name: &str| manifest.entries.get(name).is_some_and(|entry| entry.load);
        ensure!(
            loaded("lm.embed_tokens.weight")
                && loaded("lm.norm.weight")
                && loaded("lm.layers.1.self_attn.q_proj.weight")
                && !manifest.entries.contains_key("lm_head.weight"),
            "the backbone's tensors are the loaded ones"
        );
        ensure!(
            manifest
                .entries
                .iter()
                .filter(|(name, _)| !name.starts_with("lm."))
                .all(|(_, entry)| entry.scope == TensorScope::Audio && !entry.load)
                && manifest.entries.len() == census.len(),
            "the audio side is known and stays in the file"
        );
        let (layer, role) = {
            let entry = &manifest.entries["lm.layers.1.self_attn.q_proj.weight"];
            (entry.layer, entry.role.as_str())
        };
        ensure!(
            layer == Some(1) && role == "self_attn.q_proj.weight",
            "layer {layer:?} and role {role} of an attention projection"
        );
        for layer in 0..spec.layers.len() as u32 {
            let plan = LayerDequantPlan::from_manifest(&manifest, layer, LinearFormat::Bf16)?;
            ensure!(
                plan.prefix == format!("lm.layers.{layer}."),
                "layer {layer} takes the prefix {}",
                plan.prefix
            );
        }
        Ok(())
    }

    /// One module as a line: its kind, channels, kernel, stride, context and rows a frame.
    fn codec_line(module: &CodecModule) -> (CodecModuleKind, (u32, u32), u32, u32, u32, u64) {
        (
            module.kind,
            module.channels,
            module.kernel,
            module.stride,
            module.context,
            module.rows,
        )
    }

    #[test]
    fn the_codec_modules_follow_the_published_order_and_names() -> Result<()> {
        let config = HaruConfig::from_value(&small())?;
        for field in ["pad_token_id", "eop_token_id"] {
            let mut bad = small();
            bad[field] = json!(config.lm.vocab);
            assert!(
                HaruConfig::from_value(&bad).is_err(),
                "{field} at vocab must be rejected"
            );
        }
        let census = config.census()?;
        let encoder = config.codec.encoder_modules(config.latent_dim);
        let decoder = config.codec.decoder_modules(config.latent_dim);
        let names = |modules: &[CodecModule]| -> Vec<String> {
            modules
                .iter()
                .map(|module| {
                    module
                        .name
                        .strip_prefix("codec.")
                        .unwrap_or(&module.name)
                        .to_owned()
                })
                .collect()
        };
        assert_eq!(
            names(&encoder),
            [
                "encoder.stem",
                "encoder.stages.0.0",
                "encoder.down.0",
                "encoder.stages.1.0",
                "encoder.down.1",
                "encoder.stages.2.0",
                "encoder.stages.2.1",
                "encoder.head",
            ]
        );
        assert_eq!(
            names(&decoder),
            [
                "decoder.stem",
                "decoder.stages.0.0",
                "decoder.stages.0.1",
                "decoder.up.0",
                "decoder.stages.1.0",
                "decoder.up.1",
                "decoder.stages.2.0",
                "decoder.head",
            ]
        );
        use CodecModuleKind::{Block, Conv, Transpose};
        // The encoder strides down by the ratios in reverse, 4 then 2; the decoder strides up by
        // them as listed, 2 then 4.
        assert_eq!(
            encoder.iter().map(codec_line).collect::<Vec<_>>(),
            [
                (Conv, (1, 2), 7, 1, 6, 8),
                (Block, (2, 2), 7, 1, 6, 8),
                (Conv, (2, 4), 8, 4, 4, 2),
                (Block, (4, 4), 7, 1, 6, 2),
                (Conv, (4, 8), 4, 2, 2, 1),
                (Block, (8, 8), 7, 1, 6, 1),
                (Block, (8, 8), 7, 1, 6, 1),
                (Conv, (8, 4), 7, 1, 6, 1),
            ]
        );
        assert_eq!(
            decoder.iter().map(codec_line).collect::<Vec<_>>(),
            [
                (Conv, (4, 8), 7, 1, 6, 1),
                (Block, (8, 8), 7, 1, 6, 1),
                (Block, (8, 8), 7, 1, 6, 1),
                (Transpose, (8, 4), 4, 2, 2, 2),
                (Block, (4, 4), 7, 1, 6, 2),
                (Transpose, (4, 2), 8, 4, 4, 8),
                (Block, (2, 2), 7, 1, 6, 8),
                (Conv, (2, 1), 7, 1, 6, 8),
            ]
        );
        ensure!(
            encoder.last().is_some_and(|module| module.rows == 1)
                && decoder
                    .last()
                    .is_some_and(|module| module.rows == config.codec.frame_samples()),
            "a frame leaves one latent row in the encoder and one frame of rows in the decoder"
        );
        let mut covered = BTreeSet::new();
        for module in encoder.iter().chain(&decoder) {
            for (name, shape) in module.tensors() {
                assert_eq!(
                    census.get(&name).map(|(_, shape, _)| shape),
                    Some(&shape),
                    "{name}"
                );
                covered.insert(name);
            }
        }
        let published = census
            .keys()
            .filter(|name| name.starts_with("codec."))
            .cloned()
            .collect::<BTreeSet<_>>();
        assert_eq!(covered, published, "the codec's tensors of the census");
        Ok(())
    }

    #[test]
    fn the_codec_index_functions_match_a_scatter_form() {
        // A strided causal convolution: 3 channels, kernel 4, stride 2, 3 output rows over an
        // input of 2 + 6 rows.
        let (channels, kernel, stride, rows) = (3usize, 4usize, 2usize, 3usize);
        let input_rows = kernel - stride + rows * stride;
        let value = |row: usize, c: usize| (row * 7 + c * 3 + 1) as i64;
        for t in 0..rows {
            for c in 0..channels {
                let gather: i64 = (0..kernel)
                    .map(|k| {
                        value(
                            conv_source_row(t as u64, k as u32, stride as u32) as usize,
                            c,
                        )
                    })
                    .sum();
                let scatter: i64 = (0..input_rows)
                    .flat_map(|row| {
                        (0..kernel).filter_map(move |k| {
                            let start = row as i64 - k as i64;
                            (start >= 0
                                && start % stride as i64 == 0
                                && start == t as i64 * stride as i64)
                                .then(|| value(row, c))
                        })
                    })
                    .sum();
                assert_eq!(gather, scatter, "output row {t}, channel {c}");
            }
        }
        let start = conv_state_start(rows as u64, stride as u32);
        assert_eq!(
            (start, input_rows as u64 - start),
            ((rows * stride) as u64, (kernel - stride) as u64)
        );
        // The overlap transposed convolution: 2 input channels, 3 output channels, stride 3,
        // 2 input rows, kernel 6.
        let (in_dim, out_dim, stride, rows) = (2usize, 3usize, 3usize, 2usize);
        let kernel = 2 * stride;
        let weight = |c: usize, o: usize, k: usize| (c * 11 + o * 5 + k + 1) as i64;
        let input = |t: usize, c: usize| (t * 3 + c * 2 + 5) as i64;
        for t in 0..rows * stride + stride {
            for o in 0..out_dim {
                let gather: i64 = transpose_taps(t as u64, stride as u32)
                    .into_iter()
                    .filter(|&(_, row)| row >= 0 && (row as usize) < rows)
                    .map(|(k, row)| {
                        (0..in_dim)
                            .map(|c| input(row as usize, c) * weight(c, o, k as usize))
                            .sum::<i64>()
                    })
                    .sum();
                let scatter: i64 = (0..rows)
                    .flat_map(|row| {
                        (0..kernel)
                            .filter(move |&k| row * stride + k == t)
                            .map(move |k| {
                                (0..in_dim)
                                    .map(|c| input(row, c) * weight(c, o, k))
                                    .sum::<i64>()
                            })
                    })
                    .sum();
                assert_eq!(gather, scatter, "position {t}, output channel {o}");
            }
        }
        // The first `stride` positions read input row 0 alone; the state's positions read the
        // last input row through the taps `stride..2 * stride` alone.
        assert_eq!(transpose_taps(0, 3), [(0, 0), (3, -1)]);
        assert_eq!(transpose_taps(3, 3), [(0, 1), (3, 0)]);
        assert_eq!(transpose_taps(rows as u64 * 3 + 1, 3), [(1, 2), (4, 1)]);
    }

    /// A tokenizer whose tokens are the bytes of its text: the byte-level alphabet, one token a byte.
    fn byte_tokenizer() -> Result<tokenizers::Tokenizer> {
        let mut alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect::<Vec<_>>();
        alphabet.sort_unstable();
        let vocab: tokenizers::models::bpe::Vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, character)| Ok((character.to_string(), u32::try_from(id)?)))
            .collect::<Result<_>>()?;
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .map_err(|error| anyhow!("fixture model: {error}"))?;
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
        ));
        tokenizer.with_decoder(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::default(),
        ));
        Ok(tokenizer)
    }

    /// The published cases of the publisher's sampling tests: the penalty of a repeat, its growth
    /// and its cap, the state's exempt tokens and bounded history, the text stream's space and its
    /// held characters.
    #[test]
    fn the_dry_penalties_and_the_text_stream_follow_the_published_rules() -> Result<()> {
        let rule = DryRule::PUBLISHED;
        let first = (0.8 * 1.75_f64.powf(1.0)) as f32;
        assert_eq!(dry_penalties(&[1, 2, 3, 1, 2], &rule), vec![(3_u32, first)]);
        assert!(dry_penalties(&[1, 2, 3, 4], &rule).is_empty());
        assert!(dry_penalties(&[], &rule).is_empty());
        let capped = DryRule {
            max_penalty: 5.0,
            ..rule
        };
        assert_eq!(
            dry_penalties(&[7, 8, 9, 8], &capped),
            vec![(9_u32, 0.8)],
            "a match of the allowed length is a repeat"
        );
        let second = (0.8 * 1.75_f64.powf(2.0)) as f32;
        assert_eq!(
            dry_penalties(&[6, 7, 8, 9, 6, 7, 8], &capped),
            vec![(9_u32, second)]
        );
        let twice = (0..20).chain(0..20).collect::<Vec<_>>();
        assert_eq!(dry_penalties(&twice, &capped), vec![(0_u32, 5.0)]);

        let short = DryRule {
            lookback: 4,
            max_match_length: 2,
            ..rule
        };
        let mut state = DryState::new(short, [0]);
        for token in [1, 0, 2, 0, 3, 1, 2] {
            state.update(token);
        }
        assert_eq!(
            state.history(),
            &[1, 2, 3, 1, 2][..],
            "an exempt token stays out of the history"
        );
        assert_eq!(state.penalties(), [(3_u32, first)].as_slice());
        for token in 10..30 {
            state.update(token);
        }
        assert_eq!(state.history().len(), short.history_size());

        let tokenizer = Arc::new(byte_tokenizer()?);
        let ids = |text: &str| -> Result<Vec<u32>> {
            Ok(tokenizer
                .encode(text, false)
                .map_err(|error| anyhow!("fixture encode: {error}"))?
                .get_ids()
                .to_vec())
        };
        // Two ids outside the fixture's vocabulary stand for PAD and EOP: they are never decoded.
        let silent = [256, 257];
        let mut stream = TextStream::new(tokenizer.clone(), silent);
        let mut pieces = Vec::new();
        for token in ids("はい")? {
            pieces.push(stream.push(token)?);
        }
        assert_eq!(pieces, ["", "", "は", "", "", "い"]);
        let text = ids("abc")?;
        let tokens = [
            silent[0], silent[1], silent[0], text[0], text[1], silent[1], silent[1], text[2],
        ];
        let mut stream = TextStream::new(tokenizer, silent);
        let mut joined = String::new();
        for token in tokens {
            joined.push_str(&stream.push(token)?);
        }
        assert_eq!(joined, " ab c", "a text token ends the silent run");
        Ok(())
    }

    /// The frequencies against `10000^(-i / 128)` in F32: one at index 0, decreasing.
    #[test]
    fn the_scalar_frequencies_span_four_decades() {
        let frequencies = scalar_frequencies();
        assert_eq!(frequencies.len(), SCALAR_FEATURES / 2);
        assert_eq!(frequencies[0], 1.0);
        for (index, &frequency) in frequencies.iter().enumerate() {
            let expected = 10_000f32.powf(-(index as f32) / (SCALAR_FEATURES / 2) as f32);
            assert!(
                (frequency - expected).abs() <= expected * 1e-6,
                "frequency {index}: {frequency} against {expected}"
            );
        }
        assert!(frequencies.windows(2).all(|pair| pair[0] > pair[1]));
    }

    #[test]
    #[ignore = "requires the Haru-4B checkpoint; FF_HARU_MODEL names its directory"]
    fn the_census_equals_the_published_checkpoint() -> Result<()> {
        let directory = std::env::var_os("FF_HARU_MODEL").context("FF_HARU_MODEL missing")?;
        let directory = Path::new(&directory);
        let census = HaruConfig::read(directory)?.census()?;
        let checkpoint = MappedCheckpoint::open(directory)?;
        let stored = checkpoint.component_tensors()?;
        let missing: Vec<String> = census
            .keys()
            .filter(|name| !stored.contains_key(*name))
            .cloned()
            .collect();
        let unexpected: Vec<String> = stored
            .keys()
            .filter(|name| !census.contains_key(*name))
            .cloned()
            .collect();
        let differing: Vec<String> = census
            .iter()
            .filter_map(|(name, (dtype, shape, _))| {
                let found = stored.get(name)?;
                (found.dtype != dtype.to_string() || found.shape != *shape).then(|| {
                    format!(
                        "{name}: {dtype} {shape:?} against {} {:?}",
                        found.dtype, found.shape
                    )
                })
            })
            .collect();
        let first = |names: &[String]| -> Vec<String> { names.iter().take(4).cloned().collect() };
        ensure!(
            missing.is_empty() && unexpected.is_empty() && differing.is_empty(),
            "the Haru census differs from the checkpoint: missing {:?}, unexpected {:?}, dtype or shape {:?}",
            first(&missing),
            first(&unexpected),
            first(&differing)
        );
        let bytes = tensor_bytes(&census);
        let bf16 = census
            .values()
            .filter(|(dtype, _, _)| *dtype == Dtype::BF16)
            .count();
        eprintln!(
            "PASS haru_census tensors={} bf16={bf16} bytes={bytes}",
            census.len()
        );
        Ok(())
    }
}
