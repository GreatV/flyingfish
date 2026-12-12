//! Haru: the published `config.json` as the model's definition, the census of its checkpoint and the
//! host side of a frame's text decision.
mod manifest;

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};
use std::sync::Arc;
use std::{collections::BTreeMap, path::Path};

use crate::format::checkpoint::ExpectedTensor;
use crate::format::checkpoint::MappedCheckpoint;
use crate::model_spec::ModelSpec;
use crate::model_spec::equal;
use crate::model_spec::exact_keys;
use crate::model_spec::positive;
use crate::model_spec::u32_list;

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
mod tests;
