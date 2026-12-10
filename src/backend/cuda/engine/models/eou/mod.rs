//! Parakeet realtime EOU 120m engine: offline encoder, prediction, joint and greedy RNNT decode.

use crate::format::checkpoint::MappedCheckpoint;
use crate::media::audio::LogMel;
use crate::models::eou::EouSpec;
use anyhow::{Context, Result, ensure};
use std::{path::Path, sync::Arc};

use super::super::super::Device;
use super::super::super::engine::models::parakeet::Linear;
use super::super::super::engine::models::parakeet::LstmLayer;
use super::super::super::engine::models::parakeet::ParakeetEncoder;
use super::super::super::engine::models::parakeet::tensor;
use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream, PushKernelArg};

const MAX_SYMBOLS: usize = 10;

pub struct Eou {
    encoder: ParakeetEncoder,
    frontend: LogMel,
    pub spec: EouSpec,
    embedding: CudaSlice<f32>,
    lstm: Vec<LstmLayer>,
    pred_projector: Linear,
    enc_projector: Linear,
    joint: Linear,
    input: CudaSlice<f32>,
    cache: CudaSlice<f32>,
    add_relu: CudaFunction,
    joint_activated: CudaSlice<f32>,
    joint_logits: CudaSlice<f32>,
    selection: CudaSlice<u32>,
    select_two: CudaFunction,
    projected: Option<CudaSlice<f32>>,
    initialized: bool,
}

impl Eou {
    pub fn load(nemo: &Path, device: &Device) -> Result<Self> {
        let spec = EouSpec::read(nemo)?;
        spec.validate()?;
        let encoder = ParakeetEncoder::load_eou(nemo, device)?;
        let frontend = LogMel::new(spec.mel())?;
        let checkpoint = MappedCheckpoint::open_nemo(nemo)?;
        let stream = Arc::clone(&encoder.stream);
        let hidden = spec.pred_hidden as usize;
        let classes = spec.vocab_size as usize + 1;
        let gate = 4 * hidden;
        let embedding = tensor(
            &checkpoint,
            &stream,
            "decoder.prediction.embed.weight",
            &[classes, hidden],
        )?;
        let mut lstm = Vec::with_capacity(spec.pred_rnn_layers as usize);
        for index in 0..spec.pred_rnn_layers {
            lstm.push(LstmLayer {
                input: Linear {
                    weight: tensor(
                        &checkpoint,
                        &stream,
                        &format!("decoder.prediction.dec_rnn.lstm.weight_ih_l{index}"),
                        &[gate, hidden],
                    )?,
                    bias: None,
                    output: 4 * spec.pred_hidden,
                    input: spec.pred_hidden,
                },
                recurrent: Linear {
                    weight: tensor(
                        &checkpoint,
                        &stream,
                        &format!("decoder.prediction.dec_rnn.lstm.weight_hh_l{index}"),
                        &[gate, hidden],
                    )?,
                    bias: None,
                    output: 4 * spec.pred_hidden,
                    input: spec.pred_hidden,
                },
                bias_ih: tensor(
                    &checkpoint,
                    &stream,
                    &format!("decoder.prediction.dec_rnn.lstm.bias_ih_l{index}"),
                    &[gate],
                )?,
                bias_hh: tensor(
                    &checkpoint,
                    &stream,
                    &format!("decoder.prediction.dec_rnn.lstm.bias_hh_l{index}"),
                    &[gate],
                )?,
                hidden: stream.alloc_zeros(hidden)?,
                cell: stream.alloc_zeros(hidden)?,
                input_gates: stream.alloc_zeros(gate)?,
                recurrent_gates: stream.alloc_zeros(gate)?,
            });
        }
        let pred_projector = super::super::super::engine::models::parakeet::linear(
            &checkpoint,
            &stream,
            "joint.pred",
            spec.pred_hidden,
            spec.pred_hidden,
            true,
        )?;
        let enc_projector = super::super::super::engine::models::parakeet::linear(
            &checkpoint,
            &stream,
            "joint.enc",
            spec.pred_hidden,
            spec.d_model,
            true,
        )?;
        let joint = super::super::super::engine::models::parakeet::linear(
            &checkpoint,
            &stream,
            "joint.joint_net.2",
            u32::try_from(classes)?,
            spec.joint_hidden,
            true,
        )?;
        let input = stream.alloc_zeros(hidden)?;
        let cache = stream.alloc_zeros(hidden)?;
        let add_relu = super::super::super::engine::cubin::module(&device.ctx, "speech_ops")?
            .load_function("speech_add_relu_f32")?;
        let joint_activated = stream.alloc_zeros(hidden)?;
        let joint_logits = stream.alloc_zeros(classes)?;
        let selection = stream.alloc_zeros(3)?;
        let select_two = super::super::super::engine::cubin::module(&device.ctx, "topk")?
            .load_function("finite_top_two_f32")?;
        stream.synchronize()?;
        Ok(Self {
            encoder,
            frontend,
            spec,
            embedding,
            lstm,
            pred_projector,
            enc_projector,
            joint,
            input,
            cache,
            add_relu,
            joint_activated,
            joint_logits,
            selection,
            select_two,
            projected: None,
            initialized: false,
        })
    }

    /// Mel features `[frames, 128]` matching the published preprocessor.
    pub fn features(&self, waveform: &[f32]) -> Result<Vec<f32>> {
        let batch = self.frontend.extract(&[waveform], false, true, false)?;
        let mel_bins = self.spec.features as usize;
        Ok(batch.features[..batch.frames * mel_bins].to_vec())
    }

    /// Offline encoder output `[rows, 512]` under the published [70, 1] attention window.
    pub fn encode(&self, features: &[f32], valid: usize) -> Result<Vec<f32>> {
        let (hidden, _mask, rows) = self.encoder.encode_right(features, valid, 0)?;
        Ok(hidden[..rows * self.spec.d_model as usize].to_vec())
    }

    /// Blank index: the vocabulary of 1026 fills logits 0..=1025, blank is 1026.
    pub fn blank(&self) -> u32 {
        self.spec.vocab_size
    }

    fn reset_prediction(&mut self) -> Result<()> {
        for layer in &mut self.lstm {
            self.encoder.stream.memset_zeros(&mut layer.hidden)?;
            self.encoder.stream.memset_zeros(&mut layer.cell)?;
        }
        self.encoder.stream.memset_zeros(&mut self.cache)?;
        self.encoder.stream.memset_zeros(&mut self.input)?;
        self.initialized = false;
        Ok(())
    }

    fn predict(&mut self, token: u32) -> Result<()> {
        ensure!(
            token <= self.blank(),
            "EOU prediction token outside vocabulary"
        );
        if self.initialized && token == self.blank() {
            return Ok(());
        }
        let width = self.spec.pred_hidden as usize;
        let start = token as usize * width;
        self.encoder
            .stream
            .memcpy_dtod(&self.embedding.slice(start..start + width), &mut self.input)?;
        for index in 0..self.lstm.len() {
            let (previous, current) = self.lstm.split_at_mut(index);
            let layer = &mut current[0];
            let input = if index == 0 {
                &self.input
            } else {
                &previous[index - 1].hidden
            };
            self.encoder
                .linear_into(input, 1, &layer.input, &mut layer.input_gates)?;
            self.encoder.linear_into(
                &layer.hidden,
                1,
                &layer.recurrent,
                &mut layer.recurrent_gates,
            )?;
            unsafe {
                self.encoder
                    .stream
                    .launch_builder(&self.encoder.ops.lstm)
                    .arg(&layer.input_gates)
                    .arg(&layer.recurrent_gates)
                    .arg(&layer.bias_ih)
                    .arg(&layer.bias_hh)
                    .arg(&layer.cell)
                    .arg(&layer.hidden)
                    .arg(&self.spec.pred_hidden)
                    .launch(super::super::super::ops::common::flat(width))?;
            }
        }
        let last = self
            .lstm
            .last()
            .context("EOU prediction LSTM stack empty")?;
        self.encoder
            .linear_into(&last.hidden, 1, &self.pred_projector, &mut self.cache)?;
        self.initialized = true;
        Ok(())
    }

    fn joint_decision(&mut self, frame: usize) -> Result<(u32, f32)> {
        let width = self.spec.pred_hidden as usize;
        let projected = self.projected.as_ref().context("EOU projector missing")?;
        ensure!(width == self.joint_activated.len(), "EOU joint width");
        let rows = projected.len() / width;
        ensure!(frame < rows, "EOU joint frame {frame} outside {rows}");
        let row = projected.slice(frame * width..(frame + 1) * width);
        unsafe {
            self.encoder
                .stream
                .launch_builder(&self.add_relu)
                .arg(&self.cache)
                .arg(&row)
                .arg(&mut self.joint_activated)
                .arg(&(width as u64))
                .launch(super::super::super::ops::common::flat(width))?;
        }
        self.encoder.linear_into(
            &self.joint_activated,
            1,
            &self.joint,
            &mut self.joint_logits,
        )?;
        select_joint(
            &self.encoder.stream,
            &self.select_two,
            &self.joint_logits,
            &mut self.selection,
        )
    }

    /// Greedy RNNT decode over the offline encoder output; emits non-blank token indices.
    pub fn decode(&mut self, features: &[f32], valid: usize) -> Result<Vec<u32>> {
        self.reset_prediction()?;
        self.projected = None;
        let encoded = self.encode(features, valid)?;
        let hidden = self.spec.d_model as usize;
        ensure!(
            !encoded.is_empty() && encoded.len().is_multiple_of(hidden),
            "EOU decode encoder extent"
        );
        let device_encoded = self.encoder.stream.clone_htod(&encoded)?;
        let projected = self.encoder.linear(
            &device_encoded,
            u32::try_from(encoded.len() / hidden)?,
            &self.enc_projector,
        )?;
        self.projected = Some(projected);
        let width = self.spec.pred_hidden as usize;
        let rows = self
            .projected
            .as_ref()
            .context("EOU projector missing")?
            .len()
            / width;
        let capacity = MAX_SYMBOLS
            .checked_mul(rows)
            .context("EOU decode capacity overflow")?;
        let mut tokens: Vec<u32> = Vec::with_capacity(capacity);
        let mut frame = 0usize;
        while frame < rows {
            self.predict(self.blank())?;
            let mut symbols = 0usize;
            loop {
                let (selected, _) = self.joint_decision(frame)?;
                ensure!(
                    tokens.len() < capacity,
                    "EOU decode capacity exceeded: tokens={} capacity={capacity}",
                    tokens.len()
                );
                if selected == self.blank() {
                    break;
                }
                tokens.push(selected);
                self.predict(selected)?;
                symbols += 1;
                if symbols >= MAX_SYMBOLS {
                    break;
                }
            }
            frame += 1;
        }
        Ok(tokens)
    }
}

fn select_joint(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    logits: &CudaSlice<f32>,
    output: &mut CudaSlice<u32>,
) -> Result<(u32, f32)> {
    let classes = i32::try_from(logits.len())?;
    ensure!(
        classes >= 2 && output.len() == 3,
        "EOU joint selection extent"
    );
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(logits)
            .arg(&mut *output)
            .arg(&classes)
            .launch(super::super::super::ops::common::grid(1, 256))?;
    }
    let mut words = [0u32; 3];
    stream.memcpy_dtoh(&*output, &mut words)?;
    let [id, first, second] = words;
    ensure!(
        id >> 31 == 0,
        "non-finite eou.joint logit at index {}",
        id & 0x7fff_ffff
    );
    let gap = f64::from(f32::from_bits(first)) - f64::from(f32::from_bits(second));
    Ok((id, gap as f32))
}

#[cfg(test)]
pub(crate) mod tests;

pub struct EouUtterance {
    pub tokens: Vec<u32>,
    pub end_step: usize,
}

impl Eou {
    /// Streaming greedy RNNT decode at the voice-agent cadence: one encoder row
    /// per step, hypothesis continuation, full session reset after <EOU>.
    /// Returns one token vector per utterance (each ends with EOU except
    /// possibly the last).
    pub fn stream_decode(&mut self, features: &[f32]) -> Result<(Vec<Vec<u32>>, f32)> {
        let (utterances, margin) = self.stream_decode_timed(features)?;
        Ok((
            utterances
                .into_iter()
                .map(|utterance| utterance.tokens)
                .collect(),
            margin,
        ))
    }

    pub fn stream_decode_timed(&mut self, features: &[f32]) -> Result<(Vec<EouUtterance>, f32)> {
        let mel_bins = self.spec.features as usize;
        ensure!(
            !features.is_empty() && features.len().is_multiple_of(mel_bins),
            "EOU streaming features extent"
        );
        let frames = features.len() / mel_bins;
        let steps = frames / 8 + 1;
        let mut session = self.encoder.eou_stream()?;
        self.reset_prediction()?;
        self.projected = None;
        let eou_token = self.spec.vocab_size - 2;
        let mut utterances: Vec<EouUtterance> = Vec::new();
        let mut min_margin = f32::INFINITY;
        let mut current: Vec<u32> = Vec::new();
        let mut scratch = vec![0f32; 25 * mel_bins];
        for step in 0..steps {
            let total_rows = (frames - 1) / 8 + 1;
            let valid = usize::from(step < total_rows) + usize::from(step + 1 < total_rows);
            if valid == 0 && session.cache_len == 0 {
                continue;
            }
            let window = stream_window(features, mel_bins, step, &mut scratch);
            let step_rows = self
                .encoder
                .eou_encode_step_device(&mut session, window, valid)?;
            let row = step_rows
                .try_slice(..self.spec.d_model as usize)
                .context("EOU streaming encoder row missing")?;
            let projected = self.encoder.linear(&row, 1, &self.enc_projector)?;
            self.projected = Some(projected);
            self.predict(self.blank())?;
            let mut symbols = 0usize;
            loop {
                let (selected, margin) = self.joint_decision(0)?;
                if selected == self.blank() {
                    break;
                }
                min_margin = min_margin.min(margin);
                current.push(selected);
                self.predict(selected)?;
                symbols += 1;
                if symbols >= MAX_SYMBOLS {
                    break;
                }
            }
            if step_closes_utterance(&current, eou_token) {
                utterances.push(EouUtterance {
                    tokens: std::mem::take(&mut current),
                    end_step: step,
                });
                self.encoder.eou_stream_reset(&mut session)?;
                self.reset_prediction()?;
                self.projected = None;
            }
        }
        if !current.is_empty() {
            utterances.push(EouUtterance {
                tokens: current,
                end_step: steps - 1,
            });
        }
        Ok((utterances, min_margin))
    }
}

fn stream_window<'a>(
    features: &'a [f32],
    bins: usize,
    step: usize,
    scratch: &'a mut [f32],
) -> &'a [f32] {
    // The first step consumes nine rows. The second has eight leading zero rows.
    let (source, window, left) = match step {
        0 => (features, &mut scratch[..9 * bins], 0),
        1 => (features, scratch, 8 * bins),
        _ => {
            let source = &features[(step - 2) * 8 * bins..];
            if let Some(full) = source.get(..scratch.len()) {
                return full;
            }
            (source, scratch, 0)
        }
    };
    let count = source.len().min(window.len() - left);
    window[..left].fill(0.0);
    window[left..left + count].copy_from_slice(&source[..count]);
    window[left + count..].fill(0.0);
    window
}

/// An utterance closes when the reference's step tokens contain the EOU
/// token at any position.
fn step_closes_utterance(current: &[u32], eou_token: u32) -> bool {
    current.contains(&eou_token)
}
