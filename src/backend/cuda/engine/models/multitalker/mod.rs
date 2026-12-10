//! Multitalker parakeet streaming 0.6b engine: encoder, layer-0 speaker kernels
//! and the RNNT prediction/joint weights, loaded in place from the `.nemo` archive.

use crate::format::checkpoint::MappedCheckpoint;
use crate::media::audio::LogMel;
use crate::models::multitalker::MultitalkerSpec;
use anyhow::{Context, Result, ensure};
use std::{path::Path, sync::Arc};

use super::super::super::Device;
use super::super::super::engine::models::parakeet::Linear;
use super::super::super::engine::models::parakeet::MultitalkerStep;
use super::super::super::engine::models::parakeet::ParakeetEncoder;
use super::super::super::engine::models::parakeet::linear;
use super::super::super::engine::models::parakeet::tensor;
use super::super::super::engine::models::rnnt::RnntConfig;
use super::super::super::engine::models::rnnt::RnntDecodeStream;
use super::super::super::engine::models::rnnt::RnntDecoder;
use super::super::super::engine::models::rnnt::RnntHypothesis;
use super::super::super::engine::models::rnnt::RnntLayer;
use crate::backend::gpu::{CudaSlice, CudaStream};
use std::borrow::Cow;

fn mel_window<'a>(features: &'a [f32], width: usize, mask: Option<&[f32]>) -> Cow<'a, [f32]> {
    let Some(mask) = mask else {
        return Cow::Borrowed(features);
    };
    let frames = features.len() / width;
    let left_pad = frames.saturating_sub(mask.len() * 8);
    let mut window = Vec::with_capacity(features.len());
    for (frame, row) in features.chunks_exact(width).enumerate() {
        let active = frame
            .checked_sub(left_pad)
            .is_some_and(|offset| mask[offset / 8] > 0.5);
        let scale = u8::from(active) as f32;
        window.extend(
            row.iter()
                .map(|&v| if v == 0.0 { -16.6355 } else { v * scale }),
        );
    }
    Cow::Owned(window)
}

/// Layer-0 speaker kernel: Linear(d, d) -> ReLU -> Linear(d, d), applied to the
/// mask-multiplied layer-0 input with a residual add, per speaker lane.
struct SpeakerFf {
    up: Linear,
    down: Linear,
}

impl SpeakerFf {
    fn load(
        checkpoint: &MappedCheckpoint,
        stream: &Arc<CudaStream>,
        prefix: &str,
        hidden: u32,
    ) -> Result<Self> {
        Ok(Self {
            up: linear(
                checkpoint,
                stream,
                &format!("{prefix}.0"),
                hidden,
                hidden,
                true,
            )?,
            down: linear(
                checkpoint,
                stream,
                &format!("{prefix}.3"),
                hidden,
                hidden,
                true,
            )?,
        })
    }
}

fn load_rnnt(
    checkpoint: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    spec: &MultitalkerSpec,
) -> Result<RnntDecoder> {
    let hidden = spec.pred_hidden as usize;
    let vocab_blank = spec.vocab_size as usize + 1;
    let gate = 4 * hidden;
    let embedding = tensor(
        checkpoint,
        stream,
        "decoder.prediction.embed.weight",
        &[vocab_blank, hidden],
    )?;
    let mut layers = Vec::with_capacity(spec.pred_rnn_layers as usize);
    for index in 0..spec.pred_rnn_layers as usize {
        let gate_linear = |suffix: &str| -> Result<Linear> {
            Ok(Linear {
                weight: tensor(
                    checkpoint,
                    stream,
                    &format!("decoder.prediction.dec_rnn.lstm.{suffix}_l{index}"),
                    &[gate, hidden],
                )?,
                bias: None,
                output: gate as u32,
                input: spec.pred_hidden,
            })
        };
        layers.push(RnntLayer {
            input: gate_linear("weight_ih")?,
            recurrent: gate_linear("weight_hh")?,
            bias_ih: tensor(
                checkpoint,
                stream,
                &format!("decoder.prediction.dec_rnn.lstm.bias_ih_l{index}"),
                &[gate],
            )?,
            bias_hh: tensor(
                checkpoint,
                stream,
                &format!("decoder.prediction.dec_rnn.lstm.bias_hh_l{index}"),
                &[gate],
            )?,
        });
    }
    let pred_projection = linear(
        checkpoint,
        stream,
        "joint.pred",
        spec.pred_hidden,
        spec.pred_hidden,
        true,
    )?;
    let enc_projection = linear(
        checkpoint,
        stream,
        "joint.enc",
        spec.joint_hidden,
        spec.d_model,
        true,
    )?;
    let joint_head = linear(
        checkpoint,
        stream,
        "joint.joint_net.2",
        vocab_blank as u32,
        spec.joint_hidden,
        true,
    )?;
    Ok(RnntDecoder {
        config: RnntConfig {
            prediction_hidden: hidden,
            layers: spec.pred_rnn_layers as usize,
            vocab: vocab_blank,
            blank: spec.vocab_size as usize,
            max_symbols: spec.max_symbols as usize,
            lanes: 4,
            stride: 4,
        },
        embedding,
        layers,
        pred_projection,
        enc_projection,
        joint_head,
    })
}

pub struct Multitalker {
    pub encoder: ParakeetEncoder,
    pub frontend: LogMel,
    pub spec: MultitalkerSpec,
    speaker: SpeakerFf,
    background: SpeakerFf,
    rnnt: RnntDecoder,
}

impl Multitalker {
    pub fn load(nemo: &Path, device: &Device) -> Result<Self> {
        Self::load_in(nemo, device, None)
    }

    pub(crate) fn load_in(nemo: &Path, device: &Device, runtime: Option<&Path>) -> Result<Self> {
        let spec = MultitalkerSpec::read(nemo)?;
        spec.validate()?;
        let encoder = ParakeetEncoder::load_multitalker_in(nemo, device, runtime)?;
        let checkpoint = MappedCheckpoint::open_nemo(nemo)?;
        let window = checkpoint.f32_tensor("preprocessor.featurizer.window", &[400])?;
        let fb = checkpoint.f32_tensor("preprocessor.featurizer.fb", &[1, 128, 257])?;
        let frontend = LogMel::with_filterbank(spec.mel(), window, fb)?;
        let stream = Arc::clone(&encoder.stream);
        let hidden = spec.d_model;
        ensure!(
            spec.spk_kernel_layers == [0],
            "multitalker loader requires the published layer-0 speaker kernels"
        );
        let speaker = SpeakerFf::load(&checkpoint, &stream, "spk_kernels.0", hidden)?;
        let background = SpeakerFf::load(&checkpoint, &stream, "bg_spk_kernels.0", hidden)?;
        let rnnt = load_rnnt(&checkpoint, &stream, &spec)?;

        stream.synchronize()?;
        Ok(Self {
            encoder,
            frontend,
            spec,
            speaker,
            background,
            rnnt,
        })
    }

    /// Mel features `[frames, 128]` matching the published preprocessor.
    pub fn features(&self, waveform: &[f32]) -> Result<Vec<f32>> {
        let batch = self.frontend.extract(&[waveform], false, true, false)?;
        let mel_bins = self.spec.features as usize;
        Ok(batch.features[..batch.frames * mel_bins].to_vec())
    }

    /// Blank index: the vocabulary of 1024 fills logits 0..=1023, blank is 1024.
    pub fn blank(&self) -> u32 {
        self.spec.vocab_size
    }

    /// Allocates the per-session decode state at the fixed 4-slot lane stride.
    pub fn decode_stream(&self) -> Result<RnntDecodeStream> {
        self.rnnt.decode_stream(&self.encoder)
    }

    /// Projects the step's encoder rows `[lanes, rows, d_model]` into
    /// `[4, rows, joint_hidden]` at the shape-constant 4-lane GEMM.
    fn project_step_rows(&self, step: &MultitalkerStep, out_rows: usize) -> Result<CudaSlice<f32>> {
        let width = self.spec.d_model as usize;
        let padded_rows = out_rows.checked_mul(4).context("four-lane row overflow")?;
        let rows = u32::try_from(padded_rows)?;
        let elements = padded_rows
            .checked_mul(width)
            .context("four-lane extent overflow")?;
        let mut input = vec![0.0f32; elements];
        input[..step.rows.len()].copy_from_slice(&step.rows);
        let device_in = self.encoder.stream.clone_htod(&input)?;
        self.encoder
            .linear(&device_in, rows, &self.rnnt.enc_projection)
    }

    fn project_device_rows(
        &self,
        rows: &CudaSlice<f32>,
        out_rows: usize,
    ) -> Result<CudaSlice<f32>> {
        #[cfg(all(test, feature = "cuda"))]
        let _range =
            super::super::super::engine::profile::Range::new(true, c"multitalker.rows.projection");
        let padded_rows = out_rows.checked_mul(4).context("four-lane row overflow")?;
        let count = u32::try_from(padded_rows)?;
        let elements = padded_rows
            .checked_mul(self.spec.d_model as usize)
            .context("four-lane extent overflow")?;
        if rows.len() == elements {
            return self.encoder.linear(rows, count, &self.rnnt.enc_projection);
        }
        ensure!(rows.len() < elements, "multitalker device lane extent");
        let mut padded = self.encoder.stream.alloc_zeros(elements)?;
        self.encoder
            .stream
            .memcpy_dtod(rows, &mut padded.slice_mut(..rows.len()))?;
        self.encoder
            .linear(&padded, count, &self.rnnt.enc_projection)
    }

    pub(crate) fn transcribe_step(
        &self,
        session: &mut MultitalkerSession,
        stream: &mut super::super::super::engine::models::parakeet::MultitalkerStream,
        dstream: &mut RnntDecodeStream,
    ) -> Result<Option<Vec<usize>>> {
        let Some(rows) = self.stream_step_rows(session, stream, None)? else {
            return Ok(None);
        };
        let active = self
            .decode_encoded_step(session, dstream, rows.len(), |count| {
                self.project_device_rows(&rows, count)
            })
            .inspect_err(|_| {
                session.failed = true;
                stream.failed = true;
            })?;
        Ok(Some(active))
    }

    /// Greedy RNNT decode of the step `stream_step` just returned: per row,
    /// joint evaluations until blank with at most `max_symbols` emissions
    /// (forced advance, no trailing blank evaluation), the prediction state
    /// advancing only on emission. Updates the session's per-speaker
    /// hypotheses (tokens, margins, global-row timestamps).
    pub fn decode_step(
        &self,
        session: &mut MultitalkerSession,
        dstream: &mut RnntDecodeStream,
        step: &MultitalkerStep,
    ) -> Result<Vec<usize>> {
        self.decode_encoded_step(session, dstream, step.rows.len(), |out_rows| {
            self.project_step_rows(step, out_rows)
        })
    }

    fn decode_encoded_step(
        &self,
        session: &mut MultitalkerSession,
        dstream: &mut RnntDecodeStream,
        elements: usize,
        project: impl FnOnce(usize) -> Result<CudaSlice<f32>>,
    ) -> Result<Vec<usize>> {
        ensure!(
            !session.failed,
            "multitalker session failed during an earlier step"
        );
        let stride = (self.spec.d_model as usize)
            .checked_mul(session.lanes as usize)
            .context("multitalker row stride overflow")?;
        ensure!(
            stride > 0 && elements > 0 && elements.is_multiple_of(stride),
            "multitalker encoder rows do not fit the lane geometry"
        );
        let out_rows = elements / stride;
        ensure!(
            session.hypotheses.len() == session.lanes as usize,
            "multitalker hypothesis lane count"
        );
        ensure!(session.step > 0, "decode_step before stream_step");
        let active = if session.gating {
            session.active_lanes(session.step - 1)
        } else {
            (0..session.lanes as usize).collect()
        };
        if active.is_empty() {
            return Ok(active);
        }
        let projected = project(out_rows)?;
        let mut row_bases = [0usize; 4];
        row_bases[..session.decoded_rows.len()].copy_from_slice(&session.decoded_rows);
        session.failed = true;
        self.rnnt.decode_rows(
            &self.encoder,
            dstream,
            &projected,
            &mut session.hypotheses,
            &active,
            &row_bases,
        )?;
        session.failed = false;
        for &lane in &active {
            session.decoded_rows[lane] += out_rows;
        }
        Ok(active)
    }

    /// Teacher-forced joint logits for the frozen logit cell: replays
    /// `rows`/`emits`/`tokens` (the emitted token per decision, ignored on
    /// blank) on a fresh lane slot from the SOS priming, returning the raw
    /// logits per decision.
    pub fn decode_teacher_forced(
        &self,
        dstream: &mut RnntDecodeStream,
        lane: usize,
        rows: &[&[f32]],
        emits: &[bool],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let width = self.spec.d_model as usize;
        let joint_hidden = self.spec.pred_hidden as usize;
        let vocab_blank = self.spec.vocab_size as usize + 1;
        ensure!(
            rows.len() == emits.len()
                && rows.len() == tokens.len()
                && rows.iter().all(|row| row.len() == width),
            "teacher-forced decision extents"
        );
        let mut initialized = false;
        self.rnnt
            .predict_lane(&self.encoder, dstream, lane, self.blank(), &mut initialized)?;
        let mut projected = self.encoder.stream.alloc_zeros(4 * joint_hidden)?;
        let mut out = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            let mut input = vec![0.0f32; 4 * width];
            input[lane * width..(lane + 1) * width].copy_from_slice(row);
            let device_in = self.encoder.stream.clone_htod(&input)?;
            let projected_all = self
                .encoder
                .linear(&device_in, 4, &self.rnnt.enc_projection)?;
            self.encoder.stream.memcpy_dtod(
                &projected_all.slice(lane * joint_hidden..(lane + 1) * joint_hidden),
                &mut projected.slice_mut(lane * joint_hidden..(lane + 1) * joint_hidden),
            )?;
            let mut offsets = [0usize; 4];
            offsets[lane] = lane * joint_hidden;
            let logits = self
                .rnnt
                .joint_rows(&self.encoder, dstream, &projected, &offsets)?;
            out.push(
                self.encoder
                    .stream
                    .clone_dtoh(&logits.slice(lane * vocab_blank..(lane + 1) * vocab_blank))?,
            );
            if emits[index] {
                self.rnnt.predict_lane(
                    &self.encoder,
                    dstream,
                    lane,
                    tokens[index],
                    &mut initialized,
                )?;
            }
        }
        Ok(out)
    }

    /// Starts a streaming session over the whole clip: `features` is the mel
    /// output of [`Self::features`], `diar` the `[frames/…, lanes]` speaker
    /// masks at the 80 ms frame grid (14 new frames per step), `masked_asr`
    /// selects the card-default spectral masking (kernel mode passes the masks
    /// through the layer-0 kernels instead).
    /// `gating` selects the published wrapper semantics: the SpeakerTaggedASR
    /// loop encodes only the cache-gated active lanes, freezing an inactive
    /// lane's encoder caches at its own row count; without gating every lane
    /// encodes every step (the raw cache-aware step the M1 cells captured).
    pub fn stream(
        &self,
        features: Vec<f32>,
        diar: Vec<f32>,
        masked_asr: bool,
        lanes: u32,
        gating: bool,
    ) -> Result<MultitalkerSession> {
        let width = self.spec.features as usize;
        ensure!(
            !features.is_empty()
                && features.len().is_multiple_of(width)
                && features.iter().chain(&diar).all(|value| value.is_finite())
                && (1..=4).contains(&lanes)
                && diar.len().is_multiple_of(lanes as usize),
            "multitalker session inputs"
        );
        let total_frames = features.len() / width;
        let lane_count = lanes as usize;
        Ok(MultitalkerSession {
            features,
            total_frames,
            diar,
            masked_asr,
            lanes,
            gating,
            buffer_idx: 0,
            step: 0,
            failed: false,
            hypotheses: (0..lane_count).map(|_| RnntHypothesis::default()).collect(),
            decoded_rows: vec![0usize; lane_count],
        })
    }

    /// Runs one streaming step; `None` once the clip is consumed.
    pub fn stream_step(
        &self,
        session: &mut MultitalkerSession,
        stream: &mut super::super::super::engine::models::parakeet::MultitalkerStream,
    ) -> Result<Option<MultitalkerStep>> {
        let mut taps = MultitalkerStep::default();
        Ok(self
            .stream_step_rows(session, stream, Some(&mut taps))?
            .map(|_| taps))
    }

    fn stream_step_rows(
        &self,
        session: &mut MultitalkerSession,
        stream: &mut super::super::super::engine::models::parakeet::MultitalkerStream,
        mut taps: Option<&mut MultitalkerStep>,
    ) -> Result<Option<CudaSlice<f32>>> {
        #[cfg(all(test, feature = "cuda"))]
        let _range = super::super::super::engine::profile::Range::new(
            true,
            if taps.is_some() {
                c"multitalker.rows.diagnostic"
            } else {
                c"multitalker.rows.resident"
            },
        );
        ensure!(
            !session.failed && !stream.failed,
            "multitalker session failed during an earlier step"
        );
        ensure!(
            stream.lanes() == session.lanes && stream.steps() as usize == session.step,
            "multitalker encoder stream has different lanes or step"
        );
        let width = self.spec.features as usize;
        let lanes = session.lanes as usize;
        let (window_start, new_frames, cache_frames, keep_all) = if session.step == 0 {
            (0usize, session.total_frames.min(105), 0usize, false)
        } else if session.buffer_idx >= session.total_frames {
            return Ok(None);
        } else {
            let cache = 9usize.min(session.buffer_idx);
            let new = (session.total_frames - session.buffer_idx).min(112);
            (session.buffer_idx - cache, new, cache, new < 112)
        };
        let window_len = cache_frames + new_frames;
        let window_end = window_start + window_len;
        let mask_frames = 14usize;
        // The reference slices the bg mask to the pre-encode row count
        // (consecutive diar frames from the step start, no padding) while spk
        // keeps the step's 14 frames end-aligned by the encoder.
        let step_rows = self
            .encoder
            .multitalker_subsample_rows(window_len)
            .map_err(|error| anyhow::anyhow!("multitalker step rows: {error}"))?;
        let mut spk = vec![1.0f32; lanes * mask_frames];
        let mut bg = vec![0.0f32; lanes * step_rows];
        for lane in 0..lanes {
            for frame in 0..mask_frames {
                let index = lane + (session.step * 14 + frame) * lanes;
                if index < session.diar.len() {
                    spk[lane * mask_frames + frame] = session.diar[index];
                }
            }
            for frame in 0..step_rows {
                let others = (0..lanes).filter(|other| *other != lane).any(|other| {
                    let other_index = other + (session.step * 14 + frame) * lanes;
                    other_index < session.diar.len() && session.diar[other_index] > 0.5
                });
                bg[lane * step_rows + frame] = u8::from(others) as f32;
            }
        }
        let features = &session.features[window_start * width..window_end * width];
        let windows: Vec<_> = spk
            .chunks_exact(mask_frames)
            .map(|mask| mel_window(features, width, session.masked_asr.then_some(mask)))
            .collect();
        if session.masked_asr {
            // Degenerate layer-0 targets of the published masked path.
            spk.fill(1.0);
            bg.fill(0.0);
        }
        let active = if session.gating {
            session.active_lanes(session.step)
        } else {
            (0..session.lanes as usize).collect()
        };
        let masks =
            super::super::super::engine::models::parakeet::MultitalkerMasks { spk: &spk, bg: &bg };
        let kernels = super::super::super::engine::models::parakeet::MultitalkerKernels {
            speaker_up: &self.speaker.up,
            speaker_down: &self.speaker.down,
            background_up: &self.background.up,
            background_down: &self.background.down,
        };
        session.failed = true;
        stream.failed = true;
        let step = self.encoder.multitanker_encode_step(
            stream,
            &windows,
            &masks,
            &kernels,
            &active,
            crate::backend::cuda::engine::models::parakeet::MultitalkerStepMode {
                keep_all,
                shared_pre_encode: !session.masked_asr,
                taps: taps.as_deref_mut(),
            },
        )?;
        if let Some(taps) = taps {
            #[cfg(all(test, feature = "cuda"))]
            let _range =
                super::super::super::engine::profile::Range::new(true, c"multitalker.rows.final");
            taps.rows = self.encoder.stream.clone_dtoh(&step)?;
        }
        session.buffer_idx += if session.step == 0 { 105 } else { 112 };
        session.step += 1;
        stream.failed = false;
        session.failed = false;
        Ok(Some(step))
    }
}

/// Host-side streaming chunk state over one clip's features.
pub struct MultitalkerSession {
    features: Vec<f32>,
    total_frames: usize,
    diar: Vec<f32>,
    masked_asr: bool,
    lanes: u32,
    gating: bool,
    buffer_idx: usize,
    step: usize,
    failed: bool,
    /// Per-speaker greedy hypotheses; index is the speaker lane.
    pub hypotheses: Vec<RnntHypothesis>,
    decoded_rows: Vec<usize>,
}

impl MultitalkerSession {
    pub fn steps_taken(&self) -> usize {
        self.step
    }

    /// Active speakers for `step_index` (0-based): the cache gating rule — a
    /// lane is active when its diar mask exceeds 0.5 anywhere in the last 28
    /// frames of the cumulative stream through that step.
    fn active_lanes(&self, step_index: usize) -> Vec<usize> {
        let lanes = self.lanes as usize;
        let end = ((step_index + 1) * 14).min(self.diar.len() / lanes);
        let start = end.saturating_sub(28);
        (0..lanes)
            .filter(|lane| (start..end).any(|frame| self.diar[lane + frame * lanes] > 0.5))
            .collect()
    }
}

#[cfg(test)]
mod tests;
