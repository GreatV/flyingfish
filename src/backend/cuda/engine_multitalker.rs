//! Multitalker parakeet streaming 0.6b engine: encoder, layer-0 speaker kernels
//! and the RNNT prediction/joint weights, loaded in place from the `.nemo` archive.

use crate::{audio::LogMel, checkpoint::MappedCheckpoint, multitalker::MultitalkerSpec};
use anyhow::{Context, Result, ensure};
use std::{path::Path, sync::Arc};

use super::Device;
use super::engine_parakeet::{Linear, MultitalkerStep, ParakeetEncoder, linear, tensor};
use super::engine_rnnt::{RnntConfig, RnntDecodeStream, RnntDecoder, RnntHypothesis, RnntLayer};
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
        let spec = MultitalkerSpec::read(nemo)?;
        spec.validate()?;
        let encoder = ParakeetEncoder::load_multitalker(nemo, device)?;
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
        #[cfg(test)]
        let _range = super::profile::Range::new(true, c"multitalker.rows.projection");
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
        stream: &mut super::engine_parakeet::MultitalkerStream,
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
        stream: &mut super::engine_parakeet::MultitalkerStream,
    ) -> Result<Option<MultitalkerStep>> {
        let mut taps = MultitalkerStep::default();
        Ok(self
            .stream_step_rows(session, stream, Some(&mut taps))?
            .map(|_| taps))
    }

    fn stream_step_rows(
        &self,
        session: &mut MultitalkerSession,
        stream: &mut super::engine_parakeet::MultitalkerStream,
        mut taps: Option<&mut MultitalkerStep>,
    ) -> Result<Option<CudaSlice<f32>>> {
        #[cfg(test)]
        let _range = super::profile::Range::new(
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
        let masks = super::engine_parakeet::MultitalkerMasks { spk: &spk, bg: &bg };
        let kernels = super::engine_parakeet::MultitalkerKernels {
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
            crate::backend::cuda::engine_parakeet::MultitalkerStepMode {
                keep_all,
                shared_pre_encode: !session.masked_asr,
                taps: taps.as_deref_mut(),
            },
        )?;
        if let Some(taps) = taps {
            #[cfg(test)]
            let _range = super::profile::Range::new(true, c"multitalker.rows.final");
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
mod gate_tests {
    use super::*;
    use crate::backend::cuda::engine_eou::tests::read_wave_public as read_wave;
    use anyhow::Context;
    use serde_json::Value;

    const HOP: f64 = 0.08;
    const CROP0: f64 = 740.0;

    #[test]
    #[ignore = "GPU and published Multitalker archive"]
    fn multitalker_failed_steps_preserve_cursor_and_reject_partial_rows() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO")?;
        let mut model = Multitalker::load(Path::new(&nemo), &Device::new(0)?)?;
        let mel = model.features(&synth_signal())?;
        let mut nonfinite = mel.clone();
        nonfinite[0] = f32::NAN;
        ensure!(
            model.stream(nonfinite, vec![], false, 2, false).is_err(),
            "non-finite mel accepted"
        );
        let masks: Vec<_> = (0..56).map(|i| f32::from(u8::from(i % 3 == 0))).collect();
        let start = || model.stream(mel.clone(), masks.clone(), false, 2, false);
        let mut session = start()?;
        let mut reference = start()?;
        let mut other = model.encoder.multitalker_stream(1)?;
        ensure!(model.stream_step(&mut session, &mut other).is_err());
        ensure!(session.buffer_idx == 0 && session.steps_taken() == 0 && other.cumulative() == 0);
        let mut caches = model.encoder.multitalker_stream(2)?;
        let mut baseline = model.encoder.multitalker_stream(2)?;
        let mut decoder = model.decode_stream()?;
        let mut ref_decoder = model.decode_stream()?;
        for _ in 0..2 {
            let mut step = model
                .stream_step(&mut session, &mut caches)?
                .context("stream step")?;
            let ref_step = model
                .stream_step(&mut reference, &mut baseline)?
                .context("reference step")?;
            ensure!(step.rows == ref_step.rows && caches.cumulative() == baseline.cumulative());
            let last = step.rows.pop().context("encoder output")?;
            ensure!(
                model
                    .decode_step(&mut session, &mut decoder, &step)
                    .is_err()
            );
            step.rows.extend([last, 0.0]);
            ensure!(
                model
                    .decode_step(&mut session, &mut decoder, &step)
                    .is_err()
            );
            step.rows.pop();
            model.decode_step(&mut session, &mut decoder, &step)?;
            model.decode_step(&mut reference, &mut ref_decoder, &ref_step)?;
            ensure!(session.decoded_rows == reference.decoded_rows);
            for (a, b) in session.hypotheses.iter().zip(&reference.hypotheses) {
                ensure!(
                    a.tokens == b.tokens
                        && a.timestamps == b.timestamps
                        && a.margins == b.margins
                        && a.emitted == b.emitted
                );
            }
        }
        let mut broken = start()?;
        let mut broken_cache = model.encoder.multitalker_stream(2)?;
        model.speaker.up.input += 1;
        let failure = model.stream_step(&mut broken, &mut broken_cache);
        ensure!(failure.err().is_some_and(|error| {
            error
                .to_string()
                .contains("lane GEMM buffer shape mismatch before padding")
        }));
        model.speaker.up.input -= 1;
        ensure!(
            broken.failed
                && broken_cache.failed
                && broken.steps_taken() == 0
                && broken.buffer_idx == 0
        );
        let mut fresh = model.stream(mel, masks, false, 2, false)?;
        ensure!(model.stream_step(&mut fresh, &mut broken_cache).is_err());
        let mut fresh_cache = model.encoder.multitalker_stream(2)?;
        ensure!(model.stream_step(&mut broken, &mut fresh_cache).is_err());
        println!(
            "PASS MULTITALKER_STREAM_BOUNDS cursor=exact malformed_rows=2 retry=exact partial_device_error=guarded"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU and published Multitalker archive"]
    fn multitalker_device_handoff_matches_each_lane_and_resumed_history() -> Result<()> {
        let model = Multitalker::load(
            Path::new(&std::env::var("FF_MULTITALKER_NEMO")?),
            &Device::new(0)?,
        )?;
        let mel: Vec<f32> = (0..710 * 128)
            .map(|i| ((i * 17 % 251) as f32 - 104.0) / 53.0)
            .collect();
        for lanes in [1u32, 2, 4] {
            let n = lanes as usize;
            let diar: Vec<_> = (0..100 * n)
                .map(|i| {
                    let (frame, lane) = (i / n, i % n);
                    f32::from(u8::from(
                        (frame < 2 && lane == 0)
                            || ((14..27).contains(&frame) && lane > 0)
                            || frame >= 70 + lane,
                    ))
                })
                .collect();
            for masked in [false, true] {
                let mut reference = model.stream(mel.clone(), diar.clone(), masked, lanes, true)?;
                let mut candidate = model.stream(mel.clone(), diar.clone(), masked, lanes, true)?;
                let mut ref_cache = model.encoder.multitalker_stream(lanes)?;
                let mut cache = model.encoder.multitalker_stream(lanes)?;
                let mut ref_decode = model.decode_stream()?;
                let mut decode = model.decode_stream()?;
                let (mut quiet, mut resumed, mut distinct) = (false, false, false);
                while let Some(step) = model.stream_step(&mut reference, &mut ref_cache)? {
                    let rows = model
                        .stream_step_rows(&mut candidate, &mut cache, None)?
                        .context("device step")?;
                    let values = model.encoder.stream.clone_dtoh(&rows)?;
                    ensure!(
                        values == step.rows
                            && !step.layer0_in.is_empty()
                            && step.layer0_in.len() == step.layer0_post.len()
                    );
                    let per_lane = values.len() / n;
                    if n > 1 && values[..per_lane] != values[per_lane..2 * per_lane] {
                        distinct = true;
                    }
                    let expected = model.decode_step(&mut reference, &mut ref_decode, &step)?;
                    let active = model.decode_encoded_step(
                        &mut candidate,
                        &mut decode,
                        rows.len(),
                        |count| model.project_device_rows(&rows, count),
                    )?;
                    ensure!(active == expected && reference.decoded_rows == candidate.decoded_rows);
                    resumed |= quiet && !active.is_empty();
                    quiet |= active.is_empty();
                    for (a, b) in reference.hypotheses.iter().zip(&candidate.hypotheses) {
                        ensure!(
                            a.tokens == b.tokens
                                && a.margins == b.margins
                                && a.emitted == b.emitted
                                && a.timestamps == b.timestamps
                        );
                    }
                }
                ensure!(
                    model
                        .transcribe_step(&mut candidate, &mut cache, &mut decode)?
                        .is_none()
                );
                ensure!(
                    quiet && resumed && (n == 1 || distinct),
                    "quiet/resume or lane-swap control lacks signal"
                );
            }
        }
        println!(
            "PASS MULTITALKER_DEVICE_HANDOFF lanes=1,2,4 modes=2 quiet_resume=exact all_rows_margins_timestamps=exact"
        );
        Ok(())
    }

    pub(super) fn synth_signal() -> Vec<f32> {
        let n = 16_000 * 3;
        (0..n)
            .map(|i| {
                let t = i as f64 / 16_000.0;
                let x = 0.3 * (2.0 * std::f64::consts::PI * 173.0 * t).sin()
                    + 0.2 * (2.0 * std::f64::consts::PI * 613.0 * t).sin()
                    + 0.1 * (2.0 * std::f64::consts::PI * 101.0 * t).sin();
                let h = ((i as i64).wrapping_mul(2_654_435_761)).rem_euclid(1_000_003) as f64
                    / 1_000_003.0
                    - 0.5;
                let value = (x + 0.05 * h) as f32;
                // The reference arms consume this signal through a PCM_16 wav
                // (libsndfile floor(x * 32768) clamped to [-32768, 32767], then
                // / 32768); the engine must consume the same samples.
                (value * 32768.0).floor().clamp(-32768.0, 32767.0) / 32768.0
            })
            .collect()
    }

    #[test]
    fn mel_windows_preserve_raw_bits_and_lane_masks() {
        let width = 128;
        for frames in [1, 23, 105, 112, 121] {
            let features: Vec<_> = (0..frames * width)
                .map(|n| match n % 127 {
                    0 => 0.0,
                    1 => -0.0,
                    _ => (n % 97) as f32 - 51.25,
                })
                .collect();
            let original: Vec<_> = features.iter().map(|v| v.to_bits()).collect();
            for lanes in [1, 4] {
                for lane in 0..lanes {
                    let mask: Vec<_> = (0..14)
                        .map(|i| match (i + lane) % 4 {
                            _ if lane == 3 => 0.0,
                            0 => 0.75,
                            1 => 0.5,
                            2 => 0.25,
                            _ => 1.0,
                        })
                        .collect();
                    let raw = mel_window(&features, width, None);
                    assert!(std::ptr::eq(raw.as_ref(), features.as_slice()));
                    let masked = mel_window(&features, width, Some(&mask));
                    let mut reference = features.clone();
                    for (n, v) in reference.iter_mut().enumerate() {
                        let frame = n / width;
                        let scale = if frames <= 112 {
                            u8::from(mask[frame / 8] > 0.5) as f32
                        } else if frame < frames - 112 {
                            0.0
                        } else {
                            u8::from(mask[(frame - (frames - 112)) / 8] > 0.5) as f32
                        };
                        *v = if *v == 0.0 { -16.6355 } else { *v * scale };
                    }
                    assert!(
                        masked
                            .iter()
                            .zip(&reference)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    assert_eq!(masked.len(), reference.len());
                    if lanes == 4 && lane == 0 {
                        let mut swapped = mask.clone();
                        swapped.rotate_left(1);
                        let wrong = mel_window(&features, width, Some(&swapped));
                        assert!(
                            wrong
                                .iter()
                                .zip(&reference)
                                .any(|(a, b)| a.to_bits() != b.to_bits())
                        );
                    }
                }
            }
            assert!(features.iter().map(|v| v.to_bits()).eq(original));
        }
    }

    fn synth_masks(frames: usize) -> Vec<f32> {
        let freq = [7.0, 11.0, 13.0, 17.0];
        let period = [97.0, 89.0, 83.0, 79.0];
        let mut masks = vec![0.0f32; frames * 4];
        for lane in 0..4 {
            for frame in 0..frames {
                masks[lane + frame * 4] = (0.5
                    + 0.5
                        * (2.0 * std::f64::consts::PI * freq[lane] * frame as f64 / period[lane])
                            .sin()) as f32;
            }
        }
        masks
    }

    fn word_spans(path: &std::path::Path) -> Result<Vec<(f64, f64)>> {
        let text = std::fs::read_to_string(path)?;
        let entries: Value = serde_json::from_str(&text)?;
        let mut spans = Vec::new();
        for entry in entries.as_array().context("word entries")? {
            let pair = entry.as_array().context("word pair")?;
            let (start, end) = (
                pair[0].as_f64().context("start")?,
                pair[1].as_f64().context("end")?,
            );
            if end > start {
                spans.push((start - CROP0, end - CROP0));
            }
        }
        Ok(spans)
    }

    fn gt_masks(path: &std::path::Path, frames: usize) -> Result<Vec<f32>> {
        let a = word_spans(&path.join("EN2002c.A.excerpt-words.json"))?;
        let c = word_spans(&path.join("EN2002c.C.excerpt-words.json"))?;
        let mut masks = vec![0.0f32; frames * 4];
        for (lane, spans) in [a, c].into_iter().enumerate() {
            for (start, end) in spans {
                let first = (start / HOP).floor() as i64;
                let last = (end / HOP).ceil() as i64;
                for frame in first.max(0)..last.min(frames as i64) {
                    let frame = frame as usize;
                    if start < (frame + 1) as f64 * HOP && end > frame as f64 * HOP {
                        masks[lane + frame * 4] = 1.0;
                    }
                }
            }
        }
        Ok(masks)
    }

    fn rotate_masks(orig: &[f32], frames: usize) -> Vec<f32> {
        let mut rotated = vec![0.0f32; frames * 4];
        for frame in 0..frames {
            let o = (13.29 + frame as f64 * HOP) % 120.0;
            let f1 = (o / HOP) as usize;
            let f2 = (((o + HOP) % 120.0) / HOP) as usize;
            for lane in 0..4 {
                let value = if f1 == f2 {
                    orig[lane + f1 * 4]
                } else {
                    orig[lane + f1 * 4].max(orig[lane + f2 * 4])
                };
                rotated[lane + frame * 4] = value;
            }
        }
        rotated
    }

    struct Inputs {
        name: &'static str,
        features: Vec<f32>,
        diar: Vec<f32>,
        lanes: u32,
    }

    /// The synth masks ride with the frozen fixture: they sit exactly at the
    /// 0.5 binarization threshold at their zero crossings, where libm ulp
    /// differences would flip frames between languages.
    fn inputs(model: &Multitalker, root: &std::path::Path, cells: &Value) -> Result<Vec<Inputs>> {
        let mut out = Vec::new();
        let features = model.features(&synth_signal())?;
        let mask_values: Vec<f32> = cells["synth3/masks"]
            .as_array()
            .context("synth3 masks missing from the frozen fixture")?
            .iter()
            .map(|value| Ok(value.as_f64().context("synth mask value")? as f32))
            .collect::<Result<_>>()?;
        out.push(Inputs {
            name: "synth3",
            features,
            diar: mask_values,
            lanes: 4,
        });
        for (name, wav, rot) in [
            ("meeting", root.join("meeting.wav"), false),
            ("arrival", root.join("arrival-swap.wav"), true),
        ] {
            let wave = read_wave(&wav)?;
            let features = model.features(&wave)?;
            let frames = features.len() / 128 + 28;
            let base = gt_masks(root, frames)?;
            let diar = if rot {
                rotate_masks(&base, frames)
            } else {
                base
            };
            // The reference dumps meeting/arrival with the full 4-column GT
            // diar (A, C, silent, silent); the session runs all four lanes.
            out.push(Inputs {
                name,
                features,
                diar,
                lanes: 4,
            });
        }
        Ok(out)
    }

    /// Flat index and lane/row of the largest difference between two `[lanes, rows, hidden]` slices.
    /// Flat index of the largest difference between two slices.
    fn argmax_flat(a: &[f32], b: &[f32]) -> usize {
        let mut flat = 0usize;
        let mut worst = 0.0f32;
        for (index, (x, y)) in a.iter().zip(b).enumerate() {
            let diff = (x - y).abs();
            if diff > worst {
                worst = diff;
                flat = index;
            }
        }
        flat
    }

    fn max_abs(cell: &str, a: &[f32], b: &[f32]) -> Result<f64> {
        Ok(crate::verify::max_abs_rmse(cell, a, b)?.0)
    }

    /// Transposed `[lanes, hidden, rows]` view of a `[lanes, rows, hidden]` slice.
    fn transposed(values: &[f32], lanes: usize, rows: usize, hidden: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; values.len()];
        for lane in 0..lanes {
            for row in 0..rows {
                for (bin, value) in values
                    [lane * rows * hidden + row * hidden..lane * rows * hidden + (row + 1) * hidden]
                    .iter()
                    .enumerate()
                {
                    out[lane * hidden * rows + bin * rows + row] = *value;
                }
            }
        }
        out
    }

    #[test]
    #[ignore = "GPU + published archive + frozen cells; set FF_MULTITALKER_NEMO, FF_N6E_FROZEN, FF_N6E_INPUTS"]
    fn multitalker_cells_match_the_frozen_reference() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let frozen = std::env::var("FF_N6E_FROZEN").context("FF_N6E_FROZEN")?;
        let inputs_root = std::env::var("FF_N6E_INPUTS").context("FF_N6E_INPUTS")?;
        let device = Device::new(0)?;
        let model = Multitalker::load(Path::new(&nemo), &device)?;
        let cells: Value = serde_json::from_str(&std::fs::read_to_string(
            Path::new(&frozen).join("frozen-cells-4090a1-fp32-kfix.json"),
        )?)?;
        let taus: Value = serde_json::from_str(&std::fs::read_to_string(
            // N6e-ref-taus3.json: fp32-basis taus for the -kfix cells.
            Path::new(&frozen).join("N6e-ref-taus3.json"),
        )?)?;
        let mel: Value = serde_json::from_str(&std::fs::read_to_string(
            Path::new(&frozen).join("reference-mel-synth3.json"),
        )?)?;
        let reference: Vec<f32> = mel["values"]
            .as_array()
            .context("reference mel values")?
            .iter()
            .map(|value| Ok(value.as_f64().context("mel value")? as f32))
            .collect::<Result<_>>()?;
        let ours = model.features(&synth_signal())?;
        let frames = ours.len() / 128;
        // The fixture stores the reference mel bin-major `[128, frames]`.
        let ref_frames = reference.len() / 128;
        let per_frame: Vec<f64> = (0..frames.min(ref_frames))
            .map(|frame| {
                let want: Vec<f32> = (0..128)
                    .map(|bin| reference[bin * ref_frames + frame])
                    .collect();
                crate::verify::max_abs_rmse(
                    &format!("multitalker.mel.f{frame}"),
                    &ours[frame * 128..(frame + 1) * 128],
                    &want,
                )
                .map(|(max_abs, _)| max_abs)
            })
            .collect::<Result<_>>()?;
        println!(
            "MEL frames ours={frames} ref={ref_frames} first16_max={:?}",
            &per_frame[..16.min(per_frame.len())]
        );
        let inputs = inputs(&model, Path::new(&inputs_root), &cells)?;
        let mut checked = 0;
        for (masked_asr, mode) in [(true, "masked"), (false, "kernel")] {
            for input in &inputs {
                let mut session = model.stream(
                    input.features.clone(),
                    input.diar.clone(),
                    masked_asr,
                    input.lanes,
                    false,
                )?;
                let mut stream = model.encoder.multitalker_stream(input.lanes)?;
                let mut step = 0;
                while let Some(result) = model.stream_step(&mut session, &mut stream)? {
                    let key = format!("{mode}/{}/step{step}", input.name);
                    if let Some(cell) = cells.get(&key) {
                        let diff = max_abs(
                            &format!("{key}.x0_in"),
                            &result.layer0_in,
                            &cell_values(cell, "x0_in"),
                        )?;
                        let tau = tau_of(&taus, &key, "x0_in");
                        let cell_x0 = cell_values(cell, "x0_in");
                        let flat = argmax_flat(&result.layer0_in, &cell_x0);
                        let rows = result.layer0_in.len() / (1024 * input.lanes as usize);
                        let mut per_row = Vec::with_capacity(rows);
                        for row in 0..rows {
                            let mut lanes = Vec::with_capacity(input.lanes as usize);
                            for lane in 0..input.lanes as usize {
                                let base = (lane * rows + row) * 1024;
                                let (lane_max, _) = crate::verify::max_abs_rmse(
                                    &format!("{key}.x0_in.r{row}.l{lane}"),
                                    &result.layer0_in[base..base + 1024],
                                    &cell_x0[base..base + 1024],
                                )?;
                                lanes.push(lane_max);
                            }
                            per_row.push(lanes);
                        }
                        ensure!(
                            diff <= f64::from(tau),
                            "{key} x0_in diff {diff:.3e} > tau {tau:.3e} at flat {flat} ours={} cell={} per_row_max={per_row:?}",
                            result.layer0_in[flat],
                            cell_x0[flat]
                        );
                        let diff = max_abs(
                            &format!("{key}.x0_post"),
                            &result.layer0_post,
                            &cell_values(cell, "x0_post"),
                        )?;
                        let tau = tau_of(&taus, &key, "x0_post");
                        ensure!(
                            diff <= f64::from(tau),
                            "{key} x0_post diff {diff:.3e} > tau {tau:.3e}"
                        );
                        let out_rows = result.rows.len() / (input.lanes as usize * 1024);
                        // Mid-stream steps trim the encoder rows to the valid
                        // 14 (keep_all only on the final step), so the returned
                        // row count is checked against the cell's enc rows.
                        let cell_rows =
                            cell_values(cell, "enc").len() / (input.lanes as usize * 1024);
                        ensure!(
                            out_rows == cell_rows,
                            "{key} rows {out_rows} vs cell enc rows {cell_rows}"
                        );
                        let enc = transposed(&result.rows, input.lanes as usize, out_rows, 1024);
                        let diff = max_abs(&format!("{key}.enc"), &enc, &cell_values(cell, "enc"))?;
                        let tau = tau_of(&taus, &key, "enc");
                        ensure!(
                            diff <= f64::from(tau),
                            "{key} enc diff {diff:.3e} > tau {tau:.3e}"
                        );
                        println!("CELL {key} x0_in={diff:.3e} within tau");
                        checked += 3;
                    }
                    step += 1;
                }
                let expected = if input.name == "synth3" { 3 } else { 108 };
                ensure!(
                    step == expected,
                    "{mode}/{} steps {step} want {expected}",
                    input.name
                );
            }
        }
        ensure!(checked >= 22 * 3, "cells checked {checked}");
        println!("PASS multitalker_cells checked={checked} tau_bound=true");

        // Control: planting each speaker's diar mask on the other's lane must
        // move the meeting cells beyond 10x tau on x0_in and enc; a wrong lane
        // or speaker index reads exactly this.
        let wave = read_wave(&Path::new(&inputs_root).join("meeting.wav"))?;
        let features = model.features(&wave)?;
        let frames = features.len() / 128 + 28;
        let mut swapped = gt_masks(Path::new(&inputs_root), frames)?;
        for frame in 0..frames {
            swapped.swap(frame * 4, frame * 4 + 1);
        }
        let mut session = model.stream(features, swapped, true, 4, false)?;
        let mut stream = model.encoder.multitalker_stream(4)?;
        let step = model
            .stream_step(&mut session, &mut stream)?
            .context("control step")?;
        let cell = cells.get("masked/meeting/step0").context("control cell")?;
        let x0 = max_abs(
            "multitalker.control.x0_in",
            &step.layer0_in,
            &cell_values(cell, "x0_in"),
        )?;
        let tau_x0 = tau_of(&taus, "masked/meeting/step0", "x0_in");
        ensure!(
            x0 > f64::from(10.0 * tau_x0),
            "control x0_in {x0:.3e} did not clear 10x tau {tau_x0:.3e}"
        );
        let rows = step.rows.len() / (4 * 1024);
        let enc = transposed(&step.rows, 4, rows, 1024);
        let enc_diff = max_abs("multitalker.control.enc", &enc, &cell_values(cell, "enc"))?;
        let tau_enc = tau_of(&taus, "masked/meeting/step0", "enc");
        let cell_enc = cell_values(cell, "enc");
        let mut nan_stage = None;
        for (index, stage) in stream.trace.iter().enumerate() {
            if stage.iter().any(|value| value.is_nan()) {
                nan_stage = Some(index);
                break;
            }
        }
        let mut nan_block = None;
        if let Some(stage) = nan_stage {
            let k = stage.saturating_sub(1);
            for b in 0..3 {
                if let Some(_block) = stream
                    .block_trace
                    .get(k * 3 + b)
                    .filter(|block| block.iter().any(|value| value.is_nan()))
                {
                    nan_block = Some(b);
                    break;
                }
            }
        }
        println!(
            "CONTROL_PROBE rows={rows} enc_len={} cell_enc_len={} first_nan_stage={nan_stage:?} (0 = step input, k = after layer k-1) layer_substage={nan_block:?} (0 = after ff1, 1 = after attention, 2 = after conv) enc_head={:?} cell_head={:?}",
            enc.len(),
            cell_enc.len(),
            &enc[..4],
            &cell_enc[..4]
        );
        ensure!(
            enc_diff > f64::from(10.0 * tau_enc),
            "control enc {enc_diff:.3e} did not clear 10x tau {tau_enc:.3e}"
        );
        println!("PASS multitalker_cells_control swapped_speakers x0={x0:.3e} enc={enc_diff:.3e}");
        Ok(())
    }

    fn cell_values(cell: &Value, name: &str) -> Vec<f32> {
        cell.get(name)
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .map(|value| value.as_f64().unwrap_or(f64::NAN) as f32)
                    .collect::<Vec<f32>>()
            })
            .unwrap_or_default()
    }

    fn feature_frames(model: &Multitalker, wave: &[f32]) -> usize {
        model
            .features(wave)
            .map(|f| f.len() / 128 + 28)
            .unwrap_or(0)
    }

    fn tau_of(taus: &Value, key: &str, tensor: &str) -> f32 {
        taus["cell_taus"][format!("{key}/{tensor}")]["tau"]
            .as_f64()
            .unwrap_or(f64::INFINITY) as f32
    }

    /// Percentile of an unsorted slice (nearest-rank).
    fn percentile(values: &[f32], fraction: usize) -> f32 {
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        sorted[(fraction * sorted.len() / 100).min(sorted.len() - 1)]
    }

    #[test]
    #[ignore = "GPU + published archive + published-loop fixture; set FF_MULTITALKER_NEMO, FF_N6E_INPUTS, FF_N6E_M2B"]
    fn multitalker_rnnt_streams_match_the_published_loop() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let inputs_root = std::env::var("FF_N6E_INPUTS").context("FF_N6E_INPUTS")?;
        let m2b = std::env::var("FF_N6E_M2B").context("FF_N6E_M2B")?;
        let fixture: Value = serde_json::from_str(&std::fs::read_to_string(&m2b)?)?;
        let frozen = std::env::var("FF_N6E_FROZEN").context("FF_N6E_FROZEN")?;
        let cells: Value = serde_json::from_str(&std::fs::read_to_string(
            Path::new(&frozen).join("frozen-cells-4090a1-fp32-kfix.json"),
        )?)?;
        let device = Device::new(0)?;
        let model = Multitalker::load(Path::new(&nemo), &device)?;
        let all = inputs(&model, Path::new(&inputs_root), &cells)?;
        let clips: Vec<&Inputs> = all
            .iter()
            .filter(|input| input.name == "meeting" || input.name == "arrival")
            .collect();
        ensure!(
            clips.len() == 2,
            "published-loop fixture needs both AMI clips"
        );
        let mut diverged: Vec<String> = Vec::new();
        for (masked_asr, mode) in [(true, "masked"), (false, "kernel")] {
            for input in &clips {
                let case = format!("{mode}/{}", input.name);
                let steps = fixture[&case]["stream"]["steps"]
                    .as_array()
                    .with_context(|| format!("{case} steps"))?;
                let mut session = model.stream(
                    input.features.clone(),
                    input.diar.clone(),
                    masked_asr,
                    4,
                    true,
                )?;
                let mut stream = model.encoder.multitalker_stream(4)?;
                let mut dstream = model.decode_stream()?;
                let mut lengths: Vec<Vec<usize>> = vec![Vec::new(); 4];
                let mut step = 0usize;
                while let Some(result) = model.stream_step(&mut session, &mut stream)? {
                    let active = model.decode_step(&mut session, &mut dstream, &result)?;
                    let expect: Vec<usize> = steps[step]["active"]
                        .as_array()
                        .with_context(|| format!("{case} step {step} active"))?
                        .iter()
                        .map(|value| value.as_u64().unwrap_or(u64::MAX) as usize)
                        .collect();
                    ensure!(
                        active == expect,
                        "{case} step {step} active {active:?} reference {expect:?}"
                    );
                    for (lane, lengths) in lengths.iter_mut().enumerate() {
                        lengths.push(session.hypotheses[lane].tokens.len());
                    }
                    step += 1;
                }
                ensure!(
                    step == steps.len(),
                    "{case} steps {step} vs {}",
                    steps.len()
                );
                let finals = fixture[&case]["stream"]["final"]
                    .as_object()
                    .with_context(|| format!("{case} finals"))?;
                for (speaker, expect) in finals {
                    let lane = speaker.parse::<usize>()?;
                    let hyp = &session.hypotheses[lane];
                    let tokens: Vec<u32> = expect["tokens"]
                        .as_array()
                        .context("final tokens")?
                        .iter()
                        .map(|value| value.as_u64().unwrap_or(u64::MAX) as u32)
                        .collect();
                    let stamps: Vec<u32> = expect["timestamps"]
                        .as_array()
                        .context("final timestamps")?
                        .iter()
                        .map(|value| value.as_u64().unwrap_or(u64::MAX) as u32)
                        .collect();
                    let first_mismatch = hyp.tokens.iter().zip(&tokens).position(|(a, b)| a != b);
                    if hyp.tokens != tokens {
                        let at = first_mismatch.unwrap_or(hyp.tokens.len().min(tokens.len()));
                        let lo = at.saturating_sub(8);
                        let hi = (at + 8).min(hyp.tokens.len().min(tokens.len()));
                        let our_stamps = &hyp.timestamps[lo..hi];
                        let ref_stamps = &stamps[lo..hi];
                        // Decision index of the mismatching emission and the
                        // margins around it (blank decisions included).
                        let decision_at = hyp
                            .emitted
                            .iter()
                            .enumerate()
                            .filter(|(_, value)| **value)
                            .nth(at)
                            .map(|(index, _)| index);
                        let margins_at = decision_at.map(|index| {
                            let mlo = index.saturating_sub(4);
                            let mhi = (index + 4).min(hyp.margins.len());
                            &hyp.margins[mlo..mhi]
                        });
                        println!(
                            "DIVERGE {case} speaker {lane} at token {at}: ours {:?} reference {:?} stamps ours {:?} ref {:?} decision {:?} margins {:?}",
                            &hyp.tokens[lo..hi],
                            &tokens[lo..hi],
                            our_stamps,
                            ref_stamps,
                            decision_at,
                            margins_at
                        );
                    }
                    if hyp.tokens != tokens || hyp.timestamps != stamps {
                        println!(
                            "STREAM_DIVERGED {case} speaker {lane} ours {} reference {} first_mismatch {:?}",
                            hyp.tokens.len(),
                            tokens.len(),
                            first_mismatch
                        );
                        // Ruling 2026-11-13T15:38:10Z: the published wrapper's
                        // own pre-encode differs by 4.272e-4 between torch
                        // batch-1 and batch-4 realizations, flipping ordinary
                        // decisions; kernel-mode free-running streams are
                        // informational. Masked-mode streams stay exact.
                        if masked_asr {
                            diverged.push(format!("{case}/speaker{lane}"));
                        }
                        continue;
                    }
                    ensure!(
                        hyp.margins
                            .iter()
                            .all(|margin| margin.is_finite() && *margin > 0.0),
                        "{case} speaker {lane} non-positive joint margin"
                    );
                    println!(
                        "M2 {case} speaker {lane} tokens {} decisions {} margins min {:.4} p10 {:.4} median {:.4}",
                        tokens.len(),
                        hyp.margins.len(),
                        hyp.margins.iter().cloned().fold(f32::INFINITY, f32::min),
                        percentile(&hyp.margins, 10),
                        percentile(&hyp.margins, 50)
                    );
                }
                if input.name == "arrival" {
                    // Control: a slot-keyed hypothesis carry (the wrong index a
                    // lane swap produces) concatenates the tokens of every
                    // speaker that passed through one batch slot; the
                    // speaker-keyed streams must differ from all of those.
                    let final_tokens =
                        |lane: usize| -> Vec<u32> { session.hypotheses[lane].tokens.clone() };
                    for slot in 0..2usize {
                        let mut keyed = Vec::new();
                        for (index, step_active) in steps.iter().enumerate() {
                            let occupants: Vec<usize> = step_active["active"]
                                .as_array()
                                .context("active")?
                                .iter()
                                .map(|value| value.as_u64().unwrap_or(u64::MAX) as usize)
                                .collect();
                            let Some(occupant) = occupants.get(slot).copied() else {
                                continue;
                            };
                            let start = if index == 0 {
                                0
                            } else {
                                lengths[occupant][index - 1]
                            };
                            keyed.extend_from_slice(
                                &final_tokens(occupant)[start..lengths[occupant][index]],
                            );
                        }
                        for lane in 0..2usize {
                            ensure!(
                                session.hypotheses[lane].tokens != keyed,
                                "{case} speaker {lane} equals the slot-{slot} keyed carry ({} tokens)",
                                keyed.len()
                            );
                        }
                    }
                }
            }
        }
        ensure!(diverged.is_empty(), "masked streams diverged: {diverged:?}");
        println!(
            "PASS multitalker_rnnt_streams masked=exact kernel=informational timestamps=exact"
        );
        Ok(())
    }

    /// Control for the joint gather and lane-count invariance: a lane that
    /// finishes its rows while another still emits must not push its row
    /// offset past the projected buffer, and lane 0's tokens must not depend
    /// on the other lanes' liveness or on the step's row count. Every leg
    /// runs on a fresh decode stream, so each first decision is the
    /// zero-state SOS prime, the computation production makes at stream
    /// start. Lane 3 blanks every row; lane 0's first decision emits, so its
    /// next joint call reads a completed lane 3. Legs: one row per lane with
    /// all lanes live, one row per lane with lane 0 the only live lane, and
    /// two rows per lane (an 8-row projection where the probe's is 4-row).
    #[test]
    #[ignore = "GPU + published archive; set FF_MULTITALKER_NEMO, FF_N6E_M2B"]
    fn multitalker_decode_tolerates_early_finishers() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let m2b = std::env::var("FF_N6E_M2B").context("FF_N6E_M2B")?;
        let fixture: Value = serde_json::from_str(&std::fs::read_to_string(&m2b)?)?;
        let device = Device::new(0)?;
        let model = Multitalker::load(Path::new(&nemo), &device)?;
        let layout = model.rnnt.decode_stream(&model.encoder)?;
        ensure!(
            layout.allocated_bytes() == 272432 && layout.joint_bytes() == 16400,
            "Multitalker RNNT lane layout bytes {}/{}",
            layout.allocated_bytes(),
            layout.joint_bytes()
        );
        println!(
            "MULTITALKER_RNNT_LAYOUT lanes={} stride={} state_bytes={} joint_bytes={}",
            model.rnnt.config.lanes,
            model.rnnt.config.stride,
            layout.allocated_bytes(),
            layout.joint_bytes()
        );
        let blank = model.blank() as usize;
        let argmax = |logits: &[f32]| -> usize {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(index, _)| index)
                .unwrap_or(0)
        };
        let steps = fixture["masked/meeting"]["stream"]["steps"]
            .as_array()
            .context("masked/meeting steps")?;
        let f32_row = |value: &Value| -> Result<Vec<f32>> {
            value
                .as_array()
                .context("row")?
                .iter()
                .map(|item| Ok(item.as_f64().context("row value")? as f32))
                .collect()
        };
        let mut candidates: Vec<Vec<f32>> = Vec::new();
        for step in steps.iter().take(6) {
            let block = step
                .get("encoded_rows")
                .and_then(Value::as_array)
                .context("encoded_rows")?;
            for slot in block {
                let rows: Vec<Vec<f32>> = slot
                    .as_array()
                    .context("slot rows")?
                    .iter()
                    .map(f32_row)
                    .collect::<Result<_>>()?;
                candidates.extend(rows.into_iter().take(8));
            }
        }
        let mut blank_row: Option<Vec<f32>> = None;
        let mut symbol: Option<(Vec<f32>, u32)> = None;
        for row in &candidates {
            let mut dstream = model.decode_stream()?;
            let sos = model.decode_teacher_forced(
                &mut dstream,
                0,
                &[row.as_slice()],
                &[false],
                &[blank as u32],
            )?;
            let logits = &sos[0];
            let best = argmax(logits);
            // The probe projects a 4-row batch (one row per lane slot); the
            // crafted steps project 4-row and 8-row batches. A row enters
            // the crafted steps only with a top1-top2 margin above 0.1, so
            // its decision carries over the projection shape difference.
            let mut top = [f32::NEG_INFINITY; 2];
            for value in logits {
                if *value > top[0] {
                    top[1] = top[0];
                    top[0] = *value;
                } else if *value > top[1] {
                    top[1] = *value;
                }
            }
            if top[0] - top[1] <= 0.1 {
                continue;
            }
            if best == blank {
                blank_row.get_or_insert_with(|| row.clone());
            } else {
                symbol.get_or_insert((row.clone(), best as u32));
            }
            if blank_row.is_some() && symbol.is_some() {
                break;
            }
        }
        let blank_row = blank_row.context("no clear SOS-blank row in the first meeting steps")?;
        let (sym_row, token) =
            symbol.context("no clear SOS-symbol row in the first meeting steps")?;
        let width = model.spec.d_model as usize;
        fn decode_primed(
            model: &Multitalker,
            features: &[f32],
            diar: &[f32],
            step: &MultitalkerStep,
        ) -> Result<(Vec<usize>, Vec<Vec<u32>>)> {
            let mut session = model.stream(features.to_vec(), diar.to_vec(), true, 4, true)?;
            let mut stream = model.encoder.multitalker_stream(4)?;
            let mut dstream = model.decode_stream()?;
            model
                .stream_step(&mut session, &mut stream)?
                .context("primer step")?;
            let active = model.decode_step(&mut session, &mut dstream, step)?;
            let tokens = session
                .hypotheses
                .iter()
                .map(|hyp| hyp.tokens.clone())
                .collect();
            Ok((active, tokens))
        }
        let features = model.features(&synth_signal())?;
        let frames = features.len() / 128 + 28;
        let mut diar_all = vec![0.0f32; frames * 4];
        diar_all[..4].fill(1.0);
        let mut diar_solo = vec![0.0f32; frames * 4];
        diar_solo[0] = 1.0;
        let craft = |per_lane: usize| -> MultitalkerStep {
            let mut rows = vec![0.0f32; 4 * per_lane * width];
            rows[..width].copy_from_slice(&sym_row);
            for index in 1..per_lane {
                rows[index * width..(index + 1) * width].copy_from_slice(&blank_row);
            }
            for lane in 1..4 {
                let base = lane * per_lane * width;
                for index in 0..per_lane {
                    rows[base + index * width..base + (index + 1) * width]
                        .copy_from_slice(&blank_row);
                }
            }
            MultitalkerStep {
                rows,
                layer0_in: Vec::new(),
                layer0_post: Vec::new(),
            }
        };
        let step4 = craft(1);
        let step8 = craft(2);
        let (active, tokens) = decode_primed(&model, &features, &diar_all, &step4)?;
        ensure!(active == vec![0, 1, 2, 3], "crafted step lanes {active:?}");
        ensure!(
            tokens[0].first() == Some(&token),
            "lane 0 first token {:?} vs {token}",
            tokens[0].first()
        );
        for (lane, lane_tokens) in tokens.iter().enumerate().skip(1) {
            ensure!(lane_tokens.is_empty(), "lane {lane} tokens {lane_tokens:?}");
        }
        let (solo_active, solo_tokens) = decode_primed(&model, &features, &diar_solo, &step4)?;
        ensure!(solo_active == vec![0], "solo step lanes {solo_active:?}");
        ensure!(
            solo_tokens[0].first() == Some(&token),
            "solo lane 0 first token {:?} vs {token}",
            solo_tokens[0].first()
        );
        let (_, tokens8) = decode_primed(&model, &features, &diar_all, &step8)?;
        ensure!(
            tokens8[0].first() == Some(&token),
            "2-row step lane 0 first token {:?} vs {token}",
            tokens8[0].first()
        );
        println!("PASS multitalker_decode_early_finishers lane0={token} shapes=4,8 live=4,1");
        Ok(())
    }

    /// Control for young-lane parking: a speaker active for two steps, off
    /// until frame `resume`, then on again parks under 70 rows and resumes
    /// through the seeded detached path; tokens, timestamps and every active
    /// list match the published loop on the same crafted mask. The old code
    /// rejected the pause outright.
    #[test]
    #[ignore = "GPU + published archive; set FF_MULTITALKER_NEMO, FF_N6E_INPUTS, FF_N6E_FROZEN, FF_N6E_M2B_BLIP"]
    fn multitalker_streams_pause_young_lane() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let inputs_root = std::env::var("FF_N6E_INPUTS").context("FF_N6E_INPUTS")?;
        let frozen = std::env::var("FF_N6E_FROZEN").context("FF_N6E_FROZEN")?;
        let blip_path = std::env::var("FF_N6E_M2B_BLIP").context("FF_N6E_M2B_BLIP")?;
        let cells: Value = serde_json::from_str(&std::fs::read_to_string(
            Path::new(&frozen).join("frozen-cells-4090a1-fp32-kfix.json"),
        )?)?;
        let blip: Value = serde_json::from_str(&std::fs::read_to_string(&blip_path)?)?;
        let device = Device::new(0)?;
        let model = Multitalker::load(Path::new(&nemo), &device)?;
        let all = inputs(&model, Path::new(&inputs_root), &cells)?;
        let meeting = all
            .iter()
            .find(|input| input.name == "meeting")
            .context("meeting clip")?;
        let lanes = 4usize;
        let frames = meeting.diar.len() / lanes;
        let resume = (60..frames)
            .find(|frame| meeting.diar[frame * lanes] > 0.5)
            .context("no speaker-0 mask frame at or after 60")?;
        ensure!(
            blip["meta"]["resume"].as_u64() == Some(resume as u64),
            "blip fixture resume {} vs ours {resume}",
            blip["meta"]["resume"]
        );
        let steps = blip["masked/blip"]["stream"]["steps"]
            .as_array()
            .context("blip steps")?;
        // The blip mask: the meeting ground truth with speaker 0 forced on
        // frames [0,2), speaker 0 off and filler lane 2 on over [2,resume),
        // ground truth elsewhere, as the published-loop fixture recorded it.
        let mut diar = meeting.diar.clone();
        diar[0] = 1.0;
        diar[lanes] = 1.0;
        for frame in 2..resume {
            diar[frame * lanes] = 0.0;
            diar[frame * lanes + 2] = 1.0;
        }
        let mut session = model.stream(meeting.features.clone(), diar, true, 4, true)?;
        let mut stream = model.encoder.multitalker_stream(4)?;
        let mut dstream = model.decode_stream()?;
        let mut lane0_steps = 0usize;
        let mut parked_young = false;
        let mut resumed_young = false;
        let mut step = 0usize;
        while let Some(result) = model.stream_step(&mut session, &mut stream)? {
            let active = model.decode_step(&mut session, &mut dstream, &result)?;
            let expect: Vec<usize> = steps[step]["active"]
                .as_array()
                .with_context(|| format!("blip step {step} active"))?
                .iter()
                .map(|value| value.as_u64().unwrap_or(u64::MAX) as usize)
                .collect();
            ensure!(
                active == expect,
                "blip step {step} active {active:?} reference {expect:?}"
            );
            if active.contains(&0) {
                if parked_young && lane0_steps <= 2 {
                    resumed_young = true;
                }
                lane0_steps += 1;
            } else if lane0_steps > 0 && lane0_steps <= 2 {
                parked_young = true;
            }
            step += 1;
        }
        ensure!(step == steps.len(), "blip steps {step} vs {}", steps.len());
        ensure!(
            parked_young,
            "the crafted mask never parked speaker 0 young"
        );
        ensure!(resumed_young, "speaker 0 never resumed from the young park");
        let finals = blip["masked/blip"]["stream"]["final"]
            .as_object()
            .context("blip finals")?;
        for (speaker, expect) in finals {
            let lane = speaker.parse::<usize>()?;
            let hyp = &session.hypotheses[lane];
            let tokens: Vec<u32> = expect["tokens"]
                .as_array()
                .context("final tokens")?
                .iter()
                .map(|value| value.as_u64().unwrap_or(u64::MAX) as u32)
                .collect();
            let stamps: Vec<u32> = expect["timestamps"]
                .as_array()
                .context("final timestamps")?
                .iter()
                .map(|value| value.as_u64().unwrap_or(u64::MAX) as u32)
                .collect();
            ensure!(
                hyp.tokens == tokens && hyp.timestamps == stamps,
                "blip speaker {lane} ours {} tokens reference {} (first mismatch {:?})",
                hyp.tokens.len(),
                tokens.len(),
                hyp.tokens.iter().zip(&tokens).position(|(a, b)| a != b)
            );
        }
        println!(
            "PASS multitalker_streams_pause_young resume_frame={} exact=true speakers={}",
            resume,
            finals.len()
        );
        Ok(())
    }
    /// Mask arm of the CLI gate: the native diarizer's binarized speaker
    /// activity on the recorded meeting equals the published (transformers)
    /// diarizer's, frame by frame, on all 8 channels. The pooled flip bound
    /// is 1.018e-3 (0.25 sigmoid slope times the worst frozen diarizer logit
    /// floor 4.071e-3 in N6f-M0/FROZEN.json); the fixture names every window
    /// inside 10x that bound and equality is demanded everywhere, floor
    /// windows included. 2026-11-16 correction, recorded at generation: the
    /// original precondition (min margin >= 1e-2 everywhere) failed on this
    /// clip (4.38e-4 on channel 0, 9.04e-3 on channel 1); the demand was not
    /// weakened, the floor windows are named instead.
    #[test]
    #[ignore = "GPU + published diarizer + fixture; set FF_N6E_DIAR, FF_N6E_INPUTS, FF_N6E_M3"]
    fn multitalker_cli_masks_match_the_published_diarizer() -> Result<()> {
        let diar_dir = std::env::var("FF_N6E_DIAR").context("FF_N6E_DIAR")?;
        let inputs_root = std::env::var("FF_N6E_INPUTS").context("FF_N6E_INPUTS")?;
        let m3 = std::env::var("FF_N6E_M3").context("FF_N6E_M3")?;
        let fixture: Value = serde_json::from_str(&std::fs::read_to_string(&m3)?)?;
        let floor_windows = fixture["meta"]["floor_windows"]
            .as_array()
            .context("fixture floor windows")?;
        ensure!(
            floor_windows.len() <= 8,
            "fixture names {} floor windows",
            floor_windows.len()
        );
        let speakers = fixture["masks"]["speakers"].as_u64().context("speakers")? as usize;
        let frames = fixture["masks"]["frames"].as_u64().context("frames")? as usize;
        let expected: Vec<bool> = fixture["masks"]["active"]
            .as_array()
            .context("fixture mask")?
            .iter()
            .map(|value| value.as_bool().context("mask entry"))
            .collect::<Result<_>>()?;
        ensure!(expected.len() == frames * speakers, "fixture mask extent");
        let wave = read_wave(&Path::new(&inputs_root).join("meeting.wav"))?;
        let options = crate::RunOptions {
            device: 0,
            runtime_dir: std::path::PathBuf::new(),
            verbose: false,
        };
        let masks = crate::diarization::speaker_masks(
            &std::path::PathBuf::from(diar_dir),
            &wave,
            false,
            crate::diarization::DIARIZATION_THRESHOLD,
            options,
        )?;
        ensure!(
            masks.speakers == speakers,
            "native diarizer channels {} vs fixture {speakers}",
            masks.speakers
        );
        // The offline frontend is centered like the published extractor
        // (diarization_frames), so both sides pool the same 1500 frames over
        // the 120.0 s clip; the guard below still demands an inactive tail
        // if the frame counts ever diverge again.
        let compared = masks.frames.min(frames);
        if compared < frames {
            let tail_inactive = (compared..frames)
                .all(|frame| (0..speakers).all(|channel| !expected[frame * speakers + channel]));
            ensure!(
                tail_inactive,
                "native diarizer stops at frame {compared} of {frames} and the fixture carries activity beyond"
            );
        }
        let reference_pooled: Vec<f32> = fixture["masks"]["pooled"]
            .as_array()
            .context("fixture pooled")?
            .iter()
            .map(|value| Ok(value.as_f64().context("pooled entry")? as f32))
            .collect::<Result<_>>()?;
        let mut mismatches = 0usize;
        let mut first = None;
        for (index, (ours, reference)) in masks.active.iter().zip(&expected).enumerate() {
            if ours != reference {
                if mismatches < 32 {
                    println!(
                        "MASK_DIVERGED frame {} channel {} native_pooled {:.6} reference_pooled {:.6}",
                        index / speakers,
                        index % speakers,
                        masks.pooled[index],
                        reference_pooled[index],
                    );
                }
                mismatches += 1;
                if first.is_none() {
                    first = Some(index);
                }
            }
        }
        ensure!(
            mismatches == 0,
            "diarizer masks differ at {mismatches} of {} entries, first at frame {} channel {}",
            compared * speakers,
            first.map(|index| index / speakers).unwrap_or(0),
            first.map(|index| index % speakers).unwrap_or(0),
        );
        let active_channels = (0..speakers)
            .filter(|channel| {
                expected
                    .iter()
                    .skip(*channel)
                    .step_by(speakers)
                    .any(|value| *value)
            })
            .count();
        println!(
            "PASS multitalker_cli_masks frames={compared} channels={speakers} active={active_channels} floor_windows={}",
            floor_windows.len()
        );
        Ok(())
    }

    /// ASR arm of the CLI gate: with the fixture's diarizer masks, the
    /// transcribe entry's masked path reproduces the published loop's
    /// per-speaker tokens, timestamps and text exactly; the kernel path is
    /// a measurement against the published kernel loop. Swapping two
    /// speakers' mask channels must change the transcription.
    #[test]
    #[ignore = "GPU + published archive + fixture; set FF_MULTITALKER_NEMO, FF_N6E_INPUTS, FF_N6E_M3"]
    fn multitalker_transcribe_matches_the_published_pipeline() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let inputs_root = std::env::var("FF_N6E_INPUTS").context("FF_N6E_INPUTS")?;
        let m3 = std::env::var("FF_N6E_M3").context("FF_N6E_M3")?;
        let fixture: Value = serde_json::from_str(&std::fs::read_to_string(&m3)?)?;
        let speakers = fixture["masks"]["speakers"].as_u64().context("speakers")? as usize;
        let frames = fixture["masks"]["frames"].as_u64().context("frames")? as usize;
        let active: Vec<bool> = fixture["masks"]["active"]
            .as_array()
            .context("fixture mask")?
            .iter()
            .map(|value| value.as_bool().context("mask entry"))
            .collect::<Result<_>>()?;
        ensure!(active.len() == frames * speakers, "fixture mask extent");
        let pooled: Vec<f32> = fixture["masks"]["pooled"]
            .as_array()
            .context("fixture pooled")?
            .iter()
            .map(|value| Ok(value.as_f64().context("pooled entry")? as f32))
            .collect::<Result<_>>()?;
        ensure!(pooled.len() == frames * speakers, "fixture pooled extent");
        let masks_of = |active: &[bool]| -> crate::diarization::SpeakerMasks {
            crate::diarization::SpeakerMasks {
                frames,
                speakers,
                frame_seconds: 0.08,
                active: active.to_vec(),
                pooled: pooled.clone(),
            }
        };
        let expected = |mode: &str, speaker: usize| -> Result<(Vec<u32>, Vec<u32>, String)> {
            let entry = fixture[mode][speaker.to_string()]
                .as_object()
                .with_context(|| format!("{mode} speaker {speaker}"))?;
            let numbers = |key: &str| -> Result<Vec<u32>> {
                entry[key]
                    .as_array()
                    .with_context(|| format!("{mode} speaker {speaker} {key}"))?
                    .iter()
                    .map(|value| Ok(value.as_u64().context("entry")? as u32))
                    .collect()
            };
            Ok((
                numbers("tokens")?,
                numbers("timestamps")?,
                entry["text"]
                    .as_str()
                    .with_context(|| format!("{mode} speaker {speaker} text"))?
                    .to_string(),
            ))
        };
        let wave = read_wave(&Path::new(&inputs_root).join("meeting.wav"))?;
        let options = crate::RunOptions {
            device: 0,
            runtime_dir: std::path::PathBuf::new(),
            verbose: false,
        };
        let run = |active: &[bool],
                   masked_asr: bool|
         -> Result<crate::multitalker::MultitalkerTranscription> {
            crate::multitalker::transcribe(
                &std::path::PathBuf::from(&nemo),
                &wave,
                &masks_of(active),
                masked_asr,
                options.clone(),
            )
        };
        let masked = run(&active, true)?;
        let reference_speakers = fixture["masked"]
            .as_object()
            .context("masked finals")?
            .keys()
            .count();
        let native_speakers = masked.speakers.len();
        ensure!(
            native_speakers == reference_speakers,
            "masked speakers {native_speakers} vs reference {reference_speakers}"
        );
        for speaker in &masked.speakers {
            let (tokens, timestamps, text) = expected("masked", speaker.speaker)?;
            ensure!(
                speaker.tokens == tokens,
                "masked speaker {} tokens {} vs reference {} (first mismatch {:?})",
                speaker.speaker,
                speaker.tokens.len(),
                tokens.len(),
                speaker.tokens.iter().zip(&tokens).position(|(a, b)| a != b)
            );
            ensure!(
                speaker.timestamps == timestamps,
                "masked speaker {} timestamps differ (first at {:?})",
                speaker.speaker,
                speaker
                    .timestamps
                    .iter()
                    .zip(&timestamps)
                    .position(|(a, b)| a != b)
            );
            ensure!(
                speaker.text == text,
                "masked speaker {} text differs: {:?} vs {:?}",
                speaker.speaker,
                speaker.text,
                text
            );
        }
        println!(
            "PASS multitalker_transcribe_masked speakers={native_speakers} tokens={}",
            masked
                .speakers
                .iter()
                .map(|s| s.tokens.len())
                .sum::<usize>()
        );
        let kernel = run(&active, false)?;
        for speaker in &kernel.speakers {
            let Ok((tokens, _, _)) = expected("kernel", speaker.speaker) else {
                continue;
            };
            let first = speaker.tokens.iter().zip(&tokens).position(|(a, b)| a != b);
            println!(
                "KERNEL_DIVERGED speaker {} ours {} reference {} first_mismatch {:?} text_equal {}",
                speaker.speaker,
                speaker.tokens.len(),
                tokens.len(),
                first,
                expected("kernel", speaker.speaker)
                    .map(|(_, _, text)| text == speaker.text)
                    .unwrap_or(false)
            );
        }
        let mut swapped = active.to_vec();
        for frame in 0..frames {
            swapped.swap(frame * speakers, frame * speakers + 1);
        }
        let control = run(&swapped, true)?;
        let unchanged = masked.speakers.iter().all(|speaker| {
            control
                .speakers
                .iter()
                .any(|other| other.speaker == speaker.speaker && other.tokens == speaker.tokens)
        });
        ensure!(
            !unchanged,
            "swapping speakers 0 and 1 left the transcription unchanged"
        );
        println!("PASS multitalker_transcribe_control swapped speakers 0/1 changed the output");
        Ok(())
    }

    /// Time arm of the CLI gate: the transcribe entry's speaker times match
    /// the published wrapper's SegLST times on the young park/resume mask
    /// and on a late joiner (lane 1 first active at chunk 40). The published
    /// rule, quoted from SpeakerTaggedASR (update_seglsts ->
    /// _compute_hypothesis_timestamps): sentence start = offset(step) +
    /// timestamp[0] x 0.08 s and end = offset(step) + (timestamp[-1]+1) x
    /// 0.08 s, with offset(step) = step x 14 x 0.08 s the chunk start and
    /// the timestamps the lane's own row ordinals; per token the emitting
    /// step is what reproduces the sum. Tokens also match the published
    /// finals on both masks.
    #[test]
    #[ignore = "GPU + published archive + fixture; set FF_MULTITALKER_NEMO, FF_N6E_INPUTS, FF_N6E_M3C"]
    fn multitalker_transcribe_times_match_the_published_seglst() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let inputs_root = std::env::var("FF_N6E_INPUTS").context("FF_N6E_INPUTS")?;
        let m3c = std::env::var("FF_N6E_M3C").context("FF_N6E_M3C")?;
        let fixture: Value = serde_json::from_str(&std::fs::read_to_string(&m3c)?)?;
        let root = Path::new(&inputs_root);
        let frames = fixture["meta"]["frames"].as_u64().context("frames")? as usize;
        let gt = gt_masks(root, frames)?;
        let resume = (60..frames)
            .find(|frame| gt[frame * 4] > 0.5)
            .context("no speaker-0 GT frame at or after 60")?;
        let mut blip = gt.clone();
        blip[0] = 1.0;
        blip[4] = 1.0;
        for frame in 2..resume {
            blip[frame * 4] = 0.0;
            blip[frame * 4 + 2] = 1.0;
        }
        let mut late = gt.clone();
        for frame in 0..frames {
            late[frame * 4 + 1] = if frame >= 40 * 14 {
                gt[frame * 4 + 1]
            } else {
                0.0
            };
        }
        let wave = read_wave(&root.join("meeting.wav"))?;
        let options = crate::RunOptions {
            device: 0,
            runtime_dir: std::path::PathBuf::new(),
            verbose: false,
        };
        for (case, diar) in [("blip", blip), ("late", late)] {
            let masks = crate::diarization::SpeakerMasks {
                frames,
                speakers: 4,
                frame_seconds: 0.08,
                active: diar.iter().map(|value| *value > 0.5).collect(),
                pooled: diar.to_vec(),
            };
            let result = crate::multitalker::transcribe(
                &std::path::PathBuf::from(&nemo),
                &wave,
                &masks,
                true,
                options.clone(),
            )?;
            let reference = fixture[case]
                .as_object()
                .with_context(|| format!("{case} sentences"))?;
            let finals = reference["final"]
                .as_object()
                .with_context(|| format!("{case} finals"))?;
            let sentences = reference["sentences"]
                .as_array()
                .with_context(|| format!("{case} seglst"))?;
            for speaker in &result.speakers {
                let entry = finals
                    .get(&speaker.speaker.to_string())
                    .and_then(Value::as_object)
                    .with_context(|| format!("{case} speaker {}", speaker.speaker))?;
                let tokens: Vec<u32> = entry["tokens"]
                    .as_array()
                    .context("tokens")?
                    .iter()
                    .map(|value| Ok(value.as_u64().context("token")? as u32))
                    .collect::<Result<_>>()?;
                ensure!(
                    speaker.tokens == tokens,
                    "{case} speaker {} tokens {} vs reference {}",
                    speaker.speaker,
                    speaker.tokens.len(),
                    tokens.len()
                );
                let own: Vec<&Value> = sentences
                    .iter()
                    .filter(|entry| {
                        entry["speaker"].as_str() == Some(&format!("speaker_{}", speaker.speaker))
                    })
                    .collect();
                let start = own
                    .first()
                    .and_then(|entry| entry["start"].as_f64())
                    .with_context(|| format!("{case} speaker {} start", speaker.speaker))?;
                let end = own
                    .last()
                    .and_then(|entry| entry["end"].as_f64())
                    .with_context(|| format!("{case} speaker {} end", speaker.speaker))?;
                // The wrapper sums its times in float32 (201.6 reads as
                // 201.60000610...), so equality is asserted at the published
                // output's two-decimal resolution.
                let cents = |seconds: f64| (seconds * 100.0).round() as i64;
                ensure!(
                    cents(speaker.start) == cents(start),
                    "{case} speaker {} start {} vs published {start}",
                    speaker.speaker,
                    speaker.start
                );
                ensure!(
                    cents(speaker.end) == cents(end),
                    "{case} speaker {} end {} vs published {end}",
                    speaker.speaker,
                    speaker.end
                );
            }
            println!(
                "PASS multitalker_transcribe_times case={case} speakers={} times=published",
                result.speakers.len()
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU + published archive + fixture arms; set FF_MULTITALKER_NEMO, FF_N6E_M2B, FF_N6E_M2B_GPU"]
    fn multitalker_rnnt_teacher_forced_logits() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let cpu_path = std::env::var("FF_N6E_M2B").context("FF_N6E_M2B")?;
        let gpu_path = std::env::var("FF_N6E_M2B_GPU").context("FF_N6E_M2B_GPU")?;
        let cpu: Value = serde_json::from_str(&std::fs::read_to_string(&cpu_path)?)?;
        let gpu: Value = serde_json::from_str(&std::fs::read_to_string(&gpu_path)?)?;
        let device = Device::new(0)?;
        let model = Multitalker::load(Path::new(&nemo), &device)?;
        // Frozen before the candidate run (ruling 2026-11-13T15:38:10Z):
        // tau = max over 2x the worst arm pair - the cpu-vs-4090-fp32
        // reference arms on raw joint logits (2.44140625e-04, r4 fixtures)
        // and the torch batch-1 vs batch-4 pre-encode pair on identical
        // input (4.272e-04, report 10 2026-11-13T08:09:58Z) - so
        // 2 x 4.272e-04 = 8.544e-04.
        const TAU: f32 = 8.544e-04;
        const PRE_ENCODE_PAIR: f32 = 4.272e-04;
        ensure!(
            2.0 * PRE_ENCODE_PAIR >= 4.8828125e-04,
            "the frozen pair basis changed"
        );
        fn f32_values(value: &Value) -> Result<Vec<f32>> {
            value
                .as_array()
                .context("float array")?
                .iter()
                .map(|item| Ok(item.as_f64().context("float item")? as f32))
                .collect()
        }
        fn active_of(step: &Value) -> Result<Vec<usize>> {
            step["active"]
                .as_array()
                .context("active")?
                .iter()
                .map(|value| Ok(value.as_u64().context("active lane")? as usize))
                .collect()
        }
        let mut pair = 0.0f64;
        let mut worst = 0.0f64;
        let mut worst_where = String::new();
        for case in [
            "masked/meeting",
            "masked/arrival",
            "kernel/meeting",
            "kernel/arrival",
        ] {
            let steps = cpu[case]["stream"]["steps"]
                .as_array()
                .with_context(|| format!("{case} steps"))?;
            // Speaker-keyed global rows, mirroring the fixture capture.
            let mut rows: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 4];
            let mut base = [0usize; 4];
            for step in steps {
                let active = active_of(step)?;
                let lens: Vec<usize> = step["encoded_len"]
                    .as_array()
                    .context("encoded_len")?
                    .iter()
                    .map(|value| value.as_u64().unwrap_or(u64::MAX) as usize)
                    .collect();
                let block = step.get("encoded_rows");
                for (slot, speaker) in active.iter().enumerate() {
                    let count = lens.get(slot).copied().unwrap_or(0);
                    if let Some(block) = block.and_then(Value::as_array) {
                        let slot_rows: Vec<Vec<f32>> = block[slot]
                            .as_array()
                            .context("slot rows")?
                            .iter()
                            .map(f32_values)
                            .collect::<Result<_>>()?;
                        ensure!(
                            slot_rows.len() >= count,
                            "{case} step rows {} < {count}",
                            slot_rows.len()
                        );
                        for row in slot_rows.iter().take(count) {
                            ensure!(row.len() == 1024, "{case} step row width {}", row.len());
                            rows[*speaker].push(row.clone());
                        }
                    }
                    base[*speaker] += count;
                }
            }
            let cells = cpu[case]["cells"]
                .as_object()
                .with_context(|| format!("{case} cells"))?;
            for (speaker, cell) in cells {
                let lane = speaker.parse::<usize>()?;
                let decisions = cell["decisions"].as_array().context("decisions")?;
                let gpu_decisions = gpu[case]["cells"][speaker]["decisions"]
                    .as_array()
                    .context("gpu decisions")?;
                ensure!(
                    decisions.len() == gpu_decisions.len() && !decisions.is_empty(),
                    "{case} speaker {speaker} decision counts"
                );
                let emits: Vec<bool> = decisions
                    .iter()
                    .map(|decision| decision["kind"].as_str() == Some("emit"))
                    .collect();
                let tokens: Vec<u32> = decisions
                    .iter()
                    .map(|decision| decision["token"].as_u64().unwrap_or(u64::MAX) as u32)
                    .collect();
                let reference: Vec<Vec<f32>> = decisions
                    .iter()
                    .map(|decision| f32_values(&decision["logits"]))
                    .collect::<Result<_>>()?;
                let gpu_logits: Vec<Vec<f32>> = gpu_decisions
                    .iter()
                    .map(|decision| f32_values(&decision["logits"]))
                    .collect::<Result<_>>()?;
                for (index, decision) in decisions.iter().enumerate() {
                    ensure!(
                        gpu_decisions[index]["row"].as_u64() == decision["row"].as_u64()
                            && gpu_decisions[index]["kind"] == decision["kind"]
                            && gpu_decisions[index]["token"] == decision["token"],
                        "{case} speaker {speaker} decision {index} arms disagree"
                    );
                    let (arm_pair, _) = crate::verify::max_abs_rmse(
                        &format!("{case}.speaker{speaker}.d{index}.arms"),
                        &reference[index],
                        &gpu_logits[index],
                    )?;
                    pair = pair.max(arm_pair);
                }
                let decision_rows: Vec<&[f32]> = decisions
                    .iter()
                    .map(|decision| {
                        let row = decision["row"].as_u64().unwrap_or(u64::MAX) as usize;
                        rows[lane][row].as_slice()
                    })
                    .collect();
                let mut dstream = model.decode_stream()?;
                let candidate = model.decode_teacher_forced(
                    &mut dstream,
                    0,
                    &decision_rows,
                    &emits,
                    &tokens,
                )?;
                ensure!(candidate.len() == reference.len(), "candidate decisions");
                for (index, logits) in candidate.iter().enumerate() {
                    let (diff, _) = crate::verify::max_abs_rmse(
                        &format!("{case}.speaker{speaker}.d{index}"),
                        logits,
                        &reference[index],
                    )?;
                    if diff > worst {
                        worst = diff;
                        worst_where = format!("{case} speaker {speaker} decision {index}");
                    }
                    // Ruling 2026-11-13T15:38:10Z: argmax equality is
                    // required at every decision whose reference margin
                    // exceeds 2 x tau.
                    let (_, margin) = crate::verify::top_two(
                        &format!("{case}.speaker{speaker}.d{index}.margin"),
                        &reference[index],
                    )?;
                    if margin > f64::from(2.0 * TAU) {
                        let argmax = logits
                            .iter()
                            .enumerate()
                            .max_by(|(_, a), (_, b)| a.total_cmp(b))
                            .map(|(index, _)| index)
                            .unwrap_or(usize::MAX);
                        let reference_argmax = reference[index]
                            .iter()
                            .enumerate()
                            .max_by(|(_, a), (_, b)| a.total_cmp(b))
                            .map(|(index, _)| index)
                            .unwrap_or(usize::MAX);
                        ensure!(
                            argmax == reference_argmax,
                            "{case} speaker {speaker} decision {index} argmax {argmax} != {reference_argmax} at margin {margin:.3e}"
                        );
                    }
                }
            }
        }
        ensure!(
            pair * 2.0 <= f64::from(TAU),
            "arm pair {pair:.3e} exceeds half the frozen tau"
        );
        ensure!(
            worst <= f64::from(TAU),
            "teacher-forced logits diff {worst:.3e} > tau {TAU:.3e} at {worst_where}"
        );
        // Slot-carry control (ruling 2026-11-13T15:38:10Z): feeding the
        // other speaker's token history with this lane's rows - the
        // logits a slot-keyed carry would produce at the rotation - must
        // differ from the reference beyond tau somewhere.
        let mut control_diff = 0.0f64;
        let mut control_where = String::new();
        for case in ["masked/arrival", "kernel/arrival"] {
            let speakers: Vec<usize> = cpu[case]["cells"]
                .as_object()
                .context("cells")?
                .keys()
                .filter_map(|key| key.parse::<usize>().ok())
                .collect();
            ensure!(speakers.len() >= 2, "{case} control needs two speakers");
            type LaneHistory = (Vec<Vec<f32>>, Vec<bool>, Vec<u32>);
            let history = |lane: usize| -> Result<LaneHistory> {
                let decisions = cpu[case]["cells"][lane.to_string()]["decisions"]
                    .as_array()
                    .context("decisions")?;
                Ok((
                    decisions
                        .iter()
                        .map(|decision| f32_values(&decision["logits"]))
                        .collect::<Result<_>>()?,
                    decisions
                        .iter()
                        .map(|decision| decision["kind"].as_str() == Some("emit"))
                        .collect(),
                    decisions
                        .iter()
                        .map(|decision| decision["token"].as_u64().unwrap_or(u64::MAX) as u32)
                        .collect(),
                ))
            };
            let (this_reference, _, this_tokens) = history(speakers[0])?;
            let (other_reference, other_emits, other_tokens) = history(speakers[1])?;
            let count = this_reference.len().min(other_reference.len());
            let steps = cpu[case]["stream"]["steps"]
                .as_array()
                .with_context(|| format!("{case} steps"))?;
            let mut rows: Vec<Vec<f32>> = Vec::new();
            for step in steps {
                let active = active_of(step)?;
                let lens: Vec<usize> = step["encoded_len"]
                    .as_array()
                    .context("encoded_len")?
                    .iter()
                    .map(|value| value.as_u64().unwrap_or(u64::MAX) as usize)
                    .collect();
                let block = step.get("encoded_rows");
                if let Some(block) = block.and_then(Value::as_array) {
                    for (slot, speaker) in active.iter().enumerate() {
                        if *speaker != speakers[0] {
                            continue;
                        }
                        let count_rows = lens.get(slot).copied().unwrap_or(0);
                        let slot_rows: Vec<Vec<f32>> = block[slot]
                            .as_array()
                            .context("slot rows")?
                            .iter()
                            .map(f32_values)
                            .collect::<Result<_>>()?;
                        for row in slot_rows.iter().take(count_rows) {
                            rows.push(row.clone());
                        }
                    }
                }
            }
            let decision_rows: Vec<&[f32]> =
                cpu[case]["cells"][speakers[0].to_string()]["decisions"]
                    .as_array()
                    .context("decisions")?
                    .iter()
                    .map(|decision| {
                        let row = decision["row"].as_u64().unwrap_or(u64::MAX) as usize;
                        rows[row].as_slice()
                    })
                    .collect();
            let control_rows: Vec<&[f32]> = decision_rows[..count].to_vec();
            let mut dstream = model.decode_stream()?;
            let control = model.decode_teacher_forced(
                &mut dstream,
                0,
                &control_rows,
                &other_emits[..count],
                &other_tokens[..count],
            )?;
            for index in 0..count {
                let (diff, _) = crate::verify::max_abs_rmse(
                    &format!("{case}.control.d{index}"),
                    &control[index],
                    &this_reference[index],
                )?;
                if diff > control_diff {
                    control_diff = diff;
                    control_where = format!("{case} decision {index}");
                }
            }
            let _ = this_tokens;
        }
        ensure!(
            control_diff > f64::from(TAU),
            "slot-carry control diff {control_diff:.3e} <= tau {TAU:.3e} at {control_where}"
        );
        println!(
            "PASS multitalker_rnnt_logits arm_pair={pair:.3e} worst={worst:.3e} tau={TAU:.3e} slot_carry={control_diff:.3e}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU + published archive; set FF_MULTITALKER_NEMO, FF_N6E_INPUTS"]
    fn multitalker_decode_is_lane_invariant() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let inputs_root = std::env::var("FF_N6E_INPUTS").context("FF_N6E_INPUTS")?;
        let device = Device::new(0)?;
        let model = Multitalker::load(Path::new(&nemo), &device)?;
        let root = Path::new(&inputs_root);
        let clip = std::env::var("FF_N6E_ROWS_CLIP").unwrap_or_else(|_| "arrival".into());
        let (wave, diar) = if clip == "meeting" {
            let wave = read_wave(&root.join("meeting.wav"))?;
            let features = model.features(&wave)?;
            let frames = features.len() / 128 + 28;
            (wave, gt_masks(root, frames)?)
        } else {
            let wave = read_wave(&root.join("arrival-swap.wav"))?;
            let frames = feature_frames(&model, &wave);
            let base = gt_masks(root, frames)?;
            (wave, rotate_masks(&base, frames))
        };
        let features = model.features(&wave)?;
        let frames = features.len() / 128 + 28;
        // Masked mode: the per-lane path depends only on the lane's own mask,
        // so speaker 1 decodes identically alone (1 lane) and stacked (4
        // lanes). Kernel mode is excluded: its bg mask is the OR of the other
        // lanes, which a lone run cannot reproduce.
        let stacked = {
            let mut session = model.stream(features.clone(), diar.clone(), true, 4, true)?;
            let mut stream = model.encoder.multitalker_stream(4)?;
            let mut dstream = model.decode_stream()?;
            while let Some(step) = model.stream_step(&mut session, &mut stream)? {
                model.decode_step(&mut session, &mut dstream, &step)?;
            }
            session.hypotheses[1].tokens.clone()
        };
        let alone = {
            let mut solo = vec![0.0f32; frames];
            for frame in 0..frames {
                solo[frame] = diar[1 + frame * 4];
            }
            let mut session = model.stream(features.clone(), solo, true, 1, true)?;
            let mut stream = model.encoder.multitalker_stream(1)?;
            let mut dstream = model.decode_stream()?;
            while let Some(step) = model.stream_step(&mut session, &mut stream)? {
                model.decode_step(&mut session, &mut dstream, &step)?;
            }
            session.hypotheses[0].tokens.clone()
        };
        ensure!(
            stacked == alone,
            "speaker 1 decode differs alone ({} tokens) vs stacked ({} tokens)",
            alone.len(),
            stacked.len()
        );
        println!(
            "PASS multitalker_decode_lane_invariant tokens={} bit_identical=true",
            stacked.len()
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU + published archive; set FF_MULTITALKER_NEMO"]
    fn multitalker_lane_stack_is_batch_invariant() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let device = Device::new(0)?;
        let model = Multitalker::load(Path::new(&nemo), &device)?;
        let features = model.features(&synth_signal())?;
        let frames = features.len() / 128;
        let diar = synth_masks(frames + 28);
        // bg is the OR of the OTHER lanes' activity, so an invariance pair
        // must keep every lane's semantic inputs equal while varying only the
        // stack: alone vs stacked-with-silent (bg 0), 2-lane vs 4-lane with a
        // silent tail (bg 0), 2-lane vs 4-lane with the same content
        // everywhere (bg = the content's activity).
        let run = |content: usize, lanes: u32, silent_tail: bool| -> Result<Vec<Vec<f32>>> {
            let mut lane_masks = vec![0.0f32; frames * lanes as usize];
            for index in 0..lanes as usize {
                if silent_tail && index > 0 {
                    continue;
                }
                for frame in 0..frames {
                    lane_masks[index + frame * lanes as usize] = diar[content + frame * 4];
                }
            }
            let mut session = model.stream(features.clone(), lane_masks, false, lanes, false)?;
            let mut stream = model.encoder.multitalker_stream(lanes)?;
            let mut rows = Vec::new();
            while let Some(step) = model.stream_step(&mut session, &mut stream)? {
                rows.push(step.rows);
            }
            ensure!(
                session.steps_taken() == 3,
                "steps {}",
                session.steps_taken()
            );
            Ok(rows)
        };
        let four_silent = run(0, 4, true)?;
        let four_silent2 = run(2, 4, true)?;
        let four_content = run(0, 4, false)?;
        let alone0 = run(0, 1, false)?;
        let alone2 = run(2, 1, false)?;
        let two_silent = run(0, 2, true)?;
        let two_content = run(0, 2, false)?;
        for (alone, stacked, tag) in [
            (&alone0, &four_silent, "alone0_vs_silent4"),
            (&alone2, &four_silent2, "alone2_vs_silent4"),
            (&two_silent, &four_silent, "silent2_vs_silent4"),
            (&two_content, &four_content, "content2_vs_content4"),
        ] {
            for (step, (stacked_rows, alone_rows)) in stacked.iter().zip(alone).enumerate() {
                let hidden = 1024;
                let out_rows = alone_rows.len() / hidden;
                for row in 0..out_rows * hidden {
                    ensure!(
                        alone_rows[row].to_bits() == stacked_rows[row].to_bits(),
                        "pair {tag} step {step} row {row} differs"
                    );
                }
            }
        }
        println!("PASS multitalker_lane_invariant pairs=4 bit_identical=true");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;

    #[test]
    #[ignore = "published multitalker-parakeet-streaming-0.6b-v1 archive; set FF_MULTITALKER_NEMO"]
    fn multitalker_loads_every_published_tensor() -> Result<()> {
        let path = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let device = Device::new(0)?;
        let model = Multitalker::load(Path::new(&path), &device)?;
        ensure!(
            model.spec.n_layers == 24 && model.spec.vocab_size == 1024 && model.blank() == 1024,
            "multitalker loaded model shape"
        );
        let _ = model.decode_stream()?;
        println!(
            "PASS multitalker_load blocks=24 vocab=1024 blank=1024 speaker_kernels=layer0 rnnt=embed1025+lstm2x640+joint1025"
        );
        Ok(())
    }
}

#[cfg(test)]
mod trace_tests {
    use super::gate_tests::synth_signal;
    use super::*;
    use anyhow::Context;
    use serde_json::Value;

    /// Walks the per-layer outputs of synth3 step 0 against the reference layer
    /// cells and names the first layer that departs.
    #[test]
    #[ignore = "GPU + published archive + layer cells; set FF_MULTITALKER_NEMO, FF_N6E_FROZEN, FF_N6E_INPUTS"]
    fn multitalker_layer_bisection_names_the_first_diverging_layer() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let frozen = std::env::var("FF_N6E_FROZEN").context("FF_N6E_FROZEN")?;
        let device = Device::new(0)?;
        let model = Multitalker::load(Path::new(&nemo), &device)?;
        let cells: Value = serde_json::from_str(&std::fs::read_to_string(
            Path::new(&frozen).join("frozen-cells-4090a1-fp32-kfix.json"),
        )?)?;
        let layers: Value = serde_json::from_str(&std::fs::read_to_string(
            Path::new(&frozen).join("layer-cells-cpu.json"),
        )?)?;
        let mask_values: Vec<f32> = cells["synth3/masks"]
            .as_array()
            .context("synth masks")?
            .iter()
            .map(|v| Ok(v.as_f64().context("mask")? as f32))
            .collect::<Result<_>>()?;
        let features = model.features(&synth_signal())?;
        let mut session = model.stream(features, mask_values, false, 4, false)?;
        let mut stream = model.encoder.multitalker_stream(4)?;
        let step = model
            .stream_step(&mut session, &mut stream)?
            .context("step")?;
        let reference = &layers["kernel/step0"]["layers"];
        let mut named = None;
        for index in 0..24 {
            let ours = &stream.trace[index + 1];
            let theirs: Vec<f32> = {
                let capture = reference[str::to_string(&index.to_string())]
                    .as_array()
                    .context("layer capture")?
                    .last()
                    .context("layer output")?;
                let mut flat = Vec::new();
                fn flatten(value: &Value, out: &mut Vec<f32>) {
                    match value {
                        Value::Array(items) => items.iter().for_each(|item| flatten(item, out)),
                        Value::Number(number) => {
                            out.push(number.as_f64().unwrap_or(f64::NAN) as f32)
                        }
                        _ => out.push(f32::NAN),
                    }
                }
                flatten(capture, &mut flat);
                flat
            };
            let (diff, _) =
                crate::verify::max_abs_rmse(&format!("multitalker.layer.{index}"), ours, &theirs)?;
            println!("LAYER {index:02} maxdiff {diff:.3e}");
            if diff > 1.0 && named.is_none() {
                named = Some((index, diff));
            }
        }
        let _ = step;
        match named {
            Some((index, diff)) => println!("FIRST_DIVERGING layer {index} diff {diff:.3e}"),
            None => println!("FIRST_DIVERGING none"),
        }
        Ok(())
    }
}

#[cfg(test)]
mod inject_tests {
    use super::*;
    use anyhow::Context;
    use serde_json::Value;

    fn flatten(value: &Value, out: &mut Vec<f32>) {
        match value {
            Value::Array(items) => items.iter().for_each(|item| flatten(item, out)),
            Value::Number(number) => out.push(number.as_f64().unwrap_or(f64::NAN) as f32),
            _ => out.push(f32::NAN),
        }
    }

    /// Common-input per-layer bisection: inject the 4090 reference's captured
    /// layer input into our layer step (fresh step-0 session, no caches) and
    /// compare the output against the captured one.
    #[test]
    #[ignore = "GPU + published archive + 4090 layer cells; set FF_MULTITALKER_NEMO, FF_N6E_FROZEN"]
    fn multitalker_common_input_layers() -> Result<()> {
        let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
        let frozen = std::env::var("FF_N6E_FROZEN").context("FF_N6E_FROZEN")?;
        let device = Device::new(0)?;
        let model = Multitalker::load(Path::new(&nemo), &device)?;
        let cells: Value = serde_json::from_str(&std::fs::read_to_string(
            Path::new(&frozen).join("layer-cells-4090-fp32.json"),
        )?)?;
        let layers = cells["kernel/step0"]["layers"]
            .as_object()
            .context("layers")?;
        for index in 0..24 {
            let entry = layers
                .get(&index.to_string())
                .with_context(|| format!("layer {index} capture"))?;
            let mut input = Vec::new();
            flatten(entry.get("in").context("layer input")?, &mut input);
            let mut expected = Vec::new();
            flatten(entry.get("out").context("layer output")?, &mut expected);
            ensure!(
                input.len() == 4 * 14 * 1024 && expected.len() == input.len(),
                "layer {index} capture shape {} vs {}",
                input.len(),
                expected.len()
            );
            let mut session = model.encoder.multitalker_stream(4)?;
            let input_dev = model.encoder.stream.clone_htod(&input)?;
            let output = model
                .encoder
                .multitalker_inject_layer(index, &input_dev, &mut session)?;
            let ours = model.encoder.stream.clone_dtoh(&output)?;
            let (diff, _) = crate::verify::max_abs_rmse(
                &format!("multitalker.common.{index}"),
                &ours,
                &expected,
            )?;
            println!("COMMON_INPUT layer {index:02} maxdiff {diff:.3e}");
            if index == 0 {
                let submodules = cells["kernel/step0"]["layer0_submodules"]
                    .as_object()
                    .context("submodules")?;
                for name in ["(0, 'feed_forward1')", "(0, 'self_attn')", "(0, 'conv')"] {
                    let Some(entry) = submodules.get(name) else {
                        continue;
                    };
                    let mut input = Vec::new();
                    flatten(entry.get("in").context("submodule in")?, &mut input);
                    let mut want = Vec::new();
                    flatten(entry.get("out").context("submodule out")?, &mut want);
                    let input_dev = model.encoder.stream.clone_htod(&input)?;
                    let mut probe_session = model.encoder.multitalker_stream(4)?;
                    let output = match name {
                        "(0, 'feed_forward1')" => {
                            model.encoder.multitalker_inject_ff1(0, &input_dev)?
                        }
                        "(0, 'self_attn')" => model.encoder.multitalker_inject_attn(
                            0,
                            &input_dev,
                            &mut probe_session,
                        )?,
                        _ => model.encoder.multitalker_inject_conv(
                            0,
                            &input_dev,
                            &mut probe_session,
                        )?,
                    };
                    let ours = model.encoder.stream.clone_dtoh(&output)?;
                    let (mut diff, mut scale) = (0.0f32, 0.0f32);
                    for (x, y) in ours.iter().zip(&want) {
                        diff = diff.max((x - y).abs());
                        scale = scale.max(y.abs());
                    }
                    println!("SUBMODULE {name} maxdiff {diff:.3e} scale {scale:.3e}");
                }
            }
        }
        Ok(())
    }
}
