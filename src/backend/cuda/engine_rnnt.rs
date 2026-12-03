//! Shared RNNT prediction, joint evaluation and greedy row decode.

use anyhow::{Context, Result, ensure};
use cudarc::driver::PushKernelArg;

use super::engine_parakeet::{Linear, ParakeetEncoder};
use super::ops::flat;
use super::top2::Top2Rows;
use crate::backend::gpu::CudaSlice;

pub(crate) struct RnntConfig {
    pub(crate) prediction_hidden: usize,
    pub(crate) layers: usize,
    pub(crate) vocab: usize,
    pub(crate) blank: usize,
    pub(crate) max_symbols: usize,
    pub(crate) lanes: usize,
    pub(crate) stride: usize,
}

pub(crate) struct RnntLayer {
    pub(crate) input: Linear,
    pub(crate) recurrent: Linear,
    pub(crate) bias_ih: CudaSlice<f32>,
    pub(crate) bias_hh: CudaSlice<f32>,
}

pub(crate) struct RnntDecoder {
    pub(crate) config: RnntConfig,
    pub(crate) embedding: CudaSlice<f32>,
    pub(crate) layers: Vec<RnntLayer>,
    pub(crate) pred_projection: Linear,
    pub(crate) enc_projection: Linear,
    pub(crate) joint_head: Linear,
}

struct LayerState {
    hidden: CudaSlice<f32>,
    cell: CudaSlice<f32>,
    input_gates: CudaSlice<f32>,
    recurrent_gates: CudaSlice<f32>,
}

pub struct RnntDecodeStream {
    embed_input: CudaSlice<f32>,
    layers: Vec<LayerState>,
    prediction: CudaSlice<f32>,
    joint_frame: CudaSlice<f32>,
    joint_sum: CudaSlice<f32>,
    joint_activated: CudaSlice<f32>,
    joint_logits: CudaSlice<f32>,
    top2: Top2Rows,
}

#[cfg(test)]
impl RnntDecodeStream {
    pub(crate) fn joint_bytes(&self) -> usize {
        self.joint_logits.len() * 4
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        let mut elements = self.embed_input.len()
            + self.prediction.len()
            + self.joint_frame.len()
            + self.joint_sum.len()
            + self.joint_activated.len()
            + self.joint_logits.len();
        for layer in &self.layers {
            elements += layer.hidden.len()
                + layer.cell.len()
                + layer.input_gates.len()
                + layer.recurrent_gates.len();
        }
        elements * 4 + self.top2.slots() * size_of::<[u32; 2]>()
    }
}

#[derive(Default)]
pub struct RnntHypothesis {
    pub tokens: Vec<u32>,
    pub margins: Vec<f32>,
    pub emitted: Vec<bool>,
    pub timestamps: Vec<u32>,
    initialized: bool,
}

fn joint_sum(
    encoder: &ParakeetEncoder,
    projected: &CudaSlice<f32>,
    offsets: &[usize],
    hidden: usize,
    prediction: &CudaSlice<f32>,
    frame: &mut CudaSlice<f32>,
    sum: &mut CudaSlice<f32>,
) -> Result<()> {
    let count = sum.len();
    ensure!(
        count > 0
            && hidden.checked_mul(offsets.len()) == Some(count)
            && prediction.len() == count
            && frame.len() == count,
        "RNNT joint buffer extent"
    );
    let last = projected
        .len()
        .checked_sub(hidden)
        .context("RNNT projected row extent")?;
    ensure!(
        offsets.iter().all(|&start| start <= last),
        "RNNT joint row offset"
    );
    let stream = &encoder.stream;
    let delta = if let [start] = offsets {
        projected.slice(*start..*start + hidden)
    } else {
        for (lane, &start) in offsets.iter().enumerate() {
            stream.memcpy_dtod(
                &projected.slice(start..start + hidden),
                &mut frame.slice_mut(lane * hidden..(lane + 1) * hidden),
            )?;
        }
        frame.as_view()
    };
    unsafe {
        stream
            .launch_builder(&encoder.ops.residual)
            .arg(prediction)
            .arg(&delta)
            .arg(sum)
            .arg(&(count as u64))
            .arg(&1.0f32)
            .launch(flat(count))?;
    }
    Ok(())
}

impl RnntDecoder {
    pub(crate) fn blank(&self) -> u32 {
        self.config.blank as u32
    }

    pub fn decode_stream(&self, encoder: &ParakeetEncoder) -> Result<RnntDecodeStream> {
        let stream = &encoder.stream;
        let stride = self.config.stride;
        ensure!(
            self.config.lanes > 0 && stride >= self.config.lanes && stride <= 4,
            "RNNT lane/stride setup {}/{}",
            self.config.lanes,
            stride
        );
        let hidden = self.config.prediction_hidden;
        let gate = 4 * hidden;
        let mut layers = Vec::with_capacity(self.config.layers);
        for _ in 0..self.config.layers {
            layers.push(LayerState {
                hidden: stream.alloc_zeros(stride * hidden)?,
                cell: stream.alloc_zeros(stride * hidden)?,
                input_gates: stream.alloc_zeros(stride * gate)?,
                recurrent_gates: stream.alloc_zeros(stride * gate)?,
            });
        }
        Ok(RnntDecodeStream {
            embed_input: stream.alloc_zeros(stride * hidden)?,
            layers,
            prediction: stream.alloc_zeros(stride * hidden)?,
            joint_frame: stream.alloc_zeros(stride * hidden)?,
            joint_sum: stream.alloc_zeros(stride * hidden)?,
            joint_activated: stream.alloc_zeros(stride * hidden)?,
            joint_logits: stream.alloc_zeros(stride * self.config.vocab)?,
            top2: Top2Rows::new(stream, stride, self.config.vocab)?,
        })
    }

    pub(crate) fn predict_lane(
        &self,
        encoder: &ParakeetEncoder,
        dstream: &mut RnntDecodeStream,
        lane: usize,
        label: u32,
        initialized: &mut bool,
    ) -> Result<()> {
        let stream = &encoder.stream;
        let stride = self.config.stride;
        let hidden = self.config.prediction_hidden;
        ensure!(
            lane < stride,
            "prediction lane {lane} outside the {stride}-slot stride"
        );
        ensure!(
            (label as usize) < self.config.vocab,
            "RNNT label outside vocabulary"
        );
        if *initialized && label as usize == self.config.blank {
            return Ok(());
        }
        let start = label as usize * hidden;
        stream.memcpy_dtod(
            &self.embedding.slice(start..start + hidden),
            &mut dstream
                .embed_input
                .slice_mut(lane * hidden..(lane + 1) * hidden),
        )?;
        for index in 0..self.layers.len() {
            let (previous, rest) = dstream.layers.split_at_mut(index);
            let LayerState {
                hidden: state_hidden,
                cell: state_cell,
                input_gates,
                recurrent_gates,
            } = &mut rest[0];
            let input: &CudaSlice<f32> = if index == 0 {
                &dstream.embed_input
            } else {
                &previous[index - 1].hidden
            };
            let layer = &self.layers[index];
            encoder.lane_linear_into(
                input,
                stride as u32,
                stride as u32,
                &layer.input,
                input_gates,
            )?;
            encoder.lane_linear_into(
                state_hidden,
                stride as u32,
                stride as u32,
                &layer.recurrent,
                recurrent_gates,
            )?;
            unsafe {
                stream
                    .launch_builder(&encoder.ops.lstm)
                    .arg(&input_gates.slice(lane * 4 * hidden..(lane + 1) * 4 * hidden))
                    .arg(&recurrent_gates.slice(lane * 4 * hidden..(lane + 1) * 4 * hidden))
                    .arg(&layer.bias_ih)
                    .arg(&layer.bias_hh)
                    .arg(&state_cell.slice(lane * hidden..(lane + 1) * hidden))
                    .arg(&mut state_hidden.slice_mut(lane * hidden..(lane + 1) * hidden))
                    .arg(&(hidden as u32))
                    .launch(flat(hidden))?;
            }
        }
        let last = dstream
            .layers
            .last()
            .context("prediction LSTM stack empty")?;
        encoder.lane_linear_into(
            &last.hidden,
            stride as u32,
            stride as u32,
            &self.pred_projection,
            &mut dstream.prediction,
        )?;
        *initialized = true;
        Ok(())
    }

    pub(crate) fn joint_rows<'a>(
        &self,
        encoder: &ParakeetEncoder,
        dstream: &'a mut RnntDecodeStream,
        projected: &CudaSlice<f32>,
        row_offsets: &[usize; 4],
    ) -> Result<&'a CudaSlice<f32>> {
        let stride = self.config.stride;
        joint_sum(
            encoder,
            projected,
            &row_offsets[..stride],
            self.config.prediction_hidden,
            &dstream.prediction,
            &mut dstream.joint_frame,
            &mut dstream.joint_sum,
        )?;
        encoder.activate_into(
            &dstream.joint_sum,
            stride as u32,
            self.config.prediction_hidden as u32,
            0,
            &mut dstream.joint_activated,
        )?;
        encoder.lane_linear_into(
            &dstream.joint_activated,
            stride as u32,
            stride as u32,
            &self.joint_head,
            &mut dstream.joint_logits,
        )?;
        Ok(&dstream.joint_logits)
    }

    pub(crate) fn decode_rows(
        &self,
        encoder: &ParakeetEncoder,
        dstream: &mut RnntDecodeStream,
        projected: &CudaSlice<f32>,
        hypotheses: &mut [RnntHypothesis],
        active: &[usize],
        row_bases: &[usize; 4],
    ) -> Result<()> {
        let hidden = self.config.prediction_hidden;
        let stride = self.config.stride;
        ensure!(
            projected.len().is_multiple_of(stride * hidden),
            "RNNT projected row extent"
        );
        let out_rows = projected.len() / (stride * hidden);
        ensure!(out_rows > 0, "decode step with zero rows");
        ensure!(
            hypotheses.len() <= self.config.lanes,
            "RNNT lane count exceeds setup"
        );
        let mut cursor = [0usize; 4];
        let mut symbols = [0usize; 4];
        let mut live = [false; 4];
        for &lane in active {
            ensure!(lane < hypotheses.len(), "RNNT lane outside hypothesis set");
            live[lane] = true;
            let hypothesis = &mut hypotheses[lane];
            if !hypothesis.initialized {
                let mut initialized = hypothesis.initialized;
                self.predict_lane(encoder, dstream, lane, self.blank(), &mut initialized)?;
                hypothesis.initialized = initialized;
            }
        }
        while live.iter().any(|value| *value) {
            let mut row_offsets = [0usize; 4];
            for lane in 0..stride {
                let row = cursor[lane].min(out_rows - 1);
                row_offsets[lane] = (lane * out_rows + row) * hidden;
            }
            self.joint_rows(encoder, dstream, projected, &row_offsets)?;
            let mut choices = [[0u32; 2]; 4];
            dstream.top2.read(
                &encoder.stream,
                &dstream.joint_logits,
                f32::MAX,
                &mut choices[..stride],
            )?;
            for &lane in active {
                ensure!(
                    !live[lane] || (choices[lane][0] as usize) < self.config.vocab,
                    "nonfinite RNN-T joint logits in lane {lane}"
                );
            }
            for &lane in active {
                if !live[lane] {
                    continue;
                }
                let [label, margin] = choices[lane];
                let margin = f32::from_bits(margin);
                let hypothesis = &mut hypotheses[lane];
                hypothesis.margins.push(margin);
                hypothesis.emitted.push(label != self.blank());
                if label == self.blank() {
                    cursor[lane] += 1;
                    symbols[lane] = 0;
                } else {
                    hypothesis.tokens.push(label);
                    hypothesis
                        .timestamps
                        .push((row_bases[lane] + cursor[lane]) as u32);
                    symbols[lane] += 1;
                    let mut initialized = hypothesis.initialized;
                    self.predict_lane(encoder, dstream, lane, label, &mut initialized)?;
                    hypothesis.initialized = initialized;
                    if symbols[lane] >= self.config.max_symbols {
                        cursor[lane] += 1;
                        symbols[lane] = 0;
                    }
                }
                if cursor[lane] >= out_rows {
                    live[lane] = false;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cuda::{Device, profile::Range};
    use std::path::Path;

    #[test]
    #[ignore = "requires CUDA and the published Nemotron ASR encoder"]
    fn joint_rows_match_copy_reference() -> Result<()> {
        let device = Device::new(0)?;
        let encoder = ParakeetEncoder::load_nemotron(
            Path::new(&std::env::var("FF_NEMOTRON_MODEL")?),
            &device,
        )?;
        let stream = &encoder.stream;
        let hidden = 640;
        let width = 17;
        let pattern = |i: usize, prime: usize| ((i % prime) as f32 - (prime / 2) as f32) / 32.0;
        let rows: Vec<_> = (0..5 * hidden)
            .map(|i| {
                if i % hidden == 0 {
                    -0.0
                } else {
                    pattern(i, 251)
                }
            })
            .collect();
        let projected = stream.clone_htod(&rows)?;
        let head = Linear {
            weight: stream.clone_htod(
                &(0..width * hidden)
                    .map(|i| pattern(i, 257))
                    .collect::<Vec<_>>(),
            )?,
            bias: None,
            input: hidden as u32,
            output: width as u32,
        };
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for stride in [1, 4] {
            let prediction: Vec<_> = (0..stride * hidden)
                .map(|i| {
                    if i % hidden == 0 {
                        -0.0
                    } else {
                        pattern(i, 239)
                    }
                })
                .collect();
            let pred = stream.clone_htod(&prediction)?;
            let n = prediction.len();
            let mut frame = stream.alloc_zeros(n)?;
            let mut sum = stream.alloc_zeros(n)?;
            let mut act = stream.alloc_zeros(n)?;
            let mut logits = stream.alloc_zeros(stride * width)?;
            let mut top2 = Top2Rows::new(stream, stride, width)?;
            let poison = vec![f32::NAN; n];
            for order in [[0, 3, 1, 3], [4, 0, 4, 2]] {
                let offsets = order.map(|row| row * hidden);
                let offsets = &offsets[..stride];
                let mut reference = None;
                for copy in [true, false] {
                    stream.memcpy_htod(&poison, &mut frame)?;
                    stream.memcpy_htod(&poison, &mut sum)?;
                    stream.memcpy_htod(&poison, &mut act)?;
                    stream.memcpy_htod(&vec![f32::NAN; logits.len()], &mut logits)?;
                    {
                        let name = match (copy, stride) {
                            (true, 1) => c"rnnt.copy.one",
                            (false, 1) => c"rnnt.direct.one",
                            (true, _) => c"rnnt.copy.four",
                            (false, _) => c"rnnt.direct.four",
                        };
                        let _range = Range::new(true, name);
                        if copy {
                            for (lane, &start) in offsets.iter().enumerate() {
                                stream.memcpy_dtod(
                                    &projected.slice(start..start + hidden),
                                    &mut frame.slice_mut(lane * hidden..(lane + 1) * hidden),
                                )?;
                            }
                            stream.memcpy_dtod(&pred, &mut sum)?;
                            encoder.residual(&mut sum, &frame, 1.0)?;
                        } else {
                            joint_sum(
                                &encoder, &projected, offsets, hidden, &pred, &mut frame, &mut sum,
                            )?;
                        }
                    }
                    encoder.activate_into(&sum, stride as u32, hidden as u32, 0, &mut act)?;
                    encoder.lane_linear_into(
                        &act,
                        stride as u32,
                        stride as u32,
                        &head,
                        &mut logits,
                    )?;
                    let mut choices = vec![[0u32; 2]; stride];
                    top2.read(stream, &logits, f32::MAX, &mut choices)?;
                    let sums = stream.clone_dtoh(&sum)?;
                    assert_eq!(sums[0].to_bits(), (-0.0f32).to_bits());
                    let result = (
                        bits(sums),
                        bits(stream.clone_dtoh(&act)?),
                        bits(stream.clone_dtoh(&logits)?),
                        choices,
                    );
                    if copy {
                        reference = Some(result);
                    } else {
                        assert_eq!(Some(result), reference);
                    }
                }
                let mut shifted = offsets.to_vec();
                shifted[0] = ((order[0] + 1) % 5) * hidden;
                joint_sum(
                    &encoder, &projected, &shifted, hidden, &pred, &mut frame, &mut sum,
                )?;
                assert_ne!(bits(stream.clone_dtoh(&sum)?), reference.unwrap().0);
                assert_eq!(bits(stream.clone_dtoh(&pred)?), bits(prediction.clone()));
                assert_eq!(bits(stream.clone_dtoh(&projected)?), bits(rows.clone()));
            }
            let mut bad = vec![0; stride];
            bad[stride - 1] = usize::MAX;
            assert!(
                joint_sum(
                    &encoder, &projected, &bad, hidden, &pred, &mut frame, &mut sum
                )
                .is_err()
            );
        }
        Ok(())
    }
}
