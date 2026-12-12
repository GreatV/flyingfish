//! Nemotron 3.5 ASR prompt conditioning and RNNT transcription.

use crate::format::checkpoint::MappedCheckpoint;
use crate::media::audio::LogMel;
use crate::models::nemotron::NemotronSpec;
use anyhow::{Context, Result, ensure};
use cudarc::driver::PushKernelArg;
use std::{path::Path, sync::Arc};

use crate::backend::cuda::Device;
use crate::backend::cuda::engine::models::parakeet::Linear;
use crate::backend::cuda::engine::models::parakeet::ParakeetEncoder;
use crate::backend::cuda::engine::models::parakeet::linear;
use crate::backend::cuda::engine::models::parakeet::tensor;
use crate::backend::cuda::engine::models::rnnt::RnntConfig;
use crate::backend::cuda::engine::models::rnnt::RnntDecodeStream;
use crate::backend::cuda::engine::models::rnnt::RnntDecoder;
use crate::backend::cuda::engine::models::rnnt::RnntHypothesis;
use crate::backend::cuda::engine::models::rnnt::RnntLayer;
use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream};

pub(crate) struct Nemotron {
    encoder: ParakeetEncoder,
    frontend: LogMel,
    spec: NemotronSpec,
    prompt: CudaSlice<f32>,
    concat_prompt: CudaFunction,
    prompt_up: Linear,
    prompt_down: Linear,
    rnnt: RnntDecoder,
}

struct PromptProjection {
    packed: CudaSlice<f32>,
    up: CudaSlice<f32>,
    activated: CudaSlice<f32>,
    conditioned: CudaSlice<f32>,
    projected: CudaSlice<f32>,
}

fn load_rnnt(
    checkpoint: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    spec: &NemotronSpec,
) -> Result<RnntDecoder> {
    let hidden = spec.decoder_hidden as usize;
    let vocab = spec.vocab as usize;
    let gate = 4 * hidden;
    let embedding = tensor(
        checkpoint,
        stream,
        "decoder.embedding.weight",
        &[vocab, hidden],
    )?;
    let mut layers = Vec::with_capacity(spec.decoder_layers as usize);
    for index in 0..spec.decoder_layers as usize {
        let gate_linear = |suffix: &str| -> Result<Linear> {
            Ok(Linear {
                weight: tensor(
                    checkpoint,
                    stream,
                    &format!("decoder.lstm.{suffix}_l{index}"),
                    &[gate, hidden],
                )?,
                bias: None,
                output: gate as u32,
                input: spec.decoder_hidden,
            })
        };
        layers.push(RnntLayer {
            input: gate_linear("weight_ih")?,
            recurrent: gate_linear("weight_hh")?,
            bias_ih: tensor(
                checkpoint,
                stream,
                &format!("decoder.lstm.bias_ih_l{index}"),
                &[gate],
            )?,
            bias_hh: tensor(
                checkpoint,
                stream,
                &format!("decoder.lstm.bias_hh_l{index}"),
                &[gate],
            )?,
        });
    }
    Ok(RnntDecoder {
        config: RnntConfig {
            prediction_hidden: hidden,
            layers: spec.decoder_layers as usize,
            vocab,
            blank: spec.blank as usize,
            max_symbols: spec.max_symbols as usize,
            lanes: 1,
            stride: 1,
        },
        embedding,
        layers,
        pred_projection: linear(
            checkpoint,
            stream,
            "decoder.decoder_projector",
            spec.decoder_hidden,
            spec.decoder_hidden,
            true,
        )?,
        enc_projection: linear(
            checkpoint,
            stream,
            "encoder_projector",
            spec.decoder_hidden,
            spec.hidden,
            true,
        )?,
        joint_head: linear(
            checkpoint,
            stream,
            "joint.head",
            spec.vocab,
            spec.decoder_hidden,
            true,
        )?,
    })
}

impl Nemotron {
    pub(crate) fn load(directory: &Path, device: &Device) -> Result<Self> {
        let spec = NemotronSpec::read(directory)?;
        let encoder = ParakeetEncoder::load_nemotron(directory, device)?;
        let checkpoint = MappedCheckpoint::open(directory)?;
        let stream = Arc::clone(&encoder.stream);
        let frontend = LogMel::new(spec.mel)?;
        let prompt_up = linear(
            &checkpoint,
            &stream,
            "prompt_projector.linear_1",
            spec.prompt_intermediate,
            spec.hidden + spec.prompts,
            true,
        )?;
        let prompt_down = linear(
            &checkpoint,
            &stream,
            "prompt_projector.linear_2",
            spec.hidden,
            spec.prompt_intermediate,
            true,
        )?;
        let mut one_hot = vec![0.0f32; spec.prompts as usize];
        *one_hot
            .get_mut(spec.default_prompt as usize)
            .context("Nemotron prompt index")? = 1.0;
        let prompt = stream.clone_htod(&one_hot)?;
        let concat_prompt = crate::backend::cuda::cubin::module(&device.ctx, "vision_ops")?
            .load_function("concat_rows_broadcast_f32")?;
        let rnnt = load_rnnt(&checkpoint, &stream, &spec)?;
        stream.synchronize()?;
        Ok(Self {
            encoder,
            frontend,
            spec,
            prompt,
            concat_prompt,
            prompt_up,
            prompt_down,
            rnnt,
        })
    }

    fn packed_len(&self, rows: &CudaSlice<f32>, count: usize) -> Result<usize> {
        let width = self.spec.hidden as usize;
        ensure!(
            count > 0 && rows.len().is_multiple_of(width) && count <= rows.len() / width,
            "Nemotron encoder row extent"
        );
        count
            .checked_mul(width + self.prompt.len())
            .context("Nemotron prompt extent overflow")
    }

    fn pack_rows_into(
        &self,
        rows: &CudaSlice<f32>,
        count: u32,
        packed: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let elements = self.packed_len(rows, count as usize)?;
        ensure!(packed.len() == elements, "Nemotron packed row extent");
        let stream = &self.encoder.stream;
        unsafe {
            stream
                .launch_builder(&self.concat_prompt)
                .arg(rows)
                .arg(&self.prompt)
                .arg(packed)
                .arg(&count)
                .arg(&self.spec.hidden)
                .arg(&self.spec.prompts)
                .launch(crate::backend::cuda::ops::common::flat(elements))?;
        }
        Ok(())
    }

    fn pack_rows(&self, rows: &CudaSlice<f32>, count: usize) -> Result<CudaSlice<f32>> {
        let count_u32 = u32::try_from(count)?;
        let mut packed = self
            .encoder
            .stream
            .alloc_zeros(self.packed_len(rows, count)?)?;
        self.pack_rows_into(rows, count_u32, &mut packed)?;
        Ok(packed)
    }

    fn project_rows(&self, rows: &CudaSlice<f32>, count: usize) -> Result<PromptProjection> {
        let device_input = self.pack_rows(rows, count)?;
        let stream = &self.encoder.stream;
        let up = self
            .encoder
            .linear(&device_input, u32::try_from(count)?, &self.prompt_up)?;
        let intermediate = self.spec.prompt_intermediate as usize;
        let mut activated = stream.alloc_zeros(count * intermediate)?;
        self.encoder.activate_into(
            &up,
            u32::try_from(count)?,
            self.spec.prompt_intermediate,
            0,
            &mut activated,
        )?;
        let conditioned =
            self.encoder
                .linear(&activated, u32::try_from(count)?, &self.prompt_down)?;
        let projected = self.encoder.linear(
            &conditioned,
            u32::try_from(count)?,
            &self.rnnt.enc_projection,
        )?;
        Ok(PromptProjection {
            packed: device_input,
            up,
            activated,
            conditioned,
            projected,
        })
    }

    fn refill_projection(
        &self,
        rows: &CudaSlice<f32>,
        count: u32,
        buffers: &mut PromptProjection,
    ) -> Result<()> {
        self.pack_rows_into(rows, count, &mut buffers.packed)?;
        self.encoder
            .linear_into(&buffers.packed, count, &self.prompt_up, &mut buffers.up)?;
        self.encoder.activate_into(
            &buffers.up,
            count,
            self.spec.prompt_intermediate,
            0,
            &mut buffers.activated,
        )?;
        self.encoder.linear_into(
            &buffers.activated,
            count,
            &self.prompt_down,
            &mut buffers.conditioned,
        )?;
        self.encoder.linear_into(
            &buffers.conditioned,
            count,
            &self.rnnt.enc_projection,
            &mut buffers.projected,
        )
    }

    fn decode_rows(
        &self,
        projected: &CudaSlice<f32>,
        row_base: usize,
        dstream: &mut RnntDecodeStream,
        hypothesis: &mut RnntHypothesis,
    ) -> Result<()> {
        let row_bases = [row_base, 0, 0, 0];
        self.rnnt.decode_rows(
            &self.encoder,
            dstream,
            projected,
            std::slice::from_mut(hypothesis),
            &[0],
            &row_bases,
        )
    }

    fn decode_full(
        &self,
        waveform: &[f32],
        dstream: &mut RnntDecodeStream,
        hypothesis: &mut RnntHypothesis,
    ) -> Result<()> {
        let mel = self.frontend.extract(&[waveform], false, true, false)?;
        let valid = mel.mask.iter().filter(|flag| **flag).count();
        let encoded = self.encoder.encode_device(&mel.features, valid, 0)?;
        let projected = self.project_rows(&encoded.hidden, encoded.valid)?.projected;
        self.decode_rows(&projected, 0, dstream, hypothesis)
    }

    fn decode_streaming(
        &self,
        waveform: &[f32],
        dstream: &mut RnntDecodeStream,
        hypothesis: &mut RnntHypothesis,
    ) -> Result<()> {
        let first_samples = 4040usize;
        let chunk_samples = 5520usize;
        let stride = 5120usize;
        let mut first = waveform[..waveform.len().min(first_samples)].to_vec();
        first.resize(first_samples, 0.0);
        let mel = self
            .frontend
            .extract(&[first.as_slice()], false, true, false)?;
        ensure!(
            mel.features.len() >= 25 * 128,
            "Nemotron first chunk extent"
        );
        let mut session = self.encoder.stream()?;
        let chunk = self
            .encoder
            .encode_chunk_device(&mut session, &mel.features[..25 * 128])?;
        let mut buffers = self.project_rows(&chunk, 4)?;
        self.decode_rows(&buffers.projected, 0, dstream, hypothesis)?;

        let mut start = 25 * 160 - 256;
        let mut row_base = 4usize;
        while start < waveform.len() {
            let end = start.saturating_add(chunk_samples);
            let last = end >= waveform.len();
            let samples = &waveform[start..end.min(waveform.len())];
            let mel = self.frontend.extract(&[samples], false, false, last)?;
            ensure!(mel.frames <= 32, "Nemotron stream chunk extent");
            let mut features = vec![0.0f32; 32 * 128];
            features[..mel.frames * 128].copy_from_slice(&mel.features);
            let chunk = self.encoder.encode_chunk_device(&mut session, &features)?;
            self.refill_projection(&chunk, 4, &mut buffers)?;
            self.decode_rows(&buffers.projected, row_base, dstream, hypothesis)?;
            if last {
                break;
            }
            row_base += 4;
            start = start.saturating_add(stride);
        }
        Ok(())
    }

    pub(crate) fn decode(&self, waveform: &[f32], streaming: bool) -> Result<RnntHypothesis> {
        ensure!(!waveform.is_empty(), "Nemotron input is empty");
        ensure!(
            waveform.iter().all(|value| value.is_finite()),
            "Nemotron input is not finite"
        );
        let mut dstream = self.rnnt.decode_stream(&self.encoder)?;
        let mut hypothesis = RnntHypothesis::default();
        if streaming {
            self.decode_streaming(waveform, &mut dstream, &mut hypothesis)?;
        } else {
            self.decode_full(waveform, &mut dstream, &mut hypothesis)?;
        }
        Ok(hypothesis)
    }
}

#[cfg(test)]
mod tests;
