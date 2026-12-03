//! Nemotron 3.5 ASR prompt conditioning and RNNT transcription.

use crate::{audio::LogMel, checkpoint::MappedCheckpoint, nemotron::NemotronSpec};
use anyhow::{Context, Result, ensure};
use cudarc::driver::PushKernelArg;
use std::{path::Path, sync::Arc};

use super::Device;
use super::engine_parakeet::{Linear, ParakeetEncoder, linear, tensor};
use super::engine_rnnt::{RnntConfig, RnntDecodeStream, RnntDecoder, RnntHypothesis, RnntLayer};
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
        let concat_prompt = super::cubin::module(&device.ctx, "vision_ops")?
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
                .launch(super::ops::flat(elements))?;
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
mod tests {
    use super::*;
    use anyhow::Context;
    use serde_json::Value;
    use std::path::PathBuf;

    #[test]
    #[ignore = "GPU and published Nemotron model"]
    fn nemotron_device_chunk_and_prompt_match_diagnostic_rows() -> Result<()> {
        let model = Nemotron::load(
            Path::new(&std::env::var("FF_NEMOTRON_MODEL")?),
            &Device::new(0)?,
        )?;
        let mut host_stream = model.encoder.stream()?;
        let mut device_stream = model.encoder.stream()?;
        let mut previous = None;
        for frames in [25, 32] {
            let mel: Vec<f32> = (0..frames * 128)
                .map(|i| ((i * 17 % 251) as f32 - 125.0) / 31.0)
                .collect();
            let host = {
                let _range =
                    super::super::profile::Range::new(true, c"nemotron.boundary.diagnostic");
                model.encoder.encode_chunk(&mut host_stream, &mel)?
            };
            ensure!(
                host.layer0.len() == 4096
                    && host.subsample.len() == 4096
                    && host.layer0 != host.subsample
            );
            let (device, packed) = {
                let _range = super::super::profile::Range::new(true, c"nemotron.boundary.resident");
                let device = model
                    .encoder
                    .encode_chunk_device(&mut device_stream, &mel)?;
                let packed = model.pack_rows(&device, 4)?;
                (device, packed)
            };
            ensure!(host.encoder == model.encoder.stream.clone_dtoh(&device)?);
            let actual = model.encoder.stream.clone_dtoh(&packed)?;
            for (source, result) in host
                .encoder
                .as_chunks::<1024>()
                .0
                .iter()
                .zip(actual.as_chunks::<1152>().0)
            {
                ensure!(source == &result[..1024]);
                for (i, &v) in result[1024..].iter().enumerate() {
                    ensure!(v == f32::from(u8::from(i == 101)));
                }
            }
            let stream = &model.encoder.stream;
            let fresh = model.project_rows(&device, 4)?;
            let expected = stream.clone_dtoh(&fresh.projected)?;
            ensure!(expected.len() == 4 * 640 && expected.iter().all(|v| v.is_finite()));
            if let Some((mut buffers, first)) = previous.take() {
                let addresses = |buffers: &PromptProjection| {
                    use cudarc::driver::DevicePtr;
                    [
                        &buffers.packed,
                        &buffers.up,
                        &buffers.activated,
                        &buffers.conditioned,
                        &buffers.projected,
                    ]
                    .map(|buffer| buffer.device_ptr(stream).0)
                };
                let before = addresses(&buffers);
                for buffer in [
                    &mut buffers.packed,
                    &mut buffers.up,
                    &mut buffers.activated,
                    &mut buffers.conditioned,
                    &mut buffers.projected,
                ] {
                    stream.memcpy_htod(&vec![f32::NAN; buffer.len()], buffer)?;
                }
                {
                    let _range = super::super::profile::Range::new(true, c"nemotron.prompt.reuse");
                    model.refill_projection(&device, 4, &mut buffers)?;
                }
                let actual = stream.clone_dtoh(&buffers.projected)?;
                ensure!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                ensure!(before == addresses(&buffers) && first != expected);
            } else {
                let buffers = {
                    let _range = super::super::profile::Range::new(true, c"nemotron.prompt.first");
                    model.project_rows(&device, 4)?
                };
                ensure!(stream.clone_dtoh(&buffers.projected)? == expected);
                previous = Some((buffers, expected));
            }
            let trimmed = model.pack_rows(&device, 3)?;
            ensure!(model.encoder.stream.clone_dtoh(&trimmed)? == actual[..3 * 1152]);
            ensure!(model.pack_rows(&device, 5).is_err());
        }
        println!("PASS NEMOTRON_DEVICE_BOUNDARY chunks=2 rows=exact prompt=101 valid_prefix=3");
        Ok(())
    }

    fn fixture_pcm(path: &Path) -> Result<Vec<f32>> {
        let pcm = crate::media::read_wav(std::fs::read(path)?.as_slice(), 16000)?;
        ensure!(pcm.len() == 320000, "Nemotron decode PCM sample count");
        Ok(pcm)
    }

    fn check_mode(
        model: &Nemotron,
        directory: &Path,
        pcm: &[f32],
        expected: &Value,
        streaming: bool,
        mode: &str,
    ) -> Result<RnntHypothesis> {
        let hypothesis = model.decode(pcm, streaming)?;
        let expected_tokens: Vec<u32> = expected["tokens"]
            .as_array()
            .context("expected tokens")?
            .iter()
            .map(|value| u32::try_from(value.as_u64().context("token id")?).context("token"))
            .collect::<Result<_>>()?;
        let first_mismatch = hypothesis
            .tokens
            .iter()
            .zip(&expected_tokens)
            .position(|(actual, expected)| actual != expected);
        ensure!(
            hypothesis.tokens == expected_tokens,
            "Nemotron {mode} token mismatch first={first_mismatch:?} actual_len={} expected_len={} actual={:?} expected={:?}",
            hypothesis.tokens.len(),
            expected_tokens.len(),
            first_mismatch.map(|index| hypothesis.tokens[index]),
            first_mismatch.map(|index| expected_tokens[index])
        );
        let expected_emitted: Vec<bool> = expected["emitted"]
            .as_array()
            .context("expected emitted decisions")?
            .iter()
            .map(|value| value.as_bool().context("emitted decision"))
            .collect::<Result<_>>()?;
        ensure!(
            hypothesis.emitted == expected_emitted,
            "Nemotron {mode} blank decision mismatch actual={} expected={}",
            hypothesis.emitted.len(),
            expected_emitted.len()
        );
        let text = crate::tokenizer::decode(directory, &hypothesis.tokens)?;
        ensure!(
            text == expected["text"].as_str().context("expected text")?,
            "Nemotron {mode} text mismatch"
        );
        let margin = hypothesis
            .margins
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(f32::INFINITY, f32::min);
        ensure!(margin.is_finite(), "Nemotron {mode} has no decisions");
        println!(
            "NEMOTRON_DECODE mode={mode} tokens={} decisions={} min_margin={margin:.9e} exact=true",
            hypothesis.tokens.len(),
            hypothesis.margins.len()
        );
        Ok(hypothesis)
    }

    #[test]
    #[ignore = "requires coordinator-granted GPU window and publisher decode fixture"]
    fn nemotron_full_and_stream_match_publisher_and_blank_mutant_changes_tokens() -> Result<()> {
        ensure!(
            std::env::var("FF_NEMOTRON_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let directory = PathBuf::from(
            std::env::var_os("FF_NEMOTRON_MODEL").context("FF_NEMOTRON_MODEL missing")?,
        );
        let pcm = fixture_pcm(&PathBuf::from(
            std::env::var_os("FF_NEMOTRON_DECODE_PCM").context("decode PCM missing")?,
        ))?;
        let expected: Value = serde_json::from_slice(&std::fs::read(PathBuf::from(
            std::env::var_os("FF_NEMOTRON_DECODE_FIXTURE").context("decode fixture missing")?,
        ))?)?;
        let device = Device::new(0)?;
        let mut model = Nemotron::load(&directory, &device)?;
        let layout = model.rnnt.decode_stream(&model.encoder)?;
        ensure!(
            layout.allocated_bytes() == 116424 && layout.joint_bytes() == 52352,
            "Nemotron RNNT lane layout bytes {}/{}",
            layout.allocated_bytes(),
            layout.joint_bytes()
        );
        println!(
            "NEMOTRON_RNNT_LAYOUT lanes={} stride={} state_bytes={} joint_bytes={}",
            model.rnnt.config.lanes,
            model.rnnt.config.stride,
            layout.allocated_bytes(),
            layout.joint_bytes()
        );
        let full = check_mode(&model, &directory, &pcm, &expected["full"], false, "full")?;
        check_mode(
            &model,
            &directory,
            &pcm,
            &expected["stream"],
            true,
            "stream",
        )?;
        model.rnnt.config.blank -= 1;
        let mutant = model.decode(&pcm, false)?;
        ensure!(
            mutant.tokens != full.tokens || mutant.emitted != full.emitted,
            "blank-id mutant did not change Nemotron decisions"
        );
        println!(
            "NEMOTRON_DECODE_CONTROL blank={}->{} tokens_changed=true",
            model.rnnt.config.blank + 1,
            model.rnnt.config.blank
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires coordinator-granted GPU window and publisher decode fixture"]
    fn nemotron_full_trims_physical_padding() -> Result<()> {
        ensure!(
            std::env::var("FF_NEMOTRON_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let directory = PathBuf::from(
            std::env::var_os("FF_NEMOTRON_MODEL").context("FF_NEMOTRON_MODEL missing")?,
        );
        let pcm = fixture_pcm(&PathBuf::from(
            std::env::var_os("FF_NEMOTRON_DECODE_PCM").context("decode PCM missing")?,
        ))?;
        let expected: Value = serde_json::from_slice(&std::fs::read(PathBuf::from(
            std::env::var_os("FF_NEMOTRON_DECODE_FIXTURE").context("decode fixture missing")?,
        ))?)?;
        let device = Device::new(0)?;
        let model = Nemotron::load(&directory, &device)?;
        check_mode(
            &model,
            &directory,
            &pcm[..15520],
            &expected["boundary"],
            false,
            "boundary",
        )?;
        Ok(())
    }

    #[test]
    #[ignore = "requires coordinator-granted GPU window and publisher decode fixture"]
    fn nemotron_stream_stops_after_last_chunk() -> Result<()> {
        ensure!(
            std::env::var("FF_NEMOTRON_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let directory = PathBuf::from(
            std::env::var_os("FF_NEMOTRON_MODEL").context("FF_NEMOTRON_MODEL missing")?,
        );
        let pcm = fixture_pcm(&PathBuf::from(
            std::env::var_os("FF_NEMOTRON_DECODE_PCM").context("decode PCM missing")?,
        ))?;
        let expected: Value = serde_json::from_slice(&std::fs::read(PathBuf::from(
            std::env::var_os("FF_NEMOTRON_DECODE_FIXTURE").context("decode fixture missing")?,
        ))?)?;
        let device = Device::new(0)?;
        let model = Nemotron::load(&directory, &device)?;
        check_mode(
            &model,
            &directory,
            &pcm[..9000],
            &expected["stream_9000"],
            true,
            "stream_9000",
        )?;
        check_mode(
            &model,
            &directory,
            &pcm[..2000],
            &expected["stream_first"],
            true,
            "stream_first",
        )?;
        Ok(())
    }
}
