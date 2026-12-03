//! MAGI-2-preview text-to-video-and-audio rendering: the publisher's preview sampler loop
//! (inference/pipeline/sampler.py `Magi2PreviewSampler.sample`, inference_engine.py `evaluate`
//! and `post_process` at f68a0f9b, model definition) over the transformer, the flow UniPC
//! schedulers and both decoders.
use super::engine_magi2::{Model, Refiner, Tokens, WindowPlan};
use super::engine_magi2_audio::AudioDecoder;
use super::engine_magi2_image::ImageEncoder;
use super::engine_magi2_video::VideoDecoder;
use crate::flow_unipc::{FlowUniPc, guide};
use crate::magi2::{
    AUDIO_LATENT, SamplerConfig, reference_pixels, reference_rows, sequence, video_latent,
};
use anyhow::{Result, ensure};
use std::path::Path;

/// TurboVAED config file name in the publisher's `turbo_vae` directory.
const TURBO_CONFIG: &str = "TurboV3-Wan22-TinyShallow_7_7.json";
/// `resample_audio_sinc(audio, 441 / 512)` of the publisher's audio post-process: `int(N * 441 / 512)`
/// output samples.
const RESAMPLE: (usize, usize) = (441, 512);

/// One request: text features `[rows, text_in]` of the prompt and of the negative prompt (the
/// publisher's Qwen3.5 layer-61 output), the clip length and pixel size, and the noise seed.
pub struct Request<'a> {
    pub text: &'a [f32],
    pub negative: &'a [f32],
    pub seconds: f64,
    pub height: usize,
    pub width: usize,
    pub seed: u64,
    pub reference: Option<Reference<'a>>,
    /// Refine to this `(height, width)` in pixels with the refiner (off when `None`).
    pub refine: Option<(usize, usize)>,
}

/// Image-to-video conditioning: the encoded reference image file and its special-token row
/// `[text_in]`, the mean of the prompt's BF16 layer-61 rows over `<Figure 1>`
/// (inference_engine.py:373-393). Both guidance branches receive the image and this row
/// (`use_ref_for_uncond`, sampler.py:203-236).
pub struct Reference<'a> {
    pub image: &'a [u8],
    pub special: &'a [f32],
}

/// Frames `[frames, height, width, 3]` as `uint8((clamp(v * 0.5 + 0.5, 0, 1) * 255))`
/// (truncated), and audio `[samples, 2]` F32 at `audio_rate` Hz: the decoder's output resampled
/// by `RESAMPLE` with `scipy.signal.resample` semantics.
pub struct Output {
    pub frames: Vec<u8>,
    pub frame_count: usize,
    pub audio: Vec<f32>,
    pub audio_rate: f64,
}

pub struct Pipeline {
    model: Model,
    video: VideoDecoder,
    audio: AudioDecoder,
    image: ImageEncoder,
    refiner: Refiner,
    refine: crate::magi2::RefinerConfig,
    config: SamplerConfig,
}

impl Pipeline {
    /// Opens every component from the publisher's checkpoint root `root` (`preview`,
    /// `turbo_vae`, `stable-audio-open-1.0`) and its preview config `config` onto `ordinal`.
    pub fn open(root: &Path, config: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        Ok(Self {
            model: Model::open(&root.join("preview"), config, ordinal, runtime)?,
            video: VideoDecoder::open(&root.join("turbo_vae"), TURBO_CONFIG, ordinal, runtime)?,
            audio: AudioDecoder::open(&root.join("stable-audio-open-1.0"), ordinal, runtime)?,
            image: ImageEncoder::open(&root.join("vae"), ordinal, runtime)?,
            refiner: Refiner::open(
                &root.join("refiner"),
                &config.with_file_name("magi2_refiner.json"),
                ordinal,
                runtime,
            )?,
            refine: crate::magi2::RefinerConfig::read(
                &config.with_file_name("magi2_refiner.json"),
            )?,
            config: SamplerConfig::read(config)?,
        })
    }

    /// Samples video and audio latents with `steps` flow UniPC steps and guidance on both
    /// modalities, then decodes them. The initial noise is Philox standard normal from `seed`
    /// (video stream 0, audio stream 1), not torch's generator.
    pub fn render(&self, request: &Request) -> Result<Output> {
        let c = &self.config;
        let text_in = 5120;
        ensure!(
            request.text.len().is_multiple_of(text_in)
                && request.negative.len().is_multiple_of(text_in)
                && !request.text.is_empty(),
            "text features are not rows of {text_in}"
        );
        let [_, stride_h, stride_w] = c.vae_stride;
        ensure!(
            request.height.is_multiple_of(stride_h) && request.width.is_multiple_of(stride_w),
            "{}x{} is not a multiple of the VAE stride {stride_h}x{stride_w}",
            request.height,
            request.width
        );
        let (frames, audio_rows) = c.lengths(request.seconds)?;
        let (h, w) = (request.height / stride_h, request.width / stride_w);
        let shape = [c.z_dim, frames, h, w];
        let mut latent =
            crate::minimax_h3::philox_normal_f32(request.seed, 0, c.z_dim * frames * h * w);
        let mut audio =
            crate::minimax_h3::philox_normal_f32(request.seed, 1, audio_rows * AUDIO_LATENT);
        let mut video_scheduler = FlowUniPc::new(c.steps, c.shift, 2)?;
        let mut audio_scheduler = FlowUniPc::new(c.steps, c.shift, 2)?;
        let (cond_rows, uncond_rows) = (
            request.text.len() / text_in,
            request.negative.len() / text_in,
        );
        let reference = match &request.reference {
            Some(r) => {
                ensure!(
                    r.special.len() == text_in,
                    "reference special token holds {} values",
                    r.special.len()
                );
                let (pixels, size) = reference_pixels(r.image, (request.height, request.width))?;
                let encoded = self.image.encode(&pixels, size)?;
                let grid = [size.0 / 16, size.1 / 16];
                let positions = grid[0] * grid[1];
                let mut rows = vec![0f32; positions * c.z_dim];
                for p in 0..positions {
                    for ch in 0..c.z_dim {
                        rows[p * c.z_dim + ch] = encoded[ch * positions + p];
                    }
                }
                let (coords, time) = reference_rows(frames, grid);
                Some((rows, coords, time, r.special))
            }
            None => None,
        };
        let with_special = |base: &[f32]| -> Vec<f32> {
            let mut text = base.to_vec();
            if let Some((_, _, _, special)) = &reference {
                text.extend_from_slice(special);
            }
            text
        };
        let (cond_text, uncond_text) = (with_special(request.text), with_special(request.negative));
        let image_rows: &[f32] = reference.as_ref().map_or(&[], |r| &r.0);
        let extra = reference.as_ref().map_or(0, |r| r.2.len());
        let (branch, special) = (
            frames * h * w + audio_rows + extra,
            usize::from(reference.is_some()),
        );
        let packed = 2 * (branch + special) + cond_rows + uncond_rows;
        let split = branch + special + cond_rows.max(uncond_rows);
        let (mut pool, split_branches) = self.model.expert_pool(packed, split)?;
        let timesteps = video_scheduler.timesteps().to_vec();
        ensure!(
            timesteps == audio_scheduler.timesteps(),
            "video and audio schedules differ"
        );
        for &t in &timesteps {
            let mut cond = sequence(&latent, shape, audio_rows, cond_rows, t)?;
            let mut uncond = sequence(&latent, shape, audio_rows, uncond_rows, t)?;
            if let Some((_, coords, time, _)) = &reference {
                for s in [&mut cond, &mut uncond] {
                    s.coords.extend_from_slice(coords);
                    s.time.extend_from_slice(time);
                }
            }
            let tokens = [
                Tokens {
                    video: &cond.video,
                    audio: &audio,
                    text: &cond_text,
                    image: image_rows,
                    coords: &cond.coords,
                    time: &cond.time,
                },
                Tokens {
                    video: &uncond.video,
                    audio: &audio,
                    text: &uncond_text,
                    image: image_rows,
                    coords: &uncond.coords,
                    time: &uncond.time,
                },
            ];
            let out = if split_branches {
                let mut out = self.model.forward(&tokens[..1], &mut pool)?;
                out.extend(self.model.forward(&tokens[1..], &mut pool)?);
                out
            } else {
                self.model.forward(&tokens, &mut pool)?
            };
            let (c_out, u_out) = (&out[0], &out[1]);
            let velocity = guide(
                &video_latent(&c_out.video, c.z_dim)?,
                &video_latent(&u_out.video, c.z_dim)?,
                c.video_guidance,
            )?;
            latent = video_scheduler.step(&velocity, t, &latent)?;
            let velocity = guide(&c_out.audio, &u_out.audio, c.audio_guidance)?;
            audio = audio_scheduler.step(&velocity, t, &audio)?;
        }
        drop(pool);
        let (mut frames, mut h, mut w) = (frames, h, w);
        let (mut out_height, mut out_width) = (request.height, request.width);
        if let Some((rh, rw)) = request.refine {
            let r = &self.refine;
            let [_, sh, sw] = r.vae_stride;
            ensure!(
                rh.is_multiple_of(sh) && rw.is_multiple_of(sw),
                "refine size {rh}x{rw} is not a multiple of {sh}x{sw}"
            );
            let size = [2 * frames - 1, rh / sh, rw / sw];
            let upsampled =
                crate::magi2::trilinear_align_corners(&latent, c.z_dim, [frames, h, w], size)?;
            let sigma = crate::magi2::zero_snr_sigma(r.noise_value)?;
            let keep = (1.0 - sigma * sigma).sqrt();
            let noise = crate::minimax_h3::philox_normal_f32(request.seed, 2, upsampled.len());
            latent = upsampled
                .iter()
                .zip(&noise)
                .map(|(&u, &n)| u * sigma + n * keep)
                .collect();
            latent = refine_latent(
                (&self.refiner, r),
                (latent, size, c.z_dim),
                (request.text, request.negative),
                text_in,
            )?;
            [frames, h, w] = size;
            (out_height, out_width) = (rh, rw);
        }
        let pixels = self.video.decode(&latent, (frames, h, w))?;
        let frame_count = 4 * frames - 3;
        let area = out_height * out_width;
        ensure!(
            pixels.len() == 3 * frame_count * area,
            "video decoder returned {} values for {frame_count} frames of {area}",
            pixels.len()
        );
        let mut frames_out = vec![0u8; pixels.len()];
        for ch in 0..3 {
            for f in 0..frame_count {
                for p in 0..area {
                    let v = pixels[(ch * frame_count + f) * area + p];
                    frames_out[(f * area + p) * 3 + ch] =
                        ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                }
            }
        }
        let mut channel_major = vec![0f32; audio.len()];
        for t in 0..audio_rows {
            for ch in 0..AUDIO_LATENT {
                channel_major[ch * audio_rows + t] = audio[t * AUDIO_LATENT + ch];
            }
        }
        let waveform = self.audio.decode(&channel_major)?;
        let samples = waveform.len() / 2;
        let mut time_major = vec![0f32; waveform.len()];
        for t in 0..samples {
            for ch in 0..2 {
                time_major[t * 2 + ch] = waveform[ch * samples + t];
            }
        }
        let native = c.audio_latent_fps * (samples / audio_rows) as f64;
        let resampled = samples * RESAMPLE.0 / RESAMPLE.1;
        Ok(Output {
            frames: frames_out,
            frame_count,
            audio: crate::fft::resample(&time_major, 2, resampled)?,
            audio_rate: native * RESAMPLE.0 as f64 / RESAMPLE.1 as f64,
        })
    }
}

impl Pipeline {
    /// Renders `prompt` against the publisher's default negative prompt, both encoded by the Qwen3.5
    /// text encoder in `text_encoder` (layer-61 output, BF16). With `image` the prompt carries
    /// `FIGURE_SUFFIX` and its `<Figure 1>` rows give the special token.
    pub fn render_prompt(
        &self,
        (text_encoder, options): (&Path, crate::RunOptions),
        prompt: &str,
        image: Option<&[u8]>,
        (seconds, height, width, seed): (f64, usize, usize, u64),
        refine: Option<(usize, usize)>,
    ) -> Result<Output> {
        use crate::magi2::{
            FIGURE_SUFFIX, NEGATIVE_PROMPT, conditioning_layer, figure_rows, load_text_encoder,
            special_row, text_tokens,
        };
        let prompt = match image {
            Some(_) => format!("{prompt}{FIGURE_SUFFIX}"),
            None => prompt.to_owned(),
        };
        let ids = text_tokens(text_encoder, &prompt)?;
        let negative_ids = text_tokens(text_encoder, NEGATIVE_PROMPT)?;
        let last = conditioning_layer(text_encoder)?;
        let mut encoder =
            load_text_encoder(text_encoder, ids.len().max(negative_ids.len()), options)?;
        let text = encoder.hidden_after_layer(&ids, last)?;
        let negative = encoder.hidden_after_layer(&negative_ids, last)?;
        drop(encoder);
        let columns = text.len() / ids.len();
        let special = match image {
            Some(_) => Some(special_row(
                &text,
                columns,
                &figure_rows(text_encoder, &prompt)?,
            )?),
            None => None,
        };
        let widen = |v: &[half::bf16]| -> Vec<f32> { v.iter().map(|x| x.to_f32()).collect() };
        let (text, negative) = (widen(&text), widen(&negative));
        self.render(&Request {
            text: &text,
            negative: &negative,
            seconds,
            height,
            width,
            seed,
            reference: image
                .zip(special.as_deref())
                .map(|(image, special)| Reference { image, special }),
            refine,
        })
    }
}

/// The refiner's sampling: `r.steps` order-2 flow UniPC steps from `latent` (`[z_dim, positions]`
/// over the `size` grid) of the guided velocity, conditional on `text` and unconditional on
/// `negative` (`[rows, text_in]` each), through the block window of `r`.
pub(crate) fn refine_latent(
    (refiner, r): (&Refiner, &crate::magi2::RefinerConfig),
    (mut latent, size, z_dim): (Vec<f32>, [usize; 3], usize),
    (text, negative): (&[f32], &[f32]),
    text_in: usize,
) -> Result<Vec<f32>> {
    let plan = WindowPlan::new(size, r.block, r.radius)?;
    let positions = size.iter().product::<usize>();
    ensure!(
        latent.len() == z_dim * positions,
        "refine latent holds {} values for {z_dim} channels of {positions} positions",
        latent.len()
    );
    let text_rows = text.len().max(negative.len()) / text_in;
    let layers = refiner.resident(positions + text_rows)?;
    let mut scheduler = FlowUniPc::new(r.steps, r.shift, 2)?;
    for t in scheduler.timesteps().to_vec() {
        let mut rows = vec![0f32; latent.len()];
        for p in 0..positions {
            for ch in 0..z_dim {
                rows[p * z_dim + ch] = latent[ch * positions + p];
            }
        }
        let cond = refiner.forward(&rows, size, text, &plan, layers.as_deref())?;
        let uncond = refiner.forward(&rows, size, negative, &plan, layers.as_deref())?;
        let velocity = guide(
            &video_latent(&cond, z_dim)?,
            &video_latent(&uncond, z_dim)?,
            r.video_guidance,
        )?;
        latent = scheduler.step(&velocity, t, &latent)?;
    }
    Ok(latent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    use safetensors::{Dtype, SafeTensors};

    /// Final latent `rel_l2` limit: 2 × the publisher refiner's BF16-vs-F32 floor (1.7429e-2),
    /// 2 steps on a 3x16x16 latent with 7 text and 5 negative rows.
    const REFINE_LIMIT: f64 = 3.48e-2;

    fn floats(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
        let t = tensors.tensor(name)?;
        ensure!(t.dtype() == Dtype::F32, "{name} is {:?}", t.dtype());
        Ok(t.data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    fn rel_l2(candidate: &[f32], reference: &[f32]) -> f64 {
        let (diff, norm) = candidate
            .iter()
            .zip(reference)
            .fold((0.0, 0.0), |(d, n), (&c, &r)| {
                let e = f64::from(c) - f64::from(r);
                (d + e * e, n + f64::from(r) * f64::from(r))
            });
        (diff / norm).sqrt()
    }

    /// The refiner's sampling from the publisher's start latent stays within the limit of the
    /// publisher's BF16 final latent. Control: the text and negative rows swapped exceed it.
    #[test]
    #[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_REFINER (refiner dir), FF_MAGI2_REFINER_CONFIG (magi2_refiner.json), FF_MAGI2_REFINER_E2E (e2e-bf16.safetensors)"]
    fn refine_matches_the_publisher_refiner() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let var = |key: &str| -> Result<std::path::PathBuf> {
            Ok(std::env::var_os(key)
                .with_context(|| format!("{key} missing"))?
                .into())
        };
        let config = var("FF_MAGI2_REFINER_CONFIG")?;
        let mut r = crate::magi2::RefinerConfig::read(&config)?;
        let bytes = std::fs::read(var("FF_MAGI2_REFINER_E2E")?)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let timesteps: Vec<i64> = tensors
            .tensor("timesteps")?
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect();
        ensure!(
            !timesteps.is_empty(),
            "RUNNER_FAIL refiner fixture has no timesteps"
        );
        r.steps = timesteps.len();
        ensure!(
            r.video_guidance == 2.0
                && FlowUniPc::new(r.steps, r.shift, 2)?.timesteps() == timesteps.as_slice(),
            "RUNNER_FAIL the refiner config differs from the fixture's schedule or guidance"
        );
        let shape = tensors.tensor("start_latent")?.shape().to_vec();
        ensure!(
            shape.len() == 5 && shape[0] == 1,
            "RUNNER_FAIL start latent shape {shape:?}"
        );
        let (z_dim, size) = (shape[1], [shape[2], shape[3], shape[4]]);
        let text = floats(&tensors, "text")?;
        let negative = floats(&tensors, "negative")?;
        let text_in = tensors.tensor("text")?.shape()[1];
        let start = floats(&tensors, "start_latent")?;
        let reference = floats(&tensors, "final_latent")?;
        let runtime = std::env::temp_dir().join(format!("ff-magi2-refine-{}", std::process::id()));
        std::fs::create_dir(&runtime)?;
        let result = (|| -> Result<(f64, f64)> {
            let refiner = Refiner::open(&var("FF_MAGI2_REFINER")?, &config, 0, &runtime)?;
            let run = |pair: (&[f32], &[f32])| {
                refine_latent((&refiner, &r), (start.clone(), size, z_dim), pair, text_in)
            };
            let candidate = run((&text, &negative))?;
            let swapped = run((&negative, &text))?;
            Ok((rel_l2(&candidate, &reference), rel_l2(&swapped, &reference)))
        })();
        std::fs::remove_dir_all(&runtime)?;
        let (rel, control) = result?;
        let pass = rel <= REFINE_LIMIT && control > REFINE_LIMIT;
        println!(
            "MAGI2_REFINE_E2E rel_l2={rel:.4e} limit={REFINE_LIMIT:.4e} control_swapped={control:.4e} {}",
            if pass { "PASS" } else { "FAIL" }
        );
        ensure!(
            pass,
            "the refined latent exceeds its limit or the swapped-text control stays within it"
        );
        Ok(())
    }
}
