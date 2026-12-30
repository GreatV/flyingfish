//! MAGI-2 T2V and I2V rendering: 16-step dual-shift Euler denoising without CFG over the
//! transformer, TurboVAED video decoder, EAR-VAE 44.1 kHz audio decoder and Wan2.2 first-frame
//! encoder.
use crate::backend::gpu::models::magi2::Model;
use crate::backend::gpu::models::magi2::Tokens;
use crate::backend::gpu::models::magi2::audio::{AudioDecoder, SAMPLE_RATE};
use crate::backend::gpu::models::magi2::image::ImageEncoder;
use crate::backend::gpu::models::magi2::video::VideoDecoder;
use crate::models::magi2::{
    AUDIO_LATENT, SamplerConfig, euler_schedule, first_frame_pixels, sample_noise, step_time,
    tail_frames, video_latent, video_tokens,
};
use anyhow::{Result, ensure};
use std::path::Path;

/// Text feature width of Qwen3.5-27B.
const TEXT_IN: usize = 5120;

/// One T2V or I2V request: sliced Qwen3.5 layer-61 text features `[L, 5120]`, clip duration,
/// frame rate (25.0 or 12.5), pixel size, seed, and optional first-frame image bytes for I2V.
pub struct Request<'a> {
    pub text: &'a [f32],
    pub seconds: f64,
    pub fps: f64,
    pub height: usize,
    pub width: usize,
    pub seed: u64,
    pub first_frame: Option<&'a [u8]>,
}

/// Frames `[frame_count, height, width, 3]` as `uint8((clamp(v * 0.5 + 0.5, 0, 1) * 255))`
/// (including `tail_frames(fps)` trailing copies of the last decoded frame) and `[samples, 2]`
/// F32 stereo audio at `audio_rate` (44,100 Hz).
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
    config: SamplerConfig,
}

/// Runs `steps` dual-shift Euler denoising steps without CFG. In I2V (`first_frame = Some`),
/// frame 0 of `video` (`[z, T, H, W]`, channel-major) is pinned to `first_frame` (`[z, 1, H, W]`)
/// before and after every step with diffusion time `0.0`.
pub(crate) fn denoise_euler_raw(
    (mut video, mut audio): (Vec<f32>, Vec<f32>),
    shape: [usize; 4],
    first_frame: Option<&[f32]>,
    (text_rows, steps): (usize, usize),
    (video_shift, audio_shift): (f64, f64),
    mut step_fn: impl FnMut(&[f32], &[f32], &[f32]) -> Result<(Vec<f32>, Vec<f32>)>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let [z, t, h, w] = shape;
    let plane = h * w;
    let positions = t * plane;
    ensure!(
        video.len() == z * positions && audio.len().is_multiple_of(AUDIO_LATENT),
        "denoise shape mismatch: video {}, audio {}",
        video.len(),
        audio.len()
    );
    if let Some(ff) = first_frame {
        ensure!(
            ff.len() == z * plane,
            "first frame latent holds {} values, expected {}",
            ff.len(),
            z * plane
        );
    }
    let audio_rows = audio.len() / AUDIO_LATENT;
    let video_ts = euler_schedule(steps, video_shift)?;
    let audio_ts = euler_schedule(steps, audio_shift)?;
    let hold = |lat: &mut [f32]| {
        if let Some(ff) = first_frame {
            for c in 0..z {
                let dst = c * positions;
                let src = c * plane;
                lat[dst..dst + plane].copy_from_slice(&ff[src..src + plane]);
            }
        }
    };
    for i in 0..steps {
        hold(&mut video);
        let v_tokens = video_tokens(&video, shape)?;
        let time = step_time(
            [t, h, w],
            audio_rows,
            text_rows,
            video_ts[i],
            audio_ts[i],
            first_frame.is_some(),
        );
        let (v_video_rows, v_audio) = step_fn(&v_tokens, &audio, &time)?;
        let v_video = video_latent(&v_video_rows, z)?;
        ensure!(
            v_video.len() == video.len() && v_audio.len() == audio.len(),
            "velocity shape mismatch: video {}, audio {}",
            v_video.len(),
            v_audio.len()
        );
        let dt_v = video_ts[i] - video_ts[i + 1];
        for (x, &v) in video.iter_mut().zip(&v_video) {
            *x -= v * dt_v;
        }
        hold(&mut video);
        let dt_a = audio_ts[i] - audio_ts[i + 1];
        for (x, &v) in audio.iter_mut().zip(&v_audio) {
            *x -= v * dt_a;
        }
    }
    Ok((video, audio))
}

impl Pipeline {
    /// Opens every component from the checkpoint root `root` (`base`, `turbo_vae`, `ear_vae`,
    /// `vae`) and `config` (`configs/magi2.json`) onto `ordinal`.
    pub fn open(root: &Path, config: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        let base = root.join("base");
        Ok(Self {
            model: Model::open(&base, config, ordinal, runtime)?,
            video: VideoDecoder::open(&root.join("turbo_vae"), ordinal, runtime)?,
            audio: AudioDecoder::open(
                &root.join("ear_vae"),
                &base.join("audio_latent_stats.safetensors"),
                ordinal,
                runtime,
            )?,
            image: ImageEncoder::open(&root.join("vae"), ordinal, runtime)?,
            config: SamplerConfig::read(config)?,
        })
    }

    /// Samples video and audio latents with `steps` dual-shift Euler steps (no CFG), then decodes
    /// them with TurboVAED (appending `tail_frames(fps)`) and 44.1 kHz EAR-VAE. Initial noise is
    /// MT19937 standard normal seeded from `sha256("{seed}:base_video")` and
    /// `sha256("{seed}:base_audio")`.
    pub fn render(&self, request: &Request) -> Result<Output> {
        let c = &self.config;
        ensure!(
            request.text.len().is_multiple_of(TEXT_IN) && !request.text.is_empty(),
            "text features are not rows of {TEXT_IN}"
        );
        let [_, stride_h, stride_w] = c.vae_stride;
        ensure!(
            request.height > 0
                && request.width > 0
                && request.height.is_multiple_of(stride_h)
                && request.width.is_multiple_of(stride_w),
            "{}x{} is not a multiple of the VAE stride {stride_h}x{stride_w}",
            request.height,
            request.width
        );
        let tail = tail_frames(request.fps)?;
        let (frames, audio_rows) = c.latent_lengths(request.seconds, request.fps)?;
        let (h, w) = (request.height / stride_h, request.width / stride_w);
        let shape = [c.z_dim, frames, h, w];
        let text_rows = request.text.len() / TEXT_IN;
        let coords = c.sequence_coords([frames, h, w], request.fps, audio_rows, text_rows)?;
        let first_frame = match request.first_frame {
            Some(bytes) => {
                let pixels = first_frame_pixels(bytes, (request.height, request.width))?;
                Some(
                    self.image
                        .encode(&pixels, (request.height, request.width))?,
                )
            }
            None => None,
        };
        let video_noise = sample_noise(request.seed, "base_video", c.z_dim * frames * h * w);
        let audio_noise = sample_noise(request.seed, "base_audio", audio_rows * AUDIO_LATENT);
        let mut pool = self
            .model
            .expert_pool([frames * h * w, audio_rows, text_rows])?;
        let (latent, audio) = denoise_euler_raw(
            (video_noise, audio_noise),
            shape,
            first_frame.as_deref(),
            (text_rows, c.steps),
            (c.shift, c.audio_shift),
            |v_tokens, audio_lat, time| {
                let tokens = [Tokens {
                    video: v_tokens,
                    audio: audio_lat,
                    text: request.text,
                    coords: &coords,
                    time,
                }];
                let mut out = self.model.forward(&tokens, &mut pool)?;
                let vel = out.pop().expect("single forward output");
                Ok((vel.video, vel.audio))
            },
        )?;
        drop(pool);
        let pixels = self.video.decode(&latent, (frames, h, w))?;
        let decoded_frames = 4 * frames - 3;
        let area = request.height * request.width;
        ensure!(
            pixels.len() == 3 * decoded_frames * area,
            "video decoder returned {} values for {decoded_frames} frames of {area}",
            pixels.len()
        );
        let frame_count = decoded_frames + tail;
        let mut frames_out = vec![0u8; frame_count * area * 3];
        for ch in 0..3 {
            for f in 0..decoded_frames {
                for p in 0..area {
                    let v = pixels[(ch * decoded_frames + f) * area + p];
                    frames_out[(f * area + p) * 3 + ch] =
                        ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                }
            }
        }
        let frame_bytes = area * 3;
        let last_start = (decoded_frames - 1) * frame_bytes;
        for extra in 0..tail {
            let dst = (decoded_frames + extra) * frame_bytes;
            frames_out.copy_within(last_start..last_start + frame_bytes, dst);
        }
        let audio_wave = self.audio.decode(&audio)?;
        Ok(Output {
            frames: frames_out,
            frame_count,
            audio: audio_wave,
            audio_rate: SAMPLE_RATE,
        })
    }

    /// Encodes `prompt` with Qwen3.5-27B (layer-61 BF16 suffix) and renders a T2V or I2V clip.
    pub fn render_prompt(
        &self,
        (text_encoder, options): (&Path, crate::RunOptions),
        prompt: &str,
        first_frame: Option<&[u8]>,
        (seconds, fps, height, width, seed): (f64, f64, usize, usize, u64),
    ) -> Result<Output> {
        let (_, _, suffix) = crate::models::magi2::encode_text(text_encoder, prompt, options)?;
        let text: Vec<f32> = suffix.iter().map(|v| v.to_f32()).collect();
        self.render(&Request {
            text: &text,
            seconds,
            fps,
            height,
            width,
            seed,
            first_frame,
        })
    }
}

#[cfg(test)]
mod tests;
