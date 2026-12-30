//! MAGI-2 T2V and I2V rendering: 16-step dual-shift Euler denoising without CFG over the
//! transformer, TurboVAED video decoder, EAR-VAE 44.1 kHz audio decoder and Wan2.2 first-frame
//! encoder.
use super::SupplyBudget;
use crate::backend::gpu::models::magi2::Model;
use crate::backend::gpu::models::magi2::Tokens;
use crate::backend::gpu::models::magi2::audio::{
    AudioDecoder, AudioEncoder, SAMPLE_RATE, audio_encoder_peak_bytes,
};
use crate::backend::gpu::models::magi2::image::{ImageEncoder, encoder_peak_bytes};
use crate::backend::gpu::models::magi2::video::VideoDecoder;
use crate::models::magi2::{
    AUDIO_LATENT, MAX_REFERENCE_SECONDS, REFERENCE_VIDEO_FPS, REFERENCE_VIDEO_PIXELS,
    ReferenceGroup, ReferenceShapes, SamplerConfig, area_resize, euler_schedule,
    first_frame_pixels, load_reference_audio, prepare_reference_image, prepare_reference_video,
    probe_media, sample_noise, step_time_with_refs, tail_frames, validate_reference_media,
    video_latent, video_tokens,
};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};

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
    pub ref_images: &'a [&'a [u8]],
    pub ref_videos: &'a [&'a Path],
    /// `(path, parent_video_index, own_track)` in slot order.
    pub ref_audios: &'a [(&'a Path, Option<usize>, bool)],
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
    audio_enc: (PathBuf, PathBuf, usize, PathBuf),
    config: SamplerConfig,
}

/// Runs `steps` dual-shift Euler denoising steps without CFG. In I2V (`first_frame = Some`),
/// frame 0 of `video` (`[z, T, H, W]`, channel-major) is pinned to `first_frame` (`[z, 1, H, W]`)
/// before and after every step with diffusion time `0.0`.
pub(crate) fn denoise_euler_raw(
    (mut video, mut audio): (Vec<f32>, Vec<f32>),
    shape: [usize; 4],
    first_frame: Option<&[f32]>,
    (text_rows, ref_rows, steps): (usize, usize, usize),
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
        let time = step_time_with_refs(
            [t, h, w],
            audio_rows,
            text_rows,
            ref_rows,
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
    /// Opens every component from the official checkpoint root `root` (`base`, `turbo_vae`,
    /// `ear_vae`, `vae`) onto `ordinal`.
    pub fn open(root: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        let base = root.join("base");
        let (ear_vae, audio_stats) = (
            root.join("ear_vae"),
            base.join("audio_latent_stats.safetensors"),
        );
        Ok(Self {
            model: Model::open(&base, ordinal, runtime)?,
            video: VideoDecoder::open(&root.join("turbo_vae"), ordinal, runtime)?,
            audio: AudioDecoder::open(&ear_vae, &audio_stats, ordinal, runtime)?,
            image: ImageEncoder::open(&root.join("vae"), ordinal, runtime)?,
            audio_enc: (ear_vae, audio_stats, ordinal, runtime.to_path_buf()),
            config: SamplerConfig::OFFICIAL,
        })
    }

    /// Minimum before loading the adapters and request buffers, including the reference VAE
    /// encoder peak `ref_enc_peak` (runs before `ExpertPool` allocation).
    fn fit_requirements(
        budget: &SupplyBudget,
        spec: &crate::models::magi2::Magi2Spec,
        (height, width): (usize, usize),
        (seconds, fps): (f64, f64),
        text_rows: usize,
        (ref_visual_rows, ref_audio_rows): (usize, usize),
        ref_enc_peak: usize,
    ) -> Result<(usize, usize)> {
        let c = &SamplerConfig::OFFICIAL;
        crate::models::magi2::validate_size(width, height)?;
        let tail = tail_frames(fps)?;
        let (frames, audio_rows) = c.latent_lengths(seconds, fps)?;
        let (h, w) = (height / c.vae_stride[1], width / c.vae_stride[2]);
        let total_visual = frames
            .checked_mul(h)
            .and_then(|n| n.checked_mul(w))
            .and_then(|n| n.checked_add(ref_visual_rows))
            .ok_or_else(|| anyhow::anyhow!("MAGI-2 visual token count overflow"))?;
        let total_audio = audio_rows
            .checked_add(ref_audio_rows)
            .ok_or_else(|| anyhow::anyhow!("MAGI-2 audio token count overflow"))?;
        let modality_rows = [total_visual, total_audio, text_rows];
        let total_rows = total_visual
            .checked_add(total_audio)
            .and_then(|n| n.checked_add(text_rows))
            .ok_or_else(|| anyhow::anyhow!("MAGI-2 total token count overflow"))?;
        let (device, host) = budget.minimum(spec, modality_rows, 1)?;
        let wide = spec.streams * spec.hidden;
        let adapters: usize = [
            spec.video_in,
            spec.audio_in,
            spec.text_in,
            1,
            1,
            1,
            spec.video_in,
            spec.audio_in,
        ]
        .into_iter()
        .map(|channels| (wide * channels * size_of::<f32>()).next_multiple_of(2 << 20))
        .sum();
        let dit_vram = device
            .checked_add(adapters)
            .context("MAGI-2 VRAM budget overflow")?;
        let enc_vram = if ref_enc_peak > 0 {
            adapters
                .checked_add(ref_enc_peak)
                .and_then(|n| n.checked_add(budget.device_reserve))
                .context("MAGI-2 encoder VRAM overflow")?
        } else {
            0
        };
        let required_vram = dit_vram.max(enc_vram);
        let decoded_frames = 4usize
            .checked_mul(frames)
            .and_then(|n| n.checked_sub(3))
            .and_then(|n| n.checked_add(tail))
            .ok_or_else(|| anyhow::anyhow!("MAGI-2 decoded frame count overflow"))?;
        let frame_bytes = decoded_frames
            .checked_mul(height)
            .and_then(|n| n.checked_mul(width))
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| anyhow::anyhow!("MAGI-2 frame buffer byte overflow"))?;
        let latent_bytes = total_visual
            .checked_mul(c.z_dim)
            .and_then(|n| n.checked_add(total_audio.checked_mul(AUDIO_LATENT)?))
            .and_then(|n| n.checked_add(text_rows.checked_mul(spec.text_in)?))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("MAGI-2 latent buffer byte overflow"))?;
        let required_host = total_rows
            .checked_mul(44)
            .and_then(|n| n.checked_add(latent_bytes))
            .and_then(|n| n.checked_add(frame_bytes))
            .and_then(|n| n.checked_add(host))
            .and_then(|n| n.checked_add(if budget.unified { adapters } else { 0 }))
            .ok_or_else(|| anyhow::anyhow!("MAGI-2 host memory budget overflow"))?;
        Ok((required_vram, required_host))
    }

    fn verify_fit_budget(
        (width, height): (usize, usize),
        (seconds, fps): (f64, f64),
        (required_vram, required_host): (usize, usize),
        (free_vram, avail_host): (usize, usize),
    ) -> Result<()> {
        ensure!(
            required_vram <= free_vram,
            "MAGI-2 {width}x{height} {seconds}s at {fps} fps requires {required_vram} bytes device memory, only {free_vram} bytes free"
        );
        ensure!(
            required_host <= avail_host,
            "MAGI-2 {width}x{height} {seconds}s at {fps} fps requires {required_host} bytes host memory, only {avail_host} bytes available"
        );
        Ok(())
    }

    /// Verifies device VRAM and host RAM can hold the requested size and duration before loading
    /// the text encoder.
    fn check_fit(
        base: &Path,
        spec: &crate::models::magi2::Magi2Spec,
        ordinal: usize,
        (height, width): (usize, usize),
        (seconds, fps): (f64, f64),
        text_rows: usize,
        (ref_rows, ref_enc_peak): ((usize, usize), usize),
    ) -> Result<()> {
        let device = crate::backend::gpu::Device::new(ordinal)?;
        let (budget, available) = SupplyBudget::detect(&device, base)?;
        let required = Self::fit_requirements(
            &budget,
            spec,
            (height, width),
            (seconds, fps),
            text_rows,
            ref_rows,
            ref_enc_peak,
        )?;
        Self::verify_fit_budget((width, height), (seconds, fps), required, available)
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
        let mut ref_shapes = ReferenceShapes::default();
        let (mut ref_audios, mut ref_visuals) = (Vec::new(), Vec::new());
        if !request.ref_audios.is_empty() {
            let (ref dir, ref stats, ord, ref rt) = self.audio_enc;
            let enc = AudioEncoder::open(dir, stats, ord, rt)?;
            for &(path, parent, own_track) in request.ref_audios {
                let latent = enc.encode(&load_reference_audio(path, own_track)?)?;
                ref_shapes.audio_lens.push(latent.len() / AUDIO_LATENT);
                ref_shapes.audio_parents.push(parent);
                ref_audios.extend_from_slice(&latent);
            }
        }
        for &bytes in request.ref_images {
            let (pixels, ih, iw) = prepare_reference_image(bytes)?;
            let latent = self.image.encode(&pixels, (ih, iw))?;
            let (lh, lw) = (ih / stride_h, iw / stride_w);
            ref_shapes.image_grids.push([lh, lw]);
            ref_visuals.extend_from_slice(&video_tokens(&latent, [c.z_dim, 1, lh, lw])?);
        }
        for &path in request.ref_videos {
            let (pixels, [vf, vh, vw]) = prepare_reference_video(path)?;
            let latent = self.image.encode_frames(&pixels, (vf, vh, vw))?;
            let (lt, lh, lw) = (1 + (vf - 1) / c.vae_stride[0], vh / stride_h, vw / stride_w);
            ref_shapes.video_grids.push([lt, lh, lw]);
            ref_visuals.extend_from_slice(&video_tokens(&latent, [c.z_dim, lt, lh, lw])?);
        }
        let (ref_visual_rows, ref_audio_rows) = ref_shapes.rows()?;
        let coords = c.sequence_coords_with_refs(
            [frames, h, w],
            request.fps,
            audio_rows,
            text_rows,
            &ref_shapes,
        )?;
        let video_noise = sample_noise(request.seed, "base_video", c.z_dim * frames * h * w);
        let audio_noise = sample_noise(request.seed, "base_audio", audio_rows * AUDIO_LATENT);
        let mut pool = self.model.expert_pool([
            frames * h * w + ref_visual_rows,
            audio_rows + ref_audio_rows,
            text_rows,
        ])?;
        let (latent, audio) = denoise_euler_raw(
            (video_noise, audio_noise),
            shape,
            first_frame.as_deref(),
            (text_rows, ref_visual_rows + ref_audio_rows, c.steps),
            (c.shift, c.audio_shift),
            |v_tokens, audio_lat, time| {
                let tokens = [Tokens {
                    video: v_tokens,
                    audio: audio_lat,
                    text: request.text,
                    ref_audios: &ref_audios,
                    ref_visuals: &ref_visuals,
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

    /// Validates layout and VRAM/RAM fit before encoding `prompt` (and optional image references),
    /// encodes with Qwen3.5-27B and drops it, then opens the MAGI-2 pipeline and renders the clip.
    pub fn run_video(
        root: &Path,
        prompt: &str,
        first_frame: Option<&[u8]>,
        ref_groups: &[ReferenceGroup],
        (seconds, fps, height, width, seed): (f64, f64, usize, usize, u64),
        options: crate::RunOptions,
    ) -> Result<Output> {
        let spec = crate::models::magi2::validate_layout(root)?;
        let mut groups = ref_groups.to_vec();
        validate_reference_media(&mut groups)?;
        let [stride_t, stride_h, stride_w] = SamplerConfig::OFFICIAL.vae_stride;
        let (mut ref_bytes, mut ref_videos, mut ref_audios) = (Vec::new(), Vec::new(), Vec::new());
        let (mut ref_vis_rows, mut ref_aud_rows) = (0usize, 0usize);
        let mut ref_enc_peak = first_frame.map_or(0, |_| encoder_peak_bytes(1, height, width));
        let audio_est = |dur: Option<f64>| {
            let s = dur
                .unwrap_or(MAX_REFERENCE_SECONDS)
                .min(MAX_REFERENCE_SECONDS);
            let samples = ((s * SAMPLE_RATE).ceil() as usize).max(1024);
            (samples / 1024, audio_encoder_peak_bytes(samples))
        };
        for g in &groups {
            match g {
                ReferenceGroup::Image(p) => {
                    let bytes = std::fs::read(p)
                        .with_context(|| format!("reading reference image {}", p.display()))?;
                    let (_, ih, iw) = prepare_reference_image(&bytes)?;
                    ref_vis_rows += (ih / stride_h) * (iw / stride_w);
                    ref_enc_peak = ref_enc_peak.max(encoder_peak_bytes(1, ih, iw));
                    ref_bytes.push(bytes);
                }
                ReferenceGroup::Video { video, audio } => {
                    let pr = probe_media(video)?;
                    let (sw, sh) = pr.video_size.with_context(|| {
                        format!("no video stream dimensions in {}", video.display())
                    })?;
                    let (vw, vh) = area_resize(sw, sh, REFERENCE_VIDEO_PIXELS, 16)?;
                    let s = pr
                        .duration
                        .unwrap_or(MAX_REFERENCE_SECONDS)
                        .min(MAX_REFERENCE_SECONDS);
                    let raw_f = ((s * REFERENCE_VIDEO_FPS).ceil() as usize).max(1);
                    let pad_f = raw_f + (5 - raw_f % 4) % 4;
                    ref_vis_rows +=
                        (1 + (pad_f - 1) / stride_t) * (vh / stride_h) * (vw / stride_w);
                    ref_enc_peak = ref_enc_peak.max(encoder_peak_bytes(4.min(pad_f), vh, vw));
                    let v_idx = ref_videos.len();
                    ref_videos.push(video.as_path());
                    if let Some(a) = audio {
                        let own = a == video;
                        let dur = if own {
                            pr.duration
                        } else {
                            probe_media(a)?.duration
                        };
                        let (rows, peak) = audio_est(dur);
                        ref_aud_rows += rows;
                        ref_enc_peak = ref_enc_peak.max(peak);
                        ref_audios.push((a.as_path(), Some(v_idx), own));
                    }
                }
                ReferenceGroup::Audio(a) => {
                    let (rows, peak) = audio_est(probe_media(a)?.duration);
                    ref_aud_rows += rows;
                    ref_enc_peak = ref_enc_peak.max(peak);
                    ref_audios.push((a.as_path(), None, false));
                }
            }
        }
        let text_encoder = root.join("text_encoder");
        let (ids, prompt_start) = crate::models::magi2::text_tokens(&text_encoder, prompt)?;
        Self::check_fit(
            &root.join("base"),
            &spec,
            options.device,
            (height, width),
            (seconds, fps),
            ids.len().saturating_sub(prompt_start),
            ((ref_vis_rows, ref_aud_rows), ref_enc_peak),
        )?;
        if let Some(bytes) = first_frame {
            first_frame_pixels(bytes, (height, width))?;
        }
        let (runtime, ordinal) = (options.runtime_dir.clone(), options.device);
        let (_, _, suffix) =
            crate::models::magi2::encode_text_with_refs(&text_encoder, prompt, &groups, options)?;
        let text: Vec<f32> = suffix.iter().map(|v| v.to_f32()).collect();
        let ref_slices: Vec<&[u8]> = ref_bytes.iter().map(Vec::as_slice).collect();
        Self::open(root, ordinal, &runtime)?.render(&Request {
            text: &text,
            seconds,
            fps,
            height,
            width,
            seed,
            first_frame,
            ref_images: &ref_slices,
            ref_videos: &ref_videos,
            ref_audios: &ref_audios,
        })
    }
}

#[cfg(test)]
mod tests;
