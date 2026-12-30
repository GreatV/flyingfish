//! MAGI-2 T2V and I2V rendering: 16-step dual-shift Euler denoising without CFG over the
//! transformer, TurboVAED video decoder, EAR-VAE 44.1 kHz audio decoder and Wan2.2 first-frame
//! encoder.
use super::{SupplyBudget, model::finish_stage};
use crate::backend::gpu::models::magi2::Model;
use crate::backend::gpu::models::magi2::Tokens;
use crate::backend::gpu::models::magi2::audio::{
    AUDIO_LOAD_HOST, AudioDecoder, AudioEncoder, SAMPLE_RATE, audio_encoder_peak_bytes,
};
use crate::backend::gpu::models::magi2::image::{ImageEncoder, encoder_peak_bytes};
use crate::backend::gpu::models::magi2::video::{VideoConfig, VideoDecoder};
use crate::models::magi2::{
    AUDIO_LATENT, ReferenceGroup, ReferenceShapes, SamplerConfig, euler_schedule,
    first_frame_pixels, load_reference_audio, prepare_reference_image, prepare_reference_video,
    sample_noise, step_time_with_refs, tail_frames, validate_reference_media, video_latent,
    video_tokens,
};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};

/// Text feature width of Qwen3.5-27B.
const TEXT_IN: usize = 5120;
type RefMedia<'a> = (Vec<Vec<u8>>, Vec<&'a Path>, Vec<(Vec<f32>, Option<usize>)>);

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
    /// `(pcm_f32_interleaved, parent_video_index)` in slot order.
    pub ref_audios: &'a [(&'a [f32], Option<usize>)],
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

#[derive(Default, Debug)]
struct EncoderPeaks {
    image: usize,
    image_host: usize,
    audio: usize,
}

impl EncoderPeaks {
    fn visual(&mut self, frames: usize, h: usize, w: usize) {
        let chunk = frames.min(4);
        self.image = self.image.max(encoder_peak_bytes(chunk, h, w));
        // RGB8 and planar F32 during conversion, planar F32 and one channels-last chunk during encoding.
        let pixels = h * w * (15 * frames).max(12 * (frames + chunk));
        self.image_host = self.image_host.max(pixels);
    }
}

pub struct Pipeline {
    model: Model,
    root: PathBuf,
    runtime: PathBuf,
    ordinal: usize,
}

fn quantize(out: &mut [u8], width: usize, frame: usize, ch: usize, plane: &[f32]) -> Result<()> {
    for (p, &v) in plane.iter().enumerate() {
        ensure!(
            v.is_finite(),
            "non-finite video pixel frame={frame} channel={ch} row={} column={}",
            p / width,
            p % width
        );
        out[(frame * plane.len() + p) * 3 + ch] = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
    }
    Ok(())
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
    /// Opens the DiT adapters. Each VAE is live only during its own stage.
    pub fn open(root: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        finish_stage(&crate::backend::gpu::Device::new(ordinal)?)?;
        Ok(Self {
            model: Model::open(&root.join("base"), ordinal, runtime)?,
            root: root.into(),
            runtime: runtime.into(),
            ordinal,
        })
    }

    fn fit_requirements(
        (budget, blas): (&SupplyBudget, usize),
        spec: &crate::models::magi2::Magi2Spec,
        (height, width): (usize, usize),
        (seconds, fps): (f64, f64),
        text_rows: usize,
        (ref_visual_rows, ref_audio_rows): (usize, usize),
        (enc, decoder): (&EncoderPeaks, &VideoConfig),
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
        // Three input projections with biases and two output projections.
        let channels = spec.text_in + 2 * (spec.video_in + spec.audio_in) + 3;
        let adapters = (4 * wide * channels).next_multiple_of(budget.segment);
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
        let shared = usize::from(budget.unified);
        let stage = |gpu: usize, cpu: usize| {
            let bytes = gpu.next_multiple_of(budget.segment);
            (
                bytes + budget.device_reserve,
                cpu + shared * bytes + budget.host_reserve,
            )
        };
        let (video_work, video_host) = decoder.peak(frames, h, w, 8);
        let (audio_work, audio_host) = AudioDecoder::peak(audio_rows);
        // Compressed images and PCM are live at SupplyBudget::detect.
        let image = stage(
            enc.image,
            enc.image_host.max(if enc.image > 0 {
                super::image::ENCODER_LOAD_HOST
            } else {
                0
            }),
        );
        let ear = stage(enc.audio, if enc.audio > 0 { AUDIO_LOAD_HOST } else { 0 });
        let video = stage(
            decoder.weight_bytes() + blas + video_work,
            frame_bytes + video_host,
        );
        let audio = stage(audio_work, frame_bytes + audio_host);
        let dit = host + total_rows * 40;
        let required_vram = adapters + device.max(image.0).max(ear.0).max(video.0).max(audio.0);
        let required_host = shared * adapters
            + latent_bytes
            + dit
                .max(image.1)
                .max(ear.1)
                .max(video.1)
                .max(audio.1)
                .max(adapters + 4 * wide * spec.text_in + budget.host_reserve);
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
        root: &Path,
        spec: &crate::models::magi2::Magi2Spec,
        (ordinal, runtime): (usize, &Path),
        (height, width): (usize, usize),
        (seconds, fps): (f64, f64),
        text_rows: usize,
        (ref_rows, enc): ((usize, usize), &EncoderPeaks),
    ) -> Result<()> {
        let rt = super::Runtime::new(ordinal, runtime)?;
        let device = &rt.device;
        let (budget, available) = SupplyBudget::detect(device, &root.join("base"))?;
        let required = Self::fit_requirements(
            (
                &budget,
                crate::backend::gpu::ops::blas::Blas::initial_lt_workspace_bytes(&device.info.arch),
            ),
            spec,
            (height, width),
            (seconds, fps),
            text_rows,
            ref_rows,
            (enc, &VideoConfig::read(&root.join("turbo_vae"))?),
        )?;
        Self::verify_fit_budget((width, height), (seconds, fps), required, available)
    }

    /// Samples video and audio latents with `steps` dual-shift Euler steps (no CFG), then decodes
    /// them with TurboVAED (appending `tail_frames(fps)`) and 44.1 kHz EAR-VAE. Initial noise is
    /// MT19937 standard normal seeded from `sha256("{seed}:base_video")` and
    /// `sha256("{seed}:base_audio")`.
    pub fn render(&self, request: &Request) -> Result<Output> {
        let c = &SamplerConfig::OFFICIAL;
        let device = &self.model.rt.device;
        let (ord, rt) = (self.ordinal, self.runtime.as_path());
        let dir = self.root.join("ear_vae");
        let stats = self.root.join("base/audio_latent_stats.safetensors");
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
        let mut first_frame = None;
        let mut ref_shapes = ReferenceShapes::default();
        let (mut ref_audios, mut ref_visuals) = (Vec::new(), Vec::new());
        if !request.ref_audios.is_empty() {
            finish_stage(device)?;
            let enc = AudioEncoder::open(&dir, &stats, ord, rt)?;
            for &(pcm, parent) in request.ref_audios {
                let latent = enc.encode(pcm)?;
                ref_shapes.audio_lens.push(latent.len() / AUDIO_LATENT);
                ref_shapes.audio_parents.push(parent);
                ref_audios.extend_from_slice(&latent);
            }
        }
        if request.first_frame.is_some()
            || !request.ref_images.is_empty()
            || !request.ref_videos.is_empty()
        {
            finish_stage(device)?;
            let image = ImageEncoder::open(&self.root.join("vae"), ord, rt)?;
            if let Some(bytes) = request.first_frame {
                let size = (request.height, request.width);
                first_frame = Some(image.encode(&first_frame_pixels(bytes, size)?, size)?);
            }
            for &bytes in request.ref_images {
                let (pixels, ih, iw) = prepare_reference_image(bytes)?;
                let latent = image.encode(&pixels, (ih, iw))?;
                let (lh, lw) = (ih / stride_h, iw / stride_w);
                ref_shapes.image_grids.push([lh, lw]);
                ref_visuals.extend_from_slice(&video_tokens(&latent, [c.z_dim, 1, lh, lw])?);
            }
            for &path in request.ref_videos {
                let (pixels, [vf, vh, vw]) = prepare_reference_video(path)?;
                let latent = image.encode_frames(&pixels, (vf, vh, vw))?;
                let (lt, lh, lw) = (1 + (vf - 1) / c.vae_stride[0], vh / stride_h, vw / stride_w);
                ref_shapes.video_grids.push([lt, lh, lw]);
                ref_visuals.extend_from_slice(&video_tokens(&latent, [c.z_dim, lt, lh, lw])?);
            }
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
        drop((pool, coords, ref_visuals, ref_audios, first_frame));
        finish_stage(device)?;
        let decoded_frames = 4 * frames - 3;
        let area = request.height * request.width;
        let frame_count = decoded_frames + tail;
        let mut frames_out = vec![0u8; frame_count * area * 3];
        VideoDecoder::open(&self.root.join("turbo_vae"), ord, rt)?.decode(
            &latent,
            (frames, h, w),
            |frame, ch, row| quantize(&mut frames_out, request.width, frame, ch, row),
        )?;
        let frame_bytes = area * 3;
        let last_start = (decoded_frames - 1) * frame_bytes;
        for extra in 0..tail {
            let dst = (decoded_frames + extra) * frame_bytes;
            frames_out.copy_within(last_start..last_start + frame_bytes, dst);
        }
        finish_stage(device)?;
        let audio_wave = AudioDecoder::open(&dir, &stats, ord, rt)?.decode(&audio)?;
        finish_stage(device)?;
        Ok(Output {
            frames: frames_out,
            frame_count,
            audio: audio_wave,
            audio_rate: SAMPLE_RATE,
        })
    }

    /// Decodes reference media before Qwen3.5 loads so `check_fit` uses exact token counts and
    /// rejects invalid or audio-less files early; video pixels are dropped and audio PCM is kept.
    fn preflight_refs<'a>(
        groups: &'a [ReferenceGroup],
        first_frame: Option<&[u8]>,
        (height, width): (usize, usize),
    ) -> Result<(RefMedia<'a>, (usize, usize), EncoderPeaks)> {
        let [st, sh, sw] = SamplerConfig::OFFICIAL.vae_stride;
        let (mut bytes, mut videos, mut audios) = (Vec::new(), Vec::new(), Vec::new());
        let (mut vis_rows, mut aud_rows) = (0usize, 0usize);
        let mut peak = EncoderPeaks::default();
        if first_frame.is_some() {
            peak.visual(1, height, width);
        }
        for g in groups {
            let audio_item = match g {
                ReferenceGroup::Image(p) => {
                    let b = std::fs::read(p)
                        .with_context(|| format!("reading reference image {}", p.display()))?;
                    let (_, ih, iw) = prepare_reference_image(&b)?;
                    vis_rows += (ih / sh) * (iw / sw);
                    peak.visual(1, ih, iw);
                    bytes.push(b);
                    None
                }
                ReferenceGroup::Video { video, audio } => {
                    let (_, [vf, vh, vw]) = prepare_reference_video(video)?;
                    vis_rows += (1 + (vf - 1) / st) * (vh / sh) * (vw / sw);
                    peak.visual(vf, vh, vw);
                    let v_idx = videos.len();
                    videos.push(video.as_path());
                    audio
                        .as_deref()
                        .map(|a| (a, Some(v_idx), a == video.as_path()))
                }
                ReferenceGroup::Audio(a) => Some((a.as_path(), None, false)),
            };
            if let Some((a, parent, own)) = audio_item {
                let pcm = load_reference_audio(a, own)?;
                let n = pcm.len() / 2;
                aud_rows += n / 1024;
                peak.audio = peak.audio.max(audio_encoder_peak_bytes(n));
                audios.push((pcm, parent));
            }
        }
        Ok(((bytes, videos, audios), (vis_rows, aud_rows), peak))
    }

    /// Validates layout and VRAM/RAM fit before encoding `prompt`, encodes with Qwen3.5-27B and
    /// drops it, then opens the MAGI-2 pipeline and renders the clip.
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
        let ((ref_bytes, ref_videos, ref_audios), ref_rows, peak) =
            Self::preflight_refs(&groups, first_frame, (height, width))?;
        let text_encoder = root.join("text_encoder");
        let (ids, prompt_start) = crate::models::magi2::text_tokens(&text_encoder, prompt)?;
        Self::check_fit(
            root,
            &spec,
            (options.device, &options.runtime_dir),
            (height, width),
            (seconds, fps),
            ids.len().saturating_sub(prompt_start),
            (ref_rows, &peak),
        )?;
        if let Some(bytes) = first_frame {
            first_frame_pixels(bytes, (height, width))?;
        }
        let (runtime, ordinal) = (options.runtime_dir.clone(), options.device);
        let (_, _, suffix) =
            crate::models::magi2::encode_text_with_refs(&text_encoder, prompt, &groups, options)?;
        let text: Vec<f32> = suffix.iter().map(|v| v.to_f32()).collect();
        drop(suffix);
        let ref_slices: Vec<&[u8]> = ref_bytes.iter().map(Vec::as_slice).collect();
        let audio_slices: Vec<(&[f32], Option<usize>)> =
            ref_audios.iter().map(|(p, i)| (p.as_slice(), *i)).collect();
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
            ref_audios: &audio_slices,
        })
    }
}

#[cfg(test)]
mod tests;
