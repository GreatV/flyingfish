//! Resident TPU MiniMax-H3 video session holding loaded DiT weights and compiled executables
//! across requests sharing one geometry and schedule, returning denormalized F32 decoder latents.

use super::{
    TpuDevice,
    plan::{BlockPlacement, TpuPlacementPlan},
    video_dit::{
        TpuVideoDit, TpuVideoDitOptions, VideoDitReport, VideoLatentsHandoff, decoder_handoff,
    },
};
use crate::minimax_h3::{AudioVaeSpec, Geometry, H3Spec, PackedLayout, VaeSpec};
use anyhow::{Result, ensure};
use half::bf16;
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Shape invariant that every request served by one [`TpuVideoSession`] must satisfy.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoSessionShape {
    pub height: usize,
    pub width: usize,
    pub frames: usize,
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    pub audio_latents: usize,
    pub text_rows: usize,
    pub condition_video_rows: usize,
    pub evaluations: usize,
    pub shifts: (f64, f64),
}

impl VideoSessionShape {
    pub fn from_parts(
        geometry: &Geometry,
        layout: &PackedLayout,
        evaluations: usize,
        shifts: (f64, f64),
    ) -> Self {
        Self {
            height: geometry.height,
            width: geometry.width,
            frames: geometry.frames,
            latent_frames: geometry.latent_frames,
            latent_height: geometry.latent_height,
            latent_width: geometry.latent_width,
            audio_latents: geometry.audio_latents,
            text_rows: layout.text_indices.len(),
            condition_video_rows: layout.condition_video_rows,
            evaluations,
            shifts,
        }
    }

    pub fn check(&self, other: &Self) -> Result<()> {
        ensure!(
            self == other,
            "TpuVideoSession shape mismatch: session={self:?} request={other:?}"
        );
        Ok(())
    }
}

/// Configuration for [`TpuVideoSession::load`].
#[derive(Clone, Debug, Default)]
pub struct TpuVideoSessionOptions {
    pub lora_path: Option<PathBuf>,
    pub hbm_reserve_bytes: u64,
    pub host_available_cap_bytes: Option<u64>,
    pub require_no_disk_spill: bool,
    pub dit_options: TpuVideoDitOptions,
}

/// Per-call telemetry returned by [`TpuVideoSession::render_latents`].
#[derive(Clone, Debug, Serialize)]
pub struct VideoSessionReport {
    pub call_index: usize,
    pub recompiled: bool,
    pub weights_reloaded: bool,
    pub dit_report: VideoDitReport,
}

/// Resident TPU video DiT session returning denormalized F32 video and audio latents across requests.
pub struct TpuVideoSession {
    shape: VideoSessionShape,
    geometry: Geometry,
    vae: VaeSpec,
    audio: AudioVaeSpec,
    dit: TpuVideoDit,
    calls_served: usize,
}

impl TpuVideoSession {
    /// Opens a resident video session for `(geometry, layout, evaluations, shifts)` on `dev`.
    /// When `opts.require_no_disk_spill` is set, errors explicitly if sensed HBM + host RAM cannot hold all blocks.
    pub fn load(
        dev: &TpuDevice,
        model_dir: &Path,
        geometry: &Geometry,
        layout: &PackedLayout,
        (evaluations, shifts): (usize, (f64, f64)),
        opts: TpuVideoSessionOptions,
    ) -> Result<Self> {
        let vae = VaeSpec::read(model_dir)?;
        let audio = AudioVaeSpec::read(model_dir)?;
        let shape = VideoSessionShape::from_parts(geometry, layout, evaluations, shifts);
        let mut dit_opts = opts.dit_options;
        dit_opts.hbm_reserve_bytes = dit_opts.hbm_reserve_bytes.max(opts.hbm_reserve_bytes);
        if opts.host_available_cap_bytes.is_some() {
            dit_opts.host_available_cap_bytes = opts.host_available_cap_bytes;
        }
        let transformer_dir = model_dir.join("transformer");
        let dit = TpuVideoDit::load(
            dev,
            &transformer_dir,
            opts.lora_path.as_deref(),
            layout,
            (evaluations, shifts),
            dit_opts,
        )?;
        if opts.require_no_disk_spill {
            let disk_blocks = dit.plan().count(BlockPlacement::DiskStreamed);
            ensure!(
                disk_blocks == 0,
                "TpuVideoSession rejected disk spill ({disk_blocks} blocks on disk; usable_hbm={} B, usable_host={} B)",
                dit.plan().usable_hbm_bytes,
                dit.plan().usable_host_bytes
            );
        }
        Ok(Self {
            shape,
            geometry: *geometry,
            vae,
            audio,
            dit,
            calls_served: 0,
        })
    }

    pub fn shape(&self) -> &VideoSessionShape {
        &self.shape
    }

    pub fn plan(&self) -> &TpuPlacementPlan {
        self.dit.plan()
    }

    pub fn spec(&self) -> &H3Spec {
        self.dit.spec()
    }

    pub fn calls_served(&self) -> usize {
        self.calls_served
    }

    /// Runs one request using the already-resident DiT weights and compiled executables,
    /// returning denormalized F32 NCTHW video latents and NCL stereo audio latents.
    pub fn render_latents(
        &mut self,
        dev: &TpuDevice,
        request_shape: &VideoSessionShape,
        raw_text: &[bf16],
        init_video_rows: &[f32],
        init_audio_rows: &[f32],
    ) -> Result<(VideoLatentsHandoff, VideoSessionReport)> {
        self.shape.check(request_shape)?;
        let sampled = self
            .dit
            .sample_latents(dev, raw_text, init_video_rows, init_audio_rows)?;
        let (video_latents, audio_latents) = decoder_handoff(
            (self.dit.spec(), &self.vae, &self.audio),
            (&self.geometry, self.dit.layout()),
            (&sampled.packed_video_rows, &sampled.packed_audio_rows),
        )?;
        let call_index = self.calls_served;
        self.calls_served += 1;
        let handoff = VideoLatentsHandoff {
            video_shape: [
                1,
                self.vae.latent_channels,
                self.geometry.latent_frames,
                self.geometry.latent_height,
                self.geometry.latent_width,
            ],
            video_latents,
            audio_shape: [2, self.audio.latent_channels, self.geometry.audio_latents],
            audio_latents,
            packed_video_rows: sampled.packed_video_rows,
            packed_audio_rows: sampled.packed_audio_rows,
            step0_video_velocity: sampled.step0_video_velocity,
            step0_audio_velocity: sampled.step0_audio_velocity,
            anchor_bit_diffs: sampled.anchor_bit_diffs,
        };
        let report = VideoSessionReport {
            call_index,
            recompiled: false,
            weights_reloaded: false,
            dit_report: sampled.report,
        };
        Ok((handoff, report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::minimax_h3::{KeyframeAnchor, TEXT_TAG};

    #[test]
    fn video_session_shape_rejects_mismatched_frames_text_or_shifts() -> Result<()> {
        let spec = H3Spec::parse(&serde_json::from_str(include_str!(
            "../../../tests/data/minimax-h3-transformer-config.json"
        ))?)?;
        let geom = Geometry::resolve(&spec, 768, 1344, 124)?;
        let tags = vec![TEXT_TAG; 1327];
        let layout = PackedLayout::build(&spec, &geom, &tags, &[KeyframeAnchor::First])?;
        let base = VideoSessionShape::from_parts(&geom, &layout, 8, (6.0, 3.0));
        assert!(base.check(&base).is_ok());

        let mut diff_frames = base.clone();
        diff_frames.frames = 141;
        assert!(base.check(&diff_frames).is_err());

        let mut diff_text = base.clone();
        diff_text.text_rows = 100;
        assert!(base.check(&diff_text).is_err());

        let mut diff_shifts = base.clone();
        diff_shifts.shifts = (12.0, 3.0);
        assert!(base.check(&diff_shifts).is_err());
        Ok(())
    }
}
