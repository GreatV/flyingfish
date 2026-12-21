mod encoder;
mod encoder_ops;
mod raw;

use crate::backend::gpu::Device;
use crate::backend::gpu::models::vision::EncodedImages;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::linear::ClippedLinear;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream};
use crate::media::vision_input::AudioClip;
#[cfg(test)]
use crate::media::vision_input::AudioSlot;
use crate::media::vision_input::MultimodalInput;
use crate::media::vision_input::PositionPlan;
use crate::model_spec::AudioConfig;
use crate::model_spec::AudioEncoderConfig;
use crate::model_spec::ModelSpec;
use anyhow::{Context, Result, ensure};
#[cfg(test)]
use encoder::{ClipHostBuffers, WorkspaceLayout, prepare_clip_host};
pub(in crate::backend::gpu) use encoder::{EncoderAudioRequest, EncoderAudioRuntime};
use half::bf16;
pub(in crate::backend::gpu) use raw::{RawAudioEmbedder, RawAudioRequest};
#[cfg(all(test, feature = "cuda"))]
use raw::{RawAudioInput, raw_half_samples};
use std::sync::Arc;

const MAX_AUDIO_MASK_FRAMES: usize = 3000;

fn active_frames(clip: &AudioClip<'_>) -> Result<usize> {
    clip.mask
        .iter()
        .rposition(|&valid| valid)
        .map(|last| last + 1)
        .context("audio clip has no valid frames")
}

fn ensure_supported_encoder_arch(arch: &crate::backend::setup::DeviceArchitecture) -> Result<()> {
    ensure!(
        !arch.fp16_stored_half(),
        "Gemma4 audio encoder requires native BF16 support; device architecture {arch} uses FP16 stored half"
    );
    Ok(())
}

fn validate_encoder_config(a: &AudioEncoderConfig, model_hidden: u32) -> Result<(u32, u32)> {
    ensure!(
        a.heads > 0 && a.heads <= 65_535,
        "audio encoder heads {} outside valid grid range 1..=65535",
        a.heads
    );
    ensure!(
        a.heads.checked_mul(128) == Some(a.hidden),
        "audio encoder hidden {} must equal heads ({}) * 128",
        a.hidden,
        a.heads
    );
    ensure!(
        a.hidden.checked_mul(4).is_some(),
        "audio encoder expanded hidden overflow"
    );
    ensure!(
        a.output > 0 && model_hidden > 0 && a.conv_kernel > 0,
        "audio encoder dimensions must be positive"
    );
    ensure!(
        a.subsample_channels[0] > 0 && a.subsample_channels[1] > 0,
        "audio encoder subsample channels must be positive"
    );
    ensure!(
        a.subsample_channels[0].checked_mul(9).is_some(),
        "audio encoder subsample0 patch width overflow"
    );
    let input_width = a.subsample_channels[1]
        .checked_mul(32)
        .context("audio encoder input projection width overflow")?;
    ensure!(
        a.chunk > 0 && a.context_left >= 2 && a.context_right == 0,
        "audio encoder requires chunk > 0, context_left >= 2, context_right == 0"
    );
    let context = a
        .chunk
        .checked_add(a.context_left)
        .and_then(|n| n.checked_sub(1))
        .context("audio encoder attention context overflow")?;
    let relative_rows = context / 2 + 1;
    ensure!(
        context <= 32 && a.context_left - 1 <= relative_rows,
        "audio encoder attention context={context} exceeds kernel limit 32 or relative_rows={relative_rows}"
    );
    ensure!(
        a.rms_eps.is_finite() && a.rms_eps > 0.0,
        "audio encoder rms_eps must be finite and positive"
    );
    ensure!(
        a.logit_cap.is_finite() && a.logit_cap > 0.0,
        "audio encoder logit_cap must be finite and positive"
    );
    ensure!(
        a.invalid_logit.is_finite(),
        "audio encoder invalid_logit must be finite"
    );
    ensure!(
        a.gradient_clip.is_finite()
            && a.gradient_clip > 0.0
            && bf16::from_f32(a.gradient_clip).is_finite(),
        "audio encoder gradient_clip must be finite and positive in BF16"
    );
    ensure!(
        a.residual_weight.is_finite(),
        "audio encoder residual_weight must be finite"
    );
    Ok((relative_rows, input_width))
}

pub(crate) fn relative_positions(rows: u32, width: u32) -> Result<Vec<bf16>> {
    ensure!(
        rows > 0 && width >= 4 && width.is_multiple_of(2),
        "relative position shape invalid"
    );
    let half = (width / 2) as usize;
    let total = (rows as usize)
        .checked_mul(width as usize)
        .context("relative position table overflow")?;
    let increment = -(10000_f64.ln() / f64::from(width / 2 - 1)) as f32;
    let inverse: Vec<f32> = (0..half)
        .map(|d| {
            let index = bf16::from_f32(d as f32).to_f32();
            let exponent = bf16::from_f32(index * increment).to_f32();
            bf16::from_f32(exponent.exp()).to_f32()
        })
        .collect();
    let mut out = Vec::with_capacity(total);
    for row in 0..rows {
        let position = bf16::from_f32((rows - 1 - row) as f32).to_f32();
        for &inv in &inverse {
            let phase = bf16::from_f32(position * inv).to_f32();
            out.push(bf16::from_f32(phase.sin()));
        }
        for &inv in &inverse {
            let phase = bf16::from_f32(position * inv).to_f32();
            out.push(bf16::from_f32(phase.cos()));
        }
    }
    Ok(out)
}

struct FeedForward {
    pre: CudaSlice<bf16>,
    post: CudaSlice<bf16>,
    up: ClippedLinear,
    down: ClippedLinear,
}

struct Block {
    ff: [FeedForward; 2],
    pre_attention: CudaSlice<bf16>,
    post_attention: CudaSlice<bf16>,
    final_norm: CudaSlice<bf16>,
    projections: [ClippedLinear; 4],
    relative: CudaSlice<bf16>,
    scale: CudaSlice<bf16>,
    conv_pre: CudaSlice<bf16>,
    conv_norm: CudaSlice<bf16>,
    conv_start: ClippedLinear,
    conv_end: ClippedLinear,
    depthwise: CudaSlice<bf16>,
}

struct AudioOps {
    patch: CudaFunction,
    activation: CudaFunction,
    depthwise: CudaFunction,
    attention: CudaFunction,
    branch: CudaFunction,
    residual: CudaFunction,
    clamp: CudaFunction,
    gather: CudaFunction,
}

pub(in crate::backend::gpu) enum AudioRuntime {
    Encoder(Box<EncoderAudioRuntime>),
    Raw(Box<RawAudioEmbedder>),
}

pub(in crate::backend::gpu) enum AudioRequest {
    Encoder(Box<EncoderAudioRequest>),
    Raw(Box<RawAudioRequest>),
}

impl AudioRuntime {
    pub(in crate::backend::gpu) fn from_catalog(
        model: &ModelSpec,
        catalog: &mut WeightCatalog,
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
    ) -> Result<Self> {
        match model
            .audio
            .as_ref()
            .context("audio configuration missing")?
        {
            AudioConfig::Encoder(_) => Ok(Self::Encoder(Box::new(
                EncoderAudioRuntime::from_catalog(model, catalog, device, blas, common)?,
            ))),
            AudioConfig::Raw(_) => Ok(Self::Raw(Box::new(RawAudioEmbedder::from_catalog(
                model, catalog, device, common,
            )?))),
        }
    }

    pub(in crate::backend::gpu) fn request_bytes(
        model: &ModelSpec,
        input: &MultimodalInput<'_>,
        positions: &PositionPlan,
        capacity: usize,
    ) -> Result<[usize; 2]> {
        match model
            .audio
            .as_ref()
            .context("audio configuration missing")?
        {
            AudioConfig::Encoder(_) => {
                Ok([EncoderAudioRuntime::request_bytes(model, input, capacity)?; 2])
            }
            AudioConfig::Raw(_) => RawAudioEmbedder::request_bytes(model, positions),
        }
    }

    pub(in crate::backend::gpu) fn empty_features(
        &self,
        device: &Device,
        positions: PositionPlan,
    ) -> Result<EncodedImages> {
        match self {
            Self::Encoder(runtime) => runtime.empty_features(device, positions),
            Self::Raw(runtime) => runtime.empty_features(device, positions),
        }
    }

    pub(in crate::backend::gpu) fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: &PositionPlan,
    ) -> Result<AudioRequest> {
        match self {
            Self::Encoder(runtime) => Ok(AudioRequest::Encoder(Box::new(
                runtime.prepare(device, blas, input, positions)?,
            ))),
            Self::Raw(runtime) => Ok(AudioRequest::Raw(Box::new(
                runtime.prepare(device, blas, input, positions)?,
            ))),
        }
    }

    pub(in crate::backend::gpu) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: AudioRequest,
        features: &CudaSlice<bf16>,
        trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<()> {
        match (self, request) {
            (Self::Encoder(runtime), AudioRequest::Encoder(request)) => {
                runtime.encode(stream, blas, *request, features, trace)
            }
            (Self::Raw(runtime), AudioRequest::Raw(request)) => {
                runtime.encode(stream, blas, *request, features, trace)
            }
            _ => anyhow::bail!("audio request belongs to a different frontend"),
        }
    }
}

#[cfg(test)]
mod tests;
