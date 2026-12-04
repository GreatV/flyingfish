//! Host entry for one Sophon audio chunk on the shared GPU ops.
//! Batch is 1. Mel is 128 by 100. The chunk has 13 positions.

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
use super::audio::AudioActivation;
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
use super::audio_stack::AudioStack;
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
use anyhow::{Result, bail, ensure};
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
use half::bf16;

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
fn audio_scale() -> f32 {
    bf16::from_f32((64f32).powf(-0.5)).to_f32()
}

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) fn narrow_audio(name: &str, values: &[bf16]) -> Result<Vec<bf16>> {
    let mut out = Vec::with_capacity(values.len());
    for (index, value) in values.iter().copied().enumerate() {
        let x = value.to_f32();
        if !x.is_finite() {
            bail!("non-finite {name} index {index}");
        }
        if x.abs() > 65504.0 {
            bail!("{name} index {index} exceeds fp16 finite range");
        }
        out.push(bf16::from_bits(half::f16::from_f32(x).to_bits()));
    }
    Ok(out)
}

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) fn decode_stored_half(values: &[bf16]) -> Result<Vec<bf16>> {
    let mut out = Vec::with_capacity(values.len());
    for (index, value) in values.iter().copied().enumerate() {
        let x = half::f16::from_bits(value.to_bits()).to_f32();
        if !x.is_finite() {
            bail!("non-finite audio output index {index}");
        }
        out.push(bf16::from_f32(x));
    }
    Ok(out)
}

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) fn expect_stack(stack: &AudioStack) -> Result<()> {
    const CONV_HIDDEN: usize = 480;
    const D_MODEL: usize = 896;
    const FFN: usize = 3584;
    ensure!(
        stack.mel_bins == 128
            && stack.conv_hidden == CONV_HIDDEN
            && stack.d_model == D_MODEL
            && stack.n_window == 50
            && stack.max_positions == 13
            && stack.layers.len() == 18
            && stack.conv1_w.len() == CONV_HIDDEN * 9
            && stack.conv1_b.len() == CONV_HIDDEN
            && stack.conv2_w.len() == CONV_HIDDEN * CONV_HIDDEN * 9
            && stack.conv2_b.len() == CONV_HIDDEN
            && stack.conv3_w.len() == CONV_HIDDEN * CONV_HIDDEN * 9
            && stack.conv3_b.len() == CONV_HIDDEN
            && stack.conv_out_w.len() == D_MODEL * 7680
            && stack.ln_post_w.len() == D_MODEL
            && stack.ln_post_b.len() == D_MODEL
            && stack.projector.stack == 2
            && stack.projector.ln_pre.len() == 1792
            && stack.projector.linear_1.len() == 4096 * 1792
            && stack.projector.ln_mid.len() == 2048
            && stack.projector.linear_2.len() == 5120 * 2048,
        "audio stack shape"
    );
    ensure!(
        stack.layers.iter().all(|layer| {
            layer.activation == AudioActivation::GeluExact
                && layer.heads == 14
                && layer.norm1_w.len() == D_MODEL
                && layer.norm1_b.len() == D_MODEL
                && layer.q_w.len() == D_MODEL * D_MODEL
                && layer.q_b.len() == D_MODEL
                && layer.k_w.len() == D_MODEL * D_MODEL
                && layer.k_b.len() == D_MODEL
                && layer.v_w.len() == D_MODEL * D_MODEL
                && layer.v_b.len() == D_MODEL
                && layer.o_w.len() == D_MODEL * D_MODEL
                && layer.o_b.len() == D_MODEL
                && layer.norm2_w.len() == D_MODEL
                && layer.norm2_b.len() == D_MODEL
                && layer.fc1_w.len() == FFN * D_MODEL
                && layer.fc1_b.len() == FFN
                && layer.fc2_w.len() == D_MODEL * FFN
                && layer.fc2_b.len() == D_MODEL
        }),
        "audio layer shape"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn forward_audio_chunk(
    stack: &AudioStack,
    mel: &[bf16],
    split_last: bool,
) -> Result<Vec<bf16>> {
    use crate::backend::cuda::Device;
    use crate::backend::cuda::sophon_audio::AudioCuda;
    ensure!(
        mel.len() == stack.mel_bins * stack.n_window * 2,
        "audio chunk length"
    );
    ensure!(
        stack
            .layers
            .iter()
            .all(|layer| layer.activation == AudioActivation::GeluExact),
        "audio activation"
    );
    ensure!(
        stack.max_positions == 13 && stack.d_model == 896 && stack.n_window == 50,
        "audio stack shape"
    );
    let table = super::audio_stack::sinusoid(13, 896)?;
    let device = Device::new(0)?;
    let mut audio = AudioCuda::open(&device, stack, &table, audio_scale())?;
    audio.forward(mel, split_last)
}

#[cfg(test)]
#[path = "audio_cuda_tests.rs"]
mod tests;

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
#[path = "audio_cuda_published.rs"]
mod published;
