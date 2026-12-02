//! Host entry for one Sophon audio chunk on the shared GPU ops.
//! Batch is 1. Mel is 128 by 100. The chunk has 13 positions.

#[cfg(any(feature = "cuda", feature = "rocm"))]
use super::audio::AudioActivation;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use super::audio_stack::AudioStack;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use anyhow::{Result, ensure};
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
use half::bf16;

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
fn audio_scale() -> f32 {
    bf16::from_f32((64f32).powf(-0.5)).to_f32()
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
mod tests {
    use super::audio_scale;
    use crate::sophon::{
        AUDIO_STACK_BF16_F32_MAX_ABS, ENCODER_BF16_F32_MAX_ABS, PROJECTOR_BF16_F32_MAX_ABS,
    };
    use half::bf16;

    #[test]
    fn audio_scale_is_bf16_head_dim_rsqrt() {
        let scale = audio_scale();
        assert_eq!(scale, 0.125);
        assert_eq!(scale, bf16::from_f32((64f32).powf(-0.5)).to_f32());
    }

    #[test]
    fn stride2_matches_speech_conv2d_f32() {
        let kernel = |n: usize| (n + 1 + 1 - 3) / 2 + 1;
        let host = |n: usize| n.div_ceil(2);
        for n in [128, 100, 64, 50, 32, 25, 16, 13] {
            assert_eq!(kernel(n), host(n), "{n}");
        }
    }

    #[test]
    fn nchw_nhwc_transpose_index_is_not_square() {
        let channels = 16i64;
        let length = 13i64;
        let c = 2i64;
        let t = 3i64;
        let input = c * length + t;
        let output = t * channels + c;
        assert_eq!(input, 29);
        assert_eq!(output, 50);
        assert_ne!(input, output);
    }

    #[test]
    fn permute_time_matches_transpose_bf16() {
        let channels = 2usize;
        let freq = 16usize;
        let time = 13usize;
        let width = channels * freq;
        let channel = 1usize;
        let bin = 4usize;
        let step = 7usize;
        let src = (channel * freq + bin) * time + step;
        let dst = step * width + channel * freq + bin;
        let row = channel * freq + bin;
        let transposed = step * width + row;
        assert_eq!(dst, transposed);
        assert_eq!(src, row * time + step);
        assert_ne!(src, dst);
    }

    #[test]
    fn pack_heads_index_is_head_major() {
        let tokens = 3usize;
        let heads = 2usize;
        let hd = 2usize;
        let t = 1usize;
        let h = 1usize;
        let d = 1usize;
        let input = t * (heads * hd) + h * hd + d;
        let output = h * tokens * hd + t * hd + d;
        assert_eq!(input, 7);
        assert_eq!(output, 9);
        assert_ne!(input, output);
    }

    #[test]
    fn projector_stack_gathers_even_and_odd_frames() {
        let frame = 896usize;
        let pitch = 1792usize;
        let rows = 7usize;
        for row in 0..rows {
            assert_eq!(row * pitch, (2 * row) * frame);
        }
        for row in 0..(rows - 1) {
            assert_eq!(row * pitch + frame, (2 * row + 1) * frame);
        }
        let frames = 13usize;
        let even_end = (rows - 1) * pitch + frame;
        let odd_end = (rows - 2) * pitch + frame + frame;
        assert_eq!(even_end, frames * frame);
        assert!(odd_end < frames * frame);
        assert_eq!(6 * pitch / frame, 12);
        assert_eq!(5 * pitch / frame + 1, 11);
    }

    #[test]
    fn frozen_audio_floors_keep_their_bits() {
        assert_eq!(AUDIO_STACK_BF16_F32_MAX_ABS.to_bits(), 0x3d08_81c8);
        assert_eq!(ENCODER_BF16_F32_MAX_ABS.to_bits(), 0x3c89_5c00);
        assert_eq!(PROJECTOR_BF16_F32_MAX_ABS.to_bits(), 0x3c59_e400);
    }
}

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
mod published {
    use super::forward_audio_chunk;
    use crate::sophon::{AUDIO_STACK_BF16_F32_MAX_ABS, AudioStack};
    use half::bf16;

    #[test]
    #[ignore = "requires FF_SOPHON_ROOT and FF_SOPHON_M2_AUDIO"]
    fn sophon_audio_cuda_matches_publisher_bf16() {
        let root = std::env::var_os("FF_SOPHON_ROOT").unwrap_or_else(|| panic!("FF_SOPHON_ROOT"));
        let reference =
            std::env::var_os("FF_SOPHON_M2_AUDIO").unwrap_or_else(|| panic!("FF_SOPHON_M2_AUDIO"));
        let audio = std::path::Path::new(&root)
            .join("Sophon-Realtime-32B-Tag/thinker/audio/model.safetensors");
        let stack = AudioStack::load(&audio).unwrap();
        let bytes = std::fs::read(&reference).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let mel = bf16_tensor(&file, "mel");
        assert_eq!(mel.len(), 128 * 100);
        let got = forward_audio_chunk(&stack, &mel, false).unwrap();
        assert_eq!(got.len(), 7 * 5120);
        assert!(
            got.iter().all(|value| value.is_finite()),
            "non-finite audio"
        );
        let exact_err = max_abs(&got, &bf16_tensor(&file, "y_bf16"));
        assert!(
            exact_err <= AUDIO_STACK_BF16_F32_MAX_ABS,
            "audio stack max_abs {exact_err}"
        );
        let short = forward_audio_chunk(&stack, &mel, true).unwrap();
        let short_err = max_abs(&short, &bf16_tensor(&file, "y_short"));
        assert!(
            short_err <= AUDIO_STACK_BF16_F32_MAX_ABS,
            "short cu max_abs {short_err}"
        );
        let separated = max_abs(&got, &bf16_tensor(&file, "y_short"));
        assert!(
            separated > AUDIO_STACK_BF16_F32_MAX_ABS,
            "short control {separated}"
        );
        assert_ne!(got, short);
    }

    fn max_abs(a: &[bf16], b: &[bf16]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(left, right)| (left.to_f32() - right.to_f32()).abs())
            .fold(0.0, f32::max)
    }

    fn bf16_tensor(file: &safetensors::SafeTensors<'_>, name: &str) -> Vec<bf16> {
        let view = file.tensor(name).unwrap();
        assert_eq!(view.dtype(), safetensors::Dtype::BF16, "{name}");
        view.data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| bf16::from_le_bytes([chunk[0], chunk[1]]))
            .collect()
    }
}
