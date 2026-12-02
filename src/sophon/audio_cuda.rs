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
mod tests {
    use super::super::audio::{AudioActivation, AudioEncoderLayer, AudioProjector};
    use super::super::audio_stack::AudioStack;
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
    fn narrow_audio_rejects_non_finite_and_fp16_overflow() {
        let stored =
            super::narrow_audio("mel", &[bf16::from_f32(1.0), bf16::from_f32(-0.5)]).unwrap();
        assert_eq!(stored[0].to_bits(), half::f16::from_f32(1.0).to_bits());
        assert_ne!(stored[0].to_bits(), bf16::from_f32(1.0).to_bits());
        let decoded = super::decode_stored_half(&stored).unwrap();
        assert_eq!(decoded[0].to_bits(), bf16::from_f32(1.0).to_bits());
        assert_eq!(decoded[1].to_bits(), bf16::from_f32(-0.5).to_bits());
        assert!(super::narrow_audio("mel", &[bf16::from_f32(32768.0)]).is_ok());
        assert!(super::narrow_audio("mel", &[bf16::from_f32(100_000.0)]).is_err());
        assert!(super::narrow_audio("mel", &[bf16::NAN]).is_err());
        assert!(super::narrow_audio("mel", &[bf16::INFINITY]).is_err());
        let inf_bits = bf16::from_bits(0x7c00);
        assert!(super::decode_stored_half(&[inf_bits]).is_err());
    }

    #[test]
    fn expect_stack_rejects_short_conv_bias_and_layer_weights() {
        fn zeros(n: usize) -> Vec<bf16> {
            vec![bf16::ZERO; n]
        }
        fn layer() -> AudioEncoderLayer {
            let dim = 896;
            let ffn = 3584;
            AudioEncoderLayer {
                activation: AudioActivation::GeluExact,
                heads: 14,
                norm1_w: zeros(dim),
                norm1_b: zeros(dim),
                q_w: zeros(dim * dim),
                q_b: zeros(dim),
                k_w: zeros(dim * dim),
                k_b: zeros(dim),
                v_w: zeros(dim * dim),
                v_b: zeros(dim),
                o_w: zeros(dim * dim),
                o_b: zeros(dim),
                norm2_w: zeros(dim),
                norm2_b: zeros(dim),
                fc1_w: zeros(ffn * dim),
                fc1_b: zeros(ffn),
                fc2_w: zeros(dim * ffn),
                fc2_b: zeros(dim),
            }
        }
        let mut stack = AudioStack {
            mel_bins: 128,
            conv_hidden: 480,
            d_model: 896,
            n_window: 50,
            n_window_infer: 800,
            max_positions: 13,
            conv1_w: zeros(480 * 9),
            conv1_b: zeros(480),
            conv2_w: zeros(480 * 480 * 9),
            conv2_b: zeros(480),
            conv3_w: zeros(480 * 480 * 9),
            conv3_b: zeros(480),
            conv_out_w: zeros(896 * 7680),
            layers: (0..18).map(|_| layer()).collect(),
            ln_post_w: zeros(896),
            ln_post_b: zeros(896),
            projector: AudioProjector {
                stack: 2,
                ln_pre: zeros(1792),
                linear_1: zeros(4096 * 1792),
                ln_mid: zeros(2048),
                linear_2: zeros(5120 * 2048),
            },
        };
        assert!(super::expect_stack(&stack).is_ok());
        fn check(
            stack: &mut AudioStack,
            edit: impl FnOnce(&mut AudioStack),
            undo: impl FnOnce(&mut AudioStack),
        ) {
            edit(stack);
            assert!(super::expect_stack(stack).is_err());
            undo(stack);
            assert!(super::expect_stack(stack).is_ok());
        }
        check(
            &mut stack,
            |s| {
                s.conv1_b.pop();
            },
            |s| {
                s.conv1_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.conv2_b.pop();
            },
            |s| {
                s.conv2_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.conv3_b.pop();
            },
            |s| {
                s.conv3_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].q_w.pop();
            },
            |s| {
                s.layers[0].q_w.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].k_w.pop();
            },
            |s| {
                s.layers[0].k_w.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].v_w.pop();
            },
            |s| {
                s.layers[0].v_w.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].o_w.pop();
            },
            |s| {
                s.layers[0].o_w.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].norm1_w.pop();
            },
            |s| {
                s.layers[0].norm1_w.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].norm1_b.pop();
            },
            |s| {
                s.layers[0].norm1_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].norm2_w.pop();
            },
            |s| {
                s.layers[0].norm2_w.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].norm2_b.pop();
            },
            |s| {
                s.layers[0].norm2_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].q_b.pop();
            },
            |s| {
                s.layers[0].q_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].k_b.pop();
            },
            |s| {
                s.layers[0].k_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].v_b.pop();
            },
            |s| {
                s.layers[0].v_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].o_b.pop();
            },
            |s| {
                s.layers[0].o_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].fc1_w.pop();
            },
            |s| {
                s.layers[0].fc1_w.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].fc1_b.pop();
            },
            |s| {
                s.layers[0].fc1_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].fc2_w.pop();
            },
            |s| {
                s.layers[0].fc2_w.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[0].fc2_b.pop();
            },
            |s| {
                s.layers[0].fc2_b.push(bf16::ZERO);
            },
        );
        check(
            &mut stack,
            |s| {
                s.layers[1].heads = 13;
            },
            |s| {
                s.layers[1].heads = 14;
            },
        );
        check(
            &mut stack,
            |s| s.layers[1].activation = AudioActivation::GeluPytorchTanh,
            |s| s.layers[1].activation = AudioActivation::GeluExact,
        );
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
