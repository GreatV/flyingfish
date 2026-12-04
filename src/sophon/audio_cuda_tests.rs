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
    let stored = super::narrow_audio("mel", &[bf16::from_f32(1.0), bf16::from_f32(-0.5)]).unwrap();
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
