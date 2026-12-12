use super::audio_scale;
use crate::models::sophon::audio::AudioActivation;
use crate::models::sophon::audio::AudioEncoderLayer;
use crate::models::sophon::audio::AudioProjector;
use crate::models::sophon::audio_stack::AudioStack;
use half::bf16;

#[test]
fn narrow_audio_rejects_non_finite_and_fp16_overflow() {
    assert_eq!(audio_scale(), 0.125);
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
    check(
        &mut stack,
        |s| {
            s.conv1_b.pop();
        },
        |s| s.conv1_b.push(bf16::ZERO),
    );
    check(
        &mut stack,
        |s| {
            s.layers[0].q_w.pop();
        },
        |s| s.layers[0].q_w.push(bf16::ZERO),
    );
    check(
        &mut stack,
        |s| {
            s.layers[0].q_b.pop();
        },
        |s| s.layers[0].q_b.push(bf16::ZERO),
    );
    check(
        &mut stack,
        |s| {
            s.layers[0].norm1_w.pop();
        },
        |s| s.layers[0].norm1_w.push(bf16::ZERO),
    );
    check(
        &mut stack,
        |s| {
            s.layers[0].fc1_w.pop();
        },
        |s| s.layers[0].fc1_w.push(bf16::ZERO),
    );
    check(
        &mut stack,
        |s| s.layers[1].heads = 13,
        |s| s.layers[1].heads = 14,
    );
    check(
        &mut stack,
        |s| s.layers[1].activation = AudioActivation::GeluPytorchTanh,
        |s| s.layers[1].activation = AudioActivation::GeluExact,
    );
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "requires FF_SOPHON_ROOT and FF_SOPHON_M2_AUDIO"]
fn sophon_audio_cuda_matches_publisher_bf16() {
    use super::forward_audio_chunk;
    use crate::models::sophon::audio_stack::tests::{
        AUDIO_STACK_BF16_F32_MAX_ABS, AUDIO_STACK_NORMAL_RMSE, AUDIO_STACK_ORIGINAL_MAX_ABS,
        AUDIO_STACK_SHORT_MAX_ABS, AUDIO_STACK_SHORT_RMSE, skip_last_encoder_layer,
    };
    use crate::test_support::{bf16_tensor, max_abs_bf16 as max_abs, rmse_bf16 as rmse};

    let root = std::env::var_os("FF_SOPHON_ROOT").unwrap_or_else(|| panic!("FF_SOPHON_ROOT"));
    let reference =
        std::env::var_os("FF_SOPHON_M2_AUDIO").unwrap_or_else(|| panic!("FF_SOPHON_M2_AUDIO"));
    let audio =
        std::path::Path::new(&root).join("Sophon-Realtime-32B-Tag/thinker/audio/model.safetensors");
    let mut stack = AudioStack::load(&audio).unwrap();
    let bytes = std::fs::read(&reference).unwrap();
    let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let mel = bf16_tensor(&file, "mel");
    assert_eq!(mel.len(), 128 * 100);
    let y_bf16 = bf16_tensor(&file, "y_bf16");
    let y_short = bf16_tensor(&file, "y_short");
    let got = forward_audio_chunk(&stack, &mel, false).unwrap();
    assert_eq!(got.len(), 7 * 5120);
    assert!(
        got.iter().all(|value| value.is_finite()),
        "non-finite audio"
    );
    let exact_err = max_abs(&got, &y_bf16);
    let exact_rmse = rmse(&got, &y_bf16);
    println!(
        "SOPHON_AUDIO_CUDA_NORMAL max_abs={exact_err:.6e} (tau={AUDIO_STACK_BF16_F32_MAX_ABS:.6e}, original_tau={AUDIO_STACK_ORIGINAL_MAX_ABS:.6e}) rmse={exact_rmse:.6e} (tau={AUDIO_STACK_NORMAL_RMSE:.6e})"
    );
    assert!(
        exact_err <= AUDIO_STACK_BF16_F32_MAX_ABS && exact_rmse <= AUDIO_STACK_NORMAL_RMSE,
        "audio stack max_abs={exact_err} rmse={exact_rmse}"
    );
    let short = forward_audio_chunk(&stack, &mel, true).unwrap();
    let short_err = max_abs(&short, &y_short);
    let short_rmse = rmse(&short, &y_short);
    println!(
        "SOPHON_AUDIO_CUDA_SHORT max_abs={short_err:.6e} (tau={AUDIO_STACK_SHORT_MAX_ABS:.6e}) rmse={short_rmse:.6e} (tau={AUDIO_STACK_SHORT_RMSE:.6e})"
    );
    assert!(
        short_err <= AUDIO_STACK_SHORT_MAX_ABS && short_rmse <= AUDIO_STACK_SHORT_RMSE,
        "short cu max_abs={short_err} rmse={short_rmse}"
    );
    let separated = max_abs(&got, &y_short);
    assert!(
        separated > 10.0 * AUDIO_STACK_BF16_F32_MAX_ABS,
        "short control {separated} <= 10x tau"
    );
    assert_ne!(got, short);
    // Near-scale control: skipping encoder layer 17 must fail the RMSE bound by >10x.
    skip_last_encoder_layer(&mut stack);
    let skipped = forward_audio_chunk(&stack, &mel, false).unwrap();
    let skip_max = max_abs(&skipped, &y_bf16);
    let skip_rmse = rmse(&skipped, &y_bf16);
    println!(
        "SOPHON_AUDIO_CUDA_SKIP_LAYER17_CONTROL max_abs={skip_max:.6e} ({:.2}x) rmse={skip_rmse:.6e} ({:.2}x)",
        skip_max / AUDIO_STACK_BF16_F32_MAX_ABS,
        skip_rmse / AUDIO_STACK_NORMAL_RMSE
    );
    assert!(
        skip_rmse > 10.0 * AUDIO_STACK_NORMAL_RMSE && skip_max > 5.0 * AUDIO_STACK_BF16_F32_MAX_ABS,
        "skip-layer17 control did not discriminate: max_abs={skip_max} rmse={skip_rmse}"
    );
}
