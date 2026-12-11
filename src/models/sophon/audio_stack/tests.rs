use super::{AudioActivation, AudioStack, ConvIn, conv2d, stride2_out};
use crate::test_support::{
    bf16_tensor, fill_bf16 as fill, max_abs_bf16 as max_abs, rmse_bf16 as rmse,
};
use half::bf16;

// Dated 2026-12-11: 2x worst pair across five publisher Qwen3ASREncoder+Proj arms
// {cpu_bf16, cpu_f32, cuda_bf16_def, cuda_bf16_math, cuda_f32} on [1, 7, 5120].
pub(crate) const AUDIO_STACK_BF16_F32_MAX_ABS: f32 = 0.171_875;
pub(crate) const AUDIO_STACK_ORIGINAL_MAX_ABS: f32 = 0.033_326_894;
pub(crate) const AUDIO_STACK_NORMAL_RMSE: f32 = 0.026_391_54;
pub(crate) const AUDIO_STACK_SHORT_MAX_ABS: f32 = 0.159_168_6;
pub(crate) const AUDIO_STACK_SHORT_RMSE: f32 = 0.026_869_74;
const AUDIO_STACK_TANH_MAX_ABS: f32 = 0.167_968_75;
const AUDIO_STACK_TANH_RMSE: f32 = 0.025_430_2;

pub(crate) fn skip_last_encoder_layer(stack: &mut AudioStack) {
    let last = stack.layers.last_mut().expect("non-empty audio layers");
    last.o_w.fill(bf16::ZERO);
    last.o_b.fill(bf16::ZERO);
    last.fc2_w.fill(bf16::ZERO);
    last.fc2_b.fill(bf16::ZERO);
}

#[test]
fn tiny_conv_matches_the_publisher_bf16_bits() {
    assert_eq!(stride2_out(stride2_out(stride2_out(100))), 13);
    let got = conv2d(ConvIn {
        x: &fill(24),
        batch: 1,
        in_channels: 1,
        height: 4,
        width: 6,
        weight: &fill(18),
        bias: &fill(2),
        out_channels: 2,
        activation: AudioActivation::GeluExact,
    })
    .unwrap();
    let expect = [
        0xBDE2u16, 0xBDAF, 0xBDF6, 0xBE20, 0xBE2D, 0xBE2E, 0xBE2E, 0xBE2C, 0xBE2C, 0xBDEB, 0xBDD7,
        0xBE16,
    ]
    .map(bf16::from_bits);
    assert_eq!(got, expect);
}

#[test]
#[ignore = "requires FF_SOPHON_ROOT and FF_SOPHON_M2_AUDIO"]
fn sophon_audio_stack_matches_publisher_bf16() {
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
    assert_eq!(mel, fill(128 * 100));
    let y_bf16 = bf16_tensor(&file, "y_bf16");
    let y_tanh = bf16_tensor(&file, "y_tanh");
    let y_short = bf16_tensor(&file, "y_short");
    let got = stack
        .forward_chunk(&mel, AudioActivation::GeluExact, false)
        .unwrap();
    assert_eq!(got.len(), 7 * 5120);
    assert!(
        got.iter().all(|value| value.is_finite()),
        "non-finite audio"
    );
    let exact_err = max_abs(&got, &y_bf16);
    let exact_rmse = rmse(&got, &y_bf16);
    println!(
        "SOPHON_AUDIO_CPU_NORMAL max_abs={exact_err:.6e} (tau={AUDIO_STACK_BF16_F32_MAX_ABS:.6e}, original_tau={AUDIO_STACK_ORIGINAL_MAX_ABS:.6e}) rmse={exact_rmse:.6e} (tau={AUDIO_STACK_NORMAL_RMSE:.6e})"
    );
    assert!(
        exact_err <= AUDIO_STACK_BF16_F32_MAX_ABS && exact_rmse <= AUDIO_STACK_NORMAL_RMSE,
        "audio stack max_abs={exact_err} rmse={exact_rmse}"
    );
    let tanh = stack
        .forward_chunk(&mel, AudioActivation::GeluPytorchTanh, false)
        .unwrap();
    let tanh_err = max_abs(&tanh, &y_tanh);
    let tanh_rmse = rmse(&tanh, &y_tanh);
    println!(
        "SOPHON_AUDIO_CPU_TANH max_abs={tanh_err:.6e} (tau={AUDIO_STACK_TANH_MAX_ABS:.6e}) rmse={tanh_rmse:.6e} (tau={AUDIO_STACK_TANH_RMSE:.6e})"
    );
    assert!(
        tanh_err <= AUDIO_STACK_TANH_MAX_ABS && tanh_rmse <= AUDIO_STACK_TANH_RMSE,
        "tanh conv max_abs={tanh_err} rmse={tanh_rmse}"
    );
    let short = stack
        .forward_chunk(&mel, AudioActivation::GeluExact, true)
        .unwrap();
    let short_err = max_abs(&short, &y_short);
    let short_rmse = rmse(&short, &y_short);
    println!(
        "SOPHON_AUDIO_CPU_SHORT max_abs={short_err:.6e} (tau={AUDIO_STACK_SHORT_MAX_ABS:.6e}) rmse={short_rmse:.6e} (tau={AUDIO_STACK_SHORT_RMSE:.6e})"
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
    assert_ne!(got, tanh);
    assert_ne!(got, short);
    // Near-scale control: skipping encoder layer 17 must fail the RMSE bound by >10x.
    skip_last_encoder_layer(&mut stack);
    let skipped = stack
        .forward_chunk(&mel, AudioActivation::GeluExact, false)
        .unwrap();
    let skip_max = max_abs(&skipped, &y_bf16);
    let skip_rmse = rmse(&skipped, &y_bf16);
    println!(
        "SOPHON_AUDIO_CPU_SKIP_LAYER17_CONTROL max_abs={skip_max:.6e} ({:.2}x) rmse={skip_rmse:.6e} ({:.2}x)",
        skip_max / AUDIO_STACK_BF16_F32_MAX_ABS,
        skip_rmse / AUDIO_STACK_NORMAL_RMSE
    );
    assert!(
        skip_rmse > 10.0 * AUDIO_STACK_NORMAL_RMSE && skip_max > 5.0 * AUDIO_STACK_BF16_F32_MAX_ABS,
        "skip-layer17 control did not discriminate: max_abs={skip_max} rmse={skip_rmse}"
    );
}
