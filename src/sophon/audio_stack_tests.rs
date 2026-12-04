use super::{
    AUDIO_STACK_BF16_F32_MAX_ABS, AudioActivation, AudioStack, ConvIn, conv2d, stride2_out,
    window_after_cnn,
};
use half::bf16;

#[test]
fn conv_lengths_match_three_stride2_layers() {
    let mut freq = 128;
    let mut time = 100;
    for _ in 0..3 {
        freq = stride2_out(freq);
        time = stride2_out(time);
    }
    assert_eq!(freq, 16);
    assert_eq!(time, 13);
    assert_eq!(window_after_cnn(13, 50, 800), 104);
}

#[test]
fn tiny_conv_matches_the_publisher_bf16_bits() {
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
    let stack = AudioStack::load(&audio).unwrap();
    let bytes = std::fs::read(&reference).unwrap();
    let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let mel = bf16_tensor(&file, "mel");
    assert_eq!(mel.len(), 128 * 100);
    assert_eq!(mel, fill(128 * 100));
    let got = stack
        .forward_chunk(&mel, AudioActivation::GeluExact, false)
        .unwrap();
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
    let tanh = stack
        .forward_chunk(&mel, AudioActivation::GeluPytorchTanh, false)
        .unwrap();
    let tanh_err = max_abs(&tanh, &bf16_tensor(&file, "y_tanh"));
    assert!(
        tanh_err <= AUDIO_STACK_BF16_F32_MAX_ABS,
        "tanh conv max_abs {tanh_err}"
    );
    let short = stack
        .forward_chunk(&mel, AudioActivation::GeluExact, true)
        .unwrap();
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
    assert_ne!(got, tanh);
    assert_ne!(got, short);
}

fn fill(len: usize) -> Vec<bf16> {
    (0..len)
        .map(|i| bf16::from_f32(((i % 17) as i32 - 8) as f32 / 16.0))
        .collect()
}

fn max_abs(a: &[bf16], b: &[bf16]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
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
