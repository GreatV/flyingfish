use super::forward_audio_chunk;
use crate::sophon::{AUDIO_STACK_BF16_F32_MAX_ABS, AudioStack};
use half::bf16;

#[test]
#[ignore = "requires FF_SOPHON_ROOT and FF_SOPHON_M2_AUDIO"]
fn sophon_audio_cuda_matches_publisher_bf16() {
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
