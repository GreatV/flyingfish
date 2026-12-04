use super::{
    AudioActivation, AudioEncoderLayer, AudioProjector, ENCODER_BF16_F32_MAX_ABS,
    PROJECTOR_BF16_F32_MAX_ABS, read_audio_spec,
};
use crate::sophon::published_config::AUDIO_CONFIG;
use half::bf16;
use serde_json::Value;

fn bf(values: &[f32]) -> Vec<bf16> {
    values.iter().copied().map(bf16::from_f32).collect()
}

fn max_abs(a: &[bf16], b: &[bf16]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0, f32::max)
}

fn zeros(n: usize) -> Vec<bf16> {
    vec![bf16::ZERO; n]
}

#[test]
fn audio_spec_is_gelu_and_swiglu() {
    let root: Value = serde_json::from_str(AUDIO_CONFIG).unwrap();
    let spec = read_audio_spec(&root).unwrap();
    assert_eq!(spec.d_model, 896);
    assert_eq!(spec.heads, 14);
    assert_eq!(spec.ffn, 3584);
    assert_eq!(spec.layers, 18);
    assert_eq!(spec.activation, AudioActivation::GeluExact);
    assert_eq!(spec.stack, 2);
    assert_eq!(spec.projector_hidden, 4096);
    assert_eq!(spec.text_hidden, 5120);
    let mut tanh = root.clone();
    tanh["audio_config"]["activation_function"] = "gelu_pytorch_tanh".into();
    assert_eq!(
        read_audio_spec(&tanh).unwrap().activation,
        AudioActivation::GeluPytorchTanh
    );
    tanh["projector_act"] = "silu".into();
    assert!(read_audio_spec(&tanh).is_err());
}

#[test]
fn exact_gelu_matches_the_publisher_and_tanh_does_not() {
    let layer = AudioEncoderLayer {
        activation: AudioActivation::GeluExact,
        heads: 1,
        norm1_w: bf(&[1.0, 1.0]),
        norm1_b: bf(&[0.0, 0.0]),
        q_w: zeros(4),
        q_b: zeros(2),
        k_w: zeros(4),
        k_b: zeros(2),
        v_w: zeros(4),
        v_b: zeros(2),
        o_w: zeros(4),
        o_b: zeros(2),
        norm2_w: bf(&[1.0, 1.0]),
        norm2_b: bf(&[0.0, 0.0]),
        fc1_w: bf(&[-1.0, 0.0]),
        fc1_b: bf(&[0.0]),
        fc2_w: bf(&[1.0, 0.0]),
        fc2_b: bf(&[0.0, 0.0]),
    };
    let x = bf(&[1.0, -1.0]);
    let exact = layer.forward(&x).unwrap();
    assert_eq!(max_abs(&exact, &bf(&[0.84375, -1.0])), 0.0);
    let tanh = AudioEncoderLayer {
        activation: AudioActivation::GeluPytorchTanh,
        ..layer
    };
    let wrong = tanh.forward(&x).unwrap();
    assert_eq!(max_abs(&wrong, &bf(&[0.83984375, -1.0])), 0.0);
    assert!(max_abs(&exact, &wrong) > 0.0);
    assert!(max_abs(&wrong, &bf(&[0.84375, -1.0])) > 0.0);
}

#[test]
fn swapped_swiglu_halves_change_the_projector() {
    let spec_hidden = 8;
    let text = 4;
    let channels = 4;
    let stack = 2;
    let din = channels * stack;
    let proj = AudioProjector {
        stack,
        ln_pre: fill(din),
        linear_1: fill(spec_hidden * din),
        ln_mid: fill(spec_hidden / 2),
        linear_2: fill(text * (spec_hidden / 2)),
    };
    let frames = fill(3 * channels);
    let got = proj.forward(&frames, 1, 3, channels, false).unwrap();
    let expect = [
        -0.58203125,
        -0.25,
        0.079_101_56,
        0.408_203_13,
        0.4453125,
        0.232_421_88,
        0.018_432_617,
        -0.1953125,
    ];
    assert_eq!(got.len(), 8);
    assert_eq!(max_abs(&got, &bf(&expect)), 0.0);
    let swapped = proj.forward(&frames, 1, 3, channels, true).unwrap();
    let swap_expect = [
        -0.57421875,
        -0.23828125,
        0.09765625,
        0.43359375,
        0.427_734_38,
        0.225_585_94,
        0.022_460_938,
        -0.180_664_06,
    ];
    assert_eq!(max_abs(&swapped, &bf(&swap_expect)), 0.0);
    assert!(max_abs(&got, &swapped) > PROJECTOR_BF16_F32_MAX_ABS);
}

fn fill(len: usize) -> Vec<bf16> {
    (0..len)
        .map(|i| bf16::from_f32(((i % 17) as i32 - 8) as f32 / 16.0))
        .collect()
}

#[test]
#[ignore = "requires FF_SOPHON_M1_REF"]
fn sophon_audio_layer_matches_publisher_bf16() {
    let path = std::env::var_os("FF_SOPHON_M1_REF").unwrap_or_else(|| panic!("FF_SOPHON_M1_REF"));
    let bytes = std::fs::read(path).unwrap();
    let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let layer = AudioEncoderLayer {
        activation: AudioActivation::GeluExact,
        heads: 14,
        norm1_w: tensor(&file, "enc.self_attn_layer_norm.weight"),
        norm1_b: tensor(&file, "enc.self_attn_layer_norm.bias"),
        q_w: tensor(&file, "enc.self_attn.q_proj.weight"),
        q_b: tensor(&file, "enc.self_attn.q_proj.bias"),
        k_w: tensor(&file, "enc.self_attn.k_proj.weight"),
        k_b: tensor(&file, "enc.self_attn.k_proj.bias"),
        v_w: tensor(&file, "enc.self_attn.v_proj.weight"),
        v_b: tensor(&file, "enc.self_attn.v_proj.bias"),
        o_w: tensor(&file, "enc.self_attn.out_proj.weight"),
        o_b: tensor(&file, "enc.self_attn.out_proj.bias"),
        norm2_w: tensor(&file, "enc.final_layer_norm.weight"),
        norm2_b: tensor(&file, "enc.final_layer_norm.bias"),
        fc1_w: tensor(&file, "enc.fc1.weight"),
        fc1_b: tensor(&file, "enc.fc1.bias"),
        fc2_w: tensor(&file, "enc.fc2.weight"),
        fc2_b: tensor(&file, "enc.fc2.bias"),
    };
    let x = tensor(&file, "encoder_x");
    assert_eq!(x.len(), 37 * 896);
    let got = layer.forward(&x).unwrap();
    let expect = tensor(&file, "encoder_y_bf16");
    let tanh = tensor(&file, "encoder_y_tanh");
    let exact_err = max_abs(&got, &expect);
    let tanh_err = max_abs(&got, &tanh);
    assert!(
        exact_err <= ENCODER_BF16_F32_MAX_ABS,
        "encoder max_abs {exact_err}"
    );
    assert!(tanh_err > exact_err, "tanh gelu max_abs {tanh_err}");
    let proj = AudioProjector {
        stack: 2,
        ln_pre: tensor(&file, "proj.ln_pre.weight"),
        linear_1: tensor(&file, "proj.linear_1.weight"),
        ln_mid: tensor(&file, "proj.ln_mid.weight"),
        linear_2: tensor(&file, "proj.linear_2.weight"),
    };
    let frames = tensor(&file, "projector_x");
    assert_eq!(frames.len(), 37 * 896);
    let projected = proj.forward(&frames, 1, 37, 896, false).unwrap();
    assert_eq!(projected.len(), 19 * 5120);
    let pref = tensor(&file, "projector_y_bf16");
    let pswap = tensor(&file, "projector_y_swap");
    let proj_err = max_abs(&projected, &pref);
    let swap_err = max_abs(&projected, &pswap);
    assert!(
        proj_err <= PROJECTOR_BF16_F32_MAX_ABS,
        "projector max_abs {proj_err}"
    );
    assert!(
        swap_err > PROJECTOR_BF16_F32_MAX_ABS,
        "swapped halves max_abs {swap_err}"
    );
}

fn tensor(file: &safetensors::SafeTensors<'_>, name: &str) -> Vec<bf16> {
    let view = file.tensor(name).unwrap();
    assert_eq!(view.dtype(), safetensors::Dtype::BF16, "{name}");
    let elems: usize = view.shape().iter().product();
    assert_eq!(view.data().len(), elems * 2, "{name}");
    view.data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| bf16::from_le_bytes([chunk[0], chunk[1]]))
        .collect()
}
