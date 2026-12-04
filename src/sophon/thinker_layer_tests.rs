use super::{THINKER_LAYER0_BF16_F32_MAX_ABS, ThinkerLayer, finite_channel_weight};
use half::bf16;

#[test]
fn tiny_layer_matches_the_publisher_bf16_bits() {
    let layer = ThinkerLayer {
        heads: 2,
        kv_heads: 2,
        head_dim: 4,
        rope_theta: 10_000.0,
        mrope_section: [2, 0, 0],
        input_norm: fill(8),
        post_norm: fill(8),
        q_norm: fill(4),
        k_norm: fill(4),
        q: fill(64),
        k: fill(64),
        v: fill(64),
        o: fill(64),
        gate: fill(64),
        up: fill(64),
        down: fill(64),
    };
    let hidden = fill(16);
    let got = layer.forward(&hidden, 1, 2, true).unwrap();
    let expect = [
        0xBE82u16, 0xBE8C, 0xBF87, 0xBE0D, 0xBF19, 0xBB4A, 0xBF2D, 0x3E08, 0xBC3C, 0x3E36, 0xBD8B,
        0x3E93, 0xBCBD, 0x3ECA, 0x3E7B, 0x3F01,
    ]
    .map(bf16::from_bits);
    assert_eq!(got, expect);
    let open = layer.forward(&hidden, 1, 2, false).unwrap();
    assert_ne!(&got[..8], &open[..8]);
    assert_eq!(&got[8..], &open[8..]);
}

#[test]
fn non_finite_e4m3_code_errors() {
    let err = finite_channel_weight(&[0x7F], &[bf16::from_f32(1.0)], 1, 1).unwrap_err();
    assert!(err.to_string().contains("non-finite"), "{err}");
}

#[test]
#[ignore = "requires FF_SOPHON_ROOT and FF_SOPHON_M2_REF"]
fn sophon_thinker_layer0_matches_publisher_bf16() {
    let root = std::env::var_os("FF_SOPHON_ROOT").unwrap_or_else(|| panic!("FF_SOPHON_ROOT"));
    let reference =
        std::env::var_os("FF_SOPHON_M2_REF").unwrap_or_else(|| panic!("FF_SOPHON_M2_REF"));
    let layer = ThinkerLayer::load_layer0(std::path::Path::new(&root)).unwrap();
    let bytes = std::fs::read(&reference).unwrap();
    let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let hidden = bf16_tensor(&file, "hidden");
    assert_eq!(hidden.len(), 2 * 5120);
    assert_eq!(hidden, fill(2 * 5120));
    let got = layer.forward(&hidden, 1, 2, true).unwrap();
    let expect = bf16_tensor(&file, "y_bf16");
    let err = max_abs(&got, &expect);
    assert!(
        err <= THINKER_LAYER0_BF16_F32_MAX_ABS,
        "layer0 max_abs {err}"
    );
    let open = layer.forward(&hidden, 1, 2, false).unwrap();
    let open0 = max_abs(&got[..5120], &open[..5120]);
    assert!(
        open0 > THINKER_LAYER0_BF16_F32_MAX_ABS,
        "open token0 {open0}"
    );
    assert_eq!(&got[5120..], &open[5120..]);
    let mut perturbed = hidden.clone();
    perturbed[0] = bf16::from_f32(perturbed[0].to_f32() + 1.0);
    let moved = layer.forward(&perturbed, 1, 2, true).unwrap();
    let perturb = max_abs(&got, &moved);
    assert!(
        perturb > THINKER_LAYER0_BF16_F32_MAX_ABS,
        "perturb {perturb}"
    );
    let open_ref = max_abs(&open, &bf16_tensor(&file, "y_open"));
    let perturb_ref = max_abs(&moved, &bf16_tensor(&file, "y_perturb"));
    assert!(
        open_ref <= THINKER_LAYER0_BF16_F32_MAX_ABS,
        "open ref {open_ref}"
    );
    assert!(
        perturb_ref <= THINKER_LAYER0_BF16_F32_MAX_ABS,
        "perturb ref {perturb_ref}"
    );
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
