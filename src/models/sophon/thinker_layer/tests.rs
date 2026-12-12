use super::{THINKER_LAYER0_BF16_F32_MAX_ABS, ThinkerLayer, finite_channel_weight};
use crate::models::sophon::channel_weight_bf16;
use crate::numerics::fp8::effective_weight;
use crate::numerics::fp8::encode_e4m3;
use crate::test_support::{bf16_tensor, fill_bf16 as fill, max_abs_bf16 as max_abs};
use half::bf16;

#[test]
fn tiny_layer_matches_the_publisher_bf16_bits() {
    let codes = [
        encode_e4m3(1.5),
        encode_e4m3(-0.5),
        encode_e4m3(2.0),
        encode_e4m3(0.25),
    ];
    let scale = [bf16::from_f32(0.5), bf16::from_f32(-0.25)];
    let scaled = channel_weight_bf16(&codes, &scale, 2, 2).unwrap();
    for row in 0..2 {
        for col in 0..2 {
            assert_eq!(
                scaled[row * 2 + col],
                effective_weight(codes[row * 2 + col], scale[row])
            );
        }
    }
    assert!(channel_weight_bf16(&codes, &scale[..1], 2, 2).is_err());
    assert!(finite_channel_weight(&[0x7F], &[bf16::from_f32(1.0)], 1, 1).is_err());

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
