use super::channel_weight_bf16;
use crate::fp8::{effective_weight, encode_e4m3};
use half::bf16;

#[test]
fn channel_scale_multiplies_each_row_and_a_missing_scale_errors() {
    let codes = [
        encode_e4m3(1.5),
        encode_e4m3(-0.5),
        encode_e4m3(2.0),
        encode_e4m3(0.25),
    ];
    let scale = [bf16::from_f32(0.5), bf16::from_f32(-0.25)];
    let got = channel_weight_bf16(&codes, &scale, 2, 2).unwrap();
    for row in 0..2 {
        for col in 0..2 {
            assert_eq!(
                got[row * 2 + col],
                effective_weight(codes[row * 2 + col], scale[row])
            );
        }
    }
    let err = channel_weight_bf16(&codes, &[], 2, 2).unwrap_err();
    assert!(err.to_string().contains("missing channel scale"));
    let err = channel_weight_bf16(&codes, &scale[..1], 2, 2).unwrap_err();
    assert!(err.to_string().contains("missing channel scale"));
}
