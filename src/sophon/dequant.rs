//! Channel FP8 dequant: `bf16(e4m3) * bf16_scale`, one scale per output row.

use anyhow::{Result, bail, ensure};
use half::bf16;

use crate::fp8::effective_weight;

/// `[rows, cols]` E4M3 codes and a BF16 scale of length `rows`.
pub fn channel_weight_bf16(
    codes: &[u8],
    scale: &[bf16],
    rows: usize,
    cols: usize,
) -> Result<Vec<bf16>> {
    ensure!(rows > 0 && cols > 0, "empty channel-FP8 weight");
    ensure!(
        codes.len() == rows * cols,
        "channel-FP8 weight length {} for [{rows}, {cols}]",
        codes.len()
    );
    if scale.len() != rows {
        bail!(
            "missing channel scale: scale length {} for {rows} rows",
            scale.len()
        );
    }
    let mut out = Vec::with_capacity(codes.len());
    for row in 0..rows {
        let row_scale = scale[row];
        ensure!(row_scale.is_finite(), "non-finite channel scale row {row}");
        for col in 0..cols {
            out.push(effective_weight(codes[row * cols + col], row_scale));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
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
}
