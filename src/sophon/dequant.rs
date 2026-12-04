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
#[path = "dequant_tests.rs"]
mod tests;
