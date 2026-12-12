use super::{hadamard, int8_product, linear};
use anyhow::{Result, ensure};
use half::bf16;

/// Same product with the rotation omitted: the bf16 activation is quantized directly.
pub(crate) fn linear_omitting_rotation(
    x: &[f32],
    k: usize,
    qweight: &[i8],
    n: usize,
    wscale: &[f32],
) -> Result<Vec<bf16>> {
    ensure!(
        k > 0 && x.len().is_multiple_of(k),
        "convrot activation shape"
    );
    let rows = x.len() / k;
    let mut codes = vec![0i8; rows * k];
    let mut scales = vec![0.0f32; rows];
    for row in 0..rows {
        let src = &x[row * k..(row + 1) * k];
        let xr: Vec<bf16> = src.iter().copied().map(bf16::from_f32).collect();
        let mut peak = 0.0f32;
        for value in &xr {
            peak = peak.max(value.to_f32().abs());
        }
        let scale = peak.max(1e-12) / 127.0;
        scales[row] = scale;
        for (i, value) in xr.iter().enumerate() {
            let quantized = (value.to_f32() / scale)
                .round_ties_even()
                .clamp(-127.0, 127.0);
            codes[row * k + i] = quantized as i8;
        }
    }
    int8_product(&codes, &scales, k, qweight, n, wscale)
}

fn row(r: usize, i: usize) -> f32 {
    ((((r * 17 + i * 3) % 23) as f64) * 0.05 - 0.4) as f32
}

fn code(n: usize, i: usize) -> i8 {
    (((n * 13 + i * 5) % 255) as i16 - 127) as i8
}

fn activation(rows: usize, k: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| (0..k).map(move |i| row(r, i)))
        .collect()
}

fn weight(n: usize, k: usize) -> Vec<i8> {
    (0..n)
        .flat_map(|col| (0..k).map(move |i| code(col, i)))
        .collect()
}

fn bits(y: &[bf16]) -> Vec<i16> {
    y.iter().map(|v| v.to_bits() as i16).collect()
}

/// Definition forward below 17 rows, group 256, N = 2.
/// bf16 bits, wscale 0.0125 and 0.03125.
const M1: [i16; 2] = [16484, 16398];
const M16: [i16; 32] = [
    16484, 16398, -16336, -16045, -16089, -15970, -16076, -16099, -16997, -16278, 16435, 16585,
    -16278, -16477, -16356, 16681, 16678, 16796, 16521, 16572, -16230, -16464, -16395, 16690,
    16435, -16199, -16213, -15994, -16089, -16161, -16219, -16128,
];

#[test]
fn convrot_matches_the_definition_below_the_tensor_core_rows() -> Result<()> {
    assert_eq!(hadamard(256, 0, 0), 0.0625);
    assert_eq!(hadamard(256, 0, 3), -0.0625);
    assert_eq!(hadamard(256, 3, 0), -0.0625);
    assert_eq!((0..256).map(|col| hadamard(256, 0, col)).sum::<f32>(), 1.0);

    let k = 256;
    let n = 2;
    let group = 256;
    let qweight = weight(n, k);
    let wscale = [0.0125f64 as f32, 0.03125f64 as f32];
    for (rows, expected) in [(1, &M1[..]), (16, &M16[..])] {
        let y = linear(&activation(rows, k), k, group, &qweight, n, &wscale)?;
        assert_eq!(bits(&y), expected, "convrot M={rows}");
    }
    let y = linear(&activation(1, k), k, group, &qweight, n, &wscale)?;
    let mut shifted = wscale;
    shifted[0] *= 2.0;
    let scale_off = linear(&activation(1, k), k, group, &qweight, n, &shifted)?;
    ensure!(
        bits(&scale_off) != bits(&y),
        "a doubled wscale reproduced the definition bits"
    );
    let omitted = linear_omitting_rotation(&activation(1, k), k, &qweight, n, &wscale)?;
    ensure!(
        bits(&omitted) != M1.to_vec() && bits(&omitted) != bits(&y),
        "omitting the rotation reproduced the definition bits"
    );
    Ok(())
}
