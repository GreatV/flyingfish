use super::*;
use crate::backend::cuda::{Device, profile::Range};

#[test]
#[ignore = "requires CUDA GPU"]
fn top2_rows_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let stream = &device.stream;
    for (rows, width, label) in [
        (1, 13088, c"top2.nemotron"),
        (4, 1025, c"top2.multitalker"),
        (2, 154880, c"top2.verify"),
        (1, 2, c"top2.minimum"),
    ] {
        let mut op = Top2Rows::new(stream, rows, width)?;
        let mut values = vec![0.0f32; rows * width];
        let mut output = vec![[0; 2]; rows];
        for pass in 0..4 {
            for (r, row) in values.chunks_exact_mut(width).enumerate() {
                for (i, value) in row.iter_mut().enumerate() {
                    *value = -(((i * 37 + r * 11) % 197 + 1) as f32);
                }
                let first = (31 + r).min(width - 2);
                row[first] = -0.0;
                row[width - 1] = if pass == 1 { f32::from_bits(1) } else { 0.0 };
                if pass == 2 {
                    row[first] = 65536.0;
                }
                if pass == 3 && r == 0 {
                    row[width / 2] = f32::NAN;
                }
            }
            let logits = stream.clone_htod(&values)?;
            stream.synchronize()?;
            {
                let _range = Range::new(true, label);
                op.read(stream, &logits, 65504.0, &mut output)?;
            }
            for (row, [id, margin]) in values.chunks_exact(width).zip(&output) {
                if row.iter().any(|v| !v.is_finite()) {
                    assert_eq!(*id, u32::MAX);
                    continue;
                }
                let mut order: Vec<usize> = (0..width).collect();
                order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
                let range_bit = u32::from(row.iter().any(|v| v.abs() > 65504.0)) << 31;
                assert_eq!(*id, order[0] as u32 | range_bit);
                assert_eq!(*margin, (row[order[0]] - row[order[1]]).to_bits());
            }
        }
    }
    let mut op = Top2Rows::new(stream, 1, 2)?;
    for invalid in [f32::INFINITY, f32::NEG_INFINITY] {
        let logits = stream.clone_htod(&[1.0, invalid])?;
        let mut row = [[0; 2]];
        op.read(stream, &logits, f32::MAX, &mut row)?;
        assert_eq!(row[0][0], u32::MAX);
    }
    let extremes = stream.clone_htod(&[f32::MAX, -f32::MAX])?;
    let mut row = [[0; 2]];
    op.read(stream, &extremes, f32::MAX, &mut row)?;
    assert_eq!(row[0], [0, f32::INFINITY.to_bits()]);
    println!(
        "PASS finite top-two IDs and bit-exact margins, cross-tile ties, lane-local nonfinite and range controls"
    );
    Ok(())
}
