use super::cubin;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys};
use std::sync::Arc;

pub(super) struct Top2Rows {
    reduce: CudaFunction,
    merge: CudaFunction,
    work: CudaSlice<[u32; 2]>,
    width: u32,
    tiles: u32,
}

impl Top2Rows {
    pub(super) fn layout(
        stream: &Arc<CudaStream>,
        rows: usize,
        width: usize,
    ) -> Result<(u32, usize)> {
        ensure!(
            rows > 0 && rows <= u16::MAX as usize && (2..=i32::MAX as usize).contains(&width),
            "invalid top-two shape [{rows},{width}]"
        );
        let ctx = stream.context();
        let sms = usize::try_from(
            ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        ensure!(sms > 0, "zero SMs for top-two reduction");
        let tiles = width.div_ceil(4096).min(sms.div_ceil(rows));
        let words = if tiles > 1 { 2 * tiles + 1 } else { 1 };
        Ok((
            tiles as u32,
            rows.checked_mul(words).context("top-two workspace span")?,
        ))
    }

    pub(super) fn new(stream: &Arc<CudaStream>, rows: usize, width: usize) -> Result<Self> {
        let (tiles, slots) = Self::layout(stream, rows, width)?;
        let module = cubin::module(stream.context(), "top2_rows")?;
        Ok(Self {
            reduce: module.load_function("top2_rows_f32")?,
            merge: module.load_function("top2_rows_merge_f32")?,
            work: stream.alloc_zeros(slots)?,
            width: width as u32,
            tiles,
        })
    }

    pub(super) fn slots(&self) -> usize {
        self.work.len()
    }

    pub(super) fn read(
        &mut self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        limit: f32,
        rows: &mut [[u32; 2]],
    ) -> Result<()> {
        let n = rows.len();
        let per_row = if self.tiles > 1 {
            2 * self.tiles as usize + 1
        } else {
            1
        };
        ensure!(
            n != 0
                && n <= logits.len() / self.width as usize
                && n <= self.slots() / per_row
                && limit.is_finite()
                && limit > 0.0,
            "top-two binding extent or limit"
        );
        let offset = n * (per_row - 1);
        let launch = LaunchConfig {
            grid_dim: (self.tiles, n as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(&self.reduce)
                .arg(logits)
                .arg(&mut self.work)
                .arg(&self.width)
                .arg(&limit)
                .launch(launch)?;
            if self.tiles > 1 {
                stream
                    .launch_builder(&self.merge)
                    .arg(&mut self.work)
                    .arg(&self.tiles)
                    .launch(super::ops::grid(n, 256))?;
            }
        }
        stream.memcpy_dtoh(&self.work.slice(offset..offset + n), rows)?;
        stream.synchronize()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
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
}
