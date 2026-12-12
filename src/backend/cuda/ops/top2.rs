use crate::backend::cuda::cubin;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys};
use std::sync::Arc;

pub(in crate::backend::cuda) struct Top2Rows {
    reduce: CudaFunction,
    merge: CudaFunction,
    work: CudaSlice<[u32; 2]>,
    width: u32,
    tiles: u32,
}

impl Top2Rows {
    pub(in crate::backend::cuda) fn layout(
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

    pub(in crate::backend::cuda) fn new(
        stream: &Arc<CudaStream>,
        rows: usize,
        width: usize,
    ) -> Result<Self> {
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

    pub(in crate::backend::cuda) fn slots(&self) -> usize {
        self.work.len()
    }

    pub(in crate::backend::cuda) fn read(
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
                    .launch(crate::backend::cuda::ops::common::grid(n, 256))?;
            }
        }
        stream.memcpy_dtoh(&self.work.slice(offset..offset + n), rows)?;
        stream.synchronize()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
