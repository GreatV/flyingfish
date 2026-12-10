use super::*;
use crate::backend::gpu::{CudaFunction, DevicePtrMut};

pub(super) struct CheckedHalfInput {
    cast: CudaFunction,
    pub(super) input: CudaSlice<bf16>,
    fault: CudaSlice<u32>,
}

impl CheckedHalfInput {
    pub(super) fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        elements: usize,
    ) -> Result<Self> {
        Ok(Self {
            cast: crate::backend::cuda::engine::cubin::module(ctx, "q38_common")?
                .load_function("checked_bf16_to_f16_words")?,
            input: stream.alloc_zeros(elements)?,
            fault: stream.alloc_zeros(1)?,
        })
    }

    fn convert(
        s: &Arc<CudaStream>,
        cast: &CudaFunction,
        fault: &mut CudaSlice<u32>,
        pointers: (u64, u64),
        count: usize,
        weight: bool,
    ) -> Result<()> {
        ensure!(count != 0, "empty FP16 conversion");
        unsafe {
            s.launch_builder(cast)
                .arg(&pointers.0)
                .arg(&pointers.1)
                .arg(&(count as u64))
                .arg(&u32::from(weight))
                .arg(fault)
                .launch(crate::backend::cuda::ops::common::grid(
                    count.div_ceil(256).min(65535),
                    256,
                ))?;
        }
        Ok(())
    }

    pub(super) fn weight(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        dst: &mut CudaSlice<u8>,
    ) -> Result<()> {
        let bytes = dst.len();
        ensure!(
            bytes != 0 && bytes.is_multiple_of(2),
            "invalid FP16 weight extent for {name}"
        );
        let mut converted = s.alloc_zeros::<u8>(bytes)?;
        let (from, read) = dst.device_ptr(s);
        let (to, write) = converted.device_ptr_mut(s);
        Self::convert(s, &self.cast, &mut self.fault, (from, to), bytes / 2, true)?;
        drop((read, write));
        self.check(s, name)?;
        s.memcpy_dtod(&converted, dst)?;
        Ok(())
    }

    pub(super) fn activation(
        &mut self,
        s: &Arc<CudaStream>,
        src: &CudaSlice<bf16>,
        offset: usize,
        count: usize,
    ) -> Result<()> {
        let end = offset
            .checked_add(count)
            .context("activation extent overflow")?;
        ensure!(
            end <= src.len() && count <= self.input.len(),
            "activation exceeds FP16 workspace"
        );
        let part = src.slice(offset..end);
        let (from, read) = part.device_ptr(s);
        let (to, write) = self.input.device_ptr_mut(s);
        Self::convert(s, &self.cast, &mut self.fault, (from, to), count, false)?;
        drop((read, write));
        Ok(())
    }

    pub(super) fn check(&mut self, s: &Arc<CudaStream>, name: &str) -> Result<()> {
        if s.clone_dtoh(&self.fault)?[0] != 0 {
            s.memset_zeros(&mut self.fault)?;
            anyhow::bail!("{name}: non-finite or above FP16 range");
        }
        Ok(())
    }
}
