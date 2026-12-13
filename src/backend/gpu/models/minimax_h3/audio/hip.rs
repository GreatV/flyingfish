use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::models::minimax_h3::audio::AudioDecoder;
use crate::backend::gpu::models::minimax_h3::audio::AudioWork;
use crate::backend::gpu::ops::blas::Blas;
use anyhow::Result;
use std::sync::Arc;

pub(super) fn workspace(_: &Blas, _: bool) -> Result<Option<()>> {
    Ok(None)
}
pub(super) fn publish_decoder(
    _: &AudioDecoder,
    _: &Arc<CudaStream>,
    _: &AudioWork,
    _: &CudaSlice<f32>,
    _: &CudaSlice<f32>,
) -> Result<Option<()>> {
    Ok(None)
}
pub(super) fn address<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> Result<u64> {
    b.check_stream(s)?;
    Ok(b.device_ptr(s).0)
}
pub(super) fn f32_view(
    b: &CudaSlice<f32>,
    s: &Arc<CudaStream>,
    shape: [u32; 2],
    stride: [u64; 2],
) -> Result<crate::backend::gpu::contracts::Tensor<f32, 2>> {
    b.check_stream(s)?;
    view(b, s, 0, shape, stride)
}
pub(super) fn copy_prefix(
    s: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    src.check_stream(s)?;
    dst.check_stream(s)?;
    s.memcpy_dtod(&src.slice(..n), &mut dst.slice_mut(..n))?;
    Ok(())
}
pub(super) fn note_swap<T>(_: &CudaSlice<T>, _: &CudaSlice<T>) -> Result<()> {
    Ok(())
}
