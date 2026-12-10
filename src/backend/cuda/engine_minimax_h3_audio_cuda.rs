use super::{Activation, Conv};
use super::{AudioDecoder, AudioWork};
use crate::backend::cuda::engine::contracts::view;
use crate::backend::cuda::ops::blas::Blas;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::DevicePtr;
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

pub(super) fn workspace(
    blas: &Blas,
    enabled: bool,
) -> Result<Option<crate::backend::cuda::ops::blas::F32Workspace<'_>>> {
    enabled.then(|| blas.bind_f32_workspace()).transpose()
}
// Field address -> device pointer, filled before `cuStreamBeginCapture` and swapped with the buffers.
std::thread_local! {
    static PUBLISHED: std::cell::RefCell<std::collections::HashMap<usize, u64>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

pub(super) struct PublishedAddresses;

impl Drop for PublishedAddresses {
    fn drop(&mut self) {
        PUBLISHED.with(|map| map.borrow_mut().clear());
    }
}

fn slice_key<T>(b: &CudaSlice<T>) -> usize {
    std::ptr::from_ref(b) as usize
}

fn require_slice_stream<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> Result<()> {
    ensure!(
        b.context() == s.context(),
        "audio capture slice belongs to a different CUDA context"
    );
    Ok(())
}

fn published_address<T>(b: &CudaSlice<T>) -> Result<Option<u64>> {
    PUBLISHED.with(|map| {
        let map = map.borrow();
        if map.is_empty() {
            Ok(None)
        } else {
            map.get(&slice_key(b))
                .copied()
                .map(Some)
                .context("audio capture address was not published")
        }
    })
}

pub(super) fn address<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> Result<u64> {
    require_slice_stream(b, s)?;
    if let Some(ptr) = published_address(b)? {
        return Ok(ptr);
    }
    Ok(b.device_ptr(s).0)
}

pub(super) fn f32_view(
    b: &CudaSlice<f32>,
    s: &Arc<CudaStream>,
    shape: [u32; 2],
    stride: [u64; 2],
) -> Result<crate::backend::cuda::engine::contracts::Tensor<f32, 2>> {
    require_slice_stream(b, s)?;
    if let Some(base) = published_address(b)? {
        let elements = shape
            .iter()
            .zip(&stride)
            .try_fold(1u64, |extent, (&n, &step)| {
                ensure!(n > 0, "zero view dimension");
                extent
                    .checked_add(
                        u64::from(n - 1)
                            .checked_mul(step)
                            .context("view stride overflow")?,
                    )
                    .context("view extent overflow")
            })?;
        ensure!(
            !b.is_empty() && elements <= b.len() as u64,
            "audio view exceeds allocation"
        );
        let bytes = elements.checked_mul(4).context("view byte overflow")?;
        return unsafe {
            crate::backend::cuda::engine::contracts::Tensor::new(base, shape, stride, bytes)
        };
    }
    view(b, s, 0, shape, stride)
}

pub(super) fn copy_prefix(
    s: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    require_slice_stream(src, s)?;
    require_slice_stream(dst, s)?;
    let src_key = slice_key(src);
    let dst_key = slice_key(dst);
    let published = PUBLISHED.with(|map| {
        let map = map.borrow();
        if map.is_empty() {
            return Ok(None);
        }
        match (map.get(&src_key).copied(), map.get(&dst_key).copied()) {
            (Some(src_ptr), Some(dst_ptr)) => Ok(Some((src_ptr, dst_ptr))),
            _ => Err(anyhow::anyhow!(
                "audio capture copy missing a published address"
            )),
        }
    })?;
    if let Some((src_ptr, dst_ptr)) = published {
        ensure!(
            n <= src.len() && n <= dst.len(),
            "audio copy length {n} exceeds the buffers"
        );
        let bytes = n.checked_mul(4).context("audio copy byte overflow")?;
        s.context().bind_to_thread()?;
        unsafe {
            crate::backend::cuda::engine::copy::dtod_raw(dst_ptr, src_ptr, bytes, s)?;
        }
        return Ok(());
    }
    s.memcpy_dtod(&src.slice(..n), &mut dst.slice_mut(..n))?;
    Ok(())
}

pub(super) fn note_swap<T>(x: &CudaSlice<T>, y: &CudaSlice<T>) -> Result<()> {
    let x_key = slice_key(x);
    let y_key = slice_key(y);
    PUBLISHED.with(|map| {
        let mut map = map.borrow_mut();
        if map.is_empty() {
            return Ok(());
        }
        match (map.get(&x_key).copied(), map.get(&y_key).copied()) {
            (Some(x_ptr), Some(y_ptr)) => {
                map.insert(x_key, y_ptr);
                map.insert(y_key, x_ptr);
                Ok(())
            }
            _ => Err(anyhow::anyhow!(
                "audio capture swap missing a published address"
            )),
        }
    })?;
    Ok(())
}

fn publish_slice<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> Result<()> {
    require_slice_stream(b, s)?;
    let ptr = b.device_ptr(s).0;
    let key = slice_key(b);
    PUBLISHED.with(|map| map.borrow_mut().insert(key, ptr));
    Ok(())
}

fn publish_conv(c: &Conv, s: &Arc<CudaStream>) -> Result<()> {
    publish_slice(&c.weight, s)?;
    if let Some(bias) = &c.bias {
        publish_slice(bias, s)?;
    }
    Ok(())
}

fn publish_activation(a: &Activation, s: &Arc<CudaStream>) -> Result<()> {
    publish_slice(&a.alpha, s)?;
    publish_slice(&a.beta, s)?;
    publish_slice(&a.up, s)?;
    publish_slice(&a.down, s)?;
    Ok(())
}

pub(super) fn publish_decoder(
    decoder: &AudioDecoder,
    s: &Arc<CudaStream>,
    w: &AudioWork,
    src: &CudaSlice<f32>,
    pcm: &CudaSlice<f32>,
) -> Result<PublishedAddresses> {
    let guard = PublishedAddresses;
    publish_slice(src, s)?;
    publish_slice(pcm, s)?;
    for buffer in [&w.a, &w.b, &w.c, &w.t, &w.acc, &w.act] {
        publish_slice(buffer, s)?;
    }
    for conv in [&decoder.in_proj, &decoder.conv_pre, &decoder.conv_post] {
        publish_conv(conv, s)?;
    }
    publish_activation(&decoder.post, s)?;
    for level in &decoder.levels {
        publish_slice(&level.up.weight, s)?;
        publish_slice(&level.up.bias, s)?;
        for block in &level.blocks {
            for (first, second) in &block.convs {
                publish_conv(first, s)?;
                publish_conv(second, s)?;
            }
            for (first, second) in &block.activations {
                publish_activation(first, s)?;
                publish_activation(second, s)?;
            }
        }
    }
    Ok(guard)
}
