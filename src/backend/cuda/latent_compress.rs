use crate::backend::cuda::engine::contracts::SeqRef;
use crate::backend::cuda::engine::contracts::Tensor;
use crate::backend::cuda::engine::contracts::dense_layout;
use crate::backend::cuda::engine::contracts::spans_disjoint;
use crate::backend::cuda::engine::cubin;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

/// F32 projection outputs and the existing request sequence metadata.
#[derive(Clone, Copy)]
pub struct CompressionInputs {
    pub values: Tensor<f32, 2>,
    pub scores: Tensor<f32, 2>,
    pub sequence: SeqRef,
}

/// Caller-owned state and pooled BF16 output before RMS normalization.
#[derive(Clone, Copy)]
pub struct CompressionBuffers {
    pub tail_values: Tensor<f32, 2>,
    pub tail_scores: Tensor<f32, 2>,
    pub cursor: Tensor<u32, 1>,
    pub pooled: Tensor<bf16, 2>,
}

fn dense<T: Copy, const R: usize>(view: Tensor<T, R>) -> Result<()> {
    view.validate()?;
    ensure!(
        view.stride == dense_layout(view.shape)?.0,
        "compression view must be dense"
    );
    Ok(())
}

fn live_spans(inputs: CompressionInputs, buffers: CompressionBuffers) -> [(u64, u64); 7] {
    [
        (inputs.values.ptr, inputs.values.span_bytes),
        (inputs.scores.ptr, inputs.scores.span_bytes),
        (buffers.tail_values.ptr, buffers.tail_values.span_bytes),
        (buffers.tail_scores.ptr, buffers.tail_scores.span_bytes),
        (buffers.cursor.ptr, buffers.cursor.span_bytes),
        (buffers.pooled.ptr, buffers.pooled.span_bytes),
        (inputs.sequence.ptr, 32),
    ]
}

fn validate_prefixes(
    inputs: CompressionInputs,
    buffers: CompressionBuffers,
    prefixes: [Tensor<f32, 3>; 2],
) -> Result<()> {
    let [rows, channels] = inputs.values.shape;
    let live = live_spans(inputs, buffers);
    for p in prefixes {
        dense(p)?;
        ensure!(
            p.shape[0] >= rows && p.shape[1..] == [2, channels],
            "compression prefix extent"
        );
        for (ptr, bytes) in live {
            ensure!(
                spans_disjoint(p.ptr, p.span_bytes, ptr, bytes)?,
                "compression prefix aliases live state"
            );
        }
    }
    ensure!(
        spans_disjoint(
            prefixes[0].ptr,
            prefixes[0].span_bytes,
            prefixes[1].ptr,
            prefixes[1].span_bytes
        )?,
        "compression prefix outputs overlap"
    );
    Ok(())
}

fn geometry(inputs: CompressionInputs, buffers: CompressionBuffers) -> Result<(u32, u32, u32)> {
    inputs.sequence.validate()?;
    dense(inputs.values)?;
    dense(inputs.scores)?;
    dense(buffers.tail_values)?;
    dense(buffers.tail_scores)?;
    dense(buffers.cursor)?;
    dense(buffers.pooled)?;
    let [rows, channels] = inputs.values.shape;
    ensure!(
        rows <= i32::MAX as u32 && channels <= (i32::MAX / 2) as u32,
        "compression extent exceeds kernel index range"
    );
    ensure!(
        inputs.scores.shape == [rows, channels],
        "compression score shape mismatch"
    );
    ensure!(
        buffers.tail_values.shape == [2, channels] && buffers.tail_scores.shape == [2, channels],
        "compression tail shape mismatch"
    );
    ensure!(
        buffers.cursor.shape == [1],
        "compression cursor shape mismatch"
    );
    ensure!(
        buffers.pooled.shape == [rows.div_ceil(2), channels],
        "compression output shape mismatch"
    );
    let spans = live_spans(inputs, buffers);
    for (index, &(ptr, bytes)) in spans.iter().enumerate() {
        for &(other, other_bytes) in &spans[index + 1..] {
            ensure!(
                spans_disjoint(ptr, bytes, other, other_bytes)?,
                "compression views overlap"
            );
        }
    }
    let blocks = rows
        .div_ceil(2)
        .checked_mul(channels.div_ceil(256))
        .context("compression launch extent overflow")?;
    ensure!(
        blocks <= i32::MAX as u32,
        "compression grid exceeds device x extent"
    );
    Ok((rows, channels, blocks))
}

/// Ratio-two pooling; row capacity, addresses and launch geometry bind at setup.
pub struct LatentCompressPlan {
    pool: CudaFunction,
    tail: CudaFunction,
    inputs: CompressionInputs,
    buffers: CompressionBuffers,
    rows: i32,
    channels: i32,
    blocks: u32,
    prefixes: Option<(CudaFunction, [Tensor<f32, 3>; 2])>,
}

impl LatentCompressPlan {
    pub fn new(
        ctx: &Arc<CudaContext>,
        inputs: CompressionInputs,
        buffers: CompressionBuffers,
    ) -> Result<Self> {
        let (rows, channels, blocks) = geometry(inputs, buffers)?;
        let module = cubin::module(ctx, "latent_compress")?;
        Ok(Self {
            pool: module.load_function("latent_compress_pool")?,
            tail: module.load_function("latent_compress_tail")?,
            inputs,
            buffers,
            rows: rows as i32,
            channels: channels as i32,
            blocks,
            prefixes: None,
        })
    }

    pub(crate) fn bind_prefixes(
        &mut self,
        ctx: &Arc<CudaContext>,
        prefixes: [Tensor<f32, 3>; 2],
    ) -> Result<()> {
        validate_prefixes(self.inputs, self.buffers, prefixes)?;
        self.prefixes = Some((
            cubin::module(ctx, "latent_compress")?.load_function("latent_prefix_tails")?,
            prefixes,
        ));
        Ok(())
    }

    /// The caller initializes cursor to zero and includes cursor/tails in request snapshots.
    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let i = self.inputs;
        let b = self.buffers;
        unsafe {
            if let Some((function, prefixes)) = &self.prefixes {
                stream
                    .launch_builder(function)
                    .arg(&i.values.ptr)
                    .arg(&i.scores.ptr)
                    .arg(&b.tail_values.ptr)
                    .arg(&b.tail_scores.ptr)
                    .arg(&prefixes[0].ptr)
                    .arg(&prefixes[1].ptr)
                    .arg(&i.sequence.ptr)
                    .arg(&self.rows)
                    .arg(&self.channels)
                    .launch(LaunchConfig {
                        grid_dim: (self.rows as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            stream
                .launch_builder(&self.pool)
                .arg(&i.values.ptr)
                .arg(&i.scores.ptr)
                .arg(&b.tail_values.ptr)
                .arg(&b.tail_scores.ptr)
                .arg(&b.cursor.ptr)
                .arg(&i.sequence.ptr)
                .arg(&b.pooled.ptr)
                .arg(&self.rows)
                .arg(&self.channels)
                .launch(LaunchConfig {
                    grid_dim: (self.blocks, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.tail)
                .arg(&i.values.ptr)
                .arg(&i.scores.ptr)
                .arg(&b.tail_values.ptr)
                .arg(&b.tail_scores.ptr)
                .arg(&b.cursor.ptr)
                .arg(&i.sequence.ptr)
                .arg(&self.rows)
                .arg(&self.channels)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "latent_compress_tests.rs"]
mod tests;
